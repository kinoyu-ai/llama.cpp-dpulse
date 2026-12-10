# DPulse — Hierarchical Autoregressive Speculative Decoding in `llama.cpp`

**DPulse** is a backend-agnostic hierarchical speculative decoding runtime integrated into `llama.cpp` for **`Qwen/Qwen3.5-9B`** (and future NextN/MTP-capable architectures).

Built exclusively from standard GGML tensor operations (`src/llama-dpulse.cpp`, `common/speculative-dpulse.{h,cpp}`), DPulse automatically runs on **every `llama.cpp` backend** — **CUDA**, **ROCm/HIP**, **Apple Metal**, **Vulkan**, **Intel SYCL**, **OpenCL**, **CPU-only (`-ngl 0`)**, and **multi-GPU** — across `llama-server`, `llama-cli`, and `llama-speculative-simple`.

---

## 1. Build for Any Environment

```bash
git clone https://github.com/kinoyu-ai/llama.cpp-dpulse.git
cd llama.cpp-dpulse

# NVIDIA CUDA (Linux / Windows)
cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release

# AMD ROCm / HIP (Linux; set AMDGPU_TARGETS e.g. gfx1200 for RX 9060 XT, gfx1100 for RX 7900)
cmake -B build -G Ninja -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1200 -DCMAKE_BUILD_TYPE=Release

# Apple Silicon (macOS Metal)
cmake -B build -G Ninja -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release

# Vulkan (Cross-vendor Windows / Linux NVIDIA, AMD, Intel)
cmake -B build -G Ninja -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release

# Intel SYCL (Arc / Data Center GPU)
cmake -B build -G Ninja -DGGML_SYCL=ON -DCMAKE_BUILD_TYPE=Release

# Pure CPU (x86 AVX2/AVX-512, ARM NEON)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release

# Compile binaries
cmake --build build --target llama-server llama-cli llama-speculative-simple -j
```

---

## 2. Usage (`llama-server`, `llama-cli`, `llama-speculative-simple`)

DPulse can be enabled in two equivalent ways:
- **`--dpulse-draft <adapter.gguf>`** (or env `LLAMA_ARG_DPULSE_DRAFT`)
- **`-md <adapter.gguf>`** (auto-detected via GGUF metadata `general.architecture = "dpulse"`)

Both flags automatically enable `--spec-type draft-dpulse`, load the target model's NextN/MTP layer (`blk.32`), and place the DPulse adapter on the exact same backend device as the target model's `output` tensor (with automatic host `h_nextn` fallback on CPU-only / event-less backends and `ggml_backend_sched` fallback on multi-GPU splits).

```bash
# OpenAI-compatible API server + WebUI
./build/bin/llama-server \
  -m /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  --dpulse-draft /path/to/dpulse-qwen3.5-9b-d2t49k-q8_0.gguf \
  --spec-draft-n-max 2 -ngl 99 -c 8192 --port 8080

# Interactive CLI chat
./build/bin/llama-cli \
  -m /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  -md /path/to/dpulse-qwen3.5-9b-d2t49k-q8_0.gguf \
  --spec-draft-n-max 2 -ngl 99 -c 4096

# Lossless speculative benchmark
./build/bin/llama-speculative-simple \
  -m /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  --dpulse-draft /path/to/dpulse-qwen3.5-9b-d2t49k-q8_0.gguf \
  --spec-draft-n-max 2 --spec-draft-n-min 1 \
  -ngl 99 -c 4096 -n 256 --temp 0 --repeat-penalty 1.0 \
  -p "Write a concise Python function to compute Fibonacci numbers:"

# CPU-only mode (-ngl 0)
./build/bin/llama-speculative-simple \
  -m /path/to/Qwen3.5-9B-Q4_K_M.gguf \
  --dpulse-draft /path/to/dpulse-qwen3.5-9b-d2t49k-q8_0.gguf \
  --spec-draft-n-max 2 -ngl 0 -c 4096 -n 64 --temp 0 -p "Hello world"
```

---

## 3. Architecture Overview

```mermaid
flowchart TB
    subgraph Target["Target Model (Frozen Qwen3.5-9B)"]
        T_FWD["Target Forward / Parallel Verify (K+1 tokens)"]
        T_H["Pre-Norm Hidden States h_nextn (D=4096)"]
        T_EMB["Frozen tok_embd (V x 4096)"]
        T_BLK["Frozen NextN Layer blk.32"]
        T_LM["Frozen lm_head (Sliced to 49K via d2t)"]
        T_FWD --> T_H
    end

    subgraph Ingest["Dual-Rate Context Ingest (Verified Tokens Only)"]
        EH["EH Fusion: eh_t = W_eh [RMSNorm(e_t) || RMSNorm(h_{t-1})]"]
        T_EMB --> EH
        T_H --> EH

        L_BUF["Local Sliding Window KV Cache (W=64, pre-RoPE)"]
        C_PATH["1/4-Rate Chunker (C_enc=4) -> 1-Layer Coarse GQA -> Converter -> Prefix KV (R=4, pos 0..3)"]
        EH --> L_BUF
        EH --> C_PATH
    end

    subgraph Draft["Recursive Latent Top-Down Decoder (RecGen, j = 0..K-1)"]
        KV_ASM["Context KV Assembly: concat(k_u_prefix[0..3], RoPE(k_eh_win)[4..67])"]
        L_BUF --> KV_ASM
        C_PATH --> KV_ASM

        S0["j=0: e^(0) = tok_embd[anchor_tok]"]
        SJ["j>=1: Latent Predictor e^(j) = SwiGLU(RMSNorm(h^(j-1)) + slot_emb[j])"]
        DEC["Frozen blk.32 + Slot-Gated LoRA (r=64, gate g_j) + Coarse Attn Bias"]
        KV_ASM --> DEC
        S0 --> DEC
        DEC -->|"h^(j-1)"| SJ --> DEC
    end

    subgraph Head["Single Batched Projection & Lossless Verify"]
        STACK["Stack [h^(0), ..., h^(K-1)]"]
        LM["1x Batched lm_head + Backend Argmax + d2t ID Map"]
        DEC --> STACK --> LM
        T_LM -.-> LM
        T_BLK -.-> DEC
    end

    LM -->|"K draft tokens"| T_FWD
```

---

## 4. Runtime Dataflow & Backend Portability Design

1. **Zero-Copy Device Fast Path + Automatic Host Fallback (`src/llama-dpulse.cpp`)**:
   - On GPU backends supporting `ggml_backend_event_new` (**CUDA, ROCm, Metal, Vulkan, SYCL**), `llama_set_embeddings_nextn_dev(ctx_tgt, true)` keeps `h_nextn_dev` directly on GPU; DPulse reads slices via `ggml_view_2d` with zero host round-trips.
   - On **CPU-only (`-ngl 0`), OpenCL, WebGPU**, or any event-less backend, `llama_dpulse_ingest` / `llama_dpulse_step` automatically fall back to host `llama_get_embeddings_nextn(ctx_tgt)`.
2. **Exact Backend Placement (`llama_dpulse_target_backend`)**:
   - DPulse queries the exact `ggml_backend_t` holding the target model's `output` tensor (avoiding duplicate device contexts and matching `--device`, `--main-gpu`, `IGPU` Metal/APU, or `-ngl 0` automatically).
   - When the target model is split across multiple GPUs (`--tensor-split`), DPulse automatically switches from single-backend `ggml_gallocr` to `ggml_backend_sched`.
3. **Fused Single-Graph Round (`llama_dpulse_step`)**:
   - Ingest of newly accepted tokens (`n_acc + 1`), incremental sliding-window KV update (`W=64`), 1/4-rate coarse chunking (`C_enc=4`), `K` recursive latent steps, and the single batched `lm_head` + `ggml_argmax` all run inside **one GGML compute graph** per speculative round.
4. **Multi-Request / Multi-Turn Server Safety (`common/speculative.cpp`)**:
   - `common_speculative_impl_draft_dpulse::process()` detects `pos == 0` slot resets, KV rollback, and multi-turn continuation prefills so `llama-server` and `llama-cli` handle arbitrary sequential/concurrent requests cleanly.

---

## 5. Cross-GPU Benchmarks (`Qwen3.5-9B-Q4_K_M`, `K = 2`)

| GPU / Native Backend | Short 4-Dom (`Q8_0`) | Long 2K | Long 4K | Long 8K | Long-Gen 1024 | DPulse Step (`ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1x Tesla V100 16GB (CUDA)** | `94.64 → 125.58 t/s`<br>*(91.5% MTP; Val32: **133.56**, 113.9%)* | `87.20 → 130.47`<br>*(108.6% MTP)* | `92.61 → 135.82`<br>*(114.8% MTP)* | `90.80 → 120.35`<br>*(104.8% MTP)* | `94.08 → 130.73`<br>*(106.6% MTP)* | `2.26–2.46 ms` |
| **1x RTX 3060 Ti 8GB (CUDA)** | `66.83 → 112.28 t/s`<br>*(113.1% MTP)* | `66.76 → 114.21`<br>*(110.5% MTP)* | `62.75 → 124.43`<br>*(120.9% MTP, 1.98×)* | `64.97 → 106.67`<br>*(110.5% MTP)* | `67.60 → 114.75`<br>*(118.1% MTP)* | `2.83–3.00 ms` |
| **1x RX 9060 XT 16GB (ROCm)** | `47.02 → 66.91 t/s`<br>*(94.4% MTP)* | `46.54 → 67.58`<br>*(79.4% MTP)* | `46.12 → 76.15`<br>*(117.7% MTP)* | `45.19 → 61.02`<br>*(113.7% MTP)* | `46.98 → 72.83`<br>*(104.2% MTP)* | `4.29–5.38 ms` |

---

## 6. Porting DPulse to Other Engines (vLLM / SGLang / TensorRT-LLM / MLX / Candle)

All math equations, GGUF metadata keys (`dpulse.*`), exact tensor shapes, LoRA pre-folding conventions, and the 4-method engine interface (`reset`, `ingest`, `step`, `free`) are documented in full in the [DPulse repository README](https://github.com/kinoyu-ai/DPulse) and implemented cleanly in:
- [`include/llama.h`](../include/llama.h) (`llama_dpulse_*` C API)
- [`src/llama-dpulse.cpp`](../src/llama-dpulse.cpp) (GGML computation graph & KV-cached state machine)
- [`common/speculative-dpulse.h`](../common/speculative-dpulse.h) & [`common/speculative-dpulse.cpp`](../common/speculative-dpulse.cpp) (standalone GGUF adapter loader)

---

## References

- Fujitsu Research, *PHOTON: Hierarchical Autoregressive Modeling for Lightspeed and Memory-Efficient Language Generation*, arXiv:2512.20687 (ACL 2026). https://arxiv.org/abs/2512.20687
