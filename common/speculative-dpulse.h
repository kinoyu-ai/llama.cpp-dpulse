#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cstdint>
#include <string>
#include <vector>

struct dpulse_hparams {
    int32_t     version            = 3;
    std::string target_model       = "Qwen3.5-9B";
    int32_t     target_layer_idx   = 31;
    int32_t     n_tap_layers       = 2;
    int32_t     tap_layers[4]      = { 8, 20, -1, -1 };
    int32_t     d_model            = 4096;
    int32_t     d_fuse             = 512;
    int32_t     n_heads            = 16;
    int32_t     n_kv_heads         = 4;
    int32_t     head_dim           = 256;
    int32_t     ff_dim             = 12288;
    int32_t     n_rot              = 64;
    float       target_rope_theta  = 10000000.0f;

    int32_t     d_coarse           = 512;
    int32_t     coarse_heads       = 8;
    int32_t     coarse_kv_heads    = 2;
    int32_t     coarse_head_dim    = 64;
    int32_t     coarse_ff_dim      = 1024;
    int32_t     n_coarse_layers    = 1;
    int32_t     chunk_size_enc     = 4;
    int32_t     prefix_len         = 4;
    int32_t     local_win          = 64;
    float       coarse_rope_theta  = 10000.0f;

    int32_t     max_draft_k        = 4;
    int32_t     latent_ff_dim      = 1536;
    int32_t     lora_r_lat         = 128;
    float       lora_alpha         = 128.0f;
    float       rms_norm_eps       = 1e-6f;
};

struct dpulse_coarse_layer_tensors {
    ggml_tensor * attn_norm = nullptr;
    ggml_tensor * wq        = nullptr;
    ggml_tensor * wk        = nullptr;
    ggml_tensor * wv        = nullptr;
    ggml_tensor * wo        = nullptr;
    ggml_tensor * q_norm    = nullptr;
    ggml_tensor * k_norm    = nullptr;
    ggml_tensor * ffn_norm  = nullptr;
    ggml_tensor * w_gate    = nullptr;
    ggml_tensor * w_up      = nullptr;
    ggml_tensor * w_down    = nullptr;
};

struct dpulse_gguf_model {
    dpulse_hparams hparams;

    gguf_context         * gguf_ctx = nullptr;
    ggml_context         * ctx_data = nullptr;
    ggml_backend_t         backend  = nullptr;
    bool                   owns_backend = false;
    ggml_backend_buffer_t  buf      = nullptr;

    // 1. Multi-scale target feature fusion (MTP-free v3)
    ggml_tensor * fh_norm_0   = nullptr;
    ggml_tensor * fh_norm_1   = nullptr;
    ggml_tensor * fh_norm_h   = nullptr;
    ggml_tensor * fh_norm_res = nullptr;
    ggml_tensor * fh_w0       = nullptr;
    ggml_tensor * fh_w1       = nullptr;
    ggml_tensor * fh_wh       = nullptr;
    ggml_tensor * fh_up       = nullptr;

    // 2. Learned EH fusion (MTP-free v3/v4)
    ggml_tensor * eh_enorm   = nullptr;
    ggml_tensor * eh_hnorm   = nullptr;
    ggml_tensor * eh_proj    = nullptr;
    ggml_tensor * eh_skip_e  = nullptr;
    ggml_tensor * eh_skip_h  = nullptr;
    ggml_tensor * eh_ff_norm = nullptr;
    ggml_tensor * eh_ff_gate = nullptr;
    ggml_tensor * eh_ff_up   = nullptr;
    ggml_tensor * eh_ff_gu   = nullptr;
    ggml_tensor * eh_ff_down = nullptr;

    // 3. Context chunker
    ggml_tensor * eh_down_norm   = nullptr;
    ggml_tensor * eh_down        = nullptr;
    ggml_tensor * chunker_proj   = nullptr;
    ggml_tensor * chunker_norm   = nullptr;
    ggml_tensor * coarse_init    = nullptr;

    // 4. Coarse context encoder layers
    std::vector<dpulse_coarse_layer_tensors> coarse_layers;

    // 5. Context converter
    ggml_tensor * conv_in_norm     = nullptr;
    ggml_tensor * conv_proj        = nullptr;
    ggml_tensor * conv_out_norm    = nullptr;
    ggml_tensor * coarse_attn_bias = nullptr;
    std::vector<float> coarse_attn_bias_host;

    // 6. Latent embedding predictor (RecGen)
    ggml_tensor * lat_in_norm  = nullptr;
    ggml_tensor * lat_gate     = nullptr;
    ggml_tensor * lat_up       = nullptr;
    ggml_tensor * lat_gu       = nullptr;
    ggml_tensor * lat_down     = nullptr;
    ggml_tensor * lat_slot_emb = nullptr;
    ggml_tensor * eh_slot_bias = nullptr;

    // 7. LoRA on frozen original target layer (blk.31)
    ggml_tensor * lora_qkv_down  = nullptr;
    ggml_tensor * lora_q_down    = nullptr;
    ggml_tensor * lora_q_up      = nullptr;
    ggml_tensor * lora_k_down    = nullptr;
    ggml_tensor * lora_k_up      = nullptr;
    ggml_tensor * lora_v_down    = nullptr;
    ggml_tensor * lora_v_up      = nullptr;
    ggml_tensor * lora_o_down    = nullptr;
    ggml_tensor * lora_o_up      = nullptr;
    ggml_tensor * lora_gate_down = nullptr;
    ggml_tensor * lora_gate_up   = nullptr;
    ggml_tensor * lora_up_down   = nullptr;
    ggml_tensor * lora_up_up     = nullptr;
    ggml_tensor * lora_down_down = nullptr;
    ggml_tensor * lora_down_up   = nullptr;
    ggml_tensor * lora_slot_gate = nullptr;
    std::vector<float> lora_slot_gate_host;

    // Parallel SwiGLU FFN Adapter (v4)
    ggml_tensor * ffn_ad_gate = nullptr;
    ggml_tensor * ffn_ad_up   = nullptr;
    ggml_tensor * ffn_ad_gu   = nullptr;
    ggml_tensor * ffn_ad_down = nullptr;

    // Optional runtime draft-vocab index table (int32 IDs only, zero base weights)
    ggml_tensor        * d2t = nullptr;
    std::vector<int32_t> d2t_host;
};

bool                dpulse_is_gguf_adapter(const std::string & path);
dpulse_gguf_model * dpulse_gguf_load(const std::string & path, ggml_backend_t backend, std::string * err = nullptr);
void                dpulse_gguf_free(dpulse_gguf_model * model);
