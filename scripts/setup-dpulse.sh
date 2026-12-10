#!/usr/bin/env bash
# One-command auto-detect build script for llama.cpp-dpulse (CUDA / ROCm / Metal / Vulkan / CPU)
set -euo pipefail

BUILD_DIR="${BUILD_DIR:-build}"
BACKEND="${DPULSE_BACKEND:-auto}"
CMAKE_EXTRA=()

if [ "$BACKEND" = "auto" ]; then
  if [ "$(uname -s)" = "Darwin" ]; then
    BACKEND="metal"
  elif command -v nvcc >/dev/null 2>&1; then
    BACKEND="cuda"
  elif command -v hipcc >/dev/null 2>&1 || [ -n "${ROCM_PATH:-}" ]; then
    BACKEND="rocm"
  elif command -v glslc >/dev/null 2>&1 || [ -n "${VULKAN_SDK:-}" ]; then
    BACKEND="vulkan"
  else
    BACKEND="cpu"
  fi
fi

echo "[DPulse] Detected/selected backend: $BACKEND"
case "$BACKEND" in
  cuda)   CMAKE_EXTRA+=(-DGGML_CUDA=ON) ;;
  rocm)
    CMAKE_EXTRA+=(-DGGML_HIP=ON)
    if [ -n "${AMDGPU_TARGETS:-}" ]; then
      CMAKE_EXTRA+=(-DAMDGPU_TARGETS="$AMDGPU_TARGETS")
    fi
    ;;
  metal)  CMAKE_EXTRA+=(-DGGML_METAL=ON) ;;
  vulkan) CMAKE_EXTRA+=(-DGGML_VULKAN=ON) ;;
  sycl)   CMAKE_EXTRA+=(-DGGML_SYCL=ON) ;;
  cpu)    ;;
  *) echo "Unknown DPULSE_BACKEND='$BACKEND' (use auto|cuda|rocm|metal|vulkan|sycl|cpu)"; exit 1 ;;
esac

GEN=()
if command -v ninja >/dev/null 2>&1; then
  GEN=(-G Ninja)
fi

cmake -B "$BUILD_DIR" "${GEN[@]}" -DCMAKE_BUILD_TYPE=Release "${CMAKE_EXTRA[@]}" "$@"
cmake --build "$BUILD_DIR" --target llama-server llama-cli llama-speculative-simple -j

echo ""
echo "[DPulse] Build complete! Run with zero extra flags (MTP-style setup):"
echo "  ./$BUILD_DIR/bin/llama-server -m /path/to/Qwen3.5-9B-Q4_K_M.gguf -md /path/to/dpulse-qwen3.5-9b-d2t49k-q8_0.gguf -ngl 99"
echo "  # Or place dpulse-*.gguf next to your model and pass only: --spec-type draft-dpulse"
