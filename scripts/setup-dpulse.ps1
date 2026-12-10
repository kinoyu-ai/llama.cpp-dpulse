# One-command auto-detect build script for llama.cpp-dpulse on Windows (CUDA / Vulkan / CPU)
param(
    [ValidateSet("auto", "cuda", "vulkan", "cpu")]
    [string]$Backend = "auto",
    [string]$BuildDir = "build"
)

$ErrorActionPreference = "Stop"

if ($Backend -eq "auto") {
    if (Get-Command nvcc -ErrorAction SilentlyContinue) {
        $Backend = "cuda"
    } elseif ($env:VULKAN_SDK -or (Get-Command glslc -ErrorAction SilentlyContinue)) {
        $Backend = "vulkan"
    } else {
        $Backend = "cpu"
    }
}

Write-Host "[DPulse] Detected/selected backend: $Backend" -ForegroundColor Cyan
$cmakeArgs = @("-B", $BuildDir, "-DCMAKE_BUILD_TYPE=Release")
switch ($Backend) {
    "cuda"   { $cmakeArgs += "-DGGML_CUDA=ON" }
    "vulkan" { $cmakeArgs += "-DGGML_VULKAN=ON" }
    "cpu"    { }
}
if (Get-Command ninja -ErrorAction SilentlyContinue) {
    $cmakeArgs += @("-G", "Ninja")
}

& cmake @cmakeArgs
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& cmake --build $BuildDir --config Release --target llama-server llama-cli llama-speculative-simple -j
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "[DPulse] Build complete! Run with zero extra flags (MTP-style setup):" -ForegroundColor Green
Write-Host "  .\$BuildDir\bin\llama-server.exe -m Qwen3.5-9B-Q4_K_M.gguf -md dpulse-qwen3.5-9b-d2t49k-q8_0.gguf -ngl 99"
Write-Host "  # Or place dpulse-*.gguf next to your model and pass only: --spec-type draft-dpulse"
