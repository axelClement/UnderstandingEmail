# Lightweight standalone GGUF + llama-server CPU setup (no 4.5 GB GPU bundle needed)
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$modelsDir = Join-Path $repoRoot "models"
$binDir = Join-Path $modelsDir "bin"
New-Item -ItemType Directory -Force $binDir | Out-Null

if (-not (Test-Path (Join-Path $binDir "llama-server.exe"))) {
    Write-Host "[1/3] Downloading llama.cpp Windows CPU server (~25 MB)..." -ForegroundColor Cyan
    $zipPath = Join-Path $modelsDir "llama-cpu.zip"
    curl.exe -L --fail --retry 3 -o $zipPath "https://github.com/ggml-org/llama.cpp/releases/download/b12930/llama-b12930-bin-win-cpu-x64.zip"
    Expand-Archive -Path $zipPath -DestinationPath $binDir -Force
    Remove-Item $zipPath -Force
}

$salPath = Join-Path $modelsDir "salamandra-2b-instruct-Q4_K_M.gguf"
if (-not (Test-Path $salPath)) {
    Write-Host "[2/3] Downloading Salamandra-2B-Instruct Q4_K_M (~1.4 GB)..." -ForegroundColor Green
    curl.exe -L --fail --retry 3 -o "$salPath.part" "https://huggingface.co/rdrgzlng/salamandra-2b-instruct-GGUF/resolve/main/salamandra-2b-instruct-Q4_K_M.gguf"
    Move-Item -Force "$salPath.part" $salPath
}

$qwenPath = Join-Path $modelsDir "qwen2.5-3b-instruct-q4_k_m.gguf"
if (-not (Test-Path $qwenPath)) {
    Write-Host "[3/3] Downloading Qwen2.5-3B-Instruct Q4_K_M (~1.9 GB)..." -ForegroundColor Green
    curl.exe -L --fail --retry 3 -o "$qwenPath.part" "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf"
    Move-Item -Force "$qwenPath.part" $qwenPath
}

Write-Host "`nReady! Start local inference with:" -ForegroundColor Cyan
Write-Host "  # Primary model (Qwen2.5-3B-Instruct):"
Write-Host "  .\models\bin\llama-server.exe -m .\models\qwen2.5-3b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 8080 -c 4096"
Write-Host "  # Secondary model (Salamandra-2B-Instruct, ChatML template):"
Write-Host "  .\models\bin\llama-server.exe -m .\models\salamandra-2b-instruct-Q4_K_M.gguf --host 127.0.0.1 --port 8080 -c 4096 --no-jinja --chat-template chatml"
