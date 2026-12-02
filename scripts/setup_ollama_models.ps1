# Pull and configure local Ollama models for UnderstandingEmail (Windows PowerShell)
$ErrorActionPreference = "Stop"

if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Error "Ollama is not installed or not on PATH. Install it from https://ollama.com/download and re-run this script."
}

Write-Host "Ollama version: $(ollama --version)" -ForegroundColor Cyan

Write-Host "`n[1/2] Pulling Qwen2.5-3B-Instruct (primary local LLM, ~1.9 GB)..." -ForegroundColor Green
ollama pull qwen2.5:3b

Write-Host "`n[2/2] Creating Salamandra-2B-Instruct from Modelfile.salamandra (~1.4 GB)..." -ForegroundColor Green
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    ollama create salamandra-2b -f Modelfile.salamandra
} finally {
    Pop-Location
}

Write-Host "`nDone! Next steps:" -ForegroundColor Cyan
Write-Host "  1. Launch Web UI:  .venv\Scripts\python.exe -m streamlit run app.py"
Write-Host "  2. Evaluate LLM 1: .venv\Scripts\python.exe scripts\evaluate.py --run-model salamandra-2b --backend ollama"
Write-Host "  3. Evaluate LLM 2: .venv\Scripts\python.exe scripts\evaluate.py --run-model qwen2.5-3b --model-name qwen2.5:3b --backend ollama --compile-report"
