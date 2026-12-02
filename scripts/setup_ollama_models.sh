#!/usr/bin/env bash
# Pull and configure local Ollama models for UnderstandingEmail (macOS / Linux)
set -euo pipefail

if ! command -v ollama >/dev/null 2>&1; then
  echo "Error: Ollama is not installed or not on PATH. Install it from https://ollama.com/download" >&2
  exit 1
fi

echo "Ollama version: $(ollama --version)"

echo ""
echo "[1/2] Pulling Qwen2.5-3B-Instruct (primary local LLM, ~1.9 GB)..."
ollama pull qwen2.5:3b

echo ""
echo "[2/2] Creating Salamandra-2B-Instruct from Modelfile.salamandra (~1.4 GB)..."
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
(cd "$REPO_ROOT" && ollama create salamandra-2b -f Modelfile.salamandra)

echo ""
echo "Done! Next steps:"
echo "  1. Launch Web UI:  streamlit run app.py"
echo "  2. Evaluate LLM 1: python scripts/evaluate.py --run-model salamandra-2b --backend ollama"
echo "  3. Evaluate LLM 2: python scripts/evaluate.py --run-model qwen2.5-3b --model-name qwen2.5:3b --backend ollama --compile-report"
