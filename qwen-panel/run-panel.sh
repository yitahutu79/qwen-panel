#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
python3 -X utf8 panel.py --check
nvidia-smi
ollama --version
if ! ollama list >/dev/null 2>&1; then
  ollama serve >ollama-server.log 2>&1 &
  server=$!
  trap 'kill "$server" 2>/dev/null || true' EXIT
  sleep 4
  ollama list
fi
for tag in qwen3.5:4b-q4_K_M qwen3.5:9b-q4_K_M; do
  ollama show "$tag" >/dev/null 2>&1 || ollama pull "$tag"
done
python3 -X utf8 panel.py
