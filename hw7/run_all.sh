#!/usr/bin/env bash
set -euo pipefail
cd /homework/hw7
mkdir -p logs
for stage in baseline quantization teacher student; do
  if [[ ! -f "logs/$stage.complete" ]]; then
    python run_notebook.py --stage "$stage" > "logs/$stage.log" 2>&1
  fi
done
