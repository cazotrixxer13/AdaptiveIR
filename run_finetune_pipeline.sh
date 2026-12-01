#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/src"

python -m finetune.finetune_minilm
python -m finetune.finetune_cross_encoder

echo "=== Finetuning completed successfully! ==="
