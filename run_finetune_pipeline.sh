#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/src"

python -m finetune.finetune_minilm
python -m finetune.finetune_cross_encoder --skip-eval
