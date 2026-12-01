#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/src"

for model_dir in ../models/minilm_finetuned/final ../models/cross_encoder_finetuned/final; do
    if [ ! -f "$model_dir/config.json" ]; then
        echo "Error: $model_dir not found. Run ./run_finetune_pipeline.sh first." >&2
        exit 1
    fi
done

if [ ../models/minilm_finetuned/final/config.json -nt ../models/cross_encoder_finetuned/final/config.json ]; then
    echo "Error: MiniLM is newer than the cross encoder. Rerun ./run_finetune_pipeline.sh." >&2
    exit 1
fi

python -m retrieval.run_retrieval_methods

echo "=== Retrieval pipeline completed successfully! ==="
