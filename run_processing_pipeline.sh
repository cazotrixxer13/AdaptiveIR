#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/src"

python -m preprocessing.parse_datasets
python -m preprocessing.preprocess_text
python -m preprocessing.prepare_splits
python -m preprocessing.prepare_training_pairs
python -m preprocessing.prepare_router_features
python -m preprocessing.build_bm25_index

echo "=== All preprocessing stages completed successfully! ==="
