#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

bash run_processing_pipeline.sh
bash run_finetune_pipeline.sh
bash run_retrieval_pipeline.sh
bash run_final_router.sh "$@"
# bash run_final_router.sh --test-only
