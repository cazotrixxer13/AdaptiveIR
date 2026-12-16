#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/src"

python -m retrieval.run_retrieval_methods
