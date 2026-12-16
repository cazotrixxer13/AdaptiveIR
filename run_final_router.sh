#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/src"
python -m router.final_cascade "$@"
