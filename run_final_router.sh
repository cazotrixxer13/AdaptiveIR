#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/src"
if [[ "${1:-}" == "--test-only" ]]; then
    shift
    python -u -m router.evaluate "$@"
else
    python -u -m router.final_cascade "$@"
fi
