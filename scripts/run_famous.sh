#!/bin/bash
# Examine every famous dataset (resumable). usage: run_famous.sh [workers]
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1
k=${1:-2}
for w in $(seq 0 $((k - 1))); do nice -n 10 uv run --no-sync python experiments/famous.py run "$w" "$k" & done
wait
uv run --no-sync python experiments/famous.py table
