#!/bin/bash
# Every experiment behind the write-up except the threshold tuning. Resumable; 3 workers.
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1
three() { for w in 0 1 2; do nice -n 10 uv run --no-sync python "$@" "$w" 3 & done; wait; }
three experiments/planted.py synthetic
three experiments/planted.py report
three experiments/recovery.py
three experiments/label_bias.py
three experiments/planted.py tune
uv run --no-sync python experiments/merge.py recovery label_bias
echo ALL FINISHED
