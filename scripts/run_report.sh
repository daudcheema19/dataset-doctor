#!/bin/bash
# All planted-problem runs on data the thresholds were not tuned on. Resumable; about 3 workers.
cd "$(dirname "$0")/.." || exit 1
export OMP_NUM_THREADS=1
for group in synthetic report; do
  for w in 0 1 2; do nice -n 10 uv run --no-sync python experiments/planted.py $group $w 3 & done
  wait
done
for w in 0 1 2; do nice -n 10 uv run --no-sync python experiments/label_bias.py $w 3 & done
wait
echo ALL FINISHED
