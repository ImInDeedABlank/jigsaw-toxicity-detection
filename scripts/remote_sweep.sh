#!/usr/bin/env bash
# Stage 3 + Stage 4, chained so they run sequentially while BERT trains.
# Each run writes results/<name>.json + checkpoints/<name>.pt under /content/dl_project.
set -u
cd /content/dl_project || exit 1
mkdir -p logs results checkpoints

run() {
  name="$1"; shift
  echo "=== $name start $(date -u +%FT%TZ)"
  python -u -m src.experiment --model bilstm --epochs 5 --lr 1e-3 --batch-size 256 \
    --seed 42 --out "results/$name.json" "$@" > "logs/$name.log" 2>&1
  echo "=== $name rc=$? end $(date -u +%FT%TZ)"
}

# Stage 3: input-length study
run bilstm_len128 --max-len 128
run bilstm_len64  --max-len 64
run bilstm_len32  --max-len 32

# Stage 4: class weighting at the 256 baseline length
run bilstm_posweight --max-len 256 --pos-weight balanced

echo SWEEP_DONE
