#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Exact remote invocation used for the T1/T2 runs (from /content/dl_project).
#
# One-time setup on a fresh Colab runtime:
#   mkdir -p /content/dl_project /content/glove
#   # copy src/, requirements.txt, data/processed/*.parquet into /content/dl_project
#   cd /content/dl_project && pip install -q -r requirements.txt   # skipped if
#   # torch/transformers already satisfy the floors
#   cd /content/glove && curl -L -o glove.6B.zip \
#       https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip \
#     && unzip -o glove.6B.zip glove.6B.100d.txt
#
# Then, from /content/dl_project:
#   setsid nohup bash scripts/run_remote.sh > logs/run_all.log 2>&1 < /dev/null &
#   tail -f logs/bilstm_len256_ep5.log
#
# `python -u` keeps the log unbuffered so `tail -f` shows per-epoch progress;
# `setsid nohup` keeps the job alive if the SSH session drops.
# ---------------------------------------------------------------------------
set -u
cd /content/dl_project || exit 1
mkdir -p logs results checkpoints

echo "=== bilstm start $(date -u +%FT%TZ)"
python -u -m src.experiment \
  --model bilstm \
  --max-len 256 --epochs 5 --lr 1e-3 --batch-size 256 \
  --hidden 128 --dropout 0.3 --pos-weight none --seed 42 \
  --out results/bilstm_baseline.json \
  > logs/bilstm_baseline.log 2>&1
echo "=== bilstm rc=$? $(date -u +%FT%TZ)"

echo "=== bert start $(date -u +%FT%TZ)"
python -u -m src.experiment \
  --model bert --model-name distilbert-base-uncased \
  --max-len 256 --epochs 3 --lr 2e-5 --batch-size 32 \
  --dropout 0.3 --pos-weight none --seed 42 \
  --out results/bert_baseline.json \
  > logs/bert_baseline.log 2>&1
echo "=== bert rc=$? $(date -u +%FT%TZ)"

echo ALL_DONE
