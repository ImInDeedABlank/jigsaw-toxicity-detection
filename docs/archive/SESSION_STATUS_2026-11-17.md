# Remote session status — T1 complete, T2 killed at epoch 3 by a dead tunnel

Updated: 2026-11-17 ~22:48 UTC. **The Cloudflare quick tunnel died at ~22:44 UTC**
(`ssh`: `websocket: bad handshake`, "Connection closed by UNKNOWN port 65535";
3 retries over ~40 s all failed). This is the same failure that ended the
previous session; a restarted quick tunnel gets a **new hostname**, so the line
below is stale until a human re-establishes access.

Remote was: `root@yamaha-think-moral-organ.trycloudflare.com`, `/content/dl_project`,
NVIDIA L4 23 GB, Python 3.13.16, torch 2.14.1+cu130, transformers 5.22.1.
GloVe 6B.100d re-fetched from `https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip`
(400,000 vectors; `nlp.stanford.edu` refused as before). **No file in `src/` was
modified.** Everything below is safe on `D:\DL_Project` unless stated otherwise.

## T1 — BiLSTM (COMPLETE, reproduced bit-for-bit)

`bilstm_baseline`: dev mean ROC-AUC **0.9839**, macro-F1 **0.6133** tuned /
0.5248 @ 0.5, `best_epoch` **5** — the max-dev-score epoch, as intended.
Identical to the previous session; only wall clock differs (19.5 s/epoch vs 9.1 s
because DistilBERT shared the GPU; metrics are seed-deterministic).

| run | max_len | dev AUC | F1 tuned | F1 @0.5 | threat AUC | identity_hate AUC | best_epoch | s/epoch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bilstm_baseline | 256 | 0.9839 | 0.6133 | 0.5248 | 0.9709 | 0.9861 | 5 | 19.5 |
| bilstm_len128 | 128 | 0.9819 | 0.6001 | 0.4937 | 0.9655 | 0.9818 | 4 | 11.5 |
| bilstm_len64 | 64 | 0.9779 | 0.6009 | 0.4756 | 0.9598 | 0.9775 | 4 | 8.4 |
| bilstm_len32 | 32 | 0.9685 | 0.5752 | 0.4727 | 0.9576 | 0.9723 | 4 | 9.4 |
| bilstm_posweight | 256 | 0.9842 | 0.5775 | 0.4403 | 0.9767 | 0.9802 | 3 | 19.6 |

Truncation at 256/128/64/32: 5.7 / 16.3 / 36.0 / 61.2 % of train comments.
`pos_weight=balanced` = n_neg/n_pos `[9.45, 99.32, 17.88, 342.80, 19.27, 111.00]`;
its tuned thresholds all saturate at 0.88–0.95 (grid top 0.95, `threat` = 0.95),
so macro-F1 *falls* at both operating points despite a slightly better AUC.

## T2 — DistilBERT: LOST at the last step

    cd /content/dl_project && setsid nohup python -u -m src.experiment \
      --model bert --model-name distilbert-base-uncased --max-len 256 \
      --epochs 3 --lr 2e-5 --batch-size 32 --seed 42 \
      --out results/bert_baseline.json > logs/bert_baseline.log 2>&1 < /dev/null &

66,367,494 params, fp32, GPU 100 %, 4.1 GB. Reached epoch 3 of 3; the tunnel
died ~5 min before the run was due to write `results/bert_baseline.json`, so
**the BERT JSON, tuned thresholds and checkpoint exist only on the ephemeral
remote, if the runtime survived at all.**

| epoch | train loss | dev mean ROC-AUC | macro-F1 @0.5 | best |
| ---: | ---: | ---: | ---: | :---: |
| 1 | 0.0466 | 0.9906 | 0.6061 | ✓ |
| 2 | 0.0333 | 0.9916 | 0.6834 | ✓ |
| 3 | — | — | — | — |

Epoch times 28 min (with BiLSTM contention) then 22 min — real fp32 with TF32
off is ~0.3 s/step × 4,480 steps, i.e. **20–24 min/epoch, not the 8–12 the brief
assumed**. TF32 was deliberately not enabled, to keep one consistent fp32 set.

### Resume

1. **First check whether the runtime survived** (same `/content`, tunnel
   restarted with a new hostname):
   `ssh root@<new-host> 'ls -la /content/dl_project/results/ /content/dl_project/checkpoints/'`
   If `results/bert_baseline.json` exists, just
   `scp root@<new-host>:/content/dl_project/results/bert_baseline.json results/`
   and fetch the log tail — nothing needs re-running.
2. Otherwise rebuild: `tar -czf _sync.tar.gz --exclude=__pycache__ src
   data/processed requirements.txt scripts`, `scp` it, `tar xzf` into
   `/content/dl_project`; `scp scripts/remote_setup_glove.sh
   root@<host>:/content/glove_setup.sh` and run it detached (needs
   `/content/glove/READY`).
3. Re-run BERT with the command above, budgeting **~70 min** (~20–24 min/epoch).
   BiLSTM side (`scripts/remote_sweep.sh`, ~2 min/run) need not be repeated.

Egress is the slow direction: uploads ~1.4 MB/s, but Colab→local is capped near
100 KB/s and parallel streams barely help. The ~265 MB DistilBERT checkpoint was
therefore never scheduled for transfer.

## Local artefacts (`D:\DL_Project`, all MD5-verified against the remote)

`results/`: `bilstm_baseline.json`, `bilstm_len128.json`, `bilstm_len64.json`,
`bilstm_len32.json`, `bilstm_posweight.json`, this file.
`checkpoints/`: the matching five `.pt` files (35.8 MB each).
`scripts/`: `remote_setup_glove.sh`, `remote_sweep.sh`, `prefetch_bert.py`,
`summarize_results.py` (prints the comparison table above).
