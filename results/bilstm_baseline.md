# Run log — T1 BiLSTM + GloVe (baseline)

Status: **completed**, dev only. Test split never touched. Checkpoint/JSON were not copied
back before the Colab runtime was recycled (see "Session" below); numbers below are from the
run's stdout.

## Config

| | |
| --- | --- |
| Model | BiLSTM + GloVe 6B.100d (frozen-free, fine-tuned) |
| max_len | 256 tokens (5.7 % of comments truncated) |
| hidden | 128 (bidirectional width → 64/direction) |
| dropout | 0.3 |
| lr / batch / epochs | 1e-3 / 256 / 5, AdamW |
| loss | BCEWithLogits, no class weight |
| seed | 42 |
| vocab | 85,016 types, min_freq 2, GloVe coverage 72.6 % |

## Dev metrics (15,930 rows)

| | |
| --- | --- |
| **mean column-wise ROC-AUC** | **0.9839** |
| macro F1 @ 0.5 | 0.5248 |
| macro F1, per-label thresholds tuned on dev | 0.6133 |

| label | ROC-AUC | tuned threshold |
| --- | --- | --- |
| toxic | 0.9785 | 0.54 |
| severe_toxic | 0.9910 | 0.40 |
| obscene | 0.9922 | 0.38 |
| threat | 0.9709 | 0.07 |
| insult | 0.9845 | 0.34 |
| identity_hate | 0.9861 | 0.32 |

AUC trajectory: 0.9764 (ep1) → 0.9839 (ep5). ~9–11 s/epoch, 70.8 s total on an L4.

## Read

The ranking quality is already strong and the rare labels are not broken (threat 0.971,
identity hate 0.986). The macro-F1 gap between 0.5 and tuned thresholds (0.52 → 0.61) is the
expected symptom of the class imbalance the proposal is built around — this is exactly the
task-5 lever, and the `threat` threshold collapsing to 0.07 is the clearest evidence that a
fixed 0.5 is the wrong operating point for the rare labels.

## Session

Remote environment: Python 3.13.16, torch 2.14.1+cu130, transformers 5.22.1, L4 23 GB.
GloVe from `https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip` (400,000 vectors; the
`nlp.stanford.edu` host was blocked from Colab).

The Cloudflare quick tunnel died mid-session (HTTP 530 / `websocket: bad handshake`), taking
the DistilBERT run and the artifacts with it. Re-running both is one command each on a fresh
runtime:

```bash
python -m src.experiment --model bilstm --max-len 256 --epochs 5 --lr 1e-3 --batch-size 256 --out results/bilstm_baseline.json
python -m src.experiment --model bert   --max-len 256 --epochs 3 --lr 2e-5 --batch-size 32 --out results/bert_baseline.json
```
