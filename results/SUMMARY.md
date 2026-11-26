# Results summary

Everything below is read from the JSON files in this directory. Every run uses the
same frozen splits (143,364 train / 15,930 dev / 63,928 test), seed 42 and the same
metric code; "F1 (tuned)" is macro-F1 at per-label thresholds tuned on dev, "F1 @0.5"
is the same model at a fixed 0.5 threshold. The full generated tables — including the
complete grid and the run inventory — are in [FINAL_TABLES.md](FINAL_TABLES.md); the
report is in [`../report/`](../report/).

## Final single-shot test evaluation

Each model was trained once, its per-label thresholds were tuned on dev, and the
test split was scored once per final model run. A regeneration run of the DistilBERT configuration
reproduced the test score within 0.0004 AUC and 0.0014 macro-F1 (see the report,
Section 5.6). The checkpoint, thresholds and per-row probabilities are saved as
artefacts (see the top-level README).

| Model | Dev ROC-AUC | Dev macro-F1 | Test ROC-AUC | Test macro-F1 | Test macro-F1 @0.5 |
|---|---:|---:|---:|---:|---:|
| BiLSTM + GloVe (h256, lr 1e-3) | 0.9869 | 0.6761 | 0.9801 | 0.5675 | 0.5431 |
| DistilBERT (2 ep, lr 2e-5) | 0.9912 | 0.6866 | 0.9845 | 0.5832 | 0.5635 |

DistilBERT has the higher per-label ROC-AUC on every label. On macro-F1 it wins four
labels (toxic, threat, insult, identity hate), ties severe_toxic and is 0.0075 lower on
obscene, so the macro advantage comes from toxic/insult and the rare labels. Identity
hate is the least robust gain across runs: the first DistilBERT run scored 0.5678 there,
below the BiLSTM, because the dev-tuned threshold differed (0.18 versus 0.22). The rare
labels show the biggest and most interesting differences:

| Label | Test support | BiLSTM AUC | BiLSTM F1 | DistilBERT AUC | DistilBERT F1 |
|---|---:|---:|---:|---:|---:|
| toxic | 6,088 | 0.9655 | 0.6595 | 0.9727 | 0.6787 |
| severe_toxic | 367 | 0.9888 | 0.4061 | 0.9897 | 0.4061 |
| obscene | 3,689 | 0.9789 | 0.6722 | 0.9799 | 0.6647 |
| **threat** | 211 | 0.9875 | 0.4283 | **0.9944** | **0.4888** |
| insult | 3,425 | 0.9747 | 0.6596 | 0.9800 | 0.6705 |
| **identity_hate** | 712 | 0.9852 | 0.5793 | **0.9906** | **0.5905** |

The dev-to-test drop is concentrated in precision, not recall. Test prevalence differs
from dev (identity hate 1.11% versus 0.75%, threat 0.33% versus 0.36%), so thresholds
tuned on dev are operating at a different point of the test precision-recall curve.
The report treats this as calibration and prior shift; nothing was re-tuned on test.

## Development results

Baselines at max_len 256 (full per-label table in the report):

| Model | Dev ROC-AUC | Dev macro-F1 (tuned) | Dev macro-F1 @0.5 |
|---|---:|---:|---:|
| BiLSTM + GloVe (h128, fp32) | 0.9839 | 0.6133 | 0.5248 |
| BiLSTM + GloVe (h128, TF32) | 0.9842 | 0.6213 | 0.5494 |
| BiLSTM + GloVe (h256, lr 1e-3) | 0.9869 | 0.6761 | 0.5949 |
| DistilBERT (3 ep) | 0.9908 | 0.7089 | 0.6765 |
| DistilBERT (2 ep) | 0.9912 | 0.6865 | 0.6129 |

## Input-length study (dev)

| max_len | Truncated | BiLSTM AUC | BiLSTM F1 | DistilBERT AUC | DistilBERT F1 |
|---:|---:|---:|---:|---:|---:|
| 256 | 5.7% | 0.9839 | 0.6133 | 0.9908 | 0.7089 |
| 128 | 16.3% | 0.9819 | 0.6001 | 0.9894 | 0.6865 |
| 64 | 36.0% | 0.9779 | 0.6009 | 0.9851 | 0.6908 |
| 32 | 61.2% | 0.9685 | 0.5752 | 0.9769 | 0.6476 |

ROC-AUC degrades monotonically for both models; tuned F1 is non-monotone because the
best epoch and thresholds differ per run. Truncating to 32 tokens costs the
transformer 0.0139 AUC and the BiLSTM 0.0154 AUC, so the transformer at 32 tokens is
still ahead of the BiLSTM at 32 tokens, but both are below their own 256-token scores.

## Rare-label ablation (dev)

| Run | AUC | F1 @0.5 | F1 (tuned) |
|---|---:|---:|---:|
| BiLSTM h128, class weight off | 0.9842 | 0.5494 | 0.6213 |
| BiLSTM h128, class weight on | 0.9842 | 0.4403 | 0.5775 |
| BiLSTM h256, class weight off | 0.9869 | 0.5949 | 0.6761 |
| BiLSTM h256, class weight on | 0.9857 | 0.4523 | 0.6109 |

**Threshold tuning is the effective rare-label lever; positive-class weighting is not.**
With weighting on, every tuned threshold saturates at the top of the search grid
(0.88–0.95), so the tuned operating point becomes almost unreachable and macro-F1 falls.

## Figures

- `figures/comparison_roc_test.png` — per-label ROC, both final models, test split
- `figures/comparison_confusion_test.png` — confusion matrices at dev-tuned thresholds
- `figures/calibration_test.png` — reliability diagrams, dev versus test
- `figures/grid_bilstm.png`, `figures/grid_bilstm_variants.png`, `figures/grid_bert.png`
- `figures/length_study.png`, `figures/test_dev_shift.png`, `figures/pipeline.png`
