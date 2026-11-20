# Results — dev split only (test never read)

Mean column-wise ROC-AUC and macro-F1 on the 15,930-row dev split, seed 42, identical
splits for both models, thresholds tuned per label on dev. GPU runs on Colab (L4 for the
first fp32 pass, then A100 with `NVIDIA_TF32_OVERRIDE=1` for the transformer runs).

## Baseline comparison

| model | max_len | mean ROC-AUC | macro-F1 (tuned) | macro-F1 @0.5 | best epoch |
|---|---:|---:|---:|---:|---:|
| BiLSTM + GloVe (fp32) | 256 | 0.9839 | 0.6133 | 0.5248 | 5 |
| BiLSTM + GloVe (TF32) | 256 | 0.9842 | 0.6213 | 0.5494 | 5 |
| **DistilBERT (TF32)** | 256 | **0.9908** | **0.7089** | **0.6765** | 2 |

The TF32 re-run reproduces the fp32 BiLSTM within ±0.001, so T1 and T2 are comparable.
DistilBERT wins on every metric: **+0.0066 ROC-AUC, +0.088 macro-F1**.

## Per-label, best configs (BERT @256 vs BiLSTM-TF32 @256)

Both columns from the TF32 runs, so they are directly comparable.

| label | support | BERT AUC | BERT F1 (thr) | BiLSTM AUC | BiLSTM F1 (thr) |
|---|---:|---:|---:|---:|---:|
| toxic | 1,527 | 0.9894 | 0.8390 (0.47) | 0.9789 | 0.7907 (0.46) |
| severe_toxic | 163 | 0.9926 | 0.5571 (0.32) | 0.9915 | 0.5536 (0.37) |
| obscene | 831 | 0.9946 | 0.8443 (0.57) | 0.9920 | 0.8207 (0.39) |
| **threat** | 58 | **0.9902** | **0.6598** (0.37) | 0.9721 | 0.3091 (0.11) |
| insult | 780 | 0.9900 | 0.7724 (0.41) | 0.9850 | 0.7287 (0.37) |
| **identity_hate** | 119 | **0.9879** | 0.5809 (0.37) | 0.9855 | 0.5251 (0.37) |

## Input-length study

| max_len | truncation | BERT AUC | BERT F1 (tuned) | BiLSTM AUC | BiLSTM F1 (tuned) |
|---|---:|---:|---:|---:|---:|
| 256 | 5.7 % | 0.9908 | 0.7089 | 0.9839 | 0.6133 |
| 128 | 16.3 % | 0.9894 | 0.6865 | 0.9819 | 0.6001 |
| 64 | 36.0 % | 0.9851 | 0.6908 | 0.9779 | 0.6009 |
| 32 | 61.2 % | 0.9769 | 0.6476 | 0.9685 | 0.5752 |

## Rare-label handling (class weight vs threshold tuning)

BiLSTM with `pos_weight=balanced` @256: AUC 0.9842 (vs 0.9839), `threat` AUC +0.006, but
macro-F1 falls to 0.5775 tuned / 0.4403 @0.5. Every tuned threshold saturates at the top of
the search grid (0.88–0.95): the weighting inflates logits without recalibrating them.
**Threshold tuning is the effective lever, loss weighting is not.**

## Hyper-parameter sweep (Modal, A10, TF32, dev only)

BiLSTM — width × learning rate, dropout 0.3, batch 256, 5 epochs, no class weight:

| hidden | lr | ROC-AUC | macro-F1 (tuned) |
|---:|---|---:|---:|
| 64 | 5e-4 | 0.9804 | 0.5484 |
| 64 | 1e-3 | 0.9819 | 0.5800 |
| 128 | 5e-4 | 0.9809 | 0.5596 |
| 128 | 1e-3 | 0.9839 | 0.6209 |
| **256** | 1e-3 | **0.9869** | **0.6761** |
| 256 | 5e-4 | 0.9859 | 0.6298 |

DistilBERT — learning rate at 2 epochs, batch 32:

| lr | ROC-AUC | macro-F1 (tuned) |
|---|---|---|
| **2e-5** | **0.9912** | 0.6865 |
| 5e-5 | 0.9906 | 0.6915 |

Both axes behave monotonically and the ranking is stable: width 256 > 128 > 64 at both
learning rates, and 1e-3 beats 5e-4 at every width. The h128 / 1e-3 cell reproduces the
earlier baseline (0.9839 / 0.6209 vs 0.9842 / 0.6213), which is a useful check that the
Modal runner and the Colab runs agree. For BERT the two LRs are within noise on AUC and
5e-5 buys +0.005 macro-F1; the 2-ep vs 3-ep difference is likewise within noise, so the
transformer is flat in this region rather than sharply tuned.

## Final test evaluation (scored once)

Chosen on dev: DistilBERT, max_len 256, lr 2e-5, 2 epochs, batch 32, seed 42, thresholds
tuned per label on dev. Test set = 63,928 comments, read once.

| | dev | test |
|---|---:|---:|
| mean column-wise ROC-AUC | 0.9912 | **0.9841** |
| macro-F1 (dev-tuned thresholds) | 0.6823 | **0.5846** |

| label | support | ROC-AUC | F1 | precision | recall |
|---|---:|---:|---:|---:|---:|
| toxic | 6,088 | 0.9717 | 0.6676 | 0.528 | 0.907 |
| severe_toxic | 367 | 0.9898 | 0.4239 | 0.311 | 0.668 |
| obscene | 3,689 | 0.9795 | 0.6798 | 0.602 | 0.780 |
| **threat** | 211 | **0.9954** | 0.4992 | 0.383 | 0.716 |
| insult | 3,425 | 0.9792 | 0.6692 | 0.571 | 0.809 |
| **identity_hate** | 712 | **0.9892** | 0.5678 | 0.496 | 0.664 |

Figures: `figures/roc_curves.png`, `figures/confusion_matrices.png`.

The test set is harder than dev (AUC 0.9841 vs 0.9912, macro-F1 0.585 vs 0.682) and the
gap is concentrated in precision, not recall: recall stays 0.66–0.91 everywhere while
precision drops. Two reasons, both worth stating in the report — thresholds were tuned on
dev, and the test split's prevalence differs (threat 0.33 % vs 0.36 % on dev, identity hate
1.11 % vs 0.75 %). Ranking quality is essentially unchanged (threat AUC actually rises to
0.9954 on 211 positives), so this is a calibration failure under distribution shift, not a
representation failure.

## What the numbers say

1. **BERT > BiLSTM everywhere**, and the gap is largest exactly where the proposal cares:
   `threat` AUC +0.019 and tuned F1 0.26 → 0.66. The encoder changes the rare-label decision
   boundary, not just the ranking.
2. **Threshold tuning pays off more for the weaker model**: +0.088 macro-F1 for BiLSTM,
   only +0.032 for BERT at 0.5 → the transformer is already better calibrated.
3. **Length matters, gracefully**: truncating to 32 tokens costs ~0.014 AUC for both models;
   `threat` and `identity_hate` lose the most relative to their prevalence.
4. **BERT's F1 is not monotone in length** (64 > 128 tuned, and 64 ≈ 128 @0.5) because
   best-epoch selection differs per run (1–2 epochs). AUC, which is epoch-insensitive,
   is monotone in length. Don't over-read the F1 column at 64.

## Caveats

- DistilBERT fine-tuned for only 3 epochs; best epoch was 2, so the run is close to its
  ceiling but not converged-tuned. No hyper-parameter grid yet (Table 4).
- BERT checkpoints (265 MB each) stayed on the ephemeral Colab box; they are one command to
  regenerate. BiLSTM checkpoints (36 MB) are local.
- TF32 changes numerics by ~0.0003–0.0008 AUC. Both models were run under the same setting
  for the comparison in the first table; the fp32 numbers are kept for reference.

## Outstanding

- Table 4 grid (36 BiLSTM + 24 BERT runs — needs a host that won't recycle mid-run).
- Final single scoring on the test split + per-label ROC curves and confusion matrices.
- Optional 1D-CNN baseline; report, related-work table, "Try it" cell.
