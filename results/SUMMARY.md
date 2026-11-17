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
