> **Historical snapshot — 20 November 2026.** This audit describes the state of the
> project *before* the final experiments, report and artifacts were completed. It is
> kept for traceability: the gaps it lists (BiLSTM test score, saved final model,
> targeted grid, report, notebook, GitHub remote) have since been closed. For the
> current status read `README.md` and `report/report.md`.

# Progress Report

## Hate Speech and Toxicity Detection in Online Comments

**Course:** Deep Learning — 2026–2027, first semester  
**Section:** 9MA1 · **Group:** 5  
**Source proposal:** *Option 6 — Hate Speech and Toxicity Detection in Social Media* (`DL G5 Proposal.pdf`, 7 pages)  
**Snapshot:** 20 November 2026, 22:40 (Asia/Riyadh) · branch `master` @ `287037e`  
**Purpose:** state what has actually been built and measured against the proposal, and what still has to happen before submission.

---

## 0. Executive summary

The **implementation and the core experiments are largely done**; the **report — the main graded artefact — has not been started.** As of this snapshot:

- The full data pipeline is finished and verified against the proposal's Table 2: cleaning, deduplication, stratified 90/10 split, and a labelled test split that remains unscored except for one final DistilBERT run.
- Both promised architectures are implemented and trained: BiLSTM + GloVe (T1) and fine-tuned DistilBERT (T2), sharing one 6-sigmoid + BCE evaluation protocol.
- The baseline comparison, the four-point input-length study, and the class-weight-vs-threshold ablation are complete on dev.
- The **first and only test scoring** has been done (DistilBERT): mean column-wise ROC-AUC **0.9841**, macro-F1 **0.5846**.
- The **Table 4 grid is only ~14 % executed** (10 of 72 distinct cells), the **BiLSTM has never been scored on test**, the **final model was not saved**, and there is **no report, no notebook / "Try it" cell, no 1D-CNN, and no GitHub remote**.

**Indicative completion: ≈53 % of the full deliverable.** Excluding the report itself, roughly **two-thirds** of the implementation-and-experiments work is done. The weights in the scorecard below are my own estimate, not an official rubric; they are included so the gaps are visible rather than hidden in prose.

### 0.1 Scorecard

| Proposal area | Weight | Done | Weighted | Status |
|---|---:|---:|---:|---|
| §2 Data pipeline, splits, Table 2 | 10 % | 100 % | 10.0 | Done |
| §4 T1 — BiLSTM + GloVe (baseline, length, class weight) | 10 % | 100 % | 10.0 | Done |
| §4 T2 — fine-tuned DistilBERT (baseline, length) | 10 % | 100 % | 10.0 | Done |
| §4 Rare-label strategy (class weight + thresholds) | 10 % | 75 % | 7.5 | Mostly done |
| §5 Table 4 hyper-parameter grid | 15 % | 14 % | 2.1 | Mostly missing |
| §5 Input-length study 256→32 | 5 % | 100 % | 5.0 | Done |
| §5 Final single-shot test evaluation, both models | 10 % | 55 % | 5.5 | Half done |
| §5 Per-label ROC / confusion figures | 5 % | 60 % | 3.0 | BERT only |
| Final report (all sections, university template) | 20 % | 0 % | 0.0 | Not started |
| Notebook + "Try it" cell | 3 % | 0 % | 0.0 | Not started |
| §6 Related work extension / Table 5 | 2 % | 10 % | 0.2 | Proposal skeleton only |
| **Total** | **100 %** | | **≈ 53 %** | |

Sections 1, 3, 7 and 8 of the proposal are already written in the proposal itself and are folded into the report row; they are not separately weighted.

### 0.2 What this report is based on

Every claim below is traceable to the repository: `src/*.py` (six modules), `scripts/modal_run.py`, 21 result JSONs in `results/`, 5 BiLSTM checkpoints, 2 figures, and the frozen parquet splits. The audit also cross-checked the prose in `README.md`, `results/SUMMARY.md` and `results/SESSION_STATUS.md` against the artefacts; several of those statements are now stale, and they are listed in §10.

---

## 1. Proposal §1 — Project idea

**Status: implemented (100 %).**

The task is multi-label classification of one English comment into six independent yes/no toxicity labels — `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate` — with one comment allowed to carry several labels. This is exactly what the code trains: `LABELS` is the fixed label order (`src/data.py`), and both models emit six logits scored with `BCEWithLogitsLoss`, so the head answers six independent binary questions rather than one softmax over seven classes.

The "why flagged" requirement is met structurally: per-label probabilities and per-label thresholds mean a comment can be reported as `toxic + threat` without implying `insult`. The report still has to explain this design and show examples; the implementation itself is settled.

---

## 2. Proposal §2 — Dataset

**Status: complete (100 %), including the Table 2 verification the proposal asked for.**

The proposal asked for the public Jigsaw Toxic Comment Classification dataset (159,571 comments), removal of duplicates and empty comments, URL/IP tokenisation, URL truncation to a tuned maximum length, the official Kaggle split with a stratified 90/10 train/dev split, and the ~64,000-row labelled test set scored once.

What exists in the repository:

| Split | Rows | How it was produced |
|---|---:|---|
| Official train (raw) | 159,571 | Kaggle CSVs, re-hosted on Hugging Face with SHA-256 checksums |
| Train | 143,364 | 90 % of 159,294 after dropping 277 duplicate texts |
| Dev | 15,930 | 10 %, stratified on the `any_toxic` flag |
| Test | 63,928 | Labelled Kaggle test rows; 89,186 unlabelled rows (`-1`) dropped |

- Cleaning matches the proposal: URLs → `__url__`, IPs → `__ip__`, whitespace collapsed, empty and duplicate texts removed, case preserved for BERT (the LSTM path lowercases at tokenisation). `raw_text` is kept beside `text`.
- **Table 2 was reproduced, not assumed.** The measured raw counts match the proposal exactly — toxic 15,294 · obscene 8,449 · insult 7,877 · severe_toxic 1,595 · identity_hate 1,405 · threat 478 — and the small post-cleaning deltas are explained by the 277 removed duplicates. The comparison lives in `data/stats.json → table2`.
- The download is reproducible without a Kaggle account: exact URLs and checksums are recorded in `data/stats.json`.
- Test hygiene is weaker than the prose claims (see §5.5 and §10): the split is scored once, but every sweep run *opens* `test.parquet` before discarding it.

**Nothing outstanding on data**, beyond a one-line stats fix for 30 test comments that share cleaned text with train (noted only in a code comment today).

---

## 3. Proposal §3 — Challenge and experimental question

**Status: question defined and largely answered on dev; only half-answered on test (≈60 %).**

The proposal's question is precise:

> Does a fine-tuned transformer detect the rare toxicity types — threat and identity hate — more reliably than a BiLSTM with pretrained word embeddings, measured by per-label ROC-AUC and macro-F1 on the same official test set?

The dev evidence answers it in the affirmative: **DistilBERT beats the BiLSTM on both rare labels**, most dramatically on threat (tuned F1 **0.66 vs 0.26**; AUC **0.9902 vs 0.9709**, both from the fp32 baseline pair). The test evidence exists **only for DistilBERT** — the BiLSTM has never been scored on test — so the "same official test set" half of the comparison is still open. This is the single most important scientific gap in the project, and it is cheap to close because a BiLSTM checkpoint already exists.

The class-imbalance framing in the proposal is well supported by the measurements: threat is 0.3 % of comments and identity hate under 1 %, and the per-label results show exactly the failure mode the proposal predicted — the weaker model collapses on rare labels while ranking quality stays high.

---

## 4. Proposal §4 — Proposed deep-learning techniques

**Status: T1 and T2 complete; rare-label handling mostly complete; optional CNN missing (≈90 % of required, 0 % of optional).**

### 4.1 Table 3 architectures

| Proposal element | Implemented | Where |
|---|---|---|
| BiLSTM + GloVe, Embedding → BiLSTM → max + mean pooling → dropout → dense (6, sigmoid) | Yes | `src/models.py` (`BiLSTMTox`), `src/text.py` (GloVe matrix) |
| Fine-tuned BERT / DistilBERT, `[CLS]` → dropout → dense (6, sigmoid) | Yes, **DistilBERT** (`distilbert-base-uncased`, 66.4 M params) | `src/models.py` (`BertTox`) |
| Identical six-sigmoid output layer + binary cross-entropy | Yes, functionally identical | `src/models.py`, `src/train.py` |

Both paths use raw logits + `BCEWithLogitsLoss` and sigmoid only at inference, which is the numerically correct form. The proposal allows "BERT-base or DistilBERT"; the project chose DistilBERT for cost, and the report must say so explicitly rather than calling it "BERT".

One deviation from "identical head": the BiLSTM head consumes max+mean pooled features (2·hidden) while the transformer head consumes the `[CLS]` vector, so the first dense layer differs in input width. The labels, loss and output shape are identical — this is a detail to disclose, not a flaw.

### 4.2 Handling the rare labels

The proposal asked for two levers: a positive-class weight, and per-label decision thresholds tuned on dev instead of a fixed 0.5. Both exist:

- `--pos-weight {none,balanced}` implements `n_neg/n_pos` weights; the tuned values were `[9.45, 99.32, 17.88, 342.80, 19.27, 111.00]`.
- Per-label thresholds are searched on **dev only**, 0.05–0.95 step 0.01, maximising F1 per label (`src/train.py`), then reused unchanged at test time.

The experiment gave a clear, report-worthy answer: **threshold tuning is the effective lever, loss weighting is not.** With `pos_weight=balanced`, BiLSTM dev AUC barely moves (0.9839 → 0.9842) but macro-F1 *falls* (0.6133 → 0.5775 tuned), and every tuned threshold saturates at the top of the search grid (0.88–0.95). Class weighting is therefore **implemented but only run for the BiLSTM** — it has never been tried on DistilBERT, which is part of the missing grid in §5.

### 4.3 Optional technique 3 — 1D-CNN

**Not implemented.** There is no CNN of any kind in the repository; `grep -i cnn` matches only the README and SUMMARY lines that list it as outstanding. The proposal marks it optional ("if time allows"), so this is the lowest-priority technical gap, but the report template may reward a third comparison point.

---

## 5. Proposal §5 — Experimental setup and evaluation

**Status: partial (≈45 % of this section).** Infrastructure and metrics are solid; the grid and the two-model test comparison are not.

### 5.1 Environment

The proposal said Google Colab + PyTorch + Hugging Face + scikit-learn, fixed seeds, one GitHub repo. Reality:

- **Colab was used first**, then the heavy runs moved to **Modal (A10G)**. `scripts/modal_run.py` packages the project into a reusable image, mounts a persistent `dl-data` volume, and supports `--mode {plan,prep,smoke,single,grid,final}`; `--mode plan` estimates GPU-seconds without starting a container.
- PyTorch, transformers, scikit-learn, pandas, pyarrow and matplotlib are all in use; seeds are fixed (`set_seed`, cuDNN deterministic) and the same split files are reused by every run.
- **There is no GitHub remote.** `git remote -v` is empty; the repository is local only, which contradicts the proposal's "all code in one GitHub repository linked on the report's first page". This is a five-minute fix, but it is a promised deliverable.
- Modal replaces Colab because Colab sessions kept dying (documented in `results/SESSION_STATUS.md`). That is a defensible engineering decision, but it **must be disclosed in the report** as a deviation.

### 5.2 Performance measures

All four promised measures are implemented and reported:

| Measure | Status | Evidence |
|---|---|---|
| Mean column-wise ROC-AUC (official Kaggle metric) | Done for both models on dev; DistilBERT also on test | `results/*.json`, `SUMMARY.md` |
| Macro-F1 | Done, tuned and @0.5 | same |
| Per-label precision / recall | Done, dev + BERT test | `final_bert.json` |
| Per-label ROC curves and confusion matrices | **BERT test only** | `figures/roc_curves.png`, `figures/confusion_matrices.png` |

The two figures are real: ROC is a single axes with six overlaid per-label test curves whose AUCs match the JSON; the confusion figure is a 2×3 grid with per-panel threshold and support annotated. Neither figure names the model, compares the two architectures, or shows dev curves — that comparison is what the experimental question actually needs.

### 5.3 Table 4 hyper-parameter grid — the biggest execution gap

The proposal's Table 4 implies **72 cells**:

- BiLSTM: hidden {64,128,256} × dropout {0.2,0.3,0.5} × lr {1e-3,5e-4} × class weight {on,off} = 36.
- BERT: lr {2e-5,3e-5,5e-5} × epochs {2,3,4} × batch {16,32} × class weight {on,off} = 36.

What actually ran:

| Axis | Proposal values | Executed | Missing |
|---|---|---|---|
| BiLSTM hidden | 64 / 128 / 256 | all three | — |
| BiLSTM learning rate | 1e-3 / 5e-4 | both | — |
| BiLSTM dropout | 0.2 / 0.3 / 0.5 | **0.3 only** (frozen default) | 0.2, 0.5 |
| BiLSTM class weight | on / off | off (6 runs), on (1 run: h128) | on at h64/h256 |
| BERT learning rate | 2e-5 / 3e-5 / 5e-5 | 2e-5, 5e-5 | 3e-5 |
| BERT epochs | 2 / 3 / 4 | 2, 3 | 4 |
| BERT batch size | 16 / 32 | 32 (16 only in a 200-row smoke run) | 16 |
| BERT class weight | on / off | off only | on |
| **Distinct cells executed** | **72** | **10** (7 BiLSTM + 3 BERT) | **62** |

The gap is structural, not just missing runs: `bert_grid()` in `scripts/modal_run.py` currently returns **one** config (`bert_lr5e-5_ep2`), not the six the README advertises, and `dropout` is not a grid axis anywhere. So "the grid" is today a width × learning-rate probe plus two transformer learning rates.

Where the grid *did* finish, the signal is clean and usable in the report:

- BiLSTM: width 256 > 128 > 64 at both learning rates, and 1e-3 > 5e-4 at every width. Best cell h256 / lr 1e-3: **0.9869 ROC-AUC, 0.6761 macro-F1**.
- DistilBERT: 2e-5 vs 5e-5 is within noise on AUC (0.9912 vs 0.9906); 5e-5 buys +0.005 macro-F1. The transformer is **flat in this region**, which is itself a finding, and it weakens the case for burning GPU-hours on the full 36-cell BERT grid.

**Honest reading:** the grid is 14 % done. A targeted 8–10-run completion (dropout 0.2/0.5 at the best BiLSTM cell, class-weight on at h256, BERT 3e-5, epoch 4, batch 16, class-weight on) would cover every axis and support the "table of optimal parameters" the proposal promises. The full 72 is not necessary to write a defensible report.

### 5.4 Input-length study

**Complete (100 %).** All four lengths, both models, identical protocol:

| max_len | Truncated | BERT AUC | BERT F1 (tuned) | BiLSTM AUC | BiLSTM F1 (tuned) |
|---:|---:|---:|---:|---:|---:|
| 256 | 5.7 % | 0.9908 | 0.7089 | 0.9839 | 0.6133 |
| 128 | 16.3 % | 0.9894 | 0.6865 | 0.9819 | 0.6001 |
| 64 | 36.0 % | 0.9851 | 0.6908 | 0.9779 | 0.6009 |
| 32 | 61.2 % | 0.9769 | 0.6476 | 0.9685 | 0.5752 |

AUC degrades gracefully and monotonically with truncation for both models; BERT's tuned F1 is non-monotone at 64 because best-epoch selection differs per run, which the report should say rather than over-read. This is one of the strongest completed sections — it directly answers the report template's feature-selection experiment.

### 5.5 Final single-shot test evaluation

**Half done (55 %).** `src/final_eval.py` was written specifically for this: it reads only train/dev until the score phase, retrains the chosen config, tunes thresholds on dev, then scores test once behind an in-process latch, and writes figures.

What actually happened:

- **DistilBERT only.** max_len 256, lr 2e-5, 2 epochs, batch 32, seed 42, dev-tuned thresholds reused unchanged.
- Test set: **63,928 rows**, `test_rows` and first/last IDs recorded; `single_shot: true` in the config.
- Results: dev **0.9912 AUC / 0.6823 macro-F1** → test **0.9841 AUC / 0.5846 macro-F1** (0.5691 at fixed 0.5).

| Label | Test support | ROC-AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| toxic | 6,088 | 0.9717 | 0.6676 | 0.528 | 0.907 |
| severe_toxic | 367 | 0.9898 | 0.4239 | 0.311 | 0.668 |
| obscene | 3,689 | 0.9795 | 0.6798 | 0.602 | 0.780 |
| **threat** | 211 | **0.9954** | 0.4992 | 0.383 | 0.716 |
| insult | 3,425 | 0.9792 | 0.6692 | 0.571 | 0.809 |
| **identity_hate** | 712 | **0.9892** | 0.5678 | 0.496 | 0.664 |

The dev→test drop is concentrated in **precision, not recall** — recall stays 0.66–0.91 everywhere while precision falls. That is a calibration/distribution-shift story (thresholds tuned on dev; test prevalence differs — test vs dev: threat 0.33 % vs 0.36 %, identity hate 1.11 % vs 0.75 %), not a representation failure: threat AUC actually *rises* to 0.9954 on 211 positives. The report should present this honestly and **must not re-tune thresholds on test**.

Two process problems undercut the "single-shot" claim:

1. **No checkpoint is saved** by `final_eval.py` (no `torch.save` anywhere in it). The scored model exists only in the GPU process; reproducing the final number requires a full retrain. All five local checkpoints are BiLSTM — **zero BERT checkpoints** survive.
2. The latch is **process-local**. Re-running the CLI retrains from scratch and produces another test score with no append-only ledger or prediction hash, so "scored once" is a convention, not an auditable guarantee.

### 5.6 "Try it" cell

**Not done (0 %).** There is no notebook that labels new comments, and no CLI that loads a trained checkpoint and predicts. The only notebook in the repository (`colab-ssh/colab_ssh.ipynb`) bootstraps an SSH tunnel. `predict_probs()` exists in `src/train.py`, so the capability is one small script or notebook away — but today a demonstrator would have to retrain first, because no final model was saved.

---

## 6. Proposal §6 — Related work

**Status: proposal skeleton only (≈10 %).**

The proposal already positions three works — Wulczyn et al. 2017 (source data), van Aken et al. 2018 (the RNN/CNN comparison this project extends), Devlin et al. 2019 (BERT) — and states the gap: earlier work did not test a fine-tuned transformer on this split and often reported one averaged number that hides rare labels. The gap summary (Table 5) is drafted in the proposal with "to be extended with more papers in the final report".

The extension itself has not started: no additional papers, no final Table 5, no comparison of the project's numbers to published baselines. This is small in volume but important in the report's grading, and it is where the "so what" of the test results belongs.

---

## 7. Proposal §7 — References

**Status: proposal-level only (≈20 %).**

Eight references exist in the proposal and cover the dataset, the two model families, the embedding, the CNN baseline and the source paper. No bibliography for the final report has been assembled, and the new sources the report will need (class imbalance / thresholding, calibration under prior shift, DistilBERT) are not yet collected.

---

## 8. Proposal §8 — AI usage disclosure

**Status: proposal disclosure exists; report disclosure not updated (≈50 %).**

The proposal discloses help from Claude (Anthropic) for drafting and formatting, with all group members taking responsibility for the content. That is the right shape. The final report needs an updated version covering the work since the proposal: AI assistance was used for code scaffolding, experiment scripting, the Modal runner, and the results synthesis in this repository, and the disclosure should say so at the same level of specificity.

---

## 9. What has actually been produced (evidence)

### 9.1 Code

| Module | Size | Responsibility |
|---|---:|---|
| `src/data.py` | 27 KB | download, clean, dedup, stratified split, stats/checksums |
| `src/text.py` | 16 KB | word tokenizer/vocab, GloVe matrix, HF tokeniser |
| `src/models.py` | 12 KB | `BiLSTMTox`, `BertTox` |
| `src/train.py` | 23 KB | training loop, pos_weight, per-label threshold tuning, metrics |
| `src/experiment.py` | 22 KB | one sweep run → JSON + checkpoint |
| `src/final_eval.py` | 28 KB | retrain, dev thresholds, single test score, ROC/CM figures |
| `scripts/modal_run.py` | 14 KB | Modal image, data volume, plan/smoke/single/grid/final dispatch |

### 9.2 Runs and artefacts

- **21 result JSONs**: 12 BiLSTM (baseline fp32 + TF32 re-run, 3 length, pos-weight, 6 grid), 7 BERT (baseline, 3 length, 2 learning rates, 1 A10 probe — two of these are byte-identical), 1 final test, 1 smoke.
- **5 checkpoints** (`checkpoints/`): `bilstm_baseline`, `bilstm_len128/64/32`, `bilstm_posweight` — all hidden-128, ~36 MB each. **No BERT checkpoint**, no grid checkpoint.
- **2 figures**: `figures/roc_curves.png`, `figures/confusion_matrices.png` — both DistilBERT, test split.
- **Frozen data**: 3 parquet splits + `data/stats.json` (checksums + Table 2 comparison).
- **No report, no experiment notebook, no inference script, no CNN, no GitHub remote.**

### 9.3 Results worth keeping

1. **DistilBERT > BiLSTM on every metric**, and the gap is largest where the proposal cares: threat tuned F1 0.26 → 0.66, AUC +0.019; identity-hate AUC +0.002 but F1 +0.054.
2. **Threshold tuning beats class weighting**: +0.088 macro-F1 for BiLSTM at its best operating point, while `pos_weight` *lowered* F1 despite a tiny AUC gain.
3. **Length matters, gracefully**: 32 tokens costs ~0.014 AUC for both models; rare labels lose the most relative to prevalence.
4. **The transformer is flat across lr 2e-5 / 5e-5** at 2 epochs; the BiLSTM is monotone in width and learning rate, with h256 / 1e-3 the clear optimum.
5. **Test is harder than dev, and the gap is precision**: AUC 0.9841 vs 0.9912, macro-F1 0.5846 vs 0.6823, recall broadly preserved. The report must frame this as calibration shift, not model failure.

---

## 10. Documentation drift (claims that are now false or misleading)

This matters more than usual because the progress report is the group's own map of where it stands. Several documents no longer match the artefacts:

| Document | Claim | Reality |
|---|---|---|
| `README.md:10` | "test set still untouched" | DistilBERT test score 0.9841 exists in `results/final_bert.json` |
| `README.md:60-66` | "GloVe … not done", "no full training run", "no checkpoints", "grid … not done" | GloVe runs, 21 JSONs, 5 checkpoints, 10 grid cells exist |
| `README.md:81` | "grid (12 BiLSTM + 6 BERT configs)" | Code defines 6 + 1 |
| `results/SUMMARY.md:1` | "Results — dev split only (test never read)" | Its own final section reports test |
| `results/SUMMARY.md:119,127-129` | "No hyper-parameter grid yet", final scoring outstanding | Eight grid JSONs, final test and both figures shipped in `287037e` |
| `results/SESSION_STATUS.md:1,44-45` | BERT result lost on the ephemeral remote | `bert_baseline.json` + 3 length JSONs exist locally |
| `results/SESSION_STATUS.md:77-83` | five checkpoints MD5-verified | true, but they are the *only* checkpoints — no BERT |
| `requirements.txt` | unpinned floors | fine locally, weakens reproducibility claims |

`SUMMARY.md` is otherwise accurate on the numbers it reports; the staleness is in the status prose, not the tables. Fixing these documents is an hour of work and should happen **before** the report is written, so the report does not inherit the contradictions.

---

## 11. Remaining work, prioritised

### P0 — required for a defensible final report

| # | Task | Why | Effort |
|---|---|---|---|
| 1 | **Score the BiLSTM on test** (load `bilstm_baseline.pt`, or retrain h256/lr1e-3, then score once) | The experimental question is BERT *vs* BiLSTM on the same test set; today only one side exists | ~1 h code + 1 GPU run + 2 h tables/figures |
| 2 | **Save the final model** (checkpoint + thresholds + git SHA) and re-run final eval | Current final number is unreproducible; blocks "Try it" | ~30 min code + 25 min GPU |
| 3 | **Complete Table 4 on a targeted 8–10-run basis** (dropout 0.2/0.5 at best BiLSTM cell, cw-on at h256, BERT 3e-5, ep 4, batch 16, cw-on) | Proposal promises a grid and a table of optimal parameters; 10/72 is not describable as one | ~2–3 GPU-h, a few dollars on Modal |
| 4 | **Write the report** on the university template | The main graded artefact; 0 % today | 2–3 days |
| 5 | **Push the repository to GitHub** and link it on the first page | Explicit proposal promise; `git remote` is empty | 5 min |

### P1 — strengthens the report

| # | Task | Effort |
|---|---|---|
| 6 | Two-model comparison figures on test (ROC overlay, side-by-side confusion matrices) + dev-vs-test calibration plot | 2 h |
| 7 | Notebook with a real "Try it" cell over the saved checkpoint (5–10 example comments, including a clean one) | 3–4 h |
| 8 | Refresh `README.md`, `SUMMARY.md`; archive `SESSION_STATUS.md`; state "test opened by sweeps but never scored" accurately | 1 h |
| 9 | Extend related work to ~6–8 papers and finish Table 5 | 3–4 h |

### P2 — optional / polish

| # | Task | Effort |
|---|---|---|
| 10 | 1D-CNN third baseline (optional in the proposal) | 0.5–1 day |
| 11 | Seed-variance error bars for the two best configs | 3 runs × 2 models |
| 12 | Dropout axis fully swept (24 BiLSTM runs) if the report wants a heatmap | ~1 GPU-h |

---

## 12. Risks and decisions for the group

1. **The final model is unrecoverable without a retrain.** This should be fixed before any more experiments, because every subsequent figure depends on it.
2. **Calibration is the honest story for the test drop.** Do not "fix" it by tuning thresholds on test. The defensible options are: report both dev-tuned and 0.5 operating points (already done), discuss prior shift, and optionally recalibrate on a held-out slice of dev.
3. **Grid scope is a budget decision.** Full Table 4 is ~62 more runs and ~10–14 GPU-hours; the targeted completion is 8–10 runs and covers every axis. My recommendation is targeted, with the flat-BERT finding stated as the reason.
4. **`pos_weight` for DistilBERT is the one rare-label cell still untested.** It is cheap (one run) and directly relevant to the proposal's rare-label section.
5. **Disclose the Colab → Modal switch** in both method and AI-usage sections; it is a legitimate choice, but unexplained it looks like the proposal was ignored.
6. **Timeline.** With P0 only, a submittable report is realistic in ~4–5 working days. P1 adds ~1.5 days. P2 is optional and should not delay submission.

---

## 13. Bottom line

The project has a **working, reproducible experimental core**: data verified against the proposal's own Table 2, both promised architectures trained under one protocol, a complete length study, a clear rare-label finding, and the first single-shot test score. What it does **not** have is the breadth the proposal promised (grid, second test score, comparison figures) or the artefact that carries the grade (the report). The fastest path to a strong submission is: save the model, score the BiLSTM on test, finish the grid where it matters, fix the four stale documents, then write the report around the five findings in §9.3.

---

*Prepared 20 November 2026 from the state of `master` @ `287037e`. All numbers are from `results/*.json`; no test-set re-evaluation was performed for this report.*
