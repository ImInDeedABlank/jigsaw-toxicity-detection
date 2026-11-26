# Independent report audit — Group 5 toxicity project

**Auditor:** report-auditor (independent QA, task-2). **Mode:** verify only; no report or result file was modified.
**Date:** 2026-11-26, ~19:35 (Asia/Riyadh).

**Audit snapshot (SHA-256, first 16 hex):**

| File | sha256 (16) | size |
|---|---|---|
| `report/report_full.md` | `2c5fc3c1ce550c03` | 71,312 B |
| `report/report.md` | `375e483b5cc5a793` | 48,185 B |
| `report/tail.md` | `bbef92cfb71d8666` | 19,605 B |
| `README.md` | `df8c84768e65cea0` | 10,769 B |
| `results/SUMMARY.md` | `3cadcd88eaf1d9c5` | 4,733 B |
| `results/FINAL_TABLES.md` | `611955c84eb16f70` | 8,076 B |
| `report/Group5_Toxicity_Report.docx` | `c6325b37c6699422` | 958,222 B |
| `report/Group5_Toxicity_Report.pdf` | `9d5a6d032973c90e` | 1,508,676 B |

Note: `report/report.md`, `report/report_full.md`, `README.md`, `results/SUMMARY.md`, the DOCX and the PDF were rewritten at 19:17 during this audit (an earlier draft of the report said "per-label F1 is higher on every label"; that sentence has since been corrected in Sections 5.7 and 6.1). All findings below refer to the snapshot above.

**Method.** Every number was recomputed with Python from the frozen JSON/NPZ artefacts (`results/*.json`, `results/predictions/*.npz`) and `data/stats.json` / `data/processed/*.parquet`; the paper artefacts were inspected with python-docx and PyMuPDF. Checked with: 79 individual checks, **13 FAIL**, 66 PASS. Verdict: **FAIL (fixable)** — the numbers are almost entirely faithful to the JSONs, the DOCX/PDF are structurally complete (27 pages, TOC and all 9 figures/12 tables present), but one table cell is wrong, the Conclusion still contains a contradictory "all six labels" claim, and several README/consistency wordings need correcting before submission.

---

## 1. Numeric audit (JSON recomputation)

Legend: value = (BiLSTM / DistilBERT) unless stated.

| # | Check | Result | Evidence |
|---|---|---|---|
| N1 | Abstract headline test mean ROC-AUC 0.9845 vs 0.9801 | PASS | `final_bert.json:test_metrics.mean_roc_auc=0.9845361`; `final_bilstm.json=0.9801206` |
| N2 | Abstract test macro-F1 0.5832 vs 0.5675 | PASS | `0.5832107` / `0.5674879` (same files) |
| N3 | Abstract threat F1 0.4888 vs 0.4283 | PASS | `final_bert` threat f1 `0.4887984`; `final_bilstm` `0.4282828` |
| N4 | Abstract identity-hate F1 0.5905 / first run 0.5678 / BiLSTM 0.5793 | PASS | `0.5904523`, `final_bert_first_run` `0.5678271`, `0.5793011` |
| N5 | Abstract split sizes 143,364 / 15,930 / 63,928 | PASS | `final_*.json config.n_{train,dev,test}`; `data/processed/*.parquet` shapes |
| N6 | §5.1 TF32-vs-fp32 BiLSTM dev AUC within 0.0003 | PASS | `0.9841651 − 0.9838781 = 0.0002870` (`bilstm_baseline_tf32` vs `bilstm_baseline`) |
| N7 | §5.1 BERT-vs-BiLSTM dev gap 0.0066 AUC / 0.088 F1 | PASS | `0.9907677−0.9841651=0.0066027`; `0.7089161−0.6213142=0.0876022` |
| N8 | Table 4, all five dev-baseline rows (AUC/F1/F1@0.5/best epoch) | PASS | `bilstm_baseline` 0.9839/0.6133/0.5248/ep5; `_tf32` 0.9842/0.6213/0.5494/ep5; `bilstm_h256_lr1e-3` 0.9869/0.6761/0.5949/ep4; `bert_baseline` 0.9908/0.7089/0.6765/ep2; `bert_lr2e-5_ep2` 0.9912/0.6865/0.6129/ep1 — all match JSONs |
| N9 | Table 5, per-label dev AUC/F1/threshold (6 labels × 2 models) | PASS | `bilstm_baseline_tf32.json` and `bert_baseline.json` reproduce every cell, e.g. threat 0.9721/0.3091 (thr 0.11) vs 0.9902/0.6598 (thr 0.37) |
| N10 | §5.2 deltas: identity +0.0024 AUC, +0.0558 F1; threat F1 "more than doubling" | PASS | `0.9879−0.9855=0.0024`; `0.5809−0.5251=0.0558`; 0.3091×2=0.6182 < 0.6598 |
| N11 | Table 6, all 17 grid rows (dev AUC/F1) | PASS | Recomputed from `bert_*` / `bilstm_*` JSONs: 17/17 match at 4 dp |
| N12 | §5.3 flatness ranges (lr 0.9906–0.9912, epochs 0.9908–0.9912, batch 0.9909 vs 0.9912; dropout 0.9856–0.9869 and F1 0.6355/0.6761/0.6552) | PASS | exact values: lr runs 0.9911985/0.9910981/0.9905697; epochs 0.9911985/0.9907677/0.9911703; bs16 0.9908688; dropout 0.9862576/0.9869232/0.9855565 with F1 0.6354588/0.6761010/0.6552355 |
| N13 | Table 8, row "BiLSTM h256, lr 1e-3, on", F1 @0.5 = **0.5560** | **FAIL** | JSON gives **0.4523185** (`results/bilstm_h256_lr1e-3_cw.json → dev_metrics_at_0.5.macro_f1`); `results/SUMMARY.md:77` and `scripts/fill_report_numbers.py:91-95` (`BILSTM_H256_CW_F1_05`) both use **0.4523**. The 0.5560 value appears nowhere in `results/*.json`. Present also in `report/Group5_Toxicity_Report.docx` (Table 8) and PDF page 13 |
| N14 | Table 8 remaining cells (AUC / F1@0.5 / tuned F1 / thresholds) | PASS | h128 off 0.9842/0.5494/0.6213 (thr .46/.37/.39/.11/.37/.37); h128 on 0.9842/0.4403/0.5775 (thr .88/.95/.88/.95/.93/.95); h256 off 0.9869/0.5949/0.6761; h256 on 0.9857/–/0.6109 (thr .89/.95/.92/.95/.95/.95) — all match JSONs except the 0.5560 cell above |
| N15 | §5.5 text numbers (+0.0719 and +0.0812 threshold-tuning gains, 0.6213→0.5775, 0.5494→0.4403) | PASS | `0.6213−0.5494=0.0719`; `0.6761−0.5949=0.0812`; exact values match |
| N16 | Table 9 final dev/test AUC, macro-F1, macro-F1@0.5 | PASS | BiLSTM 0.9869/0.6761/0.9801/0.5675/0.5431; BERT 0.9912/0.6866/0.9845/0.5832/0.5635 — matches `final_*.json` |
| N17 | §5.6 reproducibility deltas "0.0004 AUC / 0.0014 F1" | PASS | `0.9845361−0.9841429=0.0003932`; `0.5832107−0.5845747=−0.0013639` |
| N18 | §5.6 first-run date (20 Nov), A10 variants, identity thresholds 0.18 vs 0.22 | PASS | `final_bert_first_run.created_at=2026-11-20T18:39:48Z`, gpu `NVIDIA A10G`; `final_bert` gpu `NVIDIA A10`; thresholds identity 0.18 vs 0.22 |
| N19 | Table 10, 6 labels × 2 models × (AUC, F1, P/R) = 48 values | PASS | e.g. obscene BiLSTM P/R 0.578207/0.802657; BERT 0.556981/0.824072; all 48 match JSON at 4 dp |
| N20 | Table 10 mean/macro row and support sum (14,492) | PASS | means 0.9801206/0.5674879 vs 0.9845361/0.5832107; sum of supports = 14,492 |
| N21 | §5.7 per-label wording (AUC higher on all six; F1 higher on four, equal severe, −0.0075 obscene) | PASS | AUC all six positive (`min +0.000854` severe); F1: +0.0192 toxic, +0.000029 severe, **−0.007492 obscene**, +0.0605 threat, +0.0109 insult, +0.0112 identity |
| N22 | Table 11 h128 baseline test row (0.9749/0.5239/0.4680/0.2459/0.5418) and h256/BERT rows | PASS | `bilstm_baseline_test.json` metrics: 0.9748859/0.5239047, @0.5 0.4680432, threat 0.2459397, identity 0.5417827; final rows match |
| N23 | "About three quarters" of the BiLSTM→BERT macro-F1 gap is recovered by tuning | PASS | `(0.5674879−0.5239047)/(0.5832107−0.5239047)=0.7349` ≈ three quarters |
| N24 | §6.1 headline deltas +0.0044 AUC / +0.0157 F1 / +0.0605 threat | PASS | 0.0044155 / 0.0157228 / 0.0605155 |
| N25 | §8 Conclusion: "per-label ROC-AUC **and F1** are higher … on every label" | **FAIL** | False for F1: obscene 0.6647 (BERT) < 0.6722 (BiLSTM); severe_toxic is 0.4061 for both (BERT +0.000029 unrounded). It directly contradicts the corrected §5.7/§6.1 ("higher on four… lower on obscene"). Present in `report_full.md:373`, `report.md:373`, DOCX/PDF page 22 (conclusion) |
| N26 | Table 2 label distribution | **FAIL (one row)** | All 42 counts/shares match `data/stats.json`/parquet recomputation except the raw "clean" share: report `89.84%`, computed `143,346/159,571 = 89.8321% → 89.83%` (`report_full.md:63`). All other rows correct (e.g. raw toxic 15,294 = 9.58%, dev identity 119 = 0.75%, test identity 712 = 1.11%) |
| N27 | Table 1 split construction (159,571 / 159,294 / 143,364 / 15,930 / 63,978 / 63,928) | PASS | `data/stats.json cleaning_report` and parquet shapes match exactly |
| N28 | §3.4 `pos_weight` vector [9.45, 99.32, 17.88, 342.80, 19.27, 111.00], "threat ×343" | PASS | train parquet → `[9.445464, 99.324703, 17.883562, 342.798561, 19.269193, 111.003125]`; 342.80 ≈ 343 |
| N29 | §3.2 vocab 85,016 / 61,749 GloVe / 72.6%; h128 8.59 M params; §3.3 66.37 M params | PASS | `final_bilstm.config.glove` 85016/61749/0.726369; `bilstm_baseline.n_params=8,588,134`; `final_bert.n_params=66,367,494` |
| N30 | §4.4/§5.4 truncation rates 5.7/16.3/36.0/61.2% | PASS | `token_stats.train_frac_truncated` 0.05703 / 0.16337 / 0.35956 / 0.6119 in the length runs |
| N31 | Table 7 length study, all 8 rows | PASS | BiLSTM 0.9839/0.6133, 0.9819/0.6001, 0.9779/0.6009, 0.9685/0.5752; BERT 0.9908/0.7089, 0.9894/0.6865, 0.9851/0.6908, 0.9769/0.6476 — all match JSONs |
| N32 | §5.4 loses 0.0154 (BiLSTM) / 0.0139 (BERT) AUC from 256→32 tokens | PASS (rounding note) | unrounded: 0.0153466 / 0.0138729. Report's 0.0154 equals 0.9839−0.9685 from the rounded table cells; 0.0153 from the raw JSONs. Same wording in `SUMMARY.md:67` |
| N33 | §5.8 reliability claim: test top bin predicts ≈0.95, observed ≈0.80; dev near diagonal | PASS | recomputed 10-bin reliabilities from `results/predictions/final_bert.npz`: test top bin mean_p 0.9608, frac_pos 0.8057; dev top bin 0.9648/0.9551 |
| N34 | §2.2 "30 cleaned test texts (0.05%) equal a training comment" | PASS | recomputed exact-match overlap train vs test = **30** (`30/63,928 = 0.0469%`) |

---

## 2. Consistency / claim audit

| # | Check | Result | Evidence |
|---|---|---|---|
| C1 | "test split scored once per model" vs disclosed regeneration run | **FAIL** | `report_full.md:3`, `:19`, `:23` (Figure 1 caption), `:241`, `:248` (Table 9 caption) all say "once per model"/"exactly once per final model"; the same report discloses two DistilBERT test scorings at `:140` (honest note) and `:320` (§6.5), and two JSONs exist (`final_bert.json`, `final_bert_first_run.json`, both `test_metrics`, `test_rows=63,928`). Wording should be "once per final model run; the DistilBERT configuration was regenerated once" or similar |
| C2 | Table 10 caption "Support sums exceed the number of comments because labels overlap" | **FAIL** | support sum = 14,492 < 63,928 test comments (sum exceeds only the 6,241 positive comments, `data/stats.json counts.test.any_toxic`). `report_full.md:268`; DOCX and PDF page 15 |
| C3 | §5.7 "The frequent labels improve too, but by less" | **FAIL** | Contradicts the same paragraph: obscene (frequent) F1 falls 0.6722 → 0.6647 (−0.0075). `report_full.md:256` |
| C4 | §10/Appendix A: "a separate script regenerates the report tables" / "`report_artifacts.py` regenerates every figure and every table in this report" | **FAIL (overstated)** | `report_artifacts.py` generates `results/FINAL_TABLES.md` (grid, length, final, baselines, inventory); the report body tables are hand-written in `report/report.md`, and `scripts/assemble_report.py:34-50` only appends the Appendix B inventory. Tables 1–5, 8 and 12 have no generated counterpart; the wrong Table 8 cell is the direct evidence. `report_full.md:417`, `:457` |
| C5 | Citations [1]–[16]: every used reference is listed and every listed reference is used | PASS | 16/16 present in text and in §9; no [17]+ and no orphan entries |
| C6 | Figures 1–9 and Tables 1–12 present, numbered, in ascending order | PASS | Figure captions in order (PDF pages 4, 11, 11, 12, 13, 14, 15, 16, 17); tables 1–12 in order. Minor: Figures 4/6/7/8 and Tables 1/3/12 are only captioned, never cross-referenced by number in prose |
| C7 | Markdown tables structurally valid (header/separator/row column counts) | PASS | 0 malformed tables in `report_full.md` |
| C8 | Markdown image paths resolve relative to the markdown file | **FAIL (minor)** | All 9 links use `figures/<name>.png`, but the figures live at repo-root `figures/` and there is no `report/figures/`. `report/report_full.md:23,203,205,207,224,252,270,272,280` → `report/figures/*.png` do not exist (they do resolve from the repo root, which is how the DOCX builder loads them). The `.md` source therefore renders with broken images on GitHub/any viewer |
| C9 | §4.1 "PyTorch (CUDA 12.6 build) … used throughout" | **FAIL (minor)** | 10 dev-run JSONs record `python 3.13.16`, `torch 2.14.1+cu130`, `transformers 5.22.1`, GPU L4/A100-SXM4 and Colab `/content/glove` paths: `bilstm_baseline`, `bilstm_baseline_tf32`, `bilstm_posweight`, `bert_baseline`, `bert_len128/32/64`, `bilstm_len128/32/64`. Only the final runs (and the 11-20/11-26 grid cells, which record no env) use the pinned python 3.14.2 / cu126 / transformers 5.23.0 stack. Claim at `report_full.md:97` |
| C10 | `report_full.md` is exactly `report.md` + `tail.md` (+ generated inventory) | PASS | prefix matches `report.md`; `tail.md` content is a substring; Appendix B table identical to `FINAL_TABLES.md` inventory (29/29 rows) |
| C11 | No leftover `{{TOKEN}}`/PLACEHOLDER markers | PASS | none in report sources, README, SUMMARY, FINAL_TABLES |
| C12 | DOCX/PDF prose mirrors `report_full.md` | PASS | DOCX paragraph text matches all prose (7 apparent misses are list-number/blockquote formatting only); PDF text matches DOCX |
| C13 | Title-page metadata (course, term, section, six members, repo URL, date) | PASS | `report/metadata.json`; PDF page 1 shows all fields and `https://github.com/ImInDeedABlank/jigsaw-toxicity-detection` |

---

## 3. README / SUMMARY audit

| # | Check | Result | Evidence |
|---|---|---|---|
| R1 | README headline table = final JSONs = report Table 9 | PASS | `README.md:31-32`: BiLSTM 0.9869/0.6761/0.9801/0.5675/0.5431, BERT 0.9912/0.6866/0.9845/0.5832/0.5635 |
| R2 | SUMMARY headline table and per-label table = JSONs = report Table 10 | PASS | `SUMMARY.md:20-21,32-37` all 4-dp values match; identity 0.5905 vs 0.5793 |
| R3 | README/SUMMARY identity-hate and "four labels / equal severe / lower obscene" statement | PASS | corrected wording at `README.md:38-41`, `SUMMARY.md:23-28` matches JSONs |
| R4 | README "largest on threat (0.4888 **macro-F1** versus 0.4283)" | **FAIL** | 0.4888/0.4283 are per-label threat F1 values, not macro-F1 (macro-F1 is 0.5832/0.5675). `README.md:37` |
| R5 | README "Recall stays 0.66–0.91 on every label" | **FAIL** | Test recalls range 0.5024–0.9074: BiLSTM threat 0.5024, identity 0.6053; BERT threat 0.5687, identity 0.6601 (`final_*.json test_metrics.per_label[*].recall`). `README.md:56` |
| R6 | SUMMARY dev-baseline, length-study and rare-label-ablation tables = JSONs | PASS | values match; ablation h256/cw `F1 @0.5 = 0.4523` is correct in `SUMMARY.md:77` (unlike report Table 8) |
| R7 | README/SUMMARY "scored once" wording vs their own regeneration disclosure | **FAIL (minor)** | `README.md:25,116` and `SUMMARY.md:12` say scored once, while `README.md:17-19` and `SUMMARY.md:13-16` disclose the regenerated DistilBERT test scoring — same defect as C1 in two more files |
| R8 | README/SUMMARY split/label counts and run counts | PASS | 159,571/159,294/143,364/15,930/63,928; label counts 15,294/1,595/8,449/478/7,877/1,405; "17 cells" vs 10+7 executed |
| R9 | `results/FINAL_TABLES.md` per-label final tables = JSONs | PASS | all 12 final per-label rows + means match `final_*.json` (including thresholds) |

---

## 4. Reproducibility / Appendix A audit

| # | Check | Result | Evidence |
|---|---|---|---|
| A1 | Every script named in Appendix A exists | PASS | `src/{data,text,models,train,experiment,final_eval,inference}.py`; `scripts/{modal_run,report_artifacts,score_checkpoint,error_analysis,make_try_it_notebook,make_pipeline_figure,fill_report_numbers,assemble_report,build_report_docx}.py`; `scripts/docx_to_pdf.ps1` — all present |
| A2 | Data/checkpoint/notebook paths named exist | PASS | `data/stats.json`, `data/processed/{train,dev,test}.parquet`, `checkpoints/final_bert.pt` (265,506,679 B), `checkpoints/final_bilstm.pt` (36,440,727 B), `notebooks/try_it.ipynb` |
| A3 | `--mode plan|prep|grid|finals|all` are valid Modal modes | PASS | `scripts/modal_run.py:457-459` choices include these; `@app.local_entrypoint()` present at line 408 |
| A4 | Appendix A command "`--mode single`" is runnable | **FAIL** | `scripts/modal_run.py` choices are `("plan","prep","smoke-final","grid","final","finals","all")`; `single` was removed (exists only in the older commit `f528157`, renamed to `final`/`smoke-final`). `report_full.md:446` |
| A5 | Modal volume name and fetch command | PASS | `modal_run.py:64` `"dl-data"`; script prints the same `python -m modal volume get dl-data … --force` form used in Appendix A/README |
| A6 | Report-build commands valid (`report_artifacts`, `fill_report_numbers`, `assemble_report`, `build_report_docx --source`, `docx_to_pdf.ps1`) | PASS | all scripts accept these arguments (`build_report_docx.py:522`, `make_try_it_notebook.py:229`) |
| A7 | `EXPECTED_TEST_ROWS = 63,928` asserted by final evaluator | PASS | `src/final_eval.py:91,730-733` |
| A8 | In-process second test-scoring call raises | PASS | `src/final_eval.py:96-97,281-296` (`_score_test_once`, hard latch) |
| A9 | Final evaluator reads only train/dev until training+tuning finish | PASS | `src/final_eval.py:3-8,205-212`; test parquet read only after dev thresholds frozen |
| A10 | Claimed artefacts present and complete | PASS | final checkpoints include thresholds/config/metrics; `results/predictions/final_{bilstm,bert}.npz` contain `dev_probs` (15,930,6), `test_probs` (63,928,6), ids, labels |
| A11 | Dataset checksums / frozen splits documented | PASS | `data/stats.json source.files[].sha256` for train/test/test_labels; processed parquets frozen (row counts verified) |
| A12 | Dataset and checkpoints excluded by `.gitignore` | PASS | `.gitignore` ignores `data/raw/`, `data/processed/`, `checkpoints/`, `*.pt`, and (correctly) `results/error_analysis_*.md` |
| A13 | `make_try_it_notebook.py --execute` supported | PASS | `scripts/make_try_it_notebook.py:229-235` |

---

## 5. Deliverable audit (DOCX/PDF)

| # | Check | Result | Evidence |
|---|---|---|---|
| D1 | PDF page count 27 | PASS | PyMuPDF `page_count = 27` |
| D2 | PDF TOC page numbers match actual heading pages | PASS | 46/46 entries; independent search of every heading in the PDF gives the printed page (e.g. Abstract 3, §5.6 14, §8 22, Appendix B 25) |
| D3 | DOCX TOC page numbers match PDF actual pages | PASS | 46 DOCX TOC entries vs PDF headings: 0 mismatches |
| D4 | Figures 1–9 present in PDF (and non-empty) | PASS | 9 embedded images on pages 4, 11(×2), 12, 13, 14, 15, 16, 17; all captions "Figure 1." … "Figure 9." found |
| D5 | Figures 1–9 present in DOCX | PASS | 9 inline shapes, non-zero dimensions; all nine captions present |
| D6 | Tables 1–12 present in PDF | PASS | all twelve "Table N." captions found in the rendered PDF |
| D7 | All tables present in DOCX | PASS | 14 tables = title-page member table + 12 report tables + Appendix B inventory; captions present |
| D8 | DOCX/PDF faithfully mirror the report source (note the inherited Table 8 defect) | PASS | DOCX text matches `report_full.md` prose; Table 8 and the Conclusion in DOCX/PDF carry the same defects counted in N13/N25 |
| D9 | Appendix B inventory equals the generated `results/FINAL_TABLES.md` table | PASS | 29/29 rows identical |
| D10 | Structure/reference integrity inside the PDF (all section headings, figures before references, no empty pages) | PASS | inspected pages 1–27; no blank page, references after conclusion |

---

## 6. Not counted as failures (rounding / ambiguity notes)

1. **Length-study delta rounding.** Unrounded BiLSTM 256→32 AUC delta = 0.0153466 → 0.0153; the report/SUMMARY quote 0.0154 (consistent with subtracting the rounded table values 0.9839−0.9685). A 0.0001 display-level artifact, not a data error.
2. **Table 4 vs Table 9 DistilBERT dev macro-F1.** Table 4 shows 0.6865 (grid run `bert_lr2e-5_ep2.json = 0.686488`); Table 9/Appendix B show 0.6866 (`final_bert.json = 0.686646`). These are two separate runs of the same configuration; both are correctly quoted, but the report does not say so explicitly.
3. **"Equal on severe_toxic".** At 4 dp both models are 0.4061, but the unrounded BERT value is 0.000029 higher — the "equal" wording is acceptable.
4. **§5.3 "within 0.0004 / 0.0006".** Exact ranges are 0.000431 (epochs) and 0.000629 (lr); the prose is consistent with the 4-dp table values quoted alongside.
5. **Cost estimates** (10–14 GPU-hours for 72 cells, USD 3–4, "three to four GPU-hours") are planning numbers, not results; from `modal_run.py`'s own estimates they are in the right range and are not verifiable from result files.
6. **Anecdotes** ("one DistilBERT run lost five minutes before writing its file", error-analysis qualitative patterns) are not represented in any JSON/NPZ artefact and were treated as unverifiable narrative rather than checked.

---

## 7. Conclusion

The JSON artefacts, tables 4/6/9/10/11, abstract and Section 6 numbers are accurate. The **must-fix** items are: the Table 8 h256/class-weight `F1 @0.5` cell (**0.5560 → 0.4523**, also in DOCX/PDF), and the stale Conclusion sentence claiming F1 is higher "on every label" (obscene is 0.0075 lower; severe_toxic ties) which contradicts §5.7/§6.1 — this one sentence also appears in the submitted DOCX/PDF. The remaining failures are wording/consistency defects (README recall range, README macro-F1 mislabel, Table 10 caption, `--mode single`, "generated tables" overstatement, "used throughout" environment claim, broken `.md` image links, raw-clean share 89.84 vs 89.83, and "scored once" vs the disclosed regeneration). Rebuild the DOCX/PDF after fixing so all three artefacts stay in sync.

---

# Fix verification (round 2)

**Round-2 task:** team task `task-3`. Re-run **only** the round-1 failures against the current files and verify the rebuilt paper artefacts. **This section supersedes the must-fix list in §7; all 13 round-1 failures are now closed.**

**Round-2 snapshot** (2026-11-26 19:26, SHA-256 first 16 hex; all sources and both paper artefacts were rebuilt at 19:25:54–19:26:34, i.e. after the round-1 snapshot):

| File | sha256 (16) | size |
|---|---|---|
| `report/report_full.md` | `99c062fcb9c360a6` | 72,350 B |
| `report/report.md` | `a6a9e1618d1485b7` | 48,789 B |
| `report/tail.md` | `ca18692ff51083fc` | 20,039 B |
| `README.md` | `9bfe6f969aec93cd` | 10,835 B |
| `results/SUMMARY.md` | `434a9a694af87fc8` | 4,753 B |
| `report/Group5_Toxicity_Report.docx` | `3fe8ec4c2a654cad` | 958,580 B |
| `report/Group5_Toxicity_Report.pdf` | `de9ddeae30dd5217` | 1,510,759 B |

## 8.1 Re-verification of the 13 round-1 failures — 13/13 PASS

| # | Round-1 failure | Result | Current evidence (spot-checked value) |
|---|---|---|---|
| N13 | Table 8 h256/class-weight `F1 @0.5` was 0.5560 (should be 0.4523) | **PASS** | `report_full.md:235` now `0.4523`; JSON `results/bilstm_h256_lr1e-3_cw.json → dev_metrics_at_0.5.macro_f1 = 0.4523185`; string `0.5560` absent from report/DOCX/PDF; DOCX Table 8 h256/on row = `['BiLSTM h256, lr 1e-3','on','0.9857','0.4523','0.6109', ...]`; PDF carries 0.4523 (p.14) and no 0.5560. Other three Table 8 rows unchanged and still match their JSONs |
| N25 | Conclusion claimed per-label F1 higher "on every label" | **PASS** | `report_full.md:375` now: "per-label ROC-AUC is higher … on every label, and its macro-F1 is higher on four of six (equal on severe_toxic, slightly lower on obscene)"; recomputed F1 deltas: toxic +0.019194, severe +0.000029, obscene **−0.007492**, threat +0.060516, insult +0.010939, identity +0.011151; the old "ROC-AUC and F1 … on every label" string is absent from PDF/DOCX |
| N26 | Table 2 raw-clean share 89.84% (should be 89.83%) | **PASS** | `report_full.md:63` now `89.83%`; recomputed `(159,571−16,225)/159,571 = 143,346/159,571 = 89.8321%` |
| C1 | "scored once per model" contradicted the disclosed regeneration | **PASS** | Report now uses "scored once per final model run" ×3 (`:19`, Figure 1 caption `:23`, `:241`); abstract `:3` adds "one final scoring per model run; the single DistilBERT regeneration is disclosed in Section 5.6"; 0 occurrences of "once per model"/"scored exactly once per final model"; disclosure at `:140`/`:322` intact |
| C2 | Table 10 caption said support sums exceed "the number of comments" | **PASS** | `report_full.md:268` now "Support sums exceed the number of positively labelled comments (6,241) because labels overlap"; 6,241 = `data/stats.json → counts.test.any_toxic`; sum of supports still 14,492 < 63,928 comments; same caption in DOCX/PDF |
| C3 | §5.7 "The frequent labels improve too, but by less" contradicted obscene | **PASS** | `report_full.md:256` now "The frequent labels improve little or not at all — toxic and insult improve, severe_toxic ties and obscene falls slightly"; consistent with the F1 deltas above |
| C4 | "regenerates every table" overstatement | **PASS** | `report_full.md:419`/`:459` now state only figures + `results/FINAL_TABLES.md` are regenerated, and that "the hand-written report tables were independently audited against the same artefacts (`docs/report_audit.md`)". Residual wording note: `assemble_report.py` inserts the Appendix B inventory from that file, so "generated tables" in the assembly sentence is loose but no longer an overstatement about the body tables |
| C8 | 9 markdown image links were broken relative to the .md file | **PASS** | All 9 links in `report_full.md` (and `report.md`) now `../figures/<name>.png`; `os.path.exists("report/../figures/…")` is True for all 9 |
| C9 | §4.1 claimed CUDA 12.6 stack "used throughout" | **PASS** | `report_full.md:97` now "The Colab runs used a PyTorch CUDA 13.0 build and `transformers` 5.22; the Modal runs used the pinned CUDA 12.6 build and `transformers` 5.23" — matches JSON env fields: 10 Colab-era dev runs `torch 2.14.1+cu130` / `transformers 5.22.1`; `final_bert`/`final_bilstm` `cu126` / `5.23.0` |
| R4 | README labelled threat 0.4888 as "macro-F1" | **PASS** | `README.md:37` now "0.4888 F1 versus 0.4283"; the string "0.4888 macro-F1" is absent |
| R5 | README "Recall stays 0.66–0.91 on every label" | **PASS** | `README.md:56` now "Recall stays 0.50–0.91"; recomputed test recall range across both models = **0.5024** (BiLSTM threat) – **0.9074** (BERT toxic) |
| R7 | README/SUMMARY "scored once" wording vs regeneration | **PASS** | `README.md:26` "scored in one final run per model … (the single DistilBERT regeneration is disclosed in the report)"; `README.md:116` "scored once per final model run"; `SUMMARY.md:13` "scored once per final model run. A regeneration run of the DistilBERT configuration…" — each is internally consistent with its own disclosure |
| A4 | Appendix A named the removed `--mode single` | **PASS** | `report_full.md:448` now "individual `src.experiment.py` invocations"; `src/experiment.py` exists; `--mode single` absent from the report |

## 8.2 Rebuilt DOCX/PDF sync — 6/6 PASS

| # | Sync check | Result | Evidence |
|---|---|---|---|
| S1 | PDF page count (27 expected) | **PASS** | PyMuPDF `page_count = 27` |
| S2 | TOC page numbers match actual heading pages | **PASS** | PDF TOC 46/46 entries match the actual heading pages; rebuilt DOCX TOC has 46 entries with **0** mismatches against PDF pages |
| S3 | All 9 figures present | **PASS** | PDF: 9 embedded images (`sum(get_images) = 9`) and captions "Figure 1." … "Figure 9."; DOCX: 9 inline shapes and all 9 captions |
| S4 | All 12 tables present | **PASS** | PDF: all "Table 1." … "Table 12." captions found; DOCX: 14 tables = title-page member table + 12 report tables + Appendix B inventory |
| S5 | Table 8 defect absent from paper artefacts | **PASS** | `0.5560` absent from both DOCX and PDF; DOCX Table 8 h256/on `F1 @0.5 = 0.4523`; PDF shows 0.4523 (p.14) |
| S6 | Conclusion defect absent from paper artefacts | **PASS** | DOCX and PDF both read "…the transformer's per-label ROC-AUC is higher than the BiLSTM's on every label, and its macro-F1 is higher on four of six (equal on severe_toxic, slightly lower on obscene)…" (PDF p.22); the old "ROC-AUC and F1 … on every label" text is absent from both |

## 8.3 Round-2 result

**Checks run: 19** (13 re-verification + 6 DOCX/PDF sync) · **FAIL: 0** · **PASS: 19**.

All 13 round-1 failures are closed and the rebuilt DOCX/PDF are in sync with `report/report_full.md`. The audit verdict for the current snapshot is **PASS**; the only notes remaining are the non-failure rounding/ambiguity items in §6 (length-delta 0.0153/0.0154 display rounding; Table 4 vs Table 9 quoting two separate DistilBERT runs at 0.6865/0.6866; "equal on severe_toxic" at 4 dp), none of which requires a change.
