# Hate Speech and Toxicity Detection in Online Comments

Deep Learning — ARTI502, 2026–2027 first semester — Section 9MA1, Group 5.

Multi-label toxicity classification of Wikipedia talk-page comments from the
[Jigsaw Toxic Comment Classification](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge)
dataset. One comment is read once and flagged for any of six independent labels —
`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate` — so a
moderator gets both a decision and the reason for it. Two architectures are
compared under an identical six-sigmoid + binary-cross-entropy head:

| Model | Encoder |
|---|---|
| **T1** | BiLSTM over GloVe 6B.100d embeddings (max + mean pooling) |
| **T2** | fine-tuned DistilBERT (`distilbert-base-uncased`, `[CLS]` state) |

**Status: complete.** Both models are trained, tuned on the development split and
scored on the frozen test split (the DistilBERT configuration was regenerated once
as a reproducibility check; Section 5.6 of the report discloses it). The final models,
thresholds and per-row test probabilities are saved; a notebook and a CLI label new
comments without retraining. The written report is in [`report/`](report/).

## Results at a glance

Official test split: 63,928 comments, scored in one final run per model with per-label
thresholds tuned on dev (the single DistilBERT regeneration is disclosed in the report). Mean column-wise ROC-AUC is the official Jigsaw metric;
macro-F1 uses the dev-tuned thresholds.

| Model | Dev ROC-AUC | Dev macro-F1 | Test ROC-AUC | Test macro-F1 | Test macro-F1 @0.5 |
|---|---:|---:|---:|---:|---:|
| BiLSTM + GloVe (h256, lr 1e-3, 5 ep) | 0.9869 | 0.6761 | 0.9801 | 0.5675 | 0.5431 |
| DistilBERT (2 ep, lr 2e-5, batch 32) | 0.9912 | 0.6866 | 0.9845 | 0.5832 | 0.5635 |

The experimental question was whether the transformer detects the two rare labels
— **threat** and **identity hate** — more reliably than the BiLSTM. The answer is
yes on the ranking metric: DistilBERT has higher per-label ROC-AUC on all six labels,
and the practical gain is largest on threat (0.4888 F1 versus 0.4283). On
identity hate the ranking also improves (0.9906 versus 0.9852 AUC) and the regenerated
run gives DistilBERT a slightly higher F1 (0.5905 versus 0.5793), but this is the least
robust label: the first DistilBERT run scored 0.5678, below the BiLSTM, because the
dev-tuned threshold differed (0.18 versus 0.22). The report discusses that instead of
hiding it. Full per-label tables, the grid, the length study and the calibration
analysis are in [`results/FINAL_TABLES.md`](results/FINAL_TABLES.md), the figures in
[`figures/`](figures/), and the report in [`report/`](report/).

Three findings worth knowing before reading the numbers:

1. **Per-label threshold tuning is the rare-label lever, class weighting is not.**
   With `pos_weight = balanced` the BiLSTM's rare-label logits inflate but its
   macro-F1 falls (0.6213 → 0.5775 on dev) and every tuned threshold saturates at
   the top of the search grid.
2. **The transformer is flat across the tested learning rates.** 2e-5 and 5e-5
   differ by 0.0006 ROC-AUC on dev, which is why the grid was completed as a
   targeted design covering every axis (17 cells) instead of the full 72-cell
   Cartesian product.
3. **The dev-to-test drop is precision, not recall.** Recall stays 0.50–0.91 on
   every label while precision falls; the test split's prevalence differs from
   dev (identity hate 1.11% versus 0.75%), so those thresholds are operating at a
   different point of the precision-recall curve. The report treats this as
   calibration/prior shift, not as a representation failure, and nothing is
   re-tuned on test.

## Repository layout

```
src/data.py             download, clean, deduplicate, stratified 90/10 split, checksums
src/text.py             word tokenizer + vocabulary + GloVe matrix, HF tokenizer
src/models.py           BiLSTMTox and BertTox (the shared head lives here)
src/train.py            training loop, pos_weight, per-label threshold tuning, metrics
src/experiment.py       one dev-split run -> results/<run>.json + checkpoints/<run>.pt
src/final_eval.py       train, dev thresholds, single-shot test, checkpoint + probs + figures
src/inference.py        load a saved checkpoint and label new comments (no training)
scripts/modal_run.py    Modal image, targeted grid, final runs, plan/cost output
scripts/report_artifacts.py   every report figure and table from the result JSONs
scripts/score_checkpoint.py   score a saved checkpoint on dev/test (secondary runs)
scripts/error_analysis.py     qualitative false-positive / false-negative inspection
scripts/make_try_it_notebook.py   builds and executes notebooks/try_it.ipynb
scripts/make_pipeline_figure.py   the pipeline figure used in the report
scripts/fill_report_numbers.py    fills headline numbers from the final JSONs
scripts/assemble_report.py        stitches prose + generated tables into report_full.md
scripts/build_report_docx.py      renders the assembled markdown into the Word report
scripts/read_pdf_toc.py           reads heading pages for the pre-rendered TOC
scripts/scrub_pdf_label.py        removes Word's org label banner from the PDF
scripts/docx_to_pdf.ps1           full report export pipeline (DOCX + PDF)
notebooks/try_it.ipynb  the "Try it" demo with executed outputs
report/                 final report (Group5_Toxicity_Report.docx/.pdf, sources, metadata)
results/                one JSON per run + generated tables + frozen predictions
figures/                all report figures
docs/related_work.md    extended related work + verified references
```

## Data

Source: the [thesofakillers/jigsaw-toxic-comment-classification-challenge](https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge)
re-host, which includes `test_labels.csv` so the `-1 = unlabelled` convention is
preserved. Rebuild everything with:

```powershell
python -m src.data    # download, clean, split, write data/stats.json
```

| Split | Rows | Notes |
|---|---:|---|
| official train (raw) | 159,571 | 277 duplicate texts removed → 159,294 |
| train | 143,364 | 90%, stratified on the `any_toxic` flag |
| dev | 15,930 | 10%, same stratification |
| test | 63,928 | labelled Kaggle rows; 89,186 unlabelled rows dropped |

Measured label counts match the proposal's Table 2 exactly (toxic 15,294;
obscene 8,449; insult 7,877; severe_toxic 1,595; identity_hate 1,405; threat 478);
the small post-cleaning deltas come from the 277 deduplicated comments. Full
comparison in `data/stats.json → table2`. Cleaning replaces URLs with `__url__`
and IPs with `__ip__`, collapses whitespace, keeps case for BERT (the LSTM path
lowercases at tokenisation) and keeps `raw_text` beside `text`.

The 63,928-row test split is scored once per final model run, after training
and threshold tuning finish. The test set is not used for model selection, and no
threshold is ever tuned on it.

## Training and runs

The heavy runs execute on [Modal](https://modal.com) (one NVIDIA A10 per
container) because Colab sessions kept recycling mid-run; the data volume persists
between runs. See `scripts/modal_run.py`:

```powershell
python scripts/modal_run.py --mode plan      # print jobs + cost estimate, no GPU
modal run scripts/modal_run.py --mode prep   # cache data + GloVe on the volume (once)
modal run scripts/modal_run.py --mode grid   # the remaining Table-4 cells
modal run scripts/modal_run.py --mode finals # the two final single-shot runs
modal run scripts/modal_run.py --mode all    # grid, then finals
```

The runner pins the Python/CUDA/torch/transformers versions (see the image at the
top of the file), enables TF32, fixed seeds and deterministic cuDNN. The dev-split
hyper-parameter search, the input-length study and the rare-label ablation all ran
through the same `src/experiment.py` path; the final runs use `src/final_eval.py`,
which reads only train/dev until training and threshold tuning are finished.

## Final model artifacts

The final checkpoints are **not committed** (265 MB for DistilBERT, and Git is not
a model store). They are written to the Modal volume and fetched with:

```powershell
python -m modal volume get dl-data checkpoints/final_bert.pt checkpoints/ --force
python -m modal volume get dl-data checkpoints/final_bilstm.pt checkpoints/ --force
```

Each checkpoint is self-contained: best-on-dev state dict, architecture config,
LSTM vocabulary or Hugging Face model name, label order, `max_len`, dev-tuned
thresholds, and the dev/test metrics. `src/inference.py` rebuilds the model from
it and applies the exact training-time preprocessing.

## Try it

```powershell
python -m src.inference --checkpoint checkpoints/final_bert.pt `
    --text "This edit is stupid and so are you" `
    --text "Thanks for fixing the citation on this page"
```

or open [`notebooks/try_it.ipynb`](notebooks/try_it.ipynb), which loads both
checkpoints, labels a handful of example comments, shows the per-label
probabilities and explains the thresholds. The notebook is generated and executed
by `scripts/make_try_it_notebook.py --execute`, so the saved outputs are real.

## The report

The source is [`report/report.md`](report/report.md). Build it with:

```powershell
python scripts/report_artifacts.py     # regenerate figures + results/FINAL_TABLES.md
python scripts/fill_report_numbers.py  # fill headline numbers from the final JSONs
python scripts/assemble_report.py      # report.md + tail.md + run inventory
python scripts/build_report_docx.py --source report/report_full.md
pwsh scripts/docx_to_pdf.ps1           # DOCX -> PDF (uses the installed Word)
```

`report/metadata.json` holds the title page metadata (course, group members,
repository URL, date).

## Environment

```powershell
py -3.14 -m pip install -r requirements.txt
```

Versions are pinned to those used for the reported numbers. Local development is
CPU-only; training and the final test scoring ran on Modal's A10. The report's
Appendix A documents the exact commands, the cost (a few GPU-hours, roughly USD 3–4)
and the artifact inventory.

## AI usage

The group used AI assistants to help write and debug code, run the experiments,
generate the report figures/tables, verify the additional literature and draft the
report text. Every reported number is read from the JSON artefacts produced by the
training code and is regenerated by a script from those files, not typed by a
model. The group reviewed and takes responsibility for the submitted work. The
full disclosure is in the report (Section 10).
