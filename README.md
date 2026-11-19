# Hate Speech and Toxicity Detection in Online Comments

Deep Learning, 2026–2027 first semester — Section 9MA1, Group 5.

Multi-label toxicity classification of Wikipedia talk-page comments (Jigsaw Toxic Comment
Classification). Six binary labels — `toxic`, `severe_toxic`, `obscene`, `threat`,
`insult`, `identity_hate` — read by two architectures with an identical 6-sigmoid head:
BiLSTM + GloVe (T1) and fine-tuned BERT / DistilBERT (T2).

**Status: baselines done, test set still untouched.** Tasks 1–4 complete, task 5 answered
(threshold tuning beats class weighting), task 7 complete for both models. Task 6 (grid),
task 8 (single final scoring) and the report remain. All dev numbers are in
[results/SUMMARY.md](results/SUMMARY.md).

## Layout

```
src/data.py        preprocessing + stratified 90/10 split  (done)
src/models.py      BiLSTMTox, BertTox                      (done)
src/train.py       training loop, threshold tuning, metrics (done)
data/raw/          cached Kaggle CSVs (gitignored)
data/processed/    train/dev/test parquet  (gitignored)
data/stats.json    measured label statistics + Table 2 comparison
```

## Data

Source: [thesofakillers/jigsaw-toxic-comment-classification-challenge](https://huggingface.co/datasets/thesofakillers/jigsaw-toxic-comment-classification-challenge)
— the original Kaggle CSVs re-hosted on the Hugging Face Hub, including `test_labels.csv`,
so the `-1 = unlabelled` convention is preserved. Exact URLs and SHA-256 checksums are
recorded in `data/stats.json`, so the download is reproducible without a Kaggle account.

Rebuild everything:

```powershell
python -m src.data          # downloads, cleans, splits, writes stats
```

| split | rows | notes |
| --- | --- | --- |
| official train | 159,571 | 277 duplicate texts removed → 159,294 |
| train | 143,364 | 90 %, stratified on `any_toxic` |
| dev | 15,930 | 10 %, stratified on `any_toxic` |
| test | 63,928 | Kaggle test rows with released labels (89,186 unlabelled rows dropped) |

Measured label statistics match the proposal's Table 2; the raw counts match exactly
(toxic 15,294; obscene 8,449; insult 7,877; severe 1,595; identity hate 1,405; threat 478),
and the small deltas after cleaning come from the 277 deduplicated comments. Full
comparison in `data/stats.json → table2`.

Cleaning applied to both splits: drop empty and duplicate text, replace URLs with
`__url__` and IP addresses with `__ip__`, collapse whitespace, keep case (BERT needs it;
the LSTM path lowercases at tokenization). `raw_text` is preserved alongside `text`.

The test split is loaded by `load_splits()` for inspection only — it must be scored once,
at the end, for the final numbers.

## What is not done yet

- GloVe download and embedding initialisation; LSTM vocabulary and `max_length` tuning.
- Any full training run — no checkpoints yet, no numbers to report.
- Hyper-parameter grids (Table 4 of the proposal) and the score-vs-parameter plots.
- Input-length study (256 → 128 → 64 → 32 tokens).
- Class-weight comparison and the per-label threshold table on dev.
- Final test evaluation, per-label ROC / confusion-matrix figures.
- Optional 1D-CNN baseline; the "Try it" inference cell; the report itself.

## Running on Modal

`scripts/modal_run.py` runs `src/experiment.py` on a Modal L4. The Jigsaw parquet
splits and GloVe live in the `dl-data` volume (mounted at `/data`), so containers
start with the data already there.

```powershell
modal token new                                    # once, if not authenticated
$env:PYTHONIOENCODING = "utf-8"                    # cp1252 cannot encode Modal's output
python scripts/modal_run.py --mode plan            # no container, no cost
modal run scripts/modal_run.py --mode prep         # already done; cached, no need to re-run
modal run scripts/modal_run.py --mode smoke        # 1 config / 200 rows, sanity only
modal run scripts/modal_run.py --mode single --name bert_baseline_modal
modal run scripts/modal_run.py --mode grid         # 12 BiLSTM + 6 BERT configs
```

`--mode plan` is the default and never creates a container: it lists every config
and its estimated GPU-seconds. L4 is $0.000222/s ≈ $0.80/GPU-hour. The plan
currently extrapolates ≈5,300 GPU-s, so budget 1–1.5 GPU-hours (~$0.80–$1.20),
with ~30–40 min wall clock over 6 containers. `--mode smoke` is the cheap
end-to-end check to run before spending that.

`--mode prep` already ran once: the volume holds `train/dev/test.parquet` and
`glove.6B.100d.txt`. Re-running it is unnecessary, and `--force` would re-download.

Windows: `modal.exe` is at `%APPDATA%\Python\Python314\Scripts` and is not on
`PATH` — add it or call it by full path. Without `PYTHONIOENCODING=utf-8`,
Modal's output crashes the CLI under cp1252 before a run starts.

## Environment

```powershell
pip install -r requirements.txt
```

Local development is CPU-only; real training runs on Modal's L4.
