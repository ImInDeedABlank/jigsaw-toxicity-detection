## 7. Related Work

### 7.1 Toxicity and hate speech as a labelling problem

Automated detection of toxic language is usually framed as supervised text classification in which the main difficulty lies in the labels rather than in the text. Waseem and Hovy [9] annotated a corpus of more than 16,000 tweets using criteria grounded in critical race theory and found that character n-grams with extra-linguistic features were effective predictors; they also noted that definitions of hate speech vary, which makes annotation itself uncertain. Davidson et al. [10] made the label problem explicit: using a crowd-sourced lexicon to collect candidate tweets, they separated hate speech from offensive language and neither, and found that racist and homophobic tweets are more likely to be labelled hate speech while sexist tweets tend to be labelled offensive, and that tweets without explicit hate keywords are harder to classify. Founta et al. [11] released a large crowdsourced collection of tweets using an incremental annotation protocol and a reduced robust label set. For the data used here, Wulczyn et al. [8] provide the underlying resource: over 100,000 human-labelled English Wikipedia talk-page comments, produced by combining crowdsourcing and machine learning, with a classifier as good as the aggregate of three crowd workers. The Jigsaw task [1] is built on that corpus. Together these works establish the scale of online toxicity and the fact that the target categories are subjective, partly overlapping and very unevenly represented.

### 7.2 Recurrent and convolutional baselines

Deep recurrent and convolutional models became the standard baselines. Badjatiya et al. [12] compared CNN and LSTM models over word and character embeddings with lexicon and n-gram baselines on a benchmark of 16,000 annotated tweets, and reported roughly 18 F1 points of improvement over character/word n-gram methods. The bidirectional LSTM [3] over pretrained GloVe vectors [4] in our T1 baseline descends from this line of work, and Kim's convolutional alternative [7] was the other common choice. On the Jigsaw data, van Aken et al. [2] compared shallow and deep models, built an ensemble that outperformed every individual model, and traced the remaining errors to missing paradigmatic context and inconsistent dataset labels. That finding predicts that per-label errors will not disappear with a better encoder alone, and it motivates measuring the rare labels individually rather than through one aggregate score.

### 7.3 Transformer fine-tuning

Devlin et al. [5] introduced BERT, which pretrains deep bidirectional representations on unlabelled text and then fine-tunes them with one additional output layer; it set new results on eleven natural-language-processing tasks. DistilBERT [6], the model used in T2, reduces BERT's size by 40% while retaining 97% of its language-understanding capability and running 60% faster. The question here is not whether a transformer is stronger on average — it generally is — but whether the advantage reaches the labels for which a recurrent model sees few positives. A reported aggregate gain does not answer this, because the same aggregate can come from the frequent labels alone.

### 7.4 Rare labels, imbalance and loss design

With threat at 0.33% and identity hate at 1.11% of the test split, the training signal for the rare columns is weak. King and Zeng [13] analysed this regime for logistic regression and showed that popular statistical procedures can sharply underestimate the probability of rare events, recommending corrections that change estimates of absolute and relative risk. Our per-label `pos_weight` is a deliberately simple neural analogue: positive examples of a rare class are up-weighted so that the class is not swamped by the many negatives. Focal loss [14] is the better-known alternative; it reshapes cross-entropy so that the loss assigned to well-classified examples is down-weighted, focusing training on hard examples, and was introduced precisely to counter extreme foreground-background imbalance. We did not use focal loss, for comparability with the planned protocol and because one weighting scheme applied identically to both models keeps the T1/T2 comparison clean. The experiment in Section 5.5 suggests that the more effective lever here is not the loss at all but the decision threshold.

### 7.5 Evaluation under imbalance and calibration

Rare labels also change which metrics should be trusted. Saito and Rehmsmeier [15] show that ROC plots can be deceptive on imbalanced data — high specificity is easy to reach when negatives dominate — whereas precision–recall curves better reflect future performance because they evaluate the fraction of true positives among positive predictions. We report ROC-AUC because it is the official Jigsaw metric [1] and allows comparison with prior work, but a mean of six column-wise ROC-AUCs can still hide a weak rare column, and macro-F1 is equally an average. We therefore report per-label AUC and macro-F1 and discuss threat and identity hate separately as well as in the mean. Calibration is a second issue. Guo et al. [16] found that modern neural networks are poorly calibrated and that temperature scaling, a one-parameter variant of Platt scaling, is a simple and surprisingly effective remedy. Here the decision thresholds are tuned on the development set and frozen for the test set although prevalence shifts: threat falls from 0.36% to 0.33% while identity hate rises from 0.75% to 1.11%. Thresholds tuned under one prevalence need not behave the same under another, so the dev-to-test gap in Section 5.8 must be read with that in mind rather than as pure model error.

### 7.6 Position of this work

The studies above supply the components of our experiment but not the comparison itself. Earlier work on this dataset often reports a single mean column-wise ROC-AUC [1], and the Jigsaw error analysis of van Aken et al. [2] predates BERT and compares only shallow, convolutional and recurrent models. We are not aware of a widely cited study that evaluates a fine-tuned DistilBERT against a BiLSTM + GloVe baseline under the same six-sigmoid head, on the official split, reporting per-label ROC-AUC and macro-F1 with explicit attention to threat and identity hate. We do not claim that transformers have never been applied to this data; the gap we address is the reporting format — a controlled, like-for-like per-label comparison on the same official test split — together with a length study and an explicit discussion of threshold and prevalence effects. Reporting the rare labels separately is the point: an averaged score can make two models look more similar, or more different, than they are on the classes that matter. Table 12 summarises the gap.

| Work | Same dataset | LSTM / RNN | Transformer (BERT) | Per-label focus on rare classes |
|---|---|---|---|---|
| Waseem and Hovy 2016 [9] | no | no | no | no |
| Davidson et al. 2017 [10] | no | no | no | partial (class-wise error analysis) |
| Wulczyn et al. 2017 [8] | yes (source data) | no | no | no |
| Badjatiya et al. 2017 [12] | no | yes | no | no |
| Founta et al. 2018 [11] | no | no | no | no |
| van Aken et al. 2018 [2] | yes | yes | no | partial |
| Devlin et al. 2019 [5] | no | no | yes | no |
| **This work** | **yes** | **yes** | **yes (DistilBERT)** | **yes (threat and identity_hate reported separately)** |

*Table 12. Gap summary, extended from the proposal's Table 5. The "per-label focus" column is marked "yes" only when a work reports model performance for the individual rare labels rather than one aggregate score. References [13]–[16] concern rare-event estimation, loss design, evaluation and calibration rather than dataset–model comparisons, so they are discussed in the text but do not appear as rows.*

## 8. Conclusion

This project asked a narrow, falsifiable question: on the same official split, under the same six-sigmoid head and the same threshold protocol, does a fine-tuned transformer detect the rare toxicity types more reliably than a BiLSTM with pretrained embeddings? The answer on the test split is yes for the ranking metrics and yes in a practically meaningful way for the rare labels: the transformer's per-label ROC-AUC is higher than the BiLSTM's on every label, and its macro-F1 is higher on four of six (equal on severe_toxic, slightly lower on obscene); the largest gap is on threat, the rarest label. The comparison also shows why the question needs per-label reporting: on the aggregate metrics the two models look closer than they do on the rare columns.

Three secondary findings are worth carrying forward. First, threshold tuning is the effective rare-label lever in this setup, while positive-class weighting is not — the weighting raises rare-label logits without recalibrating them, and macro-F1 at both operating points falls. Second, the transformer is flat across neighbouring learning rates and epoch counts, which is why a targeted grid that covers every axis is a better use of GPU budget than the full Cartesian product promised in the proposal. Third, the development-to-test drop is concentrated in precision, not recall, and is consistent with the known prevalence shift between the splits; it should be reported as a calibration and prior-shift phenomenon, not hidden by re-tuning thresholds on test.

The work has clear limits. Each architecture was run with a single seed, so we cannot put error bars on the model-to-model gap. DistilBERT was used instead of BERT-base for cost reasons. The optional 1D-CNN baseline was not built. Threshold selection on dev is itself a form of overfitting to a 15,930-row sample, and the two-to-four-point threshold differences between runs are a reminder of that. The natural next steps are seed-variance runs for the two final configurations, a focal-loss variant to test the alternative rare-label loss properly, temperature scaling or a prevalence-aware recalibration of the frozen thresholds, and a genuine held-out calibration split so that the test set can remain untouched until the very end.

## 9. References

[1] Jigsaw and Google, "Toxic Comment Classification Challenge," Kaggle, 2018. [Online]. Available: https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge

[2] B. van Aken, J. Risch, R. Krestel, and A. Löser, "Challenges for Toxic Comment Classification: An In-Depth Error Analysis," in *Proc. 2nd Workshop on Abusive Language Online (ALW2)*, Brussels, Belgium, 2018, pp. 33–42, doi: 10.18653/v1/W18-5105.

[3] S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997, doi: 10.1162/neco.1997.9.8.1735.

[4] J. Pennington, R. Socher, and C. D. Manning, "GloVe: Global Vectors for Word Representation," in *Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP)*, Doha, Qatar, 2014, pp. 1532–1543, doi: 10.3115/v1/D14-1162.

[5] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in *Proc. Conf. North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT)*, Minneapolis, MN, USA, 2019, pp. 4171–4186, doi: 10.18653/v1/N19-1423.

[6] V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a Distilled Version of BERT: Smaller, Faster, Cheaper and Lighter," in *Proc. NeurIPS Workshop on Energy Efficient Machine Learning and Cognitive Computing (EMC²)*, 2019. arXiv:1910.01108.

[7] Y. Kim, "Convolutional Neural Networks for Sentence Classification," in *Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP)*, Doha, Qatar, 2014, pp. 1746–1751, doi: 10.3115/v1/D14-1181.

[8] E. Wulczyn, N. Thain, and L. Dixon, "Ex Machina: Personal Attacks Seen at Scale," in *Proc. 26th Int. Conf. World Wide Web (WWW)*, Perth, Australia, 2017, pp. 1391–1399, doi: 10.1145/3038912.3052591.

[9] Z. Waseem and D. Hovy, "Hateful Symbols or Hateful People? Predictive Features for Hate Speech Detection on Twitter," in *Proc. NAACL Student Research Workshop*, San Diego, CA, USA, 2016, pp. 88–93, doi: 10.18653/v1/N16-2013.

[10] T. Davidson, D. Warmsley, M. Macy, and I. Weber, "Automated Hate Speech Detection and the Problem of Offensive Language," in *Proc. 11th Int. AAAI Conf. Web and Social Media (ICWSM)*, vol. 11, no. 1, 2017, pp. 512–515, doi: 10.1609/icwsm.v11i1.14955.

[11] A.-M. Founta, C. Djouvas, D. Chatzakou, I. Leontiadis, J. Blackburn, G. Stringhini, A. Vakali, M. Sirivianos, and N. Kourtellis, "Large Scale Crowdsourcing and Characterization of Twitter Abusive Behavior," in *Proc. 12th Int. AAAI Conf. Web and Social Media (ICWSM)*, vol. 12, no. 1, 2018, pp. 491–500, doi: 10.1609/icwsm.v12i1.14991.

[12] P. Badjatiya, S. Gupta, M. Gupta, and V. Varma, "Deep Learning for Hate Speech Detection in Tweets," in *Proc. 26th Int. Conf. World Wide Web Companion (WWW '17 Companion)*, Perth, Australia, 2017, pp. 759–760, doi: 10.1145/3041021.3054223.

[13] G. King and L. Zeng, "Logistic Regression in Rare Events Data," *Political Analysis*, vol. 9, no. 2, pp. 137–163, 2001, doi: 10.1093/oxfordjournals.pan.a004868.

[14] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal Loss for Dense Object Detection," in *Proc. IEEE Int. Conf. Computer Vision (ICCV)*, Venice, Italy, 2017, pp. 2999–3007, doi: 10.1109/ICCV.2017.324.

[15] T. Saito and A. Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets," *PLOS ONE*, vol. 10, no. 3, art. no. e0118432, 2015, doi: 10.1371/journal.pone.0118432.

[16] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," in *Proc. 34th Int. Conf. Machine Learning (ICML)*, PMLR vol. 70, 2017, pp. 1321–1330. [Online]. Available: https://proceedings.mlr.press/v70/guo17a.html

## 10. AI Usage Disclosure

The proposal disclosed that Claude (Anthropic) was used to help draft and format it, with the group taking responsibility for the content. That remains true, and this final report extends the disclosure to the work done since the proposal.

AI assistants were used for the following tasks: writing and refactoring the Python modules (data pipeline, models, training loop, evaluation, inference, plotting); designing and debugging the Modal experiment runner that executes the GPU runs; writing the table and figure generation scripts that turn the result files into the numbers and plots in this report; searching for and verifying the additional literature in Section 7, where every citation was checked against the publisher or an official preprint record; and drafting and editing the prose of this report. The final numbers were not generated by a language model: every value in Section 5 and in the appendices is read from the JSON artefacts produced by the training code, and a separate script regenerates the figures and the generated result tables (`results/FINAL_TABLES.md`) from those files; the hand-written report tables were independently audited against the same artefacts (`docs/report_audit.md`). The group reviewed the code, the experimental protocol, the results and the text, and takes full responsibility for the submission.

## Appendix A. Reproducibility

**Repository.** All code, result JSON files, figures, the inference notebook and this report are in the GitHub repository linked on the title page. The dataset and model checkpoints are not committed: the dataset is 130 MB of CSV plus parquet (checksums in `data/stats.json`) and the final DistilBERT checkpoint is 265 MB, so both are excluded by `.gitignore` and regenerated with the commands below.

**Layout.**

```
src/data.py            download, clean, dedup, stratified split, checksums
src/text.py            word tokenizer + vocabulary + GloVe matrix, HF tokenizer
src/models.py          BiLSTMTox (BiLSTM + GloVe) and BertTox (DistilBERT)
src/train.py           training loop, pos_weight, per-label threshold tuning, metrics
src/experiment.py      one dev-split run -> results/<run>.json + checkpoints/<run>.pt
src/final_eval.py      train, dev thresholds, single-shot test, artifacts + figures
src/inference.py       load a saved checkpoint and label new comments (no training)
scripts/modal_run.py   Modal packaging, targeted grid, final runs, plan/cost output
scripts/report_artifacts.py  every report figure and table from result files
scripts/score_checkpoint.py  score an existing checkpoint on dev/test (secondary runs)
scripts/error_analysis.py    qualitative false-positive/false-negative inspection
scripts/make_try_it_notebook.py  builds and executes notebooks/try_it.ipynb
scripts/make_pipeline_figure.py  the pipeline figure used in the report
scripts/fill_report_numbers.py   fills headline numbers from the final JSONs
scripts/assemble_report.py       stitches report sources + generated tables
scripts/build_report_docx.py     renders the assembled markdown into the Word report
```

**Data.** `python -m src.data` downloads the official CSVs (URLs and SHA-256 checksums are stored in `data/stats.json`), cleans them, builds the 90/10 stratified split and writes the three parquet files. The published splits used for every number in this report are frozen in `data/processed/` and checked against `EXPECTED_TEST_ROWS = 63,928` by the final evaluator, so a rebuilt split fails loudly instead of silently changing a result.

**Training.** The dev-split runs were executed with `modal run scripts/modal_run.py --mode grid` and, before that, individual `src.experiment.py` invocations. The final two models, their checkpoints and per-row probabilities are produced by:

```powershell
modal run scripts/modal_run.py --mode plan      # print the jobs and cost, runs nothing
modal run scripts/modal_run.py --mode finals    # final BiLSTM + final DistilBERT, one test score each
python -m modal volume get dl-data checkpoints/final_bert.pt checkpoints/ --force
python -m modal volume get dl-data checkpoints/final_bilstm.pt checkpoints/ --force
```

The Modal image pins the data volume, so the 400 MB GloVe file is downloaded once. The remaining targeted grid cells and the final runs together cost about three to four GPU-hours, roughly USD 3–4 at the A10/L4 list price of about USD 1 per GPU-hour; the whole project (including the earlier Colab runs and the reproducibility runs) stayed in single-digit dollars. The runner prints a cost estimate with `--mode plan` before any container starts.

**Report assets.** `python scripts/report_artifacts.py` regenerates every figure and the generated result tables (`results/FINAL_TABLES.md`) from `results/*.json` and `results/predictions/*.npz` without training or re-scoring anything; the report body tables are hand-written in the source and were independently audited against the same artefacts (`docs/report_audit.md`). `python scripts/fill_report_numbers.py` fills the headline numbers from the final result files, `python scripts/assemble_report.py` stitches the prose with the generated tables into `report/report_full.md`, and `python scripts/build_report_docx.py --source report/report_full.md` renders the Word report; the PDF is exported from it with `scripts/docx_to_pdf.ps1`. `python scripts/make_try_it_notebook.py --execute` regenerates and runs the demo notebook, and `scripts/error_analysis.py` regenerates the qualitative error files cited in Section 6.4.

**Model artefacts.** Each final checkpoint contains the best-on-dev state dict, the architecture configuration, the LSTM vocabulary (BiLSTM) or HF model name (DistilBERT), the label order, the maximum length, the dev-tuned thresholds and the dev and test metrics. Together with the frozen per-row probabilities this is enough to reproduce every number and figure without retraining; `src/inference.py` loads the checkpoint and labels new comments with the exact preprocessing used in training.

## Appendix B. Run inventory

