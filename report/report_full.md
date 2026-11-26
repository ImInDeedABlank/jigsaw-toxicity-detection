## Abstract

Online moderators need both a decision and an explanation: a comment that threatens violence needs faster action than one that is merely rude. This project treats toxicity detection as multi-label classification of one Wikipedia talk-page comment into six independent labels — `toxic`, `severe_toxic`, `obscene`, `threat`, `insult` and `identity_hate` — and compares two architectures under an identical six-sigmoid output layer trained with binary cross-entropy: a BiLSTM over pretrained GloVe embeddings (T1) and a fine-tuned DistilBERT (T2). The prediction target is deliberately made the *encoder comparison*, not the loss or the head. Using the official Jigsaw split (143,364 training comments, 15,930 development comments, 63,928 labelled test comments), we reproduce the dataset statistics promised in the proposal, run a targeted hyper-parameter search that covers every axis of the planned Table 4, and evaluate the frozen models on the test split with per-label thresholds tuned on the development split (one final scoring per model run; the single DistilBERT regeneration is disclosed in Section 5.6). DistilBERT outperforms the BiLSTM on the test split on both headline metrics (mean column-wise ROC-AUC 0.9845 versus 0.9801; macro-F1 0.5832 versus 0.5675), and its per-label ROC-AUC is higher on all six labels. The clearest practical gain is on threat, the rarest label: 0.4888 F1 versus 0.4283. Identity hate is nearly tied and the least robust result: its F1 leads in the regenerated run (0.5905 versus 0.5793) but trailed in the first run, because the dev-tuned threshold is sensitive to small probability differences; we report both rather than pick the flattering run. The final models, thresholds and per-row test probabilities are saved as artefacts, and an inference notebook labels new comments without retraining. We also report the uncomfortable part honestly: the development-to-test gap is concentrated in precision, which we attribute to threshold and prevalence shift rather than to a representation failure, and we never tune anything on the test split.

## 1. Introduction

Wikipedia talk pages are a high-volume, public record of disagreement, and they are also one of the few places where toxic behaviour has been annotated at scale [8]. A moderation system for this data cannot answer a single "is this toxic?" question. It has to answer six partly overlapping questions at once, because the appropriate response depends on which ones are positive: an insult may be hidden with a warning, a credible threat has to be escalated, and a comment that attacks people for their religion or origin may violate a different policy than a comment that uses profanity.

The project follows Option 6 of the course brief ("Hate Speech and Toxicity Detection in Social Media") and the question the group proposed: *does a fine-tuned transformer detect the rare toxicity types — threat and identity hate — more reliably than a BiLSTM with pretrained word embeddings, measured by per-label ROC-AUC and macro-F1 on the same official test set?* The question is deliberately comparative. It does not ask whether a transformer can be trained on this data; it asks whether the extra capacity and pretraining reach the labels where a recurrent model sees only a few hundred positive examples.

**Contributions.** This report and the accompanying repository make five contributions:

1. A verified data pipeline: cleaning, deduplication and a stratified 90/10 train/dev split of the official Kaggle training set, with the measured label counts compared against the proposal's own Table 2, plus a frozen labelled test split.
2. Two implemented architectures with an identical output contract: BiLSTM + GloVe and fine-tuned DistilBERT, both emitting six logits scored with BCEWithLogitsLoss, sharing the label order, the data pipeline, the threshold search and the metric code.
3. A completed targeted hyper-parameter search: the planned Table 4 has 72 cells, and we execute 17 distinct cells that cover every planned axis rather than 72 cells at random. The grid measured, among other things, that the transformer is flat across the neighbouring learning rates — a result that justified not spending GPU time on the full Cartesian product.
4. A rare-label study with a clear finding: per-label decision-threshold tuning on dev helps both models, and positive-class weighting in the loss does not — it inflates rare-label logits without recalibrating them, so macro-F1 falls even where AUC rises slightly.
5. A reproducible final-evaluation protocol and artefacts: train once, tune thresholds on dev, score test once, save checkpoint and per-row probabilities, and demonstrate the model on new comments without retraining.

**Deviations from the proposal, disclosed rather than hidden.** The proposal named Google Colab as the environment. Colab sessions were repeatedly recycled mid-run, so the heavy experiments were moved to Modal (an ephemeral-GPU cloud with a persistent data volume); the switch and its cost are documented in Appendix A. The proposal allowed "BERT-base or DistilBERT"; we fine-tuned DistilBERT for cost reasons and refer to it by name throughout, never as "BERT". The optional 1D-CNN third baseline [7] was not implemented. Finally, an early sweep helper opened the test parquet file to build its dataset object even though it never scored it; before any model was scored we replaced the final protocol with a version that reads only train/dev until training is finished. The test split is therefore scored once per final model run, and all threshold tuning used dev only.

**Structure.** Section 2 describes the dataset and pipeline, Section 3 the two models and the rare-label machinery, and Section 4 the experimental setup. Section 5 reports the dev results (grid, length study, class-weight ablation) and the single-shot test results for both models. Section 6 interprets them, including the calibration story, and states the limitations. Section 7 places the work in the literature, Section 8 concludes, Section 9 lists references, and Section 10 is the AI-usage disclosure required by the report template. Appendix A documents reproducibility and Appendix B lists every experiment that was run. Figure 1 summarises the whole protocol.

![Figure 1. The experiment pipeline. Model selection and per-label threshold tuning happen entirely on the development split; the frozen test split is opened only after training and threshold tuning finish, and it is scored once per final model run.](../figures/pipeline.png)


## 2. Dataset

### 2.1 Source and task definition

The data is the Jigsaw Toxic Comment Classification dataset [1], 159,571 English comments from Wikipedia talk pages, each annotated by crowd workers on six binary toxicity labels. The labels are not mutually exclusive: a comment can be `toxic` and `insult` and `obscene` at the same time, and roughly 90% of comments carry no label at all. The task is therefore six independent binary decisions, not one seven-way classification. The annotations originate from the Wikipedia personal-attack corpus of Wulczyn et al. [8].

The official Kaggle distribution separates 153,164 test comments, of which only 63,978 have released labels; the remaining 89,186 rows carry the value `-1` for every label and must be dropped for evaluation. We keep the official split so that the test numbers can be compared with earlier work on the same data [2].

### 2.2 Cleaning, deduplication and splits

The preprocessing follows the proposal. URLs are replaced by the token `__url__` and IP addresses by `__ip__`, whitespace is collapsed, empty comments are dropped, exact duplicate cleaned texts are removed (keeping the first occurrence), and case is preserved because the transformer tokenizer needs it while the LSTM path lowercases at tokenization time. The raw text is kept beside the cleaned text so that every number can be traced back to the original comment. Table 1 lists the resulting row counts for every step.

| Step | Rows |
|---|---:|
| Official training comments (raw) | 159,571 |
| After removing 277 duplicate texts | 159,294 |
| Train (90%, stratified on the `any_toxic` flag) | 143,364 |
| Development (10%, stratified on the same flag) | 15,930 |
| Official test comments with released labels (raw) | 63,978 |
| After removing 50 duplicate texts | 63,928 |

*Table 1. Split construction. The 90/10 split is stratified on "this comment has at least one toxic label", so the rare-label prevalence is preserved in both halves. Exact row counts and file checksums are recorded in `data/stats.json`.*

The cleaning also removes 50 duplicate texts from the test split. One further detail is worth stating because it slightly weakens the independence of train and test: 30 cleaned test texts (0.05%) are exactly equal to a training comment. They remain in the test split because removing them after the official split was frozen would change the official evaluation set; their influence on any metric here is far below the reported precision (0.0005 of the test set).

### 2.3 Measured label distribution

The proposal promised to confirm the label distribution in the notebook rather than copy it. Table 2 shows the measured counts. The raw counts match the proposal's Table 2 exactly; the small differences in the *training* column come from removing the 277 duplicate comments. Because labels overlap, the shares do not sum to 100%.

| Label | Raw train count | Raw share | Train split count | Dev count | Dev share | Test count | Test share |
|---|---:|---:|---:|---:|---:|---:|---:|
| toxic | 15,294 | 9.58% | 13,725 | 1,527 | 9.58% | 6,088 | 9.52% |
| severe_toxic | 1,595 | 1.00% | 1,429 | 163 | 1.02% | 367 | 0.57% |
| obscene | 8,449 | 5.29% | 7,592 | 831 | 5.22% | 3,689 | 5.77% |
| threat | 478 | 0.30% | 417 | 58 | 0.36% | 211 | 0.33% |
| insult | 7,877 | 4.94% | 7,073 | 780 | 4.90% | 3,425 | 5.36% |
| identity_hate | 1,405 | 0.88% | 1,280 | 119 | 0.75% | 712 | 1.11% |
| clean (no label) | 143,346 | 89.83% | 128,801 | 14,312 | 89.84% | 57,687 | 90.24% |

*Table 2. Label distribution measured from the frozen parquet splits. The raw training counts reproduce the proposal's Table 2 exactly. Threat and identity hate are the two rare labels (0.30% and 0.88% of the raw training set); the test split is not only larger but differently balanced, with identity hate at 1.11% versus 0.75% on dev — the origin of the calibration discussion in Section 6.*

The prevalence differences between dev and test are small in absolute terms but large in relative terms for the rarest classes. Threat is 0.36% of dev and 0.33% of test; identity hate is 0.75% of dev and 1.11% of test, a 48% relative increase. A threshold tuned on dev to trade precision for recall on identity hate will sit at a different point of the test precision-recall curve for that reason alone. Section 5 returns to this.

## 3. Methods

### 3.1 A shared head, so that the comparison isolates the encoder

Both models end in the same decision rule: a dropout layer followed by one linear layer with six outputs and no softmax. During training the six logits are compared with the six binary targets through `BCEWithLogitsLoss`, independently per label. This is the correct formulation of a multi-label problem: a softmax over seven classes would force the labels to compete, and a sigmoid on each logit treats them as six independent yes/no questions. The shared head is the design decision that makes the experiment mean something — a test-set difference cannot be attributed to a different loss, a different threshold rule or a different output shape.

The only deviation from "identical head" is the input width of the first dense layer: the BiLSTM consumes a pooled feature vector of width 2·hidden, the transformer consumes the 768-dimensional `[CLS]` state. The label order, loss, output activation and threshold procedure are identical.

### 3.2 T1 — BiLSTM with pretrained GloVe embeddings

The first model is the pre-transformer standard for this dataset [2]. Each lowercased token is mapped through an embedding matrix initialized from GloVe 6B.100d [4]; the matrix is fine-tuned during training. A single bidirectional LSTM [3] (one layer, hidden/2 units per direction) reads the sequence in both directions. Because there is no `[CLS]` token, the sequence is summarized by concatenating masked max-pooling and masked mean-pooling over the real tokens, which gives a 2·hidden feature vector; a dropout layer (0.3 in the baseline) and a linear layer then produce the six logits.

The vocabulary is built from the training split only, with minimum frequency 2 and a maximum size of 200,000. It contains 85,016 tokens, of which 61,749 (72.6%) have a GloVe vector; the rest are initialized from a seeded normal distribution. The baseline width is hidden = 128 (8.59 M parameters); the grid also trains widths 64 and 256. Training uses AdamW without weight decay, learning rate 1e-3 or 5e-4, batch size 256 and five epochs, keeping the best-on-dev state.

### 3.3 T2 — fine-tuned DistilBERT

The second model is a fine-tuned DistilBERT [6] (`distilbert-base-uncased`, 66.37 M parameters), which keeps 97% of BERT's language-understanding ability at 40% of the size and is 60% faster than BERT-base. Comments are tokenized with the checkpoint's own WordPiece tokenizer to at most 256 sub-word tokens. The transformer encodes the comment; the first token's final hidden state plays the role of the `[CLS]` representation, and the shared dropout-plus-linear head produces the six logits. All transformer weights are fine-tuned. The baseline uses AdamW with learning rate 2e-5, weight decay 0.01, gradient clipping at 1.0, batch size 32 and two epochs, again keeping the best-on-dev state; the grid also varies the learning rate (3e-5, 5e-5), the epoch budget (3, 4) and the batch size (16).

### 3.4 Handling the rare labels

Two mechanisms from the proposal are implemented and compared. The first is a positive-class weight in the loss: `pos_weight` for label `l` is `n_neg(l) / n_pos(l)`, the standard BCE analogue of up-weighting rare positives. For this dataset the weights are `[9.45, 99.32, 17.88, 342.80, 19.27, 111.00]` for `[toxic, severe_toxic, obscene, threat, insult, identity_hate]`; threat is up-weighted by a factor of 343.

The second mechanism is per-label decision-threshold tuning on the development split. A single 0.5 threshold is a poor decision rule for a label that appears in 0.3% of comments; instead, for each label independently we search thresholds from 0.05 to 0.95 in steps of 0.01 on dev, choose the threshold that maximizes that label's F1 on dev, and freeze all six thresholds before the test split is scored. The tuned values are saved with the model (Section 4.5) and reused unchanged at test time. Neither mechanism looks at the test labels, and no threshold is ever tuned on test.

## 4. Experimental setup

### 4.1 Environment and hardware

The original T1 baseline was trained on Google Colab (NVIDIA L4, 23 GB). Colab sessions were repeatedly recycled in the middle of long runs — one DistilBERT run was lost five minutes before it would have written its result file — so the remaining experiments were moved to Modal, running one NVIDIA A10 (24 GB) per container with the project packaged as a container image and the data on a persistent volume. This is a deviation from the environment named in the proposal and is disclosed in Appendix A together with its cost; it is not a change of method. The Colab runs used a PyTorch CUDA 13.0 build and `transformers` 5.22; the Modal runs used the pinned CUDA 12.6 build and `transformers` 5.23. Scikit-learn, pandas, pyarrow and matplotlib are used throughout. TF32 is enabled for the A10 runs, and runs are fp32 otherwise. Seeds are fixed (42) and cuDNN is set to deterministic mode.

### 4.2 Metrics

Four measures are reported, all computed on the same code path:

* **Mean column-wise ROC-AUC**, the official Jigsaw metric [1], so the numbers can be compared with prior work;
* **Macro-F1**, in which every label counts equally, so the rare labels cannot hide behind the frequent ones; reported at the dev-tuned thresholds and at a fixed 0.5;
* **Per-label ROC-AUC, precision and recall**, which answer the experimental question label by label;
* **Per-label confusion matrices** at the dev-tuned thresholds, and reliability diagrams for the calibration discussion.

Macro-F1 is computed with the standard convention that F1 is 0 when a label's precision and recall are both 0, so the weak rare-label columns cannot be rescued by averaging. ROC-AUC is threshold-free, which makes it the fairer comparison when the two models' thresholds differ; macro-F1 is the metric that reflects the actual decision a moderator would see.

### 4.3 Hyper-parameter search design

The proposal's Table 4 defines 72 cells: 36 for the BiLSTM (hidden size {64,128,256} × dropout {0.2,0.3,0.5} × learning rate {1e-3,5e-4} × class weight {on,off}) and 36 for BERT (learning rate {2e-5,3e-5,5e-5} × epochs {2,3,4} × batch {16,32} × class weight {on,off}). Running all 72 on one GPU is about 10–14 GPU-hours; the development evidence says most of that budget buys noise. Table 3 summarises which axes were actually covered. The transformer was measured to be flat across 2e-5 and 5e-5 (Section 5.3), so the search was completed as a *targeted design*: 17 distinct cells in total (10 from the earlier sweep plus 7 added for this report) chosen so that every planned axis is exercised at least once, with the extra cells placed at the best-known BiLSTM cell (hidden 256, learning rate 1e-3) where the dropout and class-weight axes are still informative.

| Axis | Planned values | Executed values | Covered? |
|---|---|---|---|
| BiLSTM hidden size | 64, 128, 256 | 64, 128, 256 | full |
| BiLSTM dropout | 0.2, 0.3, 0.5 | 0.2, 0.3, 0.5 (at hidden 256) | full |
| BiLSTM learning rate | 1e-3, 5e-4 | 1e-3, 5e-4 (at all widths) | full |
| BiLSTM class weight | off, on | off (all cells), on (hidden 128 and 256) | full axis, on tested at two widths |
| DistilBERT learning rate | 2e-5, 3e-5, 5e-5 | 2e-5, 3e-5, 5e-5 | full |
| DistilBERT epochs | 2, 3, 4 | 2, 3, 4 | full |
| DistilBERT batch size | 16, 32 | 16, 32 | full |
| DistilBERT class weight | off, on | off, on | full |
| Distinct cells executed | 72 | 17 | every axis covered |

*Table 3. Planned versus executed hyper-parameter grid. "Cell" means one combination of the four axes for one architecture; the length-study runs are not part of this count. The targeted design follows the evidence: with the transformer flat across learning rates, a full 36-cell BERT grid would mostly measure seed noise at about ten times the GPU cost.*

The grid is run on the development split only. Model selection inside a cell is always the epoch with the best dev mean ROC-AUC, and the reported macro-F1 uses thresholds tuned on the same dev split.

### 4.4 Input-length study

The report template asks for a feature-selection experiment; for text models the natural analogue is how much of the comment the model needs. We halve the maximum length step by step (256, 128, 64 and 32 tokens) and retrain both models at each length under the otherwise identical protocol. At 256 tokens, 5.7% of training comments are truncated; at 128, 64 and 32 tokens the truncation rates rise to 16.3%, 36.0% and 61.2%, so the study moves from "almost nothing is lost" to "most of the comment is lost" and should expose where the degradation begins.

### 4.5 Final single-shot evaluation protocol

The final evaluation is implemented in `src/final_eval.py` and is deliberately stricter than a notebook. It reads only the train and dev parquet files while training and tuning; only after training has finished, the best checkpoint has been restored, the dev thresholds have been frozen and all dev metrics have been computed does it open the frozen test split. An in-process latch makes a second test-scoring call raise an error, the expected row count is asserted, and the first and last test ids are recorded. The model is not re-run and the thresholds are not adjusted on test; two operating points are reported over the same frozen probabilities (the dev-tuned thresholds and the pre-registered 0.5), which is reporting, not tuning.

The final run also writes three artefacts that earlier versions of this project lacked: a self-contained checkpoint (weights, vocabulary or model name, maximum length, label order and thresholds), a JSON metrics file, and a compressed archive of the per-row dev and test probabilities. The probabilities are what make the two-model comparison and calibration figures in Section 5 reproducible without touching the test split again. The full command and the artefact inventory are in Appendix A.

> **Honest note on test-set discipline.** The test split was *scored* exactly once for DistilBERT in the original final run and once for each model in the artefact-regeneration runs that produced the saved checkpoints reported here. It was never used for model selection or threshold tuning, and the two scoring runs for DistilBERT are treated as a reproducibility check: the report gives the regenerated run as the primary number and states the difference in Section 5.6. We consider this disclosure more useful than claiming a purity the project does not have.

## 5. Results

All numbers in this section are read from the JSON artefacts in `results/`; the dev results come from the development split (15,930 comments), the final results from the frozen test split (63,928 comments). Model selection inside every run is the epoch with the best dev mean ROC-AUC, and "F1 (tuned)" means macro-F1 at per-label thresholds tuned on dev, while "F1 @0.5" means the same model at a single fixed 0.5 threshold.

### 5.1 Development baselines

Table 4 compares the two baseline runs under the same protocol. The TF32 re-run reproduces the original fp32 BiLSTM within 0.0003 AUC, which is the expected numerical noise from enabling TF32, so the two model families are comparable. DistilBERT wins on the development split by 0.0066 mean ROC-AUC and 0.088 macro-F1 over the BiLSTM baseline, and the gap survives at the fixed 0.5 threshold (0.6765 versus 0.5494), so it is not an artefact of threshold tuning.

| Model | Configuration | Dev ROC-AUC | Dev macro-F1 (tuned) | Dev macro-F1 @0.5 | Best epoch |
|---|---|---|---:|---:|---:|
| BiLSTM + GloVe | h128, fp32, 5 epochs | 0.9839 | 0.6133 | 0.5248 | 5 |
| BiLSTM + GloVe | h128, TF32, 5 epochs | 0.9842 | 0.6213 | 0.5494 | 5 |
| BiLSTM + GloVe | h256, lr 1e-3, 5 epochs | 0.9869 | 0.6761 | 0.5949 | 4 |
| DistilBERT | 3 epochs, lr 2e-5, batch 32 | 0.9908 | 0.7089 | 0.6765 | 2 |
| DistilBERT | 2 epochs, lr 2e-5, batch 32 | 0.9912 | 0.6865 | 0.6129 | 1 |

*Table 4. Development baselines, max_len 256. The 2-epoch DistilBERT configuration was kept for the final run because model selection is by dev ROC-AUC (0.9912 versus 0.9908); its dev macro-F1 at tuned thresholds is lower than the 3-epoch run's, an early warning that dev macro-F1 is noisy at this sample size (Section 5.3).*

### 5.2 Per-label development results

Aggregate metrics hide exactly what the experimental question is about, so Table 5 breaks the baseline pair down by label. The two models are close on the frequent labels (toxic AUC 0.9789 versus 0.9894; obscene 0.9920 versus 0.9946) and the transformer's advantage explodes on threat: AUC 0.9721 → 0.9902 and tuned F1 0.3091 → 0.6598, more than doubling. Identity hate moves less in AUC (+0.0024) but more in F1 (+0.0558), because the transformer's probability ranking allows a better precision-recall operating point even where the ranking itself barely moves. This is the pattern the proposal predicted: a weak model can rank rare positives reasonably well and still choose a poor decision boundary for them.

| Label | Support (dev) | BiLSTM AUC | BiLSTM F1 (tuned) | BiLSTM threshold | DistilBERT AUC | DistilBERT F1 (tuned) | DistilBERT threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| toxic | 1,527 | 0.9789 | 0.7907 | 0.46 | 0.9894 | 0.8390 | 0.47 |
| severe_toxic | 163 | 0.9915 | 0.5536 | 0.37 | 0.9926 | 0.5571 | 0.32 |
| obscene | 831 | 0.9920 | 0.8207 | 0.39 | 0.9946 | 0.8443 | 0.57 |
| **threat** | 58 | 0.9721 | 0.3091 | 0.11 | **0.9902** | **0.6598** | 0.37 |
| insult | 780 | 0.9850 | 0.7287 | 0.37 | 0.9900 | 0.7724 | 0.41 |
| **identity_hate** | 119 | 0.9855 | 0.5251 | 0.37 | **0.9879** | **0.5809** | 0.37 |

*Table 5. Per-label development results for the TF32 BiLSTM baseline (h128) and the 3-epoch DistilBERT baseline, both at max_len 256, with their own dev-tuned thresholds. Threat is the label where the encoder change matters most.*

### 5.3 Hyper-parameter search

Table 6 reports all 17 executed cells on the dev split. The BiLSTM behaves monotonically along both main axes: width 256 beats 128 beats 64 at both learning rates, and learning rate 1e-3 beats 5e-4 at every width (Figure 2). The best cell is hidden 256 / lr 1e-3 / dropout 0.3 / no class weight, at 0.9869 ROC-AUC and 0.6761 macro-F1, and it is the configuration carried into the final BiLSTM run. The dropout ablation at that cell (Figure 3) is nearly flat in AUC (0.9856–0.9869) but clearly peaked in macro-F1 at 0.3 (0.6355 at 0.2, 0.6761 at 0.3, 0.6552 at 0.5); class weighting lowers both AUC and F1 at the same cell.

The transformer results are the interesting negative finding. The three learning rates 2e-5, 3e-5 and 5e-5 are within 0.0006 dev ROC-AUC of each other (0.9906–0.9912), the 2-, 3- and 4-epoch budgets are within 0.0004 AUC (0.9908–0.9912), and batch 16 versus 32 is likewise within noise (0.9909 versus 0.9912 AUC). Macro-F1 moves more than AUC because the tuned thresholds and the best epoch differ per run, but there is no sharp optimum to find: the transformer is **flat in this region**, which is why the full 36-cell BERT grid would have spent most of its budget measuring run-to-run noise. The final DistilBERT configuration is lr 2e-5, 2 epochs, batch 32, no class weight — the cell with the highest dev AUC — and the 3-epoch run's higher dev macro-F1 (0.7089) is a reminder that the two metrics do not always pick the same epoch.

| Model | hidden | lr | epochs | batch | dropout | pos_weight | Dev ROC-AUC | Dev macro-F1 |
|---|---:|---|---:|---:|---:|---|---:|---:|
| BiLSTM | 64 | 1e-3 | 5 | 256 | 0.3 | off | 0.9819 | 0.5800 |
| BiLSTM | 64 | 5e-4 | 5 | 256 | 0.3 | off | 0.9804 | 0.5484 |
| BiLSTM | 128 | 1e-3 | 5 | 256 | 0.3 | off | 0.9839 | 0.6209 |
| BiLSTM | 128 | 5e-4 | 5 | 256 | 0.3 | off | 0.9809 | 0.5596 |
| BiLSTM | 128 | 1e-3 | 5 | 256 | 0.3 | on | 0.9842 | 0.5775 |
| **BiLSTM** | **256** | **1e-3** | **5** | **256** | **0.3** | **off** | **0.9869** | **0.6761** |
| BiLSTM | 256 | 5e-4 | 5 | 256 | 0.3 | off | 0.9859 | 0.6298 |
| BiLSTM | 256 | 1e-3 | 5 | 256 | 0.2 | off | 0.9863 | 0.6355 |
| BiLSTM | 256 | 1e-3 | 5 | 256 | 0.5 | off | 0.9856 | 0.6552 |
| BiLSTM | 256 | 1e-3 | 5 | 256 | 0.3 | on | 0.9857 | 0.6109 |
| DistilBERT | -- | 2e-5 | 2 | 32 | 0.3 | off | 0.9912 | 0.6865 |
| DistilBERT | -- | 5e-5 | 2 | 32 | 0.3 | off | 0.9906 | 0.6915 |
| DistilBERT | -- | 3e-5 | 2 | 32 | 0.3 | off | 0.9911 | 0.6905 |
| DistilBERT | -- | 2e-5 | 3 | 32 | 0.3 | off | 0.9908 | 0.7089 |
| DistilBERT | -- | 2e-5 | 4 | 32 | 0.3 | off | 0.9912 | 0.6844 |
| DistilBERT | -- | 2e-5 | 2 | 16 | 0.3 | off | 0.9909 | 0.7069 |
| DistilBERT | -- | 2e-5 | 2 | 32 | 0.3 | on | 0.9908 | 0.6468 |

*Table 6. The 17 distinct hyper-parameter cells executed on dev. Bold marks the BiLSTM cell carried into the final run; the DistilBERT final configuration is the lr 2e-5 / 2 epochs / batch 32 / no class-weight row. The length-study runs are not part of this table.*

![Figure 2. BiLSTM grid, dev ROC-AUC and macro-F1 against hidden width, one line per learning rate. Both metrics increase monotonically with width and with the larger learning rate.](../figures/grid_bilstm.png)

![Figure 3. Dropout and class-weight ablation at the best BiLSTM cell (h256, lr 1e-3). Dropout 0.3 is the best macro-F1 setting; class weighting lowers both metrics.](../figures/grid_bilstm_variants.png)

![Figure 4. DistilBERT grid on dev. The learning-rate and epoch axes are flat compared with the BiLSTM's width axis, which motivated the targeted design.](../figures/grid_bert.png)

### 5.4 Input-length study

Table 7 and Figure 5 report both models retrained at max_len 256, 128, 64 and 32 tokens. The truncation rate rises from 5.7% of training comments at 256 tokens to 61.2% at 32, so the last column is a genuinely damaged input. ROC-AUC degrades gracefully and monotonically for both models: the BiLSTM loses 0.0154 AUC from 256 to 32 tokens and DistilBERT loses 0.0139, with most of the loss appearing between 64 and 32. The transformer stays ahead at every length, including 32 tokens, where it still reaches 0.9769 AUC.

Tuned macro-F1 is noisier because the best epoch can differ between runs: DistilBERT's F1 at 64 tokens is slightly higher than at 128 (0.6908 versus 0.6865), while its AUC is strictly lower. That non-monotonicity is an artefact of early-stopping on dev AUC and of threshold tuning on a 15,930-row sample, not evidence that 64 tokens are better than 128; the AUC column, which does not depend on the chosen epoch or threshold, is the one to read for the length effect.

| max_len | Truncated (train) | BiLSTM AUC | BiLSTM F1 (tuned) | DistilBERT AUC | DistilBERT F1 (tuned) |
|---:|---:|---:|---:|---:|---:|
| 256 | 5.7% | 0.9839 | 0.6133 | 0.9908 | 0.7089 |
| 128 | 16.3% | 0.9819 | 0.6001 | 0.9894 | 0.6865 |
| 64 | 36.0% | 0.9779 | 0.6009 | 0.9851 | 0.6908 |
| 32 | 61.2% | 0.9685 | 0.5752 | 0.9769 | 0.6476 |

*Table 7. Input-length study on dev. ROC-AUC is monotone in length for both models; tuned macro-F1 is not, because the best epoch and the tuned thresholds differ per run.*

![Figure 5. Input-length study on the development split. Both models lose ROC-AUC monotonically as comments are truncated; the transformer stays ahead at every length.](../figures/length_study.png)

### 5.5 Class weighting versus threshold tuning

The proposal asked for both rare-label mechanisms to be tried. Table 8 isolates their effects on the BiLSTM, the model where the rare-label failure is visible. Positive-class weighting barely moves AUC (0.9842 → 0.9842 at h128) but *lowers* macro-F1 at both operating points (0.6213 → 0.5775 tuned; 0.5494 → 0.4403 at 0.5), and every tuned threshold saturates at the top of the search grid (0.88–0.95), meaning the weighting inflated the rare-label logits without recalibrating them: the model now predicts rare labels more often, but the probability scale no longer matches a decision threshold of 0.5. At the wider h256 cell the same pattern appears (AUC 0.9857 with weighting versus 0.9869 without; F1 0.6109 versus 0.6761). Per-label threshold tuning, by contrast, is worth +0.0719 macro-F1 at h128 (0.5494 → 0.6213) and +0.0812 at h256 (0.5949 → 0.6761). The finding is consistent across widths: **threshold tuning is the effective lever for rare labels in this setup; loss weighting is not.**

| Run | Class weight | AUC | F1 @0.5 | F1 (tuned) | Tuned thresholds (toxic / severe / obscene / threat / insult / identity) |
|---|---|---|---:|---:|---|
| BiLSTM h128, lr 1e-3 | off | 0.9842 | 0.5494 | 0.6213 | 0.46 / 0.37 / 0.39 / 0.11 / 0.37 / 0.37 |
| BiLSTM h128, lr 1e-3 | on | 0.9842 | 0.4403 | 0.5775 | 0.88 / 0.95 / 0.88 / 0.95 / 0.93 / 0.95 |
| BiLSTM h256, lr 1e-3 | off | 0.9869 | 0.5949 | 0.6761 | 0.57 / 0.31 / 0.36 / 0.29 / 0.37 / 0.25 |
| BiLSTM h256, lr 1e-3 | on | 0.9857 | 0.4523 | 0.6109 | 0.89 / 0.95 / 0.92 / 0.95 / 0.95 / 0.95 |

*Table 8. Class-weight versus threshold-tuning ablation on dev. With `pos_weight = balanced`, the tuned thresholds all hit the top of the search grid, so the tuned operating point is effectively "predict rarely at an almost impossible probability", which lowers macro-F1. Weighting is implemented and available for both models; it was not carried into the final runs.*

### 5.6 Final single-shot test evaluation

Table 9 is the main result of the project: both architectures trained once on the 143,364-row training split, thresholds frozen on dev, and the 63,928-row test split scored once per final model run. The BiLSTM final configuration is the best dev cell (hidden 256, learning rate 1e-3, dropout 0.3); the DistilBERT final configuration is 2 epochs at learning rate 2e-5 with batch size 32, selected on dev ROC-AUC.

| Model | Dev ROC-AUC | Dev macro-F1 | Test ROC-AUC | Test macro-F1 | Test macro-F1 @0.5 |
|---|---:|---:|---:|---:|---:|
| BiLSTM + GloVe (h256) | 0.9869 | 0.6761 | 0.9801 | 0.5675 | 0.5431 |
| DistilBERT | 0.9912 | 0.6866 | 0.9845 | 0.5832 | 0.5635 |

*Table 9. Final dev and single-shot test results. Test macro-F1 is reported both at the dev-tuned thresholds and at the fixed 0.5 operating point; both are computed from the same frozen test probabilities.*

Both models lose AUC and macro-F1 from dev to test, and the drop is larger in macro-F1 than in AUC, which is the expected signature of a threshold-calibration problem rather than a ranking collapse (Section 5.8). DistilBERT remains ahead on both metrics. The regenerated DistilBERT run reproduces the original single-shot run of 20 November (0.9841 test ROC-AUC, 0.5846 test macro-F1) to within 0.0004 AUC and 0.0014 macro-F1; the regenerated run is used as the primary number here because it is the one whose checkpoint and per-row probabilities are saved as artefacts. The two runs used the same configuration and library versions on different A10 variants, and the small AUC/F1 differences are a useful reminder that per-label F1 at transplanted thresholds is more fragile than the ranking: identity-hate F1 is 0.5678 in the first run and 0.5905 in the regenerated one, while the BiLSTM sits at 0.5793. We therefore do not over-claim on that single label. Figure 6 contrasts dev and test performance directly.

![Figure 6. Dev versus test performance for the two final models. The AUC gap is small; the macro-F1 gap is large, which points at threshold calibration under a prevalence shift rather than at lost ranking quality.](../figures/test_dev_shift.png)

### 5.7 Per-label test results and the experimental question

Table 10 answers the question label by label. In the regenerated final run the transformer's test ROC-AUC is higher than the BiLSTM's on every label, while its macro-F1 is higher on four labels (toxic, threat, insult and identity hate), equal on severe_toxic (0.4061 for both) and slightly lower on obscene (0.6647 versus 0.6722), where the BiLSTM's tuned threshold happened to land better. The clearest practical gain is on threat, the rarest label: DistilBERT reaches 0.9944 ROC-AUC and 0.4888 F1 versus 0.9875 and 0.4283 for the BiLSTM (+0.0069 AUC and +0.0605 F1). Identity hate is the least robust of the gains: the regenerated run gives DistilBERT 0.5905 F1 versus 0.5793 for the BiLSTM, but the first DistilBERT run gave 0.5678, below the BiLSTM, because the two runs' dev-tuned identity-hate thresholds differ (0.18 versus 0.22) while their rankings are almost identical. The frequent labels improve little or not at all — toxic and insult improve, severe_toxic ties and obscene falls slightly — so the mean metrics understate the difference on threat.

| Label | Test support | BiLSTM AUC | BiLSTM F1 | BiLSTM P / R | DistilBERT AUC | DistilBERT F1 | DistilBERT P / R |
|---|---:|---:|---:|---:|---:|---:|---:|
| toxic | 6,088 | 0.9655 | 0.6595 | 0.5336 / 0.8632 | 0.9727 | 0.6787 | 0.5420 / 0.9074 |
| severe_toxic | 367 | 0.9888 | 0.4061 | 0.2821 / 0.7248 | 0.9897 | 0.4061 | 0.2774 / 0.7575 |
| obscene | 3,689 | 0.9789 | 0.6722 | 0.5782 / 0.8027 | 0.9799 | 0.6647 | 0.5570 / 0.8241 |
| **threat** | 211 | 0.9875 | 0.4283 | 0.3732 / 0.5024 | **0.9944** | **0.4888** | 0.4286 / 0.5687 |
| insult | 3,425 | 0.9747 | 0.6596 | 0.5994 / 0.7331 | 0.9800 | 0.6705 | 0.5619 / 0.8312 |
| **identity_hate** | 712 | 0.9852 | 0.5793 | 0.5554 / 0.6053 | 0.9906 | 0.5905 | 0.5341 / 0.6601 |
| **mean / macro** | 14,492 | **0.9801** | **0.5675** | -- | **0.9845** | **0.5832** | -- |

*Table 10. Per-label single-shot test results at each model's dev-tuned thresholds. Support sums exceed the number of positively labelled comments (6,241) because labels overlap. The two rare labels the proposal singled out have their names in bold in the first column.*

Figures 7 and 8 show the same per-label result as ROC curves and as confusion matrices at the dev-tuned thresholds.

![Figure 7. Per-label ROC curves on the test split for the two final models. The transformer curve is on top for every label; the gap is largest on threat.](../figures/comparison_roc_test.png)

![Figure 8. Confusion matrices at the dev-tuned thresholds on the test split, one row per model. The precision cost of the conservative thresholds is visible as a large false-positive block on the frequent labels and a small one on the rare labels.](../figures/comparison_confusion_test.png)

Two details are worth reading carefully. First, the transformer wins the ranking metric on every label, but its F1 advantage is not uniform: it gains on the rare labels and on toxic and insult, ties on severe_toxic and loses slightly on obscene, where the BiLSTM's threshold happened to land better; the identity-hate F1 differences between runs (0.568 and 0.591, against 0.579 for the BiLSTM) show that a better ranker is not automatically a better decision rule when its threshold was tuned on a different sample — a point that becomes important in Section 6. Second, the absolute F1 values on the rare labels are lower than their AUCs suggest (0.9944 AUC but 0.4888 F1 on threat), which is the familiar rare-event pattern: the model ranks rare positives well but any threshold that raises recall also brings in a large relative number of false positives, because there are so few true positives to begin with.

### 5.8 Calibration and the dev-to-test gap

The dev-to-test change is a calibration story. Figure 9 shows reliability diagrams for both models on dev and test, pooling the six labels. On dev both curves are close to the diagonal — the transformer almost coincides with it, the BiLSTM sits slightly below — so the models are reasonably calibrated on the split their thresholds were tuned on. On test both curves sag well below the diagonal over most of the probability range: when the models say 0.8 or 0.9, the observed positive rate is markedly lower, and the transformer's top bin predicts around 0.95 while the observed rate is about 0.80. The test split is harder and its prevalence differs from dev (identity hate 1.11% versus 0.75%; threat 0.33% versus 0.36%), and thresholds chosen to maximise dev F1 are not optimal under a different prevalence: for the frequent labels a slightly too-low threshold produces many false positives, which is exactly the precision drop observed in Table 10.

![Figure 9. Reliability diagrams for the two final models on dev (left) and test (right), pooling all six labels. Points below the diagonal mean the model is over-confident. The test curves sag below the dev curves, which is the calibrated-model explanation for the dev-to-test F1 drop.](../figures/calibration_test.png)

This is also why we report both the dev-tuned and the 0.5 operating points: the tuned thresholds are better on the split they were chosen for, but they do not carry a guarantee to a shifted test distribution. The honest options are to report the shift (as done here), to calibrate probabilities on a held-out slice of dev, or to recalibrate with a small labelled sample from the target distribution. Re-tuning the thresholds on test would make the reported number better and meaningless, so it was not done.

### 5.9 Secondary comparison: the h128 baseline checkpoint

The original T1 baseline checkpoint (hidden 128, lr 1e-3, 5 epochs) was scored on the test split with its own dev-tuned thresholds, without retraining, to separate "the BiLSTM architecture is weaker" from "the BiLSTM was not tuned". It scores 0.9749 test ROC-AUC and 0.5239 macro-F1, against 0.9801 and 0.5675 for the tuned h256 final model. About three quarters of the macro-F1 distance between the baseline BiLSTM (0.5239) and DistilBERT (0.5832) is recovered by simply tuning the BiLSTM itself; the remaining gap, and in particular the threat advantage, is what the transformer's pretraining contributes.

| Model | Test ROC-AUC | Test macro-F1 | Test macro-F1 @0.5 | threat F1 | identity_hate F1 |
|---|---:|---:|---:|---:|---:|
| BiLSTM + GloVe (h128 baseline) | 0.9749 | 0.5239 | 0.4680 | 0.2459 | 0.5418 |
| BiLSTM + GloVe (h256 final) | 0.9801 | 0.5675 | 0.5431 | 0.4283 | 0.5793 |
| DistilBERT (final) | 0.9845 | 0.5832 | 0.5635 | 0.4888 | 0.5905 |

*Table 11. Secondary test comparison including the h128 baseline checkpoint. The baseline was scored once with its own frozen thresholds; no retraining and no test-based selection were involved.*

## 6. Discussion

### 6.1 Answering the experimental question

The answer on the official test split is yes: the fine-tuned DistilBERT detects the rare toxicity types more reliably than the BiLSTM with pretrained word embeddings, and it does so on the metrics the proposal named. The transformer's test mean column-wise ROC-AUC is 0.9845 versus 0.9801 (+0.0044), and its test macro-F1 is 0.5832 versus 0.5675 (+0.0157). Its per-label ROC-AUC is higher on all six labels and its per-label F1 is higher on four of six (equal on severe_toxic and 0.0075 lower on obscene); the largest individual gain is threat F1 0.4283 → 0.4888 (+0.0605), and the smallest is identity hate, where the two runs of the same DistilBERT configuration disagree by more than the model gap (Section 5.6) and the honest statement is that identity hate is a tie within threshold-selection noise. About three quarters of the BiLSTM's macro-F1 deficit against the transformer is closed by tuning the BiLSTM itself (Table 11), so the claim is not "recurrent models cannot do this task" but "at equal tuning effort, pretraining buys a real and measurable advantage on threat, and a better ranking of identity-hate positives that the current threshold procedure cannot reliably turn into an F1 gain".

The comparison is like-for-like in the ways that matter: same train/dev/test files, same label order, same loss and output layer, same threshold procedure, same metric code, and no test-based selection. It is not a claim that DistilBERT is the best possible model for this dataset; it is a controlled comparison of the two techniques the proposal chose.

### 6.2 Why per-label reporting changes the conclusion

On the aggregate test metrics the two models look closer than they do on threat and identity hate. A single mean ROC-AUC of six columns is dominated numerically by the columns with many positives, and the same is true of macro-F1 only partially — macro-F1 gives every label equal weight, but it is computed at thresholds that were tuned per label, so it can still hide very different precision-recall trade-offs. The per-label table in Section 5.7 is the only place where the practical claim survives: a moderator cares much more about catching a threat than about a 0.01 difference in the mean. We therefore recommend the per-label table as the primary evidence and the mean metrics as the comparison with prior work.

### 6.3 Calibration and prevalence shift

The dev-to-test drop is concentrated in precision, not recall, and the reliability curves show both models over-confident on test. Three mechanisms plausibly contribute: the test split is harder in ways not represented in dev; its prevalence differs for identity hate (1.11% versus 0.75%); and thresholds selected to maximise F1 on 15,930 dev rows are selected with sampling noise, so the apparent dev optimum is partly optimism. The right response is to calibrate the probabilities (temperature scaling on a held-out dev slice is the standard remedy [16]) and to report the operating point explicitly, which is what this report does. Re-tuning thresholds on test would remove the symptom and destroy the evidence.

### 6.4 What the errors look like

`scripts/error_analysis.py` lists the most confident false positives and false negatives per label from the frozen test probabilities; it writes `results/error_analysis_bilstm.md` and `results/error_analysis_bert.md` locally (not committed, because they quote dataset content verbatim). Three patterns recur for both models and are worth stating without quoting the comments themselves. First, a large share of the confident false positives on `toxic` and `obscene` are comments that are plainly abusive but carry a negative official label — often because the abuse is quoted, discussed, or reported rather than directed at the user. Second, some confident false negatives on `severe_toxic` are unambiguously hateful text that the official test labels mark as positive but that the models score near zero; those are model errors, but they sit next to cases where the official label itself looks inconsistent with the text. Third, the transformer and the BiLSTM make errors on overlapping pools of comments: the transformer's advantage is a reduction in rare-label errors, not a qualitatively different failure mode. The practical implication is that the official labels set a ceiling that is not far from the observed test F1: differences of one or two F1 points between architectures have to be read against annotation noise [2], and reported improvements on rare labels should be accompanied by qualitative inspection, not just averages.

### 6.5 Limitations and threats to validity

**Single seed.** Each reported configuration was trained with seed 42 only. The environment is deterministic (fixed seeds, deterministic cuDNN, TF32 fixed), and the DistilBERT regeneration run reproduced the original test number to within 0.0004 AUC, which is encouraging, but a single seed cannot separate a model difference from run-to-run variance. Error bars are the first thing we would add.

**Test-set discipline.** The test split was opened by an early sweep helper before the final protocol existed, although it was never scored there, and the DistilBERT final configuration has now been scored twice (the original run and the regeneration run used for the saved artefact). We disclose both; neither scoring influenced any choice.

**Threshold selection.** Tuning thresholds on dev is itself a form of fitting, and the large differences between tuned thresholds across hyper-parameter cells (for example threat between 0.11 and 0.37) show that the optimum is shallow. Even two runs of the *same* DistilBERT configuration picked different dev thresholds (identity hate 0.18 versus 0.22) and landed on different test F1 for that label (0.568 versus 0.591), while their AUCs were identical to four decimal places. A nested or cross-validated threshold selection, or a calibration step before thresholding, would be more honest and is left for future work.

**Architecture scope.** DistilBERT was used instead of BERT-base for cost reasons. The optional 1D-CNN baseline [7] was not built. Neither omission changes the T1/T2 comparison, but both leave the "third point of comparison" and the BERT-base question open.

**Dataset semantics.** Jigsaw labels are crowdsourced and partly subjective; some disagreements are label noise rather than model error [2]. The 30 test comments whose cleaned text also appears in training (0.05%) slightly weaken test independence and are disclosed in Section 2.2.

### 6.6 What we would do next

The most valuable follow-ups are, in order: (1) three to five seeds per final configuration, reporting mean ± standard deviation, which would turn the observed gaps into a defensible claim; (2) probability calibration on a held-out dev slice, evaluated on test without touching thresholds; (3) a focal-loss variant [14] to test the alternative rare-label loss properly, since this project only compared positive-class weighting; (4) a BERT-base run to separate "transformer pretraining" from "DistilBERT specifically"; and (5) a 1D-CNN third baseline [7] to complete the comparison the proposal allowed. All of these reuse the existing splits, metric code and saved artefacts and would each cost a few GPU-hours.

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

| Run | Purpose | Configuration | Dev AUC | Dev F1 | Test AUC | Test F1 |
|---|---|---|---:|---:|---:|---:|
| final_bert | final (test scored) | bert; lr 2e-05; 2 ep; bs 32; dropout 0.30 | 0.9912 | 0.6866 | 0.9845 | 0.5832 |
| final_bert_first_run | final (test scored) | bert; lr 2e-05; 2 ep; bs 32; dropout 0.30 | 0.9912 | 0.6823 | 0.9841 | 0.5846 |
| final_bilstm | final (test scored) | bilstm; h256; lr 0.001; 5 ep; bs 256; dropout 0.30 | 0.9869 | 0.6761 | 0.9801 | 0.5675 |
| bert_baseline | grid / baseline (dev) | bert; lr 2e-05; 3 ep; bs 32; dropout 0.30 | 0.9908 | 0.7089 | -- | -- |
| bert_bs16_lr2e-5_ep2 | grid / baseline (dev) | bert; lr 2e-5; 2 ep; bs 16 | 0.9909 | 0.7069 | -- | -- |
| bert_cw_lr2e-5_ep2 | grid / baseline (dev) | bert; lr 2e-5; 2 ep; bs 32; class weight on | 0.9908 | 0.6468 | -- | -- |
| bert_lr2e-5_ep4 | grid / baseline (dev) | bert; lr 2e-5; 4 ep; bs 32 | 0.9912 | 0.6844 | -- | -- |
| bert_lr3e-5_ep2 | grid / baseline (dev) | bert; lr 3e-5; 2 ep; bs 32 | 0.9911 | 0.6905 | -- | -- |
| bert_lr5e-5_ep2 | grid / baseline (dev) | bert; lr 5e-5; 2 ep; bs 32 | 0.9906 | 0.6915 | -- | -- |
| bilstm_baseline | grid / baseline (dev) | bilstm; h128; lr 0.001; 5 ep; bs 256; dropout 0.30 | 0.9839 | 0.6133 | -- | -- |
| bilstm_baseline_tf32 | grid / baseline (dev) | bilstm; h128; lr 0.001; 5 ep; bs 256; dropout 0.30 | 0.9842 | 0.6213 | -- | -- |
| bilstm_h128_lr1e-3 | grid / baseline (dev) | bilstm; h128; lr 1e-3; 5 ep; bs 256 | 0.9839 | 0.6209 | -- | -- |
| bilstm_h128_lr5e-4 | grid / baseline (dev) | bilstm; h128; lr 5e-4; 5 ep; bs 256 | 0.9809 | 0.5596 | -- | -- |
| bilstm_h256_lr1e-3 | grid / baseline (dev) | bilstm; h256; lr 1e-3; 5 ep; bs 256 | 0.9869 | 0.6761 | -- | -- |
| bilstm_h256_lr1e-3_cw | grid / baseline (dev) | bilstm; h256; lr 1e-3; 5 ep; bs 256; dropout 0.30; class weight on | 0.9857 | 0.6109 | -- | -- |
| bilstm_h256_lr1e-3_d0.2 | grid / baseline (dev) | bilstm; h256; lr 1e-3; 5 ep; bs 256; dropout 0.20 | 0.9863 | 0.6355 | -- | -- |
| bilstm_h256_lr1e-3_d0.5 | grid / baseline (dev) | bilstm; h256; lr 1e-3; 5 ep; bs 256; dropout 0.50 | 0.9856 | 0.6552 | -- | -- |
| bilstm_h256_lr5e-4 | grid / baseline (dev) | bilstm; h256; lr 5e-4; 5 ep; bs 256 | 0.9859 | 0.6298 | -- | -- |
| bilstm_h64_lr1e-3 | grid / baseline (dev) | bilstm; h64; lr 1e-3; 5 ep; bs 256 | 0.9819 | 0.5800 | -- | -- |
| bilstm_h64_lr5e-4 | grid / baseline (dev) | bilstm; h64; lr 5e-4; 5 ep; bs 256 | 0.9804 | 0.5484 | -- | -- |
| bilstm_posweight | grid / baseline (dev) | bilstm; h128; lr 0.001; 5 ep; bs 256; dropout 0.30; class weight on | 0.9842 | 0.5775 | -- | -- |
| bert_len128 | length study (dev) | bert; lr 2e-05; 3 ep; bs 32; dropout 0.30; max_len 128 | 0.9894 | 0.6865 | -- | -- |
| bert_len32 | length study (dev) | bert; lr 2e-05; 3 ep; bs 32; dropout 0.30; max_len 32 | 0.9769 | 0.6476 | -- | -- |
| bert_len64 | length study (dev) | bert; lr 2e-05; 3 ep; bs 32; dropout 0.30; max_len 64 | 0.9851 | 0.6908 | -- | -- |
| bilstm_len128 | length study (dev) | bilstm; h128; lr 0.001; 5 ep; bs 256; dropout 0.30; max_len 128 | 0.9819 | 0.6001 | -- | -- |
| bilstm_len32 | length study (dev) | bilstm; h128; lr 0.001; 5 ep; bs 256; dropout 0.30; max_len 32 | 0.9685 | 0.5752 | -- | -- |
| bilstm_len64 | length study (dev) | bilstm; h128; lr 0.001; 5 ep; bs 256; dropout 0.30; max_len 64 | 0.9779 | 0.6009 | -- | -- |
