# Related Work — extended section, Table 5 and new references

Working file for the Group 5 final report on multi-label toxicity detection (BiLSTM+GloVe vs. fine-tuned DistilBERT). It contains (i) report-ready prose for the extended Related Work section, (ii) the extended version of the proposal's Table 5, (iii) the new IEEE references **[9]–[16]**, and (iv) a verification log for those references. The proposal's references **[1]–[8]** are unchanged, and the new citations continue the same numbering.

---

## 6. Related Work

### 6.1 Toxicity, hate speech and the Wikipedia corpus

Automated detection of toxic language is usually framed as supervised text classification whose main difficulty lies in the labels rather than the text. Waseem and Hovy [9] annotated a corpus of more than 16k tweets using criteria grounded in critical race theory, and found that character n-grams with extra-linguistic features were effective predictors; they also noted that definitions of hate speech vary, making annotation itself uncertain. Davidson et al. [10] made the label problem explicit: using a crowd-sourced hate-speech lexicon to collect candidate tweets, they labelled a sample as hate speech, offensive language or neither, and found that racist and homophobic tweets are more likely to be classified as hate speech, sexist tweets tend to be classified as offensive, and tweets without explicit hate keywords are harder to classify. Founta et al. [11] released an annotated collection of 80 thousand tweets built with an incremental crowdsourcing protocol and reduced, after statistical merging or elimination, to a robust label set. For this dataset, Wulczyn et al. [8] provide the underlying resource: they combined crowdsourcing and machine learning to produce over 100k human-labelled English Wikipedia talk-page comments and report a classifier as good as the aggregate of three crowd-workers (AUC and Spearman correlation); the Jigsaw task [1] is built on this corpus. Together they establish the scale of online toxicity and the fact that the target categories are subjective, partially overlapping and unevenly represented.

### 6.2 Recurrent and convolutional baselines

Deep recurrent and convolutional models became the standard baselines. Badjatiya et al. [12] compared CNN and LSTM models over word and character embeddings with lexicon and n-gram baselines on a benchmark of 16k annotated tweets, and reported roughly 18 F1 points of improvement over character/word n-gram methods. The bidirectional LSTM [3] over pre-trained GloVe vectors [4] in our T1 baseline descends from this line of work, and Kim's convolutional alternative [7] was the other common choice. On the Jigsaw data, van Aken et al. [2] compared shallow and deep models, built an ensemble that outperformed every individual model, and traced the remaining errors to missing paradigmatic context and inconsistent dataset labels. That finding predicts that per-label errors will not disappear with a better encoder alone, and motivates measuring the rare labels individually rather than through one aggregate score.

### 6.3 Transformer fine-tuning

Devlin et al. [5] introduced BERT, which pre-trains deep bidirectional representations on unlabelled text and can then be fine-tuned with just one additional output layer; it obtained new state-of-the-art results on eleven NLP tasks, including a GLUE score of 80.5. DistilBERT [6], the model used in T2, reduces BERT's size by 40% while retaining 97% of its language-understanding capability and running 60% faster. The question is not whether a transformer is stronger on average — it generally is — but whether that advantage reaches labels for which a recurrent model sees few positives. A reported aggregate gain does not answer this, because the same aggregate can come from the frequent labels alone.

### 6.4 Rare labels and class imbalance

With threat at 0.33% and identity_hate at 1.11% test prevalence, the training signal for the rare columns is weak. King and Zeng [13] analysed this regime for logistic regression: popular statistical procedures can sharply underestimate the probability of rare events, and they recommend corrections that change estimates of absolute and relative risk. Our per-label `pos_weight` is a deliberately simple neural analogue — positive examples of a rare class are up-weighted so that the class is not swamped by the many negatives. Focal loss [14] is the better-known alternative: it reshapes cross-entropy so that the loss assigned to well-classified examples is down-weighted, focusing training on hard examples, and was introduced precisely to counter extreme foreground-background imbalance. We did not use focal loss, for comparability with the planned protocol and because one weighting scheme applied identically to both models keeps the T1/T2 comparison clean; it remains the natural variant to test next.

### 6.5 Evaluation under imbalance and calibration

Rare labels also change which metrics should be trusted. Saito and Rehmsmeier [15] show that ROC plots can be deceptive on imbalanced data — high specificity is easy to reach when negatives dominate — whereas precision–recall curves better reflect future performance because they evaluate the fraction of true positives among positive predictions. We report ROC-AUC because it is the official Jigsaw metric [1] and allows comparison with prior work, but a mean of six column-wise ROC-AUCs can still hide a weak rare column, and macro-F1 is equally an average. We therefore report per-label AUC and macro-F1 and discuss threat and identity_hate separately as well as in the mean. Calibration is a second issue. Guo et al. [16] found that modern neural networks are poorly calibrated and that temperature scaling, a one-parameter variant of Platt scaling, is a simple, surprisingly effective remedy. Here the decision thresholds are tuned on the development set and then frozen for the test set although prevalence shifts: threat falls from 0.36% to 0.33% while identity_hate rises from 0.75% to 1.11%. Thresholds tuned under one prevalence need not behave the same under another, so the dev-to-test gap must be read with that in mind rather than as pure model error.

### 6.6 Position of this work

The studies above supply the components of our experiment but not the comparison itself. Earlier work on this dataset often reports a single mean column-wise ROC-AUC [1], and the Jigsaw error analysis of van Aken et al. [2] predates BERT and compares only shallow, convolutional and recurrent models. We are not aware of a widely cited study that evaluates a fine-tuned DistilBERT against a BiLSTM+GloVe baseline under the same six-sigmoid head, on the official split, reporting per-label ROC-AUC and macro-F1 with explicit attention to threat and identity_hate. We do not claim that transformers have never been applied to this data; the gap we address is the reporting format — a controlled, like-for-like per-label comparison on the same official test split — together with a length study and an explicit discussion of threshold and prevalence effects. Reporting the rare labels separately is the point: an averaged score can make the two models look more similar, or more different, than they are on the classes that matter.

### Table 5. Extended gap summary

| Work | Same dataset | LSTM/RNN | Transformer/BERT | Per-label rare-class focus |
|---|---|---|---|---|
| Waseem and Hovy 2016 [9] | ✗ | ✗ | ✗ | ✗ |
| Davidson et al. 2017 [10] | ✗ | ✗ | ✗ | partial (class-wise error analysis) |
| Wulczyn et al. 2017 [8] | ✓ (source data) | ✗ | ✗ | ✗ |
| Badjatiya et al. 2017 [12] | ✗ | ✓ | ✗ | ✗ |
| Founta et al. 2018 [11] | ✗ | ✗ | ✗ | ✗ |
| van Aken et al. 2018 [2] | ✓ | ✓ | ✗ | partial |
| Devlin et al. 2019 [5] | ✗ | ✗ | ✓ | ✗ |
| **This work** | ✓ | ✓ | ✓ (DistilBERT) | ✓ (threat and identity_hate reported separately) |

*Table 5. Gap summary, extended from the proposal. The "per-label rare-class focus" column is marked ✓ only when a work reports model performance for the individual rare labels rather than one aggregate score. References [13]–[16] concern rare-event estimation, loss design, evaluation and calibration rather than dataset–model comparisons, so they are discussed in the text but do not appear as rows.*

---

## References (new: [9]–[16])

[9] Z. Waseem and D. Hovy, "Hateful Symbols or Hateful People? Predictive Features for Hate Speech Detection on Twitter," in *Proc. NAACL Student Research Workshop*, San Diego, CA, USA, 2016, pp. 88–93, doi: 10.18653/v1/N16-2013.

[10] T. Davidson, D. Warmsley, M. Macy, and I. Weber, "Automated Hate Speech Detection and the Problem of Offensive Language," in *Proc. 11th Int. AAAI Conf. Web and Social Media (ICWSM)*, vol. 11, no. 1, 2017, pp. 512–515, doi: 10.1609/icwsm.v11i1.14955.

[11] A.-M. Founta, C. Djouvas, D. Chatzakou, I. Leontiadis, J. Blackburn, G. Stringhini, A. Vakali, M. Sirivianos, and N. Kourtellis, "Large Scale Crowdsourcing and Characterization of Twitter Abusive Behavior," in *Proc. 12th Int. AAAI Conf. Web and Social Media (ICWSM)*, vol. 12, no. 1, 2018, pp. 491–500, doi: 10.1609/icwsm.v12i1.14991.

[12] P. Badjatiya, S. Gupta, M. Gupta, and V. Varma, "Deep Learning for Hate Speech Detection in Tweets," in *Proc. 26th Int. Conf. World Wide Web Companion (WWW '17 Companion)*, Perth, Australia, 2017, pp. 759–760, doi: 10.1145/3041021.3054223.

[13] G. King and L. Zeng, "Logistic Regression in Rare Events Data," *Political Analysis*, vol. 9, no. 2, pp. 137–163, 2001, doi: 10.1093/oxfordjournals.pan.a004868.

[14] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal Loss for Dense Object Detection," in *Proc. IEEE Int. Conf. Computer Vision (ICCV)*, Venice, Italy, 2017, pp. 2999–3007, doi: 10.1109/ICCV.2017.324.

[15] T. Saito and M. Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets," *PLOS ONE*, vol. 10, no. 3, art. no. e0118432, 2015, doi: 10.1371/journal.pone.0118432.

[16] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," in *Proc. 34th Int. Conf. Machine Learning (ICML)*, PMLR vol. 70, 2017, pp. 1321–1330. [Online]. Available: https://proceedings.mlr.press/v70/guo17a.html

---

## Verification log (working notes — not report prose)

All eight entries below were checked against publisher, ACL Anthology or Crossref records on 26 November 2026; each abstract quotation used in the prose above was taken from the verified record, and no metadata was taken from a secondary source without cross-checking.

- **[9] Z. Waseem and D. Hovy, "Hateful Symbols or Hateful People? Predictive Features for Hate Speech Detection on Twitter," NAACL Student Research Workshop, 2016, pp. 88–93.** Verified at https://aclanthology.org/N16-2013/ (ACL Anthology page confirms authors, venue, year, pages 88–93 and DOI 10.18653/v1/N16-2013; abstract confirms the "more than 16k tweets" corpus, the critical-race-theory criteria, the character n-gram / extra-linguistic feature analysis and the remark that definitions of hate speech vary markedly). *Use:* frames label subjectivity and the lexical-feature baseline in §6.1.
- **[10] T. Davidson, D. Warmsley, M. Macy, and I. Weber, "Automated Hate Speech Detection and the Problem of Offensive Language," ICWSM 2017, vol. 11, no. 1, pp. 512–515.** Verified at https://ojs.aaai.org/index.php/ICWSM/article/view/14955 (AAAI OJS confirms authors, volume/issue, year, pages 512–515, DOI 10.1609/icwsm.v11i1.14955; abstract confirms the hate-vs-offensive separation and the racist/homophobic vs. sexist classification finding). *Use:* motivates the difficulty of separating related toxicity categories, directly relevant to insult vs. identity_hate vs. toxic in §6.1.
- **[11] A.-M. Founta et al., "Large Scale Crowdsourcing and Characterization of Twitter Abusive Behavior," ICWSM 2018, vol. 12, no. 1, pp. 491–500.** Verified at https://ojs.aaai.org/index.php/ICWSM/article/view/14991 (AAAI OJS confirms authors, venue, year and DOI 10.1609/icwsm.v12i1.14991; abstract confirms the incremental crowdsourcing methodology, the 80-thousand-tweet dataset and the reduced robust label set; pagination 491–500 cross-checked against the DBLP record). *Use:* supports the label-design and label-imbalance discussion in §6.1.
- **[12] P. Badjatiya, S. Gupta, M. Gupta, and V. Varma, "Deep Learning for Hate Speech Detection in Tweets," WWW '17 Companion, 2017, pp. 759–760.** Verified via https://doi.org/10.1145/3041021.3054223 (ACM DOI record; pages 759–760 as given in the Scopus record for the same DOI; abstract, via the Semantic Scholar record for the same DOI, states that deep learning methods "outperform state-of-the-art char/word n-gram methods by ~18 F1 points" on a benchmark of 16K annotated tweets). *Use:* establishes the deep/embedding baseline lineage for the BiLSTM model in §6.2.
- **[13] G. King and L. Zeng, "Logistic Regression in Rare Events Data," Political Analysis, vol. 9, no. 2, pp. 137–163, 2001.** Verified via https://doi.org/10.1093/oxfordjournals.pan.a004868 (DOI resolves to the Cambridge Core record; Crossref metadata confirms the title, authors, journal, volume/issue, pages 137–163 and the abstract statement that "popular statistical procedures, such as logistic regression, can sharply underestimate the probability of rare events"). *Use:* justifies explicit rare-positive weighting (`pos_weight`) in §6.4.
- **[14] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal Loss for Dense Object Detection," ICCV 2017, pp. 2999–3007.** Verified via https://doi.org/10.1109/ICCV.2017.324 (Crossref record confirms authors, venue, year, pages 2999–3007 — note that the often-quoted 2980–2988 is not the publisher's pagination — and the abstract's description of reshaping cross-entropy to down-weight well-classified examples); arXiv version: https://arxiv.org/abs/1708.02002. *Use:* positions focal loss as the alternative rare-class loss we chose not to adopt in §6.4.
- **[15] T. Saito and M. Rehmsmeier, "The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets," PLOS ONE, vol. 10, no. 3, e0118432, 2015.** Verified at https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432 (the article page confirms authors, publication date 4 March 2015, volume/issue, article number and DOI; the abstract confirms the claim that ROC plots can be deceptive on imbalanced data and that precision–recall curves better predict future performance). *Use:* justifies reporting per-label metrics and discussing ROC-AUC's optimism in §6.5.
- **[16] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," ICML 2017, PMLR 70:1321–1330.** Verified at https://proceedings.mlr.press/v70/guo17a.html (PMLR page confirms authors, venue, volume 70, pages 1321–1330 and the abstract's findings that modern neural networks are poorly calibrated and that temperature scaling is effective); arXiv version: https://arxiv.org/abs/1706.04599. *Use:* frames the dev-tuned-threshold and calibration-shift discussion in §6.5.

### Fixed proposal references cited above (for context, unchanged)

[1] Jigsaw and Google, "Toxic Comment Classification Challenge," Kaggle, 2018. [2] B. van Aken, J. Risch, R. Krestel, and A. Löser, "Challenges for Toxic Comment Classification: An In-Depth Error Analysis," in *Proc. 2nd Workshop on Abusive Language Online (ALW2)*, 2018. [3] S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, vol. 9, no. 8, 1997. [4] J. Pennington, R. Socher, and C. D. Manning, "GloVe: Global Vectors for Word Representation," in *Proc. EMNLP*, 2014. [5] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in *Proc. NAACL-HLT*, 2019. [6] V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," NeurIPS EMC² Workshop, 2019. [7] Y. Kim, "Convolutional Neural Networks for Sentence Classification," in *Proc. EMNLP*, 2014. [8] E. Wulczyn, N. Thain, and L. Dixon, "Ex Machina: Personal Attacks Seen at Scale," in *Proc. WWW*, 2017. — The proposal's entries above are reproduced unchanged; only the new entries [9]–[16] were added.
