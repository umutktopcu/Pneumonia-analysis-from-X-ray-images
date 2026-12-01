# Pediatric Pneumonia Detection from Chest X-Rays: A Leakage-Free Benchmark with Shortcut and Error Analysis

**Umut Kaan Topçu · Şeyma Nur Dinsever · Berru Erda**
MTH 416 – Introduction to Visual Data Analysis, Fall 2026–27

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?logo=opencv&logoColor=white)
![Kaggle](https://img.shields.io/badge/GPU-Kaggle%20T4-20BEFF?logo=kaggle&logoColor=white)

> Educational project. The models are not clinically validated and must not be used for diagnosis.

---

## Abstract

We study binary classification of pediatric chest X-rays (normal vs. pneumonia) on the public dataset of
Kermany et al. (2018). Before training, we audited the data and found probable patient overlap between the
official training and test splits, a near-unusable validation split (16 images), and several non-anatomical
cues that separate the classes — most strikingly, a logistic regression on the original image size alone
reaches a test ROC-AUC of 0.911. We built a leakage-free protocol (patient-level splits, an untouched test set,
decisions fixed on validation data only), chose preprocessing steps by measuring how much class information
they leak, and benchmarked six convolutional networks.

The **final model**, selected by a validation rule stated before any test result was seen, is a fine-tuned
**EfficientNet-B0**: test ROC-AUC 0.936 [0.912, 0.958], sensitivity 0.962 and specificity 0.825 at a
95 %-sensitivity operating point (accuracy 91.0 %), in the range of the 92.8 % reported in the original paper.
Fine-tuned ResNet-18 and DenseNet-121 scored higher on the test set (AUC 0.971–0.981), but the
same-distribution validation set could not see this: every model reached ≈ 0.999 validation AUC. We report
them as comparisons instead of switching the final model, which would amount to selection on the test set.
On our validation split the same models reach ≈ 99 % accuracy — the figure many papers report after
re-splitting the training data.

Error analysis showed that 27 healthy children are misclassified by all six models. Grad-CAM pointed to a
burned-in exposure label; intervention experiments showed that the label is a partial cue for ResNet-18 only
and does not explain the shared errors, which concentrate in an acquisition subgroup that has no healthy
examples in the training data.

---

## 1. Introduction

Pneumonia is a leading cause of death in children under five, and the chest X-ray is the primary imaging
test used to diagnose it. Public datasets have made it popular to train deep learning classifiers for this
task, and accuracies of 96–99 % are frequently reported. Such numbers are only meaningful if the evaluation
is free of leakage and the model relies on the lungs rather than on incidental properties of the images
(shortcut learning; Zech et al., 2018).

The project therefore pursued four questions:

1. How well can CNNs classify pediatric pneumonia when evaluated without leakage or test-set tuning?
2. How much of that performance could be explained by non-anatomical shortcuts?
3. How much does transfer learning from ImageNet help compared with training from scratch?
4. Where do the models fail, and why?

---

## 2. Dataset

The *Chest X-Ray Images (Pneumonia)* dataset contains 5,856 anterior-posterior chest X-rays of children aged
1–5 from Guangzhou Women and Children's Medical Center, labelled NORMAL or PNEUMONIA (bacterial or viral).
Source: [Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj) (CC BY 4.0); the version used here is
distributed on [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).

<p align="center"><img src="outputs/01_exploration/samples.png" width="760" alt="Sample images"></p>

**Data audit (Stage 1).**

- **Class imbalance:** 74.3 % pneumonia in the training split and 62.5 % in the test split; a classifier that
  always predicts pneumonia already reaches 62.5 % test accuracy.
- **Validation split:** only 16 images — unusable for model selection.
- **Probable patient leakage:** 170 patient IDs (from file names) occur in both the training and test splits.
  The dataset authors describe the splits as patient-independent, so the overlap is probable, not proven.
- **Shortcut cues:** all 283 RGB-encoded files belong to the pneumonia class; normal images are much larger
  (median 1654×1323 vs 1160×776 px); laterality markers appear in consistent positions.
- **Duplicates:** 30 groups of byte-identical files, all within the same split.

---

## 3. Methods

### 3.1 Data splitting (Stage 2)
The official test set (624 images: 234 normal, 390 pneumonia) was kept unchanged so that results remain
comparable with the literature, and it was never used for any decision. The training pool (official train
+ validation) excluded the 457 images of patients also present in the test set and 22 duplicate files. It was
split at the patient level, stratified by class, into training and validation sets (80/20, seed 42).
Automated assertions guarantee that no patient or identical file appears in two splits.

| Split | Normal | Pneumonia | Patients |
|---|---|---|---|
| Train | 1,078 | 2,723 | 2,123 |
| Validation | 270 | 682 | 568 |
| Test (official) | 234 | 390 | 427 |

### 3.2 Preprocessing and augmentation (Stage 3)
Each choice was made by measuring how strongly simple non-anatomical statistics (fraction of black pixels,
edge brightness, mean intensity, texture) separate the classes after the operation:

- **Grayscale conversion** of every image (removes the RGB-file cue).
- **Resizing by squashing to 224×224** — padding produced class-dependent black bars and centre cropping cut
  off the lateral lungs. **`INTER_AREA` interpolation** leaked the least texture information
  (separability 0.876 vs 0.900 for nearest-neighbour and 0.898 for bilinear); nearest-neighbour is meant for
  label maps, not intensity images. The pipeline is close to scale-invariant, so the size information the
  models pick up comes from the acquisition itself, not from resizing.
- **No CLAHE by default:** it increased the separability of non-anatomical cues; it was kept as an ablation.
- **Augmentation (training only):** rotation ±10°, translation ±5 %, scale ±5 %, brightness/contrast ±10 %.
  Flips (mirrored anatomy and markers), blur (normal images are measurably sharper, so blur can mimic
  pneumonia) and random erasing (may remove the lesion) were rejected.
- **Normalization:** gray channel replicated to three channels and standardized with ImageNet statistics.

### 3.3 Models and training (Stages 4–5)
- **Pixel-free baselines:** majority class; logistic regression on log original width and height.
- **SmallCNN** (0.39 M parameters, trained from scratch): four conv–BatchNorm–ReLU–max-pool blocks, global
  average pooling, dropout, one output logit. AdamW (lr 1e-3, weight decay 1e-4), batch 32, up to 25 epochs.
- **Transfer learning:** ImageNet-pretrained ResNet-18, DenseNet-121 and EfficientNet-B0 with the classifier
  replaced by a single logit; full fine-tuning with AdamW (lr 1e-4) and a cosine learning-rate schedule for up
  to 15 epochs; ResNet-18 additionally as a frozen feature extractor and with CLAHE input.
- Binary cross-entropy without class weighting (class weighting changed the threshold, not the AUC);
  early stopping on validation ROC-AUC (patience 5). Pretrained models were trained on a Kaggle T4 GPU.

### 3.4 Evaluation protocol (Stage 6)
- **Primary metric:** ROC-AUC with 95 % class-stratified bootstrap confidence intervals (2,000 resamples).
- **Operating point:** the highest threshold that achieves ≥ 95 % sensitivity on validation (a screening
  criterion: missing pneumonia is costlier than a false alarm). Sensitivity, specificity and accuracy are
  reported on the test set at this threshold.
- **Model comparison:** paired bootstrap of AUC differences on the same resampled test images.
- **Shortcut check:** AUC on the *shortcut-conflicting* subset — images that the size-only model misclassifies.
- **Model selection rule** (stated before the comparison was computed): validation AUC, then validation AUC
  on the shortcut-conflicting subset, then validation loss, then simplicity. It selects **EfficientNet-B0**.

### 3.5 Explainability (Stages 7–8)
- **Grad-CAM** (Selvaraju et al., 2017), implemented from scratch, with a weight-randomization sanity check
  (Adebayo et al., 2018).
- **Artifact detector:** template matching for a burned-in exposure label ("KV59" etc.), validated against
  hand labels (53/53 correct); a visual audit of the 100 highest-scoring training/validation normal images
  found no label among them.
- **Interventions:** the label was removed from labelled normal test images by inpainting, pasted onto clean
  normal test images, and labelled images were darkened to typical brightness; the trained models re-scored
  the edited images. Expected outcomes were written down before running.

---

## 4. Results

### 4.1 Benchmark

| Model | Val AUC | Test AUC [95 % CI] | Sensitivity | Specificity | Accuracy |
|---|---|---|---|---|---|
| Image size only (no pixels) | 0.901 | 0.911 | 0.990 | 0.423 | 0.777 |
| SmallCNN (from scratch) | 0.998 | 0.945 [0.923, 0.964] | 0.985 | 0.714 | 0.883 |
| ResNet-18, frozen backbone | 0.990 | 0.952 [0.933, 0.968] | 0.972 | 0.765 | 0.894 |
| ResNet-18, fine-tuned | 0.999 | 0.971 [0.955, 0.984] | 0.977 | 0.829 | 0.921 |
| ResNet-18, fine-tuned, CLAHE | 0.999 | 0.981 [0.971, 0.989] | 0.974 | 0.855 | 0.929 |
| DenseNet-121, fine-tuned | 0.999 | 0.975 [0.961, 0.986] | 0.974 | 0.829 | 0.920 |
| **EfficientNet-B0, fine-tuned (final model)** | **1.000** | **0.936 [0.912, 0.958]** | **0.962** | **0.825** | **0.910** |

*Test set, threshold chosen on validation (≥ 95 % sensitivity). The always-pneumonia baseline has AUC 0.5 and
62.5 % accuracy. The final model was fixed before these test numbers were read; the other rows are comparisons.*

<p align="center"><img src="outputs/06_evaluation/roc_test.png" width="480" alt="Test ROC curves"></p>

- Fine-tuned ResNet-18, ResNet-18 + CLAHE and DenseNet-121 are consistently better than SmallCNN, the frozen
  ResNet-18 and EfficientNet-B0 (paired bootstrap CIs of the AUC difference exclude zero) but are **not
  reliably different from each other**.
- The final EfficientNet-B0's AUC advantage over the pixel-free size model is not statistically resolved
  (+0.025 [−0.002, 0.052]); its advantage is at the operating point (specificity 0.825 vs 0.423 at similar
  sensitivity) and on shortcut-conflicting images (AUC 0.76). It misses 15 of 390 pneumonia cases (8/242
  bacterial, 7/148 viral) and raises 41 false alarms among 234 normal images.
- On shortcut-conflicting test images, pretrained models reach AUC 0.72–0.85, SmallCNN only 0.59–0.63: transfer
  learning reduces, but does not remove, reliance on the size cue.
- The CLAHE variant's small advantage (+0.010 AUC [0.002, 0.021]) did not appear on validation, comes from one
  training seed and is one of 15 pairwise comparisons; it is reported as exploratory.

### 4.2 Validation does not predict test performance
Every pretrained model reached ≈ 0.999 validation AUC within 1–3 epochs, so the pre-stated rule chose
EfficientNet-B0, which has the lowest test AUC of the fine-tuned models. We kept that choice (Section 5).
Thresholds and calibration chosen on validation also transfer poorly: expected calibration error is
0.006–0.044 on validation but 0.064–0.225 on test, and a threshold tuned on the test labels (shown only for
scale, never used) would raise ResNet-18's accuracy from 0.921 to 0.934.

### 4.3 Error analysis
At the validation-chosen threshold, errors are concentrated on the same images: of the 234 healthy test
children, 117 are misclassified by no model and **27 by all six models**. The more models misclassify an image,
the smaller its original size (median height 1,484 px for none vs 942 px for 5–6 models).

### 4.4 Explaining the shared errors
Grad-CAM maps of ResNet-18 placed the evidence for pneumonia in the bottom-right corner of many of these
images, where an exposure label such as "KV59" is printed. The validated detector found:

| | Normal with KV label | Pneumonia with KV label |
|---|---|---|
| Train + validation | **0 / 1,348** | 188 / 3,405 |
| Test | **18 / 234** — 13 misclassified by all six models | 15 / 390 |

<p align="center"><img src="outputs/08_review/interventions_examples.png" width="900" alt="Intervention examples"></p>

| Intervention (normal test images) | n | ResNet-18 FT | DenseNet-121 | EfficientNet-B0 (final) |
|---|---|---|---|---|
| Erase the label (inpainting) | 18 | 16 → 12 | 13 → 12 | 11 → 11 |
| Paste the label onto clean normals | 216 | 24 → 44 | 27 → 29 | 30 → 34 |
| Darken labelled images to typical brightness | 18 | 16 → 18 | 13 → 15 | 11 → 12 |

*Images called pneumonia (false alarms) before → after the edit.*

The label is a real but partial cue for ResNet-18 (pasting it raises its median score from 0.117 to 0.397) and
nearly irrelevant for the other models, including the final one. Neither the text nor global brightness explains
why labelled normal images are called pneumonia. They form an acquisition subgroup from which the training data
contains no healthy children; which property of that setting the models use — or whether some of these 18
labels are wrong — cannot be decided with this dataset.

---

## 5. Discussion

**Shortcuts are measurable and partly avoidable.** Choosing preprocessing by measuring cue leakage avoided
several plausible defaults (padding, CLAHE, flips) that would have strengthened shortcuts. Shortcuts that live
in the acquisition process itself, however, cannot be removed by preprocessing.

**Validation from the same distribution is not enough.** A near-perfect validation score was obtained by every
model and said nothing about behaviour under the distribution shift present in the test set. We kept the model
chosen by the pre-stated rule (EfficientNet-B0) as the final model and report the others as comparisons:
switching to the test-set winner would be selection on the test set, and its score would then measure fit to
the test set rather than performance on new data.

**Heatmaps generate hypotheses; experiments test them.** Grad-CAM produced a convincing causal story (the model
"reads" the exposure label). Only the interventions measured how much is true: a partial cue for ResNet-18, not
the cause of the shared errors. Grad-CAM is also coarse (32×32-pixel cells in ResNet-18), and maps of
confidently negative images are not interpretable.

**Comparison with the literature.**

| Study / setting | Evaluated on | Accuracy |
|---|---|---|
| Kermany et al. (2018) | Official test set (624) | 92.8 % |
| Rajaraman et al. (2018) | Same dataset; lung cropping, 1024 px | 96.2 % |
| Chouhan et al. (2020) | Unseen data; ensemble of five models | 96.4 % |
| Shahi & Bagale (2025) | All data merged, patient-level re-split | 96–98 % |
| Choudhury (2025) | 80/10/10 re-split of the training folder | 99.43 % |
| **Ours – validation** | Patient-disjoint split of the training folder (threshold 0.5) | 99.1 % |
| **Ours – final model** | Official test, threshold chosen on validation | 91.0 % |
| **Ours – other pretrained models** | Official test, threshold chosen on validation | 92.0–92.9 % |
| **Ours – model and threshold chosen on test (invalid)** | Official test | 93.9 % |

*Our rows: `outputs/08_review/literature_comparison.csv`.*

The 99 % level comes from the test distribution, not from the model: the same EfficientNet-B0 scores 99.1 % on
validation data drawn from the training folder and 91.0 % on the official test set, so studies that re-split the
training folder report the equivalent of our validation number. Vangala et al. (2026) use the same protocol as
ours and also find a distribution shift between the training pool and the official test set. Image-level splits
add patient leakage — the training folder contains 457 images of test-set children. Tuning on the test set
inflates scores too, but cannot explain 99 %: even the best model with the best threshold chosen on test reaches
93.9 %. Genuinely different methods — lung-region cropping at high resolution or ensembles — may add real gains;
we did not verify their evaluation protocols.

---

## 6. Limitations and future work

**Limitations**
- Single hospital, children aged 1–5: results are internal estimates, not evidence of generalization.
- One training seed per model: bootstrap intervals capture test-sample uncertainty but not training randomness.
- The test set was inspected repeatedly during the analysis; apart from the benchmark table, all test analyses
  are exploratory.
- The acquisition-subgroup explanation rests on 18 test images and remains a hypothesis.
- Normal-class patient identity cannot be recovered from file names, so residual patient overlap between
  training and validation cannot be fully excluded (a perceptual-hash check found no near-duplicates).
- Images were downsampled to 224×224, which may discard fine findings.

**What could be done better**
- **External validation** on data from another hospital (e.g. the RSNA pneumonia dataset) — the only way to
  measure generalization and to select models meaningfully.
- **Representative training data:** include healthy children from every acquisition setting; the shared errors
  trace back to a subgroup missing from training.
- **Multiple seeds** (or patient-grouped cross-validation) to separate real differences from training noise.
- **Lung segmentation and higher input resolution** to focus the models on the lungs and keep fine detail.
- **A validation set that contains the shift**, e.g. holding out an acquisition subgroup, so that validation
  can rank models under distribution shift.
- **Calibration** of predicted probabilities and **radiologist review** of the 27 consistently misclassified images.

---

## 7. Conclusion

With a leakage-free protocol and every decision fixed on validation data, the final fine-tuned EfficientNet-B0
detects pediatric pneumonia on the official test set with ROC-AUC 0.936 and 91 % accuracy at 96 % sensitivity;
the best comparison models reach 0.97–0.98 AUC and 92–93 %. These results are on par with the original study and
well below the 99 % figures that same-distribution evaluation produces — our own validation split gives that
number too. The more important result is where the models fail: on healthy children from an acquisition setting
absent from the training data, a failure that same-distribution validation could not reveal and that a heatmap
alone would have misattributed.

---

## Reproducibility

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pinned versions
```

Download the dataset ([Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj) or
[Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)) and unzip it so that
`data/chest_xray/{train,val,test}` exist. Then run, from the project root:

```bash
python src/01_explore_dataset.py          # 1. data audit
python src/02_make_splits.py              # 2. leakage-aware splits
python src/03a_resize_study.py            # 3. resize strategies
python src/03_preprocess.py               #    224x224 PNG cache (--clahe for the ablation)
python src/03b_clahe_study.py             #    CLAHE study
python src/03c_check_dataset.py           #    Dataset sanity checks
python src/04a_pixel_free_baselines.py    # 4. majority and image-size baselines
python src/04c_near_duplicates.py         #    near-duplicate check between splits
# 5. training (pretrained models on a Kaggle T4 GPU with --num-workers 4)
python src/train.py --run-name smallcnn_noweight
python src/train.py --run-name smallcnn_posweight --pos-weight auto
python src/train.py --run-name resnet18_frozen --model resnet18 --freeze-backbone --lr 1e-3 --scheduler cosine --epochs 15
python src/train.py --run-name resnet18_ft --model resnet18 --lr 1e-4 --scheduler cosine --epochs 15
python src/train.py --run-name resnet18_ft_clahe --model resnet18 --variant sq224_clahe --lr 1e-4 --scheduler cosine --epochs 15
python src/train.py --run-name densenet121_ft --model densenet121 --lr 1e-4 --scheduler cosine --epochs 15
python src/train.py --run-name efficientnet_b0_ft --model efficientnet_b0 --lr 1e-4 --scheduler cosine --epochs 15   # final model
python src/05_compare_runs.py             # benchmark with bootstrap CIs
python src/06_evaluation.py               # 6. paired tests, thresholds, error overlap
python src/07_gradcam.py                  # 7. Grad-CAM (needs checkpoints/)
python src/07a_kv_labels.py               #    exposure-label detector
python src/07b_kv_intervention.py         #    black-box masking (superseded by 08d)
python src/08a_kv_train_review.py         # 8. label audit on train/val
python src/08b_interp_study.py            #    interpolation study
python src/08c_extra_metrics.py           #    Wilson intervals, calibration, subtypes
python src/08d_interventions.py           #    inpainting / paste / darken (needs checkpoints/)
python src/08f_literature_comparison.py   #    literature comparison table
```

Classify any X-ray with the final model (needs `checkpoints/efficientnet_b0_ft.pt`):

```bash
python src/predict.py image1.jpeg image2.jpeg   # probability, decision and Grad-CAM → outputs/predict/
```

```
├── DECISIONS.md     # decision log (D1–D16) with evidence, rejected alternatives and costs
├── BENIOKU.md       # Turkish readme of the course submission
├── src/             # one script per stage + shared modules (models, dataset, metrics, preprocessing)
└── outputs/         # every table and figure cited above; outputs/runs/<model>/ holds per-run results
```

Model weights are not stored in the repository. `src/08e_seed_summary.py` is prepared for seed repeats;
only seed 42 was run.

---

## References

- Adebayo, J. et al. (2018). Sanity Checks for Saliency Maps. *NeurIPS*. [arXiv:1810.03292](https://arxiv.org/abs/1810.03292)
- Catalá, O. D. T. et al. (2021). Bias Analysis on Public X-Ray Image Datasets of Pneumonia and COVID-19
  Patients. *IEEE Access*. [doi:10.1109/ACCESS.2021.3065456](https://doi.org/10.1109/ACCESS.2021.3065456)
- Choudhury, A. R. (2025). Pediatric Pneumonia Detection from Chest X-Rays: A Comparative Study of Transfer
  Learning and Custom CNNs. [arXiv:2601.00837](https://arxiv.org/abs/2601.00837)
- Chouhan, V. et al. (2020). A Novel Transfer Learning Based Approach for Pneumonia Detection in Chest X-ray
  Images. *Applied Sciences* 10(2), 559. [doi:10.3390/app10020559](https://doi.org/10.3390/app10020559)
- Kermany, D. S. et al. (2018). Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep
  Learning. *Cell* 172(5), 1122–1131. [doi:10.1016/j.cell.2018.02.010](https://doi.org/10.1016/j.cell.2018.02.010);
  data: [Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj) (CC BY 4.0)
- Rajaraman, S. et al. (2018). Visualization and Interpretation of Convolutional Neural Network Predictions in
  Detecting Pneumonia in Pediatric Chest Radiographs. *Applied Sciences* 8(10), 1715.
  [doi:10.3390/app8101715](https://doi.org/10.3390/app8101715)
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
  Localization. *ICCV*. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391)
- Shahi, K. & Bagale, A. (2025). Weakly Supervised Pneumonia Localization from Chest X-Rays Using Deep Neural
  Network and Grad-CAM Explanations. [arXiv:2511.00456](https://arxiv.org/abs/2511.00456)
- Vangala, B. P., Guda, S., Peddi, L. & Vangala, N. (2026). Evaluation Choices Shape Biomedical ML Claims:
  A Pediatric Pneumonia Benchmark Case Study. [arXiv:2609.37848](https://arxiv.org/abs/2609.37848)
- Zech, J. R. et al. (2018). Variable generalization performance of a deep learning model to detect pneumonia
  in chest radiographs. *PLOS Medicine* 15(11). [doi:10.1371/journal.pmed.1002683](https://doi.org/10.1371/journal.pmed.1002683)
