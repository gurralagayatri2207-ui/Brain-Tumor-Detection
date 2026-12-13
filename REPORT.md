# Audit and CPU pilot

13 December 2026 · Research and education only. This is not a clinical diagnostic system.

## Baseline audit

The checkout pointed at the requested GitHub origin. Only README.md was tracked at inspection. The other implementation files and the dataset were local. No classifier, class map, evaluation report or test suite was present. The cached ImageNet backbone was available. The earlier README's accuracy estimate had no supporting artifact.

- Keras directory generators partitioned Training by file order, without patient or duplicate controls. Testing had a separate generator and no shuffle, but evaluation ran after every training invocation. Each generator inferred its own indices. The original synthetic generator could mix fixtures into the research data.
- The original ResNet50 graph, frozen backbone, final-block fine-tuning, class weighting and head were appropriate to preserve. Training and prediction used different decoders and resizing. The previous final save could overwrite the best validation-accuracy checkpoint with weights chosen by another criterion. Only TensorFlow had an explicit global seed.
- The previous report lacked AUC, calibration and reviewable error examples. Grad-CAM depended on one layer name and did not explicitly watch inputs through a frozen network. The UI overstated localization and assumed a trained ResNet50.
- Authentication already hashed passwords and scoped the history query. The app had a known fallback signing key, unsafe post-login redirect, no CSRF protection, public prediction API, orphaned files from API requests and unrestricted access to other users' uploads by filename. File extensions alone did not validate the upload. No test demonstrated ownership enforcement.

## Local cohort

The source directories had 1,400 Training and 400 Testing images per class. No patient IDs or acquisition-site metadata were supplied. Source version and license remain unverified. See the [data card and protocol](README.md#dataset-and-rights).

| Exclusion reason | Training | Testing |
|---|---:|---:|
| PNG content with .jpg extension | 4 | 0 |
| Augmentation marker | 100 | 103 |
| Conflicting cluster labels | 86 | 20 |
| Additional cluster members | 1,500 | 755 |
| Remaining links to development groups | 0 | 2 |
| Retained | 3,910 | 720 |

The audit logged 322 exact decoded-image links, including 114 across source folders. Another 4,896 perceptual-hash links included 1,782 across folders. Links count comparisons to representatives, not unique images or confirmed duplicate pairs. Fourteen cross-folder perceptual matches had differing class labels. Review near-matches manually before publication. The four extension mismatches are not evidence of pixel corruption.

| Class | Fit | Validation | Held out |
|---|---:|---:|---:|
| Glioma | 1,008 | 167 | 289 |
| Meningioma | 937 | 157 | 142 |
| No tumor | 468 | 78 | 23 |
| Pituitary | 938 | 157 | 266 |
| Total | 3,351 | 559 | 720 |

The test set was held out from optimization and model selection. The audit used both folders for duplicate screening and conflict exclusions before training. This is a filtered internal test set. Patient overlap, unmarked augmentation and prior use outside this run cannot be ruled out. The no-tumor sample is particularly small. Exclusions changed class frequencies substantially. The results cannot establish clinical performance.

## Comparison protocol

Windows CPU, Python 3.14.7, TensorFlow 2.22.0, Keras 3.15.1, OpenCV 5.1.0.95, seed 42, batch size 32, five TensorFlow intra-op threads and two inter-op threads. The initial pilot passed directory-ordered rows to a 1,024-item shuffle buffer. This could bias late batches toward some labels. The default pipeline now permutes the complete list before buffer shuffling. The following commands reproduce the original ordering in fresh directories. Do not retest an already inspected cohort to optimize the model.

```sh
python data.py
python train.py --arch cnn --run model/cnn --cache --epochs-head 6 --ordered-pilot
python train.py --run model/resnet --epochs-head 1 --epochs-finetune 0 --ordered-pilot
python compare.py model/cnn model/resnet
python evaluate.py --run model/resnet
```

| Validation run | Accuracy | Macro precision | Macro recall | Macro F1 | ECE |
|---|---:|---:|---:|---:|---:|
| [CNN, 6 epochs](results/cnn/metrics.json) | 0.4472 | 0.4079 | 0.4255 | 0.3513 | 0.0861 |
| [ResNet50, 1 epoch with frozen backbone](results/resnet/metrics.json) | 0.5707 | 0.7127 | 0.6159 | 0.5620 | 0.1251 |

ResNet50 had the highest validation macro F1. Only its classification head was trained. The CNN never correctly classified a validation glioma. The experiments have different budgets and only one seed. EfficientNetB0 is implemented but was not benchmarked. No claim of architecture superiority is warranted. For a follow-up study, fix the training budget and subject-level folds in advance, repeat across seeds and reserve a separate external cohort.

The local manifest SHA-256 is `5d85377312cdbdd45762c33e37aae9f71536ce92c7d21325bd34412277f387f0`. The evaluated ResNet50 SHA-256 is `6e4016314c371d1340158c1595e76cdfec3f32e1ec3f18b26a35b28478858f89`. Weights and image-level errors are excluded from Git. Aggregate results are in results/.


## Held-out results

[Full metrics and calibration bins](results/resnet/test.json) ? [Confusion matrix](results/resnet/confusion_matrix.png) ? [Training curves](results/resnet/accuracy_loss.png)

The selected model classified 391 of 720 images correctly (54.31%). Macro precision was 0.5803, recall 0.6184, F1 0.4505 and one-vs-rest ROC-AUC 0.8828. Weighted F1 was 0.4954. Metrics describe individual slices.

| Class | Precision | Recall | F1 | ROC-AUC | Images |
|---|---:|---:|---:|---:|---:|
| Glioma | 0.9600 | 0.2491 | 0.3956 | 0.8385 | 289 |
| Meningioma | 0.5965 | 0.2394 | 0.3417 | 0.7772 | 142 |
| No tumor | 0.2255 | 1.0000 | 0.3680 | 0.9891 | 23 |
| Pituitary | 0.5391 | 0.9850 | 0.6968 | 0.9265 | 266 |

### Confusion matrix

Rows are reference labels. Columns are predictions.

| Reference | Glioma | Meningioma | No tumor | Pituitary |
|---|---:|---:|---:|---:|
| Glioma | 72 | 23 | 62 | 132 |
| Meningioma | 3 | 34 | 13 | 92 |
| No tumor | 0 | 0 | 23 | 0 |
| Pituitary | 0 | 0 | 4 | 262 |

### Error analysis

- The model predicted pituitary for 486 images, including 132 gliomas and 92 meningiomas. These two confusions account for 224 of 329 errors.
- Of 102 no-tumor predictions, 79 had a tumor reference label. The highest-confidence error was a glioma labeled no tumor at 98.82%. Perfect recall on just 23 no-tumor examples gives a misleading impression in isolation.
- The multiclass Brier score was 0.6067. Top-label ECE was 0.1386. For the 99 scores in the 60 to 70 percent bin, mean confidence was 65.26% and accuracy was 37.37%. Confidence is unreliable even above the interface warning threshold. ROC-AUC measures score ranking and cannot establish accuracy at the chosen decision rule.
- These findings rule out diagnostic use. Review errors and source artifacts with an appropriate domain expert before designing the next study. Fit any calibrator on a separate development subset and evaluate on new data.

## Verification

Eight local unittest cases passed with CHECK_RUN=1 and MODEL_DIR=model/resnet. These exercised file validation, split grouping, metrics, preprocessing, Grad-CAM, request limits, user isolation and the trained checkpoint through Flask's API, upload form and model page. The initial Windows integration run stalled under memory pressure during Docker export. The successful repeat used TF_NUM_INTRAOP_THREADS=1, TF_NUM_INTEROP_THREADS=1, OMP_NUM_THREADS=1 and TF_ENABLE_ONEDNN_OPTS=0. These are the Windows inference defaults. Training and held-out scoring used oneDNN and the thread counts above. Minor floating point differences are possible.

The CPU image brain-mri:research built successfully using a temporary Windows trust bundle as a BuildKit secret for pip. In a network-disabled container with the run mounted read-only, Flask GET /health returned HTTP 200 and ready. TensorFlow logged a CUDA initialization warning on the CPU host. This verified loading, not network throughput. Remote Actions, GPU, Colab, MLflow and browser viewport testing were not run.
A separate synthetic cycle passed manifest preparation, one CNN epoch using the new default shuffle, evaluation and CLI heatmap export. Synthetic scores were excluded from the research results.
