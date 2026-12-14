# Brain MRI slice classification

**Research and education only. This is not a clinical diagnostic system.** Use authorized, de-identified JPEG or PNG slices only. A four-class score cannot rule out disease. This project does not process DICOM volumes, segment tumors or make patient-level predictions.

**Local CPU pilot** | Frozen ResNet50 backbone, one head epoch, 391/720 correct (54.31%), macro F1 0.4505. The model classified 79 tumor-labeled slices as no tumor. No patient identifiers were available.

See [the audit and pilot report](REPORT.md) for the local data, protocol, measured results and limitations. Images, manifests, SQLite records and weights stay local. A fresh checkout needs a dataset and training run or a trusted compatible run directory.

## Application Demo

**Research and education only. This application is not a clinical diagnostic system.**

These screenshots show a separate five-epoch CNN run on the [7,023-image public dataset](https://www.kaggle.com/dsv/2645886). The ResNet50 pilot above used a different collection. The two runs cannot be compared directly.

The dataset labels this slice as glioma. The CNN incorrectly ranked the pituitary class first at 46.98%, triggering the low-confidence warning. Softmax scores do not measure clinical risk.

![Four-class scores and low-confidence warning](docs/screenshots/classification.png)

<details>
<summary>MRI slice upload and preview</summary>

The upload form previews a public example before analysis. The study code is synthetic.

![MRI slice upload and preview](docs/screenshots/mri-upload.png)

</details>

<details>
<summary>Grad-CAM for the incorrect prediction</summary>

The input, activation map and overlay show which regions influenced the predicted class. The highlighted areas do not establish tumor location or boundaries.

![Grad-CAM for the incorrect prediction](docs/screenshots/grad-cam.png)

</details>

<details>
<summary>CNN test performance</summary>

The selected checkpoint reached 76.92% accuracy and 0.751 macro F1 on 572 held-out slices. Only 13 carried the no-tumor label. Patient IDs were unavailable, so these are image-level results.

![CNN test performance](docs/screenshots/test-performance.png)

</details>

## Environment

From this repository root, use Python 3.12 in a fresh environment. On Windows use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. On Linux use `python3.12 -m venv .venv` and `source .venv/bin/activate`.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
```

For optional NVIDIA training on Linux or WSL2 with a compatible driver, install `requirements-gpu.txt` instead. Verify devices with `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"`. The Colab notebook is an alternative training entry point. Transfer learning downloads ImageNet weights on first use. The CNN works offline after dependency installation.

## Dataset and rights

The intended source is Masoud Nickparvar's [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset). The [7,023-image version](https://www.kaggle.com/dsv/2645886) lists CC0. The local 7,200-image collection has a different count and contains marked augmentations. Its exact version, license, consent basis and source lineage are unverified. Confirm rights independently before sharing or reusing it. Record the archive version, checksum and applicable terms with each study. Do not commit data or credentials.

Extract into the following layout. Each directory holds files for that class.

```text
dataset/
  Training/{glioma,meningioma,notumor,pituitary}/
  Testing/{glioma,meningioma,notumor,pituitary}/
```

Run `python data.py --patients patients.csv` when stable, pseudonymous subject IDs exist. Supply a CSV with columns `path,patient_id`, one row per valid image, e.g. `Training/glioma/a.jpg,S001`, reusing the same ID across all visits, sources and slices for a subject. Otherwise run `python data.py` for an exploratory image-level study. Never infer IDs from sequential filenames. Inspect the private `manifest.json` before training. Paths, group assignments, SHA-256 values, counts, candidate pairs and exclusion reasons are recorded. Preserve this file unchanged for all runs.

The audit decodes single-frame files, checks extension against format, applies EXIF orientation and rejects files over 10 MiB or 16 MP. It links identical decoded RGB pixels and 64-bit DCT perceptual hashes within four bits, including transitive links. It excludes marked aug files and conflicting clusters and retains one representative per remaining cluster with Training priority. Any test group connected to Training is removed from evaluation. Patient IDs merge related groups. Validation uses the first seeded, stratified group fold of seven from Training. No test image is used by fit or early stopping. This procedure changes class prevalence and can miss transformed copies or merge different slices. Review exclusions before freezing a protocol. The pair search is quadratic.

## Train, select and evaluate

Use a new run directory each time. Optional `--root` and `--manifest` arguments support other datasets. The following is a prospective comparison protocol. For the CPU pilot commands see [REPORT.md](REPORT.md).

```sh
python train.py --arch cnn --run model/cnn42 --epochs-head 25
python train.py --arch resnet50 --run model/resnet42
python train.py --arch efficientnet --run model/efficient42
python compare.py model/cnn42 model/resnet42 model/efficient42
```

- Decode to RGB and bilinearly resize to 224 x 224 in all paths. This stretches non-square images. ResNet50 uses Keras BGR mean subtraction. EfficientNetB0 includes internal preprocessing. The small CNN pools to 56 x 56 and scales by 1/255 before three convolution blocks.
- Training alone uses small rotations, translations and zoom, training-frequency class weights, categorical cross-entropy and Adam. ResNet50 preserves GAP, Dense(256, ReLU), dropout 0.5 and softmax. Both pretrained networks train the head at 1e-4 for up to 10 epochs then tune conv5 or block7 with frozen batch normalization at 1e-5 for up to 15. CNN and random initialization use one stage at 1e-3. Use `--no-imagenet` for random initialization. Set `--batch` for memory limits and `--cache` only with enough RAM.
- Seed 42 and deterministic TensorFlow operations are enabled. Record platform, package freeze and Git revision for replication. Device and library differences may affect results. Repeat across prespecified seeds with the same frozen manifest before drawing architecture conclusions.
- Reduce learning rate after two stalled epochs and stop after five. Lowest validation loss selects the checkpoint across stages. Compare runs by validation macro F1. Optional `python -m pip install mlflow` and `python compare.py model/cnn42 model/resnet42 --mlflow` log only parameters and aggregate validation scores to the configured tracking store. Local run JSON, stage CSVs and plots work independently.
- Lock one run before testing. For example, **only if resnet42 was selected**, run `python evaluate.py --run model/resnet42`. It verifies the manifest and checkpoint hashes and refuses an existing test directory. It cannot prevent reuse across other runs. Do not tune against these results. A new independent cohort is needed after exploratory test analysis.

Each run contains `best.keras`, class order, parameters, training curves and validation results. Evaluation adds `test/metrics.json`, a confusion matrix (true rows), ordered probabilities and labels in NPZ format, and private errors ranked by confidence. Metrics include macro and weighted averages, per-class one-vs-rest ROC-AUC (null if undefined), unscaled multiclass Brier score and top-label expected calibration error with ten equal-width bins. Undefined precision/recall use zero. No calibration model is fitted.

## Local application

Set MODEL_DIR to a trusted run containing best.keras, class_indices.json, run.json and validation/metrics.json. Optional test metrics and plots enable the performance page. Restart after switching runs. In PowerShell, for example, use `$env:MODEL_DIR="model/resnet42"`. For Linux use `export MODEL_DIR=model/resnet42`. Environment variables are read from the process. The .env example is intended for Docker.

```sh
python predict.py path/to/deidentified.jpg
python app/app.py
```

On Windows, inference defaults to a single CPU thread with oneDNN disabled. To run the same integration tests in PowerShell, set `$env:CHECK_RUN="1"`, `$env:TF_NUM_INTRAOP_THREADS="1"`, `$env:TF_NUM_INTEROP_THREADS="1"`, `$env:OMP_NUM_THREADS="1"` and `$env:TF_ENABLE_ONEDNN_OPTS="0"` before starting Python. The CLI writes heatmap and overlay PNGs beside the file. Open http://127.0.0.1:5000, register and sign in. The browser stores resized inputs and overlays with an optional anonymous study code, scores and time. History and deletion are owner-scoped. The MRI appearance check is only a grayscale/background heuristic. The 60% warning is illustrative. Grad-CAM weights final feature maps with predicted softmax gradients. Saturation can give weak or blank maps. Relative colors can reflect background or acquisition artifacts and have no validated localization meaning.

For scripted use, maintain a cookie session. Register via the browser first. The example uses Python requests with credentials supplied via environment variables.

```python
import os, requests
s = requests.Session()
base = "http://127.0.0.1:5000"
def csrf():
    return s.get(base + "/api/csrf").json()["csrf"]
r = s.post(base + "/login", data=dict(email=os.environ["EMAIL"],
           password=os.environ["PASSWORD"], csrf=csrf()), allow_redirects=False)
assert r.status_code == 302
with open("slice.png", "rb") as f:
    r = s.post(base + "/api/predict", headers={"X-CSRF-Token": csrf()},
               files={"image": ("slice.png", f, "image/png")})
r.raise_for_status()
print(r.json()["probabilities"])
```

The API returns label, confidence, probabilities, appearance flag and base64 heatmap and overlay PNGs without adding history. Requests including multipart overhead must fit 10 MiB. Errors include 400 for invalid images, 401 for missing login, 403 for invalid CSRF, 413 for excess size and 503 for unavailable inference. GET /health verifies model loading. The app uses an ephemeral signing key if SECRET_KEY is unset.

## CPU container

Copy .env.example to .env and set SECRET_KEY to a random value from `python -c "import secrets; print(secrets.token_hex(32))"`. Adjust the bind mount for your selected run.

```sh
docker build -t brain-mri:research .
docker run --rm --env-file .env -p 127.0.0.1:8080:8080 -v "$PWD/model/resnet42:/srv/model:ro" -v mri-state:/srv/state brain-mri:research
```

Use http://127.0.0.1:8080/health. The non-root Waitress process uses a single loaded model and serializes inference. Keep the demo private. Before network exposure add TLS, set COOKIE_SECURE=1, restrict registration, rate-limit authentication and inference, secure storage and backups, and define retention and access policies. SQLite and stored images are unencrypted. File removal does not erase backups. No clinical, regulatory or production security validation has been performed.

## CI and smoke tests

With MODEL_DIR configured, set CHECK_RUN=1 to include live checkpoint, API and browser inference in unittest. GitHub Actions runs unittest and an offline synthetic CNN cycle on Python 3.12. See [.github/workflows/ci.yml](.github/workflows/ci.yml) for commands. The generator writes only to a fresh smoke/synthetic directory. Synthetic scores have no research meaning.
