# Abnormal Brain Tumor Detection using ResNet-50

A complete, working implementation of the Batch-15 project report: a ResNet-50 transfer-learning model that classifies brain MRI scans into **Glioma, Meningioma, Pituitary tumor, or No tumor**. It shows Grad-CAM heatmaps of the regions behind each prediction, and it runs in a Flask web app with login, scan history and a model-performance page.

> For academic/research use only. This is not a medical diagnostic device.

## Project structure

```
brain_tumor/
├── config.py               # paths, image size, epochs, learning rates, class names
├── model_utils.py          # ResNet50 model, preprocessing, prediction, Grad-CAM, MRI sanity check
├── train.py                # 2-stage training + evaluation (report, confusion matrix, curves)
├── predict.py              # command-line prediction with Grad-CAM image
├── Train_on_Colab.ipynb    # train on a free Colab GPU (recommended)
├── requirements.txt
├── app/
│   ├── app.py              # Flask web app + JSON API
│   ├── templates/          # login, register, scan, history, model pages
│   └── static/style.css
├── model/                  # trained model + reports go here
├── dataset/                # Training/ and Testing/ folders go here
└── scripts/make_dummy_dataset.py   # tiny synthetic data, only to smoke-test the code
```

## 1. Setup (Windows / Linux / macOS, Python 3.10–3.12)

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

## 2. Get the dataset

Download the **Brain Tumor MRI Dataset** from Kaggle (masoudnickparvar/brain-tumor-mri-dataset), about 7,000 images. Unzip it so that you have:

```
dataset/Training/glioma, meningioma, notumor, pituitary
dataset/Testing/glioma, meningioma, notumor, pituitary
```

## 3. Train the model

**Option A: Google Colab (recommended, free GPU, ~25 min)**
Open `Train_on_Colab.ipynb` in Colab, set the runtime to GPU, and run all cells. Download `model.zip` and extract it into the project so that `model/resnet50_brain_tumor.keras` exists.

**Option B: local**
```bash
python train.py                                   # full run (slow on CPU)
python train.py --epochs-head 5 --epochs-finetune 5   # shorter run
```

Training follows the report:
- Images are 224×224, batch size 32, with augmentation (rotation, zoom, shift, flip, brightness).
- Stage 1: the ResNet-50 backbone is frozen and only GAP → Dense(256) → Dropout → Dense(4, softmax) is trained, using Adam at 1e-4.
- Stage 2: the `conv5` block is unfrozen and fine-tuned, using Adam at 1e-5.
- Class weights correct for class imbalance. EarlyStopping, ReduceLROnPlateau and best-model checkpointing are used.
- Outputs are written to `model/reports/`: `classification_report.txt`, `confusion_matrix.png`, `accuracy_loss.png` and `metrics.json`.

With ImageNet weights on the full Kaggle dataset, this setup typically reaches about 95% or higher test accuracy.

## 4. Run the web app

```bash
python app/app.py
```
Open http://127.0.0.1:5000, register, log in and upload an MRI.

| Page | What it does |
|---|---|
| **New scan** | Drag-and-drop upload. Shows the prediction, the confidence, probability bars for all 4 classes, and the original and Grad-CAM images side by side. It warns on low confidence or on non-MRI images. |
| **History** | Lists every scan with thumbnails, patient ID, result and date. Shows per-class counts. Scans can be deleted. |
| **Model** | Shows the architecture, test accuracy, per-class precision/recall/F1, the confusion matrix and the training curves. |

**REST API** (for Postman or other front-ends):
```bash
curl -F "image=@scan.jpg" http://127.0.0.1:5000/api/predict
# → {"label":"glioma","confidence":0.97,"probabilities":{...},"looks_like_mri":true,"gradcam_png_base64":"..."}
```

## 5. Command-line prediction

```bash
python predict.py path/to/scan.jpg
```
This prints the class probabilities and saves `scan_gradcam.png` next to the image.

## Testing the code without the real dataset

```bash
python scripts/make_dummy_dataset.py
python train.py --no-imagenet --epochs-head 1 --epochs-finetune 1
python app/app.py
```
This only checks that everything runs. The resulting model is meaningless. Delete `dataset/` and `model/` contents before real training.

## Notes
- The model uses Keras' `resnet50.preprocess_input`. This is the correct normalization for ImageNet ResNet-50 and gives better accuracy than dividing by 255.
- Grad-CAM uses the last convolutional layer, `conv5_block3_out`, as in the report.
- To change the epochs, learning rates or confidence threshold, edit `config.py`.
