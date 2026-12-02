"""Shared settings for training and the web app."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset layout (Kaggle "Brain Tumor MRI Dataset" by Masoud Nickparvar):
#   dataset/Training/{glioma,meningioma,notumor,pituitary}/*.jpg
#   dataset/Testing/{glioma,meningioma,notumor,pituitary}/*.jpg
TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "Training")
TEST_DIR = os.path.join(BASE_DIR, "dataset", "Testing")

MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "resnet50_brain_tumor.keras")
CLASSES_PATH = os.path.join(MODEL_DIR, "class_indices.json")
REPORTS_DIR = os.path.join(MODEL_DIR, "reports")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_HEAD = 10        # stage 1: train new top layers, ResNet50 frozen
EPOCHS_FINETUNE = 15    # stage 2: unfreeze last ResNet block and fine-tune
LR_HEAD = 1e-4
LR_FINETUNE = 1e-5
LAST_CONV_LAYER = "conv5_block3_out"   # used by Grad-CAM

# Friendly names + short descriptions shown in the UI
CLASS_INFO = {
    "glioma": ("Glioma", "Tumor arising from glial cells of the brain or spine."),
    "meningioma": ("Meningioma", "Tumor arising from the meninges, the membranes around the brain."),
    "pituitary": ("Pituitary Tumor", "Growth in the pituitary gland at the base of the brain."),
    "notumor": ("No Tumor", "No tumor pattern detected in this MRI slice."),
}

# Predictions below this confidence are flagged as uncertain
CONFIDENCE_THRESHOLD = 0.60
