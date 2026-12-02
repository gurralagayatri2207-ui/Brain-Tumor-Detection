"""Train the ResNet50 brain tumor classifier.

Usage:
    python train.py                      # full training (2 stages)
    python train.py --epochs-head 3 --epochs-finetune 2   # quick run

Outputs (in model/):
    resnet50_brain_tumor.keras, class_indices.json,
    reports/accuracy_loss.png, reports/confusion_matrix.png,
    reports/classification_report.txt, reports/metrics.json
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import config
from model_utils import build_model, unfreeze_top


def make_generators(val_split=0.15):
    # Augmentation: rotation, zoom, shifts, flips (as described in the report)
    train_aug = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=15, zoom_range=0.15,
        width_shift_range=0.1, height_shift_range=0.1,
        horizontal_flip=True, brightness_range=(0.85, 1.15),
        validation_split=val_split,
    )
    plain = ImageDataGenerator(preprocessing_function=preprocess_input, validation_split=val_split)
    common = dict(target_size=config.IMG_SIZE, batch_size=config.BATCH_SIZE, class_mode="categorical")
    train = train_aug.flow_from_directory(config.TRAIN_DIR, subset="training", shuffle=True, seed=42, **common)
    val = plain.flow_from_directory(config.TRAIN_DIR, subset="validation", shuffle=False, seed=42, **common)
    test = ImageDataGenerator(preprocessing_function=preprocess_input).flow_from_directory(
        config.TEST_DIR, shuffle=False, **common)
    return train, val, test


def plot_history(histories, path):
    acc, val_acc, loss, val_loss = [], [], [], []
    for h in histories:
        acc += h.history["accuracy"]; val_acc += h.history["val_accuracy"]
        loss += h.history["loss"]; val_loss += h.history["val_loss"]
    ep = range(1, len(acc) + 1)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1); plt.plot(ep, acc, label="Training"); plt.plot(ep, val_acc, label="Validation")
    plt.title("Accuracy"); plt.xlabel("Epoch"); plt.legend()
    plt.subplot(1, 2, 2); plt.plot(ep, loss, label="Training"); plt.plot(ep, val_loss, label="Validation")
    plt.title("Loss"); plt.xlabel("Epoch"); plt.legend()
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def evaluate(model, test, class_names):
    probs = model.predict(test, verbose=1)
    y_pred = np.argmax(probs, axis=1)
    y_true = test.classes
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion Matrix")
    plt.tight_layout(); plt.savefig(os.path.join(config.REPORTS_DIR, "confusion_matrix.png"), dpi=120); plt.close()

    with open(os.path.join(config.REPORTS_DIR, "classification_report.txt"), "w") as f:
        f.write(report)
    with open(os.path.join(config.REPORTS_DIR, "metrics.json"), "w") as f:
        json.dump({"accuracy": report_dict["accuracy"], "per_class": {c: report_dict[c] for c in class_names},
                   "confusion_matrix": cm.tolist(), "classes": class_names}, f, indent=2)
    print(report)
    return report_dict["accuracy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs-head", type=int, default=config.EPOCHS_HEAD)
    ap.add_argument("--epochs-finetune", type=int, default=config.EPOCHS_FINETUNE)
    ap.add_argument("--no-imagenet", action="store_true", help="random init (offline testing only)")
    args = ap.parse_args()

    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    train, val, test = make_generators()
    class_names = [c for c, _ in sorted(train.class_indices.items(), key=lambda kv: kv[1])]
    with open(config.CLASSES_PATH, "w") as f:
        json.dump(train.class_indices, f, indent=2)
    print("Classes:", class_names)

    # Class weights handle the dataset imbalance mentioned in the report
    weights = compute_class_weight("balanced", classes=np.unique(train.classes), y=train.classes)
    class_weight = dict(enumerate(weights))

    model = build_model(len(class_names), weights=None if args.no_imagenet else "imagenet")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
        ModelCheckpoint(config.MODEL_PATH, monitor="val_accuracy", save_best_only=True),
    ]

    # Stage 1: frozen backbone, train the new head
    model.compile(Adam(config.LR_HEAD), loss="categorical_crossentropy", metrics=["accuracy"])
    model.summary(print_fn=lambda s: None)
    h1 = model.fit(train, validation_data=val, epochs=args.epochs_head,
                   class_weight=class_weight, callbacks=callbacks)
    histories = [h1]

    # Stage 2: unfreeze conv5 block and fine-tune with a small learning rate
    if args.epochs_finetune > 0:
        unfreeze_top(model)
        model.compile(Adam(config.LR_FINETUNE), loss="categorical_crossentropy", metrics=["accuracy"])
        h2 = model.fit(train, validation_data=val, epochs=args.epochs_finetune,
                       class_weight=class_weight, callbacks=callbacks)
        histories.append(h2)

    model.save(config.MODEL_PATH)
    plot_history(histories, os.path.join(config.REPORTS_DIR, "accuracy_loss.png"))
    acc = evaluate(model, test, class_names)
    print(f"\nTest accuracy: {acc:.4f}\nModel saved to {config.MODEL_PATH}")


if __name__ == "__main__":
    tf.random.set_seed(42)
    main()
