"""Model building, preprocessing, prediction and Grad-CAM (shared by train.py and the web app)."""
import json

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input

import config


def build_model(num_classes=4, weights="imagenet"):
    """ResNet50 backbone + GAP + Dense(256) + Dropout + softmax (as in the report).

    Built with a flat functional graph so Grad-CAM can reach `conv5_block3_out` directly.
    """
    inputs = layers.Input(shape=(*config.IMG_SIZE, 3), name="image")
    base = ResNet50(weights=weights, include_top=False, input_tensor=inputs)
    base.trainable = False
    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dense(256, activation="relu", name="fc256")(x)
    x = layers.Dropout(0.5, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return models.Model(inputs, outputs, name="resnet50_brain_tumor")


def unfreeze_top(model, from_layer_prefix="conv5_"):
    """Unfreeze the last ResNet stage for fine-tuning; keep BatchNorm frozen."""
    for layer in model.layers:
        if layer.name.startswith(from_layer_prefix) and not isinstance(layer, layers.BatchNormalization):
            layer.trainable = True


def load_image(path_or_bytes):
    """Return (original RGB uint8 image resized to IMG_SIZE, model-ready batch)."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        arr = np.frombuffer(path_or_bytes, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        bgr = cv2.imread(path_or_bytes, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("File is not a readable image")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, config.IMG_SIZE)
    batch = preprocess_input(np.expand_dims(rgb.astype("float32"), 0))
    return rgb, batch


def looks_like_mri(rgb):
    """Cheap sanity check: brain MRIs are (near) grayscale with a dark background.

    Catches obvious wrong uploads (selfies, screenshots, colorful photos).
    """
    img = rgb.astype("float32")
    channel_spread = np.mean(np.max(img, axis=2) - np.min(img, axis=2))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dark_ratio = np.mean(gray < 40)
    return channel_spread < 25 and dark_ratio > 0.15


def load_class_names():
    with open(config.CLASSES_PATH) as f:
        idx = json.load(f)  # {"glioma": 0, ...}
    return [name for name, _ in sorted(idx.items(), key=lambda kv: kv[1])]


def make_gradcam_heatmap(batch, model, last_conv_layer_name=config.LAST_CONV_LAYER, pred_index=None):
    grad_model = tf.keras.models.Model(
        model.input, [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(batch)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    grads = tape.gradient(class_channel, conv_outputs)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.squeeze(conv_outputs[0] @ pooled[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    heatmap = heatmap / max_val if max_val > 0 else heatmap
    return heatmap.numpy()


def overlay_heatmap(rgb, heatmap, alpha=0.4):
    h = cv2.resize(heatmap, (rgb.shape[1], rgb.shape[0]))
    h = cv2.applyColorMap(np.uint8(255 * h), cv2.COLORMAP_JET)
    h = cv2.cvtColor(h, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb, 1 - alpha, h, alpha, 0)


def predict(model, class_names, path_or_bytes, with_gradcam=True):
    rgb, batch = load_image(path_or_bytes)
    probs = model.predict(batch, verbose=0)[0]
    idx = int(np.argmax(probs))
    result = {
        "label": class_names[idx],
        "confidence": float(probs[idx]),
        "probabilities": {c: float(p) for c, p in zip(class_names, probs)},
        "looks_like_mri": bool(looks_like_mri(rgb)),
        "image": rgb,
    }
    if with_gradcam:
        heat = make_gradcam_heatmap(batch, model, pred_index=idx)
        result["gradcam"] = overlay_heatmap(rgb, heat)
    return result
