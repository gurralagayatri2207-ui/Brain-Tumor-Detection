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


def classifier(architecture, weights):
    if architecture == "resnet50":
        model = build_model(weights=weights)
        if weights is None:
            for layer in model.layers:
                layer.trainable = True
        return model
    inputs = layers.Input((*config.IMG_SIZE, 3))
    if architecture == "efficientnet":
        base = tf.keras.applications.EfficientNetB0(include_top=False, weights=weights, input_tensor=inputs)
        base.trainable = weights is None
        x = layers.GlobalAveragePooling2D()(base.output)
    elif architecture == "cnn":
        x = layers.AveragePooling2D(4)(inputs)
        x = layers.Rescaling(1 / 255)(x)
        for width in (16, 32, 64):
            x = layers.Conv2D(width, 3, activation="relu", padding="same", name=f"conv{width}")(x)
            x = layers.MaxPooling2D()(x)
        x = layers.Flatten()(x)
        x = layers.Dense(64, activation="relu")(x)
    else:
        raise ValueError(architecture)
    x = layers.Dropout(0.3)(x)
    return models.Model(inputs, layers.Dense(4, activation="softmax")(x), name=architecture)


def architecture_of(model):
    return model.name.split("_")[0]


def preprocess(x, architecture):
    x = tf.cast(x, tf.float32)
    return preprocess_input(x) if architecture == "resnet50" else x


def load_image(source, architecture="resnet50"):
    from data import decode, resize
    from pathlib import Path
    if isinstance(source, np.ndarray):
        rgb = source
    elif isinstance(source, (bytes, bytearray)):
        rgb = decode(source, ".png" if source.startswith(b"\x89PNG") else ".jpg")
    else:
        path = Path(source)
        rgb = decode(path.read_bytes(), path.suffix)
    rgb = resize(rgb)
    return rgb, preprocess(rgb[None], architecture)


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
    from data import CLASSES
    if idx != {name:i for i,name in enumerate(CLASSES)}:
        raise ValueError("Unexpected label order")
    return CLASSES


def load_checkpoint():
    from data import digest
    from pathlib import Path
    root = Path(config.MODEL_DIR)
    classes = load_class_names()
    meta = json.loads((root / "run.json").read_text())
    validation = json.loads((root / "validation/metrics.json").read_text())
    if digest(Path(config.MODEL_PATH).read_bytes()) != validation["checkpoint_sha256"]:
        raise ValueError("Checkpoint mismatch")
    model = tf.keras.models.load_model(config.MODEL_PATH, compile=False)
    if (model.input_shape[1:] != (224,224,3) or model.output_shape[-1] != len(classes)
            or architecture_of(model) != meta["arch"]):
        raise ValueError("Invalid model")
    return model, classes


def make_gradcam_heatmap(batch, model, last_conv_layer_name=None, pred_index=None):
    last_conv_layer_name = last_conv_layer_name or {
        "cnn": "conv64", "resnet50": config.LAST_CONV_LAYER, "efficientnet": "top_activation"
    }[architecture_of(model)]
    grad_model = tf.keras.models.Model(
        model.input, [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        batch = tf.convert_to_tensor(batch)
        tape.watch(batch)
        conv_outputs, preds = grad_model(batch, training=False)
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
    rgb, batch = load_image(path_or_bytes, architecture_of(model))
    probs = model(batch, training=False).numpy()[0]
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
        result["heatmap"] = np.uint8(255 * cv2.resize(heat, config.IMG_SIZE))
        result["gradcam"] = overlay_heatmap(rgb, heat)
    return result
