"""Command-line prediction with Grad-CAM.

    python predict.py path/to/mri.jpg            # prints result, saves <name>_gradcam.png
"""
import os
import sys

import cv2
import tensorflow as tf

import config
from model_utils import load_class_names, predict

if len(sys.argv) < 2:
    sys.exit("Usage: python predict.py <image>")

model = tf.keras.models.load_model(config.MODEL_PATH)
classes = load_class_names()
for path in sys.argv[1:]:
    r = predict(model, classes, path)
    name, desc = config.CLASS_INFO.get(r["label"], (r["label"], ""))
    print(f"\n{path}\n  Prediction : {name} ({r['confidence']*100:.2f}%)")
    for c, p in sorted(r["probabilities"].items(), key=lambda kv: -kv[1]):
        print(f"    {c:<11} {p*100:6.2f}%")
    if not r["looks_like_mri"]:
        print("  Warning: this does not look like a brain MRI scan.")
    out = os.path.splitext(path)[0] + "_gradcam.png"
    cv2.imwrite(out, cv2.cvtColor(r["gradcam"], cv2.COLOR_RGB2BGR))
    print("  Grad-CAM saved:", out)
