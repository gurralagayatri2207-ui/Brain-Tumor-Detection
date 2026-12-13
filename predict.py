"""Command-line prediction with Grad-CAM.

    python predict.py path/to/mri.jpg            # prints result, saves <name>_gradcam.png
"""
import os

if os.name == "nt":
    # Conservative defaults for memory-constrained Windows inference.
    for key in ("TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import sys

import cv2


import config
from model_utils import load_checkpoint, predict

if len(sys.argv) < 2:
    sys.exit("Usage: python predict.py <image>")

model, classes = load_checkpoint()
print("Research only. Grad-CAM is not tumor localization.")
for path in sys.argv[1:]:
    r = predict(model, classes, path)
    name, desc = config.CLASS_INFO.get(r["label"], (r["label"], ""))
    print(f"\n{path}\n  Prediction : {name} ({r['confidence']*100:.2f}%)")
    for c, p in sorted(r["probabilities"].items(), key=lambda kv: -kv[1]):
        print(f"    {c:<11} {p*100:6.2f}%")
    if not r["looks_like_mri"]:
        print("  Warning: this does not look like a brain MRI scan.")
    cv2.imwrite(os.path.splitext(path)[0] + "_heatmap.png", r["heatmap"])
    out = os.path.splitext(path)[0] + "_gradcam.png"
    cv2.imwrite(out, cv2.cvtColor(r["gradcam"], cv2.COLOR_RGB2BGR))
    print("  Grad-CAM saved:", out)
