"""Create a tiny synthetic MRI-like dataset to smoke-test the pipeline (NOT for real training)."""
import os
import cv2, numpy as np
root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "smoke", "synthetic")
os.makedirs(root, exist_ok=False)
rng = np.random.default_rng(0)
for split, n in (("Training", 14), ("Testing", 4)):
    for k, cls in enumerate(["glioma", "meningioma", "notumor", "pituitary"]):
        d = os.path.join(root, split, cls); os.makedirs(d, exist_ok=True)
        for i in range(n):
            img = rng.integers(0, 75, (256, 256), dtype=np.uint8)
            cv2.ellipse(img, (128, 128), (95, 115), 0, 0, 360, int(rng.integers(90, 130)), -1)
            if cls != "notumor":
                c = {"glioma": (100, 100), "meningioma": (170, 70), "pituitary": (128, 190)}[cls]
                cv2.circle(img, (c[0] + int(rng.integers(-8, 8)), c[1] + int(rng.integers(-8, 8))), 22, 230, -1)
            texture = cv2.resize(rng.integers(0, 255, (8, 8), dtype=np.uint8), img.shape)
            img = cv2.addWeighted(img, 0.55, texture, 0.45, 0)
            cv2.imwrite(os.path.join(d, f"{cls}_{i}.jpg"), img)
print("dummy dataset written to", root)
