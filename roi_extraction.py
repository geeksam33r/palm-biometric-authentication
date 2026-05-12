"""
roi_extraction.py — Extract Palm ROI from Raw Dataset Images
=============================================================
FIX (BUG 8): Replaced hard 30%–70% center crop with skin-detection
based crop. Falls back to a tighter center crop when skin detection fails.
"""

import cv2
import numpy as np
import os

INPUT_FOLDER  = "dataset"
OUTPUT_FOLDER = "roi"
IMG_SIZE      = (128, 128)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def extract_palm_roi(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0,   20, 50],  dtype=np.uint8)
    upper1 = np.array([25, 180, 255], dtype=np.uint8)
    lower2 = np.array([160, 20, 50],  dtype=np.uint8)
    upper2 = np.array([180, 180, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 2000:
            x, y, w, h = cv2.boundingRect(largest)
            if 0.4 <= w / float(h) <= 1.8:
                pad = 15
                fh, fw = img_bgr.shape[:2]
                return img_bgr[max(0, y - pad):min(fh, y + h + pad),
                               max(0, x - pad):min(fw, x + w + pad)]

    # Fallback: tighter center crop
    h, w = img_bgr.shape[:2]
    return img_bgr[int(h * 0.20):int(h * 0.80),
                   int(w * 0.25):int(w * 0.75)]


def preprocess(roi_bgr):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMG_SIZE)
    return cv2.equalizeHist(gray)


total_ok = total_fail = 0
for user in sorted(os.listdir(INPUT_FOLDER)):
    user_path = os.path.join(INPUT_FOLDER, user)
    if not os.path.isdir(user_path):
        continue
    print(f"\nProcessing user: {user}")
    out_dir = os.path.join(OUTPUT_FOLDER, user)
    os.makedirs(out_dir, exist_ok=True)
    count = 0
    for img_name in sorted(os.listdir(user_path)):
        img = cv2.imread(os.path.join(user_path, img_name))
        if img is None:
            print(f"  ❌ Failed to load: {img_name}")
            total_fail += 1
            continue
        roi = extract_palm_roi(img)
        if roi is None or roi.size == 0:
            total_fail += 1
            continue
        cv2.imwrite(os.path.join(out_dir, img_name), preprocess(roi))
        count += 1
    print(f"  ✔ {count} images for '{user}'")
    total_ok += count

print(f"\n🎉 Done. Processed: {total_ok} | Failed: {total_fail}")
