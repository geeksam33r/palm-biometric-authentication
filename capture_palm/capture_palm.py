"""
capture_palm/capture_palm.py — Register a New User via Webcam
==============================================================
FIX: Removed mediapipe dependency (was not in requirements, heavy install).
Uses OpenCV HSV skin detection — works offline, faster, smaller footprint.
Saves directly to dataset/<user>/ AND roi/<user>/ (preprocessed).
"""

import cv2
import numpy as np
import os
import sys
import time

IMG_SIZE = (128, 128)


def is_blurry(image, threshold=80):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


def detect_palm_bbox(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0,   20, 50],  dtype=np.uint8)
    upper1 = np.array([25, 180, 255], dtype=np.uint8)
    lower2 = np.array([160, 20, 50],  dtype=np.uint8)
    upper2 = np.array([180, 180, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 8000:
        return None

    x, y, w, h = cv2.boundingRect(largest)
    if not (0.4 <= w / float(h) <= 1.7):
        return None

    pad = 20
    fh, fw = frame.shape[:2]
    return (max(0, x - pad), max(0, y - pad),
            min(fw, x + w + pad), min(fh, y + h + pad))


def save_pair(img_bgr, raw_path, roi_path):
    cv2.imwrite(raw_path, cv2.resize(img_bgr, (224, 224)))
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMG_SIZE)
    gray = cv2.equalizeHist(gray)
    cv2.imwrite(roi_path, gray)


def main():
    user = input("Enter user name (no spaces): ").strip()
    if not user:
        print("[ERROR] Empty name.")
        sys.exit(1)

    dataset_dir = os.path.join("dataset", user)
    roi_dir     = os.path.join("roi",     user)
    os.makedirs(dataset_dir, exist_ok=True)
    os.makedirs(roi_dir,     exist_ok=True)

    target  = 50
    interval = 1.5
    existing = len([f for f in os.listdir(dataset_dir) if f.endswith(".jpg")])
    count = existing

    print(f"\n[INFO] Saving to dataset/{user}/ and roi/{user}/")
    print(f"[INFO] Existing: {existing}. Target: {target}.")
    print( "  Camera in 2 seconds. Hold palm flat, facing camera.\n")
    time.sleep(2)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    last_capture = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        display = frame.copy()
        fh, fw = frame.shape[:2]

        bbox = detect_palm_bbox(frame)
        if bbox:
            x1, y1, x2, y2 = bbox
            crop = frame[y1:y2, x1:x2]
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display, "Palm detected", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            now = time.time()
            if now - last_capture >= interval:
                if is_blurry(crop):
                    cv2.putText(display, "Too blurry — hold still",
                                (20, fh - 50), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (0, 100, 255), 2)
                else:
                    fname = f"palm_{count}.jpg"
                    save_pair(crop,
                              os.path.join(dataset_dir, fname),
                              os.path.join(roi_dir, fname))
                    count += 1
                    last_capture = now
                    print(f"  Captured {count}/{target}: {fname}")
                    display[:] = cv2.addWeighted(
                        display, 0.6,
                        np.full_like(display, (0, 200, 0)), 0.4, 0)
        else:
            cv2.putText(display, "Show your open palm", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        bar_w = int((count / target) * fw)
        cv2.rectangle(display, (0, fh - 20), (bar_w, fh), (0, 200, 0), -1)
        cv2.putText(display, f"Images: {count}/{target}  (ESC to stop)",
                    (10, fh - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1)
        cv2.imshow("Palm Capture", display)

        if count >= target:
            break
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[DONE] User '{user}' has {count} images.")
    print(f"       Run: python train_model.py\n")


if __name__ == "__main__":
    main()
