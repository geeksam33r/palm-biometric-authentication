"""
authenticate.py — Real-time Palm Authentication
================================================
FIXES vs ORIGINAL:
  BUG 1: IndexError when only 1 user — guard with vote-based decision
  BUG 2: 'second_score - best_score > 0.2' was always False — removed
  BUG 3: Hardcoded threshold 0.03 ignored config.json — now reads config
  BUG 4: contrastive_loss missing from custom_objects — added
  BUG 5: cv2.waitKey(2000)+break closed instantly — replaced with state machine
  BUG 9: label_map int/string mismatch — keys are strings consistently
"""

import cv2
import numpy as np
import os
import sys
import json
import time
import tensorflow.keras.backend as K
from tensorflow.keras.models import load_model

# ── Custom Objects (must match training) ───────────────────────────────────────

def euclidean_distance(vects):
    x, y = vects
    return K.sqrt(K.maximum(K.sum(K.square(x - y), axis=1, keepdims=True),
                            K.epsilon()))


def contrastive_loss(y_true, y_pred):
    margin = 1.0
    y_true = K.cast(y_true, y_pred.dtype)
    return K.mean(y_true * K.square(y_pred) +
                  (1 - y_true) * K.square(K.maximum(margin - y_pred, 0)))


CUSTOM_OBJECTS = {
    "euclidean_distance": euclidean_distance,
    "contrastive_loss": contrastive_loss,
}

# ── Load Config ────────────────────────────────────────────────────────────────

CONFIG_PATH = "models/config.json"
MODEL_PATH  = "models/palm_siamese.keras"

if not os.path.exists(CONFIG_PATH) or not os.path.exists(MODEL_PATH):
    print(f"[ERROR] Model or config missing in models/")
    print( "        Run: python train_model.py")
    sys.exit(1)

with open(CONFIG_PATH) as f:
    config = json.load(f)

label_map = config["label_map"]                    # str-keyed: "0":"alice",...
threshold = float(config["threshold"])
IMG_SIZE  = tuple(config.get("img_size", [128, 128]))

print(f"[INFO] Threshold: {threshold:.3f}")
print(f"[INFO] Trained users in model: {list(label_map.values())}")

# ── Load Model ─────────────────────────────────────────────────────────────────

print("[INFO] Loading model ...")
model = load_model(MODEL_PATH, custom_objects=CUSTOM_OBJECTS, compile=False)
print("[INFO] Model loaded.")

# ── Load Authorised User Database ──────────────────────────────────────────────
# Only load reference images for users you want to grant access to.
# By default we load every user in roi/, but you can restrict via env var:
#    ALLOWED_USERS=mumma,nan python authenticate.py

DATA_PATH = "roi"
allowed = os.environ.get("ALLOWED_USERS", "").strip()
allowed_set = set(u.strip() for u in allowed.split(",") if u.strip()) if allowed else None

database = {}
if not os.path.isdir(DATA_PATH):
    print(f"[ERROR] '{DATA_PATH}/' folder not found.")
    sys.exit(1)

for user in sorted(os.listdir(DATA_PATH)):
    user_path = os.path.join(DATA_PATH, user)
    if not os.path.isdir(user_path):
        continue
    if allowed_set is not None and user not in allowed_set:
        continue

    images = []
    for fname in sorted(os.listdir(user_path)):
        if not fname.lower().endswith(('.jpg', '.png')):
            continue
        img = cv2.imread(os.path.join(user_path, fname), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, IMG_SIZE)
        img = cv2.equalizeHist(img)
        img = img.astype(np.float32) / 255.0
        images.append(img.reshape(1, IMG_SIZE[1], IMG_SIZE[0], 1))

    if images:
        database[user] = images[:15]   # cap references for speed

if not database:
    print("[ERROR] No users in database. Capture some palms first.")
    sys.exit(1)

print(f"[INFO] Loaded {len(database)} authorised user(s): {list(database.keys())}")

# ── Helpers ────────────────────────────────────────────────────────────────────

def preprocess_camera_roi(gray_roi):
    img = cv2.resize(gray_roi, IMG_SIZE)
    img = cv2.equalizeHist(img)
    img = img.astype(np.float32) / 255.0
    return img.reshape(1, IMG_SIZE[1], IMG_SIZE[0], 1)


def identify_palm(query_img):
    """Returns (best_user, best_score, scores_dict). Lower score = more similar."""
    user_scores = {}
    for user, refs in database.items():
        scores = [float(model.predict([query_img, ref], verbose=0)[0][0])
                  for ref in refs]
        # Median is robust against outliers from bad reference images
        user_scores[user] = float(np.median(scores))
    sorted_users = sorted(user_scores.items(), key=lambda x: x[1])
    best_user, best_score = sorted_users[0]
    return best_user, best_score, user_scores


def detect_palm(roi):
    """Returns (palm_present_bool, gray_image_or_None, contour_area)."""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 20, 50],  dtype=np.uint8)
    upper = np.array([25, 180, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    skin_ratio = np.sum(mask > 0) / mask.size
    if skin_ratio < 0.20:
        return False, None, 0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False, None, 0
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    if area < 5000:
        return False, None, area
    x, y, w, h = cv2.boundingRect(largest)
    if not (0.5 <= w / float(h) <= 1.8):
        return False, None, area
    return True, gray, area


# ── Main Loop ──────────────────────────────────────────────────────────────────

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n[INFO] Camera started.")
    print("       Place palm in the box. ESC=quit, SPACE=rescan.\n")

    STATE_WAITING, STATE_SCANNING, STATE_RESULT = "WAITING", "SCANNING", "RESULT"
    state            = STATE_WAITING
    result_text      = ""
    result_sub       = ""
    result_color     = (255, 255, 255)
    result_time      = 0
    RESULT_HOLD_SEC  = 3.0
    SCAN_NEEDED      = 5
    scan_frames      = 0
    scan_scores      = []

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        box_size = 300
        x1 = w // 2 - box_size // 2
        y1 = h // 2 - box_size // 2
        x2 = w // 2 + box_size // 2
        y2 = h // 2 + box_size // 2
        roi = frame[y1:y2, x1:x2]

        # ── Result hold state ──
        if state == STATE_RESULT:
            cv2.rectangle(frame, (x1, y1), (x2, y2), result_color, 3)
            cv2.putText(frame, result_text, (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, result_color, 3)
            cv2.putText(frame, result_sub, (20, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "SPACE = scan again | ESC = quit",
                        (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (200, 200, 200), 1)
            cv2.imshow("Palm Authentication", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key == 32 or (time.time() - result_time) > RESULT_HOLD_SEC:
                state, scan_frames, scan_scores = STATE_WAITING, 0, []
            continue

        # ── Detect & scan ──
        palm_ok, gray_roi, area = detect_palm(roi)
        box_color = (255, 0, 0)

        if not palm_ok:
            cv2.putText(frame, "Place palm in box", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            state, scan_frames, scan_scores = STATE_WAITING, 0, []

        else:
            state = STATE_SCANNING
            box_color = (0, 255, 255)

            query_img = preprocess_camera_roi(gray_roi)
            best_user, best_score, all_scores = identify_palm(query_img)
            scan_scores.append((best_user, best_score))
            scan_frames += 1

            progress = int((scan_frames / SCAN_NEEDED) * box_size)
            cv2.rectangle(frame, (x1, y2 + 5), (x1 + progress, y2 + 15),
                          (0, 255, 255), -1)
            cv2.putText(frame, f"Scanning... {scan_frames}/{SCAN_NEEDED}",
                        (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 255), 2)

            dy = 80
            for u, s in sorted(all_scores.items(), key=lambda x: x[1]):
                cv2.putText(frame, f"  {u}: {s:.3f}", (20, dy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (200, 200, 200), 1)
                dy += 22

            if scan_frames >= SCAN_NEEDED:
                votes = {}
                for u, _ in scan_scores:
                    votes[u] = votes.get(u, 0) + 1
                top_user = max(votes, key=votes.get)
                top_scores = [s for u, s in scan_scores if u == top_user]
                final_score = float(np.median(top_scores))

                print(f"[RESULT] User={top_user} | Score={final_score:.4f} | "
                      f"Threshold={threshold:.3f}")

                if final_score < threshold:
                    result_text  = "ACCESS GRANTED"
                    result_sub   = f"Welcome, {top_user}! (dist={final_score:.3f})"
                    result_color = (0, 220, 0)
                else:
                    result_text  = "ACCESS DENIED"
                    result_sub   = f"Unknown palm (dist={final_score:.3f})"
                    result_color = (0, 0, 220)

                state, result_time = STATE_RESULT, time.time()

        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
        cv2.putText(frame, "ESC = quit", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
        cv2.imshow("Palm Authentication", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == 32:
            state, scan_frames, scan_scores = STATE_WAITING, 0, []

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Session ended.")


if __name__ == "__main__":
    main()
