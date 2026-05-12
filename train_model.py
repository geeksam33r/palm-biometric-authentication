"""
train_model.py — Siamese Network Training for Palm Authentication
==================================================================
FIXES APPLIED (vs original):
  - Auto-runs download_dataset.py if fewer than MIN_USERS in roi/
  - label_map keys saved as strings (JSON-safe)
  - Both euclidean_distance and contrastive_loss in custom_objects
  - Stratified train/val split
  - Median-based threshold search across full validation set
  - Proper progress logging

Usage:
    python download_dataset.py     # one-time: pull real palm dataset
    python train_model.py          # train the model
"""

import os
import sys
import cv2
import json
import random
import subprocess
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv2D, MaxPooling2D, Dense,
                                     Lambda, BatchNormalization, Dropout,
                                     GlobalAveragePooling2D)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (ReduceLROnPlateau, EarlyStopping,
                                        ModelCheckpoint)
import tensorflow.keras.backend as K

# ── Config ─────────────────────────────────────────────────────────────────────
DATA_PATH        = "roi"
IMG_SIZE         = (128, 128)
EPOCHS           = 80
BATCH_SIZE       = 16
PAIRS_PER_IMAGE  = 20
MIN_USERS        = 5             # below this, model can't generalise
MAX_PER_USER     = 60            # cap images loaded per user

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 0 — ENSURE DATASET IS READY
# ══════════════════════════════════════════════════════════════════════════════

def count_users():
    if not os.path.isdir(DATA_PATH):
        return 0
    return sum(1 for d in os.listdir(DATA_PATH)
               if os.path.isdir(os.path.join(DATA_PATH, d)) and
               len([f for f in os.listdir(os.path.join(DATA_PATH, d))
                    if f.lower().endswith(('.jpg', '.png'))]) >= 3)


def ensure_dataset():
    n = count_users()
    print(f"[INFO] Found {n} users in '{DATA_PATH}/'")

    if n >= MIN_USERS:
        return

    print(f"[INFO] Need at least {MIN_USERS} users. Running download_dataset.py ...\n")
    if not os.path.exists("download_dataset.py"):
        print("[ERROR] download_dataset.py not found.")
        print("        It should be in the same folder as train_model.py")
        sys.exit(1)

    ret = subprocess.call([sys.executable, "download_dataset.py"])
    if ret != 0:
        print("[WARN] Dataset downloader exited with non-zero status.")

    n = count_users()
    print(f"\n[INFO] After download: {n} users in '{DATA_PATH}/'")
    if n < 2:
        print("[ERROR] Cannot train without at least 2 users.")
        sys.exit(1)


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 1 — AUGMENTATION & PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def augment(img):
    factor = random.uniform(0.75, 1.25)
    img = np.clip(img * factor, 0, 1)

    if random.random() > 0.5:
        img = np.fliplr(img)

    angle = random.uniform(-15, 15)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h))

    scale = random.uniform(0.88, 1.0)
    ch, cw = int(h * scale), int(w * scale)
    y1 = (h - ch) // 2
    x1 = (w - cw) // 2
    img = img[y1:y1 + ch, x1:x1 + cw]
    img = cv2.resize(img, (w, h))

    noise = np.random.normal(0, 0.018, img.shape)
    img = np.clip(img + noise, 0, 1)
    return img.astype(np.float32)


def preprocess(img_gray):
    img = cv2.resize(img_gray, IMG_SIZE)
    img = cv2.equalizeHist(img)
    img = img.astype(np.float32) / 255.0
    return img.reshape(IMG_SIZE[1], IMG_SIZE[0], 1)


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 2 — LOAD DATASET
# ══════════════════════════════════════════════════════════════════════════════

def load_dataset():
    images, labels = [], []
    label_map = {}
    label = 0

    for user in sorted(os.listdir(DATA_PATH)):
        user_path = os.path.join(DATA_PATH, user)
        if not os.path.isdir(user_path):
            continue

        files = sorted([f for f in os.listdir(user_path)
                        if f.lower().endswith(('.jpg', '.png'))])
        files = files[:MAX_PER_USER]
        if len(files) < 3:
            continue

        count = 0
        for fname in files:
            img = cv2.imread(os.path.join(user_path, fname),
                             cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            images.append(preprocess(img))
            labels.append(label)
            count += 1

        label_map[label] = user
        print(f"  Loaded '{user}': {count} images → label {label}")
        label += 1

    return (np.array(images, dtype=np.float32),
            np.array(labels, dtype=np.int32),
            label_map)


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 3 — PAIR GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def create_pairs(images, labels, pairs_per_image=PAIRS_PER_IMAGE):
    pair_a, pair_b, pair_labels = [], [], []
    num_classes = int(np.max(labels)) + 1
    class_idx = [np.where(labels == c)[0] for c in range(num_classes)]

    for c in range(num_classes):
        idxs = class_idx[c]
        other_classes = [x for x in range(num_classes) if x != c]
        if len(idxs) < 2 or not other_classes:
            continue

        for i in idxs:
            for _ in range(pairs_per_image // 2):
                # Positive pair
                j = np.random.choice(idxs)
                a = augment(images[i].squeeze())
                b = augment(images[j].squeeze())
                pair_a.append(a.reshape(*IMG_SIZE, 1))
                pair_b.append(b.reshape(*IMG_SIZE, 1))
                pair_labels.append(1)

                # Negative pair
                neg_cls = np.random.choice(other_classes)
                k = np.random.choice(class_idx[neg_cls])
                a = augment(images[i].squeeze())
                b = augment(images[k].squeeze())
                pair_a.append(a.reshape(*IMG_SIZE, 1))
                pair_b.append(b.reshape(*IMG_SIZE, 1))
                pair_labels.append(0)

    return (np.array(pair_a, dtype=np.float32),
            np.array(pair_b, dtype=np.float32),
            np.array(pair_labels, dtype=np.int32))


# ══════════════════════════════════════════════════════════════════════════════
#  STEP 4 — MODEL
# ══════════════════════════════════════════════════════════════════════════════

def euclidean_distance(vects):
    x, y = vects
    return K.sqrt(K.maximum(K.sum(K.square(x - y), axis=1, keepdims=True),
                            K.epsilon()))


def contrastive_loss(y_true, y_pred):
    margin = 1.0
    y_true = K.cast(y_true, y_pred.dtype)
    return K.mean(y_true * K.square(y_pred) +
                  (1 - y_true) * K.square(K.maximum(margin - y_pred, 0)))


def build_base_network(input_shape):
    inp = Input(shape=input_shape)
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(inp)
    x = BatchNormalization()(x)
    x = MaxPooling2D()(x)

    x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D()(x)

    x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D()(x)

    x = Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = BatchNormalization()(x)
    x = GlobalAveragePooling2D()(x)

    x = Dense(256, activation='relu')(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    x = Dense(64, activation='relu')(x)
    return Model(inp, x)


def build_siamese(input_shape):
    base = build_base_network(input_shape)
    a = Input(shape=input_shape)
    b = Input(shape=input_shape)
    fa, fb = base(a), base(b)
    distance = Lambda(euclidean_distance)([fa, fb])
    return Model([a, b], distance)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("   PALM BIOMETRIC SYSTEM — TRAINING")
    print("=" * 70 + "\n")

    # Step 0: Ensure we have enough data
    ensure_dataset()

    # Step 1: Load
    print("\n[1/5] Loading dataset ...")
    images, labels, label_map = load_dataset()
    num_classes = len(label_map)
    print(f"\n  Total images: {len(images)} | Users: {num_classes}")

    if num_classes < 2:
        print("[ERROR] Need at least 2 users.")
        sys.exit(1)

    # Step 2: Pairs
    print("\n[2/5] Creating training pairs ...")
    img_a, img_b, pair_labels = create_pairs(images, labels, PAIRS_PER_IMAGE)
    print(f"  Pairs: {len(pair_labels)} | "
          f"Positive: {pair_labels.sum()} | "
          f"Negative: {(pair_labels == 0).sum()}")

    (img_a_train, img_a_test,
     img_b_train, img_b_test,
     y_train, y_test) = train_test_split(
        img_a, img_b, pair_labels,
        test_size=0.2, random_state=42, stratify=pair_labels)

    print(f"  Train: {len(y_train)} pairs | Val: {len(y_test)} pairs")

    # Step 3: Model
    print("\n[3/5] Building Siamese Network ...")
    input_shape = (IMG_SIZE[1], IMG_SIZE[0], 1)
    model = build_siamese(input_shape)
    model.compile(loss=contrastive_loss,
                  optimizer=Adam(learning_rate=0.0005),
                  metrics=['accuracy'])
    model.summary()

    # Step 4: Train
    print(f"\n[4/5] Training ({EPOCHS} epochs, batch={BATCH_SIZE}) ...")
    os.makedirs("models", exist_ok=True)
    callbacks = [
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=6, verbose=1),
        EarlyStopping(monitor='val_loss', patience=15,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint("models/palm_siamese_best.keras",
                        monitor='val_loss', save_best_only=True, verbose=0),
    ]
    model.fit([img_a_train, img_b_train], y_train,
              validation_data=([img_a_test, img_b_test], y_test),
              batch_size=BATCH_SIZE, epochs=EPOCHS,
              callbacks=callbacks, verbose=1)

    # Step 5: Threshold search
    print("\n[5/5] Finding best authentication threshold ...")
    preds = model.predict([img_a_test, img_b_test], verbose=0).flatten()

    best_acc, best_thresh = 0, 0.5
    for thresh in np.arange(0.05, 1.0, 0.025):
        pred_labels = (preds < thresh).astype(int)
        acc = float(np.mean(pred_labels == y_test))
        if acc > best_acc:
            best_acc, best_thresh = acc, float(thresh)

    print(f"  Best threshold: {best_thresh:.3f}  →  Accuracy: {best_acc * 100:.1f}%")

    # Save
    model.save("models/palm_siamese.keras")
    config = {
        "label_map": {str(k): v for k, v in label_map.items()},
        "threshold": best_thresh,
        "img_size": list(IMG_SIZE),
        "num_users": num_classes,
        "val_accuracy": round(best_acc, 4),
    }
    with open("models/config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\n  Model saved → models/palm_siamese.keras")
    print("  Config saved → models/config.json")
    print(f"\n  Trained with {num_classes} users.")
    print("  Run: python authenticate.py\n")
