"""
process_images.py — Optional Batch Preprocessing
Converts raw dataset images to grayscale + equalised 128×128.
NOTE: capture_palm.py already produces preprocessed images directly into roi/.
Only run this if you placed raw images into dataset/ manually.
"""
import cv2
import os

INPUT_FOLDER  = "dataset"
OUTPUT_FOLDER = "processed"
IMG_SIZE      = (128, 128)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

for user in sorted(os.listdir(INPUT_FOLDER)):
    user_path = os.path.join(INPUT_FOLDER, user)
    if not os.path.isdir(user_path):
        continue
    out_dir = os.path.join(OUTPUT_FOLDER, user)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Processing user: {user}")
    count = 0
    for fname in sorted(os.listdir(user_path)):
        img = cv2.imread(os.path.join(user_path, fname), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img = cv2.resize(img, IMG_SIZE)
        img = cv2.equalizeHist(img)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        cv2.imwrite(os.path.join(out_dir, fname), img)
        count += 1
    print(f"  ✔ {count} images saved")

print("\n🎉 Done.")
