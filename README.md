# Palm Biometric Authentication System

Real-time palm recognition using a Siamese Neural Network — fixed and upgraded
with a real public palm dataset (11k Hands).

---

## Quick Start (4 commands)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the real palm dataset (~11k images, 190 subjects)
python download_dataset.py

# 3. Train the model
python train_model.py

# 4. Run authentication
python authenticate.py
```

---

## The Dataset Problem (and Fix)

**Original project:** only 2 users (`mumma`, `nan`) with ~50 images each.
A Siamese network trained on 2 people learns "tell apart these 2 specific
hands" — it has no idea what *palms in general* look like, so any unknown
palm gets randomly mapped to one of the two trained classes. That's why
the original system was unreliable.

**Fix:** `download_dataset.py` pulls a real public palm dataset and
populates `roi/` with hundreds of subjects. The Siamese network now
learns *general* palm features (ridges, geometry, shape) and can
properly distinguish your enrolled users from strangers.

### Dataset sources (tried in order)

| # | Source | Subjects | Auth needed? |
|---|--------|----------|--------------|
| 1 | **11k Hands** (`jonathanoheix/11k-hands` on Kaggle) | ~190 | Yes — Kaggle API key |
| 2 | **Hands and Palm Images** (`shyambhu/hands-and-palm-images-dataset`) | ~30 | Yes — Kaggle API key |
| 3 | **Tongji Palmprint** (`mohamedsohaill/tongji-palmprint-database`) | ~600 | Yes — Kaggle API key |
| 4 | **GitHub mirror** (palm-recognition-dataset) | ~30 | No |

The downloader stops at the first source that works.

### Setting up the Kaggle API key (one-time, ~30 seconds)

1. Go to https://www.kaggle.com → log in
2. Click your avatar → **Settings** → scroll down to **API** → **Create New Token**
3. A `kaggle.json` file downloads. Move it to:
   - **Linux/macOS:** `~/.kaggle/kaggle.json`
   - **Windows:** `C:\Users\<YourName>\.kaggle\kaggle.json`
4. That's it. Re-run `python download_dataset.py`.

If you skip this step, the script automatically falls back to the GitHub
mirror — smaller (~30 subjects) but still way better than 2.

---

## File Structure

```
Palm-Biometric-System/
├── download_dataset.py      ← Downloads real palm dataset (run first)
├── train_model.py           ← Trains the Siamese model
├── authenticate.py          ← Real-time authentication via webcam
├── roi_extraction.py        ← Extract palm ROI from raw images (manual use)
├── process_images.py        ← Optional preprocessing
├── camera_test.py           ← Quick webcam check
├── requirements.txt
├── capture_palm/
│   └── capture_palm.py      ← Register a NEW user via webcam
├── dataset/                 ← Raw images per user
├── roi/                     ← Preprocessed 128×128 grayscale (for training)
├── processed/               ← Optional intermediate
└── models/
    ├── palm_siamese.keras
    └── config.json
```

---

## Adding Your Own Users

After the public dataset is loaded and the model is trained, register
yourself (or anyone you want to authenticate) like this:

```bash
python capture_palm/capture_palm.py
# enter your name, hold palm in front of camera until 50 images captured
python train_model.py    # retrain so the model knows about you
```

To restrict authentication to specific users only:

```bash
ALLOWED_USERS=alice,bob python authenticate.py
```

---

## Authentication Controls

| Key | Action |
|-----|--------|
| ESC | Quit |
| SPACE | Reset / scan again |

---

## All Bugs Fixed (vs original project)

| # | File | Bug | Fix |
|---|------|-----|-----|
| 1 | `authenticate.py` | `IndexError` on `sorted_users[1]` when only 1 user | Vote-based multi-frame decision |
| 2 | `authenticate.py` | `(second_score - best_score) > 0.2` made every scan fail | Removed; use threshold only |
| 3 | `authenticate.py` | Hardcoded threshold `0.03` ignored `config.json` | Reads `config["threshold"]` |
| 4 | `authenticate.py` | `contrastive_loss` missing from `custom_objects` | Both custom functions registered |
| 5 | `authenticate.py` | `cv2.waitKey(2000) + break` closed window after one scan | State machine with continuous loop |
| 6 | `train_model.py` | Only 2 users → no generalisation | `download_dataset.py` pulls real 11k Hands dataset |
| 7 | `capture_palm.py` | `mediapipe` dep not in requirements | OpenCV HSV skin detection instead |
| 8 | `roi_extraction.py` | Hard 30%–70% crop ignored hand position | Skin-detection crop with center fallback |
| 9 | `config.json` | `label_map` int/string key mismatch | Strings consistently |
| 10 | — | No `requirements.txt` | Added |
| 11 | `train_model.py` | Threshold collapsed with 2-user data | Median aggregation + real dataset |

---

## How It Works

1. **Siamese network** — two identical CNN towers process two palm images.
   The output is the Euclidean distance between their embeddings.
2. **Contrastive loss** trains the network so same-person pairs have
   small distance and different-person pairs have distance ≥ margin (1.0).
3. **Authentication** — at runtime, the live frame's embedding is
   compared against every reference image of every registered user.
   The user with the lowest median distance, *if* below the threshold,
   gets access.
4. **Threshold** is automatically tuned on the validation set during
   training — no manual fiddling.
