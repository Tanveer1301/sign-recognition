# Stage 1: Dataset & Landmark Report

## 1. Dataset Overview
- **Dataset root**: `/Users/veer/.cache/kagglehub/datasets/thtrnphc/wlasl100/versions/1`
- **Total files / size on disk**: 65120 files (639.26 MB), extensions: `{'.jpg': 65120}`
- **Classes retained**: 20
- **Dropped classes (< min_train_clips)**: 0 (none)
- **Clips per split**: train=302, val=67, test=52 (total=421)
- **Clips per class (all splits)**: min=18, mean=21.05, max=40
- **Train clips per class**: min=12, mean=15.10, max=30
- **Frames per clip**: min=16, mean=16.00, max=16
- **Signer IDs available**: False
- **Dataset-shipped pose files**: ['train', 'val', 'test'] (256x256 RGB .jpg rendered skeleton images (not coordinate arrays))

## 2. MediaPipe Holistic Landmark Extraction
- **Keypoint layout (49 points)**: 7 upper-body pose points (nose, L/R shoulder, L/R elbow, L/R wrist) + 21 left hand + 21 right hand.
- **Left/Right Hand Convention**: Anatomical signer perspective verified on WLASL100 frames: MediaPipe left_hand_landmarks aligns with pose[15] (L_wrist, viewer's right x>0.5); right_hand_landmarks aligns with pose[16] (R_wrist, viewer's left x<0.5).
- **Normalization**: Centered at shoulder midpoint and scaled by Euclidean shoulder width; frames missing a shoulder fall back to the clip's median valid shoulder midpoint/width (or `(0.5, 0.5)` / `0.30` if shoulders are missing throughout the clip). Missing points stay `(0, 0, 0)`.

| Split | Clips | Frames | Nose Det. | Both Shoulders Det. | Left Hand Det. | Right Hand Det. | Either Hand Det. | Both Hands Det. | Shoulder Fallback Clips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test | 52 | 832 | 99.6% | 99.6% | 34.4% | 69.6% | 71.6% | 32.3% | 0 (0.0%) |
| train | 302 | 4832 | 99.5% | 99.5% | 34.2% | 60.0% | 64.6% | 29.6% | 0 (0.0%) |
| val | 67 | 1072 | 99.5% | 99.5% | 31.1% | 62.8% | 65.3% | 28.5% | 0 (0.0%) |

## 3. Anomalies & Formatting Notes
- Frame filenames use unpadded integer indices (e.g. `accident_0.jpg`, `accident_1.jpg`, `accident_10.jpg`), so numeric suffix sorting is required to avoid temporal scrambling.
- Dataset includes a `pose/` directory containing 256x256 RGB rendered skeleton `.jpg` images rather than coordinate arrays; MediaPipe Holistic landmarks were extracted freshly from `frames/`.
- All clips are pre-subsampled to exactly 16 frames at 256x256 RGB; no signer IDs are included.

## 4. License & Terms
- WLASL100 (Kaggle: thtrnphc/wlasl100) derives from the WLASL dataset (Li et al., WACV 2020), governed by the Computational Use of Data Agreement (C-UDA): academic, educational, and non-commercial research use only.
