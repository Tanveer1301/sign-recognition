# Stage 2: Word-Level Sign Recognition Model Comparison

## 1. Benchmark Results (Test Split, Best-Validation Checkpoints)

| Model | Top-1 | Top-5 | Macro-F1 | Params (M) | Size (MB) | Latency (ms/clip) | Train Time (min) | Sec/Epoch | Epochs | Seed | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| mobilenetv2_gru | 0.1923 | 0.5000 | 0.1386 | 5.779 | 22.176 | 23.11 | 2.01 | 60.36 | 2 | 42 | mps |
| video3d | 0.1923 | 0.6538 | 0.1296 | 31.310 | 119.537 | 92.37 | 9.15 | 274.41 | 2 | 42 | mps |
| spoter | 0.1154 | 0.4808 | 0.0215 | 5.926 | 22.606 | 2.91 | 0.14 | 4.27 | 2 | 42 | mps |

## 2. Factual Observations & Most-Confused Glosses
- **Highest test Top-1**: `mobilenetv2_gru` (0.1923, Macro-F1 0.1386).
- **Lowest inference latency**: `spoter` (2.91 ms/clip on `mps`).
- **Smallest parameter footprint**: `mobilenetv2_gru` (5.779M params, 22.18 MB).
- **`mobilenetv2_gru` most-confused test pairs**: before -> black (3), candy -> black (3), accident -> black (2), africa -> black (2), but -> black (2).
- **`video3d` most-confused test pairs**: book -> chair (3), africa -> black (3), before -> black (2), cheat -> chair (2), birthday -> chair (2).
- **`spoter` most-confused test pairs**: black -> candy (3), chair -> book (3), all -> book (2), before -> book (2), change -> book (2).

## 3. Environment & Protocol
- **Hardware / OS**: arm64, Darwin 26.6.2, PyTorch 2.15.0, torchvision 0.29.2.
- **Shared protocol**: AdamW, label smoothing 0.1, effective batch size 16 via gradient accumulation, `cosine` schedule, early stopping patience 8 (max 30 epochs).
- **Optional VideoMAE**: Disabled by default (`models.videomae.enabled: False`).

## 4. Deviations from Original Papers
- **3D CNN (`r2plus1d_18`)**: Uses `torchvision.models.video.r2plus1d_18` Kinetics-400 weights on 16-frame 112x112 pre-extracted clips with Dropout(0.3) + linear head; horizontal flip disabled to preserve sign handedness.
- **SPOTER**: Follows Bohacek & Hruz (WACVW 2022) Transformer encoder-decoder (6 encoder layers, 6 custom decoder layers without target self-attention, single learned class query, learned positional encoding). Differences: (1) input uses 49 MediaPipe Holistic 2D landmarks (7 upper-body + 21 left hand + 21 right hand) instead of 54 OpenPose/Vision keypoints; (2) uses a linear projection from `49*2=98` to `hidden_dim=108` (`nhead=9`); (3) batched training (`batch_size=16`) with AdamW + cosine schedule and label smoothing `0.1` instead of SGD with batch size 1 and 55-dim/unbatched setup.
- **MobileNetV2+BiGRU**: Uses ImageNet-pretrained `mobilenet_v2` features at 160x160 resolution, 2-layer bidirectional GRU (`hidden_size=256`), and temporal mean pooling.

## 5. Limitations
- **Small sample size**: WLASL100 averages ~14.4 training clips and ~2.6 test clips per gloss, yielding high variance on individual test classes.
- **No signer IDs**: The Kaggle `thtrnphc/wlasl100` distribution does not provide signer IDs, so signer overlap between train/val/test splits cannot be ruled out.
- **Pre-extracted frames**: Frames were already subsampled to 16 frames at 256x256 RGB by the Kaggle dataset creator, capping temporal resolution and preventing raw-video frame rate tuning.
- **Landmark occlusions**: MediaPipe hand detection can drop on motion-blurred or low-contrast frames, introducing zeroed landmarks for SPOTER.
