# Stage 2: Word-Level Sign Recognition Model Comparison

## 1. Full 100-Class Benchmark Results (Test Split, Best-Validation Checkpoints)

| Model | Top-1 | Top-5 | Macro-F1 | Params (M) | Size (MB) | Latency (ms/clip) | Train Time (min) | Sec/Epoch | Epochs | Seed | Device |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| spoter | 0.5969 | 0.8837 | 0.5776 | 5.935 | 22.640 | 2.43 | 1.50 | 3.00 | 30 | 42 | mps |
| spoter | 0.5039 | 0.8295 | 0.4695 | 5.935 | 22.640 | 2.43 | 1.49 | 2.98 | 30 | 43 | mps |
| spoter | 0.5659 | 0.8411 | 0.5353 | 5.935 | 22.640 | 2.51 | 1.42 | 2.85 | 30 | 44 | mps |
| **spoter (mean ± std)** | **0.5556 ± 0.0474** | **0.8514 ± 0.0285** | **0.5275 ± 0.0545** | 5.935 | 22.640 | 2.46 | 1.47 | 2.94 | 30 | 42–44 | mps |

### Models Not Completed Full-Run on MacBook Air M2 (Pilot & Timing Measurements)

| Model | Pilot Top-1 (20 cls, 2 ep) | Pilot Top-5 | Pilot Sec/Epoch | Full Sec/Epoch | Est. 30-Epoch Full Time | Status on M2 |
|---|---:|---:|---:|---:|---:|---|
| `mobilenetv2_gru` | 0.1923 | 0.5000 | 60.36 s | 209.85 s (measured Ep 1) | ~1.75 hrs | Epoch 1 checkpoint saved (`last.pt`); paused for CUDA or overnight resume |
| `video3d` (`r2plus1d_18`) | 0.1923 | 0.6538 | 274.41 s | ~1,372 s (est.) | ~11.43 hrs | Skipped full run (>3h threshold on M2 MPS); run on CUDA GPU |
| `videomae` | — | — | — | — | — | Optional model, disabled by default |

## 2. Factual Observations & Most-Confused Glosses
- **SPOTER accuracy vs. speed/size**: On 100 WLASL classes, `spoter` reaches **55.56% ± 4.74% Top-1** and **85.14% ± 2.85% Top-5** with **5.935M parameters (22.64 MB)**, **2.46 ms/clip** inference latency on MPS, and **2.94 s/epoch** training speed (~1.47 min per 30-epoch run).
- **Pilot efficiency comparison (20 classes, 2 epochs)**: `spoter` trains ~14x faster per epoch than `mobilenetv2_gru` (4.27 s vs. 60.36 s) and ~64x faster per epoch than `r2plus1d_18` (4.27 s vs. 274.41 s), with ~38x lower inference latency than `r2plus1d_18` (2.91 ms vs. 92.37 ms/clip).
- **`spoter` most-confused test pairs**:
  - Seed 42: `africa -> drink` (2), `letter -> chair` (2), `bird -> orange` (2), `need -> yes` (2), `now -> many` (2).
  - Seed 43: `fish -> enjoy` (2), `how -> book` (2), `what -> can` (2), `white -> like` (2), `now -> many` (2).
  - Seed 44: `dog -> before` (2), `like -> white` (2), `dance -> study` (2), `bird -> orange` (2), `full -> hat` (1).

## 3. Environment & Protocol
- **Hardware / OS**: Apple M2 (arm64, 16 GB unified memory), macOS 26.6.2 (Darwin 26.6.2), Python 3.12.12, PyTorch 2.15.0 (`mps`), torchvision 0.29.2, MediaPipe 1.0.0.
- **Shared protocol**: AdamW, label smoothing 0.1, effective batch size 16 via gradient accumulation, `cosine` schedule with 2-epoch linear warmup, early stopping patience 8 (max 30 epochs).
- **Optional VideoMAE**: Disabled by default (`models.videomae.enabled: false`).

## 4. Deviations from Original Papers
- **3D CNN (`r2plus1d_18`)**: Uses `torchvision.models.video.r2plus1d_18` Kinetics-400 weights (`R2Plus1D_18_Weights.KINETICS400_V1`) on 16-frame `112x112` pre-extracted clips with `Dropout(0.3)` + linear head; horizontal flip disabled to preserve sign handedness.
- **SPOTER**: Follows Bohacek & Hruz (WACVW 2022) Transformer encoder-decoder (6 encoder layers, 6 custom decoder layers omitting target self-attention, single learned class query, learned positional encoding). Differences: (1) input uses 49 MediaPipe Holistic 2D landmarks (7 upper-body + 21 left hand + 21 right hand) instead of 54 OpenPose/Vision keypoints; (2) uses a linear projection from `49*2=98` coordinates to `hidden_dim=108` (`nhead=9`); (3) batched training (`batch_size=16`) with AdamW + cosine schedule and label smoothing `0.1` instead of SGD with batch size 1; (4) `SPOTERTransformerDecoderLayer` keeps a `SimpleNamespace(batch_first=False)` `self_attn` stub so PyTorch 2.15 `TransformerDecoder.forward` can read `.batch_first` without adding self-attention parameters.
- **MobileNetV2+BiGRU**: Uses ImageNet-pretrained `mobilenet_v2` features at `160x160` resolution, 2-layer bidirectional GRU (`hidden_size=256`), and temporal mean pooling.

## 5. Limitations
- **Small sample size**: WLASL100 averages 14.40 training clips and 2.58 test clips per gloss, yielding noticeable run-to-run variance across seeds (Top-1 std = 4.74%).
- **No signer IDs**: The Kaggle `thtrnphc/wlasl100` distribution does not include signer IDs, so signer overlap between train/val/test splits cannot be ruled out.
- **Pre-extracted frames**: Frames were already subsampled to 16 frames at 256x256 RGB by the Kaggle dataset creator, capping temporal resolution and preventing raw-video frame-rate tuning.
- **Landmark occlusions**: MediaPipe Holistic detects left hand on 34.3%–38.5% and right hand on 60.7%–68.0% of frames (resting/out-of-frame hands and motion blur), leaving zeroed hand coordinates on undetected frames.
