# Word-Level Sign Language Recognition Benchmark

Reproducible, dataset-agnostic PyTorch benchmark comparing pose-based and frame-based word-level sign language recognition models:

- **A. `mobilenetv2_gru`**: ImageNet-pretrained `MobileNetV2` per-frame feature extractor -> dropout -> 2-layer Bidirectional GRU -> temporal mean pooling -> linear classifier (`160x160` RGB clips).
- **B. `video3d` (`r2plus1d_18`)**: Kinetics-400-pretrained `torchvision.models.video.r2plus1d_18` 3D CNN (`112x112` RGB clips).
- **C. `spoter`**: SPOTER-style Transformer encoder-decoder (Bohacek & Hruz, WACVW 2022) on shoulder-normalized 49-point MediaPipe Holistic 2D landmarks.
- **D. `videomae`** *(optional, disabled by default)*: HuggingFace VideoMAE-base wrapper (`models.videomae.enabled: false` in `configs/default.yaml`).

---

## Dataset License & Terms

This project uses the **WLASL100** pre-extracted frame subset from Kaggle (`thtrnphc/wlasl100`), derived from **WLASL** (*Word-Level American Sign Language*, Li et al., WACV 2020).

- **License**: Computational Use of Data Agreement (**C-UDA**).
- **Terms**: Academic, educational, and non-commercial research use only.
- **Redistribution**: Raw frames, caches, checkpoints, and downloaded archives are excluded via `.gitignore` and must not be redistributed.

---

## Project Structure

```text
sign-recognition/
  README.md
  requirements.txt
  .gitignore
  configs/
    default.yaml
  src/
    data/
      base.py           # Abstract DatasetAdapter interface + registry
      wlasl_frames.py   # WLASL100 frame-folder adapter
      download.py       # kagglehub download + tree/stats inspection
      cache.py          # Uniform frame sampling, uint8 .npy cache, manifest builder
      landmarks.py      # MediaPipe Holistic 49-point raw + normalized landmarks
      datasets.py       # Memory-mapped PyTorch Datasets & augmentations
    models/
      mobilenet_gru.py
      video3d.py
      spoter.py
      videomae.py
    train.py            # Shared training loop, grad accum, checkpoint resume, sanity check
    evaluate.py         # Test evaluation, latency benchmarking, plots, per-class CSV
    report.py           # data_report.md, summary.csv, comparison.md
    utils.py            # Seeding, device selection (cuda > mps > cpu), config loading
  scripts/
    01_prepare_data.py
    02_train.py
    03_evaluate.py
    run_pilot.py
```

---

## 1. Environment Setup (macOS Apple Silicon / Local)

```zsh
python3.12 -m venv ~/venv
source ~/venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Apple Silicon notes (handled automatically by the scripts and `configs/default.yaml`):
- `PYTORCH_ENABLE_MPS_FALLBACK=1` is set before importing PyTorch.
- Training runs in `fp32` on MPS (`autocast` is enabled only on CUDA).
- `DataLoader` uses `num_workers <= 4`, `persistent_workers=False`, and `pin_memory=False` on MPS/CPU.

---

## 2. Pilot Run (20 Classes, 2 Epochs + Single-Batch Overfit Check)

Runs end-to-end data preparation (20 classes), single-batch overfit sanity checks, 2-epoch training, test evaluation, and full-run time estimation:

```zsh
python scripts/run_pilot.py --config configs/default.yaml --device auto
```

---

## 3. Full Data Preparation (Stage 1)

Downloads `thtrnphc/wlasl100` via `kagglehub`, builds `data/manifest.csv` and `data/vocab.json`, caches `112x112` and `160x160` uint8 `.npy` clips, extracts raw (`data/landmarks_raw/*.npy`) and shoulder-normalized (`data/landmarks_norm/*.npy`) 49-point MediaPipe Holistic landmarks, and writes `results/data_report.md`:

```zsh
python scripts/01_prepare_data.py --config configs/default.yaml
```

---

## 4. Training Each Model (Stage 2)

All models share the same splits, seed (`42`), AdamW optimizer, label smoothing (`0.1`), cosine schedule, effective batch size (`16` via gradient accumulation), max `30` epochs, early stopping (`patience=8`), and per-epoch checkpointing (`checkpoints/full/<model>_seed<seed>/last.pt` and `best.pt`).

Train all three required models:

```zsh
python scripts/02_train.py --config configs/default.yaml --models mobilenetv2_gru video3d spoter
```

Or train individual models (resumes automatically from `last.pt` if interrupted):

```zsh
python scripts/02_train.py --config configs/default.yaml --models spoter
python scripts/02_train.py --config configs/default.yaml --models mobilenetv2_gru
python scripts/02_train.py --config configs/default.yaml --models video3d
```

Multi-seed training (e.g., 3 seeds):

```zsh
python scripts/02_train.py --config configs/default.yaml --models spoter mobilenetv2_gru video3d --seeds 3
```

---

## 5. Evaluation & Report Generation

Evaluates best-validation checkpoints **once** on the test split and produces `results/summary.csv`, `results/comparison.md`, `results/per_class_<model>.csv`, `results/confusion_matrix_<model>.png`, and `results/training_curves_<model>.png`:

```zsh
python scripts/03_evaluate.py --config configs/default.yaml --models mobilenetv2_gru video3d spoter
```

For multi-seed evaluation:

```zsh
python scripts/03_evaluate.py --config configs/default.yaml --models mobilenetv2_gru video3d spoter --seeds 3
```

---

## 6. Running on a CUDA GPU (Kaggle / Colab / Linux Server)

The exact same codebase selects `cuda` automatically (`cuda > mps > cpu`) and enables PyTorch CUDA AMP (`torch.amp.autocast("cuda")`) + `pin_memory=True`:

```bash
git clone <your-repo-url> sign-recognition
cd sign-recognition
pip install -r requirements.txt

# 1. Prepare data, caches, and MediaPipe landmarks
python scripts/01_prepare_data.py --config configs/default.yaml

# 2. Train all models on CUDA (optionally with multiple seeds)
python scripts/02_train.py --config configs/default.yaml --device cuda --models mobilenetv2_gru video3d spoter --seeds 3

# 3. Evaluate and generate reports
python scripts/03_evaluate.py --config configs/default.yaml --device cuda --models mobilenetv2_gru video3d spoter --seeds 3
```

---

## 8. Local Web App (Next.js + FastAPI)

> **Local Use Only / Dataset License Notice:** WLASL100 (`thtrnphc/wlasl100`) is licensed under **C-UDA** (academic, educational, and non-commercial research use only). Do **not** deploy this web app or bundle dataset images for public hosting.

### Setup & Build
```zsh
source ~/venv/bin/activate
cd "/Users/veer/Desktop/Project Live/sign-recognition"
pip install -r requirements-web.txt

cd webapp/frontend
npm install
npm run build
cd ../..
```

### Start the App (Single Command)
```zsh
python scripts/run_web.py
```
- UI: `http://127.0.0.1:8000`
- OpenAPI docs: `http://127.0.0.1:8000/docs`
- Optional Next.js hot-reload dev mode: run `npm run dev` inside `webapp/frontend` (`http://127.0.0.1:3000`) alongside `python scripts/run_web.py` (`127.0.0.1:8000`).

### Run Smoke & 20-Clip Parity Tests
```zsh
pytest -v tests/
```

### Sharing Live with a Supervisor
- **Option A — Instant HTTPS Tunnel from Your Mac (Live Sign Prompt + Dataset Explorer + Results)**:
  ```zsh
  brew install cloudflared
  python scripts/run_web.py
  # In a second terminal (use the port printed above, e.g. 8001):
  cloudflared tunnel --url http://127.0.0.1:8001
  ```
  Share the printed `https://*.trycloudflare.com` URL with your supervisor (HTTPS enables remote webcam access). Stop the tunnel when finished so raw dataset frames are never hosted publicly.

- **Option B — 24/7 Cloud Demo (Vercel Frontend + Docker Backend, without WLASL100 images)**:
  1. Deploy the FastAPI backend (`Dockerfile`) to Hugging Face Spaces (Docker) / Render / Railway with `PUBLIC_DEMO_MODE=1` and `CORS_ORIGINS=https://<your-vercel-domain>`.
  2. Deploy `webapp/frontend` to Vercel (`Root Directory: webapp/frontend`, env var `NEXT_PUBLIC_API_BASE=https://<your-backend-url>`).

See [docs/ADDING_A_STAGE.md](docs/ADDING_A_STAGE.md) for the 4-part contract to plug in Sentence Builder, Animation, and Game.

---

## 7. Plugging in Bangla Sign Language (BdSL) Later

1. Subclass `DatasetAdapter` in `src/data/bdsl_frames.py` and register it with `@register_adapter("bdsl_frames")`.
2. Import the new module in `scripts/01_prepare_data.py`.
3. Create a config file (e.g., `configs/bdsl.yaml`) setting `dataset.adapter: bdsl_frames` and `dataset.raw_dir: /path/to/bdsl`.
4. Run `scripts/01_prepare_data.py --config configs/bdsl.yaml`, `scripts/02_train.py --config configs/bdsl.yaml`, and `scripts/03_evaluate.py --config configs/bdsl.yaml` with zero model-code changes.

