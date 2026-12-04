"""Model registry: lazy-loading, best-validation seed selection, and shared inference."""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from torchvision.transforms.v2 import functional as TF

from src.data.cache import sample_frame_indices
from src.data.datasets import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    KINETICS_MEAN,
    KINETICS_STD,
)
from src.data.landmarks import (
    DEFAULT_POSE_INDICES,
    ensure_mediapipe_model,
    normalize_clip_landmarks,
)
from src.models import build_model
from src.utils import count_parameters_millions, load_config, select_device


@dataclass(frozen=True)
class ModelSpec:
    """Registry specification for one sign-recognition model architecture."""

    name: str
    display_name: str
    modality: str  # "pose" or "video"
    image_size: Optional[int] = None
    mean: Optional[Tuple[float, float, float]] = None
    std: Optional[Tuple[float, float, float]] = None
    unavailable_hint: str = "No trained checkpoint found."


# Adding a new model only requires adding one entry here (plus its src/models/ builder).
MODEL_SPECS: Dict[str, ModelSpec] = {
    "spoter": ModelSpec(
        name="spoter",
        display_name="SPOTER (Pose Transformer)",
        modality="pose",
        unavailable_hint="No SPOTER checkpoint found under checkpoints/full/spoter_seed*/best.pt.",
    ),
    "mobilenetv2_gru": ModelSpec(
        name="mobilenetv2_gru",
        display_name="MobileNetV2 + BiGRU",
        modality="video",
        image_size=160,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        unavailable_hint="No MobileNetV2+BiGRU checkpoint found under checkpoints/full/mobilenetv2_gru_seed*/best.pt.",
    ),
    "video3d": ModelSpec(
        name="video3d",
        display_name="3D CNN (R(2+1)D-18)",
        modality="video",
        image_size=112,
        mean=KINETICS_MEAN,
        std=KINETICS_STD,
        unavailable_hint="Not trained yet on this M2 MacBook Air (estimated ~11.43h for 30 epochs; deferred to CUDA GPU).",
    ),
    "videomae": ModelSpec(
        name="videomae",
        display_name="VideoMAE-base (Optional)",
        modality="video",
        image_size=224,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        unavailable_hint="Disabled in configs/default.yaml (models.videomae.enabled: false).",
    ),
}


@dataclass
class CheckpointCandidate:
    seed: int
    path: Path
    best_val_top1: float
    epochs_run: int


class ModelRegistry:
    """Thread-safe lazy loader and inference runner reusing ``src/`` components."""

    def __init__(self, project_root: Path, config_path: Optional[Path] = None) -> None:
        self.project_root = Path(project_root).resolve()
        self.config_path = config_path or (self.project_root / "configs" / "default.yaml")
        self.cfg = load_config(self.config_path)
        self.device = select_device(str(self.cfg.get("device", "auto")))
        self.landmarks_version = str(self.cfg.get("landmarks_version", "v1"))

        vocab_path = self.project_root / self.cfg["paths"]["vocab_path"]
        if vocab_path.exists():
            with vocab_path.open("r", encoding="utf-8") as f:
                vocab = json.load(f)
            self.id_to_label: Dict[int, str] = {
                int(k): v for k, v in vocab.get("id_to_label", {}).items()
            }
        else:
            self.id_to_label = {}

        self._lock = threading.Lock()
        self._loaded_models: Dict[str, Tuple[torch.nn.Module, CheckpointCandidate]] = {}
        self._landmarker = None

    def _scan_checkpoints(self, model_name: str) -> List[CheckpointCandidate]:
        ckpt_root = self.project_root / self.cfg["paths"]["checkpoints_dir"] / "full"
        if not ckpt_root.is_dir():
            return []

        candidates: List[CheckpointCandidate] = []
        pattern = re.compile(rf"^{re.escape(model_name)}_seed(\d+)$")
        for sub in sorted(ckpt_root.iterdir()):
            if not sub.is_dir():
                continue
            m = pattern.match(sub.name)
            if not m:
                continue
            best_pt = sub / "best.pt"
            if not best_pt.is_file():
                continue
            seed = int(m.group(1))
            meta = torch.load(best_pt, map_location="cpu", weights_only=False)
            best_val = float(meta.get("best_val_top1", -1.0))
            # Check history.json if present for accurate total epochs trained
            epochs_run = len(meta.get("history", []))
            hist_file = sub / "history.json"
            if hist_file.is_file():
                try:
                    with hist_file.open("r", encoding="utf-8") as hf:
                        epochs_run = len(json.load(hf))
                except Exception:
                    pass
            candidates.append(
                CheckpointCandidate(
                    seed=seed,
                    path=best_pt,
                    best_val_top1=best_val,
                    epochs_run=epochs_run,
                )
            )

        candidates.sort(key=lambda c: (c.best_val_top1, -c.seed), reverse=True)
        return candidates

    def list_models(self) -> List[Dict[str, Any]]:
        """Return availability and metadata for every registered model."""
        max_epochs = int(self.cfg.get("training", {}).get("max_epochs", 30))
        out: List[Dict[str, Any]] = []

        for name, spec in MODEL_SPECS.items():
            mcfg = self.cfg.get("models", {}).get(name, {})
            if name == "videomae" and not bool(mcfg.get("enabled", False)):
                out.append(
                    {
                        "name": name,
                        "display_name": spec.display_name,
                        "modality": spec.modality,
                        "status": "unavailable",
                        "reason": spec.unavailable_hint,
                        "available_seeds": [],
                        "max_epochs": max_epochs,
                        "landmarks_version": self.landmarks_version,
                    }
                )
                continue

            candidates = self._scan_checkpoints(name)
            if not candidates:
                out.append(
                    {
                        "name": name,
                        "display_name": spec.display_name,
                        "modality": spec.modality,
                        "status": "unavailable",
                        "reason": spec.unavailable_hint,
                        "available_seeds": [],
                        "max_epochs": max_epochs,
                        "landmarks_version": self.landmarks_version,
                    }
                )
                continue

            best = candidates[0]
            # Instantiate without weights download if already cached; report params if loaded
            params_m = None
            if name in self._loaded_models:
                params_m = round(count_parameters_millions(self._loaded_models[name][0]), 3)

            reason = None
            if best.epochs_run < max_epochs and best.epochs_run < 5:
                reason = f"Checkpoint has only {best.epochs_run}/{max_epochs} epochs trained (preliminary)."

            out.append(
                {
                    "name": name,
                    "display_name": spec.display_name,
                    "modality": spec.modality,
                    "status": "available",
                    "reason": reason,
                    "selected_seed": best.seed,
                    "available_seeds": sorted(c.seed for c in candidates),
                    "best_val_top1": round(best.best_val_top1, 4),
                    "epochs_run": best.epochs_run,
                    "max_epochs": max_epochs,
                    "params_M": params_m,
                    "landmarks_version": self.landmarks_version,
                }
            )
        return out

    def get_model(self, model_name: str) -> Tuple[torch.nn.Module, CheckpointCandidate]:
        """Lazy-load and cache the best-validation checkpoint for ``model_name``."""
        name = model_name.lower()
        if name not in MODEL_SPECS:
            raise KeyError(f"Unknown model '{model_name}'.")
        if name == "videomae" and not bool(
            self.cfg.get("models", {}).get("videomae", {}).get("enabled", False)
        ):
            raise RuntimeError(MODEL_SPECS[name].unavailable_hint)

        with self._lock:
            if name in self._loaded_models:
                return self._loaded_models[name]

            candidates = self._scan_checkpoints(name)
            if not candidates:
                raise RuntimeError(MODEL_SPECS[name].unavailable_hint)

            best = candidates[0]
            if not self.id_to_label:
                raise RuntimeError("Vocabulary file data/vocab.json is missing or empty.")

            # Override pretrained=False when loading full state_dict from our checkpoint
            # to avoid unnecessary network downloads at runtime.
            load_cfg = json.loads(json.dumps(self.cfg))
            if name in load_cfg.get("models", {}):
                load_cfg["models"][name]["pretrained"] = False

            ckpt = torch.load(best.path, map_location=self.device, weights_only=False)
            num_classes = int(ckpt.get("num_classes", len(self.id_to_label)))
            model = build_model(name, num_classes=num_classes, cfg=load_cfg)
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(self.device)
            model.eval()

            self._loaded_models[name] = (model, best)
            return model, best

    def _get_landmarker(self):
        with self._lock:
            if self._landmarker is None:
                lm_cfg = self.cfg["landmarks"]
                model_path = ensure_mediapipe_model(
                    model_dir=self.project_root / self.cfg["paths"]["mediapipe_model_dir"],
                    model_filename=lm_cfg["model_filename"],
                    model_url=lm_cfg["model_url"],
                )
                options = mp_vision.HolisticLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    min_pose_detection_confidence=float(
                        lm_cfg.get("min_pose_detection_confidence", 0.5)
                    ),
                    min_pose_landmarks_confidence=float(
                        lm_cfg.get("min_pose_landmarks_confidence", 0.5)
                    ),
                    min_hand_landmarks_confidence=float(
                        lm_cfg.get("min_hand_landmarks_confidence", 0.5)
                    ),
                )
                self._landmarker = mp_vision.HolisticLandmarker.create_from_options(options)
            return self._landmarker

    def extract_landmarks_from_rgb_frames(
        self, rgb_frames: List[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract raw ``(T, 49, 3)`` and shoulder-normalized landmarks from RGB frames."""
        lm_cfg = self.cfg["landmarks"]
        pose_idx = list(lm_cfg.get("pose_indices", DEFAULT_POSE_INDICES))
        vis_thresh = float(lm_cfg.get("pose_visibility_threshold", 0.3))
        landmarker = self._get_landmarker()

        t_len = len(rgb_frames)
        raw_arr = np.zeros((t_len, 49, 3), dtype=np.float32)

        for t, rgb in enumerate(rgb_frames):
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect(mp_img)
            if res.pose_landmarks and len(res.pose_landmarks) >= 17:
                for k_out, p_idx in enumerate(pose_idx):
                    lm = res.pose_landmarks[p_idx]
                    vis = getattr(lm, "visibility", 1.0)
                    if vis is None or vis >= vis_thresh:
                        raw_arr[t, k_out] = [lm.x, lm.y, 1.0]
            if res.left_hand_landmarks and len(res.left_hand_landmarks) == 21:
                for h_i, lm in enumerate(res.left_hand_landmarks):
                    raw_arr[t, 7 + h_i] = [lm.x, lm.y, 1.0]
            if res.right_hand_landmarks and len(res.right_hand_landmarks) == 21:
                for h_i, lm in enumerate(res.right_hand_landmarks):
                    raw_arr[t, 28 + h_i] = [lm.x, lm.y, 1.0]

        norm_arr, _ = normalize_clip_landmarks(raw_arr)
        return raw_arr, norm_arr

    def preprocess_video_tensor(
        self,
        rgb_frames_or_uint8: np.ndarray | List[np.ndarray],
        spec: ModelSpec,
    ) -> torch.Tensor:
        """Resize/center-crop/normalize identically to ``VideoClipDataset(is_train=False)``."""
        size = int(spec.image_size or 160)
        if isinstance(rgb_frames_or_uint8, np.ndarray) and rgb_frames_or_uint8.ndim == 4:
            arr = rgb_frames_or_uint8
            if arr.shape[1] != size or arr.shape[2] != size:
                resized = []
                for frame in arr:
                    interp = (
                        cv2.INTER_AREA
                        if frame.shape[0] > size or frame.shape[1] > size
                        else cv2.INTER_LINEAR
                    )
                    resized.append(cv2.resize(frame, (size, size), interpolation=interp))
                arr = np.stack(resized, axis=0)
        else:
            resized = []
            for frame in rgb_frames_or_uint8:
                interp = (
                    cv2.INTER_AREA
                    if frame.shape[0] > size or frame.shape[1] > size
                    else cv2.INTER_LINEAR
                )
                resized.append(cv2.resize(frame, (size, size), interpolation=interp))
            arr = np.stack(resized, axis=0).astype(np.uint8)

        clip = torch.from_numpy(np.array(arr, copy=True)).permute(0, 3, 1, 2).contiguous()
        clip = TF.center_crop(clip, output_size=[size, size])
        clip = clip.float().div_(255.0)
        clip = TF.normalize(clip, mean=list(spec.mean or IMAGENET_MEAN), std=list(spec.std or IMAGENET_STD))
        return clip.unsqueeze(0)  # (1, T, C, H, W)

    def predict_clip_array(
        self,
        model_name: str,
        pose_norm: Optional[np.ndarray] = None,
        video_uint8_2d: Optional[np.ndarray] = None,
        video_uint8_3d: Optional[np.ndarray] = None,
        raw_rgb_frames: Optional[List[np.ndarray]] = None,
    ) -> Dict[str, Any]:
        """Run single-clip inference on ``model_name`` and return top-5 + latency."""
        model, ckpt_meta = self.get_model(model_name)
        spec = MODEL_SPECS[model_name.lower()]

        if spec.modality == "pose":
            if pose_norm is None:
                raise ValueError("pose_norm is required for pose models.")
            inp = torch.from_numpy(np.array(pose_norm, copy=True, dtype=np.float32)).unsqueeze(0)
        else:
            if model_name.lower() == "mobilenetv2_gru" and video_uint8_2d is not None:
                inp = self.preprocess_video_tensor(video_uint8_2d, spec)
            elif model_name.lower() == "video3d" and video_uint8_3d is not None:
                inp = self.preprocess_video_tensor(video_uint8_3d, spec)
            elif raw_rgb_frames is not None:
                inp = self.preprocess_video_tensor(raw_rgb_frames, spec)
            else:
                raise ValueError(f"Video frames are required for model '{model_name}'.")

        inp = inp.to(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(inp)
            probs = torch.softmax(logits, dim=1).squeeze(0)
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        k = min(5, probs.numel())
        top_probs, top_ids = torch.topk(probs, k=k)
        top5 = [
            {
                "class_id": int(cid),
                "gloss": self.id_to_label.get(int(cid), str(int(cid))),
                "confidence": round(float(prob), 5),
            }
            for prob, cid in zip(top_probs.cpu().tolist(), top_ids.cpu().tolist())
        ]

        return {
            "model": model_name.lower(),
            "selected_seed": ckpt_meta.seed,
            "best_val_top1": round(ckpt_meta.best_val_top1, 4),
            "epochs_run": ckpt_meta.epochs_run,
            "latency_ms": round(latency_ms, 2),
            "top5": top5,
        }
