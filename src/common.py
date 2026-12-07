"""Common utilities for Video Forensic Self-Descriptions (VFSD)."""

import glob
import os
import random
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import torch


def resolve_device(device: Optional[str]) -> str:
    """Resolve 'auto'/None to CUDA when available, otherwise CPU."""
    if device is None or str(device).strip().lower() == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    device_str = str(device).strip()
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device_str


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def is_valid_generator_name(generator: object) -> bool:
    if generator is None:
        return False
    if isinstance(generator, float) and np.isnan(generator):
        return False
    text = str(generator).strip()
    return len(text) > 0 and text.lower() != "nan"


def load_descriptor_vector(model_path: str) -> Optional[np.ndarray]:
    """Load one AR descriptor vector from a saved .pth payload."""
    try:
        state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(model_path, map_location="cpu")
    except Exception:
        return None

    weights = [v.reshape(-1) for k, v in state_dict.items() if "weight" in k]
    if not weights:
        return None
    return torch.cat(weights).cpu().numpy()


def get_embeddings_from_dir(model_dir: str, max_num: Optional[int] = None) -> Optional[np.ndarray]:
    """Load descriptor vectors from all .pth files in a directory."""
    model_paths = [p for p in glob.glob(f"{model_dir}/*.pth") if os.path.getsize(p) > 0]
    if not model_paths:
        model_paths = [
            p for p in glob.glob(f"{model_dir}/**/*.pth", recursive=True) if os.path.getsize(p) > 0
        ]
    model_paths.sort()

    if max_num is not None and len(model_paths) > max_num:
        model_paths = model_paths[:max_num]

    vectors = []
    for path in model_paths:
        vector = load_descriptor_vector(path)
        if vector is not None:
            vectors.append(vector)

    if not vectors:
        return None
    return np.stack(vectors, axis=0)


def get_embeddings_with_ids(
    model_dir: str,
    max_num: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Load descriptor vectors keyed by sample_id (falling back to filename stem)."""
    model_paths = [p for p in glob.glob(f"{model_dir}/*.pth") if os.path.getsize(p) > 0]
    model_paths.sort()

    if max_num is not None and len(model_paths) > max_num:
        model_paths = model_paths[:max_num]

    vectors_by_id: Dict[str, np.ndarray] = {}
    for path in model_paths:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")

        weights = [v.reshape(-1) for k, v in payload.items() if "weight" in k]
        if not weights:
            raise ValueError(f"Descriptor has no weights: {path}")
        vector = torch.cat(weights).cpu().numpy()

        sample_id = payload.get("sample_id")
        if not sample_id:
            sample_id = Path(path).stem
            for prefix in ("ve-", "me-", "ve_", "me_"):
                if sample_id.lower().startswith(prefix):
                    sample_id = sample_id[len(prefix) :]
                    break

        if sample_id in vectors_by_id:
            raise ValueError(f"Duplicate video ID {sample_id!r} in {model_dir}")
        vectors_by_id[sample_id] = vector

    return vectors_by_id


def list_generator_dirs(base_dir: str) -> Iterable[Path]:
    base = Path(base_dir)
    if not base.exists():
        return []
    return sorted([d for d in base.iterdir() if d.is_dir()])
