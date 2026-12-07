"""Video clip loading and metadata dataset for VFSD.

Uses decord when available for fast frame seeking, with a torchvision.io fallback
for platforms where decord wheels are unavailable.
"""

import hashlib
import random
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset

try:
    from decord import VideoReader, bridge, cpu

    bridge.set_bridge("torch")
    _HAS_DECORD = True
except ImportError:
    _HAS_DECORD = False


def video_seed(video_id: str, base_seed: int = 42) -> int:
    """Stable clip seed independent of CSV ordering and Python hash randomization."""
    digest = hashlib.sha256(video_id.replace("\\", "/").encode("utf-8")).digest()
    return base_seed + int.from_bytes(digest[:8], "big")


def load_video_clip(
    video_path: str,
    num_frames: int,
    clip_sampling: str = "first",
    rng: Optional[random.Random] = None,
) -> torch.Tensor:
    """Load one consecutive clip as [C, T, H, W] float32 in the 0-255 range.

    Args:
        video_path: Path to video file.
        num_frames: Number of consecutive frames to load.
        clip_sampling: 'first' (frames 0..T-1, paper Appendix A, path-invariant)
                       or 'seeded' (deterministic random start index using rng).
        rng: Random number generator used when clip_sampling == 'seeded'.
    """
    if clip_sampling not in ("first", "seeded"):
        raise ValueError(f"Unsupported clip_sampling={clip_sampling!r}; choose 'first' or 'seeded'")

    if _HAS_DECORD:
        vr = VideoReader(video_path, ctx=cpu(0))
        total_frames = len(vr)
        if total_frames < num_frames:
            raise ValueError(f"Video has {total_frames} frames but num_frames={num_frames}: {video_path}")
        if clip_sampling == "first":
            start = 0
        else:
            generator = rng if rng is not None else random.Random(42)
            start = generator.randint(0, total_frames - num_frames)
        frames = vr.get_batch(list(range(start, start + num_frames))).float()
        return frames.permute(3, 0, 1, 2)

    from torchvision.io import read_video

    video, _, _ = read_video(video_path, pts_unit="sec", output_format="THWC")
    total_frames = int(video.shape[0])
    if total_frames < num_frames:
        raise ValueError(f"Video has {total_frames} frames but num_frames={num_frames}: {video_path}")
    if clip_sampling == "first":
        start = 0
    else:
        generator = rng if rng is not None else random.Random(42)
        start = generator.randint(0, total_frames - num_frames)
    frames = video[start : start + num_frames].float()
    return frames.permute(3, 0, 1, 2)


class VideoDataset(Dataset):
    """Metadata-backed dataset returning consecutive clips [C, T, H, W] in [0, 255].

    Expected CSV columns:
    - video_path (required)
    - label (optional: real/fake)
    - generator (optional)
    - num_frames (optional, used for pre-filtering)
    """

    def __init__(
        self,
        csv_path: str,
        num_frames: int = 7,
        max_videos: Optional[int] = None,
        random_seed: int = 42,
        clip_sampling: str = "first",
        crop_size: Optional[int] = None,
    ) -> None:
        self.num_frames = num_frames
        self.random_seed = random_seed
        self.clip_sampling = clip_sampling
        self.crop_size = crop_size
        self.csv_dir = Path(csv_path).resolve().parent

        df = pd.read_csv(csv_path)
        if "video_path" not in df.columns:
            raise ValueError("Metadata CSV must contain a 'video_path' column")

        if "num_frames" in df.columns:
            df = df[df["num_frames"] >= num_frames].reset_index(drop=True)

        if max_videos is not None and max_videos < len(df):
            df = df.sample(n=max_videos, random_state=random_seed).reset_index(drop=True)

        if len(df) == 0:
            raise ValueError("No valid videos remaining after filtering")

        self.data = df

    def __len__(self) -> int:
        return len(self.data)

    @staticmethod
    def _parse_label(value: object) -> int:
        if value is None:
            return -1
        text = str(value).strip().lower()
        if text == "real":
            return 0
        if text == "fake":
            return 1
        return -1

    def _resolve_video_path(self, raw_path: str) -> str:
        path_obj = Path(raw_path)
        if path_obj.is_absolute() or path_obj.exists():
            return str(path_obj)
        candidate = self.csv_dir / path_obj
        if candidate.exists():
            return str(candidate)
        return raw_path

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Optional[str]]:
        row = self.data.iloc[idx]
        raw_path = str(row["video_path"])
        resolved_path = self._resolve_video_path(raw_path)

        rng = random.Random(video_seed(Path(raw_path).name, self.random_seed))
        frames = load_video_clip(
            resolved_path,
            self.num_frames,
            clip_sampling=self.clip_sampling,
            rng=rng,
        )

        if self.crop_size is not None:
            _, _, h, w = frames.shape
            if h < self.crop_size or w < self.crop_size:
                pad_h = max(0, self.crop_size - h)
                pad_w = max(0, self.crop_size - w)
                frames = TF.pad(frames, (0, 0, pad_w, pad_h), padding_mode="edge")
                _, _, h, w = frames.shape
            top = (h - self.crop_size) // 2
            left = (w - self.crop_size) // 2
            frames = TF.crop(frames, top, left, self.crop_size, self.crop_size)

        label = self._parse_label(row["label"]) if "label" in row.index else -1
        generator = str(row["generator"]) if "generator" in row.index else None
        return frames, label, generator
