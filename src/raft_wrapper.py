"""Minimal RAFT optical flow wrapper built on torchvision."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.optical_flow import (
    Raft_Large_Weights,
    Raft_Small_Weights,
    raft_large,
    raft_small,
)


class RAFTWrapper(nn.Module):
    """Computes consecutive-frame optical flow using torchvision RAFT."""

    def __init__(self, model_size: str = "large", pretrained: bool = True):
        super().__init__()
        self.model_size = model_size

        if model_size == "small":
            default_weights = Raft_Small_Weights.DEFAULT
            self.model = raft_small(weights=default_weights if pretrained else None)
        elif model_size == "large":
            default_weights = Raft_Large_Weights.DEFAULT
            self.model = raft_large(weights=default_weights if pretrained else None)
        else:
            raise ValueError(f"RAFT model_size must be 'small' or 'large', got {model_size!r}")

        self.transforms = default_weights.transforms()
        self.model.eval()

    @staticmethod
    def _pad_to_multiple_of_8(frames: torch.Tensor) -> torch.Tensor:
        _, _, h, w = frames.shape
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        if pad_h > 0 or pad_w > 0:
            frames = F.pad(frames, (0, pad_w, 0, pad_h), mode="replicate")
        return frames

    def compute_flow(self, frame1: torch.Tensor, frame2: torch.Tensor) -> torch.Tensor:
        """Compute optical flow [B, 2, H, W] (or [2, H, W] for 3D input) from frame1 -> frame2."""
        squeeze_output = False
        if frame1.dim() == 3:
            frame1 = frame1.unsqueeze(0)
            frame2 = frame2.unsqueeze(0)
            squeeze_output = True

        _, _, h, w = frame1.shape
        with torch.inference_mode():
            f1_prep = self._pad_to_multiple_of_8(frame1)
            f2_prep = self._pad_to_multiple_of_8(frame2)
            f1_prep, f2_prep = self.transforms(f1_prep, f2_prep)
            flow = self.model(f1_prep, f2_prep)[-1]

        flow = flow[:, :, :h, :w]
        if squeeze_output:
            flow = flow.squeeze(0)
        return flow

    def compute_video_flows(self, video_frames: torch.Tensor) -> torch.Tensor:
        """Compute consecutive flows for [C, T, H, W] -> [2, T-1, H, W] or [B, C, T, H, W] -> [B, 2, T-1, H, W]."""
        if video_frames.dim() == 4:
            _, t_frames, _, _ = video_frames.shape
            flows = [
                self.compute_flow(video_frames[:, t, :, :], video_frames[:, t + 1, :, :])
                for t in range(t_frames - 1)
            ]
            return torch.stack(flows, dim=0).permute(1, 0, 2, 3)

        if video_frames.dim() == 5:
            bsz = video_frames.shape[0]
            return torch.stack([self.compute_video_flows(video_frames[b]) for b in range(bsz)], dim=0)

        raise ValueError(f"Expected 4D or 5D tensor, got {video_frames.dim()}D")

    def forward(self, video_frames: torch.Tensor) -> torch.Tensor:
        return self.compute_video_flows(video_frames)
