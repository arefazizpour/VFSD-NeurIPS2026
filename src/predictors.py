"""Pure-PyTorch linear predictors for VE-FSD (visual evolution) and ME-FSD (motion evolution).

Loads both compact exported `.pt` predictor checkpoints (~10 KB, no Lightning dependency)
and original PyTorch Lightning `.ckpt` checkpoints seamlessly.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from raft_wrapper import RAFTWrapper


def resize_for_raft(frame: torch.Tensor, max_size: Optional[int] = 1080) -> torch.Tensor:
    """Downscale [B, C, H, W] so max(H, W) <= max_size while preserving aspect ratio (multiples of 8)."""
    if max_size is None:
        return frame

    _, _, h, w = frame.shape
    if max(h, w) <= max_size:
        return frame

    if h >= w:
        new_h = max_size
        new_w = int(w * max_size / h)
    else:
        new_w = max_size
        new_h = int(h * max_size / w)

    new_h = max((new_h // 8) * 8, 8)
    new_w = max((new_w // 8) * 8, 8)
    return F.interpolate(frame, size=(new_h, new_w), mode="bilinear", align_corners=False)


class LinearPredictor(nn.Module):
    """Single purely linear 2D convolutional filter (11x11, no activation)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 11):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding="same")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class VisualEvolutionPredictor(nn.Module):
    """VE-FSD predictor f_I: predicts I_t from [I_{t-1}, O_{t-1}] and returns r_t^I = I_t - I_hat_t."""

    def __init__(
        self,
        raft_model_size: str = "large",
        kernel_size: int = 11,
        use_grayscale: bool = False,
        max_raft_size: Optional[int] = 1080,
        pretrained_raft: bool = True,
    ):
        super().__init__()
        self.raft_model_size = raft_model_size
        self.kernel_size = kernel_size
        self.use_grayscale = use_grayscale
        self.max_raft_size = max_raft_size

        frame_channels = 1 if use_grayscale else 3
        self.raft = RAFTWrapper(model_size=raft_model_size, pretrained=pretrained_raft)
        self.raft.eval()
        for param in self.raft.parameters():
            param.requires_grad = False

        self.predictor = LinearPredictor(
            in_channels=frame_channels + 2,
            out_channels=frame_channels,
            kernel_size=kernel_size,
        )

    def _compute_flow(
        self, frame_t: torch.Tensor, frame_t_plus_1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f_t = resize_for_raft(frame_t, max_size=self.max_raft_size)
        f_next = resize_for_raft(frame_t_plus_1, max_size=self.max_raft_size)
        frames_stacked = torch.stack([f_t, f_next], dim=2)
        with torch.inference_mode():
            flow = self.raft(frames_stacked)[:, :, 0, :, :]
        if flow.shape[-2:] != f_t.shape[-2:]:
            flow = F.interpolate(flow, size=f_t.shape[-2:], mode="bilinear", align_corners=False)
        return flow, f_t, f_next

    def _preprocess_frames(
        self, frame_t: torch.Tensor, frame_t_plus_1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_grayscale:
            frame_t = 0.299 * frame_t[:, 0:1] + 0.587 * frame_t[:, 1:2] + 0.114 * frame_t[:, 2:3]
            frame_t_plus_1 = (
                0.299 * frame_t_plus_1[:, 0:1]
                + 0.587 * frame_t_plus_1[:, 1:2]
                + 0.114 * frame_t_plus_1[:, 2:3]
            )
        return frame_t.float() / 255.0, frame_t_plus_1.float() / 255.0

    def predict_next_frame(
        self, frame_t: torch.Tensor, frame_t_plus_1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (predicted_next_frame, target_next_frame) in [0, 1]."""
        flow, f_t, f_next = self._compute_flow(frame_t, frame_t_plus_1)
        f_t_norm, f_next_norm = self._preprocess_frames(f_t, f_next)
        # Detach flow so gradients only flow through the linear predictor during training.
        model_input = torch.cat([f_t_norm, flow.detach()], dim=1)
        pred = self.predictor(model_input)
        if pred.shape[-2:] != f_next_norm.shape[-2:]:
            pred = F.interpolate(pred, size=f_next_norm.shape[-2:], mode="bilinear", align_corners=False)
        return pred, f_next_norm

    def forward(self, frame_t: torch.Tensor, frame_t_plus_1: torch.Tensor) -> torch.Tensor:
        pred, target = self.predict_next_frame(frame_t, frame_t_plus_1)
        return target - pred

    def model_config(self) -> Dict[str, Any]:
        return {
            "predictor": "linear",
            "raft_model_size": self.raft_model_size,
            "kernel_size": self.kernel_size,
            "use_grayscale": self.use_grayscale,
        }


class MotionEvolutionPredictor(nn.Module):
    """ME-FSD predictor f_O: predicts O_t from past L flows and returns r_t^O = O_t - O_hat_t."""

    def __init__(
        self,
        num_past_flows: int = 1,
        raft_model_size: str = "small",
        kernel_size: int = 11,
        max_raft_size: Optional[int] = 1080,
        pretrained_raft: bool = True,
    ):
        super().__init__()
        self.num_past_flows = num_past_flows
        self.raft_model_size = raft_model_size
        self.kernel_size = kernel_size
        self.max_raft_size = max_raft_size

        self.raft = RAFTWrapper(model_size=raft_model_size, pretrained=pretrained_raft)
        self.raft.eval()
        for param in self.raft.parameters():
            param.requires_grad = False

        self.predictor = LinearPredictor(
            in_channels=num_past_flows * 2,
            out_channels=2,
            kernel_size=kernel_size,
        )

    def _compute_flows(self, frames: torch.Tensor, only_last_n_flows: Optional[int] = None) -> torch.Tensor:
        bsz, channels, t_frames, h, w = frames.shape
        if t_frames < 2:
            raise ValueError(f"Need at least 2 frames, got {t_frames}")

        if only_last_n_flows is not None and only_last_n_flows < t_frames - 1:
            start_t = t_frames - only_last_n_flows - 1
            frames = frames[:, :, start_t:, :, :]

        _, _, t_use, h, w = frames.shape
        resized = resize_for_raft(frames.reshape(bsz * t_use, channels, h, w), max_size=self.max_raft_size)
        resized = resized.reshape(bsz, channels, t_use, *resized.shape[-2:])

        flows = []
        with torch.inference_mode():
            for t in range(t_use - 1):
                pair = torch.stack([resized[:, :, t], resized[:, :, t + 1]], dim=2)
                flows.append(self.raft(pair)[:, :, 0, :, :])
        return torch.stack(flows, dim=2)

    def predict_next_flow(self, frames: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (predicted_flow, target_flow) of shape [B, 2, H, W]."""
        flows = self._compute_flows(frames, only_last_n_flows=self.num_past_flows + 1)
        if flows.shape[2] < self.num_past_flows + 1:
            raise ValueError(
                f"Need at least {self.num_past_flows + 1} flows for prediction, got {flows.shape[2]}"
            )
        past_flows = flows[:, :, :-1, :, :].detach()
        target_flow = flows[:, :, -1, :, :].detach()
        past_flat = past_flows.reshape(past_flows.shape[0], -1, past_flows.shape[-2], past_flows.shape[-1])
        pred = self.predictor(past_flat)
        return pred, target_flow

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        pred, target = self.predict_next_flow(frames)
        return target - pred

    def model_config(self) -> Dict[str, Any]:
        return {
            "predictor": "linear",
            "num_past_flows": self.num_past_flows,
            "raft_model_size": self.raft_model_size,
            "kernel_size": self.kernel_size,
        }


def save_predictor_checkpoint(
    model: nn.Module,
    path: str,
    training_config: Optional[Dict[str, Any]] = None,
) -> None:
    """Save compact pure-PyTorch linear predictor weights (~5-10 KB, excluding frozen RAFT)."""
    branch = "ve-fsd" if isinstance(model, VisualEvolutionPredictor) else "me-fsd"
    payload = {
        "format_version": 1,
        "branch": branch,
        "model_config": model.model_config(),
        "training_config": training_config or {},
        "predictor_state_dict": {k: v.detach().cpu() for k, v in model.predictor.state_dict().items()},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_predictor(
    predictor_name: str,
    checkpoint_path: str,
    device: str,
    max_raft_size: Optional[int] = 1080,
) -> nn.Module:
    """Load VE-FSD or ME-FSD predictor from either a compact `.pt` file or a Lightning `.ckpt`."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if "predictor_state_dict" in ckpt:
        model_cfg = ckpt.get("model_config", {})
        pred_state = ckpt["predictor_state_dict"]
    elif "state_dict" in ckpt:
        model_cfg = ckpt.get("hyper_parameters", {}).get("model_config", {})
        pred_state = {
            k[len("predictor.") :]: v
            for k, v in ckpt["state_dict"].items()
            if k.startswith("predictor.")
        }
    else:
        raise ValueError(f"Unrecognized checkpoint format in {checkpoint_path}")

    if not pred_state:
        raise ValueError(f"No linear predictor weights found in {checkpoint_path}")

    kernel_size = int(model_cfg.get("kernel_size", pred_state["conv.weight"].shape[-1]))

    if predictor_name == "ve-fsd":
        model = VisualEvolutionPredictor(
            raft_model_size=model_cfg.get("raft_model_size", "large"),
            kernel_size=kernel_size,
            use_grayscale=bool(model_cfg.get("use_grayscale", False)),
            max_raft_size=max_raft_size,
            pretrained_raft=True,
        )
    elif predictor_name == "me-fsd":
        in_ch = int(pred_state["conv.weight"].shape[1])
        num_past_flows = int(model_cfg.get("num_past_flows", in_ch // 2))
        model = MotionEvolutionPredictor(
            num_past_flows=num_past_flows,
            raft_model_size=model_cfg.get("raft_model_size", "small"),
            kernel_size=kernel_size,
            max_raft_size=max_raft_size,
            pretrained_raft=True,
        )
    else:
        raise ValueError(f"Unknown predictor_name: {predictor_name!r} (expected 've-fsd' or 'me-fsd')")

    model.predictor.load_state_dict(pred_state, strict=True)
    return model.to(device).eval()
