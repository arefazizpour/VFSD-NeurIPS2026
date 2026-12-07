"""Spatio-temporal residual extraction and 3D AR self-description fitting."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import CenterCrop, Compose, Resize

from predictors import MotionEvolutionPredictor, VisualEvolutionPredictor


class _ARModelDummy(nn.Module):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight


def maybe_downscale_video(video: torch.Tensor, max_resolution: Optional[int]) -> torch.Tensor:
    """Downscale [C, T, H, W] so max(H, W) <= max_resolution (multiples of 8)."""
    if max_resolution is None:
        return video

    _, t_frames, h, w = video.shape
    if max(h, w) <= max_resolution:
        return video

    scale = float(max_resolution) / float(max(h, w))
    new_h = max(8, (int(h * scale) // 8) * 8)
    new_w = max(8, (int(w * scale) // 8) * 8)

    return F.interpolate(
        video.unsqueeze(0),
        size=(t_frames, new_h, new_w),
        mode="trilinear",
        align_corners=False,
    ).squeeze(0)


def extract_ve_residuals(
    model: VisualEvolutionPredictor,
    video: torch.Tensor,
    temporal_kernel_size: int,
) -> torch.Tensor:
    """Extract VE-FSD residual tensor from one video [C, T, H, W]."""
    _, t_frames, _, _ = video.shape
    if t_frames < 2:
        raise ValueError(f"Need at least 2 frames for VE-FSD, got {t_frames}")

    residual_list = []
    with torch.inference_mode():
        for t in range(t_frames - 1):
            frame_t = video[:, t, :, :].unsqueeze(0)
            frame_next = video[:, t + 1, :, :].unsqueeze(0)
            residual_list.append(model(frame_t, frame_next))

    residuals = torch.cat(residual_list, dim=0)  # [T-1, C_out, H, W]
    if temporal_kernel_size > 1:
        return residuals.permute(1, 0, 2, 3).unsqueeze(0)  # [1, C_out, T-1, H, W]
    return residuals.reshape(-1, residuals.shape[-2], residuals.shape[-1]).unsqueeze(0)


def extract_me_residuals(
    model: MotionEvolutionPredictor,
    video: torch.Tensor,
    temporal_kernel_size: int,
) -> torch.Tensor:
    """Extract ME-FSD residual tensor (2 flow channels) from one video [C, T, H, W]."""
    _, t_frames, _, _ = video.shape
    min_frames_needed = model.num_past_flows + 2
    if t_frames < min_frames_needed:
        raise ValueError(
            f"Need at least {min_frames_needed} frames for ME-FSD "
            f"(got {t_frames}, num_past_flows={model.num_past_flows})"
        )

    residual_list = []
    with torch.inference_mode():
        for start_t in range(t_frames - min_frames_needed + 1):
            frame_seq = video[:, start_t : start_t + min_frames_needed, :, :].unsqueeze(0)
            residual_list.append(model(frame_seq))

    residuals = torch.cat(residual_list, dim=0)  # [T', 2, H, W]
    if temporal_kernel_size > 1:
        return residuals.permute(1, 0, 2, 3).unsqueeze(0)  # [1, 2, T', H, W]
    return residuals.reshape(-1, residuals.shape[-2], residuals.shape[-1]).unsqueeze(0)


def apply_residual_crop(residuals: torch.Tensor, crop_size: Optional[int]) -> torch.Tensor:
    """Resize shorter edge to crop_size and CenterCrop(crop_size) for both 4D and 5D residuals."""
    if crop_size is None:
        return residuals

    transform = Compose([Resize(crop_size), CenterCrop(crop_size)])
    if residuals.dim() == 5:
        _, channels, t_frames, height, width = residuals.shape
        res_t = residuals.permute(0, 2, 1, 3, 4).reshape(t_frames, channels, height, width)
        res_t = transform(res_t)
        return res_t.reshape(1, t_frames, channels, crop_size, crop_size).permute(0, 2, 1, 3, 4)

    if residuals.dim() == 4:
        return transform(residuals)

    raise ValueError(f"Expected 4D or 5D residual tensor, got {residuals.dim()}D")


def _accumulate_gram(
    x_in: torch.Tensor,
    y_in: torch.Tensor,
    chunk_size: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact float64 (X^T X, X^T y, y^T y) in chunks to avoid multi-GB GPU allocations."""
    n_samples, n_features = x_in.shape
    xtx = torch.zeros((n_features, n_features), device=x_in.device, dtype=torch.float64)
    xty = torch.zeros((n_features,), device=x_in.device, dtype=torch.float64)
    yty = torch.zeros((), device=x_in.device, dtype=torch.float64)

    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        xc = x_in[start:end].to(torch.float64)
        yc = y_in[start:end].to(torch.float64)
        xtx.addmm_(xc.T, xc)
        xty.addmv_(xc.T, yc)
        yty.add_(torch.dot(yc, yc))
    return xtx, xty, yty


def _solve_constrained_least_squares_from_gram(
    xtx: torch.Tensor,
    xty: torch.Tensor,
    a_mat: torch.Tensor,
    b_vec: torch.Tensor,
    lambda_reg: float = 1e-5,
) -> torch.Tensor:
    """Solve min ||X phi - y||^2 + lambda ||phi||^2 subject to A phi = b via KKT system."""
    total_features = xtx.shape[0]
    xtx_reg = xtx + lambda_reg * torch.eye(total_features, device=xtx.device, dtype=xtx.dtype)

    num_constraints = a_mat.shape[0]
    top = torch.cat([xtx_reg, a_mat.T], dim=1)
    bottom = torch.cat(
        [a_mat, torch.zeros(num_constraints, num_constraints, device=xtx.device, dtype=xtx.dtype)],
        dim=1,
    )
    lhs = torch.cat([top, bottom], dim=0)
    rhs = torch.cat([xty, b_vec], dim=0)
    return torch.linalg.solve(lhs, rhs)[:total_features]


def fit_ar_descriptor(
    residuals: torch.Tensor,
    kernel_size: int = 11,
    temporal_kernel_size: int = 3,
    num_scales: int = 1,
    init_lr: float = 1e-5,
    max_iter: int = 1,
    patience: int = 5,
    eps: float = 1e-5,
    lambda_reg: float = 1e-5,
    verbose: bool = False,
) -> torch.Tensor:
    """Fit shared-channel 3D (or 2D) AR self-description weights to a residual volume.

    Default (kernel_size=11, temporal_kernel_size=3) yields a 362-D descriptor:
    11 * 11 * 3 - 1 = 362 predictors predicting the center spatio-temporal residual.
    """
    dtype = torch.float32
    residuals = residuals.clone().to(dtype)

    b = kernel_size
    b_t = temporal_kernel_size
    k_channels = residuals.shape[1]
    n_scales = num_scales

    is_spatiotemporal = False
    if residuals.dim() == 5 and b_t > 1:
        t_frames = residuals.shape[2]
        if t_frames >= b_t:
            is_spatiotemporal = True
        else:
            residuals = residuals.reshape(1, k_channels * t_frames, residuals.shape[3], residuals.shape[4])
            k_channels = residuals.shape[1]

    patches = []
    if is_spatiotemporal:
        n_scales = 1
        for scale_idx in range(n_scales):
            scale_factor = 2**scale_idx
            _, _, t_frames, h, w = residuals.shape
            scaled = F.interpolate(
                residuals,
                size=(t_frames, int(h / scale_factor), int(w / scale_factor)),
                mode="trilinear",
                antialias=False,
            )
            scaled = F.pad(
                scaled,
                (b // 2, b // 2, b // 2, b // 2, b_t // 2, b_t // 2),
                mode="reflect",
            )
            unfolded = scaled[0].unfold(1, b_t, 1).unfold(2, b, 1).unfold(3, b, 1)
            unfolded = unfolded.permute(1, 2, 3, 0, 4, 5, 6).reshape(-1, k_channels, b_t, b, b)
            patches.append(unfolded)

        patches_tensor = torch.cat(patches, dim=0)
        num_patches = patches_tensor.shape[0]
        center_t, center_s = b_t // 2, b // 2
        mask = torch.ones(b_t, b, b, dtype=torch.bool, device=patches_tensor.device)
        mask[center_t, center_s, center_s] = False
        n_features = int(mask.sum().item())
        x = patches_tensor[:, :, mask].view(num_patches, k_channels, n_features)
        y = patches_tensor[:, :, center_t, center_s, center_s]
    else:
        for scale_idx in range(n_scales):
            scale_factor = 2**scale_idx
            scaled = F.interpolate(
                residuals,
                scale_factor=1.0 / scale_factor,
                mode="bilinear",
                antialias=False,
            )
            scaled = F.pad(scaled, (b // 2, b // 2, b // 2, b // 2), mode="reflect")
            unfolded = scaled[0].unfold(1, b, 1).unfold(2, b, 1)
            unfolded = unfolded.reshape(k_channels, -1, b, b).permute(1, 0, 2, 3)
            patches.append(unfolded)

        patches_tensor = torch.cat(patches, dim=0)
        num_patches = patches_tensor.shape[0]
        center = b // 2
        mask = torch.ones(b, b, dtype=torch.bool, device=patches_tensor.device)
        mask[center, center] = False
        n_features = int(mask.sum().item())
        x = patches_tensor[:, :, mask].view(num_patches, k_channels, n_features)
        y = patches_tensor[:, :, center, center]

    x = x.reshape(-1, n_features)
    y = y.reshape(-1)
    del patches, patches_tensor

    xtx, xty, yty = _accumulate_gram(x, y)
    del x, y

    a = torch.ones(1, n_features, device=xtx.device, dtype=torch.float64)
    b_vec = torch.ones(1, device=xtx.device, dtype=torch.float64)
    phi = _solve_constrained_least_squares_from_gram(
        xtx,
        xty,
        a,
        b_vec,
        lambda_reg=lambda_reg,
    ).to(dtype)

    # Evaluate ||X w - y||_2 directly from the Gram summary (O(d^2) memory & compute).
    xtx_f = xtx.to(dtype)
    xty_f = xty.to(dtype)
    yty_f = yty.to(dtype)

    def _l2_loss(w: torch.Tensor) -> torch.Tensor:
        sq = torch.dot(w, xtx_f @ w) - 2.0 * torch.dot(w, xty_f) + yty_f
        return torch.sqrt(torch.clamp(sq, min=1e-12))

    model = _ARModelDummy(phi)
    with torch.no_grad():
        best_loss = _l2_loss(model.weight).item()
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_it = 0

    if max_iter > 0:
        optimizer = torch.optim.AdamW(model.parameters(), lr=init_lr)
        for it in range(max_iter):
            optimizer.zero_grad()
            loss = _l2_loss(model.weight)
            loss.backward()
            optimizer.step()

            if loss.item() < best_loss - eps:
                best_loss = loss.item()
                best_it = it
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                model.load_state_dict(best_state)

            if it - best_it > patience:
                break

    if verbose:
        print(f"AR fit done: best_loss={best_loss:.5f}, best_iter={best_it}")

    return best_state["weight"].detach().cpu()


def descriptor_from_video(
    predictor_name: str,
    predictor: nn.Module,
    frames: torch.Tensor,
    *,
    max_resolution: Optional[int] = 1080,
    crop_size: Optional[int] = 512,
    kernel_size: int = 11,
    temporal_kernel_size: int = 3,
    num_scales: int = 1,
    init_lr: float = 1e-5,
    max_iter: int = 1,
    patience: int = 5,
    eps: float = 1e-5,
    verbose: bool = False,
) -> torch.Tensor:
    """Unified residual extraction + AR fitting path for both batch and single-video inference."""
    frames = maybe_downscale_video(frames, max_resolution)
    if predictor_name == "ve-fsd":
        residuals = extract_ve_residuals(predictor, frames, temporal_kernel_size)
    elif predictor_name == "me-fsd":
        residuals = extract_me_residuals(predictor, frames, temporal_kernel_size)
    else:
        raise ValueError(f"Unknown predictor: {predictor_name!r}")

    residuals = apply_residual_crop(residuals, crop_size)
    return fit_ar_descriptor(
        residuals,
        kernel_size=kernel_size,
        temporal_kernel_size=temporal_kernel_size,
        num_scales=num_scales,
        init_lr=init_lr,
        max_iter=max_iter,
        patience=patience,
        eps=eps,
        verbose=verbose,
    )
