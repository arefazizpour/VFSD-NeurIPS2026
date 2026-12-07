"""Pure-PyTorch training script for VE-FSD and ME-FSD linear predictors on real videos.

Reproduces Section 3.2 / Appendix A predictor training without requiring PyTorch Lightning.
Saves compact ~10 KB `.pt` checkpoints compatible with `extract_descriptors.py` and `score_video.py`.
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from common import resolve_device, set_seed
from predictors import (
    MotionEvolutionPredictor,
    VisualEvolutionPredictor,
    save_predictor_checkpoint,
)
from video_dataset import VideoDataset


class _FramePairDataset(Dataset):
    def __init__(self, video_ds: VideoDataset, samples_per_video: int = 5, seed: int = 42):
        self.video_ds = video_ds
        self.samples_per_video = samples_per_video
        self.rng = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return len(self.video_ds) * self.samples_per_video

    def __getitem__(self, idx: int):
        vid_idx = idx // self.samples_per_video
        frames, _, _ = self.video_ds[vid_idx]  # [C, T, H, W]
        t = int(torch.randint(0, frames.shape[1] - 1, (1,), generator=self.rng).item())
        return frames[:, t], frames[:, t + 1]


class _FlowSequenceDataset(Dataset):
    def __init__(self, video_ds: VideoDataset, seq_len: int, samples_per_video: int = 3, seed: int = 42):
        self.video_ds = video_ds
        self.seq_len = seq_len
        self.samples_per_video = samples_per_video
        self.rng = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return len(self.video_ds) * self.samples_per_video

    def __getitem__(self, idx: int):
        vid_idx = idx // self.samples_per_video
        frames, _, _ = self.video_ds[vid_idx]  # [C, T, H, W]
        max_start = frames.shape[1] - self.seq_len
        start = int(torch.randint(0, max_start + 1, (1,), generator=self.rng).item()) if max_start > 0 else 0
        return frames[:, start : start + self.seq_len]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train VE-FSD or ME-FSD linear predictor on real videos")
    parser.add_argument("--predictor", choices=["ve-fsd", "me-fsd"], required=True)
    parser.add_argument("--train-csv", type=str, required=True, help="Metadata CSV of real training videos")
    parser.add_argument("--val-csv", type=str, default=None, help="Optional real validation CSV")
    parser.add_argument("--output", type=str, required=True, help="Output path for compact .pt checkpoint")

    parser.add_argument("--raft-size", choices=["small", "large"], default=None, help="Default: large (VE), small (ME)")
    parser.add_argument("--num-past-flows", type=int, default=1, help="ME-FSD flow history L (default: 1)")
    parser.add_argument("--kernel-size", type=int, default=11)
    parser.add_argument("--loss", choices=["mse", "l1"], default=None, help="Default: mse (VE), l1 (ME)")
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--frames-per-video", type=int, default=10)
    parser.add_argument("--samples-per-video", type=int, default=None, help="Default: 5 (VE), 3 (ME)")
    parser.add_argument("--max-train-videos", type=int, default=5000)
    parser.add_argument("--max-val-videos", type=int, default=200)

    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    is_ve = args.predictor == "ve-fsd"
    raft_size = args.raft_size or ("large" if is_ve else "small")
    loss_name = args.loss or ("mse" if is_ve else "l1")
    samples_per_video = args.samples_per_video or (5 if is_ve else 3)

    loss_fn = nn.MSELoss() if loss_name == "mse" else nn.L1Loss()

    train_vids = VideoDataset(
        args.train_csv,
        num_frames=args.frames_per_video,
        max_videos=args.max_train_videos,
        random_seed=args.seed,
        clip_sampling="seeded",
        crop_size=args.crop_size,
    )
    val_vids = VideoDataset(
        args.val_csv or args.train_csv,
        num_frames=args.frames_per_video,
        max_videos=args.max_val_videos,
        random_seed=args.seed + 1,
        clip_sampling="first",
        crop_size=args.crop_size,
    )

    if is_ve:
        model = VisualEvolutionPredictor(
            raft_model_size=raft_size,
            kernel_size=args.kernel_size,
            pretrained_raft=True,
        ).to(device)
        train_ds = _FramePairDataset(train_vids, samples_per_video=samples_per_video, seed=args.seed)
        val_ds = _FramePairDataset(val_vids, samples_per_video=samples_per_video, seed=args.seed + 1)
    else:
        model = MotionEvolutionPredictor(
            num_past_flows=args.num_past_flows,
            raft_model_size=raft_size,
            kernel_size=args.kernel_size,
            pretrained_raft=True,
        ).to(device)
        seq_len = args.num_past_flows + 2
        train_ds = _FlowSequenceDataset(train_vids, seq_len=seq_len, samples_per_video=samples_per_video, seed=args.seed)
        val_ds = _FlowSequenceDataset(val_vids, seq_len=seq_len, samples_per_video=samples_per_video, seed=args.seed + 1)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    optimizer = torch.optim.AdamW(model.predictor.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.75, patience=0)

    best_val = float("inf")
    stale_epochs = 0
    training_meta = {
        "loss": loss_name,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "crop_size": args.crop_size,
        "max_train_videos": args.max_train_videos,
    }

    for epoch in range(1, args.epochs + 1):
        model.predictor.train()
        train_loss_sum = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs} [train]", leave=False):
            optimizer.zero_grad()
            if is_ve:
                f_t, f_next = batch[0].to(device), batch[1].to(device)
                pred, target = model.predict_next_frame(f_t, f_next)
            else:
                pred, target = model.predict_next_flow(batch.to(device))
            loss = loss_fn(pred, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), args.grad_clip)
            optimizer.step()
            train_loss_sum += float(loss.item())

        model.predictor.eval()
        val_loss_sum = 0.0
        with torch.inference_mode():
            for batch in val_loader:
                if is_ve:
                    f_t, f_next = batch[0].to(device), batch[1].to(device)
                    pred, target = model.predict_next_frame(f_t, f_next)
                else:
                    pred, target = model.predict_next_flow(batch.to(device))
                val_loss_sum += float(loss_fn(pred, target).item())

        train_loss = train_loss_sum / max(1, len(train_loader))
        val_loss = val_loss_sum / max(1, len(val_loader))
        scheduler.step(val_loss)
        print(f"Epoch {epoch:02d} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            stale_epochs = 0
            save_predictor_checkpoint(model, args.output, training_config=training_meta)
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stopping after {epoch} epochs (best val_loss={best_val:.6f})")
                break

    print(f"Best checkpoint saved to {Path(args.output).resolve()} (val_loss={best_val:.6f})")


if __name__ == "__main__":
    main()
