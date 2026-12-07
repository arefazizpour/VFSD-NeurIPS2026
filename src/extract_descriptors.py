"""Extract VE-FSD or ME-FSD 3D AR self-description vectors from videos listed in a metadata CSV."""

import argparse
import os
import time
from pathlib import Path

import torch
from tqdm import tqdm

from ar_descriptor import descriptor_from_video
from common import is_valid_generator_name, resolve_device, set_seed
from predictors import load_predictor
from video_dataset import VideoDataset


def cleanup_cuda(device: str) -> None:
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.empty_cache()
        time.sleep(0.02)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract VFSD descriptors (VE-FSD / ME-FSD)")
    parser.add_argument("--metadata-csv", type=str, required=True, help="CSV with video_path, label, and optional generator")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save .pth descriptors")
    parser.add_argument("--predictor", choices=["ve-fsd", "me-fsd"], required=True, help="Residual branch")
    parser.add_argument("--checkpoint", type=str, required=True, help="Predictor .pt or .ckpt checkpoint path")

    parser.add_argument("--num-frames", type=int, default=7, help="Consecutive frames per video (default: 7)")
    parser.add_argument(
        "--clip-sampling",
        choices=["first", "seeded"],
        default="first",
        help="Clip start selection: 'first' (paper Appendix A) or 'seeded' (deterministic random)",
    )
    parser.add_argument("--max-videos", type=int, default=None, help="Optional cap on number of videos")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="Device: 'auto', 'cuda', or 'cpu'")
    parser.add_argument(
        "--max-resolution",
        type=int,
        default=1080,
        help="Max frame dimension before optical flow (default: 1080; use 0 to disable)",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=512,
        help="Resize shorter edge + CenterCrop on residuals (default: 512; use 0 to disable)",
    )

    parser.add_argument("--kernel-size", type=int, default=11, help="Spatial AR neighborhood |A| (default: 11)")
    parser.add_argument(
        "--temporal-kernel-size",
        type=int,
        default=3,
        help="Temporal AR depth K (default: 3; 1 = spatial-only AR)",
    )
    parser.add_argument("--num-scales", type=int, default=1, help="Number of spatial scales (2D AR only)")
    parser.add_argument("--init-lr", type=float, default=1e-5, help="AR refinement learning rate")
    parser.add_argument("--max-iter", type=int, default=1, help="AR refinement steps (0 = closed-form KKT only)")
    parser.add_argument("--patience", type=int, default=5, help="Early-stopping patience")
    parser.add_argument("--eps", type=float, default=1e-5, help="Improvement threshold")

    parser.add_argument("--per-generator", action="store_true", help="Save under output_dir/<generator>/")
    parser.add_argument("--prefix", type=str, default="vfsd", help="Descriptor filename prefix")
    parser.add_argument("--oom-retries", type=int, default=2, help="Retries after CUDA OOM")
    parser.add_argument("--oom-resolution-backoff", type=float, default=0.75, help="Resolution scale on OOM retry")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    max_resolution = args.max_resolution if args.max_resolution and args.max_resolution > 0 else None
    crop_size = args.crop_size if args.crop_size and args.crop_size > 0 else None

    dataset = VideoDataset(
        csv_path=args.metadata_csv,
        num_frames=args.num_frames,
        max_videos=args.max_videos,
        random_seed=args.seed,
        clip_sampling=args.clip_sampling,
    )
    video_ids = dataset.data["video_path"].astype(str).str.replace("\\", "/", regex=False)
    if video_ids.duplicated().any():
        raise ValueError("Metadata CSV has duplicate video_path values; each video needs a unique ID")

    predictor = load_predictor(args.predictor, args.checkpoint, device, max_raft_size=max_resolution)
    os.makedirs(args.output_dir, exist_ok=True)

    num_ok = 0
    num_fail = 0

    for idx in tqdm(range(len(dataset)), desc=f"Extracting {args.predictor}"):
        try:
            frames_raw, _, generator = dataset[idx]
        except Exception as exc:
            num_fail += 1
            if args.verbose:
                print(f"[Load Skip] index={idx}: {exc}")
            continue

        current_max_res = max_resolution
        total_attempts = max(0, args.oom_retries) + 1
        success = False

        for attempt in range(total_attempts):
            frames = None
            ar_weight = None
            try:
                frames = frames_raw.to(device)
                ar_weight = descriptor_from_video(
                    args.predictor,
                    predictor,
                    frames,
                    max_resolution=current_max_res,
                    crop_size=crop_size,
                    kernel_size=args.kernel_size,
                    temporal_kernel_size=args.temporal_kernel_size,
                    num_scales=args.num_scales,
                    init_lr=args.init_lr,
                    max_iter=args.max_iter,
                    patience=args.patience,
                    eps=args.eps,
                    verbose=args.verbose,
                )

                save_dir = Path(args.output_dir)
                if args.per_generator and is_valid_generator_name(generator):
                    save_dir = save_dir / str(generator)
                save_dir.mkdir(parents=True, exist_ok=True)

                model_path = save_dir / f"{args.prefix}-{idx:06d}.pth"
                torch.save({"weight": ar_weight, "sample_id": video_ids.iloc[idx]}, model_path)
                num_ok += 1
                success = True
                break
            except torch.cuda.OutOfMemoryError as oom_exc:
                if args.verbose:
                    print(f"[OOM] index={idx}, attempt={attempt + 1}/{total_attempts}: {oom_exc}")
                cleanup_cuda(device)
                if current_max_res is not None:
                    current_max_res = max(128, int(current_max_res * args.oom_resolution_backoff))
                if attempt == total_attempts - 1:
                    num_fail += 1
            except Exception as exc:
                num_fail += 1
                if args.verbose:
                    print(f"[Skip] index={idx}: {exc}")
                break
            finally:
                del ar_weight, frames
                cleanup_cuda(device)

        if not success and args.verbose:
            print(f"[Final Skip] index={idx}")
        del frames_raw

    print("\nExtraction complete")
    print(f"  Saved descriptors: {num_ok}")
    print(f"  Skipped videos:    {num_fail}")
    print(f"  Output directory:  {args.output_dir}")


if __name__ == "__main__":
    main()
