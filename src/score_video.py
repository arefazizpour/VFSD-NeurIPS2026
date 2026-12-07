"""Extract VFSD descriptors and score a single video with a saved real-only detector."""

import argparse
import json
import random
from pathlib import Path

import torch
import yaml

from ar_descriptor import descriptor_from_video
from common import resolve_device
from detector import load_detector, score_descriptors
from predictors import load_predictor
from video_dataset import load_video_clip, video_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--model", required=True, help="Path to saved detector.joblib")
    parser.add_argument("--config", default="configs/demo.yaml", help="YAML config with checkpoints & extract params")
    parser.add_argument("--device", default=None, help="Device override ('auto', 'cuda', 'cpu')")
    parser.add_argument("--output-json", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    detector = load_detector(args.model)
    extract = config["extract"]

    descriptor_fields = (
        "num_frames",
        "clip_sampling",
        "max_resolution",
        "crop_size",
        "kernel_size",
        "temporal_kernel_size",
        "num_scales",
        "init_lr",
        "max_iter",
        "patience",
        "eps",
    )
    stored_extract = detector.get("extract_config")
    if stored_extract is not None:
        mismatches = [
            f"{field} (config={extract.get(field)} vs detector={stored_extract.get(field)})"
            for field in descriptor_fields
            if field in stored_extract and extract.get(field) != stored_extract.get(field)
        ]
        if mismatches:
            raise ValueError(
                "Descriptor extraction settings differ from those stored in the detector: "
                + ", ".join(mismatches)
            )

    device = resolve_device(args.device or config.get("device", "auto"))
    clip_sampling = extract.get("clip_sampling", "first")
    max_resolution = extract.get("max_resolution")
    if max_resolution is not None and int(max_resolution) <= 0:
        max_resolution = None
    crop_size = extract.get("crop_size")
    if crop_size is not None and int(crop_size) <= 0:
        crop_size = None

    rng = random.Random(video_seed(Path(args.video).name))
    frames = load_video_clip(
        args.video,
        int(extract["num_frames"]),
        clip_sampling=clip_sampling,
        rng=rng,
    ).to(device)

    descriptors = {}
    for branch in detector["branches"]:
        pred_name = "ve-fsd" if branch == "ve" else "me-fsd"
        predictor = load_predictor(pred_name, config["checkpoints"][branch], device, max_raft_size=max_resolution)
        weight = descriptor_from_video(
            pred_name,
            predictor,
            frames,
            max_resolution=max_resolution,
            crop_size=crop_size,
            kernel_size=int(extract["kernel_size"]),
            temporal_kernel_size=int(extract["temporal_kernel_size"]),
            num_scales=int(extract.get("num_scales", 1)),
            init_lr=float(extract.get("init_lr", 1e-5)),
            max_iter=int(extract.get("max_iter", 1)),
            patience=int(extract.get("patience", 5)),
            eps=float(extract.get("eps", 1e-5)),
        )
        descriptors[branch] = weight.numpy()
        del predictor
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    scores = score_descriptors(detector, descriptors)
    threshold = detector["thresholds"]["fused_score"]
    prediction = "fake" if scores["fused_score"] > threshold else "real"

    result = {
        "video": args.video,
        "prediction": prediction,
        "threshold": threshold,
        "threshold_percentile": detector.get("threshold_percentile", 95.0),
        **scores,
    }
    output = json.dumps(result, indent=2)
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
