"""Fit and save a reusable real-only VFSD anomaly detector."""

import argparse
from pathlib import Path

import yaml

from detector import fit_detector, save_detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ve-real-train-dir", type=str, default=None)
    parser.add_argument("--me-real-train-dir", type=str, default=None)
    parser.add_argument("--ve-real-calibration-dir", type=str, default=None)
    parser.add_argument("--me-real-calibration-dir", type=str, default=None)
    parser.add_argument("--config", type=str, default=None, help="Optional YAML whose extract settings are recorded")
    parser.add_argument("--output-model", type=str, required=True)
    parser.add_argument("--detector-type", choices=["gmm", "ocsvm", "iforest"], default="gmm")
    parser.add_argument("--n-components", type=int, default=10)
    parser.add_argument("--threshold-percentile", type=float, default=95.0)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    train = {
        name: directory
        for name, directory in (("ve", args.ve_real_train_dir), ("me", args.me_real_train_dir))
        if directory
    }
    cal = {
        name: directory
        for name, directory in (("ve", args.ve_real_calibration_dir), ("me", args.me_real_calibration_dir))
        if directory
    }
    extract_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")).get("extract") if args.config else None

    detector = fit_detector(
        train,
        cal or None,
        detector_type=args.detector_type,
        n_components=args.n_components,
        threshold_percentile=args.threshold_percentile,
        random_state=args.random_state,
        extract_config=extract_cfg,
    )
    save_detector(detector, args.output_model)
    print(f"Saved {args.detector_type.upper()} detector to {args.output_model}")
    print(f"  Calibrated P{args.threshold_percentile:g} fused threshold: {detector['thresholds']['fused_score']:.6f}")


if __name__ == "__main__":
    main()
