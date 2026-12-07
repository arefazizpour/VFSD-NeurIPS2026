"""Score descriptor batches by video ID and compute per-generator AUC and balanced accuracy."""

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import MinMaxScaler

from common import get_embeddings_with_ids, list_generator_dirs
from detector import load_detector, score_descriptors


def align_modalities(directories: Dict[str, str]) -> Dict[str, Dict[str, np.ndarray]]:
    """Load branch descriptors and enforce identical video IDs across branches."""
    maps = {name: get_embeddings_with_ids(directory) for name, directory in directories.items()}
    if not maps or any(not vectors for vectors in maps.values()):
        raise ValueError(f"Missing descriptors in {directories}")

    first_name, first_map = next(iter(maps.items()))
    expected = set(first_map)
    for name, vectors in maps.items():
        if set(vectors) != expected:
            missing = sorted(expected - set(vectors))
            extra = sorted(set(vectors) - expected)
            raise ValueError(
                f"Video IDs differ between {first_name} and {name}: "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )
    return {video_id: {name: maps[name][video_id] for name in maps} for video_id in sorted(expected)}


def score_batch(
    detector: dict,
    real_dirs: Dict[str, str],
    fake_dirs: Dict[str, str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Score real vs. per-generator fake descriptors and compute summary metrics."""
    branches = set(detector["branches"])
    if set(real_dirs) != branches or set(fake_dirs) != branches:
        raise ValueError("Real and fake directories must match detector branches")

    real = align_modalities(real_dirs)
    generators = sorted({d.name for p in fake_dirs.values() for d in list_generator_dirs(p)})
    if not generators:
        raise ValueError("No generator subdirectories found under fake descriptor directory")

    tau_fused = detector["thresholds"]["fused_score"]

    rows = []
    auc_rows = []
    for generator in generators:
        per_gen_dirs = {name: str(Path(path) / generator) for name, path in fake_dirs.items()}
        fake = align_modalities(per_gen_dirs)

        current = []
        for label, samples in ((0, real), (1, fake)):
            for video_id, descriptors in samples.items():
                scored = score_descriptors(detector, descriptors)
                current.append(
                    {
                        "video_id": video_id,
                        "generator": generator,
                        "label": label,
                        **scored,
                        "prediction": int(scored["fused_score"] > tau_fused),
                    }
                )

        labels = np.array([row["label"] for row in current])
        auc_row = {
            "generator": generator,
            "num_real_samples": len(real),
            "num_fake_samples": len(fake),
        }
        for name in sorted(branches):
            auc_row[f"{name}_auc"] = float(roc_auc_score(labels, [r[f"{name}_score"] for r in current]))

        if len(branches) > 1:
            fused_vals = np.asarray([r["fused_score"] for r in current])
            sum_ll_vals = np.asarray([r["sum_ll_score"] for r in current])
            auc_row["ve_me_auc"] = float(roc_auc_score(labels, fused_vals))
            auc_row["ve_me_sum_ll_auc"] = float(roc_auc_score(labels, sum_ll_vals))
            auc_row["ve_me_bal_acc"] = float(balanced_accuracy_score(labels, [r["prediction"] for r in current]))

            normalized = [
                MinMaxScaler().fit_transform(np.asarray([r[f"{name}_score"] for r in current]).reshape(-1, 1)).ravel()
                for name in ("ve", "me")
            ]
            auc_row["ve_me_legacy_auc"] = float(roc_auc_score(labels, normalized[0] * normalized[1]))
        else:
            only_branch = next(iter(branches))
            tau_single = detector["branches"][only_branch]["threshold"]
            preds = [int(r[f"{only_branch}_score"] > tau_single) for r in current]
            auc_row[f"{only_branch}_bal_acc"] = float(balanced_accuracy_score(labels, preds))

        auc_rows.append(auc_row)
        rows.extend(current)

    summary = pd.DataFrame(auc_rows).sort_values("generator")
    aggregate = {
        "generator": "all_generators",
        "num_real_samples": len(real),
        "num_fake_samples": int(summary["num_fake_samples"].sum()),
    }
    for column in summary.columns:
        if column.endswith("_auc") or column.endswith("_bal_acc"):
            aggregate[column] = float(summary[column].mean())
    summary = pd.concat([pd.DataFrame([aggregate]), summary], ignore_index=True)
    return pd.DataFrame(rows), summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--ve-real-dir")
    parser.add_argument("--me-real-dir")
    parser.add_argument("--ve-fake-dir")
    parser.add_argument("--me-fake-dir")
    parser.add_argument("--scores-csv", required=True)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()

    detector = load_detector(args.model)
    real_dirs = {name: d for name, d in (("ve", args.ve_real_dir), ("me", args.me_real_dir)) if d}
    fake_dirs = {name: d for name, d in (("ve", args.ve_fake_dir), ("me", args.me_fake_dir)) if d}

    scores, summary = score_batch(detector, real_dirs, fake_dirs)
    for path, frame in ((args.scores_csv, scores), (args.output_csv, summary)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, float_format="%.6f")
        print(f"Saved {path}")

    print("\nDetection Summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
