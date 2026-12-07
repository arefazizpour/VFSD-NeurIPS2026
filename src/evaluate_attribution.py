"""Source generator attribution evaluation (Protocol B, Table 3).

Supports:
- Classifiers: Linear SVM (C=1.0, Paper Sec. 5.1 / Table 3) and KNN (K=5, Paper Sec. 5.4 / Table 3).
- Modalities: VE-FSD ('ve'), ME-FSD ('me'), or concatenated VFSD ('ve+me').
- Normalization: per-branch StandardScaler ('standard', exact Table 3 notebook) or L2 norm ('l2').
- Data input: either pre-split train/test directories OR single combined directories with
  automatic stratified 80%/20% train/test splitting (matching Paper Sec. 5.4).
"""

import argparse
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC

from common import get_embeddings_with_ids, list_generator_dirs


def collect_generator_feature_maps(base_dir: str) -> Dict[str, Dict[str, np.ndarray]]:
    data: Dict[str, Dict[str, np.ndarray]] = {}
    for gen_dir in list_generator_dirs(base_dir):
        vectors = get_embeddings_with_ids(str(gen_dir))
        if vectors:
            data[gen_dir.name] = vectors
    return data


def build_samples(
    ve_map: Optional[Dict[str, Dict[str, np.ndarray]]],
    me_map: Optional[Dict[str, Dict[str, np.ndarray]]],
    modality: str,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    """Return aligned (x_ve, x_me, y) arrays for the chosen modality."""
    ve_list: List[np.ndarray] = []
    me_list: List[np.ndarray] = []
    y_list: List[str] = []

    if modality == "ve":
        for gen, id_map in sorted(ve_map.items()):
            for _, vec in sorted(id_map.items()):
                ve_list.append(vec)
                y_list.append(gen)
        x_ve = np.stack(ve_list, axis=0) if ve_list else np.empty((0, 0), dtype=np.float64)
        return x_ve, None, np.array(y_list, dtype=object)

    if modality == "me":
        for gen, id_map in sorted(me_map.items()):
            for _, vec in sorted(id_map.items()):
                me_list.append(vec)
                y_list.append(gen)
        x_me = np.stack(me_list, axis=0) if me_list else np.empty((0, 0), dtype=np.float64)
        return None, x_me, np.array(y_list, dtype=object)

    common_gens = sorted(set(ve_map.keys()) & set(me_map.keys()))
    for gen in common_gens:
        common_ids = sorted(set(ve_map[gen].keys()) & set(me_map[gen].keys()))
        for sample_id in common_ids:
            ve_list.append(ve_map[gen][sample_id])
            me_list.append(me_map[gen][sample_id])
            y_list.append(gen)

    if not y_list:
        empty = np.empty((0, 0), dtype=np.float64)
        return empty, empty, np.array([], dtype=object)

    return np.stack(ve_list, axis=0), np.stack(me_list, axis=0), np.array(y_list, dtype=object)


def _normalize_branch(x_train: np.ndarray, x_test: np.ndarray, norm: str) -> Tuple[np.ndarray, np.ndarray]:
    if norm == "standard":
        scaler = StandardScaler()
        return scaler.fit_transform(x_train), scaler.transform(x_test)
    if norm == "l2":
        normalizer = Normalizer(norm="l2")
        return normalizer.fit_transform(x_train), normalizer.transform(x_test)
    raise ValueError(f"Unsupported norm={norm!r}")


def prepare_features(
    ve_tr: Optional[np.ndarray],
    me_tr: Optional[np.ndarray],
    ve_te: Optional[np.ndarray],
    me_te: Optional[np.ndarray],
    modality: str,
    norm: str,
) -> Tuple[np.ndarray, np.ndarray]:
    parts_tr, parts_te = [], []
    if modality in ("ve", "ve+me"):
        tr_n, te_n = _normalize_branch(ve_tr, ve_te, norm)
        parts_tr.append(tr_n)
        parts_te.append(te_n)
    if modality in ("me", "ve+me"):
        tr_n, te_n = _normalize_branch(me_tr, me_te, norm)
        parts_tr.append(tr_n)
        parts_te.append(te_n)
    return np.concatenate(parts_tr, axis=1), np.concatenate(parts_te, axis=1)


def evaluate_classifier(
    clf_name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    class_names: Sequence[str],
    *,
    svm_c: float = 1.0,
    knn_k: int = 5,
    random_state: int = 42,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    if clf_name == "linear_svm":
        clf = LinearSVC(C=svm_c, max_iter=2000, random_state=random_state)
    elif clf_name == "knn":
        clf = KNeighborsClassifier(n_neighbors=min(knn_k, len(x_train)))
    else:
        raise ValueError(f"Unsupported classifier={clf_name!r}")

    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)

    summary = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
    }
    per_class = []
    for cls in class_names:
        mask = y_test == cls
        per_class.append(
            {
                "classifier": clf_name,
                "generator": cls,
                "num_test_samples": int(mask.sum()),
                "accuracy": float((y_pred[mask] == y_test[mask]).mean()) if np.any(mask) else np.nan,
            }
        )
    return summary, per_class


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate VFSD source generator attribution (Table 3)")
    # Option A: single directory per modality -> stratified train/test split
    parser.add_argument("--ve-dir", type=str, default=None, help="Single VE dir with <class>/*.pth subdirs (auto split)")
    parser.add_argument("--me-dir", type=str, default=None, help="Single ME dir with <class>/*.pth subdirs (auto split)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test fraction for auto split (default: 0.2)")

    # Option B: explicit train/test directories
    parser.add_argument("--ve-train-dir", type=str, default=None)
    parser.add_argument("--ve-test-dir", type=str, default=None)
    parser.add_argument("--me-train-dir", type=str, default=None)
    parser.add_argument("--me-test-dir", type=str, default=None)

    parser.add_argument("--modality", choices=["ve", "me", "ve+me"], default="ve+me")
    parser.add_argument("--classifier", choices=["linear_svm", "knn", "both"], default="both")
    parser.add_argument("--norm", choices=["standard", "l2"], default="standard")
    parser.add_argument("--svm-c", type=float, default=1.0)
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--output-csv", type=str, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    needs_ve = args.modality in ("ve", "ve+me")
    needs_me = args.modality in ("me", "ve+me")

    use_auto_split = bool(args.ve_dir or args.me_dir)
    if use_auto_split:
        ve_all = collect_generator_feature_maps(args.ve_dir) if needs_ve else None
        me_all = collect_generator_feature_maps(args.me_dir) if needs_me else None
        if (needs_ve and not ve_all) or (needs_me and not me_all):
            raise ValueError("Missing descriptor subdirectories for requested modality")

        ve_x, me_x, y_all = build_samples(ve_all, me_all, args.modality)
        if len(y_all) == 0:
            raise ValueError("No aligned attribution samples found")
        indices = np.arange(len(y_all))
        tr_idx, te_idx = train_test_split(
            indices, test_size=args.test_size, random_state=args.seed, stratify=y_all
        )
        ve_tr = ve_x[tr_idx] if ve_x is not None else None
        ve_te = ve_x[te_idx] if ve_x is not None else None
        me_tr = me_x[tr_idx] if me_x is not None else None
        me_te = me_x[te_idx] if me_x is not None else None
        y_train, y_test = y_all[tr_idx], y_all[te_idx]
    else:
        ve_tr_map = collect_generator_feature_maps(args.ve_train_dir) if needs_ve else None
        ve_te_map = collect_generator_feature_maps(args.ve_test_dir) if needs_ve else None
        me_tr_map = collect_generator_feature_maps(args.me_train_dir) if needs_me else None
        me_te_map = collect_generator_feature_maps(args.me_test_dir) if needs_me else None
        ve_tr, me_tr, y_train = build_samples(ve_tr_map, me_tr_map, args.modality)
        ve_te, me_te, y_test = build_samples(ve_te_map, me_te_map, args.modality)

        common_classes = sorted(set(y_train.tolist()) & set(y_test.tolist()))
        common_set = set(common_classes)
        tr_mask = np.array([y in common_set for y in y_train])
        te_mask = np.array([y in common_set for y in y_test])
        ve_tr = ve_tr[tr_mask] if ve_tr is not None else None
        ve_te = ve_te[te_mask] if ve_te is not None else None
        me_tr = me_tr[tr_mask] if me_tr is not None else None
        me_te = me_te[te_mask] if me_te is not None else None
        y_train, y_test = y_train[tr_mask], y_test[te_mask]

    class_names = sorted(set(y_train.tolist()) & set(y_test.tolist()))
    if len(class_names) < 2:
        raise ValueError("Need at least 2 common source classes across train and test splits")

    x_train, x_test = prepare_features(ve_tr, me_tr, ve_te, me_te, args.modality, args.norm)

    classifiers = ["linear_svm", "knn"] if args.classifier == "both" else [args.classifier]
    results_summary = {}
    all_rows: List[Dict[str, object]] = []

    for clf_name in classifiers:
        clf_summary, per_class_rows = evaluate_classifier(
            clf_name,
            x_train,
            y_train,
            x_test,
            y_test,
            class_names,
            svm_c=args.svm_c,
            knn_k=args.knn_k,
            random_state=args.seed,
        )
        results_summary[clf_name] = clf_summary
        all_rows.append(
            {
                "classifier": clf_name,
                "generator": "all_sources",
                "num_test_samples": int(len(y_test)),
                **clf_summary,
            }
        )
        all_rows.extend(per_class_rows)
        print(
            f"[{clf_name}] acc={clf_summary['accuracy']:.4f}, "
            f"bal_acc={clf_summary['balanced_accuracy']:.4f}, macro_f1={clf_summary['macro_f1']:.4f}"
        )

    payload = {
        "modality": args.modality,
        "norm": args.norm,
        "num_train_samples": int(len(y_train)),
        "num_test_samples": int(len(y_test)),
        "num_classes": int(len(class_names)),
        "classes": list(class_names),
        "results": results_summary,
    }

    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.output_csv) or ".", exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    pd.DataFrame(all_rows).to_csv(args.output_csv, index=False, float_format="%.6f")
    print(f"Saved {args.output_json} and {args.output_csv}")


if __name__ == "__main__":
    main()
