"""Reusable real-only VFSD anomaly detector with held-out calibration and P95 thresholding.

Supports:
- GMM (default, M=10 full covariance, stored compactly via exact weights/means/precisions_cholesky)
- One-Class SVM (Table 5 ablation)
- Isolation Forest (Table 5 ablation)

Fusion scores (higher = more anomalous / more likely AI-generated):
- `fused_score`: sum_b log_sigmoid((s_b - loc_b) / scale_b), calibrated purely on held-out
  real descriptors using robust median / IQR scaling. Monotonically equivalent to the
  product of calibrated sigmoids without float64 saturation.
- `sum_ll_score`: sum_b s_b (for GMMs, equals -(log P(Phi|real) + log P(Z|real)),
  matching Paper Eq. 11).
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
from scipy.special import log_expit, logsumexp
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from common import get_embeddings_from_dir


def _pack_gmm(gmm: GaussianMixture) -> dict:
    """Extract minimal exact float64 parameters (~5x smaller than pickling full sklearn GMM)."""
    return {
        "weights": np.asarray(gmm.weights_, dtype=np.float64),
        "means": np.asarray(gmm.means_, dtype=np.float64),
        "precisions_cholesky": np.asarray(gmm.precisions_cholesky_, dtype=np.float64),
    }


def _score_packed_gmm(packed: dict, x: np.ndarray) -> np.ndarray:
    """Exact log-likelihood log P(x) matching sklearn.mixture.GaussianMixture.score_samples."""
    weights = packed["weights"]
    means = packed["means"]
    precisions_chol = packed["precisions_cholesky"]

    n_samples, n_features = x.shape
    n_components = means.shape[0]
    log_prob = np.empty((n_samples, n_components), dtype=np.float64)

    for k in range(n_components):
        prec_chol = precisions_chol[k]  # [D, D]
        log_det = np.sum(np.log(np.diag(prec_chol)))
        y = (x - means[k]) @ prec_chol
        mahal = np.sum(y * y, axis=1)
        log_prob[:, k] = -0.5 * (n_features * np.log(2.0 * np.pi) + mahal) + log_det

    weighted_log_prob = log_prob + np.log(np.clip(weights, 1e-300, None))
    return logsumexp(weighted_log_prob, axis=1)


def _fit_branch_model(
    x_train: np.ndarray,
    detector_type: str,
    n_components: int,
    random_state: int,
):
    if detector_type == "gmm":
        if len(x_train) < n_components:
            raise ValueError(f"Need at least {n_components} real descriptors to fit GMM (got {len(x_train)})")
        gmm = GaussianMixture(
            n_components=n_components,
            covariance_type="full",
            random_state=random_state,
            tol=1e-4,
        ).fit(x_train)
        return _pack_gmm(gmm), None

    if detector_type == "ocsvm":
        scaler = StandardScaler().fit(x_train)
        model = OneClassSVM(kernel="rbf", nu=0.1, gamma="scale").fit(scaler.transform(x_train))
        return model, scaler

    if detector_type == "iforest":
        model = IsolationForest(
            n_estimators=100,
            contamination=0.1,
            random_state=random_state,
        ).fit(x_train)
        return model, None

    raise ValueError(f"Unsupported detector_type={detector_type!r}; choose 'gmm', 'ocsvm', or 'iforest'")


def _raw_branch_anomaly_scores(branch: dict, x: np.ndarray) -> np.ndarray:
    """Return raw anomaly scores (higher = more anomalous)."""
    detector_type = branch["detector_type"]
    model = branch["model"]
    if detector_type == "gmm":
        if isinstance(model, dict):
            return -_score_packed_gmm(model, x)
        return -model.score_samples(x)
    if detector_type == "ocsvm":
        return -model.decision_function(branch["scaler"].transform(x))
    if detector_type == "iforest":
        return -model.score_samples(x)
    raise ValueError(f"Unsupported detector_type={detector_type!r}")


def _robust_loc_scale(scores: np.ndarray) -> Tuple[float, float]:
    """Compute robust location (median) and scale (IQR / 1.349, falling back to std)."""
    loc = float(np.median(scores))
    iqr = float(np.percentile(scores, 75) - np.percentile(scores, 25))
    scale = iqr / 1.349 if iqr > 0 else float(np.std(scores))
    return loc, max(scale, 1e-6)


def fit_detector(
    train_dirs: Dict[str, str],
    calibration_dirs: Optional[Dict[str, str]] = None,
    *,
    detector_type: str = "gmm",
    n_components: int = 10,
    threshold_percentile: float = 95.0,
    calibration_holdout_frac: float = 0.2,
    random_state: int = 42,
    extract_config: Optional[dict] = None,
) -> dict:
    """Fit per-branch real-only anomaly models, robust calibration, and P95 thresholds.

    If `calibration_dirs` is not provided and enough training samples are available,
    a disjoint `calibration_holdout_frac` subset is held out automatically so calibration
    reflects out-of-sample real video scores rather than overfit training scores.
    """
    if not train_dirs or set(train_dirs) - {"ve", "me"}:
        raise ValueError("Provide 've' and/or 'me' real training descriptor directories")

    branches = {}
    cal_raw_scores = {}

    for name, directory in train_dirs.items():
        x_all = get_embeddings_from_dir(directory)
        if x_all is None or len(x_all) < 2:
            raise ValueError(f"{name}: need at least 2 real training descriptors in {directory}")
        x_all = x_all.astype(np.float64)

        if calibration_dirs and name in calibration_dirs:
            x_train = x_all
            x_cal = get_embeddings_from_dir(calibration_dirs[name])
            if x_cal is None or len(x_cal) < 2:
                raise ValueError(f"{name}: need at least 2 real calibration descriptors in {calibration_dirs[name]}")
            x_cal = x_cal.astype(np.float64)
        elif calibration_holdout_frac > 0 and len(x_all) >= max(40, 2 * n_components + 20):
            rng = np.random.default_rng(random_state)
            perm = rng.permutation(len(x_all))
            n_cal = max(10, int(round(len(x_all) * calibration_holdout_frac)))
            x_cal = x_all[perm[:n_cal]]
            x_train = x_all[perm[n_cal:]]
        else:
            x_train = x_all
            x_cal = x_all

        if x_train.shape[1] != x_cal.shape[1]:
            raise ValueError(f"{name}: train ({x_train.shape[1]}) and calibration ({x_cal.shape[1]}) dims differ")

        model, scaler = _fit_branch_model(x_train, detector_type, n_components, random_state)
        branch_obj = {
            "detector_type": detector_type,
            "model": model,
            "scaler": scaler,
            "dimension": int(x_train.shape[1]),
        }
        real_scores = _raw_branch_anomaly_scores(branch_obj, x_cal)
        loc, scale = _robust_loc_scale(real_scores)
        branch_obj["mean"] = loc
        branch_obj["scale"] = scale
        branch_obj["threshold"] = float(np.percentile(real_scores, threshold_percentile))

        branches[name] = branch_obj
        cal_raw_scores[name] = real_scores

    min_cal = min(len(v) for v in cal_raw_scores.values())
    cal_fused = np.zeros(min_cal, dtype=np.float64)
    cal_sum_ll = np.zeros(min_cal, dtype=np.float64)
    for name, branch in branches.items():
        scores = cal_raw_scores[name][:min_cal]
        cal_sum_ll += scores
        cal_fused += log_expit((scores - branch["mean"]) / branch["scale"])

    return {
        "format_version": 2,
        "detector_type": detector_type,
        "threshold_percentile": float(threshold_percentile),
        "thresholds": {
            "fused_score": float(np.percentile(cal_fused, threshold_percentile)),
            "sum_ll_score": float(np.percentile(cal_sum_ll, threshold_percentile)),
        },
        "branches": branches,
        "extract_config": extract_config,
    }


def save_detector(detector: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(detector, path, compress=3)


def load_detector(path: str) -> dict:
    detector = joblib.load(path)
    if detector.get("format_version") != 2:
        raise ValueError(f"Unsupported VFSD detector artifact version: {detector.get('format_version')}")
    return detector


def score_descriptors(detector: dict, descriptors: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Score one video's branch descriptors. Higher score = more anomalous (AI-generated)."""
    if set(descriptors) != set(detector["branches"]):
        raise ValueError(
            f"Descriptor branches {sorted(descriptors)} do not match detector branches {sorted(detector['branches'])}"
        )

    result: Dict[str, float] = {}
    log_calibrated_sum = 0.0
    raw_sum = 0.0

    for name, branch in detector["branches"].items():
        vector = np.asarray(descriptors[name], dtype=np.float64).reshape(1, -1)
        if vector.shape[1] != branch["dimension"] or not np.isfinite(vector).all():
            raise ValueError(f"{name}: invalid descriptor dimension or nonfinite values")
        raw_score = float(_raw_branch_anomaly_scores(branch, vector)[0])
        z_score = (raw_score - branch["mean"]) / branch["scale"]
        result[f"{name}_score"] = raw_score
        log_calibrated_sum += float(log_expit(z_score))
        raw_sum += raw_score

    result["fused_score"] = float(log_calibrated_sum)
    result["sum_ll_score"] = float(raw_sum)
    return result
