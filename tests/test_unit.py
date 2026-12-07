"""Fast CPU unit tests for VFSD components (AR math, detector calibration, attribution, resizing)."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import torch

from ar_descriptor import apply_residual_crop, fit_ar_descriptor
from detector import fit_detector, load_detector, save_detector, score_descriptors
from evaluate_attribution import evaluate_classifier, prepare_features
from predictors import resize_for_raft
from score_batch import align_modalities, score_batch


def _write_desc(directory: Path, filename: str, video_id: str, vector) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"weight": torch.tensor(vector, dtype=torch.float32), "sample_id": video_id},
        directory / filename,
    )


def test_resize_for_raft_portrait_and_landscape() -> None:
    # Portrait under cap should stay unchanged (regression test against width-based cap bug).
    portrait = torch.zeros(1, 3, 960, 540)
    out = resize_for_raft(portrait, max_size=1080)
    assert out.shape == (1, 3, 960, 540)

    # Oversized portrait should scale height to <= 1080 and keep multiples of 8.
    tall = torch.zeros(1, 3, 1920, 1080)
    out_tall = resize_for_raft(tall, max_size=1080)
    assert max(out_tall.shape[-2:]) <= 1080
    assert out_tall.shape[-2] % 8 == 0 and out_tall.shape[-1] % 8 == 0
    assert out_tall.shape[-2] > out_tall.shape[-1]


def test_ar_fit_3d_and_2d_and_crop() -> None:
    torch.manual_seed(0)
    res_5d = torch.randn(1, 3, 5, 40, 50)
    cropped_5d = apply_residual_crop(res_5d, crop_size=32)
    assert cropped_5d.shape == (1, 3, 5, 32, 32)

    w_3d = fit_ar_descriptor(cropped_5d, kernel_size=11, temporal_kernel_size=3, max_iter=1)
    assert w_3d.shape == (362,)
    assert torch.isclose(w_3d.sum(), torch.tensor(1.0), atol=1e-2)

    res_4d = torch.randn(1, 6, 40, 50)
    cropped_4d = apply_residual_crop(res_4d, crop_size=32)
    assert cropped_4d.shape == (1, 6, 32, 32)

    w_2d = fit_ar_descriptor(cropped_4d, kernel_size=11, temporal_kernel_size=1, max_iter=0)
    assert w_2d.shape == (120,)
    assert torch.isclose(w_2d.sum(), torch.tensor(1.0), atol=1e-4)


def test_detector_non_saturation_and_alignment() -> None:
    rng = np.random.default_rng(42)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        real = {name: root / name / "real" for name in ("ve", "me")}
        fake = {name: root / name / "fake" for name in ("ve", "me")}

        for name in real:
            for i in range(20):
                vec = rng.normal(loc=0.0 if name == "ve" else 1.0, scale=0.2, size=8)
                _write_desc(real[name], f"{name}-{i:02d}.pth", f"real-{i:02d}", vec)
            for i in range(5):
                # Extreme out-of-distribution fake vectors to verify no float64 saturation.
                vec = rng.normal(loc=5.0 + i * 2.0, scale=0.1, size=8)
                _write_desc(fake[name] / "gen_a", f"{name}-{i:02d}.pth", f"fake-{i:02d}", vec)

        for det_type in ("gmm", "ocsvm", "iforest"):
            det = fit_detector(
                {k: str(v) for k, v in real.items()},
                detector_type=det_type,
                n_components=2,
                threshold_percentile=95.0,
            )
            model_path = root / f"{det_type}.joblib"
            save_detector(det, str(model_path))
            det_loaded = load_detector(str(model_path))

            scores, summary = score_batch(
                det_loaded,
                {k: str(v) for k, v in real.items()},
                {k: str(v) for k, v in fake.items()},
            )
            assert len(scores) == 25
            assert summary.loc[summary["generator"] == "gen_a", "ve_me_auc"].iloc[0] == 1.0

            if det_type == "gmm":
                # Verify single-video fused_score distinguishes different extreme fakes (no saturation to 0.0).
                s1 = score_descriptors(det_loaded, {"ve": np.full(8, 3.0), "me": np.full(8, 3.0)})["fused_score"]
                s2 = score_descriptors(det_loaded, {"ve": np.full(8, 4.0), "me": np.full(8, 4.0)})["fused_score"]
                assert s2 > s1

        # Verify missing modality ID is rejected.
        _write_desc(fake["me"] / "gen_a", "me-extra.pth", "orphan-id", np.ones(8))
        try:
            align_modalities({k: str(v / "gen_a") for k, v in fake.items()})
        except ValueError as exc:
            assert "Video IDs differ" in str(exc)
        else:
            raise AssertionError("Mismatched modality IDs were not rejected")


def test_attribution_linear_svm_and_knn() -> None:
    rng = np.random.default_rng(7)
    n_per_cls = 30
    classes = ["real", "sora", "runway"]
    ve_list, me_list, y_list = [], [], []
    for idx, cls in enumerate(classes):
        ve_center = np.zeros(12)
        me_center = np.zeros(12)
        ve_center[idx * 4 : (idx + 1) * 4] = 3.0
        me_center[idx * 4 : (idx + 1) * 4] = -3.0
        ve_list.append(rng.normal(loc=ve_center, scale=0.4, size=(n_per_cls, 12)))
        me_list.append(rng.normal(loc=me_center, scale=0.4, size=(n_per_cls, 12)))
        y_list.extend([cls] * n_per_cls)

    ve_all = np.vstack(ve_list)
    me_all = np.vstack(me_list)
    y_all = np.array(y_list, dtype=object)

    for norm in ("standard", "l2"):
        x_tr, x_te = prepare_features(ve_all[::2], me_all[::2], ve_all[1::2], me_all[1::2], "ve+me", norm)
        for clf in ("linear_svm", "knn"):
            summary, _ = evaluate_classifier(clf, x_tr, y_all[::2], x_te, y_all[1::2], classes)
            assert summary["accuracy"] > 0.95


if __name__ == "__main__":
    test_resize_for_raft_portrait_and_landscape()
    test_ar_fit_3d_and_2d_and_crop()
    test_detector_non_saturation_and_alignment()
    test_attribution_linear_svm_and_knn()
    print("All unit tests passed.")
