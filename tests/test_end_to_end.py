"""End-to-end generalization test using bundled pretrained 10-component GMM and unseen sample videos."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from ar_descriptor import descriptor_from_video
from common import resolve_device, set_seed
from detector import load_detector, score_descriptors
from predictors import load_predictor
from video_dataset import load_video_clip


def test_end_to_end_generalization() -> None:
    set_seed(42)
    device = resolve_device("auto")

    ve_ckpt = REPO_ROOT / "checkpoints" / "ve_predictor.pt"
    me_ckpt = REPO_ROOT / "checkpoints" / "me_predictor.pt"
    det_ckpt = REPO_ROOT / "checkpoints" / "detector_videoacid_gmm10.joblib"
    assert ve_ckpt.exists() and me_ckpt.exists() and det_ckpt.exists()

    ve_model = load_predictor("ve-fsd", str(ve_ckpt), device, max_raft_size=None)
    me_model = load_predictor("me-fsd", str(me_ckpt), device, max_raft_size=None)
    detector = load_detector(str(det_ckpt))
    tau = detector["thresholds"]["fused_score"]

    # Unseen real Video-ACID validation clip
    real_frames = load_video_clip(str(REPO_ROOT / "samples/videos/real_01_gopro.mp4"), 7, clip_sampling="first").to(device)
    real_desc = {
        "ve": descriptor_from_video("ve-fsd", ve_model, real_frames, max_resolution=None, crop_size=512).numpy(),
        "me": descriptor_from_video("me-fsd", me_model, real_frames, max_resolution=None, crop_size=512).numpy(),
    }
    assert real_desc["ve"].shape == (362,) and real_desc["me"].shape == (362,)
    real_scores = score_descriptors(detector, real_desc)
    assert real_scores["fused_score"] <= tau, f"Expected real clip <= tau ({tau}), got {real_scores}"

    # Unseen AI-generated clip (Sora)
    fake_frames = load_video_clip(str(REPO_ROOT / "samples/videos/fake_sora_01.mp4"), 7, clip_sampling="first").to(device)
    fake_desc = {
        "ve": descriptor_from_video("ve-fsd", ve_model, fake_frames, max_resolution=None, crop_size=512).numpy(),
        "me": descriptor_from_video("me-fsd", me_model, fake_frames, max_resolution=None, crop_size=512).numpy(),
    }
    fake_scores = score_descriptors(detector, fake_desc)
    assert fake_scores["fused_score"] > tau, f"Expected fake clip > tau ({tau}), got {fake_scores}"
    assert fake_scores["fused_score"] > real_scores["fused_score"]


if __name__ == "__main__":
    test_end_to_end_generalization()
    print("End-to-end generalization test passed.")
