# Video Forensic Self-Descriptions (VFSD)

Official PyTorch implementation of the paper:  
**"Video Forensic Self-Descriptions: Leveraging Temporally Distributed Forensic Microstructures for Zero-Shot Detection of AI-Generated Videos"**  
*Accepted as an Oral Presentation at NeurIPS 2026.*

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://arefazizpour.github.io/VFSD-NeurIPS2026/)
[![Conference](https://img.shields.io/badge/NeurIPS-2026%20Oral-red.svg)](https://neurips.cc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Authors:** [Aref Azizpour](https://arefazizpour.github.io/)<sup>1</sup>, Tai D. Nguyen<sup>1</sup>, Matthew C. Stamm<sup>1</sup>  
<sup>1</sup>Department of Electrical and Computer Engineering, Drexel University

---

## 📌 Overview

![VFSD Framework Overview](assets/teaser.jpg)
*Figure 1: Overview of the Video Forensic Self-Description (VFSD) framework.*

AI-generated videos are becoming increasingly realistic, yet most detection methods focus on spatial artifacts within individual frames and require synthetic training data from known generators, causing them to fail on unseen generators. We identify two previously unexplored *temporally distributed forensic microstructures* that reveal whether a video was AI-generated. These traces arise from how a video's visual field and motion evolve over time, capturing subtle deviations that generators introduce when approximating real-world temporal dynamics.

To expose them, we train two simple linear predictors on real videos only, modeling visual evolution (**VE-FSD**) and motion evolution (**ME-FSD**), and analyze their prediction residuals. We then fit 3D spatio-temporal autoregressive models ($11 \times 11 \times 3$ neighborhood, 362-D vector) to these residuals, producing compact descriptors called **Video Forensic Self-Descriptions (VFSD)**. VFSDs of real videos naturally cluster together and separate from AI-generated ones, enabling zero-shot detection without synthetic training data and source attribution across 35 generative models.

---

## 🚀 Getting Started

Everything needed for a **true zero-shot generalization demo** is bundled directly in this repository—no separate checkpoint download is needed:
- `checkpoints/ve_predictor.pt` & `checkpoints/me_predictor.pt` (~14 KB total): trained linear predictors.
- `checkpoints/detector_videoacid_gmm10.joblib` (9.9 MB): real-only 10-component full-covariance GMM fitted on Video-ACID training videos (with a 20% held-out real calibration split for $P_{95}$ thresholding).
- `samples/videos/`: 4 unseen real Video-ACID validation videos (`real_01_gopro.mp4`, `real_02_canon.mov`, `real_03_nikon.mov`, `real_04_nikon.mov`) and 4 unseen AI-generated videos (`fake_sora_01.mp4`, `fake_runway_01.mp4`, `fake_luma_01.mp4`, `fake_cogvideox_01.mp4`)—none of which were seen during predictor training, GMM fitting, or calibration.

Pretrained `torchvision` RAFT weights download automatically on first run.

### 1. Environment Setup

```bash
git clone https://github.com/arefazizpour/VFSD-NeurIPS2026.git
cd VFSD-NeurIPS2026

# With pip (Python >= 3.10, PyTorch >= 2.2)
pip install -r requirements.txt

# Or with uv
uv sync
```

*(Optional: install `decord` on Linux x86_64 for faster video seeking; otherwise `torchvision.io` is used automatically.)*

### 2. Run the End-to-End Zero-Shot Demo

```bash
bash scripts/run_demo.sh
```

This will:
1. Extract 362-D VE-FSD and ME-FSD descriptors from the 8 unseen sample videos.
2. Score them against `checkpoints/detector_videoacid_gmm10.joblib` and write `outputs/demo_run/video_scores.csv` and `outputs/demo_run/detection_results.csv`.
3. Run single-video inference (`src/score_video.py`) on an unseen real video (`real_01_gopro.mp4`) and an unseen Sora video (`fake_sora_01.mp4`).

### 3. Score Any Video Immediately

Test VFSD on your own `.mp4`/`.mov` video using the bundled 10-component GMM:

```bash
python3 src/score_video.py \
  --video path/to/your_video.mp4 \
  --model checkpoints/detector_videoacid_gmm10.joblib \
  --config configs/demo.yaml
```

Outputs include `ve_score`, `me_score` (negative log-likelihoods; higher = more anomalous), `fused_score` (real-only log-calibrated fusion), `sum_ll_score` (Eq. 11 negative log-likelihood sum), the calibrated $P_{95}$ `threshold`, and binary `prediction` (`"real"` / `"fake"`).

### 4. Run Verification Tests

```bash
python3 tests/test_unit.py
python3 tests/test_end_to_end.py
```

---

## 📊 Running on Custom Datasets

> **Dataset Availability:** The full real and synthetic video datasets used in the paper (Moments-in-Time, Video-ACID, GenVideo, and 35 generative models) are not distributed in this repository due to licensing and storage constraints. Only the 8 sample clips in `samples/videos/` are bundled for the quickstart demo. The commands below show how to run the VFSD detection, source attribution, and predictor training pipelines on your own video datasets.

### Metadata CSV Format

Prepare disjoint splits (`real_train.csv`, `real_test.csv`, `fake_test.csv`) with columns:

```csv
video_path,generator,label
/path/to/real_video_001.mp4,real,real
/path/to/sora_video_001.mp4,sora,fake
/path/to/runway_video_001.mp4,runway,fake
```

### Protocol A: Zero-Shot Detection

1. Copy and edit `configs/paper.yaml` with paths to your real training split (recommended: 1,000+ real videos), disjoint real test split, and synthetic test split.
2. Run the full pipeline:

```bash
bash scripts/run_pipeline.sh configs/paper.yaml
```

To run individual stages, switch anomaly detectors (`--detector-type gmm|ocsvm|iforest`), or calibrate the threshold on a separate target-domain real split (`--ve-real-calibration-dir` / `--me-real-calibration-dir`):

```bash
# Fit real-only detector (GMM with M=10, or ocsvm / iforest)
python3 src/fit_detector.py \
  --ve-real-train-dir outputs/paper_eval/descriptors/ve_real_train \
  --me-real-train-dir outputs/paper_eval/descriptors/me_real_train \
  --config configs/paper.yaml \
  --detector-type gmm \
  --n-components 10 \
  --threshold-percentile 95.0 \
  --output-model outputs/paper_eval/detector.joblib

# Score a batch of real + per-generator fake descriptors
python3 src/score_batch.py \
  --model outputs/paper_eval/detector.joblib \
  --ve-real-dir outputs/paper_eval/descriptors/ve_real_test \
  --me-real-dir outputs/paper_eval/descriptors/me_real_test \
  --ve-fake-dir outputs/paper_eval/descriptors/ve_fake_test \
  --me-fake-dir outputs/paper_eval/descriptors/me_fake_test \
  --scores-csv outputs/paper_eval/video_scores.csv \
  --output-csv outputs/paper_eval/detection_results.csv
```

### Protocol B: Source Generator Attribution

Organize extracted descriptors into one subdirectory per source class (e.g., `real/`, `generator_a/`, `generator_b/`, ...), then evaluate **Linear SVM ($C=1.0$)** and **KNN ($K=5$)** with a stratified 80%/20% split:

```bash
python3 src/evaluate_attribution.py \
  --ve-dir outputs/attribution_descriptors/ve \
  --me-dir outputs/attribution_descriptors/me \
  --modality ve+me \
  --classifier both \
  --norm standard \
  --test-size 0.2 \
  --output-json outputs/attribution_summary.json \
  --output-csv outputs/attribution_per_source.csv
```

*(Pre-split train/test directories are also supported via `--ve-train-dir`, `--ve-test-dir`, `--me-train-dir`, `--me-test-dir`; `--norm l2` selects per-branch $\ell_2$-normalization.)*

### Training the Linear Predictors from Scratch

```bash
# Train VE-FSD predictor (RAFT-large, MSE loss)
python3 src/train_predictors.py \
  --predictor ve-fsd \
  --train-csv path/to/real_train.csv \
  --output checkpoints/ve_predictor_retrained.pt

# Train ME-FSD predictor (RAFT-small, L=1, L1 loss)
python3 src/train_predictors.py \
  --predictor me-fsd \
  --train-csv path/to/real_train.csv \
  --output checkpoints/me_predictor_retrained.pt
```

---

## 📝 Implementation Notes

Key details of the released checkpoints and evaluation pipeline:

- **Released predictor checkpoints:** `checkpoints/ve_predictor.pt` and `checkpoints/me_predictor.pt` contain the exact linear convolution weights trained on Moments-in-Time real videos (stripped of frozen `torchvision` RAFT weights and optimizer states, verified bit-for-bit identical to the original checkpoints). Specifically, `ve_predictor.pt` uses `RAFT-large` (MSE loss, $5 \to 3$ channels), and `me_predictor.pt` uses `RAFT-small` with $L = 1$ past flow field (L1 loss, $2 \to 2$ channels), yielding 5 motion residual frames from a $T = 7$ frame clip for $K_O = 3$ 3D AR fitting.
- **Score fusion:** `score_batch.py` reports:
  - `ve_me_auc` — our recommended real-only, single-video log-calibrated fusion $\sum_b \log\sigma((s_b - \mu_b)/\sigma_b)$ (non-saturating in float64 and batch-independent).
  - `ve_me_sum_ll_auc` — direct sum of branch log-likelihoods $\log P(\Phi\mid\text{real}) + \log P(Z\mid\text{real})$ (Paper Eq. 11).
  - `ve_me_legacy_auc` — per-batch min-max multiplicative fusion used in early evaluation scripts (kept for reference comparison only; depends on test-batch composition and is not used for single-video scoring).
- **Clip sampling:** Defaults to `clip_sampling: first` (first $T = 7$ frames, path-invariant, matching Appendix A); pass `--clip-sampling seeded` to sample a deterministic random 7-frame window.

---

## 📖 Citation

If you find this work or codebase useful in your research, please cite:

```bibtex
@inproceedings{
azizpour2026video,
title={Video Forensic Self-Descriptions: Leveraging Temporally Distributed Forensic Microstructures for Zero-Shot Detection of {AI}-Generated Videos},
author={Aref Azizpour and Tai Duc Nguyen and Matthew Stamm},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={https://openreview.net/forum?id=pnZvRHgjWk}
}
```

---

## ✉️ Contact

For questions or issues, please open an issue or contact `aa4639@drexel.edu` ([Website](https://arefazizpour.github.io/)).
