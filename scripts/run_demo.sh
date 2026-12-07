#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

if [[ -n "${PYTHON:-}" ]]; then
  PY_BIN=("${PYTHON}")
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PY_BIN=("${REPO_ROOT}/.venv/bin/python")
elif [[ -x "${REPO_ROOT}/../.venv/bin/python" ]]; then
  PY_BIN=("${REPO_ROOT}/../.venv/bin/python")
else
  PY_BIN=(python3)
fi

OUTPUT_ROOT="outputs/demo_run"
DESC_DIR="${OUTPUT_ROOT}/descriptors"
DETECTOR_MODEL="checkpoints/detector_videoacid_gmm10.joblib"

rm -rf "${DESC_DIR}"
mkdir -p "${DESC_DIR}"

COMMON_ARGS=(
  --num-frames 7
  --clip-sampling first
  --max-resolution 0
  --crop-size 512
  --kernel-size 11
  --temporal-kernel-size 3
  --num-scales 1
  --init-lr 1e-5
  --max-iter 1
  --patience 5
  --eps 1e-5
  --device auto
)

echo "=== 1. Extracting VE-FSD & ME-FSD descriptors for unseen demo videos ==="
"${PY_BIN[@]}" src/extract_descriptors.py \
  --metadata-csv samples/metadata/demo_real_test.csv \
  --output-dir "${DESC_DIR}/ve_real_test" \
  --predictor ve-fsd --checkpoint checkpoints/ve_predictor.pt --prefix ve "${COMMON_ARGS[@]}"

"${PY_BIN[@]}" src/extract_descriptors.py \
  --metadata-csv samples/metadata/demo_fake_test.csv \
  --output-dir "${DESC_DIR}/ve_fake_test" \
  --predictor ve-fsd --checkpoint checkpoints/ve_predictor.pt --prefix ve --per-generator "${COMMON_ARGS[@]}"

"${PY_BIN[@]}" src/extract_descriptors.py \
  --metadata-csv samples/metadata/demo_real_test.csv \
  --output-dir "${DESC_DIR}/me_real_test" \
  --predictor me-fsd --checkpoint checkpoints/me_predictor.pt --prefix me "${COMMON_ARGS[@]}"

"${PY_BIN[@]}" src/extract_descriptors.py \
  --metadata-csv samples/metadata/demo_fake_test.csv \
  --output-dir "${DESC_DIR}/me_fake_test" \
  --predictor me-fsd --checkpoint checkpoints/me_predictor.pt --prefix me --per-generator "${COMMON_ARGS[@]}"

echo ""
echo "=== 2. Evaluating zero-shot detection with pretrained 10-component Video-ACID GMM ==="
"${PY_BIN[@]}" src/score_batch.py \
  --model "${DETECTOR_MODEL}" \
  --ve-real-dir "${DESC_DIR}/ve_real_test" \
  --me-real-dir "${DESC_DIR}/me_real_test" \
  --ve-fake-dir "${DESC_DIR}/ve_fake_test" \
  --me-fake-dir "${DESC_DIR}/me_fake_test" \
  --scores-csv "${OUTPUT_ROOT}/video_scores.csv" \
  --output-csv "${OUTPUT_ROOT}/detection_results.csv"

echo ""
echo "=== 3. Single-Video Inference Demo (Unseen Real: GoPro) ==="
"${PY_BIN[@]}" src/score_video.py \
  --video samples/videos/real_01_gopro.mp4 \
  --model "${DETECTOR_MODEL}" \
  --config configs/demo.yaml \
  --output-json "${OUTPUT_ROOT}/single_real_score.json"

echo ""
echo "=== 4. Single-Video Inference Demo (Unseen Fake: Sora) ==="
"${PY_BIN[@]}" src/score_video.py \
  --video samples/videos/fake_sora_01.mp4 \
  --model "${DETECTOR_MODEL}" \
  --config configs/demo.yaml \
  --output-json "${OUTPUT_ROOT}/single_fake_score.json"
