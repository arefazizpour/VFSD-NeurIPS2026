#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CONFIG_PATH="${1:-${REPO_ROOT}/configs/demo.yaml}"

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "Missing config: ${CONFIG_PATH}" >&2
  exit 1
fi

CONFIG_PATH="$(realpath "${CONFIG_PATH}")"
cd "${REPO_ROOT}"

# Allow caller to specify PYTHON; otherwise prefer local .venv, parent .venv, or python3.
if [[ -n "${PYTHON:-}" ]]; then
  PY_BIN=("${PYTHON}")
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PY_BIN=("${REPO_ROOT}/.venv/bin/python")
elif [[ -x "${REPO_ROOT}/../.venv/bin/python" ]]; then
  PY_BIN=("${REPO_ROOT}/../.venv/bin/python")
else
  PY_BIN=(python3)
fi

eval "$({
  "${PY_BIN[@]}" - <<'PY' "${CONFIG_PATH}"
import shlex
import sys
import yaml

with open(sys.argv[1], "r", encoding="utf-8") as f:
    c = yaml.safe_load(f)

ext = c.get("extract", {})
ev = c.get("eval", {})
run = c.get("run", {})
meta = c["metadata"]
ckpts = c["checkpoints"]

flat = {
    "DEVICE": c.get("device", "auto"),
    "VE_CKPT": ckpts["ve"],
    "ME_CKPT": ckpts["me"],
    "REAL_TRAIN_CSV": meta["real_train_csv"],
    "REAL_TEST_CSV": meta["real_test_csv"],
    "FAKE_CSV": meta["fake_csv"],
    "OUTPUT_ROOT": run.get("output_root", "outputs/run"),
    "PREFIX_VE": run.get("prefix_ve", "ve"),
    "PREFIX_ME": run.get("prefix_me", "me"),
    "NUM_FRAMES": ext.get("num_frames", 7),
    "CLIP_SAMPLING": ext.get("clip_sampling", "first"),
    "CROP_SIZE": ext.get("crop_size", 512) or 0,
    "KERNEL_SIZE": ext.get("kernel_size", 11),
    "TEMPORAL_KERNEL_SIZE": ext.get("temporal_kernel_size", 3),
    "NUM_SCALES": ext.get("num_scales", 1),
    "INIT_LR": ext.get("init_lr", 1e-5),
    "MAX_ITER": ext.get("max_iter", 1),
    "PATIENCE": ext.get("patience", 5),
    "EPS": ext.get("eps", 1e-5),
    "MAX_RESOLUTION": ext.get("max_resolution", 1080) or 0,
    "OOM_RETRIES": ext.get("oom_retries", 2),
    "OOM_RESOLUTION_BACKOFF": ext.get("oom_resolution_backoff", 0.75),
    "DETECTOR_TYPE": ev.get("detector_type", "gmm"),
    "N_COMPONENTS": ev.get("n_components", 10),
    "THRESHOLD_PERCENTILE": ev.get("threshold_percentile", 95.0),
    "OUTPUT_CSV_NAME": ev.get("output_csv", "detection_results.csv"),
}

for k, v in flat.items():
    print(f"{k}={shlex.quote(str(v))}")
PY
})"

mkdir -p "${OUTPUT_ROOT}"
DESC_DIR="${OUTPUT_ROOT}/descriptors"
rm -rf "${DESC_DIR}"
mkdir -p "${DESC_DIR}"

COMMON_ARGS=(
  --num-frames "${NUM_FRAMES}"
  --clip-sampling "${CLIP_SAMPLING}"
  --crop-size "${CROP_SIZE}"
  --kernel-size "${KERNEL_SIZE}"
  --temporal-kernel-size "${TEMPORAL_KERNEL_SIZE}"
  --num-scales "${NUM_SCALES}"
  --init-lr "${INIT_LR}"
  --max-iter "${MAX_ITER}"
  --patience "${PATIENCE}"
  --eps "${EPS}"
  --device "${DEVICE}"
  --max-resolution "${MAX_RESOLUTION}"
  --oom-retries "${OOM_RETRIES}"
  --oom-resolution-backoff "${OOM_RESOLUTION_BACKOFF}"
)

run_extract() {
  local predictor="$1"
  local csv="$2"
  local out_dir="$3"
  local ckpt="$4"
  local prefix="$5"
  local per_gen="${6:-false}"

  local args=(
    "${PY_BIN[@]}" src/extract_descriptors.py
    --metadata-csv "${csv}"
    --output-dir "${out_dir}"
    --predictor "${predictor}"
    --checkpoint "${ckpt}"
    --prefix "${prefix}"
    "${COMMON_ARGS[@]}"
  )
  if [[ "${per_gen}" == "true" ]]; then
    args+=(--per-generator)
  fi
  "${args[@]}"
}

run_extract ve-fsd "${REAL_TRAIN_CSV}" "${DESC_DIR}/ve_real_train" "${VE_CKPT}" "${PREFIX_VE}"
run_extract ve-fsd "${REAL_TEST_CSV}" "${DESC_DIR}/ve_real_test" "${VE_CKPT}" "${PREFIX_VE}"
run_extract ve-fsd "${FAKE_CSV}" "${DESC_DIR}/ve_fake_test" "${VE_CKPT}" "${PREFIX_VE}" true

run_extract me-fsd "${REAL_TRAIN_CSV}" "${DESC_DIR}/me_real_train" "${ME_CKPT}" "${PREFIX_ME}"
run_extract me-fsd "${REAL_TEST_CSV}" "${DESC_DIR}/me_real_test" "${ME_CKPT}" "${PREFIX_ME}"
run_extract me-fsd "${FAKE_CSV}" "${DESC_DIR}/me_fake_test" "${ME_CKPT}" "${PREFIX_ME}" true

DETECTOR_MODEL="${OUTPUT_ROOT}/detector.joblib"
OUTPUT_CSV="${OUTPUT_ROOT}/${OUTPUT_CSV_NAME}"

"${PY_BIN[@]}" src/fit_detector.py \
  --ve-real-train-dir "${DESC_DIR}/ve_real_train" \
  --me-real-train-dir "${DESC_DIR}/me_real_train" \
  --config "${CONFIG_PATH}" \
  --detector-type "${DETECTOR_TYPE}" \
  --n-components "${N_COMPONENTS}" \
  --threshold-percentile "${THRESHOLD_PERCENTILE}" \
  --output-model "${DETECTOR_MODEL}"

"${PY_BIN[@]}" src/score_batch.py \
  --model "${DETECTOR_MODEL}" \
  --ve-real-dir "${DESC_DIR}/ve_real_test" \
  --ve-fake-dir "${DESC_DIR}/ve_fake_test" \
  --me-real-dir "${DESC_DIR}/me_real_test" \
  --me-fake-dir "${DESC_DIR}/me_fake_test" \
  --scores-csv "${OUTPUT_ROOT}/video_scores.csv" \
  --output-csv "${OUTPUT_CSV}"

echo ""
echo "Pipeline complete!"
echo "  Detector model:  ${DETECTOR_MODEL}"
echo "  Per-video CSV:   ${OUTPUT_ROOT}/video_scores.csv"
echo "  Summary CSV:     ${OUTPUT_CSV}"
