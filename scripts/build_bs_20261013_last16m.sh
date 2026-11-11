#!/usr/bin/env bash
set -euo pipefail

# Build a SLAM map from the last 16 minutes of the 2026-10-13 BS M360
# recording. LiDAR measurements supplied for this run are in centimetres;
# build_from_canonical.py expects metres.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RECORDING="${RECORDING:-/home/optimus/ros-projects/ros-data/recordings/real/20261013/141857_dephan_m360_bs}"
RESULT_ROOT="${RESULT_ROOT:-/home/optimus/ros-projects/ros-data/results/real/20261013}"
PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3}"

MINUTES=16
LIDAR_X_M=1.096
LIDAR_Y_M=0.250
LIDAR_Z_M=1.954
WHEELBASE_M=1.41
ENCODER_SPEED_SIGN=1

CANONICAL="${RECORDING}/canonical"
TAG="$(date -u +%Y%m%d_%H%M%S_%N)"
WORK_DIR="${RESULT_ROOT}/_inputs/141857_bs_last16m_${TAG}"
TAIL_RECORDING="${WORK_DIR}/canonical"
RUN_NAME="141857_bs_last16m_lidar1096_250_1954_wb141"

for required in \
  "${CANONICAL}/horizon" \
  "${CANONICAL}/encoder.jsonl" \
  "${CANONICAL}/lidar.config" \
  "${CANONICAL}/liftbot.config"; do
  if [[ ! -e "${required}" ]]; then
    echo "Required input not found: ${required}" >&2
    exit 1
  fi
done

mkdir -p "${WORK_DIR}"

echo "Preparing the last ${MINUTES} minutes of the canonical recording..."
PYTHONNOUSERSITE=1 "${PYTHON_BIN}" \
  "${PROJECT_ROOT}/scripts/slice_canonical_tail.py" \
  --recording "${CANONICAL}" \
  --minutes "${MINUTES}" \
  --output "${TAIL_RECORDING}"

echo "Building SLAM map (markers are not processed)..."
PYTHONNOUSERSITE=1 "${PYTHON_BIN}" \
  "${PROJECT_ROOT}/src/map_build/build_from_canonical.py" \
  --recording "${TAIL_RECORDING}" \
  --output "${RESULT_ROOT}" \
  --name "${RUN_NAME}" \
  --lidar-config "${TAIL_RECORDING}/lidar.config" \
  --robot-config "${TAIL_RECORDING}/liftbot.config" \
  --lidar-x "${LIDAR_X_M}" \
  --lidar-y "${LIDAR_Y_M}" \
  --lidar-z "${LIDAR_Z_M}" \
  --wheelbase "${WHEELBASE_M}" \
  --encoder-speed-sign "${ENCODER_SPEED_SIGN}"

echo "Finished. Map output is under: ${RESULT_ROOT}/<timestamp>_${RUN_NAME}"
echo "Prepared 16-minute input is kept at: ${TAIL_RECORDING}"
