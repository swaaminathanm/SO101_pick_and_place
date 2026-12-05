#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$PROJECT_DIR"

CHECKPOINT="checkpoints/act_brick_pos_yaw_xrot/best_policy.pt"
EXP_NAME="act_brick_pos_yaw_xrot_reg"
TRIALS_PER_BIN=3
TRIALS_PER_CELL=3
TRIALS_PER_BIN_CELL=3
TRIALS_PER_XROT_BIN=5
TRIALS_PER_YROT_BIN=5
NUM_YAW_BINS=8
GRID_CELLS_X=3
GRID_CELLS_Y=3
BIN_GRID_CELLS_X=3
BIN_GRID_CELLS_Y=3
BRICK_ROT="none"
TARGET_XROT_BINS="0 1 2 3"
TARGET_YROT_BINS="0 1 2 3"

usage() {
    cat <<EOF
Usage: ./scripts/other/regression.sh [options]

Runs yaw, position, X-rotation, Y-rotation, and bin-position regression evaluations headlessly
(no lighting or color randomization) and streams output to .logs/<timestamp>.log.

Options:
  --checkpoint PATH         Checkpoint path (default: $CHECKPOINT)
  --exp-name NAME           Base experiment name (default: $EXP_NAME)
  --trials-per-bin N        Trials per yaw octant (default: $TRIALS_PER_BIN)
  --trials-per-cell N       Trials per position grid cell (default: $TRIALS_PER_CELL)
  --trials-per-bin-cell N   Trials per bin position grid cell (default: $TRIALS_PER_BIN_CELL)
  --trials-per-xrot-bin N   Trials per X-rotation bin (default: $TRIALS_PER_XROT_BIN)
  --trials-per-yrot-bin N   Trials per Y-rotation bin (default: $TRIALS_PER_YROT_BIN)
  --num-yaw-bins N          Number of yaw bins (default: $NUM_YAW_BINS)
  --grid-cells-x N          Grid cells along X (default: $GRID_CELLS_X)
  --grid-cells-y N          Grid cells along Y (default: $GRID_CELLS_Y)
  --bin-grid-cells-x N      Bin grid cells along X (default: $BIN_GRID_CELLS_X)
  --bin-grid-cells-y N      Bin grid cells along Y (default: $BIN_GRID_CELLS_Y)
  --brick-rot MODE          Brick rotation mode for pos eval (default: $BRICK_ROT)
  --target-xrot-bins BINS   Space-separated X-rot bins (default: "$TARGET_XROT_BINS")
  --target-yrot-bins BINS   Space-separated Y-rot bins (default: "$TARGET_YROT_BINS")
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --checkpoint)
            CHECKPOINT="$2"
            shift 2
            ;;
        --exp-name)
            EXP_NAME="$2"
            shift 2
            ;;
        --trials-per-bin)
            TRIALS_PER_BIN="$2"
            shift 2
            ;;
        --trials-per-cell)
            TRIALS_PER_CELL="$2"
            shift 2
            ;;
        --trials-per-bin-cell)
            TRIALS_PER_BIN_CELL="$2"
            shift 2
            ;;
        --trials-per-xrot-bin)
            TRIALS_PER_XROT_BIN="$2"
            shift 2
            ;;
        --trials-per-yrot-bin)
            TRIALS_PER_YROT_BIN="$2"
            shift 2
            ;;
        --num-yaw-bins)
            NUM_YAW_BINS="$2"
            shift 2
            ;;
        --grid-cells-x)
            GRID_CELLS_X="$2"
            shift 2
            ;;
        --grid-cells-y)
            GRID_CELLS_Y="$2"
            shift 2
            ;;
        --bin-grid-cells-x)
            BIN_GRID_CELLS_X="$2"
            shift 2
            ;;
        --bin-grid-cells-y)
            BIN_GRID_CELLS_Y="$2"
            shift 2
            ;;
        --brick-rot)
            BRICK_ROT="$2"
            shift 2
            ;;
        --target-xrot-bins)
            TARGET_XROT_BINS="$2"
            shift 2
            ;;
        --target-yrot-bins)
            TARGET_YROT_BINS="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[Error] Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
LOG_DIR="${PROJECT_DIR}/.logs"
LOG_FILE="${LOG_DIR}/${TIMESTAMP}.log"
mkdir -p "$LOG_DIR"

export PYTHONUNBUFFERED=1

cleanup() {
    echo ""
    echo "Log file: ${LOG_FILE}"
}
trap cleanup EXIT

{
    echo "========================================================"
    echo "  SO-101 Regression Evaluation (Yaw + Position + X-Rot + Y-Rot + Bin Pos)"
    echo "  Timestamp:   ${TIMESTAMP}"
    echo "  Checkpoint:  ${CHECKPOINT}"
    echo "  Exp Name:    ${EXP_NAME}"
    echo "  Log File:    ${LOG_FILE}"
    echo "========================================================"

    echo ""
    echo "[1/5] Running Yaw Regression Test (${NUM_YAW_BINS} bins, ${TRIALS_PER_BIN} trials/bin)..."
    ./run.sh scripts/training/eval/eval_yaw_bins.py \
        --exp-name "${EXP_NAME}_yaw" \
        --checkpoint "${CHECKPOINT}" \
        --num-yaw-bins "${NUM_YAW_BINS}" \
        --trials-per-bin "${TRIALS_PER_BIN}" \
        --no-randomize-bin \
        --no-randomize-lighting \
        --no-randomize-color \
        --headless

    echo ""
    echo "[2/5] Running Position Regression Test (${GRID_CELLS_X}x${GRID_CELLS_Y} cells, ${TRIALS_PER_CELL} trials/cell)..."
    read -ra BRICK_ROT_ARGS <<< "${BRICK_ROT}"
    ./run.sh scripts/training/eval/eval_pos_bins.py \
        --exp-name "${EXP_NAME}_pos" \
        --checkpoint "${CHECKPOINT}" \
        --grid-cells-x "${GRID_CELLS_X}" \
        --grid-cells-y "${GRID_CELLS_Y}" \
        --trials-per-cell "${TRIALS_PER_CELL}" \
        --brick-rot "${BRICK_ROT_ARGS[@]}" \
        --no-randomize-bin \
        --no-randomize-lighting \
        --no-randomize-color \
        --headless

    echo ""
    echo "[3/5] Running X-Rotation Regression Test (bins: ${TARGET_XROT_BINS}, ${TRIALS_PER_XROT_BIN} trials/bin)..."
    read -ra XROT_BIN_ARGS <<< "${TARGET_XROT_BINS}"
    ./run.sh scripts/training/eval/eval_rot_bins.py \
        --exp-name "${EXP_NAME}_xrot" \
        --checkpoint "${CHECKPOINT}" \
        --target-bins "${XROT_BIN_ARGS[@]}" \
        --trials-per-bin "${TRIALS_PER_XROT_BIN}" \
        --no-randomize-bin \
        --no-randomize-lighting \
        --no-randomize-color \
        --headless

    echo ""
    echo "[4/5] Running Y-Rotation Regression Test (bins: ${TARGET_YROT_BINS}, ${TRIALS_PER_YROT_BIN} trials/bin)..."
    read -ra YROT_BIN_ARGS <<< "${TARGET_YROT_BINS}"
    ./run.sh scripts/training/eval/eval_y_rot_bins.py \
        --exp-name "${EXP_NAME}_yrot" \
        --checkpoint "${CHECKPOINT}" \
        --target-bins "${YROT_BIN_ARGS[@]}" \
        --trials-per-bin "${TRIALS_PER_YROT_BIN}" \
        --no-randomize-bin \
        --no-randomize-lighting \
        --no-randomize-color \
        --headless

    echo ""
    echo "[5/5] Running Bin Position Regression Test (${BIN_GRID_CELLS_X}x${BIN_GRID_CELLS_Y} cells, ${TRIALS_PER_BIN_CELL} trials/cell)..."
    ./run.sh scripts/training/eval/eval_bin_pos.py \
        --exp-name "${EXP_NAME}_bin_pos" \
        --checkpoint "${CHECKPOINT}" \
        --bin-grid-cells-x "${BIN_GRID_CELLS_X}" \
        --bin-grid-cells-y "${BIN_GRID_CELLS_Y}" \
        --trials-per-cell "${TRIALS_PER_BIN_CELL}" \
        --brick-rot "${BRICK_ROT_ARGS[@]}" \
        --no-randomize-bin-yaw \
        --no-randomize-lighting \
        --no-randomize-color \
        --headless

    echo ""
    echo "========================================================"
    echo "  Regression Evaluation Completed Successfully!"
    echo "========================================================"
} 2>&1 | tee -a "${LOG_FILE}"
