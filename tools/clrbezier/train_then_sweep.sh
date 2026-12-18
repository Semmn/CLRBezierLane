#!/usr/bin/env bash
# Train one config on one GPU, then sweep the confidence threshold on the final checkpoint (one inference pass per
# protocol, IoU cached; tools/clrbezier/sweep_conf_eval.py).
#
#   bash tools/clrbezier/train_then_sweep.sh CONFIG GPU [WORK_DIR]
#
# Sweeps (files in WORK_DIR/sweep/, one report per protocol, best threshold marked):
#   <ckpt>_points_raw.txt       output="points", CurvelanesMetric pred_format="raw"   (BezierFormer's protocol)
#   <ckpt>_points_resample.txt  output="points", pred_format="resample"               (same pass, re-scored)
#   <ckpt>_rows_resample.txt    output="rows",   pred_format="resample"               (our protocol until 2026-12)
# Environment:
#   RANGE="0.05 0.95" STEP=0.05   threshold grid
#   ALL_CKPTS=1                   sweep every kept epoch checkpoint (default: the last one only)
#   ROWS=0                        skip the rows sweep (one inference pass less per checkpoint)
#   SKIP_TRAIN=1                  only sweep (training already finished in WORK_DIR)
set -euo pipefail
CONFIG=${1:?usage: train_then_sweep.sh CONFIG GPU [WORK_DIR]}
GPU=${2:?usage: train_then_sweep.sh CONFIG GPU [WORK_DIR]}
NAME=$(basename "$CONFIG" .py)
WORK=${3:-work_dirs/$NAME}
RANGE=${RANGE:-"0.05 0.95"}
STEP=${STEP:-0.05}
export CUDA_VISIBLE_DEVICES=$GPU
ulimit -n 65536 2>/dev/null || echo "[warn] could not raise the open-file limit (DataLoader may need --workers 0)"
mkdir -p "$WORK/sweep"

if [ "${SKIP_TRAIN:-0}" != "1" ]; then
    echo "[$(date '+%F %T')] training $CONFIG on GPU $GPU -> $WORK"
    python tools/train.py "$CONFIG" --work-dir "$WORK" 2>&1 | tee -a "$WORK/train_console.log"
fi

if [ "${ALL_CKPTS:-0}" = "1" ]; then
    CKPTS=$(ls "$WORK"/epoch_*.pth | sort -V)
elif [ -f "$WORK/last_checkpoint" ]; then
    CKPTS=$(cat "$WORK/last_checkpoint")
else
    CKPTS=$(ls "$WORK"/epoch_*.pth | sort -V | tail -1)
fi
[ -n "$CKPTS" ] || { echo "no checkpoint in $WORK"; exit 1; }

SWEEP="python tools/clrbezier/sweep_conf_eval.py $CONFIG"
for CKPT in $CKPTS; do
    TAG=$(basename "$CKPT" .pth)
    OUT=$WORK/sweep/$TAG
    echo "[$(date '+%F %T')] sweeping $CKPT"
    $SWEEP "$CKPT" --range $RANGE --step $STEP --work-dir "$WORK/sweep" --overwrite \
        --cfg-options model.test_cfg.output=points randomness.deterministic=False \
        --save-dump "${OUT}_points.pkl" --pred-format raw --out "${OUT}_points_raw.txt"
    $SWEEP --load-dump "${OUT}_points.pkl" --range $RANGE --step $STEP --work-dir "$WORK/sweep" --overwrite \
        --pred-format resample --out "${OUT}_points_resample.txt"
    if [ "${ROWS:-1}" = "1" ]; then
        $SWEEP "$CKPT" --range $RANGE --step $STEP --work-dir "$WORK/sweep" --overwrite \
            --cfg-options model.test_cfg.output=rows randomness.deterministic=False \
            --pred-format resample --out "${OUT}_rows_resample.txt"
    fi
done

echo
echo "===== best thresholds ($WORK/sweep) ====="
for f in "$WORK"/sweep/*_raw.txt "$WORK"/sweep/*_resample.txt; do
    [ -f "$f" ] && printf '%-40s %s\n' "$(basename "$f" .txt)" "$(grep 'best in range' "$f" | tail -1)"
done | tee "$WORK/sweep/best.txt"
