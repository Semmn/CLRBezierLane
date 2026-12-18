# Evaluating on sampled Bezier points (`CurvelanesMetric(pred_format=...)`)

BezierFormer outputs dense points sampled on the Bezier curve and scores them with the CurveLanes protocol
(vega LaneMetricCore, 224x224, lane width 5, IoU > 0.5). Our default path converts the curve twice before vega sees it:

| step | `output="rows"` (default) | `output="points"` |
| --- | --- | --- |
| head | curve -> 72 rows (`curve_to_rows`, slope-clamped continuation) -> `predictions_to_lanes` with `extend_bottom` | 100 curve samples inside the image, sorted by y |
| metric (`pred_format="resample"`, default, CLRerNet curvelane branch) | the Lane's x(y) spline sampled every `y_step`=8 original px (`convert_coords_laneatt`), 1% of the height past each end | same |
| vega | chord-length spline through the points, drawn 5 px wide at 224x224 | same |

`pred_format="raw"` skips the metric's x(y) resample: vega gets the head's own points in their order. With
`output="points"` those are the Bezier samples in curve order (`metadata["curve_points"]`, so lanes that turn back
in y stay intact), which is the paper's protocol. With `output="rows"` it is the 72-row points drawn directly.

GT is never resampled (the txt points go straight to vega), so `"resample"` only touches predictions.

## Size of the effect on a perfect prediction

`tests/eval_points/test_eval_points.py` section 5: the same random Bezier lane as GT (dense polyline) and as a
prediction (`output="points"`), 2560x1440 images, vega IoU:

| chord slant dx/dy | IoU resample | IoU raw |
| --- | --- | --- |
| 0 | 0.951 | 0.992 |
| 1 | 0.931 | 0.956 |
| 4 | 0.920 | 0.972 |
| 8 | 0.888 | 0.976 |

So even a perfect lane loses 3 to 9 IoU points to the resample, most on steep slants. For real predictions that
can push borderline ones below IoU 0.5 or 0.75; how much F1 it moves needs a run on the val split.

## Commands (eval-only, existing checkpoints)

One inference pass with `output="points"`, scored both ways from the saved dump:

```
CFG=configs/clrbezier/curvelanes/flow_lane_curvelanes_r18.py
CKPT=work_dirs/flow_lane_curvelanes_r18/epoch_24.pth
python tools/clrbezier/sweep_conf_eval.py $CFG $CKPT --range 0.05 0.95 --step 0.05 \
    --cfg-options model.test_cfg.output=points randomness.deterministic=False --save-dump work_dirs/flow_points.pkl
python tools/clrbezier/sweep_conf_eval.py $CFG --load-dump work_dirs/flow_points.pkl --range 0.05 0.95 --step 0.05 \
    --pred-format raw --out work_dirs/flow_points_raw_sweep.txt
```

`tools/test.py` takes the same switch as `--cfg-options test_evaluator.pred_format=raw` (or `val_evaluator.` for the
val split). Old dumps (before this change) carry no `curve_points`; `raw` then uses the y-sorted points.

Not changed: `curvelanes_error_breakdown.py` and `lane_deviation.py` still score with the resample.

## BezierFormer reproduction run (train, then sweep automatically)

`configs/clrbezier/curvelanes/bezierformer_replica_paper_curvelanes_r18.py` = the per-scale replica plus every
paper-stated item we had left out: per-scale attention softmax (Eq. 5), horizontal flip (Table VI;
`dataset_curvelanes_clrbezier_flip.py`), dense Bezier output (`output="points"`), scored raw (`pred_format="raw"`,
also for the validation every 3 epochs). Not a clean pair of any earlier run.

```
bash tools/clrbezier/train_then_sweep.sh configs/clrbezier/curvelanes/bezierformer_replica_paper_curvelanes_r18.py 7
```

After training it sweeps the last checkpoint three ways (`points` raw = the paper's protocol, `points` resample, and
`rows` resample = our earlier protocol) and writes `WORK_DIR/sweep/best.txt`. `ALL_CKPTS=1` sweeps every kept epoch
checkpoint (epochs 19 to 24), `ROWS=0` skips the rows pass, `SKIP_TRAIN=1` only sweeps.
