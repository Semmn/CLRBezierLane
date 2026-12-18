# Lateral deviation along the GT lanes

`tools/clrbezier/lane_deviation.py` asks where along a lane, by how much and in which situations the predictions leave
the GT lane. It reads the dump of `curvelanes_error_breakdown.py` (no new inference) and rebuilds that tool's
evaluation exactly, so every GT lane keeps its miss reason (hit / low_score / mislocalized / absent / taken).

Why (YSY, 2026-12-11): the FlowLaneHead breakdown (85.78) put most of the lost recall on lateral position
(mislocalized 6.0 points, 76% fixed by the GT lateral position alone). Before designing a local correction stage
(global flow -> local flow with guidance), we need to know whether the lateral errors sit near or far along the lane,
whether they are systematic (a rotation about the far end, an inward bias) and whether they are multimodal (a
generative local stage only beats a regression refiner if they are).

## Run

```bash
python tools/clrbezier/lane_deviation.py configs/clrbezier/curvelanes/flow_lane_curvelanes_r18.py \
    --load-dump work_dirs/err/flow_lane.pkl --out-dir work_dirs/lane_deviation/flow_lane
```

CPU only. `--thr` defaults to the best F1@50 of the sweep and `--mode` to the config's `use_nms`, as the error
breakdown. The header's P / R / F1 must equal the error breakdown's at the same threshold.

## What it measures

For each GT lane with a prediction on it: the prediction's signed normal offset from the GT lane at 21 positions
u = 0 (near, bottom end) .. 1 (far end), in the metric's space (224 x 224, lanes 5 px wide; 2.5 px = half a lane width),
only where the prediction covers the GT arc. "Outward" = away from the ego vehicle.

| Section | Question |
| --- | --- |
| A | median and 90th percentile of the offset along the lane, per group (tight / loose / low_score / mislocalized) |
| B | where the largest offset is (near / mid / far / even); fit a + b (1 - u): shift vs rotation about the far end |
| C | signed outward bias per third (inside vs outside the lane) |
| D | multimodality: bimodality coefficient and the best 1-D Gaussian mixture (K <= 3) per group and third |
| E | the near-third offset as a share of the gap to the neighbouring GT lane |
| F | recall, miss reasons and offsets by side, ego rank, near-end entry (bottom / side / inside), far-end height, slant, extent, image size, lanes per image |

Outputs: `summary.txt`, `summary.json`, `lanes.csv` (one row per GT lane, offsets `d00..d20`), `profiles.npz` (arrays
for paper figures), `plots/` (profile, signed_hist, neighbour_ratio, profile_by_slant, shape, situations).

## How to read it for the design

- Offsets concentrated near u = 0 with |b| > |a|: the near field is extrapolated from the far part (rotation about the
  far end), so the local stage should read near-field evidence.
- A consistent outward or inward sign: a systematic bias (for example toward the high-contrast edge), which guidance
  conditioned on the global structure could correct.
- D showing two or more modes (BC > 0.555, K >= 2 with separated means): alternative edges, where a generative local
  stage can choose a mode and a regression refiner averages them. One mode: generative and regression behave alike.
- E ratios near 0.5 or higher: the prediction is pulled toward the neighbouring lane (a set-level problem for the
  global stage).

## Tests

`python tests/lane_deviation/test_lane_deviation.py` (CPU): geometry and statistics units, and an end-to-end run on a
synthetic dump with known offsets (tight copy, rotation, constant offset, low-scored copy, absent lane) checked against
`curvelanes_error_breakdown.py`. Output: `tests/lane_deviation/test_lane_deviation_output.txt`.
