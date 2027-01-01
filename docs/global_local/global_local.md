# Global-local flow matching (`GlobalLocalFlowHead`)

Built 2027-01-01 (YSY chose design A + C of the 2026-12-15 discussion). Code: `libs/clrbezier/global_local.py`;
config: `configs/clrbezier/curvelanes/global_local_curvelanes_r18.py`; pair: `flow_lane_curvelanes_r18.py` (85.78).

## Why

The FlowLaneHead error breakdown (85.78) put most of the lost recall on lateral position: mislocalized lanes cost
6.0 recall points, and giving them the GT lateral position alone would recover 76% of that (GT extent alone: 2%).
A plain regression refiner does not fix this (a strip refiner failed before): between two plausible edges a
regressor lands on their mean. So the local stage is itself a flow (it can hold several lateral hypotheses), and it
is conditioned on the global plan, with classifier-free guidance on that condition.

## Two stages

| | global (unchanged FlowLaneHead) | local (new) |
| --- | --- | --- |
| job | where lanes are: coverage, extent, score | where exactly each proposal lies across the lane |
| state | 4 Bezier control points per query | 16 signed normal offsets per proposal (px) |
| source | GMM prior over control points | the proposal (+ N(0, 4 px) in training; exactly the proposal at test) |
| proposals in training | - | the global test sampler run without gradient each batch (what the test gives it) |
| features | curve attention on 4 encoded scales | an 11-sample strip (+-32 px) across the lane at each arc point, stride-8 encoded map (read without gradient), centred on the current estimate |
| steps at test | 3 (rolling) | 2 |
| condition | image | image strip + plan c_k = (global embedding, score); null 10% in training |
| loss | the replica's (focal + CIoU + length + endpoint, SimOTA) | 1 - Chamfer IoU of the refitted Bezier vs the GT segment, on the covered range only |
| matching | SimOTA on predictions | geometric: the GT lane on the proposal's normals (no score) |

The local stage never scores, and its loss reaches no global parameter (proposals, condition and strip tokens are
detached; `detach_tokens=False` lets it train the backbone and encoder too), so the global stage trains exactly as
FlowLaneHead in the pair, and one checkpoint gives both numbers. Offsets are clamped to +-32 px (= the targets'
range = the strip's half width). Training cost: one extra no-gradient pass of the global sampler per batch (3
decoder passes, no encoder).

## Run

Same prior file as the pair (`work_dirs/clrbezier/curvelanes/flow_lane_prior_k16.npz`), then train and sweep:

```
nohup bash tools/clrbezier/train_then_sweep.sh configs/clrbezier/curvelanes/global_local_curvelanes_r18.py 6 > gl_run.log 2>&1 &
```

Eval-only, on the trained checkpoint (each a `--cfg-options` override of `sweep_conf_eval.py`):

- global stage alone: `model.bbox_head.local_cfg.test_local=False`
- CFG on the plan: `model.bbox_head.local_cfg.scale=0.5` (try 0.25 / 0.5 / 1.0)
- local steps: `model.bbox_head.local_cfg.steps=1` / `3`
- start away from the proposal: `model.bbox_head.local_cfg.sample_scale=1.0`

## What to read in the log

- `loc_frac`: share of proposals with a local target; `loc_cover`: share of GT lanes with at least one.
- `loc_ciou_in` vs `loc_ciou_out`: CIoU of the proposal and of the refined lane against the GT segment, in the
  training states (these include the interpolation toward the GT, so the gap is larger than at test).
- `loc_d_abs`: mean |lateral offset| (px) the local stage has to fix.
- The global keys (`loss_loc`, `ciou`, `match_frac`, ...) should track the pair run.

## Tests (CPU)

- `python tests/global_local/test_global_local.py .`: unit checks (frame, targets, identity at init, global stage
  bit-identical to FlowLaneHead, gradients, guidance, config errors).
- `python tests/global_local/test_global_local_overfit.py . 600`: the 2-image toy; the local stage alone on GT fits
  shifted and tilted sideways, then end to end.
