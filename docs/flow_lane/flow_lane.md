# FlowLaneHead: rectified flow on Bezier control points

Design notes (discussion with YSY, 2026-12-04): https://claude.ai/artifact/MSnHQgAgoL1v1FTE9ciKjs. This run puts
Ideas 1, 2 and 3 into one model (YSY: train them together first, break them down if it works).

Code: `libs/clrbezier/flow_lane.py` (head), `tools/clrbezier/fit_lane_prior.py` (prior),
`configs/clrbezier/curvelanes/flow_lane_curvelanes_r18.py` (config), `tests/flow_lane/` (CPU tests).

## What changes against the replica

The pair is `bezierformer_replica_simota_focalcost_curvelanes_r18.py`. Backbone, encoder, the 6 decoder layers, the
per-layer loss terms and the test output path are the replica's. The differences:

| Part | Replica | FlowLaneHead |
| --- | --- | --- |
| Decoder start C_{-1} | C_0 = MLP(pooled tokens) | x_t, a noisy state between a prior sample and the GT |
| Matching | SimOTA top-1 on each layer's predictions | fixed coupling: Hungarian between prior samples and GT fits, before the network runs |
| Time input | none | per-reference-point noise level tau(s): added to the position encoding and as a per-head bias on that point's curve-attention logits (both zero-initialized) |
| Test | one decoder pass | 3 Euler steps (one decoder pass each), rolling per-control-point schedule |
| Weak branches | none | encoder skip (10% of batches), near-field drop (10% of queries) |

Layer-0 supervision (C_0 and its classifier) is gone: the decoder starts from x_t, which is not a prediction.

## Idea 1: anchor-mixture prior

`fit_lane_prior.py` fits a 16-component full-covariance Gaussian mixture to the Bezier fits of the training lanes (8
numbers per lane, normalized, bottom end first). Query i owns component i: x0_i ~ N(mu_i, Sigma_i). Per image, the
queries are paired with the GT lanes by Hungarian matching on the mean distance of 20 index-paired curve points
(start curve vs GT fit). Paired queries are positives, trained to reach their lane; the others are negatives.

## Idea 2: per-control-point noise levels

x_t^c = (1 - t_c) x0^c + t_c y^c for control points c = 0 (near end) .. 3 (far end). Training patterns: shared t
(40%), independent t_c (30%), near_last (30%: far control points almost clean, the near ones noisier, control point 0
the noisiest). The decoder predicts the endpoint x1 (its last layer's curve), as the replica refines its curve.

Test: rolling schedule `finish_steps=(3, 2, 1, 1)`, so after step 1 the far end is settled, after step 2 control
point 1, after step 3 the near end. Each step: x^c += (t_new - t) / (1 - t) (x1_hat^c - x^c) on the control points
still moving.

## Idea 3: guidance

Both weak branches are trained into the same network, so guidance needs no second model:

- `encoder_skip`: the decoder reads the projected backbone tokens instead of the encoder's (autoguidance-style weak
  model; backbone features located near-only lanes 29% vs 55% with the encoder).
- `near_drop`: the query's curve attention ignores its reference points at s = 0 and 0.25 (the near field), so it
  can only extrapolate from the far part (the near-miss error).

At test, `guide_cfg.scale = w > 0` gives x1 = x1_strong + w (x1_strong - x1_weak) on the moving control points. The
default w = 0 is the plain sampler. Sweep w eval-only on the trained checkpoint (below).

## Running it

```bash
# 1. prior (CPU, minutes; writes flow_cfg.prior_file)
python tools/clrbezier/fit_lane_prior.py configs/clrbezier/curvelanes/flow_lane_curvelanes_r18.py --images 20000
# 2. train on GPU 3
CUDA_VISIBLE_DEVICES=3 python tools/train.py configs/clrbezier/curvelanes/flow_lane_curvelanes_r18.py
# 3. eval-only variants on the checkpoint (each a --cfg-options override)
#    guidance:          model.bbox_head.guide_cfg.scale=0.5 [model.bbox_head.guide_cfg.test_weak=near_drop]
#    steps / schedule:  model.bbox_head.flow_cfg.steps=1 | model.bbox_head.flow_cfg.schedule=shared
#    start at means:    model.bbox_head.flow_cfg.sample_scale=0.0
```

Logs to check early: `match_frac` should be 1.0; `pos_prob` should rise; `t_mean` about 0.5; `enc_skip` about 0.1 on
average; `near_drop` about 0.1.

## Cost

Training: one decoder pass per image, as the replica. Test: one encoder pass plus `steps` decoder passes (3), twice
that with guidance on. GMACs not measured yet.

## Tests (CPU)

- `python tests/flow_lane/test_flow_lane.py TREE`: config pair diff, Bezier fit, coupling, noise patterns, schedule,
  sampler, near-field mask, gradients, prior file, config errors.
- `python tests/flow_lane/test_flow_lane_overfit.py TREE [STEPS [SEED]]`: 2 synthetic images, small head.
