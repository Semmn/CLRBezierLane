# Curve-attention weight normalization (`dec_cfg.attn_norm`)

BezierFormer (arXiv 2404.16304) Eq. 5 normalizes the curve-attention weights per head **and per feature scale**:
for each query, head h and scale l, the weights over the reference points k and the samples s sum to 1. The scales
are then added up. Our replica (and FlowLaneHead, which shares the attention) used one Deformable-DETR softmax per
head over all K x L x S points, so the scales competed with each other.

| `attn_norm` | softmax over | sums to 1 per |
| --- | --- | --- |
| `"joint"` (default, old behaviour) | K x L x S | (query, head) |
| `"per_scale"` (paper Eq. 5) | K x S | (query, head, scale) |

* The default is `"joint"`, bit-identical to the code before the switch. Old checkpoints load into either mode
  (no parameter changes), but a model trained with one mode should be evaluated with the same mode.
* Masked reference points (FlowLaneHead `near_drop`) get zero weight in both modes. If every point of a scale is
  masked, that scale gets no weight in `"per_scale"`.
* Every BezierFormer-family config now sets `attn_norm` explicitly.

## Clean pairs (one change each)

| baseline | per-scale run |
| --- | --- |
| `bezierformer_replica_simota_focalcost_curvelanes_r18.py` | `bezierformer_replica_simota_focalcost_perscale_curvelanes_r18.py` |
| `flow_lane_curvelanes_r18.py` | `flow_lane_perscale_curvelanes_r18.py` |

Each per-scale config differs from its pair only in `attn_norm` and `cfg_name`.

```
CUDA_VISIBLE_DEVICES=3 python tools/train.py configs/clrbezier/curvelanes/bezierformer_replica_simota_focalcost_perscale_curvelanes_r18.py
CUDA_VISIBLE_DEVICES=3 python tools/train.py configs/clrbezier/curvelanes/flow_lane_perscale_curvelanes_r18.py
```

## Tests (CPU)

`python tests/attn_norm/test_attn_norm.py .` (20 checks, output in `tests/attn_norm/test_attn_norm_output.txt`):
joint equals the old code bit for bit; per_scale sums to 1 per scale; masked points get zero weight; both heads
default to joint bit for bit and per_scale changes the output; state dicts are identical; a bad value raises; the
config pairs differ only in `attn_norm` and `cfg_name`; a training step gives finite losses and gradients for every
parameter.
