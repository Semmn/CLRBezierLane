"""CPU tests of the curve-attention norm switch (dec_cfg.attn_norm) of BezierFormerHead and FlowLaneHead.

    python tests/attn_norm/test_attn_norm.py [TREE]

1. weights: "joint" = the previous code (one softmax per head over reference points x scales x samples), bit for bit;
   "per_scale" sums to 1 over reference points x samples for every query, head and scale; masked reference points
   (FlowLaneHead's near-field drop) get zero weight under both norms
2. heads: the default (no key) = "joint", bit-identical outputs; "per_scale" changes them; same parameters (a
   checkpoint loads into either); every layer carries the norm; a bad value raises
3. configs: the per_scale configs differ from their pairs only in dec_cfg.attn_norm and cfg_name
4. training step with "per_scale": finite losses, every parameter a gradient (both heads)
"""
import copy
import os
import os.path as osp
import sys

HERE = osp.dirname(osp.abspath(__file__))
TREE = sys.argv[1] if len(sys.argv) > 1 else osp.dirname(osp.dirname(HERE))
sys.path.insert(0, osp.join(TREE, "tests", "flow_lane"))
import fnet_common as C  # noqa: E402

C.load(TREE)
import torch  # noqa: E402
import libs.clrbezier.bezierformer as bf  # noqa: E402
import libs.clrbezier.flow_lane as fw  # noqa: E402

torch.set_num_threads(4)
RESULTS = []


def check(name, ok, info=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({info})" if info else ""), flush=True)


def read_cfg(name):
    ns = {}
    exec(open(osp.join(TREE, "configs/clrbezier/curvelanes", name)).read(), ns)
    return {k: v for k, v in ns.items() if not k.startswith("__")}


def diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += diff(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{path}.{k}" if path else k)
        return out
    return [] if a == b else [path]


def old_weights(logit):
    """The code before the switch (BezierCurveAttention.forward / FlowCurveAttention.forward)."""
    batch_size, num_q, num_k, L, H, S = logit.shape
    w = torch.softmax(logit.permute(0, 1, 4, 2, 3, 5).reshape(batch_size, num_q, H, num_k * L * S), dim=-1)
    w_m = w.view(batch_size, num_q, H, num_k, L, S).permute(0, 1, 3, 2, 4, 5)
    return w_m.reshape(batch_size, num_q * num_k, H, L, S)


print("1. weights")
torch.manual_seed(0)
B, N, K, L, H, S = 2, 3, 5, 4, 8, 5
logit = torch.randn(B, N, K, L, H, S)
joint = bf.BezierCurveAttention(64, L, H, S)
per = bf.BezierCurveAttention(64, L, H, S, attn_norm="per_scale")
wj, wp = joint.weights(logit), per.weights(logit)
check("joint = the previous code, bit for bit", torch.equal(wj, old_weights(logit)))
sj = wj.view(B, N, K, H, L, S).sum(dim=(2, 4, 5))                       # over k, l, s -> [B, N, H]
sp = wp.view(B, N, K, H, L, S).sum(dim=(2, 5))                          # over k, s -> [B, N, H, L]
check("joint sums to 1 over k x l x s per query and head", torch.allclose(sj, torch.ones_like(sj), atol=1e-6))
check("per_scale sums to 1 over k x s per query, head and scale", torch.allclose(sp, torch.ones_like(sp), atol=1e-6),
      f"max |sum - 1| {float((sp - 1).abs().max()):.1e}")
same = torch.softmax(logit[0, 0, :, 2, 3, :].reshape(-1), dim=0).view(K, S)
check("per_scale = a softmax over k x s of that head and scale", torch.allclose(wp.view(B, N, K, H, L, S)[0, 0, :, 3, 2, :], same))
mask = torch.zeros(B, N, K, dtype=torch.bool)
mask[:, :, :2] = True
lm = logit.masked_fill(mask[:, :, :, None, None, None], float("-inf"))
for name, mod in (("joint", joint), ("per_scale", per)):
    w = mod.weights(lm).view(B, N, K, H, L, S)
    ok = float(w[:, :, :2].abs().max()) == 0.0 and torch.isfinite(w).all()
    check(f"{name}: masked reference points get zero weight, no NaN", bool(ok))

print("2. heads")
FLOW = read_cfg("flow_lane_curvelanes_r18.py")
FLOW_PS = read_cfg("flow_lane_perscale_curvelanes_r18.py")
REP = read_cfg("bezierformer_replica_simota_focalcost_curvelanes_r18.py")
REP_PS = read_cfg("bezierformer_replica_simota_focalcost_perscale_curvelanes_r18.py")


def build(cfg, seed=0, drop_key=False, **dec):
    kw = copy.deepcopy(cfg["model"]["bbox_head"])
    typ = kw.pop("type")
    kw.update(dim=64, in_channels=[32, 64, 128])
    if typ == "FlowLaneHead":
        kw["flow_cfg"] = dict(kw["flow_cfg"], prior_file=None)
    kw["enc_cfg"] = dict(kw["enc_cfg"], num_layers=1, num_heads=4, ffn_dim=256, dropout=0.0)
    kw["dec_cfg"] = dict(kw["dec_cfg"], num_layers=2, sa_heads=4, attn_heads=4, ffn_dim=256, dropout=0.0, **dec)
    if drop_key:
        kw["dec_cfg"].pop("attn_norm", None)
    torch.manual_seed(seed)
    net = bf.BezierFormerNet(backbone=dict(type="mmdet.ResNet", depth=18, out_indices=(1, 2, 3), width=0.25),
                             bbox_head=dict(type=typ, **kw), test_cfg=C.Cfg(cfg["model"]["test_cfg"]))
    with torch.no_grad():                       # zero-initialized output layers: give them weights
        for mlp in net.bbox_head.reg_heads:
            mlp[-1].weight.normal_(0, 0.02)
        for layer in net.bbox_head.layers:
            layer.curve.w_mlp[2].weight.normal_(0, 0.05)
    return net.eval()


torch.manual_seed(1)
x = torch.rand(1, 3, 320, 800)
for label, base, ps in (("replica", REP, REP_PS), ("flow", FLOW, FLOW_PS)):
    n_def, n_joint, n_ps = build(base, drop_key=True), build(base), build(ps)
    with torch.no_grad():
        feats = n_def.extract_feat(x)
        o_def = n_def.bbox_head._forward(feats)
        o_joint = n_joint.bbox_head._forward(n_joint.extract_feat(x))
        n_ps.load_state_dict(n_joint.state_dict())                       # same weights, other norm
        o_ps = n_ps.bbox_head._forward(n_ps.extract_feat(x))
    check(f"{label}: default (no key) = joint, bit-identical",
          all(torch.equal(a, b) for a, b in zip(o_def["cps"] + o_def["logits"], o_joint["cps"] + o_joint["logits"])))
    check(f"{label}: per_scale changes the output (same weights)",
          float((o_ps["cps"][-1] - o_joint["cps"][-1]).abs().max()) > 1e-6)
    check(f"{label}: same parameter names and shapes (checkpoints load either way)",
          {k: v.shape for k, v in n_joint.state_dict().items()} == {k: v.shape for k, v in n_ps.state_dict().items()})
    check(f"{label}: every layer carries the norm",
          all(layer.curve.attn_norm == "per_scale" for layer in n_ps.bbox_head.layers)
          and all(layer.curve.attn_norm == "joint" for layer in n_def.bbox_head.layers))
try:
    build(REP, attn_norm="per_head")
    raised = False
except ValueError:
    raised = True
check("a bad attn_norm raises ValueError", raised)

print("3. configs")
for a, b, name in ((REP_PS, REP, "replica"), (FLOW_PS, FLOW, "flow")):
    d = sorted(diff(a, b))
    check(f"{name} per_scale config differs from its pair only in attn_norm and cfg_name",
          d == ["cfg_name", "model.bbox_head.dec_cfg.attn_norm"], str(d))
check("pairs state the default explicitly",
      REP["model"]["bbox_head"]["dec_cfg"]["attn_norm"] == "joint"
      and FLOW["model"]["bbox_head"]["dec_cfg"]["attn_norm"] == "joint")

print("4. training step with per_scale")
samples = [C.Sample(ln) for ln in C.synth_lanes(0, 2)]
for label, cfg in (("replica", REP_PS), ("flow", FLOW_PS)):
    net = build(cfg).train()
    torch.manual_seed(3)
    L = net.loss(torch.rand(2, 3, 320, 800), samples)
    total = sum(v for k, v in L.items() if "loss" in k)
    total.backward()
    nograd = [n for n, q in net.named_parameters() if q.requires_grad and q.grad is None]
    fin = all(bool(torch.isfinite(v).all()) for v in L.values())
    check(f"{label}: finite losses, every parameter a gradient", fin and not nograd,
          f"loss {float(total.detach()):.3f}" + (f"; no grad: {nograd[:4]}" if nograd else ""))

print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
sys.exit(0 if all(RESULTS) else 1)
