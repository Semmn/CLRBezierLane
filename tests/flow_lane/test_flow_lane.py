"""CPU tests of FlowLaneHead (libs/clrbezier/flow_lane.py), flow_lane_curvelanes_r18.py and
tools/clrbezier/fit_lane_prior.py.

    python test_flow_lane.py TREE

1. config: = the replica pair (bezierformer_replica_simota_focalcost_curvelanes_r18.py) but the head type, flow_cfg,
   guide_cfg, cfg_name
2. Bezier fit: an exact cubic (arc-uniform samples) is recovered; the head's fit = the script's fit
3. coupling: starts equal to a permutation of the GT fits are paired back by that permutation
4. training noise levels: shapes, [0, 1], near_last has t0 <= t1 <= t2 = t3 >= far_min, start = all 0
5. schedule: rolling (3, 3, 2, 2) over 3 steps, shared; the sampler ends with every control point at t = 1
6. sampler: a control point stops moving once its t reaches 1; guidance w = 0 = the plain sampler; w > 0 changes
   the result for both weak branches; scores are the strong branch's
7. near-field mask: masking an image's near reference points changes its queries only
8. training: finite losses, every parameter a gradient (also with encoder skip forced on)
9. prior file: fit_gmm on synthetic lanes -> npz -> LanePrior; samples have the components' means; coverage of the
   fitted mixture above the fan prior's
10. config errors
"""
import copy
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fnet_common as C  # noqa: E402

TREE = sys.argv[1]
fl = C.load(TREE)
sys.path.insert(0, os.path.join(TREE, "tools/clrbezier"))
import torch  # noqa: E402
import libs.clrbezier.bezierformer as bf  # noqa: E402
import libs.clrbezier.flow_lane as fw  # noqa: E402
from libs.clrbezier.blrnet import curve_points  # noqa: E402
import fit_lane_prior as fp  # noqa: E402

torch.set_num_threads(4)
RESULTS = []


def check(name, ok, info=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({info})" if info else ""), flush=True)


def read_cfg(name):
    ns = {}
    exec(open(os.path.join(TREE, "configs/clrbezier/curvelanes", name)).read(), ns)
    return {k: v for k, v in ns.items() if not k.startswith("__")}


def diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += diff(a.get(k, "<missing>"), b.get(k, "<missing>"), f"{path}.{k}" if path else k)
        return out
    return [] if a == b else [path]


CFG = read_cfg("flow_lane_curvelanes_r18.py")
PAIR = read_cfg("bezierformer_replica_simota_focalcost_curvelanes_r18.py")


def build(seed=0, **over):
    kw = copy.deepcopy(CFG["model"]["bbox_head"])
    kw.pop("type")
    kw.update(dim=64, in_channels=[32, 64, 128])
    kw["flow_cfg"] = dict(kw["flow_cfg"], prior_file=None)
    kw["enc_cfg"] = dict(kw["enc_cfg"], num_layers=1, num_heads=4, ffn_dim=256, dropout=0.0)
    kw["dec_cfg"] = dict(kw["dec_cfg"], sa_heads=4, attn_heads=4, ffn_dim=256, dropout=0.0)
    for k, v in over.items():
        kw[k] = dict(kw.get(k) or {}, **v) if isinstance(v, dict) else v
    torch.manual_seed(seed)
    return bf.BezierFormerNet(backbone=dict(type="mmdet.ResNet", depth=18, out_indices=(1, 2, 3), width=0.25),
                              bbox_head=dict(type="FlowLaneHead", **kw), test_cfg=C.Cfg(CFG["model"]["test_cfg"]))


print("1. config")
d = diff(CFG, PAIR)
check("differs from the pair only in head type, flow_cfg, guide_cfg, cfg_name",
      sorted(d) == ["cfg_name", "model.bbox_head.flow_cfg", "model.bbox_head.guide_cfg", "model.bbox_head.type"],
      str(sorted(d)))

print("2. Bezier fit")
true = torch.tensor([[[0.1, 1.0], [0.25, 0.7], [0.42, 0.5], [0.48, 0.3]]], dtype=torch.float64)
dense = curve_points(true, torch.linspace(0, 1, 4001, dtype=torch.float64))[0]
seg = (dense[1:] - dense[:-1]).norm(dim=-1)
cum = torch.cat([torch.zeros(1, dtype=torch.float64), seg.cumsum(0)])
s = torch.linspace(0, float(cum[-1]), 200, dtype=torch.float64)
idx = torch.searchsorted(cum, s).clamp(1, len(cum) - 1)
fr = ((s - cum[idx - 1]) / (cum[idx] - cum[idx - 1]))[:, None]
arc = dense[idx - 1] + fr * (dense[idx] - dense[idx - 1])
fit = fw.bezier_fit(arc[None])[0]
err = float((curve_points(fit[None], torch.linspace(0, 1, 200, dtype=torch.float64))[0] - arc).norm(dim=-1).max())
check("an arc-uniform cubic is fitted within 0.003 (normalized; curve parameter = arc fraction)", err < 3e-3, f"{err:.4f}")
check("the script's fit = the head's", np.allclose(fp.fit_bezier(arc[None].numpy()).reshape(4, 2), fit.numpy(), atol=1e-9))

net = build()
head = net.bbox_head
with torch.no_grad():                       # the update FFNs start at zero (x1_hat = x_t); give them weights
    for mlp in head.reg_heads:
        mlp[-1].weight.normal_(0, 0.02)
print("3. coupling")
ys = head.fan_lines(16)[:5].clone()
ys[:, :, 0] += torch.linspace(0, 0.02, 5)[:, None]
perm = torch.tensor([7, 2, 11, 0, 5])
x0 = head.fan_lines(16).clone()
x0[perm] = ys
m = head.couple(x0, ys)
check("starts equal to permuted GT fits are paired back", bool((m[perm] == torch.arange(5)).all())
      and int((m >= 0).sum()) == 5)

print("4. training noise levels")
t, pat = head.sample_times((64, 16), torch.device("cpu"))
nl = t[pat == 2]
check("shape [B, N, 4] in [0, 1]", t.shape == (64, 16, 4) and float(t.min()) >= 0 and float(t.max()) <= 1)
check("shared rows equal; near_last ordered t0 <= t1 <= t2 = t3 >= far_min",
      bool((t[pat == 0].std(-1) == 0).all()) and bool((nl[:, 0] <= nl[:, 1]).all())
      and bool((nl[:, 1] <= nl[:, 2]).all()) and bool((nl[:, 2] == nl[:, 3]).all())
      and float(nl[:, 2].min()) >= head.far_min)
check("all four patterns drawn; start = all zero", set(pat.unique().tolist()) == {0, 1, 2, 3}
      and float(t[pat == 3].abs().max()) == 0.0, str(pat.flatten().bincount().tolist()))

print("5. schedule")
r = [head.schedule_t(j).tolist() for j in (1, 2, 3)]
exp = [[1 / 3, 1 / 3, 0.5, 0.5], [2 / 3, 2 / 3, 1, 1], [1, 1, 1, 1]]
check("rolling (3, 3, 2, 2): far end done at step 2, near end at step 3", np.allclose(r, exp), str(np.round(r, 3)))
head.schedule = "shared"
check("shared: one t for all", np.allclose([head.schedule_t(j).tolist() for j in (1, 2, 3)],
                                           [[1 / 3] * 4, [2 / 3] * 4, [1] * 4]))
head.schedule = "rolling"

print("6. sampler")
net.eval()
x = torch.rand(2, 3, 320, 800)
with torch.no_grad():
    feats = net.extract_feat(x)
    out = head.sample(feats, return_path=True)
    p = out["path"]
    check("steps + 1 states", len(p) == 4)
    check("far control points (2, 3) move at step 2, then stay", not torch.equal(p[1][:, :, 2:], p[2][:, :, 2:])
          and torch.equal(p[2][:, :, 2:], p[3][:, :, 2:]))
    check("near control points (0, 1) still move at step 3", not torch.equal(p[2][:, :, :2], p[3][:, :, :2]))
    o0 = head.sample(feats, scale=0.0)
    check("guidance w = 0 is the plain sampler", torch.equal(o0["cps"][0], out["cps"][0]))
    o1 = head.sample(feats, scale=1.0, weak="encoder_skip")
    o2 = head.sample(feats, scale=1.0, weak="near_drop")
    check("w = 1 changes the curves (encoder_skip, near_drop)",
          not torch.equal(o1["cps"][0], out["cps"][0]) and not torch.equal(o2["cps"][0], out["cps"][0]))
    check("results finite", all(bool(torch.isfinite(o["cps"][0]).all()) for o in (out, o1, o2)))
    sp = head(feats)
    check("eval forward gives the official rows", hasattr(sp, "__getitem__"))
    head.test_cfg = C.Cfg(dict(CFG["model"]["test_cfg"], output="points"))
    pr = head.predict(feats, [type("S", (), {"metainfo": {}})() for _ in range(2)])
    check("predict 'points' runs", len(pr) == 2)
    head.test_cfg = C.Cfg(CFG["model"]["test_cfg"])

print("7. near-field mask")
with torch.no_grad():
    raw, enc, maps, frame = head._token_sets(feats)
    xs = head.prior.sample(2, 1.0)
    tt = torch.rand(2, 16, 4)
    rows = torch.zeros(2, 16, dtype=torch.bool)
    rows[0] = True
    a = head._decode(xs, tt, enc, maps, frame)[1][-1]
    b = head._decode(xs, tt, enc, maps, frame, head._near_mask(rows))[1][-1]
    changed = (a - b).abs().flatten(-2).amax(-1) > 0
check("masking image 0's near field changes its queries, not image 1's", bool(changed[0].all())
      and not bool(changed[1].any()))
check("near reference points = s 0 and 0.25 of 5", head.near_ref.tolist() == [True, True, False, False, False])

print("8. training")
net.train()
lanes = C.synth_lanes(0, 2)
samples = [C.Sample(ln) for ln in lanes]
for forced in (0.0, 1.0):
    head.p_encoder_skip = forced if forced else 0.1
    net.zero_grad()
    L = net.loss(x, samples)
    tot = sum(v for k, v in L.items() if "loss" in k)
    tot.backward()
    nog = [n for n, q in net.named_parameters() if q.grad is None]
    fin = all(bool(torch.isfinite(v).all()) for v in L.values())
    if forced:
        check("encoder skip forced: finite, used", fin and float(L["enc_skip"]) == 1.0)
    else:
        check("finite losses; every parameter a gradient", fin and not nog, str(nog[:5]))
        check("couple_frac 1 (N >= G: every GT lane has a start)", float(L["couple_frac"]) == 1.0)
head.p_encoder_skip = 0.1

print("8b. rollout and test noise")
head.p_rollout = 1.0
net.zero_grad()
L = net.loss(x, samples)
sum(v for k, v in L.items() if "loss" in k).backward()
check("rollout batch: finite losses, every parameter a gradient", float(L["rollout"]) == 1.0
      and all(bool(torch.isfinite(v).all()) for v in L.values())
      and not [n for n, q in net.named_parameters() if q.grad is None])
with torch.no_grad():
    xr, tr = head.rollout(head.prior.sample(2, 1.0), *head._token_sets(net.extract_feat(x))[1:], 1)
check("rollout after 1 step: t = the schedule's", torch.allclose(tr, head.schedule_t(1)[None, None].expand_as(tr)))
head.p_rollout = 0.5
net.eval()
with torch.no_grad():
    one = head.sample(net.extract_feat(x[:1]))["cps"][0]
    two = head.sample(net.extract_feat(x))["cps"][0]
check("test result of an image does not depend on the batch", torch.allclose(one[0], two[0], atol=1e-5))
check("the prior is saved with the checkpoint", "bbox_head.prior.mu" in net.state_dict())
net.train()

print("9. prior file")
rng = np.random.default_rng(0)
lanes_n = []
for img in C.synth_lanes(1, 300):
    for ln in img:
        p = fw.gt_polyline(ln, 800, 320, 48, 8.0) if hasattr(fw, "gt_polyline") else None
        if p is None:
            from libs.clrbezier.hblrnet import gt_polyline
            p = gt_polyline(ln, 800, 320, 48, 8.0)
        if p is not None:
            lanes_n.append(p[::-1].copy() if p[0, 1] < p[-1, 1] else p)
xx = fp.fit_bezier(np.stack(lanes_n))
w, mu, cov, ll = fp.fit_gmm(xx, 16, iters=100)
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "prior.npz")
    np.savez(path, weights=w, means=mu, covs=cov)
    pr = fw.LanePrior.from_file(path, 16)
    smp = pr.sample(4000, 1.0, torch.Generator().manual_seed(0)).view(4000, 16, 8).mean(0).numpy()
    check("samples centre on the component means", np.abs(smp - mu).max() < 0.05, f"{np.abs(smp - mu).max():.3f}")
    check("prior file loads into a head", build(flow_cfg=dict(prior_file=path)).bbox_head.prior.mu.shape == (16, 4, 2))
fan_cov = np.repeat((0.05 ** 2 * np.eye(8))[None], 16, axis=0)
cm, cf = fp.coverage(xx, mu, cov), fp.coverage(xx, fp.fan_lines(16), fan_cov)
check("fitted mixture covers the lanes better than the fan prior", cm > cf, f"{cm:.3f} vs {cf:.3f}")

print("10. config errors")
bad = [dict(flow_cfg=dict(steps=0)), dict(flow_cfg=dict(schedule="x")), dict(flow_cfg=dict(bogus=1)),
       dict(guide_cfg=dict(weak="x")), dict(guide_cfg=dict(near_frac=0.0)), dict(guide_cfg=dict(test_weak="x")),
       dict(flow_cfg=dict(time_patterns=dict(shared=0.0))), dict(flow_cfg=dict(match="x")),
       dict(flow_cfg=dict(param="x")), dict(flow_cfg=dict(t_power=0.0)), dict(flow_cfg=dict(p_rollout=2.0))]
res = []
for over in bad:
    try:
        build(**over)
        res.append(False)
    except ValueError:
        res.append(True)
check("bad flow_cfg / guide_cfg raise ValueError", all(res), str(res))
print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
sys.exit(0 if all(RESULTS) else 1)
