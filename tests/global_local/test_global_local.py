"""CPU tests of GlobalLocalFlowHead (libs/clrbezier/global_local.py) and global_local_curvelanes_r18.py.

    python tests/global_local/test_global_local.py TREE

1. config: = flow_lane_curvelanes_r18.py but the head type, local_cfg, cfg_name
2. frame: unit tangents and normals, perpendicular; refit of the unshifted arc points = the proposal
3. targets: a GT lane = the proposal shifted along its normals by a known offset -> d* = that offset, all covered;
   beyond max_offset_px -> no target; a GT lane covering only the far 40% -> no target (min_covered 0.5); of two GT
   lanes the nearer is taken; GT segment and covered range
4. untrained local stage = identity (zero-initialized output): refined = proposals; test_local False = proposals;
   the global stage alone = FlowLaneHead's sampler on the same weights
5. global stage unchanged: same seed and weights -> FlowLaneHead's losses bit for bit; a FlowLaneHead state dict
   loads with only local.* missing
6. training: finite losses, every parameter a gradient (also with images without lanes); the local loss alone reaches
   no global parameter (detach_tokens True) and does with detach_tokens False; train_proposals "decoder" runs; the
   training proposals are the test sampler's
7. guidance: w = 0 one pass; w > 0 changes the refined lanes once the network is not identity
8. config errors
"""
import copy
import os
import sys

TREE = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.join(TREE, "tests", "flow_lane"))
import fnet_common as C  # noqa: E402

fl = C.load(TREE)
import torch  # noqa: E402
import libs.clrbezier.bezierformer as bf  # noqa: E402
import libs.clrbezier.flow_lane as fw  # noqa: E402
import libs.clrbezier.global_local as gl  # noqa: E402

torch.set_num_threads(4)
RESULTS = []


def check(name, ok, info=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({info})" if info != "" else ""), flush=True)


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


CFG = read_cfg("global_local_curvelanes_r18.py")
PAIR = read_cfg("flow_lane_curvelanes_r18.py")


def kwargs(cfg, **over):
    kw = copy.deepcopy(cfg["model"]["bbox_head"])
    kw.pop("type")
    kw.update(dim=64, in_channels=[32, 64, 128])
    kw["flow_cfg"] = dict(kw["flow_cfg"], prior_file=None)
    kw["enc_cfg"] = dict(kw["enc_cfg"], num_layers=1, num_heads=4, ffn_dim=256, dropout=0.0)
    kw["dec_cfg"] = dict(kw["dec_cfg"], sa_heads=4, attn_heads=4, ffn_dim=256, dropout=0.0)
    if "local_cfg" in kw:
        kw["local_cfg"] = dict(kw["local_cfg"], num_heads=4, ffn_dim=128, dropout=0.0)
    for k, v in over.items():
        kw[k] = dict(kw.get(k) or {}, **v) if isinstance(v, dict) else v
    return kw


def build(head_type="GlobalLocalFlowHead", seed=0, **over):
    kw = kwargs(CFG if head_type == "GlobalLocalFlowHead" else PAIR, **over)
    torch.manual_seed(seed)
    return bf.BezierFormerNet(backbone=dict(type="mmdet.ResNet", depth=18, out_indices=(1, 2, 3), width=0.25),
                              bbox_head=dict(type=head_type, **kw), test_cfg=C.Cfg(CFG["model"]["test_cfg"]))


print("1. config")
d = diff(PAIR, CFG)
check("= flow_lane_curvelanes_r18.py but head type, local_cfg, cfg_name",
      sorted(d) == ["cfg_name", "model.bbox_head.local_cfg", "model.bbox_head.type"], d)

net = build()
head = net.bbox_head
print("2. frame")
cps = head.fan_lines(head.num_queries)[None].clone()
cps[..., 1:3, 0] += 0.03                                                    # bend them a little
p, tan, nrm = gl.lane_frame(head._px(cps), head.s_arc)
check("unit tangents / normals, perpendicular",
      torch.allclose(tan.norm(dim=-1), torch.ones(1)) and torch.allclose(nrm.norm(dim=-1), torch.ones(1))
      and float((tan * nrm).sum(-1).abs().max()) < 1e-5)
fd = (gl.curve_points(head._px(cps), head.s_arc + 1e-4) - p) / 1e-4
fd = fd / fd.norm(dim=-1, keepdim=True)
check("tangent = finite difference of the curve", float((fd - tan).norm(dim=-1).max()) < 1e-2)
check("refit(p, n, 0) = the proposal", torch.allclose(head.refit(p, nrm, torch.zeros_like(p[..., 0])), cps, atol=1e-5))

print("3. targets")
one = cps[:, 6:7]                                                           # one proposal
p1, t1, n1 = gl.lane_frame(head._px(one), head.s_arc)
dense = torch.linspace(0, 1, 200)


def gt_shift(off_fn):
    """GT polyline [200, 2] px: the proposal shifted by off_fn(s) along its normals (dense)."""
    pd, _, nd = gl.lane_frame(head._px(one), dense)
    return (pd + off_fn(dense)[:, None] * nd)[0, 0]


g_a = gt_shift(lambda s: 10.0 + 0.0 * s)
dstar, cov, gidx, segs, srange = head.local_targets(p1, t1, n1, [g_a[None]])[0]
check("GT shifted 10 px along the normals -> d* = 10, all covered",
      bool(cov.all()) and float((dstar - 10.0).abs().max()) < 0.5 and int(gidx[0]) == 0,
      f"max |d* - 10| {float((dstar - 10).abs().max()):.3f}")
check("covered range [0, 1]; GT segment = the whole GT", float(srange[0, 0]) == 0.0 and float(srange[0, 1]) == 1.0
      and segs[0].shape[0] >= 190)
g_far = gt_shift(lambda s: 60.0 + 0.0 * s)
check("beyond max_offset_px (60 > 32) -> no target", int(head.local_targets(p1, t1, n1, [g_far[None]])[0][2][0]) == -1)
g_part = g_a[120:]                                                          # far 40% only
check("GT covering only the far 40% -> no target (min_covered 0.5)",
      int(head.local_targets(p1, t1, n1, [g_part[None]])[0][2][0]) == -1)
g_half = g_a[60:]                                                           # far 70%
r = head.local_targets(p1, t1, n1, [g_half[None]])[0]
check("GT covering the far 70% -> target, covered range starts near s 0.3", int(r[2][0]) == 0
      and 0.2 < float(r[4][0, 0]) < 0.45 and float(r[4][0, 1]) == 1.0, f"range {r[4][0].tolist()}")
g_b = gt_shift(lambda s: -20.0 + 0.0 * s)
r = head.local_targets(p1, t1, n1, [torch.stack([g_b, g_a])])[0]
check("two GT lanes -> the nearer (index 1, 10 px) is taken", int(r[2][0]) == 1)
g_tilt = gt_shift(lambda s: 15.0 * (1 - s))
r = head.local_targets(p1, t1, n1, [g_tilt[None]])[0]
check("tilted offset 15 (1 - s) -> d* follows it", float((r[0][0] - 15.0 * (1 - head.s_arc)).abs().max()) < 0.6)

print("4. untrained local stage")
net.eval()
x = torch.rand(2, 3, 320, 800)
with torch.no_grad():
    feats = net.extract_feat(x)
    o = head.sample(feats)
    o_off = head.sample(feats, local=False)
check("refined = proposals at initialization", torch.allclose(o["cps"][0], o["proposals"], atol=1e-4))
check("test_local False = the proposals", torch.equal(o_off["cps"][0], o["proposals"]))
ref = build("FlowLaneHead")
ref.load_state_dict({k: v for k, v in net.state_dict().items() if not k.startswith("bbox_head.local.")})
ref.eval()
with torch.no_grad():
    o_ref = ref.bbox_head.sample(ref.extract_feat(x))
check("global stage alone = FlowLaneHead's sampler on the same weights",
      torch.equal(o_ref["cps"][0], o["proposals"]) and torch.equal(o_ref["logits"][0], o["logits"][0]))

print("5. global stage unchanged")
missing, unexpected = net.load_state_dict(ref.state_dict(), strict=False)
check("FlowLaneHead state dict loads, only local.* missing", not unexpected and missing
      and all(k.startswith("bbox_head.local.") for k in missing), f"{len(missing)} missing")
lanes = C.synth_lanes(0, 2)
samples = [C.Sample(ln) for ln in lanes]
net.train()
ref.train()
torch.manual_seed(5)
L = net.loss(x, samples)
torch.manual_seed(5)
L_ref = ref.loss(x, samples)
same = all(torch.equal(L[k], v) for k, v in L_ref.items())
check("global losses = FlowLaneHead's bit for bit (same seed, weights)", same,
      [k for k, v in L_ref.items() if not torch.equal(L[k], v)][:5])

print("6. training")
for name, smp in (("lanes", samples), ("one image without lanes", [samples[0], C.Sample([])])):
    net.zero_grad()
    L = net.loss(x, smp)
    tot = sum(v for k, v in L.items() if "loss" in k)
    tot.backward()
    nog = [n for n, q in net.named_parameters() if q.grad is None]
    fin = all(bool(torch.isfinite(v).all()) for v in L.values())
    check(f"{name}: finite losses, every parameter a gradient", fin and not nog, str(nog[:5]))
check("local logs present and in range", 0 < float(L["loc_frac"]) <= 1 and 0 <= float(L["loc_cover"]) <= 1)
net.zero_grad()
L = net.loss(x, [C.Sample([]), C.Sample([])])
sum(v for k, v in L.items() if "loss" in k).backward()
check("no GT lanes at all: loss_local 0, every parameter a gradient",
      float(L["loss_local"]) == 0.0 and not [n for n, q in net.named_parameters() if q.grad is None])

print("6b. the local loss reaches no global parameter (detach_tokens, detach_cond); detach_tokens False does")
with torch.no_grad():                        # the zero-initialized output blocks every gradient upstream of it
    head.local.out[-1].weight.normal_(0, 0.01)
for det in (True, False):
    head.detach_tokens = det
    net.zero_grad()
    L = net.loss(x, samples)
    L["loss_local"].backward()
    glob = [n for n, q in net.named_parameters() if not n.startswith("bbox_head.local.")
            and q.grad is not None and float(q.grad.abs().sum()) > 0]
    loc = [n for n, q in net.named_parameters() if n.startswith("bbox_head.local.")
           and q.grad is not None and float(q.grad.abs().sum()) > 0]
    if det:
        check("detach_tokens True: loss_local alone -> no global gradient, local gradients", not glob and loc, glob[:3])
    else:
        check("detach_tokens False: loss_local alone trains the encoder / backbone too",
              any(n.startswith("bbox_head.enc.") for n in glob) and any(n.startswith("backbone.") for n in glob))
head.detach_tokens = True
head.train_proposals = "decoder"
net.zero_grad()
L = net.loss(x, samples)
sum(v for k, v in L.items() if "loss" in k).backward()
check("train_proposals decoder: finite, every parameter a gradient",
      all(bool(torch.isfinite(v).all()) for v in L.values()) and not [n for n, q in net.named_parameters()
                                                                      if q.grad is None])
head.train_proposals = "sampler"
with torch.no_grad():
    head.eval()
    tok, maps_, frame_ = head._token_sets(feats)[1:]
    torch.manual_seed(3)
    sp = head.sampler_proposals(tok, maps_, frame_)
    head.sample_scale, keep = 0.0, head.sample_scale
    sp0 = head.sampler_proposals(tok, maps_, frame_)
    o0 = fw.FlowLaneHead.sample(head, feats)
    head.sample_scale = keep
check("training proposals = the test sampler (at the same start: component means)",
      torch.allclose(sp0[0], o0["cps"][0]) and torch.allclose(sp0[1], o0["logits"][0]) and sp[0].shape == sp0[0].shape)

print("7. guidance")
net.eval()
with torch.no_grad():
    torch.manual_seed(1)
    for q in head.local.out[-1].parameters():
        q.normal_(0, 0.1)
    head.local.null.normal_(0, 1.0)
    o = head.sample(feats, return_ctx=True)
    r0 = head.refine(o["ctx"], o["proposals"], o["logits"][0], scale=0.0)
    r1 = head.refine(o["ctx"], o["proposals"], o["logits"][0], scale=0.5)
check("trained-like local stage moves the lanes; w 0 = sample()", not torch.allclose(r0, o["proposals"])
      and torch.allclose(r0, o["cps"][0]))
check("w 0.5 changes the refined lanes", not torch.allclose(r0, r1))

print("8. config errors")
bad = [dict(arc_points=2), dict(levels=(9,)), dict(min_covered=0.0), dict(p_uncond=1.0), dict(foo=1),
       dict(strip_half_px=0.0), dict(train_proposals="gt")]
errs = []
for b in bad:
    try:
        build(local_cfg=b)
        errs.append(False)
    except ValueError:
        errs.append(True)
check("bad local_cfg raises ValueError", all(errs), errs)

print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
