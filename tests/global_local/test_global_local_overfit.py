"""Overfit check of GlobalLocalFlowHead (global_local_curvelanes_r18.py) on the 2 synthetic images of the flow head's
overfit test (5 lanes each), CPU, the same small head (dim 64, 1 encoder layer, quarter-width ResNet-18).

    python tests/global_local/test_global_local_overfit.py TREE [STEPS [SEED]]

Checks (the local stage in isolation, then end to end):
1. training: total loss falls; loss_local falls; loc_ciou_out > loc_ciou_in in the last steps (the local stage
   improves the proposals it trains on).
2. local stage on given proposals: the GT lanes' own Bezier fits shifted sideways (+-SHIFT px) and tilted about their
   far end are refined (refine(), 2 steps, no guidance); mean CIoU (width 10 px) to the GT goes up, and the mean
   lateral error (px, along the normals) goes down by at least half. Also reported: CFG w = 0.5 on the plan.
3. end to end: the global proposals and the refined lanes, best LaneIoU per GT lane (reported)."""
import copy
import os
import sys
import time

import numpy as np

TREE = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.join(TREE, "tests", "flow_lane"))
import fnet_common as C  # noqa: E402
import test_flow_lane_overfit_data as D  # noqa: E402

fl = C.load(TREE)
import torch  # noqa: E402
import libs.clrbezier.bezierformer as bf  # noqa: E402
import libs.clrbezier.global_local as gl  # noqa: E402
from libs.clrbezier.blrnet import curve_points  # noqa: E402
from libs.clrbezier.flow_lane import bezier_fit  # noqa: E402

STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 600
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
SHIFT = float(os.environ.get("SHIFT", 12.0))
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
RESULTS = []


def check(name, ok, info=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({info})" if info else ""), flush=True)


x2, samples = D.images()
ns = {}
exec(open(os.path.join(TREE, "configs/clrbezier/curvelanes/global_local_curvelanes_r18.py")).read(), ns)
kw = copy.deepcopy(ns["model"]["bbox_head"])
kw.pop("type")
kw.update(dim=64, in_channels=[32, 64, 128])
kw["flow_cfg"] = dict(kw["flow_cfg"], prior_file=None)
kw["enc_cfg"] = dict(kw["enc_cfg"], num_layers=1, num_heads=4, ffn_dim=256, dropout=0.0)
kw["dec_cfg"] = dict(kw["dec_cfg"], sa_heads=4, attn_heads=4, ffn_dim=256, dropout=0.0, init_hidden=256)
kw["local_cfg"] = dict(kw["local_cfg"], num_heads=4, ffn_dim=256, dropout=0.0)
torch.manual_seed(SEED)
net = bf.BezierFormerNet(backbone=dict(type="mmdet.ResNet", depth=18, out_indices=(1, 2, 3), width=0.25),
                         bbox_head=dict(type="GlobalLocalFlowHead", **kw), test_cfg=C.Cfg(ns["model"]["test_cfg"]))
head = net.bbox_head
opt = torch.optim.AdamW([{"params": net.backbone.parameters(), "lr": 3e-4},
                         {"params": head.parameters(), "lr": 1e-3}], weight_decay=1e-4)
print("1. training")
net.train()
t0, hist, loc_hist, gain = time.time(), [], [], []
for it in range(STEPS):
    L = net.loss(x2, samples)
    tot = sum(v for k, v in L.items() if "loss" in k)
    opt.zero_grad()
    tot.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 35.0)
    opt.step()
    hist.append(float(tot.detach()))
    loc_hist.append(float(L["loss_local"].detach()))
    gain.append(float(L["loc_ciou_out"] - L["loc_ciou_in"]))
    if it % 50 == 0 or it == STEPS - 1:
        keys = ("loss_loc", "ciou", "match_frac", "loss_local", "loc_ciou_in", "loc_ciou_out", "loc_frac", "loc_cover",
                "loc_d_abs")
        print(f"it {it:4d}  total {float(tot):.3f}  " + "  ".join(f"{k} {float(L[k]):.3f}" for k in keys)
              + f"  ({time.time() - t0:.0f} s)", flush=True)
check("total loss falls below 50% of its start", np.mean(hist[-20:]) < 0.5 * np.mean(hist[:5]),
      f"{np.mean(hist[:5]):.2f} -> {np.mean(hist[-20:]):.2f}")
check("loss_local falls below 60% of its start", np.mean(loc_hist[-20:]) < 0.6 * np.mean(loc_hist[:5]),
      f"{np.mean(loc_hist[:5]):.3f} -> {np.mean(loc_hist[-20:]):.3f}")
check("last 50 steps: refined CIoU above the proposals' (training states)", np.mean(gain[-50:]) > 0.0,
      f"mean gain {np.mean(gain[-50:]):+.3f}")

print("2. local stage on shifted / tilted GT fits")
net.eval()
with torch.no_grad():
    feats = net.extract_feat(x2)
    out = head.sample(feats, return_ctx=True)
gts = head.extract_gts(samples, x2.device)                                  # px, bottom first, [G, n_dis, 2]
rng = np.random.default_rng(SEED + 1)


def lateral_err(cps, g):
    """mean |offset| (px) from the curve's arc points along its normals to the GT polyline g."""
    p, tan, nrm = gl.lane_frame(head._px(cps[None, None]), head.s_arc)
    tg = head.local_targets(p, tan, nrm, [g[None]])[0]
    cov = tg[1][0]
    return float(tg[0][0][cov].abs().mean()) if bool(cov.any()) else float("nan")


def ciou(cps, g):
    pts = head._px(curve_points(cps, head.t_dis))
    return float(gl.chamfer_iou(pts[None].float(), g[None].float(), head.width_px)[0])


rows = {0.0: [], 0.5: []}
before_c, before_e = [], []
for b, g_img in enumerate(gts):
    props, gsel = [], []
    for gi, g in enumerate(g_img):
        c = bezier_fit(g[None] / head.px_scale)[0]                          # GT fit (normalized)
        p, tan, nrm = gl.lane_frame(head._px(c[None, None]), head.s_arc)
        sgn = rng.choice([-1.0, 1.0])
        tilt = rng.uniform(0.3, 1.0)
        off = (sgn * SHIFT * (1.0 - tilt * head.s_arc))[None, None, :]        # shift at the bottom, less at the top
        props.append(head.refit(p, nrm, off)[0, 0])
        gsel.append(gi)
    props = torch.stack(props)
    q = props.shape[0]
    cps_in = out["proposals"][b:b + 1].clone()
    cps_in[0, :q] = props                                                   # the first q queries carry the tests
    ctx = {k: (v[b:b + 1] if torch.is_tensor(v) else v) for k, v in out["ctx"].items()}
    logit = out["logits"][-1][b:b + 1].clone()
    logit[0, :q] = 3.0
    for w in rows:
        ref = head.refine(ctx, cps_in, logit, scale=w)
        for k, gi in enumerate(gsel):
            rows[w].append((ciou(ref[0, k], g_img[gi]), lateral_err(ref[0, k], g_img[gi])))
    for k, gi in enumerate(gsel):
        before_c.append(ciou(props[k], g_img[gi]))
        before_e.append(lateral_err(props[k], g_img[gi]))
after = np.array(rows[0.0])
print(f"  proposals: CIoU {np.mean(before_c):.3f}, lateral {np.nanmean(before_e):.2f} px")
for w, r in rows.items():
    r = np.array(r)
    print(f"  refined (w {w}): CIoU {np.mean(r[:, 0]):.3f}, lateral {np.nanmean(r[:, 1]):.2f} px")
check("refined CIoU above the proposals'", np.mean(after[:, 0]) > np.mean(before_c),
      f"{np.mean(before_c):.3f} -> {np.mean(after[:, 0]):.3f}")
check("lateral error at least halved", np.nanmean(after[:, 1]) < 0.5 * np.nanmean(before_e),
      f"{np.nanmean(before_e):.2f} -> {np.nanmean(after[:, 1]):.2f} px")

print("3. end to end (reported)")
from libs.clrbezier.hblrnet import bottom_first, gt_polyline, lane_iou_2d  # noqa: E402
for local in (False, True):
    with torch.no_grad():
        o = head.sample(feats, local=local)
    score = o["logits"][-1].sigmoid()
    curves = bottom_first(curve_points(o["cps"][-1], torch.linspace(0, 1, 48)))
    best = []
    for b, s in enumerate(samples):
        keep = score[b] > 0.5
        for ln in s.metainfo["gt_points"]:
            g = torch.tensor(gt_polyline(ln, head.img_w, head.img_h, 48)).float()
            if not keep.any():
                best.append(0.0)
                continue
            scale = torch.tensor([224.0 / 800, 224.0 / 320])
            iou = lane_iou_2d(curves[b][keep] * head.px_scale * scale, (g * head.px_scale * scale)[None].expand(
                int(keep.sum()), -1, -1), 5.0)
            best.append(float(iou.max()))
    print(f"  {'global + local' if local else 'global only   '}: best LaneIoU per GT lane "
          + " ".join(f"{v:.2f}" for v in best) + f"  (mean {np.mean(best):.3f})")

print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
