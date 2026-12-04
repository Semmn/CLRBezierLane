"""Overfit check of FlowLaneHead (flow_lane_curvelanes_r18.py) on the 2 synthetic images of the replica's overfit test
(5 lanes each: left, centre, right, a flat side lane, a short far lane), CPU: the small head of the other overfit tests
(dim 64, 1 encoder layer, 6 decoder layers, quarter-width ResNet-18), AdamW on the same batch, the fan prior (no
prior file). Each step draws new starts and noise levels, so the target moves more than the replica's.

    python test_flow_lane_overfit.py TREE [STEPS [SEED]]

Passes if the total loss falls below 35% of its start, every GT lane has a query (match_frac 1), and the test sampler
(3 rolling steps, guidance off) finds every GT lane (score > 0.5, LaneIoU >= 0.5) with at most one extra lane > 0.5 per
image. Reported (not pass criteria): the same with the starts at the component means, the shared schedule, and
guidance w = 0.5 with each weak branch."""
import copy
import json
import os
import sys
import time

import cv2
import numpy as np

import fnet_common as C

fl = C.load(sys.argv[1])
import torch  # noqa: E402
import libs.clrbezier.bezierformer as bf  # noqa: E402
import libs.clrbezier.flow_lane  # noqa: E402,F401
from libs.clrbezier.blrnet import curve_points  # noqa: E402
from libs.clrbezier.hblrnet import bottom_first, gt_polyline, lane_iou_2d  # noqa: E402

STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 800
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = []


def check(name, ok, info=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({info})" if info else ""), flush=True)


def images(seed=0):
    rng = np.random.default_rng(seed)
    imgs, samples = [], []
    for b, (vx, vy) in enumerate(((360.0, 30.0), (450.0, 45.0))):
        lanes = []
        for xb in (60.0, 330.0, 620.0):
            ys = np.linspace(325, vy + 15, 25)
            t = (325 - ys) / (325 - vy)
            lanes.append(np.stack([xb + (vx - xb) * t + 30 * (b - 0.5) * t * (1 - t), ys], 1))
        s = np.linspace(0.0, 1.0, 20)[:, None]
        lanes.append(np.array([[799.0, 120.0]]) + s * np.array([[vx + 50 - 799.0, vy + 8 - 120.0]]))   # flat side
        lanes.append(np.stack([np.linspace(vx - 30, vx - 8, 10), np.linspace(vy + 45, vy + 10, 10)], 1))  # far, short
        img = (rng.random((640, 1600, 3)) * 40).astype(np.uint8)
        for p in lanes:
            cv2.polylines(img, [np.round(p * 2 * 16).astype(np.int32)], False, (255, 255, 255), 5, cv2.LINE_AA, 4)
        imgs.append(torch.from_numpy(img).permute(2, 0, 1).float() / 255.0)
        samples.append(C.Sample([p.reshape(-1).tolist() for p in lanes]))
    return torch.stack(imgs), samples


x2, samples = images()
hj = {}
exec(open(os.path.join(sys.argv[1], "configs/clrbezier/curvelanes/flow_lane_curvelanes_r18.py")).read(), hj)
hj = dict(bbox_head=hj["model"]["bbox_head"], test_cfg=hj["model"]["test_cfg"])
kw = copy.deepcopy(hj["bbox_head"])
kw.pop("type")
kw.update(dim=64, in_channels=[32, 64, 128])
kw["flow_cfg"] = dict(kw["flow_cfg"], prior_file=None)
if os.environ.get("ASSIGN"):                                          # diagnosis: loss_cfg.assign
    kw["loss_cfg"] = dict(kw["loss_cfg"], assign=os.environ["ASSIGN"])
if os.environ.get("MATCH"):                                           # diagnosis: flow_cfg.match
    kw["flow_cfg"]["match"] = os.environ["MATCH"]
if os.environ.get("PARAM"):                                           # diagnosis: flow_cfg.param
    kw["flow_cfg"]["param"] = os.environ["PARAM"]
if os.environ.get("PSCALE"):                                          # diagnosis: flow_cfg.prior_scale
    kw["flow_cfg"]["prior_scale"] = float(os.environ["PSCALE"])
if os.environ.get("TPOW"):                                            # diagnosis: flow_cfg.t_power
    kw["flow_cfg"]["t_power"] = float(os.environ["TPOW"])
kw["enc_cfg"] = dict(kw["enc_cfg"], num_layers=1, num_heads=4, ffn_dim=256, dropout=0.0)
kw["dec_cfg"] = dict(kw["dec_cfg"], sa_heads=4, attn_heads=4, ffn_dim=256, dropout=0.0, init_hidden=256)
torch.manual_seed(SEED)
net = bf.BezierFormerNet(backbone=dict(type="mmdet.ResNet", depth=18, out_indices=(1, 2, 3), width=0.25),
                         bbox_head=dict(type="FlowLaneHead", **kw), test_cfg=C.Cfg(hj["test_cfg"]))
with open(os.path.join(HERE, "heads_flip.json")) as f:
    fk = json.load(f)["bbox_head"]
fk.pop("type")
fk.update(dim=64, in_channels=[32, 64, 128])
ref_head = fl.FovealLaneHead(test_cfg=C.Cfg(hj["test_cfg"]), **fk)
opt = torch.optim.AdamW([{"params": net.backbone.parameters(), "lr": 3e-4},
                         {"params": net.bbox_head.parameters(), "lr": 1e-3}], weight_decay=1e-4)
net.train()
t0 = time.time()
hist = []
for it in range(STEPS):
    L = net.loss(x2, samples)
    tot = sum(v for k, v in L.items() if "loss" in k)
    opt.zero_grad()
    tot.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 35.0)
    opt.step()
    hist.append(float(tot.detach()))
    if it % 50 == 0 or it == STEPS - 1:
        keys = ("loss_cls", "loss_loc", "d0.loss_loc", "ciou", "match_frac", "pos_prob", "neg_prob", "t_mean",
                "enc_skip", "near_drop")
        print(f"it {it:4d}  total {float(tot):.3f}  " + "  ".join(f"{k} {float(L[k]):.3f}" for k in keys if k in L)
              + f"  ({time.time() - t0:.0f} s)", flush=True)
first, last = np.mean(hist[:5]), np.mean(hist[-20:])
check("total loss falls below 35% of its start", last < 0.35 * first, f"{first:.2f} -> {last:.2f}")
check("every GT lane has a query (match_frac 1)", float(L["match_frac"]) > 0.999)

if os.environ.get("SAVE"):                                             # diagnosis: keep the trained weights
    torch.save(net.state_dict(), os.environ["SAVE"])
net.eval()
head = net.bbox_head
names = ["left", "centre", "right", "flat side", "far short"]


def evaluate(label, **kw_sample):
    with torch.no_grad():
        out = head.sample(net.extract_feat(x2), **kw_sample)
    score = out["logits"][-1].sigmoid()
    curves = bottom_first(curve_points(out["cps"][-1], torch.linspace(0, 1, 48)))
    ok_all, extra = True, []
    print(f"{label}:")
    for b, s in enumerate(samples):
        gts = [torch.tensor(gt_polyline(ln, head.img_w, head.img_h, 48)) for ln in s.metainfo["gt_points"]]
        keep = score[b] > 0.5
        matched, found = set(), []
        for g in gts:
            iou = (lane_iou_2d(curves[b][keep] * ref_head.eval_scale, g[None].float().expand(int(keep.sum()), -1, -1)
                               * ref_head.eval_scale, ref_head.lane_width * ref_head.iou_w)
                   if keep.any() else torch.zeros(0))
            hit = torch.nonzero(iou >= 0.5)[:, 0].tolist()
            ok_all &= bool(hit)
            found.append(f"{float(iou.max()) if iou.numel() else 0:.2f}")
            matched |= set(hit[:1])
        extra.append(int(keep.sum()) - len(matched))
        print(f"  image {b}: {int(keep.sum())} lanes > 0.5; best LaneIoU per GT lane "
              + ", ".join(f"{n} {v}" for n, v in zip(names, found)))
    return ok_all, extra


ok, extra = evaluate("sampler (3 rolling steps, w = 0)")
check("test sampler: every GT lane found (score > 0.5, LaneIoU >= 0.5)", ok)
check("test sampler: at most one extra lane per image", max(extra) <= 1, str(extra))
head.sample_scale = 0.0
print("reported:", evaluate("starts at the component means")[0])
head.sample_scale = 1.0
head.schedule = "shared"
print("reported:", evaluate("shared schedule")[0])
head.schedule = "rolling"
for weak in ("encoder_skip", "near_drop"):
    print("reported:", evaluate(f"guidance w 0.5, {weak}", scale=0.5, weak=weak)[0])
print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
sys.exit(0 if all(RESULTS) else 1)
