"""CurvelanesMetric pred_format ("resample" | "raw") and BezierFormerHead output "points" curve_points (CPU).

    python tests/eval_points/test_eval_points.py TREE [VEGA_DIR]

TREE: the repository root. VEGA_DIR: a folder holding vega/metrics/pytorch/lane_metric.py if vega is not installed
(e.g. unzip -q noah_vega-*.whl 'vega/metrics/pytorch/lane_metric.py' -d VEGA_DIR). Checks:
1. "resample" (default) gives the same point lists as the module before the switch (git HEAD~1 copy if available).
2. "raw" uses metadata["curve_points"] in curve order (else lane.points), maps the crop, drops duplicates / <2 pts.
3. a bad pred_format raises.
4. the head's point_lanes stores the inside-image samples in curve order as curve_points.
5. size of the difference: the same Bezier curve as GT (dense polyline, as the GT txt) vs as a prediction, through
   "resample" and "raw", vega IoU at 224x224 width 5, on 2560x1440 images; by slant.
6. sweep_conf_eval keeps curve_points in its dump (raw sweeps score what a direct test scores); old dumps load.
"""
import importlib.util
import os
import subprocess
import sys
import types

import numpy as np

TREE = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
VEGA = sys.argv[2] if len(sys.argv) > 2 else None
sys.path.insert(0, TREE)
if VEGA:
    sys.path.insert(0, os.path.abspath(VEGA))

# minimal mmdet / mmengine stubs for the metrics module
reg = types.ModuleType("mmdet.registry")


class _R:
    def register_module(self, *a, **k):
        return a[0] if a and isinstance(a[0], type) else (lambda c: c)


reg.METRICS = _R()
mmdet = types.ModuleType("mmdet")
mmdet.registry = reg
ev = types.ModuleType("mmengine.evaluator")


class BaseMetric:
    def __init__(self, collect_device="cpu", prefix=None):
        self.results = []


ev.BaseMetric = BaseMetric
lg = types.ModuleType("mmengine.logging")
lg.MMLogger = type("MMLogger", (), {"get_current_instance": staticmethod(lambda: None)})
lg.print_log = lambda *a, **k: None
mme = types.ModuleType("mmengine")
for name, mod in {"mmdet": mmdet, "mmdet.registry": reg, "mmengine": mme, "mmengine.evaluator": ev,
                  "mmengine.logging": lg}.items():
    sys.modules.setdefault(name, mod)

from libs.utils.lane_utils import Lane  # noqa: E402


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


M = load(os.path.join(TREE, "libs/datasets/metrics/__init__.py"), "metrics_new")
results = []


def check(name, ok, info=""):
    results.append(bool(ok))
    print(("PASS  " if ok else "FAIL  ") + name + (f"  ({info})" if info != "" else ""))


rng = np.random.default_rng(0)


def bez(cps, n):
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3) * cps[0] + 3 * t * (1 - t) ** 2 * cps[1] + 3 * t ** 2 * (1 - t) * cps[2] + t ** 3 * cps[3]


def rand_lane(slant):
    """normalized CPs, bottom first; slant = |dx/dy| of the chord in pixels of a 2560x1440 image."""
    y0, y1 = rng.uniform(0.85, 1.0), rng.uniform(0.3, 0.6)
    x0 = rng.uniform(0.2, 0.8)
    dx = slant * (y0 - y1) * 1440 / 2560 * rng.choice([-1, 1])
    x1 = x0 + dx
    c = np.array([[x0, y0], [x0 + dx / 3, y0 + (y1 - y0) / 3], [x0 + 2 * dx / 3, y0 + 2 * (y1 - y0) / 3], [x1, y1]])
    c[1:3] += rng.normal(0, 0.03, (2, 2))
    return c


def as_lane(p, curve=None):
    q = p[(p[:, 0] >= 0) & (p[:, 0] < 1) & (p[:, 1] >= 0) & (p[:, 1] <= 1)]
    c = q.copy()
    q = q[np.argsort(q[:, 1], kind="stable")]
    q = q[np.concatenate([[True], np.diff(q[:, 1]) > 1e-6])]
    if len(q) < 2:
        return None
    return Lane(points=q, metadata={"conf": 0.9, "curve_points": c if curve is None else curve})


SHAPE, OFF = (1440, 2560, 3), (0, 360)        # crop: top 360 rows cut
lanes = [as_lane(bez(rand_lane(s), 100)) for s in (0.2, 1.0, 3.0, 6.0)]
lanes = [ln for ln in lanes if ln is not None]
sample = dict(lanes=lanes, metainfo=dict(ori_shape=SHAPE, crop_offset=OFF, filename="x.jpg"))

print("1. resample = before the switch")
old_src = None
try:
    old_src = subprocess.run(["git", "-C", TREE, "show", "HEAD:libs/datasets/metrics/__init__.py"],
                             capture_output=True, text=True, check=True).stdout
except Exception:
    pass
if old_src and "pred_format" in old_src:
    old_src = subprocess.run(["git", "-C", TREE, "show", "HEAD~1:libs/datasets/metrics/__init__.py"],
                             capture_output=True, text=True).stdout
new_m = M.CurvelanesMetric()
new_m.process({}, [sample])
if old_src and "pred_format" not in old_src:
    p = "/tmp/_old_metrics.py"
    open(p, "w").write(old_src)
    O = load(p, "metrics_old")
    old_m = O.CurvelanesMetric()
    old_m.process({}, [sample])
    check("default (resample) point lists identical to the old module", old_m.results[0]["pred"] == new_m.results[0]["pred"],
          f"{len(new_m.results[0]['pred'])} lanes")
else:
    check("old module not found in git; resample = convert_coords_laneatt(crop_to_original)",
          new_m.results[0]["pred"] == new_m.convert_coords_laneatt(
              new_m.crop_to_original(lanes, SHAPE, OFF), SHAPE))

print("2. raw")
raw_m = M.CurvelanesMetric(pred_format="raw")
raw_m.process({}, [sample])
pr = raw_m.results[0]["pred"]
c0 = lanes[0].metadata["curve_points"]
check("raw uses curve_points in curve order, crop mapped",
      np.allclose([[d["x"], d["y"]] for d in pr[0]], np.stack([c0[:, 0] * 2560, c0[:, 1] * 1080 + 360], 1)),
      f"{len(pr[0])} pts")
noc = types.SimpleNamespace(points=np.array([[0.5, 0.2], [0.5, 0.2], [0.6, 0.8]]), metadata={})
short = types.SimpleNamespace(points=np.array([[0.5, 0.2], [0.6, 0.8]]),
                              metadata={"curve_points": np.array([[0.5, 0.2], [0.5, 0.2]])})
out = M.CurvelanesMetric.convert_coords_raw([noc, short], SHAPE, OFF)
check("without curve_points -> lane.points; consecutive duplicates dropped; <2 pts dropped",
      len(out) == 1 and len(out[0]) == 2, [len(o) for o in out])

print("3. errors")
try:
    M.CurvelanesMetric(pred_format="dense")
    check("bad pred_format raises", False)
except ValueError:
    check("bad pred_format raises", True)

print("4. head point_lanes")
HEAD_CODE = r"""
import os, sys, types
import numpy as np, torch
TREE = sys.argv[1]
sys.path.insert(0, TREE); sys.path.insert(0, os.path.join(TREE, "tests", "flow_lane"))
import fnet_common
fnet_common.load(TREE)                     # mm* stubs
import libs.clrbezier.bezierformer as bf
class Cfg(dict):
    __getattr__ = dict.__getitem__
cps = torch.tensor([[[[0.5, 0.95], [0.5, 0.7], [0.55, 0.5], [0.6, 0.3]],      # ordinary lane
                     [[0.2, 0.9], [0.5, 0.3], [0.7, 0.95], [0.8, 0.5]],     # turns back in y
                     [[1.2, 0.9], [1.3, 0.7], [1.4, 0.5], [1.5, 0.3]]]])      # outside the image
fake = types.SimpleNamespace(test_cfg=Cfg(conf_threshold=0.5, as_lanes=True, out_points=50, nms_topk=None),
                             num_queries=3)
out = dict(logits=[torch.tensor([[3.0, 2.0, 1.0]])], cps=[cps])
lanes, scores = bf.BezierFormerHead.point_lanes(fake, out)
ok = len(lanes[0]) == 2
c0, c1 = lanes[0][0].metadata["curve_points"], lanes[0][1].metadata["curve_points"]
ref = bf.curve_points(cps, torch.linspace(0, 1, 50))[0].double().numpy()
ok &= np.allclose(c0, ref[0]) and np.allclose(c1, ref[1])
ok &= bool(np.all(np.diff(lanes[0][0].points[:, 1]) > 0))
ok &= bool((np.diff(c1[:, 1]) > 0).any() and (np.diff(c1[:, 1]) < 0).any())
print("OK" if ok else "BAD", len(lanes[0]))
"""
r = subprocess.run([sys.executable, "-c", HEAD_CODE, TREE], capture_output=True, text=True)
check("point_lanes: curve_points = the out_points samples in curve order (y-reversing kept), Lane points y-sorted, "
      "lanes outside the image dropped", r.stdout.strip().startswith("OK"), (r.stdout + r.stderr).strip()[-300:])

print("5. size of the difference (same curve as GT and as prediction)")
def vega_funcs():
    """vega's calc_iou / resize_lane: from the installed package, else the needed functions of lane_metric.py
    (VEGA_DIR) extracted with ast (the file imports vega.common, which a bare unzip lacks)."""
    try:
        from vega.metrics.pytorch.lane_metric import calc_iou, resize_lane
        return calc_iou, resize_lane
    except Exception:          # noqa: BLE001
        pass
    import ast
    import cv2
    path = os.path.join(VEGA or "", "vega/metrics/pytorch/lane_metric.py")
    tree = ast.parse(open(path).read())
    keep = {"calc_iou", "resize_lane", "spline_interp", "calc_params", "calc_x", "calc_y"}
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in keep]
    ns = {"np": np, "cv2": cv2}
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns)
    return ns["calc_iou"], ns["resize_lane"]


try:
    calc_iou, resize_lane = vega_funcs()
except Exception as err:      # noqa: BLE001
    calc_iou = None
    print(f"SKIP  vega not found ({err}); pass VEGA_DIR")
if calc_iou is not None:
    hp = dict(eval_width=224, eval_height=224, iou_thresh=0.5, lane_width=5)
    xr, yr = 1440 / 224, 2560 / 224
    print(f"  {'slant |dx/dy|':>14} {'n':>4} {'IoU resample':>13} {'IoU raw':>8} {'<0.75 res':>10} {'<0.75 raw':>10}")
    worst = []
    for s in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
        ious = {"resample": [], "raw": []}
        for _ in range(60):
            c = rand_lane(s)
            dense = bez(c, 400)
            ln = as_lane(bez(c, 100))
            if ln is None:
                continue
            g = dense[(dense[:, 0] >= 0) & (dense[:, 0] < 1) & (dense[:, 1] >= 0) & (dense[:, 1] <= 1)]
            gt = [{"x": x * 2560, "y": y * 1080 + 360} for x, y in g]
            gt = resize_lane(gt, 2560 / 224, 1440 / 224)
            for fmt in ious:
                m = M.CurvelanesMetric(pred_format=fmt)
                m.process({}, [dict(lanes=[ln], metainfo=dict(ori_shape=SHAPE, crop_offset=OFF, filename=""))])
                if not m.results[0]["pred"]:
                    ious[fmt].append(0.0)
                    continue
                p = resize_lane(m.results[0]["pred"][0], 2560 / 224, 1440 / 224)
                ious[fmt].append(calc_iou(gt, p, hp))
        r, w = np.array(ious["resample"]), np.array(ious["raw"])
        worst.append(r.mean() - w.mean())
        print(f"  {s:>14.1f} {len(r):>4} {r.mean():>13.3f} {w.mean():>8.3f} {(r < .75).mean():>10.2f} {(w < .75).mean():>10.2f}")
    check("raw IoU of a curve with itself >= resample on average (all slants)", min(-np.array(worst)) >= -1e-3,
          f"raw - resample per slant {np.round(-np.array(worst), 3).tolist()}")

print("6. sweep_conf_eval dump round trip")
SW = load(os.path.join(TREE, "tools/clrbezier/sweep_conf_eval.py"), "sweep_new")
dump = [SW.compact_result(sample)]
back = SW.filtered_samples(dump, -1.0, Lane)
for fmt in ("resample", "raw"):
    a, b = M.CurvelanesMetric(pred_format=fmt), M.CurvelanesMetric(pred_format=fmt)
    a.process({}, [sample])
    b.process({}, back)
    check(f"{fmt}: metric on the rebuilt dump == metric on the direct output", a.results[0]["pred"] == b.results[0]["pred"])
old_dump = [(m, [(p, sc) for p, sc, *_ in lns]) for m, lns in dump]
check("old 2-element dumps still load (no curve_points)",
      "curve_points" not in SW.filtered_samples(old_dump, -1.0, Lane)[0]["lanes"][0].metadata
      and SW.lanes_above(old_dump, 0.5) == SW.lanes_above(dump, 0.5) == len(lanes))

print(f"\n{sum(results)}/{len(results)} passed")
