"""Where along a lane, by how much, and in which situations do the predictions leave the GT lane?

Runs from the dump of curvelanes_error_breakdown.py (no new inference) and rebuilds its evaluation exactly (same
threshold sweep, same per-GT-lane miss reasons). For every GT lane that has a prediction on it (a hit, a low_score
copy, a mislocalized prediction, a suppressed copy) it measures the prediction's signed normal offset from the GT
lane at 21 arc positions u = 0, 0.05, .., 1, where u = 0 is the GT lane's near (bottom) end and u = 1 its far (top)
end, in the metric's own space (vega LaneMetricCore: 224 x 224, lanes drawn 5 px wide, so 2.5 eval px is half a
lane width). Offsets are positive to the right of the lane walking from its near end to its far end; "outward" turns
the sign so that positive points away from the ego vehicle (to the image-left for a left lane, to the image-right
for a right lane; a lane is left when it runs up and to the right). Where the prediction does not cover the GT arc
the offset is NaN (extent errors are not lateral errors; curvelanes_error_breakdown.py reports them); a prediction
ending within 2 eval px (or 3% of the arc) of an arc position still counts there, at its end value, since the metric
samples lanes only every y_step rows.

Groups: tight (hit, IoU > 0.75), loose (hit, IoU 0.5-0.75), low_score, mislocalized (best IoU 0.3-0.5), suppressed;
absent and taken lanes have no prediction of their own and appear only in the situation tables.

Report (summary.txt), per group:
  A. median |offset| along the lane (u = 0 .. 1) and its 90th percentile
  B. where each lane's largest offset is (near / mid / far third, or even along the lane), and the lane's offset profile fitted as
     a + b (1 - u): a = offset at the far end (shift), b = the part that grows toward the near end (rotation about
     the far end); share of lanes with |b| > |a|, and the residual (shape / curvature mismatch)
  C. signed outward bias per third (do predictions sit systematically inside or outside the lane?)
  D. is the signed offset multimodal? per third: one value per lane (its mean signed outward offset in that
     third); bimodality coefficient (> 0.555 suggests two modes), the 1-D Gaussian mixture (K = 1..3) with the best
     BIC, its components (mean, sd, weight)
  E. the offset against the gap to the neighbouring GT lane on the same side (the other GT lanes projected on this
     lane's normal): share of lanes whose near-third offset points at a neighbour and covers > 25% / > 50% of the gap
  F. situations: recall, miss reasons and the offsets by side (left / right), ego rank (1 = the lane next to the
     ego vehicle on its side, by the angle of the lane from vertical), near-end entry (image bottom / image side /
     inside the image), far-end height, slant, vertical extent, image size, lanes in the image

Outputs in --out-dir: summary.txt; lanes.csv (one row per GT lane: reason, IoU, score, attributes, the 21 right-
signed offsets d00..d20); profiles.npz (the arrays behind the figures); plots/*.png (profile.png, signed_hist.png,
neighbour_ratio.png, profile_by_slant.png, shape.png, situations.png).

    python tools/clrbezier/lane_deviation.py CONFIG --load-dump work_dirs/err/RUN.pkl \\
        --out-dir work_dirs/lane_deviation/RUN [--mode free] [--thr 0.45] [--jobs N] [--max-images N]

--thr defaults to the best F1@50 of the sweep (as curvelanes_error_breakdown.py); --mode to the config's use_nms.
CPU only; the cost is the error breakdown's analysis pass (the metric's lane drawing), minus its extent block.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import multiprocessing as mp
import os
import os.path as osp
import pickle
import sys
import time

import numpy as np

_HERE = osp.dirname(osp.abspath(__file__))


def _load(name, fname):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, osp.join(_HERE, fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


eb = _load("curvelanes_error_breakdown", "curvelanes_error_breakdown.py")
rc = eb.rc

NAN = math.nan
U = np.linspace(0.0, 1.0, 21)                       # arc positions: 0 = near (bottom) end, 1 = far (top) end
THIRDS = [("near", U < 1 / 3 - 1e-9), ("mid", (U >= 1 / 3 - 1e-9) & (U <= 2 / 3 + 1e-9)), ("far", U > 2 / 3 + 1e-9)]
GROUPS = ["tight", "loose", "low_score", "mislocalized", "suppressed"]
REASONS = ["hit", "absent", "mislocalized", "low_score", "suppressed", "capped", "taken"]
HALF_WIDTH = 2.5                                    # eval px: half the metric's lane width (5 px)
ENTRY_FRAC = 0.03                                   # near end within 3% of the image bottom / side
VERTICAL_FRAC = 0.05                                # |dx| / length below this: side by position, not direction
BC_BIMODAL = 0.555                                  # bimodality coefficient of a uniform distribution
END_TOL_PX = 2.0                                    # eval px: a prediction ending this close to an arc
END_TOL_FRAC = 0.03                                 # position (or 3% of the GT arc) still covers it
EVEN_PX = 0.5                                       # eval px: |offset| varying less than this along the lane
SHAPE_MIN_PX = 0.5                                  # eval px: lanes with max(|a|, |b|) below this: no shape
GMM_CLIP = 15.0                                     # eval px: offsets beyond +-3 lane widths left out of the GMM


# ----------------------------------------------------------------------------
# geometry along one GT lane (eval space)
# ----------------------------------------------------------------------------
def lane_frame(gline):
    """(poly, cum) of the GT lane with its near (bottom) end first, or None."""
    if gline is None:
        return None
    poly, cum = gline
    if poly[0, 1] < poly[-1, 1]:                    # first point higher in the image: reverse
        poly = poly[::-1].copy()
        cum = cum[-1] - cum[::-1]
    if cum[-1] <= 0:
        return None
    return poly, cum


def offset_profile(frame, pts):
    """Signed normal offset (right of the lane walking near -> far) of the polyline pts at the arc positions U;
    NaN where pts does not cover the GT arc."""
    out = np.full(len(U), NAN)
    if frame is None or len(pts) < 2:
        return out
    poly, cum = frame
    L = cum[-1]
    s, d = eb._project(np.asarray(pts, dtype=np.float64), poly, cum)
    inside = (s >= 0) & (s <= L)
    if inside.sum() < 2:
        return out
    s, d = s[inside], d[inside]
    o = np.argsort(s, kind="stable")
    s, d = s[o], d[o]
    keep = np.concatenate([[True], np.diff(s) > 1e-9])
    s, d = s[keep], d[keep]
    if len(s) < 2:
        return out
    q = U * L
    tol = max(END_TOL_PX, END_TOL_FRAC * L)          # the metric samples lanes every y_step: ends fall short
    cov = (q >= s[0] - tol) & (q <= s[-1] + tol)
    out[cov] = np.interp(q[cov], s, d)               # held at the end value within tol
    return out


def lane_side(frame, ev):
    """(side, angle from vertical in rad, near-end entry, far-end height as a share of the image height)."""
    poly, _ = frame
    W, H = float(ev["eval_width"]), float(ev["eval_height"])
    near, far = poly[0], poly[-1]
    t = far - near
    length = float(np.hypot(*t))
    if length > 0 and abs(t[0]) > VERTICAL_FRAC * length:
        side = "left" if t[0] > 0 else "right"      # a left lane runs up and to the right
    else:
        side = "left" if near[0] < W / 2 else "right"
    angle = float(math.atan2(abs(t[0]), abs(t[1]) + 1e-9))
    if near[1] >= (1 - ENTRY_FRAC) * H:
        entry = "bottom"
    elif near[0] <= ENTRY_FRAC * W or near[0] >= (1 - ENTRY_FRAC) * W:
        entry = "side"
    else:
        entry = "inside"
    return side, angle, entry, float(far[1] / H)


def neighbour_gaps(frames, g):
    """Gap from lane g to the nearest other GT lane on its right / left at the arc positions U (eval px; NaN where
    no other lane overlaps there)."""
    right = np.full(len(U), np.inf)
    left = np.full(len(U), np.inf)
    fg = frames[g]
    if fg is None:
        return np.full(len(U), NAN), np.full(len(U), NAN)
    for j, fj in enumerate(frames):
        if j == g or fj is None:
            continue
        d = offset_profile(fg, fj[0])
        ok = ~np.isnan(d)
        pos, neg = ok & (d > 0), ok & (d < 0)
        right[pos] = np.minimum(right[pos], d[pos])
        left[neg] = np.minimum(left[neg], -d[neg])
    right[np.isinf(right)] = NAN
    left[np.isinf(left)] = NAN
    return right, left


# ----------------------------------------------------------------------------
# per-lane summaries of a profile
# ----------------------------------------------------------------------------
def lane_stats(p, out_sign, gap_r, gap_l):
    """Summaries of one right-signed profile p [len(U)] (NaN = not covered)."""
    ok = ~np.isnan(p)
    st = dict(coverage=float(ok.mean()))
    for name, m in THIRDS:
        v = p[m & ok]
        st[f"rms_{name}"] = float(np.sqrt(np.mean(v ** 2))) if len(v) else NAN
        st[f"out_{name}"] = float(np.mean(v) * out_sign) if len(v) else NAN
    if ok.sum() >= 2:
        k = int(np.nanargmax(np.abs(p)))
        st["max_abs"], st["u_max"] = float(abs(p[k])), float(U[k])
        if np.nanmax(np.abs(p)) - np.nanmin(np.abs(p)) < EVEN_PX:
            st["max_third"] = "even"                 # |offset| about the same everywhere: no location
        else:
            st["max_third"] = "near" if U[k] < 1 / 3 - 1e-9 else ("far" if U[k] > 2 / 3 + 1e-9 else "mid")
        A = np.stack([np.ones(ok.sum()), 1.0 - U[ok]], 1)
        coef, *_ = np.linalg.lstsq(A, p[ok], rcond=None)
        st["shift"], st["rot"] = float(coef[0]), float(coef[1])      # right-signed
        st["fit_res"] = float(np.sqrt(np.mean((A @ coef - p[ok]) ** 2)))
    else:
        st.update(max_abs=NAN, u_max=NAN, max_third="", shift=NAN, rot=NAN, fit_res=NAN)
    # near third: the largest offset against the gap on its side
    m = THIRDS[0][1] & ok
    st["nb_ratio"] = NAN
    if m.any():
        k = np.nonzero(m)[0][int(np.argmax(np.abs(p[m])))]
        gap = gap_r[k] if p[k] > 0 else gap_l[k]
        if not np.isnan(gap) and gap > 0:
            st["nb_ratio"] = float(abs(p[k]) / gap)
    return st


# ----------------------------------------------------------------------------
# one image (worker): the error breakdown's analysis plus the geometry of every candidate pair
# ----------------------------------------------------------------------------
_P = {}


def _no_extent(*args, **kwargs):
    return (NAN,) * 7


def _init(state, eb_state):
    eb._init_worker(eb_state)
    eb.extent_lateral = _no_extent                  # not needed here: skips its extra mask drawing
    _P.update(state)


def group_of(row):
    r = row["reason"]
    if r == "hit":
        return "tight" if row["hit75"] else "loose"
    return r if r in GROUPS else ""


def geometry_image(rec):
    """Threshold-independent: the error breakdown's per-image analysis, each GT lane's side / ego rank / entry /
    neighbour gaps, and the offset profile of every (GT lane, stored prediction) pair with IoU > 0.3 (every
    prediction a miss reason or a hit can point at)."""
    st, dec, ev = _P["st"], _P["decoder"], _P["st"]["eval"]
    c = eb.analyse_image(rec)
    ori_hw, offset = tuple(rec["ori_hw"]), int(rec["offset"])
    gt = [ln for ln in rc.read_lines_txt(eb.gt_file(rec["filename"])) if len(ln) > 0]
    frames = [lane_frame(eb.gt_polyline([{"x": x, "y": y} for x, y in ln], ori_hw, ev)) for ln in gt]
    info = [lane_side(f, ev) if f is not None else ("", NAN, "", NAN) for f in frames]
    rank = {}
    for side in ("left", "right"):
        idx = [g for g, inf in enumerate(info) if inf[0] == side]
        for r, g in enumerate(sorted(idx, key=lambda g: info[g][1])):
            rank[g] = r + 1
    gaps = [neighbour_gaps(frames, g) for g in range(len(gt))]
    prof, pts_eval = {}, {}
    for g, p in zip(*np.nonzero(c["iou"] > eb.NEAR)):
        g, p = int(g), int(p)
        if frames[g] is None:
            continue
        if p not in pts_eval:
            pts = dec.points(rec["rows"][p])
            metric = rc.to_metric_points(pts, ori_hw, offset, st["y_step"]) if pts is not None else []
            pts_eval[p] = eb._eval_space(metric, ori_hw, ev) if len(metric) >= 2 else np.zeros((0, 2))
        prof[(g, p)] = offset_profile(frames[g], pts_eval[p])
    return dict(c=c, info=info, rank=rank, gaps=gaps, prof=prof)


def assemble(rows, geo, rec):
    """Lane records at the operating threshold: each GT lane's miss reason (evaluate_image rows) with the profile
    of the prediction the reason points at."""
    pos = {int(q): k for k, q in enumerate(rec["idx"])}
    out = []
    for row in rows:
        g = row["gt"]
        side, angle, entry, far_h = geo["info"][g]
        lane = dict(image=row["image"], gt=g, reason=row["reason"], group=group_of(row), iou=float(row["iou"]),
                    score=float(row.get("score", NAN)), side=side, ego_rank=geo["rank"].get(g, 0), entry=entry,
                    far_height=far_h, angle_deg=float(np.degrees(angle)) if not np.isnan(angle) else NAN,
                    **{k: row[k] for k in ("slant", "extent", "bend", "nn_dist", "fork", "lanes", "resolution",
                                           "above_crop")})
        p = np.full(len(U), NAN)
        if "pred" in row and int(row["pred"]) in pos:
            p = geo["prof"].get((g, pos[int(row["pred"])]), p)
        gap_r, gap_l = geo["gaps"][g]
        out_sign = -1.0 if side == "left" else 1.0
        lane.update(lane_stats(p, out_sign, gap_r, gap_l))
        lane["profile"], lane["gap_r"], lane["gap_l"], lane["out_sign"] = p, gap_r, gap_l, out_sign
        out.append(lane)
    return out


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------
def gmm1d(x, k, iters=300, tol=1e-8):
    """EM for a 1-D k-component Gaussian mixture (quantile start). Returns (weights, means, sds, loglik)."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    mu = np.quantile(x, (np.arange(k) + 0.5) / k)
    var = np.full(k, max(np.var(x), 1e-6))
    w = np.full(k, 1.0 / k)
    prev = -np.inf
    for _ in range(iters):
        logp = -0.5 * ((x[:, None] - mu[None]) ** 2 / var[None] + np.log(2 * np.pi * var[None])) + np.log(w[None])
        mx = logp.max(1, keepdims=True)
        lse = mx + np.log(np.exp(logp - mx).sum(1, keepdims=True))
        ll = float(lse.sum())
        r = np.exp(logp - lse)
        nk = r.sum(0) + 1e-12
        w = nk / n
        mu = (r * x[:, None]).sum(0) / nk
        var = np.maximum((r * (x[:, None] - mu[None]) ** 2).sum(0) / nk, 1e-4)
        if ll - prev < tol * max(1.0, abs(ll)):
            break
        prev = ll
    o = np.argsort(mu)
    return w[o], mu[o], np.sqrt(var[o]), ll


def best_gmm(x, kmax=3):
    """The mixture with the lowest BIC among K = 1..kmax: (K, weights, means, sds, {K: BIC})."""
    x = np.asarray(x, dtype=np.float64)
    bics, fits = {}, {}
    for k in range(1, kmax + 1):
        if len(x) < 10 * k:
            break
        w, mu, sd, ll = gmm1d(x, k)
        bics[k] = -2 * ll + (3 * k - 1) * math.log(len(x))
        fits[k] = (w, mu, sd)
    if not bics:
        return 0, np.zeros(0), np.zeros(0), np.zeros(0), {}
    k = min(bics, key=bics.get)
    return (k, *fits[k], bics)


def bimodality_coefficient(x):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 4:
        return NAN
    m = x - x.mean()
    s2 = (m ** 2).mean()
    if s2 <= 0:
        return NAN
    g = (m ** 3).mean() / s2 ** 1.5
    k = (m ** 4).mean() / s2 ** 2 - 3.0
    return float((g * g + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def _med(v):
    v = np.asarray([x for x in v if not np.isnan(x)], dtype=np.float64)
    return float(np.median(v)) if len(v) else NAN


def _q(v, q):
    v = np.asarray([x for x in v if not np.isnan(x)], dtype=np.float64)
    return float(np.quantile(v, q)) if len(v) else NAN


def _f(v, nd=2):
    return "   nan" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


# ----------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------
SITUATIONS = [
    ("side", "side of the image the lane is on (a left lane runs up and to the right)", "cat",
     ["left", "right"]),
    ("ego_rank", "ego rank: 1 = the lane next to the ego vehicle on its side (smallest angle from vertical)",
     [(1, 2, "1"), (2, 3, "2"), (3, math.inf, ">=3")], None),
    ("entry", "where the near end is: the image bottom, an image side, or inside the image", "cat",
     ["bottom", "side", "inside"]),
    ("far_height", "far-end height (y of the far end / image height; small = reaches the horizon)",
     [(0, .4, "<0.4"), (.4, .5, "0.4-0.5"), (.5, .6, "0.5-0.6"), (.6, math.inf, ">=0.6")], None),
    ("slant", "slant: sum|dx| / sum|dy| along the lane, network px (1 = 45 deg)",
     [(0, 1, "<1"), (1, 2, "1-2"), (2, 4, "2-4"), (4, math.inf, ">4")], None),
    ("extent", "vertical extent inside the crop / crop height",
     [(0, .2, "<0.2"), (.2, .4, "0.2-0.4"), (.4, .7, "0.4-0.7"), (.7, math.inf, ">=0.7")], None),
    ("resolution", "original image size", "cat", None),
    ("lanes", "GT lanes in the image", [(1, 4, "1-3"), (4, 7, "4-6"), (7, 10, "7-9"), (10, math.inf, ">=10")],
     None),
]


def sit_label(spec, v):
    if spec == "cat":
        return str(v)
    v = float(v) if v is not None else NAN
    if math.isnan(v):
        return "?"
    for lo, hi, lab in spec:
        if lo <= v < hi:
            return lab
    return spec[-1][2] if v >= spec[-1][0] else spec[0][2]


def report(lanes, say):
    by = {g: [ln for ln in lanes if ln["group"] == g] for g in GROUPS}
    groups = [g for g in GROUPS if by[g]]
    cols = list(range(0, len(U), 2))               # u = 0, 0.1, .., 1

    say("A. lateral offset along the lane: median |offset|, eval px (2.5 = half the metric's lane width); "
        "u = 0 near (bottom) end .. 1 far end")
    say(f"  {'group':14s}{'n':>7s} " + "".join(f"{U[k]:>7.1f}" for k in cols))
    for g in groups:
        P = np.stack([ln["profile"] for ln in by[g]])
        say(f"  {g:14s}{len(by[g]):7d} " + "".join(f"{_f(_med(np.abs(P[:, k]))):>7s}" for k in cols))
    say("  90th percentile of |offset|:")
    for g in groups:
        P = np.stack([ln["profile"] for ln in by[g]])
        say(f"  {g:14s}{'':7s} " + "".join(f"{_f(_q(np.abs(P[:, k]), 0.9)):>7s}" for k in cols))
    say("  share of the GT arc covered by the prediction (offsets are measured only there): " +
        ", ".join(f"{g} {_f(_med([ln['coverage'] for ln in by[g]]))}" for g in groups))
    say("")

    say("B. where each lane's largest offset is, and its profile fitted as a + b (1 - u)")
    say("   a = offset at the far end (shift), b = what grows toward the near end (rotation about the far end)")
    say(f"   even = |offset| varies by less than {EVEN_PX:g} eval px along the lane (no location); |b|>|a| among "
        f"the lanes with max(|a|, |b|) >= {SHAPE_MIN_PX:g} eval px")
    say(f"  {'group':14s}{'near%':>7s}{'mid%':>7s}{'far%':>7s}{'even%':>7s}{'|a|':>8s}{'|b|':>8s}{'|b|>|a|%':>10s}"
        f"{'residual':>10s}")
    for g in groups:
        L = [ln for ln in by[g] if ln["max_third"]]
        if not L:
            continue
        thirds = [100 * np.mean([ln["max_third"] == t for ln in L]) for t in ("near", "mid", "far", "even")]
        a = [abs(ln["shift"]) for ln in L]
        b = [abs(ln["rot"]) for ln in L]
        S = [ln for ln in L if max(abs(ln["shift"]), abs(ln["rot"])) >= SHAPE_MIN_PX]
        rot = 100 * np.mean([abs(ln["rot"]) > abs(ln["shift"]) for ln in S]) if S else NAN
        say(f"  {g:14s}" + "".join(f"{t:7.1f}" for t in thirds) +
            f"{_f(_med(a)):>8s}{_f(_med(b)):>8s}{_f(rot, 1):>10s}{_f(_med([ln['fit_res'] for ln in L])):>10s}")
    say("")

    say("C. signed outward offset per third (+ = away from the ego vehicle), eval px: mean / median / share > 0")
    say(f"  {'group':14s}" + "".join(f"{t:>24s}" for t, _ in THIRDS))
    for g in groups:
        cells = []
        for t, _ in THIRDS:
            v = np.array([ln[f"out_{t}"] for ln in by[g] if not np.isnan(ln[f"out_{t}"])])
            cells.append(f"{_f(v.mean() if len(v) else NAN):>8s}{_f(_med(v)):>8s}"
                         f"{_f(100 * (v > 0).mean() if len(v) else NAN, 1):>8s}")
        say(f"  {g:14s}" + "".join(cells))
    say("")

    say(f"D. is the signed outward offset multimodal? one value per lane and third (its mean in the third); "
        f"bimodality coefficient (> {BC_BIMODAL} suggests two modes); 1-D Gaussian mixture with the best BIC "
        f"(K <= 3, offsets within +-{GMM_CLIP:g} eval px)")
    gmm_out = {}
    for g in groups:
        if g == "tight":
            continue
        for t, _ in THIRDS:
            v = np.array([ln[f"out_{t}"] for ln in by[g] if not np.isnan(ln[f"out_{t}"])])
            inside = v[np.abs(v) <= GMM_CLIP]
            if len(inside) < 20:
                continue
            k, w, mu, sd, bics = best_gmm(inside)
            bc = bimodality_coefficient(inside)
            comps = ", ".join(f"{m:+.2f} (sd {s:.2f}, {100 * ww:.0f}%)" for ww, m, s in zip(w, mu, sd))
            say(f"  {g:13s} {t:4s} n {len(inside):6d} (+{len(v) - len(inside)} beyond)  median {_med(inside):+.2f}"
                f"  BC {_f(bc, 3)}  K {k}: {comps}")
            gmm_out[f"{g}/{t}"] = dict(n=int(len(inside)), beyond=int(len(v) - len(inside)), bc=bc, k=k,
                                       weights=w.tolist(), means=mu.tolist(), sds=sd.tolist(),
                                       bic={str(kk): vv for kk, vv in bics.items()})
    say("")

    say("E. the near-third offset against the gap to the neighbouring GT lane on that side (lanes with a "
        "neighbour there)")
    say(f"  {'group':14s}{'n':>7s}{'>25%':>8s}{'>50%':>8s}{'median ratio':>14s}")
    for g in groups:
        r = np.array([ln["nb_ratio"] for ln in by[g] if not np.isnan(ln["nb_ratio"])])
        if len(r):
            say(f"  {g:14s}{len(r):7d}{100 * (r > .25).mean():8.1f}{100 * (r > .5).mean():8.1f}"
                f"{_f(np.median(r), 3):>14s}")
    say("")

    say("F. situations: recall@50 / @75, miss reasons (points of the bin's recall), and for the loose and "
        "mislocalized lanes the median rms offset in the near / far third (eval px) and the share whose largest "
        "offset is in the near third")
    n_all = len(lanes)
    for key, title, spec, order in SITUATIONS:
        bins = {}
        for ln in lanes:
            bins.setdefault(sit_label(spec, ln.get(key)), []).append(ln)
        labels = order or ([lab for _, _, lab in spec] if spec != "cat" else sorted(bins, key=lambda b: -len(bins[b])))
        labels = [b for b in labels if b in bins] + [b for b in bins if b not in labels]
        say(f"  by {title}")
        say(f"  {'bin':>10s}{'GT%':>7s}{'R@50':>7s}{'R@75':>7s} |{'absent':>7s}{'misloc':>7s}{'low_sc':>7s}"
            f"{'taken':>7s} |{'near':>7s}{'far':>7s}{'max@near%':>10s}{'n':>7s}")
        for b in labels:
            L = bins[b]
            n = len(L)
            r50 = 100 * np.mean([ln["iou"] > eb.HIT for ln in L])
            r75 = 100 * np.mean([ln["iou"] > eb.TIGHT for ln in L])
            rs = [100 * np.mean([ln["reason"] == r for ln in L]) for r in ("absent", "mislocalized", "low_score",
                                                                            "taken")]
            M = [ln for ln in L if ln["group"] in ("loose", "mislocalized")]
            near = _med([ln["rms_near"] for ln in M])
            far = _med([ln["rms_far"] for ln in M])
            mn = 100 * np.mean([ln["max_third"] == "near" for ln in M if ln["max_third"]]) \
                if any(ln["max_third"] for ln in M) else NAN
            say(f"  {b:>10s}{100 * n / n_all:7.2f}{r50:7.2f}{r75:7.2f} |" + "".join(f"{v:7.2f}" for v in rs) +
                f" |{_f(near):>7s}{_f(far):>7s}{_f(mn, 1):>10s}{len(M):7d}")
        say("")
    return gmm_out


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------
COLORS = {"tight": "#2a9d8f", "loose": "#e9c46a", "low_score": "#8ab17d", "mislocalized": "#e76f51",
          "suppressed": "#6d6875"}


def plots(lanes, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as err:                         # pragma: no cover
        print(f"no plots ({err})")
        return []
    os.makedirs(out_dir, exist_ok=True)
    by = {g: [ln for ln in lanes if ln["group"] == g] for g in GROUPS}
    groups = [g for g in GROUPS if by[g]]
    made = []

    fig, ax = plt.subplots(figsize=(6, 4))
    for g in groups:
        P = np.abs(np.stack([ln["profile"] for ln in by[g]]))
        med = np.array([_med(P[:, k]) for k in range(len(U))])
        lo = np.array([_q(P[:, k], .25) for k in range(len(U))])
        hi = np.array([_q(P[:, k], .75) for k in range(len(U))])
        ax.plot(U, med, color=COLORS[g], label=f"{g} ({len(by[g])})")
        ax.fill_between(U, lo, hi, color=COLORS[g], alpha=0.15, lw=0)
    ax.axhline(HALF_WIDTH, color="grey", ls=":", lw=1)
    ax.set_xlabel("position along the GT lane (0 = near end, 1 = far end)")
    ax.set_ylabel("|lateral offset|, eval px (median, IQR)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(osp.join(out_dir, "profile.png"), dpi=150)
    plt.close(fig)
    made.append("profile.png")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    bins = np.linspace(-GMM_CLIP, GMM_CLIP, 121)
    for ax, (t, _) in zip(axes, THIRDS):
        for g in ("tight", "loose", "mislocalized"):
            v = np.array([ln[f"out_{t}"] for ln in by.get(g, []) if not np.isnan(ln[f"out_{t}"])])
            if len(v):
                ax.hist(np.clip(v, -GMM_CLIP, GMM_CLIP), bins=bins, density=True, histtype="step", lw=1.3,
                        color=COLORS[g], label=g)
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_title(f"{t} third")
        ax.set_xlabel("signed outward offset, eval px (+ = away from ego)")
    axes[0].set_ylabel("density (one value per lane)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(osp.join(out_dir, "signed_hist.png"), dpi=150)
    plt.close(fig)
    made.append("signed_hist.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    for g in ("tight", "loose", "mislocalized"):
        r = np.array([ln["nb_ratio"] for ln in by.get(g, []) if not np.isnan(ln["nb_ratio"])])
        if len(r):
            ax.hist(np.clip(r, 0, 1.5), bins=np.linspace(0, 1.5, 61), density=True, histtype="step", lw=1.3,
                    color=COLORS[g], label=f"{g} ({len(r)})")
    ax.axvline(0.5, color="grey", ls=":", lw=1)
    ax.set_xlabel("near-third offset / gap to the neighbouring GT lane on that side")
    ax.set_ylabel("density")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(osp.join(out_dir, "neighbour_ratio.png"), dpi=150)
    plt.close(fig)
    made.append("neighbour_ratio.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    spec = dict((k, s) for k, _, s, _ in SITUATIONS)["slant"]
    M = [ln for ln in lanes if ln["group"] in ("loose", "mislocalized")]
    cmap = plt.get_cmap("viridis")
    for i, (_, _, lab) in enumerate(spec):
        L = [ln for ln in M if sit_label(spec, ln["slant"]) == lab]
        if not L:
            continue
        P = np.abs(np.stack([ln["profile"] for ln in L]))
        ax.plot(U, [_med(P[:, k]) for k in range(len(U))], color=cmap(i / max(1, len(spec) - 1)),
                label=f"slant {lab} ({len(L)})")
    ax.axhline(HALF_WIDTH, color="grey", ls=":", lw=1)
    ax.set_xlabel("position along the GT lane (0 = near end, 1 = far end)")
    ax.set_ylabel("median |lateral offset|, eval px")
    ax.set_title("loose hits + mislocalized lanes", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(osp.join(out_dir, "profile_by_slant.png"), dpi=150)
    plt.close(fig)
    made.append("profile_by_slant.png")

    fig, ax = plt.subplots(figsize=(5, 5))
    rng = np.random.default_rng(0)
    for g in ("loose", "mislocalized"):
        L = [ln for ln in by.get(g, []) if not np.isnan(ln["shift"])]
        if len(L) > 4000:
            L = [L[i] for i in rng.choice(len(L), 4000, replace=False)]
        if L:
            ax.scatter([ln["shift"] * ln["out_sign"] for ln in L], [ln["rot"] * ln["out_sign"] for ln in L],
                       s=3, alpha=0.3, color=COLORS[g], label=g)
    lim = 3 * GMM_CLIP / 2
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color="grey", lw=0.6)
    ax.axvline(0, color="grey", lw=0.6)
    ax.set_xlabel("a: outward offset at the far end (shift), eval px")
    ax.set_ylabel("b: extra outward offset at the near end (rotation), eval px")
    ax.legend(frameon=False, fontsize=8, markerscale=4)
    fig.tight_layout()
    fig.savefig(osp.join(out_dir, "shape.png"), dpi=150)
    plt.close(fig)
    made.append("shape.png")

    keys = ["ego_rank", "entry", "slant", "far_height"]
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.6), sharey=True)
    reasons = ["mislocalized", "low_score", "absent", "taken"]
    rcol = {"mislocalized": COLORS["mislocalized"], "low_score": COLORS["low_score"], "absent": "#264653",
            "taken": "#f4a261"}
    sdict = {k: (s, o) for k, _, s, o in SITUATIONS}
    for ax, key in zip(axes, keys):
        spec, order = sdict[key]
        bins = {}
        for ln in lanes:
            bins.setdefault(sit_label(spec, ln.get(key)), []).append(ln)
        labels = order or ([lab for _, _, lab in spec] if spec != "cat" else sorted(bins))
        labels = [b for b in labels if b in bins]
        bottom = np.zeros(len(labels))
        for r in reasons:
            v = np.array([100 * np.mean([ln["reason"] == r for ln in bins[b]]) for b in labels])
            ax.bar(labels, v, bottom=bottom, color=rcol[r], label=r)
            bottom += v
        ax.set_title(key, fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("missed GT lanes, % of the bin")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(osp.join(out_dir, "situations.png"), dpi=150)
    plt.close(fig)
    made.append("situations.png")
    return made


# ----------------------------------------------------------------------------
# outputs
# ----------------------------------------------------------------------------
CSV_FIELDS = ["image", "gt", "reason", "group", "iou", "score", "side", "ego_rank", "entry", "far_height",
              "angle_deg", "slant", "extent", "bend", "nn_dist", "fork", "lanes", "resolution", "above_crop",
              "coverage", "rms_near", "rms_mid", "rms_far", "out_near", "out_mid", "out_far", "max_abs", "u_max",
              "max_third", "shift", "rot", "fit_res", "nb_ratio", "out_sign"]


def write_outputs(lanes, out_dir):
    with open(osp.join(out_dir, "lanes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_FIELDS + [f"d{k:02d}" for k in range(len(U))])
        for ln in lanes:
            w.writerow([ln.get(k, "") for k in CSV_FIELDS] +
                       ["" if np.isnan(v) else f"{v:.3f}" for v in ln["profile"]])
    np.savez_compressed(
        osp.join(out_dir, "profiles.npz"), u=U,
        profile=np.stack([ln["profile"] for ln in lanes]) if lanes else np.zeros((0, len(U))),
        gap_right=np.stack([ln["gap_r"] for ln in lanes]) if lanes else np.zeros((0, len(U))),
        gap_left=np.stack([ln["gap_l"] for ln in lanes]) if lanes else np.zeros((0, len(U))),
        out_sign=np.array([ln["out_sign"] for ln in lanes]),
        group=np.array([ln["group"] for ln in lanes]), reason=np.array([ln["reason"] for ln in lanes]),
        iou=np.array([ln["iou"] for ln in lanes]), slant=np.array([ln["slant"] for ln in lanes], dtype=float),
        extent=np.array([ln["extent"] for ln in lanes], dtype=float),
        side=np.array([ln["side"] for ln in lanes]), ego_rank=np.array([ln["ego_rank"] for ln in lanes]),
        entry=np.array([ln["entry"] for ln in lanes]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("--load-dump", required=True, help="curvelanes_error_breakdown.py --save-dump output")
    ap.add_argument("--out-dir", default=None, help="default: work_dirs/lane_deviation/<config name>")
    ap.add_argument("--mode", choices=["nms", "free"], default=None, help="default: the config's use_nms")
    ap.add_argument("--thr", type=float, default=None, help="default: best F1@50 of the sweep")
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--max-images", type=int, default=None, help="quick look only")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)

    from mmengine.config import Config
    cfg = Config.fromfile(args.config, import_custom_modules=False)
    with open(args.load_dump, "rb") as f:
        dump = pickle.load(f)
    records, meta = dump["records"], dump["meta"]
    if args.max_images is not None:
        records = records[:args.max_images]
    decoder = eb.make_decoder(meta)
    tc = meta["test_cfg"]
    mode = args.mode or ("nms" if bool(tc.get("use_nms", True)) else "free")
    nms_thres, top_k = float(tc["nms_thres"]), int(tc["nms_topk"])
    grid = sorted(set(np.round(np.arange(0.05, 0.951, 0.05), 2).tolist()) | {float(tc["conf_threshold"])} |
                  ({args.thr} if args.thr is not None else set()))
    st = eb.settings(cfg, meta, None)
    eb_state = dict(st=st, decoder=decoder, nms_thres=nms_thres, top_k=top_k, thresholds=grid)
    ctx = dict(top_k=top_k, nms_thres=nms_thres, n_strips=meta["n_strips"], img_w=meta["img_w"])
    jobs = args.jobs or max(1, (os.cpu_count() or 2) - 1)
    state = dict(st=st, decoder=decoder)
    tic = time.time()
    if jobs == 1:
        _init(state, eb_state)
        geos = [geometry_image(r) for r in records]
    else:
        with mp.get_context("fork").Pool(jobs, initializer=_init, initargs=(state, eb_state)) as pool:
            geos = list(pool.imap(geometry_image, records, chunksize=32))
    print(f"analysed {len(geos)} images in {time.time() - tic:.0f} s", flush=True)
    sweep = eb.sweep_table([g["c"] for g in geos], grid)
    best = max(sweep[mode], key=lambda r: (r["F1_50"], -r["thr"]))
    thr = args.thr if args.thr is not None else best["thr"]

    lanes, counts = [], []
    for geo, rec in zip(geos, records):
        rows, _, cn = eb.evaluate_image(geo["c"], rec, thr, mode, ctx)
        lanes += assemble(rows, geo, rec)
        counts.append(cn)
    G = sum(c["gt"] for c in counts)
    tp50, tp75, nout = (sum(c[k] for c in counts) for k in ("tp50", "tp75", "out"))
    p, r, f1 = eb.prf(tp50, nout, G)
    f75 = eb.prf(tp75, nout, G)[2]

    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say("=" * 100)
    say(f"Lateral deviation along the GT lanes  {time.strftime('%Y-%m-%d %H:%M:%S')}")
    say(f"  config: {args.config}")
    say(f"  dump: {args.load_dump} (checkpoint {meta.get('checkpoint')})")
    say(f"  images {len(records)}; GT lanes {G}; {'without' if mode == 'free' else 'with'} NMS at {thr:.2f}: "
        f"P {100 * p:.2f}  R {100 * r:.2f}  F1@50 {100 * f1:.2f}  F1@75 {100 * f75:.2f}  "
        f"({'given' if args.thr is not None else 'best F1@50 of the sweep'}; must equal "
        f"curvelanes_error_breakdown.py at this threshold)")
    say("  offsets: metric space (224 x 224, lane width 5 px), at 21 positions along the GT lane, only where the "
        "prediction covers it")
    say("  groups: " + ", ".join(f"{g} {sum(ln['group'] == g for ln in lanes)}" for g in GROUPS) +
        "; no own prediction: " + ", ".join(f"{x} {sum(ln['reason'] == x for ln in lanes)}"
                                            for x in ("absent", "taken", "capped")))
    say("")
    gmm = report(lanes, say)

    out_dir = args.out_dir or osp.join("work_dirs", "lane_deviation", osp.splitext(osp.basename(args.config))[0])
    os.makedirs(out_dir, exist_ok=True)
    with open(osp.join(out_dir, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(osp.join(out_dir, "summary.json"), "w") as f:
        json.dump(dict(config=args.config, dump=args.load_dump, mode=mode, thr=thr, P=p, R=r, F1_50=f1,
                       F1_75=f75, gmm=gmm), f, indent=1)
    write_outputs(lanes, out_dir)
    made = [] if args.no_plots else plots(lanes, osp.join(out_dir, "plots"))
    print(f"wrote {out_dir}/summary.txt, summary.json, lanes.csv, profiles.npz"
          + (f", plots/{{{','.join(made)}}}" if made else ""))
    return dict(lanes=lanes, thr=thr, P=p, R=r, F1_50=f1, F1_75=f75, gmm=gmm)


if __name__ == "__main__":
    main()
