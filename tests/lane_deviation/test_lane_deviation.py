"""CPU tests of tools/clrbezier/lane_deviation.py.

    python tests/lane_deviation/test_lane_deviation.py

Unit checks of the geometry and statistics, then an end-to-end run on a synthetic dump (2 CurveLanes-sized images,
GT .lines.txt files, predictions in the official row layout decoded by the replica head's own predictions_to_lanes)
whose lanes have known lateral offsets: an exact copy (tight), a rotation about the far end (loose), a constant
offset (mislocalized), a low-scored exact copy (low_score) and a lane with no prediction (absent). The tool's
operating point must equal curvelanes_error_breakdown.py's on the same dump."""
import contextlib
import io
import math
import os.path as osp
import pickle
import sys
import tempfile

import numpy as np

HERE = osp.dirname(osp.abspath(__file__))
REPO = osp.dirname(osp.dirname(HERE))
sys.path[:0] = [REPO, HERE, osp.join(REPO, "tools", "clrbezier")]

import lane_deviation as ld  # noqa: E402

CFG = osp.join(REPO, "configs", "clrbezier", "curvelanes", "flow_lane_curvelanes_r18.py")
ORI_H, ORI_W, OFFSET = 1440, 2560, 640
EX, EY = 224 / ORI_W, 224 / ORI_H                  # original px -> eval px
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


# ----------------------------------------------------------------------------
# unit checks
# ----------------------------------------------------------------------------
def poly(points):
    p = np.asarray(points, dtype=np.float64)
    return p, np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def unit_checks():
    # vertical GT lane, eval space; prediction leans 3 px to the right at the near end, meets the GT at the far end
    gt = np.stack([np.full(121, 100.0), np.linspace(220, 100, 121)], 1)
    pred = np.stack([np.linspace(103, 100, 50), np.linspace(220, 100, 50)], 1)
    want = 3.0 * (1 - ld.U)
    for order, g in (("bottom first", gt), ("top first", gt[::-1])):
        prof = ld.offset_profile(ld.lane_frame(poly(g)), pred)
        check(f"offset_profile: rotation about the far end, GT {order}", np.allclose(prof, want, atol=1e-6),
              f"max err {np.nanmax(np.abs(prof - want)):.2e}")
    half = pred[pred[:, 1] >= 160]                   # covers only the near half
    prof = ld.offset_profile(ld.lane_frame(poly(gt)), half)
    check("offset_profile: NaN where the prediction does not cover the GT arc",
          np.isnan(prof[ld.U > 0.55]).all() and not np.isnan(prof[ld.U < 0.49]).any())
    short = pred[(pred[:, 1] <= 218.5) & (pred[:, 1] >= 101.5)]   # ends 1.5 px short of both GT ends
    prof = ld.offset_profile(ld.lane_frame(poly(gt)), short)
    check("offset_profile: ends 1.5 px short still cover u = 0 and 1", not np.isnan(prof).any(),
          f"u=0 {prof[0]:.2f}, u=1 {prof[-1]:.2f}")

    ev = dict(eval_width=224, eval_height=224)
    left = poly([[60, 223], [100, 120]])             # up and to the right
    right = poly([[180, 223], [130, 120]])
    flat_left = poly([[0, 180], [100, 120]])
    inner = poly([[110, 150], [112, 100]])
    s = [ld.lane_side(ld.lane_frame(x), ev) for x in (left, right, flat_left, inner)]
    check("lane_side: sides", [v[0] for v in s] == ["left", "right", "left", "left"], str([v[0] for v in s]))
    check("lane_side: entries", [v[2] for v in s] == ["bottom", "bottom", "side", "inside"],
          str([v[2] for v in s]))
    check("lane_side: flat lane has the larger angle from vertical", s[2][1] > s[0][1] > 0)

    p = 1.0 + 2.0 * (1 - ld.U)
    st = ld.lane_stats(p, -1.0, np.full(len(ld.U), 10.0), np.full(len(ld.U), np.nan))
    check("lane_stats: a + b (1 - u) fit", abs(st["shift"] - 1) < 1e-9 and abs(st["rot"] - 2) < 1e-9
          and st["fit_res"] < 1e-9, f"a {st['shift']:.3f} b {st['rot']:.3f}")
    check("lane_stats: largest offset in the near third", st["max_third"] == "near" and st["u_max"] == 0.0)
    check("lane_stats: outward sign (left lane: right offset = inward)", st["out_near"] < 0 < st["rms_near"])
    check("lane_stats: neighbour ratio = 3 / 10", abs(st["nb_ratio"] - 0.3) < 1e-9, f"{st['nb_ratio']:.3f}")
    st2 = ld.lane_stats(np.full(len(ld.U), 2.2), 1.0, np.full(len(ld.U), np.nan), np.full(len(ld.U), np.nan))
    check("lane_stats: a constant offset has no location ('even')", st2["max_third"] == "even")

    a = poly(np.stack([np.full(50, 100.0), np.linspace(220, 100, 50)], 1))
    b = poly(np.stack([np.full(50, 110.0), np.linspace(220, 100, 50)], 1))
    c = poly(np.stack([np.full(50, 85.0), np.linspace(200, 120, 50)], 1))
    frames = [ld.lane_frame(x) for x in (a, b, c)]
    gr, gl = ld.neighbour_gaps(frames, 0)
    check("neighbour_gaps: right neighbour 10 px everywhere", np.allclose(gr, 10.0))
    tol = max(ld.END_TOL_PX, ld.END_TOL_FRAC * 120)
    m = (ld.U * 120 >= 20 - tol) & (ld.U * 120 <= 100 + tol)
    check("neighbour_gaps: left neighbour 15 px where it overlaps, NaN elsewhere",
          np.allclose(gl[m], 15.0) and np.isnan(gl[~m]).all())

    rng = np.random.default_rng(0)
    bi = np.concatenate([rng.normal(-3, .5, 600), rng.normal(3, .5, 400)])
    uni = rng.normal(0.5, 1.0, 1000)
    k, w, mu, sd, _ = ld.best_gmm(bi)
    check("best_gmm: two modes found", k == 2 and np.allclose(mu, [-3, 3], atol=0.1) and
          np.allclose(w, [.6, .4], atol=0.03), f"K {k} means {np.round(mu, 2)} w {np.round(w, 2)}")
    k1 = ld.best_gmm(uni)[0]
    check("best_gmm: one mode for a normal sample", k1 == 1, f"K {k1}")
    bc_bi, bc_uni = ld.bimodality_coefficient(bi), ld.bimodality_coefficient(uni)
    check("bimodality coefficient: bimodal > 0.555 > normal", bc_bi > ld.BC_BIMODAL > bc_uni,
          f"{bc_bi:.3f} / {bc_uni:.3f}")


# ----------------------------------------------------------------------------
# end to end on a synthetic dump
# ----------------------------------------------------------------------------
N_ROWS = 72
PRIOR_YS = np.linspace(1, 0, N_ROWS)


def line(x0, y0, x1, y1, n=6):
    return [(float(x), float(y)) for x, y in zip(np.linspace(x0, x1, n), np.linspace(y0, y1, n))]


def eval_normal_x(lane):
    """x component of the right normal (near -> far) of a straight GT lane, in eval space."""
    (x0, y0), (x1, y1) = lane[0], lane[-1]
    t = np.array([(x1 - x0) * EX, (y1 - y0) * EY])
    t /= np.linalg.norm(t)
    return -t[1]


def row_of(pts):
    """Official row layout [cls0, cls1, start_y, start_x, theta, length, xs(72)] of a polyline in original px
    (bottom first, y decreasing)."""
    p = np.asarray(pts, dtype=np.float64)
    yn = (p[:, 1] - OFFSET) / (ORI_H - OFFSET)
    xn = p[:, 0] / ORI_W
    o = np.argsort(yn)
    rows = np.nonzero((PRIOR_YS <= yn.max() + 1e-9) & (PRIOR_YS >= yn.min() - 1e-9))[0]
    xs = np.full(N_ROWS, -1.0)
    xs[rows] = np.interp(PRIOR_YS[rows], yn[o], xn[o])
    first, last = int(rows[0]), int(rows[-1])
    head = [0.0, 0.0, 1 - first / (N_ROWS - 1), xs[first], 0.0, (last - first + 1) / (N_ROWS - 1)]
    return np.concatenate([head, xs]).astype(np.float32)


def shifted(lane, near_px, far_px):
    """The lane with each point moved in x by near_px at the near end, far_px at the far end (linear)."""
    n = len(lane)
    return [(x + near_px + (far_px - near_px) * i / (n - 1), y) for i, (x, y) in enumerate(lane)]


def make_dump(root):
    A = line(900, 1439, 1180, 700)          # left lane
    B = line(1700, 1439, 1400, 700)         # right lane
    D = line(300, 1300, 1000, 760)          # flat left lane, enters from... inside; no prediction
    C = line(1100, 1439, 1250, 700)
    E = line(1900, 1439, 1500, 720)
    want = {}
    # B: rotation about the far end, 2.4 eval px at the near end (loose); E: constant 2.2 eval px (mislocalized)
    b_px = 2.4 / eval_normal_x(B) / EX
    e_px = 2.2 / eval_normal_x(E) / EX
    want["B"] = 2.4 * (1 - ld.U)
    want["E"] = np.full(len(ld.U), 2.2)
    images = [("img0", [A, B, D], [(A, 0.95), (shifted(B, b_px, 0.0), 0.90)]),
              ("img1", [C, E], [(C, 0.20), (shifted(E, e_px, e_px), 0.85)])]
    records = []
    for name, gts, preds in images:
        with open(osp.join(root, name + ".lines.txt"), "w") as f:
            for g in gts:
                f.write(" ".join(f"{x:.3f} {y:.3f}" for x, y in g) + "\n")
        rows = np.stack([row_of(p) for p, _ in preds])
        score = np.array([s for _, s in preds], dtype=np.float32)
        o = np.argsort(-score, kind="stable")
        records.append(dict(filename=osp.join(root, name + ".jpg"), ori_hw=(ORI_H, ORI_W), offset=OFFSET,
                            idx=o.astype(np.int64), rows=rows[o], score=score[o], n_above=len(o), trunc=None))
    tc = dict(conf_threshold=0.5, use_nms=False, as_lanes=True, extend_bottom=True, nms_thres=15, nms_topk=16,
              ori_img_w=1, ori_img_h=1, cut_height=0)
    meta = dict(img_w=800, img_h=320, n_strips=N_ROWS - 1, prior_ys=PRIOR_YS.astype(np.float32), test_cfg=tc,
                decode_cls="fake_head:FakeHead", head_cls="fake_head:FakeHead", checkpoint="synthetic",
                config=CFG, split="test", floor=0.0, max_per_image=64, verify={"checked": 0})
    path = osp.join(root, "dump.pkl")
    with open(path, "wb") as f:
        pickle.dump(dict(records=records, meta=meta), f)
    return path, want


def end_to_end():
    with tempfile.TemporaryDirectory() as root:
        dump, want = make_dump(root)
        out = osp.join(root, "out")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = ld.main([CFG, "--load-dump", dump, "--out-dir", out, "--thr", "0.5", "--jobs", "1"])
        lanes = {(ln["image"].split("/")[-1], ln["gt"]): ln for ln in res["lanes"]}
        got = {k: lanes[k]["group"] or lanes[k]["reason"] for k in lanes}
        exp = {("img0.jpg", 0): "tight", ("img0.jpg", 1): "loose", ("img0.jpg", 2): "absent",
               ("img1.jpg", 0): "low_score", ("img1.jpg", 1): "mislocalized"}
        check("end to end: groups / reasons", got == exp, str({k[0][3] + str(k[1]): v for k, v in got.items()}))
        pb = lanes[("img0.jpg", 1)]["profile"]
        pe = lanes[("img1.jpg", 1)]["profile"]
        pa = lanes[("img0.jpg", 0)]["profile"]
        check("end to end: profiles cover the GT ends (u = 0 and 1)",
              not np.isnan([pa[0], pa[-1], pb[0], pb[-1], pe[0], pe[-1]]).any(), f"B ends {pb[0]:.2f} {pb[-1]:.2f}")
        check("end to end: rotation profile (loose lane)", np.nanmax(np.abs(pb - want["B"])) < 0.15,
              f"near {pb[0]:.2f} (want 2.40), far {pb[-1]:.2f} (want 0)")
        check("end to end: constant offset profile (mislocalized lane)", np.nanmax(np.abs(pe - want["E"])) < 0.15,
              f"median {np.nanmedian(pe):.2f} (want 2.20)")
        check("end to end: exact copy has ~0 offset", np.nanmax(np.abs(pa)) < 0.15, f"max {np.nanmax(np.abs(pa)):.3f}")
        lb = lanes[("img0.jpg", 1)]
        check("end to end: right lane, outward = right; rotation dominates",
              lb["side"] == "right" and lb["out_near"] > 0 and abs(lb["rot"]) > abs(lb["shift"])
              and lb["max_third"] == "near", f"a {lb['shift']:.2f} b {lb['rot']:.2f}")
        check("end to end: ego ranks / entries",
              (lanes[("img0.jpg", 0)]["ego_rank"], lanes[("img0.jpg", 2)]["ego_rank"]) == (1, 2)
              and lanes[("img0.jpg", 0)]["entry"] == "bottom" and lanes[("img0.jpg", 2)]["entry"] == "inside")
        files = ["summary.txt", "summary.json", "lanes.csv", "profiles.npz"] + \
            [f"plots/{p}" for p in ("profile.png", "signed_hist.png", "neighbour_ratio.png", "profile_by_slant.png",
                                    "shape.png", "situations.png")]
        missing = [f for f in files if not osp.exists(osp.join(out, f))]
        check("end to end: outputs written", not missing, f"missing {missing}" if missing else "")
        z = np.load(osp.join(out, "profiles.npz"))
        check("end to end: profiles.npz rows = GT lanes", z["profile"].shape == (5, len(ld.U)))
        with open(osp.join(out, "lanes.csv")) as f:
            check("end to end: lanes.csv rows", sum(1 for _ in f) == 6)

        # the same operating point as curvelanes_error_breakdown.py
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            eb_res = ld.eb.main([CFG, "--load-dump", dump, "--out-dir", osp.join(root, "eb"), "--thr-free", "0.5",
                                 "--jobs", "1"])
        b = eb_res["summaries"]["free"]
        check("end to end: F1@50 / F1@75 equal the error breakdown's",
              math.isclose(b["F1_50"], res["F1_50"]) and math.isclose(b["F1_75"], res["F1_75"]),
              f"{100 * res['F1_50']:.2f} / {100 * b['F1_50']:.2f}")
        # default threshold path (best F1@50 of the sweep) and the parallel path
        with contextlib.redirect_stdout(io.StringIO()):
            res2 = ld.main([CFG, "--load-dump", dump, "--out-dir", osp.join(root, "out2"), "--jobs", "2",
                            "--no-plots"])
        check("end to end: sweep-chosen threshold and 2 workers run", res2["F1_50"] >= res["F1_50"] - 1e-12,
              f"thr {res2['thr']:.2f}, F1@50 {100 * res2['F1_50']:.2f}")
        print(open(osp.join(out, "summary.txt")).read())


if __name__ == "__main__":
    unit_checks()
    end_to_end()
    print(f"{sum(RESULTS)}/{len(RESULTS)} passed")
    sys.exit(0 if all(RESULTS) else 1)
