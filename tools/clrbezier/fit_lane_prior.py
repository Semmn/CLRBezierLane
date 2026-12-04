"""Fit FlowLaneHead's anchor-mixture prior (libs/clrbezier/flow_lane.py, flow_cfg.prior_file): a Gaussian mixture with
one component per query over the cubic Bezier control points of the training lanes (4 points, normalized x / (w - 1),
y / (h - 1), bottom end first; least-squares fit with the curve parameter = arc fraction, as the head fits its GT).

Usage (CPU, minutes; lanes from the config's train pipeline, augmentation included, as the head sees them):
    python tools/clrbezier/fit_lane_prior.py CONFIG [--images 20000] [--out PATH] [--seed 0] [--batch 32]
        [--workers 8] [--iters 200]
PATH defaults to the config's flow_cfg.prior_file. Prints, per component, its weight, mean bottom / top points and
largest std; then the coverage of the lanes (share within the 95% ellipsoid of their best component, chi2 with 8
degrees of freedom) for the fitted mixture and for the fan prior (the replica's fan of lines, std prior_sigma), and how
the mixture's main direction of variation splits between the near (0, 1) and far (2, 3) control points."""
import argparse
import os
import os.path as osp
import sys

import numpy as np

CHI2_8_95 = 15.507


def bezier_basis(t):
    t = np.asarray(t, dtype=np.float64)[:, None]
    return np.concatenate([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3], axis=1)


def fit_bezier(lanes_norm):
    """lanes_norm: [M, P, 2] arc-uniform, bottom first -> control points [M, 8] (least squares, as bezier_fit)."""
    p = lanes_norm.shape[1]
    b = bezier_basis(np.linspace(0.0, 1.0, p))
    m = np.linalg.solve(b.T @ b + 1e-6 * np.eye(4), b.T)
    return np.einsum("kp,mpd->mkd", m, lanes_norm).reshape(len(lanes_norm), 8)


def _logpdf(x, mu, cov):
    d = x.shape[1]
    chol = np.linalg.cholesky(cov)
    z = np.linalg.solve(chol, (x - mu).T)
    return -0.5 * (z * z).sum(0) - np.log(np.diag(chol)).sum() - 0.5 * d * np.log(2 * np.pi)


def fit_gmm(x, k, iters=200, reg=1e-5, seed=0, tol=1e-6):
    """EM for a k-component full-covariance Gaussian mixture, k-means++ start. Returns weights [k], means [k, d],
    covs [k, d, d], mean log-likelihood."""
    rng = np.random.default_rng(seed)
    n, d = x.shape
    centres = [x[rng.integers(n)]]
    for _ in range(k - 1):
        d2 = np.min([((x - c) ** 2).sum(1) for c in centres], axis=0)
        centres.append(x[rng.choice(n, p=d2 / d2.sum())])
    mu = np.array(centres)
    lab = np.argmin(((x[:, None] - mu[None]) ** 2).sum(-1), axis=1)
    resp = np.eye(k)[lab]
    prev = -np.inf
    for _ in range(iters):
        nk = resp.sum(0) + 1e-10
        w = nk / n
        mu = resp.T @ x / nk[:, None]
        cov = np.empty((k, d, d))
        for j in range(k):
            xc = x - mu[j]
            cov[j] = (resp[:, j, None] * xc).T @ xc / nk[j] + reg * np.eye(d)
        logp = np.stack([np.log(w[j]) + _logpdf(x, mu[j], cov[j]) for j in range(k)], axis=1)
        mx = logp.max(1, keepdims=True)
        lse = mx + np.log(np.exp(logp - mx).sum(1, keepdims=True))
        resp = np.exp(logp - lse)
        ll = float(lse.mean())
        if ll - prev < tol:
            break
        prev = ll
    return w, mu, cov, ll


def coverage(x, mu, cov):
    """Share of x within the 95% ellipsoid of its nearest (Mahalanobis) component."""
    m2 = []
    for j in range(len(mu)):
        z = np.linalg.solve(np.linalg.cholesky(cov[j]), (x - mu[j]).T)
        m2.append((z * z).sum(0))
    return float((np.min(m2, axis=0) <= CHI2_8_95).mean())


def fan_lines(num):
    """The replica's fan of initial lines (BezierFormerHead.fan_lines) [num, 8]."""
    xb = np.linspace(-0.25, 1.25, num)
    bottom = np.stack([xb, np.ones(num)], -1)
    top = np.stack([0.5 + 0.3 * (xb - 0.5), np.full(num, 0.35)], -1)
    t = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])[None, :, None]
    return (bottom[:, None] + t * (top - bottom)[:, None]).reshape(num, 8)


def report(x, w, mu, cov, sigma):
    order = np.argsort(mu[:, 0])
    print(f"{len(x)} lanes; {len(mu)} components (sorted by bottom x)")
    for j in order:
        sd = np.sqrt(np.linalg.eigvalsh(cov[j]).max())
        print(f"  w {w[j]:.3f}  bottom ({mu[j, 0]:.2f}, {mu[j, 1]:.2f})  top ({mu[j, 6]:.2f}, {mu[j, 7]:.2f})  "
              f"largest std {sd:.3f}")
    fan = fan_lines(len(mu))
    fan_cov = np.repeat((sigma ** 2 * np.eye(8))[None], len(mu), axis=0)
    print(f"coverage (95% ellipsoid of the best component): mixture {coverage(x, mu, cov):.3f}, "
          f"fan prior (std {sigma}) {coverage(x, fan, fan_cov):.3f}")
    near, aniso = [], []
    for j in range(len(mu)):
        ev, vec = np.linalg.eigh(cov[j])
        top = vec[:, -1]
        near.append(float((top[:4] ** 2).sum()))
        aniso.append(float(np.sqrt(ev[-1] / max(ev[0], 1e-12))))
    print(f"main direction of variation: share on the near control points (0, 1) median {np.median(near):.2f} "
          f"(0.5 = even); std ratio largest / smallest median {np.median(aniso):.1f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("--images", type=int, default=20000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--split", choices=["train"], default="train")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=200)
    args = ap.parse_args(argv)
    sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
    from mmengine.config import Config
    from polar_view_check import load_images
    cfg = Config.fromfile(args.config)
    head = cfg.model["bbox_head"]
    fc = dict(head.get("flow_cfg") or {})
    out = args.out or fc.get("prior_file")
    if not out:
        raise SystemExit("no --out and no flow_cfg.prior_file in the config")
    k = int(head.get("num_queries", 16))
    # the head's GT: lanes shorter than loss_cfg.min_gt_len_px dropped (load_images reads these from curve_cfg)
    lc = dict(head.get("loss_cfg") or {})
    head = dict(head, curve_cfg=dict(gt_points=48, min_gt_len_px=float(lc.get("min_gt_len_px", 8.0))))
    images, img_h = load_images(cfg, args, head)
    scale = np.array([head["img_w"] - 1.0, img_h - 1.0])
    lanes = [ln / scale for img in images for ln in img]
    x = fit_bezier(np.stack(lanes))
    for attempt in range(5):                             # a component with (almost) no lanes: start again
        w, mu, cov, ll = fit_gmm(x, k, iters=args.iters, seed=args.seed + attempt)
        if w.min() * len(x) >= 20:
            break
        print(f"seed {args.seed + attempt}: a component holds {w.min() * len(x):.1f} lanes; refitting", flush=True)
    else:
        raise SystemExit("every fit left a component with fewer than 20 lanes: use more --images")
    order = np.argsort(mu[:, 0])
    w, mu, cov = w[order], mu[order], cov[order]
    report(x, w, mu, cov, float(fc.get("prior_sigma", 0.05)))
    os.makedirs(osp.dirname(osp.abspath(out)), exist_ok=True)
    np.savez(out, weights=w, means=mu, covs=cov, loglik=ll, lanes=len(x))
    print(f"saved {out} (mean log-likelihood {ll:.2f})")


if __name__ == "__main__":
    main()
