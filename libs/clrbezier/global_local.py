"""GlobalLocalFlowHead: a global flow proposes lanes, a local flow corrects each proposal's lateral position
(docs/global_local/global_local.md). The R-CNN pattern on flow matching: stage 1 finds where lanes are, stage 2 fixes
each proposal inside a strip around it.

Global stage = FlowLaneHead (flow_lane.py), unchanged: the GMM prior over control points, per-control-point noise
levels, the rolling 3-step sampler, its losses and logs. Its output curves are the proposals, its scores the final
scores (the local stage never scores).

Local stage (this file), per proposal k:
- Proposals in training (local_cfg.train_proposals). "sampler" (default): per batch the global stage's own test
  sampler is run without gradient (decoder dropout off, random prior noise, no guidance), so the local stage trains on
  the curves, scores and query embeddings it will get at test. "decoder": the last decoder layer's x1_hat in the
  batch's training states (cheaper, but those states are mostly not the test's: high-t queries already sit on the GT,
  start-pattern ones are far off, and the embedding carries the training time).
- Frame. M arc points p_j = C_k(s_j), s_j uniform in [0, 1] (curve parameter, bottom end first), unit normals n_j
  (the tangent turned 90 degrees), in px of the input. The proposal is detached: the local stage never moves the
  global one, it only reads it.
- State. One signed normal offset d_j per arc point (px): the lane is p_j + d_j n_j. The source is the proposal itself
  plus small noise, d0 ~ N(0, noise_px^2) in training (local_cfg.noise_px); at test d0 = sample_scale x that noise
  (0 = start exactly on the proposal). Target d*_j = the signed distance along n_j to the matched GT lane (below).
  Training state d_t = (1 - t) d0 + t d*, t ~ U(0, 1) per proposal (rectified flow in 1-D per arc point).
- Features. A strip of W samples across the lane at each arc point, centred on the current state:
  p_j + (d_j + o_w) n_j, o_w in [-strip_half_px, strip_half_px], bilinear from the encoded tokens of local_cfg.levels
  (0 = stride 8, the finest map). So the network sees the paint where it currently believes the lane is and
  around it, not the proposal's position. detach_tokens (default True): the strip reads the encoded tokens without
  gradient, so the local loss trains the local network only and the global stage (backbone, encoder, decoder) gets
  exactly the pair's gradients; False lets the local loss also train the backbone and the encoder.
- Network. One token per arc point: linear(strip) + arc-index embedding + position sine + time embedding + state
  d_t / strip_half_px + the plan condition c_k; num_layers transformer layers along the lane (the M tokens of one
  proposal; proposals are independent). Output: velocity v_j; d1_hat = d_t + (1 - t) strip_half_px v_j, clamped to
  +-max_offset_px (the last linear layer starts at zero, so an untrained local stage returns the proposal).
- Plan condition (guidance, design C). c_k = linear(global query embedding e_k) + linear(global score p_k); in
  training it is replaced by a learned null token with probability p_uncond per proposal, so the same network is
  also the unconditioned local model (strip paint only). At test, scale w > 0 runs both and uses
  d1 = d1(c) + w (d1(c) - d1(null)) (classifier-free guidance on the plan). w = 0 (default): one pass.
  detach_cond (default True): the condition reads e_k and p_k without gradient. With detach_cond and detach_tokens
  (both default) the local loss reaches no global parameter.
- Matching (geometric, not by score). For every proposal and GT lane, each arc point looks for the GT point on its
  normal line (|along the tangent| smallest, |across| <= max_offset_px); the arc point is covered when that point is
  within tol of the normal line. A proposal takes the GT lane with the smallest mean |d*| among those covering at
  least min_covered of its arc points; otherwise it gets no local target (no loss). Several proposals may take one
  GT lane (duplicates are the global stage's problem). Uncovered arc points inherit d* from the nearest covered one
  (only to build d_t); they enter the Bezier refit unsupervised, which the clamp bounds. max_offset_px should not
  exceed strip_half_px, so every target lies inside the strip of the first step (d = 0).
- Loss (lane level, no point-by-point term): the refined points are refitted as a cubic Bezier (least squares at
  the s_j), and the replica's Chamfer IoU (width e = loss_cfg.width_px) is taken between that curve on the covered
  parameter range [s_lo, s_hi] and the GT lane between the GT points the covered arc points found; loss_local =
  weight x mean(1 - CIoU) over proposals with a target.
- Test. Global sampler -> proposals -> local_cfg.steps Euler steps on d (d += (t_new - t) / (1 - t) (d1_hat - d)) ->
  Bezier refit -> the replica's output path (rows / points). test_local False: the global output alone (the same
  checkpoint gives both numbers).

Logs: loc_frac (share of proposals with a local target), loc_cover (share of GT lanes with at least one),
loc_ciou_in / loc_ciou_out (CIoU of the proposal / of the refined curve against the GT segment, same range),
loc_d_abs (mean |d*| px of the targets), loc_uncond (share of null-condition proposals), loc_clamp (share of arc
points whose d1_hat hit the clamp)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.registry import MODELS

from .bezierformer import _mlp, chamfer_iou
from .blrnet import curve_points
from .flow_lane import FlowLaneHead, bezier_fit, time_embed
from .foveal_lane import sine_embed

LOCAL_KEYS = {"arc_points", "strip_half_px", "strip_samples", "levels", "num_layers", "num_heads", "ffn_dim", "dropout",
              "steps", "noise_px", "sample_scale", "sample_seed", "max_offset_px", "min_covered", "cover_tol_px",
              "p_uncond", "scale", "detach_cond", "detach_tokens", "train_proposals", "loss_weight", "loss_points",
              "test_local"}


def bezier_tangents(cps, s):
    """Derivative of cubic Bezier curves cps [..., 4, 2] at s [M] -> [..., M, 2]."""
    s = s.to(cps.dtype)[:, None]
    b = torch.cat([3 * (1 - s) ** 2, 6 * (1 - s) * s, 3 * s ** 2], dim=-1)                 # [M, 3]
    d = cps[..., 1:, :] - cps[..., :-1, :]                                                  # [..., 3, 2]
    return torch.matmul(b.expand(*cps.shape[:-2], -1, -1), d)


def bezier_points_at(cps, s):
    """Cubic Bezier cps [K, 4, 2] at per-curve parameters s [K, P] -> [K, P, 2]."""
    s = s.to(cps.dtype)[..., None]
    b = torch.cat([(1 - s) ** 3, 3 * s * (1 - s) ** 2, 3 * s ** 2 * (1 - s), s ** 3], dim=-1)   # [K, P, 4]
    return torch.matmul(b, cps)


def lane_frame(cps_px, s):
    """Arc points [..., M, 2], unit tangents and unit normals (tangent turned +90 degrees) of curves cps_px (px)."""
    p = curve_points(cps_px, s)
    tan = bezier_tangents(cps_px, s)
    tan = tan / tan.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    nrm = torch.stack([-tan[..., 1], tan[..., 0]], dim=-1)
    return p, tan, nrm


def resample_polyline(pts, n):
    """Polyline pts [P, 2] -> n points uniform in arc length."""
    if pts.shape[0] == 1:
        return pts.expand(n, -1).clone()
    seg = (pts[1:] - pts[:-1]).norm(dim=-1)
    cum = torch.cat([seg.new_zeros(1), seg.cumsum(0)])
    total = float(cum[-1])
    if total <= 1e-6:
        return pts[:1].expand(n, -1).clone()
    q = torch.linspace(0.0, total, n, device=pts.device, dtype=pts.dtype)
    i = torch.searchsorted(cum, q).clamp(1, pts.shape[0] - 1)
    w = ((q - cum[i - 1]) / (cum[i] - cum[i - 1]).clamp_min(1e-9))[:, None]
    return pts[i - 1] + w * (pts[i] - pts[i - 1])


class LocalFlowNet(nn.Module):
    """The local velocity network: per-arc-point tokens, transformer along the lane, velocity per arc point."""

    def __init__(self, dim, arc_points, strip_samples, num_levels, num_layers, num_heads, ffn_dim, dropout):
        super().__init__()
        self.dim = dim
        self.strip = nn.Linear(strip_samples * num_levels * dim, dim)
        self.arc_embed = nn.Parameter(torch.zeros(arc_points, dim))
        self.pos = _mlp([dim, dim, dim])
        self.time = _mlp([dim, dim, dim])
        self.state = _mlp([1, dim, dim])
        self.cond_e = nn.Linear(dim, dim)
        self.cond_p = nn.Linear(1, dim)
        self.null = nn.Parameter(torch.zeros(dim))
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(dim, num_heads, ffn_dim, dropout, batch_first=True) for _ in range(num_layers)])
        self.out = _mlp([dim, dim, 1])
        nn.init.trunc_normal_(self.arc_embed, std=0.02)
        nn.init.normal_(self.null, std=0.02)
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def condition(self, embed, score, uncond):
        """c [K, D]: the plan (global embedding, score), or the null token where uncond [K] is True."""
        c = self.cond_e(embed) + self.cond_p(score[:, None])
        return torch.where(uncond[:, None], self.null[None].expand_as(c), c)

    def forward(self, strip, pos_xy, t, d_norm, cond):
        """strip [K, M, W*L*D], pos_xy [K, M, 2] (normalized), t [K], d_norm [K, M], cond [K, D] -> v [K, M]."""
        x = self.strip(strip) + self.arc_embed[None] + self.pos(sine_embed(pos_xy, self.dim))
        x = x + self.time(time_embed(t, self.dim))[:, None] + self.state(d_norm[..., None]) + cond[:, None]
        x = self.norm(x)
        for layer in self.layers:
            x = layer(x)
        return self.out(x).squeeze(-1).float()


@MODELS.register_module()
class GlobalLocalFlowHead(FlowLaneHead):
    """FlowLaneHead (global) + a local lateral flow per proposal (module docstring). local_cfg keys, all optional:
    arc_points (16), strip_half_px (24.0, px of the input), strip_samples (9), levels ((0,): encoded maps read by the
    strip, 0 = stride 8), num_layers (2), num_heads (4), ffn_dim (512), dropout (0.1), steps (2), noise_px (4.0),
    sample_scale (0.0), sample_seed (0), max_offset_px (32.0), min_covered (0.5), cover_tol_px (3.0), p_uncond (0.1),
    scale (0.0: CFG w on the plan at test), detach_cond (True), detach_tokens (True), train_proposals ("sampler" |
    "decoder"), loss_weight (1.0), loss_points (64), test_local (True)."""

    def __init__(self, local_cfg=None, **kwargs):
        lc = dict(local_cfg or {})
        if set(lc) - LOCAL_KEYS:
            raise ValueError(f"GlobalLocalFlowHead local_cfg: unknown keys {sorted(set(lc) - LOCAL_KEYS)}")
        super().__init__(**kwargs)
        self.arc_points = int(lc.get("arc_points", 16))
        self.strip_half = float(lc.get("strip_half_px", 32.0))
        self.strip_samples = int(lc.get("strip_samples", 11))
        self.levels = tuple(int(v) for v in lc.get("levels", (0,)))
        self.local_steps = int(lc.get("steps", 2))
        self.noise_px = float(lc.get("noise_px", 4.0))
        self.local_sample_scale = float(lc.get("sample_scale", 0.0))
        self.local_seed = int(lc.get("sample_seed", 0))
        self.max_offset = float(lc.get("max_offset_px", 32.0))
        self.min_covered = float(lc.get("min_covered", 0.5))
        self.cover_tol = float(lc.get("cover_tol_px", 3.0))
        self.p_uncond = float(lc.get("p_uncond", 0.1))
        self.local_scale = float(lc.get("scale", 0.0))
        self.detach_cond = bool(lc.get("detach_cond", True))
        self.detach_tokens = bool(lc.get("detach_tokens", True))
        self.train_proposals = str(lc.get("train_proposals", "sampler"))
        self.local_weight = float(lc.get("loss_weight", 1.0))
        self.loss_points = int(lc.get("loss_points", 64))
        self.test_local = bool(lc.get("test_local", True))
        num_maps = len(self.in_proj)
        if (self.arc_points < 4 or self.strip_samples < 1 or self.strip_half <= 0 or self.local_steps < 1
                or not self.levels or min(self.levels) < 0 or max(self.levels) >= num_maps
                or not 0.0 < self.min_covered <= 1.0 or not 0.0 <= self.p_uncond < 1.0 or self.max_offset <= 0
                or self.loss_points < 2 or self.noise_px < 0 or self.train_proposals not in ("sampler", "decoder")):
            raise ValueError("GlobalLocalFlowHead local_cfg: arc_points >= 4; strip_samples >= 1; strip_half_px > 0; "
                             f"steps >= 1; levels in [0, {num_maps}); 0 < min_covered <= 1; 0 <= p_uncond < 1; "
                             "max_offset_px > 0; loss_points >= 2; noise_px >= 0; train_proposals 'sampler' | "
                             "'decoder'")
        self.local = LocalFlowNet(self.dim, self.arc_points, self.strip_samples, len(self.levels),
                                  int(lc.get("num_layers", 2)), int(lc.get("num_heads", 4)),
                                  int(lc.get("ffn_dim", 512)), float(lc.get("dropout", 0.1)))
        self.register_buffer("s_arc", torch.linspace(0.0, 1.0, self.arc_points), persistent=False)
        self.register_buffer("o_strip", torch.linspace(-1.0, 1.0, self.strip_samples) * self.strip_half
                             if self.strip_samples > 1 else torch.zeros(1), persistent=False)

    # ------------------------------------------------------------------ local network pieces
    def strip_features(self, tokens, maps, frame, p, nrm, d):
        """Strip samples [B, N, M, W*L*D] at p + (d + o_w) n (p, nrm [B, N, M, 2] px, d [B, N, M] px)."""
        batch_size, num_q, num_m = p.shape[:3]
        q = p[..., None, :] + (d[..., None, None] + self.o_strip[:, None]) * nrm[..., None, :]   # [B, N, M, W, 2]
        feats = []
        for lvl in self.levels:
            mp = maps[lvl]
            dim = tokens.shape[-1]
            v = tokens[:, mp.start:mp.start + mp.n].transpose(1, 2).reshape(batch_size, dim, mp.h, mp.w)
            g = frame.grid(q.float(), mp.view).reshape(batch_size, -1, 1, 2)
            f = F.grid_sample(v, g.to(v.dtype), mode="bilinear", padding_mode="zeros", align_corners=False)
            feats.append(f[..., 0].transpose(1, 2).reshape(batch_size, num_q, num_m, self.strip_samples * dim))
        return torch.cat(feats, dim=-1)

    def local_velocity(self, tokens, maps, frame, p, nrm, d, t, cond):
        """d1_hat [B, N, M] px from the state d [B, N, M] at t [B, N] (cond [B, N, D])."""
        batch_size, num_q, num_m = d.shape
        strip = self.strip_features(tokens, maps, frame, p, nrm, d)
        pos = (p / p.new_tensor([self.img_w, self.img_h])).reshape(-1, num_m, 2)
        v = self.local(strip.reshape(batch_size * num_q, num_m, -1), pos, t.reshape(-1),
                       (d / self.strip_half).reshape(-1, num_m), cond.reshape(batch_size * num_q, -1))
        d1 = d + (1.0 - t)[..., None] * self.strip_half * v.view(batch_size, num_q, num_m)
        return d1.clamp(-self.max_offset, self.max_offset)

    def refit(self, p, nrm, d):
        """Control points (normalized) of the cubic Bezier least-squares fit to p + d n (px) at the s_j."""
        return bezier_fit((p + d[..., None] * nrm).double()).float() / self.px_scale

    # ------------------------------------------------------------------ targets
    @torch.no_grad()
    def local_targets(self, p, tan, nrm, gts):
        """Per image: d* [N, M] px, covered [N, M], gt index [N] (-1: no target), GT segments (list of [Q, 2] or None)
        and covered parameter ranges (s_lo, s_hi) [N, 2]."""
        out = []
        for b, g in enumerate(gts):
            num_q, num_m = p.shape[1:3]
            dstar = p.new_zeros(num_q, num_m)
            cov = torch.zeros(num_q, num_m, dtype=torch.bool, device=p.device)
            gidx = torch.full((num_q,), -1, dtype=torch.long, device=p.device)
            srange = p.new_zeros(num_q, 2)
            segs = [None] * num_q
            if g.shape[0]:
                rel = g[None, None] - p[b][:, :, None, None]                                   # [N, M, G, P, 2]
                along = (rel * tan[b][:, :, None, None]).sum(-1)
                across = (rel * nrm[b][:, :, None, None]).sum(-1)
                score = along.abs().masked_fill(across.abs() > self.max_offset, float("inf"))
                best, idx = score.min(-1)                                                      # [N, M, G]
                spacing = (g[:, 1:] - g[:, :-1]).norm(dim=-1).mean(-1)                         # [G]
                ok = best <= (self.cover_tol + 0.5 * spacing)[None, None]
                acr = across.gather(-1, idx[..., None]).squeeze(-1)                            # [N, M, G]
                frac = ok.float().mean(1)                                                      # [N, G]
                mean_abs = (acr.abs() * ok).sum(1) / ok.sum(1).clamp_min(1)
                mean_abs = mean_abs.masked_fill(frac < self.min_covered, float("inf"))
                cost, gsel = mean_abs.min(-1)
                for k in torch.nonzero(torch.isfinite(cost), as_tuple=False).squeeze(1).tolist():
                    gi = int(gsel[k])
                    c = ok[k, :, gi]
                    d = acr[k, :, gi]
                    js = torch.nonzero(c, as_tuple=False).squeeze(1)
                    near = js[(torch.arange(num_m, device=p.device)[:, None] - js[None]).abs().argmin(1)]
                    dstar[k] = d[near]                                                         # uncovered: nearest
                    cov[k] = c
                    gidx[k] = gi
                    srange[k] = torch.stack([self.s_arc[js[0]], self.s_arc[js[-1]]])
                    gi_pts = idx[k, c, gi]
                    lo, hi = int(gi_pts.min()), int(gi_pts.max())
                    segs[k] = g[gi, lo:hi + 1]
            out.append((dstar, cov, gidx, segs, srange))
        return out

    # ------------------------------------------------------------------ training
    @torch.no_grad()
    def sampler_proposals(self, tokens, maps, frame):
        """The global test sampler in a training step (no gradient, decoder dropout off, random prior noise, no
        guidance): (curves, logits, last strong query embeddings)."""
        batch_size = tokens.shape[0]
        x = self.prior.sample(batch_size, self.sample_scale)
        t = torch.zeros(batch_size, self.num_queries, 4, device=tokens.device)
        was = self.layers.training
        self.layers.eval()
        try:
            for j in range(1, self.steps + 1):
                logits, cps, emb = self._decode(x, t, tokens, maps, frame, return_embed=True)
                x, t = self.euler(x, t, self.schedule_t(j)[None, None].expand_as(t), cps[-1])
        finally:
            self.layers.train(was)
        return x, logits[-1], emb

    def loss(self, feats, batch_data_samples, *args, **kwargs):
        losses, ctx = self.global_loss(feats, batch_data_samples)
        tokens, maps, frame, gts = ctx["tokens"], ctx["maps"], ctx["frame"], ctx["gts"]
        if self.train_proposals == "sampler":
            cps, logit, emb = self.sampler_proposals(tokens.detach(), maps, frame)
        else:
            cps, logit, emb = ctx["cps"].detach(), ctx["logit"], ctx["embed"]
        if self.detach_tokens:
            tokens = tokens.detach()
        batch_size, num_q = cps.shape[:2]
        dev = cps.device
        p, tan, nrm = lane_frame(self._px(cps.float()), self.s_arc)
        tg = self.local_targets(p, tan, nrm, gts)
        dstar = torch.stack([x[0] for x in tg])
        gidx = torch.stack([x[2] for x in tg])
        srange = torch.stack([x[4] for x in tg])
        has = gidx >= 0
        t = torch.rand(batch_size, num_q, device=dev)
        d0 = torch.randn(batch_size, num_q, self.arc_points, device=dev) * self.noise_px
        d_t = (1.0 - t[..., None]) * d0 + t[..., None] * dstar
        if self.detach_cond:
            emb, logit = emb.detach(), logit.detach()
        uncond = torch.rand(batch_size, num_q, device=dev) < self.p_uncond
        cond = self.local.condition(emb.reshape(batch_size * num_q, -1).float(),
                                    logit.reshape(-1).sigmoid().float(), uncond.reshape(-1))
        d1 = self.local_velocity(tokens, maps, frame, p, nrm, d_t, t, cond.view(batch_size, num_q, -1))
        zero = sum(w.sum() for w in self.local.parameters()) * 0.0
        n_gt = sum(int(g.shape[0]) for g in gts)
        if bool(has.any()):
            bq = torch.nonzero(has, as_tuple=False)
            c_out = self.refit(p[has], nrm[has], d1[has])                                   # [K, 4, 2] normalized
            c_in = self.refit(p[has], nrm[has], torch.zeros_like(d1[has]))
            su = torch.linspace(0.0, 1.0, self.loss_points, device=dev)
            s = srange[has][:, :1] + (srange[has][:, 1:] - srange[has][:, :1]) * su[None]   # [K, P]
            seg = torch.stack([resample_polyline(tg[b][3][q], self.loss_points) for b, q in bq.tolist()])
            out_pts = self._px(bezier_points_at(c_out, s))
            ciou = chamfer_iou(out_pts.float(), seg.float(), self.width_px)
            with torch.no_grad():
                ciou_in = chamfer_iou(self._px(bezier_points_at(c_in, s)).float(), seg.float(), self.width_px)
            losses["loss_local"] = zero + self.local_weight * (1.0 - ciou).mean()
            covered_gt = sum(int(tg[b][2][tg[b][2] >= 0].unique().numel()) for b in range(batch_size))
            losses["loc_ciou_in"] = ciou_in.mean()
            losses["loc_ciou_out"] = ciou.detach().mean()
            losses["loc_d_abs"] = dstar[has].abs().mean()
            losses["loc_cover"] = cps.new_tensor(covered_gt / max(1, n_gt))
        else:
            losses["loss_local"] = zero
            for k in ("loc_ciou_in", "loc_ciou_out", "loc_d_abs", "loc_cover"):
                losses[k] = cps.new_tensor(0.0)
        losses["loc_frac"] = has.float().mean()
        losses["loc_clamp"] = (d1.detach().abs() >= self.max_offset - 1e-4).float().mean()
        losses["loc_uncond"] = uncond.float().mean()
        return losses

    # ------------------------------------------------------------------ test
    @torch.no_grad()
    def refine(self, ctx, cps, logit, scale=None, steps=None):
        """The local sampler on proposals cps [B, N, 4, 2] (normalized) -> refined control points."""
        tokens, maps, frame = ctx["tokens"], ctx["maps"], ctx["frame"]
        batch_size, num_q = cps.shape[:2]
        dev = cps.device
        p, _, nrm = lane_frame(self._px(cps.float()), self.s_arc)
        gen = torch.Generator(device=dev)
        gen.manual_seed(self.local_seed)
        d = torch.randn((1, num_q, self.arc_points), generator=gen, device=dev).expand(batch_size, -1, -1)
        d = d * self.noise_px * self.local_sample_scale
        w = self.local_scale if scale is None else float(scale)
        n_steps = self.local_steps if steps is None else int(steps)
        emb = ctx["embed"].reshape(batch_size * num_q, -1).float()
        score = logit.reshape(-1).sigmoid().float()
        no = torch.zeros(batch_size * num_q, dtype=torch.bool, device=dev)
        cond = self.local.condition(emb, score, no).view(batch_size, num_q, -1)
        null = self.local.condition(emb, score, ~no).view(batch_size, num_q, -1) if w > 0 else None
        t = torch.zeros(batch_size, num_q, device=dev)
        for j in range(1, n_steps + 1):
            t_new = torch.full_like(t, j / n_steps)                  # d stays within +-max_offset_px (clamped d1)
            d1 = self.local_velocity(tokens, maps, frame, p, nrm, d, t, cond)
            if w > 0:
                d1 = d1 + w * (d1 - self.local_velocity(tokens, maps, frame, p, nrm, d, t, null))
                d1 = d1.clamp(-self.max_offset, self.max_offset)
            d = d + ((t_new - t) / (1.0 - t).clamp_min(1e-6))[..., None] * (d1 - d)
            t = t_new
        return self.refit(p, nrm, d)

    @torch.no_grad()
    def sample(self, feats, scale=None, steps=None, weak=None, return_path=False, return_ctx=False,
               local=None):
        out = super().sample(feats, scale, steps, weak, return_path, return_ctx=True)
        use = self.test_local if local is None else bool(local)
        if use:
            out["proposals"] = out["cps"][-1]
            out["cps"] = [self.refine(out["ctx"], out["cps"][-1], out["logits"][-1])]
        if not return_ctx:
            out.pop("ctx")
        return out
