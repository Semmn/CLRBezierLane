"""FlowLaneHead: lane detection as rectified flow on Bezier control points, on the BezierFormer replica
(docs/flow_lane/flow_lane.md; design notes https://claude.ai/artifact/MSnHQgAgoL1v1FTE9ciKjs, Ideas 1 + 2 + 3).

Everything outside the lane state is the replica's (bezierformer.py): backbone, 4-scale deformable encoder, the 6
decoder layers (self-attention + Bezier curve attention at 5 reference points + FFN, per-layer cls + dC heads, the
previous curve detached), the per-layer loss (focal + Chamfer IoU + length + endpoint) and the test path (72 official
rows or dense points). What changes is where the decoder starts and what it is told.

Idea 1, anchor-mixture prior. Query i owns component i of a Gaussian mixture over the 4 control points (8 numbers,
normalized, bottom end first) fitted to the training lanes (tools/clrbezier/fit_lane_prior.py; flow_cfg.prior_file);
x0_i ~ N(mu_i, (prior_scale)^2 Sigma_i). Without a file: mu = the replica's fan of straight lines, Sigma = sigma^2 I.
Per image, queries are paired with the GT lanes by Hungarian matching on the mean distance (px) of 20 index-paired
curve points of x0_i and of the GT lane's Bezier fit (the coupling): it sets each query's target y_i for building x_t
(an unpaired query has y_i = x0_i). flow_cfg.match "prediction" (default): the losses then match each layer's
predictions to the GT lanes as the replica does (loss_cfg.assign, SimOTA top-1 with the paper's cost), so the score
target is the one the test sees. "coupling": the fixed pairs are the targets (the score target then depends on the
random start; on the CPU overfit this left neighbouring queries with split, low scores).

Idea 2, per-control-point noise levels. Each control point c has its own time t_c in [0, 1]:
x_t^c = (1 - t_c) x0^c + t_c y^c. Training draws, per query, one of four patterns (flow_cfg.time_patterns): "start"
(all t = 0: the first sampling step's state, the hardest one), "shared" (one t ~ U(0, 1) ** t_power for all 4, plain
rectified flow), "independent" (t_c i.i.d.), "near_last" (the far control points 2, 3 nearly clean, t ~ U(far_min, 1)
and set to 1 with probability 0.5; control point 1 ~ U(0, t_far), control point 0 ~ U(0, t_1): the near field
resolved last, given the far part). The decoder starts from x_t (C_{-1} = x_t). flow_cfg.param "velocity" (default):
each layer's update is scaled by (1 - t_c), so the last layer's curve is x1_hat = x_t + (1 - t) v and a clean control
point stays put; "x1": the replica's free update (on the CPU overfit it moved nearly clean inputs away from the lane).
Every layer is supervised on x1_hat as the replica.
Rollout (flow_cfg.p_rollout, match "prediction" only): in that share of batches the training state is not built from
the GT but taken from the sampler itself: from x0, j ~ U{1 .. steps - 1} no-gradient sampler steps, t = the schedule's
after step j. Every query, paired or not, is then trained in the states the test puts it in (the interpolation alone
keeps unpaired queries at x0, and its noise levels rarely hit the schedule's).
The decoder is told each reference point's noise level tau(s) = sum_c B_c(s) t_c (Bernstein weights of the point's
curve parameter s): a sine embedding of tau through an MLP is added to the position encoding (zero-initialized last
layer), and a per-layer linear map of it adds a bias per head to that reference point's curve-attention logits
(zero-initialized), so attention can treat samples on settled and on uncertain geometry differently.
Sampling (test): x = x0 (flow_cfg.sample_scale x the prior noise; 0 = the component means; fixed seed), then
flow_cfg.steps Euler steps, per control point: x^c += (t_new^c - t^c) / (1 - t^c) (x1_hat^c - x^c); a control point at
t = 1 stays. Schedule "rolling": control point c reaches t = 1 at step finish_steps[c] (default (3, 3, 2, 2): far end
done at step 2, near end at step 3), t linear in the step before that; "shared": all reach 1 at the last step.

Idea 3, guidance from a weak branch. guide_cfg.weak trains weak branches into the same network (condition dropout):
"encoder_skip" (with probability p_encoder_skip a training batch reads the projected backbone tokens instead of the
encoder's: the autoguidance-style weak model, backbone-only features); "near_drop" (with probability p_near_drop an
image's queries all ignore their reference points with s < near_frac in curve attention, the near field: they can only
extrapolate from the far part; per image, as the test's weak branch, so no query reads the near field through another
query's self-attention); "both"; None. At test, guide_cfg.scale w > 0 runs the decoder twice per step (strong and
guide_cfg.test_weak) and uses x1 = x1_strong + w (x1_strong - x1_weak) on the control points still moving (t < 1); the
score is the strong branch's. w = 0 (default) is the plain sampler.

Logs: rollout (1 in rollout batches), match_frac (the replica's, on predictions), couple_frac (GT lanes with a start, 1 while N >= G), ciou, pos_prob, neg_prob, t_mean, t_near, t_far, enc_skip (share of
weak-token batches), near_drop (share of queries)."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.registry import MODELS

from .bezierformer import BezierCurveAttention, BezierFormerHead, BezierFormerLayer, _mlp, focal_terms, hungarian
from .blrnet import bernstein_basis, curve_points
from .foveal_lane import CTX, ViewFrame, _Map, _sample_maps, sine_embed
from .head import StagePredictions

PATTERNS = ("shared", "independent", "near_last", "start")
WEAK = ("encoder_skip", "near_drop")


def time_embed(t, dim, max_freq=64.0):
    """Sine embedding of noise levels t [...] in [0, 1] -> [..., dim]."""
    n = dim // 2
    freq = torch.exp(torch.linspace(0.0, math.log(max_freq), n, device=t.device))
    a = t.float()[..., None] * freq * math.pi
    return torch.cat([a.sin(), a.cos()], dim=-1)


def bezier_fit(pts, ridge=1e-6):
    """Least-squares cubic Bezier control points [..., 4, 2] of polylines pts [..., P, 2] sampled uniformly in arc
    length (curve parameter = arc fraction), first point -> control point 0."""
    t = torch.linspace(0.0, 1.0, pts.shape[-2], device=pts.device, dtype=torch.float64)
    b = bernstein_basis(t)                                                               # [P, 4]
    m = torch.linalg.solve(b.T @ b + ridge * torch.eye(4, dtype=b.dtype, device=b.device), b.T)   # [4, P]
    return torch.matmul(m.to(pts.dtype), pts)


class LanePrior(nn.Module):
    """Gaussian mixture over control points, one component per query: mu [N, 4, 2], chol [N, 8, 8] (Cholesky factor of
    Sigma), weights [N]."""

    def __init__(self, mu, chol, weights):
        super().__init__()
        self.register_buffer("mu", mu.float())                          # saved with the checkpoint
        self.register_buffer("chol", chol.float())
        self.register_buffer("weights", weights.float())

    @classmethod
    def from_file(cls, path, num):
        d = np.load(path)
        mu, cov, w = d["means"], d["covs"], d["weights"]
        if mu.shape != (num, 8) or cov.shape != (num, 8, 8):
            raise ValueError(f"FlowLaneHead prior {path}: expected {num} components of 8 numbers, got means "
                             f"{mu.shape}, covs {cov.shape}")
        chol = np.linalg.cholesky(cov + 1e-8 * np.eye(8))
        return cls(torch.from_numpy(mu).view(num, 4, 2), torch.from_numpy(chol), torch.from_numpy(w))

    @classmethod
    def fan(cls, mu, sigma):
        num = mu.shape[0]
        return cls(mu, sigma * torch.eye(8)[None].repeat(num, 1, 1), torch.full((num,), 1.0 / num))

    def sample(self, batch_size, scale=1.0, generator=None, shared=False):
        """[B, N, 4, 2]; shared: one noise draw for every image (test: a result does not depend on the batch)."""
        num = self.mu.shape[0]
        z = torch.randn((1 if shared else batch_size, num, 8, 1), generator=generator, device=self.mu.device)
        z = z.expand(batch_size, -1, -1, -1)
        noise = torch.matmul(self.chol, z).squeeze(-1).view(batch_size, num, 4, 2)
        return self.mu[None] + float(scale) * noise


class FlowCurveAttention(BezierCurveAttention):
    """BezierCurveAttention (Eq. 5) with an additive logit bias per reference point and head (bias [B, N, K, H]) and
    a mask of reference points to ignore (mask [B, N, K], True = ignored; a query never has all of them ignored)."""

    def forward(self, ref, tokens, maps, frame, bias=None, mask=None):
        batch_size, num_q, num_k = ref.shape[:3]
        dim = tokens.shape[-1]
        H, L, S = self.heads, self.maps, self.samples
        ref = ref.float()
        feats = []
        for mp in maps:
            v = tokens[:, mp.start:mp.start + mp.n].transpose(1, 2).reshape(batch_size, dim, mp.h, mp.w)
            g = frame.grid(ref, mp.view).reshape(batch_size, num_q * num_k, 1, 2)
            f = F.grid_sample(v, g.to(v.dtype), mode="bilinear", padding_mode="zeros", align_corners=False)
            feats.append(f[..., 0].transpose(1, 2).reshape(batch_size, num_q, num_k, dim))
        f = torch.stack(feats, dim=3)                                                  # [B, N, K, L, D]
        off = self.off_mlp(f).float().view(batch_size, num_q, num_k, L, H, S, 2)
        logit = self.w_mlp(f).float().view(batch_size, num_q, num_k, L, H, S)
        if bias is not None:
            logit = logit + bias.float()[:, :, :, None, :, None]
        if mask is not None:
            logit = logit.masked_fill(mask[:, :, :, None, None, None], float("-inf"))
        w_m = self.weights(logit)                    # attn_norm; a query never has every reference point masked
        ref_q = ref[:, :, :, None, None, :]
        grids = [frame.sample_grid(ref_q, off[:, :, :, m], mp).reshape(batch_size, num_q * num_k, H, S, 2)
                 for m, mp in enumerate(maps)]
        a = _sample_maps(self.value_proj(tokens).view(batch_size, tokens.shape[1], H, self.c_h), maps, grids, w_m, H)
        a = a.view(batch_size, num_q, num_k, dim).sum(2)
        with torch.no_grad():
            self.last_offset_px = off[:, :, :, 0].abs().mean() * maps[0].cell
        return self.out(a.to(tokens.dtype))


class FlowLayer(BezierFormerLayer):
    """BezierFormerLayer whose curve attention takes the noise-level bias and the near-field mask."""

    def __init__(self, dim, sa_heads, num_maps, attn_heads, num_samples, ffn_dim, dropout, attn_norm="joint"):
        super().__init__(dim, sa_heads, num_maps, attn_heads, num_samples, ffn_dim, dropout, attn_norm)
        self.curve = FlowCurveAttention(dim, num_maps, attn_heads, num_samples, attn_norm)

    def forward(self, e, pe, ref, tokens, maps, frame, bias=None, mask=None):
        q = e + pe
        e = self.norms[0](e + self.drop(self.sa(q, q, e, need_weights=False)[0]))
        e = self.norms[1](e + self.drop(self.curve(ref, tokens, maps, frame, bias, mask)))
        return self.norms[2](e + self.drop(self.ffn(e)))


@MODELS.register_module()
class FlowLaneHead(BezierFormerHead):
    """The replica head as a rectified-flow sampler (module docstring). Extra config, all keys optional:
    flow_cfg: prior_file (None: the fan prior), prior_sigma (0.05, fan prior's std, normalized units), prior_scale (1.0,
    x the prior noise in training), couple_points (20), p_rollout (0.5), match ("prediction" | "coupling"), param ("velocity" | "x1"),
    time_patterns (dict(start=0.3, shared=0.3, independent=0.1, near_last=0.3)), far_min (0.7), t_power (1.0: shared / independent t = u ** t_power, u ~ U(0, 1);
    > 1 puts more training on the noisy end), steps (3), schedule ("rolling" | "shared"), finish_steps ((3, 3, 2, 2), control
    points 0 (near end) .. 3), sample_scale (1.0, x the prior noise at test), sample_seed (0).
    guide_cfg: weak ("both" | "encoder_skip" | "near_drop" | None), p_encoder_skip (0.1), p_near_drop (0.1, per image),
    near_frac (0.3: reference points with s < near_frac are the near field), scale (0.0, w at test), test_weak
    ("encoder_skip" | "near_drop")."""

    def __init__(self, flow_cfg=None, guide_cfg=None, **kwargs):
        fc, gc = dict(flow_cfg or {}), dict(guide_cfg or {})
        for name, cfg, known in (
                ("flow_cfg", fc, {"prior_file", "prior_sigma", "prior_scale", "couple_points", "match", "param", "p_rollout",
                                  "time_patterns",
                                  "far_min", "t_power", "steps", "schedule", "finish_steps", "sample_scale",
                                  "sample_seed"}),
                ("guide_cfg", gc, {"weak", "p_encoder_skip", "p_near_drop", "near_frac", "scale", "test_weak"})):
            if set(cfg) - known:
                raise ValueError(f"FlowLaneHead {name}: unknown keys {sorted(set(cfg) - known)}")
        super().__init__(**kwargs)
        # the replica's C_0 MLP and layer-0 classifier are not used: the decoder starts from x_t
        del self.init_mlp
        self.cls_heads = nn.ModuleList(list(self.cls_heads)[1:])
        dc = dict(kwargs.get("dec_cfg") or {})
        num_maps, drop = len(self.in_proj), float(dc.get("dropout", 0.1))
        self.layers = nn.ModuleList([
            FlowLayer(self.dim, int(dc.get("sa_heads", 8)), num_maps, int(dc.get("attn_heads", 8)),
                      int(dc.get("attn_samples", 5)), int(dc.get("ffn_dim", 1024)), drop, self.attn_norm)
            for _ in range(self.num_layers)])
        self.attn_heads = int(dc.get("attn_heads", 8))
        for layer in self.layers:
            layer.reset_parameters()
        self.time_mlp = _mlp([self.ref_points * self.dim, self.dim, self.dim])
        self.time_bias = nn.ModuleList([nn.Linear(self.dim, self.attn_heads) for _ in range(self.num_layers)])
        for lin in self.time_mlp:
            if isinstance(lin, nn.Linear):
                nn.init.xavier_uniform_(lin.weight)
                nn.init.zeros_(lin.bias)
        nn.init.zeros_(self.time_mlp[-1].weight)
        for lin in self.time_bias:
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.register_buffer("basis_ref", bernstein_basis(self.t_ref), persistent=False)        # [K, 4]

        # flow
        self.prior_scale = float(fc.get("prior_scale", 1.0))
        self.couple_points = int(fc.get("couple_points", 20))
        self.match = str(fc.get("match", "prediction"))
        self.p_rollout = float(fc.get("p_rollout", 0.5))
        self.param = str(fc.get("param", "velocity"))
        if self.param not in ("velocity", "x1"):
            raise ValueError("FlowLaneHead flow_cfg.param: 'velocity' | 'x1'")
        if self.match not in ("prediction", "coupling"):
            raise ValueError("FlowLaneHead flow_cfg.match: 'prediction' | 'coupling'")
        pats = dict(fc.get("time_patterns", dict(start=0.3, shared=0.3, independent=0.1, near_last=0.3)))
        if set(pats) - set(PATTERNS) or any(v < 0 for v in pats.values()) or sum(pats.values()) <= 0:
            raise ValueError(f"FlowLaneHead flow_cfg.time_patterns: non-negative weights of {PATTERNS}")
        self.register_buffer("pattern_p", torch.tensor([float(pats.get(k, 0.0)) for k in PATTERNS]) /
                             sum(pats.values()), persistent=False)
        self.far_min = float(fc.get("far_min", 0.7))
        self.t_power = float(fc.get("t_power", 1.0))
        self.steps = int(fc.get("steps", 3))
        self.schedule = str(fc.get("schedule", "rolling"))
        self.finish_steps = tuple(int(v) for v in fc.get("finish_steps", (3, 3, 2, 2)))
        self.sample_scale = float(fc.get("sample_scale", 1.0))
        self.sample_seed = int(fc.get("sample_seed", 0))
        if (self.steps < 1 or self.schedule not in ("rolling", "shared") or len(self.finish_steps) != 4
                or min(self.finish_steps) < 1 or not 0.0 <= self.far_min < 1.0 or self.couple_points < 2
                or self.t_power <= 0 or not 0.0 <= self.p_rollout <= 1.0):
            raise ValueError("FlowLaneHead flow_cfg: steps >= 1; schedule 'rolling' | 'shared'; finish_steps 4 ints "
                             ">= 1; 0 <= far_min < 1; couple_points >= 2; t_power > 0; 0 <= p_rollout <= 1")
        fan = self.fan_lines(self.num_queries)
        prior_file = fc.get("prior_file")
        self.prior = (LanePrior.from_file(prior_file, self.num_queries) if prior_file
                      else LanePrior.fan(fan, float(fc.get("prior_sigma", 0.05))))
        self.register_buffer("t_couple", torch.linspace(0.0, 1.0, self.couple_points), persistent=False)

        # guidance
        weak = gc.get("weak", "both")
        self.weak = () if weak is None else (WEAK if weak == "both" else (str(weak),))
        if set(self.weak) - set(WEAK):
            raise ValueError("FlowLaneHead guide_cfg.weak: 'both' | 'encoder_skip' | 'near_drop' | None")
        self.p_encoder_skip = float(gc.get("p_encoder_skip", 0.1)) if "encoder_skip" in self.weak else 0.0
        self.p_near_drop = float(gc.get("p_near_drop", 0.1)) if "near_drop" in self.weak else 0.0
        self.near_frac = float(gc.get("near_frac", 0.3))
        self.guide_scale = float(gc.get("scale", 0.0))
        self.test_weak = str(gc.get("test_weak", "encoder_skip"))
        if self.test_weak not in WEAK:
            raise ValueError("FlowLaneHead guide_cfg.test_weak: 'encoder_skip' | 'near_drop'")
        near = self.t_ref < self.near_frac
        if not near.any() or bool(near.all()):
            raise ValueError("FlowLaneHead guide_cfg.near_frac must leave some, not all, reference points near")
        self.register_buffer("near_ref", near, persistent=False)

    # ------------------------------------------------------------------ tokens and decoder
    def _token_sets(self, feats):
        """(projected backbone tokens, encoded tokens) [B, T, D], the maps and the frame: the replica's _tokens, which
        also returns the tokens before its encoder (the weak branch "encoder_skip" reads those)."""
        proj = [self.in_proj[lvl](f) for lvl, f in enumerate(feats)] + [self.in_proj[-1](feats[-1])]
        batch_size, dev = proj[0].shape[0], proj[0].device
        frame = ViewFrame(self.img_w, self.img_h, 0, 0, None)
        maps, toks, poss, refs, start = [], [], [], [], 0
        for lvl, f in enumerate(proj):
            h, w = f.shape[-2:]
            cell = (self.img_w / w, self.img_h / h)
            ys, xs = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32),
                                    torch.arange(w, device=dev, dtype=torch.float32), indexing="ij")
            ref = torch.stack([(xs.reshape(-1) + 0.5) * cell[0], (ys.reshape(-1) + 0.5) * cell[1]], dim=-1)
            square = abs(cell[0] - cell[1]) <= 1e-6
            maps.append(_Map(CTX, lvl, h, w, start, cell[0] if square else cell))
            start += h * w
            toks.append(f.flatten(2).transpose(1, 2))
            refs.append(ref[None].expand(batch_size, -1, -1))
            poss.append(sine_embed(ref / ref.new_tensor([self.img_w, self.img_h]), self.dim) + self.level_embed[lvl])
        raw = torch.cat(toks, dim=1).float()
        pos = torch.cat(poss, dim=0)[None].expand(batch_size, -1, -1)
        ref = torch.cat(refs, dim=1)
        x = raw
        for layer in self.enc:
            x = layer(x, pos, ref, maps, frame, None)
        return raw, x, maps, frame

    def _decode(self, x, t, tokens, maps, frame, mask=None, return_embed=False):
        """The decoder from state x [B, N, 4, 2] at noise levels t [B, N, 4]: per-layer logits and curves (the last =
        x1_hat); return_embed: also the last layer's query embeddings [B, N, D]."""
        batch_size = x.shape[0]
        tau = torch.matmul(t.float(), self.basis_ref.T)                                       # [B, N, K]
        temb = time_embed(tau, self.dim)                                                       # [B, N, K, D]
        tpe = self.time_mlp(temb.flatten(-2))
        e = self.query_embed[None].expand(batch_size, -1, -1).to(tokens.dtype)
        c = x.float()
        # "velocity": each layer's update is scaled by 1 - t per control point, so a clean control point (t = 1)
        # stays where it is and x1_hat = x_t + (1 - t) v; "x1": the replica's free update
        step = (1.0 - t.float())[..., None] if self.param == "velocity" else 1.0
        logits, cps = [], []
        for i, layer in enumerate(self.layers):
            c_in = c.detach()
            pts = curve_points(c_in, self.t_ref)
            pe = self.pe_mlp(sine_embed(pts, self.dim).flatten(-2).to(e.dtype)) + tpe.to(e.dtype)
            bias = self.time_bias[i](temb)                                                     # [B, N, K, H]
            e = layer(e, pe, self._px(pts), tokens, maps, frame, bias, mask)
            logits.append(self.cls_heads[i](e).squeeze(-1).float())
            c = c_in + step * self.reg_heads[i](e).float().view(batch_size, self.num_queries, 4, 2)
            cps.append(c)
        if return_embed:
            return logits, cps, e
        return logits, cps

    def _near_mask(self, rows):
        """[B, N, K] mask of the near-field reference points for the queries in rows [B, N] (bool)."""
        return rows[..., None] & self.near_ref[None, None]

    # ------------------------------------------------------------------ schedule and sampler
    def schedule_t(self, step):
        """Noise levels [4] after Euler step `step` (1 .. steps)."""
        if self.schedule == "shared":
            return torch.full((4,), min(1.0, step / self.steps), device=self.t_ref.device)
        fin = torch.tensor([min(f, self.steps) for f in self.finish_steps], dtype=torch.float32,
                           device=self.t_ref.device)
        return (step / fin).clamp(max=1.0)

    @staticmethod
    def euler(x, t, t_new, x1):
        """One Euler step on the endpoint estimate x1, per control point: x += (t_new - t) / (1 - t) (x1 - x) where
        t < 1. Returns (x, t)."""
        moving = t < 1.0
        frac = ((t_new - t) / (1.0 - t).clamp_min(1e-6)).clamp(0.0, 1.0)
        return torch.where(moving[..., None], x + frac[..., None] * (x1 - x), x), torch.maximum(t, t_new)

    @torch.no_grad()
    def rollout(self, x, tokens, maps, frame, steps):
        """The sampler's first `steps` steps (no guidance, no gradient) from x at t = 0: its states (x, t)."""
        t = torch.zeros(*x.shape[:2], 4, device=x.device)
        was = self.layers.training
        self.layers.eval()                                   # decoder dropout off, as in the test sampler
        try:
            for j in range(1, steps + 1):
                x1 = self._decode(x, t, tokens, maps, frame)[1][-1]
                x, t = self.euler(x, t, self.schedule_t(j)[None, None].expand_as(t), x1)
        finally:
            self.layers.train(was)
        return x, t

    @torch.no_grad()
    def sample(self, feats, scale=None, steps=None, weak=None, return_path=False, return_ctx=False):
        """Test-time sampler (module docstring). Returns dict(logits=[logit], cps=[x]) (+ path: the states; + ctx:
        the encoded tokens, maps, frame and the last step's strong query embeddings, for a second stage)."""
        raw, enc, maps, frame = self._token_sets(feats)
        batch_size = enc.shape[0]
        gen = torch.Generator(device=enc.device)
        gen.manual_seed(self.sample_seed)
        x = self.prior.sample(batch_size, self.sample_scale, gen, shared=True)
        t = torch.zeros(batch_size, self.num_queries, 4, device=enc.device)
        w = self.guide_scale if scale is None else float(scale)
        weak = self.test_weak if weak is None else weak
        steps_saved = self.steps
        if steps is not None:
            self.steps = int(steps)
        path, logit, emb = [x], None, None
        try:
            for j in range(1, self.steps + 1):
                t_new = self.schedule_t(j)[None, None].expand_as(t)
                logits, cps, emb = self._decode(x, t, enc, maps, frame, return_embed=True)
                x1, logit = cps[-1], logits[-1]
                moving = t < 1.0
                if w > 0:
                    if weak == "encoder_skip":
                        x1_w = self._decode(x, t, raw, maps, frame)[1][-1]
                    else:
                        rows = torch.ones(batch_size, self.num_queries, dtype=torch.bool, device=x.device)
                        x1_w = self._decode(x, t, enc, maps, frame, self._near_mask(rows))[1][-1]
                    x1 = torch.where(moving[..., None], x1 + w * (x1 - x1_w), x1)
                x, t = self.euler(x, t, t_new, x1)
                path.append(x)
        finally:
            self.steps = steps_saved
        out = dict(logits=[logit], cps=[x])
        if return_path:
            out["path"] = path
        if return_ctx:
            out["ctx"] = dict(tokens=enc, maps=maps, frame=frame, embed=emb)
        return out

    def _forward(self, feats):
        """Test paths of the replica (forward in eval, predict "points") read this: the sampler's output."""
        return self.sample(feats)

    def forward(self, feats, *args, **kwargs):
        if self.training:
            raise RuntimeError("FlowLaneHead trains through loss()")
        out = self.sample(feats)
        return StagePredictions([self.to_official_pred_dict(self._official(out["logits"][-1], out["cps"][-1]))])

    # ------------------------------------------------------------------ training
    def extract_gts(self, batch_data_samples, device):
        """As the replica, every GT lane bottom end first: [G, n_dis, 2] px per image."""
        out = []
        for g in super().extract_gts(batch_data_samples, device):
            if g.shape[0]:
                flip = (g[:, 0, 1] < g[:, -1, 1])[:, None, None]
                g = torch.where(flip, g.flip(1), g)
            out.append(g)
        return out

    def sample_times(self, shape, device):
        """Per-control-point noise levels [*shape, 4] from the training patterns."""
        n = int(np.prod(shape))
        pat = torch.multinomial(self.pattern_p.to(device), n, replacement=True)
        u = torch.rand(n, 4, device=device).pow(self.t_power)
        t = u[:, :1].expand(-1, 4).clone()                                                     # shared
        ind = pat == 1
        t[ind] = u[ind]
        nl = pat == 2
        if bool(nl.any()):
            m = int(nl.sum())
            far = self.far_min + (1.0 - self.far_min) * torch.rand(m, device=device)
            far = torch.where(torch.rand(m, device=device) < 0.5, torch.ones_like(far), far)
            t1 = far * torch.rand(m, device=device)
            t0 = t1 * torch.rand(m, device=device)
            t[nl] = torch.stack([t0, t1, far, far], dim=-1)
        t[pat == 3] = 0.0                                                                      # start
        return t.view(*shape, 4), pat.view(*shape)

    def couple(self, x0, ys):
        """Hungarian pairing of the queries (x0 [N, 4, 2]) with the GT fits ys [G, 4, 2] on the mean px distance of
        couple_points index-paired curve points. Returns the GT index per query [N] (-1: none)."""
        if ys.shape[0] == 0:
            return torch.full((x0.shape[0],), -1, dtype=torch.long, device=x0.device)
        a = self._px(curve_points(x0.float(), self.t_couple))
        b = self._px(curve_points(ys.float(), self.t_couple))
        cost = (a[:, None] - b[None]).norm(dim=-1).mean(-1)
        return hungarian(cost)

    def loss(self, feats, batch_data_samples, *args, **kwargs):
        return self.global_loss(feats, batch_data_samples)[0]

    def global_loss(self, feats, batch_data_samples):
        """The flow losses (loss()) and the context a second stage trains on: dict(tokens, maps, frame, gts, logit,
        cps, embed) of the last decoder layer in this batch's training states."""
        raw, enc, maps, frame = self._token_sets(feats)
        batch_size, dev = enc.shape[0], enc.device
        gts = self.extract_gts(batch_data_samples, dev)                                  # px, bottom first
        x0 = self.prior.sample(batch_size, self.prior_scale)
        t, pat = self.sample_times((batch_size, self.num_queries), dev)
        y = x0.clone()
        match = torch.full((batch_size, self.num_queries), -1, dtype=torch.long, device=dev)
        with torch.no_grad():
            for b in range(batch_size):
                if gts[b].shape[0] == 0:
                    continue
                ys = bezier_fit(gts[b] / self.px_scale)                                    # [G, 4, 2] normalized
                match[b] = self.couple(x0[b], ys)
                q = torch.nonzero(match[b] >= 0, as_tuple=False).squeeze(1)
                y[b, q] = ys[match[b, q]]
        x_t = (1.0 - t[..., None]) * x0 + t[..., None] * y
        use_skip = self.p_encoder_skip > 0 and float(torch.rand(())) < self.p_encoder_skip
        # encoder skip: the encoder output stays in the graph (zero weight), so every parameter has a gradient
        tokens = raw + 0.0 * enc.sum() if use_skip else enc
        # rollout (a share of batches): the states the sampler reaches after its first steps, from the net itself,
        # so every query (paired or not) is trained where the test puts it
        roll = self.match == "prediction" and self.steps > 1 and self.p_rollout > 0 and float(torch.rand(())) < self.p_rollout
        if roll:
            j = int(torch.randint(1, self.steps, ()))
            x_t, t = self.rollout(x0, enc, maps, frame, j)
        mask = None
        drop_rows = torch.zeros(batch_size, self.num_queries, dtype=torch.bool, device=dev)
        if self.p_near_drop > 0:                     # per image: all its queries, as the test's weak branch
            drop_img = torch.rand(batch_size, device=dev) < self.p_near_drop
            drop_rows = drop_img[:, None].expand(-1, self.num_queries)
            mask = self._near_mask(drop_rows)
        logits, cps, emb = self._decode(x_t, t, tokens, maps, frame, mask, return_embed=True)
        losses = {}
        last = len(cps) - 1
        for i, (logit, c) in enumerate(zip(logits, cps)):
            terms = (self.layer_loss(logit, c, gts) if self.match == "prediction"
                     else self.pair_loss(logit, c, gts, match))
            if i == last:
                losses.update(terms)
            else:
                losses.update({f"d{i}.{k}": v for k, v in terms.items() if k.startswith("loss") or k == "ciou"})
        n_gt = sum(int(g.shape[0]) for g in gts)
        paired = int((match >= 0).sum())
        losses["couple_frac"] = enc.new_tensor(paired / max(1, n_gt))
        if self.match == "coupling":
            losses["match_frac"] = losses["couple_frac"]
        losses["num_gt"] = enc.new_tensor(n_gt / max(1, batch_size))
        losses["t_mean"] = t.mean().detach()
        losses["t_near"] = t[..., 0].mean().detach()
        losses["t_far"] = t[..., 3].mean().detach()
        losses["enc_skip"] = enc.new_tensor(float(use_skip))
        losses["near_drop"] = drop_rows.float().mean()
        losses["rollout"] = enc.new_tensor(float(roll))
        offs = [layer.curve.last_offset_px for layer in self.layers]
        losses["step_off_px"] = torch.stack(offs).mean()
        ctx = dict(tokens=enc, maps=maps, frame=frame, gts=gts, logit=logits[-1], cps=cps[-1], embed=emb)
        return losses, ctx

    def pair_loss(self, logit, cps, gts, match):
        """The replica's layer loss on the fixed pairs: focal classification (paired = positive) and, on the pairs,
        Chamfer IoU + length + endpoint of the curve against the GT polyline."""
        pts = self._px(curve_points(cps, self.t_dis))
        pos, neg = focal_terms(logit, self.alpha, self.gamma)
        target = match >= 0
        num_pos = float(max(1, int(target.sum())))
        out = dict(loss_cls=torch.where(target, pos, neg).sum() / num_pos * self.w_cls)
        zero = cps.sum() * 0.0
        bq = torch.nonzero(target, as_tuple=False)
        if bq.shape[0]:
            p = pts[bq[:, 0], bq[:, 1]]
            g = torch.stack([gts[int(b)][int(match[b, q])] for b, q in bq.tolist()])
            loc, ln, end, ciou = self._reg_terms(p.float(), g, pairwise=False)
            out.update(loss_loc=zero + self.w_loc * loc.sum() / num_pos,
                       loss_len=zero + self.w_len * ln.sum() / num_pos,
                       loss_end=zero + self.w_end * end.sum() / num_pos, ciou=ciou.detach().mean())
        else:
            out.update(loss_loc=zero, loss_len=zero, loss_end=zero, ciou=zero.detach())
        with torch.no_grad():
            prob = logit.sigmoid()
            out["pos_prob"] = prob[target].mean() if bool(target.any()) else prob.new_tensor(0.0)
            out["neg_prob"] = prob[~target].mean() if bool((~target).any()) else prob.new_tensor(0.0)
        return out
