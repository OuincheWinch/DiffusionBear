"""RD Flow 64 MLX port: 271M hourglass flow-matching transformer on a 64x64 pixel grid
with a palette-pointer head, plus the 27-layer Qwen3-VL-4B-Instruct text reader (mlx_vlm).

Original: https://github.com/Retro-Diffusion/rd-flow-64 (code MIT) and
https://huggingface.co/Retro-Diffusion/rd-flow-64 (weights: RD Flow 64 Model License,
non-commercial; text encoder Apache-2.0).
"""
import json
import math
import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

P = 256
TRANSPARENT = 0
AB_SCALE = 3.0
PALETTE_BUCKETS = (32, 64, 128, 256)
SOURCE = 6
TEXT_LAYERS = 27
TEXT_LEN = 512


# ---------------------------------------------------------------- layers
class RMSNorm(nn.Module):
    """x * rsqrt(mean(x^2)+eps) * w via Metal-fused mx.fast.rms_norm."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = mx.ones((d,))
        self.eps = eps

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.w.astype(x.dtype), self.eps)


def rope_tables(xy, head_dim, theta):
    """xy [N, 2] float (NaN = no position) -> cos, sin [N, head_dim//2]."""
    quarter = head_dim // 4
    freqs = theta ** (-mx.arange(quarter, dtype=mx.float32) / quarter)
    has = ~mx.isnan(xy[:, 0])
    pos = mx.nan_to_num(xy, nan=0.0)
    ang = mx.concatenate([pos[:, :1] * freqs, pos[:, 1:] * freqs], axis=-1)
    ang = ang * has[:, None]
    return mx.cos(ang), mx.sin(ang)


def apply_rope(x, cos, sin):
    """x [..., N, Dh]; rotate pairs (first half, second half). cos/sin [N, Dh/2] broadcast."""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return mx.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1).astype(x.dtype)


def grid_xy(n):
    ys, xs = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return mx.array(np.stack([xs.flatten(), ys.flatten()], -1).astype(np.float32))


class Attention(nn.Module):
    def __init__(self, d, head_dim):
        super().__init__()
        self.h = d // head_dim
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.qn, self.kn = RMSNorm(head_dim), RMSNorm(head_dim)
        self._compiled_attn = mx.compile(self._forward)

    def _forward(self, x, cos, sin, mask):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.h, D // self.h).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # mx.split keeps the split axis; index instead
        q, k = apply_rope(self.qn(q), cos, sin), apply_rope(self.kn(k), cos, sin)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(D // self.h), mask=mask)
        return self.out(o.transpose(0, 2, 1, 3).reshape(B, N, D))

    def __call__(self, x, cos, sin, mask=None):
        return self._compiled_attn(x, cos, sin, mask)


class SwiGLU(nn.Module):
    def __init__(self, d, ratio, conv):
        super().__init__()
        h = int(d * ratio)
        self.w1 = nn.Linear(d, 2 * h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)
        self.conv = nn.Conv2d(h, h, 3, padding=1, groups=h) if conv else None
        self.h = h

    def __call__(self, x, hw=None):
        a, g = mx.split(self.w1(x), 2, axis=-1)
        if self.conv is not None:
            B, N, C = a.shape
            H, W = hw
            a = self.conv(a.reshape(B, H, W, C)).reshape(B, N, C)
        return self.w2(nn.silu(g) * a)


class Block(nn.Module):
    def __init__(self, d, head_dim, mlp_ratio, conv):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn = Attention(d, head_dim)
        self.mlp = SwiGLU(d, mlp_ratio, conv)
        self.table = mx.zeros((6, d))

    def __call__(self, x, mod, attn_fn, hw=None):
        # mod [B, 6, d] + table [6, d] -> 6 modulation vectors [B, d]
        parts = [m[:, 0] for m in mx.split(mod + self.table[None], 6, axis=1)]
        sh1, sc1, g1, sh2, sc2, g2 = parts
        x = x + g1[:, None] * attn_fn(self.attn, self.n1(x) * (1 + sc1[:, None]) + sh1[:, None])
        x = x + g2[:, None] * self.mlp(self.n2(x) * (1 + sc2[:, None]) + sh2[:, None], hw)
        return x


def _windows(x, n, w, shift):
    """x [B, n*n, D] -> [B*(n//w)^2, w*w, D] with optional circular shift."""
    B, N, D = x.shape
    g = x.reshape(B, n, n, D)
    if shift:
        g = mx.roll(g, (-shift, -shift), axis=(1, 2))
    g = g.reshape(B, n // w, w, n // w, w, D).transpose(0, 1, 3, 2, 4, 5)
    return g.reshape(B * (n // w) ** 2, w * w, D)


def _unwindows(x, n, w, shift, B):
    D = x.shape[-1]
    g = x.reshape(B, n // w, n // w, w, w, D).transpose(0, 1, 3, 2, 4, 5).reshape(B, n, n, D)
    if shift:
        g = mx.roll(g, (shift, shift), axis=(1, 2))
    return g.reshape(B, n * n, D)


class WindowLevel(nn.Module):
    def __init__(self, d, n, depth, cfg):
        super().__init__()
        self.n, self.w = n, cfg["window"]
        self.blocks = [Block(d, cfg["head_dim"], cfg["mlp_ratio"], True) for _ in range(depth)]
        self.ada = nn.Linear(cfg["dc"], 6 * d)
        self.ada.weight = mx.zeros_like(self.ada.weight)
        self.ada.bias = mx.zeros_like(self.ada.bias)
        self.head_dim, self.theta = cfg["head_dim"], cfg["rope_theta"]

    def __call__(self, x, c):
        B, N, D = x.shape
        n, w = self.n, self.w
        mod = self.ada(nn.silu(c)).reshape(B, 6, D)
        xy = grid_xy(n)
        for i, blk in enumerate(self.blocks):
            shift = (w // 2) if i % 2 else 0
            cos, sin = rope_tables(_windows(xy[None], n, w, shift).reshape(-1, 2), self.head_dim, self.theta)
            nw = (n // w) ** 2
            # [nw, 1, w*w, hd/2] -> tile over the batch: [B*nw, 1, w*w, hd/2] (batch-major, like torch repeat)
            cosB = mx.broadcast_to(cos.reshape(1, nw, 1, w * w, -1), (B, nw, 1, w * w, cos.shape[-1])).reshape(B * nw, 1, w * w, -1)
            sinB = mx.broadcast_to(sin.reshape(1, nw, 1, w * w, -1), (B, nw, 1, w * w, sin.shape[-1])).reshape(B * nw, 1, w * w, -1)

            def attn_fn(attn, h, shift=shift, cosB=cosB, sinB=sinB):
                hw_ = _windows(h, n, w, shift)                       # [B*nw, w*w, D]
                o = attn(hw_, cosB, sinB)
                return _unwindows(o, n, w, shift, B)

            x = blk(x, mod, attn_fn, hw=(n, n))
        return x


def merge(x, n):
    B, _, D = x.shape
    g = x.reshape(B, n // 2, 2, n // 2, 2, D).transpose(0, 1, 3, 2, 4, 5)
    return g.reshape(B, (n // 2) ** 2, 4 * D)


def split(x, n):
    B, _, D4 = x.shape
    D = D4 // 4
    g = x.reshape(B, n // 2, n // 2, 2, 2, D).transpose(0, 1, 3, 2, 4, 5)
    return g.reshape(B, n * n, D)


class ColourEmbed(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # plain tuple (not a leaf parameter); dict keys keep the torch Sequential indices (0, 2)
        self.freqs = tuple(float(f) for f in (2.0 ** np.arange(cfg["colour_freqs"])) * math.pi)
        self.mlp = [nn.Linear(3 + 6 * cfg["colour_freqs"], cfg["colour_hidden"]), nn.Linear(cfg["colour_hidden"], cfg["colour_hidden"])]

    @staticmethod
    def oklab(rgb):
        c = rgb.astype(mx.float32) / 255.0
        c = mx.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        r, g, b = mx.split(c, 3, axis=-1)
        l = mx.clip(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, 0, None) ** (1 / 3)
        m = mx.clip(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, 0, None) ** (1 / 3)
        s = mx.clip(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, 0, None) ** (1 / 3)
        return mx.concatenate([0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
                               1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
                               0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s], axis=-1)

    def __call__(self, rgb):
        lab = self.oklab(rgb)
        ang = lab[..., None] * mx.array(self.freqs)
        feats = mx.concatenate([lab, mx.sin(ang).reshape(*lab.shape[:-1], -1), mx.cos(ang).reshape(*lab.shape[:-1], -1)], axis=-1)
        feats = feats.astype(self.mlp[0].weight.dtype)
        return self.mlp[1](nn.silu(self.mlp[0](feats)))


def timestep_embed(t, dim):
    half = dim // 2
    f = mx.exp(-math.log(10000) * mx.arange(half, dtype=mx.float32) / half)
    a = t.astype(mx.float32)[:, None] * 1000 * f[None]
    return mx.concatenate([mx.sin(a), mx.cos(a)], axis=-1)


# ---------------------------------------------------------------- model
class PixelFlowModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        n0 = cfg["size"]
        self.n0, self.n1, self.nc = n0, n0 // 2, n0 // 4
        self.inp = nn.Linear(4 * 2, cfg["d0"])
        self.t_mlp = [nn.Linear(256, cfg["dc"]), nn.Linear(cfg["dc"], cfg["dc"])]
        self.style = nn.Embedding(cfg["n_styles"], cfg["dc"])
        self.source = nn.Embedding(cfg["n_sources"], cfg["dc"])
        self.text_pool = nn.Linear(cfg["text_dim"], cfg["dc"])
        self.text_proj = nn.Linear(cfg["text_dim"], cfg["dc"])
        self.null_text = mx.zeros((1, cfg["text_dim"]))
        self.registers = mx.zeros((cfg["n_registers"], cfg["dc"]))
        self.modality = mx.zeros((4, cfg["dc"]))
        self.attr_emb = [nn.Embedding(v, cfg["dc"]) for v in (8, 5, 5, 4)]
        self.bg_emb = nn.Embedding(3, cfg["dc"])
        self.adapter = [Block(cfg["dc"], cfg["head_dim"], cfg["mlp_ratio"], False) for _ in range(cfg["text_adapter"])]
        self.down0 = WindowLevel(cfg["d0"], self.n0, cfg["depth0"], cfg)
        self.merge0 = nn.Linear(4 * cfg["d0"], cfg["d1"])
        self.down1 = WindowLevel(cfg["d1"], self.n1, cfg["depth1"], cfg)
        self.merge1 = nn.Linear(4 * cfg["d1"], cfg["dc"])
        self.core = [Block(cfg["dc"], cfg["head_dim"], cfg["mlp_ratio"], False) for _ in range(cfg["depth_core"])]
        self.core_ada = nn.Linear(cfg["dc"], 6 * cfg["dc"])
        self.split1 = nn.Linear(cfg["dc"], 4 * cfg["d1"])
        self.skip1 = nn.Linear(2 * cfg["d1"], cfg["d1"])
        self.up1 = WindowLevel(cfg["d1"], self.n1, cfg["depth1"], cfg)
        self.split0 = nn.Linear(cfg["d1"], 4 * cfg["d0"])
        self.skip0 = nn.Linear(2 * cfg["d0"], cfg["d0"])
        self.up0 = WindowLevel(cfg["d0"], self.n0, cfg["depth0"], cfg)
        self.out_norm = RMSNorm(cfg["d0"])
        self.x_head = nn.Linear(cfg["d0"], 4)
        self.colour = ColourEmbed(cfg)
        self.ramp_emb = nn.Embedding(16, cfg["colour_hidden"])
        self.level_proj = nn.Linear(1, cfg["colour_hidden"])
        self.pal_tok = nn.Linear(cfg["colour_hidden"], cfg["dc"])
        self.q = nn.Linear(cfg["d0"], cfg["dk"])
        self.k = [nn.Linear(cfg["colour_hidden"], cfg["dk"]), nn.Linear(cfg["dk"], cfg["dk"])]
        self.transparent = nn.Linear(cfg["d0"], 1)

    def palette_embed(self, pal):
        e = self.colour(pal["rgb"])
        if pal.get("ramp") is not None:
            e = e + self.ramp_emb(mx.clip(pal["ramp"], 0, 15)) + self.level_proj(pal["level"][..., None].astype(self.level_proj.weight.dtype))
        return e

    def __call__(self, x_t, t, style, source, text, text_mask, pal=None, attrs=None, sc=None, bg=None):
        cfg = self.cfg
        B = x_t.shape[0]
        n = cfg["size"]
        dropped = ~text_mask.any(1)
        text = mx.where(dropped[:, None, None], mx.zeros_like(text), text)
        text = mx.concatenate([mx.broadcast_to(self.null_text[None], (B, 1, text.shape[-1])).astype(text.dtype), text], 1)
        tmask = mx.concatenate([dropped[:, None], text_mask], 1)
        pooled = (text * tmask[..., None]).sum(1) / mx.clip(tmask.sum(1, keepdims=True), 1, None)
        temb = timestep_embed(t, 256).astype(self.t_mlp[0].weight.dtype)
        c = (self.t_mlp[1](nn.silu(self.t_mlp[0](temb))) + self.style(style) + self.source(source)
             + self.text_pool(pooled.astype(self.text_pool.weight.dtype)))
        if attrs is not None:
            for j, emb in enumerate(self.attr_emb):
                c = c + emb(attrs[:, j])
        if bg is not None:
            c = c + self.bg_emb(bg)
        xin = x_t.reshape(B, -1, 4)
        prev = sc if sc is not None else mx.zeros_like(x_t)
        xin = mx.concatenate([xin, prev.reshape(B, -1, 4).astype(xin.dtype)], -1)
        h0 = self.down0(self.inp(xin.astype(self.inp.weight.dtype)), c)
        h1 = self.down1(self.merge0(merge(h0, self.n0)), c)
        ctx = self.text_proj(text.astype(self.text_proj.weight.dtype))
        L0 = ctx.shape[1]
        tc, ts = rope_tables(mx.full((L0, 2), float("nan")), cfg["head_dim"], cfg["rope_theta"])
        zmod = mx.zeros((B, 6, cfg["dc"]), dtype=ctx.dtype)
        amask = tmask[:, None, None, :]
        amask_f = mx.where(amask, mx.array(0.0), mx.array(-mx.inf)).astype(ctx.dtype)
        for blk in self.adapter:
            ctx = blk(ctx, zmod, lambda attn, h: attn(h, tc, ts, amask_f))
        hc = self.merge1(merge(h1, self.n1))
        R, L = cfg["n_registers"], text.shape[1]
        parts = [mx.broadcast_to(self.registers[None] + self.modality[0], (B, R, cfg["dc"])), ctx + self.modality[1]]
        masks = [mx.ones((B, R), dtype=mx.bool_), tmask]
        Pn = 0
        if pal is not None:
            Pn = pal["valid"].shape[1]
            pt = self.pal_tok(self.palette_embed(pal).astype(self.pal_tok.weight.dtype))
            parts.append(pt + self.modality[3])
            masks.append(pal["valid"])
        S = R + L + Pn
        tok = mx.concatenate(parts + [hc + self.modality[2]], 1)
        nan = mx.full((S, 2), float("nan"))
        cos, sin = rope_tables(mx.concatenate([nan, grid_xy(self.nc)]), cfg["head_dim"], cfg["rope_theta"])
        keymask = mx.concatenate(masks + [mx.ones((B, self.nc ** 2), dtype=mx.bool_)], 1)[:, None, None, :]
        keymask_f = mx.where(keymask, mx.array(0.0), mx.array(-mx.inf)).astype(tok.dtype)
        mod = self.core_ada(nn.silu(c)).reshape(B, 6, cfg["dc"])
        for blk in self.core:
            tok = blk(tok, mod, lambda attn, h: attn(h, cos, sin, keymask_f))
        hc = tok[:, S:]
        u1 = self.up1(self.skip1(mx.concatenate([split(self.split1(hc), self.n1), h1], -1)), c)
        u0 = self.out_norm(self.up0(self.skip0(mx.concatenate([split(self.split0(u1), self.n0), h0], -1)), c))
        return self.x_head(u0).reshape(B, self.n0, self.n0, 4), u0

    def pointer_logits(self, feats, pal_rgb, pal_valid, ramp=None, level=None):
        keys = self.k[1](nn.silu(self.k[0](self.palette_embed({"rgb": pal_rgb, "valid": pal_valid, "ramp": ramp, "level": level}))))
        logits = mx.einsum("bnk,bpk->bnp", self.q(feats), keys.astype(feats.dtype)) / math.sqrt(self.cfg["dk"])
        logits = logits.astype(mx.float32)
        logits = mx.where(pal_valid[:, None, :], logits, mx.array(-mx.inf, dtype=mx.float32))
        return mx.concatenate([self.transparent(feats).astype(mx.float32), logits], -1)


# ---------------------------------------------------------------- palette (numpy, as upstream)
from rdflow_palette import srgb_to_oklab_np, oklab_to_srgb_np, ramp_order_np, ramps_np, decode_np  # noqa: E402


def from_model(x):
    x = x.astype(mx.float32)
    lab = mx.stack([(x[..., 0] + 1) / 2, x[..., 1] / AB_SCALE, x[..., 2] / AB_SCALE], axis=-1)
    return lab, x[..., 3] > 0


def oklab_to_srgb_t(lab):
    L, a, b = mx.split(lab.astype(mx.float32), 3, axis=-1)
    l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    rgb = mx.stack([4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
                    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
                    -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s], -1)
    rgb = mx.clip(rgb, 0, 1)
    rgb = mx.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * mx.clip(rgb, 1e-12, None) ** (1 / 2.4) - 0.055)
    return (rgb * 255).round().astype(mx.int32)


def bucket_palette(pal):
    if pal is None:
        return None
    need = int(pal["valid"].sum(1).max().item())
    if need == 0:
        return None
    P_ = pal["valid"].shape[1]
    keep = min(P_, next((b for b in PALETTE_BUCKETS if b >= need), P_))
    return {k: (v[:, :keep] if v.ndim >= 2 and v.shape[1] == P_ else v) for k, v in pal.items()}


def extract_palette(x, max_colours=64, merge=0.05, bin_size=0.015, iters=4):
    """x [n, n, 4] mx -> palette sRGB int64 [k, 3] (numpy k-means on CPU, as upstream)."""
    lab, op = from_model(x)
    pts = np.array(lab.astype(mx.float32))[np.array(op)].astype(np.float64)
    if not len(pts):
        return np.zeros((0, 3), dtype=np.int64)
    keys, inv, counts = np.unique(np.round(pts / bin_size).astype(np.int64), axis=0, return_inverse=True,
                                  return_counts=True)
    inv = inv.reshape(-1)
    sums = np.zeros((len(keys), 3))
    np.add.at(sums, inv, pts)
    means = sums / counts[:, None]
    centres = []
    for i in np.argsort(-counts, kind="stable"):
        c = means[i]
        if not centres or np.min(np.linalg.norm(np.asarray(centres) - c, axis=1)) > merge:
            centres.append(c)
            if len(centres) >= max_colours:
                break
    C = np.asarray(centres)
    for _ in range(iters):
        a = np.argmin(((pts[:, None] - C[None]) ** 2).sum(-1), 1)
        keep = np.bincount(a, minlength=len(C)) > 0
        C = np.stack([pts[a == k].mean(0) for k in range(len(C)) if keep[k]])
    rgb = np.array(oklab_to_srgb_t(mx.array(C.astype(np.float32))))
    return np.unique(rgb, axis=0)


def palette_dict(colour_lists):
    B = len(colour_lists)
    rgb = mx.zeros((B, P, 3), dtype=mx.int32)
    valid = mx.zeros((B, P), dtype=mx.bool_)
    ramp = mx.zeros((B, P), dtype=mx.int32)
    level = mx.full((B, P), 0.5)
    for b, cols in enumerate(colour_lists):
        c = np.asarray(cols, dtype=np.uint8).reshape(-1, 3)[:P]
        k = len(c)
        if not k:
            continue
        r, lv = ramps_np(srgb_to_oklab_np(c))
        rgb[b, :k] = mx.array(c.astype(np.int32))
        valid[b, :k] = True
        ramp[b, :k] = mx.array(r.astype(np.int32))
        level[b, :k] = mx.array(lv.astype(np.float32))
    return {"rgb": rgb, "valid": valid, "ramp": ramp, "level": level}


def palette_model_space(pal):
    lab = ColourEmbed.oklab(pal["rgb"])
    X = mx.stack([2 * lab[..., 0] - 1, lab[..., 1] * AB_SCALE, lab[..., 2] * AB_SCALE,
                  mx.ones_like(lab[..., 0])], -1)
    T = mx.array([0.0, 0.0, 0.0, -1.0]).reshape(1, 1, 4)
    return mx.concatenate([mx.broadcast_to(T, (X.shape[0], 1, 4)), X], 1)


# ---------------------------------------------------------------- sampler
def sample(model, text, text_mask, noise, bg, *, steps=16, guidance=4.0, interval=(0.0, 0.9),
           shift=3.0, lock_palette=None, palette_at=0.6, max_colours=64,
           merge=0.05, pointer_from=0.35, commit_from=0.55, commit_thresh=0.9, progress_cb=None):
    cfg = model.cfg
    B = text.shape[0]
    n = cfg["size"]
    style = mx.zeros((B,), dtype=mx.int32)
    source = mx.full((B,), SOURCE, dtype=mx.int32)
    attrs = mx.zeros((B, 4), dtype=mx.int32)
    x = noise
    ts = mx.linspace(0.0, 1.0, steps + 1)
    ts = ts / (ts + shift * (1 - ts))
    null_mask = mx.zeros_like(text_mask)
    locked = lock_palette is not None and all(p is not None and len(p) > 0 for p in lock_palette)
    pal = palette_dict(lock_palette) if locked else None
    Xpal = palette_model_space(pal) if pal is not None else None
    feats = x_hat = sc = probs = None
    for i in range(steps):
        t, t2 = float(ts[i]), float(ts[i + 1])
        tv = mx.full((B,), t)
        if pal is None and t >= palette_at and x_hat is not None:
            pal = palette_dict([extract_palette(x_hat[b], max_colours=max_colours, merge=merge) for b in range(B)])
            Xpal = palette_model_space(pal)
        guide = guidance != 1.0 and interval[0] <= t <= interval[1]
        kw = {}
        pb = bucket_palette(pal) if pal is not None else None
        if pb is not None:
            kw["pal"] = {k: mx.concatenate([v, v]) for k, v in pb.items()} if guide else pb
        kw["attrs"] = mx.concatenate([attrs, mx.zeros_like(attrs)]) if guide else attrs
        kw["bg"] = mx.concatenate([bg, bg]) if guide else bg
        if sc is not None:
            kw["sc"] = mx.concatenate([sc, sc]) if guide else sc
        if guide:
            xh, fe = model(mx.concatenate([x, x]), mx.concatenate([tv, tv]),
                           mx.concatenate([style, mx.zeros_like(style)]),
                           mx.concatenate([source, source]), mx.concatenate([text, text]),
                           mx.concatenate([text_mask, null_mask]), **kw)
            xc, xu = mx.split(xh.astype(mx.float32), 2, axis=0)
            x_hat, feats, feats_u = xu + guidance * (xc - xu), fe[:B], fe[B:]
        else:
            xh, feats = model(x, tv, style, source, text, text_mask, **kw)
            x_hat, feats_u = xh.astype(mx.float32), None
        if pal is not None and t >= pointer_from:
            def expected(f):
                lg = model.pointer_logits(f, pal["rgb"], pal["valid"], pal["ramp"], pal["level"])
                lg = mx.where(pal["valid"].any(1)[:, None, None], lg,
                              mx.where(mx.arange(lg.shape[-1])[None, None, :] > 0,
                                       mx.array(-mx.inf, dtype=mx.float32), lg))
                p = mx.softmax(lg, axis=-1)
                return p, (p @ Xpal).reshape(B, n, n, 4)
            probs, xp = expected(feats)
            if feats_u is not None:
                _, xpu = expected(feats_u)
                xp = xpu + guidance * (xp - xpu)
            if t >= commit_from:
                conf, idx = mx.max(probs, axis=-1), mx.argmax(probs, axis=-1)
                gather_idx = mx.broadcast_to(idx.reshape(B, n * n, 1), (B, n * n, 4)).astype(mx.int32)
                exact = mx.take_along_axis(Xpal, gather_idx, axis=1).reshape(B, n, n, 4)
                xp = mx.where((conf >= commit_thresh).reshape(B, n, n, 1), exact, xp)
            x_hat = xp
        sc = x_hat
        x = x + (t2 - t) * (x_hat - x) / max(1 - t, 1e-4)
        if progress_cb:
            progress_cb(i + 1, steps)
    if pal is None:
        pal = palette_dict([lock_palette[b] if lock_palette is not None and len(lock_palette[b]) else
                            extract_palette(x_hat[b], max_colours=max_colours, merge=merge) for b in range(B)])
    if probs is not None:
        tokens = mx.argmax(probs, axis=-1).reshape(B, n, n)
    else:
        logits = model.pointer_logits(feats, pal["rgb"], pal["valid"], pal["ramp"], pal["level"])
        logits = mx.where(pal["valid"].any(1)[:, None, None], logits,
                          mx.where(mx.arange(logits.shape[-1])[None, None, :] > 0,
                                   mx.array(-mx.inf, dtype=mx.float32), logits))
        tokens = mx.argmax(logits, axis=-1).reshape(B, n, n)
    return {"pal": pal["rgb"], "tokens": tokens}


# ---------------------------------------------------------------- text encoder (Qwen3-VL 27-layer cut)
_NP_DT = {"F64": np.float64, "F32": np.float32, "F16": np.float16,
          "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
          "U8": np.uint8, "U16": np.uint16, "U32": np.uint32, "U64": np.uint64,
          "BOOL": np.bool_}


def st_is_quantized(path):
    """True if the safetensors file holds mlx-quantized weights (scales/biases siblings)."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    return any(k.endswith(".scales") for k in header if k != "__metadata__")


def load_st(path, dtype=None, key_filter=None, key_map=None):
    out = {}
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        base = 8 + n
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            if key_filter and not key_filter(k):
                continue
            dt, shape, (o0, o1) = meta["dtype"], meta["shape"], meta["data_offsets"]
            f.seek(base + o0)
            buf = f.read(o1 - o0)
            if dt == "BF16":
                a = mx.array(np.frombuffer(buf, dtype=np.uint16)).view(mx.bfloat16)
            else:
                a = mx.array(np.frombuffer(buf, dtype=_NP_DT[dt]))
            a = a.reshape(shape)
            if dtype is not None and a.dtype in (mx.float32, mx.float16, mx.bfloat16):
                a = a.astype(dtype)
            out[key_map(k) if key_map else k] = a
    return out


class TextReader:
    """First 27 layers of Qwen3-VL-4B-Instruct (RD Flow 64's prompt reader), via mlx_vlm."""

    def __init__(self, text_dir, dtype=mx.bfloat16, quantize=None):
        from mlx_vlm.models.qwen3_vl.config import TextConfig
        from mlx_vlm.models.qwen3_vl.language import LanguageModel
        cfgd = json.load(open(os.path.join(text_dir, "config.json")))["text_config"]
        cfgd["num_hidden_layers"] = TEXT_LAYERS
        cfg = TextConfig(**{k: v for k, v in cfgd.items() if k in TextConfig.__dataclass_fields__})
        self.lm = LanguageModel(cfg)
        weights_file = os.path.join(text_dir, "model.safetensors")
        file_quantized = st_is_quantized(weights_file)
        if quantize and file_quantized:
            # pre-quantized checkpoint: quantize the module first so the packed
            # weight + scales + biases keys land on QuantizedLinear leaves
            nn.quantize(self.lm, group_size=64, bits=quantize)
        w = load_st(weights_file, dtype=dtype if not file_quantized else None,
                    key_filter=lambda k: (k.startswith(("embed_tokens.", "layers.", "norm."))
                                          and (not k.startswith("layers.") or int(k.split(".")[1]) < TEXT_LAYERS)),
                    key_map=lambda k: "model." + k)
        self.lm.load_weights(list(w.items()), strict=True)
        if quantize and not file_quantized:
            nn.quantize(self.lm, group_size=64, bits=quantize)
        mx.eval(self.lm.parameters())
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(text_dir)
        self.tok.padding_side = "right"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

    def __call__(self, prompts):
        e = self.tok(prompts, max_length=TEXT_LEN, truncation=True, padding="longest", return_tensors="np")
        ids = mx.array(e["input_ids"])
        attn = mx.array(e["attention_mask"]).astype(mx.bool_)
        B, L = ids.shape
        # additive causal + right-padding mask [B, 1, L, L], like HF create_causal_mask
        i = mx.arange(L)[:, None]
        j = mx.arange(L)[None, :]
        causal = mx.where(j <= i, mx.array(0.0), mx.array(-mx.inf))
        pad = mx.where(attn[:, None, :], mx.array(0.0), mx.array(-mx.inf))  # [B, 1, L]
        mask = (causal[None, None] + pad).astype(mx.bfloat16)  # embed weight is packed uint32 when q8 — never use its dtype
        pos = mx.broadcast_to(mx.arange(L, dtype=mx.int32)[None, :], (B, L))  # 2D: mrope collapses (text-only)
        h = self.lm.model(ids, mask=mask, position_ids=pos)  # applies the final norm
        # RD's extra plain rms_norm, torch F.rms_norm default eps = finfo(f32).eps
        h = mx.fast.rms_norm(h.astype(mx.float32), None, 1.1920929e-07).astype(mx.bfloat16)
        return h * attn[..., None].astype(h.dtype), attn


# ---------------------------------------------------------------- pipeline
class RDFlow64:
    def __init__(self, weights_dir, text_dtype=mx.bfloat16, text_quantize=None):
        if text_quantize is None:
            q = os.environ.get("DIFFUSIONBEAR_RDFLOW_TEXT_Q", "8")
            text_quantize = int(q) if q not in ("", "none", "bf16") else None
        self.model = PixelFlowModel(json.load(open(os.path.join(weights_dir, "config.json")))["config"])
        def _remap(k):
            for pre in ("t_mlp.", "colour.mlp.", "k."):
                if k.startswith(pre) and ".2." in k:
                    return k.replace(".2.", ".1.")
            return k
        w = load_st(os.path.join(weights_dir, "rd-flow-64.safetensors"), dtype=mx.bfloat16, key_map=_remap)
        w = {k: (v.transpose(0, 2, 3, 1) if k.endswith("conv.weight") and v.ndim == 4 else v) for k, v in w.items()}
        self.model.load_weights(list(w.items()), strict=True)
        mx.eval(self.model.parameters())
        self.text = TextReader(os.path.join(weights_dir, "text_encoder"), dtype=text_dtype, quantize=text_quantize)

    def generate(self, prompt, seed=0, steps=16, guidance=4.0, transparent=True, progress_cb=None, noise=None):
        feats, mask = self.text([prompt])
        B = 1
        if noise is None:
            noise = mx.random.normal((B, 64, 64, 4), key=mx.random.key(seed))
        bg = mx.full((B,), 2 if transparent else 1, dtype=mx.int32)
        out = sample(self.model, feats, mask, noise, bg, steps=steps, guidance=guidance,
                     progress_cb=progress_cb)
        mx.eval(out["pal"], out["tokens"])
        pal = np.array(out["pal"][0]).astype(np.uint8)
        tok = np.array(out["tokens"][0])
        return Image.fromarray(decode_np(pal, tok), "RGBA"), feats, mask, out


if __name__ == "__main__":
    import sys
    import time
    here = os.path.dirname(os.path.abspath(__file__))
    wdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "weights")
    prompt = sys.argv[2] if len(sys.argv) > 2 else "a red health potion bottle"
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, "out", "mlx.png")
    parity = os.environ.get("RDFLOW_PARITY_NPZ")  # torch parity dump: reuse its noise + compare text feats
    noise = None
    if parity:
        z = np.load(parity)
        noise = mx.array(z["noise"].astype(np.float32)[None])  # add batch dim
    t0 = time.perf_counter()
    pipe = RDFlow64(wdir)
    print("loaded", round(time.perf_counter() - t0, 1), "s", flush=True)
    t0 = time.perf_counter()
    im, feats, mask, raw = pipe.generate(prompt, seed=0, steps=16, guidance=4.0, transparent=True, noise=noise)
    print("drawn in", round(time.perf_counter() - t0, 1), "s", flush=True)
    if parity:
        z = np.load(parity)
        tf = np.array(feats[0].astype(mx.float32))
        ref = z["text"].astype(np.float32)
        d = np.abs(tf - ref)
        print("text feats: shape", tf.shape, "max abs diff", d.max(), "mean abs", d.mean(),
              "ref rms", float((ref ** 2).mean() ** 0.5), flush=True)
        np.savez(out.replace(".png", "_mlx_parity.npz"),
                 pal=np.array(raw["pal"][0]), tokens=np.array(raw["tokens"][0]))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    im.save(out)
    im.resize((512, 512), Image.NEAREST).save(out.replace(".png", "_x8.png"))
    print("saved", out, flush=True)
