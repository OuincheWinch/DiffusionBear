"""Jeveration MLX port for DiffusionBear: frozen Qwen3.5-4B backbone (mlx_vlm) with the
rank-256 Jeveration LoRA merged in, 128 decision tokens, adaLN image head, TA-TiTok BL128
512-px decoder and the CLIP ViT-L/14-336 text tower. One forward pass per image, no
denoising loop. Text-to-image only (the i2i/dense heads are not shipped).

Original: https://github.com/Carol-lyh/Jeveration (Apache-2.0), arXiv 2611.24738.

Layout of a model dir (HF repo Ouinche/Jeveration-MLX):
  weights/heads.safetensors  weights/lora.safetensors  weights/decoder512.safetensors
  weights/lat_stats.json     weights/codebook.safetensors  weights/clip_text.safetensors
  clip/vocab.json clip/merges.txt clip/tokenizer_config.json clip/special_tokens_map.json
The backbone is resolved from DIFFUSIONBEAR_JEVERATION_BACKBONE (local dir) or downloaded
from Qwen/Qwen3.5-4B at the pinned revision.
"""
import json
import math
import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image
from safetensors import safe_open
from mlx.utils import tree_flatten, tree_unflatten

BACKBONE_REPO = "Qwen/Qwen3.5-4B"
BACKBONE_REV = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def default_model_dir():
    return os.environ.get("DIFFUSIONBEAR_JEVERATION_DIR") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "jev_model")


def resolve_backbone(backbone=None, allow_downloads=True):
    backbone = backbone or os.environ.get("DIFFUSIONBEAR_JEVERATION_BACKBONE")
    if backbone:
        if os.path.isdir(backbone):
            return backbone
        raise ValueError(f"backbone path is not a directory: {backbone}")
    from huggingface_hub import snapshot_download
    if not allow_downloads:
        try:
            return snapshot_download(BACKBONE_REPO, revision=BACKBONE_REV, local_files_only=True)
        except Exception as exc:
            err = ValueError(
                "Jeveration backbone is not cached. Install it once with downloads enabled "
                "or set DIFFUSIONBEAR_JEVERATION_BACKBONE to a local Qwen3.5-4B directory."
            )
            err.error_code = "download_required"
            raise err from exc
    return snapshot_download(BACKBONE_REPO, revision=BACKBONE_REV)


def _w(model_dir, name):
    return os.path.join(model_dir, "weights", name)

NUM_CODES = 128
CODE_DIM = 64
CODEBOOK_SIZE = 8192
MASK_PROB = 0.6
STATE_NOISE = 0.1
HEAD_WIDTH, HEAD_DEPTH, HEAD_HEADS = 2048, 8, 16
COND_DIM = 512
TIME_DIM = 256
T2I_TEMPLATE = "Generate an image: {prompt}"
MAX_PROMPT_TOKENS = 128


_NP_DT = {"F64": np.float64, "F32": np.float32, "F16": np.float16,
          "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
          "U8": np.uint8, "BOOL": np.bool_}


def load_st(path, dtype=None):
    """Minimal safetensors reader (bf16 included, via uint16 bit-view); safetensors 0.8
    cannot hand bf16 tensors to numpy."""
    out = {}
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        base = 8 + n
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            dt, shape, (o0, o1) = meta["dtype"], meta["shape"], meta["data_offsets"]
            f.seek(base + o0)
            buf = f.read(o1 - o0)
            if dt == "BF16":
                a = mx.array(np.frombuffer(buf, dtype=np.uint16)).view(mx.bfloat16)
            else:
                a = mx.array(np.frombuffer(buf, dtype=_NP_DT[dt]))
            a = a.reshape(shape)
            out[k] = a.astype(dtype) if dtype is not None and a.dtype == mx.float32 else a
    return out


def sinusoid(t, dim):
    half = dim // 2
    freqs = mx.exp(-math.log(10000.0) * mx.arange(half, dtype=mx.float32) / half)
    ang = t.astype(mx.float32)[:, None] * freqs[None]
    return mx.concatenate([mx.sin(ang), mx.cos(ang)], axis=1)


def _gelu_tanh(x):
    return 0.5 * x * (1.0 + mx.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def _quickgelu(x):
    return x * mx.sigmoid(1.702 * x)


def _gelu_exact(x):
    return 0.5 * x * (1.0 + mx.erf(x / math.sqrt(2.0)))


class TimeMLP(nn.Module):
    def __init__(self, hidden, dim=TIME_DIM):
        super().__init__()
        self.l0 = nn.Linear(dim, hidden)
        self.l2 = nn.Linear(hidden, hidden)

    def __call__(self, t):
        s = sinusoid(t, TIME_DIM).astype(self.l0.weight.dtype)
        return self.l2(nn.silu(self.l0(s)))


class CondEmbed(nn.Module):
    def __init__(self, dim=COND_DIM, freq=TIME_DIM):
        super().__init__()
        self.freq = freq
        self.l0 = nn.Linear(5 * freq, dim)
        self.l2 = nn.Linear(dim, dim)

    def __call__(self, t):
        zero, one = mx.zeros_like(t), mx.ones_like(t)
        x = mx.concatenate([sinusoid(p, self.freq) for p in (t, zero, zero, zero, one)], axis=1)
        x = x.astype(self.l0.weight.dtype)
        return self.l2(nn.silu(self.l0(x)))


class HeadBlock(nn.Module):
    def __init__(self, width, heads, cdim, mlp_ratio=4):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(width, eps=1e-6, affine=False)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.n2 = nn.LayerNorm(width, eps=1e-6, affine=False)
        self.mlp0 = nn.Linear(width, mlp_ratio * width)
        self.mlp2 = nn.Linear(mlp_ratio * width, width)
        self.ada = nn.Linear(cdim, 6 * width)

    def __call__(self, x, c):
        b, n, w = x.shape
        c = c.astype(self.ada.weight.dtype)
        sh1, sc1, g1, sh2, sc2, g2 = mx.split(self.ada(nn.silu(c))[:, None, :], 6, axis=-1)
        h = self.n1(x) * (1 + sc1) + sh1
        qkv = self.qkv(h).reshape(b, n, 3, self.heads, w // self.heads).transpose(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(w // self.heads))
        x = x + g1 * self.proj(a.transpose(0, 2, 1, 3).reshape(b, n, w))
        h = self.n2(x) * (1 + sc2) + sh2
        return x + g2 * self.mlp2(_gelu_tanh(self.mlp0(h)))


class ImageHead(nn.Module):
    def __init__(self, in_dim, code_dim=CODE_DIM, n_tok=NUM_CODES, width=HEAD_WIDTH,
                 depth=HEAD_DEPTH, heads=HEAD_HEADS, cdim=COND_DIM):
        super().__init__()
        self.inp = nn.Linear(in_dim, width)
        self.zin = nn.Linear(code_dim, width)
        self.pos = mx.zeros((n_tok, width))
        self.blocks = [HeadBlock(width, heads, cdim) for _ in range(depth)]
        self.nf = nn.LayerNorm(width, eps=1e-6, affine=False)
        self.ada_f = nn.Linear(cdim, 2 * width)
        self.out = nn.Linear(width, code_dim)

    def __call__(self, hq, state, c):
        x = self.inp(hq.astype(self.inp.weight.dtype)) + self.zin(state.astype(self.zin.weight.dtype)) + self.pos
        for blk in self.blocks:
            x = blk(x, c)
        sh, sc = mx.split(self.ada_f(nn.silu(c))[:, None, :], 2, axis=-1)
        u = self.nf(x) * (1 + sc) + sh
        return self.out(u), u


class JevHeads(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.z_in = nn.Linear(CODE_DIM, hidden)
        self.z_pos = mx.zeros((NUM_CODES, hidden))
        self.mask_emb = mx.zeros((CODE_DIM,))
        self.t_mlp = TimeMLP(hidden)
        self.h_mlp = TimeMLP(hidden)
        self.cond = CondEmbed()
        self.head = ImageHead(hidden)
        self.code_head = nn.Linear(CODE_DIM, CODEBOOK_SIZE)
        self.code_wide = nn.Linear(HEAD_WIDTH, CODEBOOK_SIZE)

    def load(self, path, dtype=mx.bfloat16):
        w = {}
        for k, v in load_st(path, dtype=dtype).items():
            if k.startswith("dense_"):
                continue
            k = k.replace(".net.0.", ".l0.").replace(".net.2.", ".l2.")
            k = k.replace(".mlp.0.", ".mlp0.").replace(".mlp.2.", ".mlp2.")
            w[k] = v
        self.load_weights(list(w.items()), strict=True)


def remap_attn(k):
    k = k.replace(".attn.in_proj_weight", ".attn_in.weight")
    k = k.replace(".attn.in_proj_bias", ".attn_in.bias")
    k = k.replace(".attn.out_proj.", ".attn_out.")
    k = k.replace(".mlp.c_fc.", ".c_fc.")
    k = k.replace(".mlp.c_proj.", ".c_proj.")
    return k


def remap_clip(k):
    if k.startswith("transformer.resblocks."):
        k = k.replace("transformer.resblocks.", "resblocks.")
    return remap_attn(k)


class ClipBlock(nn.Module):
    """ResidualAttentionBlock over LND tokens. mask: additive [L,L] or None.
    gelu: "quick" for the CLIP text tower (force_quick_gelu), "exact" for TA-TiTok (nn.GELU)."""

    def __init__(self, width, heads, gelu="exact"):
        super().__init__()
        self.ln_1 = nn.LayerNorm(width)
        self.attn_in = nn.Linear(width, 3 * width)
        self.attn_out = nn.Linear(width, width)
        self.ln_2 = nn.LayerNorm(width)
        self.c_fc = nn.Linear(width, 4 * width)
        self.c_proj = nn.Linear(4 * width, width)
        self.heads = heads
        self.act = _quickgelu if gelu == "quick" else _gelu_exact

    def __call__(self, x, mask):
        l_, b_, w_ = x.shape
        h = self.ln_1(x)
        q, k, v = mx.split(self.attn_in(h), 3, axis=-1)
        hd = w_ // self.heads
        q = q.reshape(l_, b_, self.heads, hd).transpose(1, 2, 0, 3)
        k = k.reshape(l_, b_, self.heads, hd).transpose(1, 2, 0, 3)
        v = v.reshape(l_, b_, self.heads, hd).transpose(1, 2, 0, 3)
        a = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=1.0 / math.sqrt(hd), mask=None if mask is None else mask[None, None])
        a = a.transpose(2, 0, 1, 3).reshape(l_, b_, w_)
        x = x + self.attn_out(a)
        h = self.ln_2(x)
        return x + self.c_proj(self.act(self.c_fc(h)))


class ClipText(nn.Module):
    """open_clip ViT-L-14-336 TEXT tower: 12 blocks, width 768, QuickGELU, causal 77."""

    def __init__(self, width=768, layers=12, heads=12):
        super().__init__()
        self.token_embedding = nn.Embedding(49408, width)
        self.positional_embedding = mx.zeros((77, width))
        self.resblocks = [ClipBlock(width, heads, gelu="quick") for _ in range(layers)]
        self.ln_final = nn.LayerNorm(width)

    def __call__(self, ids):
        x = self.token_embedding(ids) + self.positional_embedding[None]
        x = x.transpose(1, 0, 2)  # LND
        mask = mx.triu(mx.full((77, 77), -mx.inf, dtype=mx.float32), k=1)
        for blk in self.resblocks:
            x = blk(x, mask)
        x = x.transpose(1, 0, 2)
        return self.ln_final(x)


class TatitokDecoder(nn.Module):
    """TA-TiTok BL128 VQ decoder, 512px, vit_dec large (width 1024, 24 layers, 16 heads), non-legacy."""

    def __init__(self, width=1024, layers=24, heads=16, grid=32, nlatent=128, token=64, patch=16):
        super().__init__()
        self.width, self.grid, self.nlatent, self.patch = width, grid, nlatent, patch
        self.decoder_embed = nn.Linear(token, width)
        self.class_embedding = mx.zeros((1, width))
        self.positional_embedding = mx.zeros((grid * grid + 1, width))
        self.mask_token = mx.zeros((1, 1, width))
        self.latent_token_positional_embedding = mx.zeros((nlatent, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = [ClipBlock(width, heads, gelu="exact") for _ in range(layers)]
        self.ln_post = nn.LayerNorm(width)
        self.text_guidance_proj = nn.Linear(768, width)
        self.text_guidance_positional_embedding = mx.zeros((77, width))
        self.ffn0 = nn.Conv2d(width, patch * patch * 3, 1)   # mlx conv: weight [out, kh, kw, in], input NHWC
        self.conv_out = nn.Conv2d(3, 3, 3, padding=1)

    def load(self, path, dtype=mx.bfloat16):
        dw = {}
        for k, v in load_st(path, dtype=dtype).items():
            k = remap_attn(k).replace("ffn.0.", "ffn0.")
            if k.endswith(".weight") and v.ndim == 4:
                v = v.transpose(0, 2, 3, 1)  # torch [out,in,kh,kw] -> mlx [out,kh,kw,in]
            dw[k] = v
        self.load_weights(list(dw.items()), strict=True)

    def __call__(self, z, tg):
        # z [N, 64, 1, 128] -> NLD
        n = z.shape[0]
        x = z.reshape(n, CODE_DIM, NUM_CODES).transpose(0, 2, 1)
        x = self.decoder_embed(x)
        mask_tokens = mx.broadcast_to(self.mask_token, (n, self.grid ** 2, self.width))
        cls = mx.broadcast_to(self.class_embedding, (n, 1, self.width))
        mask_tokens = mx.concatenate([cls, mask_tokens], axis=1) + self.positional_embedding[None]
        x = x + self.latent_token_positional_embedding[None, : self.nlatent]
        x = mx.concatenate([mask_tokens, x], axis=1)
        tg = self.text_guidance_proj(tg) + self.text_guidance_positional_embedding[None]
        x = mx.concatenate([x, tg], axis=1)
        x = self.ln_pre(x)
        x = x.transpose(1, 0, 2)  # LND
        for blk in self.transformer:
            x = blk(x, None)
        x = x.transpose(1, 0, 2)
        x = x[:, 1:1 + self.grid ** 2]
        x = self.ln_post(x)
        # torch: x.permute(0,2,1).reshape(n, width, grid, grid) == mlx NHWC reshape of [n, L, D]
        x = x.reshape(n, self.grid, self.grid, self.width)  # [n, gh, gw, D]
        x = self.ffn0(x)  # [n, grid, grid, p*p*3], channel = i*(p*3) + j*3 + c (torch 'b (p1 p2 c) h w')
        p = self.patch
        x = x.reshape(n, self.grid, self.grid, p, p, 3)      # [n, h, w, i, j, c]
        x = x.transpose(0, 1, 3, 2, 4, 5)                    # [n, h, i, w, j, c]
        x = x.reshape(n, self.grid * p, self.grid * p, 3)    # [n, H, W, 3]
        return self.conv_out(x)  # [N, 512, 512, 3]


class JeverationMLX:
    def __init__(self, quantize=None, backbone=None, model_dir=None, allow_downloads=True):
        model_dir = model_dir or default_model_dir()
        backbone = resolve_backbone(backbone, allow_downloads=allow_downloads)
        w = lambda name: _w(model_dir, name)
        from mlx_vlm import load as vlm_load
        print("[jev] loading backbone…", flush=True)
        # Keep checkpoint tensors lazy until the per-layer LoRA merge/quantization
        # materializes them progressively. Eager loading peaks about 1.4 GiB higher
        # in footprint on 16 GB machines without changing the generated image.
        model, _ = vlm_load(backbone, lazy=True)
        self.lm = model.language_model.model
        try:
            del model.vision_tower  # t2i never touches the vision tower
        except Exception:
            pass
        del model
        lora = load_st(w("lora.safetensors"))
        params = dict(tree_flatten(self.lm.parameters()))
        nmerged = 0
        for k in list(lora.keys()):
            if not k.endswith(".lora_A"):
                continue
            wkey = k[:-len(".lora_A")][len("lm."):] + ".weight"
            if wkey in params:
                bk = k[:-len("_A")] + "_B"
                # Materialize each merged tensor immediately: MLX is lazy, so without
                # per-tensor eval the whole merge+quantize graph (~20 GB on a 16 GB
                # machine) materializes in a single mx.eval and the kernel kills the
                # process. Dropping the LoRA tensors and original weights as we go
                # keeps the peak close to the resident bf16 backbone.
                merged = params[wkey] + (lora[bk] @ lora[k]).astype(params[wkey].dtype)
                mx.eval(merged)
                params[wkey] = merged
                # Replace the module weight immediately: keeping every original bf16
                # tensor referenced until the end retains backbone(bf16) plus merged
                # copies and was measured as the main 13.7 GiB MLX peak on macOS.
                self.lm.update(tree_unflatten([(wkey, merged)]))
                del lora[k], lora[bk]
                nmerged += 1
        del lora
        self.lm.update(tree_unflatten(list(params.items())))
        mx.eval(self.lm.parameters())
        del params
        print(f"[jev] merged {nmerged} LoRA adapters", flush=True)
        if quantize:
            # Quantize one transformer layer at a time and materialize before moving
            # on, so the bf16 originals are freed progressively instead of peaking at
            # backbone(bf16) + backbone(qN) simultaneously.
            for layer in self.lm.layers:
                nn.quantize(layer, group_size=64, bits=quantize)
                mx.eval(layer.parameters())
            print(f"[jev] backbone quantized q{quantize}", flush=True)
        mx.eval(self.lm.parameters())

        self.hidden = self.lm.args.hidden_size
        self.head_dtype = mx.bfloat16  # reference runs heads+decoder in bf16 under cuda autocast
        self.heads = JevHeads(self.hidden)
        self.heads.load(w("heads.safetensors"), dtype=self.head_dtype)
        stats = json.load(open(w("lat_stats.json")))
        self.codebook = load_st(w("codebook.safetensors"))["quantize.embedding.weight"]  # [8192, 64]
        self.codebook_std = (self.codebook - mx.array(stats["lat_mean"])[None]) / mx.array(stats["lat_std"])[None]
        self.decoder = TatitokDecoder()
        self.decoder.load(w("decoder512.safetensors"), dtype=self.head_dtype)
        self.clip = ClipText()
        # clip_text.safetensors already holds only the text tower, under raw open_clip key names;
        # stored bf16, upcast to fp32 as the reference runs the text tower in its native fp32
        cw = {remap_clip(k): v.astype(mx.float32) for k, v in load_st(w("clip_text.safetensors")).items()}
        self.clip.load_weights(list(cw.items()), strict=True)
        from transformers import AutoTokenizer, CLIPTokenizer
        self.tok = AutoTokenizer.from_pretrained(backbone)
        # NOTE: transformers 5.x ignores vocab_file=/merges_file= kwargs; from_pretrained on the
        # repo dir loads them correctly (verified identical to open_clip's SimpleTokenizer).
        self.ctok = CLIPTokenizer.from_pretrained(os.path.join(model_dir, "clip"))
        marker = "\u0000PROMPT\u0000"
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": T2I_TEMPLATE.format(prompt=marker)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        head, tail = text.split(marker)
        self.head_ids = self.tok(head, add_special_tokens=False)["input_ids"]
        self.tail_ids = self.tok(tail, add_special_tokens=False)["input_ids"]
        mx.eval(self.heads.parameters(), self.decoder.parameters(), self.clip.parameters())

    def encode_prompt(self, prompt):
        ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        return self.head_ids + [int(t) for t in ids[:MAX_PROMPT_TOKENS]] + self.tail_ids

    def backbone(self, h_in, fa_mask, pos):
        pe = None
        for layer in self.lm.layers:
            if not layer.is_linear:
                if not layer.self_attn.rotary_emb.fused_apply:
                    pe = layer.self_attn.rotary_emb(h_in, pos)
                break
        h = h_in
        for layer in self.lm.layers:
            m = None if layer.is_linear else fa_mask
            h = layer(h, mask=m, cache=None, position_ids=pos, position_embeddings=pe)
        return self.lm.norm(h)

    def forward_codes(self, ids, state, t):
        """ids [1, Lp] int, state [1, N, C] float32, t [1] float32 -> (h, proj, u, logits)."""
        emb = self.lm.embed_tokens(ids)
        b, lp = 1, ids.shape[1]
        L = lp + NUM_CODES
        hd = self.head_dtype
        state = state.astype(hd)
        t = t.astype(hd)
        tc = (self.heads.t_mlp(t) + self.heads.h_mlp(mx.zeros_like(t)))[:, None, :]
        c = self.heads.cond(t)
        tail = (self.heads.z_in(state) + self.heads.z_pos[None] + tc).astype(emb.dtype)
        h_in = mx.concatenate([emb, tail], axis=1)
        i = mx.arange(L)[:, None]
        j = mx.arange(L)[None, :]
        allowed = (j <= i) | (j >= L - NUM_CODES)
        fa_mask = mx.where(allowed, mx.array(0.0), mx.array(-mx.inf)).astype(h_in.dtype)[None, None]
        pos = mx.arange(L)[None, :]
        h = self.backbone(h_in, fa_mask, pos)
        hq = h[:, -NUM_CODES:].astype(hd)
        proj, u = self.heads.head(hq, state, c)
        logits = (self.heads.code_head(proj.astype(self.heads.code_head.weight.dtype)).astype(mx.float32)
                  + self.heads.code_wide(u.astype(self.heads.code_wide.weight.dtype)).astype(mx.float32))
        return h, proj, u, logits

    def sample_codes(self, prompt, seed):
        key = mx.random.key(seed)
        ids = mx.array([self.encode_prompt(prompt)])
        b = 1
        masked = mx.random.uniform(shape=(b, NUM_CODES), key=key) < MASK_PROB
        codes_rand = mx.random.randint(0, CODEBOOK_SIZE, (b, NUM_CODES), key=key)
        state = mx.where(masked[..., None], self.heads.mask_emb[None, None, :].astype(mx.float32),
                         self.codebook_std[codes_rand])
        state = math.sqrt(1 - STATE_NOISE ** 2) * state + STATE_NOISE * mx.random.normal(state.shape, key=key)
        t = masked.astype(mx.float32).mean(axis=1)
        _, _, _, logits = self.forward_codes(ids, state.astype(mx.float32), t)
        return mx.random.categorical(logits, axis=-1, key=key)  # [b, 128]

    def decode(self, codes, prompt):
        dd = self.decoder.decoder_embed.weight.dtype
        z = self.codebook[codes].transpose(0, 2, 1)[:, :, None, :]  # [1, 64, 1, 128]
        ids = self.ctok(prompt, padding="max_length", max_length=77, truncation=True,
                        return_tensors="np")["input_ids"]
        tg = self.clip(mx.array(ids))  # [1, 77, 768], fp32 (open_clip weights are fp32)
        return self.decoder(z.astype(dd), tg.astype(dd))

    def text_to_image(self, prompt, seed=0):
        codes = self.sample_codes(prompt, seed)
        mx.eval(codes)
        img = self.decode(codes, prompt)
        mx.eval(img)
        arr = mx.clip(img[0].astype(mx.float32), 0, 1)  # [512, 512, 3]
        return Image.fromarray((np.array(arr) * 255).round().astype(np.uint8))


if __name__ == "__main__":
    import sys
    import time
    quant = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else None
    prompt = sys.argv[2] if len(sys.argv) > 2 else "A lone pine tree on a small island in a calm lake at dawn."
    out = sys.argv[3] if len(sys.argv) > 3 else "out.png"
    t0 = time.time()
    j = JeverationMLX(quantize=quant)
    print("[jev] total load", round(time.time() - t0, 1), "s", flush=True)
    t0 = time.time()
    img = j.text_to_image(prompt, seed=0)
    print("[jev] gen in", round(time.time() - t0, 1), "s", flush=True)
    img.save(out)
    print("saved", out, flush=True)
