"""Native, mask-conditioned Moebius inference (general checkpoint, 512 px)."""

import math
import threading
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

from moebius_assets import GUIDANCE, SIZE, STEPS

_VAE_SCALE = 0.13025
_ALPHAS = np.cumprod(1 - np.linspace(math.sqrt(0.00085), math.sqrt(0.012), 1000) ** 2)
_TIMESTEPS = tuple(range(950, -1, -50))


@mx.compile
def _compiled_group_norm_32(
    x: mx.array, weight: mx.array, bias: mx.array, eps: float
) -> mx.array:
    shape = x.shape
    y = (
        x.reshape(shape[0], -1, 32, shape[-1] // 32)
        .transpose(0, 2, 1, 3)
        .reshape(shape[0], 32, -1)
    )
    y = mx.fast.layer_norm(y, None, None, eps)
    y = (
        y.reshape(shape[0], 32, -1, shape[-1] // 32)
        .transpose(0, 2, 1, 3)
        .reshape(shape)
    )
    return y * weight + bias


@mx.compile
def _compiled_moebius_cfg_ddim(
    latents: mx.array,
    raw_unet_2b: mx.array,
    guidance: float,
    inv_sqrt_a: float,
    sqrt_one_minus_a: float,
    sqrt_p: float,
    sqrt_one_minus_p: float,
) -> mx.array:
    uncond, cond = mx.split(raw_unet_2b.astype(mx.float32), 2)
    noise = uncond + guidance * (cond - uncond)
    clean = (latents - sqrt_one_minus_a * noise) * inv_sqrt_a
    return sqrt_p * clean + sqrt_one_minus_p * noise


def _ddim(sample, noise, timestep, previous):
    a = _ALPHAS[timestep]
    p = _ALPHAS[previous] if previous >= 0 else 1.0
    clean = (sample - math.sqrt(1 - a) * noise) / math.sqrt(a)
    return math.sqrt(p) * clean + math.sqrt(1 - p) * noise


def _upsample(x):
    return mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2)


def _prepare_mask(mask):
    pixels = np.asarray(mask.convert("L")) >= 128
    if mask.size != (SIZE, SIZE):
        mask = Image.fromarray(pixels.astype(np.float32))
        pixels = np.asarray(mask.resize((SIZE, SIZE), Image.Resampling.BOX)) > 0
    latent = pixels.reshape(SIZE // 8, 8, SIZE // 8, 8).any(axis=(1, 3))
    if not latent.any():
        from fill import FillError

        raise FillError("mask is empty at Moebius render resolution; paint a larger region")
    return pixels[None, :, :, None], latent[None, :, :, None]


class _Weights:
    def __init__(self, path, dtype):
        self.data = {}
        for key, tensor in mx.load(str(path)).items():
            if key.endswith(".num_batches_tracked"):
                continue
            if key.endswith(".weight") and tensor.ndim in (4, 5):
                tensor = tensor.transpose(0, *range(2, tensor.ndim), 1)
            self.data[key] = mx.contiguous(tensor.astype(mx.float32 if key.endswith(".running_var") else dtype))
        mx.eval(*self.data.values())
        self.batch_affine = {}
        for key, tensor in self.data.items():
            if key.endswith(".running_var"):
                p = key.removesuffix(".running_var")
                scale = self.data[p + ".weight"].astype(mx.float32) * mx.rsqrt(tensor.astype(mx.float32) + 1e-5)
                shift = self.data[p + ".bias"].astype(mx.float32) - self.data[p + ".running_mean"].astype(mx.float32) * scale
                self.batch_affine[p] = (scale.astype(dtype), shift.astype(dtype))
        mx.eval(*(a for terms in self.batch_affine.values() for a in terms))

    def conv(self, x, p, *, stride=1, padding=None, groups=1):
        w = self.data[p + ".weight"]
        if padding is None:
            padding = w.shape[1] // 2
        y = mx.conv2d(x, w, stride=stride, padding=padding, groups=groups)
        bias = self.data.get(p + ".bias")
        return y if bias is None else y + bias

    def linear(self, x, p):
        y = x @ self.data[p + ".weight"].T
        bias = self.data.get(p + ".bias")
        return y if bias is None else y + bias

    def group(self, x, p, eps=1e-5):
        return _compiled_group_norm_32(
            x, self.data[p + ".weight"], self.data[p + ".bias"], eps
        )

    def layer(self, x, p):
        return mx.fast.layer_norm(x, self.data[p + ".weight"], self.data[p + ".bias"], 1e-5)

    def batch(self, x, p):
        scale, shift = self.batch_affine[p]
        return x * scale + shift


class _UNet(_Weights):
    def __init__(self, path, dtype):
        super().__init__(path, dtype)
        ids = mx.array([list(range(10, 20)), list(range(10))])
        hidden = self.linear(self.data["embedding_layer.weight"][ids], "diff_model.encoder_hid_proj")
        self.cross = {}
        for key in self.data:
            if key.endswith(".attn2.rel_pos_emb"):
                p = key.removesuffix(".rel_pos_emb")
                k = self.linear(hidden, p + ".to_k")
                v = self.batch(self.linear(hidden, p + ".to_v"), p + ".norm_v")
                content = mx.softmax(k.transpose(0, 2, 1), axis=-1) @ v
                rel = self.data[key][..., 0].transpose(0, 2, 1)
                n, dk, tokens = rel.shape
                pos = (rel.reshape(n * dk, tokens)[None] @ v).reshape(2, n, dk, -1)
                self.cross[p] = content, pos
        frequencies = mx.exp(-math.log(10000) * mx.arange(160, dtype=mx.float32) / 160)
        t = mx.array(_TIMESTEPS, dtype=mx.float32)[:, None] * frequencies
        t = mx.concatenate((mx.cos(t), mx.sin(t)), axis=-1).astype(dtype)
        t = nn.silu(self.linear(t, "diff_model.time_embedding.linear_1"))
        self.time = nn.silu(self.linear(t, "diff_model.time_embedding.linear_2"))
        mx.eval(self.time, *(a for terms in self.cross.values() for a in terms))

    def _depth(self, x, p):
        y = self.conv(x, p + ".conv_dw", groups=x.shape[-1])
        y = self.conv(nn.relu(self.batch(y, p + ".bn1")), p + ".conv_pw")
        y = self.batch(y, p + ".bn2")
        return x + y if x.shape[-1] == y.shape[-1] else y

    def _resnet(self, x, time, p):
        y = self._depth(nn.silu(self.group(x, p + ".norm1")), p + ".conv1")
        y = y + self.linear(time, p + ".time_emb_proj")
        y = self._depth(nn.silu(self.group(y, p + ".norm2")), p + ".conv2")
        skip = self.conv(x, p + ".conv_shortcut") if p + ".conv_shortcut.weight" in self.data else x
        return y + skip

    def _lambda(self, x, p, *, cross):
        b, h, w, c = x.shape
        n, d = h * w, c // 8
        q = self.batch(self.conv(x, p + ".to_q"), p + ".norm_q").reshape(b, n, 8, d)
        if cross:
            content, pos = self.cross[p]
        else:
            k = self.conv(x, p + ".to_k").reshape(b, n, d).transpose(0, 2, 1)
            v = self.batch(self.conv(x, p + ".to_v"), p + ".norm_v")
            content = mx.softmax(k, axis=-1) @ v.reshape(b, n, d)
            kernel = self.data[p + ".pos_conv.weight"]
            v = v.transpose(0, 3, 1, 2)[..., None]
            pos = mx.conv3d(v, kernel, padding=(0, 7, 7)) + self.data[p + ".pos_conv.bias"]
            pos = pos.reshape(b, d, n, d).transpose(0, 2, 3, 1)
        y = q.reshape(b, n * 8, d) @ content
        return (y.reshape(b, n, 8, d) + q @ pos).reshape(b, h, w, c)

    def _transformer(self, x, p):
        y = self.conv(self.group(x, p + ".norm", 1e-6), p + ".proj_in")
        t = p + ".transformer_blocks.0"
        y = y + self._lambda(self.layer(y, t + ".norm1"), t + ".attn1", cross=False)
        y = y + self._lambda(self.layer(y, t + ".norm2"), t + ".attn2", cross=True)
        f = t + ".ff"
        z = nn.silu(self.conv(self.layer(y, t + ".norm3"), f + ".inverted_conv.conv"))
        z = self.conv(z, f + ".depth_conv.conv", groups=z.shape[-1])
        a, gate = mx.split(z, 2, axis=-1)
        y = y + self.conv(a * nn.silu(gate), f + ".point_conv.conv")
        return x + self.conv(y, p + ".proj_out")

    def __call__(self, x, step):
        p = "diff_model"
        time = self.time[step]
        x = self._depth(x, p + ".conv_in")
        skips = [x]
        for i in range(3):
            s = f"{p}.down_blocks.{i}"
            for j in range(2):
                x = self._resnet(x, time, f"{s}.resnets.{j}")
                x = self._transformer(x, f"{s}.attentions.{j}")
                skips.append(x)
            if i < 2:
                x = self.conv(x, s + ".downsamplers.0.conv", stride=2)
                skips.append(x)
        for i in range(3):
            s = f"{p}.up_blocks.{i}"
            for j in range(3):
                x = self._resnet(mx.concatenate((x, skips.pop()), axis=-1), time, f"{s}.resnets.{j}")
                x = self._transformer(x, f"{s}.attentions.{j}")
            if i < 2:
                x = self.conv(_upsample(x), s + ".upsamplers.0.conv")
        return self._depth(nn.silu(self.group(x, p + ".conv_norm_out")), p + ".conv_out")


class _VAE(_Weights):
    def _resnet(self, x, p):
        y = self.conv(nn.silu(self.group(x, p + ".norm1", 1e-6)), p + ".conv1")
        y = self.conv(nn.silu(self.group(y, p + ".norm2", 1e-6)), p + ".conv2")
        skip = self.conv(x, p + ".conv_shortcut") if p + ".conv_shortcut.weight" in self.data else x
        return y + skip

    def _mid(self, x, p):
        x = self._resnet(x, p + ".resnets.0")
        a = p + ".attentions.0"
        b, h, w, c = x.shape
        y = self.group(x, a + ".group_norm", 1e-6).reshape(b, h * w, c)
        q, k, v = (self.linear(y, a + ".to_" + n)[:, None] for n in ("q", "k", "v"))
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=c ** -0.5)[:, 0]
        x = x + self.linear(y, a + ".to_out.0").reshape(b, h, w, c)
        return self._resnet(x, p + ".resnets.1")

    def encode(self, x, key):
        x = self.conv(x, "encoder.conv_in")
        for i in range(4):
            s = f"encoder.down_blocks.{i}"
            for j in range(2):
                x = self._resnet(x, f"{s}.resnets.{j}")
            if i < 3:
                x = mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)])
                x = self.conv(x, s + ".downsamplers.0.conv", stride=2, padding=0)
        x = self._mid(x, "encoder.mid_block")
        x = self.conv(nn.silu(self.group(x, "encoder.conv_norm_out", 1e-6)), "encoder.conv_out")
        mean, logvar = mx.split(self.conv(x, "quant_conv").astype(mx.float32), 2, axis=-1)
        noise = mx.random.normal(mean.shape, key=key)
        return (mean + mx.exp(0.5 * mx.clip(logvar, -30, 20)) * noise) * _VAE_SCALE

    def decode(self, x):
        x = self.conv(x / _VAE_SCALE, "post_quant_conv")
        x = self._mid(self.conv(x, "decoder.conv_in"), "decoder.mid_block")
        for i in range(4):
            s = f"decoder.up_blocks.{i}"
            for j in range(3):
                x = self._resnet(x, f"{s}.resnets.{j}")
            if i < 3:
                x = self.conv(_upsample(x), s + ".upsamplers.0.conv")
        return self.conv(nn.silu(self.group(x, "decoder.conv_norm_out", 1e-6)), "decoder.conv_out")


class MoebiusCancelled(Exception):
    pass


class Moebius:
    def __init__(self, unet_path: Path, vae_path: Path, *, dtype=mx.float16):
        self.dtype = dtype
        self.unet = _UNet(unet_path, dtype)
        self.vae = _VAE(vae_path, dtype)
        self._lock = threading.Lock()

    def erase(self, image, mask, *, seed=0, progress_cb=None, phase_cb=None, cancel_event=None):
        with self._lock:
            return self._erase(image, mask, seed, progress_cb, phase_cb, cancel_event)

    def _erase(self, image, mask, seed, progress_cb, phase_cb, cancel_event):
        def phase(name):
            if cancel_event is not None and cancel_event.is_set():
                raise MoebiusCancelled()
            if phase_cb:
                phase_cb(name)

        target = (SIZE, SIZE)
        phase("encoding")
        image = image.convert("RGB").resize(target, Image.Resampling.LANCZOS)
        x = mx.array(np.asarray(image)[None], dtype=self.dtype) / 127.5 - 1
        pixels, latent = _prepare_mask(mask)
        m = mx.array(pixels, dtype=self.dtype)
        latent_mask = mx.array(latent, dtype=self.dtype)
        masked_key, noise_key, offset_key = mx.random.split(mx.random.key(seed % (2**32)), 3)
        masked = self.vae.encode(x * (1 - m), masked_key).astype(self.dtype)
        cond_tail = mx.broadcast_to(
            mx.concatenate((latent_mask, masked), axis=-1),
            (2, SIZE // 8, SIZE // 8, 5),
        )
        mx.eval(cond_tail)
        latents = mx.random.normal((1, SIZE // 8, SIZE // 8, 4), key=noise_key)
        latents = latents + 0.0357 * mx.random.normal((1, 1, 1, 4), key=offset_key)
        phase("denoising")
        for i, t in enumerate(_TIMESTEPS):
            if cancel_event is not None and cancel_event.is_set():
                raise MoebiusCancelled()
            unet_in = mx.concatenate(
                (mx.broadcast_to(latents.astype(self.dtype), (2, SIZE // 8, SIZE // 8, 4)), cond_tail),
                axis=-1,
            )
            previous = _TIMESTEPS[i + 1] if i + 1 < STEPS else -1
            a = float(_ALPHAS[t])
            p = float(_ALPHAS[previous]) if previous >= 0 else 1.0
            latents = _compiled_moebius_cfg_ddim(
                latents,
                self.unet(unet_in, i),
                GUIDANCE,
                mx.array(1.0 / math.sqrt(a), dtype=mx.float32),
                mx.array(math.sqrt(1.0 - a), dtype=mx.float32),
                mx.array(math.sqrt(p), dtype=mx.float32),
                mx.array(math.sqrt(1.0 - p), dtype=mx.float32),
            )
            mx.eval(latents)
            if progress_cb:
                progress_cb(i)
        phase("decoding")
        rgb = self.vae.decode(latents.astype(self.dtype)).astype(mx.float32)
        rgb = mx.clip((rgb[0] + 1) * 127.5, 0, 255).astype(mx.uint8)
        return Image.fromarray(np.array(rgb))
