"""Elementwise fusions for the MOSS fp16-compute / fp32-residual path.

These functions accept arrays only: passing an nn.Module through mx.compile
turns it into a dict and breaks method lookup. MOSSImageBlock guards every
call so the eager implementation remains the fallback for other dtypes/eps.
"""
from __future__ import annotations

import mlx.core as mx

_FP16_MAX = float(mx.finfo(mx.float16).max)


@mx.compile
def clip_fp16_to_fp32(value: mx.array) -> mx.array:
    """Same clip and cast as MOSSImageBlock._to_stream for fp16 -> fp32."""
    return mx.clip(value, -_FP16_MAX, _FP16_MAX).astype(mx.float32)


@mx.compile
def norm_modulate_fp16(
    value: mx.array,
    weight: mx.array,
    scale: mx.array,
    shift: mx.array,
) -> mx.array:
    """RMSNorm(eps=1e-6), modulation, then the fp16 compute cast."""
    normalized = mx.fast.rms_norm(value, weight, 1e-6)
    return (normalized * (1.0 + scale) + shift).astype(mx.float16)


@mx.compile
def qk_rope_fp16(value: mx.array, weight: mx.array, rope: mx.array) -> mx.array:
    """Q/K RMSNorm(eps=1e-6), RoPE, SDPA layout transpose, fp16 cast."""
    value = mx.fast.rms_norm(value, weight, 1e-6)
    sin, cos = mx.split(rope, 2, axis=-1)
    sin = mx.expand_dims(mx.concatenate([sin, sin], axis=-1), axis=-2)
    cos = mx.expand_dims(mx.concatenate([cos, cos], axis=-1), axis=-2)
    a, b = mx.split(value, 2, axis=-1)
    value = value * cos + mx.concatenate([-b, a], axis=-1) * sin
    return mx.transpose(value, (0, 2, 1, 3)).astype(mx.float16)


@mx.compile
def residual_fp16(value: mx.array, projected: mx.array, gate: mx.array) -> mx.array:
    """Clip/cast an fp16 projection to fp32, then apply gate and residual."""
    projected = mx.clip(projected, -_FP16_MAX, _FP16_MAX).astype(mx.float32)
    return value + projected * gate
