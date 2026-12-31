import math

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map

from .fused_ops import clip_fp16_to_fp32, norm_modulate_fp16, qk_rope_fp16, residual_fp16
from .rope import rotate_half


def _cast_floating(value, dtype: mx.Dtype):
    if isinstance(value, mx.array) and mx.issubdtype(value.dtype, mx.floating) and value.dtype != dtype:
        return value.astype(dtype)
    return value


@mx.compile
def situ(hidden: mx.array, gate: mx.array) -> mx.array:
    return (4.0 * mx.tanh(gate / 4.0) * mx.sigmoid(gate)) * (25.0 * mx.tanh(hidden / 25.0))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self.weight, self.eps)


class MOSSImageBlock(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, heads: int):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        # Linear layers (proj_q, k, v, o, ffn_up_gate, ffn_down)
        self.proj_q = nn.Linear(dim, dim, bias=False)
        self.proj_k = nn.Linear(dim, dim, bias=False)
        self.proj_v = nn.Linear(dim, dim, bias=False)
        self.proj_o = nn.Linear(dim, dim, bias=False)
        self.proj_ffn_up_gate = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.proj_ffn_down = nn.Linear(ffn_dim, dim, bias=False)
        self._compute_dtype: mx.Dtype | None = None

    def apply_compute_precision(self, dtype: mx.Dtype | None) -> None:
        if dtype is None:
            self._compute_dtype = None
            return
        if dtype != mx.float16:
            raise ValueError(f"Unsupported compute precision {dtype}; supported: mx.float16 (or None).")
        for linear in (
            self.proj_q,
            self.proj_k,
            self.proj_v,
            self.proj_o,
            self.proj_ffn_up_gate,
            self.proj_ffn_down,
        ):
            linear.update(tree_map(lambda v: _cast_floating(v, dtype), linear.parameters()))
        self._compute_dtype = dtype

    def _to_compute(self, x: mx.array) -> mx.array:
        if self._compute_dtype is None or x.dtype == self._compute_dtype or not mx.issubdtype(x.dtype, mx.floating):
            return x
        return x.astype(self._compute_dtype)

    def _to_stream(self, x: mx.array, stream_dtype: mx.Dtype) -> mx.array:
        if self._compute_dtype is None:
            return x
        if self._compute_dtype == mx.float16 and stream_dtype == mx.float32 and x.dtype == mx.float16:
            return clip_fp16_to_fp32(x)
        limit = float(mx.finfo(self._compute_dtype).max)
        return mx.clip(x, -limit, limit).astype(stream_dtype)

    def _use_fused_fp16(self, x: mx.array, rope: mx.array, modulation: mx.array) -> bool:
        if (
            self._compute_dtype is None
            or self._compute_dtype != mx.float16
            or x.dtype != mx.float32
            or rope.dtype != mx.float32
            or modulation.dtype != mx.float32
        ):
            return False
        # The fused helpers pin eps=1e-6. Only the norm weight dtypes validated
        # against eager (fp32 in unit tests, bf16 in the real checkpoint) enter
        # this fast path; any other dtype/eps keeps the eager implementation.
        return all(
            norm.eps == 1e-6 and norm.weight.dtype in (mx.float32, mx.bfloat16)
            for norm in (self.norm1, self.norm2, self.q_norm, self.k_norm)
        )

    def __call__(self, x: mx.array, rope: mx.array, modulation: mx.array) -> mx.array:
        if self._use_fused_fp16(x, rope, modulation):
            return self._call_fused_fp16(x, rope, modulation)
        return self._call_eager(x, rope, modulation)

    def _call_fused_fp16(self, x: mx.array, rope: mx.array, modulation: mx.array) -> mx.array:
        shift_a = modulation[:, 0:1, :]
        scale_a = modulation[:, 1:2, :]
        gate_a = modulation[:, 2:3, :]
        shift_f = modulation[:, 3:4, :]
        scale_f = modulation[:, 4:5, :]
        gate_f = modulation[:, 5:6, :]

        y = norm_modulate_fp16(x, self.norm1.weight, scale_a, shift_a)
        q = self.proj_q(y)
        k = self.proj_k(y)
        v = self.proj_v(y)
        batch, length, _ = q.shape
        q = mx.reshape(q, (batch, length, self.heads, self.head_dim))
        k = mx.reshape(k, (batch, length, self.heads, self.head_dim))
        v = mx.reshape(v, (batch, length, self.heads, self.head_dim))
        q = qk_rope_fp16(q, self.q_norm.weight, rope)
        k = qk_rope_fp16(k, self.k_norm.weight, rope)
        v = mx.transpose(v, (0, 2, 1, 3))
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = mx.reshape(mx.transpose(attn, (0, 2, 1, 3)), (batch, length, self.dim))
        x = residual_fp16(x, self.proj_o(attn), gate_a)

        y = norm_modulate_fp16(x, self.norm2.weight, scale_f, shift_f)
        up_gate = self.proj_ffn_up_gate(y)
        hidden, gate = mx.split(up_gate, 2, axis=-1)
        return residual_fp16(x, self.proj_ffn_down(situ(hidden, gate)), gate_f)

    def _call_eager(self, x: mx.array, rope: mx.array, modulation: mx.array) -> mx.array:
        stream_dtype = x.dtype
        # modulation: (B, 6, dim)
        shift_a = modulation[:, 0:1, :]
        scale_a = modulation[:, 1:2, :]
        gate_a  = modulation[:, 2:3, :]
        shift_f = modulation[:, 3:4, :]
        scale_f = modulation[:, 4:5, :]
        gate_f  = modulation[:, 5:6, :]

        y = self._to_compute(self.norm1(x) * (1.0 + scale_a) + shift_a)

        q = self.proj_q(y)
        k = self.proj_k(y)
        v = self.proj_v(y)

        B, L, _ = q.shape
        q = mx.reshape(q, (B, L, self.heads, self.head_dim))
        k = mx.reshape(k, (B, L, self.heads, self.head_dim))
        v = mx.reshape(v, (B, L, self.heads, self.head_dim))

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = rotate_half(q, rope)
        k = rotate_half(k, rope)

        q = self._to_compute(mx.transpose(q, (0, 2, 1, 3)))
        k = self._to_compute(mx.transpose(k, (0, 2, 1, 3)))
        v = mx.transpose(v, (0, 2, 1, 3))

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = mx.reshape(mx.transpose(attn, (0, 2, 1, 3)), (B, L, self.dim))

        x = x + self._to_stream(self.proj_o(attn), stream_dtype) * gate_a

        y2 = self._to_compute(self.norm2(x) * (1.0 + scale_f) + shift_f)
        up_gate = self.proj_ffn_up_gate(y2)
        hidden, gate = mx.split(up_gate, 2, axis=-1)

        x = x + self._to_stream(self.proj_ffn_down(situ(hidden, gate)), stream_dtype) * gate_f
        return x


class MOSSImageTextBlock(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, heads: int):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.ffn_gate = nn.Linear(dim, ffn_dim, bias=True)
        self.ffn_up = nn.Linear(dim, ffn_dim, bias=True)
        self.ffn_down = nn.Linear(ffn_dim, dim, bias=True)

    def __call__(self, x: mx.array, rope: mx.array) -> mx.array:
        qkv = self.qkv(self.norm1(x))
        q, k, v = mx.split(qkv, 3, axis=-1)

        B, L, _ = q.shape
        q = mx.reshape(q, (B, L, self.heads, self.head_dim))
        k = mx.reshape(k, (B, L, self.heads, self.head_dim))
        v = mx.reshape(v, (B, L, self.heads, self.head_dim))

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = rotate_half(q, rope)
        k = rotate_half(k, rope)

        q = mx.transpose(q, (0, 2, 1, 3))
        k = mx.transpose(k, (0, 2, 1, 3))
        v = mx.transpose(v, (0, 2, 1, 3))

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = mx.reshape(mx.transpose(attn, (0, 2, 1, 3)), (B, L, self.dim))

        x = x + self.proj(attn)
        y = self.norm2(x)
        x = x + self.ffn_down(situ(self.ffn_up(y), self.ffn_gate(y)))
        return x
