"""One memory policy for every DiffusionBear engine family.

Each table entry restates a decision that already exists next to the line that
made it, so the tradeoffs are visible in one place and cannot drift silently:

- **SDXL** keeps both CLIP text encoders resident in the daemon and tiles the
  VAE decode at or above 768x768 (`mlx_sdxl_engine._validate_request`).
- **Qwen** keeps its text encoder for a 16 GB-friendly render and frees the
  ~4.8 GB encoder at or above 768x768 on hosts with less than 30 GB unified
  memory; larger hosts keep it resident through the tier table documented at
  `_qwen_te_residency` (`qwen_engine._should_evict_text_encoder` applies it,
  ControlNet requests keep the resolution-only rule);
  its VAE tiles whenever either side exceeds 512 px.
- **MOSS** loads its text encoder on a prompt-cache miss and always frees it
  before the transformer (`_run`'s `finally`); the diffusers VAE always has
  tiling enabled (`_get_pipeline`).
- **FIBO** also caches prompt embeddings and evicts the encoder inside the
  conditioning phase; its FLUX.2 decoder runs untiled.
- **mflux** keeps the pipeline's text encoder resident (Krea 2's q4 encoder is
  a persistent derived artifact) and assigns a 512 px tiling config after
  construction.

Memory is measured as process RSS. ``mx.get_peak_memory`` is not a memory
metric here: it has reported 24 GB on a 16 GB machine.

This module imports no MLX and no torch so the same policy can be read from the
backend and from any engine subprocess.
"""

from __future__ import annotations

import os
from typing import Callable

from engine_metrics import peak_rss_mb

# Text-encoder lifecycle after conditioning.
TE_RESIDENT = "resident"  # encoder stays loaded between requests
TE_EVICT = "evict"  # encoder is freed after conditioning at this size
TE_CACHED = "cached"  # embeddings are cached; encoder loads only on a miss

# Engine names as the dispatcher spells them; "fibo" is accepted as an alias.
_ALIASES = {"fibo": "fibo2"}

# Shared with the per-engine implementations; keep both dictionaries in sync
# with the cited functions, not with the UI model list.
TE_EVICT_MIN_PIXELS = 768 * 768
QWEN_VAE_MIN_SIDE = 512

# --- Qwen text-encoder host-RAM tiers --------------------------------------
#
# The resolution rule frees the ~4.8 GB Qwen text encoder once a render reaches
# 768x768. That is the correct trade on a 16 GB host: activations at that size
# swap unless the encoder goes. On a larger host the trade flips -- a warm
# request that has to surgically reload the encoder pays seconds of load time,
# while the render's activations fit next to the full ~11 GB resident pack
# (the registry's ``resident_gb`` for the Qwen family), so keeping the encoder
# resident is free performance. Three tiers, documented for the 16/32/64/96 GB
# machines the policy is expected to run on:
#
#   < 30 GB   (8/16/24 GB tiers): resolution-only eviction, byte-for-byte the
#             legacy rule. The simulated 16 GB tier is the machine the rule
#             was measured on; it must never change through this policy.
#   30-64 GB  (the 32 GB tier): the encoder stays resident from 768x768 up to
#             and including 1024x1024 (<= 1 MP). The ~11 GB pack plus the ~1 MP
#             activation set (1024x1024 completes on 16 GB with the encoder
#             evicted, i.e. its activations fit in ~10 GB) plus macOS fit
#             inside 32 GB; larger frames still evict because denoise and VAE
#             activations grow with pixel count.
#   >= 64 GB  (64/96 GB tiers): resident at every supported frame size, up to
#             the engine's 2048x2048 request ceiling.
#
# An unreadable host size is never guessed: it falls back to the legacy rule.
#
# DIFFUSIONBEAR_QWEN_TE_RESIDENCY is an OFF lever only, for A/B runs: "evict"
# (or "0") applies the resolution-only rule on every host; unset/empty/"auto"
# keeps the tier policy. NO value can force residency: every force-ON spelling
# ("resident", "on", "1", ...) is rejected with a one-time warning and falls
# back to the tier policy -- which on a host below 30 GB is the legacy
# eviction. The 30 GB floor can therefore never be lowered from the
# environment. ControlNet requests never read this -- qwen_engine passes
# their resolution-only decision directly, preserving that path verbatim.
QWEN_TE_RESIDENCY_ENV = "DIFFUSIONBEAR_QWEN_TE_RESIDENCY"
QWEN_TE_RESIDENT_MIN_UNIFIED_BYTES = 30 * (1 << 30)
QWEN_TE_FULL_RESIDENT_MIN_UNIFIED_BYTES = 64 * (1 << 30)
QWEN_TE_MID_TIER_MAX_PIXELS = 1024 * 1024

_BAD_OVERRIDE_WARNED = False
_TE_RESIDENCY_OFF_VALUES = ("evict", "0")


def unified_memory_bytes() -> int:
    """Unified memory of this machine in bytes; 0 when it cannot be read.

    Same probe family the wired budget and the keep-alive policy use: the
    Metal device's memory size via ``hardware_limits`` (MLX), falling back to
    physical RAM. Apple Silicon unified memory IS the physical RAM, so the
    backend worker (the sidecar ``memory_policy`` label) and the engine
    subprocess (the actual eviction decision) compute the same tier. This
    module stays MLX-free at import time: the import is lazy, per call.
    Never raises.
    """
    total = 0
    try:
        import hardware_limits

        total = int(hardware_limits.memory_profile().get("total_bytes") or 0)
    except Exception:
        total = 0
    if total > 0:
        return total
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (OSError, ValueError, AttributeError):
        return 0


def qwen_te_residency_override() -> str | None:
    """Parsed ``DIFFUSIONBEAR_QWEN_TE_RESIDENCY`` value: ``"evict"`` or ``None``.

    The override is an OFF lever only: ``"evict"`` (or ``"0"``) forces the
    resolution-only rule on every host, ``None`` keeps the tier policy. Any
    other spelling -- including every force-ON form such as ``"resident"``,
    ``"on"`` or ``"1"`` -- is rejected and falls back to ``None``, so no
    environment value can enable TE residency on a host below the 30 GB
    floor. A rejected value warns once on stderr so a typo cannot silently
    flip GPU residency.
    """
    global _BAD_OVERRIDE_WARNED
    raw = os.environ.get(QWEN_TE_RESIDENCY_ENV, "").strip().lower()
    if not raw or raw == "auto":
        return None
    if raw in _TE_RESIDENCY_OFF_VALUES:
        return "evict"
    if not _BAD_OVERRIDE_WARNED:
        _BAD_OVERRIDE_WARNED = True
        try:
            import sys

            sys.stderr.write(
                f"[engine_memory] ignoring unknown {QWEN_TE_RESIDENCY_ENV}={raw!r}; "
                "expected 'evict' (or '0') for the A/B off-lever, 'auto' for "
                "the tier policy; no value can force residency\n"
            )
        except Exception:
            pass
    return None


def _qwen_te_residency(width: int, height: int) -> str:
    """Tier-aware Qwen text-encoder residency (see the table above)."""
    if width * height < TE_EVICT_MIN_PIXELS:
        # Below the swap boundary every tier keeps the encoder warm, exactly
        # like the legacy rule.
        return TE_RESIDENT
    if qwen_te_residency_override() == "evict":
        # The env override is an OFF lever: it can only force the legacy
        # rule, never residency. When the encoder stays is decided by the
        # memory tiers below alone.
        return TE_EVICT
    memory = unified_memory_bytes()
    if memory <= 0:
        # Host size unreadable: the conservative legacy rule, never a guess.
        return TE_EVICT
    if memory >= QWEN_TE_FULL_RESIDENT_MIN_UNIFIED_BYTES:
        return TE_RESIDENT
    if memory >= QWEN_TE_RESIDENT_MIN_UNIFIED_BYTES and width * height <= QWEN_TE_MID_TIER_MAX_PIXELS:
        return TE_RESIDENT
    return TE_EVICT


_TE_POLICY: dict[str, Callable[[int, int], str]] = {
    "sdxl": lambda width, height: TE_RESIDENT,
    "qwen": _qwen_te_residency,
    "moss": lambda width, height: TE_CACHED,
    "fibo2": lambda width, height: TE_CACHED,
    "mflux": lambda width, height: TE_RESIDENT,    # Jeveration is a one-shot subprocess (backbone + heads + decoder all die with it).
    "jev": lambda width, height: TE_EVICT,
    # RD Flow 64 is a one-shot subprocess (prompt reader + DiT all die with it).
    "rdflow": lambda width, height: TE_EVICT,
    # Ming helper is one-shot and stages the conditioner before the DiT; nothing survives the job.
    "ming": lambda width, height: TE_EVICT,
    # Unlimited-SVG is a one-shot subprocess (vision encoders + MoE decoder die with it).
    "usvg": lambda width, height: TE_EVICT,
}

_VAE_POLICY: dict[str, Callable[[int, int], bool]] = {
    "sdxl": lambda width, height: width * height >= TE_EVICT_MIN_PIXELS,
    "qwen": lambda width, height: max(width, height) > QWEN_VAE_MIN_SIDE,
    "moss": lambda width, height: True,
    "fibo2": lambda width, height: False,
    "mflux": lambda width, height: True,
    "jev": lambda width, height: True,
    "rdflow": lambda width, height: True,
    "ming": lambda width, height: True,
    "usvg": lambda width, height: False,
}

# A machine at or above this much unified memory can hold a MOSS pipeline and
# an SDXL daemon in the wired budget, so the idle watchdogs, not a switch,
# decide when to release one. Matches generator.KEEP_ALIVE_MIN_UNIFIED_GB.
KEEP_ALIVE_MIN_UNIFIED_GB = 32


# MLX keeps freed Metal buffers in a cache for reuse. Unbounded, that cache
# pushed the physical footprint 2-5 GB above the live tensors at the end of the
# DiT and VAE stages (FLUX.2 staged: 3.5 GB active, 7.3 GB footprint), which is
# what swaps first on smaller machines. 1 GiB matches qwen_engine.
MLX_CACHE_LIMIT_DEFAULT_BYTES = 1 << 30
MLX_CACHE_LIMIT_ENV = "DIFFUSIONBEAR_MLX_CACHE_LIMIT_MB"


def mlx_cache_limit_bytes() -> int | None:
    """Metal buffer-cache cap in bytes, or None to leave MLX unbounded.

    DIFFUSIONBEAR_MLX_CACHE_LIMIT_MB overrides the default; a negative value
    disables the cap, 0 disables the cache entirely. Without it, the policy is
    ``hardware_limits.metal_cache_limit_bytes()`` (Settings > memory mode), so
    both caps agree: None in "fast" mode.
    """
    raw = os.environ.get(MLX_CACHE_LIMIT_ENV, "").strip()
    if not raw:
        try:
            import hardware_limits

            return hardware_limits.metal_cache_limit_bytes()
        except Exception:
            return MLX_CACHE_LIMIT_DEFAULT_BYTES
    try:
        mb = float(raw)
    except ValueError:
        return MLX_CACHE_LIMIT_DEFAULT_BYTES
    if mb < 0:
        return None
    return int(mb * (1 << 20))


def _normalize(engine: str) -> str:
    key = str(engine or "").strip().lower()
    key = _ALIASES.get(key, key)
    if key not in _TE_POLICY:
        raise ValueError(f"unknown engine: {engine!r}")
    return key


def _size(width: int, height: int) -> tuple[int, int]:
    try:
        width, height = int(width), int(height)
    except (TypeError, ValueError) as exc:
        raise ValueError("width and height must be integers") from exc
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    return width, height


def te_residency(engine: str, width: int, height: int) -> str:
    """What happens to the text encoder after conditioning at this size."""
    key = _normalize(engine)
    width, height = _size(width, height)
    return _TE_POLICY[key](width, height)


def vae_tiling(engine: str, width: int, height: int) -> bool:
    """Whether this family tiles its VAE decode at this size."""
    key = _normalize(engine)
    width, height = _size(width, height)
    return _VAE_POLICY[key](width, height)


def policy_label(engine: str, width: int, height: int) -> str:
    """Compact, stable value for the one ``memory_policy`` sidecar field."""
    te = te_residency(engine, width, height)
    tiled = "tiled" if vae_tiling(engine, width, height) else "untiled"
    return f"te={te},vae={tiled}"


def one_heavy_engine_policy(active_engine: str) -> None:
    """Keep one heavy engine resident and release the other families.

    The eviction implementation stays in ``generator``; this entry point only
    validates the engine name and hands it to that implementation, which
    already skips ``active_engine``. Keeping the direction one-way avoids the
    import cycle: ``generator`` imports this module at import time, while this
    function imports ``generator`` lazily.
    """
    keep = _normalize(active_engine)
    import generator

    generator._evict_other_engines_impl(keep)
