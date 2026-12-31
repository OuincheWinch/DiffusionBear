"""Shared MOSSFET v2 Enhanced VAE loader & one-time Hugging Face downloader.

MOSSFET (wertz6969/MOSSFET, Apache-2.0) is a drop-in deeper decoder for the
FLUX.2 32-channel latent space (block_out_channels=(128, 256, 512, 512) plus
extra_resnets=[20, 10, 6, 2]). Because the latent space and encoder are
unchanged, one shared install in ASSET_DIR/models/mossfet-v2-vae works across
MOSS-Image, FLUX.2-klein, FLUX.3-klein, and Ideogram 4.6.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from typing import Callable

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

import app_settings

MOSSFET_HF_REPO = "wertz6969/MOSSFET"
MOSSFET_WEIGHTS_FILENAME = "mossfet_v2.safetensors"
MOSSFET_CONFIG_FILENAME = "config.json"

MOSSFET_COMPATIBLE_MODELS = frozenset({
    "moss-image-sft",
    "moss-image-base",
    "kromoss",
    "flux2-klein-4b",
    "flux2-klein-9b",
    "flux3-klein",
    "ideogram-4.6-dev-fp8",
})


def mossfet_dir() -> Path:
    """Return the shared model directory for MOSSFET v2 weights."""
    return Path(app_settings.ASSET_DIR) / "models" / "mossfet-v2-vae"


def is_mossfet_installed(target: Path | None = None) -> bool:
    """Return True when config.json and mossfet_v2.safetensors exist locally."""
    root = target or mossfet_dir()
    cfg = root / MOSSFET_CONFIG_FILENAME
    weights = root / MOSSFET_WEIGHTS_FILENAME
    try:
        return cfg.is_file() and weights.is_file() and weights.stat().st_size > 100 * 1024 * 1024
    except OSError:
        return False


def should_use_mossfet_vae(enabled: bool, *, has_refs: bool = False) -> bool:
    """Return True when MOSSFET v2 decoder should be active for a generation.

    MOSSFET v2 is a decoder-only enhancement paired with the stock Flux2VAE
    encoder. On reference/chained edits, that encoder/decoder asymmetry
    compounds high-frequency contrast into severe deep-frying across passes,
    so reference edits fall back to the symmetric stock Flux2VAE unless
    explicitly forced via DIFFUSIONBEAR_MOSSFET_VAE_ALLOW_REFS=1.
    """
    if not enabled:
        return False
    if has_refs:
        allow = os.environ.get("DIFFUSIONBEAR_MOSSFET_VAE_ALLOW_REFS", "").strip().lower()
        return allow in ("1", "true", "yes", "on")
    return True


def ensure_mossfet_vae(*, phase_cb: Callable[[str, str], None] | None = None) -> Path:
    """Ensure MOSSFET v2 weights exist in the shared store, downloading once if missing."""
    root = mossfet_dir()
    if is_mossfet_installed(root):
        return root
    root.mkdir(parents=True, exist_ok=True)
    if phase_cb is not None:
        phase_cb(
            "downloading_vae",
            "Downloading MOSSFET v2 Enhanced VAE (~890 MB, one-time shared download)...",
        )
    from huggingface_hub import hf_hub_download

    for filename in (MOSSFET_CONFIG_FILENAME, MOSSFET_WEIGHTS_FILENAME):
        dst = root / filename
        if dst.is_file() and (filename == MOSSFET_CONFIG_FILENAME or dst.stat().st_size > 100 * 1024 * 1024):
            continue
        hf_hub_download(
            repo_id=MOSSFET_HF_REPO,
            filename=filename,
            local_dir=str(root),
        )
    if not is_mossfet_installed(root):
        raise RuntimeError(f"MOSSFET v2 download incomplete under {root}")
    return root


def load_mossfet_vae(
    weights_dir: Path | None = None,
    *,
    phase_cb: Callable[[str, str], None] | None = None,
):
    """Build Flux2VAE with MOSSFET extra_resnets and load mossfet_v2.safetensors in pure MLX."""
    from mflux.models.common.vae.block_decoder import VAEBlockDecoder
    from mflux.models.flux2.model.flux2_vae.common.resnet_block_2d import Flux2ResnetBlock2D
    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE

    root = Path(weights_dir) if weights_dir is not None else ensure_mossfet_vae(phase_cb=phase_cb)
    cfg = json.loads((root / MOSSFET_CONFIG_FILENAME).read_text(encoding="utf-8"))
    extra_resnets = cfg["mossfet_extra_resnets"]
    reversed_channels = list(reversed(cfg["block_out_channels"]))

    vae = Flux2VAE()
    for stage, ch, extra_count in zip(vae.decoder.up_blocks, reversed_channels, extra_resnets):
        for _ in range(int(extra_count)):
            stage.resnets.append(
                Flux2ResnetBlock2D(
                    in_channels=ch,
                    out_channels=ch,
                    eps=float(cfg.get("batch_norm_eps", 1e-6)),
                    groups=int(cfg.get("norm_num_groups", 32)),
                )
            )

    raw = mx.load(str(root / MOSSFET_WEIGHTS_FILENAME))
    expected = {k: v for k, v in tree_flatten(vae.parameters())}
    mapped = {}
    for key, val in raw.items():
        target_key = key
        if target_key not in expected and ".mid_block.attentions.0.to_out.0." in target_key:
            alt = target_key.replace(".mid_block.attentions.0.to_out.0.", ".mid_block.attentions.0.to_out.")
            if alt in expected:
                target_key = alt
        if target_key not in expected:
            continue
        target_shape = tuple(expected[target_key].shape)
        if (
            val.ndim == 4
            and tuple(val.shape) != target_shape
            and (val.shape[0], val.shape[2], val.shape[3], val.shape[1]) == target_shape
        ):
            val = mx.transpose(val, (0, 2, 3, 1))
        mapped[target_key] = val
    del raw

    missing_dec = sorted(
        k for k in (set(expected.keys()) - set(mapped.keys()))
        if k.startswith(("decoder.", "post_quant_conv.", "bn."))
    )
    if missing_dec:
        raise RuntimeError(
            f"MOSSFET v2 decoder weights incomplete ({len(missing_dec)} missing, e.g. {missing_dec[:5]})"
        )

    vae.update(tree_unflatten(list(mapped.items())), strict=False)
    vae.decode_mode = VAEBlockDecoder.LOW_MEMORY
    mx.eval(vae.parameters())
    del mapped
    gc.collect()
    mx.clear_cache()
    return vae
