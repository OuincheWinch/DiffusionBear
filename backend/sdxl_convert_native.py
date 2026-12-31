"""Pure-safetensors SDXL single-file -> diffusers layout converter. No torch, no diffusers.

WHY THIS EXISTS
---------------
Civitai (and most WebUI merges) serve one `.safetensors` in the original LDM layout
(`model.diffusion_model.*`, `conditioner.embedders.{0,1}.*`, `first_stage_model.*`) or in a
diffusers-prefixed single file (`unet.*`, `vae.*`, ...). The SDXL engine loads a diffusers
*directory*. The old converter (sdxl_convert._WORKER) used torch + diffusers'
`StableDiffusionXLPipeline.from_single_file`, which the packaged app deliberately does not ship.

This module does the same conversion with nothing but the safetensors header + mmap'd bytes:
keys are remapped with the exact tables ported from diffusers 0.32.2
`diffusers/loaders/single_file_utils.py` (convert_ldm_unet_checkpoint, convert_ldm_vae_checkpoint,
convert_ldm_clip_checkpoint, convert_open_clip_checkpoint, DIFFUSERS_TO_LDM_MAPPING), and tensor
payloads are copied byte-for-byte except the handful that need a real transform (OpenCLIP
in_proj split into q/k/v, text_projection transpose, VAE conv1d attention weights squeezed to
linear). All transforms are done at the element level on a uint view, so bf16/f16/f32 all work
without decoding floats.

Component configs, tokenizer files and model_index.json come from a "donor": any SDXL diffusers
model already installed in the model store (its config/tokenizers are the canonical SDXL base
ones), falling back to a non-weight snapshot download of stabilityai/stable-diffusion-xl-base-1.0.
The donor's safetensors headers also serve as the expected key set: the mapping output is
validated against it, so an architecture mismatch (SD1.5, SD2, refiner-only) fails here with a
clear message instead of at generation time with "missing N keys".

Peak RAM is one chunk buffer plus the few transformed tensors; a 7 GB fp16 checkpoint streams
through in ~source-size disk writes.
"""

from __future__ import annotations

import json
import mmap
import os
import shutil
import struct
from pathlib import Path


class UnsupportedFormat(Exception):
    """The checkpoint is not a format this converter handles (torch fallback may still)."""


# safetensors dtype -> element size in bytes (transforms only move elements, never decode them)
_DTYPE_ITEMSIZE = {
    "F64": 8, "F32": 4, "I64": 8, "I32": 4,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1,
}

# ---------------------------------------------------------------------------
# Ported verbatim (name-level) from diffusers 0.32.2 loaders/single_file_utils.py
# ---------------------------------------------------------------------------

_LDM_UNET_KEY = "model.diffusion_model."
_LDM_VAE_KEYS = ("first_stage_model.", "vae.")
_LDM_CLIP_PREFIXES = ("conditioner.embedders.0.transformer.", "cond_stage_model.transformer.")
_LDM_OPEN_CLIP_PREFIXES = ("conditioner.embedders.1.model.", "cond_stage_model.model.", "cond_stage_model_1.model.")

_DIFFUSERS_TO_LDM_UNET_LAYERS = {
    "time_embedding.linear_1.weight": "time_embed.0.weight",
    "time_embedding.linear_1.bias": "time_embed.0.bias",
    "time_embedding.linear_2.weight": "time_embed.2.weight",
    "time_embedding.linear_2.bias": "time_embed.2.bias",
    "conv_in.weight": "input_blocks.0.0.weight",
    "conv_in.bias": "input_blocks.0.0.bias",
    "conv_norm_out.weight": "out.0.weight",
    "conv_norm_out.bias": "out.0.bias",
    "conv_out.weight": "out.2.weight",
    "conv_out.bias": "out.2.bias",
}
_DIFFUSERS_TO_LDM_UNET_CLASS_EMBED = {
    "class_embedding.linear_1.weight": "label_emb.0.0.weight",
    "class_embedding.linear_1.bias": "label_emb.0.0.bias",
    "class_embedding.linear_2.weight": "label_emb.0.2.weight",
    "class_embedding.linear_2.bias": "label_emb.0.2.bias",
}
_DIFFUSERS_TO_LDM_UNET_ADDITION_EMBED = {
    "add_embedding.linear_1.weight": "label_emb.0.0.weight",
    "add_embedding.linear_1.bias": "label_emb.0.0.bias",
    "add_embedding.linear_2.weight": "label_emb.0.2.weight",
    "add_embedding.linear_2.bias": "label_emb.0.2.bias",
}
_DIFFUSERS_TO_LDM_VAE = {
    "encoder.conv_in.weight": "encoder.conv_in.weight",
    "encoder.conv_in.bias": "encoder.conv_in.bias",
    "encoder.conv_out.weight": "encoder.conv_out.weight",
    "encoder.conv_out.bias": "encoder.conv_out.bias",
    "encoder.conv_norm_out.weight": "encoder.norm_out.weight",
    "encoder.conv_norm_out.bias": "encoder.norm_out.bias",
    "decoder.conv_in.weight": "decoder.conv_in.weight",
    "decoder.conv_in.bias": "decoder.conv_in.bias",
    "decoder.conv_out.weight": "decoder.conv_out.weight",
    "decoder.conv_out.bias": "decoder.conv_out.bias",
    "decoder.conv_norm_out.weight": "decoder.norm_out.weight",
    "decoder.conv_norm_out.bias": "decoder.norm_out.bias",
    "quant_conv.weight": "quant_conv.weight",
    "quant_conv.bias": "quant_conv.bias",
    "post_quant_conv.weight": "post_quant_conv.weight",
    "post_quant_conv.bias": "post_quant_conv.bias",
}
_OPENCILP_LAYERS = {
    "text_model.embeddings.position_embedding.weight": "positional_embedding",
    "text_model.embeddings.token_embedding.weight": "token_embedding.weight",
    "text_model.final_layer_norm.weight": "ln_final.weight",
    "text_model.final_layer_norm.bias": "ln_final.bias",
    "text_projection.weight": "text_projection",
}
_OPENCILP_TRANSFORMER = {
    "text_model.encoder.layers.": "resblocks.",
    "layer_norm1": "ln_1",
    "layer_norm2": "ln_2",
    ".fc1.": ".c_fc.",
    ".fc2.": ".c_proj.",
    ".self_attn": ".attn",
    "transformer.text_model.final_layer_norm.": "ln_final.",
    "transformer.text_model.embeddings.token_embedding.weight": "token_embedding.weight",
    "transformer.text_model.embeddings.position_embedding.weight": "positional_embedding",
}
# SD2-only keys diffusers ignores; only ever match the cond_stage_model prefix
_SD2_IGNORE = {f"cond_stage_model.model.transformer.resblocks.23.{s}" for s in (
    "attn.in_proj_bias", "attn.in_proj_weight", "attn.out_proj.bias", "attn.out_proj.weight",
    "ln_1.bias", "ln_1.weight", "ln_2.bias", "ln_2.weight",
    "mlp.c_fc.bias", "mlp.c_fc.weight", "mlp.c_proj.bias", "mlp.c_proj.weight",
)} | {"cond_stage_model.model.text_projection"}

_COMPONENTS = ("unet", "vae", "text_encoder", "text_encoder_2")
_WEIGHT_FILE = {
    "unet": "diffusion_pytorch_model.safetensors",
    "vae": "diffusion_pytorch_model.safetensors",
    "text_encoder": "model.safetensors",
    "text_encoder_2": "model.safetensors",
}
_DIFFUSERS_PREFIX_FILE = {
    "unet.": "unet", "vae.": "vae",
    "text_encoder_2.": "text_encoder_2", "text_encoder.": "text_encoder",
}


class ConversionError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# safetensors header reading (pure python)
# ---------------------------------------------------------------------------

def read_header(path: Path):
    """Return (header_dict, data_start). Raises UnsupportedFormat on any parse failure."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read(8)
            if len(raw) < 8:
                raise UnsupportedFormat("not a safetensors file (short)")
            (n,) = struct.unpack("<Q", raw)
            if n > 512 * 1024 * 1024:
                raise UnsupportedFormat("not a safetensors file (absurd header)")
            blob = fh.read(n)
            header = json.loads(blob.decode("utf-8"))
            if not isinstance(header, dict):
                raise UnsupportedFormat("safetensors header is not an object")
            return header, 8 + n
    except UnsupportedFormat:
        raise
    except (OSError, ValueError, struct.error) as exc:
        raise UnsupportedFormat(f"not a safetensors file: {exc}") from exc


def _tensor_meta(header: dict):
    """name -> (dtype, shape, data_offsets) for real tensors only."""
    out = {}
    for name, info in header.items():
        if name == "__metadata__" or not isinstance(info, dict):
            continue
        if "dtype" not in info or "shape" not in info or "data_offsets" not in info:
            continue
        out[name] = (info["dtype"], list(info["shape"]), tuple(info["data_offsets"]))
    return out


def detect_format(keys: list) -> str:
    """'diffusers' for prefixed single files, 'ldm' for original/WebUI checkpoints."""
    keys = list(keys)
    if keys and all(k.startswith("state_dict.") for k in keys):
        keys = [k[len("state_dict."):] for k in keys]
    if any(k.startswith("unet.") for k in keys) and any(k.startswith("vae.") for k in keys):
        return "diffusers"
    if any(k.startswith(_LDM_UNET_KEY) for k in keys) and (
        any(k.startswith("conditioner.embedders.") for k in keys)
        or any(k.startswith("cond_stage_model") for k in keys)
        or any(k.startswith("first_stage_model.") for k in keys)
    ):
        return "ldm"
    raise UnsupportedFormat(
        "unrecognised checkpoint layout: expected diffusers-prefixed (unet./vae.) or "
        "original LDM (model.diffusion_model.) SDXL keys"
    )


# ---------------------------------------------------------------------------
# Key mapping. An "entry" is (out_name, src_name, op) where op is None,
# ("T",) transpose, ("rows", a, b) row slice, or ("squeeze_conv",).
# ---------------------------------------------------------------------------

def _unet_resnet_rename(key: str) -> str:
    return (
        key.replace("in_layers.0", "norm1")
        .replace("in_layers.2", "conv1")
        .replace("out_layers.0", "norm2")
        .replace("out_layers.3", "conv2")
        .replace("emb_layers.1", "time_emb_proj")
        .replace("skip_connection", "conv_shortcut")
    )


def map_ldm_unet(keys: list, unet_config: dict) -> list:
    unet_keys = [k[len(_LDM_UNET_KEY):] for k in keys if k.startswith(_LDM_UNET_KEY)]
    key_set = set(unet_keys)
    entries = []

    for diffusers_key, ldm_key in _DIFFUSERS_TO_LDM_UNET_LAYERS.items():
        if ldm_key in key_set:
            entries.append((diffusers_key, _LDM_UNET_KEY + ldm_key, None))
    if unet_config.get("addition_embed_type") == "text_time":
        for diffusers_key, ldm_key in _DIFFUSERS_TO_LDM_UNET_ADDITION_EMBED.items():
            if ldm_key in key_set:
                entries.append((diffusers_key, _LDM_UNET_KEY + ldm_key, None))
    if unet_config.get("class_embed_type") in ("timestep", "projection"):
        for diffusers_key, ldm_key in _DIFFUSERS_TO_LDM_UNET_CLASS_EMBED.items():
            if ldm_key in key_set:
                entries.append((diffusers_key, _LDM_UNET_KEY + ldm_key, None))

    layers_per_block = int(unet_config.get("layers_per_block") or 2)

    num_input = len({k.split(".")[1] for k in unet_keys if k.startswith("input_blocks.")})
    for i in range(1, num_input):
        block_id = (i - 1) // (layers_per_block + 1)
        layer_in_block = (i - 1) % (layers_per_block + 1)
        block_keys = [k for k in unet_keys if k.startswith(f"input_blocks.{i}.")]
        for k in block_keys:
            if f"input_blocks.{i}.0." in k and f"input_blocks.{i}.0.op" not in k:
                entries.append((_unet_resnet_rename(k).replace(
                    f"input_blocks.{i}.0", f"down_blocks.{block_id}.resnets.{layer_in_block}"),
                    _LDM_UNET_KEY + k, None))
        if f"input_blocks.{i}.0.op.weight" in key_set:
            entries.append((f"down_blocks.{block_id}.downsamplers.0.conv.weight", _LDM_UNET_KEY + f"input_blocks.{i}.0.op.weight", None))
            entries.append((f"down_blocks.{block_id}.downsamplers.0.conv.bias", _LDM_UNET_KEY + f"input_blocks.{i}.0.op.bias", None))
        for k in block_keys:
            if f"input_blocks.{i}.1." in k:
                entries.append((k.replace(f"input_blocks.{i}.1", f"down_blocks.{block_id}.attentions.{layer_in_block}"), _LDM_UNET_KEY + k, None))

    num_mid = len({k.split(".")[1] for k in unet_keys if k.startswith("middle_block.")})
    for i in range(num_mid):
        diffusers_idx = max(i - 1, 0)
        for k in unet_keys:
            if not k.startswith(f"middle_block.{i}."):
                continue
            if i % 2 == 0:
                entries.append((_unet_resnet_rename(k).replace(
                    f"middle_block.{i}", f"mid_block.resnets.{diffusers_idx}"), _LDM_UNET_KEY + k, None))
            else:
                entries.append((k.replace(f"middle_block.{i}", f"mid_block.attentions.{diffusers_idx}"), _LDM_UNET_KEY + k, None))

    num_output = len({k.split(".")[1] for k in unet_keys if k.startswith("output_blocks.")})
    for i in range(num_output):
        block_id = i // (layers_per_block + 1)
        layer_in_block = i % (layers_per_block + 1)
        block_keys = [k for k in unet_keys if k.startswith(f"output_blocks.{i}.")]
        for k in block_keys:
            if f"output_blocks.{i}.0." in k:
                entries.append((_unet_resnet_rename(k).replace(
                    f"output_blocks.{i}.0", f"up_blocks.{block_id}.resnets.{layer_in_block}"), _LDM_UNET_KEY + k, None))
        for k in block_keys:
            if f"output_blocks.{i}.1." in k and f"output_blocks.{i}.1.conv" not in k:
                entries.append((k.replace(f"output_blocks.{i}.1", f"up_blocks.{block_id}.attentions.{layer_in_block}"), _LDM_UNET_KEY + k, None))
        for suffix in (".1.conv", ".2.conv"):
            if f"output_blocks.{i}{suffix}.weight" in key_set:
                entries.append((f"up_blocks.{block_id}.upsamplers.0.conv.weight", _LDM_UNET_KEY + f"output_blocks.{i}{suffix}.weight", None))
                entries.append((f"up_blocks.{block_id}.upsamplers.0.conv.bias", _LDM_UNET_KEY + f"output_blocks.{i}{suffix}.bias", None))
                break
    return entries


def _vae_resnet_rename(key: str) -> str:
    return key.replace("nin_shortcut", "conv_shortcut")


def _vae_attn_rename(key: str) -> str:
    return (
        key.replace("norm.weight", "group_norm.weight")
        .replace("norm.bias", "group_norm.bias")
        .replace("q.weight", "to_q.weight")
        .replace("q.bias", "to_q.bias")
        .replace("k.weight", "to_k.weight")
        .replace("k.bias", "to_k.bias")
        .replace("v.weight", "to_v.weight")
        .replace("v.bias", "to_v.bias")
        .replace("proj_out.weight", "to_out.0.weight")
        .replace("proj_out.bias", "to_out.0.bias")
    )


def map_ldm_vae(keys: list, vae_config: dict) -> list:
    prefix = next((p for p in _LDM_VAE_KEYS if any(k.startswith(p) for k in keys)), "")
    if not prefix:
        raise UnsupportedFormat("LDM checkpoint has no first_stage_model./vae. keys")
    vae_keys = {k[len(prefix):] for k in keys if k.startswith(prefix)}
    entries = []
    for diffusers_key, ldm_key in _DIFFUSERS_TO_LDM_VAE.items():
        if ldm_key in vae_keys:
            entries.append((diffusers_key, prefix + ldm_key, None))
    if "logvar" in vae_keys:
        entries.append(("logvar", prefix + "logvar", None))

    num_down = len(vae_config.get("down_block_types") or [])
    for i in range(num_down):
        for k in vae_keys:
            if f"down.{i}." not in k or f"down.{i}.downsample" in k:
                continue
            if f"down.{i}.block" in k:
                entries.append((_vae_resnet_rename(k).replace(
                    f"down.{i}.block", f"down_blocks.{i}.resnets"), prefix + k, None))
        if f"encoder.down.{i}.downsample.conv.weight" in vae_keys:
            entries.append((f"encoder.down_blocks.{i}.downsamplers.0.conv.weight", prefix + f"encoder.down.{i}.downsample.conv.weight", None))
            entries.append((f"encoder.down_blocks.{i}.downsamplers.0.conv.bias", prefix + f"encoder.down.{i}.downsample.conv.bias", None))

    num_up = len(vae_config.get("up_block_types") or [])
    for i in range(num_up):
        block_id = num_up - 1 - i
        for k in vae_keys:
            if f"up.{block_id}." not in k or f"up.{block_id}.upsample" in k:
                continue
            if f"up.{block_id}.block" in k:
                entries.append((_vae_resnet_rename(k).replace(
                    f"up.{block_id}.block", f"up_blocks.{i}.resnets"), prefix + k, None))
        if f"decoder.up.{block_id}.upsample.conv.weight" in vae_keys:
            entries.append((f"decoder.up_blocks.{i}.upsamplers.0.conv.weight", prefix + f"decoder.up.{block_id}.upsample.conv.weight", None))
            entries.append((f"decoder.up_blocks.{i}.upsamplers.0.conv.bias", prefix + f"decoder.up.{block_id}.upsample.conv.bias", None))

    for part in ("encoder", "decoder"):
        for j in (1, 2):
            for k in vae_keys:
                if f"{part}.mid.block_{j}." in k:
                    entries.append((_vae_resnet_rename(k).replace(
                        f"mid.block_{j}", f"mid_block.resnets.{j - 1}"), prefix + k, None))
        for k in vae_keys:
            if f"{part}.mid.attn_1." in k:
                renamed = _vae_attn_rename(k.replace("mid.attn_1", "mid_block.attentions.0"))
                entries.append((renamed, prefix + k, ("squeeze_conv",)))
    return entries


def map_ldm_clip(keys: list) -> list:
    prefix = next((p for p in _LDM_CLIP_PREFIXES if any(k.startswith(p) for k in keys)), None)
    if prefix is None:
        raise UnsupportedFormat("no CLIP text encoder keys (conditioner.embedders.0.transformer./cond_stage_model.transformer.)")
    entries = []
    for k in keys:
        if not k.startswith(prefix):
            continue
        out = k[len(prefix):]
        if out == "text_model.embeddings.position_ids":
            continue  # buffer the engine regenerates; donor files do not carry it
        entries.append((out, k, None))
    return entries


def map_open_clip(keys: list, shapes: dict) -> list:
    prefix = next((p for p in _LDM_OPEN_CLIP_PREFIXES if any(k.startswith(p) for k in keys)), None)
    if prefix is None:
        raise UnsupportedFormat("no OpenCLIP text encoder keys (conditioner.embedders.1.model.)")
    proj_key = prefix + "text_projection"
    if proj_key in shapes:
        text_proj_dim = shapes[proj_key][1][0]
    else:
        text_proj_dim = 1280
    entries = []
    for diffusers_key, ldm_key in _OPENCILP_LAYERS.items():
        src = prefix + ldm_key
        if src not in shapes or src in _SD2_IGNORE:
            continue
        op = ("T",) if ldm_key == "text_projection" else None
        entries.append((diffusers_key, src, op))
    for k in keys:
        if k in _SD2_IGNORE or not k.startswith(prefix + "transformer."):
            continue
        out = k[len(prefix + "transformer."):]
        for new_key, old_key in _OPENCILP_TRANSFORMER.items():
            out = out.replace(old_key, new_key).replace(".in_proj_weight", "").replace(".in_proj_bias", "")
        if k.endswith(".in_proj_weight"):
            entries.append((out + ".q_proj.weight", k, ("rows", 0, text_proj_dim)))
            entries.append((out + ".k_proj.weight", k, ("rows", text_proj_dim, 2 * text_proj_dim)))
            entries.append((out + ".v_proj.weight", k, ("rows", 2 * text_proj_dim, 3 * text_proj_dim)))
        elif k.endswith(".in_proj_bias"):
            entries.append((out + ".q_proj.bias", k, ("rows", 0, text_proj_dim)))
            entries.append((out + ".k_proj.bias", k, ("rows", text_proj_dim, 2 * text_proj_dim)))
            entries.append((out + ".v_proj.bias", k, ("rows", 2 * text_proj_dim, 3 * text_proj_dim)))
        else:
            entries.append((out, k, None))
    return entries


def map_diffusers_prefixed(keys: list) -> dict:
    """Split unet./vae./text_encoder./text_encoder_2. prefixes; normalise TE keys to text_model.*."""
    out = {c: [] for c in _COMPONENTS}
    for k in keys:
        for prefix, comp in _DIFFUSERS_PREFIX_FILE.items():
            if k.startswith(prefix):
                out[comp].append((k[len(prefix):], k, None))
                break
    for comp in ("text_encoder", "text_encoder_2"):
        entries = out[comp]
        if entries and not any(name.startswith("text_model.") for name, _, _ in entries):
            # the engine expects CLIP keys rooted at text_model.; text_projection stays at
            # the root (CLIPTextModelWithProjection), same as the donor files
            out[comp] = [
                (name if name == "text_projection.weight" else "text_model." + name, src, op)
                for name, src, op in entries
            ]
    return out


# ---------------------------------------------------------------------------
# Streaming writer: copies tensor bytes, applying element-level transforms
# ---------------------------------------------------------------------------

def _out_spec(meta, op):
    """(dtype, shape, nbytes) of the output tensor for a source (dtype, shape, offsets) + op."""
    dtype, shape, _ = meta
    if op is None:
        return dtype, list(shape), None
    if op[0] == "T":
        if len(shape) != 2:
            raise ConversionError(f"transpose op on non-matrix shape {list(shape)}")
        return dtype, [shape[1], shape[0]], None
    if op[0] == "rows":
        a, b = op[1], op[2]
        # a/b derive from checkpoint config (untrusted): an inverted or
        # out-of-range slice would silently write a corrupt safetensors file
        # (negative shape, or a header claiming more rows than the payload).
        if (
            not isinstance(a, int) or not isinstance(b, int)
            or len(shape) < 1 or a < 0 or b < a or b > shape[0]
        ):
            raise ConversionError(f"invalid rows op {op} for shape {list(shape)}")
        return dtype, [b - a] + list(shape[1:]), None
    if op[0] == "squeeze_conv":
        if len(shape) in (3, 4):
            return dtype, [shape[0], shape[1]], None
        return dtype, list(shape), None  # already linear: untouched
    raise ConversionError(f"unknown op {op}")


def _apply_op(raw: bytes, dtype: str, shape: list, op):
    """raw source bytes -> output bytes for the op (element-level, dtype-agnostic)."""
    import numpy as np

    itemsize = _DTYPE_ITEMSIZE[dtype]
    elem = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[itemsize]
    arr = np.frombuffer(raw, dtype=np.uint8).view(elem).reshape(shape)
    if op is None:
        return arr
    if op[0] == "T":
        return np.ascontiguousarray(arr.T)
    if op[0] == "rows":
        a, b = op[1], op[2]
        return np.ascontiguousarray(arr[a:b])
    if op[0] == "squeeze_conv":
        if arr.ndim == 3:
            return np.ascontiguousarray(arr[:, :, 0])
        if arr.ndim == 4:
            return np.ascontiguousarray(arr[:, :, 0, 0])
        return arr  # already linear: untouched
    raise ConversionError(f"unknown op {op}")


def write_component(src_path: Path, data_start: int, meta: dict, entries: list,
                    out_path: Path, cancel_event=None, on_bytes=None) -> None:
    """Write one component safetensors file. entries: (out_name, src_name, op)."""
    import numpy as np

    with open(src_path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        tmp = None
        try:
            header = {"__metadata__": {"format": "pt"}}
            specs = []
            pos = 0
            for out_name, src_name, op in entries:
                if src_name not in meta:
                    raise ConversionError(f"mapping references missing tensor {src_name}")
                try:
                    dtype, shape, (off0, off1) = meta[src_name]
                except (TypeError, ValueError):
                    raise ConversionError(f"tensor {src_name} has a malformed header entry")
                # The checkpoint header is untrusted input: tensor offsets must
                # lie inside the mapped file, otherwise the copy loop below run
                # past the end of the mmap (unbounded loop / DoS).
                if (
                    not isinstance(off0, int) or not isinstance(off1, int)
                    or off0 < 0 or off1 < off0
                    or data_start + off1 > len(mm)
                ):
                    raise ConversionError(f"tensor {src_name} offsets [{off0}, {off1}) outside file bounds")
                if dtype not in _DTYPE_ITEMSIZE:
                    raise ConversionError(f"tensor {src_name} has unknown dtype {dtype!r}")
                # shape must be non-negative ints whose element count exactly
                # covers the byte range: otherwise _apply_op's reshape raises a
                # bare ValueError, or the header would describe a different
                # tensor than the payload written.
                if not isinstance(shape, (list, tuple)) or any(
                    not isinstance(d, int) or d < 0 for d in shape
                ):
                    raise ConversionError(f"tensor {src_name} has invalid shape {shape!r}")
                itemsize = _DTYPE_ITEMSIZE[dtype]
                expected = itemsize
                for d in shape:
                    expected *= d
                if expected != off1 - off0:
                    raise ConversionError(
                        f"tensor {src_name} shape {list(shape)} implies {expected} bytes,"
                        f" but its offsets span {off1 - off0}"
                    )
                out_dtype, out_shape, _ = _out_spec(meta[src_name], op)
                itemsize = _DTYPE_ITEMSIZE[out_dtype]
                nbytes = itemsize
                for d in out_shape:
                    nbytes *= d
                header[out_name] = {"dtype": out_dtype, "shape": out_shape, "data_offsets": [pos, pos + nbytes]}
                specs.append((out_name, src_name, op, dtype, shape, off0, off1, nbytes))
                pos += nbytes
            raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
            raw_header += b" " * (-len(raw_header) % 8)
            tmp = out_path.with_name("." + out_path.name + ".part")
            with open(tmp, "wb") as out:
                out.write(struct.pack("<Q", len(raw_header)))
                out.write(raw_header)
                for i, (out_name, src_name, op, dtype, shape, off0, off1, nbytes) in enumerate(specs):
                    if cancel_event is not None and i % 32 == 0 and cancel_event.is_set():
                        raise ConversionError("cancelled")
                    src_nbytes = off1 - off0
                    if op is None and nbytes == src_nbytes:
                        remaining = src_nbytes
                        base = data_start + off0
                        chunks = 0
                        while remaining > 0:
                            chunk = min(remaining, 32 << 20)
                            out.write(mm[base:base + chunk])
                            base += chunk
                            remaining -= chunk
                            chunks += 1
                            if cancel_event is not None and chunks % 64 == 0 and cancel_event.is_set():
                                raise ConversionError("cancelled")
                            if on_bytes:
                                on_bytes(chunk)
                    else:
                        raw = bytes(mm[data_start + off0:data_start + off1])
                        arr = _apply_op(raw, dtype, shape, op)
                        out.write(arr.tobytes())
                        if on_bytes:
                            on_bytes(nbytes)
            os.replace(tmp, out_path)
        finally:
            mm.close()
            if tmp is not None:
                # os.replace already moved the temp file away on success; on
                # failure or cancel, do not litter a .part file behind.
                tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Donor (configs / tokenizers / expected keys) discovery
# ---------------------------------------------------------------------------

def _donor_candidates():
    env = os.environ.get("DIFFUSIONBEAR_SDXL_DONOR_DIR", "").strip()
    if env:
        direct = Path(env)
        # the env var may point straight at a donor model dir, not at a models root
        if (direct / "model_index.json").is_file() and (direct / "unet" / "config.json").is_file():
            yield direct
            return
    roots = []
    if env:
        roots.append(Path(env))
    try:
        import generator  # lazy: sdxl_convert is imported by routers.downloads, generator imports that
        roots.append(Path(generator.ASSET_DIR) / "models")
    except Exception:
        pass
    roots.append(Path(__file__).resolve().parent / "data" / "models")
    seen = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "model_index.json").is_file() and (child / "unet" / "config.json").is_file():
                yield child


def _donor_has_tokenizers(d: Path) -> bool:
    return (d / "tokenizer" / "vocab.json").is_file() and (d / "tokenizer_2" / "vocab.json").is_file()


def find_donor():
    """An installed SDXL diffusers model to take configs/tokenizers/expected keys from."""
    for cand in _donor_candidates():
        if _donor_has_tokenizers(cand):
            return cand
    # Fallback: config/tokenizer files only (no weights) from the HF base model.
    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(
            "stabilityai/stable-diffusion-xl-base-1.0",
            allow_patterns=[
                "model_index.json", "scheduler/*.json",
                "unet/config.json", "vae/config.json",
                "text_encoder/config.json", "text_encoder_2/config.json",
                "tokenizer/*", "tokenizer_2/*",
            ],
        )
        return Path(path)
    except Exception as exc:
        raise ConversionError(
            "no SDXL template available: install any SDXL diffusers model first, or allow "
            f"Hugging Face access for the base-model configs ({exc})"
        ) from exc


def _donor_component_keys(donor: Path):
    """component -> {name: (dtype, shape)} from the donor's safetensors headers (or None)."""
    out = {}
    for comp in _COMPONENTS:
        folder = donor / comp
        keys = {}
        if folder.is_dir():
            for sf in sorted(folder.glob("*.safetensors")):
                try:
                    header, _ = read_header(sf)
                except UnsupportedFormat:
                    continue
                for name, meta in _tensor_meta(header).items():
                    keys[name] = (meta[0], meta[1])
        out[comp] = keys or None
    return out


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------

_BASE_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"


def convert_native(source: Path, dest: Path, cancel_event=None, on_progress=None) -> dict:
    """Convert a single-file SDXL checkpoint into a diffusers directory, no torch needed.

    Raises UnsupportedFormat for layouts we do not handle (caller may fall back to torch).
    Raises ConversionError for everything else (bad donor, architecture mismatch, cancel...).
    """
    source, dest = Path(source), Path(dest)
    if not source.is_file():
        raise ConversionError(f"checkpoint not found: {source.name}")
    header, data_start = read_header(source)
    meta = _tensor_meta(header)
    if not meta:
        raise UnsupportedFormat("safetensors file has no tensors")
    if all(k.startswith("state_dict.") for k in meta):
        # some checkpoints nest the whole dict under "state_dict"
        meta = {k[len("state_dict."):]: v for k, v in meta.items()}
    fmt = detect_format(list(meta.keys()))
    if fmt == "ldm" and not any(
        k.startswith(_LDM_OPEN_CLIP_PREFIXES) for k in meta
    ):
        raise UnsupportedFormat(
            "checkpoint looks like SD1.5/SD2 (no second SDXL text encoder); only SDXL is supported"
        )

    donor = find_donor()
    unet_config = json.loads((donor / "unet" / "config.json").read_text(encoding="utf-8"))
    vae_config = json.loads((donor / "vae" / "config.json").read_text(encoding="utf-8"))
    donor_keys = _donor_component_keys(donor)

    if fmt == "diffusers":
        mapping = map_diffusers_prefixed(list(meta.keys()))
    else:
        mapping = {
            "unet": map_ldm_unet(list(meta.keys()), unet_config),
            "vae": map_ldm_vae(list(meta.keys()), vae_config),
            "text_encoder": map_ldm_clip(list(meta.keys())),
            "text_encoder_2": map_open_clip(list(meta.keys()), meta),
        }

    # Validate against the donor's expected key set: drop extras, fail on missing.
    dropped = {}
    validated = True
    for comp in _COMPONENTS:
        expected = donor_keys.get(comp)
        if not expected:
            validated = False
            continue
        keep, drop = [], []
        for entry in mapping[comp]:
            (keep if entry[0] in expected else drop).append(entry)
        if drop:
            dropped[comp] = len(drop)
        mapping[comp] = keep
        missing = sorted(set(expected) - {e[0] for e in keep})
        if missing:
            raise ConversionError(
                f"{comp}: architecture mismatch vs SDXL base -- {len(missing)} expected keys "
                f"missing after conversion, e.g. {missing[:3]}"
            )
        # shape check on kept entries
        for out_name, src_name, _op in keep:
            exp_dtype, exp_shape = expected[out_name]
            out_dtype, out_shape, _ = _out_spec(meta[src_name], _op)
            if out_shape != list(exp_shape):
                raise ConversionError(
                    f"{comp}.{out_name}: shape {out_shape} after conversion != expected {list(exp_shape)}"
                )

    total_bytes = sum(meta[s][2][1] - meta[s][2][0] for comp in _COMPONENTS for _, s, _ in mapping[comp])
    total_bytes = max(total_bytes, 1)
    written = [0]

    def _on_bytes(n):
        written[0] += n
        if on_progress:
            on_progress(0.05 + 0.9 * min(1.0, written[0] / total_bytes), "converting weights")

    dest.mkdir(parents=True, exist_ok=True)
    for comp in _COMPONENTS:
        entries = mapping[comp]
        if not entries:
            raise ConversionError(f"no {comp} tensors mapped from checkpoint")
        comp_dir = dest / comp
        comp_dir.mkdir(parents=True, exist_ok=True)
        # configs come from the donor, weights from the checkpoint
        shutil.copyfile(donor / comp / "config.json", comp_dir / "config.json")
        if on_progress:
            on_progress(0.05 + 0.9 * min(1.0, written[0] / total_bytes), f"writing {comp}")
        write_component(source, data_start, meta, entries, comp_dir / _WEIGHT_FILE[comp],
                        cancel_event=cancel_event, on_bytes=_on_bytes)

    # model_index.json from the donor, minus machine-local fields
    model_index = json.loads((donor / "model_index.json").read_text(encoding="utf-8"))
    model_index.pop("_name_or_path", None)
    (dest / "model_index.json").write_text(json.dumps(model_index, indent=2), encoding="utf-8")

    # scheduler + tokenizers: copy every file from the donor
    for sub in ("scheduler", "tokenizer", "tokenizer_2"):
        src_dir = donor / sub
        dst_dir = dest / sub
        if not src_dir.is_dir():
            continue
        dst_dir.mkdir(parents=True, exist_ok=True)
        for f in src_dir.iterdir():
            if f.is_file():
                shutil.copyfile(f, dst_dir / f.name)

    if on_progress:
        on_progress(1.0, "done")
    return {
        "ok": True, "dest": str(dest), "format": fmt, "via": "native",
        "donor": str(donor), "validated": validated, "dropped": dropped,
    }
