#!/usr/bin/env python3
"""Build the local MLX Q4 magic-prompt model for Ideogram 4.6.

The upstream magic-prompt adapter is a PEFT LoRA for the same Qwen3-VL-8B
text encoder already shipped with Ideogram 4.6. This script dequantizes the
FP8 checkpoint lazily, bakes that adapter into the base weights, quantizes the
result to MLX affine Q4 and writes a standalone mlx-vlm checkpoint. The image
model's own text encoder is untouched, as required upstream.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def _read_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, help="Local ideogram-ai/Ideogram-4.6-dev-fp8 checkpoint")
    p.add_argument("--output", required=True, help="Empty/missing output directory for the MLX Q4 magic-prompt model")
    return p.parse_args()


def _config(source: Path) -> dict:
    cfg = json.loads((source / "text_encoder" / "config.json").read_text())
    cfg = dict(cfg)
    cfg.pop("ideogram_fp8_weight_only", None)
    cfg["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine"}
    cfg["quantization_config"] = dict(cfg["quantization"])
    return cfg


def _target_key(key: str) -> str | None:
    if key.startswith("language_model."):
        return "language_model.model." + key[len("language_model."):]
    if key.startswith("visual."):
        return "vision_tower." + key[len("visual."):]
    if key == "lm_head.weight":
        return "language_model.lm_head.weight"
    return None


def _lora_target_key(stem: str) -> str:
    # PEFT: base_model.model.model.language_model.layers...
    # PEFT: base_model.model.model.visual.blocks...
    if stem.startswith("model.language_model."):
        return "language_model.model." + stem[len("model.language_model."):]
    if stem.startswith("model.visual."):
        return "vision_tower." + stem[len("model.visual."):]
    raise ValueError(f"unexpected magic-prompt LoRA target: {stem}")


def convert(source: Path, output: Path) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_vlm.models.qwen3_vl.config import ModelConfig, TextConfig, VisionConfig
    from mlx_vlm.models.qwen3_vl.qwen3_vl import Model
    from mflux.models.common.weights.loading.safetensors_reader import SafetensorsReader

    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output exists and is not empty: {output}")
    magic = source / "magic_prompt_lora"
    for required in (
        source / "text_encoder",
        magic / "adapter_model.safetensors",
        magic / "adapter_config.json",
        magic / "lm_head.safetensors",
        magic / "system_prompts.json",
    ):
        if not required.exists():
            raise ValueError(f"missing required magic-prompt input: {required}")

    output.mkdir(parents=True, exist_ok=True)
    print("[magic-q4] reading FP8 text encoder and PEFT adapter", flush=True)
    raw = {}
    for shard in sorted((source / "text_encoder").glob("*.safetensors")):
        raw.update(SafetensorsReader.read_file(shard))
    lora = SafetensorsReader.read_file(magic / "adapter_model.safetensors")
    lm_head = SafetensorsReader.read_file(magic / "lm_head.safetensors")["lm_head.weight"]
    adapter_config = json.loads((magic / "adapter_config.json").read_text())
    lora_scale = float(adapter_config.get("lora_alpha", 32)) / float(adapter_config.get("r", 128))

    lora_pairs = {}
    prefix = "base_model.model."
    for key in lora:
        if not key.startswith(prefix) or not key.endswith(".lora_A.weight"):
            continue
        stem = key[len(prefix):-len(".lora_A.weight")]
        b_key = prefix + stem + ".lora_B.weight"
        if b_key not in lora:
            raise ValueError(f"missing LoRA B tensor for {stem}")
        lora_pairs[_lora_target_key(stem)] = (lora[key], lora[b_key])

    print(f"[magic-q4] mapping and baking {len(lora_pairs)} LoRA targets", flush=True)
    mapped = {}
    for key, value in raw.items():
        if key.endswith(".weight_scale") or key == "__metadata__":
            continue
        target = _target_key(key)
        if target is None:
            continue
        scale = raw.get(key + "_scale")
        if scale is not None and key.endswith(".weight"):
            value = mx.from_fp8(value, dtype=mx.bfloat16) * scale.astype(mx.bfloat16)[:, None]
        if key == "visual.patch_embed.proj.weight":
            # PyTorch stores Conv3d weights as [out, in, D, H, W]; MLX uses
            # channel-last convolution weights [out, D, H, W, in].
            value = mx.transpose(value, (0, 2, 3, 4, 1))
        pair = lora_pairs.get(target[:-len(".weight")] if target.endswith(".weight") else target)
        if pair is not None and key.endswith(".weight"):
            a, b = pair
            value = value + (b.astype(mx.bfloat16) @ a.astype(mx.bfloat16)) * lora_scale
        mapped[target] = value
    mapped["language_model.lm_head.weight"] = lm_head
    del raw, lora, lm_head, lora_pairs

    cfg = _config(source)
    text_cfg = dict(cfg["text_config"])
    rope = text_cfg.get("rope_parameters") or {}
    if rope and "rope_theta" not in text_cfg:
        text_cfg["rope_theta"] = rope.get("rope_theta", 5000000)
        text_cfg["rope_scaling"] = {
            "mrope_section": rope.get("mrope_section", [24, 20, 20]),
            "rope_type": rope.get("rope_type", "default"),
            "mrope_interleaved": rope.get("mrope_interleaved", False),
        }
    vision_cfg = dict(cfg["vision_config"])
    if vision_cfg.get("model_type") == "qwen3_vl_vision":
        vision_cfg["model_type"] = "qwen3_vl"
    # Persist the normalized nested configs: mlx-vlm requires rope_theta and
    # rope_scaling in text_config, while upstream stores them as rope_parameters.
    cfg["text_config"] = text_cfg
    cfg["vision_config"] = vision_cfg
    tc = TextConfig.from_dict(text_cfg)
    vc = VisionConfig.from_dict(vision_cfg)
    model_config = ModelConfig(
        text_config=tc,
        vision_config=vc,
        model_type=cfg.get("model_type", "qwen3_vl"),
        image_token_id=cfg.get("image_token_id", 151655),
        video_token_id=cfg.get("video_token_id", 151656),
        vision_start_token_id=cfg.get("vision_start_token_id", 151652),
        vision_end_token_id=cfg.get("vision_end_token_id", 151653),
        vocab_size=int(tc.vocab_size),
    )
    model = Model(model_config)

    expected = {k for k, _ in tree_flatten(model.parameters())}
    missing = sorted(expected - set(mapped))
    unexpected = sorted(set(mapped) - expected)
    if missing or unexpected:
        raise ValueError(
            "magic-prompt weight mapping mismatch: "
            f"missing={missing[:5]} ({len(missing)}), unexpected={unexpected[:5]} ({len(unexpected)})"
        )
    print("[magic-q4] loading baked weights and quantizing to affine Q4/g64", flush=True)
    model.load_weights(list(mapped.items()), strict=True)
    del mapped
    # The vision tower's 4304-wide MLP is not divisible by a 64-element
    # quantization group. Keep that small tower in bf16 and quantize the 8B
    # language model, which carries essentially all of the checkpoint size.
    nn.quantize(
        model,
        group_size=64,
        bits=4,
        class_predicate=lambda path, module: path.startswith("language_model") and hasattr(module, "to_quantized"),
    )

    print("[magic-q4] saving sharded MLX checkpoint", flush=True)
    weights = dict(tree_flatten(model.parameters()))
    shard = {}
    shard_size = 0
    shard_index = 1
    weight_map = {}
    max_shard = 2 << 30
    for key, value in weights.items():
        if shard and shard_size + value.nbytes > max_shard:
            name = f"model-{shard_index:05d}-of-00002.safetensors"
            mx.save_safetensors(str(output / name), shard, metadata={"format": "mlx"})
            for shard_key in shard:
                weight_map[shard_key] = name
            shard_index += 1
            shard = {}
            shard_size = 0
        shard[key] = value
        shard_size += value.nbytes
    if shard:
        name = f"model-{shard_index:05d}-of-00002.safetensors"
        mx.save_safetensors(str(output / name), shard, metadata={"format": "mlx"})
        for shard_key in shard:
            weight_map[shard_key] = name
    (output / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"format": "mlx", "quantization": cfg["quantization"]},
        "weight_map": dict(sorted(weight_map.items())),
    }, indent=2), encoding="utf-8")

    # Normalize shard count in filenames when it is not two; consumers use the index.
    actual = len(set(weight_map.values()))
    if actual != 2:
        for old in output.glob("model-*-of-00002.safetensors"):
            parts = old.name.split("-of-")
            old.rename(output / f"{parts[0]}-of-{actual:05d}.safetensors")
        weight_map = {k: v.replace("of-00002", f"of-{actual:05d}") for k, v in weight_map.items()}
        (output / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"format": "mlx", "quantization": cfg["quantization"]},
            "weight_map": dict(sorted(weight_map.items())),
        }, indent=2), encoding="utf-8")

    (output / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for name in (
        "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
        "processor_config.json", "generation_config.json", "system_prompts.json",
    ):
        src = magic / name
        if src.exists():
            shutil.copy2(src, output / name)
    # Ideogram nests the image/video processor settings inside processor_config.json.
    # transformers.AutoProcessor expects the conventional split files, while mlx-vlm
    # can also construct its own processor from config.json; provide both forms.
    try:
        processor_cfg = json.loads((magic / "processor_config.json").read_text(encoding="utf-8"))
        if isinstance(processor_cfg.get("image_processor"), dict):
            (output / "preprocessor_config.json").write_text(
                json.dumps(processor_cfg["image_processor"], indent=2), encoding="utf-8"
            )
        if isinstance(processor_cfg.get("video_processor"), dict):
            (output / "video_preprocessor_config.json").write_text(
                json.dumps(processor_cfg["video_processor"], indent=2), encoding="utf-8"
            )
    except (OSError, ValueError):
        pass
    if not (output / "tokenizer.json").exists() and (source / "tokenizer" / "tokenizer.json").exists():
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            src = source / "tokenizer" / name
            if src.exists():
                shutil.copy2(src, output / name)
    print(f"[magic-q4] saved {output}", flush=True)


def main() -> int:
    args = _read_args()
    try:
        convert(Path(args.source).expanduser().resolve(), Path(args.output).expanduser().resolve())
    except Exception as exc:
        print(f"[magic-q4] ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
