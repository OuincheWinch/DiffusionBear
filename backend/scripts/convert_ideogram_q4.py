#!/usr/bin/env python3
"""Convert a local Ideogram 4 FP8 checkpoint to an mflux Q4 checkpoint.

Run on the Apple Silicon machine with the repo venv, from backend/:

    ../venv/bin/python scripts/convert_ideogram_q4.py \
        --source /path/to/ideogram-4-fp8 \
        --output /path/to/ideogram-4-mflux-q4

The heavy lifting is deliberately mflux's own Ideogram4 loader/saver: FP8 weight
decoding, architecture mapping, layer quantization and sharded safetensors writing
stay in one pinned implementation instead of being duplicated here.
"""

from __future__ import annotations

import argparse
import re
import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ideogram_layout import ideogram_layout_report  # noqa: E402

DEFAULT_OUTPUT = "ideogram-4.6-mflux-q4"

PRECISION_PROFILES = {
    "q4": {"vae": 4, "conditional_transformer": 4, "unconditional_transformer": 4, "text_encoder": 4},
    "q8": {"vae": 8, "conditional_transformer": 8, "unconditional_transformer": 8, "text_encoder": 8},
    "te-q8": {"vae": 4, "conditional_transformer": 4, "unconditional_transformer": 4, "text_encoder": 8},
    "dit-q8": {"vae": 4, "conditional_transformer": 8, "unconditional_transformer": 8, "text_encoder": 4},
    "boundary-q4": {"vae": 4, "conditional_transformer": 4, "unconditional_transformer": 4, "text_encoder": 4},
}

BOUNDARY_TRANSFORMER_PREFIXES = (
    "input_proj",
    "llm_cond_proj",
    "ref_latent_proj",
    "final_layer",
    "embed_image_indicator",
    "reference_latent_indicator",
    "adaln_proj",
    "t_embedding",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Local ideogram-ai/ideogram-4-fp8 diffusers checkpoint")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Empty or missing target directory for the mflux Q4 save")
    parser.add_argument("--version", choices=("4", "4.6"), default="4.6", help="Upstream checkpoint architecture")
    parser.add_argument(
        "--precision-profile",
        choices=tuple(PRECISION_PROFILES),
        default="boundary-q4",
        help="Component quantization profile: uniform q4/q8, one component at q8, or q4 with sensitive boundary/AdaLN projections left at source precision",
    )
    parser.add_argument("--skip-magic-prompt", action="store_true", help="Do not convert the Ideogram 4.6 magic-prompt LoRA")
    return parser.parse_args(argv)


def _stored_mflux_quantization(source: Path) -> str | None:
    for index in sorted(source.glob("*/model.safetensors.index.json")):
        try:
            level = json.loads(index.read_text(encoding="utf-8")).get("metadata", {}).get("quantization_level")
        except (OSError, ValueError):
            continue
        if level not in (None, "", "None", "null"):
            return str(level)
    return None


def _validate_fp8_source(source: Path) -> None:
    stored = _stored_mflux_quantization(source)
    if stored is not None:
        raise ValueError(
            f"source is already an mflux Q{stored} save, not the FP8 upstream checkpoint; "
            "conversion would preserve the stored precision while mislabeling it Q4"
        )
    config_path = source / "text_encoder" / "config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read text_encoder/config.json: {exc}") from exc
    if config.get("ideogram_fp8_weight_only") is not True:
        raise ValueError("source is not the expected FP8 checkpoint (text_encoder config lacks ideogram_fp8_weight_only=true)")


def validate_paths(source: str, output: str) -> tuple[Path, Path]:
    src = Path(source).expanduser().resolve()
    dst = Path(output).expanduser().resolve()
    ok, reason, _ = ideogram_layout_report(src)
    if not ok:
        raise ValueError(f"invalid Ideogram FP8 source: {reason}")
    _validate_fp8_source(src)
    if src == dst:
        raise ValueError("--output must differ from --source")
    if dst.exists() and any(dst.iterdir()):
        raise ValueError(f"--output already exists and is not empty: {dst}")
    return src, dst


def _copy_lightweight_configs(source: Path, output: Path) -> None:
    import shutil

    for relative in (
        "model_index.json",
        "scheduler/scheduler_config.json",
        "transformer/config.json",
        "unconditional_transformer/config.json",
        "text_encoder/config.json",
        "vae/config.json",
    ):
        src = source / relative
        if src.is_file():
            dst = output / relative
            dst.parent.mkdir(parents=True, exist_ok=True)
            if relative == "text_encoder/config.json":
                try:
                    config = json.loads(src.read_text(encoding="utf-8"))
                    config["ideogram_fp8_weight_only"] = False
                    dst.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
                    continue
                except (OSError, ValueError):
                    pass
            shutil.copy2(src, dst)


def _profile_predicate(component_name: str, profile: str, base_predicate):
    if profile != "boundary-q4":
        return base_predicate

    def predicate(path: str, module) -> bool:
        if component_name in ("conditional_transformer", "unconditional_transformer"):
            if any(path == prefix or path.startswith(prefix + ".") for prefix in BOUNDARY_TRANSFORMER_PREFIXES):
                return False
            # Official Ideogram 4.6 NF4 keeps every block AdaLN modulation in BF16
            # (transformer/nf4_keep_bf16.json); these small conditioning projections
            # are the most quantization-sensitive part of the DiT.
            if re.fullmatch(r"layers\.\d+\.adaln_modulation", path):
                return False
        if component_name == "text_encoder" and path == "embed_tokens":
            return False
        return base_predicate(path, module)

    return predicate


def convert(source: Path, output: Path, version: str = "4.6", precision_profile: str = "q4") -> dict:
    try:
        import gc

        import mlx.core as mx
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.common.weights.loading.weight_applier import WeightApplier
        from mflux.models.common.weights.loading.weight_definition import ComponentDefinition
        from mflux.models.common.weights.loading.weight_loader import WeightLoader
        from mflux.models.common.weights.saving.model_saver import ModelSaver
        from mflux.models.common.weights.saving.saved_model_info import SavedModelInfo
        from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
        from mflux.models.ideogram4.ideogram4_initializer import Ideogram4Initializer
        from mflux.models.ideogram4.model.ideogram4_text_encoder import Qwen3TextEncoder
        from mflux.models.ideogram4.model.ideogram4_transformer import Ideogram4Transformer
        from mflux.models.ideogram4.weights import Ideogram4WeightDefinition, Ideogram46WeightDefinition
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("mflux/MLX is unavailable; run this script in the macOS DiffusionBear venv") from exc

    def component_model(component_name: str):
        if component_name == "vae":
            return Flux2VAE()
        if component_name == "conditional_transformer":
            return Ideogram4Transformer(Ideogram4Initializer._transformer_config(source / "transformer"))
        if component_name == "unconditional_transformer":
            return Ideogram4Transformer(Ideogram4Initializer._transformer_config(source / "unconditional_transformer"))
        if component_name == "text_encoder":
            return Qwen3TextEncoder(**Ideogram4Initializer._text_encoder_kwargs(source / "text_encoder"))
        raise ValueError(f"unknown Ideogram component: {component_name}")

    output.mkdir(parents=True, exist_ok=True)
    weight_definition = Ideogram46WeightDefinition if version == "4.6" else Ideogram4WeightDefinition
    components = weight_definition.get_components()
    save_subdirs = ComponentDefinition.save_subdirs(components)
    for component in components:
        component_bits = PRECISION_PROFILES[precision_profile].get(component.name, 4)
        print(f"[ideogram-q4] converting {component.name} at q{component_bits} ({precision_profile})", flush=True)
        weights = WeightLoader.load_single_local(component=component, root_path=source)
        model = component_model(component.name)
        bits = WeightApplier.apply_and_quantize_single(
            weights=weights,
            model=model,
            component=component,
            quantize_arg=component_bits,
            quantization_predicate=_profile_predicate(component.name, precision_profile, weight_definition.quantization_predicate),
        )
        # ModelSaver shards at 2 GiB. MLX evaluates each shard as it is written, so the
        # FP8 source expressions do not have to be materialized as one full checkpoint.
        ModelSaver._save_weights(str(output), bits or component_bits, model, save_subdirs[component.name])
        del model, weights
        gc.collect()
        mx.clear_cache()

    print("[ideogram-q4] copying tokenizer/config metadata", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(source / "tokenizer")
    tokenizer.save_pretrained(output / "tokenizer")
    del tokenizer
    _copy_lightweight_configs(source, output)
    gc.collect()
    mx.clear_cache()
    uniform_bits = len({bits for name, bits in PRECISION_PROFILES[precision_profile].items() if name in save_subdirs}) == 1
    quantize = PRECISION_PROFILES[precision_profile]["text_encoder"] if uniform_bits else None
    info = SavedModelInfo.write(
        target=output,
        key="ideogram-4.6-dev-fp8" if version == "4.6" else "ideogram-4-fp8",
        model_path=str(source),
        model_config_repo_id=(ModelConfig.ideogram46_dev_fp8().model_name if version == "4.6" else ModelConfig.ideogram4_fp8().model_name),
        quantize=quantize,
        lora_sources=[],
        lora_files=[],
        lora_scales=[],
    )
    info["precision_profile"] = precision_profile
    info["component_bits"] = {
        component.name: PRECISION_PROFILES[precision_profile].get(component.name, 4)
        for component in components
    }
    info_path = output / SavedModelInfo.FILE_NAME
    info_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        source, output = validate_paths(args.source, args.output)
        info = convert(source, output, version=args.version, precision_profile=args.precision_profile)
        if args.version == "4.6" and not args.skip_magic_prompt:
            scripts_dir = Path(__file__).resolve().parent
            if str(scripts_dir) not in sys.path:
                sys.path.insert(0, str(scripts_dir))
            from convert_ideogram46_magic_prompt import convert as convert_magic_prompt

            magic_output = output.parent / "ideogram-4.6-magic-prompt-q4"
            magic_source = source / "magic_prompt_lora"
            if not (magic_source / "adapter_model.safetensors").exists():
                print(
                    "[ideogram-q4] WARNING: magic_prompt_lora is absent from the source snapshot; "
                    "the image model conversion is complete, but magic prompt was skipped. "
                    "Download that folder from ideogram-ai/Ideogram-4.6-dev-fp8 and run "
                    "scripts/convert_ideogram46_magic_prompt.py to add it.",
                    flush=True,
                )
            else:
                if (magic_output / "mflux_model.json").exists():
                    print(f"[ideogram-q4] reusing existing magic-prompt checkpoint {magic_output}", flush=True)
                elif magic_output.exists() and any(magic_output.iterdir()):
                    raise ValueError(f"magic-prompt output exists and is incomplete: {magic_output}")
                else:
                    print(f"[ideogram-q4] converting magic-prompt LoRA to {magic_output}", flush=True)
                    convert_magic_prompt(source, magic_output)
    except Exception as exc:
        print(f"[ideogram-q4] ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"[ideogram-q4] saved {info.get('size_gb')} GB to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
