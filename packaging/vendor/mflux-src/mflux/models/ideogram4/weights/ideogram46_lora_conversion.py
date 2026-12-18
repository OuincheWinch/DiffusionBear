import hashlib
import re
from pathlib import Path

import mlx.core as mx
import numpy as np

from mflux.models.common.lora.mapping.peft_lora_metadata import PeftLoRAMetadata


class Ideogram46LoRAConversion:
    """Convert official diffusers/PEFT Ideogram 4.6 LoRAs to the fused MLX layout.

    The diffusers transformer trains split attention projections (`to_q`, `to_k`,
    `to_v`, `to_out.0`). The MLX transformer fuses Q/K/V into one `attention.qkv`
    linear and names the output projection `attention.o`. Conversion is done once
    into a small cache file; alpha/rank scaling is folded into the converted B
    factors so the generic loader applies only the user scale.
    """

    VERSION = "ideogram46-diffusers-lora-v1"

    @staticmethod
    def convert_if_needed(lora_path: str) -> str:
        path = Path(lora_path).expanduser()
        try:
            loaded, metadata = mx.load(path, return_metadata=True)
        except (FileNotFoundError, ValueError, RuntimeError):
            return str(path)

        weights = dict(loaded.items())
        if not any(".attention.to_" in key for key in weights):
            return str(path)

        digest = hashlib.sha256()
        digest.update(Ideogram46LoRAConversion.VERSION.encode())
        digest.update(str(path).encode())
        digest.update(str(path.stat().st_mtime_ns).encode())
        digest.update(str(path.stat().st_size).encode())
        cache_dir = Path.home() / ".cache" / "mflux" / "lora-conversions"
        cache_dir.mkdir(parents=True, exist_ok=True)
        out_path = cache_dir / f"{path.stem}-{digest.hexdigest()[:16]}.safetensors"
        if out_path.exists():
            return str(out_path)

        converted = Ideogram46LoRAConversion._convert_weights(weights, metadata or {})
        mx.save_safetensors(
            out_path,
            converted,
            metadata={
                "mflux_conversion": Ideogram46LoRAConversion.VERSION,
                "mflux_alpha_scaling": "pre-applied",
                "source_file": path.name,
            },
        )
        return str(out_path)

    @staticmethod
    def _convert_weights(weights: dict, metadata: dict[str, str]) -> dict:
        configs = PeftLoRAMetadata.configs(metadata)
        passthrough: dict[str, mx.array] = {}
        qkv_groups: dict[str, dict[str, dict[str, mx.array]]] = {}

        for key, value in weights.items():
            matrix = Ideogram46LoRAConversion._matrix_name(key)
            if matrix not in ("lora_A", "lora_B"):
                continue
            module = key[: -len(Ideogram46LoRAConversion._matrix_suffix(key))]
            qkv_match = re.match(r"^(?P<prefix>.*?layers\.(?P<block>\d+)\.attention)\.to_(?P<part>[qkv])$", module)
            if qkv_match:
                prefix = qkv_match.group("prefix")
                part = qkv_match.group("part")
                qkv_groups.setdefault(prefix, {}).setdefault(part, {})[matrix] = value
                qkv_groups[prefix][part]["source_key"] = key
                continue

            target_module = Ideogram46LoRAConversion._remap_module(module)
            alpha_scale = Ideogram46LoRAConversion._alpha_scale(key, value, matrix, weights, configs)
            if matrix == "lora_B" and alpha_scale != 1.0:
                value = value * alpha_scale
            passthrough[f"{target_module}.{matrix}.weight"] = value

        converted = dict(passthrough)
        for prefix, parts in qkv_groups.items():
            missing = [part for part in ("q", "k", "v") if part not in parts or "lora_A" not in parts[part] or "lora_B" not in parts[part]]
            if missing:
                raise ValueError(f"Incomplete split QKV LoRA at {prefix}: missing {', '.join(missing)}")

            a_parts = []
            b_blocks = []
            input_dim = None
            hidden_dim = None
            for part in ("q", "k", "v"):
                a = parts[part]["lora_A"]
                b = parts[part]["lora_B"]
                source_key = parts[part]["source_key"]
                rank = int(a.shape[0])
                alpha_scale = Ideogram46LoRAConversion._alpha_scale(source_key, a, "lora_A", weights, configs, rank=rank)
                if alpha_scale != 1.0:
                    b = b * alpha_scale
                if input_dim is None:
                    input_dim = int(a.shape[1])
                    hidden_dim = int(b.shape[0])
                if int(a.shape[1]) != input_dim or int(b.shape[0]) != hidden_dim:
                    raise ValueError(f"Split QKV LoRA shape mismatch at {prefix}")
                a_parts.append(np.array(a))
                b_blocks.append(np.array(b))

            rank_total = sum(part.shape[0] for part in a_parts)
            fused_a = np.concatenate(a_parts, axis=0)
            fused_b = np.zeros((3 * hidden_dim, rank_total), dtype=b_blocks[0].dtype)
            rank_offset = 0
            for index, block in enumerate(b_blocks):
                rank = block.shape[1]
                rows = slice(index * hidden_dim, (index + 1) * hidden_dim)
                cols = slice(rank_offset, rank_offset + rank)
                fused_b[rows, cols] = block
                rank_offset += rank

            target_prefix = Ideogram46LoRAConversion._remap_module(prefix)
            converted[f"{target_prefix}.qkv.lora_A.weight"] = mx.array(fused_a)
            converted[f"{target_prefix}.qkv.lora_B.weight"] = mx.array(fused_b)

        return converted

    @staticmethod
    def _matrix_name(key: str) -> str | None:
        for name in ("lora_A", "lora_B"):
            if key.endswith(f".{name}.weight") or key.endswith(f".{name}"):
                return name
        return None

    @staticmethod
    def _matrix_suffix(key: str) -> str:
        for suffix in (".lora_A.weight", ".lora_B.weight", ".lora_A", ".lora_B"):
            if key.endswith(suffix):
                return suffix
        return ""

    @staticmethod
    def _remap_module(module: str) -> str:
        if ".attention.to_out.0" in module:
            module = module.replace(".attention.to_out.0", ".attention.o")
        if module.startswith("diffusion_model."):
            module = "transformer." + module.removeprefix("diffusion_model.")
        elif module.startswith("layers."):
            module = "transformer." + module
        return module

    @staticmethod
    def _alpha_scale(
        key: str,
        value: mx.array,
        matrix: str,
        weights: dict,
        configs: dict[str, dict],
        *,
        rank: int | None = None,
    ) -> float:
        if rank is None:
            rank = int(value.shape[0]) if matrix == "lora_A" else int(value.shape[1])
        alpha = PeftLoRAMetadata.alpha(key, configs, rank)
        if alpha is None:
            module = key[: -len(Ideogram46LoRAConversion._matrix_suffix(key))]
            alpha_key = f"{module}.alpha"
            if alpha_key in weights:
                alpha = float(weights[alpha_key])
        if alpha is None or rank <= 0:
            return 1.0
        return float(alpha) / float(rank)
