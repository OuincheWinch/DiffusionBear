import re
from collections.abc import Iterable

import mlx.core as mx

from mflux.models.common.lora.mapping.peft_lora_metadata import PeftLoRAMetadata

_SPLIT_MATRIX = re.compile(
    r"^(?P<base>(?:transformer|diffusion_model)\.layers\.\d+\.attention\."
    r"(?P<member>to_q|to_k|to_v|qkv\.v_slice))\.lora_(?P<kind>A|B)(?:\.weight)?$"
)
_SPLIT_ALPHA = re.compile(
    r"^(?P<base>(?:transformer|diffusion_model)\.layers\.\d+\.attention\."
    r"(?P<member>to_q|to_k|to_v|qkv\.v_slice))\.alpha$"
)
_SPLIT_ORDER = ("to_q", "to_k", "to_v", "qkv.v_slice")
_BAND = {"to_q": 0, "to_k": 1, "to_v": 2, "qkv.v_slice": 2}


def _normalize_key(key: str) -> str:
    key = re.sub(r"(\.attention)\.to_out\.0\.", r"\1.o.", key)
    return re.sub(r"(\.lora_[AB])$", r"\1.weight", key)


def _split_base(base: str) -> str:
    return base.rsplit(".attention.", 1)[0] + ".attention"


def normalize_ideogram_lora(
    weights: dict[str, mx.array],
    adapter_configs: dict[str, dict] | None = None,
) -> dict[str, mx.array]:
    """Normalize Ideogram PEFT and PreciseLock tensors to the native mflux layout."""
    adapter_configs = adapter_configs or {}
    normalized: dict[str, mx.array] = {}
    source_keys: dict[str, str] = {}
    renamed_lora_a: dict[str, tuple[str, mx.array]] = {}
    split: dict[str, dict[str, dict[str, tuple[str, mx.array]]]] = {}
    split_alphas: dict[str, dict[str, tuple[str, mx.array]]] = {}

    for source_key, value in weights.items():
        key = _normalize_key(source_key)
        matrix_match = _SPLIT_MATRIX.fullmatch(key)
        alpha_match = _SPLIT_ALPHA.fullmatch(key)
        if matrix_match:
            base = matrix_match.group("base")
            member = matrix_match.group("member")
            kind = matrix_match.group("kind")
            block_base = _split_base(base)
            slot = split.setdefault(block_base, {}).setdefault(member, {})
            if kind in slot:
                raise ValueError(f"Duplicate Ideogram LoRA keys {slot[kind][0]} and {source_key}")
            slot[kind] = (source_key, value)
            continue
        if alpha_match:
            block_base = _split_base(alpha_match.group("base"))
            member = alpha_match.group("member")
            slot = split_alphas.setdefault(block_base, {})
            if member in slot:
                raise ValueError(f"Duplicate Ideogram LoRA alpha keys {slot[member][0]} and {source_key}")
            slot[member] = (source_key, value)
            continue
        if key in normalized:
            raise ValueError(f"LoRA keys {source_keys[key]} and {source_key} normalize to the same key {key}")
        normalized[key] = value
        source_keys[key] = source_key
        if source_key != key and key.endswith(".lora_A.weight"):
            renamed_lora_a[key.removesuffix(".lora_A.weight")] = (source_key, value)

    for native_base, (original_a_key, a) in renamed_lora_a.items():
        alpha_key = f"{native_base}.alpha"
        if alpha_key in normalized:
            continue
        alpha = PeftLoRAMetadata.alpha(original_a_key, adapter_configs, int(a.shape[0]))
        if alpha is not None:
            normalized[alpha_key] = mx.array(alpha, dtype=mx.float32)

    for block_base, members in split.items():
        native_base = f"{block_base}.qkv"
        native_keys = [
            key for key in normalized
            if key == f"{native_base}.alpha"
            or key in (f"{native_base}.lora_A.weight", f"{native_base}.lora_B.weight")
        ]
        split_keys = [
            source_key
            for pair in members.values()
            for source_key, _ in pair.values()
        ]
        split_keys.extend(source_key for source_key, _ in split_alphas.get(block_base, {}).values())
        if native_keys:
            raise ValueError(
                f"Ideogram block has native qkv and split attention LoRA keys: "
                f"{', '.join(sorted(source_keys[key] for key in native_keys) + sorted(split_keys))}"
            )

        ordered_members: list[tuple[str, mx.array, mx.array, float]] = []
        hidden_size = None
        input_size = None
        for member in _SPLIT_ORDER:
            pair = members.get(member)
            if pair is None:
                continue
            if "A" not in pair or "B" not in pair:
                present = ", ".join(key for key, _ in pair.values())
                raise ValueError(f"Incomplete Ideogram split LoRA pair for {member}: {present}")
            a_key, a = pair["A"]
            _, b = pair["B"]
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
                raise ValueError(f"Ideogram LoRA shape mismatch for {a_key}: A {a.shape}, B {b.shape}")
            if hidden_size is None:
                hidden_size = b.shape[0]
                input_size = a.shape[1]
            if b.shape[0] != hidden_size or a.shape[1] != input_size:
                raise ValueError(
                    f"Ideogram split LoRA dimensions disagree in {block_base}: "
                    f"expected output/input widths {hidden_size}/{input_size}, got {b.shape[0]}/{a.shape[1]}"
                )
            rank = a.shape[0]
            if member == "qkv.v_slice":
                multiplier = 1.0
            else:
                alpha_pair = split_alphas.get(block_base, {}).get(member)
                alpha = None
                if alpha_pair is not None:
                    alpha = float(alpha_pair[1].item())
                if alpha is None:
                    alpha = PeftLoRAMetadata.alpha(a_key, adapter_configs, rank)
                multiplier = (float(alpha) if alpha is not None else float(rank)) / rank
            ordered_members.append((member, a.astype(mx.float32), b.astype(mx.float32) * multiplier, rank))

        if not ordered_members or hidden_size is None:
            continue
        total_rank = sum(rank for _, _, _, rank in ordered_members)
        fused_a = mx.concatenate([a for _, a, _, _ in ordered_members], axis=0)
        bands = []
        for band in range(3):
            bands.append(
                mx.concatenate(
                    [
                        b if _BAND[member] == band else mx.zeros((hidden_size, rank), dtype=mx.float32)
                        for member, _, b, rank in ordered_members
                    ],
                    axis=1,
                )
            )
        fused_b = mx.concatenate(bands, axis=0)
        normalized[f"{native_base}.lora_A.weight"] = fused_a
        normalized[f"{native_base}.lora_B.weight"] = fused_b
        normalized[f"{native_base}.alpha"] = mx.array(total_rank, dtype=mx.float32)

    return normalized


def normalize_ideogram_lora_keys(keys: Iterable[str]) -> tuple[str, ...]:
    """Key-only equivalent of normalize_ideogram_lora for compatibility checks."""
    normalized: set[str] = set()
    split: dict[str, dict[str, set[str]]] = {}
    for source_key in keys:
        key = _normalize_key(source_key)
        matrix_match = _SPLIT_MATRIX.fullmatch(key)
        alpha_match = _SPLIT_ALPHA.fullmatch(key)
        if matrix_match:
            block_base = _split_base(matrix_match.group("base"))
            member = matrix_match.group("member")
            split.setdefault(block_base, {}).setdefault(member, set()).add(matrix_match.group("kind"))
            continue
        if alpha_match:
            continue
        normalized.add(key)

    for block_base, members in split.items():
        native_base = f"{block_base}.qkv"
        native = sorted(
            key for key in normalized
            if key == f"{native_base}.alpha"
            or key in (f"{native_base}.lora_A.weight", f"{native_base}.lora_B.weight")
        )
        if native:
            split_keys = sorted(
                f"{block_base}.{member}.lora_{kind}.weight"
                for member, kinds in members.items()
                for kind in kinds
            )
            raise ValueError(
                f"Ideogram block has native qkv and split attention LoRA keys: "
                f"{', '.join(native + split_keys)}"
            )
        if any("A" in kinds and "B" in kinds for kinds in members.values()):
            normalized.update(
                (f"{native_base}.lora_A.weight", f"{native_base}.lora_B.weight", f"{native_base}.alpha")
            )

    return tuple(sorted(normalized))
