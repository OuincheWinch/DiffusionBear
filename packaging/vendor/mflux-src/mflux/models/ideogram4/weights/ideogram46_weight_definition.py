from __future__ import annotations

from pathlib import Path
from typing import List

from mflux.models.common.config import ModelConfig
from mflux.models.common.weights.loading.weight_definition import ComponentDefinition
from mflux.models.flux2.weights.flux2_weight_mapping import Flux2WeightMapping
from mflux.models.ideogram4.weights.ideogram4_weight_definition import Ideogram4WeightDefinition
from mflux.models.ideogram4.weights.ideogram4_weight_mapping import Ideogram4WeightMapping


class Ideogram46WeightDefinition(Ideogram4WeightDefinition):
    @staticmethod
    def get_components() -> List[ComponentDefinition]:
        return [
            ComponentDefinition(
                name="vae",
                hf_subdir="vae",
                num_blocks=4,
                precision=ModelConfig.precision,
                skip_quantization=True,
                mapping_getter=Flux2WeightMapping.get_vae_mapping,
            ),
            ComponentDefinition(
                name="conditional_transformer",
                hf_subdir="transformer",
                loading_mode="fp8_safetensors",
                weight_transform=Ideogram4WeightMapping.prepare_tensor,
            ),
            ComponentDefinition(
                name="text_encoder",
                hf_subdir="text_encoder",
                loading_mode="fp8_safetensors",
                weight_prefix_filters=["language_model."],
                key_transform=Ideogram4WeightMapping.transform_text_encoder_key,
                weight_transform=Ideogram4WeightMapping.prepare_tensor,
            ),
        ]

    @staticmethod
    def get_download_patterns() -> List[str]:
        return [
            "model_index.json",
            "scheduler/*.json",
            "vae/*.safetensors",
            "vae/*.json",
            "transformer/*.safetensors",
            "transformer/*.json",
            "text_encoder/*.safetensors",
            "text_encoder/*.json",
            "tokenizer/**",
        ]

    @staticmethod
    def validate_fp8_checkpoint(root: str | Path) -> Path:
        checkpoint = Path(root).expanduser()
        if Ideogram46WeightDefinition._is_mflux_saved_checkpoint(checkpoint):
            return checkpoint
        text_encoder_config = Ideogram46WeightDefinition._load_json(checkpoint / "text_encoder" / "config.json")
        if text_encoder_config.get(Ideogram46WeightDefinition.FP8_TEXT_ENCODER_CONFIG_KEY) is True:
            return checkpoint
        raise ValueError(
            "Ideogram 4.6 support currently requires the FP8 checkpoint layout "
            f"(expected text_encoder/config.json to contain "
            f"{Ideogram46WeightDefinition.FP8_TEXT_ENCODER_CONFIG_KEY!r}: true): {checkpoint}"
        )

    @staticmethod
    def _is_mflux_saved_checkpoint(root) -> bool:
        for component in Ideogram46WeightDefinition.get_components():
            index_path = root / component.hf_subdir / "model.safetensors.index.json"
            if not index_path.exists():
                continue
            index = Ideogram46WeightDefinition._load_json(index_path)
            metadata = index.get("metadata")
            if isinstance(metadata, dict) and metadata.get("mflux_version"):
                return True
        return False

    @staticmethod
    def is_builtin_name(name: str | None) -> bool:
        if name is None:
            return False
        try:
            return ModelConfig.from_name(name).model_name == ModelConfig.ideogram46_dev_fp8().model_name
        except ValueError:
            return False

    @staticmethod
    def resolve_inference_config(
        model: str,
        base_model: str | None,
        model_path: str | None,
    ) -> ModelConfig:
        if Ideogram46WeightDefinition.is_builtin_name(model) or Ideogram46WeightDefinition.is_builtin_name(base_model):
            return ModelConfig.ideogram46_dev_fp8()
        if model_path is None:
            return ModelConfig.from_name(model, base_model=base_model)
        return ModelConfig.ideogram46_dev_fp8()
