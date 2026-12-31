from pathlib import Path

import mlx.core as mx

from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.models.common.config import ModelConfig
from mflux.models.common.lora.mapping.lora_loader import LoRALoader
from mflux.models.common.resolution.path_resolution import PathResolution
from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution
from mflux.models.common.tokenizer import TokenizerLoader
from mflux.models.common.vae.block_decoder import VAEBlockDecoder
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
from mflux.models.ideogram4.ideogram4_initializer import Ideogram4Initializer
from mflux.models.ideogram4.model.ideogram4_text_encoder import Qwen3TextEncoder
from mflux.models.ideogram4.model.ideogram4_transformer import Ideogram4Transformer
from mflux.models.ideogram4.weights import Ideogram46WeightDefinition, Ideogram4LoRAMapping
from mflux.models.ideogram4.weights.ideogram46_lora_conversion import Ideogram46LoRAConversion
from mflux.models.ideogram4.weights.ideogram4_lora_fusion import normalize_ideogram_lora


class Ideogram46Initializer:
    @staticmethod
    def init(
        model,
        model_config: ModelConfig,
        quantize: int | None,
        model_path: str | None = None,
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
        bake_lora: bool = True,
    ) -> None:
        path = PrequantizedResolution.weights_root(
            model_config, model_path, quantize, has_loras=bool(lora_paths), bake_lora=bake_lora
        )
        root_path = Ideogram46Initializer._resolve_model_path(path)
        model.prompt_cache = {}
        model.model_config = model_config
        model.model_path = root_path
        model.callbacks = CallbackRegistry()
        model.tiling_config = None
        model.lora_paths = None
        model.lora_scales = None

        from mflux.models.common.weights.loading.weight_loader import WeightLoader

        weights = WeightLoader.load(weight_definition=Ideogram46WeightDefinition, model_path=str(root_path))
        model.tokenizers = TokenizerLoader.load_all(
            definitions=Ideogram46WeightDefinition.get_tokenizers(),
            model_path=str(root_path),
        )
        model.vae = Flux2VAE()
        model.vae.decode_mode = VAEBlockDecoder.LOW_MEMORY
        model.conditional_transformer = Ideogram4Transformer(
            Ideogram4Initializer._transformer_config(root_path / "transformer")
        )
        model.text_encoder = Qwen3TextEncoder(**Ideogram4Initializer._text_encoder_kwargs(root_path / "text_encoder"))
        tree = weights.components.get("conditional_transformer")
        if tree:
            Ideogram4Initializer._rebuild_q8_folded_layers(model.conditional_transformer, tree)
        model.bits = WeightApplier.apply_and_quantize(
            weights=weights,
            quantize_arg=quantize,
            weight_definition=Ideogram46WeightDefinition,
            models={
                "vae": model.vae,
                "conditional_transformer": model.conditional_transformer,
                "text_encoder": model.text_encoder,
            },
        )
        del weights
        mx.eval(model)
        mx.clear_cache()
        Ideogram46Initializer._apply_lora(model, lora_paths, lora_scales, bake_lora)

    @staticmethod
    def _apply_lora(
        model,
        lora_paths: list[str] | None,
        lora_scales: list[float] | None,
        bake_lora: bool,
    ) -> None:
        converted_lora_paths = [Ideogram46LoRAConversion.convert_if_needed(path) for path in (lora_paths or [])]
        model.lora_paths, model.lora_scales = LoRALoader.load_and_apply_lora(
            lora_mapping=Ideogram4LoRAMapping.get_mapping(),
            transformer=model.conditional_transformer,
            lora_paths=converted_lora_paths,
            lora_scales=lora_scales,
            bake_lora=bake_lora,
            weight_transform=normalize_ideogram_lora,
        )

    @staticmethod
    def _resolve_model_path(path: str) -> Path:
        root_path = PathResolution.resolve(path=path, patterns=Ideogram46WeightDefinition.get_download_patterns())
        if root_path is None:
            raise ValueError(f"No model path resolved for {path!r}")
        return Ideogram46WeightDefinition.validate_fp8_checkpoint(root_path)
