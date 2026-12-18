from typing import Any

import mlx.core as mx
from mlx import nn

from mflux.models.common.config import Config, ModelConfig
from mflux.models.common.vae.vae_decode_options import VAEDecodeOptions
from mflux.models.common.vae.vae_util import VAEUtil
from mflux.models.common.weights.saving.model_saver import ModelSaver
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
from mflux.models.ideogram4.ideogram46_initializer import Ideogram46Initializer
from mflux.models.ideogram4.latent_creator import Ideogram4LatentCreator
from mflux.models.ideogram4.model.ideogram4_scheduler import Ideogram4Scheduler
from mflux.models.ideogram4.model.ideogram4_text_encoder import Ideogram4PromptEncoder, Qwen3TextEncoder
from mflux.models.ideogram4.model.ideogram4_transformer import Ideogram4Transformer
from mflux.models.ideogram4.weights import Ideogram46WeightDefinition
from mflux.utils.apple_silicon import AppleSiliconUtil
from mflux.utils.exceptions import StopImageGenerationException
from mflux.utils.generated_image import GeneratedImage
from mflux.utils.image_util import ImageUtil


class Ideogram46(nn.Module):
    vae: Flux2VAE
    text_encoder: Qwen3TextEncoder | None
    conditional_transformer: Ideogram4Transformer

    def __init__(
        self,
        quantize: int | None = None,
        model_path: str | None = None,
        model_config: ModelConfig = ModelConfig.ideogram46_dev_fp8(),
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
        bake_lora: bool = True,
    ):
        super().__init__()
        Ideogram46Initializer.init(
            model=self,
            quantize=quantize,
            model_path=model_path,
            model_config=model_config,
            lora_paths=lora_paths,
            lora_scales=lora_scales,
            bake_lora=bake_lora,
        )

    def generate_image(
        self,
        seed: int,
        prompt: str | dict[str, Any],
        num_inference_steps: int | None = None,
        height: int = 1024,
        width: int = 1024,
        guidance: float | None = None,
        preset: str | None = None,
        strict_caption_validation: bool = False,
        warn_on_caption_issues: bool = True,
        cfg_end: float | None = None,
        pid_decode: bool = False,
        pid_degrade_sigma: float = 0.0,
    ) -> GeneratedImage:
        prompt = Ideogram4PromptEncoder.resolve_prompt(
            prompt,
            strict_caption_validation=False,
            warn_on_caption_issues=False,
        )
        Ideogram4LatentCreator.validate_dimensions(width=width, height=height)
        num_steps = int(num_inference_steps or 12)
        if num_steps < 1:
            raise ValueError(f"num_inference_steps must be >= 1, got {num_steps}")
        config = Config(
            width=width,
            height=height,
            guidance=1.0,
            scheduler="linear",
            model_config=self.model_config,
            num_inference_steps=num_steps,
        )
        inputs = Ideogram4PromptEncoder.build_inputs(self.tokenizers["ideogram4"], [prompt], height=height, width=width)
        llm_features = Ideogram4PromptEncoder.encode_prompt(
            prompt=prompt,
            width=width,
            height=height,
            inputs=inputs,
            text_encoder=self.text_encoder,
            prompt_cache=self.prompt_cache,
        )
        llm_features = self.conditional_transformer.project_llm_features(
            llm_features, inputs["indicator"], ModelConfig.precision, text_len=int(inputs["max_text_tokens"])
        )
        inputs["attention_mask"] = (
            Ideogram4Transformer.build_attention_mask(inputs["segment_ids"]) if inputs.get("has_padding") else None
        )
        # Materialize step-invariant tensors once. Without eval, MLX's lazy graph can
        # otherwise rebuild the large projection/mask inside every denoise closure call.
        if inputs["attention_mask"] is not None:
            mx.eval(llm_features, inputs["attention_mask"])
        else:
            mx.eval(llm_features)
        z = Ideogram4LatentCreator.create_noise(
            seed=seed,
            width=width,
            height=height,
            latent_dim=self.conditional_transformer.config.in_channels,
        )
        text_z_padding = mx.zeros(
            (1, int(inputs["max_text_tokens"]), self.conditional_transformer.config.in_channels),
            dtype=mx.float32,
        )
        # Ideogram 4.6 is guidance-free. The upstream 4.6 reference uses the
        # resolution-aware logit-normal V4_6_TURBO_12 schedule: mu 1.25,
        # std 2.25, alpha 0.25.
        t_values, s_values = Ideogram4Scheduler.make_timesteps(
            num_steps=num_steps,
            height=height,
            width=width,
            mu=1.25,
            std=2.25,
            alpha=0.25,
        )
        ctx = self.callbacks.start(seed=seed, prompt=prompt, config=config)
        ctx.before_loop(z)
        predict_conditional = self._predict_conditional(self.conditional_transformer)
        time_steps = config.time_steps
        # LiteCa loop-level hook (2026-12-17): the backend sets pipe._liteca_state
        # to a ResidualCacheState before generate_image. Keyed on the ascending
        # step_index so the order-1 extrapolation ratio is positive. A class-level
        # __call__ patch was tried first and only intercepted a fraction of the
        # calls (the staged attempt crashes and falls back to this monolithic loop),
        # which produced zero wall-clock gain and image corruption — hooking the
        # loop itself is exact: one transformer call per step, guidance-free.
        lc_state = getattr(self, "_liteca_state", None)
        for step_index in time_steps:
            try:
                schedule_index = num_steps - 1 - step_index
                t = mx.full((1,), float(t_values[schedule_index]), dtype=mx.float32)
                fc = None
                lc_step, lc_branch = step_index, 0
                if lc_state is not None:
                    lc_step, lc_branch = lc_state.next_step_for_key(step_index)
                    if not lc_state.is_anchor(lc_step):
                        fc = lc_state.extrapolate(lc_branch, lc_step, tuple(z.shape))
                if fc is None:
                    pos_v = predict_conditional(
                        z=z,
                        t=t,
                        text_z_padding=text_z_padding,
                        llm_features=llm_features,
                        inputs=inputs,
                    )
                    if lc_state is not None:
                        lc_state.record(lc_branch, lc_step, pos_v.astype(mx.float32))
                else:
                    pos_v = fc.astype(z.dtype)
                z = z + pos_v * float(s_values[schedule_index] - t_values[schedule_index])
                ctx.in_loop(step_index, z, time_steps=time_steps)
                mx.eval(z)
            except KeyboardInterrupt:  # noqa: PERF203
                ctx.interruption(step_index, z, time_steps=time_steps)
                raise StopImageGenerationException(
                    f"Stopping image generation at step {step_index + 1}/{config.num_inference_steps}"
                )
        del predict_conditional
        ctx.after_loop(z)
        latents = Ideogram4LatentCreator.unpack_latents(z, height, width)
        decoded = VAEUtil.decode(vae=self.vae, latent=latents, tiling_config=self.tiling_config)
        return ImageUtil.to_image(
            decoded_latents=decoded,
            config=config,
            seed=seed,
            prompt=prompt,
            quantization=self.bits,
            lora_paths=self.lora_paths,
            lora_scales=self.lora_scales,
            generation_time=time_steps.format_dict["elapsed"],
            generation_parameters=VAEDecodeOptions.generation_parameters(self),
        )

    def save_model(self, base_path: str) -> None:
        ModelSaver.save_model(model=self, bits=self.bits, base_path=base_path, weight_definition=Ideogram46WeightDefinition)

    @staticmethod
    def _predict_conditional(transformer: Ideogram4Transformer):
        def predict(
            *,
            z: mx.array,
            t: mx.array,
            text_z_padding: mx.array,
            llm_features: mx.array,
            inputs: dict[str, Any],
            reference_latents: mx.array | None = None,
            reference_projected: bool = False,
            reference_timestep: float | None = None,
        ) -> mx.array:
            num_ref = int(inputs.get("num_reference_tokens", 0))
            if num_ref:
                ref_z_padding = mx.zeros((1, num_ref, z.shape[-1]), dtype=z.dtype)
                pos_z = mx.concatenate([text_z_padding, ref_z_padding, z], axis=1)
            else:
                pos_z = mx.concatenate([text_z_padding, z], axis=1)
            ref_arg = None
            ref_mask = None
            if reference_latents is not None and num_ref:
                if reference_projected:
                    ref_arg = reference_latents
                else:
                    ref_zeros_text = mx.zeros(
                        (1, int(inputs["max_text_tokens"]), reference_latents.shape[-1]),
                        dtype=reference_latents.dtype,
                    )
                    ref_zeros_image = mx.zeros(
                        (1, int(inputs["num_image_tokens"]), reference_latents.shape[-1]),
                        dtype=reference_latents.dtype,
                    )
                    ref_arg = mx.concatenate([ref_zeros_text, reference_latents, ref_zeros_image], axis=1)
                ref_mask = inputs.get("reference_mask")
            pos_out = transformer(
                llm_features=llm_features,
                x=pos_z,
                t=t,
                position_ids=inputs["position_ids"],
                segment_ids=inputs["segment_ids"],
                indicator=inputs["indicator"],
                reference_latents=ref_arg,
                reference_mask=ref_mask,
                llm_features_projected=True,
                reference_projected=reference_projected,
                attention_mask=inputs.get("attention_mask"),
                use_segment_mask=bool(inputs.get("has_padding")),
                reference_timestep=reference_timestep,
            )
            start = int(inputs["max_text_tokens"]) + num_ref
            return pos_out[:, start : start + int(inputs["num_image_tokens"]), :]

        if AppleSiliconUtil.is_m1_or_m2():
            return predict
        return mx.compile(predict)
