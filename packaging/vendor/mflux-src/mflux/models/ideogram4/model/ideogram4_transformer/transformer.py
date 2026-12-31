import mlx.core as mx
from mlx import nn

from mflux.models.common.compute_precision import ComputePrecision
from mflux.models.common.config import ModelConfig
from mflux.models.ideogram4.model.ideogram4_transformer.attention import Ideogram4Attention
from mflux.models.ideogram4.model.ideogram4_transformer.config import Ideogram4Config
from mflux.models.ideogram4.model.ideogram4_transformer.feed_forward import Ideogram4MLP
from mflux.models.ideogram4.model.ideogram4_transformer.fp8_linear import Fp8Linear
from mflux.models.ideogram4.model.ideogram4_transformer.modulation import (
    Ideogram4EmbedScalar,
    Ideogram4FinalLayer,
    Ideogram4RMSNorm,
)
from mflux.models.ideogram4.model.ideogram4_transformer.rope_embedder import Ideogram4MRoPE
from mflux.models.ideogram4.model.ideogram4_transformer.transformer_block import Ideogram4TransformerBlock


class Ideogram4Transformer(nn.Module):
    def __init__(self, config: Ideogram4Config | None = None) -> None:
        super().__init__()
        self.config = config or Ideogram4Config()
        head_dim = self.config.emb_dim // self.config.num_heads
        self.input_proj = Fp8Linear(self.config.in_channels, self.config.emb_dim, bias=True)
        self.llm_cond_norm = Ideogram4RMSNorm(self.config.llm_features_dim, eps=1e-6)
        self.llm_cond_proj = Fp8Linear(self.config.llm_features_dim, self.config.emb_dim, bias=True)
        self.t_embedding = Ideogram4EmbedScalar(self.config.emb_dim, input_range=(0.0, 1.0))
        self.adaln_proj = Fp8Linear(self.config.emb_dim, self.config.adanln_dim)
        self.embed_image_indicator = nn.Embedding(2, self.config.emb_dim)
        if self.config.ref_in_channels is not None:
            self.ref_latent_proj = Fp8Linear(self.config.ref_in_channels, self.config.emb_dim, bias=True)
            self.reference_latent_indicator = nn.Embedding(2, self.config.emb_dim)
        self.rotary_emb = Ideogram4MRoPE(
            head_dim=head_dim,
            base=self.config.rope_theta,
            mrope_section=self.config.mrope_section,
        )
        self.layers = [
            Ideogram4TransformerBlock(
                hidden_size=self.config.emb_dim,
                intermediate_size=self.config.intermediate_size,
                num_heads=self.config.num_heads,
                norm_eps=self.config.norm_eps,
                adanln_dim=self.config.adanln_dim,
            )
            for _ in range(self.config.num_layers)
        ]
        self.final_layer = Ideogram4FinalLayer(
            hidden_size=self.config.emb_dim,
            out_channels=self.config.in_channels,
            adanln_dim=self.config.adanln_dim,
        )

    def __call__(
        self,
        *,
        llm_features: mx.array,
        x: mx.array,
        t: mx.array,
        position_ids: mx.array,
        segment_ids: mx.array,
        indicator: mx.array,
        include_llm: bool = True,
        reference_latents: mx.array | None = None,
        reference_mask: mx.array | None = None,
        llm_features_projected: bool = False,
        reference_projected: bool = False,
        attention_mask: mx.array | None = None,
        use_segment_mask: bool = True,
        reference_timestep: float | None = None,
    ) -> mx.array:
        _, _, in_channels = x.shape
        if in_channels != self.config.in_channels:
            raise ValueError(f"x has {in_channels} channels, expected {self.config.in_channels}")
        x = x.astype(ModelConfig.precision)
        t = t.astype(ModelConfig.precision)
        output_image_mask = (indicator == 2).astype(x.dtype)[..., None]

        x = x * output_image_mask
        x = self.input_proj(x) * output_image_mask

        compressed_reference_timestep = reference_timestep is not None and reference_mask is not None and t.ndim == 1
        if compressed_reference_timestep:
            reference_t = mx.full_like(t, float(reference_timestep))
            t_pair = mx.stack([t, reference_t], axis=1)
            t_cond = self.t_embedding(t_pair)
        else:
            t_cond = self.t_embedding(t)
            if t.ndim == 1:
                t_cond = t_cond[:, None, :]
        adaln_input = nn.silu(self.adaln_proj(t_cond))
        adaln_input_final = adaln_input
        if compressed_reference_timestep:
            ref = reference_mask.astype(x.dtype)[..., None]
            base = adaln_input[:, 0:1, :]
            adaln_input_final = base + (adaln_input[:, 1:2, :] - base) * ref

        if include_llm:
            if llm_features_projected:
                projected_llm_features = llm_features.astype(ModelConfig.precision)
            else:
                projected_llm_features = self.project_llm_features(llm_features, indicator, x.dtype)
            h = x + projected_llm_features
        else:
            # The unconditional branch is image-only: indicator is never 3, so the
            # large Qwen feature projection is exactly zero after masking. Skipping it
            # avoids a 53248-wide projection over every image token (and its allocation).
            h = x
        h = h + self.embed_image_indicator((indicator == 2).astype(mx.int32))
        if reference_latents is not None or reference_mask is not None:
            if self.config.ref_in_channels is None:
                raise ValueError("reference latents require an Ideogram checkpoint with ref_in_channels")
            if reference_latents is None or reference_mask is None:
                raise ValueError("reference_latents and reference_mask must be provided together")
            if reference_projected:
                projected_reference = reference_latents.astype(ModelConfig.precision)
            else:
                ref_mask = reference_mask.astype(x.dtype)[..., None]
                reference_latents = reference_latents.astype(ModelConfig.precision) * ref_mask
                projected_reference = self.ref_latent_proj(reference_latents) * ref_mask
            h = h + projected_reference
            h = h + self.reference_latent_indicator(reference_mask.astype(mx.int32))

        cos, sin = self.rotary_emb(position_ids)
        cos = cos.astype(h.dtype)
        sin = sin.astype(h.dtype)
        layer_segment_ids = segment_ids
        if not use_segment_mask:
            layer_segment_ids = None
        elif attention_mask is None:
            attention_mask = self.build_attention_mask(segment_ids)
        for layer in self.layers:
            h = layer(
                h,
                segment_ids=layer_segment_ids,
                cos=cos,
                sin=sin,
                adaln_input=adaln_input,
                attention_mask=attention_mask,
                reference_mask=reference_mask if compressed_reference_timestep else None,
            )
        return self.final_layer(h, c=adaln_input_final).astype(mx.float32)

    @staticmethod
    def build_attention_mask(segment_ids: mx.array, dtype: mx.Dtype = ModelConfig.precision) -> mx.array:
        # Inference uses one unpacked sample per batch row. For valid queries, the
        # original same-segment SxS mask is exactly equivalent to masking invalid
        # keys only; padding query rows are never consumed downstream. The compact
        # broadcast mask avoids an S² float32 tensor at large resolutions.
        batch_size, seq_len = segment_ids.shape
        valid_keys = (segment_ids >= 0)[:, None, None, :]
        return mx.where(
            valid_keys,
            mx.zeros((batch_size, 1, 1, seq_len), dtype=dtype),
            mx.full((batch_size, 1, 1, seq_len), -float("inf"), dtype=dtype),
        )

    def project_reference_latents(self, reference_latents: mx.array) -> mx.array:
        """Project compact, step-invariant reference tokens once per generation."""
        return self.ref_latent_proj(reference_latents.astype(ModelConfig.precision))

    def project_llm_features(
        self,
        llm_features: mx.array,
        indicator: mx.array,
        dtype,
        text_len: int | None = None,
    ) -> mx.array:
        """Project the step-invariant Qwen conditioning once instead of per denoise step."""
        total_len = int(llm_features.shape[1])
        if text_len is not None and 0 < int(text_len) < total_len:
            text_len = int(text_len)
            llm_token_mask = (indicator[:, :text_len] == 3).astype(dtype)[..., None]
            text_features = llm_features[:, :text_len].astype(ModelConfig.precision)
            text_features = text_features * llm_token_mask
            text_features = self.llm_cond_norm(text_features)
            text_features = self.llm_cond_proj(text_features) * llm_token_mask
            padding = mx.zeros(
                (llm_features.shape[0], total_len - text_len, text_features.shape[-1]),
                dtype=text_features.dtype,
            )
            return mx.concatenate([text_features, padding], axis=1)
        llm_token_mask = (indicator == 3).astype(dtype)[..., None]
        llm_features = llm_features.astype(ModelConfig.precision)
        llm_features = llm_features * llm_token_mask
        llm_features = self.llm_cond_norm(llm_features)
        return self.llm_cond_proj(llm_features) * llm_token_mask

    def apply_compute_precision(self, precision: ComputePrecision) -> None:
        precision.apply(self, (Ideogram4Attention, Ideogram4MLP))
