"""Production LiteCa (order-1 residual feature caching) for MLX DiT engines.

Every hook is a reversible context manager that restores the original method
or attribute on exit (including cancellation or error), resets per-generation
state cleanly, and guards against shape mismatches across resolution changes.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
from mlx import nn


@dataclass(frozen=True)
class LiteCaPreset:
    warmup: int
    interval: int
    family: str
    ttc: bool = False  # Test-Time Correction (LiteCa paper arXiv 2612.06318, eq. 9-11, rank 1)


STOCHASTIC_SAMPLERS = frozenset({
    "er_sde",
    "euler_a",
    "euler_a_trailing",
    "euler_ancestral",
    "dpmpp_2m_sde",
    "dpmpp_sde",
    "sde",
})


def is_stochastic_sampler(sampler: str | None) -> bool:
    """Return True when the sampler injects per-step noise."""
    if not sampler:
        return False
    norm = str(sampler).strip().lower().replace("-", "_")
    if norm in STOCHASTIC_SAMPLERS:
        return True
    return "sde" in norm or norm.endswith("_a") or "ancestral" in norm


def resolve_preset(
    model_id: str,
    steps: int,
    *,
    sampler: str | None = None,
    has_refs: bool = False,
    is_dmd2: bool = False,
    task: str | None = None,
    speed_tier: str | None = None,
) -> LiteCaPreset | None:
    """Return the validated LiteCa preset for a run, or None to bypass safely."""
    try:
        n_steps = int(steps)
    except (TypeError, ValueError):
        return None
    if n_steps <= 6 or is_dmd2 or is_stochastic_sampler(sampler):
        return None
    if str(task or "").strip().lower() == "layer-decompose":
        return None

    import os as _os
    force = (_os.environ.get("LITECA_FORCE") or "").strip().lower()
    if force == "off":
        return None
    if force:  # test/sweep override: "warmup,interval,ttc" e.g. "3,4,1"
        try:
            w, i, t = force.split(",")
            # family must be the canonical family ("ideogram", "flux2", ...),
            # not the raw model id — the scope dispatches on preset.family and
            # "ideogram-4.6-dev-fp8" != "ideogram" silently disabled LiteCa.
            base = _base_preset(str(model_id or "").strip().lower(), 10**9)
            fam = base.family if base is not None else str(model_id).lower()
            return LiteCaPreset(warmup=int(w), interval=int(i), family=fam, ttc=bool(int(t)))
        except ValueError:
            pass

    mid = str(model_id or "").strip().lower()
    preset = _base_preset(mid, n_steps, has_refs=has_refs)
    if preset is None:
        return None
    return _apply_speed_tier(preset, speed_tier=speed_tier)


def _base_preset(mid: str, n_steps: int, *, has_refs: bool = False) -> LiteCaPreset | None:
    if mid in ("moss-image-sft", "moss-image-base", "kromoss"):
        return LiteCaPreset(warmup=3, interval=3, family="moss")
    if mid in ("qwen-image-2.1", "qwen-image-2.1-turbo"):
        return LiteCaPreset(warmup=3, interval=5 if n_steps >= 20 else 3, family="qwen")
    if mid == "qwen-image-edit":
        return LiteCaPreset(warmup=3, interval=4 if n_steps >= 20 else 3, family="qwen-edit")
    if mid == "ideogram-4.6-dev-fp8":
        # 2026-12-17: re-enabled via the loop-level hook in the vendored
        # ideogram46.py (attach_ideogram_loop_cache). The old class patch only
        # intercepted part of the calls -> no speed gain + SSIM 0.9373 loss.
        # has_refs still bypasses: reference fidelity is quality-critical on
        # edits (mascot ghosted at interval 4 with the broken patch).
        if has_refs:
            return None
        return LiteCaPreset(warmup=3, interval=3, family="ideogram")
    if mid in ("flux2-klein-4b", "flux2-klein-9b"):
        # patch_flux2_transformer exists for these; the <=6-step distilled
        # schedules are already bypassed above, so anything reaching here is a
        # quality run where skipping pays.
        return LiteCaPreset(warmup=3, interval=3, family="flux2")
    if mid == "flux3-klein":
        return LiteCaPreset(warmup=3, interval=3, family="flux3")
    if mid == "anima-turbo":
        return LiteCaPreset(warmup=3, interval=3, family="anima")
    if mid == "rd-flow-64":
        if n_steps < 16:
            return None
        return LiteCaPreset(warmup=3, interval=3, family="rdflow")
    return None


_TIER_INTERVAL = {"normal": None, "moyen": 6, "fort": 6}  # moyen = base+1 capped at 6, fort = 6


def _apply_speed_tier(preset: LiteCaPreset, speed_tier: str | None = None) -> LiteCaPreset:
    """Scale the cache interval by the UI speed tier (settings liteca_speed_tier).

    normal keeps the per-model preset; moyen adds +1 to the interval (cap 6),
    fort forces interval 6 (draft/preview quality). LITECA_FORCE overrides
    the tier entirely.
    """
    if speed_tier is not None:
        tier = str(speed_tier or "normal")
    else:
        try:
            import app_settings

            tier = str(app_settings.get_setting("liteca_speed_tier") or "normal")
        except Exception:
            tier = "normal"
    cap = _TIER_INTERVAL.get(tier)
    if cap is None:
        return preset
    interval = min(preset.interval + 1, cap) if tier == "moyen" else cap
    return LiteCaPreset(warmup=preset.warmup, interval=interval, family=preset.family, ttc=preset.ttc)


class ResidualCacheState:
    """Per-generation order-1 residual cache with branch and shape guards."""

    def __init__(self, num_steps: int, warmup: int = 3, interval: int = 3):
        self.num_steps = max(int(num_steps), 1)
        self.warmup = max(int(warmup), 1)
        self.interval = max(int(interval), 1)
        anchors = list(range(min(self.warmup, self.num_steps)))
        nxt = (self.warmup - 1) + self.interval
        while nxt < self.num_steps:
            anchors.append(nxt)
            nxt += self.interval
        self.anchor_steps = frozenset(anchors)
        self.step_idx = -1
        self.last_key: Any = None
        self.branch_counter = 0
        self.history: dict[int, list[tuple[int, mx.array]]] = {}
        self.full_steps = 0
        self.skip_steps = 0

    def next_step_for_key(self, step_key: Any) -> tuple[int, int]:
        """Advance step when step_key changes; otherwise increment CFG branch."""
        if self.last_key is None or step_key != self.last_key:
            self.step_idx += 1
            if self.step_idx >= self.num_steps:
                self.step_idx = 0
                self.history.clear()
            self.last_key = step_key
            self.branch_counter = 0
        else:
            self.branch_counter += 1
        return min(self.step_idx, self.num_steps - 1), self.branch_counter

    def next_step(self) -> int:
        """Advance monotonically for single-branch models."""
        self.step_idx += 1
        if self.step_idx >= self.num_steps:
            self.step_idx = 0
            self.history.clear()
        return self.step_idx

    def is_anchor(self, step: int) -> bool:
        return step in self.anchor_steps

    def record(self, branch: int, step: int, residual: mx.array) -> None:
        bf16_res = residual.astype(mx.bfloat16)
        mx.eval(bf16_res)
        hist = self.history.setdefault(branch, [])
        hist.append((step, bf16_res))
        if len(hist) > 3:
            del hist[:-3]
        self.full_steps += 1

    def extrapolate(self, branch: int, step: int, expected_shape: tuple[int, ...]) -> mx.array | None:
        hist = self.history.get(branch) or []
        if len(hist) < 2:
            return None
        (s1, r1), (s2, r2) = hist[-2], hist[-1]
        if tuple(r1.shape) != expected_shape or tuple(r2.shape) != expected_shape:
            return None
        span = max(s2 - s1, 1)
        f1 = r1.astype(mx.float32)
        f2 = r2.astype(mx.float32)
        self.skip_steps += 1
        return f2 + (f2 - f1) * ((step - s2) / span)


@contextmanager
def _patch_cls_call(target_obj: Any, wrapper_fn):
    cls = target_obj.__class__
    orig_call = cls.__call__
    cls.__call__ = wrapper_fn
    try:
        yield
    finally:
        cls.__call__ = orig_call


def _scalar_key(val: Any) -> Any:
    if isinstance(val, mx.array):
        try:
            flat = val.reshape(-1)
            return float(flat[0].item()) if flat.size else 0.0
        except Exception:
            return id(val)
    if isinstance(val, (int, float)):
        return float(val)
    return val


@contextmanager
def patch_moss_transformer(transformer: Any, num_steps: int, preset: LiteCaPreset):
    """Reversible LiteCa patch for MOSSImageTransformer (dual-stream CFG)."""
    state = ResidualCacheState(num_steps, preset.warmup, preset.interval)

    def liteca_call(self, hidden_states, timestep, encoder_hidden_states, skip_layers=None):
        step, branch = state.next_step_for_key(_scalar_key(timestep))
        B, C, H, W = hidden_states.shape
        skip_set = set(skip_layers or ())

        mod, head = self.time_embed(timestep)

        video = mx.reshape(hidden_states, (B, C, H * W))
        video = mx.transpose(video, (0, 2, 1))
        video = self.video_embedder(video)

        forecast = None
        if not state.is_anchor(step):
            forecast = state.extrapolate(branch, step, tuple(video.shape))

        if forecast is None:
            text_len = encoder_hidden_states.shape[1]
            rope_key = (H, W, text_len)
            rope = self._step_cache.rope.get(rope_key)
            if rope is None:
                rope = self.rope(H, W, text_len)
                if len(self._step_cache.rope) >= 4:
                    self._step_cache.rope.clear()
                self._step_cache.rope[rope_key] = rope

            text = None
            for idx, entry in enumerate(self._step_cache.text):
                if entry[0] is encoder_hidden_states and entry[1] == H and entry[2] == W and entry[3] == text_len:
                    text = entry[4]
                    if idx != 0:
                        self._step_cache.text.insert(0, self._step_cache.text.pop(idx))
                    break
            if text is None:
                text_rope = rope[:, H * W :]
                text = self.text_embedder(encoder_hidden_states, text_rope)
                self._step_cache.text.insert(0, (encoder_hidden_states, H, W, text_len, text))
                if len(self._step_cache.text) > 2:
                    self._step_cache.text.pop()

            x = mx.concatenate([video, text], axis=1)
            for layer_idx, layer in enumerate(self.layers):
                if layer_idx not in skip_set:
                    x = layer(x, rope, mod)
            v_out = x[:, : H * W, :]
            state.record(branch, step, v_out.astype(mx.float32) - video.astype(mx.float32))
        else:
            v_out = video + forecast.astype(video.dtype)

        v_out = self.final_norm_video(v_out)
        shift_h = head[:, 0:1, :]
        scale_h = head[:, 1:2, :]
        v_out = v_out * (1.0 + scale_h) + shift_h
        v_out = self.final_linear_video(v_out)
        v_out = mx.transpose(v_out, (0, 2, 1))
        return mx.reshape(v_out, (B, C, H, W))

    with _patch_cls_call(transformer, liteca_call):
        yield state


@contextmanager
def patch_qwen21_transformer(model: Any, num_steps: int, preset: LiteCaPreset):
    """Reversible LiteCa patch for Qwen-Image 2.1 (_image_forward)."""
    transformer = model.transformer
    orig_compile = getattr(transformer, "compile_steps", False)
    orig_step_fn = getattr(transformer, "_step_fn", None)
    orig_image_step_fn = getattr(transformer, "_image_step_fn", None)
    orig_image_forward = transformer._image_forward
    has_orig_forward = hasattr(transformer, "_forward")
    orig_forward = getattr(transformer, "_forward", None)
    state = ResidualCacheState(num_steps, preset.warmup, preset.interval)

    def patched_image_forward(hidden_states, timestep, text_kvs, rope_cos, rope_sin):
        idx = state.next_step()
        num_image_tokens = hidden_states.shape[1]
        timestep_rows = mx.concatenate([timestep, mx.zeros((1,), dtype=timestep.dtype)])
        temb = transformer.time_text_embed(timestep_rows)
        modulation = transformer.modulation(temb)
        mod1, mod2 = mx.split(modulation, 2, axis=-1)
        mod1 = mx.broadcast_to(mod1[0][None, None, :], (1, num_image_tokens, mod1.shape[-1]))
        mod2 = mx.broadcast_to(mod2[0][None, None, :], (1, num_image_tokens, mod2.shape[-1]))

        img = transformer.img_in(hidden_states)
        forecast = None
        if not state.is_anchor(idx):
            forecast = state.extrapolate(0, idx, tuple(img.shape))

        if forecast is None:
            x = img
            for block, (key_text, value_text) in zip(transformer.transformer_blocks, text_kvs):
                x = block.image_forward(x, key_text, value_text, mod1, mod2, rope_cos, rope_sin)
            state.record(0, idx, x.astype(mx.float32) - img.astype(mx.float32))
        else:
            x = img + forecast.astype(img.dtype)

        scale = transformer.norm_out.linear(nn.silu(temb))
        scale = mx.broadcast_to(scale[0][None, None, :], (1, num_image_tokens, scale.shape[-1]))
        return transformer.proj_out(transformer.norm_out(x, scale))

    def patched_forward(hidden_states, encoder_hidden_states, timestep_rows, rope_cos, rope_sin, attn_mask):
        idx = state.next_step()
        text_len = encoder_hidden_states.shape[1]
        num_image_tokens = hidden_states.shape[1]
        temb = transformer.time_text_embed(timestep_rows)
        modulation = transformer.modulation(temb)
        mod1, mod2 = mx.split(modulation, 2, axis=-1)
        t_cls = type(transformer)
        mod1 = t_cls._select_modulation_rows(mod1, text_len, num_image_tokens)
        mod2 = t_cls._select_modulation_rows(mod2, text_len, num_image_tokens)

        img = transformer.img_in(hidden_states)
        forecast = None
        if not state.is_anchor(idx):
            forecast = state.extrapolate(0, idx, tuple(img.shape))

        scale = transformer.norm_out.linear(nn.silu(temb))
        if forecast is None:
            x_joint = mx.concatenate([transformer.txt_in(encoder_hidden_states), img], axis=1)
            segment = text_len if attn_mask is None else None
            for block in transformer.transformer_blocks:
                x_joint = block(x_joint, mod1, mod2, rope_cos, rope_sin, attn_mask, segment)
            x_img = x_joint[:, text_len:]
            state.record(0, idx, x_img.astype(mx.float32) - img.astype(mx.float32))
            scale_joint = t_cls._select_modulation_rows(scale, text_len, num_image_tokens)
            return transformer.proj_out(transformer.norm_out(x_joint, scale_joint))[:, text_len:]
        x_img = img + forecast.astype(img.dtype)
        scale_img = mx.broadcast_to(scale[0][None, None, :], (1, num_image_tokens, scale.shape[-1]))
        return transformer.proj_out(transformer.norm_out(x_img, scale_img))

    transformer.compile_steps = False
    transformer._step_fn = None
    transformer._image_step_fn = None
    transformer._image_forward = patched_image_forward
    if has_orig_forward:
        transformer._forward = patched_forward
    try:
        yield state
    finally:
        transformer._image_forward = orig_image_forward
        if has_orig_forward:
            transformer._forward = orig_forward
        transformer.compile_steps = orig_compile
        transformer._step_fn = orig_step_fn
        transformer._image_step_fn = orig_image_step_fn


@contextmanager
def patch_qwen_edit_transformer(model: Any, num_steps: int, preset: LiteCaPreset):
    """Reversible LiteCa patch for Qwen-Image Edit (QwenTransformer, dual-stream CFG)."""
    transformer = model.transformer
    state = ResidualCacheState(num_steps, preset.warmup, preset.interval)

    def liteca_call(
        self,
        t: int,
        config,
        hidden_states: mx.array,
        encoder_hidden_states: mx.array,
        encoder_hidden_states_mask: mx.array,
        qwen_image_ids: mx.array | None = None,
        cond_image_grid: tuple[int, int, int] | None = None,
    ) -> mx.array:
        step, branch = state.next_step_for_key(_scalar_key(t))
        hidden_states = self.img_in(hidden_states)
        batch_size = hidden_states.shape[0]
        timestep = self._compute_timestep(t, config)
        timestep = mx.broadcast_to(timestep, (batch_size,)).astype(hidden_states.dtype)
        text_embeddings = self.time_text_embed(timestep, hidden_states)

        forecast = None
        if not state.is_anchor(step):
            forecast = state.extrapolate(branch, step, tuple(hidden_states.shape))

        if forecast is None:
            encoder_hidden_states = self.txt_norm(encoder_hidden_states)
            encoder_hidden_states = self.txt_in(encoder_hidden_states)
            cond_embeddings, is_cond_token = None, None
            if self.zero_cond_t and cond_image_grid is not None:
                cond_embeddings = self.time_text_embed(mx.zeros_like(timestep), hidden_states)
                target_tokens = (config.height // 16) * (config.width // 16)
                is_cond_token = (mx.arange(hidden_states.shape[1]) >= target_tokens)[None, :, None]
            image_rotary_embeddings = self._compute_rotary_embeddings(
                encoder_hidden_states_mask=encoder_hidden_states_mask,
                pos_embed=self.pos_embed,
                config=config,
                cond_image_grid=cond_image_grid,
            )
            x = hidden_states
            for idx, block in enumerate(self.transformer_blocks):
                encoder_hidden_states, x = self._apply_transformer_block(
                    idx=idx,
                    block=block,
                    hidden_states=x,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_hidden_states_mask=encoder_hidden_states_mask,
                    text_embeddings=text_embeddings,
                    image_rotary_embeddings=image_rotary_embeddings,
                    cond_embeddings=cond_embeddings,
                    is_cond_token=is_cond_token,
                )
            state.record(branch, step, x.astype(mx.float32) - hidden_states.astype(mx.float32))
        else:
            x = hidden_states + forecast.astype(hidden_states.dtype)

        x = self.norm_out(x, text_embeddings)
        return self.proj_out(x)

    with _patch_cls_call(transformer, liteca_call):
        yield state


@contextmanager
def attach_ideogram_loop_cache(pipe: Any, num_steps: int, preset: LiteCaPreset):
    """Loop-level LiteCa for the monolithic Ideogram46 pipeline (2026-12-17).

    Sets pipe._liteca_state; the vendored ideogram46.py denoise loop reads it
    and skips non-anchor steps by extrapolating the cached velocity. This
    replaces the class-level __call__ patch, which only intercepted a fraction
    of the transformer calls (staged attempt crashes -> monolithic fallback) and
    therefore gave no wall-clock gain while corrupting the image.
    """
    state = ResidualCacheState(num_steps, preset.warmup, preset.interval)
    pipe._liteca_state = state
    try:
        yield state
    finally:
        pipe._liteca_state = None


@contextmanager
def patch_ideogram_transformer(transformer: Any, num_steps: int, preset: LiteCaPreset):
    """Reversible LiteCa patch for Ideogram 4.6 single-stream DiT.

    With preset.ttc, adds rank-1 Test-Time Correction (LiteCa paper
    arXiv 2612.06318, eq. 9-11 with identity readout Jacobian per appendix D.4):
    at each anchor step the counterfactual skip state is computed from the
    current cache history, the error e = h_full - h_skip and the residual delta
    d = r_new - r_prev give lambda = clamp(<e,d>/<d,d>, lmin, lmax), reused
    at skipped steps as h_out = h + forecast + lambda * d."""
    from mflux.models.common.config.model_config import ModelConfig

    state = ResidualCacheState(num_steps, preset.warmup, preset.interval)
    ttc = {"lam": 0.0, "d": None, "lmin": -1.0, "lmax": 2.0} if preset.ttc else None

    def liteca_call(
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
        # Key on the timestep, not a bare counter: the monolithic Ideogram pipeline
        # calls BOTH conditional and unconditional transformers every step (CFG),
        # so a bare next_step() advances twice per denoise step, wraps, clears
        # history and skips at essentially random steps -- quality loss with zero
        # speed gain. next_step_for_key maps both CFG branches to the same step.
        step, branch = state.next_step_for_key(_scalar_key(t))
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

        anchor = state.is_anchor(step)
        forecast = None
        if not anchor:
            forecast = state.extrapolate(branch, step, tuple(h.shape))

        if forecast is None:
            forecast_cf = None
            if anchor and ttc is not None:
                # counterfactual skip state from the not-yet-updated history
                forecast_cf = state.extrapolate(branch, step, tuple(h.shape))
            cos, sin = self.rotary_emb(position_ids)
            cos = cos.astype(h.dtype)
            sin = sin.astype(h.dtype)
            layer_segment_ids = segment_ids
            if not use_segment_mask:
                layer_segment_ids = None
            elif attention_mask is None:
                attention_mask = self.build_attention_mask(segment_ids)
            h_out = h
            for layer in self.layers:
                h_out = layer(
                    h_out,
                    segment_ids=layer_segment_ids,
                    cos=cos,
                    sin=sin,
                    adaln_input=adaln_input,
                    attention_mask=attention_mask,
                    reference_mask=reference_mask if compressed_reference_timestep else None,
                )
            h_out_f = h_out.astype(mx.float32)
            r_new = h_out_f - h.astype(mx.float32)
            if anchor and ttc is not None and forecast_cf is not None:
                hist = state.history.get(branch) or []
                if hist:
                    r_prev = hist[-1][1].astype(mx.float32)
                    e = h_out_f - (h.astype(mx.float32) + forecast_cf.astype(mx.float32))
                    d_new = r_new - r_prev
                    dd = float((d_new * d_new).sum().item())
                    if dd > 1e-12:
                        lam = float((e * d_new).sum().item()) / dd
                        ttc["lam"] = max(ttc["lmin"], min(ttc["lmax"], lam))
                        ttc["d"] = d_new
            state.record(branch, step, r_new)
            h_out = h_out_f.astype(h.dtype)
        else:
            corr = ttc["lam"] * ttc["d"] if (ttc is not None and ttc["d"] is not None) else 0
            h_out = h + forecast.astype(h.dtype) + corr.astype(h.dtype)

        return self.final_layer(h_out, c=adaln_input_final).astype(mx.float32)

    with _patch_cls_call(transformer, liteca_call):
        yield state


@contextmanager
def patch_flux2_transformer(transformer: Any, num_steps: int, preset: LiteCaPreset):
    """Reversible LiteCa patch for FLUX.2 / FLUX.3-Klein Flux2Transformer."""
    from mflux.models.common.config.model_config import ModelConfig

    state = ResidualCacheState(num_steps, preset.warmup, preset.interval)

    def liteca_call(
        self,
        hidden_states: mx.array,
        encoder_hidden_states: mx.array,
        timestep: mx.array | float | int,
        img_ids: mx.array,
        txt_ids: mx.array,
        guidance: mx.array | float | int | None = None,
        kv_cache: Any = None,
    ) -> mx.array:
        step = state.next_step()
        if not isinstance(timestep, mx.array):
            timestep = mx.array(timestep, dtype=hidden_states.dtype)
        if timestep.ndim == 0:
            timestep = mx.full((hidden_states.shape[0],), timestep, dtype=hidden_states.dtype)
        timestep = timestep.astype(hidden_states.dtype)
        timestep_scale = mx.where(mx.max(timestep) <= 1.0, 1000.0, 1.0).astype(hidden_states.dtype)
        timestep = timestep * timestep_scale
        if guidance is not None:
            if not isinstance(guidance, mx.array):
                guidance = mx.array(guidance, dtype=hidden_states.dtype)
            if guidance.ndim == 0:
                guidance = mx.full((hidden_states.shape[0],), guidance, dtype=hidden_states.dtype)
            guidance = guidance.astype(hidden_states.dtype)
            guidance_scale = mx.where(mx.max(guidance) <= 1.0, 1000.0, 1.0).astype(hidden_states.dtype)
            guidance = guidance * guidance_scale
        temb = self.time_guidance_embed(timestep, guidance).astype(ModelConfig.precision)
        ref_temb = None
        is_kv_extract = kv_cache is not None and kv_cache.mode == "extract" and kv_cache.num_ref_tokens > 0
        if is_kv_extract:
            ref_temb = self.time_guidance_embed(mx.zeros_like(timestep), guidance).astype(ModelConfig.precision)

        img_in = self.x_embedder(hidden_states)
        expected_out_shape = tuple(img_in.shape)
        if is_kv_extract:
            expected_out_shape = (img_in.shape[0], img_in.shape[1] - kv_cache.num_ref_tokens, img_in.shape[2])

        forecast = None
        if not is_kv_extract and not state.is_anchor(step):
            forecast = state.extrapolate(0, step, expected_out_shape)

        if forecast is None:
            enc = self.context_embedder(encoder_hidden_states)
            if img_ids.ndim == 3:
                img_ids = img_ids[0]
            if txt_ids.ndim == 3:
                txt_ids = txt_ids[0]
            image_rotary_emb = self.pos_embed(img_ids)
            text_rotary_emb = self.pos_embed(txt_ids)
            concat_rotary_emb = (
                mx.concatenate([text_rotary_emb[0], image_rotary_emb[0]], axis=0),
                mx.concatenate([text_rotary_emb[1], image_rotary_emb[1]], axis=0),
            )
            temb_mod_params_img = self.double_stream_modulation_img(temb)
            temb_mod_params_txt = self.double_stream_modulation_txt(temb)
            if ref_temb is not None:
                ref_temb_mod_params_img = self.double_stream_modulation_img(ref_temb)
                temb_mod_params_img = tuple(
                    self._blend_trailing_ref_mod_params(
                        mod_params=mod_params,
                        ref_mod_params=ref_mod_params,
                        seq_len=img_in.shape[1],
                        num_ref_tokens=kv_cache.num_ref_tokens,
                    )
                    for mod_params, ref_mod_params in zip(temb_mod_params_img, ref_temb_mod_params_img, strict=True)
                )
            cur_img = img_in
            for idx, block in enumerate(self.transformer_blocks):
                enc, cur_img = block(
                    hidden_states=cur_img,
                    encoder_hidden_states=enc,
                    temb_mod_params_img=temb_mod_params_img,
                    temb_mod_params_txt=temb_mod_params_txt,
                    image_rotary_emb=concat_rotary_emb,
                    kv_cache=kv_cache,
                    kv_cache_layer_idx=idx,
                )
            cat = mx.concatenate([enc, cur_img], axis=1)
            temb_mod_params_single = self.single_stream_modulation(temb)[0]
            if ref_temb is not None:
                ref_temb_mod_params_single = self.single_stream_modulation(ref_temb)[0]
                temb_mod_params_single = self._blend_trailing_ref_mod_params(
                    mod_params=temb_mod_params_single,
                    ref_mod_params=ref_temb_mod_params_single,
                    seq_len=cat.shape[1],
                    num_ref_tokens=kv_cache.num_ref_tokens,
                )
            for idx, block in enumerate(self.single_transformer_blocks):
                cat = block(
                    hidden_states=cat,
                    temb_mod_params=temb_mod_params_single,
                    image_rotary_emb=concat_rotary_emb,
                    kv_cache=kv_cache,
                    kv_cache_layer_idx=idx,
                )
            img_out = cat[:, enc.shape[1] :, ...]
            if is_kv_extract:
                img_out = img_out[:, : -kv_cache.num_ref_tokens, ...]
            else:
                state.record(0, step, img_out.astype(mx.float32) - img_in.astype(mx.float32))
        else:
            img_out = img_in + forecast.astype(img_in.dtype)

        out = self.norm_out(img_out, temb)
        return self.proj_out(out)

    with _patch_cls_call(transformer, liteca_call):
        yield state


@contextmanager
def patch_flux3_transformer(transformer: Any, num_steps: int, preset: LiteCaPreset):
    """Reversible LiteCa patch for FLUX.3-Klein Flux3Transformer."""
    from mflux.models.common.config.model_config import ModelConfig

    state = ResidualCacheState(num_steps, preset.warmup, preset.interval)

    def liteca_call(
        self,
        hidden_states: mx.array,
        img_ids: mx.array,
        encoder_hidden_states: mx.array,
        txt_ids: mx.array,
        timestep: mx.array,
        target_timestep: mx.array | None = None,
        cond_hidden_states: mx.array | None = None,
        cond_ids: mx.array | None = None,
    ) -> mx.array:
        step = state.next_step()
        dtype = ModelConfig.precision
        num_image = hidden_states.shape[1]
        has_cond = cond_hidden_states is not None and cond_hidden_states.shape[1] > 0

        if self.flow_map != (target_timestep is not None):
            raise ValueError("target_timestep is required by, and only by, a flow-map transformer")
        vec = {
            "image": self.timestep_embedder(timestep),
            "context": self.timestep_embedder(mx.zeros_like(timestep)),
        }
        if self.flow_map:
            target = self.target_timestep_embedder(target_timestep)
            vec = {k: v + target for k, v in vec.items()}

        img_in = self.x_embedders["image"](hidden_states.astype(dtype))
        forecast = None
        if not has_cond and not state.is_anchor(step):
            forecast = state.extrapolate(0, step, tuple(img_in.shape))

        if forecast is None:
            vec_by_mode = {"image": vec["image"], "image_cond": vec["context"], "txt": vec["context"]}
            early = {m: self.early_stream_modulations[m](vec_by_mode[m]) for m in self.MOD_MODES}
            single = {m: self.single_stream_modulations[m](vec_by_mode[m]) for m in self.MOD_MODES}

            streams = {"image": img_in}
            ids = {"image": img_ids}
            if has_cond:
                streams["image_cond"] = self.x_embedders["image_cond"](cond_hidden_states.astype(dtype))
                ids["image_cond"] = cond_ids
            streams["txt"] = self.context_embedder(encoder_hidden_states.astype(dtype))
            ids["txt"] = txt_ids
            rotary = {m: self.pos_embed(ids[m]) for m in streams}

            for d in range(len(self.txt_mode_blocks)):
                for m in streams:
                    block = self.txt_mode_blocks[d] if m == "txt" else self.mode_blocks[m][d]
                    streams[m] = block(streams[m], rotary[m], early[m])
                mx.eval(*streams.values())

            order = list(streams)
            x = mx.concatenate([streams[m] for m in order], axis=1)
            single_rotary = self.pos_embed(mx.concatenate([ids[m] for m in order], axis=0))
            single_mod = tuple(
                mx.concatenate(
                    [mx.broadcast_to(single[m][i], (x.shape[0], streams[m].shape[1], x.shape[-1])) for m in order],
                    axis=1,
                )
                for i in range(3)
            )
            for block in self.single_transformer_blocks:
                x = block(x, single_rotary, single_mod)
                mx.eval(x)

            img_out = x[:, :num_image]
            if not has_cond:
                state.record(0, step, img_out.astype(mx.float32) - img_in.astype(mx.float32))
        else:
            img_out = img_in + forecast.astype(img_in.dtype)

        x_norm = self.norm_out(img_out, vec["image"])
        out = self.proj_out(x_norm)
        mx.eval(out)
        return out

    with _patch_cls_call(transformer, liteca_call):
        yield state


@contextmanager
def patch_anima_transformer(transformer: Any, num_steps: int, preset: LiteCaPreset):
    """Reversible LiteCa patch for AnimaTransformer."""
    state = ResidualCacheState(num_steps, preset.warmup, preset.interval)

    def liteca_call(self, latents: mx.array, sigma: mx.array, context: mx.array) -> mx.array:
        step = state.next_step()
        batch, channels, height, width = latents.shape
        dtype = context.dtype
        x_in = self.x_embedder(latents.astype(dtype))
        emb = self.t_embedder[0](sigma).astype(dtype)
        adaln_lora = self.t_embedder[1](emb)[:, None]
        emb = self.t_embedding_norm(emb)[:, None]

        forecast = None
        if not state.is_anchor(step):
            forecast = state.extrapolate(0, step, tuple(x_in.shape))

        if forecast is None:
            rope = self.rope(height // self.patch_size, width // self.patch_size)
            x = x_in
            for block in self.blocks:
                x = block(x, emb, adaln_lora, context, rope)
            state.record(0, step, x.astype(mx.float32) - x_in.astype(mx.float32))
        else:
            x = x_in + forecast.astype(x_in.dtype)

        x = self.final_layer(x, emb, adaln_lora)
        return self._unpatchify(x, channels, height, width)

    with _patch_cls_call(transformer, liteca_call):
        yield state


@contextmanager
def patch_rdflow_model(model: Any, num_steps: int, preset: LiteCaPreset):
    """Reversible LiteCa patch for RD Flow 64 PixelFlowModel (dual-stream CFG)."""
    import rdflow_mlx

    state = ResidualCacheState(num_steps, preset.warmup, preset.interval)

    def liteca_call(self, x_t, t, style, source, text, text_mask, pal=None, attrs=None, sc=None, bg=None):
        step, branch = state.next_step_for_key(_scalar_key(t))
        cfg = self.cfg
        B = x_t.shape[0]
        dropped = ~text_mask.any(1)
        text = mx.where(dropped[:, None, None], mx.zeros_like(text), text)
        text = mx.concatenate([mx.broadcast_to(self.null_text[None], (B, 1, text.shape[-1])).astype(text.dtype), text], 1)
        tmask = mx.concatenate([dropped[:, None], text_mask], 1)
        pooled = (text * tmask[..., None]).sum(1) / mx.clip(tmask.sum(1, keepdims=True), 1, None)
        temb = rdflow_mlx.timestep_embed(t, 256).astype(self.t_mlp[0].weight.dtype)
        c = (
            self.t_mlp[1](nn.silu(self.t_mlp[0](temb)))
            + self.style(style)
            + self.source(source)
            + self.text_pool(pooled.astype(self.text_pool.weight.dtype))
        )
        if attrs is not None:
            for j, emb in enumerate(self.attr_emb):
                c = c + emb(attrs[:, j])
        if bg is not None:
            c = c + self.bg_emb(bg)
        xin = x_t.reshape(B, -1, 4)
        prev = sc if sc is not None else mx.zeros_like(x_t)
        xin = mx.concatenate([xin, prev.reshape(B, -1, 4).astype(xin.dtype)], -1)
        h0 = self.down0(self.inp(xin.astype(self.inp.weight.dtype)), c)
        h1 = self.down1(self.merge0(rdflow_mlx.merge(h0, self.n0)), c)
        hc_in = self.merge1(rdflow_mlx.merge(h1, self.n1))

        forecast = None
        if not state.is_anchor(step):
            forecast = state.extrapolate(branch, step, tuple(hc_in.shape))

        if forecast is None:
            ctx = self.text_proj(text.astype(self.text_proj.weight.dtype))
            L0 = ctx.shape[1]
            tc, ts = rdflow_mlx.rope_tables(mx.full((L0, 2), float("nan")), cfg["head_dim"], cfg["rope_theta"])
            zmod = mx.zeros((B, 6, cfg["dc"]))
            amask = tmask[:, None, None, :]
            amask_f = mx.where(amask, mx.array(0.0), mx.array(-mx.inf)).astype(ctx.dtype)
            for blk in self.adapter:
                ctx = blk(ctx, zmod, lambda attn, h: attn(h, tc, ts, amask_f))
            R, L = cfg["n_registers"], text.shape[1]
            parts = [mx.broadcast_to(self.registers[None] + self.modality[0], (B, R, cfg["dc"])), ctx + self.modality[1]]
            masks = [mx.ones((B, R), dtype=mx.bool_), tmask]
            Pn = 0
            if pal is not None:
                Pn = pal["valid"].shape[1]
                pt = self.pal_tok(self.palette_embed(pal).astype(self.pal_tok.weight.dtype))
                parts.append(pt + self.modality[3])
                masks.append(pal["valid"])
            S = R + L + Pn
            tok = mx.concatenate(parts + [hc_in + self.modality[2]], 1)
            nan = mx.full((S, 2), float("nan"))
            cos, sin = rdflow_mlx.rope_tables(mx.concatenate([nan, rdflow_mlx.grid_xy(self.nc)]), cfg["head_dim"], cfg["rope_theta"])
            keymask = mx.concatenate(masks + [mx.ones((B, self.nc ** 2), dtype=mx.bool_)], 1)[:, None, None, :]
            keymask_f = mx.where(keymask, mx.array(0.0), mx.array(-mx.inf)).astype(tok.dtype)
            mod = self.core_ada(nn.silu(c)).reshape(B, 6, cfg["dc"])
            for blk in self.core:
                tok = blk(tok, mod, lambda attn, h: attn(h, cos, sin, keymask_f))
            hc = tok[:, S:]
            state.record(branch, step, hc.astype(mx.float32) - hc_in.astype(mx.float32))
        else:
            hc = hc_in + forecast.astype(hc_in.dtype)

        u1 = self.up1(self.skip1(mx.concatenate([rdflow_mlx.split(self.split1(hc), self.n1), h1], -1)), c)
        u0 = self.out_norm(self.up0(self.skip0(mx.concatenate([rdflow_mlx.split(self.split0(u1), self.n0), h0], -1)), c))
        return self.x_head(u0).reshape(B, self.n0, self.n0, 4), u0

    with _patch_cls_call(model, liteca_call):
        yield state
