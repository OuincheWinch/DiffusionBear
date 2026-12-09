from __future__ import annotations

from typing import Any
import os

import mlx.core as mx
import numpy as np

from mflux.models.common.tokenizer import Tokenizer
from mflux.models.ideogram4.model.ideogram4_text_encoder.caption import Ideogram4Caption
from mflux.models.ideogram4.model.ideogram4_text_encoder.text_encoder import Ideogram4TextEncoder


class Ideogram4PromptEncoder:
    @staticmethod
    def resolve_prompt(
        prompt: str | dict[str, Any],
        *,
        strict_caption_validation: bool,
        warn_on_caption_issues: bool,
    ) -> str:
        prepared_prompt = Ideogram4Caption.prepare(prompt)
        if strict_caption_validation:
            Ideogram4Caption.raise_for_warnings(prepared_prompt.warnings)
        elif warn_on_caption_issues:
            Ideogram4Caption.emit_warnings(prepared_prompt.warnings, stacklevel=3)
        if not prepared_prompt.prompt:
            raise ValueError("prompt must not be empty")
        return prepared_prompt.prompt

    @staticmethod
    def build_inputs(
        tokenizer: Tokenizer,
        prompts: list[str],
        *,
        height: int,
        width: int,
        reference_grids: list[tuple[int, int, int]] | None = None,
        reference_spatial_mode: str = "raw",
    ) -> dict[str, Any]:
        if reference_spatial_mode not in ("raw", "scale2", "scale2center", "qwen"):
            raise ValueError(f"unknown Ideogram 4.6 reference spatial mode: {reference_spatial_mode}")
        tokenized = [(tokenizer.tokenize_one(prompt), 0) for prompt in prompts]
        prompt_trim = os.environ.get("DIFFUSIONBEAR_IDEOGRAM46_REFERENCE_PROMPT_TRIM", "0").lower() in ("1", "true", "yes", "on")
        if reference_grids and prompt_trim:
            # Official reference-edit prompts are encoded without the trailing
            # generation sentinel ("<|im_start|>assistant\n", three ChatML tokens).
            tokenized = [(tokens[:-3] if int(tokens.shape[0]) > 3 else tokens, 0) for tokens, _ in tokenized]
        tokenized = [(tokens, int(tokens.shape[0])) for tokens, _ in tokenized]
        batch_size = len(prompts)
        grid_h = height // 16
        grid_w = width // 16
        num_image_tokens = grid_h * grid_w
        reference_grids = list(reference_grids or [])
        num_reference_tokens = sum(ref_h * ref_w for _ref_t, ref_h, ref_w in reference_grids)
        max_text_tokens = max(num_text for _, num_text in tokenized)
        total_seq_len = max_text_tokens + num_image_tokens + num_reference_tokens

        h_idx = np.repeat(np.arange(grid_h, dtype=np.int64), grid_w)
        w_idx = np.tile(np.arange(grid_w, dtype=np.int64), grid_h)
        t_idx = np.zeros_like(h_idx)
        image_pos = np.stack([t_idx, h_idx, w_idx], axis=1) + 65536

        token_ids = np.zeros((batch_size, total_seq_len), dtype=np.int64)
        text_position_ids = np.zeros((batch_size, total_seq_len, 3), dtype=np.int64)
        position_ids = np.zeros((batch_size, total_seq_len, 3), dtype=np.int64)
        segment_ids = np.full((batch_size, total_seq_len), -1, dtype=np.int64)
        indicator = np.zeros((batch_size, total_seq_len), dtype=np.int64)
        reference_mask = np.zeros((batch_size, total_seq_len), dtype=np.int64)

        ref_positions = []
        if reference_spatial_mode == "qwen":
            qwen_positions = []
            next_start = 0
            for _ref_t, ref_h, ref_w in reference_grids:
                offset = next_start + 1
                ref_h_idx = np.repeat(np.arange(ref_h, dtype=np.int64), ref_w)
                ref_w_idx = np.tile(np.arange(ref_w, dtype=np.int64), ref_h)
                ref_t_idx = np.zeros_like(ref_h_idx)
                qwen_positions.append(np.stack([ref_t_idx, ref_h_idx, ref_w_idx], axis=1) + offset)
                next_start = offset + max(int(ref_h), int(ref_w))
            if qwen_positions:
                qwen_pos = np.concatenate(qwen_positions, axis=0)
                # In the reference implementation, vision blocks follow the text
                # positions instead of using the output-image 65536 offset.
                qwen_pos = qwen_pos - int(qwen_pos.min()) + max_text_tokens
                ref_positions.append(qwen_pos)
        else:
            spatial_scale = 2 if reference_spatial_mode in ("scale2", "scale2center") else 1
            spatial_center = 1 if reference_spatial_mode == "scale2center" else 0
            for ref_t, ref_h, ref_w in reference_grids:
                ref_h_coords = np.arange(ref_h, dtype=np.int64) * spatial_scale + spatial_center
                ref_w_coords = np.arange(ref_w, dtype=np.int64) * spatial_scale + spatial_center
                ref_h_idx = np.repeat(ref_h_coords, ref_w)
                ref_w_idx = np.tile(ref_w_coords, ref_h)
                ref_t_idx = np.full_like(ref_h_idx, int(ref_t))
                ref_positions.append(np.stack([ref_t_idx, ref_h_idx, ref_w_idx], axis=1) + 65536)
        # Upstream packs reference tokens between the text tokens and the output
        # image tokens, not after the output latent sequence.
        all_image_pos = np.concatenate(ref_positions + [image_pos], axis=0) if ref_positions else image_pos

        for batch_idx, (tokens, num_text) in enumerate(tokenized):
            pad_len = max_text_tokens - num_text
            total_unpadded = num_text + num_image_tokens + num_reference_tokens
            offset = pad_len
            token_ids[batch_idx, offset : offset + num_text] = tokens

            text_pos = np.arange(num_text, dtype=np.int64)
            text_pos_3d = np.stack([text_pos, text_pos, text_pos], axis=1)
            text_position_ids[batch_idx, offset : offset + num_text] = text_pos_3d
            position_ids[batch_idx, offset : offset + num_text] = text_pos_3d
            position_ids[batch_idx, offset + num_text :] = all_image_pos

            indicator[batch_idx, offset : offset + num_text] = 3
            reference_end = offset + num_text + num_reference_tokens
            image_end = reference_end + num_image_tokens
            if num_reference_tokens:
                reference_mask[batch_idx, offset + num_text : reference_end] = 1
            indicator[batch_idx, reference_end:image_end] = 2
            segment_ids[batch_idx, offset : offset + total_unpadded] = 1

        return {
            "has_padding": bool((segment_ids < 0).any()),
            "reference_mask": mx.array(reference_mask, dtype=mx.int32),
            "num_reference_tokens": num_reference_tokens,
            "token_ids": mx.array(token_ids, dtype=mx.int32),
            "text_position_ids": mx.array(text_position_ids, dtype=mx.int32),
            "position_ids": mx.array(position_ids, dtype=mx.int32),
            "segment_ids": mx.array(segment_ids, dtype=mx.int32),
            "indicator": mx.array(indicator, dtype=mx.int32),
            "num_image_tokens": num_image_tokens,
            "grid_h": grid_h,
            "grid_w": grid_w,
            "max_text_tokens": max_text_tokens,
        }

    @staticmethod
    def encode_prompt(
        *,
        prompt: str,
        width: int,
        height: int,
        inputs: dict[str, Any],
        text_encoder: Ideogram4TextEncoder | None,
        prompt_cache: dict[tuple[str, int, int], mx.array],
    ) -> mx.array:
        cache_key = (prompt, width, height)
        if cache_key in prompt_cache:
            return prompt_cache[cache_key]
        if text_encoder is None:
            raise RuntimeError("Text encoder has been evicted and prompt features are not cached.")
        max_text_tokens = int(inputs["max_text_tokens"])
        total_seq_len = int(inputs["token_ids"].shape[1])
        # Only the leading text slots can influence the caption embeddings:
        # causal attention cannot look forward into the zero image/reference
        # slots. Encoding the full latent-length sequence wastes a large amount
        # of Qwen compute and activation memory, especially with references.
        token_ids = inputs["token_ids"][:, :max_text_tokens]
        attention_mask = (inputs["indicator"][:, :max_text_tokens] == 3).astype(mx.int32)
        pos_2d = inputs["text_position_ids"][:, :max_text_tokens, 0]
        embeds = text_encoder.get_prompt_embeds(
            input_ids=token_ids,
            attention_mask=attention_mask,
            hidden_state_layers=Ideogram4TextEncoder.HIDDEN_STATE_LAYERS,
            position_ids=pos_2d,
            interleave_layers=True,
        )
        embeds = embeds * attention_mask[..., None].astype(embeds.dtype)
        embeds = embeds.astype(mx.float32)
        if total_seq_len > max_text_tokens:
            padding = mx.zeros(
                (embeds.shape[0], total_seq_len - max_text_tokens, embeds.shape[-1]),
                dtype=embeds.dtype,
            )
            embeds = mx.concatenate([embeds, padding], axis=1)
        mx.eval(embeds)
        prompt_cache[cache_key] = embeds
        return embeds

    @staticmethod
    def negative_inputs(inputs: dict[str, Any], llm_features: mx.array) -> dict[str, mx.array]:
        max_text_tokens = int(inputs["max_text_tokens"])
        num_image_tokens = int(inputs["num_image_tokens"])
        return {
            "position_ids": inputs["position_ids"][:, max_text_tokens:, :],
            "segment_ids": inputs["segment_ids"][:, max_text_tokens:],
            "indicator": inputs["indicator"][:, max_text_tokens:],
            "llm_features": mx.zeros((1, num_image_tokens, llm_features.shape[-1]), dtype=llm_features.dtype),
        }
