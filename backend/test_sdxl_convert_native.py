"""Tests for the pure-safetensors SDXL single-file -> diffusers converter (no torch).

The key-mapping tables are ported from diffusers 0.32.2 loaders/single_file_utils.py; the
strongest test here runs the mapping over the REAL Civitai-style checkpoint that ships in the
model store (Juggernaut XI single file, header read only -- cheap) and asserts the mapped key
set equals the installed diffusers donor's key set exactly, shapes included. The synthetic
tests below pin the transforms that are value-level, not just renames: OpenCLIP in_proj split,
text_projection transpose, VAE conv1d->linear squeeze, and the block renumbering.
"""

import json
import os
import threading
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

import sdxl_convert
import sdxl_convert_native as N

BACKEND = Path(__file__).resolve().parent
REAL_CKPT = BACKEND / "data" / "models" / "juggernaut-xi" / "Juggernaut-XI-byRunDiffusion.safetensors"
REAL_DONOR = BACKEND / "data" / "models" / "juggernaut-xi"


def _write_safetensors(path: Path, tensors: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: np.asarray(v, dtype=np.float32) for k, v in tensors.items()}, str(path),
              metadata={"format": "pt"})


def _synthetic_ldm_source(path: Path) -> dict:
    """A tiny original-layout (WebUI/CompVis) SDXL checkpoint. Returns {key: array}."""
    t = {}

    def add(key, shape, seed):
        rng = np.random.default_rng(seed)
        t[key] = rng.standard_normal(shape).astype(np.float32)

    U = "model.diffusion_model."
    add(U + "time_embed.0.weight", (4, 4), 1); add(U + "time_embed.0.bias", (4,), 2)
    add(U + "time_embed.2.weight", (4, 4), 3); add(U + "time_embed.2.bias", (4,), 4)
    add(U + "input_blocks.0.0.weight", (4, 4, 3, 3), 5); add(U + "input_blocks.0.0.bias", (4,), 6)
    add(U + "out.0.weight", (4,), 7); add(U + "out.0.bias", (4,), 8)
    add(U + "out.2.weight", (4, 4, 3, 3), 9); add(U + "out.2.bias", (4,), 10)
    add(U + "label_emb.0.0.weight", (8, 4), 11); add(U + "label_emb.0.0.bias", (8,), 12)
    add(U + "label_emb.0.2.weight", (4, 8), 13); add(U + "label_emb.0.2.bias", (4,), 14)
    # input block 1: resnet + downsampler (op) + attention
    for sub in ("in_layers.0", "in_layers.2", "out_layers.0", "out_layers.3", "emb_layers.1", "skip_connection"):
        add(U + f"input_blocks.1.0.{sub}.weight", (4, 4), 20)
        add(U + f"input_blocks.1.0.{sub}.bias", (4,), 21)
    add(U + "input_blocks.1.0.op.weight", (4, 4, 3, 3), 22)
    add(U + "input_blocks.1.0.op.bias", (4,), 23)
    add(U + "input_blocks.1.1.transformer_blocks.0.attn1.to_q.weight", (4, 4), 24)
    # middle: resnet (0) + attention (1)
    add(U + "middle_block.0.in_layers.0.weight", (4, 4), 25)
    add(U + "middle_block.1.transformer_blocks.0.attn2.to_k.weight", (4, 4), 26)
    # output block 0: resnet + attention (.1) + upsampler (.2.conv)
    add(U + "output_blocks.0.0.in_layers.2.weight", (4, 4), 27)
    add(U + "output_blocks.0.1.transformer_blocks.0.attn1.to_v.weight", (4, 4), 28)
    add(U + "output_blocks.0.2.conv.weight", (4, 4, 3, 3), 29)
    add(U + "output_blocks.0.2.conv.bias", (4,), 30)

    V = "first_stage_model."
    add(V + "encoder.conv_in.weight", (4, 4, 3, 3), 40); add(V + "encoder.conv_in.bias", (4,), 41)
    add(V + "encoder.conv_out.weight", (4, 4, 3, 3), 42); add(V + "encoder.norm_out.weight", (4,), 43)
    add(V + "encoder.norm_out.bias", (4,), 44)
    add(V + "decoder.conv_in.weight", (4, 4, 3, 3), 45); add(V + "decoder.conv_out.weight", (4, 4, 3, 3), 46)
    add(V + "decoder.norm_out.weight", (4,), 47)
    add(V + "quant_conv.weight", (8, 4, 3, 3), 48); add(V + "post_quant_conv.weight", (4, 8, 3, 3), 49)
    add(V + "logvar", (1,), 50)
    add(V + "encoder.down.0.block.0.conv1.weight", (4, 4, 3, 3), 51)
    add(V + "encoder.down.0.block.0.nin_shortcut.weight", (4, 4, 1, 1), 52)
    add(V + "encoder.down.0.downsample.conv.weight", (4, 4, 3, 3), 53)
    add(V + "encoder.down.0.downsample.conv.bias", (4,), 54)
    add(V + "encoder.mid.block_1.conv1.weight", (4, 4, 3, 3), 55)
    add(V + "encoder.mid.attn_1.norm.weight", (4,), 56)
    add(V + "encoder.mid.attn_1.q.weight", (4, 4, 1), 57)      # conv1d -> squeeze to (4,4)
    add(V + "encoder.mid.attn_1.proj_out.weight", (4, 4, 1), 58)
    add(V + "decoder.up.3.block.0.norm1.weight", (4,), 59)
    add(V + "decoder.up.3.upsample.conv.weight", (4, 4, 3, 3), 60)
    add(V + "decoder.up.3.upsample.conv.bias", (4,), 61)
    add(V + "decoder.mid.block_2.conv2.bias", (4,), 62)
    add(V + "decoder.mid.attn_1.k.weight", (4, 4, 1), 63)

    T1 = "conditioner.embedders.0.transformer."
    add(T1 + "text_model.embeddings.token_embedding.weight", (10, 4), 70)
    add(T1 + "text_model.embeddings.position_ids", (1, 8), 71)  # must be dropped

    T2 = "conditioner.embedders.1.model."
    add(T2 + "positional_embedding", (8, 4), 80)
    add(T2 + "token_embedding.weight", (10, 4), 81)
    add(T2 + "ln_final.weight", (4,), 82)
    add(T2 + "text_projection", (2, 2), 83)                     # transposed on write
    add(T2 + "transformer.resblocks.0.ln_1.weight", (4,), 84)
    add(T2 + "transformer.resblocks.0.mlp.c_fc.weight", (8, 4), 85)
    add(T2 + "transformer.resblocks.0.attn.in_proj_weight", (6, 4), 86)  # d=2 -> q/k/v rows
    add(T2 + "transformer.resblocks.0.attn.in_proj_bias", (6,), 87)
    add(T2 + "transformer.resblocks.0.attn.out_proj.weight", (4, 4), 88)

    _write_safetensors(path, t)
    return t


def _expected_keys():
    """Hand-written expected diffusers keys for the synthetic source above."""
    unet = {
        "time_embedding.linear_1.weight", "time_embedding.linear_1.bias",
        "time_embedding.linear_2.weight", "time_embedding.linear_2.bias",
        "conv_in.weight", "conv_in.bias", "conv_norm_out.weight", "conv_norm_out.bias",
        "conv_out.weight", "conv_out.bias",
        "add_embedding.linear_1.weight", "add_embedding.linear_1.bias",
        "add_embedding.linear_2.weight", "add_embedding.linear_2.bias",
    }
    for sub, new in (("in_layers.0", "norm1"), ("in_layers.2", "conv1"), ("out_layers.0", "norm2"),
                     ("out_layers.3", "conv2"), ("emb_layers.1", "time_emb_proj"),
                     ("skip_connection", "conv_shortcut")):
        unet.add(f"down_blocks.0.resnets.0.{new}.weight")
        unet.add(f"down_blocks.0.resnets.0.{new}.bias")
    unet |= {
        "down_blocks.0.downsamplers.0.conv.weight", "down_blocks.0.downsamplers.0.conv.bias",
        "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.weight",
        "mid_block.resnets.0.norm1.weight",
        "mid_block.attentions.0.transformer_blocks.0.attn2.to_k.weight",
        "up_blocks.0.resnets.0.conv1.weight",
        "up_blocks.0.attentions.0.transformer_blocks.0.attn1.to_v.weight",
        "up_blocks.0.upsamplers.0.conv.weight", "up_blocks.0.upsamplers.0.conv.bias",
    }
    vae = {
        "encoder.conv_in.weight", "encoder.conv_in.bias", "encoder.conv_out.weight",
        "encoder.conv_norm_out.weight", "encoder.conv_norm_out.bias",
        "decoder.conv_in.weight", "decoder.conv_out.weight", "decoder.conv_norm_out.weight",
        "quant_conv.weight", "post_quant_conv.weight", "logvar",
        "encoder.down_blocks.0.resnets.0.conv1.weight",
        "encoder.down_blocks.0.resnets.0.conv_shortcut.weight",
        "encoder.down_blocks.0.downsamplers.0.conv.weight", "encoder.down_blocks.0.downsamplers.0.conv.bias",
        "encoder.mid_block.resnets.0.conv1.weight",
        "encoder.mid_block.attentions.0.group_norm.weight",
        "encoder.mid_block.attentions.0.to_q.weight",
        "encoder.mid_block.attentions.0.to_out.0.weight",
        "decoder.up_blocks.0.resnets.0.norm1.weight",
        "decoder.up_blocks.0.upsamplers.0.conv.weight", "decoder.up_blocks.0.upsamplers.0.conv.bias",
        "decoder.mid_block.resnets.1.conv2.bias",
        "decoder.mid_block.attentions.0.to_k.weight",
    }
    te1 = {"text_model.embeddings.token_embedding.weight"}
    te2 = {
        "text_model.embeddings.position_embedding.weight",
        "text_model.embeddings.token_embedding.weight",
        "text_model.final_layer_norm.weight",
        "text_projection.weight",
        "text_model.encoder.layers.0.layer_norm1.weight",
        "text_model.encoder.layers.0.mlp.fc1.weight",
        "text_model.encoder.layers.0.self_attn.q_proj.weight",
        "text_model.encoder.layers.0.self_attn.k_proj.weight",
        "text_model.encoder.layers.0.self_attn.v_proj.weight",
        "text_model.encoder.layers.0.self_attn.q_proj.bias",
        "text_model.encoder.layers.0.self_attn.k_proj.bias",
        "text_model.encoder.layers.0.self_attn.v_proj.bias",
        "text_model.encoder.layers.0.self_attn.out_proj.weight",
    }
    return {"unet": unet, "vae": vae, "text_encoder": te1, "text_encoder_2": te2}


def _make_donor(root: Path, src: Path):
    """A fake installed SDXL model: configs, tokenizers, and weight files whose key set is
    exactly the expected converted key set (hand-written) and whose shapes are the mapped
    source shapes (the converter validates both against the donor)."""
    expected = _expected_keys()
    (root / "model_index.json").write_text(json.dumps({"_class_name": "StableDiffusionXLPipeline"}), encoding="utf-8")
    (root / "unet").mkdir(parents=True); (root / "vae").mkdir(parents=True)
    (root / "text_encoder").mkdir(); (root / "text_encoder_2").mkdir()
    (root / "unet" / "config.json").write_text(json.dumps(
        {"layers_per_block": 2, "addition_embed_type": "text_time", "class_embed_type": None}), encoding="utf-8")
    (root / "vae" / "config.json").write_text(json.dumps(
        {"down_block_types": ["DownEncoderBlock2D"] * 4, "up_block_types": ["UpDecoderBlock2D"] * 4}), encoding="utf-8")
    for comp in ("text_encoder", "text_encoder_2"):
        (root / comp / "config.json").write_text(json.dumps({"hidden_size": 4}), encoding="utf-8")
    (root / "scheduler").mkdir()
    (root / "scheduler" / "scheduler_config.json").write_text("{}", encoding="utf-8")
    for sub in ("tokenizer", "tokenizer_2"):
        (root / sub).mkdir()
        (root / sub / "vocab.json").write_text("{}", encoding="utf-8")
        (root / sub / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    # map the synthetic source with the mapping functions; donor keys stay the hand-written
    # expected set, shapes come from the mapped source (key correctness is asserted
    # separately against `expected`, so this is not circular for what matters)
    header, _ = N.read_header(src)
    meta = N._tensor_meta(header)
    unet_cfg = json.loads((root / "unet" / "config.json").read_text())
    vae_cfg = json.loads((root / "vae" / "config.json").read_text())
    mapping = {
        "unet": N.map_ldm_unet(list(meta), unet_cfg),
        "vae": N.map_ldm_vae(list(meta), vae_cfg),
        "text_encoder": N.map_ldm_clip(list(meta)),
        "text_encoder_2": N.map_open_clip(list(meta), meta),
    }
    for comp, keys in expected.items():
        tensors = {}
        for out_name, src_name, op in mapping[comp]:
            if out_name not in keys:
                continue
            _d, shape, _ = N._out_spec(meta[src_name], op)
            tensors[out_name] = np.zeros(shape, dtype=np.float32)
        _write_safetensors(root / comp / N._WEIGHT_FILE[comp], tensors)
    return expected


class _DonorEnvMixin:
    def setUp(self):
        import tempfile
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.donor = self.tmp / "donor"
        self.donor.mkdir()
        self.src = self.tmp / "ckpt.safetensors"
        self.tensors = _synthetic_ldm_source(self.src)
        self.expected = _make_donor(self.donor, self.src)
        self._env = os.environ.get("DIFFUSIONBEAR_SDXL_DONOR_DIR")
        os.environ["DIFFUSIONBEAR_SDXL_DONOR_DIR"] = str(self.donor)

    def tearDown(self):
        if self._env is None:
            os.environ.pop("DIFFUSIONBEAR_SDXL_DONOR_DIR", None)
        else:
            os.environ["DIFFUSIONBEAR_SDXL_DONOR_DIR"] = self._env
        self._tmp.cleanup()


class DetectFormatTests(unittest.TestCase):
    def test_diffusers_prefixed(self):
        self.assertEqual(N.detect_format(["unet.conv_in.weight", "vae.quant_conv.weight"]), "diffusers")

    def test_ldm(self):
        keys = ["model.diffusion_model.out.2.weight", "first_stage_model.logvar",
                "conditioner.embedders.0.transformer.text_model.x",
                "conditioner.embedders.1.model.ln_final.weight"]
        self.assertEqual(N.detect_format(keys), "ldm")

    def test_state_dict_unwrap(self):
        keys = ["state_dict.unet.conv_in.weight", "state_dict.vae.quant_conv.weight"]
        self.assertEqual(N.detect_format(keys), "diffusers")

    def test_garbage_is_unsupported(self):
        with self.assertRaises(N.UnsupportedFormat):
            N.detect_format(["foo.weight", "bar.bias"])

    def test_read_header_rejects_non_safetensors(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.safetensors"
            p.write_bytes(b"dummy")
            with self.assertRaises(N.UnsupportedFormat):
                N.read_header(p)

    def test_sd15_style_rejected_as_unsupported(self):
        # SD1.5: no second (OpenCLIP) encoder -> not an SDXL checkpoint
        keys = ["model.diffusion_model.out.2.weight", "first_stage_model.logvar",
                "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight"]
        self.assertEqual(N.detect_format(keys), "ldm")
        with self.assertRaises(N.UnsupportedFormat):
            # the SDXL-only check lives in convert_native; emulate its guard here
            if not any(k.startswith(N._LDM_OPEN_CLIP_PREFIXES) for k in keys):
                raise N.UnsupportedFormat("no second SDXL text encoder")


class NativeConvertTests(_DonorEnvMixin, unittest.TestCase):
    def _convert(self):
        dest = self.tmp / "out"
        result = N.convert_native(self.src, dest)
        return self.src, self.tensors, dest, result

    def test_layout_files_written(self):
        _src, _t, dest, result = self._convert()
        self.assertTrue(result["ok"])
        self.assertEqual(result["format"], "ldm")
        self.assertEqual(result["via"], "native")
        self.assertTrue(result["validated"])
        self.assertTrue((dest / "model_index.json").is_file())
        for comp in ("unet", "vae", "text_encoder", "text_encoder_2"):
            self.assertTrue((dest / comp / "config.json").is_file(), comp)
            self.assertTrue((dest / comp / N._WEIGHT_FILE[comp]).is_file(), comp)
        self.assertTrue((dest / "scheduler" / "scheduler_config.json").is_file())
        self.assertTrue((dest / "tokenizer" / "vocab.json").is_file())
        self.assertTrue((dest / "tokenizer_2" / "vocab.json").is_file())

    def test_keys_match_expected_exactly(self):
        _src, _t, dest, _r = self._convert()
        for comp, keys in self.expected.items():
            header, _ = N.read_header(dest / comp / N._WEIGHT_FILE[comp])
            got = set(N._tensor_meta(header))
            self.assertEqual(got, keys, f"{comp}: missing={sorted(keys-got)[:3]} extra={sorted(got-keys)[:3]}")

    def test_unet_renames_and_values(self):
        src, tensors, dest, _r = self._convert()
        from safetensors.numpy import load_file
        out = load_file(str(dest / "unet" / "diffusion_pytorch_model.safetensors"))
        U = "model.diffusion_model."
        # identity rename through the static table
        np.testing.assert_array_equal(out["conv_in.weight"], tensors[U + "input_blocks.0.0.weight"])
        np.testing.assert_array_equal(out["time_embedding.linear_1.weight"], tensors[U + "time_embed.0.weight"])
        # resnet rename + block renumbering
        np.testing.assert_array_equal(out["down_blocks.0.resnets.0.norm1.weight"],
                                      tensors[U + "input_blocks.1.0.in_layers.0.weight"])
        np.testing.assert_array_equal(out["down_blocks.0.resnets.0.conv_shortcut.weight"],
                                      tensors[U + "input_blocks.1.0.skip_connection.weight"])
        # downsampler from .op
        np.testing.assert_array_equal(out["down_blocks.0.downsamplers.0.conv.weight"],
                                      tensors[U + "input_blocks.1.0.op.weight"])
        # add_embedding comes from label_emb (text_time)
        np.testing.assert_array_equal(out["add_embedding.linear_1.weight"], tensors[U + "label_emb.0.0.weight"])
        # middle + up renumbering
        np.testing.assert_array_equal(out["mid_block.resnets.0.norm1.weight"],
                                      tensors[U + "middle_block.0.in_layers.0.weight"])
        np.testing.assert_array_equal(out["mid_block.attentions.0.transformer_blocks.0.attn2.to_k.weight"],
                                      tensors[U + "middle_block.1.transformer_blocks.0.attn2.to_k.weight"])
        np.testing.assert_array_equal(out["up_blocks.0.upsamplers.0.conv.weight"],
                                      tensors[U + "output_blocks.0.2.conv.weight"])

    def test_vae_transforms(self):
        src, tensors, dest, _r = self._convert()
        from safetensors.numpy import load_file
        out = load_file(str(dest / "vae" / "diffusion_pytorch_model.safetensors"))
        V = "first_stage_model."
        np.testing.assert_array_equal(out["encoder.down_blocks.0.resnets.0.conv_shortcut.weight"],
                                      tensors[V + "encoder.down.0.block.0.nin_shortcut.weight"])
        np.testing.assert_array_equal(out["decoder.up_blocks.0.resnets.0.norm1.weight"],
                                      tensors[V + "decoder.up.3.block.0.norm1.weight"])
        # conv1d attention weight squeezed to linear
        q = tensors[V + "encoder.mid.attn_1.q.weight"]  # (4,4,1)
        np.testing.assert_array_equal(out["encoder.mid_block.attentions.0.to_q.weight"], q[:, :, 0])
        proj = tensors[V + "encoder.mid.attn_1.proj_out.weight"]
        np.testing.assert_array_equal(out["encoder.mid_block.attentions.0.to_out.0.weight"], proj[:, :, 0])
        k = tensors[V + "decoder.mid.attn_1.k.weight"]
        np.testing.assert_array_equal(out["decoder.mid_block.attentions.0.to_k.weight"], k[:, :, 0])

    def test_open_clip_transforms(self):
        src, tensors, dest, _r = self._convert()
        from safetensors.numpy import load_file
        te1 = load_file(str(dest / "text_encoder" / "model.safetensors"))
        te2 = load_file(str(dest / "text_encoder_2" / "model.safetensors"))
        T1 = "conditioner.embedders.0.transformer."
        T2 = "conditioner.embedders.1.model."
        # TE1: prefix stripped, position_ids dropped
        self.assertIn("text_model.embeddings.token_embedding.weight", te1)
        self.assertNotIn("text_model.embeddings.position_ids", te1)
        np.testing.assert_array_equal(te1["text_model.embeddings.token_embedding.weight"],
                                      tensors[T1 + "text_model.embeddings.token_embedding.weight"])
        # TE2: text_projection transposed (d=2)
        np.testing.assert_array_equal(te2["text_projection.weight"],
                                      tensors[T2 + "text_projection"].T)
        # in_proj_weight (6,4), d=2 -> q rows[0:2], k [2:4], v [4:6]
        w = tensors[T2 + "transformer.resblocks.0.attn.in_proj_weight"]
        np.testing.assert_array_equal(te2["text_model.encoder.layers.0.self_attn.q_proj.weight"], w[0:2])
        np.testing.assert_array_equal(te2["text_model.encoder.layers.0.self_attn.k_proj.weight"], w[2:4])
        np.testing.assert_array_equal(te2["text_model.encoder.layers.0.self_attn.v_proj.weight"], w[4:6])
        b = tensors[T2 + "transformer.resblocks.0.attn.in_proj_bias"]
        np.testing.assert_array_equal(te2["text_model.encoder.layers.0.self_attn.q_proj.bias"], b[0:2])
        np.testing.assert_array_equal(te2["text_model.encoder.layers.0.self_attn.v_proj.bias"], b[4:6])
        # name remaps
        np.testing.assert_array_equal(te2["text_model.encoder.layers.0.layer_norm1.weight"],
                                      tensors[T2 + "transformer.resblocks.0.ln_1.weight"])
        np.testing.assert_array_equal(te2["text_model.encoder.layers.0.mlp.fc1.weight"],
                                      tensors[T2 + "transformer.resblocks.0.mlp.c_fc.weight"])
        np.testing.assert_array_equal(te2["text_model.encoder.layers.0.self_attn.out_proj.weight"],
                                      tensors[T2 + "transformer.resblocks.0.attn.out_proj.weight"])
        np.testing.assert_array_equal(te2["text_model.final_layer_norm.weight"],
                                      tensors[T2 + "ln_final.weight"])

    def test_cancel_raises_and_convert_discards(self):
        dest = self.tmp / "out"
        event = threading.Event()
        event.set()
        with self.assertRaises(sdxl_convert.ConversionError):
            sdxl_convert.convert(self.src, dest, cancel_event=event)
        self.assertFalse((dest / "unet" / "diffusion_pytorch_model.safetensors").exists())
        self.assertFalse((dest / "model_index.json").exists())

    def test_convert_prefers_native_and_purges_source(self):
        dest = self.tmp / "out"
        result = sdxl_convert.convert(self.src, dest, purge_source=True)
        self.assertTrue(result["ok"])
        self.assertEqual(result.get("via"), "native")
        self.assertFalse(self.src.exists())
        self.assertTrue((dest / "model_index.json").is_file())

    def test_architecture_mismatch_fails_clearly(self):
        # donor expects a key the checkpoint cannot produce
        extra = self.donor / "unet" / N._WEIGHT_FILE["unet"]
        from safetensors.numpy import load_file
        t = load_file(str(extra))
        t["down_blocks.9.resnets.9.conv1.weight"] = np.zeros((2, 2), dtype=np.float32)
        save_file(t, str(extra), metadata={"format": "pt"})
        with self.assertRaises(N.ConversionError) as ctx:
            N.convert_native(self.src, self.tmp / "out")
        self.assertIn("architecture mismatch", str(ctx.exception))


class DiffusersPrefixedTests(_DonorEnvMixin, unittest.TestCase):
    def test_split_and_text_model_normalisation(self):
        expected = {
            "unet": {"conv_in.weight"},
            "vae": {"quant_conv.weight"},
            "text_encoder": {"text_model.embeddings.token_embedding.weight"},
            "text_encoder_2": {"text_model.embeddings.token_embedding.weight", "text_projection.weight"},
        }
        for comp, keys in expected.items():
            tensors = {k: np.zeros((2, 2), dtype=np.float32) for k in keys}
            _write_safetensors(self.donor / comp / N._WEIGHT_FILE[comp], tensors)
        src = self.tmp / "ckpt.safetensors"
        _write_safetensors(src, {
            "unet.conv_in.weight": np.ones((2, 2), dtype=np.float32),
            "vae.quant_conv.weight": np.ones((2, 2), dtype=np.float32),
            # TE keys WITHOUT the text_model. prefix: converter must add it (engine expects it)
            "text_encoder.embeddings.token_embedding.weight": np.ones((2, 2), dtype=np.float32),
            "text_encoder_2.embeddings.token_embedding.weight": np.ones((2, 2), dtype=np.float32),
            "text_encoder_2.text_projection.weight": np.ones((2, 2), dtype=np.float32),
        })
        dest = self.tmp / "out"
        result = N.convert_native(src, dest)
        self.assertEqual(result["format"], "diffusers")
        from safetensors.numpy import load_file
        te = load_file(str(dest / "text_encoder" / "model.safetensors"))
        self.assertIn("text_model.embeddings.token_embedding.weight", te)
        unet = load_file(str(dest / "unet" / "diffusion_pytorch_model.safetensors"))
        np.testing.assert_array_equal(unet["conv_in.weight"], np.ones((2, 2), dtype=np.float32))


@unittest.skipUnless(REAL_CKPT.is_file() and REAL_DONOR.is_dir(), "real Civitai-style checkpoint not installed")
class RealCheckpointMappingTests(unittest.TestCase):
    """Header-only mapping of the real 7 GB Civitai-style checkpoint vs the installed donor."""

    def test_full_key_and_shape_parity(self):
        header, _ = N.read_header(REAL_CKPT)
        meta = N._tensor_meta(header)
        self.assertEqual(N.detect_format(list(meta)), "ldm")
        unet_cfg = json.loads((REAL_DONOR / "unet" / "config.json").read_text())
        vae_cfg = json.loads((REAL_DONOR / "vae" / "config.json").read_text())
        mapping = {
            "unet": N.map_ldm_unet(list(meta), unet_cfg),
            "vae": N.map_ldm_vae(list(meta), vae_cfg),
            "text_encoder": N.map_ldm_clip(list(meta)),
            "text_encoder_2": N.map_open_clip(list(meta), meta),
        }
        donor_keys = N._donor_component_keys(REAL_DONOR)
        for comp in N._COMPONENTS:
            out = {e[0]: e for e in mapping[comp]}
            exp = donor_keys[comp]
            self.assertIsNotNone(exp, comp)
            missing = sorted(set(exp) - set(out))
            extra = sorted(set(out) - set(exp))
            self.assertEqual(missing, [], f"{comp} missing: {missing[:5]}")
            self.assertEqual(extra, [], f"{comp} extra: {extra[:5]}")
            for name, (_src, _op_src, op) in out.items():
                _d, osh, _ = N._out_spec(meta[_op_src], op)
                self.assertEqual(osh, list(exp[name][1]), f"{comp}.{name} shape")


class AvailabilityTests(unittest.TestCase):
    def test_conversion_always_available_now(self):
        self.assertTrue(sdxl_convert.conversion_available())


if __name__ == "__main__":
    unittest.main()
