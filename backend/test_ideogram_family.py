import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace

import model_families
from ideogram_layout import ideogram_layout_report


def load_caption_verifier():
    caption_path = (
        Path(__file__).resolve().parents[1]
        / "packaging/vendor/mflux-src/mflux/models/ideogram4/model/ideogram4_text_encoder/caption.py"
    )
    spec = importlib.util.spec_from_file_location("ideogram4_caption_under_test", caption_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Ideogram4CaptionVerifier()


def write_weight_component(root: Path, name: str) -> Path:
    directory = root / name
    directory.mkdir(exist_ok=True)
    (directory / "x.safetensors").write_bytes(b"x")
    if name in ("transformer", "unconditional_transformer", "text_encoder"):
        (directory / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"x.weight": "x.safetensors"}}),
            encoding="utf-8",
        )
    return directory


class IdeogramFamilyTests(unittest.TestCase):
    def test_local_ideogram_safetensors_exposes_explicit_triggers(self):
        from unittest.mock import patch
        import state

        header = {"__metadata__": {
            "modelspec.trigger_phrase": "hardware render",
            "trigger_words": "hardware render, metal finish",
            "ss_tag_frequency": '{"training": {"caption token": 20}}',
        }}
        with patch.object(state, "_read_safetensors_header", return_value=header):
            self.assertEqual(
                state._inspect_safetensors(Path("ideogram-4.6-test.safetensors")),
                ("ideogram", ["hardware render", "metal finish"]),
            )

    def test_local_ideogram_safetensors_flattens_multiline_trigger(self):
        from unittest.mock import patch
        import state

        header = {"__metadata__": {"trigger_words": " , metal\nfinish, \t"}}
        with patch.object(state, "_read_safetensors_header", return_value=header):
            self.assertEqual(
                state._inspect_safetensors(Path("ideogram-4.6-test.safetensors")),
                ("ideogram", ["metal finish"]),
            )

    def test_builtin_ideogram46_pipeline_passes_runtime_loras(self):
        from unittest.mock import patch
        import generator

        calls = []
        fake_pipe = SimpleNamespace(tokenizer=None, vae=None, transformer=None)

        def fake_ideogram46(**kwargs):
            calls.append(kwargs)
            return fake_pipe

        fake_modules = {}
        for name in (
            "mflux",
            "mflux.models",
            "mflux.models.common",
            "mflux.models.common.config",
            "mflux.models.ideogram4",
            "mflux.models.ideogram4.variants",
            "mflux.models.ideogram4.variants.txt2img",
        ):
            package = ModuleType(name)
            package.__path__ = []
            fake_modules[name] = package

        model_config_module = ModuleType("mflux.models.common.config.model_config")
        model_config_module.ModelConfig = SimpleNamespace(
            ideogram46_dev_fp8=lambda: object()
        )
        ideogram46_module = ModuleType("mflux.models.ideogram4.variants.txt2img.ideogram46")
        ideogram46_module.Ideogram46 = fake_ideogram46
        fake_modules.update({
            "mflux.models.common.config.model_config": model_config_module,
            "mflux.models.ideogram4.variants.txt2img.ideogram46": ideogram46_module,
        })

        original_pipe = generator._pipeline
        original_key = generator._current_pipeline_key
        original_model = generator._current_pipeline_model
        try:
            generator._pipeline = None
            generator._current_pipeline_key = None
            generator._current_pipeline_model = None
            with tempfile.TemporaryDirectory() as directory:
                lora_path = Path(directory) / "adapter.safetensors"
                lora_path.write_bytes(b"adapter")
                with (
                    patch.dict(sys.modules, fake_modules),
                    patch.object(generator, "resolve_local_model_path", return_value=Path(directory)),
                    patch.object(generator, "_evict_other_engines"),
                    patch.object(generator, "_drop_mflux_pipeline"),
                    patch.object(generator, "_clear_prompt_cache"),
                    patch.object(generator, "_clear_staged_prompt_cache"),
                    patch.object(generator, "_prompt_cache_resolved_model_path", return_value=None),
                    patch.object(generator, "_prompt_cache_model_fingerprint", return_value="fingerprint"),
                    patch.object(generator, "_prompt_cache_te_signature", return_value=()),
                    patch.object(generator, "_apply_vae_tiling"),
                    patch.object(generator, "_ensure_tokenizer_chat_template"),
                ):
                    result = generator._get_pipeline(
                        "ideogram-4.6-dev-fp8",
                        4,
                        [{"path": str(lora_path), "scale": 0.75}],
                    )

            self.assertIs(result, fake_pipe)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["lora_paths"], [str(lora_path.resolve())])
            self.assertEqual(calls[0]["lora_scales"], [0.75])
            self.assertFalse(calls[0]["bake_lora"])
        finally:
            generator._pipeline = original_pipe
            generator._current_pipeline_key = original_key
            generator._current_pipeline_model = original_model

    def test_hf_repo_name_resolves_to_ideogram(self):
        r = model_families.resolve_hf_repo("ideogram-ai/ideogram-4-fp8", ["diffusers:Ideogram4Pipeline"])
        self.assertIsNotNone(r)
        self.assertEqual(r.family, "ideogram")
        self.assertFalse(r.unsupported)

    def test_tensor_keys_resolve_to_ideogram(self):
        keys = [
            "layers.0.attention.qkv.weight",
            "llm_cond_proj.weight",
            "embed_image_indicator.weight",
            "final_layer.linear.weight",
        ]
        r = model_families.resolve_safetensors({k: {} for k in keys}, "ideogram-4.safetensors")
        self.assertIsNotNone(r)
        self.assertEqual(r.family, "ideogram")

    def test_layout_requires_all_components(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("transformer", "unconditional_transformer", "text_encoder", "vae"):
                write_weight_component(root, name)
            (root / "scheduler").mkdir()
            (root / "tokenizer").mkdir()
            (root / "tokenizer" / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            ok, why, meta = ideogram_layout_report(root)
            self.assertTrue(ok, why)
            self.assertEqual(meta["layout"], "ideogram-diffusers")

    def test_layout_accepts_mflux_q4_save_without_scheduler(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("transformer", "unconditional_transformer", "text_encoder", "vae"):
                write_weight_component(root, name)
            (root / "tokenizer").mkdir()
            (root / "tokenizer" / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            ok, why, meta = ideogram_layout_report(root)
            self.assertTrue(ok, why)
            self.assertNotIn("scheduler", meta["components"])

    def test_layout_rejects_missing_indexed_shard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("transformer", "unconditional_transformer", "text_encoder", "vae"):
                write_weight_component(root, name)
            (root / "tokenizer").mkdir()
            (root / "tokenizer" / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (root / "transformer" / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"x.weight": "missing.safetensors"}}),
                encoding="utf-8",
            )
            ok, why, _ = ideogram_layout_report(root)
            self.assertFalse(ok)
            self.assertIn("missing.safetensors", why)

    def test_layout_rejects_null_weight_map_without_raising(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("transformer", "unconditional_transformer", "text_encoder", "vae"):
                write_weight_component(root, name)
            (root / "tokenizer").mkdir()
            (root / "tokenizer" / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (root / "transformer" / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": None}),
                encoding="utf-8",
            )
            ok, why, _ = ideogram_layout_report(root)
            self.assertFalse(ok)
            self.assertIn("weight_map", why)

    def test_layout_ignores_macos_metadata_companions(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("transformer", "unconditional_transformer", "text_encoder", "vae"):
                write_weight_component(root, name)
            (root / "tokenizer").mkdir()
            (root / "tokenizer" / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (root / "transformer" / "._model.safetensors.index.json").write_text("not json", encoding="utf-8")
            (root / "text_encoder" / "._x.safetensors").write_bytes(b"metadata")
            ok, why, _ = ideogram_layout_report(root)
            self.assertTrue(ok, why)

    def test_layout_rejects_weightless_text_encoder(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("transformer", "unconditional_transformer", "text_encoder", "tokenizer", "vae", "scheduler"):
                (root / name).mkdir()
            for name in ("transformer", "unconditional_transformer", "vae"):
                write_weight_component(root, name)
            (root / "tokenizer" / "tokenizer.json").write_text("{}", encoding="utf-8")
            ok, why, _ = ideogram_layout_report(root)
            self.assertFalse(ok)
            self.assertIn("text_encoder/", why)

    def test_builtin_registry_uses_vendored_mflux(self):
        import generator

        self.assertNotIn("ideogram-4-fp8", generator.MODELS)
        self.assertEqual(generator._CUSTOM_FAMILY_REPRESENTATIVE["ideogram"], "ideogram-4.6-dev-fp8")
        info46 = generator.MODELS["ideogram-4.6-dev-fp8"]
        self.assertEqual(info46["engine"], "mflux")
        self.assertTrue(info46["diffusers_layout"])
        self.assertEqual(info46["repo"], "Ouinche/Ideogram-4.6-dev-MLX-4bit")
        self.assertEqual(info46["repo_subdir"], "image-model-mixed")
        self.assertEqual(info46["default_steps"], 12)
        self.assertFalse(info46["supports_guidance"])
        self.assertTrue(info46["supports_loras"])
        self.assertEqual(info46["lora_format"], "Ideogram 4.6")

    def test_custom_onboarding_uses_builtin_ideogram_layout(self):
        import custom_models

        self.assertIn("ideogram", custom_models._FAMILIES)
        self.assertEqual(custom_models._CANONICAL_BY_FAMILY["ideogram"], "ideogram-4.6-dev-fp8")
        self.assertEqual(custom_models._ENGINE_BY_FAMILY["ideogram"], "mflux")
        self.assertIsNone(custom_models.validate_family_variant("ideogram", None))

    def test_custom_ideogram_capabilities_follow_detected_version(self):
        from unittest.mock import patch
        import generator

        entry = {
            "id": "custom-ideogram",
            "label": "Custom Ideogram",
            "family": "ideogram",
            "local_path": "/models/custom-ideogram",
        }
        with patch.object(
            generator,
            "ideogram_layout_report",
            return_value=(True, None, {"ideogram_version": "4.6"}),
        ):
            info46 = generator._translate_custom_entry(entry)
        self.assertTrue(info46["supports_loras"])
        self.assertEqual(info46["lora_format"], "Ideogram 4.6")

        v4_info = dict(generator.MODELS["ideogram-4.6-dev-fp8"])
        v4_info.update(id="ideogram-4-fp8", label="Ideogram 4", supports_loras=False)
        v4_info["lora_format"] = "Ideogram 4"
        with (
            patch.dict(generator.MODELS, {"ideogram-4-fp8": v4_info}),
            patch.object(
                generator,
                "ideogram_layout_report",
                return_value=(True, None, {"ideogram_version": "4"}),
            ),
        ):
            info4 = generator._translate_custom_entry(entry)
        self.assertFalse(info4["supports_loras"])

    def test_jobs_router_accepts_ideogram46_loras_but_rejects_v4(self):
        from fastapi import HTTPException
        from unittest.mock import patch
        import generator
        import routers.jobs as jobs
        from state import GenerateRequest

        with tempfile.TemporaryDirectory() as directory:
            lora_path = Path(directory) / "adapter.safetensors"
            lora_path.write_bytes(b"adapter")
            payload = {
                "prompt": "test",
                "model": "ideogram-4.6-dev-fp8",
                "width": 512,
                "height": 512,
                "loras": [{"path": str(lora_path)}],
            }
            with patch.object(jobs, "_validate_lora_path", return_value=None):
                accepted = jobs._prepare_request(GenerateRequest.model_validate(payload))
            self.assertEqual(accepted.model, "ideogram-4.6-dev-fp8")
            self.assertEqual(len(accepted.loras), 1)

            v4_info = dict(generator.MODELS["ideogram-4.6-dev-fp8"])
            v4_info.update(id="ideogram-4-fp8", label="Ideogram 4", supports_loras=False)
            with (
                patch.dict(generator.MODELS, {"ideogram-4-fp8": v4_info}),
                patch.object(jobs, "_validate_lora_path", return_value=None),
            ):
                payload["model"] = "ideogram-4-fp8"
                with self.assertRaises(HTTPException) as error:
                    jobs._prepare_request(GenerateRequest.model_validate(payload))
            self.assertEqual(error.exception.status_code, 400)
            self.assertIn("LoRAs are not supported", error.exception.detail)

    def test_prompt_cache_release_clears_entries(self):
        import generator

        class Pipe:
            prompt_cache = {("prompt", 1024, 1024): object()}

        self.assertTrue(generator._clear_ideogram_prompt_cache(Pipe()))
        self.assertEqual(Pipe.prompt_cache, {})
        self.assertFalse(generator._clear_ideogram_prompt_cache(object()))

    def test_ideogram46_conditional_default_steps(self):
        import generator

        self.assertEqual(generator._ideogram46_conditional_default_steps(None), 12)
        self.assertEqual(generator._ideogram46_conditional_default_steps([]), 12)
        self.assertEqual(generator._ideogram46_conditional_default_steps(["", "  "]), 12)
        self.assertEqual(generator._ideogram46_conditional_default_steps(["reference.png"]), 12)
        self.assertEqual(
            generator.MODELS["ideogram-4.6-dev-fp8"]["conditional_default_steps"],
            {"text_to_image": 12, "reference": 12},
        )

    def test_ideogram46_default_resolution_is_conditional_but_explicit_steps_win(self):
        src = (Path(__file__).parent / "generator.py").read_text(encoding="utf-8")
        self.assertIn('default_steps = _conditional_default_steps(minfo, reference_images)', src)
        self.assertIn('        else:\n            steps = int(steps)', src)

    def test_worker_progress_resolves_reference_aware_auto_steps(self):
        import generator
        from state import GenerateRequest, _effective_request_steps

        info = generator.MODELS["ideogram-4.6-dev-fp8"]
        text_req = GenerateRequest(prompt="x", model=info["id"])
        edit_req = GenerateRequest(prompt="x", model=info["id"], reference_images=["ref.png"])
        self.assertEqual(_effective_request_steps(text_req), 12)
        self.assertEqual(_effective_request_steps(edit_req), 12)

    def test_jobs_router_preserves_omitted_steps_for_conditional_defaults(self):
        from routers.jobs import _prepare_request
        from state import GenerateRequest

        request = _prepare_request(GenerateRequest(prompt="x", model="ideogram-4.6-dev-fp8", width=512, height=512))
        self.assertIsNone(request.steps)
        request = _prepare_request(GenerateRequest(prompt="x", model="ideogram-4.6-dev-fp8", width=512, height=512, steps=12))
        self.assertEqual(request.steps, 12)

    def test_jobs_router_materializes_saved_steps_as_user_override(self):
        from unittest.mock import patch
        from routers.jobs import _prepare_request
        from state import GenerateRequest

        settings = {"model_defaults": {"ideogram-4.6-dev-fp8": {"steps": 12}}}
        with patch("app_settings.get_settings", return_value=settings):
            request = _prepare_request(GenerateRequest(prompt="x", model="ideogram-4.6-dev-fp8", width=512, height=512))
        self.assertEqual(request.steps, 12)

    def test_official_presets_yield_to_manual_guidance(self):
        import generator

        self.assertEqual(generator._ideogram_official_preset(20, 7.0), "V4_DEFAULT_20")
        self.assertEqual(generator._ideogram_official_preset(12, 7.0), "V4_TURBO_12")
        self.assertEqual(generator._ideogram_official_preset(48, 7.0), "V4_QUALITY_48")
        self.assertIsNone(generator._ideogram_official_preset(20, 5.0))
        self.assertIsNone(generator._ideogram_official_preset(30, 7.0))

    def test_ideogram_has_staged_memory_lifecycle(self):
        staged = (Path(__file__).parent / "staged_mflux.py").read_text(encoding="utf-8")
        generator_src = (Path(__file__).parent / "generator.py").read_text(encoding="utf-8")
        self.assertIn('"ideogram-4-fp8"', staged)
        self.assertIn("class Ideogram4Adapter", staged)
        self.assertIn('"conditional_transformer"', staged)
        self.assertIn('"unconditional_transformer"', staged)
        self.assertIn("llm_features_shape", staged)
        self.assertIn("staged_model_id =", generator_src)
        transformer = (
            Path(__file__).resolve().parents[1]
            / "packaging/vendor/mflux-src/mflux/models/ideogram4/model/ideogram4_transformer/transformer.py"
        ).read_text(encoding="utf-8")
        self.assertIn("include_llm", transformer)
        self.assertIn("large Qwen feature projection is exactly zero", transformer)

    def test_layout_accepts_ideogram46_single_transformer(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("transformer", "text_encoder", "vae"):
                write_weight_component(root, name)
            (root / "tokenizer").mkdir()
            (root / "tokenizer" / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (root / "model_index.json").write_text(json.dumps({"_class_name": "Ideogram46Pipeline"}), encoding="utf-8")
            ok, why, meta = ideogram_layout_report(root)
            self.assertTrue(ok, why)
            self.assertEqual(meta["ideogram_version"], "4.6")
            self.assertNotIn("unconditional_transformer", meta["components"])

    def test_ideogram46_has_staged_memory_lifecycle(self):
        staged = (Path(__file__).parent / "staged_mflux.py").read_text(encoding="utf-8")
        self.assertIn('"ideogram-4.6-dev-fp8"', staged)
        self.assertIn('compute precision {precision_label} is not used by {model_id}', staged)
        self.assertIn('dtype, precision_label = None, "default"', staged)
        self.assertIn("class Ideogram46Adapter", staged)
        self.assertIn("guidance-free single-transformer", staged)
        self.assertIn("make_timesteps", staged)

    def test_ideogram46_flow_match_schedule_matches_diffusers_shift_one(self):
        scheduler_path = (
            Path(__file__).resolve().parents[1]
            / "packaging/vendor/mflux-src/mflux/models/ideogram4/model/ideogram4_scheduler/scheduler.py"
        )
        spec = importlib.util.spec_from_file_location("ideogram4_scheduler_under_test", scheduler_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        t_values, s_values = module.Ideogram4Scheduler.make_ideogram46_timesteps(num_steps=12)
        self.assertEqual(len(t_values), 12)
        self.assertEqual(len(s_values), 12)
        self.assertAlmostEqual(float(t_values[-1]), 1.0, places=6)
        self.assertAlmostEqual(float(t_values[0]), 0.001, places=6)
        self.assertAlmostEqual(float(s_values[0]), 0.0, places=6)
        self.assertAlmostEqual(float(s_values[-1] - t_values[-1]), -(1.0 - 0.001) / 11.0, places=5)



    def test_ideogram46_reuses_step_invariant_conditioning_and_mask(self):
        repo_root = Path(__file__).resolve().parents[1]
        transformer_src = (repo_root / "packaging/vendor/mflux-src/mflux/models/ideogram4/model/ideogram4_transformer/transformer.py").read_text()
        variant_src = (repo_root / "packaging/vendor/mflux-src/mflux/models/ideogram4/variants/txt2img/ideogram46.py").read_text()
        staged_src = (repo_root / "backend/staged_mflux.py").read_text()
        self.assertIn("def project_llm_features", transformer_src)
        self.assertIn("def build_attention_mask", transformer_src)
        self.assertIn("valid_keys = (segment_ids >= 0)[:, None, None, :]", transformer_src)
        attention_src = (repo_root / "packaging/vendor/mflux-src/mflux/models/ideogram4/model/ideogram4_transformer/attention.py").read_text()
        self.assertNotIn("q.astype(mx.float32)", attention_src)
        self.assertIn("attention_mask=attention_mask", transformer_src)
        self.assertIn("mx.eval(llm_features, inputs[\"attention_mask\"])", variant_src)
        self.assertIn("invariant_tensors = [llm_features]", staged_src)
        self.assertIn("mx.eval(*invariant_tensors)", staged_src)
        self.assertIn("llm_features_projected=True", variant_src)
        self.assertIn("attention_mask=inputs.get(\"attention_mask\")", variant_src)
        self.assertIn("def project_reference_latents", transformer_src)
        self.assertIn("reference_projected=reference_projected", variant_src)
        self.assertIn("reference_projected = True", staged_src)
        prompt_encoder_src = (repo_root / "packaging/vendor/mflux-src/mflux/models/ideogram4/model/ideogram4_text_encoder/prompt_encoder.py").read_text()
        self.assertIn("inputs[\"token_ids\"][:, :max_text_tokens]", prompt_encoder_src)
        self.assertIn("mx.concatenate([embeds, padding], axis=1)", prompt_encoder_src)
        self.assertIn("\"has_padding\": bool((segment_ids < 0).any())", prompt_encoder_src)
        self.assertIn("use_segment_mask=bool(inputs.get(\"has_padding\"))", variant_src)
        self.assertIn("text_len=int(inputs[\"max_text_tokens\"])", variant_src)
        self.assertIn("text_len=int(inputs[\"max_text_tokens\"])", staged_src)
        self.assertIn("text_features = self.llm_cond_proj(text_features) * llm_token_mask", transformer_src)
        self.assertIn("embeddings[\"llm_features_projected\"] = True", staged_src)
        self.assertIn("cached_embeds[\"llm_features\"] = llm_features", staged_src)

    def test_ideogram46_conversion_precision_profiles(self):
        scripts = Path(__file__).parent / "scripts"
        sys.path.insert(0, str(scripts))
        try:
            import convert_ideogram_q4
        finally:
            sys.path.remove(str(scripts))
        self.assertEqual(convert_ideogram_q4.parse_args(["--source","/tmp/x"]).precision_profile, "boundary-q4")
        self.assertEqual(convert_ideogram_q4.PRECISION_PROFILES["q8"]["text_encoder"], 8)
        self.assertEqual(convert_ideogram_q4.PRECISION_PROFILES["te-q8"]["conditional_transformer"], 4)
        self.assertEqual(convert_ideogram_q4.PRECISION_PROFILES["dit-q8"]["conditional_transformer"], 8)
        base = lambda path, module: True
        predicate = convert_ideogram_q4._profile_predicate("conditional_transformer", "boundary-q4", base)
        for path in ("input_proj", "llm_cond_proj", "ref_latent_proj", "final_layer.linear", "layers.17.adaln_modulation"):
            self.assertFalse(predicate(path, object()), path)
        self.assertTrue(predicate("layers.0.attention.qkv", object()))
        text_predicate = convert_ideogram_q4._profile_predicate("text_encoder", "boundary-q4", base)
        self.assertFalse(text_predicate("embed_tokens", object()))
        self.assertTrue(text_predicate("layers.0.self_attn.q_proj", object()))

    def test_benchmark_manifest_matches_diffusionbear_v040_prompts(self):
        import re

        manifest_path = Path(__file__).parent / "scripts" / "ideogram46_benchmark_prompts.json"
        site_path = Path(__file__).resolve().parents[1] / "site" / "benchmark.html"
        if not manifest_path.exists() or not site_path.exists():
            self.skipTest("Benchmark manifest/site excluded from public export")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["steps"], 10)
        self.assertEqual(manifest["sampler"], "linear")
        self.assertEqual(len(manifest["prompts"]), 11)
        site = site_path.read_text(encoding="utf-8")
        rows = json.loads(re.search(r"const V040_PROMPTS = (\[.*?\]);", site, re.S).group(1))
        self.assertEqual([row["id"] for row in manifest["prompts"]], [row["id"] for row in rows])
        for got, expected in zip(manifest["prompts"], rows):
            self.assertEqual(got["seed"], expected["seed"])
            self.assertEqual(got["width"], expected["width"])
            self.assertEqual(got["height"], expected["height"])
            if expected["id"] == "macos_bear_icon":
                self.assertIn("bright pink shutter-shade sunglasses", got["prompt"])
            else:
                self.assertEqual(got["prompt"], expected["prompt"])
            self.assertNotIn("caption", got)

    def test_ideogram46_virtual_boxes_enabled_and_json_composer(self):
        import generator
        from spatial_boxes import compose_ideogram_bbox_prompt, parse_ideogram_boxes
        from routers.jobs import _prepare_request
        from state import GenerateRequest, SpatialBox

        self.assertTrue(generator.MODELS["ideogram-4.6-dev-fp8"]["supports_bounding_box"])

        boxes = [
            {"id": "object_1", "kind": "object", "bbox": [210, 194, 775, 768], "desc": "A vibrant red apple on a glossy pedestal"},
            {"id": "En_Text_2", "kind": "text", "bbox": [88, 171, 131, 482], "desc": "FRESHLY PICKED"},
        ]
        composed = compose_ideogram_bbox_prompt("A minimalist Swiss poster", boxes, width=512, height=768)
        data = json.loads(composed)
        self.assertEqual(list(data.keys()), ["aspect_ratio", "high_level_description", "compositional_deconstruction"])
        self.assertEqual(data["aspect_ratio"], "2:3")
        self.assertIn("A minimalist Swiss poster", data["high_level_description"])
        self.assertIn("FRESHLY PICKED", data["high_level_description"])
        self.assertTrue(data["compositional_deconstruction"]["background"])
        elements = data["compositional_deconstruction"]["elements"]
        self.assertEqual(len(elements), 2)
        self.assertEqual(elements[0]["type"], "obj")
        self.assertEqual(elements[0]["bbox"], [210, 194, 775, 768])
        self.assertIn("A vibrant red apple on a glossy pedestal", elements[0]["desc"])
        self.assertIn("of the frame", elements[0]["desc"])
        self.assertEqual(elements[1]["type"], "text")
        self.assertEqual(elements[1]["text"], "FRESHLY PICKED")
        self.assertEqual(elements[1]["bbox"], [88, 171, 131, 482])
        self.assertIn("FRESHLY PICKED", elements[1]["desc"])
        self.assertIn("of the frame", elements[1]["desc"])

        # Quick plain-text boxes with quoted / text: labels auto-detect as text
        quick = json.loads(compose_ideogram_bbox_prompt(
            "Vintage Kyoto poster",
            [
                {"id": "object_1", "kind": "object", "bbox": [60, 80, 200, 920], "desc": '"KYOTO"'},
                {"id": "object_2", "kind": "object", "bbox": [260, 200, 840, 800], "desc": "red torii gate"},
            ],
            width=512,
            height=768,
        ))
        self.assertEqual(quick["compositional_deconstruction"]["elements"][0]["type"], "text")
        self.assertEqual(quick["compositional_deconstruction"]["elements"][0]["text"], "KYOTO")
        self.assertIn("across the top of the frame", quick["compositional_deconstruction"]["elements"][0]["desc"])
        self.assertIn("in the center of the frame", quick["compositional_deconstruction"]["elements"][1]["desc"])

        # Idempotent re-composition preserves style_description and background
        with_style = dict(data)
        with_style["style_description"] = {"medium": "poster", "aesthetics": "minimalist"}
        with_style["compositional_deconstruction"]["background"] = "Warm off-white matte paper"
        recomposed = json.loads(compose_ideogram_bbox_prompt(json.dumps(with_style), boxes, width=1024, height=1024))
        self.assertEqual(recomposed["aspect_ratio"], "1:1")
        self.assertEqual(recomposed["style_description"], {"medium": "poster", "aesthetics": "minimalist"})
        self.assertEqual(recomposed["compositional_deconstruction"]["background"], "Warm off-white matte paper")

        # Round-trip parser
        parsed = parse_ideogram_boxes(composed)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["kind"], "object")
        self.assertEqual(parsed[0]["bbox"], [210, 194, 775, 768])
        self.assertEqual(parsed[1]["kind"], "text")
        self.assertEqual(parsed[1]["desc"], "FRESHLY PICKED")

        # _prepare_request wires spatial_boxes into Ideogram 4.6 JSON prompt
        req = _prepare_request(
            GenerateRequest(
                prompt="A minimalist Swiss poster",
                model="ideogram-4.6-dev-fp8",
                width=512,
                height=768,
                spatial_boxes=[
                    SpatialBox(id="object_1", kind="object", bbox=[210, 194, 775, 768], desc="A vibrant red apple"),
                ],
            )
        )
        req_json = json.loads(req.prompt)
        self.assertEqual(req_json["aspect_ratio"], "2:3")
        self.assertEqual(req_json["compositional_deconstruction"]["elements"][0]["type"], "obj")
        self.assertEqual(req.bounding_boxes, [[210, 194, 775, 768]])


if __name__ == "__main__":
    unittest.main()
