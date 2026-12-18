import unittest

import model_families as mf


class CanonicalVocabularyTests(unittest.TestCase):
    def test_flux1_aliases(self):
        for raw in (
            "Flux.1 D",
            "Flux.1 S",
            "Flux.1 Krea",
            "Flux.1 Kontext",
            "flux-dev",
            "flux-schnell",
            "Flux",
        ):
            with self.subTest(raw=raw):
                resolved = mf.resolve_civitai_base(raw)
                self.assertIsNotNone(resolved)
                self.assertEqual(resolved.family, "flux1")
                self.assertTrue(mf.is_lora_supported(resolved.family))

    def test_flux2_keeps_variant_and_is_not_flux1(self):
        for raw, variant in (
            ("FLUX.2 Klein 4B", "4b"),
            ("Flux.2-klein-9b", "9b"),
            ("Flux.2", None),
        ):
            with self.subTest(raw=raw):
                resolved = mf.resolve_civitai_base(raw)
                self.assertIsNotNone(resolved)
                self.assertEqual(resolved.family, "flux2")
                self.assertEqual(resolved.variant, variant)

    def test_flux3_is_recognised_without_lora_support(self):
        resolved = mf.resolve_civitai_base("Flux.3")
        self.assertEqual(resolved.family, "flux3")
        self.assertFalse(mf.is_lora_supported("flux3"))
        self.assertIsNone(mf.lora_mapping_key("flux3"))

    def test_pony_and_illustrious_are_sdxl_subtypes(self):
        cases = (
            ("Pony", "pony"),
            ("SDXL Pony", "pony"),
            ("Illustrious XL", "illustrious"),
        )
        for raw, subtype in cases:
            with self.subTest(raw=raw):
                resolved = mf.resolve_civitai_base(raw)
                self.assertEqual(resolved.family, "sdxl")
                self.assertEqual(resolved.subtype, subtype)

    def test_krea_and_zimage_aliases(self):
        self.assertEqual(mf.resolve_civitai_base("Krea").family, "krea2")
        self.assertEqual(mf.resolve_civitai_base("Krea 2").family, "krea2")
        self.assertEqual(mf.resolve_civitai_base("Z-Image Turbo").family, "z-image")
        self.assertEqual(mf.resolve_civitai_base("zit").family, "z-image")

    def test_unknown_never_defaults_to_sdxl_or_flux2(self):
        self.assertIsNone(mf.resolve_civitai_base("SomeFutureArch-XL"))
        self.assertIsNone(mf.canonical("SomeFutureArch-XL"))

    def test_unsupported_is_named_not_guessed(self):
        resolved = mf.resolve_civitai_base("SD 1.5")
        self.assertIsNotNone(resolved)
        self.assertTrue(resolved.unsupported)
        self.assertEqual(resolved.family, "sd15")
        self.assertIsNone(mf.canonical("SD 1.5"))

    def test_mapping_keys_are_unique_and_family_owned(self):
        keys = {}
        for family in mf.LORA_FAMILIES:
            key = mf.lora_mapping_key(family)
            if key is None:
                continue
            self.assertNotIn(key, keys, f"{family} shares mapping key {key}")
            keys[key] = family
        self.assertEqual(mf.lora_mapping_key("flux1"), "flux1")
        self.assertEqual(mf.lora_mapping_key("flux2"), "flux2-klein")
        self.assertEqual(mf.lora_mapping_key("krea2"), "krea2")
        self.assertEqual(mf.lora_mapping_key("z-image"), "z-image")
        self.assertEqual(mf.lora_mapping_key("qwen"), "qwen-image")
        self.assertEqual(mf.lora_mapping_key("moss"), "moss")
        self.assertIsNone(mf.lora_mapping_key("sdxl"))

    def test_custom_family_translation(self):
        self.assertEqual(mf.custom_family_to_canonical("krea"), "krea2")
        self.assertEqual(mf.custom_family_to_canonical("zit"), "z-image")
        self.assertEqual(mf.custom_family_to_canonical("flux1"), "flux1")
        self.assertEqual(mf.custom_family_to_canonical("moss"), "moss")
        self.assertEqual(mf.custom_family_to_canonical("fibo2"), "fibo2")
        self.assertEqual(mf.canonical_to_custom_family("krea2"), "krea")
        self.assertEqual(mf.canonical_to_custom_family("z-image"), "zit")
        self.assertEqual(mf.canonical_to_custom_family("moss"), "moss")
        self.assertEqual(mf.canonical_to_custom_family("fibo2"), "fibo2")
        self.assertEqual(mf.custom_family_to_canonical("nope"), None)


class SafetensorsDetectionTests(unittest.TestCase):
    def test_flux1_keys_never_resolve_as_flux2(self):
        header = {
            "__metadata__": {},
            "lora_unet_double_blocks_0_img_attn_proj_mlp.lora_down.weight": {},
            "lora_unet_time_text_embed_timestep_embedder_linear_1.lora_up.weight": {},
        }
        resolved = mf.resolve_safetensors(header, "anything.safetensors")
        self.assertEqual(resolved.family, "flux1")

    def test_flux2_keys_never_resolve_as_flux1(self):
        header = {
            "__metadata__": {},
            "single_transformer_blocks.0.attn.to_qkv_mlp_proj.lora_A.weight": {},
            "time_guidance_embed.linear_1.lora_B.weight": {},
        }
        resolved = mf.resolve_safetensors(header, "anything.safetensors")
        self.assertEqual(resolved.family, "flux2")

    def test_ambiguous_double_blocks_only_is_not_guessed(self):
        header = {
            "__metadata__": {},
            "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight": {},
        }
        self.assertIsNone(mf.resolve_safetensors(header, "mystery.safetensors"))

    def test_structured_metadata_beats_ambiguous_keys(self):
        header = {
            "__metadata__": {"modelspec.architecture": "flux1"},
            "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight": {},
        }
        self.assertEqual(mf.resolve_safetensors(header, "mystery.safetensors").family, "flux1")

    def test_pony_metadata_sets_subtype(self):
        header = {
            "__metadata__": {"modelspec.title": "Pony Diffusion V6"},
            "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q.lora_down.weight": {},
        }
        resolved = mf.resolve_safetensors(header, "x.safetensors")
        self.assertEqual(resolved.family, "sdxl")
        self.assertEqual(resolved.subtype, "pony")


class ModelLookupTests(unittest.TestCase):
    def test_builtin_models(self):
        self.assertEqual(mf.resolve_model("flux1-schnell").family, "flux1")
        self.assertEqual(mf.resolve_model("flux2-klein-4b").family, "flux2")
        self.assertEqual(mf.resolve_model("flux3-klein").family, "flux3")
        self.assertEqual(mf.resolve_model("krea2-turbo").family, "krea2")
        self.assertEqual(mf.resolve_model("z-image-turbo").family, "z-image")
        self.assertEqual(mf.resolve_model("qwen-image-2.1").family, "qwen")
        self.assertEqual(mf.resolve_model("moss-image-sft").family, "moss")
        self.assertEqual(mf.resolve_model("fibo2-turbo").family, "fibo2")

    def test_engine_and_custom_family_metadata(self):
        self.assertEqual(mf.resolve_model("realvis-xl-v5", {"engine": "sdxl"}).family, "sdxl")
        self.assertEqual(mf.resolve_model("my-krea", {"family": "krea"}).family, "krea2")
        self.assertEqual(mf.resolve_model("my-z", {"family": "zit"}).family, "z-image")

    def test_pony_model_keeps_subtype(self):
        resolved = mf.resolve_model("Pony")
        self.assertEqual(resolved.family, "sdxl")
        self.assertEqual(resolved.subtype, "pony")


class CivitaiAdapterTests(unittest.TestCase):
    def _info(self, base_model):
        return {
            "id": 11,
            "modelId": 22,
            "name": "v1",
            "baseModel": base_model,
            "model": {"name": "Adapter", "type": "LORA"},
            "files": [
                {"name": "adapter.safetensors", "sizeKB": 1024, "downloadUrl": "https://civitai.com/a"}
            ],
            "trainedWords": ["tok"],
        }

    def test_flux1_download_is_accepted_as_flux1(self):
        import civitai_service

        meta = civitai_service.extract_civitai_metadata(self._info("Flux.1 D"))
        self.assertEqual(meta["base_model"], "flux1")

    def test_flux2_stays_flux2(self):
        import civitai_service

        meta = civitai_service.extract_civitai_metadata(self._info("Flux.2 Klein 4B"))
        self.assertEqual(meta["base_model"], "flux2")

    def test_unknown_base_raises_named_error(self):
        import civitai_service

        with self.assertRaises(mf.UnknownArchitecture):
            civitai_service.normalize_base_model("SomeFutureArch-XL")

    def test_unsupported_base_raises_named_error(self):
        import civitai_service

        with self.assertRaises(mf.UnsupportedArchitecture):
            civitai_service.normalize_base_model("SD 1.5")

    def test_override_wins_over_unknown_metadata(self):
        import civitai_service

        meta = civitai_service.extract_civitai_metadata(
            self._info("SomeFutureArch-XL"), base_model_override="flux1"
        )
        self.assertEqual(meta["base_model"], "flux1")

    def test_override_rejects_family_without_lora_support(self):
        import civitai_service

        with self.assertRaises(mf.UnsupportedArchitecture):
            civitai_service.extract_civitai_metadata(
                self._info("Flux.1 D"), base_model_override="flux3"
            )


class StateDetectorTests(unittest.TestCase):
    def _write(self, tmp, keys, meta=None):
        import json
        import struct

        from pathlib import Path

        header = {"__metadata__": meta or {}}
        for key in keys:
            header[key] = {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}
        raw = json.dumps(header).encode("utf-8")
        path = Path(tmp) / "adapter.safetensors"
        path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 32)
        return path

    def test_flux1_adapters_are_not_labelled_flux2(self):
        import tempfile

        import state

        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, [
                "lora_unet_double_blocks_0_img_attn_proj_mlp.lora_down.weight",
                "lora_unet_time_text_embed_timestep_embedder_linear_1.lora_up.weight",
            ])
            base, _ = state._inspect_safetensors(path)
        self.assertEqual(base, "flux1")

    def test_flux2_adapters_are_flux2(self):
        import tempfile

        import state

        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, [
                "single_transformer_blocks.0.attn.to_qkv_mlp_proj.lora_A.weight",
                "time_guidance_embed.linear_1.lora_B.weight",
            ])
            base, _ = state._inspect_safetensors(path)
        self.assertEqual(base, "flux2")

    def test_inconclusive_layout_is_none(self):
        import tempfile

        import state

        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, ["lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight"])
            base, _ = state._inspect_safetensors(path)
        self.assertIsNone(base)

    def test_moss_filename_still_wins_over_generic_keys(self):
        import tempfile

        import state

        with tempfile.TemporaryDirectory() as tmp:
            path = self._write(tmp, ["lora_unet_input_blocks_0_1.lora_down.weight"])
            path = path.rename(path.with_name("Moss_Image_LoRa.safetensors"))
            base, _ = state._inspect_safetensors(path)
        self.assertEqual(base, "moss")


class RegistryMigrationTests(unittest.TestCase):
    def test_migration_corrects_flux2_rows_and_keeps_duplicates(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import state

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = json.dumps({
                "__metadata__": {},
                "lora_unet_double_blocks_0_img_attn_proj_mlp.lora_down.weight": {
                    "dtype": "F16", "shape": [1], "data_offsets": [0, 2],
                },
            }).encode("utf-8")
            lora = root / "flux1.safetensors"
            lora.write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * 32)
            registry = root / "loras.json"
            registry.write_text(json.dumps([
                {"name": "same", "path": str(lora), "base_model": "flux2", "scale": 1.0},
                {"name": "same", "path": str(lora), "base_model": "flux2", "scale": 1.0},
            ]))
            with patch.object(state, "LORAS_FILE", registry), \
                 patch.object(state, "DATA_DIR", root):
                state._loras_cache.clear()
                state._families_migrated = False
                result = state.migrate_lora_families(force=True)
                rows = json.loads(registry.read_text())
        self.assertEqual(result["updated"], 2)
        self.assertEqual(len(rows), 2, "duplicate rows must not be collapsed")
        self.assertTrue(all(row["base_model"] == "flux1" for row in rows))

    def test_false_pinned_qwen_flux2_row_is_repaired(self):
        import json
        import tempfile
        from pathlib import Path

        import state

        keys = []
        for block in range(5):
            keys.append(f"diffusion_model.double_blocks.{block}.img_attn.qkv.lora_A.weight")
        for block in range(20):
            keys.append(f"diffusion_model.single_blocks.{block}.linear1.lora_A.weight")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = json.dumps({
                key: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}
                for key in keys
            }).encode("utf-8")
            lora = root / "Klein_Fixes_NSFW__FLUX_NSFW_Fix.safetensors"
            lora.write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * 32)
            entries = [{
                "name": "Klein Fixes (NSFW)",
                "path": str(lora),
                "base_model": "qwen",
                "family_pinned": True,
            }]
            changed = state._correct_lora_families(entries, only_suspect=False)
        self.assertEqual(changed, 1)
        self.assertEqual(entries[0]["base_model"], "flux2")


class DetectFamiliesRouteTests(unittest.TestCase):
    def test_route_exists_and_reports_counts(self):
        from unittest.mock import patch

        from fastapi.testclient import TestClient

        import main

        with patch("state.migrate_lora_families", return_value={"status": "ok", "total": 0, "updated": 0}) as migrate:
            response = TestClient(main.app).post("/api/loras/detect-families")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["updated"], 0)
        migrate.assert_called_once_with(force=True)


class DownloadAllowListTests(unittest.TestCase):
    def test_both_allow_lists_match_the_lora_families(self):
        from routers import downloads, loras

        self.assertEqual(downloads._BASE_MODELS, set(mf.LORA_FAMILIES))
        self.assertEqual(loras._BASE_MODELS, set(mf.LORA_FAMILIES))
        self.assertIn("moss", downloads._BASE_MODELS)
        self.assertIn("flux1", downloads._BASE_MODELS)

    def test_civitai_task_honours_manual_base_model(self):
        from unittest.mock import patch

        from routers import downloads

        info = {
            "id": 123456,
            "modelId": 22,
            "name": "v1",
            "baseModel": "SomeFutureArch-XL",
            "model": {"name": "Adapter", "type": "LORA"},
            "files": [{"name": "a.safetensors", "sizeKB": 1, "downloadUrl": "https://civitai.com/a"}],
            "trainedWords": [],
        }
        with patch.object(downloads.civitai_service, "parse_civitai_input", return_value=123456), \
             patch.object(downloads.civitai_service, "fetch_by_version_id", return_value=info), \
             patch.object(downloads.threading, "Thread") as thread_cls:
            result = downloads._start_civitai_download_task(
                downloads.CivitaiImportRequest(url_or_id="123456", base_model="flux1")
            )
        self.assertEqual(result["base_model"], "flux1")
        thread_cls.return_value.start.assert_called_once()


class CustomAndMappingTests(unittest.TestCase):
    def test_custom_registry_accepts_flux1(self):
        import custom_models

        ok, reason = custom_models.validate_entry({
            "id": "my-flux1",
            "label": "My FLUX.1",
            "family": "flux1",
            "source": "local",
            "local_path": "/tmp/my-flux1",
        })
        self.assertTrue(ok, reason)
        self.assertEqual(custom_models._CANONICAL_BY_FAMILY["flux1"], "flux1-schnell")
        self.assertEqual(custom_models._ENGINE_BY_FAMILY["flux1"], "mflux")

    def test_mapping_is_family_owned(self):
        import lora_compat
        from mflux.models.flux.weights.flux_lora_mapping import FluxLoRAMapping
        from mflux.models.flux2.weights.flux2_lora_mapping import Flux2LoRAMapping

        self.assertIs(lora_compat.mapping_for("flux1-schnell"), FluxLoRAMapping)
        self.assertIs(lora_compat.mapping_for("flux2-klein-4b"), Flux2LoRAMapping)
        self.assertIsNone(lora_compat.mapping_for("flux3-klein"))
        self.assertIsNone(lora_compat.mapping_for("fibo2-turbo"))


class ReviewRegressionTests(unittest.TestCase):
    def test_mflux_suffix_is_not_a_flux_model(self):
        self.assertEqual(mf.resolve_hf_repo("org/Krea-2-Turbo-mflux-q4").family, "krea2")
        self.assertIsNone(mf.resolve_hf_repo("org/some-model-mflux-q4"))

    def test_unsupported_metadata_does_not_fall_through_to_filename(self):
        header = {
            "__metadata__": {"modelspec.architecture": "sd15"},
            "lora_unet_double_blocks_0_img_attn_proj_mlp.lora_down.weight": {},
        }
        resolved = mf.resolve_safetensors(header, "flux_style.safetensors")
        self.assertTrue(resolved.unsupported)
        self.assertEqual(resolved.family, "sd15")

    def test_header_only_forbids_filename_fallback(self):
        header = {
            "__metadata__": {},
            "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight": {},
        }
        self.assertIsNone(
            mf.resolve_safetensors(header, "flux1_model.safetensors", allow_name_fallback=False)
        )

    def test_migration_skips_pinned_rows_and_filename_guesses(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import state

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            header = json.dumps({
                "__metadata__": {},
                "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight": {
                    "dtype": "F16", "shape": [1], "data_offsets": [0, 2],
                },
            }).encode("utf-8")
            lora = root / "flux1_model.safetensors"
            lora.write_bytes(len(header).to_bytes(8, "little") + header + b"\0" * 32)
            pinned = root / "pinned.safetensors"
            pinned.write_bytes(lora.read_bytes())
            entries = [
                {"name": "guess", "path": str(lora), "base_model": None},
                {"name": "pin", "path": str(pinned), "base_model": "flux2", "family_pinned": True},
            ]
            changed = state._correct_lora_families(entries, only_suspect=False)
        self.assertEqual(changed, 0)
        self.assertIsNone(entries[0]["base_model"])
        self.assertEqual(entries[1]["base_model"], "flux2")

    def test_flux1_is_a_valid_unlisted_family(self):
        from routers import downloads

        self.assertIsNone(downloads._unlisted_enum_refusal("flux1", None))

    def test_hf_manual_override_is_passed_to_the_task(self):
        from unittest.mock import patch

        from routers import downloads

        meta = {
            "repo_id": "org/some-lora",
            "filename": "a.safetensors",
            "model_name": "some-lora",
            "base_model": None,
            "revision": "main",
            "resolved_revision": "abc",
            "triggers": [],
            "expected_bytes": 1,
        }
        with patch.object(downloads.hf_service, "fetch_hf_metadata", return_value=meta), \
             patch.object(downloads.threading, "Thread") as thread_cls:
            result = downloads._start_hf_download_task(
                "org/some-lora", token=None, base_model="flux1"
            )
        self.assertEqual(result["base_model"], "flux1")
        thread_cls.return_value.start.assert_called_once()


if __name__ == "__main__":
    unittest.main()


class HFTagPrecedenceTests(unittest.TestCase):
    def test_hf_base_model_tag_beats_contradictory_repo_name(self):
        resolved = mf.resolve_hf_repo(
            "org/FLUX.2-Klein-4B-lora", ["base_model:flux.1-dev"]
        )
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.family, "flux1")

    def test_hf_without_structured_tag_still_uses_the_name(self):
        resolved = mf.resolve_hf_repo("org/flux1-schnell", [])
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.family, "flux1")
