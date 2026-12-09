import json
import unittest
from pathlib import Path

import engine_memory
import generator
import model_families


class USVGRegistryTests(unittest.TestCase):
    def test_builtin_model_entry(self):
        info = generator.MODELS["unlimited-svg"]
        self.assertEqual(info["engine"], "usvg")
        self.assertTrue(info["is_utility"])
        self.assertEqual(info["repo"], "Ouinche/Unlimited-SVG-MLX-q8")

    def test_manifest_is_pinned(self):
        data = json.loads((Path(__file__).parent / "model_manifests.json").read_text())
        entry = data["models"]["unlimited-svg"]
        self.assertEqual(entry["repo"], "Ouinche/Unlimited-SVG-MLX-q8")
        self.assertRegex(entry["revision"], r"^[0-9a-f]{40}$")
        files = entry["files"]
        for required in (
            "model.safetensors",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "configuration.json",
        ):
            self.assertIn(required, files)
        weights = files["model.safetensors"]
        self.assertIsNotNone(weights["sha256"])
        self.assertGreater(weights["size"], 2_000_000_000)

    def test_memory_policy_and_family(self):
        self.assertIn("te=evict", engine_memory.policy_label("usvg", 2048, 2048))
        self.assertEqual(model_families.resolve_model("unlimited-svg").family, "usvg")

    def test_vectorize_entrypoint_exists(self):
        self.assertTrue(callable(generator.vectorize_image))
        self.assertTrue(callable(generator.is_usvg_running))
        self.assertTrue(callable(generator.cancel_usvg))
        self.assertTrue(callable(generator.get_usvg_status))

    def test_engine_request_validation(self):
        import usvg_engine

        with self.assertRaises(ValueError):
            usvg_engine.run_request({"model_path": "/nonexistent-dir",
                                     "image_path": "/nonexistent.png",
                                     "dest": "/tmp/x.svg"})
        with self.assertRaises(ValueError):
            usvg_engine.run_request({"model_path": "/tmp",
                                     "image_path": "/tmp",
                                     "dest": "/tmp/x.svg"})

    def test_engine_module_syntax(self):
        import ast

        src = (Path(__file__).parent / "usvg_engine.py").read_text()
        ast.parse(src)

    def test_router_endpoints_wired(self):
        src = (Path(__file__).parent / "routers" / "gallery.py").read_text()
        self.assertIn('/api/images/vectorize/status', src)
        self.assertIn('/api/images/vectorize/cancel', src)
        self.assertIn('/vectorize', src)
        self.assertIn('/svg', src)


if __name__ == "__main__":
    unittest.main()
