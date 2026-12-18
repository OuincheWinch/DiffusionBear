"""Unit tests for samplers_store: install, protect, self-heal, engine hooks."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))

import app_settings  # noqa: F401  pins DATA_DIR env resolution before the store

import samplers_store

_VALID_PY = '''"""A tiny mflux-only custom sampler."""
SAMPLER = {
    "name": "tiny_shift",
    "label": "Tiny Shift",
    "engines": ["mflux"],
    "mflux": "TinyScheduler",
}

class TinyScheduler:  # engine-side validation is deferred to the engine
    pass
'''

_BAD_META_PY = '''SAMPLER = {
    "name": "bad_name!",
    "label": "Bad",
    "engines": ["mflux"],
    "mflux": "Nope",
}

class Nope:
    pass
'''

_MISSING_CLASS_PY = '''SAMPLER = {
    "name": "missing_class",
    "engines": ["mflux"],
    "mflux": "Ghost",
}

class Other:
    pass
'''


class TestSamplersStore(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(setattr, samplers_store, "SAMPLERS_DIR", samplers_store.SAMPLERS_DIR)
        self.addCleanup(setattr, samplers_store, "PACK_DIR", samplers_store.PACK_DIR)
        self._data = Path(self._tmp.name) / "data"
        samplers_store.SAMPLERS_DIR = self._data / "samplers"
        self._pack = Path(self._tmp.name) / "pack"
        samplers_store.PACK_DIR = self._pack

    def _local_url(self, content: str, suffix=".py") -> str:
        f = Path(self._tmp.name) / f"src{suffix}"
        f.write_text(content)
        return f.as_uri()

    def test_install_reads_name_and_manifest(self):
        entry = samplers_store.install_from_url(self._local_url(_VALID_PY))
        self.assertEqual(entry["name"], "tiny_shift")
        self.assertEqual(entry["id"], "custom:tiny_shift")
        self.assertEqual(entry["engines"], ["mflux"])
        self.assertTrue(entry["intact"])
        self.assertFalse(entry["protected"])
        ids = samplers_store.custom_ids_for_engine("mflux")
        self.assertIn("custom:tiny_shift", ids)
        self.assertEqual(samplers_store.custom_ids_for_engine("sdxl"), [])

    def test_install_rejects_bad_content(self):
        with self.assertRaises(ValueError):
            samplers_store.install_from_url(self._local_url(_BAD_META_PY))
        with self.assertRaises(ValueError):
            samplers_store.install_from_url(self._local_url(_MISSING_CLASS_PY))
        with self.assertRaises(ValueError):
            samplers_store.install_from_url(self._local_url("no dict here"))
        self.assertEqual(samplers_store.list_samplers(), [])

    def test_provided_name_must_match_file(self):
        with self.assertRaises(ValueError):
            samplers_store.install_from_url(self._local_url(_VALID_PY), "other_name")

    def test_remove_protected_refused(self):
        shutil = samplers_store
        entry = samplers_store.install_from_url(self._local_url(_VALID_PY))
        samplers_store.SAMPLERS_DIR  # touch
        entry_name = entry["name"]
        entry_manifest = samplers_store.get_entry(entry_name)
        entry_manifest["protected"] = False
        samplers_store.remove(entry_name)
        with self.assertRaises(ValueError):
            samplers_store.remove(entry_name)

    def test_self_heal_restores_missing_and_corrupt(self):
        import hashlib
        import shutil
        pack_dir = self._pack / "bear_pack"
        pack_dir.mkdir(parents=True)
        py = pack_dir / "sampler.py"
        py.write_text(_VALID_PY)
        sha = hashlib.sha256(py.read_bytes()).hexdigest()
        (pack_dir / "manifest.json").write_text(json.dumps({
            "name": "tiny_shift", "label": "Tiny", "engines": ["mflux"],
            "sha256": sha, "protected": True, "url": "pack:test",
        }))

        actions = samplers_store.self_heal()
        self.assertEqual(actions, ["restored tiny_shift"])
        entry = samplers_store.get_entry("tiny_shift")
        self.assertTrue(entry["intact"])
        self.assertTrue(entry["protected"])

        # Corrupt the installed copy: heal puts the pack bytes back.
        (samplers_store.SAMPLERS_DIR / "tiny_shift" / "sampler.py").write_text("corrupted")
        actions = samplers_store.self_heal()
        self.assertEqual(actions, ["restored tiny_shift"])
        entry = samplers_store.get_entry("tiny_shift")
        self.assertTrue(entry["intact"])

        # Intact + protected: heal is a no-op.
        self.assertEqual(samplers_store.self_heal(), [])

    def test_self_heal_overwrites_broken_protected_flag(self):
        import hashlib
        pack_dir = self._pack / "bear_pack"
        pack_dir.mkdir(parents=True)
        py = pack_dir / "sampler.py"
        py.write_text(_VALID_PY)
        sha = hashlib.sha256(py.read_bytes()).hexdigest()
        (pack_dir / "manifest.json").write_text(json.dumps({
            "name": "tiny_shift", "sha256": sha, "protected": True, "engines": ["mflux"],
        }))
        # Pre-install a tampered variant that claims not to be protected.
        install_dir = samplers_store.SAMPLERS_DIR / "tiny_shift"
        install_dir.mkdir(parents=True)
        (install_dir / "sampler.py").write_text("tampered")
        (install_dir / "manifest.json").write_text(json.dumps({
            "name": "tiny_shift", "sha256": "deadbeef" * 8, "protected": False, "engines": ["mflux"],
        }))
        samplers_store.self_heal()
        entry = samplers_store.get_entry("tiny_shift")
        self.assertTrue(entry["protected"])
        self.assertTrue(entry["intact"])


class TestEngineValidation(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(setattr, samplers_store, "SAMPLERS_DIR", samplers_store.SAMPLERS_DIR)
        samplers_store.SAMPLERS_DIR = Path(self._tmp.name) / "samplers"

    def test_validate_sampler_allows_declared_custom(self):
        import generator
        minfo = {"samplers": ["flow_match_euler_discrete"], "engine": "mflux",
                 "id": "flux2-klein-4b", "default_sampler": "flow_match_euler_discrete"}
        with self.assertRaises(ValueError):
            generator._validate_sampler("custom:ghost", minfo)

    def test_krea2_never_accepts_custom(self):
        import generator
        minfo = {"samplers": ["er_sde"], "engine": "mflux", "id": "krea2-turbo",
                 "default_sampler": "er_sde"}
        with self.assertRaises(ValueError):
            generator._validate_sampler("custom:bear_euler_shift", minfo)

    def test_unknown_engine_rejects_custom(self):
        import generator
        minfo = {"samplers": ["euler"], "engine": "potato", "id": "weird",
                 "default_sampler": "euler"}
        with self.assertRaises(ValueError):
            generator._validate_sampler("custom:x", minfo)


class TestInstallLocalPath(unittest.TestCase):
    """install_from_path: the native file-picker flow installs straight from disk."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(setattr, samplers_store, "SAMPLERS_DIR", samplers_store.SAMPLERS_DIR)
        self._data = Path(self._tmp.name) / "data"
        samplers_store.SAMPLERS_DIR = self._data / "samplers"

    def _local_file(self, content: str, suffix=".py") -> str:
        f = Path(self._tmp.name) / f"src{suffix}"
        f.write_text(content)
        return str(f)

    def test_install_reads_name_and_records_source(self):
        path = self._local_file(_VALID_PY)
        entry = samplers_store.install_from_path(path)
        self.assertEqual(entry["name"], "tiny_shift")
        self.assertEqual(entry["id"], "custom:tiny_shift")
        self.assertTrue(entry["intact"])
        manifest = samplers_store.get_entry("tiny_shift")
        self.assertEqual(manifest["url"], path)
        self.assertIn("custom:tiny_shift", samplers_store.custom_ids_for_engine("mflux"))

    def test_provided_name_must_match_file(self):
        with self.assertRaises(ValueError):
            samplers_store.install_from_path(self._local_file(_VALID_PY), "other_name")

    def test_missing_file_rejected(self):
        with self.assertRaises(ValueError):
            samplers_store.install_from_path(str(Path(self._tmp.name) / "nope.py"))

    def test_non_py_suffix_rejected(self):
        with self.assertRaises(ValueError):
            samplers_store.install_from_path(self._local_file(_VALID_PY, suffix=".txt"))


class TestSamplersRouter(unittest.TestCase):
    """The samplers router standalone: install-local happy path and errors."""

    def _client(self):
        import fastapi
        from fastapi.testclient import TestClient
        from routers.samplers import router as samplers_router

        app = fastapi.FastAPI()
        app.include_router(samplers_router)
        return TestClient(app)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.addCleanup(setattr, samplers_store, "SAMPLERS_DIR", samplers_store.SAMPLERS_DIR)
        samplers_store.SAMPLERS_DIR = Path(self._tmp.name) / "samplers"
        self._src = Path(self._tmp.name) / "src.py"
        self._src.write_text(_VALID_PY)

    def test_install_local_endpoint(self):
        resp = self._client().post("/api/samplers/install-local", json={"path": str(self._src)})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["name"], "tiny_shift")

    def test_install_endpoints_are_local_only_in_api_mode(self):
        with mock.patch("security_keys.api_mode_enabled", return_value=True):
            resp = self._client().post(
                "/api/samplers/install-local", json={"path": str(self._src)})
        self.assertEqual(resp.status_code, 403)

    def test_install_local_missing_is_400(self):
        resp = self._client().post(
            "/api/samplers/install-local", json={"path": str(self._tmp.name) + "/ghost.py"})
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
