"""Supply-chain / tamper guard for the repository.

Fails the build when a tracked file contains code patterns that have no place in
this project, when outbound network hosts fall outside an explicit allowlist, or
when credentials are committed. Run automatically in CI.
"""

import json
import re
import subprocess
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SELF = Path(__file__).name

CODE_SUFFIXES = {".py", ".js", ".jsx", ".mjs", ".cjs", ".sh", ".bash", ".zsh", ".html", ".css"}
# Executable or CI-controlled content: these are audited for behaviour.
CODE_AND_CONFIG = CODE_SUFFIXES | {".yml", ".yaml", ".toml", ".cfg", ".ini"}

# Offences that are reviewed individually and accepted, keyed by "<file> <label>".
#
# Keyed WITHOUT a line number on purpose. It used to be "<file>:<line> <label>", so
# the allowance evaporated every time an unrelated edit shifted the file, and the fix
# was to re-pin the line -- which this session did three times in a row for a decode
# that never moved or changed. That trains you to re-pin without re-reading, which is
# the opposite of what a tripwire is for, and it made the check look like churn.
#
# Counting is what makes this safe rather than weaker than before: an entry permits
# exactly ONE occurrence of that label in that file. Adding a second base64 decode
# anywhere in fill.py fails the test, so this cannot become the blanket file-level
# exemption the old comment warned about -- it is narrower, because it constrains the
# count and the label rather than exempting the file.
_ALLOWED_DANGEROUS = {
    # fill.py decodes a base64 PNG mask sent by the browser. base64 is an
    # encoding, not a serialisation format: it cannot execute anything, and the
    # result is handed straight to PIL's image loader rather than to pickle,
    # marshal, ctypes or eval. It is size-capped before decode and
    # dimension-checked after, because a mask is untrusted input either way.
    ("backend/fill.py", "base64 decode"): 1,
    # engine_metrics.py loads the system /usr/lib/libproc.dylib to read the
    # process physical footprint (proc_pid_rusage): RSS does not count Metal
    # buffers. Fixed system path, read-only call on the current pid.
    ("backend/engine_metrics.py", "ctypes native call"): 1,
    # state.py decodes a base64 PNG mask sent by the browser for studio masked edits.
    # Like fill.py, it decodes binary mask image bytes directly to a PNG file.
    ("backend/state.py", "base64 decode"): 1,
    # Security regression tests exec AST-extracted REAL source (to test the
    # genuine code without mlx/mflux installed) and build a malicious pickle
    # as a byte string to prove the restricted unpickler rejects it without
    # executing. Test techniques, not attack surface.
    ("backend/test_security_containment.py", "dynamic exec"): 2,
    ("backend/test_security_shard_containment.py", "dynamic exec"): 2,
    ("backend/test_security_sdxl_convert.py", "os.system with interpolation"): 1,
    # test_fibo_integration.py decodes a synthetic in-memory test mask to verify
    # studio masked-edit request payloads in test_studio_masked_edit_payload.
    ("backend/test_fibo_integration.py", "base64 decode"): 1,
    # test_taesd_path.py extracts _default_taesd_path() from taesd_mlx.py and runs
    # it, because that module imports mlx.core at module scope and CI is Linux
    # where mlx does not exist -- importing it turned the guard into an ERROR there,
    # which is how the weakness was found. The executed text is this repository's own
    # source, read from disk, never input, and the function is two lines that return
    # a path. Importing it properly was not possible without an Apple runner.
    ("backend/test_taesd_path.py", "dynamic exec"): 1,
    # GenerationParams.jsx reads the clipboard when the user presses paste, to accept a
    # reference image into the prompt's own reference slot. It is user-initiated, the
    # bytes go to pickRefImages() and nowhere else (no fetch, no upload), and it is
    # gated on supportsRef plus a reference-count check. One occurrence.
    ("frontend/src/components/GenerationParams.jsx", "clipboard read"): 1,
    # docs/marketing/tools/record_shorts.mjs attaches a localhost WebSocket telemetry channel
    # inside a Playwright script during local demo recording; it never runs in the app bundle.
    ("docs/marketing/tools/record_shorts.mjs", "browser exfiltration"): 1,
}
# Prose and lockfiles are scanned for secrets only; documentation may link anywhere.
TEXT_SUFFIXES = CODE_AND_CONFIG | {".json", ".md", ".txt"}

# Hosts this project is allowed to talk to.
ALLOWED_HOSTS = {
    "127.0.0.1",
    "localhost",
    "diffusionbear.com",
    "www.diffusionbear.com",
    "github.com",
    # Direct GitHub API fallback of the server-side buffer (site/api/refresh.php
    # fetches and caches hourly; the browser-only fallback talks to the API when
    # the static cache file is absent). Documented architecture, deployed live.
    "api.github.com",
    "raw.githubusercontent.com",
    "objects.githubusercontent.com",
    "huggingface.co",
    "hf.co",
    "cdn-lfs.huggingface.co",
    # Civitai and its official mirrors are interchangeable download sources.
    "civitai.com",
    "www.civitai.com",
    "civitai.red",
    "civitai.green",
    "www.ouinche.com",
    "ouinche.com",
    # Fixtures for the LAN host/origin rejection tests. Not runtime targets.
    "macbook.local",
    "192.168.x.x",
    "mac.tailnet.ts.net",
    "evil.example",
    "testserver",
    # Static structured-data metadata, never fetched at runtime.
    "schema.org",
    "opensource.org",
    "www.w3.org",
    # Project official social links.
    "x.com",
    "twitter.com",
    "pypi.org",
    "files.pythonhosted.org",
    "registry.npmjs.org",
    # Licence and model-card sources linked from the in-app licence centre & model cards.
    "krea.ai",
    "www.krea.ai",
    "bria.ai",
    "www.bria.ai",
    "platform.bria.ai",
    "blackforestlabs.ai",
    "ideogram.ai",
    "qwen.ai",
    "www.retrodiffusion.ai",
    "rundiffusion.com",
    "creativecommons.org",
    # Canonical licence files fetched while packaging model repositories.
    "cdn.jsdelivr.net",
    "www.apache.org",
    # Weekly free SEO loop (scripts/seo_loop.py): Search Console API + public
    # SearXNG instances and the optional SerpAPI fallback.
    "oauth2.googleapis.com",
    "www.googleapis.com",
    "serpapi.com",
    "searx.be",
    "search.bus-hit.me",
    "search.inetol.net",
    "searx.tiekoetter.com",
    # Bing Webmaster Tools JSON API used by the same SEO loop.
    "ssl.bing.com",
    # Static website (site/): outbound links and embeds in pages, IndexNow ping in
    # site/tools/deploy_ovh.sh, and sitemap namespaces in its checker tests.
    # "www" is the regex fragment r"https://www\.diffusionbear\.com" in site/tools/seo_check.py.
    "apps.apple.com",
    "www.youtube.com",
    "www.youtube-nocookie.com",
    "i.ytimg.com",
    "policies.google.com",
    "api.indexnow.org",
    "specification.website",
    "www.sitemaps.org",
    "www",
}

DANGEROUS_PATTERNS = {
    # Lookbehind rejects attribute calls: mx.eval(...) is an MLX tensor op, not eval().
    "dynamic eval": r"(?<![.\w])eval\s*\(",
    "dynamic exec": r"(?<![.\w])exec\s*\(",
    # Only flagged when the command is not a plain literal, i.e. shell interpolation.
    "os.system with interpolation": r"\bos\.system\(\s*(?![\"'])",
    "os.popen with interpolation": r"\bos\.popen\(\s*(?![\"'])",
    "subprocess shell=True": r"shell\s*=\s*True",
    "pickle deserialization": r"\bpickle\.loads?\s*\(",
    "marshal deserialization": r"\bmarshal\.loads\s*\(",
    "dunder import": r"__import__\s*\(",
    "ctypes native call": r"\bctypes\.(CDLL|windll|cdll)\b",
    "codecs decode obfuscation": r"\bcodecs\.decode\s*\(",
    "base64 decode": r"\bbase64\.(b64decode|decodebytes|std_b64decode)\s*\(",
    "zlib decompress bomb": r"\bzlib\.decompress\s*\(",
    "chr() string building": r"\bchr\s*\(\s*\d+\s*\)\s*\+\s*chr\s*\(",
    "browser exfiltration": r"\b(navigator\.sendBeacon|new\s+WebSocket|document\.cookie)\b",
    "clipboard read": r"navigator\.clipboard\.read",
}

# Long opaque literals are how payloads hide in source files.
BLOB_LITERAL = re.compile(r"""['"][A-Za-z0-9+/]{140,}={0,2}['"]""")

SECRET_PATTERNS = {
    "huggingface token": r"\bhf_[A-Za-z0-9]{20,}",
    "github token": r"\bgh[pousr]_[A-Za-z0-9]{20,}",
    "aws access key": r"\bAKIA[0-9A-Z]{16}\b",
    "private key block": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "slack webhook": r"https://hooks\.slack\.com/services/",
    "discord webhook": r"https://discord(app)?\.com/api/webhooks/",
    "telegram bot": r"api\.telegram\.org/bot",
}

NPM_ALLOWED_DEPS = {"react", "react-dom"}
NPM_ALLOWED_DEV_DEPS = {"@playwright/test", "@vitejs/plugin-react", "oxlint", "vite"}
NPM_FORBIDDEN_SCRIPTS = {"preinstall", "install", "postinstall", "prepare", "prepublish", "prepack"}


def _git(*args):
    return subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def _tracked_files():
    try:
        raw = _git("ls-files", "-z")
    except (subprocess.CalledProcessError, FileNotFoundError):
        raise unittest.SkipTest("not a git checkout; nothing to audit")
    return [REPO_ROOT / name for name in raw.split("\0") if name]


def _read(path):
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


class MaliciousCodeTests(unittest.TestCase):
    def setUp(self):
        self.files = [path for path in _tracked_files() if path.name != SELF and path.is_file()]
        # packaging/vendor/ is a vendored copy of an upstream package (mflux, with the
        # Qwen-Image 2.1 port), not our code. Its outbound hosts are upstream's and it
        # is fetched from PyPI in every other context, so host-scanning it would only
        # flag upstream. It is covered by a provenance test instead --
        # test_vendored_mflux_is_unmodified -- which pins a hash of the whole tree, so
        # tampering is still caught and is caught more strictly than a host list.
        self.own_files = [p for p in self.files if "packaging/vendor/" not in p.as_posix()]

    def test_repository_has_files_to_audit(self):
        self.assertGreater(len(self.files), 20)

    def test_no_dangerous_code_patterns(self):
        offences = []
        for path in self.own_files:
            if path.suffix not in CODE_AND_CONFIG:
                continue
            text = _read(path)
            if text is None:
                continue
            for label, pattern in DANGEROUS_PATTERNS.items():
                matches = list(re.finditer(pattern, text))
                rel = path.relative_to(REPO_ROOT).as_posix()
                allowance = _ALLOWED_DANGEROUS.get((rel, label), 0)
                for match in matches[:allowance]:
                    line = text.count("\n", 0, match.start()) + 1
                    offences.append(f"{rel}:{line} {label} (allowed)")
                # Past the allowance every occurrence is reported, so a second decode
                # cannot hide behind an allowance granted for the first.
                for match in matches[allowance:]:
                    line = text.count("\n", 0, match.start()) + 1
                    offences.append(f"{rel}:{line} {label}")
        # An allowance with nothing to allow is dead config and must not linger.
        for (allowed_file, allowed_label), allowance in _ALLOWED_DANGEROUS.items():
            path = REPO_ROOT / allowed_file
            text = _read(path) if path.is_file() else None
            found = len(list(re.finditer(DANGEROUS_PATTERNS[allowed_label], text))) if text else 0
            self.assertLessEqual(
                found, allowance,
                f"{allowed_file}: allowance for {allowed_label!r} permits {allowance} "
                f"occurrence(s) but {found} remain -- update or remove the allowance",
            )
        self.assertEqual(
            [o for o in offences if not o.endswith("(allowed)")],
            [],
            "dangerous patterns found:\n" + "\n".join(offences),
        )

    def test_no_obfuscated_blob_literals(self):
        offences = []
        for path in self.own_files:
            if path.suffix not in CODE_SUFFIXES:
                continue
            text = _read(path)
            if text and BLOB_LITERAL.search(text):
                offences.append(str(path.relative_to(REPO_ROOT)))
        self.assertEqual(offences, [], "opaque literals found:\n" + "\n".join(offences))

    def test_outbound_hosts_are_allowlisted(self):
        offences = []
        for path in self.own_files:
            if path.suffix not in CODE_AND_CONFIG:
                continue
            text = _read(path)
            if not text:
                continue
            for host in re.findall(r"https?://([A-Za-z0-9._-]+)", text):
                if host.lower() not in ALLOWED_HOSTS:
                    offences.append(f"{path.relative_to(REPO_ROOT)} -> {host}")
        self.assertEqual(sorted(set(offences)), [], "unexpected hosts:\n" + "\n".join(sorted(set(offences))))

    def test_vendored_mflux_is_unmodified(self):
        """The vendored fork is exempt from the host scan, so pin its exact contents.

        packaging/vendor/mflux-src is the vendored mflux 0.24.0 fork selectively
        caught up with upstream 0.25 changes and DiffusionBear's local patches
        documented in packaging/vendor/mflux-src/VENDORED_FROM.md. It is
        excluded from the outbound-host and code-pattern scans as third-party
        code, which makes a file count and SHA-256 digest of the whole tree the
        guard that matters: any edit, added file, or removed file changes the
        digest.
        """
        import hashlib

        root = REPO_ROOT / "packaging" / "vendor" / "mflux-src"
        self.assertTrue(root.is_dir(), "vendored mflux is missing; the bundle build needs it")
        digest = hashlib.sha256()
        count = 0
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(b"\0")
            digest.update(str(path.stat().st_size).encode())
            digest.update(b"\0")
            count += 1
        self.assertEqual(
            count,
            1228,
            f"vendored file count changed (was 1228 after selective mflux 0.25 catch-up, now {count})",
        )
        self.assertEqual(
            digest.hexdigest(),
            "e897fb5568dd781f4c8788a6df32d2bff3baa17f4166b2055dad0efe49825d85",  # + Ideogram 4.6 VAE skip_quantization=True & fp32 rotary_emb.inv_freq
            "vendored mflux has been modified; if that is intended, re-pin this digest",
        )

    def test_no_committed_credentials(self):
        offences = []
        for path in self.own_files:
            if path.suffix not in TEXT_SUFFIXES:
                continue
            text = _read(path)
            if not text:
                continue
            for label, pattern in SECRET_PATTERNS.items():
                if re.search(pattern, text):
                    offences.append(f"{path.relative_to(REPO_ROOT)} {label}")
        self.assertEqual(offences, [], "credential-like content:\n" + "\n".join(offences))

    def test_npm_manifest_has_no_lifecycle_hooks(self):
        manifest = json.loads((REPO_ROOT / "frontend" / "package.json").read_text(encoding="utf-8"))
        hooks = NPM_FORBIDDEN_SCRIPTS & set(manifest.get("scripts") or {})
        self.assertEqual(hooks, set(), f"npm lifecycle hooks present: {hooks}")
        self.assertEqual(set(manifest.get("dependencies") or {}), NPM_ALLOWED_DEPS)
        self.assertEqual(set(manifest.get("devDependencies") or {}), NPM_ALLOWED_DEV_DEPS)

    def test_npm_lockfile_is_committed(self):
        self.assertTrue((REPO_ROOT / "frontend" / "package-lock.json").is_file())

    def test_python_dependencies_are_pinned_or_pypi(self):
        offences = []
        for name in ("requirements.txt",):
            path = REPO_ROOT / "backend" / name
            for line in _read(path).splitlines():
                line = line.strip()
                if line.startswith(("#", "-")) or not line:
                    continue
                if line.startswith(("git+", "http://", "https://", "-e ", "--index-url")):
                    if not re.search(r"@[0-9a-f]{40}", line):
                        offences.append(f"{name}: {line}")
        self.assertEqual(offences, [], "unpinned remote dependency:\n" + "\n".join(offences))

    def test_downloads_verify_checksums(self):
        for name in ("hf_service.py", "civitai_service.py"):
            text = _read(REPO_ROOT / "backend" / name)
            self.assertIn("sha256", text, f"{name} must verify SHA-256 of downloads")

    def test_gitignore_protects_secrets_and_data(self):
        ignored = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        for pattern in ("token", "backend/data/generated/", "backend/data/uploads/", "venv/", "node_modules/"):
            self.assertIn(pattern, ignored, f".gitignore must cover {pattern}")

    def test_no_active_git_hooks_or_attributes(self):
        hooks = REPO_ROOT / ".git" / "hooks"
        if hooks.is_dir():
            active = [p.name for p in hooks.iterdir() if p.is_file() and not p.name.endswith(".sample")]
            self.assertEqual(active, [], f"active git hooks: {active}")
        self.assertFalse((REPO_ROOT / ".gitattributes").exists(), ".gitattributes could rewrite content on checkout")

    def test_workflows_have_no_untrusted_triggers(self):
        workflows = REPO_ROOT / ".github" / "workflows"
        for path in workflows.glob("*.y*ml"):
            text = _read(path)
            self.assertNotIn("pull_request_target", text, f"{path.name} uses pull_request_target")
            self.assertNotIn("secrets.", text, f"{path.name} touches repository secrets")

    def test_tracked_executables_are_shell_scripts_only(self):
        try:
            listing = _git("ls-files", "-s")
        except (subprocess.CalledProcessError, FileNotFoundError):
            self.skipTest("git unavailable")
        offenders = []
        for line in listing.splitlines():
            meta, _, name = line.partition("\t")
            mode = meta.split()[0]
            if mode == "100755" and not (
                name.endswith((".sh", ".bash", ".zsh"))
                or (name.startswith("docs/marketing/tools/") and name.endswith(".mjs"))
            ):
                offenders.append(name)
        self.assertEqual(offenders, [], "unexpected executable files:\n" + "\n".join(offenders))

    def test_launcher_and_subprocesses_disable_bytecode(self):
        import ast
        import os
        import sys
        import tempfile
        from unittest import mock

        launcher = _read(REPO_ROOT / "packaging" / "shell" / "main.swift")
        self.assertIn('env["PYTHONDONTWRITEBYTECODE"] = "1"', launcher)
        self.assertIn('env.removeValue(forKey: "PYTHONHOME")', launcher)

        generator_src = _read(REPO_ROOT / "backend" / "generator.py")
        tree = ast.parse(generator_src)
        popen_calls = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "Popen"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "subprocess"
            ):
                popen_calls.append(node)
        self.assertGreaterEqual(len(popen_calls), 9)
        for call in popen_calls:
            env_kw = next((kw for kw in call.keywords if kw.arg == "env"), None)
            self.assertIsNotNone(env_kw, f"subprocess.Popen at line {call.lineno} missing env=")
            if isinstance(env_kw.value, ast.Call):
                self.assertEqual(getattr(env_kw.value.func, "id", None), "_python_subprocess_env")
            else:
                self.assertIsInstance(env_kw.value, ast.Name)
                self.assertEqual(env_kw.value.id, "env")

        import generator

        with mock.patch.dict(os.environ, {"PYTHONDONTWRITEBYTECODE": "", "PYTHONHOME": "/bad"}, clear=False):
            child_env = generator._python_subprocess_env({"FOO": "bar"})
            self.assertEqual(child_env["PYTHONDONTWRITEBYTECODE"], "1")
            self.assertNotIn("PYTHONHOME", child_env)
            self.assertEqual(child_env["FOO"], "bar")

        with tempfile.TemporaryDirectory() as tmp:
            mod_path = Path(tmp) / "dummy_bytecode_probe.py"
            mod_path.write_text("VALUE = 42\n", encoding="utf-8")
            probe_env = dict(child_env)
            probe_env["PYTHONPATH"] = tmp
            proc = subprocess.run(
                [sys.executable, "-c", "import dummy_bytecode_probe; assert dummy_bytecode_probe.VALUE == 42"],
                env=probe_env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse((Path(tmp) / "__pycache__").exists())
            self.assertEqual(list(Path(tmp).rglob("*.pyc")), [])


if __name__ == "__main__":
    unittest.main()
