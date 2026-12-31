#!/usr/bin/env bash
# Export the filtered public source tree and push it.
#
# WHY THIS IS A SCRIPT AND NOT A SHELL HISTORY
# The public repo is a filtered copy of the private one, and the exclusion list has
# only ever lived in someone's terminal. That is how 0.3.4 nearly published
# data/lora_files (425 MB) and data/hf_token.txt -- a real credential -- into a
# public repository. One forgotten line, or one typo, and it ships. The list
# belongs in version control where it is reviewable.
#
# WHAT IS EXCLUDED, AND WHY
#   docs/ only keeps VirtualBox.md, docs/screenshots/, docs/MOSS_Pipe/ and
#   docs/model-arena/ — everything else there is internal (decision 2026-10-20).
#   backend/test_*.py and the bare root dev scripts are dev tools, not product.
#   The PRIVATE_FILES list below (and CONTRIBUTING.md "Private/dev files never
#   ship") is the standing rule: new internal files go there, and the export
#   FAILS rather than quietly shipping one of them.
#
#   docs/ENGINEERING.md        internal measurements and incident history
#   docs/HANDOFF.md            names this machine's paths; operational only
#   design-system/...MASTER.md design source of truth, not needed by readers
#   backend/civitai_browse.py.bak  dead backup of a deleted module
#   backend/scripts/repeatability_test.py  private benchmarking harness
#   musehandoff.MD            review handoff for another model; not project docs
#   exofreehandoff.md         next-model handoff; not project docs
#
# WHAT IS DELIBERATELY KEPT
#   packaging/vendor/mflux-src vendored upstream, needed to audit a path claim
#   packaging/shell/main.swift the launcher is the interesting part of the build
#
# NOTE: backend/test_*.py, packaging/tests, and dev tools are excluded from the
# public release (internal development only).
#
# USAGE
#   ./export_public.sh              build the tree and print the diff stat
#   ./export_public.sh --push       also commit, force-push upstream, print the SHA
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
BRANCH="$(git -C "$REPO" rev-parse --abbrev-ref HEAD)"

WORK="${TMPDIR:-/tmp}/diffusionbear-public-export"
EXCLUDES=(
  "docs/ENGINEERING.md"
  "docs/HANDOFF.md"
  "musehandoff.MD"
  "exofreehandoff.md"
  "design-system/diffusionbear/MASTER.md"
  "design-system"
  "backend/civitai_browse.py.bak"
  "backend/scripts"
  "docs/TAKEOVER_AND_REVIEW_2026-10-15.md"
  "docs/code-review-OPUS_gemini.md"
  "docs/PRIVATE"
  "docs/marketing"
  "docs/seo"
  "docs/superpowers"
  "docs/prospective"
  "docs/screenshots/0.3.9"
  "docs/screenshots/0.4.0"
  "docs/Comparaison040"
  "docs/fibo2_integration_blueprint.md"
  "docs/DEEKSEEK_review_042.md"
  "docs/FIBO"
  "docs/MOSS_Pipe"
  "docs/benchmark.html"
  "docs/screenshots/Youtube_Cover.png"
  "fibo2_readme_updated.md"
  "FROMTEST"
  "docs/moss-text-encoder-mlx.md"
  "docs/Memory_Architecture.md"
  "docs/screenshots/main-page.png"
  "screenshot"
  "VirtualBox.md"
  "ARENA_RESULTS_SUMMARY.md"
  "KREA2_4_vs_8_STEP_COMPARISON.md"
  "arena_comparison.html"
  "arena_report.html"
  "readme.txt"
  "NightShift.md"
  "BattlePlan.md"
  "scripts"
  # Private root files: handoffs, benchmarks and quant sweeps are internal
  # dev tools and never ship (decision 2026-10-20).
  "IMPLEMENTATION_SUMMARY.md"
  "Memory_Architecture.md"
  "benchmark_phase1.py"
  "benchmark_results_phase1.json"
  "generate_comparison_report.py"
  "generate_report.py"
  "quantization_sweep.py"
  "quantization_sweep_results.json"
  "test_flux2.py"
  "test_krea2.py"
  "test_kvcache.py"
  "packaging/tests"
  "site/tools/test_seo_check.py"
  "mcp-server/tests"
  "mcp-server/e2e_mcp_test.py"
  "comparison_optimized"
  "tools"
  "frontend/tools/size-selector-render.mjs"
  "frontend/tools/run-size-selector-render.mjs"
  "SEOGEO_STRAT.md"
  "LABX_SEO.md"
  "fibo2_readme_full.md"
  "moss_readme_updated.md"
  "portage"
  "session-*.md"
  "site"
  "AGENTS.md"
  "tasks"
  "docs/HANDOFF-2026-11-19-dreamlite-anima-controlnet.md"
  "docs/HANDOFF-2026-12-30-night-shift-v057.md"
  "mcp-server/test_security_save_root.py"
  ".agents"
  "docs/veille"
  "docs/GDRIVE_MIGRATION.md"
  "docs/gdrive_asset_manifest.jsonl"
  "docs/benchmarks"
  "docs/ideogram4"
  # Maintainer-only HF model-card sync tooling and unpublished card drafts.
  "hf_modelcards"
  # Keep open-source kit docs/templates private (do not publish upstream).
  "ARCHITECTURE.md"
  "CONTRIBUTING.md"
  ".github/ISSUE_TEMPLATE"
  ".github/PULL_REQUEST_TEMPLATE.md"
  "docs/HANDOFF-2026-12-20-ideogram-magic-prompt-and-056.md"
)

say() { printf '\033[1m==> %s\033[0m\n' "$1"; }

# What counts as "a local path", DERIVED at run time rather than written down.
#
# Hardcoding the build machine's volume and username here meant this file could not
# be published without republishing them -- the exact leak that shipped in 0.3.4
# and that had to be scrubbed from main.swift and a test canary. So the defaults
# are computed: the volume the repo lives on, and the current home directory. The
# volume, not the repo path, because naming only the repo missed the sibling store
# path that also shipped.
#
# Override both to audit a different machine:
#   REPO_LEAK_PATH=/Volumes/Other HOME_LEAK_PATH=/Users/someone ./export_public.sh
_repo_volume="$(cd "$REPO/../.." 2>/dev/null && pwd -P || echo "")"
REPO_LEAK_PATH="${REPO_LEAK_PATH:-$_repo_volume}"
HOME_LEAK_PATH="${HOME_LEAK_PATH:-$HOME}"

say "cleaning $WORK"
rm -rf "$WORK"
mkdir -p "$WORK"

say "exporting $BRANCH"
# git archive, not cp: it carries committed content only, so an untracked
# credential or scratch file cannot leak in even if it sits in the worktree.
git -C "$REPO" archive "$BRANCH" | tar -x -C "$WORK"

say "applying the exclusion list"
for rel in "${EXCLUDES[@]}"; do
  # compgen -G expands globs against $WORK; a quoted [ -e "$WORK/$rel" ] never
  # does, which silently left glob entries (e.g. session-*.md) in the export.
  found=0
  while IFS= read -r m; do
    [ -n "$m" ] || continue
    rm -rf "$WORK/$m"
    echo "    excluded $m"
    found=1
  done < <(cd "$WORK" && compgen -G "$rel" || true)
  [ "$found" -eq 1 ] || echo "    NOTE: $rel does not exist (renamed or removed?)"
done
rmdir "$WORK/design-system/diffusionbear" "$WORK/design-system" 2>/dev/null || true

say "restoring user-facing converter scripts"
# backend/scripts as a whole is internal tooling, but these two converters are
# user-facing setup tools for gated Ideogram checkpoints and packaging/build_app.sh
# copies them into the app. Restore only those committed files after the broad
# scripts exclusion.
git -C "$REPO" archive "$BRANCH" \
  backend/scripts/convert_ideogram_q4.py \
  backend/scripts/convert_ideogram46_magic_prompt.py \
  | tar -x -C "$WORK"

say "stripping internal test files and quant test artifacts"
rm -f "$WORK"/backend/test_*.py "$WORK"/backend/test*.py "$WORK"/backend/conftest.py
rm -f "$WORK"/quant_test_*.png
rm -f "$WORK"/docs/screenshots/0.4.0/screencapture-*.png

# Audited public-safe test suite: zero local paths, zero secrets, runs on
# Linux CI and gives external contributors a real safety net.
PUBLIC_SAFE_TESTS=(
  "backend/test_repo_security.py"
  "backend/test_samplers_store.py"
  "backend/test_sdxl_convert.py"
  "backend/test_sdxl_convert_native.py"
  "backend/test_model_families.py"
  "backend/test_i18n.py"
  "backend/test_engine_panel_smoke.py"
  "backend/test_ideogram_family.py"
  "backend/test_usvg_integration.py"
)
say "restoring public-safe test suite (${#PUBLIC_SAFE_TESTS[@]} modules)"
git -C "$REPO" archive "$BRANCH" "${PUBLIC_SAFE_TESTS[@]}" | tar -x -C "$WORK"

_is_public_safe_test() {
  local rel="${1#./}"
  for allowed in "${PUBLIC_SAFE_TESTS[@]}"; do
    [ "$rel" = "$allowed" ] && return 0
  done
  return 1
}

# ---------------------------------------------------------------------------
# PRIVATE-FILE RULE (decision 2026-10-20)
# These paths are internal to the DEV repo. The export must not merely delete
# them quietly: if any of them still exists after the exclusion list ran, the
# export FAILS. Adding a path to EXCLUDES removes it; a file that is renamed or
# reintroduced lands here as a loud failure, not a silent publish.
# ---------------------------------------------------------------------------
PRIVATE_FILES=(
  "hf_modelcards"
  "ARCHITECTURE.md"
  "CONTRIBUTING.md"
  ".github/ISSUE_TEMPLATE"
  ".github/PULL_REQUEST_TEMPLATE.md"
  "docs/HANDOFF-2026-12-20-ideogram-magic-prompt-and-056.md"
  "backend/test_auto_bind_model.py"
  "backend/test_theme_css.py"
  "backend/test_wired_budget.py"
  "docs/ENGINEERING.md"
  "docs/HANDOFF.md"
  "docs/moss-text-encoder-mlx.md"
  "docs/Memory_Architecture.md"
  "docs/TAKEOVER_AND_REVIEW_2026-10-15.md"
  "docs/code-review-OPUS_gemini.md"
  "docs/PRIVATE"
  "docs/marketing"
  "docs/seo"
  "design-system/diffusionbear/MASTER.md"
  "musehandoff.MD"
  "exofreehandoff.md"
  "IMPLEMENTATION_SUMMARY.md"
  "Memory_Architecture.md"
  "NightShift.md"
  "BattlePlan.md"
  "benchmark_phase1.py"
  "benchmark_results_phase1.json"
  "generate_comparison_report.py"
  "generate_report.py"
  "quantization_sweep.py"
  "quantization_sweep_results.json"
  "test_flux2.py"
  "test_krea2.py"
  "test_kvcache.py"
  "ARENA_RESULTS_SUMMARY.md"
  "KREA2_4_vs_8_STEP_COMPARISON.md"
  "arena_comparison.html"
  "arena_report.html"
  "readme.txt"
  "VirtualBox.md"
  "docs/Comparaison040"
  "docs/FIBO"
  "docs/MOSS_Pipe"
  "docs/benchmark.html"
  "docs/screenshots/Youtube_Cover.png"
  "fibo2_readme_updated.md"
  "docs/fibo2_integration_blueprint.md"
  "docs/DEEKSEEK_review_042.md"
  "FROMTEST"
  "SEOGEO_STRAT.md"
  "LABX_SEO.md"
  "fibo2_readme_full.md"
  "moss_readme_updated.md"
  "portage"
  "docs/GDRIVE_MIGRATION.md"
  "docs/gdrive_asset_manifest.jsonl"
  "docs/benchmarks"
  "docs/ideogram4"
  ".agents"
)
LEAKS=0
say "enforcing the private-file rule"
while IFS= read -r -d '' f; do
  rel="${f#"$WORK"/}"
  if _is_public_safe_test "$rel"; then
    continue
  fi
  echo "    PRIVATE LEAK: $rel"
  LEAKS=1
done < <(
  cd "$WORK" && find . -type d \( -name 'superpowers' -o -name 'prospective' \) -prune -o \
    -type f \( \
      -name 'test_*.py' -path './backend/*' -o \
      -path './backend/conftest.py' -o \
      -name 'quant_test_*.png' -o \
      \( -name 'civitai_browse.py.bak' -path './backend/*' \) -o \
      \( -name '*.bak' -path './backend/*' \) \
    \) -print0 2>/dev/null
)
for rel in "${PRIVATE_FILES[@]}"; do
  if [ -e "$WORK/$rel" ]; then
    echo "    PRIVATE LEAK: $rel"
    LEAKS=1
  fi
done
for d in PRIVATE superpowers prospective; do
  if [ -e "$WORK/docs/$d" ]; then
    echo "    PRIVATE LEAK: docs/$d"
    LEAKS=1
  fi
done
if [ "$LEAKS" -ne 0 ]; then
  say "EXPORT REFUSED -- private files present in the export"
  exit 1
fi

# ---------------------------------------------------------------------------
# Audit the exported tree before it can be published. Cheap, and the failure it
# prevents is unrecoverable once a credential reaches a public repo's history.
# ---------------------------------------------------------------------------
say "auditing the export"
fail=0
if [ -z "$REPO_LEAK_PATH" ] || [ -z "$HOME_LEAK_PATH" ]; then
  echo "  could not derive the local-path patterns; refusing to audit" >&2
  exit 1
fi

# This machine's own paths, by name. Deliberately NOT a bare '/Volumes/' or
# '/Users/' search: the launcher legitimately does hasPrefix("/Volumes/"), build_app.sh
# documents the /Volumes/... case in prose, an upstream mflux docstring shows
# /Volumes/flux2-klein-9b-experiments, and a test fixture uses /Users/alice. A gate
# that flags those trains you to ignore it. What actually leaked was THIS machine's
# identifiers, so those are what is forbidden.
# No self-exclusion is needed any more: the patterns are derived at run time, so
# this script contains no literal path to trip over. An earlier version spelled them
# out and had to exclude itself, which is how the exception became a hole.
# Symlinks are not publishable: a tracked link can point outside the export
# (local path disclosure) and evades the content audits below, because
# grep -r does not follow symlinks encountered during recursion.
if find "$WORK" -type l -print -quit | grep -q .; then
  echo "    SYMLINKS in export (not publishable):" >&2
  find "$WORK" -type l | sed "s|$WORK/|      |" >&2
  fail=1
fi

# -a (not -I, and lowercase: capital -A takes a numeric argument and makes
# grep abort, which "|| true" would silently swallow -- disabling this audit).
leaks=$(grep -rla --exclude-dir=.git \
        -e "$REPO_LEAK_PATH" -e "$HOME_LEAK_PATH" "$WORK" 2>/dev/null || true)
if [ -n "$leaks" ]; then
  echo "    these files name a local path and must not be published:" >&2
  echo "$leaks" | sed "s|$WORK/|      |" >&2
  fail=1
fi

# Credentials, by CONTENT signature rather than by filename. Grepping for
# "hf_token" flags every module that legitimately constructs DATA_DIR/hf_token.txt
# -- which is most of hf_service.py, and a gate that cries wolf gets ignored. A
# Hugging Face token is hf_ followed by 30+ alphanumerics; zero tracked files
# contain that today, which is what makes it safe to fail on.
creds=$(grep -rlEa --exclude-dir=.git -e 'hf_[A-Za-z0-9]{30,}' -e '-----BEGIN [A-Z ]*PRIVATE KEY-----' \
        "$WORK" 2>/dev/null || true)
if [ -n "$creds" ]; then
  echo "    POSSIBLE CREDENTIALS in:" >&2
  echo "$creds" | sed "s|$WORK/|      |" >&2
  fail=1
fi

# Weights. git archive only carries tracked files, so the 15 GB under
# backend/data cannot appear here -- but the tripwire is worth keeping, because the
# day someone git-adds a model the gate should notice rather than notice nothing.
# packaging/vendor/mflux-src legitimately contains one 580 KB positional-embedding
# table that mflux imports; anything larger is a mistake.
weights=$(find "$WORK" \( -name '*.ckpt' -o -name '*.gguf' -o -name '*.npz' \) -type f 2>/dev/null || true)
if [ -n "$weights" ]; then
  echo "    checkpoint files present:" >&2
  echo "$weights" | sed "s|$WORK/|      |" >&2
  fail=1
fi
big=$(find "$WORK" -type f -size +10M -not -path '*/vendor/mflux-src/*' 2>/dev/null || true)
if [ -n "$big" ]; then
  echo "    file(s) over 10 MB outside vendored upstream:" >&2
  echo "$big" | sed "s|$WORK/|      |" >&2
  fail=1
fi

if [ -d "$WORK/backend/data" ]; then
  echo "    backend/data is present; the store must never be exported" >&2
  fail=1
fi

# Test files: only the explicit PUBLIC_SAFE_TESTS allowlist may ship.
unexpected_tests=""
while IFS= read -r tf; do
  [ -z "$tf" ] && continue
  rel="${tf#"$WORK"/}"
  case "$rel" in
    packaging/vendor/mflux-src/tests/*) continue ;;
  esac
  if ! _is_public_safe_test "$rel"; then
    unexpected_tests="${unexpected_tests}${rel}"$'\n'
  fi
done < <(find "$WORK" -name 'test*.py' -o -name '*_test.py' -o -name '*_test.sh' 2>/dev/null || true)
if [ -n "$unexpected_tests" ]; then
  echo "    unexpected test files present in public export:" >&2
  printf '%s' "$unexpected_tests" | sed 's/^/      /' >&2
  fail=1
fi

if [ "$fail" != "0" ]; then
  echo "EXPORT REFUSED -- fix the above before publishing" >&2
  exit 1
fi
echo "    clean: no local paths, no credential signatures, no weights, no store"

say "result"
echo "    files: $(find "$WORK" -type f | wc -l | tr -d ' ')"
echo "    tree:  $WORK"

if [ "${1:-}" != "--push" ]; then
  echo
  echo "Review it, then:  $0 --push"
  exit 0
fi

cd "$WORK"
git init -q .

# A fresh `git init` has no remotes, and `upstream` is configured only in the
# private repo's local config -- so this push used to die here with
# "'upstream' does not appear to be a git repository". Take the URL from that
# config instead of spelling it out a second time, and refuse loudly if it is
# missing rather than pushing somewhere unintended.
UPSTREAM_URL="${UPSTREAM_URL:-$(git -C "$REPO" remote get-url upstream 2>/dev/null || true)}"
if [ -z "$UPSTREAM_URL" ]; then
  echo "    no 'upstream' remote in $REPO; set UPSTREAM_URL" >&2
  exit 1
fi
git remote add upstream "$UPSTREAM_URL"

_MAIN_GIT_COMMON="$(cd "$(git -C "$REPO" rev-parse --git-common-dir 2>/dev/null || echo "$REPO/.git")/.." && pwd)"
if [ ! -f "$WORK/.gitleaksignore" ] && [ -f "$_MAIN_GIT_COMMON/.gitleaksignore" ]; then
  cp "$_MAIN_GIT_COMMON/.gitleaksignore" "$WORK/.gitleaksignore"
fi
git add -A
if [ -f packaging/ALL_SHA256SUMS ]; then
  git add -f packaging/ALL_SHA256SUMS
fi
# Ensure every local image referenced in public Markdown docs (README.md,
# USER_GUIDE.md, RELEASE_NOTES.md) is force-staged even when .gitignore ignores
# docs/screenshots/** or docs/showcase/**.
while IFS= read -r doc_img; do
  [ -z "$doc_img" ] && continue
  if [ ! -f "$WORK/$doc_img" ]; then
    echo "    ERROR: missing doc-referenced image in export: $doc_img" >&2
    exit 1
  fi
  git add -f "$doc_img"
  if ! git ls-files --cached --error-unmatch "$doc_img" >/dev/null 2>&1; then
    echo "    ERROR: failed to stage doc image: $doc_img" >&2
    exit 1
  fi
done < <(python3 -c '
import re
from pathlib import Path
seen = []
for doc in ("README.md", "USER_GUIDE.md", "RELEASE_NOTES.md"):
    p = Path(doc)
    if not p.exists():
        continue
    txt = p.read_text(encoding="utf-8")
    for m in re.finditer(r"(?:src=\"([^\"]+)\"|!\[[^\]]*\]\(([^)]+)\))", txt):
        u = (m.group(1) or m.group(2)).split("#", 1)[0].split("?", 1)[0]
        if u and not u.startswith(("http://", "https://")) and u not in seen:
            seen.append(u)
for u in seen:
    print(u)
')
if git diff --cached --quiet; then
  echo "    nothing to publish"
  exit 0
fi
git -c user.name="${GIT_NAME:-Ouinche}" -c user.email="${GIT_EMAIL:-ouinche@ouinche.com}" \
    commit -q -m "${COMMIT_MESSAGE:-Update public source}"

echo
echo "About to force-push $(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo HEAD) to upstream/main."
echo "The public history has different hashes than the private one by design, so this"
echo "rewrites the public branch. Re-run with no argument to inspect first."
if [ "${CONFIRM_PUSH:-0}" != "1" ]; then
  echo
  echo "Set CONFIRM_PUSH=1 to actually push."
  exit 0
fi
# A fresh `git init` keeps every object loose, and shipping ~1100 of them in one
# request fails with "RPC failed; HTTP 400" however small the resulting pack is.
# Pack first, and give that single request a bigger buffer.
git repack -a -d -q
git -c http.postBuffer=524288000 push --force upstream HEAD:main
echo "pushed $(git rev-parse --short HEAD)"