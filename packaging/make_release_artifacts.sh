#!/bin/bash
# Build and verify the distributable zip + dmg from a finished bundle.
# Usage: packaging/make_release_artifacts.sh [app] [outdir]
#   app     default packaging/dist/DiffusionBear.app (output of build_app.sh)
#   outdir  default packaging/release
# Every artifact is checked the way a user receives it: extracted/mounted, then
# quarantined + `xattr -cr` + signature verification (packaging/quarantine_rehearsal.sh).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
APP="$(cd "$(dirname "${1:-$HERE/dist/DiffusionBear.app}")" && pwd)/$(basename "${1:-$HERE/dist/DiffusionBear.app}")"
OUT="${2:-$HERE/release}"
[ -d "$APP" ] || { echo "no bundle at $APP -- run packaging/build_app.sh first" >&2; exit 1; }
VER=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$APP/Contents/Info.plist")
NAME="DiffusionBear-$VER-arm64"
say() { printf '\n\033[1m==>\033[0m %s\n' "$*"; }
fail() { echo "release artifacts FAILED: $*" >&2; exit 1; }
WORK="$(mktemp -d "${TMPDIR:-/tmp}/db-release.XXXXXX")"
MNT=""
cleanup() { [ -n "$MNT" ] && hdiutil detach -quiet "$MNT" 2>/dev/null || true; rm -rf "$WORK"; }
trap cleanup EXIT

say "checking the source bundle ($VER)"
codesign --verify --deep --strict "$APP" || fail "source bundle signature invalid"
ro=$(find "$APP" ! -type l ! -perm -u+w | head -5)
[ -z "$ro" ] || fail "read-only files in bundle (xattr -cr would fail): $ro"
mkdir -p "$OUT"
rm -f "$OUT/$NAME.zip" "$OUT/$NAME.dmg" "$OUT/SHA256SUMS-$VER.txt"

say "zip"
ditto -c -k --sequesterRsrc --keepParent "$APP" "$OUT/$NAME.zip"
mkdir "$WORK/zip"
ditto -x -k "$OUT/$NAME.zip" "$WORK/zip"
diff -rq "$APP" "$WORK/zip/DiffusionBear.app" >/dev/null || fail "zip content differs from the bundle"
"$HERE/quarantine_rehearsal.sh" "$WORK/zip/DiffusionBear.app" | sed 's/^/  /' || fail "zip: first-launch rehearsal"

say "dmg"
mkdir "$WORK/dmgsrc"
ditto "$APP" "$WORK/dmgsrc/DiffusionBear.app"
ln -s /Applications "$WORK/dmgsrc/Applications"
hdiutil create -quiet -volname "DiffusionBear $VER" -srcfolder "$WORK/dmgsrc" \
  -fs HFS+ -format UDZO -ov "$OUT/$NAME.dmg"
rm -rf "$WORK/dmgsrc"
hdiutil verify -quiet "$OUT/$NAME.dmg" || fail "hdiutil verify"
MNT="$WORK/mnt"; mkdir "$MNT"
hdiutil attach -quiet -readonly -nobrowse -mountpoint "$MNT" "$OUT/$NAME.dmg"
codesign --verify --deep --strict "$MNT/DiffusionBear.app" || fail "dmg: signature invalid"
mkdir "$WORK/dmgcopy"
ditto "$MNT/DiffusionBear.app" "$WORK/dmgcopy/DiffusionBear.app"
hdiutil detach -quiet "$MNT"; MNT=""
"$HERE/quarantine_rehearsal.sh" "$WORK/dmgcopy/DiffusionBear.app" | sed 's/^/  /' || fail "dmg: first-launch rehearsal"

say "checksums"
( cd "$OUT" && shasum -a 256 "$NAME.zip" "$NAME.dmg" > "SHA256SUMS-$VER.txt" && cat "SHA256SUMS-$VER.txt" )
ls -l "$OUT/$NAME.zip" "$OUT/$NAME.dmg" | awk '{print "  " $5 "  " $NF}'
