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
DEV_ENTRY=""
cleanup() {
  if [ -n "$DEV_ENTRY" ]; then
    hdiutil detach -quiet "$DEV_ENTRY" 2>/dev/null || true
  elif [ -n "$MNT" ]; then
    hdiutil detach -quiet "$MNT" 2>/dev/null || true
  fi
  rm -rf "$WORK"
}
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
mkdir -p "$WORK/dmgsrc/.background"
ditto "$APP" "$WORK/dmgsrc/DiffusionBear.app"
ln -s /Applications "$WORK/dmgsrc/Applications"
cp "$HERE/dmg_background.png" "$WORK/dmgsrc/.background/background.png"

# Build a writable image first so Finder can persist the classic installer
# window layout in .DS_Store, then compress that styled image for distribution.
RW_DMG="$WORK/$NAME-rw.dmg"
# Style a uniquely named build volume so Finder cannot target another mounted
# installer with the release name; rename it only after the layout is saved.
BUILD_VOL="DB-$VER-$$"
hdiutil create -quiet -volname "$BUILD_VOL" -srcfolder "$WORK/dmgsrc" \
  -fs HFS+ -format UDRW -ov "$RW_DMG"
ATTACH_INFO="$(hdiutil attach -readwrite -plist "$RW_DMG" | /usr/bin/python3 -c 'import plistlib,sys; d=plistlib.loads(sys.stdin.buffer.read()); e=next((x for x in d.get("system-entities", []) if x.get("mount-point")), {}); print((e.get("dev-entry") or "") + "\t" + (e.get("mount-point") or ""))')"
DEV_ENTRY="${ATTACH_INFO%%$'\t'*}"
MNT="${ATTACH_INFO#*$'\t'}"
[ -n "$DEV_ENTRY" ] && [ -n "$MNT" ] && [ -d "$MNT" ] || fail "dmg: styled volume did not mount"
VOL_NAME="$(basename "$MNT")"
osascript <<EOF
tell application "Finder"
  repeat 20 times
    if exists disk "$VOL_NAME" then exit repeat
    delay 0.5
  end repeat
  tell disk "$VOL_NAME"
    open
    set current view of container window to icon view
    set toolbar visible of container window to false
    set statusbar visible of container window to false
    set bounds of container window to {100, 100, 700, 500}
    set viewOptions to the icon view options of container window
    set arrangement of viewOptions to not arranged
    set icon size of viewOptions to 128
    set background picture of viewOptions to file ".background:background.png"
    set position of item "DiffusionBear.app" of container window to {165, 190}
    set position of item "Applications" of container window to {435, 190}
    close
    open
    update without registering applications
    close
  end tell
end tell
EOF
sync
diskutil renameVolume "$MNT" "DiffusionBear $VER" >/dev/null
hdiutil detach -quiet "$DEV_ENTRY"; MNT=""; DEV_ENTRY=""
hdiutil convert -quiet "$RW_DMG" -format UDZO -o "$OUT/$NAME.dmg" -ov
rm -rf "$WORK/dmgsrc"
hdiutil verify -quiet "$OUT/$NAME.dmg" || fail "hdiutil verify"
MNT="$WORK/mnt"; mkdir "$MNT"
hdiutil attach -quiet -readonly -nobrowse -mountpoint "$MNT" "$OUT/$NAME.dmg"
[ -f "$MNT/.background/background.png" ] || fail "dmg: installer background missing"
[ -L "$MNT/Applications" ] || fail "dmg: Applications symlink missing"
codesign --verify --deep --strict "$MNT/DiffusionBear.app" || fail "dmg: signature invalid"
mkdir "$WORK/dmgcopy"
ditto "$MNT/DiffusionBear.app" "$WORK/dmgcopy/DiffusionBear.app"
hdiutil detach -quiet "$MNT"; MNT=""
"$HERE/quarantine_rehearsal.sh" "$WORK/dmgcopy/DiffusionBear.app" | sed 's/^/  /' || fail "dmg: first-launch rehearsal"

say "checksums"
( cd "$OUT" && shasum -a 256 "$NAME.zip" "$NAME.dmg" > "SHA256SUMS-$VER.txt" && cat "SHA256SUMS-$VER.txt" )
ls -l "$OUT/$NAME.zip" "$OUT/$NAME.dmg" | awk '{print "  " $5 "  " $NF}'
