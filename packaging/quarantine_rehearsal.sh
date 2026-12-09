#!/bin/bash
# Simulate a browser download of an app bundle, then run the first-launch step
# documented in RELEASE_NOTES.md (`xattr -cr <app>`). Fails if that step reports
# any error, leaves quarantine behind, or invalidates the signature.
# Usage: packaging/quarantine_rehearsal.sh <path/to/DiffusionBear.app>  (a COPY)
set -euo pipefail
APP="${1:?usage: $0 <app bundle copy>}"
[ -d "$APP" ] || { echo "no bundle at $APP" >&2; exit 1; }

q="0083;$(printf %x "$(date +%s)");Safari;"
n=$(find "$APP" \( -type f -o -type d \) | wc -l | tr -d ' ')
find "$APP" \( -type f -o -type d \) -print0 | xargs -0 xattr -w com.apple.quarantine "$q" \
  || { echo "could not quarantine every file (read-only files?)" >&2; exit 1; }
echo "quarantined $n files/dirs"

set +e
err=$(xattr -cr "$APP" 2>&1)
rc=$?
set -e
if [ "$rc" -ne 0 ] || [ -n "$err" ]; then
  echo "xattr -cr failed (exit $rc):" >&2
  printf '%s\n' "$err" | head -10 >&2
  exit 1
fi
left=$(xattr -lr "$APP" 2>/dev/null | grep -c 'com.apple.quarantine' || true)
[ "$left" = "0" ] || { echo "quarantine survived xattr -cr on $left file(s)" >&2; exit 1; }
echo "xattr -cr: exit 0, no output, no quarantine left"

codesign --verify --deep --strict "$APP" \
  || { echo "signature invalid after xattr -cr" >&2; exit 1; }
echo "signature still valid after xattr -cr"
