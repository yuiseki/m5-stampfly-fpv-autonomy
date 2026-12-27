#!/usr/bin/env bash
# Send the built firmwares, and local.env if it has none, to another computer with this repository, so that it can flash them:
# building needs ESP-IDF, flashing only esptool. For example build at home and flash from a Raspberry Pi elsewhere:
#   scripts/build.sh xiao && scripts/send_builds.sh <ssh host> [xiao | bridge | vehicle ...]      (default: all three)
#   ssh <ssh host> 'cd <repository> && ESPTOOL=<esptool> scripts/flash.sh xiao'
# REMOTE_REPO: the repository there, relative to its home (default: the same path as here, below the home directory).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST=${1:?usage: scripts/send_builds.sh <ssh host> [xiao | bridge | vehicle ...]}; shift
REAL="$(realpath "$ROOT")"
DEST=${REMOTE_REPO:-${REAL#"$HOME"/}}; DEST=${DEST#/}
[ $# -gt 0 ] || set -- xiao bridge vehicle
files=()
ssh -o BatchMode=yes "$HOST" "test -e '$DEST/local.env'" || files+=(local.env)      # its own may differ (FIELD_PAUSE, ...)
for t in "$@"; do
  B="build/$t"
  [ -f "$ROOT/$B/flash_args" ] || { echo "missing $B/flash_args; run scripts/build.sh $t"; exit 2; }
  files+=("$B/flash_args")
  while read -r _ f; do files+=("$B/$f"); done < <(tail -n +2 "$ROOT/$B/flash_args")
done
cd "$ROOT"
sums=$(sha256sum "${files[@]}")
tar cf - "${files[@]}" | ssh -o BatchMode=yes "$HOST" "cd '$DEST' && tar xf -"
[ "$(ssh -o BatchMode=yes "$HOST" "cd '$DEST' && sha256sum ${files[*]}")" = "$sums" ] || { echo "SEND FAILED: checksums differ"; exit 3; }
echo "SENT to $HOST:$DEST: $*"
