#!/usr/bin/env bash
# Flash a built firmware to a device on this computer's USB, named by its MAC (the USB serial number of the
# ESP32-S3's built-in USB-Serial/JTAG). Each target only writes to its own MAC from local.env, so a wrong cable
# cannot overwrite another device.
#   scripts/flash.sh vehicle [--erase]   STAMPFLY_MAC  (--erase once when coming from another firmware: the old NVS
#                                        otherwise stops the vehicle firmware from booting)
#   scripts/flash.sh bridge              BRIDGE_MAC
#   scripts/flash.sh xiao                XIAO_MAC
#   VEHICLE_BUILD=build/vehicle-acc8g scripts/flash.sh vehicle   another build of the vehicle
#   PORT=/dev/cu.usbmodem1101 scripts/flash.sh bridge            give the port directly (e.g. macOS)
#   ESPTOOL=~/venv/bin/esptool scripts/flash.sh xiao             a given esptool
# Unplug the StampFly's USB cable again before flying.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f "$ROOT/local.env" ] || { echo "copy local.env.example to local.env and fill in the MACs"; exit 2; }
# shellcheck disable=SC1091
source "$ROOT/local.env"
# esptool: $ESPTOOL if set, else ESP-IDF's (IDF_PATH), else esptool on PATH (pip install esptool). Flashing only needs
# esptool and the build output, so it can run on another computer than the one that built.
if [ -z "${ESPTOOL:-}" ]; then
  IDF_PATH="${IDF_PATH:-$HOME/esp/esp-idf-v5.5.2}"
  if [ -f "$IDF_PATH/export.sh" ]; then
    # shellcheck disable=SC1091
    source "$IDF_PATH/export.sh" >/dev/null 2>&1
    ESPTOOL=esptool.py
  else
    ESPTOOL=esptool
  fi
fi
lc() { echo "$1" | tr "[:upper:]" "[:lower:]"; }
by_id() { echo "/dev/serial/by-id/usb-Espressif_USB_JTAG_serial_debug_unit_$(echo "$1" | tr "[:lower:]" "[:upper:]")-if00"; }
target="${1:-}"
case "$target" in
  vehicle) MAC=${STAMPFLY_MAC:-}; B="$ROOT/${VEHICLE_BUILD:-build/vehicle}"; others=("${BRIDGE_MAC:-}" "${XIAO_MAC:-}") ;;
  bridge)  MAC=${BRIDGE_MAC:-};   B="$ROOT/build/bridge"; others=("${STAMPFLY_MAC:-}" "${XIAO_MAC:-}") ;;
  xiao)    MAC=${XIAO_MAC:-};     B="$ROOT/build/xiao";   others=("${STAMPFLY_MAC:-}" "${BRIDGE_MAC:-}") ;;
  *) echo "usage: scripts/flash.sh vehicle [--erase] | bridge | xiao"; exit 2 ;;
esac
[ -n "$MAC" ] || { echo "the MAC for $target is empty in local.env"; exit 2; }
for o in "${others[@]}"; do
  [ -z "$o" ] || [ "$(lc "$MAC")" != "$(lc "$o")" ] || { echo "REFUSED: the $target MAC equals another device's MAC"; exit 6; }
done
[ -f "$B/flash_args" ] || { echo "missing $B/flash_args; run scripts/build.sh $target"; exit 2; }
DEV=${PORT:-$(by_id "$MAC")}
[ -e "$DEV" ] || { echo "FLASH FAILED: $DEV not present (is the $target plugged in?)"; exit 3; }
if command -v fuser >/dev/null && [ -n "$(fuser "$DEV" 2>/dev/null)" ]; then   # macOS: exit code 0 also when unused
  echo "FLASH FAILED: $DEV is open in another program (close the monitor or the link first)"; exit 4
fi
cd "$B"
E=($ESPTOOL --chip esp32s3 --port "$DEV" -b 921600)
if [ "$target" = vehicle ] && [ "${2:-}" = "--erase" ]; then "${E[@]}" erase_flash; fi
# shellcheck disable=SC2046
"${E[@]}" --before default_reset --after hard_reset write_flash $(tr '\n' ' ' < flash_args)
echo "FLASH OK ($target $MAC)"
