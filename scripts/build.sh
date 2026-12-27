#!/usr/bin/env bash
# Build one of the three firmwares with ESP-IDF v5.5.2.
#   scripts/build.sh vehicle [--acc8g | --stock]   StampFly: StampFly Ecosystem + firmware/app  -> build/vehicle
#   scripts/build.sh bridge                        ESP-NOW bridge (any ESP32-S3 with native USB) -> build/bridge
#     SFA_CHANNEL=13 scripts/build.sh bridge       for a vehicle whose wifi.channel is not 1
#   scripts/build.sh xiao                          XIAO ESP32-S3 Sense camera                  -> build/xiao
#
# vehicle: copies the upstream vehicle tree to build/eco, applies firmware/patches/bmi270-acc16g.patch (BMI270 accel
#   +-16 g instead of the upstream +-8 g; at +-8 g the motor vibration biased the mean of accel z by up to 3.6 m/s^2
#   and the vehicle slowly sank in hover) and mixer-priority.patch (at the motors' limit roll and pitch come first)
#   and floor-step.patch (over a stool the vehicle does not think it falls)
#   and builds it with firmware/app. The ecosystem submodule is not modified.
#   --acc8g  without the patches, into build/vehicle-acc8g
#   --stock  the upstream vehicle firmware as it is (no app), into build/vehicle-stock
# xiao: needs firmware/xiao/main/secrets.h (copy secrets.h.example; it is git-ignored).
#
# ESP-IDF: v5.5.2 is the version the upstream releases are built with; newer compilers turn new warnings into errors
# in the upstream sources. Set IDF_PATH if it is not at ~/esp/esp-idf-v5.5.2.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IDF_PATH="${IDF_PATH:-$HOME/esp/esp-idf-v5.5.2}"
[ -f "$IDF_PATH/export.sh" ] || { echo "ESP-IDF not found at $IDF_PATH (set IDF_PATH)"; exit 2; }
# shellcheck disable=SC1091
source "$IDF_PATH/export.sh" >/dev/null 2>&1
target="${1:-}"
case "$target" in
  vehicle)
    [ -f "$ROOT/ecosystem/firmware/vehicle/CMakeLists.txt" ] || { echo "run: git submodule update --init"; exit 2; }
    app=(-DSF_APP_DIR="$ROOT/firmware/app")
    case "${2:-}" in
      "")      out="$ROOT/build/vehicle"; patch16=1 ;;
      --acc8g) out="$ROOT/build/vehicle-acc8g"; patch16=0 ;;
      --stock) app=(); out="$ROOT/build/vehicle-stock"; patch16=0 ;;
      *) echo "unknown option ${2}"; exit 2 ;;
    esac
    src="$ROOT/ecosystem/firmware/vehicle"
    if [ "$patch16" = 1 ]; then
      eco="$ROOT/build/eco"; rm -rf "$eco"; mkdir -p "$eco/firmware"
      cp -a "$ROOT/ecosystem/firmware/vehicle" "$ROOT/ecosystem/firmware/common" "$eco/firmware/"
      rm -rf "$eco/firmware/vehicle/build"
      patch -d "$eco" -p1 --forward < "$ROOT/firmware/patches/bmi270-acc16g.patch"
      patch -d "$eco" -p1 --forward < "$ROOT/firmware/patches/mixer-priority.patch"
      cp "$ROOT/firmware/app/mixer_priority.hpp" "$eco/firmware/vehicle/components/sf_actuator/include/"
      patch -d "$eco" -p1 --forward < "$ROOT/firmware/patches/floor-step.patch"
      cp "$ROOT/firmware/app/floor_step.hpp" "$eco/firmware/vehicle/components/sf_estimator_eskf/include/"
      src="$eco/firmware/vehicle"
    fi
    idf.py -C "$src" -B "$out" "${app[@]}" build
    ;;
  bridge)
    idf.py -C "$ROOT/firmware/bridge" -B "$ROOT/build/${BRIDGE_BUILD:-bridge}" -DSFA_CHANNEL="${SFA_CHANNEL:-1}" build
    ;;
  xiao)
    [ -f "$ROOT/firmware/xiao/main/secrets.h" ] || { echo "missing firmware/xiao/main/secrets.h (copy secrets.h.example)"; exit 2; }
    idf.py -C "$ROOT/firmware/xiao" -B "$ROOT/build/xiao" build
    ;;
  *) echo "usage: scripts/build.sh vehicle [--acc8g|--stock] | bridge | xiao"; exit 2 ;;
esac
echo "BUILD OK ($target)"
