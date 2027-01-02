#!/usr/bin/env bash
# Build the StampFly Ecosystem SILS (the vehicle firmware with the patches it flies with on a MuJoCo plant) with this repository's
# vehicle app and the lockstep pipe of app_sim.cpp, into build/sils-app/emu_vehicle. The first run fetches MuJoCo.
#   sim/sils_app/build.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
B="$ROOT/build/sils-app"
[ -f "$ROOT/ecosystem/simulator/sils/CMakeLists.txt" ] || { echo "run: git submodule update --init"; exit 2; }
E="$ROOT/.eco-sils"                  # a patched copy, not under build/, which the upstream CMakeLists leaves out
rsync -a --delete --exclude .git --exclude build "$ROOT/ecosystem/firmware" "$ROOT/ecosystem/simulator" "$E/"
patch -d "$E" -p1 --forward < "$ROOT/firmware/patches/mixer-priority.patch"
cp "$ROOT/firmware/app/mixer_priority.hpp" "$E/firmware/vehicle/components/sf_actuator/include/"
[ -n "${NO_FLOOR_STEP:-}" ] || patch -d "$E" -p1 --forward < "$ROOT/firmware/patches/floor-step.patch"      # NO_FLOOR_STEP=1: to compare
cp "$ROOT/firmware/app/floor_step.hpp" "$E/firmware/vehicle/components/sf_estimator_eskf/include/"
patch -d "$E" -p1 --forward < "$ROOT/firmware/patches/sils-stool.patch"
patch -d "$E" -p1 --forward < "$ROOT/firmware/patches/sils-accel-flight.patch"
patch -d "$E" -p1 --forward < "$ROOT/firmware/patches/sils-drag.patch"
patch -d "$E" -p1 --forward < "$ROOT/firmware/patches/sils-yaw.patch"
grep -qs "CMAKE_HOME_DIRECTORY:INTERNAL=$E/" "$B/CMakeCache.txt" || rm -f "$B/CMakeCache.txt" "$B/build.ninja"
[ -f "$B/build.ninja" ] || cmake -S "$E/simulator/sils" -B "$B" -G Ninja -DSILS_BUILD_MUJOCO_SMOKE=ON \
  -DSF_APP_DIR="$ROOT/sim/sils_app" -DCMAKE_EXE_LINKER_FLAGS="-Wl,--wrap=sils_board_attach_plant"
cmake --build "$B" -j "${JOBS:-8}" --target emu_vehicle
echo "BUILD OK ($B/emu_vehicle)"
