#!/usr/bin/env bash
# Build the StampFly Ecosystem SILS (the unmodified vehicle firmware on a MuJoCo plant) with this repository's
# vehicle app and the lockstep pipe of app_sim.cpp, into build/sils-app/emu_vehicle. The first run fetches MuJoCo.
#   sim/sils_app/build.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
B="$ROOT/build/sils-app"
[ -f "$ROOT/ecosystem/simulator/sils/CMakeLists.txt" ] || { echo "run: git submodule update --init"; exit 2; }
[ -f "$B/build.ninja" ] || cmake -S "$ROOT/ecosystem/simulator/sils" -B "$B" -G Ninja -DSILS_BUILD_MUJOCO_SMOKE=ON \
  -DSF_APP_DIR="$ROOT/sim/sils_app" -DCMAKE_EXE_LINKER_FLAGS="-Wl,--wrap=sils_board_attach_plant"
cmake --build "$B" -j "${JOBS:-8}" --target emu_vehicle
echo "BUILD OK ($B/emu_vehicle)"
