#!/usr/bin/env bash
# A Raspberry Pi as the XIAO's own access point and recorder, for flying away from the usual network. The computer
# that runs the policy gets the frames from here and has the ESP-NOW bridge on its own USB port:
#
#   XIAO --Wi-Fi--> Pi (this script: record.py) --LAN--> policy computer (fly_policy.py) --USB--> bridge --> StampFly
#
#   scripts/field_pi.sh up <policy computer's address>     access point on, record and forward; then power the vehicle
#   scripts/field_pi.sh watch [address]                    the same without recording, by default for this Pi's own screen;
#                                                          the vehicle may be switched on and off at any time
#   scripts/field_pi.sh status
#   scripts/field_pi.sh down                               stop, access point off
#   scripts/field_pi.sh clients                            what has joined the access point
#   scripts/field_pi.sh dashboard [off|beside]             video and telemetry on this Pi's own screen (after watch,
#                                                          with the ESP-NOW bridge on this Pi's USB)
#
# On the policy computer: fly_policy.py --frames 0.0.0.0:5611 --frames-clock arrival ...
# The access point is a NetworkManager profile, by default "stampfly-ap" (AP_PROFILE), with ipv4.method shared and the
# name and password of XCAM_OWN_AP_* in firmware/xiao/main/secrets.h. The XIAO looks for it first when it starts and
# sends the video to it by itself. One that started before the access point was up is on the usual network: power the
# vehicle again.
# While it is up the Pi's Bluetooth is off: the Pi 5's Wi-Fi and Bluetooth share a chip and an antenna, and on the
# author's Pi the way to the router took over 30 ms in 3 % of the packets with it on and in 0.3 % with it off.
# FIELD_USB3_OFF in local.env: a USB 3 port to switch off while it is up, e.g. /sys/bus/usb/devices/2-0:1.0/usb2-port1/disable.
# A drive on USB 3 next to the ESP-NOW bridge kept it from sending: 0 to 3 of 147 frames went out, 182 to 187 with the drive on
# USB 2, to which it falls back by itself (docs/field.md). Not done when the drive is mounted.
# FIELD_PAUSE in local.env: system units to stop while it is up, e.g. one that scans the Wi-Fi or needs the Bluetooth.
set -euo pipefail
PATH=$PATH:/usr/sbin:/sbin        # rfkill, iw
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
[ ! -f "$ROOT/local.env" ] || source "$ROOT/local.env"
PROFILE=${AP_PROFILE:-stampfly-ap}
read -ra PAUSE <<< "${FIELD_PAUSE:-}"
PAUSED=${XDG_RUNTIME_DIR:-/tmp}/stampfly-field-paused
OUT=${FIELD_OUT:-$HOME/stampfly_recordings}
UNIT=stampfly-field-rec
DASH=stampfly-dashboard
BTMARK=${XDG_RUNTIME_DIR:-/tmp}/stampfly-field-bluetooth-was-on
PY="$ROOT/.venv/bin/python"
dev() { nmcli -g connection.interface-name con show "$PROFILE"; }
ap_ip() { nmcli -g ipv4.addresses con show "$PROFILE" | cut -d/ -f1; }
usb_drive_mounted() { lsblk -rno TRAN,NAME,MOUNTPOINTS | awk '$1=="usb"{d=$2} d!="" && $0 ~ d && $NF ~ /^\//{f=1} END{exit !f}'; }
clients() { sudo cat "/var/lib/NetworkManager/dnsmasq-$(dev).leases" 2>/dev/null | awk '{print $2, $3, $4}'; }
xiao_ip() {   # the client that answers as an XIAO camera
  local ip
  for ip in $(clients | awk '{print $2}'); do
    if timeout 6 "$PY" "$ROOT/host/tools/xc.py" "$ip" info 2>/dev/null | grep -q '^ok fw='; then echo "$ip"; return 0; fi
  done
  return 1
}
case "${1:-}" in
  up|watch)
    if [ "$1" = up ]; then TO=${2:?usage: scripts/field_pi.sh up <policy computer address>}; else TO=${2:-127.0.0.1}; fi
    [ "$(nmcli -g GENERAL.STATE con show "$PROFILE" 2>/dev/null)" = activated ] || sudo nmcli con up "$PROFILE" >/dev/null
    if rfkill list bluetooth 2>/dev/null | grep -q "Soft blocked: no"; then sudo rfkill block bluetooth; touch "$BTMARK"; fi
    if [ -n "${FIELD_USB3_OFF:-}" ] && [ -e "$FIELD_USB3_OFF" ] && [ "$(cat "$FIELD_USB3_OFF")" = 0 ]; then
      if usb_drive_mounted; then echo "a USB drive is mounted: its USB 3 port stays on; the ESP-NOW bridge may not be able to send" >&2
      else echo 1 | sudo tee "$FIELD_USB3_OFF" >/dev/null; echo "USB 3 port off: what was on it goes on with USB 2"; fi
    fi
    for u in "${PAUSE[@]}"; do
      if systemctl is-active -q "$u"; then sudo systemctl stop "$u"; echo "$u" >> "$PAUSED"; fi
    done
    if [ "$1" = watch ]; then
      systemctl --user stop "$UNIT" 2>/dev/null || true
      systemctl --user reset-failed "$UNIT" 2>/dev/null || true
      systemd-run --user --unit="$UNIT" --collect -q -p Restart=on-failure -p RestartSec=2 --working-directory="$ROOT" \
        "$PY" -u host/tools/relay.py "$TO:5611"
      echo "access point up on $(dev) ($(ap_ip)); forwarding to $TO:5611, not recording"; exit 0
    fi
    echo "access point up on $(dev) ($(ap_ip)); waiting up to 90 s for the XIAO"
    IP=""
    for _ in $(seq 25); do IP=$(xiao_ip) && break; sleep 3; done
    [ -n "$IP" ] || { echo "the XIAO did not join: power the vehicle again now that the access point is up"; clients; exit 3; }
    systemctl --user stop "$UNIT" 2>/dev/null || true
    D="$OUT/$(date +%Y%m%d-%H%M%S)"; mkdir -p "$D"
    systemd-run --user --unit="$UNIT" -q -p StandardOutput=append:"$D/record.log" -p StandardError=append:"$D/record.log" \
      --working-directory="$ROOT" "$PY" -u host/tools/record.py "$D/xiao" --passive --forward "$TO:5611"
    sleep 12
    echo "XIAO $IP, recording to $D, forwarding to $TO:5611"; tail -2 "$D/record.log" ;;
  status)
    systemctl --user is-active "$UNIT" || true
    if systemctl --user show "$UNIT" -p ExecStart --value | grep -q relay.py; then
      echo "not recording"; journalctl --user -u "$UNIT" -n 3 --no-pager -o cat; exit 0
    fi
    L=$(ls -td "$OUT"/*/ 2>/dev/null | head -1); [ -n "$L" ] && { echo "$L"; tail -3 "$L/record.log"; } ;;
  down)
    systemctl --user stop "$UNIT" 2>/dev/null || true
    sudo nmcli con down "$PROFILE" >/dev/null 2>&1 || true
    if [ -e "$BTMARK" ]; then sudo rfkill unblock bluetooth; rm -f "$BTMARK"; fi
    if [ -e "$PAUSED" ]; then while read -r u; do sudo systemctl start "$u"; done < "$PAUSED"; rm -f "$PAUSED"; fi
    if [ -n "${FIELD_USB3_OFF:-}" ] && [ -e "$FIELD_USB3_OFF" ] && ! usb_drive_mounted; then echo 0 | sudo tee "$FIELD_USB3_OFF" >/dev/null; fi
    echo "access point down" ;;
  clients) clients ;;
  dashboard)
    systemctl --user stop "$DASH" 2>/dev/null || true
    systemctl --user reset-failed "$DASH" 2>/dev/null || true
    [ "${2:-}" = off ] && exit 0
    # beside: a flight tool on this Pi has the bridge and passes the telemetry on (fly_policy.py --telem-to); the frames come on a
    # port of their own (record.py --forward 127.0.0.1:5611,127.0.0.1:5613). Drawn less often and at low priority: the tool goes first.
    if [ "${2:-}" = beside ]; then HOW=(-p Nice=15 "$PY" -m dashboard --telem --frames 127.0.0.1:5613 --fps 10); else HOW=("$PY" -m dashboard); fi
    systemd-run --user --unit="$DASH" --collect -q -p Restart=on-failure -p RestartSec=2 --working-directory="$ROOT" "${HOW[@]}"
    sleep 2; systemctl --user is-active "$DASH" ;;
  *) sed -n '2,22p' "$0"; exit 2 ;;
esac
