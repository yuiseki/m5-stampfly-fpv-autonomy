#!/usr/bin/env bash
# A Raspberry Pi as the XIAO's own access point and recorder, for flying away from the usual network. The computer
# that runs the policy gets the frames from here and has the ESP-NOW bridge on its own USB port:
#
#   XIAO --Wi-Fi--> Pi (this script: record.py) --LAN--> policy computer (fly_policy.py) --USB--> bridge --> StampFly
#
#   scripts/field_pi.sh up <policy computer's address>     access point on, XIAO sends here, record and forward
#   scripts/field_pi.sh status
#   scripts/field_pi.sh down [<address the XIAO sent to before>]   stop, optionally give the XIAO its old destination
#                                                                  back, access point off
#   scripts/field_pi.sh clients                            what has joined the access point
#
# On the policy computer: fly_policy.py --frames 0.0.0.0:5611 --frames-clock arrival ...
# The access point is a NetworkManager profile, by default "stampfly-ap" (AP_PROFILE), with ipv4.method shared and the
# network name and password the XIAO was built with (firmware/xiao/main/secrets.h), so the XIAO needs no reflashing.
# While it is up the Pi's Bluetooth is off: the Pi 5's Wi-Fi and Bluetooth share a chip and an antenna, and on the
# author's Pi the way to the router took over 30 ms in 3 % of the packets with it on and in 0.3 % with it off.
# Where the usual network is in range too, other devices that know it may join this one while it is up.
set -euo pipefail
PATH=$PATH:/usr/sbin:/sbin        # rfkill, iw
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROFILE=${AP_PROFILE:-stampfly-ap}
OUT=${FIELD_OUT:-$HOME/stampfly_recordings}
UNIT=stampfly-field-rec
BTMARK=${XDG_RUNTIME_DIR:-/tmp}/stampfly-field-bluetooth-was-on
PY="$ROOT/.venv/bin/python"
dev() { nmcli -g connection.interface-name con show "$PROFILE"; }
ap_ip() { nmcli -g ipv4.addresses con show "$PROFILE" | cut -d/ -f1; }
clients() { sudo cat "/var/lib/NetworkManager/dnsmasq-$(dev).leases" 2>/dev/null | awk '{print $2, $3, $4}'; }
xiao_ip() {   # the client that answers as an XIAO camera
  local ip
  for ip in $(clients | awk '{print $2}'); do
    if timeout 6 "$PY" "$ROOT/host/tools/xc.py" "$ip" info 2>/dev/null | grep -q '^ok fw='; then echo "$ip"; return 0; fi
  done
  return 1
}
xc() {        # xc <ip> <command>: up to 5 tries, since the camera's replies can be lost while it streams
  local i r
  for i in 1 2 3 4 5; do
    r=$(timeout 12 "$PY" "$ROOT/host/tools/xc.py" "$@" 2>&1 | tail -1) || true
    case "$r" in ok*) echo "$r"; return 0 ;; esac
  done
  echo "no answer from the XIAO: $r" >&2; return 1
}
case "${1:-}" in
  up)
    TO=${2:?usage: scripts/field_pi.sh up <policy computer address>}
    [ "$(nmcli -g GENERAL.STATE con show "$PROFILE" 2>/dev/null)" = activated ] || sudo nmcli con up "$PROFILE" >/dev/null
    if rfkill list bluetooth 2>/dev/null | grep -q "Soft blocked: no"; then sudo rfkill block bluetooth; touch "$BTMARK"; fi
    echo "access point up on $(dev) ($(ap_ip)); waiting up to 90 s for the XIAO"
    IP=""
    for _ in $(seq 15); do IP=$(xiao_ip) && break; sleep 3; done
    [ -n "$IP" ] || { echo "the XIAO did not join (is the vehicle powered?)"; clients; exit 3; }
    xc "$IP" "set dst=$(ap_ip)" >/dev/null
    xc "$IP" save >/dev/null
    systemctl --user stop "$UNIT" 2>/dev/null || true
    D="$OUT/$(date +%Y%m%d-%H%M%S)"; mkdir -p "$D"
    systemd-run --user --unit="$UNIT" -q -p StandardOutput=append:"$D/record.log" -p StandardError=append:"$D/record.log" \
      --working-directory="$ROOT" "$PY" -u host/tools/record.py "$D/xiao" --passive --forward "$TO:5611"
    sleep 12
    echo "XIAO $IP, recording to $D, forwarding to $TO:5611"; tail -2 "$D/record.log" ;;
  status)
    systemctl --user is-active "$UNIT" || true
    L=$(ls -td "$OUT"/*/ 2>/dev/null | head -1); [ -n "$L" ] && { echo "$L"; tail -3 "$L/record.log"; } ;;
  down)
    if [ -n "${2:-}" ]; then
      IP=$(xiao_ip) && xc "$IP" "set dst=$2" >/dev/null && xc "$IP" save >/dev/null && echo "XIAO sends to $2 again" \
        || echo "COULD NOT give the XIAO its old destination back (is it powered?)"
    fi
    systemctl --user stop "$UNIT" 2>/dev/null || true
    sudo nmcli con down "$PROFILE" >/dev/null 2>&1 || true
    if [ -e "$BTMARK" ]; then sudo rfkill unblock bluetooth; rm -f "$BTMARK"; fi
    echo "access point down" ;;
  clients) clients ;;
  *) sed -n '2,22p' "$0"; exit 2 ;;
esac
