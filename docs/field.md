# 持ち運べる構成: Raspberry Pi とノート PC で飛ばす

XIAO 専用のアクセスポイントを Raspberry Pi で出し、映像を受けて録画しながら、方策を動かすノート PC へ送ります。家のルーターの 2.4 GHz を他の機器と分け合わずに済み、場所を移しても XIAO の設定を変えずに飛ばせます。

```
XIAO --(2.4 GHz)--> Raspberry Pi --(LAN か 5 GHz)--> ノート PC --(USB)--> 中継機 --(ESP-NOW)--> StampFly
```

作者の構成は Raspberry Pi 5 (内蔵 Wi-Fi で家のネット、USB の Wi-Fi ドングルでアクセスポイント)、MacBook (Apple M4 Max)、中継機の M5Stamp-S3Bat です。2026-12-25 に、機体を床に置いたままで通しました。この構成ではまだ飛ばしていません。

## 準備

1. `firmware/xiao/main/secrets.h` に `XCAM_OWN_AP_SSID` と `XCAM_OWN_AP_PASS` を書き、XIAO をビルドして書き込みます (fw 0.8.0 以降)。XIAO は起動すると、まず専用のアクセスポイントを探し、無ければ `XCAM_WIFI_SSID` につなぎます。専用のほうにつながると、保存してある `dst` に関係なく、映像をアクセスポイント自身へ送ります。
2. Raspberry Pi に、同じ名前とパスワードのアクセスポイントを NetworkManager で作ります。
   ```sh
   sudo nmcli con add type wifi ifname wlan1 con-name stampfly-ap autoconnect no ssid <名前> mode ap \
     802-11-wireless.band bg 802-11-wireless.channel 6 ipv4.method shared ipv4.addresses 10.42.1.1/24 \
     ipv6.method disabled wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.psk <パスワード>
   ```
3. Raspberry Pi とノート PC の両方にこのリポジトリを置き、`.venv` (host/requirements.txt) を作ります。ノート PC には `sim/.venv` も作ります ([sim/setup.md](sim/setup.md))。

## 飛ばす日

1. MacBook では、最初に `sudo ifconfig awdl0 down` を実行します。AirDrop などのために Wi-Fi が別のチャンネルを見に行くのを止めます。作者の MacBook では、ルーターとの往復の最大が 87 ms から 6 ms になりました。再起動すると元に戻ります。
2. Raspberry Pi で `scripts/field_pi.sh up <ノート PC のアドレス>` を実行してから、機体に電池を入れます。
3. ノート PC で `fly_policy.py --frames 0.0.0.0:5611 --frames-clock arrival ...` を使います。2 台の時計の差は、最も速く届いた映像から求めます。
4. 終わったら Raspberry Pi で `scripts/field_pi.sh down` を実行します。

録画は Raspberry Pi の `~/stampfly_recordings/` に残ります。

## 測った値 (2026-12-25、機体は床の上、映像を流しながら)

| 項目 | 値 |
|---|---|
| 映像 | 41 fps、25 秒で壊れたフレーム 0、欠け 3、最長の間隔 169 ms |
| Raspberry Pi からノート PC までの余分な遅れ | 中央値 1〜2 ms、95 パーセンタイル 5〜58 ms (5 GHz の Wi-Fi、測るたびに違う) |
| ESP-NOW の往復 | 中央値 7〜12 ms、95 パーセンタイル 17〜35 ms (映像を止めると 3.5 ms と 7〜13 ms) |
| アクセスポイントが 3、20、40 秒消えた後 | 戻ってから 4〜6 秒でつながり直した |

一度つながったアクセスポイントが消えると、XIAO は 60 秒間は同じものを呼び続け、その後で他のネットワークも試します。

## 出先で書き込む

ビルドには ESP-IDF が要りますが、書き込みは esptool だけでできます。ビルドしたものを送り、出先の Raspberry Pi に XIAO、StampFly、中継機のどれかを USB でつないで書き込みます。書き込み先は MAC で決まるので、違う機器には書き込みません。

```sh
scripts/build.sh xiao && scripts/send_builds.sh <ssh のホスト名> xiao        # ESP-IDF のある PC で
ESPTOOL=<esptool の場所> scripts/flash.sh xiao                                # Raspberry Pi で (vehicle、bridge も同じ)
```

作者は XIAO をこの方法で書き込みました。StampFly と中継機は、Raspberry Pi からはまだ書き込んでいません。
