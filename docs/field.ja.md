# Raspberry Pi で、場所を選ばず飛ばす

[English](field.md) | 日本語

XIAO 専用のアクセスポイントを Raspberry Pi で出し、映像を受け取ります。家のルーターの 2.4 GHz を他の機器と分け合わずに済み、場所を移しても XIAO の設定を変えずに飛ばせます。

方策は、次のどちらでも動かせます。

方策を Raspberry Pi 5 で動かす場合:

```mermaid
flowchart LR
    X1["XIAO"] -- "2.4 GHz" --> P1["Raspberry Pi 5<br/>record.py, fly_policy.py"] -- "USB" --> B1["中継機"] -- "ESP-NOW" --> S1["StampFly"]
```

方策をノート PC で動かす場合:

```mermaid
flowchart LR
    X2["XIAO"] -- "2.4 GHz" --> P2["Raspberry Pi<br/>record.py"] -- "LAN か 5 GHz" --> L2["ノート PC<br/>fly_policy.py"] -- "USB" --> B2["中継機"] -- "ESP-NOW" --> S2["StampFly"]
```

2026-12-26 はノート PC で、2026-12-27 からは Raspberry Pi 5 だけで飛んでいます ([飛行の記録](sim/flight-log.ja.md))。Raspberry Pi 5 では、撮影から 94 ms たった画像で方策が動きます (22 回の飛行の 1893 枚の中央値、5 % は 165 ms より古い)。届くまでが約 27 ms で、残りはデコード、角の検出、フィルター、次の指令までの待ちです。

作者の構成は、Raspberry Pi 5 (内蔵 Wi-Fi で家のネット、USB の Wi-Fi ドングルでアクセスポイント)、中継機の M5Stamp-S3Bat、ノート PC を使うときは MacBook (Apple M4 Max) です。出先では Raspberry Pi とノート PC の間の Wi-Fi の遅れが大きかったので (平均 334 ms)、LAN ケーブルでつなぎました (0.6 ms)。

## 準備

1. `firmware/xiao/main/secrets.h` に `XCAM_OWN_AP_SSID` と `XCAM_OWN_AP_PASS` を書き、XIAO をビルドして書き込みます (fw 0.8.0 以降)。XIAO は起動すると、まず専用のアクセスポイントを探し、無ければ `XCAM_WIFI_SSID` につなぎます。専用のほうにつながると、保存してある `dst` に関係なく、映像をアクセスポイント自身へ送ります。
2. Raspberry Pi に、同じ名前とパスワードのアクセスポイントを NetworkManager で作ります。
   ```sh
   sudo nmcli con add type wifi ifname wlan1 con-name stampfly-ap autoconnect no ssid <名前> mode ap \
     802-11-wireless.band bg 802-11-wireless.channel 6 ipv4.method shared ipv4.addresses 10.42.1.1/24 \
     ipv6.method disabled wifi-sec.key-mgmt wpa-psk wifi-sec.proto rsn wifi-sec.psk <パスワード>
   ```
3. Raspberry Pi にこのリポジトリを置き、`.venv` (host/requirements.txt) を作ります。方策を動かすほうには `sim/.venv` も作ります ([sim/setup.ja.md](sim/setup.ja.md))。

## 飛ばす日

すべてを Raspberry Pi で動かすとき:

1. `scripts/field_pi.sh up 127.0.0.1` を実行します。アクセスポイントを出し、録画しながら、映像を方策へ渡します。
2. 機体に電池を入れます。
3. `fly_policy.py` を実行します ([飛ばし方](sim/gate-state.ja.md#飛ばす))。
4. 終わったら `scripts/field_pi.sh down` を実行します。

ノート PC を使うとき:

1. MacBook では、最初に `sudo ifconfig awdl0 down` を実行します。AirDrop などのために Wi-Fi が別のチャンネルを見に行くのを止めます。作者の MacBook では、ルーターとの往復の最大が 87 ms から 6 ms になりました。再起動すると元に戻ります。
2. Raspberry Pi で `scripts/field_pi.sh up <ノート PC のアドレス>` を実行してから、機体に電池を入れます。
3. ノート PC で `fly_policy.py --frames 0.0.0.0:5611 --frames-clock arrival ...` を使います。2 台の時計の差は、最も速く届いた映像から求めます。
4. 終わったら Raspberry Pi で `scripts/field_pi.sh down` を実行します。

録画は Raspberry Pi の `~/stampfly_recordings/` に残ります。

## ノート PC で測った値 (2026-12-25、機体は床の上、映像を流しながら)

| 項目 | 値 |
|---|---|
| 映像 | 41 fps、25 秒で壊れたフレーム 0、欠け 3、最長の間隔 169 ms |
| Raspberry Pi からノート PC までの余分な遅れ | 中央値 1〜2 ms、95 パーセンタイル 5〜58 ms (5 GHz の Wi-Fi、測るたびに違う) |
| ESP-NOW の往復 | 中央値 7〜12 ms、95 パーセンタイル 17〜35 ms (映像を止めると 3.5 ms と 7〜13 ms) |
| アクセスポイントが 3、20、40 秒消えた後 | 戻ってから 4〜6 秒でつながり直した |

一度つながったアクセスポイントが消えると、XIAO は 60 秒間は同じものを呼び続け、その後で他のネットワークも試します。

## Raspberry Pi の画面で見る

中継機も Raspberry Pi の USB に挿すと、XIAO の映像と機体のテレメトリを Raspberry Pi の画面に出せます。

```sh
scripts/field_pi.sh watch               # アクセスポイントと映像の受け取り。録画はしない
scripts/field_pi.sh dashboard           # 画面に出す (dashboard off で消す)
```

録画もするときは、`watch` の代わりに `up 127.0.0.1` を使います。ダッシュボードは中継機を使うので、同じ Raspberry Pi から飛ばすときは先に消すか、飛行ツールの横に出します。横に出すときは `scripts/field_pi.sh dashboard beside` とし、`record.py --forward 127.0.0.1:5611,127.0.0.1:5613` と `fly_policy.py --telem-to` を付けます。中継機は飛行ツールが使い、テレメトリをダッシュボードへ渡します。画面の見方、画面と電池を付けた Raspberry Pi の部品表、画面の設定は [dashboard/](../dashboard/README.ja.md) にあります。

Bluetooth や Wi-Fi を使う常駐サービスが邪魔をするときは、`local.env` の `FIELD_PAUSE` に名前を書くと、`up` で止め、`down` で戻します。

## USB 3.0 のドライブを中継機の隣に置かない

作者の Raspberry Pi 5 では、USB 3.0 につないだ SSD が、同じ Raspberry Pi に挿した ESP-NOW の中継機の送信を止めていました。3 秒に 147 回の送信を頼み、送れた数を数えました (2026-12-27、機体は離れた床の上、SSD はマウントしていない)。

| SSD のつながり方 | 送れた数 (2 往復、2 回ずつ) |
|---|---|
| USB 3.0 | 3、0、1、2 |
| USB 2.0 | 187、187、183、182 |

受信と XIAO の映像は正常に見えるので、テレメトリの回数では気づけません。出ない日や時間帯もあり、理由は分かっていません。SSD を外すか、USB 3 の口を止めます。止めると USB 2 でつながり直します。`local.env` の `FIELD_USB3_OFF` に書いておくと、`field_pi.sh up` と `watch` が止め、`down` が戻します (ドライブがマウントされているときは何もしません)。

## XIAO の送信出力を下げる

XIAO は StampFly のすぐ隣で映像を送り続けるので、出力が強いと StampFly の ESP-NOW を妨げます。作者の機体では、出力だけを交互に変えて 2 回ずつ測りました (2026-12-26、機体は床の上)。

| XIAO の出力 | 機体からのテレメトリ | 最長の間隔 | 映像 |
|---|---|---|---|
| 20 dBm (既定) | 毎秒 31、32 回 | 203、149 ms | 41 fps |
| 8 dBm | 毎秒 50、50 回 | 94、71 ms | 41 fps |

```sh
.venv/bin/python host/tools/xc.py <XIAO のアドレス> set txpwr=8
.venv/bin/python host/tools/xc.py <XIAO のアドレス> save        # 電源を切っても残す
```

アクセスポイントのチャンネルも場所によって差が出ます。出先の部屋では、6 では床の上の機体から映像がほとんど届かず、5 では 41 fps で届きました。理由は分かっていません。変えるときは `nmcli con mod stampfly-ap 802-11-wireless.channel 5` です。

## 出先で書き込む

ビルドには ESP-IDF が要りますが、書き込みは esptool だけでできます。ビルドしたものを送り、出先の Raspberry Pi に XIAO、StampFly、中継機のどれかを USB でつないで書き込みます。書き込み先は MAC で決まるので、違う機器には書き込みません。

```sh
scripts/build.sh xiao && scripts/send_builds.sh <ssh のホスト名> xiao        # ESP-IDF のある PC で
ESPTOOL=<esptool の場所> scripts/flash.sh xiao                                # Raspberry Pi で (vehicle、bridge も同じ)
```

作者は XIAO と StampFly をこの方法で書き込みました。中継機は MacBook に挿したまま、`PORT=/dev/cu.usbmodem… scripts/flash.sh bridge` で書き込みました。
