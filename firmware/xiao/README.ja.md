# XIAO ESP32-S3 Sense をデジタル FPV カメラにする

[English](README.md) | 日本語

Seeed Studio の [XIAO ESP32-S3 Sense](https://www.seeedstudio.com/XIAO-ESP32S3-Sense-p-5639.html) を、遅延の小さい Wi-Fi カメラにするファームウェアです。**VGA (640×480)、約 41 fps で、センサーが読み出しを始めてから約 27 ms で、PC に 1 枚がそろいます。**ほかのカメラの部品は要りません。

[自分でゲートをくぐる 47 g のドローン](../../README.ja.md) のために作りましたが、これだけでも使えます。要るのは、基板、アクセスポイント、PC です。ドローンも、このリポジトリのほかの部分も要りません。

```mermaid
flowchart LR
    X["XIAO ESP32-S3 Sense<br/>このファームウェア"] -- "UDP 5104<br/>JPEG を分割して送る" --> C["PC<br/>examples/view.py"]
    C -- "UDP 5000<br/>設定、毎秒の rx" --> X
```

## 性能

すべて VGA (640×480) での実測です。作者の基板 (センサーは OV3660) を使い、XIAO は普通の家庭用アクセスポイントに、PC は有線でつないでいました。

| 項目 | 値 |
|---|---|
| **解像度** | **VGA (640×480)**、カラー、JPEG (品質設定 8) |
| VGA (640×480) でのフレームレート | 約 41 fps |
| VGA (640×480) での遅延 (センサーの読み出し開始から、PC に JPEG がそろうまで) | 中央値 26.9〜27.7 ms、95 パーセンタイル 37〜39 ms |
| 欠けたフレーム | 飛行中の録画 26 本で、1 本あたり 0〜2 枚 (1 本だけ 11 枚) |
| VGA (640×480) 1 枚の大きさ | 約 21 kB。毎秒 約 7 Mbit |
| 電源を入れてから最初のフレームまで | 5.0 秒 |

測っていないもの: ほかの解像度での性能、光が入ってから画面に出るまでの遅延 (露光、復号、画面の遅れが加わります)、届く距離です。作者の環境では、アクセスポイントはいつも同じ部屋にありました。

- **アクセスポイントで大きく変わります。** 混んだ家庭のネットワークでは、フレームの 42 % が壊れていました。ほかの機器が使わないアクセスポイントでは 0 でした。USB の Wi-Fi アダプターを付けた Raspberry Pi でも作れます ([作り方](../../docs/field.ja.md#準備))。
- **熱くなります。** USB 給電、無風で送り続けると、チップは 91 °C に達しました。風を当てるか、放熱板を付けてください。
- **安全の仕組みはありません。** 映像も指令も、暗号化も認証もしていません。信頼できるネットワークの中だけで使ってください。
- **失われたフレームは戻りません。** 再送はしません。FPV では、前の 1 枚より次の 1 枚のほうが大切だからです。
- **ほかのセンサー。** 作者が使ったのは OV3660 だけです。OV2640 と OV5640 のドライバーも入っていますが、試していません。下の `pll=` は OV3660 用なので、ほかのセンサーでは外してください。

## なぜ速いか

- **読み出しながら送ります。** 普通は JPEG が 1 枚そろうまで待つので、1 フレーム分の時間がかかります。`udps` モードは、センサーがまだ読み出している間に、最初の部分から送ります。そのために、カメラのドライバーに小さな呼び出し口を足しました ([esp32-camera の変更点](components/esp32-camera/VENDORED.md))。
- **センサーのクロックを上げています。** `pll=30,1,2,0,0,10` は、ドライバーの OV3660 のクロック設定を上書きします。
- **ためません。** ネットワークが遅れたら、古いフレームは取っておかずに捨てます。
- **見ている間は Wi-Fi の省電力を切ります。**

## 試す

用意するもの:

- Wi-Fi のアンテナをつないだ [XIAO ESP32-S3 Sense](https://www.seeedstudio.com/XIAO-ESP32S3-Sense-p-5639.html)
- 2.4 GHz のアクセスポイントと、同じネットワークの PC (有線が望ましい)
- [ESP-IDF v5.5](https://docs.espressif.com/projects/esp-idf/en/v5.5.2/esp32s3/get-started/index.html) (作者は v5.5.2)

1. ソースを取り、Wi-Fi の情報を書きます。`secrets.h` は Git の管理外です。

   ```sh
   git clone https://github.com/yuiseki/m5-stampfly-fpv-autonomy.git
   cd m5-stampfly-fpv-autonomy/firmware/xiao
   cp main/secrets.h.example main/secrets.h      # XCAM_WIFI_SSID と XCAM_WIFI_PASS を書く (WPA2)
   ```

2. 日本の外で使うときは、`main/main.c` の `esp_wifi_set_country_code("JP", false)` を使う国に変えます。`JP` では 1〜13 チャンネルを使えます。

3. ビルドして USB で書き込み、ログで IP アドレス (`XCAM_IP`) を確かめます。ログは Ctrl-] で終わります。

   ```sh
   . ~/esp/esp-idf-v5.5.2/export.sh
   idf.py build
   idf.py -p /dev/ttyACM0 flash monitor
   ```

4. 映像を見ます。[`examples/view.py`](examples/view.py) は 1 ファイルだけで動くので、どこにでもコピーできます。

   ```sh
   pip install opencv-python
   python examples/view.py                       # XIAO を自分で見つける
   python examples/view.py 192.168.1.23          # IP アドレスを指定してもよい
   ```

映像の上下が逆なら `set vflip=0` を送ります。作者のドローンではカメラが逆さまに付くので、最初から上下を反転しています。指令は、文字列を入れた UDP パケット 1 つです。

```sh
echo -n "set vflip=0" | nc -u -w1 192.168.1.23 5000
```

## 電源を入れたら送り始めるようにする

設定を基板に保存すると、電源が入りしだい、決めたアドレスへ送り始めます。作者はこの設定で飛ばしています。

```sh
python3 ../../host/tools/xc.py <XIAO の IP> "set fs=640x480 q=8 xclk=20 pll=30,1,2,0,0,10 agg=8192 dst=<PC の IP> port=5104 mode=udps"
python3 ../../host/tools/xc.py <XIAO の IP> save        # 取り消すときは unsave
```

`xc.py` は指令を送って返事を表示します (`pip install numpy` が要ります)。PC の IP アドレスは固定してください。

`secrets.h` の `XCAM_OWN_AP_SSID` と `XCAM_OWN_AP_PASS` に、2 つ目のネットワークも書けます。XIAO は先にそちらを探し、つながると、`dst` に関係なくアクセスポイント自身へ映像を送ります。Raspberry Pi をアクセスポイントにすれば、設定を変えずにどこへでも持ち出せます。

## 設定

`set` には、次の項目を空白で区切っていくつでも書けます。`get` ですべて表示します。

| 項目 | 意味 |
|---|---|
| `mode` | 遅延が最も小さい `udps`、`stop`。ほかは下 |
| `dst`、`port` | 映像の送り先。`dst=ctrl` は、最後に指令を送ってきた相手 |
| `fs` | 大きさ。`320x240`、`640x360`、`640x480`、`800x600`、`1280x720` など。実測したのは VGA (`640x480`) だけ。大きいほど遅くなる |
| `q` | JPEG の品質 (0〜63)。小さいほどきれいで、データが大きい |
| `vflip`、`hmirror` | 上下、左右の反転 (0 か 1) |
| `aec`、`aec_value`、`agc`、`gain` | 自動露出と自動ゲインの入切 (1 か 0) と、固定したときの値 |
| `txpwr` | 送信出力 (2〜21 dBm)。XIAO のすぐ隣に別の無線機があるときは下げる |
| `agg` | `udps` で、このバイト数がたまったら送る。0 なら 1 KB ごと |
| `fps_limit` | フレームレートの上限。0 なら無し。`udps` では使わない |

ほかの指令: `info`、`diag` (映像が来ない理由)、`save`、`unsave`、`defaults`、`reboot`。

## 自分で受信プログラムを書く

必要なことは、[`examples/view.py`](examples/view.py) の約 100 行にすべて入っています。

1. UDP 5000 へ `set ... dst=ctrl port=5104 mode=udps` を送ります。
2. UDP 5104 に届くパケットは、44 バイトのヘッダー (リトルエンディアン、[`main/xcam.h`](main/xcam.h) の `xc_hdr_t`) と、JPEG の一部です。`chunk_off` の位置に置きます。`chunk_cnt` と `frame_size` が入っているのは最後のパケットだけです。その数がそろえば 1 枚の完成です。
3. 毎秒 1 回、UDP 5000 へ `rx <最後にそろったフレームの番号>` を送ります。**XIAO は、10 秒間何も届かないと、熱を抑えるためにカメラを止めます。** 次に何か届くと、1 秒ほどで再開します。XIAO が送っているのに番号が進まないときは、XIAO が送信ソケットを作り直します。映像が黙って届かなくなったことが 2 回あり、どちらもこれで直りました。

ヘッダーの `t_vsync_us` は、読み出しを始めた時刻 (XIAO の時計) です。遅延を測るときは、`ping <好きな数>` で時計を合わせます。返事に、XIAO が受けた時刻と返した時刻がマイクロ秒で入っています。

XIAO は毎秒、自分の状態を JSON で放送しています (UDP 5009)。IP アドレス、カメラの状態、フレームの数、温度、受信強度が入っています。

## ほかの送り方

作者が使っているのは `udps` です。ほかは比べるために作ったもので、必要なら使えます。

| `mode` | 中身 |
|---|---|
| `http` | ポート 80 の MJPEG。ブラウザーで `http://<XIAO の IP>/` を開く |
| `rtp` | RTP/JPEG (RFC 2435) |
| `tcp` | 同じヘッダーと JPEG を TCP 5002 で送る |
| `udpc`、`udp1` | そろった 1 枚を、分割して、または 1 つのデータグラムで送る |

どれも、UDP 5000 に 10 秒間何も届かないと止まります。ブラウザーはそこへ何も送らないので、例えば次のようにしてカメラを起こしておきます。

```sh
while true; do echo -n "get" | nc -u -w1 <XIAO の IP> 5000 >/dev/null; sleep 4; done
```

## 映像が出ないとき

- XIAO に聞きます: `echo -n "diag" | nc -u -w1 <XIAO の IP> 5000`。項目の意味は [docs/camera.ja.md](../../docs/camera.ja.md#カメラの状態を-xiao-に聞く) にあります。
- `sda=0 scl=0`: カメラの制御線が低い電圧のままです。作者の基板では、ベース基板とカメラ基板が押し付けられて短絡していました。間にポリイミドテープを挟むと直りました。
- 返事がまったく無い: シリアルのログを見ます。アクセスポイントは、2.4 GHz の WPA2 である必要があります。
- 返事はあるのに映像が来ない: PC のファイアウォールが UDP 5104 を止めているかもしれません。
- しばらくすると止まる: `rx` か何かの指令を、10 秒以内の間隔で送り続ける必要があります。
- ほかの部品が電流を使うと再起動する: 電源の電圧が下がっています。ログと `diag` のリセット理由が 9 (ブラウンアウト) になります。

## ドローンに載せる

M5 StampFly への取り付けと給電は [docs/hardware.ja.md](../../docs/hardware.ja.md) に、撮影時刻付きの録画、ほかのプログラムへの受け渡し、レンズの校正は [docs/camera.ja.md](../../docs/camera.ja.md) にあります。

## ライセンス

Apache-2.0 です。[`components/esp32-camera`](components/esp32-camera) は Espressif のドライバー (Apache-2.0) で、変更点は [VENDORED.md](components/esp32-camera/VENDORED.md) にあります。読み出しながら送る考え方は [hx-esp32-cam-fpv](https://github.com/RomanLut/hx-esp32-cam-fpv) (MIT) から得ました。独自の無線リンクを持つ FPV システムなので、距離が必要な方はそちらも見てみてください。
