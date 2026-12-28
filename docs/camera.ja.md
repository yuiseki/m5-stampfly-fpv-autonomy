# XIAO の FPV 映像

[English](camera.md) | 日本語

このページは StampFly に載せたカメラの使い方です。XIAO だけで使う方法と、すべての設定は [firmware/xiao](../firmware/xiao/README.ja.md) にあります。

```mermaid
flowchart LR
    X["XIAO<br/>OV3660、VGA (640×480) の JPEG"] -- "Wi-Fi 2.4 GHz、UDP 5104" --> R["PC<br/>host/tools/record.py"]
    R -- "--forward" --> P["方策やビューアー"]
```

XIAO は読み出し中の JPEG を 8 KB ためては UDP で送ります (UDPS 方式)。フレームの完成を待たないので、遅延が短くなります。再送はしません。PC は欠けたフレームを捨て、処理には最新の 1 枚だけを渡します。

## 作者の環境での実測

| 項目 | 値 |
|---|---|
| 解像度 | **VGA (640×480)**、JPEG (品質設定 8)、41 fps 前後 |
| 遅延 (センサーの読み出し開始から PC で 1 枚がそろうまで) | 中央値 26.9〜27.7 ms、95 パーセンタイル 37〜39 ms |
| 欠けたフレーム | 飛行中の録画 26 本で、1 本あたり 0〜2 枚 (1 本だけ 11 枚) |
| 電源を入れてから最初のフレームまで | 5.0 秒 |

XIAO は家庭の共用アクセスポイントにつなぎ、PC は有線でつないでいました。PC 側も Wi-Fi だと、PC の背景の走査で受信が止まることがあります。

## 一度だけ: 送り先を XIAO に保存する

StampFly の電池を抜くたびに XIAO の電源も切れます。そこで送り先と条件を XIAO に保存し、電源が入ればひとりでに送り始めるようにします。

```sh
.venv/bin/python host/tools/xc.py <XIAO の IP> "set fs=640x480 q=8 xclk=20 pll=30,1,2,0,0,10 agg=8192 dst=<PC の IP> port=5104 mode=udps"
.venv/bin/python host/tools/xc.py <XIAO の IP> save      # NVS に残る。消すときは unsave
```

XIAO の IP は、起動時のシリアルログ (`host/tools/serial_log.py`) か、XIAO が毎秒出す放送 (UDP 5009) で分かります。

## カメラの状態を XIAO に聞く

映像が来ないときは、まず XIAO 自身の報告を読みます。シリアルをつなぐ必要はありません。

```sh
.venv/bin/python host/tools/xc.py <XIAO の IP> diag
```

```
ok fw=0.7.0 reset=1 temp_c=54.5 sock_renewals=0 cam=up stage=ok err=ESP_OK attempts=2 ok=2 fail=0 stalls=0 sda=1 scl=1 ... ack=0x3c pid=0x3660 ... why="up"
```

| 項目 | 意味 |
|---|---|
| `cam` | `up` (動作中)、`idle` (受け手がいないので休止中)、`down` (初期化に失敗して再試行中) |
| `stage` | 最後の初期化が止まった段階。`sccb_bus` (制御線が低く掴まれている)、`sccb_no_ack` (どのアドレスも応答しない)、`sensor_id` (応答はあるが ID が対応センサーでない)、`sensor_reset` (ID は読めたがレジスタの書き込みに失敗)、`config`、`ok` |
| `sda` `scl` | 初期化の直前に測ったカメラの制御線 (SCCB) の電圧レベル。何もしていない正常な線は 1 と 1 |
| `bus_recoveries` | SDA が低く掴まれていたので、SCL を 9 回叩いて放させようとした回数 |
| `ack` `pid` | 応答したアドレスと、読めたセンサーの ID (OV3660 は 0x3c と 0x3660) |
| `attempts` `ok` `fail` `stalls` | 起動してからの初期化の回数と成否、動作中に映像が止まって作り直した回数 |
| `temp_c` | チップ内蔵の温度計 |
| `sock_renewals` | 受け手の報告でフレーム番号が進んでいないと分かり、送信ソケットを作り直した回数 |
| `why` | 上の計測から言える理由を 1 行で |

同じ内容は毎秒の放送 (UDP 5009 の JSON) にも入っています。`record.py` は 5 秒間 1 枚も来ないと、その放送から理由を表示します。

ファームウェアは次のように自分で立て直します。

- カメラの初期化に失敗したら、1 秒おきに成功するまでやり直します。XIAO ESP32-S3 Sense にはカメラのリセット線も電源を切る線も無いので、やり直しの前に制御線を調べ、SDA が掴まれていれば SCL を叩いて放させます。
- 動作中に映像が 1 秒止まったら (UDPS。ほかのモードでは 8 秒)、カメラを作り直します。
- 受け手 (`record.py`) は最後に受け取ったフレーム番号を毎秒 XIAO に返します。XIAO は送っているのにその番号が進まないとき、送信ソケットを作り直します。XIAO が毎秒 41 枚送っているのに受け手に 1 個も届かない状態を 2 回見ていて (原因は分かっていません)、どちらも作り直しで直ったためです。
- 受け手からの通信が 10 秒無いと、カメラを止めて Wi-Fi を省電力にします (`cam=idle`)。受け手が現れると 1 秒ほどで映像を始めます。作者の機体では、受け手がいないまま配信し続けるとチップが 91 °C に達し、休止中は 54 °C 前後でした (どちらも USB 給電、無風、室内)。

故障の注入 (`xc.py <IP> "camtest init_fails"`、`"camtest sda_low"`、`"camtest none"`) で、この立て直しを実機で試せます。

## 受ける、見る

```sh
.venv/bin/python host/tools/record.py rec/ --passive               # 受けるだけ。フレームと時刻を rec/ に書く
.venv/bin/python host/tools/record.py rec/ --passive --forward 127.0.0.1:5611   # 別のプロセスにも 1 枚ずつ渡す
.venv/bin/python host/tools/viewer.py --dev <XIAO の IP>           # 窓に表示 (pygame が要る)
```

- `record.py` は、XIAO の時計と PC の時計を ping で合わせ、フレームごとの撮影時刻を PC の時計で書きます。
- XIAO のストリームのポートを開けられるのは 1 つのプロセスだけです。方策など別の処理に映像を渡すときは `--forward` を使います。

## 給電

XIAO の USB を PC につないだまま StampFly ごと動かすと、カメラが見つからないことがありました (3 回とも)。StampFly の電池か、StampFly の USB-C から給電すると 4 回中 3 回見つかりました。カメラを使うときは StampFly 側から給電してください。ファームウェアは、カメラの事象が 1 秒来なければカメラを作り直します。

## レンズの校正

`calib/xiao_intrinsics.json` (VGA 640×480): fx 367.6、fy 367.5、cx 311.3、cy 247.7、k1 −0.088、k2 0.055、水平の画角 82.1°。29 枚、再投影誤差 0.230 px。シミュレーションのカメラはこの値を使っています。

自分の XIAO で求め直すには、`host/tools/checkerboard.py` の市松模様 (内側の角 9 × 6) を画面に出し、XIAO を手で動かして `record.py --passive` で録り、`host/tools/calibrate.py <録画> calib/xiao_intrinsics.json` で求めます。画素が正方形でない画面に出すときは `--aspect` で縦横比を与えます。

## 制御の電文

XIAO は UDP 5000 で 1 行の文字列の指令 (`info`、`get`、`set k=v ...`、`defaults`、`save`、`ping`、`reboot` など) を受けます。認証も暗号化も無いので、信頼できる網の中だけで使ってください。フレームのヘッダーは 44 バイト (`firmware/xiao/main/xcam.h` と `host/xcam/proto.py`) です。
