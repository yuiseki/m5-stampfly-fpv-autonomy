# XIAO の FPV 映像

```
XIAO (OV3660、VGA の JPEG)  --Wi-Fi 2.4 GHz、UDP 5104-->  PC  host/tools/record.py
```

XIAO は読み出し中の JPEG を 8 KB ためては UDP で送ります (UDPS 方式)。フレームの完成を待たないので、遅延が短くなります。再送はしません。PC は欠けたフレームを捨て、処理には最新の 1 枚だけを渡します。

## 作者の環境での実測

| 項目 | 値 |
|---|---|
| 画像 | 640 × 480、JPEG (品質設定 8)、41 fps 前後 |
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

`calib/xiao_intrinsics.json` (VGA): fx 367.6、fy 367.5、cx 311.3、cy 247.7、k1 −0.088、k2 0.055、水平の画角 82.1°。29 枚、再投影誤差 0.230 px。シミュレーションのカメラはこの値を使っています。

自分の XIAO で求め直すには、`host/tools/checkerboard.py` の市松模様 (内側の角 9 × 6) を画面に出し、XIAO を手で動かして `record.py --passive` で録り、`host/tools/calibrate.py <録画> calib/xiao_intrinsics.json` で求めます。画素が正方形でない画面に出すときは `--aspect` で縦横比を与えます。

## 制御の電文

XIAO は UDP 5000 で 1 行の文字列の指令 (`info`、`get`、`set k=v ...`、`defaults`、`save`、`ping`、`reboot` など) を受けます。認証も暗号化も無いので、信頼できる網の中だけで使ってください。フレームのヘッダーは 44 バイト (`firmware/xiao/main/xcam.h` と `host/xcam/proto.py`) です。
