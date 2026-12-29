# ダッシュボード: 小さな画面に、FPV 映像とテレメトリをその場で

[English](README.md) | 日本語

ドローンのカメラの映像と機体の状態を、Raspberry Pi の小さな画面にその場で出します。デスクトップもブラウザーも使わず、Python が画面へ直接、毎秒 30 回描きます。

<img src="images/stampfly-in-hand.webp" width="720" alt="Raspberry Pi の前で、手に持った StampFly の向きを変えている。小さな画面に、カメラの映像、それに合わせて動く水平線、テレメトリが出ている">

手に持った StampFly が、VGA (640×480)、41 fps の映像を Wi-Fi で、毎秒 50 回のテレメトリを ESP-NOW で送っています。左上の小さな基板が中継機で、画面の付いた Raspberry Pi 5 につながっています。

## 画面の見方

![ダッシュボードの画面。左上に水平線を重ねたカメラの映像、右に状態、電池、高さ、通信、下に 4 つのモーターと 2 つのグラフ](images/screenshot.png)

(この画像の数字は、実機の飛行の記録です。映像の部分は、シミュレーターの動画です。12 fps なので、赤く警告が出ています。)

| 場所 | 出るもの |
|---|---|
| カメラ | その場の映像と、機体の姿勢から求めた水平線。線と映像が一緒に動かないときは、どちらかがおかしい |
| 状態 | 飛行中かどうか、飛行モード、電池、高さ、速さ、姿勢 |
| 電池 | 緑。3.75 V 未満は橙 (飛び始めるには弱い)、3.4 V 未満は赤 (すぐ着陸)。USB 給電のときは USB と出る |
| 通信 | テレメトリと映像の毎秒の回数、受信強度。足りないと赤くなる。1 秒途絶えると、古い値を残さず、途絶えたと表示する |
| モーター | 上から見た 4 つの位置 (上が機首)。92 % を超えると橙、上限で赤 |
| グラフ | 直近 30 秒の高さと、ヨーの力 (対角のモーターの組どうしの差)。片方の組が上限に近いと、機体を安定させる余力が無い |

5 分間なにも届かないと、文字が画面の中を跳ね回ります。画面に触るか、テレメトリか映像が届くと戻ります。

見るだけの道具です。機体には、接続を保つ信号しか送りません。

## ドローンなしで試す

Python のあるコンピューターなら、どれでも動きます。架空の飛行とシミュレーターの映像を使い、5 秒後の画面を画像に書き出します。

```sh
git clone https://github.com/yuiseki/m5-stampfly-fpv-autonomy.git
cd m5-stampfly-fpv-autonomy
python3 -m venv .venv
.venv/bin/pip install -r host/requirements.txt
.venv/bin/python -m dashboard --demo --png shot.png --seconds 5
```

画面の付いた Raspberry Pi では、`--png` と `--seconds` を外すと画面に出ます。Ctrl-C で終わります。

```sh
.venv/bin/python -m dashboard --demo
```

## ドローンと使う

```mermaid
flowchart LR
    subgraph drone["ドローン"]
        X["XIAO ESP32-S3 Sense"]
        S["StampFly"]
    end
    B["中継機<br/>ESP32-S3"]
    subgraph pi["Raspberry Pi"]
        R["relay.py"] -- "UDP 5611" --> D["dashboard"]
        D --> F["/dev/fb0"]
    end
    X -- "Wi-Fi: VGA (640×480)、41 fps" --> R
    S -- "ESP-NOW: テレメトリ、毎秒 50 回" --> B -- "USB" --> D
```

[docs/setup.ja.md](../docs/setup.ja.md) の機体と中継機、[docs/field.ja.md](../docs/field.ja.md#準備) のアクセスポイントにした Raspberry Pi が要ります。

```sh
scripts/field_pi.sh watch               # アクセスポイントと映像
scripts/field_pi.sh dashboard           # 画面に出す (dashboard off で消す)
```

機体の電源はいつ入れても切ってもよく、中継機もいつ抜き挿ししてもかまいません。

このスクリプトを使わないときは、次の 2 つを動かします。1 つ目が映像を受けて渡します。

```sh
.venv/bin/python host/tools/relay.py 127.0.0.1:5611
.venv/bin/python -m dashboard
```

中継機を使えるプログラムは一度に 1 つだけです。同じ Raspberry Pi から飛ばすときは、先にダッシュボードを止めるか、飛行ツールの横に出します (`scripts/field_pi.sh dashboard beside`、[docs/field.ja.md](../docs/field.ja.md))。横に出すと、中継機は飛行ツールが使い、テレメトリをダッシュボードへ渡します。表示したままの飛行は、まだ試していません。

[カメラ](../firmware/xiao/README.ja.md) だけでも使えます。映像の横には「NO TELEMETRY」と出ます。

## 部品表

動画に写っている、手持ちの装置の部品です。電池で動くので、一式を片手で持てます。

| 部品 | 備考 |
|---|---|
| Raspberry Pi 5、4 GB か 8 GB | 作者のものは 4 GB。ダッシュボードにも、[方策を飛ばす](../docs/field.ja.md) のにも足りる |
| [OSOYOO 3.5 インチ HDMI タッチスクリーン、480×320、抵抗膜式](https://osoyoo.store/ja-jp/products/osoyoo-hdmi-3-5-inch-for-raspberry-pi-2-3-4-5) | GPIO のピンに載せる。HDMI の変換基板も付属。[メーカーの説明](https://osoyoo.com/2024/02/01/how-to-use-osoyoo-3-5hdmi-resistive-touchscreen-with-bookworm%ef%bc%86trixieversion-2025-10-01-and-earlier/) (デスクトップ用。デスクトップを使わない設定は下) |
| [Geekworm X1200、Raspberry Pi 5 用 UPS HAT](https://geekworm.com/products/x1200) | 5.1 V、5 A。Raspberry Pi の下に付くので、ピンを画面に使える。[Wiki](https://wiki.geekworm.com/X1200) |
| 18650 の電池 2 本 | X1200 には付属しない。保護回路の無い、フラットトップのものを使う。先に [安全の注意](https://wiki.geekworm.com/X1200) を読むこと |
| microSD カード | Raspberry Pi OS を入れる |
| アクセスポイントになれる USB の Wi-Fi アダプター | カメラ専用のネットワークに使う。作者のものは Realtek RTL8821AU。内蔵の Wi-Fi は家のネットワークに使える |
| 中継機 (USB ネイティブの ESP32-S3 の基板) | 作者は M5Stamp-S3Bat。[docs/setup.ja.md](../docs/setup.ja.md) を参照 |

ドローンの部品は [トップの README](../README.ja.md#用意するもの) にあります。机の上で見るだけなら、UPS と電池は要りません。Raspberry Pi 5 用の電源があれば動きます。

## 画面の設定

パネルは 480×320 です。Raspberry Pi は HDMI に 720×480 を出し、画面の側が縮めて表示します。ダッシュボードは、いつも 720×480 で描きます。

デスクトップも、メーカーのドライバーも要りません。作者の Raspberry Pi (Debian 13 を元にした Raspberry Pi OS) の設定は、これだけです。

1. `/boot/firmware/config.txt` に、タッチパネルの設定を書きます。

   ```
   dtparam=spi=on
   dtoverlay=ads7846,cs=1,penirq=25,penirq_pull=2,speed=50000,keep_vref_on=0,swapxy=0,pmax=255,xohms=150,xmin=200,xmax=3900,ymin=200,ymax=3900
   ```

2. `/boot/firmware/cmdline.txt` の 1 行の最後に、解像度を書き足します。

   ```
   video=HDMI-A-1:720x480@60
   ```

3. ユーザーを `video` (画面)、`tty` (文字カーソルを消す)、`input` (タッチ)、`dialout` (中継機) のグループに入れて、再起動します。

   ```sh
   sudo usermod -aG video,tty,input,dialout $USER
   ```

`/dev/fb0` として見え、1 画素が 16 か 32 ビットなら、ほかの画面でも使えます。画面の大きさに合わせて伸び縮みするので、縦横比が 3:2 の画面が向いています。

- テキストのコンソールか SSH から動かしてください。デスクトップが動いていると、同じ画面に重ねて描いてしまいます。
- Raspberry Pi 5 では、毎秒 30 回の描画で CPU 1 コアの 5 割ほどです。

## オプション

| オプション | 意味 |
|---|---|
| `--demo` | 架空の飛行とシミュレーターの映像。機器は要らない |
| `--replay ファイル` | ドローンの代わりに、飛行の記録 (`flights/*.csv`) を流す |
| `--view ファイル` | カメラの代わりに、動画のファイルを流す |
| `--png ファイル --seconds N` | N 秒後の画面を画像に書く。画面は要らない |
| `--port`、`--frames` | 中継機のシリアルポートと、映像の届く場所。どちらも普通は指定しなくてよい |
| `--telem` | 中継機には触らず、飛行ツールが渡すテレメトリを表示する (`fly_policy.py --telem-to`) |
| `--fps` | 毎秒の描画の回数 (30) |
| `--fb` | フレームバッファー (`/dev/fb0`) |
| `--saver N` | なにも届かなくなってから、スクリーンセーバーまでの秒数 (300)。0 なら出さない |
| `--logo ファイル` | スクリーンセーバーの文字の代わりに使う、透明部分のある PNG |

## ファイル

| ファイル | 中身 |
|---|---|
| `__main__.py` | オプションと描画の繰り返し |
| `model.py` | いま分かっていること。受信するスレッドと描画が共有する |
| `inputs.py` | 中継機、映像、タッチ、記録の再生、デモ |
| `draw.py`、`layout.py` | 画面の絵と、大きさや色。**見た目を変えるなら、ここから** |
| `screen.py` | Linux のフレームバッファー |
| `screensaver.py` | 跳ね回る文字 |
| `tests/` | `.venv/bin/python -m pytest dashboard/tests` |

別のドローンのデータを出すには、`inputs.py` に関数を足し、`demo()` と同じ項目を `model.on_telem()` に、画像を 1 枚ずつ `model.on_jpeg()` に渡します。
