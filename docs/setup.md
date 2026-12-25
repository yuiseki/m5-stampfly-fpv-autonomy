# 準備、ビルド、書き込み

## 用意するもの

| もの | 用途 |
|---|---|
| M5 StampFly | 機体。StampFly Ecosystem のファームウェアに、このリポジトリのアプリを足して書き込む |
| Seeed Studio XIAO ESP32-S3 Sense (カメラ OV3660、ピンヘッダーはんだ付け済み) | FPV カメラ。StampFly に載せ、映像を Wi-Fi (UDP) で PC へ送る |
| [Grove to デュポン メス ケーブル](https://docs.m5stack.com/ja/accessory/cable/Grove_to_Dupont)、絶縁テープ | StampFly の Grove コネクタから XIAO へ 5 V を給電する |
| ESP32-S3 の開発ボード (USB ネイティブのもの。作者は M5Stamp-S3Bat、2026-12-25 までは M5Stack AtomS3R) | 中継機。PC に USB でつなぎ、ESP-NOW で StampFly と話す |
| PC (Linux で確かめた) | ビルド、書き込み、指令、映像の受信、学習 |
| 2.4 GHz の Wi-Fi のアクセスポイント | XIAO の映像の経路。PC は有線でつなぐと遅延の揺れが小さい |

XIAO の取り付け方と給電の配線は [hardware.md](hardware.md) にあります。XIAO とケーブルの分だけ、機体は素の StampFly より重くなります。

## ソフトウェア

```sh
git clone --recursive https://github.com/yuiseki/m5-stampfly-fpv-autonomy.git
cd m5-stampfly-fpv-autonomy
cp local.env.example local.env                                   # 3 台の MAC を書く
cp firmware/xiao/main/secrets.h.example firmware/xiao/main/secrets.h   # XIAO がつなぐ Wi-Fi の SSID とパスワード
```

`local.env` と `secrets.h` は Git の管理外です。コミットしないでください。

ESP-IDF は v5.5.2 を `~/esp/esp-idf-v5.5.2` に置きます (別の場所なら `IDF_PATH` で指定)。StampFly Ecosystem のリリースと同じ版で、新しい版では上流のソースの警告がエラーになって通りません。

PC 側の Python:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r host/requirements.txt
```

## ビルド

```sh
scripts/build.sh vehicle   # StampFly: Ecosystem (サブモジュール、無改変) + firmware/app → build/vehicle
scripts/build.sh bridge    # 中継機 → build/bridge
scripts/build.sh xiao      # XIAO → build/xiao
```

3 つとも v5.5.2 でビルドが通ることを確かめています。v5.5.2 でビルドした XIAO のファームウェアは、`scripts/flash.sh xiao` で書き込み、地上で動くことを確かめました (2026-12-06、USB 給電、カメラ OV3660 を検出、8 秒で 333 フレーム、41.5 fps、欠けたフレーム 0、遅延の中央値 25.5 ms、95 パーセンタイル 35.0 ms)。作者が飛行で使った XIAO のファームウェアは v5.5.5 でビルドしたものです。

機体のファームウェア (`scripts/build.sh vehicle`、±16 g) も、このリポジトリから `scripts/flash.sh vehicle` (`--erase` なし) で書き込み、地上で確かめました (2026-12-06、電池なしの USB 給電)。NVS に保存してあった `altitude.vel.kp` 0.24、`hover.thrust_corr` 1.224 は書き込み後も残りました。中継機を通したテレメトリは 10 秒で 501 フレーム (50.1 Hz)、欠け 0。PING の往復は 100 回すべて返り、中央値 5.2 ms、95 パーセンタイル 14.9 ms でした。続けて `fly_hover.py --hold 10` で 10 秒のホバリングを 1 回飛び、自分で着陸しました (目標の高さ 0.5 m、ToF の高さ 0.46〜0.66 m、標準偏差 0.05 m、推定の水平のずれ 0.17 m、電池 3.88 V から 3.79 V)。同じ電池で 2 回目、3 回目も飛び切り、標準偏差は 0.049 m、0.036 m でした (3 回目の電池は 3.70 V から 3.60 V)。どちらも、[flying.md](flying.md#xiao-を載せた機体で作者が変えた設定) の 0.02 m (同じ設定で、もとの作業場所でビルドしたファームウェア) より揺れが大きく、原因は分かっていません。2 つのファームウェアのソースは、コメントを除いて同じです。

中継機を M5Stamp-S3Bat に替えたときも、同じ `build/bridge` がそのまま動きました (2026-12-25、機体は電池で床に置いた状態)。PING の往復は 200 回すべて返り、中央値 3.8 ms、95 パーセンタイル 7.5 ms、最大 24.6 ms、テレメトリは 60 秒で 3,000 フレーム (50.0 Hz)、欠け 0、機体側の受信強度は −33〜−34 dBm でした。飛行中はまだ測っていません。

`vehicle` は、Ecosystem の機体ファームウェアを `build/eco` に写し、加速度計の範囲を ±8 g から ±16 g に広げる差分 (`firmware/patches/bmi270-acc16g.patch`) を当ててからビルドします。XIAO を載せた機体では、±8 g のままだとモーターの振動で上下の加速度の平均がずれ、ホバリング中に徐々に沈みました。

## 書き込み

```sh
scripts/flash.sh vehicle --erase   # 初回だけ --erase (前のファームウェアの NVS が残っていると起動しない)
scripts/flash.sh vehicle
scripts/flash.sh bridge
scripts/flash.sh xiao
```

書き込み先は `local.env` の MAC (USB のシリアル番号) で名指しします。ほかの機器の MAC と同じなら止まります。Linux 以外では `PORT=<シリアルポート>` で直接指定してください。

StampFly に書き込んだら、飛ばす前に必ず USB ケーブルを抜いてください。

## 試験

```sh
.venv/bin/python -m pytest -q host/tests        # PC 側 (電文、指令、飛行の筋書き、映像の受信)
make -C firmware/app/test test                  # 機体のアプリの論理 (PC の上で)
make -C protocol/test test                      # 電文の配置
```

シミュレーションと学習の準備は [sim/setup.md](sim/setup.md) にあります。
