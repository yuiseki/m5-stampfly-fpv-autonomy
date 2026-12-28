# 準備、ビルド、書き込み

[English](setup.md) | 日本語

## 用意するもの

| もの | 用途 |
|---|---|
| M5 StampFly | 機体。StampFly Ecosystem のファームウェアに、このリポジトリのアプリを足して書き込む |
| [Seeed Studio XIAO ESP32-S3 Sense](https://www.seeedstudio.com/XIAO-ESP32S3-Sense-p-5639.html) (カメラ OV3660、ピンヘッダーはんだ付け済み) | FPV カメラ。StampFly に載せ、映像を Wi-Fi (UDP) で PC へ送る |
| [Grove to デュポン メス ケーブル](https://docs.m5stack.com/ja/accessory/cable/Grove_to_Dupont)、絶縁テープ | StampFly の Grove コネクタから XIAO へ 5 V を給電する |
| ESP32-S3 の開発ボード (USB ネイティブのもの。作者は M5Stamp-S3Bat、2026-12-25 までは M5Stack AtomS3R) | 中継機。PC に USB でつなぎ、ESP-NOW で StampFly と話す |
| PC (Linux で確かめた) | ビルド、書き込み、指令、映像の受信、学習 |
| 2.4 GHz の Wi-Fi のアクセスポイント | XIAO の映像の経路。PC は有線でつなぐと遅延の揺れが小さい |

XIAO の取り付け方と給電の配線は [hardware.ja.md](hardware.ja.md) にあります。XIAO とケーブルの分だけ、機体は素の StampFly より重くなります。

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
scripts/build.sh vehicle   # StampFly: 差分を当てた Ecosystem の写し + firmware/app → build/vehicle
scripts/build.sh bridge    # 中継機 → build/bridge
scripts/build.sh xiao      # XIAO → build/xiao
```

サブモジュールは書き換えません。`vehicle` は、Ecosystem の機体ファームウェアを `build/eco` に写し、そこへ次の 3 つの差分を当ててからビルドします。

| `firmware/patches/` の差分 | 働き |
|---|---|
| `bmi270-acc16g.patch` | 加速度計の範囲を ±8 g から ±16 g に広げる。XIAO を載せた機体では、±8 g のままだとモーターの振動で上下の加速度の平均がずれ、ホバリング中に徐々に沈んだ |
| `mixer-priority.patch` | モーターが上限に達したら、向き、推力の順に譲り、ロールとピッチを保つ |
| `floor-step.patch` | 下向きの距離の急な変化 (丸椅子、ルームランナー) を、落下ではなく床の変化とみなす |

(`sils-stool.patch` は、シミュレーションの機体だけに使います。)

## 書き込み

```sh
scripts/flash.sh vehicle --erase   # 初回だけ --erase (前のファームウェアの NVS が残っていると起動しない)
scripts/flash.sh vehicle
scripts/flash.sh bridge
scripts/flash.sh xiao
```

書き込み先は `local.env` の MAC (USB のシリアル番号) で名指しします。ほかの機器の MAC と同じなら止まります。Linux 以外では `PORT=<シリアルポート>` で直接指定してください。

`--erase` を付けなければ、機体に保存したパラメーターは残ります。

StampFly に書き込んだら、飛ばす前に必ず USB ケーブルを抜いてください。

## 試験

```sh
.venv/bin/python -m pytest -q host/tests dashboard/tests   # PC 側 (電文、指令、飛行の筋書き、映像の受信)
make -C firmware/app/test test                  # 機体のアプリの論理 (PC の上で)
make -C protocol/test test                      # 電文の配置
```

シミュレーションと学習の準備は [sim/setup.ja.md](sim/setup.ja.md) にあります。

## ビルドしたあとに測った値

作者の機器での値です。自分の機器と比べる目安にしてください。

| 測ったもの | 結果 |
|---|---|
| XIAO のファームウェア。床の上、USB 給電 (2026-12-06) | 8 秒で 333 フレーム (41.5 fps)、欠け 0。遅延の中央値 25.5 ms、95 パーセンタイル 35.0 ms |
| 機体のファームウェア。中継機を通して、電池なしの USB 給電 (2026-12-06) | テレメトリは 10 秒で 501 フレーム (50.1 Hz)、欠け 0。PING は 100 回すべて返り、中央値 5.2 ms、95 パーセンタイル 14.9 ms |
| `fly_hover.py --hold 10`、目標の高さ 0.5 m、同じ電池で 3 回 (2026-12-06) | 1 回目の床までの距離は 0.46〜0.66 m。標準偏差は 0.05、0.049、0.036 m |
| 中継機を M5Stamp-S3Bat にして、機体は床の上で電池 (2026-12-25) | PING は 200 回すべて返り、中央値 3.8 ms、95 パーセンタイル 7.5 ms、最大 24.6 ms。テレメトリは 60 秒で 3,000 フレーム、欠け 0 |
