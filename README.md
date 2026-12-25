# m5-stampfly-fpv-autonomy

M5 StampFly に XIAO ESP32-S3 Sense を載せて FPV 機にし、機体のカメラの映像だけを頼りに、段ボールのゲートを自律飛行でくぐらせるための、ファームウェア、PC 側の道具、シミュレーション環境です。部屋に外部のカメラは置きません。

> **In English:** Autonomous indoor FPV for a 47 g M5 StampFly with a XIAO ESP32-S3 Sense camera. The video goes to a computer over Wi-Fi, a policy trained in a JAX simulator runs there, and the sticks go back over ESP-NOW. No external cameras or motion capture. The vehicle takes off, holds position and has handed its sticks to learned policies on real flights, but **it has not passed the gate yet** (6 policy flights as of 2026-12-26). The documents are in Japanese; code and comments are in English.

| XIAO ESP32-S3 Sense を載せた StampFly | シミュレーションの中で、映像からゲートの角を見つけて (丸印) くぐる |
|---|---|
| <img src="docs/images/hardware/xiao-on-stampfly-oblique.png" width="360" alt="XIAO ESP32-S3 Sense を載せた M5 StampFly"> | <img src="docs/images/sim/gate-corners.gif" width="400" alt="シミュレーションの機体のカメラの映像。ゲートの角に丸印が付き、機体がゲートをくぐる"> |

左は実物の機体です ([取り付けと給電](docs/hardware.md))。右はシミュレーションで、実機の飛行ではありません ([方式](docs/sim/gate-state.md))。

```
                         ESP-NOW                                     USB シリアル
StampFly (Ecosystem + firmware/app) <------> 中継機 ESP32-S3 (firmware/bridge) <------> PC (host/sfa)
   XIAO ESP32-S3 Sense (firmware/xiao) ---- Wi-Fi、UDP、VGA の JPEG 41 fps ---->      PC (host/xcam)
                                                                                     sim/ (学習した方策)
```

必要なのは、機体、XIAO、中継機にする ESP32-S3 の開発ボード、PC、Wi-Fi のアクセスポイント、それに段ボールのゲートです。Raspberry Pi をアクセスポイントにすれば、場所を移しても飛ばせます ([docs/field.md](docs/field.md))。

## いまの到達点 (2026-12-26)

**実機では、まだゲートを通れていません。** 段ボールのゲートを作り、学習した方策にスティックを渡して 6 回飛ばしました。最も惜しかった回は、開口の正面、ゲートの面の 0.21 m 手前で止まりました。直近の回は開口の角まで進み、右の柱に当たりました。毎回の条件、結果、原因の調べは [実機で方策を飛ばした記録](docs/sim/first-flights.md) にあります。

| 部分 | 実機 | シミュレーション |
|---|---|---|
| ESP-NOW での指令とテレメトリ | 離陸、ホバリング、速度指令での前進、U ターン、着陸を飛んだ | SILS (無改変の機体ファームウェア) で、電文の途絶、高さと速度の上限を試験 |
| XIAO の FPV 映像 | 専用のアクセスポイントで 41 fps、壊れたフレーム 0 (機体は床の上)。遅延の中央値は約 27 ms | |
| 方式 1: 映像から直接スティックを出す生徒の方策 | 6 回飛ばして、通過 0 回 | 作者の部屋を背景にして、公称で 0.9 以上、ランダム化で約 0.7 |
| 方式 2: ゲートの角を見つけ、位置を求めて飛ぶ | 角の検出と位置の推定は、実飛行の映像で写真測量と比べて誤差の中央値 3.5〜4.6 cm (ゲートまで 0.3〜0.6 m)。**方策はまだ飛ばしていない** | 作者の機体の重さとモーターの偏りで 0.84、偏りが無ければ 0.96 |

いまは方式 2 に切り替えています。[tAInyPilot](https://www.youtube.com/watch?v=Xip9WiQ0mCw) の構成を参考にしました ([docs/sim/gate-state.md](docs/sim/gate-state.md))。

シミュレーションには、ゲートを輪に並べて周回するコースもあります ([結果](docs/sim/results.md)、[動画](docs/images/sim/student-circuit.gif))。実機では試していません。

### 実機で飛ばして分かったこと

- **機体の重さを測ってください。** 40 g と仮定して訓練していましたが、キッチンスケールで測ると 46.7 g でした。最初の飛行では、方策が高さを保てずに沈みました。スロットルは、ホバーのスロットルとの差で方策に渡すと、重さの違いに強くなります。
- **壊れた JPEG を捨ててください。** OpenCV は、途中で切れた JPEG も 2 枚が混ざった JPEG も、エラーにせず画像として返します。ある飛行では使ったフレームの 15 % が壊れていて、方策は大きなスティックで応じました。libjpeg の警告を失敗として扱うと防げます (`sim/stampfly_fpv/jpeg_strict.py`)。
- **対角のモーターの差を見てください。** 作者の機体は、ホバリング中のデューティーが対角で 0.91 と 0.65 に分かれることがあります。シミュレーションでは、これを直すほうが、訓練を足すより成功率を大きく上げます。
- **ゲートを載せた台の上では、下向きの距離センサーが天板を測ります。** 開口の中では高さの値を信用できません。
- **家の 2.4 GHz を共用しないでください。** 専用のアクセスポイントでは壊れたフレームが 0、共用したときは 42 % でした。

## 段ボールのゲート

正方形の枠を段ボールで作り、小さなテーブルか丸椅子の上に固定します。作者のゲートの寸法です。

| 項目 | 値 |
|---|---|
| 開口 | 41 cm × 41 cm |
| 枠の幅 | 5.3 cm (外側は約 52 cm 四方) |
| 枠の奥行き | 4.8 cm |
| 台 | 30 cm 四方、高さ 52 cm のサイドテーブル |

離陸した高さ (約 0.5 m) からカメラにゲート全体が入るように、台の高さは 40〜60 cm にしてください。別の台に載せるときは、`sim/configs/setups/gate_on_stand.yaml` を写して、測った寸法を書きます。色や目印は要りません。

## 始め方

```sh
git clone --recursive https://github.com/yuiseki/m5-stampfly-fpv-autonomy.git
cd m5-stampfly-fpv-autonomy
cp local.env.example local.env                                       # 3 台の MAC
cp firmware/xiao/main/secrets.h.example firmware/xiao/main/secrets.h # XIAO の Wi-Fi
scripts/build.sh vehicle && scripts/flash.sh vehicle --erase         # ESP-IDF v5.5.2
scripts/build.sh bridge  && scripts/flash.sh bridge
scripts/build.sh xiao    && scripts/flash.sh xiao
```

飛ばすのは、操縦者がその回の飛行を承認したときだけです。離陸する道具は `--i-have-approval` を付けないと動きません。StampFly の USB ケーブルは抜いてから飛ばしてください。PC からの電文が 0.3 秒途絶えると機体はその場でホバリングし、2 秒で着陸します (スティックモードでは 0.1 秒で位置保持へ戻ります)。

## 方策は自分で育てる

方式 2 の学習済みの重みは配っていません。機体の脳を自分で作るところが、いちばん面白いからです。機体の重さ、ゲートの寸法、飛ばす場所も人によって違います。訓練は GPU 1 枚で回せて、機体が無くても始められます。

1. [シミュレーション環境を用意する](docs/sim/setup.md)
2. [ゲートの角を見つけるネットワークと、方策を訓練する](docs/sim/gate-state.md#自分で訓練する)
3. 描画した映像から操縦までを通しで試す (`sim/scripts/closed_loop_gate.py`)
4. 機体を手で持って、位置が正しく出るかを見る (`sim/scripts/watch_gate.py`)
5. 飛ばす (`sim/scripts/fly_policy.py`)

**ゲートの映っていない場所で、方策にスティックを渡さないでください。** 方式 1 の生徒は、ゲートが見えないと全力で前進するスティックを出します。

## ドキュメント

| 文書 | 中身 |
|---|---|
| [docs/setup.md](docs/setup.md) | 用意するもの、ビルド、書き込み、試験 |
| [docs/hardware.md](docs/hardware.md) | XIAO の取り付けと給電 |
| [docs/flying.md](docs/flying.md) | ESP-NOW で飛ばす道具、スティックモード、安全の仕組み、作者が変えた設定、電文 |
| [docs/field.md](docs/field.md) | Raspberry Pi とノート PC で、場所を移して飛ばす構成と、出先での書き込み |
| [docs/sim/gate-state.md](docs/sim/gate-state.md) | ゲートの角から位置を求めて飛ぶ方式 (角の検出、状態推定、方策) と、その訓練の手順 |
| [docs/sim/first-flights.md](docs/sim/first-flights.md) | 実機で方策を飛ばした記録。失敗と原因 |
| [docs/sim/real-room.md](docs/sim/real-room.md) | 飛ばす部屋を写真から復元して、シミュレーターの背景にする |
| [docs/camera.md](docs/camera.md) | XIAO の映像の送り方、受け方、映像が来ないときの調べ方、レンズの校正 |
| [docs/sim/](docs/sim/setup.md) | シミュレーション環境、教師と生徒の学習、評価、SILS での閉ループ、実機で方策を動かす道具、sim と実機の差 |

## ディレクトリ

| 場所 | 中身 |
|---|---|
| `ecosystem/` | [StampFly Ecosystem](https://github.com/M5Fly-kanazawa/stampfly_ecosystem) (サブモジュール、f0041b76、無改変) |
| `firmware/app/` | Ecosystem の拡張口に差し込む機体のアプリ (ESP-NOW の受信、指令、途絶えたときの処理) |
| `firmware/bridge/` | 中継機のファームウェア |
| `firmware/xiao/` | XIAO のカメラのファームウェア |
| `firmware/patches/` | 機体のビルドで写しに当てる差分 (加速度計 ±16 g) |
| `protocol/` | ESP-NOW の電文の定義 |
| `host/` | PC 側の Python (`sfa`: 指令とテレメトリ、`xcam`: 映像の受信) と道具 |
| `calib/` | XIAO のレンズの校正値 |
| `viz/` | ブラウザで機体の姿勢を見るビジュアライザー |
| `sim/` | シミュレーション環境、訓練と評価の道具、評価の結果、初期の方式の方策 |

## ライセンス

Apache-2.0 ([LICENSE](LICENSE))。StampFly Ecosystem (MIT) から移植した部分、Espressif の esp32-camera (Apache-2.0、変更あり)、ビジュアライザーの 3D モデル (MIT) の表示は [NOTICE](NOTICE) にあります。
