# m5-stampfly-fpv-autonomy

M5 StampFly に XIAO ESP32-S3 Sense を載せて FPV 機にし、PC から ESP-NOW で飛行の指令を送って自律飛行させるための、ファームウェア、PC 側の道具、シミュレーション環境です。

| XIAO ESP32-S3 Sense を載せた StampFly | シミュレーションの中で、生徒方策 (FPV の画像だけで飛ぶ) がゲートを周回する |
|---|---|
| <img src="docs/images/hardware/xiao-on-stampfly-oblique.png" width="360" alt="XIAO ESP32-S3 Sense を載せた M5 StampFly"> | <img src="docs/images/sim/student-circuit.gif" width="480" alt="シミュレーションの中で 12 ゲートの周回コースを飛ぶ生徒方策"> |

左は実物の機体です ([取り付けと給電](docs/hardware.md))。右はシミュレーションで、実機の飛行ではありません ([結果](docs/sim/results.md))。

```
                         ESP-NOW                                     USB シリアル
StampFly (Ecosystem + firmware/app) <------> 中継機 ESP32-S3 (firmware/bridge) <------> PC (host/sfa)
   XIAO ESP32-S3 Sense (firmware/xiao) ---- Wi-Fi、UDP、VGA の JPEG 41 fps ---->      PC (host/xcam)
                                                                                     sim/ (学習した方策)
```

必要なのは、機体、XIAO、中継機にする ESP32-S3 の開発ボード、PC、Wi-Fi のアクセスポイントだけです。部屋に外部のカメラを置く必要はありません。

## いまできること

| 部分 | 状態 |
|---|---|
| ESP-NOW での指令とテレメトリ | 作者の XIAO 付き機体で、離陸、10 秒のホバリング、速度指令での前進、0.5 m の U ターン、着陸を飛んだ。位置と速度は機体の光学フローで保つ |
| スティックでの操縦 (スティックモード) | PC から Angle モードのスティック (方策の出力と同じ形) を送って飛ばせる。作者の機体で、スティックでの 2 秒の定点ホバーと、前へ 0.17 m の移動を 1 回ずつ飛んだ。位置保持への復帰、電文の途絶、高さと速度の上限は SILS (無改変の機体ファームウェア) で試験している |
| XIAO の FPV 映像 | 飛行中に、遅延の中央値 約 27 ms、41 fps 前後で PC に届いた。XIAO はカメラが動かない理由を自分で報告し、復旧を試みる |
| sim2real の方策 | シミュレーションと SILS の閉ループまで。速度を抑えた生徒方策 (画像だけで飛ぶ) は、1 ゲートの公称条件で成功率 0.99、SILS の閉ループ (無改変の機体ファームウェア、本物の電文) では、推定速度で前進スティックを抑える仕組みを入れて、16 回中 15 回を方策が最後まで操縦してくぐった (抑えなしでは 16 回中 10 回、機体の速度の見張りが手前でスティックを打ち切る)。実機では、実際の映像で方策を動かして出力を記録するところ (シャドー実行) まで。方策にスティックを渡して飛ばしたことはまだない |

シミュレーションには、ゲートを輪に並べて周回するコースもあります。周回用に追加学習した生徒方策は、12 ゲートの輪を 2 周するコースを公称条件で 64 回中 63 回完走しました (ランダム化すると 0.61。[docs/sim/results.md](docs/sim/results.md)、動画は `sim/results/replays/student_circuit_3d.mp4`)。この生徒は SILS でも実機でも試していません。

学習した方策を実機で飛ばす道具 (`sim/scripts/fly_policy.py`) があります。2026-12-08 に実機で 3 回飛ばしましたが、ゲートはまだ通れていません。方策は高さを保てずに沈みました。原因は、環境の機体が実機より軽く (推力が強く) 作られていたことでした ([docs/sim/first-flights.md](docs/sim/first-flights.md)、[docs/sim/sim2real-gaps.md](docs/sim/sim2real-gaps.md))。ゲートの映っていない映像では、方策は全力で前進するスティックを出します。ゲートの無い場所で方策にスティックを渡さないでください。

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

## ドキュメント

| 文書 | 中身 |
|---|---|
| [docs/setup.md](docs/setup.md) | 用意するもの、ビルド、書き込み、試験 |
| [docs/hardware.md](docs/hardware.md) | XIAO の取り付けと給電 |
| [docs/flying.md](docs/flying.md) | ESP-NOW で飛ばす道具、スティックモード、安全の仕組み、作者が変えた設定、電文 |
| [docs/field.md](docs/field.md) | Raspberry Pi とノート PC で、場所を移して飛ばす構成と、出先での書き込み |
| [docs/sim/gate-state.md](docs/sim/gate-state.md) | ゲートの角から位置を求めて飛ぶ方式 (角の検出、状態推定、方策) |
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
| `sim/` | シミュレーション環境、学習済みの方策、評価の結果 |

## ライセンス

Apache-2.0 ([LICENSE](LICENSE))。StampFly Ecosystem (MIT) から移植した部分、Espressif の esp32-camera (Apache-2.0、変更あり)、ビジュアライザーの 3D モデル (MIT) の表示は [NOTICE](NOTICE) にあります。
