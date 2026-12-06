# m5-stampfly-fpv-autonomy

M5 StampFly に XIAO ESP32-S3 Sense を載せて FPV 機にし、PC から ESP-NOW で飛行の指令を送って自律飛行させるための、ファームウェア、PC 側の道具、シミュレーション環境です。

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
| XIAO の FPV 映像 | 飛行中に、遅延の中央値 約 27 ms、41 fps 前後で PC に届いた |
| sim2real の方策 | シミュレーションの中だけ。画像だけで飛ぶ生徒方策は、1 ゲートの公称条件で成功率 0.98。まだ実機に送ったことはない |

学習した方策を実機で使うには、まだ 2 つ足りません。方策の出力は Angle モードのスティックですが、いまの ESP-NOW の電文は速度の目標だけです。また、XIAO を載せた機体の質量、重心、遅延などが未計測です ([docs/sim/sim2real-gaps.md](docs/sim/sim2real-gaps.md))。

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

飛ばすのは、操縦者がその回の飛行を承認したときだけです。離陸する道具は `--i-have-approval` を付けないと動きません。StampFly の USB ケーブルは抜いてから飛ばしてください。PC からの電文が 0.3 秒途絶えると機体はその場でホバリングし、2 秒で着陸します。

## ドキュメント

| 文書 | 中身 |
|---|---|
| [docs/setup.md](docs/setup.md) | 用意するもの、ビルド、書き込み、試験 |
| [docs/hardware.md](docs/hardware.md) | XIAO の取り付けと給電 |
| [docs/flying.md](docs/flying.md) | ESP-NOW で飛ばす道具、安全の仕組み、作者が変えた設定、電文 |
| [docs/camera.md](docs/camera.md) | XIAO の映像の送り方、受け方、レンズの校正 |
| [docs/sim/](docs/sim/setup.md) | シミュレーション環境、教師と生徒の学習、評価、SILS との比較、sim と実機の差 |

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
