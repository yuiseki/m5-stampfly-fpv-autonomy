# m5-stampfly-fpv-autonomy

[English](README.md) | 日本語

<a href="https://www.youtube.com/watch?v=I2kXj1D0ipA"><img src="https://i.ytimg.com/vi/I2kXj1D0ipA/maxresdefault.jpg" width="640" alt="動画を見る: NO PILOT. JUST MILK."></a>

動画 (2 分 27 秒)。このプロジェクトのきっかけになった [Saqoosha さんの tAInyPilot の動画](https://www.youtube.com/watch?v=zEC9wYqgUk4) への、愛をこめたパロディです。

手のひらサイズのドローンの、屋内 FPV 自律飛行です。[M5 StampFly](https://docs.m5stack.com/ja/app/StampFly) (全部載せて 47 g) に [XIAO ESP32-S3 Sense](https://www.seeedstudio.com/XIAO-ESP32S3-Sense-p-5639.html) のカメラを載せ、機体自身の映像とセンサーだけを頼りに、牛乳パックで作ったゲートをくぐります。外部のカメラもモーションキャプチャーも、ゲートの目印も使いません。

飛ばす方策はすべてシミュレーションで訓練し、Raspberry Pi 5 かノート PC で動かします。ファームウェア、無線の通信、シミュレーター、訓練、飛行の道具が、すべてこのリポジトリに入っています。

| XIAO ESP32-S3 Sense を載せた StampFly | 初めて実物のゲートをくぐったとき (2026-12-26) |
|---|---|
| <img src="docs/images/hardware/xiao-on-stampfly-oblique.png" width="360" alt="XIAO ESP32-S3 Sense を載せた M5 StampFly"> | <img src="docs/images/real/first-pass.gif" width="480" alt="部屋の中で浮いている小さなドローンが、丸椅子に載せた牛乳パックの四角いゲートをくぐり、向こう側で上昇する"> |

誰も操縦していません。ドローンが自分の映像からゲートを見つけています ([仕組み](#仕組み)、[取り付けと給電](docs/hardware.ja.md))。速さは実際のままです。スマートフォンの動画を切り抜き、揺れを抑えています。

## いまの到達点 (2026-12-28)

| 課題 | 実機 | シミュレーション |
|---|---|---|
| 離陸し、ゲートを見つけ、1 回くぐって、向こう側に着陸する | できた。2026-12-27 の 10 飛行のうち 8 回通過 (計算はすべて Raspberry Pi 5)。最後の 2 回は、ゲートに触れず、通過後の急な上昇も無かった | 40 回中 40 回 |
| 同じゲートを、横を回って 3 周する | 2 回できた。2026-12-28 の 10 回目は 15.6 秒で 3 回くぐり、着陸に失敗した。2026-12-31 は、角だけの方式の最初の飛行で 3 回くぐり、ゲートの手前に着陸した | 角だけの方式は、実機のファームウェアのシミュレーションで、着陸まで含めて 24 回中 23 回。以前の方式は、部屋の模型で 120 回中 119 回 (9 回目の飛行の前)。実機のファームウェアをシミュレーターで飛ばすと、離陸地点への着陸まで含めて 60 回中 43 回 |
| 横に並んだ同じ見た目の 2 つのゲートを、片方で行き、もう片方で戻って 3 周する | 2027-01-02 に周回を始めた 5 回のうち 3 回できた。最後の 2 回は同じ版で続けて成功した。16.3〜17.3 秒で 6 回くぐり、1 つ目のゲートの手前に着陸した。同じ日に 6 周を 7 回試し、最も長く飛んだ回は 11 回くぐった。6 周はまだできていない | 実機のファームウェアを動かし、部屋のスキャンをカメラに見せて、着陸まで含めて 20 回中 20 回。角のネットワークは同じスキャンで学んでいる |

飛行のたびにプログラムを変えているので、実機の数字は起きたことの記録で、成功率ではありません。失敗も含めたすべての飛行を、分かった範囲の原因と一緒に [飛行の記録](docs/sim/flight-log.ja.md) に残しています。

シミュレーションの回数は、描いた画像から操縦までの全部をつないだ試験のものです。周回が実機で失敗するのは、シミュレーターに入っていなかった理由によるものです。いま (2026-12-29) は、機首をゲートに向けたまま回り、高さと位置をカメラだけで決める周回に取り組んでいます。失敗していたのは、下向きの距離センサと、こちらで足した段差処理でした ([飛行の記録](docs/sim/flight-log.ja.md))。

## 仕組み

```mermaid
flowchart TB
    CAM["カメラ<br/>XIAO ESP32-S3 Sense"]
    subgraph computer["Raspberry Pi 5 または PC"]
        CORNERS["1 角を見つける<br/>(U-Net)"] --> STATE["2 位置を求める<br/>(カルマンフィルタ)"] --> POLICY["3 飛ぶ<br/>(方策、PPO)"]
    end
    BRIDGE["中継機<br/>ESP32-S3"]
    SF["機体<br/>StampFly"]
    CAM -- "Wi-Fi: VGA (640×480)、41 fps" --> CORNERS
    POLICY -- "USB: 指令" --> BRIDGE
    BRIDGE -- "USB: 姿勢、光学フロー、高さ" --> STATE
    BRIDGE -- "ESP-NOW: 指令" --> SF
    SF -- "ESP-NOW: テレメトリ" --> BRIDGE
```

VGA (640×480)、41 fps の映像は Wi-Fi で PC (Raspberry Pi でもよい) へ、指令は ESP-NOW で機体へ送ります。PC では、3 つの小さな段が画像を指令に変えます。

1. **角を見つける。** 描いた画像だけで訓練した小さな U-Net が、ゲートの 8 つの角を見つけます (Raspberry Pi 5 で 1 枚 22〜25 ms)。
2. **機体の位置を求める。** カルマンフィルタが、角と、機体の姿勢、光学フロー、高さを組み合わせます。ここは学習しません。
3. **飛ぶ。** JAX のシミュレーターで PPO を使って訓練した小さなネットワークが、推定した状態だけを見て、傾きと機首の向きを決めます。上下の速さは計算式が決め、機体のファームウェアが保ちます。

<img src="docs/images/sim/gate-corners.gif" width="400" alt="シミュレーションの機体のカメラの映像。ゲートの角に丸印が付き、機体がゲートをくぐる">

シミュレーターの中で 1〜3 を動かしたときの、機体のカメラの映像です。丸印は、ネットワークが見つけた角です。

失敗したときに、どの段が誤ったのかを分けられます。以前の、映像から直接スティックを出す方式は、実機の 6 飛行で一度もゲートを通れず、画像を見間違えたのか操縦を誤ったのかも分けられませんでした。構成は [tAInyPilot](https://www.youtube.com/watch?v=Xip9WiQ0mCw) を参考にしています。詳しくは [docs/sim/gate-state.ja.md](docs/sim/gate-state.ja.md) にあります。

## 用意するもの

- M5 StampFly
- [Seeed Studio XIAO ESP32-S3 Sense](https://www.seeedstudio.com/XIAO-ESP32S3-Sense-p-5639.html) と、Grove to デュポン メス ケーブル、絶縁テープ
- ESP-NOW の中継機にする、USB ネイティブの ESP32-S3 の開発ボード
- 飛ばすコンピューター (Raspberry Pi 5、ノート PC、デスクトップ PC のどれか)
- ほかの機器と共用しない 2.4 GHz の Wi-Fi アクセスポイント。USB の Wi-Fi アダプターを付けた Raspberry Pi でも作れます ([docs/field.ja.md](docs/field.ja.md))
- ゲート (下) と、その手前と奥の空いた床
- 訓練には GPU。作者は RTX 3060 (12 GB) 1 枚を使いました

機体が無くても、シミュレーターでの訓練と試験はできます。

<a href="dashboard/README.ja.md"><img src="dashboard/images/stampfly-in-hand.webp" width="480" alt="手で StampFly の向きを変えると、その映像とテレメトリが Raspberry Pi の小さな画面に出る"></a>

[ダッシュボード](dashboard/README.ja.md) は、映像とテレメトリを Raspberry Pi の小さな画面にその場で出します。ドローンが無くても試せます。

カメラだけに興味がある方へ: XIAO は、単体でも、VGA (640×480)、約 41 fps、遅延 約 27 ms の小さなデジタル FPV カメラとして使えます ([firmware/xiao](firmware/xiao/README.ja.md))。

### ゲートの作り方

作者のゲートは、1 リットルの牛乳パック 8 個で作り、丸椅子に載せています。

| 正面から | 上から |
|---|---|
| <img src="docs/images/gate/milk-carton-gate-front.jpg" width="430" alt="牛乳パック 8 個で作った正方形のゲートを丸椅子に載せ、正面から見たところ"> | <img src="docs/images/gate/milk-carton-gate-above.jpg" width="430" alt="同じゲートを上から見たところ。9 個目の牛乳パックと巻尺が横にある"> |

1. 牛乳パックに入っている牛乳を、8 リットル飲みます。
2. 牛乳パックを切らずに平らに開き、一辺 7 cm、長さ 24 cm の四角い筒に折り直します (三角の口も伸ばす)。
3. 底どうしを合わせて 2 つをつなぎ、48 cm の棒にします。これを 4 本作ります。
4. 棒の端を次の棒の側面に当てて、正方形に組みます。開口は 42.5 cm 四方になります。
5. 高さ 40〜60 cm の椅子か小さなテーブルに載せます。

ゲートをもう 1 つ増やすには、あと 8 リットル必要です。

色や目印は要りません。ほぼ同じ大きさの段ボールの枠でも、角を見つけられました。作ったものの寸法を測り、[`milk_carton_gate.yaml`](sim/configs/setups/milk_carton_gate.yaml) のようなファイルに書いてください。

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

続けて、次の順に進めます。

1. PC の道具で [ホバリング](docs/flying.ja.md) させ、[映像](docs/camera.ja.md) を確かめる
2. [シミュレーション環境を用意する](docs/sim/setup.ja.md)
3. 自分のゲートに合わせて [角のネットワークと方策を訓練する](docs/sim/gate-state.ja.md#自分で訓練する) (作者の GPU で約 20 分と約 95 分)
4. `sim/scripts/closed_loop_gate.py` で、全部をつないでシミュレーションで試す
5. `sim/scripts/watch_gate.py` で、機体を手に持ってゲートの前に立ち、位置が正しく出るかを見る
6. `sim/scripts/fly_policy.py` で [飛ばす](docs/sim/gate-state.ja.md#飛ばす)

実機で飛んだ角のネットワークと方策の重みは配っていません。機体の重さもゲートも部屋も人によって違いますし、自分の機体の脳を育てるところが、いちばん面白いからです。

## 安全

- 離陸する道具は `--i-have-approval` を付けないと動きません。機体を見ている人が、その 1 回の飛行を承認したときだけ付けてください。
- StampFly の USB ケーブルは、抜いてから飛ばしてください。
- PC からの電文が 0.3 秒途絶えると機体はホバリングし、2 秒で着陸します。
- ゲートの映っていない場所で、方策にスティックを渡さないでください。映像から直接スティックを出す初期の方策は、全力の前進を指令します。
- ゲートの近くとその奥に、人や壊れやすい物を置かないでください。実験中のソフトウェアで、壁にぶつかったこともあります。

## 実機で飛ばして分かったこと

- 機体の重さを測ってください。40 g と仮定していましたが、測ると 46.7 g でした。最初の方策は高さを保てませんでした。
- 壊れた JPEG を捨ててください。OpenCV は、途中で切れた JPEG もエラーにせず画像として返します。ある飛行ではフレームの 15 % が壊れていて、方策は大きなスティックで応じました。libjpeg の警告を失敗として扱うと防げます (`sim/stampfly_fpv/jpeg_strict.py`)。
- 下向きの距離センサーは家具を測ります。丸椅子の上では距離が 45 cm 縮み、機体はそれを落下と受け取って上昇します。何度かの墜落がこれに関係していました ([`floor_step.hpp`](firmware/app/floor_step.hpp))。
- 2.4 GHz を共用しないでください。専用のアクセスポイントでは壊れたフレームが 0、家のネットワークでは 42 % でした。指令の通信も往復の時間を測ってください。受信強度と回数は正常に見えるのに、返事に最大 0.9 秒かかるチャンネルがありました。
- 部屋にある物をシミュレーターにも入れてください。周回は 80 回中 72 回成功していましたが、ゲートを載せたルームランナーのモーターカバーを足すと 40 回中 3 回になり、実機と同じ失敗が再現しました。

## ドキュメント

| 文書 | 中身 |
|---|---|
| [docs/setup.ja.md](docs/setup.ja.md) | 用意するもの、ビルド、書き込み、試験 |
| [docs/hardware.ja.md](docs/hardware.ja.md) | XIAO の取り付けと給電 |
| [firmware/xiao](firmware/xiao/README.ja.md) | XIAO だけをデジタル FPV カメラとして使う (ビルド、設定、受信プログラムの書き方) |
| [docs/camera.ja.md](docs/camera.ja.md) | 映像の送り方と受け方、映像が来ないときの調べ方、レンズの校正 |
| [dashboard/](dashboard/README.ja.md) | Raspberry Pi の小さな画面に出す、映像とテレメトリ。部品表もある |
| [docs/flying.ja.md](docs/flying.ja.md) | ESP-NOW での飛ばし方、操縦の方式、安全の仕組み、作者が変えた設定 |
| [docs/field.ja.md](docs/field.ja.md) | Raspberry Pi で場所を選ばず飛ばす構成、出先での書き込み、無線の問題 |
| [docs/pitfalls.ja.md](docs/pitfalls.ja.md) | **飛ばす前に毎回読む。** 実機で飛ばして初めて分かったことと、先に確かめておけば防げた点検 |
| [docs/sim/gate-state.ja.md](docs/sim/gate-state.ja.md) | 方式 (角の検出、状態推定、方策) と、訓練と飛行の手順 |
| [docs/sim/corner-laps.ja.md](docs/sim/corner-laps.ja.md) | ゲートの角だけで 3〜7 周して着陸する方式。機体のファームウェアを動かすシミュレーターでの結果。実機では 3 回飛ばし、1 回は 3 周して着陸、1 回は 1 回くぐった後に墜落、1 回は 2 周で終わった |
| [docs/sim/plan-results.ja.md](docs/sim/plan-results.ja.md) | 障害を 1 つずつ入れた 62 件の試験。計算機上と、機体のファームウェアを動かすシミュレーターでの結果と、どこから崩れるか |
| [docs/sim/room-map.ja.md](docs/sim/room-map.ja.md) | 部屋の地図 (3D Gaussian Splatting) から位置を求めて周回する方式。角だけでは足りない理由、測った値、まだしていないこと。いまはシミュレーターの中だけ |
| [docs/sim/all-flights.ja.md](docs/sim/all-flights.ja.md) | **全飛行を並べて分かったこと。** 電池、回る向き、高さ、写真の無い時間 |
| [docs/sim/flight-log.ja.md](docs/sim/flight-log.ja.md) | 方策で実機を飛ばした全記録。失敗と原因 |
| [docs/sim/setup.ja.md](docs/sim/setup.ja.md) | シミュレーターの準備とコマンド |
| [docs/sim/environment.ja.md](docs/sim/environment.ja.md) | 環境の設計 (機体モデル、時間、カメラ、コース、報酬) |
| [docs/sim/sim2real-gaps.ja.md](docs/sim/sim2real-gaps.ja.md) | シミュレーターと実機の、まだ残っている差 |

映像から直接スティックを出す最初の方式については、[学習](docs/sim/training.ja.md)、[結果](docs/sim/results.ja.md)、[実機のファームウェアを使ったシミュレーション (SILS) での評価](docs/sim/sils.ja.md)、[実際の部屋の写真を背景にする](docs/sim/real-room.ja.md)、[シミュレーターの選定](docs/sim/simulator-choice.ja.md) にあります。

## ディレクトリ

| 場所 | 中身 |
|---|---|
| `ecosystem/` | [StampFly Ecosystem](https://github.com/M5Fly-kanazawa/stampfly_ecosystem) (サブモジュール、f0041b76、無改変) |
| `firmware/app/` | 機体に足すアプリ (ESP-NOW の通信、指令、途絶えたときの処理、床の段差) |
| `firmware/patches/` | ビルドのときに Ecosystem の写しへ当てる差分 |
| `firmware/bridge/` | ESP-NOW の中継機 |
| `firmware/xiao/` | XIAO のカメラ |
| `protocol/` | ESP-NOW の電文の定義 |
| `host/` | PC 側の Python (`sfa`: 指令とテレメトリ、`xcam`: 映像の受信) と道具 |
| `sim/` | シミュレーター、訓練、評価、方策を飛ばす道具 |
| `dashboard/` | 映像とテレメトリを小さな画面に出す |
| `calib/` | 作者の XIAO のレンズの校正値 |
| `viz/` | ブラウザで機体の姿勢を見るビューアー |

## 参加

Issue と Pull Request は、英語でも日本語でも歓迎します。飛ばしてみた方は、墜落した話も含めて、ぜひ教えてください。

## ライセンス

Apache-2.0 ([LICENSE](LICENSE))。StampFly Ecosystem (MIT) から移植した部分、Espressif の esp32-camera (Apache-2.0、変更あり)、ビューアーの 3D モデル (MIT) の表示は [NOTICE](NOTICE) にあります。
