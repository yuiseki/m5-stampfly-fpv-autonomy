# ESP-NOW で飛ばす

[English](flying.md) | 日本語

```mermaid
flowchart LR
    PC["PC<br/>host/sfa"] <-- "USB シリアル" --> B["中継機<br/>firmware/bridge"] <-- "ESP-NOW" --> SF["StampFly<br/>Ecosystem + firmware/app"]
```

PC は中継機を通して、StampFly のテレメトリ (50 Hz) を受け取り、指令を送ります。PC が送れるのは次の 4 種類です。

- 離陸、着陸、ホバリング、緊急停止。
- 機体座標の速度の目標 (前、右、上 [m/s]、ヨーの角速度)。姿勢、高度、光学フローによる速度の制御は、機体の中 (Ecosystem のファームウェア) で閉じています。
- 傾きとヨーと、上下の速さ (GUIDE)。上下の速さと姿勢は機体が保ちます (ALT_HOLD)。ゲートをくぐる方策はこれを使います。
- Angle モードのスティック (スロットル、ロール、ピッチ、ヨー)。送信機 (プロポ) で操縦するのと同じ経路に入ります。高さも位置も機体は保たないので、PC が保ちます ([スティックモード](#スティックモード))。

## 安全のための約束

- 飛ばすのは、操縦者がその回の飛行を確認して承認したときだけです。離陸する道具は `--i-have-approval` を付けないと動きません。
- StampFly の USB ケーブルは抜いてから飛ばします。
- PC からの電文が 0.3 秒途絶えると、機体はその場でホバリングし、2 秒で自動着陸します。モーターを止めるのは、緊急停止の指令、衝突、転倒のときだけです (空中でモーターを止めると機体が落ちるため)。
- 速度の指令では、高度の上限は 1.2 m です。上限では上昇の指令を 0 にします。
- スティックと GUIDE では、推定の高さが 1.6 m を超えたか (5 m までは、下向きの距離が直前 0.4 秒以内に 1.3 m 未満なら続ける) 0.2 m 未満が 1.5 秒続いたとき、推定の水平速度が 2 m/s を超えたとき、スティックの電文が 0.1 秒途絶えたときに、機体が自分で位置保持へ戻します。
- `fly_hover.py` は、ToF の高さが上限か下限を外れたとき、推定位置が動きすぎたとき、電池が下がったときに着陸します。Ctrl-C で着陸、2 回目の Ctrl-C で緊急停止です。

これらの仕組みは、機体自身の推定に頼っています。推定そのものが誤っていたときには役に立ちませんでした ([飛行の記録](sim/flight-log.ja.md#2-回目))。

## 状態を見る

```sh
B=/dev/serial/by-id/usb-Espressif_USB_JTAG_serial_debug_unit_<中継機の MAC>-if00
.venv/bin/python host/tools/sfa.py --port $B status    # 中継機とテレメトリ 1 行
.venv/bin/python host/tools/sfa.py --port $B watch     # テレメトリを 5 Hz で
.venv/bin/python host/tools/sfa.py --port $B ping -n 200
.venv/bin/python host/tools/sfa.py --port $B loss -s 60
.venv/bin/python host/tools/sfa.py --port $B benchlink --props-off --duty 30 60 -s 20   # プロペラを外して、モーターを回したときの無線
```

中継機は 1〜13 チャンネルを巡り、機体が最も強く聞こえるチャンネルに固定します。機体も最初に話しかけてきた中継機に固定します。この仕組みが ESP-NOW の受信を引き取るので、純正の送信機 (プロポ) とは同時に使えません。

## 飛ばす

```sh
.venv/bin/python host/tools/fly_hover.py --port $B --dry-run                     # 点検と秒読みだけ
.venv/bin/python host/tools/fly_hover.py --port $B --hold 10 --i-have-approval   # 離陸、10 秒ホバリング、着陸
.venv/bin/python host/tools/fly_hover.py --port $B --scenario uturn --distance 0.5 --i-have-approval
.venv/bin/python host/tools/fly_hover.py --port $B --scenario path --plan plan.json --i-have-approval
```

- `uturn`: 前へ `--distance` 進み、時計回りに 180° 回って戻ります。
- `path`: `{"legs": [{"go": 0.9}, {"turn": 88}, {"down": 0.2}], "end_hold": 3}` のような JSON の区間を順に飛びます。
- `guide`: GUIDE の電文で位置と高さを保ちます。方策に飛ばさせる前に試してください。
- `stick`: スティックの電文で `--stick-s` 秒だけ位置を保ちます。
- テレメトリはすべて `flights/<時刻>-hover.csv` (Git の管理外) に残ります。

プログラムからは `host/sfa/link.py` の `Link` を使います。`set_velocity()` で決めた速度、または `set_sticks()` で決めたスティックは 50 Hz で送り続け、何も送っていない間は 10 Hz で PING を送ります。このプロセスが落ちれば、機体は上の約束どおりホバリングし、着陸します。

学習した方策を飛ばす方法は [sim/gate-state.ja.md](sim/gate-state.ja.md#飛ばす) にあります。

## スティックモード

```sh
.venv/bin/python host/tools/fly_hover.py --port $B --scenario stick --stick-s 2 --i-have-approval
.venv/bin/python host/tools/fly_hover.py --port $B --scenario stick --stick-s 3.5 --stick-move 0.3 --i-have-approval   # 1 秒後に目標を前へ 0.3 m
.venv/bin/python host/tools/fly_hover.py --port $B --scenario stick --stick-s 6 --stick-move 0.3 --stick-return 2.5 --i-have-approval   # さらに 2.5 秒後に元へ戻す
```

離陸して位置保持でホバリングしたあと、`--stick-s` 秒だけ PC がスティックで機体を定点に保ち (`host/sfa/sticks.py` の `StickHold`。テレメトリの推定位置と速度から、スロットル、ロール、ピッチを決めます)、ホバリングの指令で位置保持へ戻して着陸します。スティックモードを使う最小の例で、学習した方策を走らせる `sim/scripts/fly_policy.py` も同じ電文を使います。

- スティックの電文 (STICK) を FLYING の間に送ると、機体は純正の制御器を STABILIZE に切り替え、スティックを `sf::command_setpoint` (送信機のスティックが入る場所) に流します。最初の 60 ms は切り替えの準備で、スティックはまだ効きません。
- スティックの向きは純正のファームウェアと同じです。スロットルは 0〜1 で推力そのもの (1 で 0.672 N)、ロールは +1 で右へ 30° 傾き、ピッチは +1 で機首上げ 30° (後ろへ進む)、ヨーは +1 で時計回りに 5 rad/s。ロール、ピッチ、ヨーには 0.05 の不感帯があります。
- 位置保持へ戻るのは、STICK が 0.1 秒来ないとき、ホバリング、着陸、緊急停止の指令か速度の電文が来たとき、推定の高さが 1.6 m を超えたか 0.2 m 未満が 1.5 秒続いたとき、推定の水平速度が 2 m/s を超えたときです。高さと速度で戻ったあとは、ホバリングの指令を受けるまでスティックを受け付けません (テレメトリの flags の 0x80)。
- 位置保持へ戻っても、機体はすぐには止まりません。SILS では、ゲートを 1.1〜1.7 m/s で通過した回は位置保持へ戻してから 0.3〜1.8 m、3 m/s 前後で通過した回は 1.6〜2.2 m 進みました ([SILS の結果](sim/sils.ja.md))。速度の上限 2 m/s は、止まれる距離を部屋に収めるためのものです。
- 作者の XIAO 付き機体では、この例を 1 回飛ばしました (`--hold 10 --stick-s 2 --stick-tilt 6`、満充電の電池)。スティックの 2 秒間、機体は STABILIZE で飛び、ToF の高さは 0.50〜0.58 m (標準偏差 0.026 m)、推定位置の動きは 0.07 m 以内、傾きは 2° 以内でした。ホバーのスロットルは 0.667 で、位置保持へ戻る瞬間の沈みは見えませんでした (戻ったあと 3 秒の ToF は 0.52〜0.57 m)。続けて、スティックのまま目標を前へ 0.3 m ずらす飛行 (`--stick-s 3.5 --stick-move 0.3 --stick-tilt 6`) と、ずらして 2.5 秒後に戻す飛行 (`--stick-s 6 --stick-move 0.3 --stick-return 2.5`) を 1 回ずつ飛ばしました。ピッチのスティックを負にすると機首が 3〜4° 下がり、推定位置が前へ進みます。向きは SILS と同じでした。1 回目は 2.5 秒で 0.17 m (最高 0.22 m/s) と SILS (同じ時間で 0.3 m) より遅く、2 回目は 2.7 秒で 0.32 m (最高 0.59 m/s) まで進み、戻す指示のあと 0.11 m まで戻りました (横に 0.15 m ずれました)。2 回目は電池が減っていて (飛行中 3.57〜3.68 V)、モーターの 1 つが 100% に達しています。

## XIAO を載せた機体で作者が変えた設定

XIAO を載せた作者の機体では、次の設定で 10 秒のホバリングと U ターンを飛びました。機体のパラメーターは、USB でつないだ機体のコンソール (`host/tools/param_cli.py`) で変えます。

| 設定 | 値 | 理由 |
|---|---|---|
| 加速度計の範囲 | ±16 g (`scripts/build.sh vehicle` の既定) | ±8 g では振動で上下の加速度の平均がずれ、ホバリング中に沈んだ |
| `altitude.vel.kp` | 0.24 (上流 0.12) | 高さの揺れ (標準偏差) が 0.11 m から 0.02 m に減った |
| `eskf.gate.tof_innov` | 0.7 (上流 0.5) | 高さ 0.44 m の台を通り過ぎた後に、推定の高さが床に戻りやすくする。0.2 では戻らず、機体が約 1 m まで上がった |

```sh
.venv/bin/python host/tools/param_cli.py <機体のシリアルポート> "" "param set altitude.vel.kp 0.24" "param save"
```

## 機体と中継機のチャンネル

出先の部屋では、チャンネル 1 に強い Wi-Fi (−50 dBm) があり、ルーター自身が知らせる使用率は 42〜93 % の間で動いていました。同じ場所に置いたまま、チャンネルだけを 1、13、1、13 と替えて 100 秒ずつ測りました (2026-12-27、`host/tools/link_probe.py`、毎秒 50 回の PING、機体は USB 給電)。

| チャンネル | 返事 | テレメトリ | 最長の途切れ | 帰りの遅れ 中央値 / 95 % / 最長 |
|---|---|---|---|---|
| 1 | 86.9 % | 毎秒 43.9 回 | 265 ms | 33 / 485 / 885 ms |
| 13 | 100 % | 毎秒 50.0 回 | 41 ms | 3 / 9 / 24 ms |
| 1 | 98.6 % | 毎秒 49.6 回 | 148 ms | 16 / 170 / 490 ms |
| 13 | 100 % | 毎秒 50.0 回 | 43 ms | 5 / 10 / 22 ms |

どの回も電波としての送信の失敗は 0 回で、受信強度も −33〜−35 dBm と同じでした。回数や強度だけでは分からず、往復の時間を測って初めて見えます。飛ばす場所では `sudo iw dev <Wi-Fi> scan` で使用率 (`channel utilisation`) と空いたチャンネルを調べ、機体と中継機を同じチャンネルにします。12〜14 チャンネルは使えない国もあるので、先に確かめてください。

```sh
.venv/bin/python host/tools/param_cli.py <機体のシリアルポート> "" "param set wifi.channel 13" "param save"     # 機体。再起動で有効
SFA_CHANNEL=13 scripts/build.sh bridge && scripts/flash.sh bridge                                               # 中継機
.venv/bin/python host/tools/link_probe.py --port <中継機のシリアルポート> --seconds 60                          # 確かめる
```

## 分かっている限界

- 光学フローは、前進の距離を短く見積もります。作者の U ターンでは、機体の推定 0.5 m に対して、外から測った前進は最大 0.84 m でした。
- 機体のヨーは絶対方位ではありません (上流の推定器は磁気を使いません)。

## 電文

すべて `'S' 'A' 版 種類` の 4 バイトで始まり、CRC-16/CCITT-FALSE で終わります。定義は `protocol/sfa_link.h` で、機体、中継機、PC の試験が同じヘッダーを使います。PC から機体へは、速度 (VEL)、スティック (STICK)、傾きと上下の速さ (GUIDE)、指令 (ACTION)、PING、文字列の指令 (TEXT)、地上でのモーター試験 (BENCH) があります。中継機は電文の長さを種類ごとに確かめるので、電文の種類を足したら機体と中継機の両方を書き込み直してください。テレメトリは 164 バイトで、推定位置、速度、姿勢、角速度、加速度、ToF、モーター出力、電池、状態、最後に受けた指令の番号と経過時間、受信強度、制御器の中身、生の光学フローと加速度の集計を含みます。テレメトリの形を変えたら、機体と中継機の両方を書き込み直してください。
