# ESP-NOW で飛ばす

```
PC (host/sfa)  --USB シリアル-->  中継機 (firmware/bridge)  --ESP-NOW-->  StampFly (Ecosystem + firmware/app)
```

PC は中継機を通して、StampFly のテレメトリ (50 Hz) を受け取り、指令を送ります。姿勢、高度、光学フローによる速度の制御は、機体の中 (Ecosystem のファームウェア) で閉じています。PC が送るのは、離陸、着陸、ホバリング、緊急停止と、機体座標の速度の目標 (前、右、上 [m/s]、ヨーの角速度) です。

## 安全のための約束

- 飛ばすのは、操縦者がその回の飛行を確認して承認したときだけです。離陸する道具は `--i-have-approval` を付けないと動きません。
- StampFly の USB ケーブルは抜いてから飛ばします。
- PC からの電文が 0.3 秒途絶えると、機体はその場でホバリングし、2 秒で自動着陸します。モーターを止めるのは、緊急停止の指令、衝突、転倒のときだけです (空中でモーターを止めると機体が落ちるため)。
- 高度の上限は 1.2 m です。上限では上昇の指令を 0 にします。
- `fly_hover.py` は、ToF の高さが上限か下限を外れたとき、推定位置が動きすぎたとき、電池が下がったときに着陸します。Ctrl-C で着陸、2 回目の Ctrl-C で緊急停止です。

## 状態を見る

```sh
B=/dev/serial/by-id/usb-Espressif_USB_JTAG_serial_debug_unit_<中継機の MAC>-if00
.venv/bin/python host/tools/sfa.py --port $B status    # 中継機とテレメトリ 1 行
.venv/bin/python host/tools/sfa.py --port $B watch     # テレメトリを 5 Hz で
.venv/bin/python host/tools/sfa.py --port $B ping -n 200
.venv/bin/python host/tools/sfa.py --port $B loss -s 60
.venv/bin/python host/tools/sfa.py --port $B benchlink --props-off --duty 30 60 -s 20   # プロペラを外して、モーターを回したときの無線
```

中継機は 1〜13 チャンネルを巡り、最初に聞こえた機体に固定します。機体も最初に話しかけてきた中継機に固定します。この仕組みが ESP-NOW の受信を引き取るので、純正の送信機 (プロポ) とは同時に使えません。

## 飛ばす

```sh
.venv/bin/python host/tools/fly_hover.py --port $B --dry-run                     # 点検と秒読みだけ
.venv/bin/python host/tools/fly_hover.py --port $B --hold 10 --i-have-approval   # 離陸、10 秒ホバリング、着陸
.venv/bin/python host/tools/fly_hover.py --port $B --scenario uturn --distance 0.5 --i-have-approval
.venv/bin/python host/tools/fly_hover.py --port $B --scenario path --plan plan.json --i-have-approval
```

- `uturn`: 前へ `--distance` 進み、時計回りに 180° 回って戻ります。
- `path`: `{"legs": [{"go": 0.9}, {"turn": 88}, {"down": 0.2}], "end_hold": 3}` のような JSON の区間を順に飛びます。
- テレメトリはすべて `flights/<時刻>-hover.csv` (Git の管理外) に残ります。

プログラムからは `host/sfa/link.py` の `Link` を使います。`set_velocity()` で決めた速度は 50 Hz で送り続け、何も送っていない間は 10 Hz で PING を送ります。このプロセスが落ちれば、機体は上の約束どおりホバリングし、着陸します。

## XIAO を載せた機体で作者が変えた設定

XIAO を載せた作者の機体では、次の設定で 10 秒のホバリングと U ターンを飛びました。機体のパラメーターは、USB でつないだ機体のコンソール (`host/tools/param_cli.py`) で変えます。

| 設定 | 値 | 理由 |
|---|---|---|
| 加速度計の範囲 | ±16 g (`scripts/build.sh vehicle` の既定) | ±8 g では振動で上下の加速度の平均がずれ、ホバリング中に沈んだ |
| `altitude.vel.kp` | 0.24 (上流 0.12) | 高さの揺れ (標準偏差) が 0.11 m から 0.02 m に減った |

```sh
.venv/bin/python host/tools/param_cli.py <機体のシリアルポート> "" "param set altitude.vel.kp 0.24" "param save"
```

## 分かっている限界

- 光学フローは、前進の距離を短く見積もります。作者の U ターンでは、機体の推定 0.5 m に対して、外から測った前進は最大 0.84 m でした。
- 機体のヨーは絶対方位ではありません (上流の推定器は磁気を使いません)。

## 電文

すべて `'S' 'A' 版 種類` の 4 バイトで始まり、CRC-16/CCITT-FALSE で終わります。定義は `protocol/sfa_link.h` で、機体、中継機、PC の試験が同じヘッダーを使います。テレメトリは 164 バイトで、推定位置、速度、姿勢、角速度、加速度、ToF、モーター出力、電池、状態、最後に受けた指令の番号と経過時間、受信強度、制御器の中身、生の光学フローと加速度の集計を含みます。テレメトリの形を変えたら、機体と中継機の両方を書き込み直してください。
