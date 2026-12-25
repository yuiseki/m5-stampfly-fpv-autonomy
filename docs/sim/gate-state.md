# ゲートの角から位置を求めて飛ぶ方式

映像から直接スティックを出す生徒 ([実機で飛ばした記録](first-flights.md)) は、2026-12-25 の 7 回目までゲートを通れませんでした。外れたときに、見間違えたのか操縦を誤ったのかも分けられません。そこで 3 つに分けました。[tAInyPilot の解説動画](https://www.youtube.com/watch?v=Xip9WiQ0mCw)の構成を参考にしています。

| 段 | 中身 | ファイル |
|---|---|---|
| 1. 角の検出 | 640×480 を 320×240 に縮めた映像から、ゲートの手前の面の角 8 点 (開口 4、外枠 4) を見つける小さな U-Net | `gate_corners.py`、`scripts/train_corners.py` |
| 2. 状態推定 | 角、機体の姿勢、光学フロー、高さから、ゲートに対する位置、速度、向きを求めるカルマンフィルタ。学習しない | `gate_filter.py`、`gate_tracker.py` |
| 3. 方策 | 推定した状態だけを見る小さなネットワーク。PPO で訓練 | `Env.state_obs`、`train_teacher.py --state-policy` |

使う側に要るのは、ゲートの寸法を測った設定 (`configs/setups/`) です。部屋の復元は要りません。

## 1. 角の検出

- 訓練は描画した画像だけで、手作業のラベルは使いません。ゲートと台を、ゲートの写っていない写真 (`--photos`) か環境の部屋の上に描き、明るさ、逆光、ぶれ、雑音を加えます。
- 1 枚の計算時間は、デスクトップの CPU 4 コアで 6.6 ms、Apple M4 Max で 3.2 ms、Raspberry Pi 5 で 22〜25 ms です (実測)。
- GroupNorm は先頭の軸をバッチとみなします。1 枚だけ渡すと別の計算になり、合成画像での検出率が 0.83 から 0.18 に落ちていました。いまは内部でバッチの軸を足します。

## 2. 状態推定

- カメラの取り付け角と、光学フローの速度の縮みも、飛びながら求めます。カメラの下向きの角度は、作者の機体で 2026-12-08 に約 16°、12-25 に約 8° と変わっていました。
- 角が視野から外れるゲートの間近では、姿勢と光学フローでつなぎます。2 回の実飛行の記録で角の補正を切ると、誤差の増え方は 0.4 秒で中央値 4.2 cm、1.0 秒で 7.4 cm (90 パーセンタイル 17 cm) でした。光学フローも使わないと 1.0 秒で 24 cm です。
- 台の上では、下向きの ToF が天板を測ります。ゲートの面の近くでは、高さと上下の速度を使いません。
- 実飛行 2 回の記録を写真測量と比べた位置の誤差は、ゲートまで 0.3〜0.6 m で中央値 3.5〜4.6 cm でした。どちらの映像も訓練に使っていません。位置保持を始めて約 2 秒は、30 cm 以上ずれることがあります。

## 3. 方策

- 実機では分からない値 (質量、推力効率、遅延) は見せません。位置には、状態推定の実測に合わせた誤差を加えて訓練します (`configs/default.yaml` の `estimator`)。
- 方策の仕事はゲートの 0.3 m 先まで (`course.hand_over`) です。そこから先は機体の位置保持に渡します。以前は通過後も開口の中心に近いほど得点が高く、推力に余裕のある機体の失敗 171 回のうち 124 回が、通過後に枠へ触れたものでした。
- ホバーだけでモーターのデューティーが 0.88 を超える機体は、訓練から除きます (`randomize.max_hover_duty`)。

## 全部をつないだ試験 (`scripts/closed_loop_gate.py`)

描画した映像から、角の検出、状態推定、方策、機体までを、飛行の道具と同じコードで回します。角の検出の訓練にも使った部屋の背景なので、実機より易しい条件です。

| 方策 | 方策だけ、ランダム化 (256 回) | 全部をつないで (40 回) |
|---|---|---|
| `state_home1b` (通過後に止まる練習つき) | 0.629 | 30 回通過して抜けた |
| `state_home1c` (0.3 m 先で終わり) | 0.914 | 33 回。残りは、ゲートに自信が持てず飛ばさなかった回が 4、衝突が 3 |

### 台を替えたとき

ゲートを丸椅子や別のテーブルに載せた条件 (`setup=gate_on_stand`、1 回ごとに違う台、作者の機体の重さとモーターの偏り) で、サイドテーブルだけで訓練したものをそのまま試しました。

| 試し方 | 結果 |
|---|---|
| `state_home1c`、方策だけ (4096 回) | 0.840。丸椅子もテーブルも 0.84 で、サイドテーブルのとき (0.841) と変わらない |
| 同じ、モーターの偏りがほぼ無い機体 (4096 回) | 0.964 |
| 全部をつないで (40 回) | 27 回通過して抜けた。衝突が 7 |

## 自分で訓練する

学習済みの重みは配っていません。`sim/` で実行します (`$LIM` と準備は [setup.md](setup.md))。作者は RTX 3060 (12 GB) 1 枚で訓練しました (GPU では `.venv` を `.venv-gpu` に読み替えます)。

まず、ゲートの寸法を測って `configs/setups/` に書きます。作者のゲートと同じ寸法で作ったなら `cardboard_table_short_measured`、台だけが違うなら `gate_on_stand` を写して直します。

**角の検出。** 飛ばす部屋の、ゲートの写っていない写真を 100 枚ほど撮り、320×240 より大きくそろえて `.npz` の `rgb` (枚数、高さ、幅、3、uint8) に入れます。写真が無くても、`--photos` を外せば合成の部屋だけで訓練できます。20,000 ステップで約 20 分でした。

```sh
$LIM .venv/bin/python scripts/train_corners.py --out checkpoints/corners_mine --steps 20000 \
    --photos <写真.npz> --photo-prob 0.8 --override setup=cardboard_table_short_measured \
    --override course.wall_panels=3 --override course.clutter_boxes=5
```

`--preview sheet.jpg` を付けると、訓練はせずに、訓練に使う画像と角の印を並べた絵を書き出します。訓練の前に目で確かめてください。

**方策。** 作者は、真の位置を見る教師から始めて、見えるものを推定した状態に替え、条件を直しながら訓練を続けました。`teacher_short` の作り方は [setup.md](setup.md) にあります。60,000,000 ステップで約 55 分でした。

```sh
ONE="--override setup=cardboard_table_short_measured --override course.num_gates=1 --override course.room=[2.4,3.0,2.4] --override course.random_num_gates=false"
FAST="--override reward.pass_speed=10.0 --override reward.pass_speed_cap=0.4"
LINK="--override randomize.control_delay=[0.006,0.035]"
T="$LIM .venv/bin/python scripts/train_teacher.py"
$T --out checkpoints/teacher_heavy --init checkpoints/teacher_short/teacher.pkl --steps 30000000 $ONE
$T --out checkpoints/teacher_pass --init checkpoints/teacher_heavy/teacher.pkl --steps 30000000 $ONE $FAST
$T --state-policy --out checkpoints/state_home1 --init checkpoints/teacher_pass/teacher.pkl --steps 60000000 $ONE $FAST $LINK
$T --state-policy --out checkpoints/state_home1b --init checkpoints/state_home1/teacher.pkl --steps 60000000 $ONE $FAST $LINK \
    --override randomize.max_hover_duty=0.88 --override course.stop_beyond=0.45
$T --state-policy --out checkpoints/state_home1c --init checkpoints/state_home1b/teacher.pkl --init-std 0.12 --steps 60000000 $ONE $FAST $LINK \
    --override randomize.max_hover_duty=0.88 --override course.hand_over=0.30 --override course.stop_beyond=0.60
```

**通しで試す。**

```sh
$LIM .venv/bin/python scripts/closed_loop_gate.py --policy checkpoints/state_home1c/teacher.pkl \
    --corners checkpoints/corners_mine/corners.pkl --episodes 40 --override setup=gate_on_stand $LINK \
    --override randomize.max_hover_duty=0.88 --override course.hand_over=0.3 --override course.stop_beyond=0.6
```

`--frames-dir <場所>` を付けると、機体のカメラの映像に見つけた角の印を付けて書き出します。

## 飛ばす

```sh
sim/.venv/bin/python sim/scripts/watch_gate.py --port <中継機> --net <角の検出>     # 手で持って、位置が出るかを見る
sim/.venv/bin/python sim/scripts/fly_policy.py --port <中継機> --gate-policy <方策> --corners <角の検出> \
    --setup cardboard_table_short_measured --duration 8 --i-have-approval
```

離陸して位置保持をし、位置に自信が持てたら方策に渡します。12 秒待っても持てなければ、そのまま着陸します。この方式では、まだ実機で飛んでいません (2026-12-25)。
