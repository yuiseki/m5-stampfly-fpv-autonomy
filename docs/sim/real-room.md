# 実際の部屋をシミュレーターの背景にする

合成の部屋 (無地の壁、市松やフローリングの床) で学習した生徒は、実際の部屋の画像ではゲートを見分けられませんでした ([結果](results.md) の「段ボールのゲートと狭い部屋」)。そこで、飛ばす部屋を写真から 3D に復元し、その見た目をシミュレーターの背景にします。ゲートとその台はシミュレーター自身が描くので、実物のゲートが出来上がる前でも背景だけを用意できます。

部屋の写真、復元、焼いた背景、そこから学習した方策は、どれも撮った人の私的な空間の写しです。`sim/local_backgrounds/` と、名前に `_room` を含む `sim/checkpoints/`、`sim/results/` の下は git の対象外にしてあります。

## 流れ

1. 部屋の写真を撮る (スマートフォン数百枚と、機体の XIAO の映像)。
2. COLMAP で写真の位置と向きを求め、XIAO のフレームも同じモデルに登録する。
3. 寸法の分かる物 (ゲートを載せる台) から縮尺と床を決め、ゲートの位置と向きを復元の座標で表す。
4. 3D Gaussian Splatting (作者は [Brush](https://github.com/ArthurBrussee/brush)) で部屋を学習し、ゲートと台を含む箱の中のガウシアンを取り除く。
5. 飛ぶ範囲に格子を置き、各点で立方体の 6 面を描いて背景にまとめる (`scripts/bake_background.py`)。
6. 背景を入れた環境で生徒を学習し直す (`course.background`、`randomize.background_prob`)。

## 1. 写真

- 露出とピントを固定して撮ります。動画から切り出すより写真の方が鮮明です。
- 機体が実際に飛ぶ位置と向きから撮った写真が要ります。3DGS は、撮った視点から離れるほど崩れます。作者の部屋では、光軸が 30° 以内で向きの揃った写真が 0.3 m 以内にある位置ではよく描けました。0.9 m 以上離れると、使えないほど崩れました (目視の分類と、最も近い写真までの距離の実測)。ゲートの奥側 (機体が通過後に止まる側) を向いた写真も忘れずに撮ってください。作者はこれを撮っておらず、奥側の背景はぼけています。
- 夜の窓は部屋を映し込みます。映り込みは窓の奥にある物として復元されます。
- 白い壁は模様が無いので、写真の位置合わせに使える点が少なくなります。
- XIAO を載せた機体を手に持ち、ゲートの前を何度か歩いて XIAO の映像を記録します (`host/tools/record.py --passive`)。この映像は、背景が実物と合っているかの確認と、方策を実物の画像で試すのに使います。

## 2〜3. COLMAP と座標

- スマートフォンの写真だけで、まずモデルを作ります。作者の例では、Pixel 7 の写真 271 枚を 2040×1536 に縮め、SIFT と総当たりの照合、インクリメンタルの mapper で 271 枚すべてが登録されました。
- XIAO のフレームは、鮮明なもの (ラプラシアンの分散が大きいもの) を選び、別のカメラとして足します。XIAO の内部パラメーター (`configs/default.yaml` の `camera`) は固定します。作者の例では 342 枚中 335 枚が登録されました。
- 縮尺は、台の天板の辺の長さと床からの高さの 2 通りで求め、差は 0.6% でした。床は、高さの最も低い点に平面を当てて決めます。
- ゲートの位置と向きは、`bake_background.py` の docstring にある `gate_pose.json` の形 (`R`、`t`、`units_per_m`) で書きます。ゲートの座標は NED で、原点は開口の中心、x はゲートを通る向きです。
- 実物のゲートができたら、ゲートを写した写真を同じモデルに登録して測ります。作者は、昼に撮った 49 枚を夜の写真のモデルに登録しました (内部パラメーターを固定、49 枚すべて登録、再投影誤差は 1 枚あたり平均 1.6〜5.7 px)。9 枚の写真で枠の角を手で 68 点取り、箱形の枠を当てはめました (残差 約 10 px、写真の距離で 5〜8 mm)。
- 測った値は `setup=cardboard_table_short_measured` にあります。仮に置いた位置との差は、中心で 2.7 cm、向きで 1.5° でした。枠の奥行きは、仮の 1 cm に対して 4.7 cm ありました。作者の生徒をこの寸法で評価し直すと、背景ありの成功率は 0.99 / 0.77 から 1.00 / 0.75 になりました (2 本目は 0.99 / 0.79 から 0.98 / 0.73)。学習の乱数による揺れの範囲です。
- 枠は 4.4° 傾いていました (上端が手前に寄る)。シミュレーターのゲートは傾けていません。

## 4. 3DGS と切り取り

- Brush の CLI で、写真と XIAO のフレームを合わせて 30,000 ステップ学習しました (RTX 3060 で約 27 分、ガウシアンは約 170 万個)。
- スマートフォンの写真だけで学習すると、XIAO の画像との差が大きくなりました (PSNR が 18.2 dB から 14.7 dB に下がった)。XIAO のフレームも学習に入れてください。
- 学習に使っていない XIAO のフレームの位置から描いて実物と比べると、近くに学習フレームがある場合は PSNR 約 29 dB、経路の区間ごと外した場合は約 18 dB でした。
- Brush は Vulkan (wgpu) で GPU を選びます。GPU が複数ある機械では、CUDA の番号と Vulkan の番号が一致しないことがあります。作者の機械では逆でした。`DRI_PRIME=pci-<バス番号>` と `MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE=1` で、使う GPU を指定できます。
- Brush は panic しても終了コード 0 を返すことがあります。成否は書き出された PLY の有無で判断します。
- ゲートと台を含む箱 (作者の例では、台の中心から ±0.30 m、床の 2 cm 上から 1.15 m まで) の中に中心があるガウシアンを取り除きます。床は残します。

## 5. 背景を焼く

```sh
.venv/bin/python scripts/bake_background.py views --pose gate_pose.json --origin -1.2 -0.3 -0.23 --shape 25 7 7 \
    --step 0.1 --size 96 --out bake/
# bake/sparse/0 (COLMAP のテキスト形式、PINHOLE、画角 90°) の各カメラで、切り取った 3DGS を bake/faces/ に描く
.venv/bin/python scripts/bake_background.py assemble --views bake/views.json --faces bake/faces \
    --out local_backgrounds/room.npz
```

- 格子は、ゲートの手前 1.2 m から奥 1.2 m まで、横 ±0.3 m、高さ 0.4〜1.0 m、0.1 m 間隔です。6 面ずつ描くので 7,350 面になり、Brush で約 2 分かかりました。背景のファイルは約 176 MB です。
- Brush には描画だけのモードがありません。作者は、各カメラを評価用の画像として並べたデータセットを作り、学習率 0 で 1 ステップだけ回して、評価画像を保存させました。
- 描画は、カメラの位置で格子の 8 点から立方体マップを引き、方向で色を補間します。XIAO のフレームと同じ位置から描いた背景は、実物と数画素 (1 texel 未満) の範囲で重なりました。格子の補間で失われる画質は、ほぼ 0 dB でした。画質を決めるのは面の解像度です (96 px で 19.1 dB、384 px なら 26.9 dB、どちらも 3DGS を直接描いた画像との比較)。方策の入力は 64×48 なので、作者は 96 px にしました。

## 6. 学習

```sh
ROOM="--override course.background=local_backgrounds/room.npz --override randomize.background_prob=0.8"
$LIM .venv/bin/python scripts/train_student.py --teacher checkpoints/teacher_short/teacher.pkl \
    --out checkpoints/student_room --init checkpoints/student_short/student.pkl --iters 40 --beta_iters 5 $SHORT $ROOM
$LIM .venv/bin/python scripts/train_student.py --teacher checkpoints/teacher_short/teacher.pkl \
    --out checkpoints/student_room --resume --iters 40 --beta_iters 5 $SHORT $ROOM
$LIM .venv/bin/python scripts/evaluate.py --teacher checkpoints/teacher_short/teacher.pkl \
    --student checkpoints/student_room/student.pkl --conditions short_nominal short_randomised \
    --override course.background=local_backgrounds/room.npz --out results/eval_room
```

`$SHORT` は [セットアップ](setup.md) のものです。教師は背景を見ないので、学習し直す必要はありません。

作者の部屋での成功率です (この環境の中での実測。256 エピソード、公称 / ランダム化)。

| 生徒 | 背景あり | 背景なし (合成の部屋) |
|---|---|---|
| 合成の部屋だけで学習 (`student_short`) | 0.07 / 0.02 | 0.99 / 0.67 |
| 背景だけで学習 | 0.99 / 0.82 | 0.04 / 0.04 |
| `background_prob=0.8` | 0.99 / 0.77 | 0.90 / 0.47 |
| `background_prob=0.5` | 0.98 / 0.70 | 0.99 / 0.62 |

- 背景だけで学習した生徒は、背景を外すとほとんど通れません。ゲートではなく、背景との位置関係を手がかりにして飛んでいると考えます (推定)。実際の部屋でも、照明や家具が変わると同じことが起きるおそれがあります。
- `randomize.background_prob` は、エピソードごとに背景を使う確率です。背景を使わない回は合成の部屋になります。この確率を上げると背景ありの成功率が上がり、背景なしの成功率が下がります。
- `background_prob=0.8` で学習の乱数だけを変えた 2 本目は、0.99 / 0.79 と 0.91 / 0.54 でした。学習の乱数による揺れは ±0.05 ほどと見ています (推定)。DAgger の 1 反復あたりの勾配の歩数 (`--grad_steps`、既定 250) を 125 や 500 にしても、背景ありの成績は変わりませんでした。背景なしの公称は 0.77 (125)、0.90 (250)、0.42 (500) と大きく振れます。
- どの生徒でも、ランダム化の失敗のうち床に落ちる 16〜18 件は、ホバーの余裕が無いドメイン (重い、推力が弱い) で起きています。教師も同じように落ちます。

この表の値は、どれもシミュレーターの中のものです。実物の画像と実機では、まだ確かめていません。
