# シミュレーションと学習: セットアップと実行

[English](setup.md) | 日本語

コマンドはすべて `sim/` の中で実行します。

いま飛ばしている方式 (角の検出、状態推定、状態だけを見る方策) の訓練は [gate-state.ja.md](gate-state.ja.md#自分で訓練する) にあります。このページのコマンドは、最初の方式 (教師と、映像から直接スティックを出す生徒) と SILS のものです。

```sh
cd sim
```

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "jax[cpu]" flax optax numpy pyyaml opencv-python-headless \
    matplotlib pytest imageio imageio-ffmpeg pyserial
uv pip install --python .venv/bin/python -e .
```

以下のコマンドの `$LIM` は、メモリと CPU の上限を掛けるための前置きです。学習と評価はメモリと CPU を大きく使うので、作者は Linux の systemd-run で上限を掛けて走らせました (下の値は 32 コア、メモリ 94 GB の機械でのもの)。上限が要らなければ `LIM=` と空にしてください。

```sh
LIM="systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 -p CPUQuota=2400% --"
$LIM .venv/bin/python -m pytest -q                         # テスト (逐次、2回目以降は .jax_cache を再利用)
$LIM .venv/bin/python scripts/run_tests.py                 # テスト (並列実行、約 1〜2 分)
$LIM .venv/bin/python scripts/replay_baselines.py          # 学習前: ランダム方策と手書き方策のリプレイ動画
$LIM .venv/bin/python scripts/train_teacher.py --steps 80e6 # 教師 (約 45 分)
$LIM .venv/bin/python scripts/train_student.py --iters 40 --beta_iters 15   # 生徒 (40 反復、約 85 分)
$LIM .venv/bin/python scripts/train_student.py --resume --iters 40 --beta_iters 15   # 続き (2 回で計 120 反復)
$LIM .venv/bin/python scripts/evaluate.py --episodes 256   # 固定シードの評価表
$LIM .venv/bin/python scripts/evaluate.py --true-pipeline --episodes 16      # 生徒を本物の劣化経路で評価
$LIM .venv/bin/python scripts/replay_policy.py --policy teacher
$LIM .venv/bin/python scripts/replay_policy.py --policy student
$LIM .venv/bin/python scripts/plot_training.py
```

周回コース (ゲートを輪に並べて何周もする) の学習、評価、動画:

```sh
CIRC="--override course.circuit=true --override course.num_gates=12 --override course.laps=2 --override course.room=[11.0,11.0,2.4] --override course.episode_time=3.0 --override course.circuit_oval=0.3"
SLOW="--override reward.speed=0.5 --override reward.speed_limit=1.2"
$LIM .venv/bin/python scripts/train_teacher.py --out checkpoints/teacher_circuit --init checkpoints/teacher_slow/teacher.pkl --steps 30000000 $SLOW $CIRC
$LIM .venv/bin/python scripts/train_student.py --teacher checkpoints/teacher_circuit/teacher.pkl --out checkpoints/student_circuit \
    --init checkpoints/student_slow/student.pkl --iters 40 --beta_iters 5 $SLOW $CIRC
$LIM .venv/bin/python scripts/train_student.py --teacher checkpoints/teacher_circuit/teacher.pkl --out checkpoints/student_circuit \
    --resume --iters 80 --beta_iters 5 $SLOW $CIRC
$LIM .venv/bin/python scripts/evaluate.py --teacher checkpoints/teacher_circuit/teacher.pkl --student checkpoints/student_circuit/student.pkl \
    --episodes 64 --conditions circuit12_nominal circuit12_randomised circuit12_oval_randomised --out results/eval_circuit
$LIM .venv/bin/python scripts/replay_3d.py --student checkpoints/student_circuit/student.pkl --circuit --gates 12 --laps 2 \
    --room "[11.0,11.0,2.4]" --override course.episode_time=3.0 --episodes 1 --seed 3 --out results/replays/student_circuit_3d.mp4
```

段ボールのゲートと狭い部屋 (作者の部屋の配置) の学習と評価:

```sh
TAB="--override setup=cardboard_table --override course.num_gates=3 --override course.room=[9.0,7.0,2.4] --override course.random_num_gates=true"
SHORT="--override setup=cardboard_table_short --override course.num_gates=1 --override course.room=[2.4,3.0,2.4] --override course.random_num_gates=false"
$LIM .venv/bin/python scripts/train_teacher.py --out checkpoints/teacher_table --init checkpoints/teacher_slow/teacher.pkl --steps 30000000 $TAB $SLOW
$LIM .venv/bin/python scripts/train_teacher.py --out checkpoints/teacher_short --init checkpoints/teacher_table/teacher.pkl --steps 30000000 $SHORT
$LIM .venv/bin/python scripts/train_student.py --teacher checkpoints/teacher_short/teacher.pkl --out checkpoints/student_short \
    --init checkpoints/student_slow/student.pkl --iters 40 --beta_iters 10 $SHORT
$LIM .venv/bin/python scripts/train_student.py --teacher checkpoints/teacher_short/teacher.pkl --out checkpoints/student_short --resume --iters 80 --beta_iters 10 $SHORT
$LIM .venv/bin/python scripts/evaluate.py --teacher checkpoints/teacher_short/teacher.pkl --student checkpoints/student_short/student.pkl \
    --conditions short_nominal short_randomised --out results/eval_short
$LIM .venv/bin/python scripts/shadow_replay.py <XIAO の記録> --student checkpoints/student_short/student.pkl --out-csv shadow.csv
```

この節の方策の重みは配っていません。上の手順で作れます (`checkpoints/` には設定と学習の記録だけがあります)。

散らかった部屋は `$SHORT` の `setup=` を `cardboard_table_short_clutter` に替え、`student_short` から `--beta_iters 5` で 40 反復、`--resume --iters 60` でさらに 60 反復、合計 100 反復回しました (`checkpoints/student_clutter`)。`--resume` の `--iters` は追加の反復数です (`student_short` も合計 120 反復)。

GPU を使う場合 (任意)。CUDA 版の JAX を別の仮想環境に入れ、上のコマンドの `.venv` を `.venv-gpu` に読み替えます。作者は RTX 3060 (12 GB) 1 枚で、周回コースの教師 3,000 万ステップを約 16 分、生徒の DAgger を 1 反復 約 10 秒 (CPU では約 150 秒) で回しました。

```sh
uv venv --python 3.12 .venv-gpu
uv pip install --python .venv-gpu/bin/python "jax[cuda12]" flax optax numpy pyyaml opencv-python-headless scipy imageio imageio-ffmpeg pytest
uv pip install --python .venv-gpu/bin/python -e .
export CUDA_VISIBLE_DEVICES=0                  # 使う GPU を 1 枚に限る
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.7      # JAX が最初に確保する VRAM の割合
```

SILS との比較には、リポジトリのサブモジュール `ecosystem/` ([StampFly Ecosystem](https://github.com/M5Fly-kanazawa/stampfly_ecosystem)、コミット f0041b76) の SILS を一度ビルドしておきます。Ecosystem の README にある「コアだけ」の構成 (`-DSILS_BUILD_MUJOCO_SMOKE=OFF`) では MuJoCo が取得されず `emu_vehicle` のビルドが止まるので、`ON` にします。

```sh
cmake -S ../ecosystem/simulator/sils -B ../ecosystem/simulator/sils/build -G Ninja -DSILS_BUILD_MUJOCO_SMOKE=ON
cmake --build ../ecosystem/simulator/sils/build -j 16 --target emu_vehicle
$LIM .venv/bin/python scripts/sils_steps.py     # スティックのステップ応答
$LIM .venv/bin/python scripts/sils_policy.py    # 方策のスティック列を SILS で再生
```

閉ループ (機体のファームウェアとこのリポジトリの機体アプリを SILS の上で動かし、本物の電文で方策に飛ばさせる) には、機体アプリを組み込んだ SILS を別にビルドします。出力は `build/sils-app/emu_vehicle` です。これが無いと `tests/test_sils_link.py` は飛ばされます。

```sh
sils_app/build.sh
$LIM .venv/bin/python scripts/sils_closed_loop.py --episodes 16                 # 生徒が SILS の機体でゲートをくぐる
$LIM .venv/bin/python scripts/sils_closed_loop.py --episodes 16 --noise n2 --tag noise
$LIM .venv/bin/python scripts/sils_closed_loop.py --episodes 16 --no-speed-limit --tag nominal   # 前進スティックの抑えなし
```

実機で方策を走らせる道具は `scripts/fly_policy.py` です。映像は `host/tools/record.py --forward` から受け取ります。使い方は [gate-state.ja.md](gate-state.ja.md#飛ばす) にあります。

## ファイル構成

```
configs/default.yaml               時間、カメラ、コース、報酬、ランダム化の範囲
configs/vehicle/stampfly_37g.yaml  エコシステムの素の機体モデル (値ごとに出典)
configs/vehicle/stampfly_xiao.yaml XIAO 付き (質量と重心は実測、慣性は推定)
stampfly_fpv/vehicle.py            モーター、電池、剛体、ファームウェアの STABILIZE 経路
stampfly_fpv/env.py                環境 (遅延、カメラのフレーム、判定、報酬、ランダム化)
stampfly_fpv/course.py             ゲートとコース
stampfly_fpv/render.py             レイキャスターと 2 つの劣化経路
stampfly_fpv/policies.py           ランダム方策と手書き方策 (特権情報つき)
stampfly_fpv/ppo.py                教師の PPO
stampfly_fpv/student.py            生徒の観測と網
stampfly_fpv/evaluate.py           評価の指標
stampfly_fpv/sils.py               SILS のシナリオ、実行、ログの読み込み、JAX での再生
stampfly_fpv/sils_link.py          機体アプリ入りの SILS を、本物の電文で 1 ステップずつ進める (閉ループ)
stampfly_fpv/deploy.py             地上 PC で動く生徒 (映像を入れるとスティックが出る。SILS と実機で共通)
stampfly_fpv/runner.py             実機用: 映像の受け取りと、方策がスティックを持つ区間
sils_app/                          SILS に機体アプリ (firmware/app) を組み込むビルド
stampfly_fpv/viz.py                リプレイ動画
scripts/                           実行用スクリプト
checkpoints/                       学習済みの教師と生徒、学習ログ
results/                           評価表、グラフ、リプレイ動画、SILS の比較
tests/                             単体テスト
```
