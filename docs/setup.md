# セットアップと実行

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "jax[cpu]" flax optax numpy pyyaml opencv-python-headless \
    matplotlib pytest imageio imageio-ffmpeg
uv pip install --python .venv/bin/python -e .
```

以下のコマンドの `$LIM` は、メモリと CPU の上限を掛けるための前置きです。学習と評価はメモリと CPU を大きく使うので、作者は Linux の systemd-run で上限を掛けて走らせました (下の値は 32 コア、メモリ 94 GB の機械でのもの)。上限が要らなければ `LIM=` と空にしてください。

```sh
LIM="systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 -p CPUQuota=2400% --"
$LIM .venv/bin/python -m pytest -q                         # テスト (CPU 4 コアで約 4 分)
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

SILS との比較には、[StampFly Ecosystem](https://github.com/M5Fly-kanazawa/stampfly_ecosystem) を取得して SILS を一度ビルドしておきます。比較に使った版はコミット f0041b76 です。Ecosystem の README にある「コアだけ」の構成 (`-DSILS_BUILD_MUJOCO_SMOKE=OFF`) では MuJoCo が取得されず `emu_vehicle` のビルドが止まるので、`ON` にします。

```sh
git clone https://github.com/M5Fly-kanazawa/stampfly_ecosystem.git <ecosystem>
git -C <ecosystem> checkout f0041b76
cd <ecosystem>/simulator/sils
cmake -S . -B build -G Ninja -DSILS_BUILD_MUJOCO_SMOKE=ON && cmake --build build -j 16 --target emu_vehicle
cd -
export STAMPFLY_ECOSYSTEM=<ecosystem>
$LIM .venv/bin/python scripts/sils_steps.py     # スティックのステップ応答
$LIM .venv/bin/python scripts/sils_policy.py    # 方策のスティック列を SILS で再生
```

## ファイル構成

```
configs/default.yaml               時間、カメラ、コース、報酬、ランダム化の範囲
configs/vehicle/stampfly_37g.yaml  エコシステムの素の機体モデル (値ごとに出典)
configs/vehicle/stampfly_xiao.yaml XIAO 付き (未計測、推定と仮置き)
stampfly_fpv/vehicle.py            モーター、電池、剛体、ファームウェアの STABILIZE 経路
stampfly_fpv/env.py                環境 (遅延、カメラのフレーム、判定、報酬、ランダム化)
stampfly_fpv/course.py             ゲートとコース
stampfly_fpv/render.py             レイキャスターと 2 つの劣化経路
stampfly_fpv/policies.py           ランダム方策と手書き方策 (特権情報つき)
stampfly_fpv/ppo.py                教師の PPO
stampfly_fpv/student.py            生徒の観測と網
stampfly_fpv/evaluate.py           評価の指標
stampfly_fpv/sils.py               SILS のシナリオ、実行、ログの読み込み、JAX での再生
stampfly_fpv/viz.py                リプレイ動画
scripts/                           実行用スクリプト
checkpoints/                       学習済みの教師と生徒、学習ログ
results/                           評価表、グラフ、リプレイ動画、SILS の比較
tests/                             単体テスト
```
