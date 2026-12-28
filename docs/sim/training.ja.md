# 学習

[English](training.md) | 日本語

このページは、映像から直接スティックを出す最初の方式のものです。この方式は、実機ではゲートを通れませんでした ([飛行の記録](flight-log.ja.md))。いま飛ばしている方式は [gate-state.ja.md](gate-state.ja.md) にあります。

## 教師 (特権情報つき、PPO)

- 観測: 今のゲートの座標系での位置・速度・姿勢 (遅延なし)、角速度、次のゲート、過去 4 回のスティック、ドメインの値 (ホバーの throttle、制御遅延、質量、推力効率)。
- 行動: スティックの平均値 (ガウス方策)。出力 a は throttle = (a0 + 1)/2、roll/pitch/yaw = a1..a3 に写します。
- PPO: 1024 環境 × 64 ステップ、4 エポック、8 ミニバッチ、γ 0.99、λ 0.95、clip 0.2、学習率 3e-4。ドメインランダム化をすべて有効にし、1〜3 ゲートのコースを混ぜて学習。8,000 万ステップ、約 45 分 (CPU)。

## 生徒 (FPV、DAgger)

- 観測: 遅延・劣化した 64×48 のカラー画像 3 枚 (新しい順) とそれぞれの経過時間、過去 4 回のスティック。地上 PC が実際に持っている情報だけです。
- 網: 畳み込み 4 層 + 全結合 3 層。出力は tanh。
- 学習: DAgger。各反復で 256 環境 × 64 ステップを走らせ、実行する行動は確率 β で教師、それ以外は生徒 (β は 15 反復で 1 から 0 へ)。訪れたすべての状態に、真の状態から計算した教師の行動を正解として付け、15 万件の集約バッファから回帰します。40 反復を 1 回走らせたあと、`--resume` で 40 反復ずつ 2 回続け、計 120 反復 (約 4 時間、CPU)。続けるときバッファは空から始まります (β は 0 のまま)。固定シードの評価では 80 反復と 120 反復の差が誤差の範囲に収まったので、そこで止めました。
- 非対称 actor-critic ではなく DAgger にした理由: 教師がすでに十分強く、生徒の状態分布の上で教師の行動を直接教えるほうが、画像からの強化学習 (CPU では遅い) よりサンプル効率がよいためです。

## 速度を抑えて学習し直す

報酬の `speed` (既定 0) を正にすると、速度が `speed_limit` [m/s] を超えた分の 2 乗に比例する罰が入ります。`--override` で設定を変え、`--init` で既存の重みから始めます。

```sh
.venv/bin/python scripts/train_teacher.py --out checkpoints/teacher_slow --init checkpoints/teacher/teacher.pkl \
    --steps 30000000 --override reward.speed=0.5 --override reward.speed_limit=1.2
.venv/bin/python scripts/train_student.py --teacher checkpoints/teacher_slow/teacher.pkl --out checkpoints/student_slow \
    --init checkpoints/student/student.pkl --iters 40 --beta_iters 5 \
    --override reward.speed=0.5 --override reward.speed_limit=1.2
.venv/bin/python scripts/evaluate.py --teacher checkpoints/teacher_slow/teacher.pkl \
    --student checkpoints/student_slow/student.pkl --out results/eval_slow
```

教師は約 20 分、生徒は 1 反復あたり約 2.5 分でした (CPU 16 スレッド)。

## 周回コースで学習し直す

`course.circuit=true` で、ゲートを輪に並べたコースになります ([環境](environment.ja.md#コース報酬終了条件))。速度を抑えた教師と生徒から始めて、12 ゲート、2 周、楕円 0〜0.3 のコースで追加学習しました。コマンドは [セットアップ](setup.ja.md) に、結果は [結果](results.ja.md#周回コース-checkpointsteacher_circuitcheckpointsstudent_circuit) にあります。エピソードが長い (1 回 35〜40 秒) ので、64 ステップごとの集計に出る成功率は、その間に終わった数回から二十数回ぶんの粗い値です。
