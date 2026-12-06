# m5-stampfly-fpv-sim2real

XIAO ESP32-S3 Sense を載せて FPV 機にした M5 StampFly で、ゲートをくぐる飛行を sim2real で目指すための、シミュレーション環境と学習済み方策です。

- 行動: Angle モードのスティック 4 本 (throttle、roll、pitch、yaw)、50 Hz。地上 PC から送る前提です。
- 観測: 遅れて届き劣化した XIAO の VGA 画像 (JPEG) の履歴と、過去のスティック。
- 機体とファームウェア: StampFly Ecosystem のモーターモデルとファームウェアの制御経路を JAX に移植し、SILS を基準に突き合わせました。

実機への送信、ファームウェアの書き込み、実飛行はしていません。数字はすべてシミュレーションの中のもので、実機で確かめた動作はありません。

## 結果

固定シード、各条件 256 エピソードの成功率です。

| 方策 | 1 ゲート公称 | 1 ゲートランダム化 | 3 ゲート公称 | 3 ゲートランダム化 |
|---|---|---|---|---|
| 教師 (PPO、真の状態を使う) | 1.00 | 0.90 | 1.00 | 0.87 |
| 生徒 (FPV 画像だけ、DAgger) | 0.98 | 0.69 | 0.32 | 0.35 |

- 生徒は、JPEG を通した本来の劣化画像でも同程度に飛べました。
- 生徒の弱点は、ゲート中心からのずれ (0.12 m、教師は 0.02 m) と、2 枚目以降のゲートです。
- 教師の衝突は、ホバーのデューティーが 0.84 以上の機体条件 (重い、推力効率が低い、電池が低い) に集中しました。
- SILS で方策のスティック列を再生すると、教師は 8 回中 8 回、生徒は 8 回中 7 回くぐりました。

![生徒のリプレイ](docs/images/student_replay.png)

## 使い方

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "jax[cpu]" flax optax numpy pyyaml opencv-python-headless \
    matplotlib pytest imageio imageio-ffmpeg
uv pip install --python .venv/bin/python -e .
.venv/bin/python -m pytest -q
.venv/bin/python scripts/evaluate.py --episodes 256        # 学習済み方策の評価
.venv/bin/python scripts/replay_policy.py --policy student  # リプレイ動画
```

学習、SILS との比較を含む全手順は [docs/setup.md](docs/setup.md) にあります。

## 実機に進む前に

XIAO を載せた機体の質量、重心、カメラ角度、通信と映像の遅延、モーターごとの推力が未計測です。作者の過去の飛行記録 (非公開) では、モーターの推力が対角ごとに大きく違います (曲線の 1.20 倍と 0.71 倍)。必要な計測と、飛ばしてよい条件の提案は [docs/sim2real-gaps.md](docs/sim2real-gaps.md) にまとめました。

## ドキュメント

| 文書 | 中身 |
|---|---|
| [docs/simulator-choice.md](docs/simulator-choice.md) | SILS、MuJoCo、Genesis、VPython を比べて JAX の専用環境にした理由 |
| [docs/setup.md](docs/setup.md) | セットアップ、学習から評価までのコマンド、ファイル構成 |
| [docs/environment.md](docs/environment.md) | 機体モデル、XIAO 付きの仮定、遅延、画像、コースと報酬、評価の指標 |
| [docs/training.md](docs/training.md) | 教師 (PPO) と生徒 (DAgger) |
| [docs/results.md](docs/results.md) | 評価表の全体、生徒の推移、衝突の分析、グラフと動画 |
| [docs/sils.md](docs/sils.md) | SILS とのステップ応答と方策の再生の比較 |
| [docs/sim2real-gaps.md](docs/sim2real-gaps.md) | 未解決の sim と実機の差、実飛行の前の計測と安全条件 |

## ライセンス

Apache-2.0 ([LICENSE](LICENSE))。StampFly Ecosystem (MIT) から移植した部分の表示は [NOTICE](NOTICE) にあります。
