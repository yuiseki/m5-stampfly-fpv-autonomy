# シミュレータの選定

[English](simulator-choice.md) | 日本語

[StampFly Ecosystem](https://github.com/M5Fly-kanazawa/stampfly_ecosystem) (MIT、コミット f0041b76、2026-11-27) には、次の 3 つのシミュレータがあります。

| 候補 | 中身 | 長所 | 学習に使わない理由 |
|---|---|---|---|
| SILS (`simulator/sils`) | MuJoCo 3.9 の機体に、手を加えていない機体ファームウェアを決定的な擬似 RTOS で載せたもの | ファームウェアそのものが動く。ESKF、状態機械、電池の電圧降下まで含む | 1 本の C++ プロセスが実時間程度で進む (15 秒の飛行に約 14 秒)。Python から 1 ステップずつ進める口がなく、スティックはシナリオファイルか、実時間で読む標準入力でしか入らない。並列の強化学習には使えない |
| MuJoCo (MJX) | SILS の機体モデル | GPU なら並列にできる | ファームウェア部分は C++ のままなので、MJX に移すにはファームウェアの移植が要る。GPU が要る |
| Genesis | 汎用の物理と描画 | 並列、描画あり | ファームウェアの応答 (PID、ミキサー、推力からデューティーへの変換、モーター) は無く、移植が要るのは同じ。GPU が要る |
| VPython | 教育用の可視化つきシミュレータ | 読みやすい | 逐次実行で遅い |

そこで、次のように役割を分けました。

- 学習用: JAX で書いた専用の環境 (`sim/`)。エコシステムのモーター式 (SILS の `plant.cpp`) と、ファームウェアの STABILIZE の経路 (`pid.hpp`、`pid_controller.cpp`、`actuator.cpp`、`command.cpp`) を関数ごとに移植しました。32 コアの CPU で `vmap` と `jit` を使い、約 3 万ステップ/秒 (PPO の更新込み) で回ります。参考にした crazyflow (MIT) と同じ作りです。
- 基準: SILS。同じスティック列を SILS と JAX の両方に入れて、応答を突き合わせます ([SILS での再評価](sils.ja.md))。

参考にした OSS は次の 4 つです (いずれもコードは複製していません)。

- [crazyflow](https://github.com/learnsyslab/crazyflow) (MIT): JAX で機体とファームウェアを書き、vmap で並列にする作り。
- [gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones) (MIT): 環境の切り方と報酬。
- [aerial_gym_simulator](https://github.com/ntnu-arl/aerial_gym_simulator) (BSD-3-Clause): 並列の描画と、ゲートを置く課題の作り。
- [flightmare](https://github.com/uzh-rpg/flightmare) (MIT): FPV 画像からのゲート通過という課題の立て方。
