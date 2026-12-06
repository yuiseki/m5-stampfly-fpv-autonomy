/**
 * 機体の姿勢 (roll/pitch/yaw) を three.js の回転に変換する。
 *
 * m5-stampfly-ardupilot/viz から移植した。ArduPilot と stampfly_ecosystem は同じ約束
 * (NED、FRD、内因性 Z-Y-X) なので、変換はそのまま使える。テレメトリの att は、
 * 上流の ESKF のクォータニオンを sf_math の Quat::to_euler で Z-Y-X に直したもの
 * (firmware/app/app.cpp の build_telem)。
 *
 * ここが本作業でいちばん間違えやすい箇所なので、根拠を全部残す。
 *
 * ## 3 つの座標系
 *
 * **地球座標系 = NED**: X=北, Y=東, Z=下 (右手系)。
 * roll/pitch/yaw は、機体座標 FRD (X=前, Y=右, Z=下) の
 * NED に対する姿勢で、内因性 Z-Y-X (yaw → pitch → roll) の順。
 * 符号は pitch 正 = 機首上げ、roll 正 = 右翼下げ、yaw 正 = 右旋回。
 *
 * **モデル (StampFly.stl)**: X=前, Y=上, Z=右。
 * X が前後・Y が上下・Z が左右であることは stampfly_sim/visualizer.py の
 * 設計者コメントによる。+X が機首なのは、基板の特徴的な三角形が -X 側に
 * あることで確定した (実機で確認済み)。+Z=右 は右手系であること
 * (STL 9,740 枚すべてで巻き順と法線が一致) から Z = X × Y = 前 × 上 = 右。
 *
 * **three.js**: Y=上, X=右, Z=手前 (右手系)。
 *
 * ## 変換
 *
 * 点は モデル → FRD → NED → three.js と移る。よって
 *
 *     R_world = B · R_nb · M
 *
 * - `M` : モデル軸 → FRD 軸
 * - `R_nb`: FRD → NED (roll/pitch/yaw から作る)
 * - `B` : NED → three.js ワールド
 *
 * 機首が画面奥 (-Z) を向く配置にしてある。カメラを +Z 側に置くと機体を
 * 後ろから見る形になり、実機を手前に向けて置いたときの見え方と一致する。
 */
import * as THREE from 'three';

/**
 * NED → three.js ワールド。
 * 北(1,0,0) → (0,0,-1) 画面奥 / 東(0,1,0) → (1,0,0) 右 / 下(0,0,1) → (0,-1,0) 下
 */
const NED_TO_THREE = new THREE.Matrix4().set(
  0, 1, 0, 0,
  0, 0, -1, 0,
  -1, 0, 0, 0,
  0, 0, 0, 1,
);

/**
 * モデル軸 → FRD 軸。
 * モデル +X(前) → (1,0,0) / +Y(上) → (0,0,-1) / +Z(右) → (0,1,0)
 */
const MODEL_TO_FRD = new THREE.Matrix4().set(
  1, 0, 0, 0,
  0, 0, 1, 0,
  0, -1, 0, 0,
  0, 0, 0, 1,
);

/** FRD → NED。内因性 Z-Y-X なので Rz(yaw)·Ry(pitch)·Rx(roll)。 */
function bodyToNed(roll: number, pitch: number, yaw: number): THREE.Matrix4 {
  const cr = Math.cos(roll), sr = Math.sin(roll);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const cy = Math.cos(yaw), sy = Math.sin(yaw);

  return new THREE.Matrix4().set(
    cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, 0,
    sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, 0,
    -sp, cp * sr, cp * cr, 0,
    0, 0, 0, 1,
  );
}

const scratch = new THREE.Matrix4();

/** 姿勢からモデルに与える回転行列を作る。 */
export function attitudeMatrix(roll: number, pitch: number, yaw: number): THREE.Matrix4 {
  return scratch
    .copy(NED_TO_THREE)
    .multiply(bodyToNed(roll, pitch, yaw))
    .multiply(MODEL_TO_FRD);
}

/** 姿勢からクォータニオンを作る (補間したいとき用)。 */
export function attitudeQuaternion(
  roll: number,
  pitch: number,
  yaw: number,
  out = new THREE.Quaternion(),
): THREE.Quaternion {
  return out.setFromRotationMatrix(attitudeMatrix(roll, pitch, yaw));
}

/**
 * 変換が正しいかの自己検査。開発時にコンソールへ出す。
 * ここが壊れると「それらしく動くが実機と合わない」という最悪の壊れ方をするので、
 * 目視ではなく数値で確かめる。
 */
export function selfTest(): { name: string; ok: boolean; detail: string }[] {
  const d = Math.PI / 180;
  const results: { name: string; ok: boolean; detail: string }[] = [];

  const apply = (r: number, p: number, y: number, v: THREE.Vector3) =>
    v.clone().applyMatrix4(attitudeMatrix(r, p, y));

  const NOSE = new THREE.Vector3(1, 0, 0); // モデルの機首方向
  const UP = new THREE.Vector3(0, 1, 0); // モデルの上方向
  const RIGHT = new THREE.Vector3(0, 0, 1); // モデルの右方向

  const check = (name: string, got: THREE.Vector3, want: THREE.Vector3) => {
    const ok = got.distanceTo(want) < 1e-6;
    results.push({
      name,
      ok,
      detail: `got (${got.x.toFixed(3)}, ${got.y.toFixed(3)}, ${got.z.toFixed(3)}) ` +
        `want (${want.x.toFixed(3)}, ${want.y.toFixed(3)}, ${want.z.toFixed(3)})`,
    });
  };

  // 水平: 機首は画面奥(-Z)、上は+Y、右は+X
  check('水平: 機首が画面奥', apply(0, 0, 0, NOSE), new THREE.Vector3(0, 0, -1));
  check('水平: 上が上', apply(0, 0, 0, UP), new THREE.Vector3(0, 1, 0));
  check('水平: 右が右', apply(0, 0, 0, RIGHT), new THREE.Vector3(1, 0, 0));

  // pitch 正 = 機首上げ → 機首の Y 成分が正
  const nosePitch = apply(0, 30 * d, 0, NOSE);
  results.push({
    name: 'pitch +30 で機首が上がる',
    ok: nosePitch.y > 0.49 && nosePitch.y < 0.51,
    detail: `機首の Y = ${nosePitch.y.toFixed(3)} (sin30 = 0.5 を期待)`,
  });

  // roll 正 = 右翼下げ → 右方向の Y 成分が負
  const rightRoll = apply(30 * d, 0, 0, RIGHT);
  results.push({
    name: 'roll +30 で右が下がる',
    ok: rightRoll.y < -0.49 && rightRoll.y > -0.51,
    detail: `右方向の Y = ${rightRoll.y.toFixed(3)} (-sin30 = -0.5 を期待)`,
  });

  // yaw +90 = 右旋回 → 機首が画面右(+X)
  check('yaw +90 で機首が右', apply(0, 0, 90 * d, NOSE), new THREE.Vector3(1, 0, 0));

  return results;
}
