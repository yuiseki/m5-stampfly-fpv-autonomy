import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { STLLoader } from 'three/examples/jsm/loaders/STLLoader.js';
import { attitudeQuaternion, selfTest } from './orientation.js';

// 8787〜8791 は母艦の tunnel-mcp が使っているので 8807
const WS_URL = import.meta.env.VITE_WS_URL ?? `ws://${location.hostname}:8807`;

// ---------------------------------------------------------------- HUD
//
// setStatus は STL の読み込みコールバックや WebSocket の接続処理から呼ばれる。
// これらはモジュール評価中に走るので、**HUD の定義はそれらより前に置くこと**。
// 後ろに置くと `Cannot access 'statuses' before initialization` になる
// (const の TDZ。関数の中からの参照なので型チェックでは捕まらない)。

const hud = document.getElementById('hud')!;
const logEl = document.getElementById('log')!;
const statuses = new Map<string, string>();

function setStatus(key: string, text: string): void {
  statuses.set(key, text);
}

function pushLog(text: string): void {
  const line = document.createElement('div');
  line.textContent = text;
  logEl.prepend(line);
  while (logEl.childElementCount > 12) logEl.lastElementChild!.remove();
}

const deg = (r: number) => (r * 180) / Math.PI;

// ---------------------------------------------------------------- シーン

const app = document.getElementById('app')!;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0e1116);

const camera = new THREE.PerspectiveCamera(45, 1, 1, 5000);
camera.position.set(90, 110, 260);

// WebGL が使えないと three.js は例外を投げ、以降のコードが全て止まって
// 画面が真っ黒になる。原因が分からず困るので、ここで捕まえて理由を出す。
let renderer: THREE.WebGLRenderer;
try {
  renderer = new THREE.WebGLRenderer({ antialias: true });
} catch (e) {
  hud.innerHTML =
    '<span class="ng">WebGL コンテキストを作成できませんでした。</span><br>' +
    'GPU が使用中か、ブラウザで WebGL が無効になっています。<br>' +
    String(e);
  throw e;
}
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
app.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.target.set(0, 0, 0);

scene.add(new THREE.HemisphereLight(0xbfd4ff, 0x202028, 1.5));
const key = new THREE.DirectionalLight(0xffffff, 2.0);
key.position.set(120, 200, 160);
scene.add(key);
const fill = new THREE.DirectionalLight(0x88aaff, 0.6);
fill.position.set(-150, 60, -120);
scene.add(fill);

// 地面のグリッド。機体が傾いたことを分かりやすくするための基準。
const grid = new THREE.GridHelper(400, 20, 0x39506b, 0x223044);
grid.position.y = -60;
scene.add(grid);

// ワールドの方位。機首の基準が画面奥 (-Z) であることを示す。
const northMark = new THREE.Mesh(
  new THREE.ConeGeometry(6, 18, 16),
  new THREE.MeshBasicMaterial({ color: 0x4f7fff }),
);
northMark.position.set(0, -60, -180);
northMark.rotation.x = -Math.PI / 2;
scene.add(northMark);

// ---------------------------------------------------------------- 機体

/** 姿勢を与えるグループ。モデルはこの中でモデル座標のまま置く。 */
const body = new THREE.Group();
scene.add(body);

// 機首を示す矢印 (モデル +X 方向)。前後の取り違えを目で確認できるようにする。
const noseArrow = new THREE.Mesh(
  new THREE.ConeGeometry(5, 16, 16),
  new THREE.MeshBasicMaterial({ color: 0xff5252 }),
);
noseArrow.position.set(48, 0, 0);
noseArrow.rotation.z = -Math.PI / 2;
body.add(noseArrow);

// 右方向を示す印 (モデル +Z 方向)。左右の取り違えの確認用。
const rightMark = new THREE.Mesh(
  new THREE.SphereGeometry(4, 16, 12),
  new THREE.MeshBasicMaterial({ color: 0x4caf50 }),
);
rightMark.position.set(0, 0, 48);
body.add(rightMark);

new STLLoader().load(
  'StampFly.stl',
  (geometry) => {
    geometry.computeVertexNormals();
    // 原点が幾何中心から +X 側に約 8.7mm ずれているので、重心まわりで回るように寄せる
    geometry.computeBoundingBox();
    const c = new THREE.Vector3();
    geometry.boundingBox!.getCenter(c);
    geometry.translate(-c.x, -c.y, -c.z);

    const mesh = new THREE.Mesh(
      geometry,
      new THREE.MeshStandardMaterial({
        color: 0xc8ccd4,
        metalness: 0.25,
        roughness: 0.55,
      }),
    );
    body.add(mesh);
    setStatus('model', 'STL 読み込み完了');
  },
  undefined,
  (err) => {
    console.error(err);
    setStatus('model', '<span class="ng">STL の読み込みに失敗しました</span>');
  },
);

// ---------------------------------------------------------------- テレメトリ

/** host/sfa/vizserver.py の telem_message。角度は rad、位置は NED [m]。値が無いときは null。 */
interface Telemetry {
  type: 'telemetry';
  link: boolean;
  hz: number;
  roll: number | null;
  pitch: number | null;
  yaw: number | null;
  voltageMv: number;
  batteryPct: number;
  state: string;
  mode: string;
  guidMode: number;
  armed: boolean;
  tofM: number | null;
  pos: (number | null)[];
  vel: (number | null)[];
  motor: number[];
  flags: number;
  rssi: number;
  cmdAgeMs: number;
}

const target = new THREE.Quaternion();
let hasAttitude = false;
let latest: Telemetry | null = null;

/**
 * yaw の基準を打ち消すオフセット [rad]。
 *
 * 上流の ESKF は磁気を使わない (eskf.use_mag の既定が false) ので、
 * yaw はジャイロの積分だけで決まる**相対値**であって絶対方位ではない。
 * 着地のたびに 0 付近へ戻ることも実機の記録で見ている (CHECKED.md)。
 * したがって「いまの向きを正面とする」は表示側で引き算するのが素直で、
 * 機体の状態を一切変えずに何度でもやり直せる。
 *
 * roll と pitch は重力を基準にした絶対値なので、同じことをしてはいけない。
 * 機体が本当に傾いているのか基準がずれているのかを見分けられなくなる。
 */
let yawOffset = 0;

function applyAttitude(t: Telemetry): void {
  if (t.roll === null || t.pitch === null || t.yaw === null) return;
  attitudeQuaternion(t.roll, t.pitch, t.yaw - yawOffset, target);
  hasAttitude = true;
}

function zeroYaw(): void {
  if (!latest || latest.yaw === null) return;
  yawOffset = latest.yaw;
  applyAttitude(latest);
  pushLog(`いまの向きを正面にしました (yaw ${deg(yawOffset).toFixed(1)}° を基準に)`);
}

function clearYaw(): void {
  yawOffset = 0;
  if (latest) applyAttitude(latest);
  pushLog('yaw の基準を機体のものに戻しました');
}

document.getElementById('zeroYaw')!.addEventListener('click', zeroYaw);
document.getElementById('clearYaw')!.addEventListener('click', clearYaw);
addEventListener('keydown', (e) => {
  if (e.key === 'z' || e.key === 'Z') zeroYaw();
  if (e.key === 'x' || e.key === 'X') clearYaw();
});

function connect(): void {
  setStatus('link', `${WS_URL} へ接続中...`);
  const ws = new WebSocket(WS_URL);

  ws.onopen = () => setStatus('link', 'ブリッジに接続しました');
  ws.onclose = () => {
    setStatus('link', '<span class="ng">ブリッジが切断されました</span>。3 秒後に再接続します');
    setTimeout(connect, 3000);
  };
  ws.onerror = () =>
    setStatus('link', '<span class="ng">ブリッジに接続できません</span> (host/tools/viz_bridge.py か fly_hover.py --viz は動いていますか)');

  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data as string);
    if (msg.type === 'telemetry') {
      latest = msg as Telemetry;
      applyAttitude(latest);
    } else if (msg.type === 'statustext') {
      pushLog(msg.text as string);
    }
  };
}

connect();

// ---------------------------------------------------------------- 自己検査

const tests = selfTest();
const failed = tests.filter((t) => !t.ok);
console.log('%c座標変換の自己検査', 'font-weight:bold');
for (const t of tests) console.log(`${t.ok ? 'OK  ' : 'NG  '}${t.name}: ${t.detail}`);
setStatus(
  'test',
  failed.length === 0
    ? '<span class="ok">座標変換の自己検査: 全て OK</span>'
    : `<span class="ng">座標変換の自己検査: ${failed.length} 件失敗 (コンソール参照)</span>`,
);

// ---------------------------------------------------------------- ループ

const angle = (r: number | null) => (r === null ? '    ---' : deg(r).toFixed(1).padStart(7));
const metres = (v: number | null) => (v === null ? '  ---' : v.toFixed(2).padStart(5));

/** テレメトリの flags (protocol/sfa_link.h の SFA_TF_*)。 */
function flagNames(f: number): string {
  const names: [number, string][] = [
    [0x04, 'リンク途絶: ホバリング'],
    [0x08, 'リンク途絶: 着陸'],
    [0x10, '速度指令中'],
    [0x20, 'モーター試験中'],
  ];
  return names.filter(([bit]) => f & bit).map(([, n]) => n).join(' / ');
}

function updateHud(): void {
  const t = latest;
  const rows: string[] = [];
  if (t) {
    const yawShown =
      yawOffset !== 0 && t.yaw !== null
        ? `  <span class="ok">(表示 ${deg(t.yaw - yawOffset).toFixed(1)}&deg;)</span>`
        : '';
    rows.push(
      `<b>${t.state}</b>  ${t.mode}  誘導 ${t.guidMode}  ${t.armed ? '<span class="ng">ARMED</span>' : 'disarmed'}`,
      '',
      `<b>roll</b>  ${angle(t.roll)}&deg;`,
      `<b>pitch</b> ${angle(t.pitch)}&deg;`,
      `<b>yaw</b>   ${angle(t.yaw)}&deg;${yawShown}`,
      '',
      `高度 (ToF) ${metres(t.tofM)} m`,
      `位置 (NED) ${metres(t.pos[0])} ${metres(t.pos[1])} ${metres(t.pos[2])} m`,
      `モーター   ${t.motor.map((m) => String(m).padStart(4)).join(' ')}`,
      `電池 ${(t.voltageMv / 1000).toFixed(2)} V (${t.batteryPct}%)`,
      '',
      `テレメトリ ${t.hz} Hz / RSSI ${t.rssi} dBm / リンク ${t.link ? '<span class="ok">あり</span>' : '<span class="ng">なし</span>'}`,
    );
    const fl = flagNames(t.flags);
    if (fl) rows.push(`<span class="ng">${fl}</span>`);
  } else {
    rows.push('テレメトリ待ち...');
  }
  rows.push('', ...[...statuses.values()]);
  hud.innerHTML = rows.join('<br>');
}

function resize(): void {
  const w = app.clientWidth;
  const h = app.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);
resize();

renderer.setAnimationLoop(() => {
  if (hasAttitude) {
    // 通信のジッタを吸収するため、目標姿勢へ滑らかに寄せる
    body.quaternion.slerp(target, 0.35);
  }
  controls.update();
  updateHud();
  renderer.render(scene, camera);
});
