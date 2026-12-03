// HistoSurg AR: a brain fixed in space, the phone is the pCLE probe.
// Everything clinical in this page is scripted. No classifier runs here.
import * as THREE from 'three';
import { computeBoundsTree, acceleratedRaycast } from 'three-mesh-bvh';
import { PCLE } from './pcle-meta.js';
import { brainVertex, brainFragment } from './brain-shader.js';

THREE.BufferGeometry.prototype.computeBoundsTree = computeBoundsTree;
THREE.Mesh.prototype.raycast = acceleratedRaycast;

const $ = (s) => document.querySelector(s);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const smooth = (t) => t * t * (3 - 2 * t);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const qs = new URLSearchParams(location.search);

// ---------- tuning ----------
const SCALE = 1.3;                 // the brain is shown 1.3 x life size
const MM = 0.001 * SCALE;          // local millimetres to world metres
const FOCUS_UM = 40;               // sharp up to here
const CONTACT_UM = 12;
const MAX_UM = 320;
const UNSURE_BELOW = 0.62;         // blur-aware model: below this it does not name a class
const NAIVE_FAILS_UM = 55;         // contact-only model: beyond this it calls everything healthy
const NEAR_M = 0.21, FAR_M = 0.60; // phone-to-surface distance that maps to contact .. far out of focus
const PAINT_R = 6.5;               // scan footprint on the surface, mm
const PIN_DWELL = 0.8;             // seconds of steady tumour reading before a biopsy pin drops
const MARGIN_DONE = 0.85;
const COL = { tumour: [255, 61, 168], healthy: [46, 214, 190], necrosis: [245, 176, 40], unsure: [150, 160, 196] };
const NAME = { tumour: 'TUMOUR', healthy: 'HEALTHY', necrosis: 'NECROSIS', unsure: 'UNCERTAIN' };

// ---------- state ----------
const S = {
  state: 'loading',        // loading | intro | run
  mode: 'none',            // xr | gyro | touch
  layout: 'land', fl: false, model: 'aware', truth: false,
  hold: false, demoHold: false, demo: false, demoToken: 0,
  xrOK: false, xrSession: null, xrPlaced: false, cam: false,
  spawn: 1, ndc: new THREE.Vector2(), time: 0, maxRatio: 2,
  biopsyDone: false, marginDone: false,
};
const O = {                 // orbit camera (every mode except WebXR)
  yaw: 0, pitch: -0.3, dfar: 0.56, approach: 0, rsurf: 0.09,
  alpha: 0, beta: 0, gamma: 0, haveDev: false,
};
const R = {                 // current reading
  hit: false, local: new THREE.Vector3(), world: new THREE.Vector3(), normal: new THREE.Vector3(),
  dist: 1, lift: MAX_UM, speed: 0, speedLift: 0, t: 0, nec: 0,
  truth: 'healthy', cls: 'none', conf: 0, focus: 'none', wrong: false,
  p: { tumour: 0, healthy: 0, necrosis: 0 }, shown: { tumour: 0, healthy: 0, necrosis: 0 }, dwell: 0,
};
const M = { total: 0, done: 0 };
const pins = [];

// ---------- renderer ----------
const canvas = $('#gl');
const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: 'high-performance' });
renderer.setClearColor(0x000000, 0);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, 1, 0.02, 20);
const xrCam = new THREE.PerspectiveCamera();
xrCam.matrixAutoUpdate = false;
const raycaster = new THREE.Raycaster();
raycaster.firstHitOnly = true;

const brain = new THREE.Group();
brain.scale.setScalar(MM);
scene.add(brain);
let mesh = null, geo = null, G = null, meta = null, material = null;

const uniforms = {
  uFl: { value: 0 }, uTruth: { value: 0 }, uTime: { value: 0 }, uDone: { value: 0 },
  uHit: { value: new THREE.Vector3() }, uHitOn: { value: 0 }, uHitCol: { value: new THREE.Color(0x59d8ff) }, uFoot: { value: PAINT_R }, uMM: { value: MM },
};

async function loadBrain() {
  const buf = await (await fetch('assets/brain.bin')).arrayBuffer();
  const hl = new DataView(buf).getUint32(0, true);
  meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl)));
  const base = 4 + hl;
  const T = { int16: Int16Array, uint16: Uint16Array, uint8: Uint8Array };
  const A = {};
  for (const a of meta.arrays) A[a.name] = new T[a.type](buf, base + a.offset, a.length);
  const n = meta.verts, nh = meta.vertsPerHemi, f3 = meta.facesPerHemi * 3;
  const pos = new Float32Array(n * 3), k = meta.half / 32767;
  for (let i = 0; i < pos.length; i++) pos[i] = A.pos[i] * k;
  const idx = new Uint32Array(f3 * 2);
  idx.set(A.faces, 0);
  for (let i = 0; i < f3; i++) idx[f3 + i] = A.faces[i] + nh;
  const paint = new Uint8Array(n * 4);

  geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setIndex(new THREE.BufferAttribute(idx, 1));
  for (const name of ['sulc', 'tumour', 'visible', 'necrosis']) geo.setAttribute(name, new THREE.BufferAttribute(A[name], 1, true));
  const pa = new THREE.BufferAttribute(paint, 4, true);
  pa.setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute('paint', pa);
  geo.computeVertexNormals();
  geo.computeBoundingSphere();
  geo.computeBoundsTree();

  material = new THREE.ShaderMaterial({ vertexShader: brainVertex, fragmentShader: brainFragment, uniforms });
  mesh = new THREE.Mesh(geo, material);
  brain.add(mesh);
  G = { n, pos, idx, paint, paintAttr: pa, tumour: A.tumour, necrosis: A.necrosis, visible: A.visible, margin: A.margin, sure: new Uint8Array(n) };
  for (let i = 0; i < n; i++) M.total += A.margin[i];

  const L = meta.lesion;
  G.c = new THREE.Vector3().fromArray(L.centre);
  G.radial = G.c.clone().normalize();
  G.u = new THREE.Vector3().crossVectors(G.radial, new THREE.Vector3(0, 1, 0)).normalize();
  G.v = new THREE.Vector3().crossVectors(G.radial, G.u).normalize();

  // radius of the true margin per direction around the lesion centre (the auto demo follows it)
  const BINS = 48, sum = new Float32Array(BINS), cnt = new Float32Array(BINS), d = new THREE.Vector3();
  for (let i = 0; i < n; i++) {
    if (!A.margin[i]) continue;
    d.fromArray(pos, i * 3).sub(G.c);
    const x = d.dot(G.u), y = d.dot(G.v), b = Math.floor((Math.atan2(y, x) / (2 * Math.PI) + 1) % 1 * BINS) % BINS;
    sum[b] += Math.hypot(x, y); cnt[b]++;
  }
  const prof = new Float32Array(BINS);
  for (let b = 0; b < BINS; b++) {
    let s = 0, c = 0;
    for (let k = -3; k <= 3; k++) { const j = (b + k + BINS) % BINS, w = 4 - Math.abs(k); s += sum[j] * w; c += cnt[j] * w; }
    prof[b] = c ? s / c : L.rTumour;
  }
  G.marginRadius = (th) => {
    const f = ((th / (2 * Math.PI)) % 1 + 1) % 1 * BINS - 0.5, i0 = Math.floor(f), t = f - i0;
    return lerp(prof[(i0 + BINS) % BINS], prof[(i0 + 1 + BINS) % BINS], t);
  };
}

// ---------- beam, spot, pins ----------
const beam = new THREE.Group();
const beamGeo = new THREE.CylinderGeometry(1, 0.3, 1, 12, 1, true).translate(0, 0.5, 0)   // thinner at the phone end, so it does not balloon on screen;
const beamCore = new THREE.Mesh(beamGeo, new THREE.MeshBasicMaterial({ color: 0xd9f6ff, transparent: true, opacity: 0.95, blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false }));
const beamGlow = new THREE.Mesh(beamGeo, new THREE.MeshBasicMaterial({ color: 0x3fb8ff, transparent: true, opacity: 0.22, blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false, side: THREE.DoubleSide }));
beam.add(beamGlow, beamCore);
beam.visible = false;
scene.add(beam);

function radialTexture(stops) {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d'), gr = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  for (const [o, col] of stops) gr.addColorStop(o, col);
  g.fillStyle = gr; g.fillRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(c);
  return t;
}
const spot = new THREE.Sprite(new THREE.SpriteMaterial({
  map: radialTexture([[0, 'rgba(255,255,255,1)'], [0.18, 'rgba(160,230,255,.85)'], [0.5, 'rgba(60,160,255,.25)'], [1, 'rgba(60,160,255,0)']]),
  blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false, transparent: true,
}));
spot.visible = false;
beam.renderOrder = 5; beamCore.renderOrder = 5; beamGlow.renderOrder = 5; spot.renderOrder = 6;
scene.add(spot);

const halo = new THREE.Mesh(
  new THREE.RingGeometry(0.118, 0.121, 96).rotateX(-Math.PI / 2),
  new THREE.MeshBasicMaterial({ color: 0x59d8ff, transparent: true, opacity: 0.5, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
const halo2 = new THREE.Mesh(
  new THREE.CircleGeometry(0.118, 64).rotateX(-Math.PI / 2),
  new THREE.MeshBasicMaterial({ map: radialTexture([[0, 'rgba(90,110,255,.0)'], [0.55, 'rgba(90,110,255,.05)'], [0.97, 'rgba(89,216,255,.30)'], [1, 'rgba(89,216,255,0)']]), transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
const base = new THREE.Group();
base.add(halo, halo2);
scene.add(base);

function labelSprite(text, color) {
  const c = document.createElement('canvas');
  c.width = 384; c.height = 112;
  const g = c.getContext('2d');
  g.font = '700 46px -apple-system, system-ui, sans-serif';
  const w = Math.min(372, g.measureText(text).width + 56);
  g.fillStyle = 'rgba(9,11,34,.92)'; g.strokeStyle = color; g.lineWidth = 5;
  g.beginPath(); g.roundRect((384 - w) / 2, 14, w, 84, 26); g.fill(); g.stroke();
  g.fillStyle = '#fff'; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText(text, 192, 58);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthTest: false, depthWrite: false }));
  s.scale.set(21, 21 * 112 / 384, 1);
  s.renderOrder = 10;
  return s;
}
function addPin(local, normal, conf) {
  const g = new THREE.Group();
  const mat = new THREE.MeshBasicMaterial({ color: 0xff3da8 });
  const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.45, 13, 8).translate(0, 6.5, 0), new THREE.MeshBasicMaterial({ color: 0xffffff }));
  const head = new THREE.Mesh(new THREE.SphereGeometry(2.6, 20, 14).translate(0, 14, 0), mat);
  const lab = labelSprite(`BIOPSY · ${Math.round(conf * 100)}%`, '#ff3da8');
  lab.position.set(0, 21, 0);
  g.add(stem, head, lab);
  g.position.copy(local);
  g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), normal);
  g.userData.born = S.time;
  brain.add(g);
  pins.push(g);
}

// ---------- layout ----------
function relayout() {
  const W = innerWidth, H = innerHeight;
  S.layout = W / H > 1.15 ? 'land' : 'port';
  document.body.dataset.layout = S.layout;
  if (!renderer.xr.isPresenting) {
    renderer.setPixelRatio(Math.min(devicePixelRatio || 1, S.maxRatio));
    renderer.setSize(W, H, false);
  }
  let fx, fy, free;
  if (S.state === 'run') {
    const r = $('#view').getBoundingClientRect();
    fx = r.left + r.width / 2; fy = r.top + r.height / 2; free = Math.min(r.width, r.height);
  } else if (S.layout === 'land') { fx = W * 0.74; fy = H * 0.5; free = Math.min(W * 0.5, H); }
  else { fx = W * 0.5; fy = H * 0.25; free = Math.min(W, H * 0.46); }
  S.ndc.set(fx / W * 2 - 1, -(fy / H * 2 - 1));
  camera.aspect = W / H;
  camera.fov = clamp(THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(16.5)) * H / free)), 20, 100);
  camera.setViewOffset(W, H, W / 2 - fx, H / 2 - fy, W, H);
  camera.updateProjectionMatrix();
}
addEventListener('resize', relayout);
addEventListener('orientationchange', () => setTimeout(relayout, 250));

// ---------- orientation and orbit ----------
const _e = new THREE.Euler(), _q0 = new THREE.Quaternion(), _q1 = new THREE.Quaternion(-Math.SQRT1_2, 0, 0, Math.SQRT1_2);
const _qd = new THREE.Quaternion(), _qy = new THREE.Quaternion(), _qx = new THREE.Quaternion(), _qt = new THREE.Quaternion();
const _v1 = new THREE.Vector3(), _v2 = new THREE.Vector3(), _v3 = new THREE.Vector3();
const Y = new THREE.Vector3(0, 1, 0), X = new THREE.Vector3(1, 0, 0), Z = new THREE.Vector3(0, 0, 1);
const screenAngle = () => (screen.orientation && typeof screen.orientation.angle === 'number' ? screen.orientation.angle : (window.orientation || 0));

function onDeviceOrientation(e) {
  if (e.alpha == null || e.beta == null) return;
  O.alpha = e.alpha; O.beta = e.beta; O.gamma = e.gamma; O.haveDev = true;
}
function deviceQuat(out) {
  const d = THREE.MathUtils.degToRad;
  _e.set(d(O.beta), d(O.alpha), -d(O.gamma), 'YXZ');
  out.setFromEuler(_e).multiply(_q1).multiply(_q0.setFromAxisAngle(Z, -d(screenAngle())));
  return out;
}
const useDevice = () => S.mode === 'gyro' && O.haveDev && !S.demo && S.state === 'run';
// yaw and pitch that make the beam land on a point given in brain coordinates
function anglesFor(local) {
  const f = _v1.copy(local).normalize().negate();
  return [Math.atan2(-f.x, -f.z), Math.asin(clamp(f.y, -1, 1))];
}
function faceLesion(offsetYaw = 0.42, offsetPitch = 0.1) {
  const [yaw, pitch] = anglesFor(G.c);
  if (useDevice()) {
    const fd = _v2.set(0, 0, -1).applyQuaternion(deviceQuat(_qd));
    O.yaw = yaw + offsetYaw - Math.atan2(-fd.x, -fd.z);
    O.pitch = 0;
  } else { O.yaw = yaw + offsetYaw; O.pitch = pitch + offsetPitch; }
}
function updateOrbit(dt) {
  if (S.state !== 'run') { O.yaw += dt * 0.22; O.pitch = lerp(O.pitch, -0.32, 1 - Math.exp(-dt * 2)); }
  _qy.setFromAxisAngle(Y, O.yaw);
  _qx.setFromAxisAngle(X, O.pitch);
  if (useDevice()) _qt.copy(_qy).multiply(deviceQuat(_qd)).multiply(_qx);
  else _qt.copy(_qy).multiply(_qx);
  camera.quaternion.slerp(_qt, 1 - Math.exp(-dt * (useDevice() ? 18 : 12)));

  const want = (S.hold || S.demoHold) && S.state === 'run' ? 1 : 0;
  O.approach = clamp(O.approach + (want ? dt / 0.75 : -dt / 0.5), 0, 1);
  const far = S.state === 'run' ? O.dfar : 0.78;
  const d = lerp(far, O.rsurf + NEAR_M - 0.025, smooth(O.approach));
  O.d = O.d == null ? d : lerp(O.d, d, 1 - Math.exp(-dt * 14));
  const fwd = _v1.set(0, 0, -1).applyQuaternion(camera.quaternion);
  camera.position.copy(brain.position).addScaledVector(fwd, -O.d);
  camera.updateMatrixWorld(true);
}

// ---------- WebXR ----------
function placeBrainXR(cam) {
  // put the brain where the beam points, 62 cm out, so it appears under the reticle
  const p = _v1.setFromMatrixPosition(cam.matrixWorld);
  const d = _v2.set(S.ndc.x, S.ndc.y, 0.5).unproject(cam).sub(p).normalize();
  const h = Math.hypot(d.x, d.z);
  if (h < 1e-3) d.set(0, 0, -1); else {
    const pitch = clamp(Math.atan2(d.y, h), -0.7, 0.2);
    d.set(d.x / h * Math.cos(pitch), Math.sin(pitch), d.z / h * Math.cos(pitch));
  }
  brain.position.copy(p).addScaledVector(d, 0.62);
  const toCam = Math.atan2(-d.x, -d.z);
  brain.rotation.set(0, toCam - Math.atan2(G.c.x, G.c.z) + 0.45, 0);
  S.spawn = 0; S.xrPlaced = true;
}
function updateXR(frame) {
  const ref = renderer.xr.getReferenceSpace();
  const pose = frame && ref ? frame.getViewerPose(ref) : null;
  if (!pose) return false;
  const v = pose.views[0];
  xrCam.matrixWorld.fromArray(v.transform.matrix);
  xrCam.matrixWorldInverse.copy(xrCam.matrixWorld).invert();
  xrCam.projectionMatrix.fromArray(v.projectionMatrix);
  xrCam.projectionMatrixInverse.copy(xrCam.projectionMatrix).invert();
  if (!S.xrPlaced) placeBrainXR(xrCam);
  const want = S.hold ? 1 : 0;
  O.approach = clamp(O.approach + (want ? 1 : -1) * (1 / 60) / 0.6, 0, 1);
  return true;
}
async function startXR() {
  const session = await navigator.xr.requestSession('immersive-ar', { requiredFeatures: ['dom-overlay'], domOverlay: { root: $('#app') } });
  renderer.xr.enabled = true;
  renderer.xr.setReferenceSpaceType('local');
  await renderer.xr.setSession(session);
  S.xrSession = session; S.xrPlaced = false;
  session.addEventListener('end', () => {
    S.xrSession = null; renderer.xr.enabled = false;
    brain.position.set(0, 0, 0); brain.rotation.set(0, 0, 0);
    if (S.mode === 'xr') leave();
  });
}

// ---------- reading ----------
const tri = new THREE.Triangle(), bary = new THREE.Vector3(), hitN = new THREE.Vector3();
const prevLocal = new THREE.Vector3(), _m = new THREE.Matrix4();
let hadHit = false;

function aim(dt, cam) {
  let hit = null;
  if (S.state === 'run' && S.spawn >= 1 && mesh) {
    raycaster.setFromCamera(S.ndc, cam);
    hit = raycaster.intersectObject(mesh, false)[0] || null;
  }
  R.hit = !!hit;
  if (!hit) {
    hadHit = false; R.cls = 'none'; R.focus = 'none'; R.conf = 0; R.wrong = false; R.dwell = 0;
    R.speedLift = lerp(R.speedLift, 0, 1 - Math.exp(-dt * 4)); R.lift = MAX_UM;
    return;
  }
  R.world.copy(hit.point);
  R.local.copy(hit.point); brain.worldToLocal(R.local);
  R.dist = hit.distance;
  const { a, b, c } = hit.face, P = G.pos;
  tri.a.fromArray(P, a * 3); tri.b.fromArray(P, b * 3); tri.c.fromArray(P, c * 3);
  tri.getBarycoord(R.local, bary);
  const mix = (arr) => (arr[a] * bary.x + arr[b] * bary.y + arr[c] * bary.z) / 255;
  R.t = clamp(mix(G.tumour), 0, 1); R.nec = clamp(mix(G.necrosis), 0, 1);
  hitN.copy(hit.face.normal);
  R.normal.copy(hitN);

  // how fast the beam travels over the tissue, in mm/s
  // (sideways only: a jump in depth when the beam crosses a sulcus is not motion of the probe)
  let sp = 0;
  if (hadHit) {
    const d = _v1.subVectors(R.local, prevLocal), ray = _v2.copy(raycaster.ray.direction).transformDirection(_m.copy(brain.matrixWorld).invert());
    sp = d.addScaledVector(ray, -d.dot(ray)).length() / Math.max(dt, 1e-3);
  }
  prevLocal.copy(R.local); hadHit = true;
  R.speed = lerp(R.speed, Math.min(sp, 400), 1 - Math.exp(-dt * 8));
  const sl = clamp((R.speed - 45) * 2.2, 0, 180);
  R.speedLift = sl > R.speedLift ? lerp(R.speedLift, sl, 1 - Math.exp(-dt * 10)) : lerp(R.speedLift, sl, 1 - Math.exp(-dt * 3.5));

  // probe distance: the phone's distance to the surface stands in for micrometres
  if (S.mode !== 'xr') O.rsurf = lerp(O.rsurf, O.d - R.dist, 1 - Math.exp(-dt * 6));
  let liftD = clamp((R.dist - NEAR_M) / (FAR_M - NEAR_M), 0, 1) * 300;
  if (S.mode === 'xr') liftD *= 1 - smooth(O.approach);
  R.liftD = liftD;
  R.lift = clamp(CONTACT_UM + liftD + R.speedLift, CONTACT_UM, MAX_UM);

  // scripted read-out
  const wob = 0.012 * Math.sin(S.time * 5.1) + 0.008 * Math.sin(S.time * 12.7);
  const pN = R.nec, pT = (1 - R.nec) * R.t, pH = (1 - R.nec) * (1 - R.t);
  const sharp = (x) => clamp(0.015 + 0.955 * x + wob * (x > 0.5 ? 1 : -0.5), 0.005, 0.985);
  const clear = { tumour: sharp(pT), healthy: sharp(pH), necrosis: sharp(pN) };
  const sum = clear.tumour + clear.healthy + clear.necrosis;
  R.truth = pN > 0.5 ? 'necrosis' : (R.t > 0.5 ? 'tumour' : 'healthy');
  const g = R.lift <= FOCUS_UM ? 1 : Math.exp(-(((R.lift - FOCUS_UM) / 110) ** 2));
  R.focus = R.lift <= FOCUS_UM ? 'in' : 'soft';
  if (S.model === 'naive' && R.lift > NAIVE_FAILS_UM) {
    // a model trained on contact images only: blurred tissue looks bland, so it says healthy and is sure of it
    const c = 0.985 + 0.01 * Math.sin(S.time * 3);
    R.p.healthy = c; R.p.tumour = (1 - c) * 0.6; R.p.necrosis = (1 - c) * 0.4;
    R.cls = 'healthy'; R.conf = c; R.wrong = R.truth !== 'healthy';
    R.focus = R.lift > 137 ? 'out' : 'soft';
  } else {
    for (const k of ['tumour', 'healthy', 'necrosis']) R.p[k] = g * clear[k] / sum + (1 - g) / 3;
    let best = 'healthy';
    for (const k of ['tumour', 'necrosis']) if (R.p[k] > R.p[best]) best = k;
    R.conf = R.p[best]; R.wrong = false;
    if (R.conf < UNSURE_BELOW) { R.cls = 'unsure'; if (R.focus !== 'in') R.focus = 'out'; }
    else R.cls = best;
  }

  // biopsy: a steady, sharp, confident tumour reading
  const steady = R.cls === 'tumour' && R.focus === 'in' && R.conf >= 0.85 && R.speed < 16 && S.model === 'aware';
  const nearPin = pins.some((p) => p.position.distanceTo(R.local) < 12);
  if (steady && !nearPin && pins.length < 3) {
    R.dwell += dt / PIN_DWELL;
    if (R.dwell >= 1) {
      R.dwell = 0;
      addPin(R.local, R.normal, R.conf);
      buzz(40);
      if (!S.biopsyDone) { S.biopsyDone = true; taskDone('#task-biopsy'); toast('Biopsy site marked', `Viable tumour, ${Math.round(R.conf * 100)}% in focus`, 'tumour'); }
    }
  } else R.dwell = Math.max(0, R.dwell - dt * 2.5);
}

// ---------- scan paint ----------
let paintClock = 0;
const lastPaint = new THREE.Vector3(1e9, 0, 0);
function paintStep(dt) {
  paintClock += dt;
  if (!R.hit || R.cls === 'none') return;
  if (paintClock < 0.045 && lastPaint.distanceTo(R.local) < 0.8) return;
  paintClock = 0; lastPaint.copy(R.local);
  const { pos, paint, tumour, necrosis, sure, margin, n } = G;
  const px = R.local.x, py = R.local.y, pz = R.local.z, r2 = PAINT_R * PAINT_R;
  const unsure = R.cls === 'unsure', naive = S.model === 'naive' && R.lift > NAIVE_FAILS_UM, sharpNow = R.focus === 'in' && !naive;
  const q = unsure ? 0.3 : (sharpNow || naive ? 1 : 0.55);
  let changed = false, gained = 0;
  for (let i = 0, j = 0; i < n; i++, j += 3) {
    const dx = pos[j] - px; if (dx > PAINT_R || dx < -PAINT_R) continue;
    const dy = pos[j + 1] - py; if (dy > PAINT_R || dy < -PAINT_R) continue;
    const dz = pos[j + 2] - pz; const d2 = dx * dx + dy * dy + dz * dz; if (d2 > r2) continue;
    const w = 1 - d2 / r2, k = i * 4, s = Math.round(255 * Math.min(1, w * 1.6) * q), old = paint[k + 3];
    if (unsure) { if (old >= s || sure[i]) continue; }
    else if (!sharpNow && !naive && sure[i]) continue;                     // a sharp reading is not overwritten by a soft one
    else if (s < old * 0.85 && !(sharpNow && w > 0.25)) continue;
    const c = unsure ? COL.unsure : (naive ? COL.healthy : (necrosis[i] > 127 ? COL.necrosis : (tumour[i] > 127 ? COL.tumour : COL.healthy)));
    paint[k] = c[0]; paint[k + 1] = c[1]; paint[k + 2] = c[2]; paint[k + 3] = Math.max(old, s);
    changed = true;
    if (sharpNow && w > 0.2 && !sure[i]) { sure[i] = 1; if (margin[i]) gained++; }
    if (naive && sure[i]) { sure[i] = 0; if (margin[i]) gained--; }
  }
  if (changed) G.paintAttr.needsUpdate = true;
  if (gained) {
    M.done += gained;
    const f = M.done / M.total;
    if (!S.marginDone && f >= MARGIN_DONE) {
      S.marginDone = true; taskDone('#task-margin'); buzz([30, 60, 30]);
      toast('Margin mapped', 'The white line is the resection edge pCLE found', 'good');
    }
  }
}
function clearMap() {
  G.paint.fill(0); G.sure.fill(0); G.paintAttr.needsUpdate = true;
  M.done = 0; S.marginDone = false; S.biopsyDone = false; uniforms.uDone.value = 0;
  for (const p of pins) brain.remove(p);
  pins.length = 0;
  for (const id of ['#task-biopsy', '#task-margin']) $(id).classList.remove('done');
}

// ---------- beam ----------
function camPoint(cam, nx, ny, depth, out) {
  const o = _v2.setFromMatrixPosition(cam.matrixWorld);
  const fwd = _v3.set(0, 0, -1).transformDirection(cam.matrixWorld);
  out.set(nx, ny, 0.5).unproject(cam).sub(o).normalize();
  return out.multiplyScalar(depth / Math.max(0.2, out.dot(fwd))).add(o);
}
const bStart = new THREE.Vector3(), bEnd = new THREE.Vector3(), bDir = new THREE.Vector3();
function updateBeam(cam) {
  const on = S.state === 'run' && S.spawn >= 1;
  beam.visible = on; spot.visible = on && R.hit;
  uniforms.uHitOn.value = lerp(uniforms.uHitOn.value, on && R.hit ? 1 : 0, 0.3);
  if (!on) return;
  camPoint(cam, S.ndc.x + 0.06, -1.22, 0.14, bStart);          // just below the screen edge
  if (R.hit) bEnd.copy(R.world);
  else camPoint(cam, S.ndc.x, S.ndc.y, 1.6, bEnd);
  bDir.subVectors(bEnd, bStart);
  const len = bDir.length();
  beam.position.copy(bStart);
  beam.quaternion.setFromUnitVectors(Y, bDir.divideScalar(len));
  const flick = 0.9 + 0.1 * Math.sin(S.time * 31);
  beamCore.scale.set(0.0005, len, 0.0005);
  beamGlow.scale.set(0.0021 * flick, len, 0.0021 * flick);
  beamGlow.material.opacity = R.hit ? 0.22 : 0.1;
  beamCore.material.opacity = R.hit ? 0.95 : 0.4;
  if (R.hit) {
    uniforms.uHit.value.copy(R.local);
    const c = COL[R.cls] || [89, 216, 255];
    uniforms.uHitCol.value.setRGB(c[0] / 255, c[1] / 255, c[2] / 255);
    spot.position.copy(R.world).addScaledVector(bDir, -0.003);
    const s = (0.016 + 0.004 * Math.sin(S.time * 9)) * (R.focus === 'in' ? 1 : 1.5);
    spot.scale.set(s, s, 1);
  }
}

// ---------- pCLE image ----------
const pc = $('#pcle'), pg = pc.getContext('2d');
const sprites = {};
for (const k of ['healthy', 'tumour', 'necrosis']) { sprites[k] = new Image(); sprites[k].src = `assets/pcle_${k}.jpg`; }
const grain = [0, 1, 2].map(() => {
  const c = document.createElement('canvas'); c.width = c.height = 120;
  const g = c.getContext('2d'), im = g.createImageData(120, 120);
  for (let i = 0; i < im.data.length; i += 4) { const v = Math.random() * 255; im.data[i] = im.data[i + 1] = im.data[i + 2] = v; im.data[i + 3] = 34; }
  g.putImageData(im, 0, 0); return c;
});
const triWave = (x) => Math.abs(((x % 2) + 2) % 2 - 1);
function drawTile(k, lift, alpha, ox, oy, size) {
  const img = sprites[k];
  if (!img.complete || !img.naturalWidth || alpha <= 0.01) return;
  const [tw, th] = PCLE.tile, Ls = PCLE.levels;
  let i = 0;
  while (i < Ls.length - 2 && lift >= Ls[i + 1]) i++;
  const f = clamp((lift - Ls[i]) / (Ls[i + 1] - Ls[i]), 0, 1);
  const win = th * 0.86, sx = (tw - win) * ox, sy = (th - win) * oy;
  pg.globalAlpha = alpha;
  pg.drawImage(img, i * tw + sx, sy, win, win, 0, 0, size, size);
  if (f > 0.02) { pg.globalAlpha = alpha * f; pg.drawImage(img, (i + 1) * tw + sx, sy, win, win, 0, 0, size, size); }
}
function drawPcle() {
  const size = pc.width;
  pg.globalAlpha = 1; pg.globalCompositeOperation = 'source-over';
  pg.fillStyle = '#020308'; pg.fillRect(0, 0, size, size);
  if (R.hit) {
    const ox = triWave(R.local.x * 0.11 + R.local.z * 0.05), oy = triWave(R.local.y * 0.11 - R.local.z * 0.04);
    const wN = R.nec, wT = (1 - R.nec) * R.t, wH = 1 - wN - wT;
    drawTile('healthy', R.lift, 1, ox, oy, size);
    drawTile('tumour', R.lift, wT / Math.max(1e-3, wT + wH), ox, oy, size);
    drawTile('necrosis', R.lift, wN, ox, oy, size);
    if (R.speedLift > 8) {            // motion smear
      pg.globalAlpha = clamp(R.speedLift / 160, 0, 0.6);
      pg.drawImage(pc, 5, 2, size - 10, size - 4, 0, 0, size, size);
    }
    pg.globalAlpha = 1; pg.globalCompositeOperation = 'multiply';
    pg.fillStyle = '#b4ffe6'; pg.fillRect(0, 0, size, size);
    pg.globalCompositeOperation = 'source-over';
  }
  pg.globalAlpha = R.hit ? 0.55 : 1;
  pg.drawImage(grain[(S.time * 24 | 0) % 3], 0, 0, size, size);
  pg.globalAlpha = 1;
  const v = pg.createRadialGradient(size / 2, size / 2, size * 0.30, size / 2, size / 2, size * 0.5);
  v.addColorStop(0, 'rgba(0,0,0,0)'); v.addColorStop(1, 'rgba(0,0,0,.72)');
  pg.fillStyle = v; pg.fillRect(0, 0, size, size);
}

// ---------- read-out ----------
const el = {
  panel: $('#panel'), name: $('#cls-name'), conf: $('#cls-conf'), sub: $('#cls-sub'), pstate: $('#pcle-state'),
  um: $('#dist-um'), mark: $('#dist-mark'), ret: $('#reticle'), tag: $('#ret-tag'), hint: $('#hint'), pct: $('#margin-pct'),
  bars: Object.fromEntries([...document.querySelectorAll('.bar')].map((b) => [b.dataset.k, { fill: b.querySelector('i'), out: b.querySelector('output') }])),
};
const setText = (node, text) => { if (node.textContent !== text) node.textContent = text; };
const setAttr = (node, k, v) => { if (node.dataset[k] !== v) node.dataset[k] = v; };
let hudClock = 0, hintKey = '', hintSince = 0;
function setHint(text, tone = '') {
  if (text === hintKey) return;
  if (S.time - hintSince < 0.7 && hintKey) return;          // do not flicker between hints
  hintKey = text; hintSince = S.time;
  el.hint.textContent = text; el.hint.dataset.tone = tone;
}
function renderHud(dt) {
  for (const k of ['tumour', 'healthy', 'necrosis']) R.shown[k] = lerp(R.shown[k], R.hit ? R.p[k] : 0, 1 - Math.exp(-dt * 10));
  el.ret.style.setProperty('--dwell', R.dwell.toFixed(3));
  hudClock += dt;
  if (hudClock < 0.07) return;
  hudClock = 0;
  const cls = R.cls, pct = Math.round(R.conf * 100);
  setAttr(el.panel, 'cls', cls); setAttr(el.panel, 'focus', R.focus); setAttr(el.panel, 'wrong', R.wrong ? '1' : '0');
  setAttr(el.ret, 'cls', cls); setAttr(el.ret, 'focus', R.focus);
  for (const k of ['tumour', 'healthy', 'necrosis']) {
    el.bars[k].fill.style.width = (R.shown[k] * 100).toFixed(1) + '%';
    setText(el.bars[k].out, R.hit ? Math.round(R.shown[k] * 100) + '%' : '–');
  }
  if (!R.hit) {
    setText(el.name, '–'); el.conf.textContent = ''; setText(el.sub, S.mode === 'xr' ? 'Point the phone at the brain' : 'Aim the beam at the brain');
    setText(el.pstate, 'no contact'); setText(el.um, '–'); el.mark.style.left = '100%'; el.tag.textContent = '';
  } else {
    const soft = R.focus === 'soft' && cls !== 'unsure' && !(S.model === 'naive' && R.lift > NAIVE_FAILS_UM);
    setText(el.name, cls === 'unsure' ? 'UNCERTAIN' : NAME[cls] + (soft ? ' ?' : ''));
    el.conf.innerHTML = `${pct}%<small>${cls === 'unsure' ? 'best guess' : 'confidence'}</small>`;
    setText(el.pstate, R.focus === 'in' ? 'in focus' : (R.focus === 'soft' ? 'soft focus' : 'out of focus'));
    setText(el.um, Math.round(R.lift) + ' µm');
    el.mark.style.left = clamp(R.lift / MAX_UM * 100, 1, 99).toFixed(1) + '%';
    let sub;
    if (R.wrong) sub = `✕ wrong: the tissue is ${R.truth}`;
    else if (S.model === 'naive' && R.lift > NAIVE_FAILS_UM) sub = 'Contact-only model: sure of itself, even when blurred';
    else if (cls === 'unsure') sub = 'Too blurred to call. Move closer.';
    else if (soft) sub = 'Soft focus: less certain. A little closer.';
    else sub = 'In focus: a reading you can act on';
    setText(el.sub, sub);
    setAttr(el.tag, 'cls', cls); setAttr(el.tag, 'wrong', R.wrong ? '1' : '0');
    setText(el.tag, cls === 'unsure' ? 'UNCERTAIN' : `${NAME[cls]}${soft ? '?' : ''} ${pct}%${R.wrong ? ' ✕' : ''}`);
  }
  const mf = S.marginDone ? 1 : clamp(M.done / (M.total * MARGIN_DONE), 0, 0.99);
  setText(el.pct, Math.round(mf * 100) + '%');

  // one line of coaching
  const xr = S.mode === 'xr';
  if (S.demo) setHint('Auto demo. Touch the view to take over.');
  else if (!R.hit) setHint(xr ? 'Point the phone at the brain' : (S.mode === 'gyro' ? 'Turn the phone, or drag, until the beam hits the brain' : 'Drag to turn the brain under the beam'));
  else if (R.speedLift > 45 && R.liftD < 100) setHint('Slow down: the image is smearing', 'warn');
  else if (R.wrong) setHint('Blurred, yet the contact-only model is sure. Switch back in the menu.', 'warn');
  else if (cls === 'unsure') setHint(xr ? 'Too far to call. Move the phone closer, or hold the button.' : 'Too far to call. Hold the button to touch the tissue.', 'warn');
  else if (R.focus === 'soft') setHint('Almost. A little closer for a sure reading.', 'warn');
  else if (S.biopsyDone && S.marginDone) setHint('Both done. Try 5-ALA, or show the ground truth in the menu.', 'good');
  else if (cls === 'necrosis') setHint('Necrosis: a biopsy here says nothing. Try the rim.');
  else if (cls === 'tumour' && !S.biopsyDone) setHint('Viable tumour. Hold still to mark the biopsy.', 'good');
  else if (!S.biopsyDone && cls === 'healthy') setHint('Healthy here. Look for the pale, swollen area.');
  else setHint('Sweep across the edge of the tumour to map the margin.');
}
let toastTimer = 0;
function toast(title, sub = '', tone = 'good', ms = 3200) {
  const t = $('#toast');
  t.innerHTML = ''; t.append(title);
  if (sub) { const s = document.createElement('small'); s.textContent = sub; t.append(s); }
  t.dataset.tone = tone; t.classList.add('show');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove('show'), ms);
}
function taskDone(sel) { const n = $(sel); n.classList.add('done', 'pop'); setTimeout(() => n.classList.remove('pop'), 700); }
const buzz = (p) => { try { if (navigator.vibrate && (!navigator.userActivation || navigator.userActivation.hasBeenActive)) navigator.vibrate(p); } catch (e) { /* not available */ } };

// ---------- switches ----------
function setFl(on) {
  S.fl = !!on;
  document.body.dataset.fl = S.fl ? 'on' : 'off';
  $('#btn-fl').setAttribute('aria-pressed', String(S.fl));
}
function setModel(m) {
  S.model = m;
  const b = $('#act-model');
  b.querySelector('b').textContent = m === 'aware' ? 'Model: blur-aware' : 'Model: contact-only';
  b.querySelector('span').textContent = m === 'aware' ? 'Tap to compare with a contact-only model' : 'Sure of itself even when blurred. Tap to switch back.';
  b.classList.toggle('on', m === 'naive');
}
function setTruth(on) {
  S.truth = !!on;
  $('#act-truth').classList.toggle('on', S.truth);
  $('#act-truth').querySelector('b').textContent = S.truth ? 'Hide ground truth' : 'Show ground truth';
}

// ---------- start, stop ----------
let camStream = null;
async function startCamera() {
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return false;
    camStream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } } });
    const v = $('#cam');
    v.srcObject = camStream;
    await v.play().catch(() => {});
    document.body.dataset.cam = 'on';
    return true;
  } catch (e) { return false; }
}
function stopCamera() {
  if (camStream) for (const t of camStream.getTracks()) t.stop();
  camStream = null; $('#cam').srcObject = null; document.body.dataset.cam = 'off';
}
async function askMotion() {
  const D = window.DeviceOrientationEvent;
  if (!D) return false;
  if (typeof D.requestPermission === 'function') {
    try { if (await D.requestPermission() !== 'granted') return false; } catch (e) { return false; }
  }
  addEventListener('deviceorientation', onDeviceOrientation, true);
  for (let i = 0; i < 12 && !O.haveDev; i++) await sleep(80);
  return O.haveDev;
}
let wake = null;
async function keepAwake() { try { wake = await navigator.wakeLock.request('screen'); } catch (e) { /* optional */ } }

async function start(kind) {
  $('#btn-start').disabled = $('#btn-3d').disabled = true;
  let mode = 'touch', note = '';
  if (kind === 'ar' && S.xrOK) {
    try { await startXR(); mode = 'xr'; } catch (e) { console.warn('WebXR failed, falling back', e); }
  }
  if (kind === 'ar' && mode !== 'xr') {
    const motion = await askMotion();
    const cam = await startCamera();
    mode = motion ? 'gyro' : 'touch';
    if (!cam && !motion) note = 'No camera or motion sensor: drag to turn the brain';
    else if (!cam) note = 'Camera blocked: showing the brain without it';
    else if (!motion) note = 'Motion sensor blocked: drag to turn the brain';
  }
  S.mode = mode;
  document.body.dataset.mode = mode;
  S.state = 'run';
  document.body.dataset.state = 'run';
  clearMap(); setFl(false); setTruth(false); setModel('aware');
  O.dfar = 0.56; O.approach = 0; R.speedLift = 0;
  if (mode !== 'xr') { faceLesion(); S.spawn = 1; }
  $('#lbl-recentre').textContent = mode === 'xr' ? 'Move brain here' : 'Re-centre';
  $('#sub-recentre').textContent = mode === 'xr' ? 'Place it in front of the phone again' : 'Face the lesion again';
  $('#act-demo').hidden = mode === 'xr';
  $('#trigger .t2').textContent = 'touch tissue';
  relayout(); keepAwake();
  $('#btn-start').disabled = $('#btn-3d').disabled = false;
  if (note) toast(note, '', 'warn', 4200);
  else if (mode === 'xr') toast('Walk around the brain', 'Closer means sharper. The beam is your probe.', 'good', 4200);
  else if (mode === 'gyro') toast('Turn or walk around the brain', 'Hold the button to bring the probe into contact', 'good', 4200);
  else toast('Drag to turn the brain', 'Hold the button to bring the probe into contact', 'good', 4200);
}
function leave() {
  stopDemo();
  if (S.xrSession) { const s = S.xrSession; S.mode = 'none'; s.end().catch(() => {}); }
  stopCamera();
  if (wake) { wake.release().catch(() => {}); wake = null; }
  S.mode = 'none'; document.body.dataset.mode = 'none';
  S.state = 'intro'; document.body.dataset.state = 'intro';
  S.hold = false; setFl(false); setTruth(false);
  $('#sheet').hidden = true;
  relayout();
}

// ---------- auto demo ----------
const at = (du, dv) => G.c.clone().addScaledVector(G.u, du).addScaledVector(G.v, dv);
function setAim(local) {
  const [yaw, pitch] = anglesFor(local);
  O.yaw += Math.atan2(Math.sin(yaw - O.yaw), Math.cos(yaw - O.yaw));
  O.pitch = pitch;
}
async function follow(token, seconds, fn) {
  const t0 = performance.now();
  for (;;) {
    if (token !== S.demoToken) throw new Error('demo stopped');
    const u = clamp((performance.now() - t0) / (seconds * 1000), 0, 1);
    setAim(fn(u));
    if (u >= 1) return;
    await new Promise(requestAnimationFrame);
  }
}
async function pause(token, ms) { await sleep(ms); if (token !== S.demoToken) throw new Error('demo stopped'); }
async function startDemo() {
  if (S.mode === 'xr' || S.state !== 'run') return;
  const token = ++S.demoToken;
  S.demo = true; $('#act-demo').classList.add('on');
  clearMap(); setFl(false); setTruth(false); setModel('aware'); O.dfar = 0.56;
  const glide = (from, to) => (u) => from.clone().lerp(to, smooth(u));
  const healthy = at(-44, -14), core = at(0, 0), rim = at(10.5, -3);
  try {
    let here = R.hit ? R.local.clone() : at(-60, -30);
    await follow(token, 1.6, glide(here, healthy));
    toast('Far from the tissue', 'The model says it does not know', 'warn', 2400);
    await pause(token, 2300);
    S.demoHold = true;
    await pause(token, 2400);
    await follow(token, 2.2, glide(healthy, core));
    await pause(token, 1700);
    await follow(token, 1.3, glide(core, rim));
    await pause(token, 2200);
    S.demoHold = false; setFl(true);
    toast('5-ALA fluorescence', 'The glow shows only part of the tumour', 'tumour', 2800);
    await pause(token, 3000);
    setFl(false); S.demoHold = true;
    await pause(token, 900);
    const laps = 2;
    const ring = (u) => {
      const th = u * Math.PI * 2 * laps, r = G.marginRadius(th) * (1.0 + 0.27 * Math.sin(th * 7.5));
      return at(r * Math.cos(th), r * Math.sin(th));
    };
    await follow(token, 1.2, glide(rim, ring(0)));
    await follow(token, 28, ring);
    S.demoHold = false;
    await pause(token, 1200);
    setFl(true); await pause(token, 2600); setFl(false);
  } catch (e) { /* stopped by the visitor */ }
  if (token === S.demoToken) { S.demo = false; S.demoHold = false; $('#act-demo').classList.remove('on'); if (S.mode === 'gyro') faceLesion(0, 0); }
}
function stopDemo() {
  if (!S.demo) return;
  S.demoToken++; S.demo = false; S.demoHold = false; $('#act-demo').classList.remove('on');
  if (S.mode === 'gyro' && G) {            // hand the view back to the motion sensor without a jump
    const f = _v1.set(0, 0, -1).applyQuaternion(camera.quaternion);
    const fd = _v2.set(0, 0, -1).applyQuaternion(deviceQuat(_qd));
    O.yaw = Math.atan2(-f.x, -f.z) - Math.atan2(-fd.x, -fd.z); O.pitch = 0;
  }
}

// ---------- input ----------
const view = $('#view');
const pointers = new Map();
let pinch0 = 0, dfar0 = 0;
view.addEventListener('pointerdown', (e) => {
  if (S.state !== 'run' || e.target.closest('button')) return;
  stopDemo();
  try { view.setPointerCapture(e.pointerId); } catch (err) { /* pointer already gone */ }
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pointers.size === 2) { const [a, b] = [...pointers.values()]; pinch0 = Math.hypot(a.x - b.x, a.y - b.y); dfar0 = O.dfar; }
});
view.addEventListener('pointermove', (e) => {
  const p = pointers.get(e.pointerId);
  if (!p || S.mode === 'xr') return;
  const dx = e.clientX - p.x, dy = e.clientY - p.y;
  p.x = e.clientX; p.y = e.clientY;
  if (pointers.size === 1) {
    const r = view.getBoundingClientRect(), k = 2.6 / Math.min(r.width, r.height);
    O.yaw -= dx * k;
    O.pitch = clamp(O.pitch - dy * k, -1.45, 1.45);
  } else if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    O.dfar = clamp(dfar0 * pinch0 / Math.max(20, Math.hypot(a.x - b.x, a.y - b.y)), 0.30, 1.0);
  }
});
const dropPointer = (e) => pointers.delete(e.pointerId);
view.addEventListener('pointerup', dropPointer);
view.addEventListener('pointercancel', dropPointer);
view.addEventListener('wheel', (e) => { if (S.mode !== 'xr') { e.preventDefault(); O.dfar = clamp(O.dfar * Math.exp(e.deltaY * 0.0012), 0.30, 1.0); } }, { passive: false });

const trig = $('#trigger');
const setHold = (on) => { if (on) stopDemo(); S.hold = on; trig.classList.toggle('down', on); };
trig.addEventListener('pointerdown', (e) => { e.preventDefault(); setHold(true); try { trig.setPointerCapture(e.pointerId); } catch (err) { /* pointer already gone */ } });
for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) trig.addEventListener(ev, () => setHold(false));
trig.addEventListener('contextmenu', (e) => e.preventDefault());
addEventListener('blur', () => setHold(false));
document.addEventListener('beforexrselect', (e) => e.preventDefault());

addEventListener('keydown', (e) => {
  if (S.state !== 'run' || e.metaKey || e.ctrlKey) return;
  const k = e.key.toLowerCase();
  if (k === ' ') { e.preventDefault(); if (!e.repeat) setHold(true); }
  else if (k === 'f') setFl(!S.fl);
  else if (k === 'd') (S.demo ? stopDemo() : startDemo());
  else if (k === 't') setTruth(!S.truth);
  else if (k === 'm') setModel(S.model === 'aware' ? 'naive' : 'aware');
  else if (k === 'c') clearMap();
  else if (k === 'r') resetBrain();
  else if (k === 'arrowleft') O.yaw += 0.06; else if (k === 'arrowright') O.yaw -= 0.06;
  else if (k === 'arrowup') O.pitch = clamp(O.pitch + 0.05, -1.45, 1.45); else if (k === 'arrowdown') O.pitch = clamp(O.pitch - 0.05, -1.45, 1.45);
});
addEventListener('keyup', (e) => { if (e.key === ' ') setHold(false); });

// put the brain back in front of the phone: a new spot in the room (WebXR) or a fresh view (other modes)
function resetBrain() {
  if (S.state !== 'run') return;
  stopDemo();
  if (S.mode === 'xr') { S.xrPlaced = false; toast('Brain moved here', 'It now sits where the beam points', 'good', 2200); }
  else { faceLesion(0.25, 0.05); O.dfar = 0.56; O.approach = 0; S.spawn = 0.55; toast('View reset', 'The brain is back in front of you', 'good', 2200); }
  buzz(20);
}
$('#btn-reset').addEventListener('click', resetBrain);
$('#btn-fl').addEventListener('click', () => setFl(!S.fl));
$('#btn-menu').addEventListener('click', () => { $('#sheet').hidden = false; });
$('#sheet').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) { if (e.target.id === 'sheet') $('#sheet').hidden = true; return; }
  const act = b.dataset.act;
  if (act === 'recentre') resetBrain();
  else if (act === 'clear') clearMap();
  else if (act === 'model') { setModel(S.model === 'aware' ? 'naive' : 'aware'); return; }
  else if (act === 'truth') { setTruth(!S.truth); }
  else if (act === 'demo') { S.demo ? stopDemo() : startDemo(); }
  else if (act === 'about') $('#about').showModal();
  else if (act === 'exit') { leave(); return; }
  $('#sheet').hidden = true;
});
$('#link-about').addEventListener('click', (e) => { e.preventDefault(); $('#about').showModal(); });
$('#btn-start').addEventListener('click', () => start(isPhone || S.xrOK ? 'ar' : '3d'));
$('#btn-3d').addEventListener('click', () => start('3d'));
$('#btn-preview').addEventListener('click', () => { $('#gate').hidden = true; $('#intro').hidden = false; });
document.addEventListener('visibilitychange', () => { if (!document.hidden && S.state === 'run' && !wake) keepAwake(); });
document.addEventListener('gesturestart', (e) => e.preventDefault());

// ---------- frame ----------
let last = 0, perfT = 0, perfN = 0;
function frame(ms, xrFrame) {
  const now = ms / 1000, dt = clamp(now - last, 0.001, 0.1);
  last = now; S.time = now;
  // slow phone: trade sharpness for a smooth view
  perfT += dt; perfN++;
  if (perfN >= 50) {
    if (perfT / perfN > 0.03 && S.maxRatio > 1 && !renderer.xr.isPresenting && !document.hidden) { S.maxRatio = Math.max(1, S.maxRatio - 0.5); relayout(); }
    perfT = 0; perfN = 0;
  }
  let cam = camera;
  if (S.mode === 'xr' && renderer.xr.isPresenting) { if (!updateXR(xrFrame)) { renderer.render(scene, camera); return; } cam = xrCam; }
  else updateOrbit(dt);

  if (S.spawn < 1) S.spawn = Math.min(1, S.spawn + dt / 0.9);
  const sp = S.spawn, back = 1 + 2.2 * Math.pow(sp - 1, 3) + 1.2 * Math.pow(sp - 1, 2);
  brain.scale.setScalar(MM * Math.max(0.001, sp < 1 ? back : 1));
  brain.updateMatrixWorld(true);
  base.position.copy(brain.position); base.position.y -= 0.094;
  base.visible = true;
  halo.material.opacity = 0.32 + 0.12 * Math.sin(now * 1.7);

  aim(dt, cam);
  paintStep(dt);
  updateBeam(cam);
  uniforms.uTime.value = now;
  uniforms.uFl.value = lerp(uniforms.uFl.value, S.fl ? 1 : 0, 1 - Math.exp(-dt * 6));
  uniforms.uTruth.value = lerp(uniforms.uTruth.value, S.truth ? 1 : 0, 1 - Math.exp(-dt * 6));
  uniforms.uDone.value = lerp(uniforms.uDone.value, S.marginDone ? 1 : 0, 1 - Math.exp(-dt * 3));
  for (const p of pins) { const a = clamp((now - p.userData.born) / 0.35, 0, 1); p.scale.setScalar(a * (1 + 0.25 * Math.sin(a * Math.PI))); }
  if (S.state === 'run') { renderHud(dt); drawPcle(); }
  renderer.render(scene, camera);
}

// ---------- boot ----------
const isPhone = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent) || (navigator.maxTouchPoints > 1 && /Macintosh/.test(navigator.userAgent));
async function boot() {
  relayout();
  renderer.setAnimationLoop(frame);
  if (!isPhone && !qs.has('preview') && !qs.has('demo')) { $('#gate').hidden = false; $('#intro').hidden = true; }
  try { S.xrOK = !!(navigator.xr && await navigator.xr.isSessionSupported('immersive-ar')); } catch (e) { S.xrOK = false; }
  await loadBrain();
  O.yaw = anglesFor(G.c)[0] + 0.9;
  S.state = 'intro'; document.body.dataset.state = 'intro';
  relayout();
  const b = $('#btn-start');
  b.textContent = 'Start AR'; b.disabled = false; $('#btn-3d').disabled = false;
  $('#mode-note').textContent = S.xrOK ? 'World-locked AR: the brain stays where you put it.'
    : (isPhone ? 'Uses the camera and the motion sensor. Allow both when asked.' : 'On a laptop: mouse to turn, space bar to touch.');
  if (!isPhone && !S.xrOK) { b.textContent = 'Start'; $('#btn-3d').hidden = true; }
  if (qs.has('demo')) { await start('3d'); await sleep(600); startDemo(); }
  if ('serviceWorker' in navigator && location.protocol === 'https:') navigator.serviceWorker.register('sw.js').catch(() => {});
}
window.HSAR = { resetBrain, S, O, R, M, G: () => G, pins, start, leave, startDemo, stopDemo, setFl, setModel, setTruth, clearMap, setAim, at, setHold, relayout, camera, brain, renderer };
boot().catch((e) => { console.error(e); $('#btn-start').textContent = 'Could not load'; $('#mode-note').textContent = String(e.message || e); });
