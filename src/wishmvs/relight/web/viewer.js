// All inputs come from the embedded GLB and camera metadata. No HTTP requests.
'use strict';
const T = ThreeKit;
const byId = id => document.getElementById(id);
const all = selector => Array.from(document.querySelectorAll(selector));
const data = JSON.parse(byId('metadata').textContent);
const stage = byId('stage');
const canvas = byId('view');
const message = byId('loading');
const camera = new T.PerspectiveCamera(50, 1, 0.012, 100);
const scene = new T.Scene();
const sun = new T.DirectionalLight();
const sky = new T.HemisphereLight(new T.Color(.86, .93, 1), new T.Color(.68, .62, .53));
const azimuthBase = new T.Vector3();
const up = new T.Vector3(0, 1, 0);
const rad = T.MathUtils.degToRad;
const defaultNote = byId('note').textContent;
const values = {};
const inputs = {};
const meshes = [];
let renderer, orbit, viewIndex = 0, queued = false, mode = 'lit';

byId('name').textContent = data.title;
document.title = data.title + ' · WishMVS';
byId('stats').textContent = data.views + ' views · ' + data.faces.toLocaleString('en-US') + ' triangles';

const presets = [
  [-72, 38, 3.75, 5450, 1.45, .05],
  [72, 38, 3.75, 5450, 1.45, .05],
  [-74, 23, 4.5, 3350, 1.1, 0],
  [0, 51, 0, 6700, 3.4, 0],
];
const sliders = [
  ['azimuth', 'Azimuth', -180, 180, 1, '°'],
  ['elevation', 'Elevation', 3, 89, 1, '°'],
  ['power', 'Sun', 0, 8, .05, ''],
  ['temperature', 'Temperature', 2400, 8500, 50, ' K'],
  ['fill', 'Ambient', 0, 5, .05, ''],
  ['ev', 'Exposure', -2, 2, .05, ' EV'],
];

function mark(key, active) {
  for (const button of all('[data-' + key + ']')) {
    button.setAttribute('aria-pressed', String(button.dataset[key] === String(active)));
  }
}

function controls() {
  for (const [key, label, min, max, step, unit] of sliders) {
    const block = document.createElement('label');
    const row = document.createElement('span');
    row.className = 'row';
    const out = document.createElement('output');
    const input = document.createElement('input');
    Object.assign(input, {id: key, type: 'range', min, max, step});
    input.setAttribute('aria-label', label);
    row.append(label, out);
    block.append(row, input);
    byId('sliders').append(block);
    inputs[key] = value => {
      input.value = value;
      values[key] = input.valueAsNumber;
      out.value = values[key].toFixed(step < 1 ? 2 : 0) + unit;
    };
    input.oninput = () => {
      inputs[key](input.value);
      mark('look', -1);
      draw();
    };
  }
  for (const button of all('[data-look]')) {
    button.onclick = () => applyLook(Number(button.dataset.look));
  }
  for (const button of all('[data-mode]')) {
    button.onclick = () => setMode(button.dataset.mode);
  }
  data.cameras.forEach((_, i) => {
    const button = document.createElement('button');
    button.dataset.view = i;
    button.textContent = 'View ' + (i + 1);
    button.onclick = () => pickView(i);
    byId('views').append(button);
  });
  byId('shadows').onchange = draw;
  byId('detail').onchange = () => setMode(mode);
  byId('reset').onclick = reset;
  if (!document.fullscreenEnabled) byId('expand').hidden = true;
  byId('expand').onclick = () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else stage.requestFullscreen();
  };
  byId('save').onclick = () => {
    render();
    // Keep the download in the click event, including on offline file URLs.
    const link = document.createElement('a');
    link.href = canvas.toDataURL('image/png');
    link.download = data.title.replace(/[^\w.-]+/g, '_') + '-' + mode + '.png';
    link.click();
  };
  document.addEventListener('keydown', event => {
    if (event.target.matches('input') || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key.toLowerCase() === 'r') reset();
    if (/^[1-4]$/.test(event.key) && !byId('controls').disabled) applyLook(+event.key - 1);
  });
}

function applyLook(index) {
  sliders.forEach(([key], i) => inputs[key](presets[index][i]));
  mark('look', index);
  draw();
}

function pickView(index) {
  viewIndex = index;
  const view = data.cameras[index];
  camera.position.fromArray(view.pos);
  orbit.target.fromArray(view.target);
  camera.zoom = 1;
  orbit.update();
  resize();
  mark('view', index);
}

function setMode(kind) {
  mode = kind;
  for (const item of meshes) {
    const mat = item[kind];
    if (kind === 'lit' || kind === 'normal') {
      mat.normalMap = byId('detail').checked ? item.detail : null;
      mat.needsUpdate = true;
    }
    item.object.material = mat;
  }
  byId('controls').disabled = kind === 'base' || kind === 'normal';
  byId('detail').disabled = kind === 'base' || kind === 'clay';
  byId('note').textContent = ({
    base: 'Estimated base color without additional lights. The capture can still contain residual shading.',
    normal: 'Camera-space surface normals. Toggle the normal map to compare with mesh normals.',
    clay: 'A neutral diffuse surface shows the reconstructed shape without texture detail.',
  })[kind] || defaultNote;
  mark('mode', mode);
  draw();
}

function reset() {
  byId('shadows').checked = byId('detail').checked = true;
  setMode('lit');
  applyLook(0);
  pickView(0);
}

function resize() {
  const w = stage.clientWidth, h = stage.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  const fov = rad(data.cameras[viewIndex].fov);
  const fit = T.MathUtils.clamp(Math.sqrt(data.aspect / camera.aspect), 1, 1.5);
  camera.fov = T.MathUtils.radToDeg(2 * Math.atan(Math.tan(fov / 2) * fit));
  camera.updateProjectionMatrix();
  draw();
}

// Approximate an adjustable illuminant in linear RGB.
function kelvin(k) {
  const anchors = [
    [2400, 1, .29, .06], [3350, 1, .53, .23], [4500, 1, .74, .5],
    [5450, 1, .89, .75], [6500, 1, 1, 1], [8500, .71, .84, 1],
  ];
  const i = Math.max(1, anchors.findIndex(a => a[0] >= k));
  const a = anchors[i - 1], b = anchors[i];
  const color = ([, r, g, b]) => new T.Color(r, g, b);
  return color(a).lerp(color(b), (k - a[0]) / (b[0] - a[0]));
}

function draw() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => { queued = false; render(); });
}

function render() {
  const lit = mode === 'lit' || mode === 'clay';
  renderer.toneMapping = lit ? T.AgXToneMapping : T.NoToneMapping;
  const v = values;
  const angle = rad(v.elevation), gain = 2 ** v.ev;
  sun.position.copy(azimuthBase).applyAxisAngle(up, rad(v.azimuth)).multiplyScalar(Math.cos(angle));
  sun.position.y = Math.sin(angle);
  sun.position.multiplyScalar(17);
  sun.color.copy(kelvin(v.temperature));
  sun.intensity = v.power * gain;
  sky.intensity = v.fill * gain;
  sun.castShadow = lit && byId('shadows').checked && v.power > 0;
  scene.background = lit ? new T.Color(.45, .60, .70).multiplyScalar(sky.intensity * .34 + .1)
                         : new T.Color(0x191f26);
  renderer.render(scene, camera);
}

function unpack() {
  const node = byId('mesh');
  const source = node.textContent;
  node.remove();
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(source);
  const length = source.length * 3 / 4 - (source.endsWith('==') ? 2 : source.endsWith('=') ? 1 : 0);
  const bytes = new Uint8Array(length);
  const step = 4 * 1024 * 1024;
  for (let i = 0, j = 0; i < source.length; i += step) {
    const chunk = atob(source.slice(i, i + step));
    for (let k = 0; k < chunk.length; k++) bytes[j++] = chunk.charCodeAt(k);
  }
  return bytes;
}

async function init() {
  const gl = canvas.getContext('webgl2', {antialias: true, alpha: false});
  if (!gl) throw new Error('WebGL 2 is unavailable. Enable graphics acceleration or open asset.glb in Blender.');
  renderer = new T.WebGLRenderer({canvas, context: gl, antialias: true});
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.75));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFSoftShadowMap;
  const limit = Math.min(renderer.capabilities.maxTextureSize, 4096);
  sun.shadow.mapSize.set(limit, limit);
  Object.assign(sun.shadow.camera, {left: -4.15, right: 4.15, top: 4.15, bottom: -4.15, near: 14.25, far: 36});
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.normalBias = .004;
  sun.shadow.bias = -.00006;
  scene.add(sun, sun.target, sky);
  const manager = new T.LoadingManager();
  manager.setURLModifier(url => {
    if (/^(blob|data):/.test(url)) return url;
    throw new Error('Expected embedded scene data.');
  });
  const result = await new T.GLTFLoader(manager).parseAsync(unpack().buffer, '');
  result.scene.traverse(object => {
    if (!object.isMesh) return;
    object.castShadow = object.receiveShadow = true;
    const lit = object.material;
    lit.shadowSide = T.DoubleSide;
    lit.map.anisotropy = Math.min(renderer.capabilities.getMaxAnisotropy(), 4);
    const base = new T.MeshBasicMaterial({map: lit.map, side: T.DoubleSide});
    const clay = new T.MeshStandardMaterial({color: 0xcfcac0, roughness: .85, side: T.DoubleSide, shadowSide: T.DoubleSide});
    const normal = new T.MeshNormalMaterial({side: T.DoubleSide});
    normal.normalScale.copy(lit.normalScale);
    meshes.push({object, lit, base, clay, normal, detail: lit.normalMap});
  });
  scene.add(result.scene);
  orbit = new T.OrbitControls(camera, canvas);
  orbit.minDistance = .08;
  orbit.maxDistance = 18;
  orbit.addEventListener('change', draw);
  orbit.addEventListener('start', () => mark('view', -1));
  const first = data.cameras[0];
  azimuthBase.fromArray(first.pos).sub(new T.Vector3().fromArray(first.target));
  azimuthBase.y = 0;
  if (azimuthBase.lengthSq() < 1e-8) azimuthBase.set(0, 0, 1);
  azimuthBase.normalize();
  controls();
  reset();
  render();
  new ResizeObserver(resize).observe(stage);
  byId('save').disabled = false;
  message.hidden = true;
}

init().catch(error => {
  message.textContent = error.message || 'Could not open this mesh. Open asset.glb in Blender.';
  console.error(error);
});
