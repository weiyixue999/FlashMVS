'use strict';
const $ = (id) => document.getElementById(id);
const model = JSON.parse($('dataset').textContent);
$('dataset').remove();
const points = decodePoints(model);
delete model.data;
const frames = model.frames;
let current = model.first,
  showMask = false;
let canvas = $('cloud'),
  draw,
  gl,
  request = 0;
const state = { yaw: 0, pitch: 0, zoom: 1, size: 4, drag: false };
const pointers = new Map();

const fmt = (n) => n.toLocaleString('en-US');
const dataURL = (data) => 'data:image/webp;base64,' + data;
const frame = () => frames[current];
document.title = model.title + ' · FlashMVS';
$('scene').textContent = model.title;
$('frame').max = frames.length;
$('frame').disabled = frames.length === 1;
$('prev').disabled = $('next').disabled = frames.length === 1;
$('size').value = Math.min(10, Math.max(2, Math.round(4 * Math.sqrt(1050000 / points.count))));
function progress(el) {
  el.style.setProperty(
    '--progress',
    (100 * (+el.value - el.min)) / Math.max(1, el.max - el.min) + '%',
  );
}
function redraw() {
  if (request) return;
  request = requestAnimationFrame(() => {
    request = 0;
    const ratio = Math.min(gl ? 2 : 1, devicePixelRatio || 1);
    const w = Math.min(gl ? 3600 : 1100, Math.max(1, Math.round(canvas.clientWidth * ratio)));
    const h = Math.max(1, Math.round((w * canvas.clientHeight) / Math.max(1, canvas.clientWidth)));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    state.size = +$('size').value;
    draw(frame(), state);
  });
}
function initRenderer() {
  try {
    gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      preserveDrawingBuffer: true,
    });
    if (gl) draw = webglRenderer(gl, points);
  } catch (e) {
    // A canvas with an initialized WebGL context cannot be reused for Canvas2D.
    canvas.replaceWith(canvas.cloneNode());
    canvas = $('cloud');
    gl = null;
  }
  if (!gl) draw = softwareRenderer(canvas.getContext('2d', { alpha: false }), points);
  else
    canvas.addEventListener('webglcontextrestored', () => {
      draw = webglRenderer(gl, points);
      redraw();
    });
  canvas.addEventListener('webglcontextlost', (e) => e.preventDefault());
  new ResizeObserver(redraw).observe(canvas);
}
function reset() {
  Object.assign(state, { yaw: 0, pitch: 0, zoom: 1, drag: false });
  pointers.clear();
  redraw();
}
function numbers() {
  const f = frame();
  const prefix = model.views === frames.length ? '' : 'Camera ' + (f.index + 1) + '  ·  ';
  $('counts').textContent = model.views + ' views  ·  ' + fmt(model.count) + ' points';
  $('position').textContent = current + 1 + ' / ' + frames.length;
  $('valid').textContent = (100 * f.valid).toFixed(2) + '% valid';
  $('name').textContent = prefix + f.name + '  ·  ' + f.width + ' × ' + f.height;
  $('sample').textContent =
    'Preview  ·  ' + fmt(points.count) + ' points  ·  ' + frames.length + ' views';
}
function support(next) {
  showMask = next;
  $('normal').src = dataURL(showMask ? frame().mask : frame().normal);
  $('maskBtn').setAttribute('aria-pressed', showMask);
  $('normalBtn').setAttribute('aria-pressed', !showMask);
  $('sourceLegend').hidden = !showMask;
}
function select(index) {
  current = (index + frames.length) % frames.length;
  const f = frame();
  $('depth').src = dataURL(f.z);
  $('frame').value = current + 1;
  progress($('frame'));
  const aspect = f.width / f.height;
  document.documentElement.style.setProperty('--aspect', Math.min(2, Math.max(1.2, aspect)));
  document.documentElement.style.setProperty(
    '--max-width',
    'max(920px, calc((100svh - 250px) * ' + Math.min(2, Math.max(1.2, aspect)) * 1.5 + '))',
  );
  support(showMask);
  numbers();
  reset();
}
function toggleFull() {
  const active = $('viewport').classList.toggle('expanded');
  document.body.style.overflow = active ? 'hidden' : '';
  $('full').setAttribute('aria-pressed', active);
  $('full').title = active ? 'Exit expanded view' : 'Expand cloud';
  $('full').setAttribute('aria-label', $('full').title);
  $('full')
    .querySelector('use')
    .setAttribute('href', active ? '#cross' : '#expand');
  redraw();
}
function enlarge(which) {
  const kind = which === 'depth' ? 'Depth' : showMask ? 'Support' : 'Normals';
  $('zoomTitle').textContent = kind + '  ·  ' + frame().name;
  $('zoomImage').src = $(which).src;
  $('zoomImage').alt = kind;
  $('zoom').showModal();
}
function zoom(factor) {
  state.zoom = Math.min(12, Math.max(0.28, state.zoom * factor));
  redraw();
}
initRenderer();
$('frame').oninput = (event) => select(+event.target.value - 1);
$('prev').onclick = () => select(current - 1);
$('next').onclick = () => select(current + 1);
$('reset').onclick = reset;
$('full').onclick = toggleFull;
$('size').oninput = () => {
  progress($('size'));
  redraw();
};
$('depthBtn').onclick = () => enlarge('depth');
$('normalZoom').onclick = () => enlarge('normal');
$('normalBtn').onclick = () => support(false);
$('maskBtn').onclick = () => support(true);
$('close').onclick = $('zoomImage').onclick = () => $('zoom').close();
canvas.ondblclick = reset;
canvas.onpointerdown = (e) => {
  canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, [e.clientX, e.clientY]);
  state.drag = true;
};
canvas.onpointermove = (e) => {
  if (!pointers.has(e.pointerId)) return;
  const [x, y] = pointers.get(e.pointerId);
  if (pointers.size === 1) {
    state.yaw += (e.clientX - x) * 0.005;
    state.pitch += (e.clientY - y) * 0.005;
  } else if (pointers.size === 2) {
    const [a, b] = [...pointers].find(([id]) => id !== e.pointerId)[1];
    zoom(Math.hypot(e.clientX - a, e.clientY - b) / Math.max(1, Math.hypot(x - a, y - b)));
  }
  pointers.set(e.pointerId, [e.clientX, e.clientY]);
  redraw();
};
canvas.onlostpointercapture = (e) => {
  pointers.delete(e.pointerId);
  state.drag = !!pointers.size;
  redraw();
};
canvas.addEventListener(
  'wheel',
  (e) => {
    e.preventDefault();
    zoom(Math.exp(-0.0015 * e.deltaY));
  },
  { passive: false },
);
document.onkeydown = (e) => {
  if ($('zoom').open) return;
  if (e.key === 'Escape' && $('viewport').classList.contains('expanded')) toggleFull();
  if (e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowLeft') select(current - 1);
  if (e.key === 'ArrowRight') select(current + 1);
};
progress($('size'));
select(current);
