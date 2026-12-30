// Reproject the quantized PLY sample. Both renderers use the same pinhole camera.
function decodePoints(model) {
  const bytes = atob(model.data);
  const count = bytes.length / 9;
  const xyz = new Float32Array(3 * count);
  const rgb = new Uint8Array(3 * count);
  for (let i = 0; i < count; i++) {
    for (let j = 0; j < 3; j++) {
      const k = 9 * i + 2 * j;
      xyz[3 * i + j] =
        model.origin[j] + (bytes.charCodeAt(k) + 256 * bytes.charCodeAt(k + 1)) * model.step[j];
      rgb[3 * i + j] = bytes.charCodeAt(9 * i + 6 + j);
    }
  }
  return { count, xyz, rgb };
}

function projection(frame, state, w, h) {
  const { yaw, pitch, zoom, size } = state;
  const { R, C, K, pivot } = frame;
  const cy = Math.cos(yaw),
    sy = Math.sin(yaw);
  const cp = Math.cos(pitch),
    sp = Math.sin(pitch);
  const rows = [[], [], []],
    center = [];
  for (let j = 0; j < 3; j++) {
    center.push(C[j] + pivot * R[2][j]);
    const z = cy * R[2][j] - sy * R[0][j];
    rows[0].push(cy * R[0][j] + sy * R[2][j]);
    rows[1].push(cp * R[1][j] - sp * z);
    rows[2].push(sp * R[1][j] + cp * z);
  }
  const s = Math.min(w / frame.width, h / frame.height);
  const lens = [
    s * zoom * K[0][0],
    s * zoom * K[1][1],
    w / 2 + s * (K[0][2] - frame.width / 2),
    h / 2 + s * (K[1][2] - frame.height / 2),
  ];
  return { center, rows, lens, pivot, size: (size * Math.sqrt(zoom) * s * frame.width) / 768 };
}

function webglRenderer(gl, points) {
  const program = gl.createProgram();
  function shader(type, code) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, code);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
    gl.attachShader(program, sh);
    gl.deleteShader(sh);
  }
  shader(
    gl.VERTEX_SHADER,
    `#version 300 es
    in vec3 position;
    in vec3 color;
    uniform mat3 rows;
    uniform vec3 center;
    uniform vec4 lens;
    uniform vec2 viewport;
    uniform float pivot, size;
    out vec3 rgb;
    void main() {
      vec3 p = (position - center) * rows;
      p.z += pivot;
      vec2 xy = (p.xy*lens.xy + p.z*lens.zw)/viewport;
      float nearZ = 0.06*pivot;
      gl_Position = vec4(2.0*xy.x-p.z, p.z-2.0*xy.y, p.z-2.0*nearZ, p.z);
      gl_PointSize = clamp(size*clamp(1.15*pivot/max(p.z,nearZ),0.75,2.5),1.0,48.0);
      rgb = color;
    }`,
  );
  shader(
    gl.FRAGMENT_SHADER,
    `#version 300 es
    precision mediump float;
    in vec3 rgb;
    out vec4 outColor;
    void main() {
      vec2 p = gl_PointCoord - 0.5;
      if (dot(p,p) > 0.25) discard;
      outColor = vec4(rgb,1.0);
    }`,
  );
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS))
    throw new Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  for (const [name, data, type] of [
    ['position', points.xyz, gl.FLOAT],
    ['color', points.rgb, gl.UNSIGNED_BYTE],
  ]) {
    const loc = gl.getAttribLocation(program, name);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    gl.vertexAttribPointer(loc, 3, type, type === gl.UNSIGNED_BYTE, 0, 0);
    gl.enableVertexAttribArray(loc);
  }
  const u = {};
  for (const name of ['center', 'rows', 'lens', 'size', 'viewport', 'pivot']) {
    u[name] = gl.getUniformLocation(program, name);
  }
  gl.clearColor(0.022, 0.036, 0.054, 1);
  gl.enable(gl.DEPTH_TEST);
  return function draw(frame, state) {
    const w = gl.canvas.width,
      h = gl.canvas.height;
    const view = projection(frame, state, w, h);
    gl.viewport(0, 0, w, h);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniform3fv(u.center, view.center);
    gl.uniformMatrix3fv(u.rows, false, view.rows.flat());
    gl.uniform4fv(u.lens, view.lens);
    gl.uniform2f(u.viewport, w, h);
    gl.uniform1f(u.pivot, view.pivot);
    gl.uniform1f(u.size, view.size);
    gl.drawArrays(gl.POINTS, 0, points.count);
  };
}

function softwareRenderer(ctx, { count, xyz, rgb }) {
  const colors = new Uint32Array(count);
  for (let i = 0; i < count; i++) {
    colors[i] = 0xff000000 | rgb[3 * i] | (rgb[3 * i + 1] << 8) | (rgb[3 * i + 2] << 16);
  }
  let z, data, image;
  return function draw(frame, state) {
    const w = ctx.canvas.width,
      h = ctx.canvas.height;
    if (!image || w !== image.width || h !== image.height) {
      image = ctx.createImageData(w, h);
      data = new Uint32Array(image.data.buffer);
      z = new Float32Array(w * h);
    }
    data.fill(0xff0e0906);
    z.fill(Infinity);
    const { center, rows, lens, pivot, size } = projection(frame, state, w, h);
    const [fx, fy, ox, oy] = lens;
    const [a, b, c] = rows;
    const step = state.drag ? Math.max(1, Math.floor(count / 180000)) : 1;
    for (let i = 0; i < count; i += step) {
      const x = xyz[3 * i] - center[0],
        y = xyz[3 * i + 1] - center[1],
        t = xyz[3 * i + 2] - center[2];
      const d = c[0] * x + c[1] * y + c[2] * t + pivot;
      if (d < 0.06 * pivot) continue;
      const u = ((a[0] * x + a[1] * y + a[2] * t) * fx) / d + ox;
      const v = ((b[0] * x + b[1] * y + b[2] * t) * fy) / d + oy;
      const r = Math.min(
        16,
        Math.max(0.7, size * 0.5 * Math.max(0.75, Math.min(2.5, (1.15 * pivot) / d))),
      );
      if (u < -r || v < -r || u >= w + r || v >= h + r) continue;
      const right = Math.min(w - 1, Math.floor(u + r)),
        bottom = Math.min(h - 1, Math.floor(v + r));
      for (let yy = Math.max(0, Math.floor(v - r)); yy <= bottom; yy++) {
        for (let xx = Math.max(0, Math.floor(u - r)); xx <= right; xx++) {
          const j = yy * w + xx;
          if ((xx + 0.5 - u) ** 2 + (yy + 0.5 - v) ** 2 > r * r || z[j] < d) continue;
          data[j] = colors[i];
          z[j] = d;
        }
      }
    }
    ctx.putImageData(image, 0, 0);
  };
}
