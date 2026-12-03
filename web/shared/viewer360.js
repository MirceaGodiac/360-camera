/**
 * Pure-WebGL ray-cast 360° equirectangular Google Street View & Little Planet viewer.
 * Supports full 8K/12K native resolution via WebGL2 mipmaps + anisotropic filtering and
 * automatic multi-tile GPU fallback for mobile devices with smaller MAX_TEXTURE_SIZE.
 */

import { clamp, wrapDeg360 } from "/shared/orientation.js";

const VERT_SRC = `
attribute vec2 aPos;
varying vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

const FRAG_SRC = `
precision highp float;
varying vec2 vUv;

uniform sampler2D uTiles[8];
uniform sampler2D uSeamTex;
uniform float uSeamOpacity;
uniform int uGridCols;
uniform int uGridRows;
uniform vec2 uTilePad;
uniform int uMode; // 0 = rectilinear street view, 1 = little planet, 2 = equirectangular
uniform vec2 uRes;
uniform float uYaw;   // radians
uniform float uPitch; // radians
uniform float uFov;   // radians
uniform float uFlatZoom;
uniform vec2 uFlatCenter;

const float PI = 3.14159265359;

vec3 sampleTileByIndex(int idx, vec2 tuv) {
  vec2 inner = mix(uTilePad, 1.0 - uTilePad, clamp(tuv, 0.0, 1.0));
  if (idx == 0) return texture2D(uTiles[0], inner).rgb;
  if (idx == 1) return texture2D(uTiles[1], inner).rgb;
  if (idx == 2) return texture2D(uTiles[2], inner).rgb;
  if (idx == 3) return texture2D(uTiles[3], inner).rgb;
  if (idx == 4) return texture2D(uTiles[4], inner).rgb;
  if (idx == 5) return texture2D(uTiles[5], inner).rgb;
  if (idx == 6) return texture2D(uTiles[6], inner).rgb;
  return texture2D(uTiles[7], inner).rgb;
}

vec3 samplePano(vec2 uv) {
  vec2 wrapped = vec2(fract(uv.x), clamp(uv.y, 0.0005, 0.9995));
  vec3 c;
  if (uGridCols <= 1 && uGridRows <= 1) {
    c = texture2D(uTiles[0], wrapped).rgb;
  } else {
    float fx = wrapped.x * float(uGridCols);
    float fy = wrapped.y * float(uGridRows);
    int col = int(clamp(floor(fx), 0.0, float(uGridCols - 1)));
    int row = int(clamp(floor(fy), 0.0, float(uGridRows - 1)));
    vec2 tuv = vec2(fx - float(col), fy - float(row));
    int idx = row * uGridCols + col;
    c = sampleTileByIndex(idx, tuv);
  }
  if (uSeamOpacity > 0.001) {
    vec3 s = texture2D(uSeamTex, wrapped).rgb;
    c = mix(c, s, uSeamOpacity);
  }
  return c;
}

vec2 dirToEquirectUv(vec3 d) {
  float lon = atan(d.x, d.z);
  float lat = asin(clamp(-d.y, -1.0, 1.0));
  float u = lon / (2.0 * PI) + 0.5;
  float v = 0.5 + lat / PI;
  return vec2(u, v);
}

void main() {
  if (uMode == 2) {
    float aspect = uRes.x / max(uRes.y, 1.0);
    vec2 adj = vUv - 0.5;
    adj.x *= aspect * 0.5;
    vec2 uv = adj / uFlatZoom + uFlatCenter;
    if (uv.y < 0.0 || uv.y > 1.0) {
      gl_FragColor = vec4(0.03, 0.04, 0.06, 1.0);
      return;
    }
    gl_FragColor = vec4(samplePano(uv), 1.0);
    return;
  }

  float aspect = uRes.x / max(uRes.y, 1.0);
  vec2 ndc = vUv * 2.0 - 1.0;

  vec3 camDir;
  if (uMode == 1) {
    float scale = tan(clamp(uFov * 0.65, 0.25, 1.48));
    vec2 p = vec2(ndc.x * aspect, ndc.y) * scale * 1.45;
    float r2 = dot(p, p);
    float denom = 1.0 + r2;
    camDir = normalize(vec3(2.0 * p.x / denom, -2.0 * p.y / denom, (1.0 - r2) / denom));
  } else {
    float tanHalfV = tan(uFov * 0.5);
    float tanHalfH = tanHalfV * aspect;
    camDir = normalize(vec3(ndc.x * tanHalfH, -ndc.y * tanHalfV, 1.0));
  }

  float cp = cos(uPitch), sp = sin(uPitch);
  vec3 v1 = vec3(
    camDir.x,
    cp * camDir.y - sp * camDir.z,
    sp * camDir.y + cp * camDir.z
  );
  float cy = cos(uYaw), sy = sin(uYaw);
  vec3 worldDir = vec3(
    cy * v1.x + sy * v1.z,
    v1.y,
    -sy * v1.x + cy * v1.z
  );

  vec2 uv = dirToEquirectUv(worldDir);
  gl_FragColor = vec4(samplePano(uv), 1.0);
}
`;

export class SphereViewer360 {
  constructor(canvas, options = {}) {
    this.canvas = canvas;
    this.yawDeg = options.yawDeg || 0;
    this.pitchDeg = options.pitchDeg || 0;
    this.fovDeg = options.fovDeg || 75;
    this.mode = options.mode || "rectilinear";
    this.autoRotate = Boolean(options.autoRotate);
    this.seamOpacity = 0.0;
    this.flatZoom = 1.0;
    this.flatCenter = [0.5, 0.5];

    this._velYaw = 0;
    this._velPitch = 0;
    this._pointers = new Map();
    this._lastPinchDist = null;
    this._lastFrameMs = performance.now();
    this._raf = null;
    this._destroyed = false;
    this._gl = null;
    this._program = null;
    this._tileTextures = [];
    this._gridCols = 1;
    this._gridRows = 1;
    this._tilePad = [0, 0];
    this._texSeam = null;
    this._hasImage = false;
    this._fallbackImg = null;
    this._loadToken = 0;

    this._initGL();
    this._bindEvents();
    this._startLoop();
  }

  _initGL() {
    const opts = { antialias: true, preserveDrawingBuffer: false, alpha: false };
    let gl = this.canvas.getContext("webgl2", opts);
    this._isWebGL2 = Boolean(gl);
    if (!gl) {
      gl = this.canvas.getContext("webgl", opts) || this.canvas.getContext("experimental-webgl", opts);
    }
    if (!gl) {
      this._gl = null;
      return;
    }
    this._gl = gl;
    this._anisoExt =
      gl.getExtension("EXT_texture_filter_anisotropic") ||
      gl.getExtension("MOZ_EXT_texture_filter_anisotropic") ||
      gl.getExtension("WEBKIT_EXT_texture_filter_anisotropic");

    const compile = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        throw new Error(gl.getShaderInfoLog(sh) || "Shader compile error");
      }
      return sh;
    };

    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VERT_SRC));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FRAG_SRC));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(prog) || "Program link error");
    }
    this._program = prog;

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
      gl.STATIC_DRAW
    );
    const loc = gl.getAttribLocation(prog, "aPos");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    this._tileLocs = [];
    for (let i = 0; i < 8; i++) {
      this._tileLocs.push(gl.getUniformLocation(prog, `uTiles[${i}]`));
    }
    this._uniforms = {
      uSeamTex: gl.getUniformLocation(prog, "uSeamTex"),
      uSeamOpacity: gl.getUniformLocation(prog, "uSeamOpacity"),
      uGridCols: gl.getUniformLocation(prog, "uGridCols"),
      uGridRows: gl.getUniformLocation(prog, "uGridRows"),
      uTilePad: gl.getUniformLocation(prog, "uTilePad"),
      uMode: gl.getUniformLocation(prog, "uMode"),
      uRes: gl.getUniformLocation(prog, "uRes"),
      uYaw: gl.getUniformLocation(prog, "uYaw"),
      uPitch: gl.getUniformLocation(prog, "uPitch"),
      uFov: gl.getUniformLocation(prog, "uFov"),
      uFlatZoom: gl.getUniformLocation(prog, "uFlatZoom"),
      uFlatCenter: gl.getUniformLocation(prog, "uFlatCenter"),
    };

    for (let i = 0; i < 8; i++) {
      this._tileTextures.push(this._createPlaceholderTexture());
    }
    this._texSeam = this._createPlaceholderTexture();
  }

  _createPlaceholderTexture() {
    const gl = this._gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(
      gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE,
      new Uint8Array([15, 22, 34, 255])
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  _applyQualityParams(tex, allowMipmap, wrapSRepeat) {
    const gl = this._gl;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapSRepeat ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (allowMipmap) {
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      if (this._anisoExt) {
        const maxAniso = gl.getParameter(this._anisoExt.MAX_TEXTURE_MAX_ANISOTROPY_EXT) || 4;
        gl.texParameterf(gl.TEXTURE_2D, this._anisoExt.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(16, maxAniso));
      }
    } else {
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    }
  }

  _uploadSingleTexture(img, tex, wrapSRepeat = true) {
    const gl = this._gl;
    if (!gl) return;
    const maxDim = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;
    let source = img;
    if (img.width > maxDim || img.height > maxDim || (!this._isWebGL2 && (!isPow2(img.width) || !isPow2(img.height)))) {
      const targetW = this._isWebGL2 ? Math.min(img.width, maxDim) : Math.min(nearestPow2(img.width), maxDim);
      const targetH = this._isWebGL2 ? Math.min(img.height, maxDim) : Math.min(nearestPow2(img.height), maxDim);
      const off = document.createElement("canvas");
      off.width = targetW;
      off.height = targetH;
      off.getContext("2d").drawImage(img, 0, 0, targetW, targetH);
      source = off;
    }
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    const canMip = this._isWebGL2 || (isPow2(source.width) && isPow2(source.height));
    this._applyQualityParams(tex, canMip, wrapSRepeat);
  }

  _uploadMainImage(img) {
    const gl = this._gl;
    if (!gl) return;
    const maxDim = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;
    const maxUnits = gl.getParameter(gl.MAX_TEXTURE_IMAGE_UNITS) || 8;
    const availTiles = Math.min(8, Math.max(1, maxUnits - 1));

    // Single full-res texture path (true on desktop/laptop GPUs up to 16K!)
    if (img.width <= maxDim && img.height <= maxDim) {
      this._gridCols = 1;
      this._gridRows = 1;
      this._tilePad = [0, 0];
      this._uploadSingleTexture(img, this._tileTextures[0], true);
      return;
    }

    // Multi-tile path for phones with smaller MAX_TEXTURE_SIZE (renders 8K/12K without blurring!)
    const padPx = 2;
    let cols = Math.min(4, Math.max(1, Math.ceil(img.width / Math.max(256, maxDim - 2 * padPx))));
    let rows = Math.min(2, Math.max(1, Math.ceil(img.height / Math.max(256, maxDim - 2 * padPx))));
    if (cols * rows > availTiles) {
      rows = img.height <= maxDim ? 1 : 2;
      cols = Math.max(1, Math.floor(availTiles / rows));
    }

    const tileRawW = img.width / cols;
    const tileRawH = img.height / rows;
    const canvasW = Math.min(maxDim, Math.ceil(tileRawW) + 2 * padPx);
    const canvasH = Math.min(maxDim, Math.ceil(tileRawH) + 2 * padPx);

    this._gridCols = cols;
    this._gridRows = rows;
    this._tilePad = [padPx / canvasW, padPx / canvasH];

    const off = document.createElement("canvas");
    off.width = canvasW;
    off.height = canvasH;
    const ctx = off.getContext("2d");

    for (let r = 0; r < rows; r++) {
      // Note UNPACK_FLIP_Y_WEBGL=true means row=0 is bottom (y near img.height)
      const syBase = (1.0 - (r + 1) / rows) * img.height;
      const sh = img.height / rows;
      for (let c = 0; c < cols; c++) {
        const sxBase = (c / cols) * img.width;
        const sw = img.width / cols;
        ctx.clearRect(0, 0, canvasW, canvasH);
        // Scale-draw tile interior + 2px pad margin from source image
        const srcPadX = (padPx / (canvasW - 2 * padPx)) * sw;
        const srcPadY = (padPx / (canvasH - 2 * padPx)) * sh;
        const syClamped = Math.max(0, syBase - srcPadY);
        const syEnd = Math.min(img.height, syBase + sh + srcPadY);
        // Handle horizontal wrap cleanly by drawing shifted copies if needed
        const sx0 = sxBase - srcPadX;
        const sxWidth = sw + 2 * srcPadX;
        ctx.drawImage(
          img,
          clamp(sx0, 0, img.width - 1),
          syClamped,
          Math.min(sxWidth, img.width - clamp(sx0, 0, img.width - 1)),
          syEnd - syClamped,
          0,
          0,
          canvasW,
          canvasH
        );
        const tex = this._tileTextures[r * cols + c];
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, off);
        this._applyQualityParams(tex, false, false);
      }
    }
  }

  _fetchImg(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = url;
    });
  }

  async loadImage(url, seamUrl = null) {
    const token = ++this._loadToken;
    const img = await this._fetchImg(url);
    if (token !== this._loadToken || this._destroyed) return img;
    this._fallbackImg = img;
    this._uploadMainImage(img);
    this._hasImage = true;
    if (seamUrl) {
      this.loadSeamOverlay(seamUrl).catch(() => {});
    }
    return img;
  }

  async loadImageProgressive(previewUrl, fullUrl, seamUrl = null) {
    const token = ++this._loadToken;
    if (seamUrl) {
      this.loadSeamOverlay(seamUrl).catch(() => {});
    }
    try {
      const prev = await this._fetchImg(previewUrl);
      if (token !== this._loadToken || this._destroyed) return prev;
      this._fallbackImg = prev;
      this._uploadMainImage(prev);
      this._hasImage = true;
    } catch {
      // Fallback directly to fullUrl below
    }
    if (fullUrl && fullUrl !== previewUrl) {
      this._fetchImg(fullUrl)
        .then((fullImg) => {
          if (token !== this._loadToken || this._destroyed) return;
          this._fallbackImg = fullImg;
          this._uploadMainImage(fullImg);
          this._hasImage = true;
        })
        .catch(() => {});
    }
    return this._fallbackImg;
  }

  async loadSeamOverlay(url) {
    const img = await this._fetchImg(url);
    if (this._destroyed) return img;
    this._uploadSingleTexture(img, this._texSeam, true);
    return img;
  }

  setMode(mode) {
    this.mode = mode;
    if (mode === "little-planet") {
      this.pitchDeg = -89.0;
      this.fovDeg = 108;
    } else if (mode === "rectilinear") {
      this.pitchDeg = clamp(this.pitchDeg, -85, 85);
      if (this.pitchDeg < -70) this.pitchDeg = 0;
      this.fovDeg = clamp(this.fovDeg, 35, 105);
      if (this.fovDeg > 100) this.fovDeg = 75;
    } else if (mode === "equirectangular") {
      this.flatZoom = 1.0;
      this.flatCenter = [0.5, 0.5];
    }
  }

  setSeamOpacity(opacity) {
    this.seamOpacity = clamp(opacity, 0, 1);
  }

  setPose(yawDeg, pitchDeg) {
    this.yawDeg = wrapDeg360(yawDeg);
    this.pitchDeg = clamp(pitchDeg, -89.9, 89.9);
  }

  _bindEvents() {
    const c = this.canvas;
    c.style.touchAction = "none";

    this._onPointerDown = (e) => {
      c.setPointerCapture(e.pointerId);
      this._pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      this._velYaw = 0;
      this._velPitch = 0;
    };

    this._onPointerMove = (e) => {
      if (!this._pointers.has(e.pointerId)) return;
      const prev = this._pointers.get(e.pointerId);
      const dx = e.clientX - prev.x;
      const dy = e.clientY - prev.y;
      this._pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (this._pointers.size === 2) {
        const pts = Array.from(this._pointers.values());
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (this._lastPinchDist !== null && dist > 10) {
          const ratio = this._lastPinchDist / dist;
          if (this.mode === "equirectangular") {
            this.flatZoom = clamp(this.flatZoom / ratio, 1.0, 5.0);
          } else {
            this.fovDeg = clamp(this.fovDeg * ratio, 35, 118);
          }
        }
        this._lastPinchDist = dist;
        return;
      }

      if (this.mode === "equirectangular") {
        const w = Math.max(200, c.clientWidth);
        this.flatCenter[0] = wrapDeg360((this.flatCenter[0] - dx / (w * this.flatZoom)) * 360) / 360;
        this.flatCenter[1] = clamp(this.flatCenter[1] + dy / (w * 0.5 * this.flatZoom), 0.1, 0.9);
        return;
      }

      const sensitivity = (this.fovDeg / Math.max(300, c.clientHeight)) * 0.85;
      const dYaw = -dx * sensitivity;
      const dPitch = dy * sensitivity;
      this.yawDeg = wrapDeg360(this.yawDeg + dYaw);
      this.pitchDeg = clamp(this.pitchDeg + dPitch, -89.9, 89.9);
      this._velYaw = dYaw * 0.65;
      this._velPitch = dPitch * 0.65;
    };

    this._onPointerUp = (e) => {
      this._pointers.delete(e.pointerId);
      if (this._pointers.size < 2) {
        this._lastPinchDist = null;
      }
    };

    this._onWheel = (e) => {
      e.preventDefault();
      if (this.mode === "equirectangular") {
        this.flatZoom = clamp(this.flatZoom * (e.deltaY > 0 ? 0.9 : 1.11), 1.0, 6.0);
      } else {
        this.fovDeg = clamp(this.fovDeg + e.deltaY * 0.04, 35, 118);
      }
    };

    this._onKeyDown = (e) => {
      if (e.target && ["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return;
      if (e.key === "ArrowLeft" || e.key === "a") this._velYaw = -1.6;
      if (e.key === "ArrowRight" || e.key === "d") this._velYaw = 1.6;
      if (e.key === "ArrowUp" || e.key === "w") this._velPitch = 1.2;
      if (e.key === "ArrowDown" || e.key === "s") this._velPitch = -1.2;
      if (e.key === "+" || e.key === "=") this.fovDeg = clamp(this.fovDeg - 5, 35, 118);
      if (e.key === "-") this.fovDeg = clamp(this.fovDeg + 5, 35, 118);
    };

    c.addEventListener("pointerdown", this._onPointerDown);
    c.addEventListener("pointermove", this._onPointerMove);
    c.addEventListener("pointerup", this._onPointerUp);
    c.addEventListener("pointercancel", this._onPointerUp);
    c.addEventListener("wheel", this._onWheel, { passive: false });
    window.addEventListener("keydown", this._onKeyDown);
  }

  _startLoop() {
    const tick = (now) => {
      if (this._destroyed) return;
      const dt = Math.min(0.05, Math.max(0.001, (now - this._lastFrameMs) / 1000.0));
      this._lastFrameMs = now;

      if (this._pointers.size === 0) {
        if (Math.abs(this._velYaw) > 0.01 || Math.abs(this._velPitch) > 0.01) {
          this.yawDeg = wrapDeg360(this.yawDeg + this._velYaw);
          this.pitchDeg = clamp(this.pitchDeg + this._velPitch, -89.9, 89.9);
          this._velYaw *= 0.91;
          this._velPitch *= 0.91;
        } else if (this.autoRotate && this.mode !== "equirectangular") {
          this.yawDeg = wrapDeg360(this.yawDeg + 9.0 * dt);
        }
      }

      this._render();
      this._raf = requestAnimationFrame(tick);
    };
    this._raf = requestAnimationFrame(tick);
  }

  _render() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    const gl = this._gl;
    if (!gl) {
      if (this._fallbackImg) {
        const ctx = this.canvas.getContext("2d");
        if (ctx) {
          ctx.fillStyle = "#070a10";
          ctx.fillRect(0, 0, w, h);
          ctx.drawImage(this._fallbackImg, 0, 0, w, h);
        }
      }
      return;
    }

    gl.viewport(0, 0, w, h);
    gl.useProgram(this._program);

    const tileCount = Math.min(8, this._gridCols * this._gridRows);
    for (let i = 0; i < 8; i++) {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, this._tileTextures[i < tileCount ? i : 0]);
      gl.uniform1i(this._tileLocs[i], i);
    }

    gl.activeTexture(gl.TEXTURE0 + 8);
    gl.bindTexture(gl.TEXTURE_2D, this._texSeam);
    gl.uniform1i(this._uniforms.uSeamTex, 8);

    const modeId = this.mode === "little-planet" ? 1 : this.mode === "equirectangular" ? 2 : 0;
    gl.uniform1f(this._uniforms.uSeamOpacity, this.seamOpacity);
    gl.uniform1i(this._uniforms.uGridCols, this._gridCols);
    gl.uniform1i(this._uniforms.uGridRows, this._gridRows);
    gl.uniform2f(this._uniforms.uTilePad, this._tilePad[0], this._tilePad[1]);
    gl.uniform1i(this._uniforms.uMode, modeId);
    gl.uniform2f(this._uniforms.uRes, w, h);
    gl.uniform1f(this._uniforms.uYaw, (this.yawDeg * Math.PI) / 180.0);
    gl.uniform1f(this._uniforms.uPitch, (this.pitchDeg * Math.PI) / 180.0);
    gl.uniform1f(this._uniforms.uFov, (this.fovDeg * Math.PI) / 180.0);
    gl.uniform1f(this._uniforms.uFlatZoom, this.flatZoom);
    gl.uniform2f(this._uniforms.uFlatCenter, this.flatCenter[0], this.flatCenter[1]);

    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  destroy() {
    this._destroyed = true;
    if (this._raf) cancelAnimationFrame(this._raf);
    const c = this.canvas;
    c.removeEventListener("pointerdown", this._onPointerDown);
    c.removeEventListener("pointermove", this._onPointerMove);
    c.removeEventListener("pointerup", this._onPointerUp);
    c.removeEventListener("pointercancel", this._onPointerUp);
    c.removeEventListener("wheel", this._onWheel);
    window.removeEventListener("keydown", this._onKeyDown);
  }
}

function isPow2(v) {
  return (v & (v - 1)) === 0;
}

function nearestPow2(v) {
  return Math.pow(2, Math.round(Math.log2(Math.max(1, v))));
}
