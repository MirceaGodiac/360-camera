/**
 * Pure-WebGL dual-texture 360° Street View Walker engine.
 * Supports world-North-unified camera orientation, smooth spherical dolly transitions
 * between adjacent nodes, WebGL2 mipmaps + anisotropic filtering, and 3D floor projection.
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

uniform sampler2D uCurrTex;
uniform sampler2D uNextTex;
uniform float uCurrNorth;
uniform float uNextNorth;
uniform float uWorldYaw;
uniform float uPitch;
uniform float uFov;
uniform vec2 uRes;
uniform float uTransT;
uniform vec3 uMoveDir;

const float PI = 3.14159265359;

vec2 worldDirToNodeUv(vec3 wDir, float northOffsetRad) {
  float c = cos(-northOffsetRad);
  float s = sin(-northOffsetRad);
  vec3 pDir = vec3(
    c * wDir.x + s * wDir.z,
    wDir.y,
    -s * wDir.x + c * wDir.z
  );
  float lon = atan(pDir.x, pDir.z);
  float lat = asin(clamp(-pDir.y, -1.0, 1.0));
  return vec2(fract(lon / (2.0 * PI) + 0.5), clamp(0.5 + lat / PI, 0.0005, 0.9995));
}

void main() {
  float aspect = uRes.x / max(uRes.y, 1.0);
  vec2 ndc = vUv * 2.0 - 1.0;

  float ease = uTransT * uTransT * (3.0 - 2.0 * uTransT);
  float effFov = uFov - 0.09 * sin(PI * ease);

  float tanHalfV = tan(effFov * 0.5);
  float tanHalfH = tanHalfV * aspect;
  vec3 camDir = normalize(vec3(ndc.x * tanHalfH, -ndc.y * tanHalfV, 1.0));

  float cp = cos(uPitch), sp = sin(uPitch);
  vec3 v1 = vec3(
    camDir.x,
    cp * camDir.y - sp * camDir.z,
    sp * camDir.y + cp * camDir.z
  );
  float cy = cos(uWorldYaw), sy = sin(uWorldYaw);
  vec3 worldDir = normalize(vec3(
    cy * v1.x + sy * v1.z,
    v1.y,
    -sy * v1.x + cy * v1.z
  ));

  if (uTransT <= 0.001) {
    vec2 uvA = worldDirToNodeUv(worldDir, uCurrNorth);
    gl_FragColor = vec4(texture2D(uCurrTex, uvA).rgb, 1.0);
    return;
  }

  // Spherical dolly parallax: push departing view outward & pull arriving view inward
  vec3 dirA = normalize(worldDir + uMoveDir * (0.48 * ease));
  vec3 dirB = normalize(worldDir - uMoveDir * (0.42 * (1.0 - ease)));
  vec3 colA = texture2D(uCurrTex, worldDirToNodeUv(dirA, uCurrNorth)).rgb;
  vec3 colB = texture2D(uNextTex, worldDirToNodeUv(dirB, uNextNorth)).rgb;
  float alpha = smoothstep(0.06, 0.94, ease);
  gl_FragColor = vec4(mix(colA, colB, alpha), 1.0);
}
`;

export class StreetView3DWalker {
  constructor(canvas, options = {}) {
    this.canvas = canvas;
    this.worldYawDeg = options.worldYawDeg ?? 0;
    this.pitchDeg = options.pitchDeg ?? 0;
    this.fovDeg = options.fovDeg ?? 76;
    this.onCameraChange = options.onCameraChange || null;

    this.currSpotId = null;
    this.currNorthDeg = 0;
    this.nextNorthDeg = 0;
    this.transT = 0;
    this.moveDir = [0, 0, 1];

    this._velYaw = 0;
    this._velPitch = 0;
    this._dragging = false;
    this._dragMoved = false;
    this._lastPtrX = 0;
    this._lastPtrY = 0;
    this._pinchDist = null;
    this._anim = null;
    this._raf = null;
    this._destroyed = false;

    this._texCache = new Map(); // spotId -> { tex, isFull, promise }
    this._loadSeq = 0;

    this._initGL();
    this._bindEvents();
    this._loop = this._loop.bind(this);
    this._raf = requestAnimationFrame(this._loop);
  }

  _initGL() {
    const attrs = { antialias: true, alpha: false, powerPreference: "high-performance" };
    let gl = this.canvas.getContext("webgl2", attrs);
    this._isWebGL2 = Boolean(gl);
    if (!gl) {
      gl = this.canvas.getContext("webgl", attrs) || this.canvas.getContext("experimental-webgl", attrs);
    }
    this._gl = gl;
    if (!gl) return;

    this._anisoExt =
      gl.getExtension("EXT_texture_filter_anisotropic") ||
      gl.getExtension("WEBKIT_EXT_texture_filter_anisotropic") ||
      gl.getExtension("MOZ_EXT_texture_filter_anisotropic");

    const compile = (type, src) => {
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      return sh;
    };

    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VERT_SRC));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FRAG_SRC));
    gl.linkProgram(prog);
    gl.useProgram(prog);
    this._prog = prog;

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const aPos = gl.getAttribLocation(prog, "aPos");
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

    this._u = {
      currTex: gl.getUniformLocation(prog, "uCurrTex"),
      nextTex: gl.getUniformLocation(prog, "uNextTex"),
      currNorth: gl.getUniformLocation(prog, "uCurrNorth"),
      nextNorth: gl.getUniformLocation(prog, "uNextNorth"),
      worldYaw: gl.getUniformLocation(prog, "uWorldYaw"),
      pitch: gl.getUniformLocation(prog, "uPitch"),
      fov: gl.getUniformLocation(prog, "uFov"),
      res: gl.getUniformLocation(prog, "uRes"),
      transT: gl.getUniformLocation(prog, "uTransT"),
      moveDir: gl.getUniformLocation(prog, "uMoveDir"),
    };

    this._placeholderTex = this._makePlaceholderTex();
    this._currTex = this._placeholderTex;
    this._nextTex = this._placeholderTex;
  }

  _makePlaceholderTex() {
    const gl = this._gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      1,
      1,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      new Uint8Array([11, 18, 30, 255])
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  _uploadToTexture(img, tex) {
    const gl = this._gl;
    if (!gl || !tex) return;
    const maxDim = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;
    let source = img;
    if (img.width > maxDim || img.height > maxDim) {
      const ratio = Math.min(maxDim / img.width, maxDim / img.height);
      const off = document.createElement("canvas");
      off.width = Math.max(512, Math.round(img.width * ratio));
      off.height = Math.max(256, Math.round(img.height * ratio));
      off.getContext("2d").drawImage(img, 0, 0, off.width, off.height);
      source = off;
    }

    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    const isPow2 = (n) => (n & (n - 1)) === 0;
    if (this._isWebGL2 || (isPow2(source.width) && isPow2(source.height))) {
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

  _fetchImage(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = url;
    });
  }

  async _ensureSpotTexture(spotId, previewUrl, fullUrl = null) {
    const gl = this._gl;
    if (!gl) return this._placeholderTex;

    let entry = this._texCache.get(spotId);
    if (!entry) {
      const tex = this._makePlaceholderTex();
      entry = { tex, isFull: false, previewLoaded: false, fullStarted: false, promise: null };
      this._texCache.set(spotId, entry);
      if (previewUrl) {
        entry.promise = this._fetchImage(previewUrl)
          .then((img) => {
            if (!this._destroyed) {
              this._uploadToTexture(img, entry.tex);
              entry.previewLoaded = true;
            }
            return entry.tex;
          })
          .catch(() => entry.tex);
      }
    }

    if (entry.promise) {
      await entry.promise;
    }

    if (fullUrl && !entry.fullStarted) {
      entry.fullStarted = true;
      this._fetchImage(fullUrl)
        .then((hi) => {
          if (!this._destroyed && this._texCache.has(spotId)) {
            this._uploadToTexture(hi, entry.tex);
            entry.isFull = true;
          }
        })
        .catch(() => {});
    }

    // LRU cap of 12 textures in VRAM
    if (this._texCache.size > 12) {
      for (const [k, v] of this._texCache) {
        if (k !== this.currSpotId && k !== spotId && v.tex !== this._currTex && v.tex !== this._nextTex) {
          gl.deleteTexture(v.tex);
          this._texCache.delete(k);
          break;
        }
      }
    }

    return entry.tex;
  }

  preloadSpot(spotId, previewUrl) {
    if (!spotId || !previewUrl || this._texCache.has(spotId)) return;
    this._ensureSpotTexture(spotId, previewUrl, null);
  }

  async setNode(spotId, { previewUrl, fullUrl, northOffsetDeg = 0 }) {
    const seq = ++this._loadSeq;
    this._anim = null;
    this.transT = 0;
    const tex = await this._ensureSpotTexture(spotId, previewUrl, fullUrl);
    if (this._destroyed || seq !== this._loadSeq) return;
    this.currSpotId = spotId;
    this.currNorthDeg = Number(northOffsetDeg) || 0;
    this._currTex = tex;
    this._nextTex = tex;
  }

  async walkToNode(spotId, { previewUrl, fullUrl, northOffsetDeg = 0, walkBearingDeg = 0, durationMs = 650 }) {
    const seq = ++this._loadSeq;
    const targetTex = await this._ensureSpotTexture(spotId, previewUrl, fullUrl);
    if (this._destroyed || seq !== this._loadSeq) return;

    const br = (Number(walkBearingDeg) * Math.PI) / 180.0;
    this.moveDir = [Math.sin(br), 0.0, Math.cos(br)];
    this._nextTex = targetTex;
    this.nextNorthDeg = Number(northOffsetDeg) || 0;
    this.transT = 0;

    return new Promise((resolve) => {
      this._anim = {
        startMs: performance.now(),
        durationMs: Math.max(250, durationMs),
        targetSpotId: spotId,
        targetTex,
        targetNorthDeg: this.nextNorthDeg,
        resolve,
      };
    });
  }

  setCurrentNorthOffset(deg) {
    this.currNorthDeg = ((Number(deg) || 0) % 360 + 360) % 360;
  }

  setCamera(worldYawDeg, pitchDeg, fovDeg = null) {
    this.worldYawDeg = wrapDeg360(worldYawDeg);
    this.pitchDeg = clamp(pitchDeg, -85, 85);
    if (fovDeg !== null) this.fovDeg = clamp(fovDeg, 30, 110);
  }

  /** Project a 3D world-space vector (X=East, Y=Down, Z=North) onto canvas CSS pixels. */
  projectWorldPointToScreen(wx, wy, wz) {
    const w = this.canvas.clientWidth || 1;
    const h = this.canvas.clientHeight || 1;
    const yawRad = (this.worldYawDeg * Math.PI) / 180.0;
    const pitchRad = (this.pitchDeg * Math.PI) / 180.0;
    const cy = Math.cos(yawRad), sy = Math.sin(yawRad);
    const cp = Math.cos(pitchRad), sp = Math.sin(pitchRad);

    const v1x = cy * wx - sy * wz;
    const v1y = wy;
    const v1z = sy * wx + cy * wz;

    const camX = v1x;
    const camY = cp * v1y + sp * v1z;
    const camZ = -sp * v1y + cp * v1z;

    if (camZ <= 0.1) {
      return { visible: false, x: 0, y: 0, depth: camZ };
    }

    const fovRad = (this.fovDeg * Math.PI) / 180.0;
    const tanHalfV = Math.tan(fovRad * 0.5);
    const aspect = w / Math.max(1, h);
    const tanHalfH = tanHalfV * aspect;

    const nx = (camX / camZ) / tanHalfH;
    const ny = (camY / camZ) / tanHalfV;
    const x = (nx * 0.5 + 0.5) * w;
    const y = (ny * 0.5 + 0.5) * h;

    return {
      visible: x >= -80 && x <= w + 80 && y >= -80 && y <= h + 80,
      x,
      y,
      depth: camZ,
    };
  }

  /** Unproject a canvas CSS coordinate into a world unit ray + compass bearing. */
  screenToWorldRay(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, rect.width);
    const h = Math.max(1, rect.height);
    const ndcX = ((clientX - rect.left) / w) * 2.0 - 1.0;
    const ndcY = 1.0 - ((clientY - rect.top) / h) * 2.0;

    const fovRad = (this.fovDeg * Math.PI) / 180.0;
    const tanHalfV = Math.tan(fovRad * 0.5);
    const tanHalfH = tanHalfV * (w / h);

    let cx = ndcX * tanHalfH;
    let cy_c = -ndcY * tanHalfV;
    let cz = 1.0;
    const norm = Math.hypot(cx, cy_c, cz);
    cx /= norm;
    cy_c /= norm;
    cz /= norm;

    const cp = Math.cos((this.pitchDeg * Math.PI) / 180.0);
    const sp = Math.sin((this.pitchDeg * Math.PI) / 180.0);
    const v1x = cx;
    const v1y = cp * cy_c - sp * cz;
    const v1z = sp * cy_c + cp * cz;

    const cyw = Math.cos((this.worldYawDeg * Math.PI) / 180.0);
    const syw = Math.sin((this.worldYawDeg * Math.PI) / 180.0);
    const wx = cyw * v1x + syw * v1z;
    const wy = v1y;
    const wz = -syw * v1x + cyw * v1z;

    const bearingDeg = wrapDeg360((Math.atan2(wx, wz) * 180.0) / Math.PI);
    const pitchDeg = (Math.asin(clamp(-wy, -1, 1)) * 180.0) / Math.PI;
    return { x: wx, y: wy, z: wz, bearingDeg, pitchDeg };
  }

  wasDraggedRecently() {
    return this._dragMoved;
  }

  _bindEvents() {
    const c = this.canvas;
    const activePtrs = new Map();

    c.addEventListener("pointerdown", (e) => {
      c.setPointerCapture?.(e.pointerId);
      activePtrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (activePtrs.size === 1) {
        this._dragging = true;
        this._dragMoved = false;
        this._lastPtrX = e.clientX;
        this._lastPtrY = e.clientY;
        this._velYaw = 0;
        this._velPitch = 0;
      } else if (activePtrs.size === 2) {
        const pts = [...activePtrs.values()];
        this._pinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      }
    });

    c.addEventListener("pointermove", (e) => {
      if (!activePtrs.has(e.pointerId)) return;
      activePtrs.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (activePtrs.size === 2) {
        const pts = [...activePtrs.values()];
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (this._pinchDist) {
          this.fovDeg = clamp(this.fovDeg * (this._pinchDist / Math.max(10, dist)), 30, 110);
        }
        this._pinchDist = dist;
        this._dragMoved = true;
        return;
      }

      if (!this._dragging) return;
      const dx = e.clientX - this._lastPtrX;
      const dy = e.clientY - this._lastPtrY;
      if (Math.hypot(dx, dy) > 2.5) this._dragMoved = true;
      this._lastPtrX = e.clientX;
      this._lastPtrY = e.clientY;

      const scale = this.fovDeg / Math.max(300, c.clientHeight || 600);
      this._velYaw = -dx * scale;
      this._velPitch = dy * scale;
      this.worldYawDeg = wrapDeg360(this.worldYawDeg + this._velYaw);
      this.pitchDeg = clamp(this.pitchDeg + this._velPitch, -85, 85);
    });

    const endPtr = (e) => {
      activePtrs.delete(e.pointerId);
      if (activePtrs.size < 2) this._pinchDist = null;
      if (activePtrs.size === 0) this._dragging = false;
    };
    c.addEventListener("pointerup", endPtr);
    c.addEventListener("pointercancel", endPtr);

    c.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.fovDeg = clamp(this.fovDeg + e.deltaY * 0.04, 30, 110);
      },
      { passive: false }
    );
  }

  _loop() {
    if (this._destroyed) return;

    if (this._anim) {
      const elapsed = performance.now() - this._anim.startMs;
      const t = clamp(elapsed / this._anim.durationMs, 0, 1);
      this.transT = t;
      if (t >= 1) {
        const done = this._anim;
        this._anim = null;
        this.currSpotId = done.targetSpotId;
        this._currTex = done.targetTex;
        this.currNorthDeg = done.targetNorthDeg;
        this._nextTex = done.targetTex;
        this.transT = 0;
        done.resolve();
      }
    }

    if (!this._dragging && (Math.abs(this._velYaw) > 0.01 || Math.abs(this._velPitch) > 0.01)) {
      this.worldYawDeg = wrapDeg360(this.worldYawDeg + this._velYaw);
      this.pitchDeg = clamp(this.pitchDeg + this._velPitch, -85, 85);
      this._velYaw *= 0.88;
      this._velPitch *= 0.88;
    }

    this._render();
    if (typeof this.onCameraChange === "function") {
      this.onCameraChange(this);
    }
    this._raf = requestAnimationFrame(this._loop);
  }

  _render() {
    const gl = this._gl;
    if (!gl || !this._prog) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    gl.viewport(0, 0, w, h);
    gl.useProgram(this._prog);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this._currTex || this._placeholderTex);
    gl.uniform1i(this._u.currTex, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this._nextTex || this._currTex || this._placeholderTex);
    gl.uniform1i(this._u.nextTex, 1);

    gl.uniform1f(this._u.currNorth, (this.currNorthDeg * Math.PI) / 180.0);
    gl.uniform1f(this._u.nextNorth, (this.nextNorthDeg * Math.PI) / 180.0);
    gl.uniform1f(this._u.worldYaw, (this.worldYawDeg * Math.PI) / 180.0);
    gl.uniform1f(this._u.pitch, (this.pitchDeg * Math.PI) / 180.0);
    gl.uniform1f(this._u.fov, (this.fovDeg * Math.PI) / 180.0);
    gl.uniform2f(this._u.res, w, h);
    gl.uniform1f(this._u.transT, this.transT);
    gl.uniform3f(this._u.moveDir, this.moveDir[0], this.moveDir[1], this.moveDir[2]);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  destroy() {
    this._destroyed = true;
    if (this._raf) cancelAnimationFrame(this._raf);
    if (this._gl) {
      for (const entry of this._texCache.values()) {
        this._gl.deleteTexture(entry.tex);
      }
      this._texCache.clear();
      if (this._placeholderTex) this._gl.deleteTexture(this._placeholderTex);
    }
  }
}
