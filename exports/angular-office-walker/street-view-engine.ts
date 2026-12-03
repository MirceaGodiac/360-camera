/**
 * Zero-dependency WebGL2 dual-texture 3D Google Street View renderer in strict TypeScript.
 * Works cleanly inside any Angular component or plain TypeScript app, with container-relative
 * coordinates, spherical dolly-morph transitions, mipmaps + anisotropic filtering, and clean disposal.
 */

import type {
  NodeLoadPayload,
  ProjectedScreenPoint,
  StreetViewEngineOptions,
  WalkerCameraState,
  WalkTransitionPayload,
  WorldRayHit,
} from './office-tour.models';

export function wrapDeg360(deg: number): number {
  const m = deg % 360;
  return m < 0 ? m + 360 : m;
}

export function angularDiffDeg(targetDeg: number, currentDeg: number): number {
  return ((targetDeg - currentDeg + 540) % 360) - 180;
}

export function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

export function compassLabel(deg: number): string {
  const dirs = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];
  const w = wrapDeg360(deg);
  const idx = Math.round(w / 45) % 8;
  return `${Math.round(w)}° ${dirs[idx]}`;
}

interface TextureCacheEntry {
  tex: WebGLTexture;
  isFull: boolean;
  previewLoaded: boolean;
  fullStarted: boolean;
  promise: Promise<WebGLTexture> | null;
}

interface ActiveTransition {
  startMs: number;
  durationMs: number;
  targetSpotId: string;
  targetTex: WebGLTexture;
  targetNorthDeg: number;
  resolve: () => void;
}

interface UniformLocations {
  currTex: WebGLUniformLocation | null;
  nextTex: WebGLUniformLocation | null;
  currNorth: WebGLUniformLocation | null;
  nextNorth: WebGLUniformLocation | null;
  worldYaw: WebGLUniformLocation | null;
  pitch: WebGLUniformLocation | null;
  fov: WebGLUniformLocation | null;
  res: WebGLUniformLocation | null;
  transT: WebGLUniformLocation | null;
  moveDir: WebGLUniformLocation | null;
}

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

  vec3 dirA = normalize(worldDir + uMoveDir * (0.48 * ease));
  vec3 dirB = normalize(worldDir - uMoveDir * (0.42 * (1.0 - ease)));
  vec3 colA = texture2D(uCurrTex, worldDirToNodeUv(dirA, uCurrNorth)).rgb;
  vec3 colB = texture2D(uNextTex, worldDirToNodeUv(dirB, uNextNorth)).rgb;
  float alpha = smoothstep(0.06, 0.94, ease);
  gl_FragColor = vec4(mix(colA, colB, alpha), 1.0);
}
`;

export class StreetViewEngine {
  readonly canvas: HTMLCanvasElement;
  worldYawDeg: number;
  pitchDeg: number;
  fovDeg: number;
  currSpotId: string | null = null;
  currNorthDeg = 0;

  private nextNorthDeg = 0;
  private transT = 0;
  private moveDir: [number, number, number] = [0, 0, 1];
  private onCameraChange: ((camera: WalkerCameraState) => void) | null;

  private velYaw = 0;
  private velPitch = 0;
  private dragging = false;
  private dragMoved = false;
  private lastPtrX = 0;
  private lastPtrY = 0;
  private pinchDist: number | null = null;
  private anim: ActiveTransition | null = null;
  private rafId: number | null = null;
  private destroyed = false;

  private gl: WebGLRenderingContext | WebGL2RenderingContext | null = null;
  private isWebGL2 = false;
  private anisoExt: EXT_texture_filter_anisotropic | null = null;
  private prog: WebGLProgram | null = null;
  private quadBuf: WebGLBuffer | null = null;
  private uniforms: UniformLocations | null = null;
  private placeholderTex: WebGLTexture | null = null;
  private currTex: WebGLTexture | null = null;
  private nextTex: WebGLTexture | null = null;
  private texCache = new Map<string, TextureCacheEntry>();
  private loadSeq = 0;

  private resizeObserver: ResizeObserver | null = null;
  private cleanupListeners: (() => void) | null = null;

  constructor(canvas: HTMLCanvasElement, options: StreetViewEngineOptions = {}) {
    this.canvas = canvas;
    this.worldYawDeg = wrapDeg360(options.worldYawDeg ?? 0);
    this.pitchDeg = clamp(options.pitchDeg ?? -4, -85, 85);
    this.fovDeg = clamp(options.fovDeg ?? 78, 30, 110);
    this.onCameraChange = options.onCameraChange ?? null;

    this.initGL();
    this.bindEvents();
    this.loop = this.loop.bind(this);
    this.rafId = requestAnimationFrame(this.loop);
  }

  private initGL(): void {
    const attrs: WebGLContextAttributes = {
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
    };
    let gl: WebGLRenderingContext | WebGL2RenderingContext | null = this.canvas.getContext(
      'webgl2',
      attrs,
    ) as WebGL2RenderingContext | null;
    this.isWebGL2 = Boolean(gl);
    if (!gl) {
      gl = (this.canvas.getContext('webgl', attrs) ||
        this.canvas.getContext('experimental-webgl', attrs)) as WebGLRenderingContext | null;
    }
    this.gl = gl;
    if (!gl) return;

    this.anisoExt =
      gl.getExtension('EXT_texture_filter_anisotropic') ||
      gl.getExtension('WEBKIT_EXT_texture_filter_anisotropic') ||
      gl.getExtension('MOZ_EXT_texture_filter_anisotropic');

    const compile = (type: number, src: string): WebGLShader | null => {
      const sh = gl.createShader(type);
      if (!sh) return null;
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      return sh;
    };

    const prog = gl.createProgram();
    const vs = compile(gl.VERTEX_SHADER, VERT_SRC);
    const fs = compile(gl.FRAGMENT_SHADER, FRAG_SRC);
    if (!prog || !vs || !fs) return;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    gl.useProgram(prog);
    this.prog = prog;

    const buf = gl.createBuffer();
    this.quadBuf = buf;
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const aPos = gl.getAttribLocation(prog, 'aPos');
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

    this.uniforms = {
      currTex: gl.getUniformLocation(prog, 'uCurrTex'),
      nextTex: gl.getUniformLocation(prog, 'uNextTex'),
      currNorth: gl.getUniformLocation(prog, 'uCurrNorth'),
      nextNorth: gl.getUniformLocation(prog, 'uNextNorth'),
      worldYaw: gl.getUniformLocation(prog, 'uWorldYaw'),
      pitch: gl.getUniformLocation(prog, 'uPitch'),
      fov: gl.getUniformLocation(prog, 'uFov'),
      res: gl.getUniformLocation(prog, 'uRes'),
      transT: gl.getUniformLocation(prog, 'uTransT'),
      moveDir: gl.getUniformLocation(prog, 'uMoveDir'),
    };

    this.placeholderTex = this.makePlaceholderTex();
    this.currTex = this.placeholderTex;
    this.nextTex = this.placeholderTex;
  }

  private makePlaceholderTex(): WebGLTexture | null {
    const gl = this.gl;
    if (!gl) return null;
    const tex = gl.createTexture();
    if (!tex) return null;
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
      new Uint8Array([11, 18, 30, 255]),
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return tex;
  }

  private uploadToTexture(img: HTMLImageElement, tex: WebGLTexture): void {
    const gl = this.gl;
    if (!gl) return;
    const maxDim = (gl.getParameter(gl.MAX_TEXTURE_SIZE) as number) || 4096;
    let source: HTMLImageElement | HTMLCanvasElement = img;
    if (img.width > maxDim || img.height > maxDim) {
      const ratio = Math.min(maxDim / img.width, maxDim / img.height);
      const off = document.createElement('canvas');
      off.width = Math.max(512, Math.round(img.width * ratio));
      off.height = Math.max(256, Math.round(img.height * ratio));
      const ctx = off.getContext('2d');
      ctx?.drawImage(img, 0, 0, off.width, off.height);
      source = off;
    }

    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    const isPow2 = (n: number): boolean => (n & (n - 1)) === 0;
    if (this.isWebGL2 || (isPow2(source.width) && isPow2(source.height))) {
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      if (this.anisoExt) {
        const maxAniso =
          (gl.getParameter(this.anisoExt.MAX_TEXTURE_MAX_ANISOTROPY_EXT) as number) || 4;
        gl.texParameterf(
          gl.TEXTURE_2D,
          this.anisoExt.TEXTURE_MAX_ANISOTROPY_EXT,
          Math.min(16, maxAniso),
        );
      }
    } else {
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    }
  }

  private fetchImage(url: string): Promise<HTMLImageElement> {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = url;
    });
  }

  private async ensureSpotTexture(
    spotId: string,
    previewUrl: string,
    fullUrl: string | null = null,
  ): Promise<WebGLTexture | null> {
    const gl = this.gl;
    if (!gl) return this.placeholderTex;

    let entry = this.texCache.get(spotId);
    if (!entry) {
      const tex = this.makePlaceholderTex();
      if (!tex) return this.placeholderTex;
      entry = { tex, isFull: false, previewLoaded: false, fullStarted: false, promise: null };
      this.texCache.set(spotId, entry);
      if (previewUrl) {
        entry.promise = this.fetchImage(previewUrl)
          .then((img) => {
            if (!this.destroyed && entry) {
              this.uploadToTexture(img, entry.tex);
              entry.previewLoaded = true;
            }
            return entry!.tex;
          })
          .catch(() => entry!.tex);
      }
    }

    if (entry.promise) {
      await entry.promise;
    }

    if (fullUrl && fullUrl !== previewUrl && !entry.fullStarted) {
      entry.fullStarted = true;
      this.fetchImage(fullUrl)
        .then((hi) => {
          if (!this.destroyed && this.texCache.has(spotId) && entry) {
            this.uploadToTexture(hi, entry.tex);
            entry.isFull = true;
          }
        })
        .catch(() => {});
    }

    if (this.texCache.size > 12) {
      for (const [k, v] of this.texCache) {
        if (k !== this.currSpotId && k !== spotId && v.tex !== this.currTex && v.tex !== this.nextTex) {
          gl.deleteTexture(v.tex);
          this.texCache.delete(k);
          break;
        }
      }
    }

    return entry.tex;
  }

  preloadSpot(spotId: string, previewUrl: string): void {
    if (!spotId || !previewUrl || this.texCache.has(spotId)) return;
    void this.ensureSpotTexture(spotId, previewUrl, null);
  }

  async setNode(spotId: string, payload: NodeLoadPayload): Promise<void> {
    const seq = ++this.loadSeq;
    this.anim = null;
    this.transT = 0;
    const tex = await this.ensureSpotTexture(
      spotId,
      payload.previewUrl,
      payload.fullUrl ?? null,
    );
    if (this.destroyed || seq !== this.loadSeq) return;
    this.currSpotId = spotId;
    this.currNorthDeg = Number(payload.northOffsetDeg ?? 0);
    this.currTex = tex;
    this.nextTex = tex;
  }

  async walkToNode(spotId: string, payload: WalkTransitionPayload): Promise<void> {
    const seq = ++this.loadSeq;
    const targetTex = await this.ensureSpotTexture(
      spotId,
      payload.previewUrl,
      payload.fullUrl ?? null,
    );
    if (this.destroyed || seq !== this.loadSeq || !targetTex) return;

    const br = (Number(payload.walkBearingDeg) * Math.PI) / 180;
    this.moveDir = [Math.sin(br), 0, Math.cos(br)];
    this.nextTex = targetTex;
    this.nextNorthDeg = Number(payload.northOffsetDeg ?? 0);
    this.transT = 0;

    return new Promise((resolve) => {
      this.anim = {
        startMs: performance.now(),
        durationMs: Math.max(250, payload.durationMs ?? 650),
        targetSpotId: spotId,
        targetTex,
        targetNorthDeg: this.nextNorthDeg,
        resolve,
      };
    });
  }

  setCurrentNorthOffset(deg: number): void {
    this.currNorthDeg = wrapDeg360(Number(deg) || 0);
  }

  setCamera(worldYawDeg: number, pitchDeg: number, fovDeg: number | null = null): void {
    this.worldYawDeg = wrapDeg360(worldYawDeg);
    this.pitchDeg = clamp(pitchDeg, -85, 85);
    if (fovDeg !== null) {
      this.fovDeg = clamp(fovDeg, 30, 110);
    }
  }

  getCameraState(): WalkerCameraState {
    return {
      spotId: this.currSpotId,
      worldYawDeg: this.worldYawDeg,
      pitchDeg: this.pitchDeg,
      fovDeg: this.fovDeg,
    };
  }

  /** Project a 3D world-space point (X=East, Y=Down, Z=North) to canvas-local CSS pixels. */
  projectWorldPointToScreen(wx: number, wy: number, wz: number): ProjectedScreenPoint {
    const w = this.canvas.clientWidth || 1;
    const h = this.canvas.clientHeight || 1;
    const yawRad = (this.worldYawDeg * Math.PI) / 180;
    const pitchRad = (this.pitchDeg * Math.PI) / 180;
    const cy = Math.cos(yawRad);
    const sy = Math.sin(yawRad);
    const cp = Math.cos(pitchRad);
    const sp = Math.sin(pitchRad);

    const v1x = cy * wx - sy * wz;
    const v1y = wy;
    const v1z = sy * wx + cy * wz;

    const camX = v1x;
    const camY = cp * v1y + sp * v1z;
    const camZ = -sp * v1y + cp * v1z;

    if (camZ <= 0.1) {
      return { visible: false, x: 0, y: 0, depth: camZ };
    }

    const fovRad = (this.fovDeg * Math.PI) / 180;
    const tanHalfV = Math.tan(fovRad * 0.5);
    const aspect = w / Math.max(1, h);
    const tanHalfH = tanHalfV * aspect;

    const nx = camX / camZ / tanHalfH;
    const ny = camY / camZ / tanHalfV;
    const x = (nx * 0.5 + 0.5) * w;
    const y = (ny * 0.5 + 0.5) * h;

    return {
      visible: x >= -80 && x <= w + 80 && y >= -80 && y <= h + 80,
      x,
      y,
      depth: camZ,
    };
  }

  /** Unproject a viewport client coordinate relative to this canvas into a world ray. */
  screenToWorldRay(clientX: number, clientY: number): WorldRayHit {
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, rect.width);
    const h = Math.max(1, rect.height);
    const ndcX = ((clientX - rect.left) / w) * 2 - 1;
    const ndcY = 1 - ((clientY - rect.top) / h) * 2;

    const fovRad = (this.fovDeg * Math.PI) / 180;
    const tanHalfV = Math.tan(fovRad * 0.5);
    const tanHalfH = tanHalfV * (w / h);

    let cx = ndcX * tanHalfH;
    let cyC = -ndcY * tanHalfV;
    let cz = 1;
    const norm = Math.hypot(cx, cyC, cz);
    cx /= norm;
    cyC /= norm;
    cz /= norm;

    const cp = Math.cos((this.pitchDeg * Math.PI) / 180);
    const sp = Math.sin((this.pitchDeg * Math.PI) / 180);
    const v1x = cx;
    const v1y = cp * cyC - sp * cz;
    const v1z = sp * cyC + cp * cz;

    const cyw = Math.cos((this.worldYawDeg * Math.PI) / 180);
    const syw = Math.sin((this.worldYawDeg * Math.PI) / 180);
    const wx = cyw * v1x + syw * v1z;
    const wy = v1y;
    const wz = -syw * v1x + cyw * v1z;

    const bearingDeg = wrapDeg360((Math.atan2(wx, wz) * 180) / Math.PI);
    const pitchDeg = (Math.asin(clamp(-wy, -1, 1)) * 180) / Math.PI;
    return { x: wx, y: wy, z: wz, bearingDeg, pitchDeg };
  }

  wasDraggedRecently(): boolean {
    return this.dragMoved;
  }

  private bindEvents(): void {
    const c = this.canvas;
    const activePtrs = new Map<number, { x: number; y: number }>();

    const onDown = (e: PointerEvent): void => {
      c.setPointerCapture?.(e.pointerId);
      activePtrs.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (activePtrs.size === 1) {
        this.dragging = true;
        this.dragMoved = false;
        this.lastPtrX = e.clientX;
        this.lastPtrY = e.clientY;
        this.velYaw = 0;
        this.velPitch = 0;
      } else if (activePtrs.size === 2) {
        const pts = [...activePtrs.values()];
        this.pinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      }
    };

    const onMove = (e: PointerEvent): void => {
      if (!activePtrs.has(e.pointerId)) return;
      activePtrs.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (activePtrs.size === 2) {
        const pts = [...activePtrs.values()];
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (this.pinchDist) {
          this.fovDeg = clamp(this.fovDeg * (this.pinchDist / Math.max(10, dist)), 30, 110);
        }
        this.pinchDist = dist;
        this.dragMoved = true;
        return;
      }

      if (!this.dragging) return;
      const dx = e.clientX - this.lastPtrX;
      const dy = e.clientY - this.lastPtrY;
      if (Math.hypot(dx, dy) > 2.5) this.dragMoved = true;
      this.lastPtrX = e.clientX;
      this.lastPtrY = e.clientY;

      const scale = this.fovDeg / Math.max(300, c.clientHeight || 600);
      this.velYaw = -dx * scale;
      this.velPitch = dy * scale;
      this.worldYawDeg = wrapDeg360(this.worldYawDeg + this.velYaw);
      this.pitchDeg = clamp(this.pitchDeg + this.velPitch, -85, 85);
    };

    const endPtr = (e: PointerEvent): void => {
      activePtrs.delete(e.pointerId);
      if (activePtrs.size < 2) this.pinchDist = null;
      if (activePtrs.size === 0) this.dragging = false;
    };

    const onWheel = (e: WheelEvent): void => {
      e.preventDefault();
      this.fovDeg = clamp(this.fovDeg + e.deltaY * 0.04, 30, 110);
    };

    c.addEventListener('pointerdown', onDown);
    c.addEventListener('pointermove', onMove);
    c.addEventListener('pointerup', endPtr);
    c.addEventListener('pointercancel', endPtr);
    c.addEventListener('wheel', onWheel, { passive: false });

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => {
        if (!this.destroyed) this.render();
      });
      this.resizeObserver.observe(c);
    }

    this.cleanupListeners = () => {
      c.removeEventListener('pointerdown', onDown);
      c.removeEventListener('pointermove', onMove);
      c.removeEventListener('pointerup', endPtr);
      c.removeEventListener('pointercancel', endPtr);
      c.removeEventListener('wheel', onWheel);
    };
  }

  private loop(): void {
    if (this.destroyed) return;

    if (this.anim) {
      const elapsed = performance.now() - this.anim.startMs;
      const t = clamp(elapsed / this.anim.durationMs, 0, 1);
      this.transT = t;
      if (t >= 1) {
        const done = this.anim;
        this.anim = null;
        this.currSpotId = done.targetSpotId;
        this.currTex = done.targetTex;
        this.currNorthDeg = done.targetNorthDeg;
        this.nextTex = done.targetTex;
        this.transT = 0;
        done.resolve();
      }
    }

    if (!this.dragging && (Math.abs(this.velYaw) > 0.01 || Math.abs(this.velPitch) > 0.01)) {
      this.worldYawDeg = wrapDeg360(this.worldYawDeg + this.velYaw);
      this.pitchDeg = clamp(this.pitchDeg + this.velPitch, -85, 85);
      this.velYaw *= 0.88;
      this.velPitch *= 0.88;
    }

    this.render();
    if (this.onCameraChange) {
      this.onCameraChange(this.getCameraState());
    }
    this.rafId = requestAnimationFrame(this.loop);
  }

  private render(): void {
    const gl = this.gl;
    const u = this.uniforms;
    if (!gl || !this.prog || !u) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }

    gl.viewport(0, 0, w, h);
    gl.useProgram(this.prog);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.currTex ?? this.placeholderTex);
    gl.uniform1i(u.currTex, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.nextTex ?? this.currTex ?? this.placeholderTex);
    gl.uniform1i(u.nextTex, 1);

    gl.uniform1f(u.currNorth, (this.currNorthDeg * Math.PI) / 180);
    gl.uniform1f(u.nextNorth, (this.nextNorthDeg * Math.PI) / 180);
    gl.uniform1f(u.worldYaw, (this.worldYawDeg * Math.PI) / 180);
    gl.uniform1f(u.pitch, (this.pitchDeg * Math.PI) / 180);
    gl.uniform1f(u.fov, (this.fovDeg * Math.PI) / 180);
    gl.uniform2f(u.res, w, h);
    gl.uniform1f(u.transT, this.transT);
    gl.uniform3f(u.moveDir, this.moveDir[0], this.moveDir[1], this.moveDir[2]);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  destroy(): void {
    this.destroyed = true;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.cleanupListeners?.();
    this.cleanupListeners = null;
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;

    if (this.gl) {
      for (const entry of this.texCache.values()) {
        this.gl.deleteTexture(entry.tex);
      }
      this.texCache.clear();
      if (this.placeholderTex) this.gl.deleteTexture(this.placeholderTex);
      if (this.quadBuf) this.gl.deleteBuffer(this.quadBuf);
      if (this.prog) this.gl.deleteProgram(this.prog);
    }
  }
}
