/**
 * Zero-gimbal-lock 3D phone orientation math & sensor tracker.
 *
 * Conventions match the Python stitcher exactly:
 *   - Yaw: degrees, positive = rotating clockwise / right when viewed from above
 *   - Pitch: degrees, positive = tilting camera up toward zenith (+90)
 *   - Roll: degrees, positive = clockwise horizon tilt (right edge down)
 */

const DEG2RAD = Math.PI / 180.0;
const RAD2DEG = 180.0 / Math.PI;

export function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

export function wrapDeg180(deg) {
  let d = ((deg + 180.0) % 360.0 + 360.0) % 360.0 - 180.0;
  return d === -180.0 ? 180.0 : d;
}

export function wrapDeg360(deg) {
  return ((deg % 360.0) + 360.0) % 360.0;
}

export function angularDiffDeg(targetDeg, currentDeg) {
  return wrapDeg180(targetDeg - currentDeg);
}

/**
 * Convert W3C DeviceOrientationEvent (alpha, beta, gamma) in degrees
 * to a 3x3 device-to-world ENU rotation matrix (row-major length-9 array).
 * Intrinsic Z (alpha) -> X' (beta) -> Y'' (gamma).
 */
export function eulerW3CToMatrix(alphaDeg, betaDeg, gammaDeg) {
  const a = (alphaDeg || 0) * DEG2RAD;
  const b = (betaDeg || 0) * DEG2RAD;
  const g = (gammaDeg || 0) * DEG2RAD;

  const cZ = Math.cos(a), sZ = Math.sin(a);
  const cX = Math.cos(b), sX = Math.sin(b);
  const cY = Math.cos(g), sY = Math.sin(g);

  // R = Rz(a) * Rx(b) * Ry(g)
  const m11 = cZ * cY - sZ * sX * sY;
  const m12 = -cX * sZ;
  const m13 = cY * sZ * sX + cZ * sY;

  const m21 = cY * sZ + cZ * sX * sY;
  const m22 = cZ * cX;
  const m23 = sZ * sY - cZ * cY * sX;

  const m31 = -cX * sY;
  const m32 = sX;
  const m33 = cX * cY;

  return [m11, m12, m13, m21, m22, m23, m31, m32, m33];
}

/**
 * Convert unit quaternion [qx, qy, qz, qw] to 3x3 row-major rotation matrix.
 */
export function quatToMatrix(qx, qy, qz, qw) {
  const norm = Math.hypot(qx, qy, qz, qw) || 1.0;
  const x = qx / norm;
  const y = qy / norm;
  const z = qz / norm;
  const w = qw / norm;

  const xx = x * x, yy = y * y, zz = z * z;
  const xy = x * y, xz = x * z, yz = y * z;
  const xw = x * w, yw = y * w, zw = z * w;

  return [
    1 - 2 * (yy + zz), 2 * (xy - zw), 2 * (xz + yw),
    2 * (xy + zw), 1 - 2 * (xx + zz), 2 * (yz - xw),
    2 * (xz - yw), 2 * (yz + xw), 1 - 2 * (xx + yy),
  ];
}

function mulMatVec(m, v) {
  return [
    m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
    m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  ];
}

/**
 * Extract camera { yaw, pitch, roll } in degrees from device-to-world matrix M
 * and current screen rotation angle (0, 90, 180, 270), completely free of Euler gimbal lock
 * across upright portrait/landscape transitions.
 */
export function extractCameraYPR(rotMatrix, screenAngleDeg = 0, fallbackYawDeg = 0) {
  const sa = ((screenAngleDeg || 0) * Math.PI) / 180.0;
  const cs = Math.cos(sa);
  const ss = Math.sin(sa);

  // Rear camera basis in device frame: forward = -Z, screen-right, screen-up
  const fd = [0, 0, -1];
  const rd = [cs, -ss, 0];
  const ud = [ss, cs, 0];

  const fw = mulMatVec(rotMatrix, fd); // ENU: [East, North, Up]
  const rw = mulMatVec(rotMatrix, rd);
  const uw = mulMatVec(rotMatrix, ud);

  const pitch = Math.asin(clamp(fw[2], -1.0, 1.0)) * RAD2DEG;
  const horizLen = Math.hypot(fw[0], fw[1]);

  let yaw;
  if (horizLen > 0.08) {
    yaw = Math.atan2(fw[0], fw[1]) * RAD2DEG;
  } else {
    // Near zenith or nadir pole: infer heading from up/down vector so yaw stays continuous
    const refVec = fw[2] > 0 ? [-uw[0], -uw[1]] : [uw[0], uw[1]];
    if (Math.hypot(refVec[0], refVec[1]) > 0.15) {
      yaw = Math.atan2(refVec[0], refVec[1]) * RAD2DEG;
    } else {
      yaw = fallbackYawDeg;
    }
  }

  const roll = Math.atan2(-rw[2], uw[2]) * RAD2DEG;
  return {
    yaw: wrapDeg360(yaw),
    pitch,
    roll,
  };
}

/**
 * Exact 3D angular distance (great-circle angle) between two spherical directions.
 */
export function sphericalAngularDistanceDeg(yaw1, pitch1, yaw2, pitch2) {
  const y1 = yaw1 * DEG2RAD, p1 = pitch1 * DEG2RAD;
  const y2 = yaw2 * DEG2RAD, p2 = pitch2 * DEG2RAD;
  const dot =
    Math.sin(p1) * Math.sin(p2) +
    Math.cos(p1) * Math.cos(p2) * Math.cos(y1 - y2);
  return Math.acos(clamp(dot, -1.0, 1.0)) * RAD2DEG;
}

/**
 * Project a spherical target (targetYaw, targetPitch) into 2D camera viewfinder pixels
 * using the exact stitcher coordinate matrices: R = Ry(yaw) @ Rx(pitch) @ Rz(roll).
 */
export function projectTargetToScreen(
  camYawDeg,
  camPitchDeg,
  camRollDeg,
  targetYawDeg,
  targetPitchDeg,
  fovHDeg,
  fovVDeg,
  viewW,
  viewH
) {
  const ty = targetYawDeg * DEG2RAD;
  const tp = targetPitchDeg * DEG2RAD;
  const tw = [
    Math.cos(tp) * Math.sin(ty),
    -Math.sin(tp),
    Math.cos(tp) * Math.cos(ty),
  ];

  // Camera-to-world R = Ry(cy) @ Rx(cp) @ Rz(cr); world-to-cam is R^T = Rz(-cr) @ Rx(-cp) @ Ry(-cy)
  const cy = camYawDeg * DEG2RAD, cp = camPitchDeg * DEG2RAD, cr = camRollDeg * DEG2RAD;

  // 1. Ry(-cy) * tw
  const c1 = Math.cos(cy), s1 = Math.sin(cy);
  const x1 = c1 * tw[0] - s1 * tw[2];
  const y1 = tw[1];
  const z1 = s1 * tw[0] + c1 * tw[2];

  // 2. Rx(-cp) * v1
  const c2 = Math.cos(cp), s2 = Math.sin(cp);
  const x2 = x1;
  const y2 = c2 * y1 + s2 * z1;
  const z2 = -s2 * y1 + c2 * z1;

  // 3. Rz(-cr) * v2
  const c3 = Math.cos(cr), s3 = Math.sin(cr);
  const xc = c3 * x2 + s3 * y2;
  const yc = -s3 * x2 + c3 * y2;
  const zc = z2;

  const fx = (0.5 * viewW) / Math.tan((fovHDeg * 0.5) * DEG2RAD);
  const fy = (0.5 * viewH) / Math.tan((fovVDeg * 0.5) * DEG2RAD);
  const angularDistDeg = Math.acos(clamp(zc, -1.0, 1.0)) * RAD2DEG;
  const offscreenAngleRad = Math.atan2(yc, xc);

  if (zc <= 0.08) {
    return {
      visible: false,
      x: viewW * 0.5 + Math.cos(offscreenAngleRad) * viewW,
      y: viewH * 0.5 + Math.sin(offscreenAngleRad) * viewH,
      offscreenAngleRad,
      angularDistDeg,
    };
  }

  const x = viewW * 0.5 + fx * (xc / zc);
  const y = viewH * 0.5 + fy * (yc / zc);
  const inBounds = x >= -40 && x <= viewW + 40 && y >= -40 && y <= viewH + 40;
  return {
    visible: inBounds,
    x,
    y,
    offscreenAngleRad,
    angularDistDeg,
  };
}

/**
 * Live sensor manager supporting RelativeOrientationSensor, DeviceOrientationEvent,
 * DeviceMotionEvent angular-speed tracking, yaw zero-anchoring, and desktop simulation.
 */
export class OrientationTracker {
  constructor(onPose) {
    this.onPose = onPose;
    this.rawYaw = 0;
    this.yawOffset = 0;
    this.hasZeroed = false;

    this.yaw = 0;
    this.pitch = 0;
    this.roll = 0;
    this.angularSpeed = 0;
    this.source = "none";
    this.hasSensorData = false;
    this.simulated = false;

    this._lastUpdateMs = 0;
    this._lastGyroMotionMs = 0;
    this._lastRawPose = null;
    this._relSensor = null;
    this._boundOrient = this._handleDeviceOrientation.bind(this);
    this._boundMotion = this._handleDeviceMotion.bind(this);
  }

  async requestPermissions() {
    const results = { orientation: "granted", motion: "granted" };
    if (
      typeof DeviceOrientationEvent !== "undefined" &&
      typeof DeviceOrientationEvent.requestPermission === "function"
    ) {
      try {
        results.orientation = await DeviceOrientationEvent.requestPermission();
      } catch {
        results.orientation = "denied";
      }
    }
    if (
      typeof DeviceMotionEvent !== "undefined" &&
      typeof DeviceMotionEvent.requestPermission === "function"
    ) {
      try {
        results.motion = await DeviceMotionEvent.requestPermission();
      } catch {
        results.motion = "denied";
      }
    }
    return results;
  }

  start() {
    // Prefer RelativeOrientationSensor (gyro + accel fusion without compass glitches from swivel chairs)
    if (typeof window !== "undefined" && "RelativeOrientationSensor" in window) {
      try {
        const sensor = new window.RelativeOrientationSensor({
          frequency: 60,
          referenceFrame: "device",
        });
        sensor.addEventListener("reading", () => {
          if (this.simulated || !sensor.quaternion) return;
          const [qx, qy, qz, qw] = sensor.quaternion;
          const mat = quatToMatrix(qx, qy, qz, qw);
          this._ingestMatrix(mat, "relative-sensor");
        });
        sensor.addEventListener("error", () => {
          // Silently fall back to DeviceOrientationEvent below
        });
        sensor.start();
        this._relSensor = sensor;
      } catch {
        this._relSensor = null;
      }
    }

    if (typeof window !== "undefined") {
      window.addEventListener("deviceorientation", this._boundOrient, true);
      window.addEventListener("devicemotion", this._boundMotion, true);
    }
  }

  stop() {
    if (this._relSensor) {
      try {
        this._relSensor.stop();
      } catch {
        // ignore
      }
      this._relSensor = null;
    }
    if (typeof window !== "undefined") {
      window.removeEventListener("deviceorientation", this._boundOrient, true);
      window.removeEventListener("devicemotion", this._boundMotion, true);
    }
  }

  zeroYaw(targetYawDeg = 0) {
    this.yawOffset = wrapDeg180(this.rawYaw - targetYawDeg);
    this.hasZeroed = true;
    this.yaw = wrapDeg360(this.rawYaw - this.yawOffset);
    this._emit();
  }

  setSimulatedPose(yaw, pitch, roll = 0) {
    this.simulated = true;
    this.source = "simulator";
    this.hasSensorData = true;
    this.yaw = wrapDeg360(yaw);
    this.pitch = clamp(pitch, -89.9, 89.9);
    this.roll = clamp(roll, -180, 180);
    this.angularSpeed = 0.0;
    this._emit();
  }

  _getScreenAngle() {
    if (typeof window === "undefined") return 0;
    if (window.screen && window.screen.orientation && typeof window.screen.orientation.angle === "number") {
      return window.screen.orientation.angle;
    }
    return typeof window.orientation === "number" ? window.orientation : 0;
  }

  _handleDeviceOrientation(ev) {
    if (this.simulated) return;
    // Ignore DeviceOrientation if RelativeOrientationSensor already delivered fresh readings
    if (this.source === "relative-sensor" && performance.now() - this._lastUpdateMs < 250) {
      return;
    }
    if (ev.alpha === null || ev.beta === null || ev.gamma === null) return;
    const mat = eulerW3CToMatrix(ev.alpha, ev.beta, ev.gamma);
    this._ingestMatrix(mat, "device-orientation");
  }

  _handleDeviceMotion(ev) {
    if (this.simulated) return;
    const rr = ev.rotationRate;
    if (!rr) return;
    const a = rr.alpha || 0;
    const b = rr.beta || 0;
    const g = rr.gamma || 0;
    // Browsers report deg/s (Chrome/Android & Safari)
    const speed = Math.hypot(a, b, g);
    this.angularSpeed = 0.45 * speed + 0.55 * this.angularSpeed;
    this._lastGyroMotionMs = performance.now();
  }

  _ingestMatrix(mat, sourceName) {
    const now = performance.now();
    const angle = this._getScreenAngle();
    const raw = extractCameraYPR(mat, angle, this.rawYaw);

    if (!this.hasSensorData) {
      this.rawYaw = raw.yaw;
      this.yawOffset = raw.yaw; // Auto-zero at initial facing angle
      this.hasZeroed = true;
      this.pitch = raw.pitch;
      this.roll = raw.roll;
      this.hasSensorData = true;
    } else {
      // Smooth shortest-arc low-pass filter to remove micro sensor jitter
      const alpha = 0.42;
      const dYaw = angularDiffDeg(raw.yaw, this.rawYaw);
      const prevYaw = this.rawYaw;
      const prevPitch = this.pitch;

      this.rawYaw = wrapDeg360(this.rawYaw + alpha * dYaw);
      this.pitch = this.pitch + alpha * (raw.pitch - this.pitch);
      this.roll = this.roll + alpha * angularDiffDeg(raw.roll, this.roll);

      // Finite-difference fallback angular speed if DeviceMotion rotationRate isn't firing
      if (now - this._lastGyroMotionMs > 300 && this._lastUpdateMs > 0) {
        const dt = Math.max(0.008, (now - this._lastUpdateMs) / 1000.0);
        const instSpeed = Math.hypot(
          angularDiffDeg(raw.yaw, prevYaw),
          raw.pitch - prevPitch
        ) / dt;
        this.angularSpeed = 0.35 * instSpeed + 0.65 * this.angularSpeed;
      }
    }

    this.source = sourceName;
    this._lastUpdateMs = now;
    this.yaw = wrapDeg360(this.rawYaw - this.yawOffset);
    this._emit();
  }

  _emit() {
    if (this.onPose) {
      this.onPose({
        yaw: this.yaw,
        pitch: this.pitch,
        roll: this.roll,
        angularSpeed: this.angularSpeed,
        source: this.source,
        hasSensorData: this.hasSensorData,
      });
    }
  }
}
