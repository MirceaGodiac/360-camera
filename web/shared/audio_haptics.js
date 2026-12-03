/**
 * Tactile Web Audio synthesizer & haptic feedback for hands-free swivel-chair capture.
 */

export class AudioHaptics {
  constructor() {
    this.ctx = null;
    this.muted = false;
    this._lastTickMs = 0;
  }

  unlock() {
    if (!this.ctx && typeof window !== "undefined") {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) {
        this.ctx = new AC();
      }
    }
    if (this.ctx && this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
  }

  setMuted(muted) {
    this.muted = Boolean(muted);
  }

  _tone(freq, durationSec, type = "sine", gainVal = 0.12, delaySec = 0) {
    if (this.muted || !this.ctx) return;
    try {
      const t0 = this.ctx.currentTime + delaySec;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = type;
      osc.frequency.setValueAtTime(freq, t0);
      gain.gain.setValueAtTime(0.0001, t0);
      gain.gain.exponentialRampToValueAtTime(gainVal, t0 + 0.012);
      gain.gain.exponentialRampToValueAtTime(0.0001, t0 + durationSec);
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start(t0);
      osc.stop(t0 + durationSec + 0.02);
    } catch {
      // ignore audio lock errors
    }
  }

  vibrate(pattern) {
    if (this.muted) return;
    if (typeof navigator !== "undefined" && typeof navigator.vibrate === "function") {
      try {
        navigator.vibrate(pattern);
      } catch {
        // ignore
      }
    }
  }

  proximityTick(distDeg) {
    const now = performance.now();
    const interval = distDeg < 8 ? 160 : 320;
    if (now - this._lastTickMs < interval) return;
    this._lastTickMs = now;
    const freq = distDeg < 8 ? 720 : 520;
    this._tone(freq, 0.04, "triangle", 0.04);
  }

  lockStart() {
    this._tone(660, 0.08, "sine", 0.08);
    this.vibrate(15);
  }

  shutterSnap() {
    this._tone(980, 0.06, "triangle", 0.15, 0);
    this._tone(1320, 0.09, "sine", 0.12, 0.045);
    this.vibrate([25, 30, 35]);
  }

  ringComplete() {
    this._tone(523.25, 0.12, "sine", 0.12, 0);
    this._tone(659.25, 0.12, "sine", 0.12, 0.09);
    this._tone(783.99, 0.18, "sine", 0.14, 0.18);
    this.vibrate([40, 40, 60]);
  }

  allComplete() {
    this._tone(523.25, 0.14, "sine", 0.14, 0);
    this._tone(659.25, 0.14, "sine", 0.14, 0.10);
    this._tone(783.99, 0.14, "sine", 0.14, 0.20);
    this._tone(1046.5, 0.30, "sine", 0.16, 0.30);
    this.vibrate([60, 50, 60, 50, 120]);
  }
}
