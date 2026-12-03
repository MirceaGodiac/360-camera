import { AudioHaptics } from "/shared/audio_haptics.js";
import { renderOfficeFloorplanSvg } from "/shared/floorplan.js";
import {
  OrientationTracker,
  angularDiffDeg,
  clamp,
  projectTargetToScreen,
  sphericalAngularDistanceDeg,
  wrapDeg360,
} from "/shared/orientation.js";
import { SphereViewer360 } from "/shared/viewer360.js";

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js").catch(() => {});
}

const $ = (id) => document.getElementById(id);

const screens = {
  setup: $("setupScreen"),
  capture: $("captureScreen"),
  stitch: $("stitchScreen"),
  viewer: $("viewerScreen"),
};

function showScreen(name) {
  Object.entries(screens).forEach(([k, el]) => {
    el.classList.toggle("active", k === name);
  });
}

const state = {
  plans: {},
  selectedPlanId: "swivel_16",
  captureMode: "tour", // "tour" | "single"
  tourId: null,
  tourManifest: null,
  selectedSpotId: null,
  session: null,
  targets: [],
  capturedTargets: new Set(),
  capturedShots: [], // { shotId, targetIndex, yaw, pitch, roll, dataUrl }
  spinDirection: 0, // 0 = auto-detect, +1 = CW right, -1 = CCW left
  activeTargetIndex: 0,
  fovH: 64,
  fovV: 82,
  pose: { yaw: 0, pitch: 0, roll: 0, angularSpeed: 0, source: "none", hasSensorData: false },
  lockStartedAt: null,
  isCapturing: false,
  lastAutoSnapAt: 0,
  exposureLocked: false,
  showGhost: true,
  stream: null,
  videoTrack: null,
  imageCapture: null,
  ws: null,
  wakeLock: null,
  uploadQueue: [],
  uploading: false,
  uploadedCount: 0,
  viewer: null,
  magicWindow: false,
};

const audio = new AudioHaptics();
let tracker = null;
let lastTelemetryMs = 0;

// --- Load system plans, office tour manifest & optional existing session ---
async function initSetup() {
  const res = await fetch("/api/system");
  const sys = await res.json();
  state.plans = sys.plans || {};

  const params = new URLSearchParams(window.location.search);
  const sid = params.get("session");
  const reqTourId = params.get("tour") || sys.default_tour_id || "office_4_aisles_main";
  const reqSpotId = params.get("spot");

  await loadTourManifest(reqTourId, reqSpotId);

  if (sid) {
    try {
      const sRes = await fetch(`/api/sessions/${encodeURIComponent(sid)}`);
      if (sRes.ok) {
        const s = await sRes.json();
        state.session = s;
        state.selectedPlanId = s.plan_id || "swivel_16";
        $("sessionTitle").value = s.title;
        if (s.tour_id && s.spot_id) {
          await loadTourManifest(s.tour_id, s.spot_id);
          setCaptureMode("tour");
        } else {
          setCaptureMode("single");
        }
        renderPlanOptions();
        return;
      }
    } catch {
      // ignore
    }
  }

  if (state.tourManifest) {
    setCaptureMode("tour");
  } else {
    state.selectedPlanId = "swivel_12";
    setCaptureMode("single");
  }
  renderPlanOptions();
}

async function loadTourManifest(tourId, preferredSpotId = null) {
  if (!tourId) return null;
  try {
    const r = await fetch(`/api/tours/${encodeURIComponent(tourId)}`);
    if (!r.ok) return null;
    const manifest = await r.json();
    state.tourId = manifest.tour_id;
    state.tourManifest = manifest;
    const nodes = manifest.nodes || [];
    if (preferredSpotId && nodes.some((n) => n.spot_id === preferredSpotId)) {
      state.selectedSpotId = preferredSpotId;
    } else if (!state.selectedSpotId || !nodes.some((n) => n.spot_id === state.selectedSpotId)) {
      state.selectedSpotId =
        (manifest.summary && manifest.summary.next_recommended_spot_id) ||
        (nodes[0] && nodes[0].spot_id) ||
        null;
    }
    renderTourSetupUI();
    return manifest;
  } catch {
    return null;
  }
}

function setCaptureMode(mode) {
  if (mode === "tour" && !state.tourManifest) mode = "single";
  state.captureMode = mode;
  const isTour = mode === "tour";
  $("modeTourBtn").classList.toggle("active", isTour);
  $("modeSingleBtn").classList.toggle("active", !isTour);
  $("tourSetupPanel").style.display = isTour ? "block" : "none";
  $("singleSetupPanel").style.display = isTour ? "none" : "block";
  if (isTour && state.plans.swivel_16) {
    state.selectedPlanId = "swivel_16";
  }
  renderTourSetupUI();
  renderPlanOptions();
}

function getSelectedTourNode() {
  if (!state.tourManifest || !state.selectedSpotId) return null;
  return (state.tourManifest.nodes || []).find((n) => n.spot_id === state.selectedSpotId) || null;
}

function renderTourSetupUI() {
  const m = state.tourManifest;
  if (!m) return;
  const summary = m.summary || {};
  if (!summary.next_recommended_spot_id && (summary.captured_spots || 0) >= (summary.total_spots || 1)) {
    $("tourSpotProgressPill").textContent = `🎉 All ${summary.total_spots}/${summary.total_spots} captured!`;
  } else {
    $("tourSpotProgressPill").textContent = `${summary.captured_spots || 0} / ${summary.total_spots || 0} captured`;
  }

  renderOfficeFloorplanSvg($("mobileFloorplanWrap"), m, {
    selectedSpotId: state.selectedSpotId,
    compact: true,
    onSelectSpot: (spotId) => {
      state.selectedSpotId = spotId;
      state.session = null;
      renderTourSetupUI();
    },
  });

  const node = getSelectedTourNode();
  if (!node) return;
  $("mobileSpotCode").textContent = node.code;
  const statusLabels = {
    pending: "Ready to Capture",
    capturing: `In Progress (${node.shot_count} shots)`,
    captured: `Captured (${node.shot_count} shots)`,
    stitching: "Stitching on Laptop...",
    stitched: "360° Complete ✓",
    failed: "Needs Re-Capture / Re-Stitch",
  };
  $("mobileSpotStatus").textContent = statusLabels[node.status] || node.status;
  $("mobileSpotInstr").textContent = node.instructions || "";
  const off = (node.nearby_offices || []).length ? `Covers Offices: ${node.nearby_offices.join(", ")}` : "Hallway Junction Node";
  $("mobileSpotOffices").textContent = off;
  $("mobileSpotLabel").value = node.label || "";
  $("mobileSpotNotes").value = node.notes || "";
  if (state.captureMode === "tour") {
    $("startCaptureBtn").textContent = `Start 360° at ${node.code}`;
  } else {
    $("startCaptureBtn").textContent = "Start 360° Camera & Gyro";
  }
}

async function saveMobileSpotChanges(silent = false) {
  const node = getSelectedTourNode();
  if (!node || !state.tourId) return;
  const label = $("mobileSpotLabel").value.trim();
  const notes = $("mobileSpotNotes").value;
  const resp = await fetch(`/api/tours/${encodeURIComponent(state.tourId)}/spots/${encodeURIComponent(node.spot_id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ label: label || node.label, notes }),
  });
  if (resp.ok) {
    state.tourManifest = await resp.json();
    renderTourSetupUI();
    if (!silent) {
      $("saveMobileSpotBtn").textContent = "Saved ✓";
      setTimeout(() => ($("saveMobileSpotBtn").textContent = "Save"), 1200);
    }
  }
}

function renderPlanOptions() {
  const container = $("planList");
  container.innerHTML = "";
  Object.values(state.plans).forEach((plan) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "plan-opt" + (plan.id === state.selectedPlanId ? " selected" : "");
    btn.innerHTML = `<strong>${plan.name}</strong><span>${plan.description}</span>`;
    btn.onclick = () => {
      state.selectedPlanId = plan.id;
      renderPlanOptions();
    };
    container.appendChild(btn);
  });
}

// --- Camera & Sensor Startup ---
async function startSessionAndCamera() {
  const isTour = state.captureMode === "tour" && state.tourId && state.selectedSpotId;
  let forceNewSpotSession = false;
  if (isTour) {
    const existingNode = getSelectedTourNode();
    if (existingNode && ["captured", "stitching", "stitched"].includes(existingNode.status)) {
      const ok = window.confirm(
        `${existingNode.code} already has ${existingNode.shot_count || 0} shots (${existingNode.status}). Re-shoot this spot from scratch?`
      );
      if (!ok) return;
      forceNewSpotSession = true;
    }
  }

  audio.unlock();

  // Request Screen Wake Lock if supported
  if ("wakeLock" in navigator) {
    try {
      state.wakeLock = await navigator.wakeLock.request("screen");
    } catch {
      // ignore
    }
  }

  tracker = new OrientationTracker((pose) => {
    state.pose = pose;
    if (pose.hasSensorData && !tracker.simulated) {
      $("simBar").classList.remove("visible");
      $("simToggleBtn").classList.remove("active");
    }
    if (state.magicWindow && state.viewer) {
      state.viewer.setPose(pose.yaw, pose.pitch);
    }
    maybeSendTelemetry();
  });

  await tracker.requestPermissions();
  tracker.start();

  // Create / bind session on server
  if (isTour) {
    await saveMobileSpotChanges(true);
    const resp = await fetch(
      `/api/tours/${encodeURIComponent(state.tourId)}/spots/${encodeURIComponent(state.selectedSpotId)}/start-session`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ plan_id: state.selectedPlanId, force_new: forceNewSpotSession }),
      }
    );
    const data = await resp.json();
    state.session = data.session;
    if (data.manifest) {
      state.tourManifest = data.manifest;
    }
  } else if (!state.session || state.session.plan_id !== state.selectedPlanId) {
    const title = $("sessionTitle").value.trim() || "Swivel 360° Spin";
    const resp = await fetch("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, plan_id: state.selectedPlanId }),
    });
    state.session = await resp.json();
  }

  const activeNode = isTour ? getSelectedTourNode() : null;
  if (activeNode) {
    $("captureSpotPill").textContent = `📍 ${activeNode.code}`;
    $("captureSpotPill").style.display = "inline-flex";
    $("mapPeekBtn").style.display = "inline-block";
    $("finishSpotNextBtn").style.display = "inline-flex";
    $("stitchNowBtn").classList.remove("btn-primary");
  } else {
    $("captureSpotPill").style.display = "none";
    $("mapPeekBtn").style.display = "none";
    $("finishSpotNextBtn").style.display = "none";
    $("stitchNowBtn").classList.add("btn-primary");
  }

  const plan = state.plans[state.selectedPlanId] || Object.values(state.plans)[0];
  state.targets = (plan && plan.targets) || [];
  state.capturedTargets.clear();
  state.capturedShots = [];
  state.spinDirection = 0;
  state.activeTargetIndex = 0;
  state.uploadedCount = state.session.shots ? state.session.shots.length : 0;

  connectWebSocket(state.session.id);

  try {
    await openCameraStream();
  } catch (err) {
    alert(
      "Could not access camera: " +
        err.message +
        "\n\nTip: On Wi-Fi, open the https:// URL (not http://) and accept the local certificate, or connect via USB ADB."
    );
    return;
  }

  showScreen("capture");
  updateShotCounterUI();
  updateDirectionHUD();

  // If no gyro data arrives within 2s (e.g. testing on a laptop), show simulation sliders
  setTimeout(() => {
    if (screens.capture.classList.contains("active") && !state.pose.hasSensorData) {
      $("simBar").classList.add("visible");
      $("simToggleBtn").classList.add("active");
      tracker.setSimulatedPose(0, 0, 0);
    }
  }, 2200);

  requestAnimationFrame(hudLoop);
}

async function openCameraStream(deviceId = null) {
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
  }
  const constraints = {
    audio: false,
    video: deviceId
      ? { deviceId: { exact: deviceId }, width: { ideal: 2560 }, height: { ideal: 1440 } }
      : { facingMode: { ideal: "environment" }, width: { ideal: 2560 }, height: { ideal: 1440 } },
  };
  const stream = await navigator.mediaDevices.getUserMedia(constraints);
  state.stream = stream;
  const video = $("camVideo");
  video.srcObject = stream;
  await video.play();

  const track = stream.getVideoTracks()[0];
  state.videoTrack = track;
  state.imageCapture = typeof window.ImageCapture === "function" ? new window.ImageCapture(track) : null;

  await populateLensSelector();
  updateFovFromVideo();
}

async function populateLensSelector() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === "videoinput");
    const backCams = cams.filter((c) => /back|rear|environment|wide|ultra|0/i.test(c.label));
    const list = backCams.length >= 2 ? backCams : cams;
    const sel = $("lensSelect");
    if (list.length > 1) {
      sel.innerHTML = "";
      list.forEach((cam, idx) => {
        const opt = document.createElement("option");
        opt.value = cam.deviceId;
        opt.textContent = cam.label ? cam.label.slice(0, 18) : `Cam ${idx + 1}`;
        if (state.videoTrack && state.videoTrack.getSettings().deviceId === cam.deviceId) {
          opt.selected = true;
        }
        sel.appendChild(opt);
      });
      sel.style.display = "inline-block";
    } else {
      sel.style.display = "none";
    }
  } catch {
    // ignore
  }
}

function updateFovFromVideo() {
  const v = $("camVideo");
  const vw = v.videoWidth || 1080;
  const vh = v.videoHeight || 1920;
  // Estimate realistic portrait/landscape FOV for screen AR projection
  if (vh >= vw) {
    state.fovH = 62;
    state.fovV = (Math.atan(Math.tan((state.fovH * Math.PI) / 360) * (vh / vw)) * 360) / Math.PI;
  } else {
    state.fovH = 74;
    state.fovV = (Math.atan(Math.tan((state.fovH * Math.PI) / 360) * (vh / vw)) * 360) / Math.PI;
  }
}

async function toggleExposureLock() {
  if (!state.videoTrack || typeof state.videoTrack.getCapabilities !== "function") return;
  const caps = state.videoTrack.getCapabilities();
  const nextLock = !state.exposureLocked;
  const adv = {};
  if (caps.exposureMode) {
    if (nextLock && caps.exposureMode.includes("manual")) adv.exposureMode = "manual";
    else if (!nextLock && caps.exposureMode.includes("continuous")) adv.exposureMode = "continuous";
  }
  if (caps.whiteBalanceMode) {
    if (nextLock && caps.whiteBalanceMode.includes("manual")) adv.whiteBalanceMode = "manual";
    else if (!nextLock && caps.whiteBalanceMode.includes("continuous")) adv.whiteBalanceMode = "continuous";
  }
  if (caps.focusMode) {
    if (nextLock && caps.focusMode.includes("manual")) adv.focusMode = "manual";
    else if (!nextLock && caps.focusMode.includes("continuous")) adv.focusMode = "continuous";
  }
  try {
    await state.videoTrack.applyConstraints({ advanced: [adv] });
    state.exposureLocked = nextLock;
    $("lockExposureBtn").classList.toggle("active", nextLock);
  } catch {
    // Some Android drivers reject manual exposure lock gracefully
  }
}

// --- Target Choosing & Auto-Shutter Gate ---
function pickNextTargetIndex() {
  const remaining = state.targets.filter((t) => !state.capturedTargets.has(t.index));
  if (remaining.length === 0) return -1;

  // Finish lowest uncaptured ring first (e.g., Horizon Ring 0 -> Up Ring 1 -> Down Ring 2 -> Caps)
  const minRing = Math.min(...remaining.map((t) => t.ring));
  const ringTargets = remaining.filter((t) => t.ring === minRing);

  // If user already started spinning CW (+1) or CCW (-1) in this ring, follow their direction!
  if (state.spinDirection !== 0 && ringTargets.length > 1) {
    let best = ringTargets[0];
    let bestScore = Infinity;
    for (const t of ringTargets) {
      let delta = angularDiffDeg(t.yaw, state.pose.yaw);
      // Convert to forward step along spinDirection in [0, 360)
      let step = state.spinDirection > 0 ? (delta + 360) % 360 : (-delta + 360) % 360;
      if (step > 335) step -= 360; // slight overshoot allowed
      const score = Math.abs(step);
      if (score < bestScore) {
        bestScore = score;
        best = t;
      }
    }
    return best.index;
  }

  // Otherwise pick angularly nearest target in the active ring
  let best = ringTargets[0];
  let bestDist = Infinity;
  for (const t of ringTargets) {
    const d = sphericalAngularDistanceDeg(state.pose.yaw, state.pose.pitch, t.yaw, t.pitch);
    if (d < bestDist) {
      bestDist = d;
      best = t;
    }
  }
  return best.index;
}

function updateSpinDirection() {
  if (state.capturedShots.length === 1 && state.spinDirection === 0) {
    const d = angularDiffDeg(state.pose.yaw, state.capturedShots[0].yaw);
    if (Math.abs(d) > 8) {
      state.spinDirection = d > 0 ? 1 : -1;
    }
  }
}

function getAlignmentMetrics(target) {
  if (!target) return null;
  const yawErr = angularDiffDeg(target.yaw, state.pose.yaw);
  const pitchErr = target.pitch - state.pose.pitch;
  const angDist = sphericalAngularDistanceDeg(
    state.pose.yaw,
    state.pose.pitch,
    target.yaw,
    target.pitch
  );
  // Near zenith/nadir (+/- 88 deg), yaw tolerance widens naturally
  const polarFactor = Math.abs(target.pitch) > 75 ? 4.0 : 1.0;
  const aligned =
    Math.abs(yawErr) <= 4.0 * polarFactor &&
    Math.abs(pitchErr) <= 5.5 &&
    Math.abs(state.pose.roll) <= 10.0;
  const steady = state.pose.angularSpeed <= 4.8;
  return { yawErr, pitchErr, angDist, aligned, steady };
}

// --- Photo Capture & Async Upload Queue ---
async function captureShot(manual = false) {
  if (state.isCapturing || !state.session) return;
  state.isCapturing = true;

  const targetIdx = state.activeTargetIndex;
  const poseSnap = { ...state.pose };
  const video = $("camVideo");
  const vw = video.videoWidth || 1280;
  const vh = video.videoHeight || 720;

  // Shutter flash + audio/haptics
  const flash = $("flashLayer");
  flash.style.opacity = "0.75";
  setTimeout(() => (flash.style.opacity = "0"), 120);
  audio.shutterSnap();

  try {
    let blob = null;
    if (state.imageCapture && typeof state.imageCapture.takePhoto === "function") {
      try {
        blob = await state.imageCapture.takePhoto();
      } catch {
        blob = null;
      }
    }

    // Grab video preview frame for ghost overlay + fallback JPEG
    const canvas = document.createElement("canvas");
    canvas.width = vw;
    canvas.height = vh;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, vw, vh);
    const previewUrl = canvas.toDataURL("image/jpeg", 0.72);

    if (!blob) {
      blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
    }

    // Update ghost overlay edge strip
    if (state.showGhost) {
      $("ghostOverlay").src = previewUrl;
      $("ghostOverlay").style.opacity = "0.24";
    }

    const shotOrderIdx = state.capturedShots.length;
    const prevRing = targetIdx >= 0 && state.targets[targetIdx] ? state.targets[targetIdx].ring : 0;

    if (targetIdx >= 0 && !manual) {
      state.capturedTargets.add(targetIdx);
    } else if (targetIdx >= 0 && manual) {
      // Mark nearest uncaptured target as captured if close, else next active target
      state.capturedTargets.add(targetIdx);
    }

    const meta = {
      index: shotOrderIdx,
      target_index: targetIdx >= 0 ? targetIdx : shotOrderIdx,
      yaw: Number(poseSnap.yaw.toFixed(2)),
      pitch: Number(poseSnap.pitch.toFixed(2)),
      roll: Number(poseSnap.roll.toFixed(2)),
      // Leave fov_h_deg null so server always prefers real optical EXIF FocalLengthIn35mmFilm
      fov_h_deg: null,
      has_gyro: Boolean(poseSnap.hasSensorData),
      timestamp_ms: Date.now(),
      width: vw,
      height: vh,
    };

    const localEntry = {
      shotId: null,
      targetIndex: meta.target_index,
      yaw: meta.yaw,
      pitch: meta.pitch,
      roll: meta.roll,
    };
    state.capturedShots.push(localEntry);

    // Queue upload without blocking next spin!
    enqueueUpload(blob, meta, localEntry);

    // Pick next target & celebrate ring/full completion
    const nextIdx = pickNextTargetIndex();
    state.activeTargetIndex = nextIdx;
    if (nextIdx === -1) {
      audio.allComplete();
    } else if (state.targets[nextIdx] && state.targets[nextIdx].ring !== prevRing) {
      audio.ringComplete();
    }

    updateShotCounterUI();
    updateDirectionHUD();
  } finally {
    state.lockStartedAt = null;
    state.lastAutoSnapAt = performance.now();
    state.isCapturing = false;
  }
}

function enqueueUpload(blob, meta, localEntry) {
  state.uploadQueue.push({ blob, meta, localEntry, retries: 0 });
  updateUploadPill();
  processUploadQueue();
}

async function processUploadQueue() {
  if (state.uploading || state.uploadQueue.length === 0) return;
  state.uploading = true;
  updateUploadPill();

  while (state.uploadQueue.length > 0) {
    const item = state.uploadQueue[0];
    try {
      const encodedMeta = encodeURIComponent(JSON.stringify(item.meta));
      const resp = await fetch(`/api/sessions/${state.session.id}/shots`, {
        method: "POST",
        headers: {
          "Content-Type": item.blob.type || "image/jpeg",
          "X-Shot-Meta": encodedMeta,
        },
        body: item.blob,
      });
      if (!resp.ok) throw new Error("Upload HTTP " + resp.status);
      const rec = await resp.json();
      item.localEntry.shotId = rec.id;
      state.uploadedCount += 1;
      state.uploadQueue.shift();
      updateUploadPill();
      updateShotCounterUI();
    } catch {
      item.retries += 1;
      await new Promise((r) => setTimeout(r, Math.min(3000, 600 * item.retries)));
    }
  }

  state.uploading = false;
  updateUploadPill();
}

async function undoLastShot() {
  const last = state.capturedShots.pop();
  if (!last) return;
  state.capturedTargets.delete(last.targetIndex);
  if (state.capturedShots.length === 0) {
    state.spinDirection = 0;
    $("ghostOverlay").style.opacity = "0";
  }
  if (last.shotId && state.session) {
    try {
      await fetch(`/api/sessions/${state.session.id}/shots/${last.shotId}`, { method: "DELETE" });
      state.uploadedCount = Math.max(0, state.uploadedCount - 1);
    } catch {
      // ignore
    }
  }
  state.activeTargetIndex = pickNextTargetIndex();
  updateShotCounterUI();
  updateDirectionHUD();
}

function updateShotCounterUI() {
  const total = state.targets.length || 12;
  const count = state.capturedShots.length;
  $("shotCountPill").textContent = `${count} / ${total}`;
  $("undoShotBtn").disabled = count === 0;
  $("stitchNowBtn").disabled = state.uploadedCount < 2;
  $("finishSpotNextBtn").disabled = state.capturedShots.length < 2;
}

function updateUploadPill() {
  const pill = $("uploadPill");
  const pending = state.uploadQueue.length;
  if (pending === 0) {
    pill.textContent = "Synced";
    pill.className = "pill ok";
  } else {
    pill.textContent = `Syncing (${pending})`;
    pill.className = "pill warn";
  }
}

function updateDirectionHUD() {
  const banner = $("directionBanner");
  if (state.activeTargetIndex === -1) {
    banner.textContent = "360° Complete! Tap Stitch 360°";
    banner.classList.add("locked");
    return;
  }
  const tgt = state.targets[state.activeTargetIndex];
  const m = getAlignmentMetrics(tgt);
  if (!tgt || !m) return;

  if (m.aligned && m.steady) {
    banner.textContent = "Hold steady — snapping...";
    banner.classList.add("locked");
  } else if (m.aligned && !m.steady) {
    banner.textContent = "Stop spinning...";
    banner.classList.remove("locked");
  } else {
    banner.classList.remove("locked");
    if (Math.abs(m.pitchErr) > 12) {
      banner.textContent = m.pitchErr > 0 ? `↑ Tilt Up ${Math.round(m.pitchErr)}°` : `↓ Tilt Down ${Math.round(-m.pitchErr)}°`;
    } else if (Math.abs(m.yawErr) > 4) {
      banner.textContent = m.yawErr > 0 ? `↻ Spin Right ${Math.round(m.yawErr)}°` : `↺ Spin Left ${Math.round(-m.yawErr)}°`;
    } else if (Math.abs(state.pose.roll) > 10) {
      banner.textContent = state.pose.roll > 0 ? "⟲ Level Left" : "⟳ Level Right";
    } else {
      banner.textContent = `Align ${tgt.label}`;
    }
  }
}

// --- HUD + Radar Render Loop ---
function hudLoop(now) {
  if (!screens.capture.classList.contains("active")) return;

  updateSpinDirection();
  if (state.activeTargetIndex >= 0 && !state.capturedTargets.has(state.activeTargetIndex)) {
    // Allow switching dynamically to nearest ring target before spin starts
    if (state.capturedShots.length <= 1) {
      const nearest = pickNextTargetIndex();
      if (nearest >= 0) state.activeTargetIndex = nearest;
    }
  }

  const tgt = state.activeTargetIndex >= 0 ? state.targets[state.activeTargetIndex] : null;
  const metrics = getAlignmentMetrics(tgt);

  // Auto-shutter hold gate (350ms steady lock)
  let lockProgress = 0;
  if (tgt && metrics && !state.isCapturing && now - state.lastAutoSnapAt > 550) {
    if (metrics.angDist < 18 && metrics.angDist > 5) {
      audio.proximityTick(metrics.angDist);
    }
    if (metrics.aligned && metrics.steady) {
      if (state.lockStartedAt === null) {
        state.lockStartedAt = now;
        audio.lockStart();
      }
      lockProgress = clamp((now - state.lockStartedAt) / 350.0, 0, 1);
      if (lockProgress >= 1.0) {
        captureShot(false);
      }
    } else {
      state.lockStartedAt = null;
    }
  } else {
    state.lockStartedAt = null;
  }

  updateDirectionHUD();
  drawHudCanvas(tgt, metrics, lockProgress);
  drawRadarCanvas();

  requestAnimationFrame(hudLoop);
}

function drawHudCanvas(activeTgt, metrics, lockProgress) {
  const canvas = $("hudCanvas");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const cx = w * 0.5;
  const cy = h * 0.5;

  // Draw horizon level bar rotated by -roll
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate((-state.pose.roll * Math.PI) / 180.0);
  const rollOk = Math.abs(state.pose.roll) <= 8;
  ctx.strokeStyle = rollOk ? "rgba(16, 185, 129, 0.55)" : "rgba(245, 158, 11, 0.65)";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(-62, 0);
  ctx.lineTo(-34, 0);
  ctx.moveTo(34, 0);
  ctx.lineTo(62, 0);
  ctx.stroke();
  ctx.restore();

  // Center reticle ring
  const isLocked = Boolean(metrics && metrics.aligned && metrics.steady);
  ctx.strokeStyle = isLocked ? "#10b981" : "rgba(255, 255, 255, 0.68)";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(cx, cy, 26, 0, Math.PI * 2);
  ctx.stroke();

  // Hold-steady radial progress arc
  if (lockProgress > 0) {
    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = 4.5;
    ctx.beginPath();
    ctx.arc(cx, cy, 32, -Math.PI * 0.5, -Math.PI * 0.5 + lockProgress * Math.PI * 2);
    ctx.stroke();
  }

  // Project captured & uncaptured target dots onto viewfinder
  state.targets.forEach((t) => {
    const done = state.capturedTargets.has(t.index);
    const isActive = activeTgt && t.index === activeTgt.index;
    const proj = projectTargetToScreen(
      state.pose.yaw,
      state.pose.pitch,
      state.pose.roll,
      t.yaw,
      t.pitch,
      state.fovH,
      state.fovV,
      w,
      h
    );

    if (proj.visible) {
      if (done) {
        ctx.fillStyle = "rgba(16, 185, 129, 0.78)";
        ctx.beginPath();
        ctx.arc(proj.x, proj.y, 7, 0, Math.PI * 2);
        ctx.fill();
      } else if (isActive) {
        // Active AR glowing orb
        const pulse = 18 + 3 * Math.sin(performance.now() * 0.008);
        ctx.fillStyle = isLocked ? "rgba(16, 185, 129, 0.28)" : "rgba(34, 211, 238, 0.24)";
        ctx.beginPath();
        ctx.arc(proj.x, proj.y, pulse, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = isLocked ? "#10b981" : "#22d3ee";
        ctx.beginPath();
        ctx.arc(proj.x, proj.y, 11, 0, Math.PI * 2);
        ctx.fill();

        ctx.strokeStyle = "#fff";
        ctx.lineWidth = 2;
        ctx.stroke();
      } else {
        ctx.fillStyle = "rgba(255, 255, 255, 0.35)";
        ctx.beginPath();
        ctx.arc(proj.x, proj.y, 5, 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (isActive) {
      // Offscreen arrow chevron pointing toward active target
      const rad = Math.min(w, h) * 0.36;
      const ax = cx + Math.cos(proj.offscreenAngleRad) * rad;
      const ay = cy + Math.sin(proj.offscreenAngleRad) * rad;
      ctx.save();
      ctx.translate(ax, ay);
      ctx.rotate(proj.offscreenAngleRad);
      ctx.fillStyle = "#22d3ee";
      ctx.beginPath();
      ctx.moveTo(12, 0);
      ctx.lineTo(-8, -9);
      ctx.lineTo(-4, 0);
      ctx.lineTo(-8, 9);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }
  });
}

function drawRadarCanvas() {
  const c = $("radarCanvas");
  const ctx = c.getContext("2d");
  const w = c.width;
  const h = c.height;
  const cx = w * 0.5;
  const cy = h * 0.5;
  ctx.clearRect(0, 0, w, h);

  // Concentric pitch rings
  ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
  ctx.lineWidth = 1.5;
  [22, 42, 60].forEach((r) => {
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
  });

  // Live FOV wedge
  const yawRad = ((state.pose.yaw - 90) * Math.PI) / 180.0;
  const halfFov = ((state.fovH * 0.5) * Math.PI) / 180.0;
  ctx.fillStyle = "rgba(34, 211, 238, 0.22)";
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.arc(cx, cy, 66, yawRad - halfFov, yawRad + halfFov);
  ctx.closePath();
  ctx.fill();

  // Target dots mapped by pitch radius: 0 deg -> outer ring 58px, +90 -> center
  state.targets.forEach((t) => {
    const rad = t.pitch >= 0 ? clamp(58 * (1 - t.pitch / 90), 8, 60) : clamp(44 - t.pitch * 0.22, 20, 62);
    const a = ((t.yaw - 90) * Math.PI) / 180.0;
    const x = cx + Math.cos(a) * rad;
    const y = cy + Math.sin(a) * rad;
    const done = state.capturedTargets.has(t.index);
    const active = t.index === state.activeTargetIndex;

    ctx.fillStyle = done ? "#10b981" : active ? "#22d3ee" : "rgba(148, 163, 184, 0.45)";
    ctx.beginPath();
    ctx.arc(x, y, active ? 6 : 4, 0, Math.PI * 2);
    ctx.fill();
  });
}

// --- WebSocket Telemetry & Stitch Progress ---
function connectWebSocket(sessionId) {
  if (state.ws) {
    try {
      state.ws.close();
    } catch {
      // ignore
    }
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${window.location.host}/ws/${sessionId}`);
  ws.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === "stitch_progress") {
        $("stitchStageTag").textContent = msg.stage || "working";
        $("stitchStageMsg").textContent = msg.message || "";
        $("stitchPct").textContent = `${msg.percent || 0}%`;
        $("stitchFill").style.width = `${msg.percent || 0}%`;
      } else if (msg.type === "stitch_complete") {
        openMobileViewer(sessionId, msg.session && msg.session.diagnostics);
      } else if (msg.type === "stitch_error") {
        $("stitchStageTag").textContent = "failed";
        $("stitchStageMsg").textContent = msg.error || "Stitch error";
      }
    } catch {
      // ignore
    }
  };
  state.ws = ws;
}

function maybeSendTelemetry() {
  const now = performance.now();
  if (now - lastTelemetryMs < 100) return;
  lastTelemetryMs = now;
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    state.ws.send(
      JSON.stringify({
        type: "pose_telemetry",
        yaw: state.pose.yaw,
        pitch: state.pose.pitch,
        roll: state.pose.roll,
        speed: state.pose.angularSpeed,
        target_index: state.activeTargetIndex,
        captured_count: state.capturedShots.length,
      })
    );
  }
}

// --- Stitching, Tour Next-Spot Advance & Mobile Viewer ---
async function finishSpotAndNext() {
  if (!state.session) return;
  const btn = $("finishSpotNextBtn");
  btn.disabled = true;
  btn.textContent = "Syncing...";

  while (state.uploadQueue.length > 0) {
    await new Promise((r) => setTimeout(r, 150));
  }

  // Queue background 8K CUDA stitch on laptop GPU without blocking user walk
  fetch(`/api/sessions/${state.session.id}/stitch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      quality: "ultra",
      engine: "sphere-pro",
      polar_fill: "smooth",
      parallax_refine: true,
      optical_flow_seams: true,
    }),
  }).catch(() => {});

  if (tracker) tracker.stop();
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());

  state.session = null;
  state.selectedSpotId = null;
  if (state.tourId) {
    await loadTourManifest(state.tourId, null);
  }
  btn.textContent = "Done → Next";
  showScreen("setup");
}

async function triggerStitch() {
  if (!state.session) return;
  showScreen("stitch");
  $("stitchStageTag").textContent = "syncing";
  $("stitchStageMsg").textContent = "Waiting for remaining photo uploads...";
  $("stitchPct").textContent = "2%";
  $("stitchFill").style.width = "2%";

  // Wait until queued uploads flush
  while (state.uploadQueue.length > 0) {
    await new Promise((r) => setTimeout(r, 200));
  }

  $("stitchStageMsg").textContent = "Starting laptop 360° stitcher...";
  const resp = await fetch(`/api/sessions/${state.session.id}/stitch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ quality: "ultra", engine: "sphere-pro", polar_fill: "smooth", parallax_refine: true, optical_flow_seams: true }),
  });
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({}));
    $("stitchStageMsg").textContent = err.detail || "Failed to start stitch";
  }

  // Fallback polling in case WS missed event while screen slept
  pollUntilDone(state.session.id);
}

async function pollUntilDone(sessionId) {
  while (screens.stitch.classList.contains("active")) {
    await new Promise((r) => setTimeout(r, 1500));
    try {
      const r = await fetch(`/api/sessions/${sessionId}`);
      if (!r.ok) continue;
      const s = await r.json();
      if (s.progress) {
        $("stitchStageTag").textContent = s.progress.stage;
        $("stitchStageMsg").textContent = s.progress.message;
        $("stitchPct").textContent = `${s.progress.percent}%`;
        $("stitchFill").style.width = `${s.progress.percent}%`;
      }
      if (s.status === "completed" && s.has_panorama) {
        openMobileViewer(sessionId, s.diagnostics);
        break;
      }
      if (s.status === "failed") {
        break;
      }
    } catch {
      // ignore
    }
  }
}

async function openMobileViewer(sessionId, diagnostics = null) {
  showScreen("viewer");
  if (state.viewer) {
    state.viewer.destroy();
  }
  state.viewer = new SphereViewer360($("viewerCanvas"), {
    yawDeg: 0,
    pitchDeg: 0,
    fovDeg: 75,
    mode: "rectilinear",
  });
  const ts = Date.now();
  await state.viewer.loadImageProgressive(
    `/api/sessions/${sessionId}/preview.jpg?t=${ts}`,
    `/api/sessions/${sessionId}/panorama.jpg?t=${ts}`
  );
  $("downloadPanoBtn").href = `/api/sessions/${sessionId}/panorama.jpg?download=1`;
  if (diagnostics) {
    $("viewerStatsPill").textContent = `${diagnostics.output_width}×${diagnostics.output_height} • RMS ${diagnostics.rms_reproj_px}px`;
  }
  $("viewerNextSpotBtn").style.display = state.captureMode === "tour" && state.tourId ? "inline-flex" : "none";
}

// --- Event Wiring ---
$("modeTourBtn").onclick = () => setCaptureMode("tour");
$("modeSingleBtn").onclick = () => setCaptureMode("single");
$("saveMobileSpotBtn").onclick = () => saveMobileSpotChanges(false);
$("finishSpotNextBtn").onclick = finishSpotAndNext;
$("mapPeekBtn").onclick = () => {
  if (!state.tourManifest) return;
  renderOfficeFloorplanSvg($("peekFloorplanWrap"), state.tourManifest, {
    selectedSpotId: state.selectedSpotId,
    compact: true,
  });
  $("mapPeekModal").classList.add("open");
};
$("closeMapPeekBtn").onclick = () => $("mapPeekModal").classList.remove("open");
$("viewerNextSpotBtn").onclick = async () => {
  state.magicWindow = false;
  $("magicWindowBtn").classList.remove("active");
  if (state.viewer) {
    state.viewer.destroy();
    state.viewer = null;
  }
  state.session = null;
  state.selectedSpotId = null;
  if (state.tourId) await loadTourManifest(state.tourId, null);
  showScreen("setup");
};
$("startCaptureBtn").onclick = startSessionAndCamera;
$("exitCaptureBtn").onclick = () => {
  if (tracker) tracker.stop();
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  showScreen("setup");
};
$("lensSelect").onchange = (e) => openCameraStream(e.target.value);
$("lockExposureBtn").onclick = toggleExposureLock;
$("ghostBtn").onclick = () => {
  state.showGhost = !state.showGhost;
  $("ghostBtn").classList.toggle("active", state.showGhost);
  if (!state.showGhost) $("ghostOverlay").style.opacity = "0";
};
$("ghostBtn").classList.add("active");

$("muteBtn").onclick = () => {
  audio.setMuted(!audio.muted);
  $("muteBtn").textContent = audio.muted ? "🔇" : "🔊";
};
$("simToggleBtn").onclick = () => {
  const vis = $("simBar").classList.toggle("visible");
  $("simToggleBtn").classList.toggle("active", vis);
  if (vis && tracker) {
    tracker.setSimulatedPose(Number($("simYaw").value), Number($("simPitch").value), 0);
  }
};
$("simYaw").oninput = () => {
  const y = Number($("simYaw").value);
  $("simYawVal").textContent = `${y}°`;
  if (tracker) tracker.setSimulatedPose(y, Number($("simPitch").value), 0);
};
$("simPitch").oninput = () => {
  const p = Number($("simPitch").value);
  $("simPitchVal").textContent = `${p}°`;
  if (tracker) tracker.setSimulatedPose(Number($("simYaw").value), p, 0);
};
$("simSnapNextBtn").onclick = () => {
  const t = state.targets[state.activeTargetIndex];
  if (!t || !tracker) return;
  $("simYaw").value = Math.round(t.yaw);
  $("simPitch").value = Math.round(t.pitch);
  $("simYawVal").textContent = `${Math.round(t.yaw)}°`;
  $("simPitchVal").textContent = `${Math.round(t.pitch)}°`;
  tracker.setSimulatedPose(t.yaw, t.pitch, 0);
};

$("zeroGyroBtn").onclick = () => {
  if (tracker) {
    const t = state.targets[state.activeTargetIndex];
    tracker.zeroYaw(t ? t.yaw : 0);
  }
};
$("undoShotBtn").onclick = undoLastShot;
$("manualShutterBtn").onclick = () => captureShot(true);
$("stitchNowBtn").onclick = triggerStitch;
$("backToCaptureBtn").onclick = () => {
  showScreen("capture");
  requestAnimationFrame(hudLoop);
};
$("viewerNewSpinBtn").onclick = () => {
  state.magicWindow = false;
  $("magicWindowBtn").classList.remove("active");
  if (state.viewer) {
    state.viewer.destroy();
    state.viewer = null;
  }
  state.session = null;
  showScreen("setup");
};
$("magicWindowBtn").onclick = () => {
  state.magicWindow = !state.magicWindow;
  $("magicWindowBtn").classList.toggle("active", state.magicWindow);
};
$("modeCycleBtn").onclick = () => {
  if (!state.viewer) return;
  const order = ["rectilinear", "little-planet", "equirectangular"];
  const labels = {
    rectilinear: "🌐 Street View",
    "little-planet": "🪐 Little Planet",
    equirectangular: "🗺️ Flat 2:1",
  };
  const next = order[(order.indexOf(state.viewer.mode) + 1) % order.length];
  state.viewer.setMode(next);
  $("modeCycleBtn").textContent = labels[next];
};

initSetup();
