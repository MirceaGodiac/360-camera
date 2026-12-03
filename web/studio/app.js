import { clamp } from "/shared/orientation.js";
import { renderOfficeFloorplanSvg } from "/shared/floorplan.js";
import { SphereViewer360 } from "/shared/viewer360.js";

const $ = (id) => document.getElementById(id);

const panels = {
  tour: $("tourPanel"),
  welcome: $("welcomePanel"),
  capture: $("capturePanel"),
  progress: $("progressPanel"),
  viewer: $("viewerPanel"),
};

function showPanel(name) {
  Object.entries(panels).forEach(([k, el]) => {
    el.classList.toggle("active", k === name);
  });
}

const state = {
  sys: null,
  selectedIp: null,
  sessions: [],
  activeSession: null,
  tourManifest: null,
  selectedSpotId: null,
  livePose: { yaw: 0, pitch: 0, roll: 0 },
  viewer: null,
  seamActive: false,
  forceEditView: false,
  ws: null,
};

async function init() {
  await loadSystemInfo();
  await refreshSessions();
  await loadTourManifest();
  if (state.sessions.length > 0) {
    selectSession(state.sessions[0].id);
  } else if (state.tourManifest) {
    showTourView();
  } else {
    showPanel("welcome");
  }
  connectGlobalWS();
}

async function loadSystemInfo() {
  const res = await fetch("/api/system");
  state.sys = await res.json();

  const ips = state.sys.lan_ips || [];
  state.selectedIp = state.sys.primary_ip || ips[0] || "127.0.0.1";
  const ipSel = $("ipSelect");
  if (ips.length > 1) {
    ipSel.innerHTML = "";
    ips.forEach((ip, idx) => {
      const opt = document.createElement("option");
      opt.value = ip;
      opt.textContent = idx === 0 ? `${ip} (Primary LAN)` : ip;
      if (ip === state.selectedIp) opt.selected = true;
      ipSel.appendChild(opt);
    });
    ipSel.style.display = "block";
    ipSel.onchange = () => {
      state.selectedIp = ipSel.value;
      const sid = state.activeSession && state.activeSession.status === "capturing" ? state.activeSession.id : null;
      updateQrForSession(sid);
    };
  } else {
    ipSel.style.display = "none";
  }

  updateQrForSession(null);

  // ADB status
  const adb = state.sys.adb || {};
  const badge = $("adbBadge");
  if (!adb.available) {
    badge.textContent = "USB: No ADB";
  } else if ((adb.connected_count || 0) > 0) {
    badge.textContent = `USB: ${adb.connected_count} Device`;
    badge.className = "pill ok";
  } else {
    badge.textContent = "USB: Ready";
  }

  // Hugin option state
  const huginOpt = $("huginOption");
  if (state.sys.hugin && state.sys.hugin.available) {
    huginOpt.disabled = false;
    huginOpt.textContent = "Hugin + Enblend (Detected)";
  } else {
    huginOpt.disabled = true;
    huginOpt.textContent = "Hugin + Enblend (Not installed)";
  }

  // Modal plan options
  const modalPlan = $("modalPlan");
  modalPlan.innerHTML = "";
  Object.values(state.sys.plans || {}).forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = p.name;
    if (p.recommended) opt.selected = true;
    modalPlan.appendChild(opt);
  });
}

async function updateQrForSession(sessionId, tourSpot = null) {
  if (!state.sys) return;
  const ip = state.selectedIp || state.sys.primary_ip || "127.0.0.1";
  const baseCapture = `https://${ip}:${state.sys.https_port}/capture`;
  let url = baseCapture;
  if (tourSpot && tourSpot.tourId && tourSpot.spotId) {
    url = `${baseCapture}?tour=${encodeURIComponent(tourSpot.tourId)}&spot=${encodeURIComponent(tourSpot.spotId)}`;
  } else if (sessionId) {
    url = `${baseCapture}?session=${encodeURIComponent(sessionId)}`;
  }
  $("captureUrlText").textContent = url;
  if (url === baseCapture && ip === state.sys.primary_ip && state.sys.qr_svg) {
    $("qrBox").innerHTML = state.sys.qr_svg;
  } else {
    try {
      const r = await fetch(`/api/qr.svg?url=${encodeURIComponent(url)}`);
      if (r.ok) $("qrBox").innerHTML = await r.text();
    } catch {
      // ignore
    }
  }
}

async function loadTourManifest() {
  const tourId = (state.sys && state.sys.default_tour_id) || "office_4_aisles_main";
  try {
    const r = await fetch(`/api/tours/${encodeURIComponent(tourId)}`);
    if (!r.ok) return null;
    const m = await r.json();
    state.tourManifest = m;
    const nodes = m.nodes || [];
    if (!state.selectedSpotId || !nodes.some((n) => n.spot_id === state.selectedSpotId)) {
      state.selectedSpotId =
        (m.summary && m.summary.next_recommended_spot_id) || (nodes[0] && nodes[0].spot_id) || null;
    }
    const s = m.summary || {};
    $("tourProgressPill").textContent = `${s.stitched_spots || 0}/${s.total_spots || 0}`;
    if (panels.tour.classList.contains("active")) {
      renderTourView();
    }
    if (panels.viewer.classList.contains("active") && state.activeSession) {
      renderViewerWalkBar(state.activeSession);
    }
    return m;
  } catch {
    return null;
  }
}

function showTourView() {
  showPanel("tour");
  renderTourView();
  if (state.tourManifest && state.selectedSpotId) {
    updateQrForSession(null, { tourId: state.tourManifest.tour_id, spotId: state.selectedSpotId });
  }
}

function renderTourView() {
  const m = state.tourManifest;
  if (!m) return;
  const s = m.summary || {};
  $("tourTitle").textContent = m.title || "Office Tour";
  $("tourSummarySubtitle").textContent = `${s.captured_spots || 0}/${s.total_spots || 0} spots captured • ${s.stitched_spots || 0}/${s.total_spots || 0} stitched 360° • Shot 1 faces Building North ↑`;
  $("tourManifestBtn").href = `/api/tours/${encodeURIComponent(m.tour_id)}/manifest.json?download=1`;
  $("tourBundleBtn").href = `/api/tours/${encodeURIComponent(m.tour_id)}/bundle.zip?roll_north=1`;
  $("tourWalkLink").href = `/walk?tour=${encodeURIComponent(m.tour_id)}${state.selectedSpotId ? `&spot=${encodeURIComponent(state.selectedSpotId)}` : ""}`;
  $("agentPathChip").textContent = `data/tours/${m.tour_id}/tour_manifest.json`;

  renderOfficeFloorplanSvg($("studioFloorplanWrap"), m, {
    selectedSpotId: state.selectedSpotId,
    compact: false,
    onSelectSpot: (spotId) => {
      state.selectedSpotId = spotId;
      renderTourView();
      updateQrForSession(null, { tourId: m.tour_id, spotId });
    },
  });

  renderSpotInspector();
}

function renderSpotInspector() {
  const m = state.tourManifest;
  if (!m) return;
  const nodeMap = new Map((m.nodes || []).map((n) => [n.spot_id, n]));
  const node = nodeMap.get(state.selectedSpotId) || (m.nodes && m.nodes[0]);
  if (!node) return;
  state.selectedSpotId = node.spot_id;

  $("inspCodeBadge").textContent = node.code;
  $("inspSpotId").textContent = node.spot_id;
  const pill = $("inspStatusPill");
  pill.textContent = node.status;
  pill.className =
    "pill " + (node.status === "stitched" ? "ok" : node.status === "stitching" || node.status === "capturing" ? "live" : node.status === "captured" ? "warn" : "");
  $("inspInstr").textContent = node.instructions || "";
  $("inspOffices").textContent = (node.nearby_offices || []).length
    ? `Nearby Offices: ${node.nearby_offices.join(", ")}`
    : "Zone: Central Hall";

  $("inspLabel").value = node.label || "";
  $("inspNotes").value = node.notes || "";
  $("inspNorthOffset").value = String(node.north_offset_deg || 0);

  $("inspOpenSessionBtn").disabled = !node.session_id;
  $("inspUnlinkBtn").disabled = !node.session_id;

  // Populate existing sessions link selector
  const sel = $("inspLinkSessionSelect");
  sel.innerHTML = `<option value="">-- Choose Session --</option>`;
  state.sessions.forEach((sess) => {
    const opt = document.createElement("option");
    opt.value = sess.id;
    opt.textContent = `${sess.title} (${(sess.shots || []).length} shots${sess.has_panorama ? ", 360°" : ""})`;
    if (node.session_id === sess.id) opt.selected = true;
    sel.appendChild(opt);
  });

  // Render neighbor links
  const linksEl = $("inspLinks");
  linksEl.innerHTML = "";
  (node.links || []).forEach((lnk) => {
    const nb = nodeMap.get(lnk.to_spot_id);
    const row = document.createElement("button");
    row.type = "button";
    row.className = "btn";
    row.style.cssText = "justify-content:space-between; padding:6px 10px; font-size:11.5px;";
    row.innerHTML = `<span>→ <strong>${nb ? escapeHtml(nb.code) : lnk.to_spot_id}</strong> ${escapeHtml(nb ? nb.label : lnk.label)}</span><span style="color:#67e8f9; font-family:var(--mono);">${Math.round(lnk.bearing_deg)}°</span>`;
    row.onclick = () => {
      state.selectedSpotId = lnk.to_spot_id;
      renderTourView();
    };
    linksEl.appendChild(row);
  });
}

async function refreshSessions() {
  const res = await fetch("/api/sessions");
  state.sessions = await res.json();
  renderSessionList();
}

function renderSessionList() {
  const list = $("sessionList");
  $("sessionCountBadge").textContent = String(state.sessions.length);
  list.innerHTML = "";
  if (state.sessions.length === 0) {
    list.innerHTML = `<div style="font-size:12px; color:var(--text-dim);">No sessions yet. Scan QR or run Demo.</div>`;
    return;
  }
  state.sessions.forEach((s) => {
    const item = document.createElement("div");
    const active = state.activeSession && state.activeSession.id === s.id;
    item.className = "session-item" + (active ? " active" : "");
    const statusClass =
      s.status === "completed" ? "ok" : s.status === "stitching" ? "live" : s.status === "failed" ? "warn" : "";
    item.innerHTML = `
      <div class="session-meta">
        <strong>${escapeHtml(s.title)}</strong>
        <span>${(s.shots || []).length} shots • ${s.plan_id}</span>
      </div>
      <span class="pill ${statusClass}">${s.status}</span>
    `;
    item.onclick = () => {
      state.forceEditView = false;
      selectSession(s.id);
    };
    list.appendChild(item);
  });
}

async function selectSession(sessionId, initialYawDeg = null) {
  const res = await fetch(`/api/sessions/${sessionId}`);
  if (!res.ok) return;
  const s = await res.json();
  state.activeSession = s;
  renderSessionList();
  updateQrForSession(s.status === "capturing" ? s.id : null);

  if (s.status === "stitching") {
    showProgressView(s.progress);
  } else if (s.status === "completed" && s.has_panorama && !state.forceEditView) {
    await showViewerView(s, initialYawDeg);
  } else {
    showCaptureView(s);
  }
}

function showCaptureView(s) {
  showPanel("capture");
  $("capTitle").textContent = s.title;
  const count = (s.shots || []).length;
  $("capSubtitle").textContent = `${count} photo${count === 1 ? "" : "s"} • plan: ${s.plan_id}`;
  $("openPhoneLink").href = `/capture?session=${encodeURIComponent(s.id)}`;
  $("stitchBtn").disabled = count < 2;

  const grid = $("shotGrid");
  grid.innerHTML = "";
  (s.shots || []).forEach((shot, i) => {
    const card = document.createElement("div");
    card.className = "shot-card";
    const yawTxt = shot.meta && shot.meta.has_gyro ? `${Math.round(shot.meta.yaw || 0)}°` : `#${i + 1}`;
    card.innerHTML = `
      <img src="/api/sessions/${s.id}/shots/${shot.id}/thumb" loading="lazy" alt="Shot ${i + 1}">
      <span class="shot-badge">${yawTxt}</span>
      <button class="shot-del" title="Remove shot">✕</button>
    `;
    card.querySelector(".shot-del").onclick = async (e) => {
      e.stopPropagation();
      await fetch(`/api/sessions/${s.id}/shots/${shot.id}`, { method: "DELETE" });
      await refreshSessions();
      await selectSession(s.id);
    };
    grid.appendChild(card);
  });

  drawStudioRadar();
}

function drawStudioRadar() {
  const canvas = $("studioRadar");
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  const cx = w * 0.5;
  const cy = h * 0.5;
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "rgba(148, 163, 184, 0.2)";
  ctx.lineWidth = 2;
  [58, 114, 170].forEach((r) => {
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
  });

  // Crosshairs
  ctx.beginPath();
  ctx.moveTo(cx - 180, cy);
  ctx.lineTo(cx + 180, cy);
  ctx.moveTo(cx, cy - 180);
  ctx.lineTo(cx, cy + 180);
  ctx.stroke();

  // Live FOV cone from phone WebSocket telemetry
  const yawRad = ((state.livePose.yaw - 90) * Math.PI) / 180.0;
  const half = (32 * Math.PI) / 180.0;
  ctx.fillStyle = "rgba(34, 211, 238, 0.22)";
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.arc(cx, cy, 184, yawRad - half, yawRad + half);
  ctx.closePath();
  ctx.fill();

  const s = state.activeSession;
  if (!s) return;
  const plan = state.sys && state.sys.plans ? state.sys.plans[s.plan_id] : null;
  const targets = (plan && plan.targets) || [];
  const capturedSet = new Set((s.shots || []).map((sh) => sh.meta && sh.meta.target_index));

  targets.forEach((t) => {
    const rad = t.pitch >= 0 ? clamp(166 * (1 - t.pitch / 90), 22, 168) : clamp(128 - t.pitch * 0.7, 45, 178);
    const a = ((t.yaw - 90) * Math.PI) / 180.0;
    const x = cx + Math.cos(a) * rad;
    const y = cy + Math.sin(a) * rad;
    const done = capturedSet.has(t.index);
    ctx.fillStyle = done ? "#10b981" : "rgba(148, 163, 184, 0.45)";
    ctx.beginPath();
    ctx.arc(x, y, done ? 8 : 5, 0, Math.PI * 2);
    ctx.fill();
  });
}

function showProgressView(progress) {
  showPanel("progress");
  const stages = ["loading", "features", "matching", "bundle", "elastic_mesh", "exposure", "seams", "optical_flow", "blending", "finishing"];
  const pct = (progress && progress.percent) || 5;
  const stage = (progress && progress.stage) || "queued";
  $("progMsg").textContent = (progress && progress.message) || "Processing...";
  $("progStage").textContent = stage;
  $("progPct").textContent = `${pct}%`;
  $("progFill").style.width = `${pct}%`;

  const idx = stages.indexOf(stage);
  $("stageSteps").innerHTML = stages
    .map((st, i) => {
      const cls = i < idx ? "ok" : i === idx ? "live" : "";
      return `<span class="pill ${cls}">${st}</span>`;
    })
    .join("");
}

async function showViewerView(s, initialYawDeg = null) {
  showPanel("viewer");
  $("viewerTitle").textContent = s.title;
  $("studioDownloadBtn").href = `/api/sessions/${s.id}/panorama.jpg?download=1`;

  let startYaw = 0;
  if (initialYawDeg !== null && !Number.isNaN(Number(initialYawDeg))) {
    startYaw = Number(initialYawDeg);
  } else if (s.spot_id && state.tourManifest && Array.isArray(state.tourManifest.nodes)) {
    const nd = state.tourManifest.nodes.find((n) => n.spot_id === s.spot_id);
    if (nd && nd.north_offset_deg) {
      startYaw = ((-Number(nd.north_offset_deg) % 360) + 360) % 360;
    }
  }

  if (state.viewer) {
    state.viewer.destroy();
  }
  state.viewer = new SphereViewer360($("studioViewerCanvas"), {
    yawDeg: startYaw,
    pitchDeg: 0,
    fovDeg: 76,
    mode: "rectilinear",
  });
  state.seamActive = false;
  $("seamToggleBtn").classList.remove("btn-primary");
  setModeButtonActive("rectilinear");

  const ts = Date.now();
  const seamUrl = s.has_seams_overlay ? `/api/sessions/${s.id}/seams.jpg?t=${ts}` : null;
  await state.viewer.loadImageProgressive(
    `/api/sessions/${s.id}/preview.jpg?t=${ts}`,
    `/api/sessions/${s.id}/panorama.jpg?t=${ts}`,
    seamUrl
  );

  renderDiagnostics(s.diagnostics);
  renderViewerWalkBar(s);
}

function renderViewerWalkBar(s) {
  const bar = $("tourWalkBar");
  const m = state.tourManifest;
  if (!s || !s.spot_id || !m || !Array.isArray(m.nodes)) {
    bar.classList.remove("visible");
    bar.innerHTML = "";
    return;
  }
  const nodeMap = new Map(m.nodes.map((n) => [n.spot_id, n]));
  const node = nodeMap.get(s.spot_id);
  if (!node) {
    bar.classList.remove("visible");
    bar.innerHTML = "";
    return;
  }
  bar.innerHTML = "";

  const tag = document.createElement("span");
  tag.className = "pill live";
  tag.textContent = `📍 ${node.code} — ${node.label}`;
  bar.appendChild(tag);

  const compassPill = document.createElement("span");
  compassPill.id = "viewerCompassPill";
  compassPill.className = "pill";
  compassPill.style.fontFamily = "var(--mono)";
  const updateCompass = () => {
    if (!state.viewer || !panels.viewer.classList.contains("active")) return;
    const wy = (((state.viewer.yawDeg + (node.north_offset_deg || 0)) % 360) + 360) % 360;
    compassPill.textContent = `🧭 ${Math.round(wy)}°`;
    if (document.body.contains(compassPill)) requestAnimationFrame(updateCompass);
  };
  bar.appendChild(compassPill);
  requestAnimationFrame(updateCompass);

  const setNorthBtn = document.createElement("button");
  setNorthBtn.className = "btn";
  setNorthBtn.style.cssText = "padding:5px 9px; font-size:11.5px;";
  setNorthBtn.textContent = "🧭 Set View = North ↑";
  setNorthBtn.onclick = async () => {
    if (!state.viewer) return;
    const northOffset = (((-state.viewer.yawDeg) % 360) + 360) % 360;
    const r = await fetch(`/api/tours/${encodeURIComponent(m.tour_id)}/spots/${encodeURIComponent(node.spot_id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ north_offset_deg: Number(northOffset.toFixed(2)) }),
    });
    if (r.ok) {
      state.tourManifest = await r.json();
      setNorthBtn.textContent = `North = ${Math.round(northOffset)}° ✓`;
      setTimeout(() => renderViewerWalkBar(s), 1000);
    }
  };
  bar.appendChild(setNorthBtn);

  (node.links || []).forEach((lnk) => {
    const nb = nodeMap.get(lnk.to_spot_id);
    if (!nb) return;
    const btn = document.createElement("button");
    btn.className = "btn";
    btn.style.cssText = "padding:5px 10px; font-size:11.5px;";
    const canJump = Boolean(nb.session_id && nb.status === "stitched");
    btn.disabled = !canJump;
    btn.textContent = `${Math.round(lnk.bearing_deg)}° → ${nb.code}`;
    btn.title = canJump ? `Walk to ${nb.label}` : `${nb.label} (${nb.status})`;
    if (canJump) {
      btn.onclick = () => {
        state.selectedSpotId = nb.spot_id;
        state.forceEditView = false;
        const initYaw = (((lnk.bearing_deg - (nb.north_offset_deg || 0)) % 360) + 360) % 360;
        selectSession(nb.session_id, initYaw);
      };
    }
    bar.appendChild(btn);
  });

  const walk3dLink = document.createElement("a");
  walk3dLink.className = "btn btn-primary";
  walk3dLink.style.cssText = "padding:5px 10px; font-size:11.5px;";
  walk3dLink.href = `/walk?tour=${encodeURIComponent(m.tour_id)}&spot=${encodeURIComponent(node.spot_id)}`;
  walk3dLink.textContent = "🚶 3D Walk Here";
  bar.appendChild(walk3dLink);

  const backBtn = document.createElement("button");
  backBtn.className = "btn";
  backBtn.style.cssText = "padding:5px 10px; font-size:11.5px;";
  backBtn.textContent = "🗺️ Floor Plan";
  backBtn.onclick = showTourView;
  bar.appendChild(backBtn);

  bar.classList.add("visible");
}

function renderDiagnostics(d) {
  if (!d) {
    $("diagContent").innerHTML = `<p style="font-size:12px; color:var(--text-dim);">No diagnostics recorded.</p>`;
    $("viewerQuickBadge").textContent = "360° Ready";
    return;
  }
  $("viewerQuickBadge").textContent = `${d.output_width}×${d.output_height} • RMS ${d.rms_reproj_px}px` + (d.used_gpu ? " • CUDA" : "");
  const gainsHtml = (d.exposure_gains_bgr || [])
    .map((g, idx) => {
      const wB = clamp(g[0] * 45, 5, 95);
      const wG = clamp(g[1] * 45, 5, 95);
      const wR = clamp(g[2] * 45, 5, 95);
      return `
        <div class="gain-row">
          <span>#${idx + 1}</span>
          <div class="gain-bars">
            <span style="width:${wR}%; background:#f87171;"></span>
            <span style="width:${wG}%; background:#34d399;"></span>
            <span style="width:${wB}%; background:#60a5fa;"></span>
          </div>
        </div>
      `;
    })
    .join("");

  const timingsHtml = Object.entries(d.stage_timings_s || {})
    .map(([k, v]) => `<div style="display:flex; justify-content:space-between; font-size:11.5px;"><span>${k}</span><span>${v}s</span></div>`)
    .join("");

  $("diagContent").innerHTML = `
    <div class="diag-grid">
      <div class="diag-stat"><small>Resolution</small><strong>${d.output_width}×${d.output_height}</strong></div>
      <div class="diag-stat"><small>RMS Reproj</small><strong>${d.rms_reproj_px}px (${d.rms_reproj_deg}°)</strong></div>
      <div class="diag-stat"><small>Solved HFOV / k1,k2</small><strong>${d.fov_h_deg}° / ${d.k1}, ${d.k2 ?? 0}</strong></div>
      <div class="diag-stat"><small>0°/360° Wrap Δ</small><strong>${d.wrap_seam_delta} (int ${d.interior_seam_delta})</strong></div>
      <div class="diag-stat"><small>Parallax / Flow</small><strong>${d.parallax_refined ? "Elastic" : "Off"} / ${d.optical_flow_applied ? "DIS" : "Off"}</strong></div>
      <div class="diag-stat"><small>Blender / Time</small><strong>${d.used_gpu ? "CUDA" : "CPU"} • ${d.total_time_s}s</strong></div>
    </div>
    <div style="font-size:11px; font-weight:700; color:var(--text-dim); margin-bottom:6px; text-transform:uppercase;">
      Cyclic RGB Exposure Gains (R/G/B)
    </div>
    ${gainsHtml || "<div style='font-size:11px;color:var(--text-dim);'>N/A</div>"}
    <div style="font-size:11px; font-weight:700; color:var(--text-dim); margin:12px 0 6px; text-transform:uppercase;">
      Stage Timings
    </div>
    ${timingsHtml}
  `;
}

// --- WebSocket Live Updates ---
function connectGlobalWS() {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${window.location.host}/ws/global`);
  state.ws = ws;

  ws.onopen = () => {
    $("wsBadge").textContent = "Live";
    $("wsBadge").className = "pill live";
  };
  ws.onclose = () => {
    $("wsBadge").textContent = "Reconnecting";
    $("wsBadge").className = "pill warn";
    setTimeout(connectGlobalWS, 1500);
  };
  ws.onmessage = async (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === "pose_telemetry") {
        state.livePose = { yaw: msg.yaw || 0, pitch: msg.pitch || 0, roll: msg.roll || 0 };
        $("livePoseText").textContent = `${Math.round(state.livePose.yaw)}° / ${Math.round(state.livePose.pitch)}°`;
        if (panels.capture.classList.contains("active")) {
          drawStudioRadar();
        }
      } else if (msg.type === "session_created" || msg.type === "session_deleted") {
        await refreshSessions();
      } else if (msg.type === "tour_updated") {
        await loadTourManifest();
      } else if (msg.type === "shot_added" || msg.type === "shot_removed") {
        await refreshSessions();
        if (state.activeSession && state.activeSession.id === msg.session_id) {
          await selectSession(msg.session_id);
        }
      } else if (msg.type === "stitch_progress") {
        if (state.activeSession && state.activeSession.id === msg.session_id) {
          showProgressView(msg);
        }
      } else if (msg.type === "stitch_complete") {
        await refreshSessions();
        if (state.activeSession && state.activeSession.id === msg.session_id) {
          state.forceEditView = false;
          await selectSession(msg.session_id);
        }
      } else if (msg.type === "stitch_error") {
        await refreshSessions();
        if (state.activeSession && state.activeSession.id === msg.session_id) {
          alert("Stitch failed: " + (msg.error || "Unknown error"));
          await selectSession(msg.session_id);
        }
      }
    } catch {
      // ignore
    }
  };
}

// --- Actions ---
async function runDemo() {
  const resp = await fetch("/api/demo/create?plan_id=swivel_12&quality=high&auto_stitch=true", {
    method: "POST",
  });
  const s = await resp.json();
  await refreshSessions();
  if (s && s.id) {
    state.forceEditView = false;
    await selectSession(s.id);
  }
}

async function uploadFilesToActiveSession(files) {
  const arr = Array.from(files).filter((f) => f.type.startsWith("image/") || /\.(jpg|jpeg|png|webp)$/i.test(f.name));
  if (arr.length === 0) return;

  if (!state.activeSession) {
    const resp = await fetch("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "Uploaded Photo Set", plan_id: "swivel_12" }),
    });
    state.activeSession = await resp.json();
  }
  const sid = state.activeSession.id;
  arr.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));

  for (let i = 0; i < arr.length; i++) {
    const file = arr[i];
    const meta = encodeURIComponent(JSON.stringify({ index: i, has_gyro: false }));
    await fetch(`/api/sessions/${sid}/shots`, {
      method: "POST",
      headers: {
        "Content-Type": file.type || "image/jpeg",
        "X-Shot-Meta": meta,
      },
      body: file,
    });
  }
  state.forceEditView = true;
  await refreshSessions();
  await selectSession(sid);
}

function setModeButtonActive(mode) {
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.classList.toggle("btn-primary", btn.dataset.mode === mode);
  });
}

// --- Wire DOM Events ---
$("copyUrlBtn").onclick = () => {
  navigator.clipboard?.writeText($("captureUrlText").textContent);
  $("copyUrlBtn").textContent = "Copied!";
  setTimeout(() => ($("copyUrlBtn").textContent = "Copy HTTPS Link"), 1500);
};

$("adbReverseBtn").onclick = async () => {
  const res = await fetch("/api/adb/reverse", { method: "POST" });
  const data = await res.json();
  if (data.ok) {
    $("adbBadge").textContent = "USB: Tunneled";
    $("adbBadge").className = "pill ok";
    $("adbHint").innerHTML = `USB Tunnel Active! Open on Android Chrome: <a href="${data.capture_url}" target="_blank" style="color:#67e8f9;">${data.capture_url}</a>`;
  } else {
    $("adbHint").textContent = data.error || "No USB Android device found.";
  }
};

$("openTourBtn").onclick = () => {
  showTourView();
};

$("tourAutoAlignBtn").onclick = async () => {
  const m = state.tourManifest;
  if (!m) return;
  const btn = $("tourAutoAlignBtn");
  btn.disabled = true;
  btn.textContent = "Aligning...";
  try {
    const resp = await fetch(`/api/tours/${encodeURIComponent(m.tour_id)}/auto-align`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        anchor_spot_id: state.selectedSpotId || "central_hall_1",
        snap_manhattan: true,
      }),
    });
    if (resp.ok) {
      const data = await resp.json();
      if (data.manifest) state.tourManifest = data.manifest;
      renderTourView();
      const count = Object.keys(data.aligned_headings || {}).length;
      const pairs = (data.pair_results || []).length;
      btn.textContent = `Aligned ${count} (${pairs} pairs) ✓`;
      setTimeout(() => (btn.textContent = "🧭 Auto-Align Headings"), 2500);
      return;
    }
  } finally {
    btn.disabled = false;
    if (btn.textContent === "Aligning...") {
      btn.textContent = "🧭 Auto-Align Headings";
    }
  }
};

$("tourStitchAllBtn").onclick = async () => {
  const m = state.tourManifest;
  if (!m) return;
  const parallaxOn = $("cfgParallax").checked;
  const cfg = {
    quality: $("cfgQuality").value || "ultra",
    engine: $("cfgEngine").value || "sphere-pro",
    polar_fill: $("cfgPolar").value || "smooth",
    seam_method: $("cfgSeam").value || "graphcut",
    horizon_lock: $("cfgHorizon").checked,
    vignette_compensate: $("cfgVignette").checked,
    parallax_refine: parallaxOn,
    optical_flow_seams: parallaxOn,
    bottom_trim_pct: Number($("cfgBottomTrim").value || 6),
  };
  const resp = await fetch(`/api/tours/${encodeURIComponent(m.tour_id)}/stitch-all`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(cfg),
  });
  if (resp.ok) {
    const res = await resp.json();
    if (res.manifest) state.tourManifest = res.manifest;
    renderTourView();
    if ((res.queued_spot_ids || []).length === 0) {
      alert("No unstitched spots with >=2 photos queued.");
    }
  }
};

$("inspSaveBtn").onclick = async () => {
  const m = state.tourManifest;
  if (!m || !state.selectedSpotId) return;
  const resp = await fetch(
    `/api/tours/${encodeURIComponent(m.tour_id)}/spots/${encodeURIComponent(state.selectedSpotId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        label: $("inspLabel").value.trim(),
        notes: $("inspNotes").value,
        north_offset_deg: Number($("inspNorthOffset").value || 0),
      }),
    }
  );
  if (resp.ok) {
    state.tourManifest = await resp.json();
    renderTourView();
    $("inspSaveBtn").textContent = "Saved ✓";
    setTimeout(() => ($("inspSaveBtn").textContent = "Save Spot"), 1200);
  }
};

$("inspQrBtn").onclick = () => {
  if (!state.tourManifest || !state.selectedSpotId) return;
  updateQrForSession(null, { tourId: state.tourManifest.tour_id, spotId: state.selectedSpotId });
};

$("inspOpenSessionBtn").onclick = async () => {
  const m = state.tourManifest;
  if (!m || !state.selectedSpotId) return;
  const node = (m.nodes || []).find((n) => n.spot_id === state.selectedSpotId);
  if (node && node.session_id) {
    state.forceEditView = false;
    await selectSession(node.session_id);
  }
};

$("inspLinkSessionBtn").onclick = async () => {
  const m = state.tourManifest;
  const sid = $("inspLinkSessionSelect").value;
  if (!m || !state.selectedSpotId || !sid) return;
  const resp = await fetch(
    `/api/tours/${encodeURIComponent(m.tour_id)}/spots/${encodeURIComponent(state.selectedSpotId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sid }),
    }
  );
  if (resp.ok) {
    state.tourManifest = await resp.json();
    await refreshSessions();
    renderTourView();
  }
};

$("inspUnlinkBtn").onclick = async () => {
  const m = state.tourManifest;
  if (!m || !state.selectedSpotId) return;
  const resp = await fetch(
    `/api/tours/${encodeURIComponent(m.tour_id)}/spots/${encodeURIComponent(state.selectedSpotId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ unlink_session: true }),
    }
  );
  if (resp.ok) {
    state.tourManifest = await resp.json();
    await refreshSessions();
    renderTourView();
  }
};

$("addSpotBtn").onclick = () => {
  const m = state.tourManifest;
  const sel = $("spotModalConnect");
  sel.innerHTML = `<option value="">-- Optional neighbor link --</option>`;
  if (m && Array.isArray(m.nodes)) {
    m.nodes.forEach((n) => {
      const opt = document.createElement("option");
      opt.value = n.spot_id;
      opt.textContent = `${n.code} — ${n.label}`;
      if (n.spot_id === state.selectedSpotId) opt.selected = true;
      sel.appendChild(opt);
    });
  }
  $("spotModal").classList.add("open");
};
$("spotModalCancel").onclick = () => $("spotModal").classList.remove("open");
$("spotModalCreate").onclick = async () => {
  const m = state.tourManifest;
  if (!m) return;
  const conn = $("spotModalConnect").value;
  const resp = await fetch(`/api/tours/${encodeURIComponent(m.tour_id)}/spots`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      code: $("spotModalCode").value.trim() || "EXT-1",
      label: $("spotModalLabel").value.trim() || "Custom Hallway Spot",
      zone_id: "central_hall",
      x: Number($("spotModalX").value || 0.5),
      y: Number($("spotModalY").value || 0.5),
      connect_to: conn ? [conn] : [],
    }),
  });
  if (resp.ok) {
    state.tourManifest = await resp.json();
    const nodes = state.tourManifest.nodes || [];
    if (nodes.length > 0) state.selectedSpotId = nodes[nodes.length - 1].spot_id;
    $("spotModal").classList.remove("open");
    renderTourView();
  }
};

$("newSessionBtn").onclick = () => $("newModal").classList.add("open");
$("welcomeNewBtn").onclick = () => $("newModal").classList.add("open");
$("modalCancel").onclick = () => $("newModal").classList.remove("open");
$("modalCreate").onclick = async () => {
  const title = $("modalTitle").value.trim() || "Swivel 360°";
  const plan_id = $("modalPlan").value;
  const resp = await fetch("/api/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, plan_id }),
  });
  const s = await resp.json();
  $("newModal").classList.remove("open");
  state.forceEditView = true;
  await refreshSessions();
  await selectSession(s.id);
};

$("demoBtn").onclick = runDemo;
$("welcomeDemoBtn").onclick = runDemo;

$("folderInput").onchange = (e) => uploadFilesToActiveSession(e.target.files);
const dz = $("dropzone");
dz.ondragover = (e) => {
  e.preventDefault();
  dz.classList.add("dragover");
};
dz.ondragleave = () => dz.classList.remove("dragover");
dz.ondrop = (e) => {
  e.preventDefault();
  dz.classList.remove("dragover");
  uploadFilesToActiveSession(e.dataTransfer.files);
};

$("deleteSessionBtn").onclick = async () => {
  if (!state.activeSession) return;
  await fetch(`/api/sessions/${state.activeSession.id}`, { method: "DELETE" });
  state.activeSession = null;
  await refreshSessions();
  if (state.sessions.length > 0) selectSession(state.sessions[0].id);
  else showPanel("welcome");
};

$("stitchBtn").onclick = async () => {
  if (!state.activeSession) return;
  const parallaxOn = $("cfgParallax").checked;
  const cfg = {
    quality: $("cfgQuality").value,
    engine: $("cfgEngine").value,
    polar_fill: $("cfgPolar").value,
    seam_method: $("cfgSeam").value,
    horizon_lock: $("cfgHorizon").checked,
    vignette_compensate: $("cfgVignette").checked,
    parallax_refine: parallaxOn,
    optical_flow_seams: parallaxOn,
    bottom_trim_pct: Number($("cfgBottomTrim").value || 6),
  };
  const resp = await fetch(`/api/sessions/${state.activeSession.id}/stitch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(cfg),
  });
  if (resp.ok) {
    showProgressView({ stage: "queued", percent: 2, message: "Starting stitch pipeline..." });
  }
};

document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.onclick = () => {
    if (!state.viewer) return;
    state.viewer.setMode(btn.dataset.mode);
    setModeButtonActive(btn.dataset.mode);
  };
});

$("seamToggleBtn").onclick = () => {
  if (!state.viewer) return;
  state.seamActive = !state.seamActive;
  state.viewer.setSeamOpacity(state.seamActive ? 0.85 : 0.0);
  $("seamToggleBtn").classList.toggle("btn-primary", state.seamActive);
};

$("autoSpinBtn").onclick = () => {
  if (!state.viewer) return;
  state.viewer.autoRotate = !state.viewer.autoRotate;
  $("autoSpinBtn").classList.toggle("btn-primary", state.viewer.autoRotate);
};

$("fullscreenBtn").onclick = () => {
  const el = $("viewerPanel");
  if (!document.fullscreenElement) el.requestFullscreen?.();
  else document.exitFullscreen?.();
};

$("toggleDiagBtn").onclick = () => $("diagDrawer").classList.toggle("open");
$("closeDiagBtn").onclick = () => $("diagDrawer").classList.remove("open");
$("reStitchViewBtn").onclick = () => {
  if (!state.activeSession) return;
  state.forceEditView = true;
  showCaptureView(state.activeSession);
};

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

init();
