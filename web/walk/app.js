import { renderOfficeFloorplanSvg, updateFloorplanFovCone } from "/shared/floorplan.js";
import { angularDiffDeg, wrapDeg360 } from "/shared/orientation.js";
import { StreetView3DWalker } from "/shared/streetview3d.js";

const $ = (id) => document.getElementById(id);

const state = {
  tourId: "office_4_aisles_main",
  manifest: null,
  currentSpotId: null,
  walker: null,
  isTransitioning: false,
  hoverLink: null,
};

function getNode(spotId) {
  if (!state.manifest || !Array.isArray(state.manifest.nodes)) return null;
  return state.manifest.nodes.find((n) => n.spot_id === spotId) || null;
}

function compassLabel(deg) {
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  const idx = Math.round(wrapDeg360(deg) / 45.0) % 8;
  return `${Math.round(wrapDeg360(deg))}° ${dirs[idx]}`;
}

async function loadManifestAndInit() {
  const sysRes = await fetch("/api/system");
  const sys = await sysRes.json();
  const params = new URLSearchParams(window.location.search);
  state.tourId = params.get("tour") || sys.default_tour_id || "office_4_aisles_main";
  const reqSpotId = params.get("spot");

  const tRes = await fetch(`/api/tours/${encodeURIComponent(state.tourId)}`);
  if (!tRes.ok) {
    $("walkSpotTitle").textContent = "Tour not found";
    return;
  }
  state.manifest = await tRes.json();
  const nodes = state.manifest.nodes || [];
  const stitched = nodes.filter((n) => n.status === "stitched");

  if (reqSpotId && getNode(reqSpotId)?.status === "stitched") {
    state.currentSpotId = reqSpotId;
  } else if (getNode("central_hall_1")?.status === "stitched") {
    state.currentSpotId = "central_hall_1";
  } else if (stitched.length > 0) {
    state.currentSpotId = stitched[0].spot_id;
  } else if (nodes.length > 0) {
    state.currentSpotId = nodes[0].spot_id;
  }

  state.walker = new StreetView3DWalker($("walkCanvas"), {
    worldYawDeg: 0,
    pitchDeg: -4,
    fovDeg: 78,
    onCameraChange: onCameraFrame,
  });

  if (state.currentSpotId) {
    await enterSpot(state.currentSpotId, null);
  }
  connectWS();
}

function onCameraFrame(walker) {
  const wy = wrapDeg360(walker.worldYawDeg);
  $("walkHeadingVal").textContent = compassLabel(wy);
  // Rotate needle so Building North always points relative to viewer gaze: top of dial = forward gaze
  $("compassNeedle").style.transform = `rotate(${-wy}deg)`;

  if (state.manifest && state.currentSpotId) {
    updateFloorplanFovCone($("walkMinimapWrap"), state.manifest, {
      spotId: state.currentSpotId,
      worldYawDeg: wy,
      fovDeg: walker.fovDeg,
    });
  }
  updateFloorChevrons();
}

function spotAssets(node) {
  const prevUrl = (node.assets && node.assets.preview_api_url) || `/api/sessions/${node.session_id}/preview.jpg`;
  const fullUrl = (node.assets && node.assets.panorama_api_url) || `/api/sessions/${node.session_id}/panorama.jpg`;
  return { prevUrl, fullUrl };
}

function preloadNeighbors(node) {
  if (!node || !state.walker) return;
  (node.links || []).forEach((lnk) => {
    const nb = getNode(lnk.to_spot_id);
    if (nb && nb.status === "stitched" && nb.session_id) {
      const { prevUrl } = spotAssets(nb);
      state.walker.preloadSpot(nb.spot_id, prevUrl);
    }
  });
}

async function enterSpot(spotId, walkBearingDeg = null) {
  const node = getNode(spotId);
  if (!node) return;
  state.currentSpotId = spotId;
  renderHudForNode(node);

  if (node.status === "stitched" && node.session_id) {
    const { prevUrl, fullUrl } = spotAssets(node);
    const northDeg = Number(node.north_offset_deg || 0);
    if (walkBearingDeg !== null) {
      state.isTransitioning = true;
      await state.walker.walkToNode(spotId, {
        previewUrl: prevUrl,
        fullUrl,
        northOffsetDeg: northDeg,
        walkBearingDeg,
        durationMs: 650,
      });
      state.isTransitioning = false;
    } else {
      await state.walker.setNode(spotId, {
        previewUrl: prevUrl,
        fullUrl,
        northOffsetDeg: northDeg,
      });
    }
    preloadNeighbors(node);
  }
}

async function walkAlongLink(lnk) {
  if (state.isTransitioning || !lnk) return;
  const nb = getNode(lnk.to_spot_id);
  if (!nb) return;
  if (nb.status !== "stitched") {
    $("calStatusMsg").textContent = `${nb.code} is ${nb.status} — waiting on stitcher.`;
    return;
  }
  await enterSpot(nb.spot_id, lnk.bearing_deg);
}

function renderHudForNode(node) {
  const summary = (state.manifest && state.manifest.summary) || {};
  $("walkSpotCode").textContent = node.code;
  $("walkSpotTitle").textContent = node.label;
  $("walkStitchedCount").textContent = `${summary.stitched_spots || 0}/${summary.total_spots || 0} ready`;

  const off = (node.nearby_offices || []).length
    ? `Offices: ${node.nearby_offices.join(", ")}`
    : "Central Hallway Junction";
  const noteTxt = node.notes ? ` • ${node.notes}` : "";
  $("walkOfficesMeta").textContent = off + noteTxt;

  const offDeg = Number(node.north_offset_deg || 0);
  $("calOffsetSlider").value = String(offDeg);
  $("calOffsetLabel").textContent = `${offDeg.toFixed(1)}°`;

  // Render interactive minimap
  renderOfficeFloorplanSvg($("walkMinimapWrap"), state.manifest, {
    selectedSpotId: node.spot_id,
    compact: true,
    fovCone: {
      spotId: node.spot_id,
      worldYawDeg: state.walker ? state.walker.worldYawDeg : 0,
      fovDeg: state.walker ? state.walker.fovDeg : 76,
    },
    onSelectSpot: async (targetId) => {
      if (targetId === state.currentSpotId) return;
      const target = getNode(targetId);
      if (!target || target.status !== "stitched") return;
      const direct = (node.links || []).find((l) => l.to_spot_id === targetId);
      if (direct) {
        await walkAlongLink(direct);
      } else {
        // Compute direct world bearing for teleport morph!
        const dx = (target.world_pos_m?.x || 0) - (node.world_pos_m?.x || 0);
        const dy = (target.world_pos_m?.y || 0) - (node.world_pos_m?.y || 0);
        const br = wrapDeg360((Math.atan2(dx, dy) * 180) / Math.PI);
        await enterSpot(targetId, br);
      }
    },
  });

  // Render quick neighbor buttons
  const quick = $("quickWalkBar");
  quick.innerHTML = "";
  (node.links || []).forEach((lnk) => {
    const nb = getNode(lnk.to_spot_id);
    if (!nb) return;
    const btn = document.createElement("button");
    btn.className = "btn";
    btn.style.cssText = "padding:7px 11px; font-size:12px;";
    btn.disabled = nb.status !== "stitched";
    btn.textContent = `→ ${nb.code} (${Math.round(lnk.bearing_deg)}°)`;
    btn.title = `${nb.label} (${lnk.distance_m}m)`;
    btn.onclick = () => walkAlongLink(lnk);
    quick.appendChild(btn);
  });

  rebuildFloorChevronElements(node);
}

let chevronEls = [];

function rebuildFloorChevronElements(node) {
  const overlay = $("floorOverlay");
  overlay.innerHTML = "";
  chevronEls = [];

  (node.links || []).forEach((lnk) => {
    const nb = getNode(lnk.to_spot_id);
    if (!nb) return;
    const ready = nb.status === "stitched";

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "floor-chevron" + (ready ? "" : " disabled");
    btn.innerHTML = `
      <div class="floor-chevron-disc">
        <svg class="floor-chevron-arrow" viewBox="0 0 24 24">
          <path d="M12 5l-7 7h4.2v7h5.6v-7H19l-7-7z"/>
        </svg>
      </div>
      <span class="floor-chevron-label">${nb.code} • ${lnk.distance_m}m${ready ? "" : ` (${nb.status})`}</span>
    `;
    btn.onclick = (e) => {
      e.stopPropagation();
      if (ready) walkAlongLink(lnk);
    };
    overlay.appendChild(btn);
    chevronEls.push({ lnk, nb, btn });
  });
  updateFloorChevrons();
}

function updateFloorChevrons() {
  if (!state.walker || chevronEls.length === 0) return;
  const w = $("walkCanvas").clientWidth || window.innerWidth;
  const h = $("walkCanvas").clientHeight || window.innerHeight;
  const wy = wrapDeg360(state.walker.worldYawDeg);

  chevronEls.forEach(({ lnk, btn }) => {
    const rad = (lnk.bearing_deg * Math.PI) / 180.0;
    // Place waypoint slightly in front on carpet plane (~2.35m along walk bearing, +1.35m eye-to-floor)
    const distVis = 2.35;
    const wx = Math.sin(rad) * distVis;
    const wy_floor = 1.35;
    const wz = Math.cos(rad) * distVis;

    const proj = state.walker.projectWorldPointToScreen(wx, wy_floor, wz);
    const inFront = proj.visible && proj.x > 40 && proj.x < w - 40 && proj.y > 70 && proj.y < h - 42;
    if (inFront) {
      btn.style.display = "flex";
      btn.style.left = `${proj.x}px`;
      btn.style.top = `${proj.y}px`;
      const isGazeAligned = Math.abs(angularDiffDeg(lnk.bearing_deg, wy)) < 18.0;
      btn.classList.toggle("locked", isGazeAligned);
    } else {
      btn.style.display = "none";
    }
  });
}

// --- Hovering Google Street View 3D Floor Pancake Cursor & Click-on-Floor Walk ---
const walkCanvas = $("walkCanvas");
walkCanvas.addEventListener("pointermove", (e) => {
  if (!state.walker || !state.currentSpotId || state.isTransitioning) {
    $("floorPancake").style.display = "none";
    return;
  }
  const ray = state.walker.screenToWorldRay(e.clientX, e.clientY);
  const node = getNode(state.currentSpotId);
  if (!node || ray.pitchDeg > -3.5) {
    $("floorPancake").style.display = "none";
    state.hoverLink = null;
    return;
  }
  // Pick closest connected stitched neighbor within +-55 deg of the floor ray bearing
  let best = null;
  let bestDiff = 55.0;
  (node.links || []).forEach((lnk) => {
    const nb = getNode(lnk.to_spot_id);
    if (!nb || nb.status !== "stitched") return;
    const d = Math.abs(angularDiffDeg(lnk.bearing_deg, ray.bearingDeg));
    if (d < bestDiff) {
      bestDiff = d;
      best = lnk;
    }
  });

  if (!best) {
    $("floorPancake").style.display = "none";
    state.hoverLink = null;
    return;
  }

  state.hoverLink = best;
  const pancake = $("floorPancake");
  pancake.style.display = "flex";
  pancake.style.left = `${e.clientX}px`;
  pancake.style.top = `${e.clientY}px`;
  const relArrow = angularDiffDeg(best.bearing_deg, state.walker.worldYawDeg);
  $("floorPancakeArrow").style.transform = `rotate(${relArrow}deg)`;
});

walkCanvas.addEventListener("pointerleave", () => {
  $("floorPancake").style.display = "none";
  state.hoverLink = null;
});

walkCanvas.addEventListener("click", () => {
  if (!state.walker || state.walker.wasDraggedRecently()) return;
  if (state.hoverLink) {
    walkAlongLink(state.hoverLink);
  }
});

// --- Keyboard Controls (W/Up = Step Forward, S/Down = Step Back, A/D/Left/Right = Look) ---
window.addEventListener("keydown", (e) => {
  if (["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
  if (!state.walker) return;
  const key = e.key.toLowerCase();
  if (key === "arrowleft" || key === "a") {
    state.walker.setCamera(state.walker.worldYawDeg - 10, state.walker.pitchDeg);
  } else if (key === "arrowright" || key === "d") {
    state.walker.setCamera(state.walker.worldYawDeg + 10, state.walker.pitchDeg);
  } else if (key === "m") {
    $("minimapShell").classList.toggle("collapsed");
  } else if (key === "c") {
    $("calDrawer").classList.toggle("open");
  } else if (key === "w" || key === "arrowup") {
    const node = getNode(state.currentSpotId);
    if (!node) return;
    const wy = wrapDeg360(state.walker.worldYawDeg);
    let best = null;
    let bestDiff = 68.0;
    (node.links || []).forEach((lnk) => {
      const nb = getNode(lnk.to_spot_id);
      if (!nb || nb.status !== "stitched") return;
      const d = Math.abs(angularDiffDeg(lnk.bearing_deg, wy));
      if (d < bestDiff) {
        bestDiff = d;
        best = lnk;
      }
    });
    if (best) walkAlongLink(best);
  } else if (key === "s" || key === "arrowdown") {
    const node = getNode(state.currentSpotId);
    if (!node) return;
    const backBearing = wrapDeg360(state.walker.worldYawDeg + 180);
    let best = null;
    let bestDiff = 68.0;
    (node.links || []).forEach((lnk) => {
      const nb = getNode(lnk.to_spot_id);
      if (!nb || nb.status !== "stitched") return;
      const d = Math.abs(angularDiffDeg(lnk.bearing_deg, backBearing));
      if (d < bestDiff) {
        bestDiff = d;
        best = lnk;
      }
    });
    if (best) walkAlongLink(best);
  }
});

// --- Calibration Actions ---
async function saveSpotNorthOffset(spotId, offsetDeg) {
  const resp = await fetch(
    `/api/tours/${encodeURIComponent(state.tourId)}/spots/${encodeURIComponent(spotId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ north_offset_deg: wrapDeg360(offsetDeg) }),
    }
  );
  if (resp.ok) {
    state.manifest = await resp.json();
    const cur = getNode(state.currentSpotId);
    if (cur && state.walker) {
      state.walker.setCurrentNorthOffset(cur.north_offset_deg);
      renderHudForNode(cur);
    }
  }
}

async function runAutoAlign(anchorSpotId = null, anchorNorthDeg = null) {
  $("walkAutoAlignBtn").disabled = true;
  $("calStatusMsg").textContent = "Matching shared office SIFT landmarks...";
  try {
    const payload = { snap_manhattan: true };
    if (anchorSpotId) payload.anchor_spot_id = anchorSpotId;
    if (anchorNorthDeg !== null) payload.anchor_north_offset_deg = wrapDeg360(anchorNorthDeg);

    const resp = await fetch(`/api/tours/${encodeURIComponent(state.tourId)}/auto-align`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      $("calStatusMsg").textContent = "Auto-align failed.";
      return;
    }
    const data = await resp.json();
    if (data.manifest) state.manifest = data.manifest;
    const count = Object.keys(data.aligned_headings || {}).length;
    $("calStatusMsg").textContent = `Aligned ${count} spot headings!`;

    const cur = getNode(state.currentSpotId);
    if (cur && state.walker) {
      state.walker.setCurrentNorthOffset(cur.north_offset_deg);
      // Snap camera gently back onto Building North so user sees calibration result immediately
      renderHudForNode(cur);
    }
  } finally {
    $("walkAutoAlignBtn").disabled = false;
  }
}

function computeCurrentViewAsNorthOffset() {
  const node = getNode(state.currentSpotId);
  if (!node || !state.walker) return 0;
  // View ray currently sees panorama azimuth = worldYawDeg - currNorthDeg. Making this ray = 0° North sets offset:
  const panoAz = wrapDeg360(state.walker.worldYawDeg - (Number(node.north_offset_deg) || 0));
  return wrapDeg360(-panoAz);
}

$("calOffsetSlider").oninput = () => {
  const v = Number($("calOffsetSlider").value || 0);
  $("calOffsetLabel").textContent = `${v.toFixed(1)}°`;
  if (state.walker) state.walker.setCurrentNorthOffset(v);
};
$("calSaveOffsetBtn").onclick = () => {
  if (!state.currentSpotId) return;
  saveSpotNorthOffset(state.currentSpotId, Number($("calOffsetSlider").value || 0));
  $("calStatusMsg").textContent = "Offset saved ✓";
};
$("calSetNorthBtn").onclick = async () => {
  if (!state.currentSpotId) return;
  const newNorth = computeCurrentViewAsNorthOffset();
  state.walker.setCamera(0, state.walker.pitchDeg);
  await saveSpotNorthOffset(state.currentSpotId, newNorth);
  $("calStatusMsg").textContent = `Saved North = ${newNorth.toFixed(1)}°`;
};
$("calSetAndAlignBtn").onclick = async () => {
  if (!state.currentSpotId) return;
  const newNorth = computeCurrentViewAsNorthOffset();
  state.walker.setCamera(0, state.walker.pitchDeg);
  await runAutoAlign(state.currentSpotId, newNorth);
};
$("walkAutoAlignBtn").onclick = () => runAutoAlign(state.currentSpotId, null);
$("walkCalToggleBtn").onclick = () => $("calDrawer").classList.toggle("open");
$("calCloseBtn").onclick = () => $("calDrawer").classList.remove("open");

$("toggleMinimapBtn").onclick = () => {
  const shell = $("minimapShell");
  const collapsed = shell.classList.toggle("collapsed");
  $("toggleMinimapBtn").textContent = collapsed ? "Map (M)" : "Hide (M)";
};

$("walkFullscreenBtn").onclick = () => {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen?.();
  else document.exitFullscreen?.();
};

function connectWS() {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${window.location.host}/ws/global`);
  ws.onmessage = async (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === "tour_updated" && msg.tour_id === state.tourId) {
        const res = await fetch(`/api/tours/${encodeURIComponent(state.tourId)}`);
        if (res.ok) {
          state.manifest = await res.json();
          const cur = getNode(state.currentSpotId);
          if (cur) renderHudForNode(cur);
        }
      }
    } catch {
      // ignore
    }
  };
  ws.onclose = () => setTimeout(connectWS, 2000);
}

loadManifestAndInit();
