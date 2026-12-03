/**
 * Shared architectural 4-aisle office floor-plan SVG renderer for Capture PWA & Studio.
 */

const SVG_NS = "http://www.w3.org/2000/svg";

const STATUS_STYLE = {
  stitched: { fill: "#10b981", stroke: "#a7f3d0", text: "#031510", label: "360° Ready" },
  captured: { fill: "#f59e0b", stroke: "#fde68a", text: "#1c1002", label: "Captured" },
  stitching: { fill: "#06b6d4", stroke: "#a5f3fc", text: "#02161b", label: "Stitching" },
  capturing: { fill: "#38bdf8", stroke: "#bae6fd", text: "#041624", label: "Active" },
  failed: { fill: "#ef4444", stroke: "#fecaca", text: "#250606", label: "Failed" },
  pending: { fill: "#1e293b", stroke: "#64748b", text: "#cbd5e1", label: "Not Captured" },
};

const AISLE_BLOCKS = [
  {
    zoneId: "aisle_1",
    title: "AISLE 1 (LEFT FRONT)",
    hallX: 54,
    hallW: 302,
    hallY: 344,
    hallH: 60,
    topOffices: ["1E", "1C", "1A"],
    botOffices: ["1F", "1D", "1B"],
    titleX: 196,
    titleY: 468,
    dir: "left",
  },
  {
    zoneId: "aisle_2",
    title: "AISLE 2 (RIGHT FRONT)",
    hallX: 464,
    hallW: 302,
    hallY: 344,
    hallH: 60,
    topOffices: ["2A", "2C", "2E"],
    botOffices: ["2B", "2D", "2F"],
    titleX: 624,
    titleY: 468,
    dir: "right",
  },
  {
    zoneId: "aisle_3",
    title: "AISLE 3 (LEFT BACK)",
    hallX: 54,
    hallW: 302,
    hallY: 116,
    hallH: 60,
    topOffices: ["3E", "3C", "3A"],
    botOffices: ["3F", "3D", "3B"],
    titleX: 196,
    titleY: 56,
    dir: "left",
  },
  {
    zoneId: "aisle_4",
    title: "AISLE 4 (RIGHT BACK)",
    hallX: 464,
    hallW: 302,
    hallY: 116,
    hallH: 60,
    topOffices: ["4A", "4C", "4E"],
    botOffices: ["4B", "4D", "4F"],
    titleX: 624,
    titleY: 56,
    dir: "right",
  },
];

function svgEl(tag, attrs = {}, textContent = null) {
  const el = document.createElementNS(SVG_NS, tag);
  Object.entries(attrs).forEach(([k, v]) => {
    if (v !== null && v !== undefined) el.setAttribute(k, String(v));
  });
  if (textContent !== null) el.textContent = textContent;
  return el;
}

function buildFovConeD(cx, cy, worldYawDeg, fovDeg = 76, radius = 56) {
  const halfRad = (Math.max(20, Math.min(130, fovDeg)) * 0.5 * Math.PI) / 180.0;
  const dirRad = ((worldYawDeg - 90.0) * Math.PI) / 180.0;
  const a1 = dirRad - halfRad;
  const a2 = dirRad + halfRad;
  const x1 = cx + Math.cos(a1) * radius;
  const y1 = cy + Math.sin(a1) * radius;
  const x2 = cx + Math.cos(a2) * radius;
  const y2 = cy + Math.sin(a2) * radius;
  return `M ${cx.toFixed(1)} ${cy.toFixed(1)} L ${x1.toFixed(1)} ${y1.toFixed(1)} A ${radius} ${radius} 0 0 1 ${x2.toFixed(1)} ${y2.toFixed(1)} Z`;
}

export function updateFloorplanFovCone(containerEl, manifest, fovCone) {
  if (!containerEl || !manifest || !fovCone) return false;
  const coneEl = containerEl.querySelector("#fpFovCone");
  if (!coneEl) return false;
  const node = (manifest.nodes || []).find((n) => n.spot_id === fovCone.spotId);
  if (!node) return false;
  const cx = node.floorplan_pos.x * 820;
  const cy = node.floorplan_pos.y * 520;
  coneEl.setAttribute("d", buildFovConeD(cx, cy, fovCone.worldYawDeg || 0, fovCone.fovDeg || 76));
  coneEl.style.display = "block";
  return true;
}

export function renderOfficeFloorplanSvg(
  containerEl,
  manifest,
  { selectedSpotId = null, onSelectSpot = null, compact = false, fovCone = null } = {}
) {
  if (!containerEl) return;
  containerEl.innerHTML = "";
  if (!manifest || !Array.isArray(manifest.nodes)) return;

  const W = 820;
  const H = 520;
  const nodes = manifest.nodes;
  const nodeMap = new Map(nodes.map((n) => [n.spot_id, n]));
  const nextSpotId = manifest.summary && manifest.summary.next_recommended_spot_id;

  const svg = svgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    role: "img",
    "aria-label": manifest.title || "Office 4-Aisle Floor Plan",
    style: "width:100%; height:auto; display:block; user-select:none;",
  });

  // Subtle architectural grid background + pulse animation
  const defs = svgEl("defs");
  const pat = svgEl("pattern", { id: "fpGrid", width: 26, height: 26, patternUnits: "userSpaceOnUse" });
  pat.appendChild(
    svgEl("path", {
      d: "M 26 0 L 0 0 0 26",
      fill: "none",
      stroke: "rgba(148,163,184,0.08)",
      "stroke-width": 1,
    })
  );
  defs.appendChild(pat);

  const styleEl = svgEl("style");
  styleEl.textContent = `
    @keyframes fpPulse {
      0% { transform: scale(1); opacity: 0.85; }
      70% { transform: scale(1.42); opacity: 0.0; }
      100% { transform: scale(1.42); opacity: 0.0; }
    }
    .fp-pulse { transform-box: fill-box; transform-origin: center; animation: fpPulse 1.8s ease-out infinite; }
    .fp-node { cursor: pointer; }
    .fp-node:hover circle.fp-pin { filter: brightness(1.18); }
  `;
  defs.appendChild(styleEl);
  svg.appendChild(defs);

  // Outer Blueprint Board
  svg.appendChild(
    svgEl("rect", {
      x: 4,
      y: 4,
      width: W - 8,
      height: H - 8,
      rx: 18,
      fill: "#09111d",
      stroke: "rgba(56, 189, 248, 0.25)",
      "stroke-width": 1.5,
    })
  );
  svg.appendChild(svgEl("rect", { x: 4, y: 4, width: W - 8, height: H - 8, rx: 18, fill: "url(#fpGrid)" }));

  // Compass Rose (Top Center-Right) showing Shot 1 = Building North ↑
  const cg = svgEl("g", { transform: "translate(495, 42)" });
  cg.appendChild(
    svgEl("rect", {
      x: -22,
      y: -18,
      width: 142,
      height: 36,
      rx: 10,
      fill: "rgba(15, 23, 42, 0.86)",
      stroke: "rgba(34, 211, 238, 0.35)",
      "stroke-width": 1,
    })
  );
  cg.appendChild(svgEl("polygon", { points: "0,-11 -6,5 0,1 6,5", fill: "#22d3ee" }));
  cg.appendChild(
    svgEl(
      "text",
      {
        x: 15,
        y: -2,
        fill: "#67e8f9",
        "font-size": 10.5,
        "font-weight": 700,
        "font-family": "system-ui, sans-serif",
      },
      "N ↑ SHOT 1 = 0°"
    )
  );
  cg.appendChild(
    svgEl(
      "text",
      {
        x: 15,
        y: 11,
        fill: "#94a3b8",
        "font-size": 9.2,
        "font-family": "system-ui, sans-serif",
      },
      "Zero Gyro facing Up Hall"
    )
  );
  svg.appendChild(cg);

  // Hallways Layer: Central Hall + 4 branching corridors
  const corridorGroup = svgEl("g");
  corridorGroup.appendChild(
    svgEl("rect", {
      x: 356,
      y: 48,
      width: 108,
      height: 432,
      rx: 12,
      fill: "rgba(30, 41, 59, 0.72)",
      stroke: "rgba(148, 163, 184, 0.32)",
      "stroke-width": 1.5,
    })
  );

  // Central Hall Label & Entrance indicator
  corridorGroup.appendChild(
    svgEl(
      "text",
      {
        x: 410,
        y: 266,
        fill: "rgba(148, 163, 184, 0.48)",
        "font-size": 11,
        "font-weight": 700,
        "letter-spacing": "0.14em",
        "text-anchor": "middle",
        "font-family": "system-ui, sans-serif",
      },
      "CENTRAL HALL"
    )
  );
  corridorGroup.appendChild(
    svgEl(
      "text",
      {
        x: 410,
        y: 496,
        fill: "#64748b",
        "font-size": 10,
        "font-weight": 700,
        "text-anchor": "middle",
        "font-family": "system-ui, sans-serif",
      },
      "↑ HALL ENTRY (SOUTH)"
    )
  );

  // 4 Aisles + 24 Office Bays (6 per aisle)
  AISLE_BLOCKS.forEach((b) => {
    corridorGroup.appendChild(
      svgEl("rect", {
        x: b.hallX,
        y: b.hallY,
        width: b.hallW,
        height: b.hallH,
        rx: 10,
        fill: "rgba(30, 41, 59, 0.72)",
        stroke: "rgba(148, 163, 184, 0.3)",
        "stroke-width": 1.4,
      })
    );
    // Seam-merge connector patch onto Central Hall
    corridorGroup.appendChild(
      svgEl("rect", {
        x: b.dir === "left" ? 350 : 458,
        y: b.hallY + 2,
        width: 12,
        height: b.hallH - 4,
        fill: "rgba(30, 41, 59, 0.92)",
      })
    );

    const bayW = 92;
    const bayH = 38;
    const gap = 8;
    const startX = b.hallX + 8;

    const drawBay = (label, idx, isTop) => {
      const rx = startX + idx * (bayW + gap);
      const ry = isTop ? b.hallY - bayH - 5 : b.hallY + b.hallH + 5;
      corridorGroup.appendChild(
        svgEl("rect", {
          x: rx,
          y: ry,
          width: bayW,
          height: bayH,
          rx: 7,
          fill: "rgba(15, 23, 42, 0.85)",
          stroke: "rgba(148, 163, 184, 0.22)",
          "stroke-width": 1.1,
        })
      );
      // Door notch toward hallway
      corridorGroup.appendChild(
        svgEl("rect", {
          x: rx + bayW * 0.5 - 9,
          y: isTop ? ry + bayH - 2 : ry - 2,
          width: 18,
          height: 4,
          fill: "rgba(56, 189, 248, 0.45)",
        })
      );
      corridorGroup.appendChild(
        svgEl(
          "text",
          {
            x: rx + bayW * 0.5,
            y: ry + bayH * 0.5 + 4,
            fill: "#94a3b8",
            "font-size": 11.5,
            "font-weight": 700,
            "text-anchor": "middle",
            "font-family": "ui-monospace, monospace",
          },
          `Office ${label}`
        )
      );
    };

    b.topOffices.forEach((lbl, idx) => drawBay(lbl, idx, true));
    b.botOffices.forEach((lbl, idx) => drawBay(lbl, idx, false));

    corridorGroup.appendChild(
      svgEl(
        "text",
        {
          x: b.titleX,
          y: b.titleY,
          fill: "#7dd3fc",
          "font-size": 11,
          "font-weight": 700,
          "letter-spacing": "0.06em",
          "text-anchor": "middle",
          "font-family": "system-ui, sans-serif",
        },
        b.title
      )
    );
  });

  svg.appendChild(corridorGroup);

  // Navigation Graph Edges
  const edgeGroup = svgEl("g");
  const drawnPairs = new Set();
  nodes.forEach((n) => {
    const x1 = n.floorplan_pos.x * W;
    const y1 = n.floorplan_pos.y * H;
    (n.links || []).forEach((lnk) => {
      const nb = nodeMap.get(lnk.to_spot_id);
      if (!nb) return;
      const key = n.spot_id < nb.spot_id ? `${n.spot_id}|${nb.spot_id}` : `${nb.spot_id}|${n.spot_id}`;
      if (drawnPairs.has(key)) return;
      drawnPairs.add(key);
      const x2 = nb.floorplan_pos.x * W;
      const y2 = nb.floorplan_pos.y * H;
      const isHighlighted = selectedSpotId && (n.spot_id === selectedSpotId || nb.spot_id === selectedSpotId);
      const bothStitched = n.status === "stitched" && nb.status === "stitched";
      edgeGroup.appendChild(
        svgEl("line", {
          x1,
          y1,
          x2,
          y2,
          stroke: isHighlighted
            ? "#22d3ee"
            : bothStitched
            ? "rgba(16, 185, 129, 0.6)"
            : "rgba(148, 163, 184, 0.35)",
          "stroke-width": isHighlighted ? 3.2 : 2.0,
          "stroke-dasharray": bothStitched ? null : "6 4",
        })
      );
    });
  });
  svg.appendChild(edgeGroup);

  // Live 3D camera FOV cone layer (updated cleanly at 60fps via updateFloorplanFovCone)
  const conePath = svgEl("path", {
    id: "fpFovCone",
    d: "",
    fill: "rgba(34, 211, 238, 0.24)",
    stroke: "rgba(103, 232, 249, 0.72)",
    "stroke-width": 1.3,
    style: "pointer-events:none; display:none;",
  });
  if (fovCone && fovCone.spotId) {
    const fn = nodeMap.get(fovCone.spotId);
    if (fn) {
      conePath.setAttribute(
        "d",
        buildFovConeD(fn.floorplan_pos.x * W, fn.floorplan_pos.y * H, fovCone.worldYawDeg || 0, fovCone.fovDeg || 76)
      );
      conePath.style.display = "block";
    }
  }
  svg.appendChild(conePath);

  // Capture Spot Pins
  const pinGroup = svgEl("g");
  nodes.forEach((n) => {
    const cx = n.floorplan_pos.x * W;
    const cy = n.floorplan_pos.y * H;
    const isSelected = n.spot_id === selectedSpotId;
    const isNext = n.spot_id === nextSpotId;
    const st = STATUS_STYLE[n.status] || STATUS_STYLE.pending;
    const r = compact ? 18 : 16;

    const g = svgEl("g", {
      class: "fp-node",
      "data-spot-id": n.spot_id,
      transform: `translate(${cx}, ${cy})`,
    });

    if (isSelected || isNext) {
      g.appendChild(
        svgEl("circle", {
          cx: 0,
          cy: 0,
          r: r + 7,
          fill: "none",
          stroke: isSelected ? "#22d3ee" : "#10b981",
          "stroke-width": 2.4,
          class: "fp-pulse",
        })
      );
    }

    if (isSelected) {
      g.appendChild(
        svgEl("circle", {
          cx: 0,
          cy: 0,
          r: r + 4.5,
          fill: "none",
          stroke: "#22d3ee",
          "stroke-width": 2.6,
        })
      );
    }

    // North orientation notch above circle (indicates Shot 1 = 0 deg)
    g.appendChild(
      svgEl("polygon", {
        points: `0,${-r - 6} -4,${-r + 1} 4,${-r + 1}`,
        fill: isSelected ? "#67e8f9" : st.stroke,
      })
    );

    g.appendChild(
      svgEl("circle", {
        cx: 0,
        cy: 0,
        r,
        class: "fp-pin",
        fill: st.fill,
        stroke: st.stroke,
        "stroke-width": 2,
      })
    );

    g.appendChild(
      svgEl(
        "text",
        {
          x: 0,
          y: 4,
          fill: st.text,
          "font-size": compact ? 10.5 : 9.8,
          "font-weight": 800,
          "text-anchor": "middle",
          "font-family": "ui-monospace, monospace",
        },
        n.code
      )
    );

    // Small status / shot count pill underneath pin
    const subTxt =
      n.status === "stitched"
        ? "✓ 360°"
        : n.shot_count > 0
        ? `${n.shot_count} shots`
        : isNext
        ? "NEXT"
        : `#${n.order}`;
    g.appendChild(
      svgEl(
        "text",
        {
          x: 0,
          y: r + 13,
          fill: isSelected ? "#67e8f9" : n.status === "stitched" ? "#6ee7b7" : "#94a3b8",
          "font-size": 9.2,
          "font-weight": 700,
          "text-anchor": "middle",
          "font-family": "system-ui, sans-serif",
        },
        subTxt
      )
    );

    if (typeof onSelectSpot === "function") {
      g.addEventListener("click", () => onSelectSpot(n.spot_id));
    }
    pinGroup.appendChild(g);
  });
  svg.appendChild(pinGroup);

  // Bottom Legend
  const legendItems = [
    { color: STATUS_STYLE.pending.fill, border: STATUS_STYLE.pending.stroke, text: "Not Captured" },
    { color: STATUS_STYLE.captured.fill, border: STATUS_STYLE.captured.stroke, text: "Photos Ready" },
    { color: STATUS_STYLE.stitching.fill, border: STATUS_STYLE.stitching.stroke, text: "Stitching" },
    { color: STATUS_STYLE.stitched.fill, border: STATUS_STYLE.stitched.stroke, text: "360° Ready" },
  ];
  const lg = svgEl("g", { transform: "translate(24, 496)" });
  let lx = 0;
  legendItems.forEach((it) => {
    lg.appendChild(svgEl("circle", { cx: lx + 6, cy: -4, r: 5, fill: it.color, stroke: it.border, "stroke-width": 1.3 }));
    lg.appendChild(
      svgEl(
        "text",
        { x: lx + 16, y: 0, fill: "#94a3b8", "font-size": 9.8, "font-family": "system-ui, sans-serif" },
        it.text
      )
    );
    lx += 94;
  });
  svg.appendChild(lg);

  containerEl.appendChild(svg);
}
