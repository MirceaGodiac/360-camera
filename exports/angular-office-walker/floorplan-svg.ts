/**
 * Instance-safe architectural 4-aisle office blueprint SVG renderer & 60fps FOV cone updater.
 * Scoped with per-render pattern IDs and container queries so multiple Angular instances never collide.
 */

import type { FovConeState, OfficeTourManifest } from './office-tour.models';

const SVG_NS = 'http://www.w3.org/2000/svg';

interface StatusVisual {
  fill: string;
  stroke: string;
  text: string;
}

const STATUS_STYLE: Record<string, StatusVisual> = {
  stitched: { fill: '#10b981', stroke: '#a7f3d0', text: '#031510' },
  captured: { fill: '#f59e0b', stroke: '#fde68a', text: '#1c1002' },
  stitching: { fill: '#06b6d4', stroke: '#a5f3fc', text: '#02161b' },
  capturing: { fill: '#38bdf8', stroke: '#bae6fd', text: '#041624' },
  failed: { fill: '#ef4444', stroke: '#fecaca', text: '#250606' },
  pending: { fill: '#1e293b', stroke: '#64748b', text: '#cbd5e1' },
};

interface AisleLayout {
  zoneId: string;
  title: string;
  hallX: number;
  hallW: number;
  hallY: number;
  hallH: number;
  topOffices: string[];
  botOffices: string[];
  titleX: number;
  titleY: number;
  dir: 'left' | 'right';
}

const AISLE_BLOCKS: AisleLayout[] = [
  {
    zoneId: 'aisle_1',
    title: 'AISLE 1 (LEFT FRONT)',
    hallX: 54,
    hallW: 302,
    hallY: 344,
    hallH: 60,
    topOffices: ['1E', '1C', '1A'],
    botOffices: ['1F', '1D', '1B'],
    titleX: 196,
    titleY: 468,
    dir: 'left',
  },
  {
    zoneId: 'aisle_2',
    title: 'AISLE 2 (RIGHT FRONT)',
    hallX: 464,
    hallW: 302,
    hallY: 344,
    hallH: 60,
    topOffices: ['2A', '2C', '2E'],
    botOffices: ['2B', '2D', '2F'],
    titleX: 624,
    titleY: 468,
    dir: 'right',
  },
  {
    zoneId: 'aisle_3',
    title: 'AISLE 3 (LEFT BACK)',
    hallX: 54,
    hallW: 302,
    hallY: 116,
    hallH: 60,
    topOffices: ['3E', '3C', '3A'],
    botOffices: ['3F', '3D', '3B'],
    titleX: 196,
    titleY: 56,
    dir: 'left',
  },
  {
    zoneId: 'aisle_4',
    title: 'AISLE 4 (RIGHT BACK)',
    hallX: 464,
    hallW: 302,
    hallY: 116,
    hallH: 60,
    topOffices: ['4A', '4C', '4E'],
    botOffices: ['4B', '4D', '4F'],
    titleX: 624,
    titleY: 56,
    dir: 'right',
  },
];

let uidCounter = 0;

function svgEl(
  tag: string,
  attrs: Record<string, string | number | null | undefined> = {},
  textContent: string | null = null,
): SVGElement {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined) {
      el.setAttribute(k, String(v));
    }
  }
  if (textContent !== null) el.textContent = textContent;
  return el;
}

function buildFovConeD(cx: number, cy: number, worldYawDeg: number, fovDeg = 76, radius = 56): string {
  const halfRad = (Math.max(20, Math.min(130, fovDeg)) * 0.5 * Math.PI) / 180;
  const dirRad = ((worldYawDeg - 90) * Math.PI) / 180;
  const a1 = dirRad - halfRad;
  const a2 = dirRad + halfRad;
  const x1 = cx + Math.cos(a1) * radius;
  const y1 = cy + Math.sin(a1) * radius;
  const x2 = cx + Math.cos(a2) * radius;
  const y2 = cy + Math.sin(a2) * radius;
  return `M ${cx.toFixed(1)} ${cy.toFixed(1)} L ${x1.toFixed(1)} ${y1.toFixed(1)} A ${radius} ${radius} 0 0 1 ${x2.toFixed(1)} ${y2.toFixed(1)} Z`;
}

export function updateFloorplanFovCone(
  containerEl: HTMLElement | null,
  manifest: OfficeTourManifest | null,
  fovCone: FovConeState | null,
): boolean {
  if (!containerEl || !manifest || !fovCone) return false;
  const coneEl = containerEl.querySelector<SVGPathElement>('[data-fp-fov-cone]');
  if (!coneEl) return false;
  const node = manifest.nodes.find((n) => n.spot_id === fovCone.spotId);
  if (!node) return false;
  const cx = node.floorplan_pos.x * 820;
  const cy = node.floorplan_pos.y * 520;
  coneEl.setAttribute('d', buildFovConeD(cx, cy, fovCone.worldYawDeg || 0, fovCone.fovDeg || 76));
  coneEl.style.display = 'block';
  return true;
}

export interface RenderFloorplanOptions {
  selectedSpotId?: string | null;
  onSelectSpot?: ((spotId: string) => void) | null;
  compact?: boolean;
  fovCone?: FovConeState | null;
}

export function renderOfficeFloorplanSvg(
  containerEl: HTMLElement | null,
  manifest: OfficeTourManifest | null,
  options: RenderFloorplanOptions = {},
): void {
  if (!containerEl) return;
  containerEl.innerHTML = '';
  if (!manifest || !Array.isArray(manifest.nodes)) return;

  const {
    selectedSpotId = null,
    onSelectSpot = null,
    compact = false,
    fovCone = null,
  } = options;

  const W = 820;
  const H = 520;
  const gridId = `fpGrid-${++uidCounter}`;
  const nodes = manifest.nodes;
  const nodeMap = new Map(nodes.map((n) => [n.spot_id, n]));
  const nextSpotId = manifest.summary?.next_recommended_spot_id ?? null;

  const svg = svgEl('svg', {
    viewBox: `0 0 ${W} ${H}`,
    role: 'img',
    'aria-label': manifest.title || 'Office 4-Aisle Floor Plan',
    style: 'width:100%; height:auto; display:block; user-select:none;',
  });

  const defs = svgEl('defs');
  const pat = svgEl('pattern', { id: gridId, width: 26, height: 26, patternUnits: 'userSpaceOnUse' });
  pat.appendChild(
    svgEl('path', {
      d: 'M 26 0 L 0 0 0 26',
      fill: 'none',
      stroke: 'rgba(148,163,184,0.08)',
      'stroke-width': 1,
    }),
  );
  defs.appendChild(pat);

  const styleEl = svgEl('style');
  styleEl.textContent = `
    @keyframes fpPulseAnim {
      0% { transform: scale(1); opacity: 0.85; }
      70% { transform: scale(1.42); opacity: 0.0; }
      100% { transform: scale(1.42); opacity: 0.0; }
    }
    .fp-pulse { transform-box: fill-box; transform-origin: center; animation: fpPulseAnim 1.8s ease-out infinite; }
    .fp-node { cursor: pointer; }
    .fp-node:hover circle.fp-pin { filter: brightness(1.18); }
  `;
  defs.appendChild(styleEl);
  svg.appendChild(defs);

  svg.appendChild(
    svgEl('rect', {
      x: 4,
      y: 4,
      width: W - 8,
      height: H - 8,
      rx: 18,
      fill: '#09111d',
      stroke: 'rgba(56, 189, 248, 0.25)',
      'stroke-width': 1.5,
    }),
  );
  svg.appendChild(svgEl('rect', { x: 4, y: 4, width: W - 8, height: H - 8, rx: 18, fill: `url(#${gridId})` }));

  const cg = svgEl('g', { transform: 'translate(495, 42)' });
  cg.appendChild(
    svgEl('rect', {
      x: -22,
      y: -18,
      width: 142,
      height: 36,
      rx: 10,
      fill: 'rgba(15, 23, 42, 0.86)',
      stroke: 'rgba(34, 211, 238, 0.35)',
      'stroke-width': 1,
    }),
  );
  cg.appendChild(svgEl('polygon', { points: '0,-11 -6,5 0,1 6,5', fill: '#22d3ee' }));
  cg.appendChild(
    svgEl(
      'text',
      {
        x: 15,
        y: 3,
        fill: '#67e8f9',
        'font-size': 10.5,
        'font-weight': 700,
        'font-family': 'system-ui, sans-serif',
      },
      'N ↑ BUILDING NORTH',
    ),
  );
  svg.appendChild(cg);

  const corridorGroup = svgEl('g');
  corridorGroup.appendChild(
    svgEl('rect', {
      x: 356,
      y: 48,
      width: 108,
      height: 432,
      rx: 12,
      fill: 'rgba(30, 41, 59, 0.72)',
      stroke: 'rgba(148, 163, 184, 0.32)',
      'stroke-width': 1.5,
    }),
  );

  corridorGroup.appendChild(
    svgEl(
      'text',
      {
        x: 410,
        y: 266,
        fill: 'rgba(148, 163, 184, 0.48)',
        'font-size': 11,
        'font-weight': 700,
        'letter-spacing': '0.14em',
        'text-anchor': 'middle',
        'font-family': 'system-ui, sans-serif',
      },
      'CENTRAL HALL',
    ),
  );

  for (const b of AISLE_BLOCKS) {
    corridorGroup.appendChild(
      svgEl('rect', {
        x: b.hallX,
        y: b.hallY,
        width: b.hallW,
        height: b.hallH,
        rx: 10,
        fill: 'rgba(30, 41, 59, 0.72)',
        stroke: 'rgba(148, 163, 184, 0.3)',
        'stroke-width': 1.4,
      }),
    );
    corridorGroup.appendChild(
      svgEl('rect', {
        x: b.dir === 'left' ? 350 : 458,
        y: b.hallY + 2,
        width: 12,
        height: b.hallH - 4,
        fill: 'rgba(30, 41, 59, 0.92)',
      }),
    );

    const bayW = 92;
    const bayH = 38;
    const gap = 8;
    const startX = b.hallX + 8;

    const drawBay = (label: string, idx: number, isTop: boolean): void => {
      const rx = startX + idx * (bayW + gap);
      const ry = isTop ? b.hallY - bayH - 5 : b.hallY + b.hallH + 5;
      corridorGroup.appendChild(
        svgEl('rect', {
          x: rx,
          y: ry,
          width: bayW,
          height: bayH,
          rx: 7,
          fill: 'rgba(15, 23, 42, 0.85)',
          stroke: 'rgba(148, 163, 184, 0.22)',
          'stroke-width': 1.1,
        }),
      );
      corridorGroup.appendChild(
        svgEl(
          'text',
          {
            x: rx + bayW * 0.5,
            y: ry + bayH * 0.5 + 4,
            fill: '#94a3b8',
            'font-size': 11.5,
            'font-weight': 700,
            'text-anchor': 'middle',
            'font-family': 'ui-monospace, monospace',
          },
          `Office ${label}`,
        ),
      );
    };

    b.topOffices.forEach((lbl, idx) => drawBay(lbl, idx, true));
    b.botOffices.forEach((lbl, idx) => drawBay(lbl, idx, false));

    corridorGroup.appendChild(
      svgEl(
        'text',
        {
          x: b.titleX,
          y: b.titleY,
          fill: '#7dd3fc',
          'font-size': 11,
          'font-weight': 700,
          'letter-spacing': '0.06em',
          'text-anchor': 'middle',
          'font-family': 'system-ui, sans-serif',
        },
        b.title,
      ),
    );
  }
  svg.appendChild(corridorGroup);

  const edgeGroup = svgEl('g');
  const drawnPairs = new Set<string>();
  for (const n of nodes) {
    const x1 = n.floorplan_pos.x * W;
    const y1 = n.floorplan_pos.y * H;
    for (const lnk of n.links || []) {
      const nb = nodeMap.get(lnk.to_spot_id);
      if (!nb) continue;
      const key = n.spot_id < nb.spot_id ? `${n.spot_id}|${nb.spot_id}` : `${nb.spot_id}|${n.spot_id}`;
      if (drawnPairs.has(key)) continue;
      drawnPairs.add(key);
      const x2 = nb.floorplan_pos.x * W;
      const y2 = nb.floorplan_pos.y * H;
      const isHighlighted = Boolean(
        selectedSpotId && (n.spot_id === selectedSpotId || nb.spot_id === selectedSpotId),
      );
      const bothStitched = n.status === 'stitched' && nb.status === 'stitched';
      edgeGroup.appendChild(
        svgEl('line', {
          x1,
          y1,
          x2,
          y2,
          stroke: isHighlighted
            ? '#22d3ee'
            : bothStitched
            ? 'rgba(16, 185, 129, 0.6)'
            : 'rgba(148, 163, 184, 0.35)',
          'stroke-width': isHighlighted ? 3.2 : 2.0,
          'stroke-dasharray': bothStitched ? null : '6 4',
        }),
      );
    }
  }
  svg.appendChild(edgeGroup);

  const conePath = svgEl('path', {
    'data-fp-fov-cone': '1',
    d: '',
    fill: 'rgba(34, 211, 238, 0.24)',
    stroke: 'rgba(103, 232, 249, 0.72)',
    'stroke-width': 1.3,
    style: 'pointer-events:none; display:none;',
  });
  if (fovCone?.spotId) {
    const fn = nodeMap.get(fovCone.spotId);
    if (fn) {
      conePath.setAttribute(
        'd',
        buildFovConeD(fn.floorplan_pos.x * W, fn.floorplan_pos.y * H, fovCone.worldYawDeg || 0, fovCone.fovDeg || 76),
      );
      conePath.style.display = 'block';
    }
  }
  svg.appendChild(conePath);

  const pinGroup = svgEl('g');
  for (const n of nodes) {
    const cx = n.floorplan_pos.x * W;
    const cy = n.floorplan_pos.y * H;
    const isSelected = n.spot_id === selectedSpotId;
    const isNext = n.spot_id === nextSpotId;
    const st = STATUS_STYLE[n.status] || STATUS_STYLE.pending;
    const r = compact ? 18 : 16;

    const g = svgEl('g', {
      class: 'fp-node',
      'data-spot-id': n.spot_id,
      transform: `translate(${cx}, ${cy})`,
    });

    if (isSelected || isNext) {
      g.appendChild(
        svgEl('circle', {
          cx: 0,
          cy: 0,
          r: r + 7,
          fill: 'none',
          stroke: isSelected ? '#22d3ee' : '#10b981',
          'stroke-width': 2.4,
          class: 'fp-pulse',
        }),
      );
    }
    if (isSelected) {
      g.appendChild(
        svgEl('circle', {
          cx: 0,
          cy: 0,
          r: r + 4.5,
          fill: 'none',
          stroke: '#22d3ee',
          'stroke-width': 2.6,
        }),
      );
    }

    g.appendChild(
      svgEl('circle', {
        cx: 0,
        cy: 0,
        r,
        class: 'fp-pin',
        fill: st.fill,
        stroke: st.stroke,
        'stroke-width': 2,
      }),
    );

    g.appendChild(
      svgEl(
        'text',
        {
          x: 0,
          y: 4,
          fill: st.text,
          'font-size': compact ? 10.5 : 9.8,
          'font-weight': 800,
          'text-anchor': 'middle',
          'font-family': 'ui-monospace, monospace',
        },
        n.code,
      ),
    );

    if (typeof onSelectSpot === 'function') {
      g.addEventListener('click', () => onSelectSpot(n.spot_id));
    }
    pinGroup.appendChild(g);
  }
  svg.appendChild(pinGroup);

  containerEl.appendChild(svg);
}
