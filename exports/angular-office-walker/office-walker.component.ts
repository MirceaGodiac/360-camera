import { CommonModule } from '@angular/common';
import {
  AfterViewInit,
  ChangeDetectionStrategy,
  ChangeDetectorRef,
  Component,
  ElementRef,
  EventEmitter,
  HostBinding,
  Input,
  NgZone,
  OnChanges,
  OnDestroy,
  Output,
  Renderer2,
  SimpleChanges,
  ViewChild,
} from '@angular/core';
import { renderOfficeFloorplanSvg, updateFloorplanFovCone } from './floorplan-svg';
import type {
  OfficeTourLink,
  OfficeTourManifest,
  OfficeTourNode,
  WalkerCameraState,
} from './office-tour.models';
import { OfficeWalkerService } from './office-walker.service';
import {
  angularDiffDeg,
  compassLabel,
  StreetViewEngine,
  wrapDeg360,
} from './street-view-engine';

interface FloorChevronBinding {
  link: OfficeTourLink;
  neighbor: OfficeTourNode;
  button: HTMLButtonElement;
}

@Component({
  selector: 'app-office-walker',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './office-walker.component.html',
  styleUrls: ['./office-walker.component.css'],
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class OfficeWalkerComponent implements AfterViewInit, OnChanges, OnDestroy {
  @Input() manifest?: OfficeTourManifest | null;
  @Input() manifestUrl = 'assets/office-tour/tour_manifest.json';
  @Input() assetsBaseUrl = 'assets/office-tour';
  @Input() initialSpotId?: string;
  @Input() height = '100%';
  @Input() showMinimap = true;
  @Input() showCompass = true;
  @Input() showFloorChevrons = true;
  @Input() showQuickNav = true;
  @Input() enableKeyboard = true;

  @Output() spotChange = new EventEmitter<OfficeTourNode>();
  @Output() officeSelect = new EventEmitter<string>();
  @Output() cameraChange = new EventEmitter<WalkerCameraState>();

  @HostBinding('style.height')
  get hostHeight(): string {
    return this.height;
  }

  @ViewChild('hostContainer', { static: true }) hostContainerRef!: ElementRef<HTMLDivElement>;
  @ViewChild('walkCanvas', { static: true }) canvasRef!: ElementRef<HTMLCanvasElement>;
  @ViewChild('floorOverlay', { static: true }) floorOverlayRef!: ElementRef<HTMLDivElement>;
  @ViewChild('floorPancake', { static: true }) floorPancakeRef!: ElementRef<HTMLDivElement>;
  @ViewChild('floorPancakeArrow', { static: true }) floorPancakeArrowRef!: ElementRef<SVGSVGElement>;
  @ViewChild('minimapWrap', { static: false }) minimapWrapRef?: ElementRef<HTMLDivElement>;
  @ViewChild('compassNeedle', { static: false }) compassNeedleRef?: ElementRef<HTMLDivElement>;
  @ViewChild('headingText', { static: false }) headingTextRef?: ElementRef<HTMLElement>;

  activeManifest: OfficeTourManifest | null = null;
  currentNode: OfficeTourNode | null = null;
  neighborButtons: Array<{ link: OfficeTourLink; neighbor: OfficeTourNode; ready: boolean }> = [];
  minimapCollapsed = false;
  loadingError: string | null = null;

  private engine: StreetViewEngine | null = null;
  private initialized = false;
  private isTransitioning = false;
  private hoverLink: OfficeTourLink | null = null;
  private chevronBindings: FloorChevronBinding[] = [];
  private unlistenWindowKey: (() => void) | null = null;
  private unlistenCanvasEvents: (() => void) | null = null;

  private readonly ngZone: NgZone;
  private readonly cdr: ChangeDetectorRef;
  private readonly walkerService: OfficeWalkerService;
  private readonly renderer: Renderer2;

  constructor(
    ngZone: NgZone,
    cdr: ChangeDetectorRef,
    walkerService: OfficeWalkerService,
    renderer: Renderer2,
  ) {
    this.ngZone = ngZone;
    this.cdr = cdr;
    this.walkerService = walkerService;
    this.renderer = renderer;
  }

  ngAfterViewInit(): void {
    this.initialized = true;
    this.ngZone.runOutsideAngular(() => {
      this.engine = new StreetViewEngine(this.canvasRef.nativeElement, {
        worldYawDeg: 0,
        pitchDeg: -4,
        fovDeg: 78,
        onCameraChange: (cam) => this.handleCameraFrame(cam),
      });
      this.bindContainerInteractions();
    });
    void this.bootstrapManifest();
  }

  ngOnChanges(changes: SimpleChanges): void {
    if (!this.initialized) return;
    if (changes['manifest'] || changes['manifestUrl'] || changes['assetsBaseUrl']) {
      void this.bootstrapManifest();
    } else if (changes['initialSpotId'] && this.initialSpotId && this.activeManifest) {
      void this.goToSpot(this.initialSpotId, false);
    } else if (changes['showFloorChevrons'] && this.currentNode) {
      this.rebuildFloorChevrons(this.currentNode);
    }
  }

  ngOnDestroy(): void {
    this.unlistenWindowKey?.();
    this.unlistenWindowKey = null;
    this.unlistenCanvasEvents?.();
    this.unlistenCanvasEvents = null;
    this.chevronBindings = [];
    this.engine?.destroy();
    this.engine = null;
  }

  async goToSpot(spotId: string, animated = true): Promise<void> {
    if (!this.activeManifest || !this.engine || this.isTransitioning) return;
    const target = this.getNode(spotId);
    if (!target || target.status !== 'stitched') return;

    const prev = this.currentNode;
    let bearingDeg = 0;
    if (prev && prev.spot_id !== target.spot_id) {
      const direct = (prev.links || []).find((l) => l.to_spot_id === target.spot_id);
      if (direct) {
        bearingDeg = direct.bearing_deg;
      } else {
        const dx = (target.world_pos_m?.x ?? 0) - (prev.world_pos_m?.x ?? 0);
        const dy = (target.world_pos_m?.y ?? 0) - (prev.world_pos_m?.y ?? 0);
        bearingDeg = wrapDeg360((Math.atan2(dx, dy) * 180) / Math.PI);
      }
    }

    await this.enterSpot(target, animated && prev !== null && prev.spot_id !== target.spot_id ? bearingDeg : null);
  }

  lookAt(worldYawDeg: number, pitchDeg?: number, fovDeg?: number): void {
    if (!this.engine) return;
    this.engine.setCamera(
      worldYawDeg,
      pitchDeg ?? this.engine.pitchDeg,
      fovDeg ?? this.engine.fovDeg,
    );
  }

  toggleMinimap(): void {
    this.minimapCollapsed = !this.minimapCollapsed;
    this.cdr.markForCheck();
  }

  toggleFullscreen(): void {
    const el = this.hostContainerRef.nativeElement;
    if (!document.fullscreenElement) {
      void el.requestFullscreen?.();
    } else {
      void document.exitFullscreen?.();
    }
  }

  onOfficeChipClick(officeCode: string): void {
    this.officeSelect.emit(officeCode);
  }

  onQuickNeighborClick(item: { link: OfficeTourLink; neighbor: OfficeTourNode; ready: boolean }): void {
    if (!item.ready) return;
    void this.enterSpot(item.neighbor, item.link.bearing_deg);
  }

  private async bootstrapManifest(): Promise<void> {
    try {
      this.loadingError = null;
      const loaded = this.manifest
        ? this.manifest
        : await this.walkerService.loadManifest(this.manifestUrl);
      this.activeManifest = loaded;

      const nodes = loaded.nodes || [];
      const stitched = nodes.filter((n) => n.status === 'stitched');
      let startSpot: OfficeTourNode | null = null;
      if (this.initialSpotId) {
        startSpot = this.getNode(this.initialSpotId);
      }
      if (!startSpot || startSpot.status !== 'stitched') {
        startSpot =
          this.getNode('central_hall_1')?.status === 'stitched'
            ? this.getNode('central_hall_1')
            : stitched[0] ?? nodes[0] ?? null;
      }

      if (startSpot) {
        await this.enterSpot(startSpot, null);
      } else {
        this.cdr.markForCheck();
      }
    } catch (err) {
      this.loadingError = err instanceof Error ? err.message : 'Unable to load 3D office tour manifest.';
      this.cdr.markForCheck();
    }
  }

  private getNode(spotId: string): OfficeTourNode | null {
    return this.activeManifest?.nodes.find((n) => n.spot_id === spotId) ?? null;
  }

  private async enterSpot(node: OfficeTourNode, walkBearingDeg: number | null): Promise<void> {
    if (!this.engine) return;
    this.currentNode = node;
    this.neighborButtons = (node.links || [])
      .map((link) => {
        const neighbor = this.getNode(link.to_spot_id);
        return neighbor
          ? { link, neighbor, ready: neighbor.status === 'stitched' }
          : null;
      })
      .filter((x): x is { link: OfficeTourLink; neighbor: OfficeTourNode; ready: boolean } => x !== null);

    this.cdr.markForCheck();

    queueMicrotask(() => {
      this.renderMinimap();
      this.rebuildFloorChevrons(node);
    });

    if (node.status === 'stitched') {
      const { previewUrl, fullUrl } = this.walkerService.resolveNodeAssets(node, this.assetsBaseUrl);
      const northOffsetDeg = Number(node.north_offset_deg || 0);
      if (walkBearingDeg !== null) {
        this.isTransitioning = true;
        await this.engine.walkToNode(node.spot_id, {
          previewUrl,
          fullUrl,
          northOffsetDeg,
          walkBearingDeg,
          durationMs: 650,
        });
        this.isTransitioning = false;
      } else {
        await this.engine.setNode(node.spot_id, {
          previewUrl,
          fullUrl,
          northOffsetDeg,
        });
      }
      this.preloadNeighbors(node);
    }

    this.ngZone.run(() => {
      this.spotChange.emit(node);
      this.cdr.markForCheck();
    });
  }

  private preloadNeighbors(node: OfficeTourNode): void {
    if (!this.engine) return;
    for (const lnk of node.links || []) {
      const nb = this.getNode(lnk.to_spot_id);
      if (nb && nb.status === 'stitched') {
        const { previewUrl } = this.walkerService.resolveNodeAssets(nb, this.assetsBaseUrl);
        if (previewUrl) {
          this.engine.preloadSpot(nb.spot_id, previewUrl);
        }
      }
    }
  }

  private renderMinimap(): void {
    const wrap = this.minimapWrapRef?.nativeElement;
    if (!wrap || !this.activeManifest || !this.currentNode) return;
    renderOfficeFloorplanSvg(wrap, this.activeManifest, {
      selectedSpotId: this.currentNode.spot_id,
      compact: true,
      fovCone: this.engine
        ? {
            spotId: this.currentNode.spot_id,
            worldYawDeg: this.engine.worldYawDeg,
            fovDeg: this.engine.fovDeg,
          }
        : null,
      onSelectSpot: (spotId) => {
        this.ngZone.run(() => {
          void this.goToSpot(spotId, true);
        });
      },
    });
  }

  private rebuildFloorChevrons(node: OfficeTourNode): void {
    const overlay = this.floorOverlayRef.nativeElement;
    overlay.innerHTML = '';
    this.chevronBindings = [];
    if (!this.showFloorChevrons) return;

    for (const lnk of node.links || []) {
      const nb = this.getNode(lnk.to_spot_id);
      if (!nb) continue;
      const ready = nb.status === 'stitched';

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'ow-floor-chevron' + (ready ? '' : ' disabled');
      btn.innerHTML = `
        <div class="ow-floor-chevron-disc">
          <svg class="ow-floor-chevron-arrow" viewBox="0 0 24 24">
            <path d="M12 5l-7 7h4.2v7h5.6v-7H19l-7-7z"/>
          </svg>
        </div>
        <span class="ow-floor-chevron-label">${nb.code} · ${lnk.distance_m}m${ready ? '' : ` (${nb.status})`}</span>
      `;
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (ready) {
          this.ngZone.run(() => {
            void this.enterSpot(nb, lnk.bearing_deg);
          });
        }
      });
      overlay.appendChild(btn);
      this.chevronBindings.push({ link: lnk, neighbor: nb, button: btn });
    }
    this.updateFloorChevrons();
  }

  private updateFloorChevrons(): void {
    if (!this.engine || !this.showFloorChevrons || this.chevronBindings.length === 0) return;
    const canvas = this.canvasRef.nativeElement;
    const w = canvas.clientWidth || 1;
    const h = canvas.clientHeight || 1;
    const wy = wrapDeg360(this.engine.worldYawDeg);

    for (const item of this.chevronBindings) {
      const rad = (item.link.bearing_deg * Math.PI) / 180;
      const distVis = 2.35;
      const proj = this.engine.projectWorldPointToScreen(
        Math.sin(rad) * distVis,
        1.35,
        Math.cos(rad) * distVis,
      );
      const visible =
        proj.visible && proj.x > 40 && proj.x < w - 40 && proj.y > 70 && proj.y < h - 42;
      if (visible) {
        item.button.style.display = 'flex';
        item.button.style.left = `${proj.x}px`;
        item.button.style.top = `${proj.y}px`;
        const aligned = Math.abs(angularDiffDeg(item.link.bearing_deg, wy)) < 18;
        item.button.classList.toggle('locked', aligned);
      } else {
        item.button.style.display = 'none';
      }
    }
  }

  private handleCameraFrame(cam: WalkerCameraState): void {
    const wy = wrapDeg360(cam.worldYawDeg);
    if (this.headingTextRef?.nativeElement) {
      this.headingTextRef.nativeElement.textContent = compassLabel(wy);
    }
    if (this.compassNeedleRef?.nativeElement) {
      this.compassNeedleRef.nativeElement.style.transform = `rotate(${-wy}deg)`;
    }
    if (this.activeManifest && this.currentNode && this.minimapWrapRef?.nativeElement) {
      updateFloorplanFovCone(this.minimapWrapRef.nativeElement, this.activeManifest, {
        spotId: this.currentNode.spot_id,
        worldYawDeg: wy,
        fovDeg: cam.fovDeg,
      });
    }
    this.updateFloorChevrons();
    if (this.cameraChange.observed) {
      this.cameraChange.emit(cam);
    }
  }

  private bindContainerInteractions(): void {
    const canvas = this.canvasRef.nativeElement;
    const pancake = this.floorPancakeRef.nativeElement;
    const pancakeArrow = this.floorPancakeArrowRef.nativeElement;

    const unMove = this.renderer.listen(canvas, 'pointermove', (e: PointerEvent) => {
      if (!this.engine || !this.currentNode || this.isTransitioning) {
        pancake.style.display = 'none';
        return;
      }
      const ray = this.engine.screenToWorldRay(e.clientX, e.clientY);
      if (ray.pitchDeg > -3.5) {
        pancake.style.display = 'none';
        this.hoverLink = null;
        return;
      }
      let best: OfficeTourLink | null = null;
      let bestDiff = 55;
      for (const lnk of this.currentNode.links || []) {
        const nb = this.getNode(lnk.to_spot_id);
        if (!nb || nb.status !== 'stitched') continue;
        const diff = Math.abs(angularDiffDeg(lnk.bearing_deg, ray.bearingDeg));
        if (diff < bestDiff) {
          bestDiff = diff;
          best = lnk;
        }
      }
      if (!best) {
        pancake.style.display = 'none';
        this.hoverLink = null;
        return;
      }

      const rect = canvas.getBoundingClientRect();
      this.hoverLink = best;
      pancake.style.display = 'flex';
      pancake.style.left = `${e.clientX - rect.left}px`;
      pancake.style.top = `${e.clientY - rect.top}px`;
      const relArrow = angularDiffDeg(best.bearing_deg, this.engine.worldYawDeg);
      pancakeArrow.style.transform = `rotate(${relArrow}deg)`;
    });

    const unLeave = this.renderer.listen(canvas, 'pointerleave', () => {
      pancake.style.display = 'none';
      this.hoverLink = null;
    });

    const unClick = this.renderer.listen(canvas, 'click', () => {
      if (!this.engine || this.engine.wasDraggedRecently() || !this.hoverLink) return;
      const nb = this.getNode(this.hoverLink.to_spot_id);
      if (nb && nb.status === 'stitched') {
        const bearing = this.hoverLink.bearing_deg;
        this.ngZone.run(() => {
          void this.enterSpot(nb, bearing);
        });
      }
    });

    this.unlistenCanvasEvents = () => {
      unMove();
      unLeave();
      unClick();
    };

    this.unlistenWindowKey = this.renderer.listen(window, 'keydown', (e: KeyboardEvent) => {
      if (!this.enableKeyboard || !this.engine || !this.currentNode) return;
      const tag = (document.activeElement?.tagName || '').toUpperCase();
      if (tag === 'INPUT' || tag === 'TEXTAREA') return;

      const key = e.key.toLowerCase();
      if (key === 'arrowleft' || key === 'a') {
        this.engine.setCamera(this.engine.worldYawDeg - 10, this.engine.pitchDeg);
      } else if (key === 'arrowright' || key === 'd') {
        this.engine.setCamera(this.engine.worldYawDeg + 10, this.engine.pitchDeg);
      } else if (key === 'm') {
        this.ngZone.run(() => this.toggleMinimap());
      } else if (key === 'w' || key === 'arrowup') {
        this.stepAlongHeading(this.engine.worldYawDeg);
      } else if (key === 's' || key === 'arrowdown') {
        this.stepAlongHeading(this.engine.worldYawDeg + 180);
      }
    });
  }

  private stepAlongHeading(targetBearingDeg: number): void {
    if (!this.currentNode) return;
    const ref = wrapDeg360(targetBearingDeg);
    let best: { link: OfficeTourLink; nb: OfficeTourNode } | null = null;
    let bestDiff = 68;
    for (const lnk of this.currentNode.links || []) {
      const nb = this.getNode(lnk.to_spot_id);
      if (!nb || nb.status !== 'stitched') continue;
      const d = Math.abs(angularDiffDeg(lnk.bearing_deg, ref));
      if (d < bestDiff) {
        bestDiff = d;
        best = { link: lnk, nb };
      }
    }
    if (best) {
      const found = best;
      this.ngZone.run(() => {
        void this.enterSpot(found.nb, found.link.bearing_deg);
      });
    }
  }
}
