import { Injectable } from '@angular/core';
import type { OfficeTourManifest, OfficeTourNode } from './office-tour.models';

export interface ResolvedNodeAssets {
  previewUrl: string;
  fullUrl: string;
}

@Injectable({
  providedIn: 'root',
})
export class OfficeWalkerService {
  /** Load a `sphere360.tour.v1` JSON manifest from static Angular assets or an HTTP endpoint. */
  async loadManifest(manifestUrl: string): Promise<OfficeTourManifest> {
    const resp = await fetch(manifestUrl);
    if (!resp.ok) {
      throw new Error(`Failed to load tour manifest (${resp.status}) from ${manifestUrl}`);
    }
    return (await resp.json()) as OfficeTourManifest;
  }

  /**
   * Resolve preview + full-resolution panorama URLs for a manifest node.
   * Supports both static asset folders (e.g. `assets/office-tour`) and live SphereSpin server APIs.
   */
  resolveNodeAssets(node: OfficeTourNode, assetsBaseUrl: string): ResolvedNodeAssets {
    const base = assetsBaseUrl.replace(/\/+$/, '');
    const joinBase = (relPath: string): string => {
      if (/^https?:\/\//i.test(relPath)) return relPath;
      const cleanRel = relPath.replace(/^\/+/, '');
      return base ? `${base}/${cleanRel}` : cleanRel;
    };

    const fullRel = node.assets?.panorama_file || node.assets?.panorama_api_url || '';
    const prevRel = node.assets?.preview_file || node.assets?.preview_api_url || fullRel;

    const fullUrl = fullRel ? joinBase(fullRel) : prevRel ? joinBase(prevRel) : '';
    const previewUrl = prevRel ? joinBase(prevRel) : fullUrl;
    return { previewUrl, fullUrl };
  }
}
