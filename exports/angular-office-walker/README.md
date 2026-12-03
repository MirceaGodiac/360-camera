# Angular 3D Office Walker (`app-office-walker`)

Drop-in, zero-dependency **Angular Standalone Component** + WebGL2 Street View engine built for your calibrated SphereSpin 360 office tour. Works cleanly across **Angular 15–20+** (`strict: true`, `OnPush`, `NgZone`).

---

## 1. Copy Files Into Your Angular App

1. Copy the `angular-office-walker/` folder into your Angular project, e.g.:
   - `src/app/office-walker/`
2. Copy the calibrated tour assets from the exported bundle (`tour_manifest.json`, `panoramas/*.jpg`, `previews/*.jpg`) into your Angular static assets folder:
   - **Angular 18+ default**: `public/assets/office-tour/`
   - **Angular 15–17 default**: `src/assets/office-tour/`

---

## 2. Use in Any Angular Component (Standalone or NgModule)

### Standalone Component (Angular 15–20+)
```ts
import { Component } from '@angular/core';
import { OfficeWalkerComponent, OfficeTourNode } from './office-walker';

@Component({
  selector: 'app-office-tour-page',
  standalone: true,
  imports: [OfficeWalkerComponent],
  template: `
    <div style="width: 100%; height: 85vh;">
      <app-office-walker
        manifestUrl="assets/office-tour/tour_manifest.json"
        assetsBaseUrl="assets/office-tour"
        initialSpotId="central_hall_1"
        (spotChange)="onSpotChanged($event)"
        (officeSelect)="onOfficeSelected($event)"
      />
    </div>
  `,
})
export class OfficeTourPageComponent {
  onSpotChanged(node: OfficeTourNode): void {
    console.log('Walked to:', node.code, node.label, node.nearby_offices);
  }

  onOfficeSelected(officeCode: string): void {
    console.log('Clicked office chip:', officeCode);
  }
}
```

### Traditional NgModule (`declarations` / `imports`)
Import `OfficeWalkerComponent` directly into `imports: [...]` of your feature module (`OfficeWalkerComponent` is `standalone: true`). No `HttpClient` or Three.js packages needed.

---

## 3. Component API (`app-office-walker`)

### Inputs
| Input | Type | Default | Description |
|---|---|---|---|
| `manifest` | `OfficeTourManifest \| null` | `undefined` | Optional pre-loaded manifest object (skips `fetch`). |
| `manifestUrl` | `string` | `'assets/office-tour/tour_manifest.json'` | URL/asset path to `tour_manifest.json`. |
| `assetsBaseUrl` | `string` | `'assets/office-tour'` | Base folder prepended to `panoramas/...` and `previews/...`. |
| `initialSpotId` | `string` | `'central_hall_1'` | Starting spot ID (`central_hall_1`, `aisle_1_entry`, etc.). |
| `height` | `string` | `'100%'` | Host container height (e.g. `'640px'`, `'80vh'`). |
| `showMinimap` | `boolean` | `true` | Show bottom-left 4-aisle floorplan with live FOV cone. |
| `showCompass` | `boolean` | `true` | Show top-right rotating North compass + fullscreen button. |
| `showFloorChevrons` | `boolean` | `true` | Show 3D-projected clickable chevrons on the carpet. |
| `showQuickNav` | `boolean` | `true` | Show bottom-right neighbor step pills. |
| `enableKeyboard` | `boolean` | `true` | Enable `W`/`A`/`S`/`D`, arrow keys, and `M` minimap toggle. |

### Outputs
- `(spotChange)`: emits `OfficeTourNode` whenever the user walks or teleports to a spot.
- `(officeSelect)`: emits office code (`"1A"`, `"2D"`, etc.) when an office pill is clicked.
- `(cameraChange)`: emits `{ spotId, worldYawDeg, pitchDeg, fovDeg }` as the camera moves.

### Public Methods (`@ViewChild(OfficeWalkerComponent)`)
- `goToSpot(spotId: string, animated = true): Promise<void>`
- `lookAt(worldYawDeg: number, pitchDeg?: number, fovDeg?: number): void`
- `toggleMinimap(): void`
- `toggleFullscreen(): void`
