"""End-to-end demo of what works today.

1. Render printable marker panels for a starter top + leggings.
2. Make fake photos of the front torso panel (stretched, wrapped, tilted, blurred).
3. Detect markers and report how many we recovered.
4. Estimate local fabric stretch from neighbouring markers.

Run:  python scripts/demo.py
Output goes to outputs/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tessera import detect, pattern, synthetic  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs"
DPI = 150


def main() -> None:
    manifest = pattern.render_garment(pattern.STARTER_GARMENT, OUT / "print", dpi=DPI)
    by_id = manifest.by_id()
    print(f"Rendered {len(manifest.markers)} markers across {len(pattern.STARTER_GARMENT)} panels")
    for spec in pattern.STARTER_GARMENT:
        c, r = spec.grid
        print(f"  {spec.name:12s} {c}x{r} = {spec.count} markers")

    panel = cv2.imread(str(OUT / "print" / "panel_torso_front.png"), cv2.IMREAD_GRAYSCALE)
    front_ids = {m.id for m in manifest.markers if m.panel == "torso_front"}

    scenarios = {
        "easy (flat, light stretch)": dict(sx=1.1, sy=1.0, wrap_deg=1, tilt=0.02, blur=0.5),
        "torso (wrapped 120deg, 25% stretch)": dict(sx=1.25, sy=1.05, wrap_deg=120, tilt=0.06),
        "hard (wrapped 160deg, blur, 40% stretch)": dict(sx=1.4, sy=1.05, wrap_deg=160, tilt=0.1, blur=2.0, noise=10),
    }
    for i, (name, kw) in enumerate(scenarios.items()):
        photo = synthetic.fake_photo(panel, seed=i, **kw)
        dets = [d for d in detect.detect(photo) if d.id in front_ids]
        rate = len(dets) / len(front_ids)
        aspects = np.array([d.aspect for d in dets]) if dets else np.array([np.nan])
        print(f"\n[{name}] found {len(dets)}/{len(front_ids)} markers ({rate:.0%}), "
              f"median marker aspect {np.median(aspects):.2f} (simulated x-stretch / y-stretch = "
              f"{kw['sx'] / kw['sy']:.2f})")
        cv2.imwrite(str(OUT / f"detect_{i}.png"), detect.draw(photo, dets))

    # Local stretch on the flat-ish scenario, where image px/mm is known.
    flat = synthetic.fake_photo(panel, sx=1.2, sy=1.0, wrap_deg=1, tilt=0.0, blur=0.5, seed=7)
    dets = detect.detect(flat)
    s = detect.neighbour_stretch(dets, by_id, px_per_mm=DPI / 25.4)
    sx = np.nanmedian([v[0] for v in s.values()])
    sy = np.nanmedian([v[1] for v in s.values()])
    print(f"\nStretch estimate on a flat 20%-wide pull: x={sx:.3f}, y={sy:.3f} (truth 1.200, 1.000)")


if __name__ == "__main__":
    main()
