"""Printable A4 sheets for making a Tessera garment by hand.

Bigger markers, fewer of them, split across A4 pages with alignment crosses, so you can:
  - trace them through thin white fabric with a black fabric pen,
  - cut a stencil for fabric paint, or
  - print on iron-on / sublimation transfer paper and cut out each marker.

Run:   python scripts/make_diy_sheets.py
Output: outputs/diy/tessera_diy_sheets.pdf + manifest.json + one PNG per page.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tessera import pattern  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "diy"
DPI = 300
PX_MM = DPI / 25.4
PAGE_MM = (210, 297)
MARGIN_MM = 12
USABLE_MM = (PAGE_MM[0] - 2 * MARGIN_MM, PAGE_MM[1] - 2 * MARGIN_MM)

# Hand-made version: 40 mm markers = 6.7 mm cells, easy to fill with a pen.
DIY_GARMENT = [
    pattern.PanelSpec("torso_front", 450, 600, marker_mm=40, pitch_mm=60),
    pattern.PanelSpec("torso_back", 450, 600, marker_mm=40, pitch_mm=60),
    pattern.PanelSpec("leg_left", 300, 900, marker_mm=40, pitch_mm=65),
    pattern.PanelSpec("leg_right", 300, 900, marker_mm=40, pitch_mm=65),
]


def mm(v: float) -> int:
    return round(v * PX_MM)


def cross(img: np.ndarray, x: int, y: int, size: int = 40) -> None:
    cv2.line(img, (x - size, y), (x + size, y), 0, 2)
    cv2.line(img, (x, y - size), (x, y + size), 0, 2)


def tile_panel(spec: pattern.PanelSpec, recs: list, aruco_dict) -> list[np.ndarray]:
    """Lay a panel's markers out on A4 pages, whole markers only.

    Each page holds a block of grid cells. Page edges sit in the middle of the gap
    between markers, so no marker is ever split. Crosses mark the block corners:
    butt neighbouring pages together so their crosses line up.
    """
    per_col = int(USABLE_MM[0] // spec.pitch_mm)
    per_row = int(USABLE_MM[1] // spec.pitch_mm)
    cols, rows = spec.grid
    side = mm(spec.marker_mm)
    by_rc = {(m.row, m.col): m for m in recs}
    pages = []
    n_pc, n_pr = -(-cols // per_col), -(-rows // per_row)
    for br in range(n_pr):
        for bc in range(n_pc):
            page = np.full((mm(PAGE_MM[1]), mm(PAGE_MM[0])), 255, np.uint8)
            c0, r0 = bc * per_col, br * per_row
            ox, oy = mm(MARGIN_MM), mm(MARGIN_MM)
            # block origin = top-left cell corner (centre of first marker minus half a pitch)
            first = by_rc[(r0, c0)]
            bx_mm = first.x_mm - spec.pitch_mm / 2
            by_mm = first.y_mm - spec.pitch_mm / 2
            nc = min(per_col, cols - c0)
            nr = min(per_row, rows - r0)
            for r in range(r0, r0 + nr):
                for c in range(c0, c0 + nc):
                    m = by_rc[(r, c)]
                    x = ox + mm(m.x_mm - bx_mm - spec.marker_mm / 2)
                    y = oy + mm(m.y_mm - by_mm - spec.marker_mm / 2)
                    page[y:y + side, x:x + side] = cv2.aruco.generateImageMarker(aruco_dict, m.id, side)
                    cv2.putText(page, str(m.id), (x, y + side + 28), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, 120, 1, cv2.LINE_AA)
            x1 = ox + mm(nc * spec.pitch_mm)
            y1 = oy + mm(nr * spec.pitch_mm)
            cv2.rectangle(page, (ox, oy), (x1, y1), 190, 1)
            for x, y in [(ox, oy), (x1, oy), (ox, y1), (x1, y1)]:
                cross(page, x, y)
            label = f"{spec.name}  block row {br + 1}/{n_pr} col {bc + 1}/{n_pc}  (up = top of panel)  print at 100%"
            cv2.putText(page, label, (ox, oy - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2, cv2.LINE_AA)
            sb_y = mm(PAGE_MM[1]) - mm(5)
            cv2.line(page, (ox, sb_y), (ox + mm(50), sb_y), 0, 4)
            cv2.putText(page, "50 mm - measure me", (ox + mm(52), sb_y + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2, cv2.LINE_AA)
            pages.append(page)
    return pages


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = pattern.Manifest(pattern.DEFAULT_DICT, DIY_GARMENT[0].marker_mm)
    all_pages: list[np.ndarray] = []
    aruco_dict = cv2.aruco.getPredefinedDictionary(pattern.DEFAULT_DICT)
    next_id = 0
    for spec in DIY_GARMENT:
        _, recs = pattern.render_panel(spec, next_id, dpi=20)  # just for the records
        manifest.markers.extend(recs)
        next_id += len(recs)
        pages = tile_panel(spec, recs, aruco_dict)
        all_pages.extend(pages)
        c, r = spec.grid
        print(f"{spec.name:12s} {c}x{r} = {spec.count:3d} markers on {len(pages)} pages")
    manifest.save(OUT / "manifest.json")
    for i, p in enumerate(all_pages):
        cv2.imwrite(str(OUT / f"page_{i + 1:02d}.png"), p)
    pil = [Image.fromarray(p).convert("L") for p in all_pages]
    pil[0].save(OUT / "tessera_diy_sheets.pdf", save_all=True, append_images=pil[1:], resolution=DPI)
    print(f"\n{len(manifest.markers)} markers, {len(all_pages)} A4 pages -> {OUT / 'tessera_diy_sheets.pdf'}")


if __name__ == "__main__":
    main()
