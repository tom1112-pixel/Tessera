"""Printable A4 colour charts for a hand-made colour-dot garment.

Each page is a 1:1 chart. Slide it inside the garment (white fabric is thin enough to
see through), then dab each dot in the colour shown. Every dot also carries a
letter (K black, R red, G green, B blue) so a black-and-white print still works.

Run:   python scripts/make_dot_sheets.py
Output: outputs/dots_diy/tessera_dot_sheets.pdf + dot_layout.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tessera import dots  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "dots_diy"
DPI = 300
PX_MM = DPI / 25.4
PAGE_MM = (210, 297)
MARGIN_MM = 12
USABLE_MM = (PAGE_MM[0] - 2 * MARGIN_MM, PAGE_MM[1] - 2 * MARGIN_MM)
LETTER = {"black": "K", "red": "R", "green": "G", "blue": "B"}


def mm(v: float) -> int:
    return round(v * PX_MM)


def cross(img, x, y, size=40):
    cv2.line(img, (x - size, y), (x + size, y), (0, 0, 0), 2)
    cv2.line(img, (x, y - size), (x, y + size), (0, 0, 0), 2)


def pages_for(panel: dots.DotPanel, grid: np.ndarray) -> list[np.ndarray]:
    rows, cols = grid.shape
    per_c = int(USABLE_MM[0] // panel.pitch_mm)
    per_r = int(USABLE_MM[1] // panel.pitch_mm)
    n_c, n_r = -(-cols // per_c), -(-rows // per_r)
    rad = mm(panel.dot_mm / 2)
    pages = []
    for br in range(n_r):
        for bc in range(n_c):
            page = np.full((mm(PAGE_MM[1]), mm(PAGE_MM[0]), 3), 255, np.uint8)
            ox, oy = mm(MARGIN_MM), mm(MARGIN_MM)
            r0, c0 = br * per_r, bc * per_c
            nr, nc = min(per_r, rows - r0), min(per_c, cols - c0)
            for r in range(r0, r0 + nr):
                for c in range(c0, c0 + nc):
                    name = dots.NAMES[grid[r, c]]
                    x = ox + mm((c - c0 + 0.5) * panel.pitch_mm)
                    y = oy + mm((r - r0 + 0.5) * panel.pitch_mm)
                    cv2.circle(page, (x, y), rad, dots.PALETTE[name], -1, cv2.LINE_AA)
                    cv2.putText(page, LETTER[name], (x - 13, y + 13), cv2.FONT_HERSHEY_SIMPLEX,
                                1.1, (255, 255, 255), 3, cv2.LINE_AA)
            x1, y1 = ox + mm(nc * panel.pitch_mm), oy + mm(nr * panel.pitch_mm)
            cv2.rectangle(page, (ox, oy), (x1, y1), (190, 190, 190), 1)
            for x, y in [(ox, oy), (x1, oy), (ox, y1), (x1, y1)]:
                cross(page, x, y)
            label = (f"{panel.name}  rows {r0 + 1}-{r0 + nr}  cols {c0 + 1}-{c0 + nc}  "
                     f"(page {br * n_c + bc + 1}/{n_r * n_c}, up = top of panel)  print at 100%")
            cv2.putText(page, label, (ox, oy - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
            sb = mm(PAGE_MM[1]) - mm(5)
            cv2.line(page, (ox, sb), (ox + mm(50), sb), (0, 0, 0), 4)
            cv2.putText(page, "50 mm - measure me", (ox + mm(52), sb + 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 0), 2, cv2.LINE_AA)
            pages.append(page)
    return pages


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    grids, _ = dots.build_garment(dots.DOT_GARMENT)
    all_pages = []
    counts = {n: 0 for n in dots.NAMES}
    for panel in dots.DOT_GARMENT:
        g = grids[panel.name]
        pages = pages_for(panel, g)
        all_pages += pages
        for i, n in enumerate(dots.NAMES):
            counts[n] += int((g == i).sum())
        print(f"{panel.name:12s} {g.shape[1]}x{g.shape[0]} = {g.size:4d} dots on {len(pages)} pages")
    layout = {p.name: {"dot_mm": p.dot_mm, "pitch_mm": p.pitch_mm, "colours": dots.NAMES,
                       "grid": grids[p.name].tolist()} for p in dots.DOT_GARMENT}
    (OUT / "dot_layout.json").write_text(json.dumps(layout))
    pil = [Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB)) for p in all_pages]
    pil[0].save(OUT / "tessera_dot_sheets.pdf", save_all=True, append_images=pil[1:], resolution=DPI)
    total = sum(counts.values())
    print(f"\n{total} dots: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    print(f"{len(all_pages)} A4 pages -> {OUT / 'tessera_dot_sheets.pdf'}")


if __name__ == "__main__":
    main()
