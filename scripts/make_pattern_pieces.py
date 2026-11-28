"""Sewing pattern pieces for the Tessera v1 dot garment, drafted from the body model.

v1 = a long sleeveless compression top (hip to armpit, with two straps) and two leg
sleeves (ankle to top of thigh, with a silicone gripper band at the top). The top
covers the hip, so the leg sleeves don't need a crotch seam yet; full leggings are v2.

Drafting rule: at every height, piece width = body measurement there / 1.20
(20% negative ease, normal for compression wear in 4-way stretch fabric), and
length = body length / 1.05. Dots are printed as small ellipses that stretch into
12 mm circles when worn. Same colour layout and ids as the virtual prototype.

Outputs (outputs/pattern/):
  <piece>_<size>.svg   1:1 vector, for a print shop or any vector tool
  pattern_<size>.dxf   all pieces, for pattern makers / cutting software
  pieces_<size>.pdf    one page per piece at exact real size (plotter / large-format print)
  a4_tiles_<size>.pdf  the same pieces split into A4 pages for home printing
  dot_layout_<size>.json  flat position of every dot (panel, row, col, colour, x_mm, y_mm)

Run:  python scripts/make_pattern_pieces.py --sizes S M L
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import ezdxf
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tessera import body as bodymod, dots, garment  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "pattern"
SIZES = {"S": 0.92, "M": 1.0, "L": 1.08}  # width scaling; simple proportional grading
STRETCH_X, STRETCH_Y = 1.20, 1.05
SEAM_MM = 6.0
HEMS = {  # extra fabric beyond the dotted area: (top, bottom) in mm
    "torso_front": (25, 20), "torso_back": (25, 20),
    "leg_left": (35, 20), "leg_right": (35, 20),  # 35 mm at top: casing for gripper elastic
}
LETTER = {"black": "K", "red": "R", "green": "G", "blue": "B"}
HEX = {n: "#%02x%02x%02x" % tuple(reversed(dots.PALETTE[n])) for n in dots.NAMES}
DPI_PDF = 150


def build_piece(b, panel, grid):
    outline, centres = garment.flat_outline(b, panel, STRETCH_X, STRETCH_Y)
    top, bot = HEMS[panel.name]
    n = len(outline) // 2
    left, right = outline[:n], outline[n:][::-1]  # both run top -> bottom
    # extend straight up/down for the hems
    left = np.vstack([[left[0][0], -top], left, [left[-1][0], left[-1][1] + bot]])
    right = np.vstack([[right[0][0], -top], right, [right[-1][0], right[-1][1] + bot]])
    finished = Polygon(np.vstack([left, right[::-1]]))
    cut = finished.buffer(SEAM_MM, join_style=2, mitre_limit=3)
    stitch = Polygon(outline)  # the dotted area = finished garment between hems
    dot_list = []
    for k, (x, y) in enumerate(centres):
        r, c = divmod(k, panel.cols)
        dot_list.append(dict(panel=panel.name, row=r, col=c, colour=dots.NAMES[grid[r, c]],
                             x_mm=round(float(x), 2), y_mm=round(float(y), 2)))
    return dict(name=panel.name, cut=cut, finished=finished, stitch=stitch, dots=dot_list,
                rx=panel.dot_mm / 2 / STRETCH_X, ry=panel.dot_mm / 2 / STRETCH_Y,
                hem=(top, bot), seam_note=seam_note(panel.name))


def seam_note(name):
    if name.startswith("torso"):
        return "cut 1  |  sew to the other torso piece at both side seams  |  fold hems top 25 / bottom 20 mm"
    return "cut 1  |  fold in half, sew long edges together (inner-leg seam)  |  top: 35 mm casing for gripper elastic"


def strap_piece():
    w, h = 50.0, 380.0
    rect = Polygon([(-w / 2, 0), (w / 2, 0), (w / 2, h), (-w / 2, h)])
    return dict(name="strap", cut=rect, finished=rect.buffer(-SEAM_MM, join_style=2), stitch=None, dots=[],
                rx=0, ry=0, hem=(0, 0), seam_note="cut 2  |  fold lengthwise, sew, turn  |  attach top front to top back")


def svg(piece, size):
    minx, miny, maxx, maxy = piece["cut"].bounds
    pad = 15
    W, H = maxx - minx + 2 * pad, maxy - miny + 2 * pad + 30
    tx, ty = -minx + pad, -miny + pad + 30

    def path(poly, style):
        pts = " ".join(f"{x + tx:.2f},{y + ty:.2f}" for x, y in np.asarray(poly.exterior.coords))
        return f'<polygon points="{pts}" {style}/>'

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.1f}mm" height="{H:.1f}mm" '
             f'viewBox="0 0 {W:.1f} {H:.1f}">',
             f'<text x="{pad}" y="12" font-family="Arial" font-size="7" font-weight="bold">'
             f'TESSERA v1  {piece["name"]}  size {size}</text>',
             f'<text x="{pad}" y="22" font-family="Arial" font-size="4.5">{piece["seam_note"]}  |  '
             f'seam allowance {SEAM_MM:.0f} mm included  |  greatest stretch runs left-right</text>',
             path(piece["cut"], 'fill="none" stroke="black" stroke-width="0.5"'),
             path(piece["finished"], 'fill="none" stroke="#888" stroke-width="0.3" stroke-dasharray="3,2"')]
    if piece["stitch"] is not None:
        top, bot = piece["hem"]
        sminy, smaxy = piece["stitch"].bounds[1], piece["stitch"].bounds[3]
        for y in (sminy, smaxy):  # hem fold lines
            parts.append(f'<line x1="{minx + tx:.1f}" y1="{y + ty:.1f}" x2="{maxx + tx:.1f}" y2="{y + ty:.1f}" '
                         'stroke="#4a8" stroke-width="0.3" stroke-dasharray="6,2"/>')
    cx = (minx + maxx) / 2 + tx  # grainline
    gy0, gy1 = miny + ty + 40, maxy + ty - 40
    parts.append(f'<line x1="{cx:.1f}" y1="{gy0:.1f}" x2="{cx:.1f}" y2="{gy1:.1f}" stroke="#c33" stroke-width="0.4"/>')
    parts.append(f'<text x="{cx + 2:.1f}" y="{(gy0 + gy1) / 2:.1f}" font-family="Arial" font-size="4" fill="#c33" '
                 f'transform="rotate(-90 {cx + 2:.1f} {(gy0 + gy1) / 2:.1f})">grainline (lengthwise)</text>')
    for d in piece["dots"]:
        x, y = d["x_mm"] + tx, d["y_mm"] + ty
        parts.append(f'<ellipse cx="{x:.2f}" cy="{y:.2f}" rx="{piece["rx"]:.2f}" ry="{piece["ry"]:.2f}" '
                     f'fill="{HEX[d["colour"]]}"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def raster(piece, size, dpi=DPI_PDF):
    pxmm = dpi / 25.4
    minx, miny, maxx, maxy = piece["cut"].bounds
    pad = 12
    W, H = int((maxx - minx + 2 * pad) * pxmm), int((maxy - miny + 2 * pad + 25) * pxmm)
    img = np.full((H, W, 3), 255, np.uint8)
    ox, oy = (-minx + pad), (-miny + pad + 25)

    def P(poly):
        return (np.asarray(poly.exterior.coords) + [ox, oy]) * pxmm

    cv2.polylines(img, [np.round(P(piece["cut"]) * 16).astype(np.int32)], True, (0, 0, 0), 3, cv2.LINE_AA, 4)
    fin = P(piece["finished"])
    for i in range(len(fin) - 1):  # dashed finished line
        a, b = fin[i], fin[i + 1]
        n = max(1, int(np.linalg.norm(b - a) / (4 * pxmm)))
        for k in range(0, n, 2):
            p0, p1 = a + (b - a) * k / n, a + (b - a) * min(k + 1, n) / n
            cv2.line(img, tuple(np.round(p0).astype(int)), tuple(np.round(p1).astype(int)), (140, 140, 140), 1)
    for d in piece["dots"]:
        c = (int((d["x_mm"] + ox) * pxmm), int((d["y_mm"] + oy) * pxmm))
        axes = (max(1, int(piece["rx"] * pxmm)), max(1, int(piece["ry"] * pxmm)))
        cv2.ellipse(img, c, axes, 0, 0, 360, dots.PALETTE[d["colour"]], -1, cv2.LINE_AA)
    cx = int(((minx + maxx) / 2 + ox) * pxmm)
    cv2.arrowedLine(img, (cx, int((miny + oy + 50) * pxmm)), (cx, int((maxy + oy - 50) * pxmm)), (50, 50, 200), 2,
                    tipLength=0.03)
    cv2.putText(img, f"TESSERA v1  {piece['name']}  size {size}", (int(pad * pxmm), int(9 * pxmm)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, piece["seam_note"], (int(pad * pxmm), int(17 * pxmm)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 0, 0), 1, cv2.LINE_AA)
    return img


def tile_a4(img, name, dpi=DPI_PDF, margin_mm=10):
    pxmm = dpi / 25.4
    pw, ph = int(210 * pxmm), int(297 * pxmm)
    m = int(margin_mm * pxmm)
    tw, th = pw - 2 * m, ph - 2 * m
    H, W = img.shape[:2]
    cols, rows = -(-W // tw), -(-H // th)
    pages = []
    for r in range(rows):
        for c in range(cols):
            page = np.full((ph, pw, 3), 255, np.uint8)
            tile = img[r * th:(r + 1) * th, c * tw:(c + 1) * tw]
            page[m:m + tile.shape[0], m:m + tile.shape[1]] = tile
            cv2.rectangle(page, (m, m), (m + tw, m + th), (180, 180, 180), 1)
            for x, y in [(m, m), (m + tw, m), (m, m + th), (m + tw, m + th)]:
                cv2.line(page, (x - 20, y), (x + 20, y), (0, 0, 0), 1)
                cv2.line(page, (x, y - 20), (x, y + 20), (0, 0, 0), 1)
            cv2.putText(page, f"{name}  row {r + 1}/{rows}  col {c + 1}/{cols}  - trim to grey box, tape crosses together",
                        (m, m - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
            sb = ph - int(5 * pxmm)
            cv2.line(page, (m, sb), (m + int(50 * pxmm), sb), (0, 0, 0), 2)
            cv2.putText(page, "50 mm", (m + int(52 * pxmm), sb + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            pages.append(page)
    return pages


def save_pdf(pages, path, dpi=DPI_PDF):
    pil = [Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB)) for p in pages]
    pil[0].save(path, save_all=True, append_images=pil[1:], resolution=dpi)


def main(sizes):
    OUT.mkdir(parents=True, exist_ok=True)
    grids, _ = garment.colour_grids()
    for size in sizes:
        b = bodymod.Body.size_m().scaled(SIZES[size])
        pieces = [build_piece(b, p, grids[p.name]) for p in garment.GARMENT_V1] + [strap_piece()]
        doc = ezdxf.new()
        msp = doc.modelspace()
        for layer in ("CUT", "FINISHED", "DOTS", "TEXT"):
            doc.layers.add(layer)
        xoff = 0.0
        layout = []
        full_pages, a4_pages = [], []
        for pc in pieces:
            (OUT / f"{pc['name']}_{size}.svg").write_text(svg(pc, size))
            minx, miny, maxx, maxy = pc["cut"].bounds
            shift = np.array([xoff - minx, -miny])
            msp.add_lwpolyline((np.asarray(pc["cut"].exterior.coords) + shift).tolist(), close=True,
                               dxfattribs={"layer": "CUT"})
            msp.add_lwpolyline((np.asarray(pc["finished"].exterior.coords) + shift).tolist(), close=True,
                               dxfattribs={"layer": "FINISHED"})
            for d in pc["dots"]:
                msp.add_ellipse((d["x_mm"] + shift[0], d["y_mm"] + shift[1]), major_axis=(0, pc["ry"]),
                                ratio=pc["rx"] / pc["ry"], dxfattribs={"layer": "DOTS"})
            msp.add_text(f"{pc['name']} size {size}", dxfattribs={"layer": "TEXT", "height": 8}).set_placement(
                (xoff, -20))
            xoff += (maxx - minx) + 40
            layout += pc["dots"]
            img = raster(pc, size)
            full_pages.append(img)
            a4_pages += tile_a4(img, f"{pc['name']} {size}")
            w_mm, h_mm = maxx - minx, maxy - miny
            n_dots = len(pc["dots"])
            print(f"size {size}  {pc['name']:12s} cut {w_mm:5.0f} x {h_mm:5.0f} mm  {n_dots:4d} dots")
        doc.saveas(OUT / f"pattern_{size}.dxf")
        save_pdf(full_pages, OUT / f"pieces_{size}.pdf")
        save_pdf(a4_pages, OUT / f"a4_tiles_{size}.pdf")
        (OUT / f"dot_layout_{size}.json").write_text(json.dumps(layout))
        print(f"size {size}: {len(a4_pages)} A4 pages\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["M"], choices=list(SIZES))
    main(ap.parse_args().sizes)
