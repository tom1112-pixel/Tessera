"""Illustrations for the v1 spec sheet, drawn from the real garment geometry.

look_front.svg / look_back.svg: the garment worn on a size-M mannequin, orthographic view.
piece_torso.svg / piece_leg.svg / piece_strap.svg: flat pattern pieces, size M.

Run:  python scripts/make_spec_assets.py   -> outputs/spec/
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tessera import body as bodymod, dots, garment  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "spec"
HEX = {n: "#%02x%02x%02x" % tuple(reversed(dots.PALETTE[n])) for n in dots.NAMES}
S = 400  # px per metre for the worn views
Z_TOP = 1.80


def X(x, w):  # world x (m) -> px, centred
    return w / 2 + x * S


def Y(z):
    return (Z_TOP - z) * S + 20


def outline_pts(part, z0, z1, side_sign, w, n=60, mirror=1):
    zs = np.linspace(z0, z1, n)
    pts = []
    for z in zs:
        a, _ = part.ab(z)
        pts.append((X(mirror * part.cx + side_sign * a, w), Y(z)))
    return pts


def tube_path(part, z0, z1, w, mirror=1):
    left = outline_pts(part, z1, z0, -1, w, mirror=mirror)
    right = outline_pts(part, z0, z1, +1, w, mirror=mirror)
    pts = left + right
    return "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in pts) + " Z"


def worn_view(back: bool) -> str:
    b = bodymod.Body.size_m()
    grids, _ = garment.colour_grids()
    gd = garment.place_dots(b, grids=grids)
    w, h = 360, int((Z_TOP + 0.02) * S) + 30
    mir = -1 if back else 1  # looking from behind mirrors left/right
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
           '<defs><linearGradient id="sh" x1="0" x2="1"><stop offset="0" stop-color="#d9dbe0"/>'
           '<stop offset="0.18" stop-color="#ffffff"/><stop offset="0.82" stop-color="#ffffff"/>'
           '<stop offset="1" stop-color="#d9dbe0"/></linearGradient></defs>']
    sk = "#e4ddd3"
    t = b.parts["torso"]
    # mannequin: head, neck, shoulders, arms, feet (skin tone, plain)
    out.append(f'<ellipse cx="{w/2}" cy="{Y(1.66):.1f}" rx="{0.085*S:.1f}" ry="{0.11*S:.1f}" fill="{sk}"/>')
    out.append(f'<rect x="{X(-0.05,w):.1f}" y="{Y(1.56):.1f}" width="{0.10*S:.1f}" height="{0.14*S:.1f}" fill="{sk}"/>')
    out.append(f'<path d="M {X(-0.21,w):.1f} {Y(1.42):.1f} Q {X(0,w):.1f} {Y(1.53):.1f} {X(0.21,w):.1f} {Y(1.42):.1f} '
               f'L {X(0.19,w):.1f} {Y(1.36):.1f} L {X(-0.19,w):.1f} {Y(1.36):.1f} Z" fill="{sk}"/>')
    for s in (-1, 1):  # arms held slightly out
        x0 = X(s * 0.205, w)
        x1 = X(s * 0.31, w)
        out.append(f'<path d="M {x0:.1f} {Y(1.42):.1f} L {x1:.1f} {Y(0.86):.1f} L {x1 - s*0.045*S:.1f} {Y(0.85):.1f} '
                   f'L {x0 - s*0.05*S:.1f} {Y(1.30):.1f} Z" fill="{sk}"/>')
        out.append(f'<ellipse cx="{X(s*0.13,w):.1f}" cy="{Y(0.06):.1f}" rx="{0.05*S:.1f}" ry="{0.035*S:.1f}" fill="#9aa0a6"/>')
        out.append(f'<rect x="{X(s*0.13-0.03,w):.1f}" y="{Y(0.11):.1f}" width="{0.06*S:.1f}" height="{0.05*S:.1f}" fill="{sk}"/>')
    # pelvis behind the garment, so the gap between top hem and leg sleeves reads as body
    out.append(f'<rect x="{X(-0.21,w):.1f}" y="{Y(0.85):.1f}" width="{0.42*S:.1f}" height="{0.09*S:.1f}" rx="6" fill="{sk}"/>')
    # garment: leg sleeves, then top (top overlaps legs at the hip)
    for leg in ("leg_left", "leg_right"):
        p = b.parts[leg]
        out.append(f'<path d="{tube_path(p, garment.LEG_Z[1], garment.LEG_Z[0], w, mir)}" fill="url(#sh)" stroke="#b7bcc4" stroke-width="1"/>')
    out.append(f'<path d="{tube_path(t, garment.TOP_Z[1], garment.TOP_Z[0], w)}" fill="url(#sh)" stroke="#b7bcc4" stroke-width="1"/>')
    # straps
    for s in (-1, 1):
        out.append(f'<path d="M {X(s*0.075,w):.1f} {Y(garment.TOP_Z[0]):.1f} L {X(s*0.11,w):.1f} {Y(1.47):.1f} '
                   f'L {X(s*0.14,w):.1f} {Y(1.46):.1f} L {X(s*0.115,w):.1f} {Y(garment.TOP_Z[0]):.1f} Z" fill="#ffffff" stroke="#b7bcc4"/>')
    view = np.array([0, -1.0, 0]) if back else np.array([0, 1.0, 0])
    # draw dots: leg dots first so torso hem covers them
    order = sorted(gd, key=lambda d: 0 if d.panel.startswith("leg") else 1)
    for d in order:
        facing = float(d.normal @ view)
        if facing <= 0.05:
            continue
        x = X(mir * d.pos[0] if back else d.pos[0], w)
        y = Y(d.pos[2])
        rx = 0.006 * S * facing
        ry = 0.006 * S
        out.append(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{rx:.2f}" ry="{ry:.2f}" fill="{HEX[dots.NAMES[d.colour]]}"/>')
    out.append("</svg>")
    return "\n".join(out)


def piece_svg(panel_name: str | None, scale: float = 0.5) -> tuple[str, tuple[int, int]]:
    import importlib.util
    spec = importlib.util.spec_from_file_location("mpp", Path(__file__).with_name("make_pattern_pieces.py"))
    mpp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mpp)
    b = bodymod.Body.size_m()
    grids, _ = garment.colour_grids()
    if panel_name is None:
        pc = mpp.strap_piece()
    else:
        p = next(p for p in garment.GARMENT_V1 if p.name == panel_name)
        pc = mpp.build_piece(b, p, grids[p.name])
    minx, miny, maxx, maxy = pc["cut"].bounds
    w, h = int(np.ceil((maxx - minx) * scale)) + 4, int(np.ceil((maxy - miny) * scale)) + 4

    def path(poly):
        pts = np.asarray(poly.exterior.coords)
        return "M " + " L ".join(f"{(x - minx) * scale + 2:.1f} {(y - miny) * scale + 2:.1f}" for x, y in pts) + " Z"

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
           f'<path d="{path(pc["cut"])}" fill="#ffffff" stroke="#1f2328" stroke-width="1.5"/>',
           f'<path d="{path(pc["finished"])}" fill="none" stroke="#8b949e" stroke-width="0.8" stroke-dasharray="4 3"/>']
    if pc["stitch"] is not None:
        sy0, sy1 = pc["stitch"].bounds[1], pc["stitch"].bounds[3]
        for yy in (sy0, sy1):
            out.append(f'<line x1="2" x2="{w-2}" y1="{(yy - miny) * scale + 2:.1f}" y2="{(yy - miny) * scale + 2:.1f}" '
                       'stroke="#2f9e44" stroke-width="0.8" stroke-dasharray="8 3"/>')
    for d in pc["dots"]:
        out.append(f'<ellipse cx="{(d["x_mm"] - minx) * scale + 2:.1f}" cy="{(d["y_mm"] - miny) * scale + 2:.1f}" '
                   f'rx="{pc["rx"] * scale:.2f}" ry="{pc["ry"] * scale:.2f}" fill="{HEX[d["colour"]]}"/>')
    out.append("</svg>")
    return "\n".join(out), (w, h)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "look_front.svg").write_text(worn_view(False))
    (OUT / "look_back.svg").write_text(worn_view(True))
    for name, pn in [("torso", "torso_front"), ("leg", "leg_left"), ("strap", None)]:
        s, size = piece_svg(pn)
        (OUT / f"piece_{name}.svg").write_text(s)
        print(name, size)


if __name__ == "__main__":
    main()
