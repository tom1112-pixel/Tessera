"""The Tessera dot garment v1: a long sleeveless top (hip to armpit) and leggings.

Each panel is a grid of colour dots (rows x cols). On the body, rows sit at even
heights and columns at even fractions of the arc length around the body, which is
what a uniformly stretched knit fabric does. The same description gives:
  - 3D dot positions on a Body (for rendering and ground truth), and
  - the flat pattern piece (width = arc length / stretch) for cutting real fabric.

Columns always run counter-clockwise seen from above, which looks left-to-right in
any photo taken from outside the body; rows run top to bottom.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import dots
from .body import Body


@dataclass
class GarmentPanel:
    name: str
    part: str  # which body part it wraps
    z_top: float
    z_bottom: float
    theta0: float  # start angle (radians); columns go CCW from here
    theta1: float
    rows: int
    cols: int
    dot_mm: float = 12.0  # dot diameter when worn

    def heights(self) -> np.ndarray:
        r = np.arange(self.rows)
        return self.z_top - (r + 0.5) * (self.z_top - self.z_bottom) / self.rows

    def fractions(self) -> np.ndarray:
        return (np.arange(self.cols) + 0.5) / self.cols


TOP_Z = (1.38, 0.82)
LEG_Z = (0.79, 0.11)
PI = np.pi

GARMENT_V1 = [
    GarmentPanel("torso_front", "torso", *TOP_Z, 0.0, PI, rows=22, cols=18),
    GarmentPanel("torso_back", "torso", *TOP_Z, PI, 2 * PI, rows=22, cols=18),
    # leg seams on the inner leg: left leg's inside faces +x (theta 0), right leg's faces -x (theta pi)
    GarmentPanel("leg_left", "leg_left", *LEG_Z, 0.0, 2 * PI, rows=24, cols=13),
    GarmentPanel("leg_right", "leg_right", *LEG_Z, PI, 3 * PI, rows=24, cols=13),
]


def colour_grids(panels=GARMENT_V1, seed: int = 0):
    """Colour index grids with every 3x3 window unique across the garment.

    Returns ({panel: grid}, {window code: (panel, row, col)}).
    """
    seen: set[bytes] = set()
    grids, index = {}, {}
    for i, p in enumerate(panels):
        g = dots.make_marray(p.rows, p.cols, k=4, seed=seed + i, seen=seen)
        grids[p.name] = g
        for code, (r, c) in dots.window_index(g).items():
            index[code] = (p.name, r, c)
    return grids, index


@dataclass
class Dot:
    panel: str
    row: int
    col: int
    colour: int
    pos: np.ndarray  # 3D centre (m)
    normal: np.ndarray


def place_dots(body: Body, panels=GARMENT_V1, grids=None) -> list[Dot]:
    grids = grids or colour_grids(panels)[0]
    out = []
    for p in panels:
        part = body.parts[p.part]
        g = grids[p.name]
        for r, z in enumerate(p.heights()):
            th = part.theta_at_fraction(z, p.theta0, p.theta1, p.fractions())
            pts, nrm = part.point(z, th)
            for c in range(p.cols):
                out.append(Dot(p.name, r, c, int(g[r, c]), pts[c], nrm[c]))
    return out


def flat_outline(body: Body, panel: GarmentPanel, stretch_x: float = 1.20, stretch_y: float = 1.05,
                 samples: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Flat pattern piece for real fabric, in mm, plus the flat dot centres.

    Width at each height = arc length on the body / stretch_x (negative ease: the
    fabric is cut smaller than the body so it hugs it). Height = body length / stretch_y.
    The piece is symmetric about its vertical centre line. Returns
    (outline polygon (N,2) mm, dot centres (rows*cols, 2) mm in row-major order).
    """
    part = body.parts[panel.part]
    zs = np.linspace(panel.z_top, panel.z_bottom, samples)
    widths = np.array([part.arc_length(z, panel.theta0, panel.theta1) for z in zs]) * 1000 / stretch_x
    ys = (panel.z_top - zs) * 1000 / stretch_y
    half = widths / 2
    outline = np.concatenate([np.stack([-half, ys], 1), np.stack([half[::-1], ys[::-1]], 1)])
    centres = []
    for z in panel.heights():
        w = part.arc_length(z, panel.theta0, panel.theta1) * 1000 / stretch_x
        y = (panel.z_top - z) * 1000 / stretch_y
        for f in panel.fractions():
            centres.append((-w / 2 + f * w, y))
    return outline, np.array(centres)
