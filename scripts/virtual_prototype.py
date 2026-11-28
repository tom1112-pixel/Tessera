"""Virtual prototype: does the dot garment actually give body measurements?

1. Build a body with known measurements and dress it in the v1 dot top + leggings.
2. Render 8 phone photos from all around (12 MP, ~2.6 m away).
3. In each photo: find the dots, read their colours, decode which dot is which.
4. Match dots across photos by id and triangulate each one in 3D.
5. Measure chest, waist, hip, thigh, calf from the 3D dots and compare with truth.

Cameras are known here (as if already calibrated and located). On a real phone video
they have to be estimated first, and scale comes from the user's height or a card.

Run:  python scripts/virtual_prototype.py [--size 1.0] [--views 8]
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tessera import body as bodymod, dots, garment, measure, multiview, render  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "virtual"

MEASUREMENTS = [  # name, panels forming the ring, target height (m)
    ("chest", ["torso_front", "torso_back"], 1.25),
    ("waist", ["torso_front", "torso_back"], 1.05),
    ("hip", ["torso_front", "torso_back"], 0.90),
    ("thigh (left)", ["leg_left"], 0.70),
    ("calf (left)", ["leg_left"], 0.35),
    ("thigh (right)", ["leg_right"], 0.70),
]


def run(size: float = 1.0, n_views: int = 8, save: bool = True, seed: int = 0, verbose: bool = True):
    b = bodymod.Body.size_m().scaled(size)
    grids, index = garment.colour_grids()
    gdots = garment.place_dots(b, grids=grids)
    truth = {(d.panel, d.row, d.col): d.pos for d in gdots}
    panels = {p.name: p for p in garment.GARMENT_V1}
    cams = render.orbit(n_views)
    Ps = [c.P for c in cams]

    obs = defaultdict(list)
    per_view = []
    for i, cam in enumerate(cams):
        img = render.render(b, gdots, cam, seed=seed + i)
        pts, cols = dots.find_dots(img)
        ids = dots.decode(pts, cols, index)
        visible = sum(1 for d in gdots if d.normal @ (cam.C - d.pos) > 0)
        per_view.append((len(pts), len(ids), visible))
        for k, key in ids.items():
            obs[key].append((i, pts[k]))
        if save:
            vis = img.copy()
            for k, key in ids.items():
                cv2.circle(vis, tuple(np.round(pts[k]).astype(int)), 9, (0, 255, 255), 2)
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ys, xs = np.nonzero(np.abs(g.astype(int) - 175) > 25)
            crop = vis[ys.min() - 40:ys.max() + 40, xs.min() - 40:xs.max() + 40]
            cv2.imwrite(str(OUT / f"decoded_view{i}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])

    X = multiview.reconstruct(obs, Ps)
    wrong_ids = 0
    errs = []
    for key, p in X.items():
        e = np.linalg.norm(p - truth[key]) * 1000
        if e > 30:  # a dot assigned to the wrong garment position
            wrong_ids += 1
        else:
            errs.append(e)
    errs = np.array(errs)

    rows = []
    for name, pnames, z in MEASUREMENTS:
        part = b.parts[panels[pnames[0]].part]
        r = int(np.argmin(np.abs(panels[pnames[0]].heights() - z)))
        zr = panels[pnames[0]].heights()[r]
        ring_true = [truth[(pn, r, c)] for pn in pnames for c in range(panels[pn].cols)]
        ring = [X[(pn, r, c)] for pn in pnames for c in range(panels[pn].cols) if (pn, r, c) in X]
        true_c = part.circumference(zr) * 100
        ideal = measure.circumference(np.array(ring_true), smooth=True) * 100
        if len(ring) == len(ring_true):
            got = measure.circumference(np.array(ring), smooth=True) * 100
        elif len(ring) >= 5:  # some dots hidden: fit an ellipse through the ones we have
            got = measure.circumference_partial(np.array(ring)) * 100
        else:
            got = float("nan")
        rows.append((name, zr, true_c, ideal, got, len(ring), len(ring_true)))

    if verbose:
        print(f"Body size factor {size:.2f}, {n_views} views, {len(gdots)} dots on the garment\n")
        print("view | blobs found | dots decoded | dots facing camera")
        for i, (nb, nd, nv) in enumerate(per_view):
            print(f"{i:4d} | {nb:11d} | {nd:12d} | {nv:18d}")
        seen2 = sum(1 for v in obs.values() if len(v) >= 2)
        print(f"\nDots reconstructed in 3D: {len(X)} of {len(gdots)} "
              f"(decoded in 2+ views: {seen2}); wrong ids after cleanup: {wrong_ids}")
        if len(errs):
            print(f"3D position error: median {np.median(errs):.2f} mm, 95th pct {np.percentile(errs, 95):.2f} mm, "
                  f"max {errs.max():.2f} mm")
        print(f"\n{'measurement':14s} {'height':>6s} | {'true':>7s} {'measured':>9s} {'error':>7s} | dots used")
        for name, zr, tc, ideal, got, n, nt in rows:
            print(f"{name:14s} {zr * 100:5.0f}cm | {tc:6.1f}cm {got:8.1f}cm {got - tc:+6.2f}cm | {n}/{nt}")
    return rows, errs, wrong_ids, per_view


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=float, default=1.0, help="scale all body widths (1.0 = size M)")
    ap.add_argument("--views", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    run(a.size, a.views)
