"""Compare three garment patterns on the same simulated photos.

For each pattern and scenario we make two 'video frames' of the same stretched,
wrapped panel from slightly different camera angles, find corresponding points
between them, and check every correspondence against ground truth (we know which
spot of the flat panel each pixel shows).

Patterns:
  aruco   - unique black-and-white squares (current)
  dots    - colour-coded dot grid, identity from each 3x3 neighbourhood
  speckle - random black speckle, matched with SIFT (no identity)

Run:  python scripts/compare_patterns.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tessera import detect, dots, pattern, speckle, synthetic  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "compare"
DPI = 150
PXMM = DPI / 25.4
W_MM, H_MM = 450, 600
TOL_MM = 3.0  # a correspondence is correct if both views point at the same spot within 3 mm

SCENARIOS = {
    "flat-ish": dict(sx=1.1, sy=1.0, wrap_deg=1, tilt=0.03, blur=0.5, noise=4),
    "torso": dict(sx=1.25, sy=1.05, wrap_deg=120, tilt=0.06, blur=1.0, noise=6),
    "hard": dict(sx=1.4, sy=1.05, wrap_deg=160, tilt=0.1, blur=2.0, noise=10),
}
# Stress cases: (geometry kw, phone px/mm, light gain, colour cast BGR, extra motion blur px, seeds)
STRESS = {
    "3m, dim warm light": (SCENARIOS["torso"], 1.8, 0.55, (0.75, 0.95, 1.15), 0, (0, 1)),
    "2m, motion blur": (SCENARIOS["torso"], 2.7, 1.0, (1, 1, 1), 7, (0, 1)),
    "2m, big camera move": (dict(SCENARIOS["torso"], tilt=0.18), 2.7, 1.0, (1, 1, 1), 0, (3, 4)),
    "3m, dim + blur + big move": (dict(SCENARIOS["hard"], tilt=0.18), 1.8, 0.55, (0.75, 0.95, 1.15), 5, (3, 4)),
}
# Real phone at ~2 m sees ~2.7 px/mm; panels render at 5.9 px/mm. 'phone' runs shrink frames to match.
RESOLUTIONS = {"phone@2m": 2.7 / PXMM}


def light(img, gain, cast, motion):
    out = img.astype(np.float32) * gain * np.array(cast, np.float32)
    if motion:
        k = np.zeros((motion, motion), np.float32)
        k[motion // 2, :] = 1.0 / motion  # horizontal smear, like turning on the spot
        out = cv2.filter2D(out, -1, k)
    return np.clip(out, 0, 255).astype(np.uint8)


def frames(panel_img, kw, res, seeds=(0, 1)):
    out = []
    h, w = panel_img.shape[:2]
    for s in seeds:
        img = synthetic.fake_photo(panel_img, seed=s, **kw)
        geo = {k: kw[k] for k in ("sx", "sy", "wrap_deg", "tilt")}
        mx, my = synthetic.coord_maps(h, w, PXMM, seed=s, **geo)
        if res != 1.0:
            img = cv2.resize(img, None, fx=res, fy=res, interpolation=cv2.INTER_AREA)
            mx = cv2.resize(mx, None, fx=res, fy=res, interpolation=cv2.INTER_NEAREST)
            my = cv2.resize(my, None, fx=res, fy=res, interpolation=cv2.INTER_NEAREST)
        out.append((img, mx, my))
    return out


def truth(mx, my, pts):
    p = np.round(pts).astype(int)
    p[:, 0] = np.clip(p[:, 0], 0, mx.shape[1] - 1)
    p[:, 1] = np.clip(p[:, 1], 0, mx.shape[0] - 1)
    return np.stack([mx[p[:, 1], p[:, 0]], my[p[:, 1], p[:, 0]]], 1)


def score(fa, fb, pa, pb):
    ta, tb = truth(fa[1], fa[2], pa), truth(fb[1], fb[2], pb)
    ok = np.isfinite(ta).all(1) & np.isfinite(tb).all(1)
    err = np.linalg.norm(ta[ok] - tb[ok], axis=1)
    n = len(pa)
    correct = int((err < TOL_MM).sum())
    return n, correct


def run_aruco(fa, fb):
    da = {d.id: d for d in detect.detect(fa[0])}
    db = {d.id: d for d in detect.detect(fb[0])}
    common = sorted(set(da) & set(db))
    if not common:
        return np.empty((0, 2)), np.empty((0, 2))
    pa = np.concatenate([da[i].corners for i in common])
    pb = np.concatenate([db[i].corners for i in common])
    return pa, pb


def run_dots(fa, fb, index):
    res = []
    for f in (fa, fb):
        pts, cols = dots.find_dots(f[0])
        res.append((pts, dots.decode(pts, cols, index)))
    (pa_all, ida), (pb_all, idb) = res
    inv_b = {}
    for i, rc in idb.items():
        inv_b.setdefault(rc, i)
    pairs = [(i, inv_b[rc]) for i, rc in ida.items() if rc in inv_b]
    if not pairs:
        return np.empty((0, 2)), np.empty((0, 2))
    a, b = zip(*pairs)
    return pa_all[list(a)], pb_all[list(b)]


def run_speckle(fa, fb):
    return speckle.match(fa[0], fb[0])


def ink_fraction(img):
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float((g < 200).mean())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    spec = pattern.PanelSpec("torso_front", W_MM, H_MM, marker_mm=20, pitch_mm=32)
    aruco_img, _ = pattern.render_panel(spec, 0, dpi=DPI)
    aruco_img = cv2.cvtColor(aruco_img, cv2.COLOR_GRAY2BGR)

    dp = dots.DotPanel("torso_front", W_MM, H_MM, dot_mm=12, pitch_mm=25)
    grid = dots.make_marray(*dp.grid_shape, k=4, seed=0)
    index = dots.window_index(grid)
    dots_img = dots.render(dp, grid, dpi=DPI)

    speck_img = cv2.cvtColor(speckle.render(W_MM, H_MM, speckle_mm=4, coverage=0.5, dpi=DPI),
                             cv2.COLOR_GRAY2BGR)

    for name, img in [("aruco", aruco_img), ("dots", dots_img), ("speckle", speck_img)]:
        cv2.imwrite(str(OUT / f"pattern_{name}.png"), cv2.resize(img, None, fx=0.4, fy=0.4,
                                                              interpolation=cv2.INTER_AREA))

    things = {"aruco": f"{spec.count} squares", "dots": f"{grid.size} dots", "speckle": "random spray"}
    print(f"Panel {W_MM}x{H_MM} mm. Ink coverage: aruco {ink_fraction(aruco_img):.0%}, "
          f"dots {ink_fraction(dots_img):.0%}, speckle {ink_fraction(speck_img):.0%}")
    print(f"To make: aruco {things['aruco']}, dots {things['dots']} (4 colours), speckle {things['speckle']}\n")
    print(f"{'scenario':10s} {'res':9s} | {'aruco pts':>10s} {'ok%':>5s} | {'dots pts':>9s} {'ok%':>5s} | "
          f"{'speckle pts':>11s} {'ok%':>5s}")
    print("-" * 80)
    for sname, kw in SCENARIOS.items():
        for rname, res in RESOLUTIONS.items():
            row = []
            for pname, img in [("aruco", aruco_img), ("dots", dots_img), ("speckle", speck_img)]:
                fa, fb = frames(img, kw, res)
                if pname == "aruco":
                    pa, pb = run_aruco(fa, fb)
                elif pname == "dots":
                    pa, pb = run_dots(fa, fb, index)
                else:
                    pa, pb = run_speckle(fa, fb)
                n, c = score(fa, fb, pa, pb)
                row.append((n, c))
                if sname == "torso" and rname == "phone@2m":
                    vis = fa[0].copy()
                    for p in pa.astype(int):
                        cv2.circle(vis, tuple(p), 3, (0, 200, 0), -1)
                    cv2.imwrite(str(OUT / f"found_{pname}_torso_phone.png"), vis)
            cells = " | ".join(f"{n:>9d} {100 * c / max(n, 1):>5.0f}" if i else f"{n:>10d} {100 * c / max(n, 1):>5.0f}"
                               for i, (n, c) in enumerate(row))
            print(f"{sname:10s} {rname:9s} | {cells}")
    print("\nStress cases (phone resolution, lighting, blur, camera move):")
    for sname, (kw, pxmm, gain, cast, motion, seeds) in STRESS.items():
        row = []
        for pname, img in [("aruco", aruco_img), ("dots", dots_img), ("speckle", speck_img)]:
            fa, fb = frames(img, kw, pxmm / PXMM, seeds)
            fa = (light(fa[0], gain, cast, motion),) + fa[1:]
            fb = (light(fb[0], gain, cast, motion),) + fb[1:]
            if pname == "aruco":
                pa, pb = run_aruco(fa, fb)
            elif pname == "dots":
                pa, pb = run_dots(fa, fb, index)
            else:
                pa, pb = run_speckle(fa, fb)
            row.append(score(fa, fb, pa, pb))
            if sname.startswith("3m, dim +"):
                cv2.imwrite(str(OUT / f"stress_{pname}.png"), fa[0])
        print(f"{sname:28s} | " + " | ".join(f"{n:>6d} pts {100 * c / max(n, 1):>4.0f}% ok" for n, c in row))
    print("\npts = point correspondences found between two frames; ok% = share pointing at the same "
          f"spot on the fabric within {TOL_MM:.0f} mm (ground truth).")
    print("aruco and dots points also carry garment coordinates (identity); speckle points don't.")


if __name__ == "__main__":
    main()
