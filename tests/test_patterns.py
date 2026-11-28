"""Tests for the alternative patterns: colour-coded dots and random speckle."""

import cv2
import numpy as np
import pytest

from tessera import dots, speckle, synthetic

DPI = 150
PXMM = DPI / 25.4
PHONE = 2.7 / PXMM  # shrink to ~phone resolution at 2 m


def _frame(img, seed, geo, res=PHONE, gain=1.0, cast=(1, 1, 1)):
    photo = synthetic.fake_photo(img, seed=seed, **geo)
    h, w = img.shape[:2]
    mx, my = synthetic.coord_maps(h, w, PXMM, seed=seed, **{k: geo[k] for k in ("sx", "sy", "wrap_deg", "tilt")})
    photo = np.clip(photo.astype(np.float32) * gain * np.array(cast, np.float32), 0, 255).astype(np.uint8)
    photo = cv2.resize(photo, None, fx=res, fy=res, interpolation=cv2.INTER_AREA)
    mx = cv2.resize(mx, None, fx=res, fy=res, interpolation=cv2.INTER_NEAREST)
    my = cv2.resize(my, None, fx=res, fy=res, interpolation=cv2.INTER_NEAREST)
    return photo, mx, my


TORSO = dict(sx=1.25, sy=1.05, wrap_deg=120, tilt=0.06)


def test_dot_windows_unique_across_whole_garment():
    grids, index = dots.build_garment(dots.DOT_GARMENT)
    codes = []
    for g in grids.values():
        for r in range(1, g.shape[0] - 1):
            for c in range(1, g.shape[1] - 1):
                w = g[r - 1:r + 2, c - 1:c + 2]
                codes += [w.tobytes(), w[::-1, ::-1].tobytes()]
    assert len(codes) == len(set(codes))  # also unique when seen upside down
    assert len(index) == len(codes) // 2


def test_dots_decode_correctly_in_dim_warm_light():
    panel = dots.DotPanel("t", 450, 600, dot_mm=12, pitch_mm=25)
    grid = dots.make_marray(*panel.grid_shape, seed=0)
    img = dots.render(panel, grid, dpi=DPI)
    photo, mx, my = _frame(img, 1, dict(TORSO, blur=1.0, noise=6), res=1.8 / PXMM,
                           gain=0.55, cast=(0.75, 0.95, 1.15))
    pts, cols = dots.find_dots(photo)
    found = dots.decode(pts, cols, dots.window_index(grid))
    assert len(found) >= 0.9 * grid.size
    # check each decoded grid position against where that dot really is on the panel
    rows, ncols = grid.shape
    off_x = panel.dot_mm / 2 + (panel.width_mm - ((ncols - 1) * panel.pitch_mm + panel.dot_mm)) / 2
    off_y = panel.dot_mm / 2 + (panel.height_mm - ((rows - 1) * panel.pitch_mm + panel.dot_mm)) / 2
    wrong = 0
    for i, (r, c) in found.items():
        x, y = np.round(pts[i]).astype(int)
        tx, ty = mx[y, x], my[y, x]
        ex, ey = off_x + c * panel.pitch_mm, off_y + r * panel.pitch_mm
        if not (abs(tx - ex) < 5 and abs(ty - ey) < 5):
            wrong += 1
    assert wrong == 0


def test_speckle_gives_many_correct_matches_between_frames():
    img = cv2.cvtColor(speckle.render(450, 600, speckle_mm=4, coverage=0.5, dpi=DPI), cv2.COLOR_GRAY2BGR)
    a = _frame(img, 0, dict(TORSO, blur=1.0, noise=6))
    b = _frame(img, 1, dict(TORSO, blur=1.0, noise=6))
    pa, pb = speckle.match(a[0], b[0])
    assert len(pa) > 1000

    def look(f, p):
        q = np.round(p).astype(int)
        return np.stack([f[1][q[:, 1], q[:, 0]], f[2][q[:, 1], q[:, 0]]], 1)

    ta, tb = look(a, pa), look(b, pb)
    ok = np.isfinite(ta).all(1) & np.isfinite(tb).all(1)
    err = np.linalg.norm(ta[ok] - tb[ok], axis=1)
    assert (err < 3).mean() > 0.99
