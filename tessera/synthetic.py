"""Fake 'photos' of a printed panel, to test detection before we have fabric.

Simulates three things a real photo of a worn garment does to the print:
1. stretch (fabric pulled wider than it is tall, or the reverse),
2. a curved surface (the panel wraps around a cylinder, like a torso), and
3. a perspective camera, blur and sensor noise.
"""

from __future__ import annotations

import cv2
import numpy as np


def stretch(img: np.ndarray, sx: float, sy: float) -> np.ndarray:
    return cv2.resize(img, None, fx=sx, fy=sy, interpolation=cv2.INTER_LINEAR)


def wrap_cylinder(img: np.ndarray, wrap_deg: float = 120.0, border=(255, 255, 255)) -> np.ndarray:
    """View a flat panel wrapped around a vertical cylinder, seen from the front.

    wrap_deg = how much of the cylinder the panel covers. A torso front panel
    covers roughly 150-180 degrees.
    """
    h, w = img.shape[:2]
    theta = np.deg2rad(wrap_deg)
    radius = w / theta  # arc length = panel width
    out_w = int(2 * radius * np.sin(theta / 2))
    xs = np.arange(out_w) - out_w / 2
    # inverse map: screen x -> angle -> arc position on the flat panel
    ang = np.arcsin(np.clip(xs / radius, -1, 1))
    src_x = (ang * radius + w / 2).astype(np.float32)
    map_x = np.tile(src_x, (h, 1))
    map_y = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, out_w))
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderValue=border)


def perspective(img: np.ndarray, tilt: float = 0.08, rng: np.random.Generator | None = None,
                border=(255, 255, 255)) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = rng.uniform(-tilt, tilt, (4, 2)) * [w, h]
    dst = (src + jitter).astype(np.float32)
    dst -= dst.min(axis=0)
    size = tuple(np.ceil(dst.max(axis=0)).astype(int))
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, m, size, borderValue=border)


def degrade(img: np.ndarray, blur: float = 1.0, noise: float = 6.0,
            rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    out = cv2.GaussianBlur(img, (0, 0), blur) if blur > 0 else img.copy()
    out = out.astype(np.float32) + rng.normal(0, noise, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def fake_photo(panel: np.ndarray, sx: float = 1.25, sy: float = 1.05, wrap_deg: float = 120,
               tilt: float = 0.06, blur: float = 1.0, noise: float = 6.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = stretch(panel, sx, sy)
    img = wrap_cylinder(img, wrap_deg)
    img = perspective(img, tilt, rng)
    return degrade(img, blur, noise, rng)


def coord_maps(h: int, w: int, px_per_mm: float, sx: float = 1.25, sy: float = 1.05,
               wrap_deg: float = 120, tilt: float = 0.06, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Ground truth for fake_photo: for every output pixel, the panel position (mm) it shows.

    Runs the same geometric steps with the same random draw, on images that hold
    x_mm and y_mm instead of colours. Pixels showing no fabric get NaN.
    """
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    out = []
    for m in (xs / px_per_mm, ys / px_per_mm):
        rng = np.random.default_rng(seed)
        img = stretch(m, sx, sy)
        img = wrap_cylinder(img, wrap_deg, border=-1)
        img = perspective(img, tilt, rng, border=-1)
        img[img < 0] = np.nan
        out.append(img)
    return out[0], out[1]
