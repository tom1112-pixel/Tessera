"""Tiny software renderer: a Body wearing the dot garment, seen by a phone camera.

Painter's algorithm with OpenCV polygon fills: the body is cut into small quads, each
dot is a small disc lying on the surface, everything is sorted far-to-near and
drawn with simple diffuse lighting. Good enough to test detection and 3D
reconstruction against exact ground truth; not photorealistic.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import dots
from .body import Body
from .garment import Dot

SHIFT = 4  # sub-pixel precision for cv2.fillPoly
FABRIC = np.array([235, 235, 235], float)


@dataclass
class Camera:
    K: np.ndarray
    R: np.ndarray  # world -> camera rotation (OpenCV: x right, y down, z forward)
    C: np.ndarray  # camera centre in world
    size: tuple[int, int]  # (width, height)

    @property
    def P(self) -> np.ndarray:
        return self.K @ np.hstack([self.R, (-self.R @ self.C)[:, None]])

    def project(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xc = (X - self.C) @ self.R.T
        uv = Xc[:, :2] / Xc[:, 2:3] * [self.K[0, 0], self.K[1, 1]] + [self.K[0, 2], self.K[1, 2]]
        return uv, Xc[:, 2]


def look_at(C, target, f: float = 3000.0, size=(3000, 4000)) -> Camera:
    C, target = np.asarray(C, float), np.asarray(target, float)
    fwd = target - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]])
    return Camera(K, np.stack([right, down, fwd]), C, size)


def orbit(n: int = 8, radius: float = 2.6, height: float = 1.1, target=(0, 0, 0.75),
          start_deg: float = 90.0, **kw) -> list[Camera]:
    """Cameras evenly spaced around the person, like walking around them with a phone.
    start_deg=90 puts the first camera straight in front (+y)."""
    cams = []
    for i in range(n):
        a = np.deg2rad(start_deg + 360.0 * i / n)
        cams.append(look_at((radius * np.cos(a), radius * np.sin(a), height), target, **kw))
    return cams


def _shade(normal: np.ndarray, to_cam: np.ndarray) -> float:
    light = to_cam / np.linalg.norm(to_cam) + np.array([0.0, 0.0, 0.6])
    light /= np.linalg.norm(light)
    return 0.35 + 0.65 * max(0.0, float(normal @ light))


def render(body: Body, garment_dots: list[Dot], cam: Camera, z_step: float = 0.01,
           n_theta: int = 120, wall=(170, 175, 180), noise: float = 3.0, blur: float = 0.8,
           seed: int = 0) -> np.ndarray:
    w, h = cam.size
    img = np.empty((h, w, 3), np.uint8)
    img[:] = wall
    prims = []  # (depth, polygon px (N,2), colour BGR)

    for part in body.parts.values():
        z0, z1 = part.z_range
        zs = np.arange(z0, z1 + 1e-9, z_step)
        ths = np.linspace(0, 2 * np.pi, n_theta + 1)
        grid = np.stack([part.point(z, ths)[0] for z in zs])  # (Z, T, 3)
        for i in range(len(zs) - 1):
            zc = (zs[i] + zs[i + 1]) / 2
            mids = (ths[:-1] + ths[1:]) / 2
            cen, nrm = part.point(zc, mids)
            to_cam = cam.C - cen
            vis = np.einsum("ij,ij->i", nrm, to_cam) > 0
            for j in np.nonzero(vis)[0]:
                quad = np.stack([grid[i, j], grid[i, j + 1], grid[i + 1, j + 1], grid[i + 1, j]])
                uv, depth = cam.project(quad)
                if (depth <= 0).any():
                    continue
                col = FABRIC * _shade(nrm[j], to_cam[j])
                prims.append((float(np.linalg.norm(to_cam[j])), uv, col))

    # dots: small discs in the tangent plane, printed flush (0.2 mm lift only to avoid z-fighting);
    # draw order is forced with a depth bias instead of lifting them geometrically
    k = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    for d in garment_dots:
        to_cam = cam.C - d.pos
        if d.normal @ to_cam <= 0:
            continue
        n = d.normal
        u = np.cross(n, [0, 0, 1.0])
        if np.linalg.norm(u) < 1e-6:
            u = np.array([1.0, 0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        r = d.dot_mm / 2000 if hasattr(d, "dot_mm") else 0.006
        disc = d.pos + 0.0002 * n + r * (np.outer(np.cos(k), u) + np.outer(np.sin(k), v))
        uv, depth = cam.project(disc)
        if (depth <= 0).any():
            continue
        col = np.array(dots.PALETTE[dots.NAMES[d.colour]], float) * _shade(n, to_cam)
        prims.append((float(np.linalg.norm(to_cam)) - 0.008, uv, col))

    prims.sort(key=lambda p: -p[0])
    scale = 1 << SHIFT
    for _, uv, col in prims:
        pts = np.round(uv * scale).astype(np.int32)
        cv2.fillPoly(img, [pts], tuple(float(c) for c in np.clip(col, 0, 255)), cv2.LINE_AA, SHIFT)

    rng = np.random.default_rng(seed)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if noise:
        img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img
