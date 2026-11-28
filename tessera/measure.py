"""Turn 3D marker positions into body measurements.

Once the multi-view reconstruction gives a 3D position for each marker, a
circumference is the length of the closed loop through the markers of one band
(e.g. every marker on row 12 of the torso panels = waist). Tape measures go around
the convex hull of the body, not into hollows, so we measure the hull of the loop.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import ConvexHull


def fit_plane(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares plane. Returns (centroid, unit normal)."""
    centroid = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centroid)
    return centroid, vt[-1]


def project_to_plane(points: np.ndarray) -> np.ndarray:
    """Project 3D points onto their best-fit plane, returning 2D coordinates."""
    centroid, normal = fit_plane(points)
    # two orthonormal axes inside the plane
    a = np.cross(normal, [1.0, 0, 0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(normal, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(normal, a)
    rel = points - centroid
    return np.stack([rel @ a, rel @ b], axis=1)


def circumference(points_3d: np.ndarray, hull: bool = True, smooth: bool = False) -> float:
    """Tape-measure circumference of a ring of 3D points (same units as input).

    hull=True: straight lines around the convex hull (bridges hollows, like a tape).
    smooth=True: a closed smooth curve through the hull points. With sparse points
    (e.g. 13 dots around a thigh) straight lines cut corners and read ~1% short; the
    smooth curve fixes that.
    """
    pts = np.asarray(points_3d, float)
    if len(pts) < 3:
        raise ValueError("need at least 3 points")
    flat = project_to_plane(pts)
    if smooth:
        from scipy.interpolate import splev, splprep

        loop = flat[ConvexHull(flat).vertices]
        closed = np.vstack([loop, loop[:1]])
        tck, _ = splprep([closed[:, 0], closed[:, 1]], s=0, per=1)
        xs, ys = splev(np.linspace(0, 1, 2000), tck)
        curve = np.stack([xs, ys], 1)
        return float(np.sum(np.linalg.norm(np.diff(curve, axis=0), axis=1)))
    if hull:
        loop = flat[ConvexHull(flat).vertices]
    else:  # follow the points in angular order around their centre
        ang = np.arctan2(flat[:, 1], flat[:, 0])
        loop = flat[np.argsort(ang)]
    return float(np.sum(np.linalg.norm(np.roll(loop, -1, axis=0) - loop, axis=1)))


def circumference_partial(points_3d: np.ndarray) -> float:
    """Circumference from a ring with a gap (e.g. inner thigh hidden between the legs).

    Fits an ellipse to the visible points in their best-fit plane and returns its
    perimeter. Body cross-sections at thigh, calf, upper arm are close to ellipses,
    so this fills a gap far better than joining the visible dots.
    """
    flat = project_to_plane(np.asarray(points_3d, float)).astype(np.float32)
    if len(flat) < 5:
        raise ValueError("need at least 5 points to fit an ellipse")
    (_, _), (d1, d2), _ = cv2.fitEllipse(flat * 1e4)  # scale up: fitEllipse prefers pixel-sized numbers
    a, b = d1 / 2e4, d2 / 2e4
    h = ((a - b) / (a + b)) ** 2
    return float(np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h))))


def length(p: np.ndarray, q: np.ndarray) -> float:
    """Straight-line length between two landmarks (e.g. crotch to ankle = inseam)."""
    return float(np.linalg.norm(np.asarray(p, float) - np.asarray(q, float)))


def scale_from_height(points_3d: np.ndarray, vertical_axis: int, height_mm: float) -> float:
    """Metric scale factor for an unscaled reconstruction, using the user's stated height.

    Photogrammetry output has arbitrary scale. The garment can't give scale on its
    own (it stretches), so we need one known length: height, or a reference card
    on the floor. Returns the factor to multiply reconstruction units by to get mm.
    """
    span = np.ptp(np.asarray(points_3d)[:, vertical_axis])
    return height_mm / span
