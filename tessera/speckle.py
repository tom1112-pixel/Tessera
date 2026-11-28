"""Random speckle pattern: the cheapest pattern there is.

Engineers measure how materials stretch by spraying a random black-on-white
speckle on them and tracking it with digital image correlation (DIC). A random
texture is also exactly what photogrammetry needs to match points between photos.

DIY: flick or spray black fabric paint, dab with a sponge, or dot with markers.
No identity per point, so location on the garment comes from tracking through the
video and from fitting a body model, not from the print.
"""

from __future__ import annotations

import cv2
import numpy as np


def render(width_mm: float, height_mm: float, speckle_mm: float = 4.0, coverage: float = 0.5,
           dpi: int = 150, seed: int = 0) -> np.ndarray:
    """Random dots of roughly equal size until ~coverage of the area is black.

    DIC guidance: consistent speckle size, 40-70% coverage, no directional bias.
    """
    rng = np.random.default_rng(seed)
    pxmm = dpi / 25.4
    w, h = round(width_mm * pxmm), round(height_mm * pxmm)
    img = np.full((h, w), 255, np.uint8)
    r = speckle_mm / 2 * pxmm
    dot_area = np.pi * r * r
    # overlap means we need more dots than area / dot_area to hit the target
    n = int(-np.log(1 - coverage) * w * h / dot_area)
    xs, ys = rng.uniform(0, w, n), rng.uniform(0, h, n)
    rs = r * rng.uniform(0.8, 1.2, n)
    for x, y, rr in zip(xs, ys, rs):
        cv2.circle(img, (int(x), int(y)), max(1, int(rr)), 0, -1, cv2.LINE_AA)
    return img


def match(img_a: np.ndarray, img_b: np.ndarray, ratio: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    """SIFT matches between two views, filtered by ratio test and a RANSAC fundamental matrix.

    Returns matched points (N,2) in each image. For a curved, stretched surface a
    homography is the wrong model; a fundamental matrix only assumes a rigid camera
    move, which is what two video frames of a still person are.
    """
    sift = cv2.SIFT_create(nfeatures=8000)
    ka, da = sift.detectAndCompute(img_a, None)
    kb, db = sift.detectAndCompute(img_b, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return np.empty((0, 2)), np.empty((0, 2))
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < 8:
        return np.empty((0, 2)), np.empty((0, 2))
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    _, inl = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 2.0, 0.999)
    if inl is None:
        return np.empty((0, 2)), np.empty((0, 2))
    keep = inl.ravel().astype(bool)
    return pa[keep], pb[keep]
