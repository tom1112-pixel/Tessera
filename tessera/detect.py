"""Find markers in a photo and estimate how much the fabric around each one stretched."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .pattern import DEFAULT_DICT


@dataclass
class Detection:
    id: int
    corners: np.ndarray  # (4, 2) image px, order: TL, TR, BR, BL

    @property
    def center(self) -> np.ndarray:
        return self.corners.mean(axis=0)

    @property
    def side_px(self) -> float:
        c = self.corners
        return float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))

    @property
    def aspect(self) -> float:
        """Horizontal / vertical edge length. 1.0 = no anisotropic stretch (in a frontal view)."""
        c = self.corners
        horiz = (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])) / 2
        vert = (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2
        return float(horiz / vert)


def make_detector(dictionary: int = DEFAULT_DICT) -> cv2.aruco.ArucoDetector:
    params = cv2.aruco.DetectorParameters()
    # Sub-pixel corners for accurate geometry. Otherwise OpenCV defaults: loosening
    # polygonalApproxAccuracyRate / adaptiveThreshWinSizeMax was tested and gave false
    # detections on large markers without helping on curved, blurry ones.
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dictionary), params)


def detect(image: np.ndarray, detector: cv2.aruco.ArucoDetector | None = None) -> list[Detection]:
    detector = detector or make_detector()
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return []
    return [Detection(int(i), c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners)]


def draw(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    for d in detections:
        pts = d.corners.astype(np.int32)
        cv2.polylines(out, [pts], True, (0, 200, 0), 2)
        cv2.putText(out, str(d.id), tuple(d.center.astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (0, 0, 255), 1, cv2.LINE_AA)
    return out


def neighbour_stretch(detections: list[Detection], manifest_by_id: dict,
                      px_per_mm: float) -> dict[int, tuple[float, float]]:
    """Fabric stretch around each marker, from distance to its grid neighbours.

    Compares the image distance between a marker and its right / lower neighbour
    with their rest distance on the flat panel. Only meaningful for a roughly
    frontal, flat patch with known scale (px_per_mm); the 3D pipeline replaces this.
    Returns {id: (stretch_x, stretch_y)}; 1.0 = unstretched.
    """
    by_pos = {}
    for d in detections:
        rec = manifest_by_id.get(d.id)
        if rec:
            by_pos[(rec.panel, rec.row, rec.col)] = (d, rec)
    out = {}
    for (panel, r, c), (d, rec) in by_pos.items():
        sx = sy = float("nan")
        right = by_pos.get((panel, r, c + 1))
        down = by_pos.get((panel, r + 1, c))
        if right:
            rest = abs(right[1].x_mm - rec.x_mm) * px_per_mm
            sx = float(np.linalg.norm(right[0].center - d.center) / rest)
        if down:
            rest = abs(down[1].y_mm - rec.y_mm) * px_per_mm
            sy = float(np.linalg.norm(down[0].center - d.center) / rest)
        out[d.id] = (sx, sy)
    return out
