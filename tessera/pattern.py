"""Generate printable marker patterns for garment panels.

Each garment panel (front torso, back torso, left leg, ...) gets a grid of unique
square fiducial markers. The manifest records, for every marker id, which panel it
is on and where its centre sits on the *unstretched* fabric (in mm). Later stages
use that rest position to work out how far the fabric stretched and where on the
body each marker landed.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

# 4x4 bits, 1000 unique ids. Small cells = readable at small print sizes.
DEFAULT_DICT = cv2.aruco.DICT_4X4_1000
DICT_SIZE = {cv2.aruco.DICT_4X4_1000: 1000, cv2.aruco.DICT_APRILTAG_36h11: 587}


@dataclass
class PanelSpec:
    """One flat fabric panel, before sewing."""

    name: str
    width_mm: float
    height_mm: float
    marker_mm: float = 20.0  # printed marker side, black border included
    pitch_mm: float = 30.0  # centre-to-centre spacing

    @property
    def grid(self) -> tuple[int, int]:
        cols = int((self.width_mm - self.marker_mm) // self.pitch_mm) + 1
        rows = int((self.height_mm - self.marker_mm) // self.pitch_mm) + 1
        return cols, rows

    @property
    def count(self) -> int:
        c, r = self.grid
        return c * r


@dataclass
class MarkerRecord:
    id: int
    panel: str
    row: int
    col: int
    x_mm: float  # marker centre on unstretched panel
    y_mm: float


@dataclass
class Manifest:
    dictionary: int
    marker_mm: float
    markers: list[MarkerRecord] = field(default_factory=list)

    def by_id(self) -> dict[int, MarkerRecord]:
        return {m.id: m for m in self.markers}

    def save(self, path: str | Path) -> None:
        data = {"dictionary": self.dictionary, "marker_mm": self.marker_mm,
                "markers": [asdict(m) for m in self.markers]}
        Path(path).write_text(json.dumps(data, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Manifest":
        data = json.loads(Path(path).read_text())
        return cls(data["dictionary"], data["marker_mm"],
                   [MarkerRecord(**m) for m in data["markers"]])


def render_panel(spec: PanelSpec, first_id: int, dpi: int = 150,
                 dictionary: int = DEFAULT_DICT) -> tuple[np.ndarray, list[MarkerRecord]]:
    """Render one panel as a white image with a grid of markers.

    Returns the image (uint8, grayscale) and the marker records for the panel.
    """
    px_per_mm = dpi / 25.4
    w, h = round(spec.width_mm * px_per_mm), round(spec.height_mm * px_per_mm)
    img = np.full((h, w), 255, np.uint8)
    aruco_dict = cv2.aruco.getPredefinedDictionary(dictionary)
    side = round(spec.marker_mm * px_per_mm)
    cols, rows = spec.grid
    # centre the grid on the panel
    used_w = (cols - 1) * spec.pitch_mm + spec.marker_mm
    used_h = (rows - 1) * spec.pitch_mm + spec.marker_mm
    off_x = (spec.width_mm - used_w) / 2
    off_y = (spec.height_mm - used_h) / 2

    records: list[MarkerRecord] = []
    mid = first_id
    for r in range(rows):
        for c in range(cols):
            if mid >= DICT_SIZE.get(dictionary, 10**9):
                raise ValueError(
                    f"Ran out of unique markers at id {mid}. Use a larger pitch, "
                    "fewer panels, or a bigger dictionary (see docs/patterns.md).")
            x0 = off_x + c * spec.pitch_mm
            y0 = off_y + r * spec.pitch_mm
            px, py = round(x0 * px_per_mm), round(y0 * px_per_mm)
            marker = cv2.aruco.generateImageMarker(aruco_dict, mid, side)
            img[py:py + side, px:px + side] = marker
            records.append(MarkerRecord(mid, spec.name, r, c,
                                        x0 + spec.marker_mm / 2, y0 + spec.marker_mm / 2))
            mid += 1
    return img, records


def render_garment(panels: list[PanelSpec], out_dir: str | Path, dpi: int = 150,
                   dictionary: int = DEFAULT_DICT) -> Manifest:
    """Render every panel to PNG and write a single manifest.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(dictionary, panels[0].marker_mm)
    next_id = 0
    for spec in panels:
        img, recs = render_panel(spec, next_id, dpi, dictionary)
        cv2.imwrite(str(out / f"panel_{spec.name}.png"), img)
        manifest.markers.extend(recs)
        next_id += len(recs)
    manifest.save(out / "manifest.json")
    return manifest


# A first-guess layout for a size-M compression top and leggings.
# Real panel shapes come from a pattern maker; rectangles are enough to test the pipeline.
STARTER_GARMENT = [
    PanelSpec("torso_front", 450, 600, marker_mm=20, pitch_mm=32),
    PanelSpec("torso_back", 450, 600, marker_mm=20, pitch_mm=32),
    PanelSpec("leg_left", 300, 900, marker_mm=20, pitch_mm=40),
    PanelSpec("leg_right", 300, 900, marker_mm=20, pitch_mm=40),
]
