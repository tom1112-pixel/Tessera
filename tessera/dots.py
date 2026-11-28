"""Colour-coded dot grid: a DIY-friendly marker pattern with built-in identity.

Every grid point is one round dot in one of K colours. Colours are chosen so that
every 3x3 window of neighbouring dots is unique on the whole garment (an
"M-array", the 2D version of a De Bruijn sequence). Seeing any 3x3 patch tells you
exactly where on the garment you are, just like an ArUco id, but each point is a
single dot: one dab of fabric paint, one sticker, or one stroke of a marker.

Same idea as colour-coded structured light and Scholz et al. 2005,
"Garment Motion Capture Using Color-Coded Patterns".
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# BGR. Chosen to be easy to buy as fabric markers / paint and far apart in hue.
PALETTE = {
    "black": (20, 20, 20),
    "red": (40, 40, 220),
    "green": (60, 170, 40),
    "blue": (200, 90, 20),
}
NAMES = list(PALETTE)


def make_marray(rows: int, cols: int, k: int = 4, win: int = 3, seed: int = 0,
                max_tries: int = 200, seen: set[bytes] | None = None) -> np.ndarray:
    """Random fill with backtracking-free restarts until every win x win window is unique.

    Also requires windows to be unique under 180 degree rotation, so a patch seen
    upside down (person bending, camera flipped) can't be mistaken for another one.
    Pass the same `seen` set for every panel to make windows unique across a garment.
    """
    rng = np.random.default_rng(seed)
    shared = seen if seen is not None else set()
    for _ in range(max_tries):
        grid = -np.ones((rows, cols), int)
        seen = set(shared)
        ok = True
        for r in range(rows):
            for c in range(cols):
                for _attempt in range(40):
                    grid[r, c] = rng.integers(k)
                    if r >= win - 1 and c >= win - 1:
                        w = grid[r - win + 1:r + 1, c - win + 1:c + 1]
                        key, rot = w.tobytes(), w[::-1, ::-1].tobytes()
                        if key in seen or rot in seen or key == rot:
                            continue
                        seen.add(key)
                    break
                else:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            shared |= seen
            return grid
    raise RuntimeError("could not build a unique M-array; use more colours or a smaller grid")


def window_index(grid: np.ndarray, win: int = 3) -> dict[bytes, tuple[int, int]]:
    """Map each window's colour code -> grid position of its centre."""
    idx = {}
    rows, cols = grid.shape
    h = win // 2
    for r in range(h, rows - h):
        for c in range(h, cols - h):
            idx[grid[r - h:r + h + 1, c - h:c + h + 1].tobytes()] = (r, c)
    return idx


@dataclass
class DotPanel:
    name: str
    width_mm: float
    height_mm: float
    dot_mm: float = 12.0
    pitch_mm: float = 25.0

    @property
    def grid_shape(self) -> tuple[int, int]:
        cols = int((self.width_mm - self.dot_mm) // self.pitch_mm) + 1
        rows = int((self.height_mm - self.dot_mm) // self.pitch_mm) + 1
        return rows, cols


def render(panel: DotPanel, grid: np.ndarray, dpi: int = 150) -> np.ndarray:
    pxmm = dpi / 25.4
    img = np.full((round(panel.height_mm * pxmm), round(panel.width_mm * pxmm), 3), 255, np.uint8)
    rows, cols = grid.shape
    off = panel.dot_mm / 2 + (panel.width_mm - ((cols - 1) * panel.pitch_mm + panel.dot_mm)) / 2
    offy = panel.dot_mm / 2 + (panel.height_mm - ((rows - 1) * panel.pitch_mm + panel.dot_mm)) / 2
    rad = round(panel.dot_mm / 2 * pxmm)
    for r in range(rows):
        for c in range(cols):
            x = round((off + c * panel.pitch_mm) * pxmm)
            y = round((offy + r * panel.pitch_mm) * pxmm)
            cv2.circle(img, (x, y), rad, PALETTE[NAMES[grid[r, c]]], -1, cv2.LINE_AA)
    return img


# A hand-made top and leggings. Legs use a wider pitch: fewer dots to make.
DOT_GARMENT = [
    DotPanel("torso_front", 450, 600, dot_mm=12, pitch_mm=25),
    DotPanel("torso_back", 450, 600, dot_mm=12, pitch_mm=25),
    DotPanel("leg_left", 300, 900, dot_mm=12, pitch_mm=30),
    DotPanel("leg_right", 300, 900, dot_mm=12, pitch_mm=30),
]


def build_garment(panels: list[DotPanel], k: int = 4, seed: int = 0):
    """Colour grids for every panel, with 3x3 windows unique across the whole garment.

    Returns ({panel name: grid}, {window code: (panel name, row, col)}).
    """
    seen: set[bytes] = set()
    grids, index = {}, {}
    for i, p in enumerate(panels):
        g = make_marray(*p.grid_shape, k=k, seed=seed + i, seen=seen)
        grids[p.name] = g
        for code, (r, c) in window_index(g).items():
            index[code] = (p.name, r, c)
    return grids, index


# ---------- detection ----------

def classify(bgr: np.ndarray) -> int:
    """Nearest palette colour in a lighting-tolerant space (chromaticity + darkness)."""
    b, g, r = [float(v) for v in bgr]
    s = b + g + r + 1e-6
    if s / 3 < 70 and max(b, g, r) - min(b, g, r) < 40:
        return NAMES.index("black")
    chrom = np.array([b / s, g / s, r / s])
    best, bd = 0, 1e9
    for i, name in enumerate(NAMES):
        if name == "black":
            continue
        pb, pg, pr = PALETTE[name]
        ps = pb + pg + pr
        d = np.sum((chrom - np.array([pb / ps, pg / ps, pr / ps])) ** 2)
        if d < bd:
            best, bd = i, d
    return best


def normalise_light(img: np.ndarray) -> np.ndarray:
    """Divide out the local colour of the white fabric (brightness, colour cast, shading).

    Morphological closing with a kernel bigger than a dot erases the dots and leaves
    the fabric's own colour at every pixel; dividing by it makes the fabric white again.
    """
    h, w = img.shape[:2]
    k = max(15, (min(h, w) // 20) | 1)
    bg = cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 3).astype(np.float32)
    out = img.astype(np.float32) / np.maximum(bg, 1) * 255
    return np.clip(out, 0, 255).astype(np.uint8)


def find_dots(img: np.ndarray, min_area: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Return dot centres (N,2) and colour labels (N,)."""
    img = normalise_light(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # a dot is anything clearly darker than the white fabric OR strongly coloured
    mask = ((gray < 150) | (hsv[..., 1] > 90)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
    pts, cols = [], []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if a < min_area or max(w, h) > 4 * min(w, h):
            continue
        # erode the dot's own mask so the colour sample avoids the blurred rim
        m = (lab == i).astype(np.uint8)
        core = cv2.erode(m, np.ones((3, 3), np.uint8))
        sel = core.astype(bool) if core.any() else m.astype(bool)
        pts.append(cent[i])
        cols.append(classify(np.median(img[sel], axis=0)))
    return np.array(pts, float).reshape(-1, 2), np.array(cols, int)


def decode(pts: np.ndarray, cols: np.ndarray, index: dict, win: int = 3) -> dict[int, tuple]:
    """Assign grid (row, col) to detected dots using their 3x3 colour neighbourhood.

    Assumes the garment is roughly upright in the image (person standing), so
    'right' and 'down' neighbours can be found by direction. Each decoded window
    votes for all 9 of its dots; a dot keeps its most-voted position.
    """
    if len(pts) < 9:
        return {}
    from scipy.spatial import cKDTree

    tree = cKDTree(pts)
    d, nn = tree.query(pts, k=min(9, len(pts)))
    votes: dict[int, dict[tuple[int, int], int]] = {}

    def step(i: int, vec: np.ndarray, tol: float) -> int | None:
        target = pts[i] + vec
        dist, j = tree.query(target)
        return int(j) if dist < tol else None

    for i in range(len(pts)):
        neigh = pts[nn[i, 1:]] - pts[i]
        if len(neigh) < 4:
            continue
        ang = np.degrees(np.arctan2(neigh[:, 1], neigh[:, 0]))
        lens = np.linalg.norm(neigh, axis=1)
        right = [k for k in range(len(neigh)) if abs(ang[k]) < 35]
        down = [k for k in range(len(neigh)) if abs(ang[k] - 90) < 35]
        if not right or not down:
            continue
        vr = neigh[min(right, key=lambda k: lens[k])]
        vd = neigh[min(down, key=lambda k: lens[k])]
        tol = 0.35 * min(np.linalg.norm(vr), np.linalg.norm(vd))
        # walk the 3x3 window around i, re-estimating local vectors as we go
        ids = np.full((3, 3), -1)
        ids[1, 1] = i
        for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            j = step(i, dc * vr + dr * vd, tol)
            if j is not None:
                ids[1 + dr, 1 + dc] = j
        for dr, dc in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
            base = ids[1, 1 + dc]
            if base >= 0:
                j = step(base, dr * vd, tol)
                if j is not None:
                    ids[1 + dr, 1 + dc] = j
        if (ids < 0).any() or len(set(ids.ravel())) < 9:
            continue
        code = cols[ids].astype(int)
        pos = index.get(code.tobytes())
        if pos is None:
            continue
        *panel, r0, c0 = pos  # index values are (row, col) or (panel, row, col)
        for a in range(3):
            for b in range(3):
                v = votes.setdefault(int(ids[a, b]), {})
                key = (*panel, r0 + a - 1, c0 + b - 1)
                v[key] = v.get(key, 0) + 1
    return {i: max(v, key=v.get) for i, v in votes.items()}
