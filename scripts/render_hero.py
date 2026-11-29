"""Presentation renders of the Tessera v1 garment on a mannequin.

Shaded 3D renders (orthographic, studio lighting, supersampled) of the dot top and
leg sleeves, drawn from the same body and dot layout the measuring code uses.

Outputs (outputs/hero/):
  front.png, back.png  - framed exactly like the spec-sheet illustrations
                         (400 px/m, 360 x 758 at 1x), rendered at 3x
  three_quarter.png    - hero shot from front-left

Run:  python scripts/render_hero.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tessera import body as bodymod, dots, garment  # noqa: E402
from tessera.body import Part  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "hero"
Z_TOP = 1.80
FABRIC = np.array([247, 247, 249], float)  # BGR, garment
SKIN = np.array([178, 184, 190], float)  # BGR, warm grey mannequin
SHOE = np.array([70, 66, 62], float)


def _smooth(sections, n: int = 60, cx: float | None = None):
    """Resample a tube's sections with a smooth (monotone cubic) curve so knees, calves
    and shoulders look rounded instead of faceted."""
    from scipy.interpolate import PchipInterpolator

    arr = np.array(sections, float)
    zs = np.linspace(arr[0, 0], arr[-1, 0], n)
    cols = [PchipInterpolator(arr[:, 0], arr[:, k])(zs) for k in range(1, arr.shape[1])]
    if cx is not None and arr.shape[1] == 3:
        cols.append(np.full_like(zs, cx))
    return [tuple(v) for v in np.stack([zs] + cols, 1)]


def _ellipsoid(zc, rz, ra, rb, n=40):
    zs = np.linspace(zc - rz * 0.999, zc + rz * 0.999, n)
    f = np.sqrt(np.clip(1 - ((zs - zc) / rz) ** 2, 1e-4, 1))
    return [(z, ra * k, rb * k) for z, k in zip(zs, f)]


def display_body() -> dict[str, Part]:
    b = bodymod.Body.size_m()
    t = b.parts["torso"]
    parts = {}
    parts["torso"] = Part("torso", _smooth([(0.797, .167, .113)] + t.sections[1:] +
                                           [(1.44, .178, .102), (1.48, .135, .080), (1.52, .060, .055)]))
    parts["neck"] = Part("neck", [(1.50, .052, .050), (1.60, .046, .048)])
    head = _ellipsoid(1.675, 0.115, 0.078, 0.094)
    parts["head"] = Part("head", head)
    leg = b.parts["leg_left"].sections
    for s in (-1, 1):
        # legs angle in slightly: feet stay ~26 cm apart (the scan stance), tops meet the hip
        foot_cx, top_cx = 0.13, 0.088
        lsec = [(0.07, .034, .040)] + leg[:-1] + [(0.80, .084, .087)]
        lsec = [(z, a, bb, s * (foot_cx + (top_cx - foot_cx) * (z - 0.07) / (0.80 - 0.07))) for z, a, bb in lsec]
        name = "leg_left" if s < 0 else "leg_right"
        parts[name] = Part(name, _smooth(lsec, 80))
        parts[f"arm{s}"] = Part(f"arm{s}", _smooth([(0.86, .028, .032, s * .325), (1.00, .032, .036, s * .305),
                                                    (1.20, .040, .044, s * .272), (1.36, .050, .054, s * .238),
                                                    (1.46, .050, .052, s * .212), (1.49, .030, .034, s * .200)]))
        parts[f"hand{s}"] = Part(f"hand{s}", _smooth([(0.74, .010, .012, s * .343), (0.77, .026, .018, s * .341),
                                                      (0.83, .030, .021, s * .333), (0.875, .024, .022, s * .326)]))
        parts[f"shoe{s}"] = Part(f"shoe{s}", _smooth([(0.0, .045, .062), (0.05, .048, .066), (0.085, .036, .044)]),
                                 cx=s * foot_cx, cy=0.02)
    return parts


def display_garment_body() -> bodymod.Body:
    """The display body's torso and legs, so the dots sit exactly on the rendered surface."""
    p = display_body()
    return bodymod.Body({k: p[k] for k in ("torso", "leg_left", "leg_right")})


def colour_of(name: str, part: Part, z: float, theta: float) -> np.ndarray:
    if name == "torso":
        if garment.TOP_Z[1] <= z <= garment.TOP_Z[0]:
            return FABRIC
        if garment.TOP_Z[0] < z <= 1.47:  # straps over the shoulders
            a, _ = part.ab(z)
            x = a * np.cos(theta)
            if abs(abs(x) - 0.105) < 0.017:
                return FABRIC
        return SKIN
    if name.startswith("leg"):
        return FABRIC if garment.LEG_Z[1] <= z <= garment.LEG_Z[0] else SKIN
    if name.startswith("shoe"):
        return SHOE
    return SKIN


class Ortho:
    def __init__(self, azimuth_deg: float, scale: float, size: tuple[int, int], cx: float = 0.0):
        a = np.deg2rad(azimuth_deg)
        self.to_cam = np.array([np.cos(a), np.sin(a), 0.0])  # unit vector from scene towards camera
        self.right = np.cross(-self.to_cam, [0, 0, 1.0])
        self.S, self.size, self.cx = scale, size, cx

    def project(self, p: np.ndarray) -> np.ndarray:
        u = self.size[0] / 2 + (p @ self.right - self.cx) * self.S
        v = (Z_TOP - p[..., 2]) * self.S + 20 * self.S / 400
        return np.stack([u, v], -1)

    def depth(self, p: np.ndarray) -> np.ndarray:
        return -(p @ self.to_cam)  # bigger = farther


def shade(n: np.ndarray, view: np.ndarray) -> np.ndarray:
    # lights move with the camera, so front, back and 3/4 views are lit the same way
    right = np.cross(-view, [0, 0, 1.0])
    up = np.array([0, 0, 1.0])
    key = -0.5 * right + 0.75 * view + 0.55 * up
    key /= np.linalg.norm(key)
    fill = 0.7 * right + 0.45 * view + 0.1 * up
    fill /= np.linalg.norm(fill)
    nk = np.clip(n @ key, 0, 1)
    nf = np.clip(n @ fill, 0, 1)
    nv = np.abs(n @ view)
    s = 0.40 + 0.52 * nk + 0.16 * nf
    s *= 0.80 + 0.20 * nv  # darken towards the silhouette for roundness
    return np.clip(s, 0, 1.0)


def render(view: Ortho, z_step: float = 0.005, n_theta: int = 180, dot_seg: int = 20) -> np.ndarray:
    W, H = view.size
    # studio backdrop
    grad = np.linspace(0, 1, H)[:, None]
    top, bot = np.array([249, 248, 246.0]), np.array([232, 230, 228.0])
    img = (top * (1 - grad[..., None]) + bot * grad[..., None]).repeat(W, 1).astype(np.uint8)
    # soft floor shadow
    sh = np.zeros((H, W), np.float32)
    fy = int(view.project(np.array([0, 0, 0.0]))[1])
    cv2.ellipse(sh, (W // 2, fy), (int(0.30 * view.S), int(0.05 * view.S)), 0, 0, 360, 1.0, -1)
    sh = cv2.GaussianBlur(sh, (0, 0), 0.04 * view.S)
    img = (img * (1 - 0.18 * sh[..., None])).astype(np.uint8)

    prims = []
    parts = display_body()
    for name, part in parts.items():
        z0, z1 = part.z_range
        zs = np.arange(z0, z1 + 1e-9, z_step)
        ths = np.linspace(0, 2 * np.pi, n_theta + 1)
        grid = np.stack([part.point(z, ths)[0] for z in zs])
        for i in range(len(zs) - 1):
            zc = (zs[i] + zs[i + 1]) / 2
            mids = (ths[:-1] + ths[1:]) / 2
            cen, nrm = part.point(zc, mids)
            vis = nrm @ view.to_cam > -0.05
            s = shade(nrm, view.to_cam)
            d = view.depth(cen)
            for j in np.nonzero(vis)[0]:
                quad = np.stack([grid[i, j], grid[i, j + 1], grid[i + 1, j + 1], grid[i + 1, j]])
                col = colour_of(name, part, zc, mids[j]) * s[j]
                prims.append((d[j], view.project(quad), col))
    # dots
    b = display_garment_body()
    k = np.linspace(0, 2 * np.pi, dot_seg, endpoint=False)
    for dt in garment.place_dots(b):
        if dt.normal @ view.to_cam <= 0:
            continue
        n = dt.normal
        u = np.cross(n, [0, 0, 1.0])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        disc = dt.pos + 0.0003 * n + 0.006 * (np.outer(np.cos(k), u) + np.outer(np.sin(k), v))
        col = np.array(dots.PALETTE[dots.NAMES[dt.colour]], float) * shade(n[None], view.to_cam)[0]
        prims.append((float(view.depth(dt.pos)) - 0.01, view.project(disc), col))

    prims.sort(key=lambda p: -p[0])
    for _, uv, col in prims:
        cv2.fillPoly(img, [np.round(uv * 16).astype(np.int32)], tuple(float(c) for c in np.clip(col, 0, 255)),
                     cv2.LINE_AA, 4)
    return img


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    k = 3  # supersample: render at 3x the spec-sheet size, keep it (high-res asset)
    S = 400 * k
    size = (360 * k, 758 * k)
    for name, az in [("front", 90.0), ("back", -90.0)]:
        img = render(Ortho(az, S * 2, (size[0] * 2, size[1] * 2)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(OUT / f"{name}.png"), img)
        print(name, img.shape)
    hero = render(Ortho(90 + 35, S * 2, (size[0] * 2 + 400, size[1] * 2)))
    hero = cv2.resize(hero, (hero.shape[1] // 2, hero.shape[0] // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / "three_quarter.png"), hero)
    print("three_quarter", hero.shape)


if __name__ == "__main__":
    main()
