"""A simple parametric body for virtual testing: a torso and two legs made of
elliptical cross-sections stacked by height. Every circumference is known exactly,
so it's the ground truth the measuring pipeline is scored against.

Units are metres. x = the person's right, y = forward, z = up (floor at 0).
Default numbers are a roughly size-M adult: hip ~95 cm, waist ~82 cm, chest ~95 cm,
thigh ~52 cm, calf ~36 cm.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def ellipse_perimeter(a: float, b: float) -> float:
    """Ramanujan's second approximation; error is far below a millimetre at body sizes."""
    h = ((a - b) / (a + b)) ** 2
    return float(np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h))))


@dataclass
class Part:
    """A tube: elliptical sections (z, a = half-width across, b = half-depth), centred at (cx, cy)."""

    name: str
    sections: list[tuple[float, float, float]]
    cx: float = 0.0
    cy: float = 0.0

    @property
    def z_range(self) -> tuple[float, float]:
        return self.sections[0][0], self.sections[-1][0]

    def ab(self, z: float) -> tuple[float, float]:
        cols = list(zip(*self.sections))
        zs, a_s, b_s = cols[0], cols[1], cols[2]
        return float(np.interp(z, zs, a_s)), float(np.interp(z, zs, b_s))

    def cx_at(self, z: float) -> float:
        """Centre x at height z. Sections may carry a 4th value (cx) for slanted tubes like arms."""
        if len(self.sections[0]) == 4:
            zs, cxs = [s[0] for s in self.sections], [s[3] for s in self.sections]
            return float(np.interp(z, zs, cxs))
        return self.cx

    def circumference(self, z: float) -> float:
        return ellipse_perimeter(*self.ab(z))

    def _arc_table(self, z: float, n: int = 1440):
        a, b = self.ab(z)
        th = np.linspace(0, 2 * np.pi, n + 1)
        x, y = a * np.cos(th), b * np.sin(th)
        seg = np.hypot(np.diff(x), np.diff(y))
        return th, np.concatenate([[0], np.cumsum(seg)])

    def point(self, z: float, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Surface points and outward unit normals at angle(s) theta (radians, CCW from +x)."""
        a, b = self.ab(z)
        theta = np.atleast_1d(theta)
        p = np.stack([self.cx_at(z) + a * np.cos(theta), self.cy + b * np.sin(theta), np.full_like(theta, z)], 1)
        n = np.stack([b * np.cos(theta), a * np.sin(theta), np.zeros_like(theta)], 1)
        # tilt the normal for tapering tubes (radius changing with height)
        dz = 1e-3
        a2, b2 = self.ab(z + dz)
        da = ((a2 - a) * np.abs(np.cos(theta)) + (b2 - b) * np.abs(np.sin(theta))) / dz
        n[:, 2] = -da * np.hypot(n[:, 0], n[:, 1]) / max(1e-9, (a + b) / 2) * ((a + b) / 2)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        return p, n

    def theta_at_fraction(self, z: float, t0: float, t1: float, frac: np.ndarray) -> np.ndarray:
        """Angle at a given fraction of the arc length between angles t0 and t1 (t1 > t0)."""
        th, cum = self._arc_table(z)
        total = cum[-1]

        def arc(t):
            k, r = divmod(t, 2 * np.pi)
            return k * total + np.interp(r, th, cum)

        s0, s1 = arc(t0), arc(t1)
        s = s0 + np.asarray(frac) * (s1 - s0)
        k, r = np.divmod(s, total)
        return k * 2 * np.pi + np.interp(r, cum, th)

    def arc_length(self, z: float, t0: float, t1: float) -> float:
        th, cum = self._arc_table(z)
        total = cum[-1]

        def arc(t):
            k, r = divmod(t, 2 * np.pi)
            return k * total + np.interp(r, th, cum)

        return float(arc(t1) - arc(t0))


@dataclass
class Body:
    parts: dict[str, Part] = field(default_factory=dict)

    @classmethod
    def size_m(cls, stance: float = 0.13) -> "Body":
        """stance = distance from the body's centre line to each leg's centre (m).
        0.13 is standing with feet roughly hip-width apart, as body scanners ask for."""
        torso = Part("torso", [(0.80, .170, .115), (0.90, .180, .120), (1.05, .150, .110),
                               (1.25, .175, .125), (1.40, .185, .110)])
        leg = [(0.10, .036, .042), (0.35, .055, .060), (0.50, .048, .050),
               (0.70, .080, .085), (0.80, .088, .090)]
        return cls({"torso": torso,
                    "leg_left": Part("leg_left", leg, cx=-stance),
                    "leg_right": Part("leg_right", leg, cx=stance)})

    def scaled(self, s_width: float = 1.0) -> "Body":
        """Same proportions, every width scaled (fatter / thinner body) to test other sizes."""
        out = {}
        for k, p in self.parts.items():
            out[k] = Part(p.name, [(z, a * s_width, b * s_width) for z, a, b in p.sections],
                          cx=p.cx * (1 + (s_width - 1) * 0.9), cy=p.cy)
        return Body(out)
