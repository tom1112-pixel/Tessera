"""Turn dots seen in several photos into 3D points.

Because every decoded dot carries its garment id (panel, row, col), the same dot
in different photos is matched for free; each one is then triangulated from all
the cameras that saw it.
"""

from __future__ import annotations

import numpy as np


def triangulate(Ps: list[np.ndarray], uvs: list[np.ndarray]) -> np.ndarray:
    """Linear (DLT) triangulation of one point from 2+ views."""
    A = []
    for P, (u, v) in zip(Ps, uvs):
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    _, _, vt = np.linalg.svd(np.array(A))
    X = vt[-1]
    return X[:3] / X[3]


def reproj_error(P: np.ndarray, X: np.ndarray, uv: np.ndarray) -> float:
    x = P @ np.append(X, 1.0)
    return float(np.linalg.norm(x[:2] / x[2] - uv))


def reconstruct(observations: dict, Ps: list[np.ndarray], max_err_px: float = 3.0) -> dict:
    """observations: {dot_key: [(view_index, (u, v)), ...]} -> {dot_key: XYZ}.

    Drops observations that disagree with the others (e.g. a mis-decoded dot) and
    keeps points seen consistently by at least two cameras.
    """
    out = {}
    for key, obs in observations.items():
        obs = list(obs)
        while len(obs) >= 2:
            X = triangulate([Ps[v] for v, _ in obs], [np.asarray(uv) for _, uv in obs])
            errs = [reproj_error(Ps[v], X, np.asarray(uv)) for v, uv in obs]
            worst = int(np.argmax(errs))
            if errs[worst] <= max_err_px:
                out[key] = X
                break
            obs.pop(worst)
    return out
