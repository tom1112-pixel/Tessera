"""Tests for the virtual prototype: body model, garment layout, rendering, 3D reconstruction."""

from collections import defaultdict

import numpy as np
import pytest

from tessera import body as bodymod, dots, garment, measure, multiview, render


@pytest.fixture(scope="module")
def setup():
    b = bodymod.Body.size_m()
    grids, index = garment.colour_grids()
    return b, grids, index, garment.place_dots(b, grids=grids)


def test_body_has_size_m_measurements(setup):
    b = setup[0]
    assert b.parts["torso"].circumference(0.90) == pytest.approx(0.952, abs=0.005)  # hip
    assert b.parts["torso"].circumference(1.05) == pytest.approx(0.822, abs=0.005)  # waist
    assert b.parts["leg_left"].circumference(0.70) == pytest.approx(0.518, abs=0.005)  # thigh


def test_dots_lie_on_body_and_are_evenly_spaced(setup):
    b, _, _, gdots = setup
    for d in gdots[::50]:
        part = b.parts[next(p.part for p in garment.GARMENT_V1 if p.name == d.panel)]
        a, bb = part.ab(d.pos[2])
        x, y = d.pos[0] - part.cx, d.pos[1] - part.cy
        assert (x / a) ** 2 + (y / bb) ** 2 == pytest.approx(1.0, abs=1e-4)
    row = np.array([d.pos for d in gdots if d.panel == "torso_front" and d.row == 10])
    gaps = np.linalg.norm(np.diff(row, axis=0), axis=1)
    assert gaps.std() / gaps.mean() < 0.05


def test_windows_unique_across_garment(setup):
    _, grids, index, _ = setup
    n = sum((g.shape[0] - 2) * (g.shape[1] - 2) for g in grids.values())
    assert len(index) == n


def test_flat_pattern_width_is_body_over_stretch(setup):
    b = setup[0]
    p = garment.GARMENT_V1[0]
    outline, centres = garment.flat_outline(b, p, stretch_x=1.2)
    z = p.z_top
    expected = b.parts["torso"].arc_length(z, p.theta0, p.theta1) * 1000 / 1.2
    top = outline[np.isclose(outline[:, 1], 0)]
    assert top[:, 0].max() - top[:, 0].min() == pytest.approx(expected, rel=1e-3)
    assert len(centres) == p.rows * p.cols


def test_triangulation_exact_on_clean_projections():
    cams = render.orbit(4)
    X = np.array([0.05, 0.02, 1.0])
    uvs = [c.project(X[None])[0][0] for c in cams]
    assert np.allclose(multiview.triangulate([c.P for c in cams], uvs), X, atol=1e-9)


def test_two_photos_give_correct_3d_dots(setup):
    b, _, index, gdots = setup
    truth = {(d.panel, d.row, d.col): d.pos for d in gdots}
    cams = render.orbit(8)[:2]  # front and front-left
    obs = defaultdict(list)
    for i, cam in enumerate(cams):
        img = render.render(b, gdots, cam, seed=i)
        pts, cols = dots.find_dots(img)
        for k, key in dots.decode(pts, cols, index).items():
            obs[key].append((i, pts[k]))
    X = multiview.reconstruct(obs, [c.P for c in cams])
    assert len(X) > 300
    err = np.array([np.linalg.norm(X[k] - truth[k]) for k in X]) * 1000
    assert (err > 30).sum() == 0  # no dot assigned to the wrong garment position
    assert np.median(err) < 2.0


def test_partial_ring_ellipse_fit():
    a, b = 0.08, 0.085
    t = np.linspace(0, 2 * np.pi, 13, endpoint=False)[2:-2]  # 4 of 13 dots hidden
    pts = np.stack([a * np.cos(t), b * np.sin(t), np.zeros_like(t)], 1)
    assert measure.circumference_partial(pts) == pytest.approx(bodymod.ellipse_perimeter(a, b), rel=0.01)
