import math

import numpy as np
import pytest

from tessera import detect, measure, pattern, synthetic


@pytest.fixture(scope="module")
def front_panel():
    spec = pattern.PanelSpec("torso_front", 450, 600, marker_mm=20, pitch_mm=32)
    img, recs = pattern.render_panel(spec, first_id=0, dpi=150)
    return img, recs


def test_ids_unique_across_garment(tmp_path):
    m = pattern.render_garment(pattern.STARTER_GARMENT, tmp_path, dpi=60)
    ids = [r.id for r in m.markers]
    assert len(ids) == len(set(ids))
    assert len(ids) <= 1000
    assert (tmp_path / "manifest.json").exists()
    assert pattern.Manifest.load(tmp_path / "manifest.json").by_id()[0].panel == "torso_front"


def test_running_out_of_ids_is_an_error():
    huge = pattern.PanelSpec("huge", 2000, 2000, marker_mm=10, pitch_mm=12)
    with pytest.raises(ValueError):
        pattern.render_panel(huge, first_id=0, dpi=20)


def test_detects_flat_panel_perfectly(front_panel):
    img, recs = front_panel
    found = {d.id for d in detect.detect(img)}
    assert found == {r.id for r in recs}


def test_detects_most_markers_on_wrapped_stretched_panel(front_panel):
    img, recs = front_panel
    photo = synthetic.fake_photo(img, sx=1.25, sy=1.05, wrap_deg=120, tilt=0.06, seed=1)
    found = {d.id for d in detect.detect(photo)} & {r.id for r in recs}
    assert len(found) / len(recs) >= 0.85


def test_neighbour_stretch_recovers_known_pull(front_panel):
    img, recs = front_panel
    photo = synthetic.fake_photo(img, sx=1.2, sy=1.0, wrap_deg=1, tilt=0.0, blur=0.5, seed=2)
    s = detect.neighbour_stretch(detect.detect(photo), {r.id: r for r in recs}, px_per_mm=150 / 25.4)
    assert np.nanmedian([v[0] for v in s.values()]) == pytest.approx(1.2, abs=0.02)
    assert np.nanmedian([v[1] for v in s.values()]) == pytest.approx(1.0, abs=0.02)


def ellipse_ring(a, b, n=40, tilt_deg=10.0, z=0.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.stack([a * np.cos(t), b * np.sin(t), np.full(n, z)], axis=1)
    k = np.deg2rad(tilt_deg)  # tilt the ring so the plane fit has work to do
    rot = np.array([[1, 0, 0], [0, math.cos(k), -math.sin(k)], [0, math.sin(k), math.cos(k)]])
    return pts @ rot.T + [5.0, -3.0, 900.0]


def ramanujan(a, b):
    h = ((a - b) / (a + b)) ** 2
    return math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))


def test_waist_circumference_of_ellipse_within_half_percent():
    a, b = 150.0, 110.0  # ~ 82 cm waist cross-section, in mm
    got = measure.circumference(ellipse_ring(a, b, n=60))
    assert got == pytest.approx(ramanujan(a, b), rel=0.005)


def test_hull_ignores_a_hollow():
    ring = ellipse_ring(150, 110, n=60, tilt_deg=0)
    dented = ring.copy()
    dented[15, :2] *= 0.8  # one point pushed inward (e.g. small of the back)
    assert measure.circumference(dented) == pytest.approx(measure.circumference(ring), rel=0.01)
    assert measure.circumference(dented, hull=False) > 0


def test_scale_from_height():
    pts = np.array([[0, 0, 0], [0, 2.0, 0], [0, 1.0, 0.3]])
    assert measure.scale_from_height(pts, vertical_axis=1, height_mm=1700) == pytest.approx(850)


def test_diy_pages_hold_whole_markers_and_all_detect():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_diy_sheets.py"
    spec_ = importlib.util.spec_from_file_location("diy", path)
    diy = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(diy)
    import cv2
    panel = diy.DIY_GARMENT[2]  # a leg: tallest panel, most pages
    _, recs = pattern.render_panel(panel, 0, dpi=20)
    pages = diy.tile_panel(panel, recs, cv2.aruco.getPredefinedDictionary(pattern.DEFAULT_DICT))
    found = []
    for p in pages:
        found += [d.id for d in detect.detect(p)]
    assert sorted(found) == sorted(r.id for r in recs)  # each marker exactly once, none split
