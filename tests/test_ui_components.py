"""Tests for the values the interactive UI derives from an analysis, and for every page rendering."""

import base64
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import flood_risk
from ui_components import (
    _risk_core,
    _risk_data_layer,
    class_shares,
    default_threshold,
    find_hotspots,
    score_profile,
)

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
OFFLINE_CONTEXT = {"latitude": None, "longitude": None, "elevation_status": "Offline", "rain_status": "Offline"}


def scene(height=200, width=300):
    """Land scoring 0.5, one high-scoring block in the north-west, and a water strip on the east edge."""
    rfsi = np.full((height, width), 0.5, dtype=np.float32)
    classes = np.full((height, width), 2, dtype=np.uint8)
    rfsi[20:70, 30:90] = 0.95
    classes[20:70, 30:90] = 1
    classes[:, 270:] = 0
    return rfsi, classes


def decode_png(uri: str) -> np.ndarray:
    raw = base64.b64decode(uri.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


class TestHotspots:
    def test_finds_the_high_block_and_places_the_marker_inside_it(self):
        rfsi, classes = scene()
        spots = find_hotspots(rfsi, classes)
        assert spots, "the high block should be reported"
        top = spots[0]
        assert 30 / 300 <= top["u"] <= 90 / 300
        assert 20 / 200 <= top["v"] <= 70 / 200
        assert top["where"] == "North-west"
        assert top["score"] > 0.8

    def test_largest_zone_ranks_first(self):
        rfsi, classes = scene()
        rfsi[150:165, 200:215] = 0.95
        spots = find_hotspots(rfsi, classes, top_percent=20)
        assert [s["rank"] for s in spots] == sorted((s["rank"] for s in spots), reverse=True)
        assert spots[0]["rank"] == 1.0

    def test_never_reports_water(self):
        rfsi, classes = scene()
        rfsi[:, 270:] = 1.0
        for spot in find_hotspots(rfsi, classes):
            assert spot["u"] < 270 / 300

    def test_uniform_scene_has_no_hotspots(self):
        rfsi = np.full((120, 120), 0.6, dtype=np.float32)
        classes = np.full((120, 120), 1, dtype=np.uint8)
        assert find_hotspots(rfsi, classes) == []

    def test_all_water_has_no_hotspots(self):
        rfsi = np.ones((80, 80), dtype=np.float32)
        classes = np.zeros((80, 80), dtype=np.uint8)
        assert find_hotspots(rfsi, classes) == []


class TestProfiles:
    def test_profile_ignores_water(self):
        rfsi = np.full((50, 100), 0.4, dtype=np.float32)
        classes = np.ones((50, 100), dtype=np.uint8)
        rfsi[:, 50:] = 1.0
        classes[:, 50:] = 0
        profile = score_profile(rfsi, classes, axis=0, bins=10)
        assert profile[:5] == [0.4] * 5
        assert profile[5:] == [None] * 5

    def test_profile_axes_walk_the_right_way(self):
        rfsi = np.tile(np.linspace(0, 1, 100, dtype=np.float32), (100, 1))
        classes = np.ones((100, 100), dtype=np.uint8)
        west_east = score_profile(rfsi, classes, axis=0, bins=4)
        north_south = score_profile(rfsi, classes, axis=1, bins=4)
        assert west_east == sorted(west_east) and west_east[0] < west_east[-1]
        assert max(north_south) - min(north_south) < 1e-3

    def test_class_share_per_strip(self):
        classes = np.ones((10, 100), dtype=np.uint8)
        classes[:, 50:] = 0
        assert class_shares(classes, 0, bins=2) == [0.0, 100.0]


class TestThreshold:
    def test_default_threshold_leaves_the_requested_share_above_it(self):
        scores = np.linspace(0, 1, 100_000)
        hist, _ = np.histogram(scores, bins=256, range=(0.0, 1.0))
        cut = default_threshold(hist, top_share=20)
        assert (scores >= cut).mean() == pytest.approx(0.20, abs=0.01)

    def test_empty_histogram_falls_back_to_the_model_cutoff(self):
        assert default_threshold(np.zeros(256)) == 0.58


class TestDataLayer:
    def _result(self):
        rfsi, classes = scene()
        return {"rfsi_score": rfsi, "risk_classes": classes, "risk_overlay": np.zeros((200, 300, 3), np.uint8), "original_image": np.zeros((200, 300, 3), np.uint8)}

    def test_channels_carry_score_and_class(self):
        data_uri, field_uri = _risk_data_layer(self._result())
        data = decode_png(data_uri)  # OpenCV order: B=class, G=relief, R=score
        assert data[40, 60, 2] == pytest.approx(0.95 * 255, abs=2)
        assert data[120, 150, 2] == pytest.approx(0.5 * 255, abs=2)
        assert data[100, 290, 0] == 0
        assert data[40, 60, 0] == 60
        assert data[120, 150, 0] == 120
        assert decode_png(field_uri).shape == data.shape

    def test_water_is_lower_than_high_scoring_land(self):
        data_uri, _ = _risk_data_layer(self._result())
        relief = decode_png(data_uri)[:, :, 1]
        assert relief[100, 295] < relief[45, 60]

    def test_contour_field_ignores_the_water_dropout(self):
        # A flat land score must stay flat at the shoreline, so no contour traces it.
        rfsi, classes = scene()
        rfsi[:] = 0.5
        rfsi[:, 270:] = 0.0
        _, field_uri = _risk_data_layer({"rfsi_score": rfsi, "risk_classes": classes})
        field = decode_png(field_uri)[:, :, 0]
        assert abs(int(field[100, 260]) - int(field[100, 150])) <= 2

    def test_core_payload_is_json_ready(self):
        import json
        core = _risk_core("test-run", self._result())
        json.dumps(core)
        assert core["sig"] == "test-run"
        assert sum(core["hist256"]) == int((scene()[1] != 0).sum())
        assert core["slider_min"] <= core["score_min"] <= core["score_max"] <= 1.0


@pytest.fixture(autouse=False)
def offline(monkeypatch):
    monkeypatch.setattr(flood_risk, "fetch_geospatial_context", lambda lat, lon, timeout_sec=4.0: {**OFFLINE_CONTEXT, "latitude": lat, "longitude": lon})


@pytest.mark.parametrize("page", ["Home", "Flood Analysis", "Cloud Removal", "Results & Export", "About"])
def test_every_page_renders(offline, page):
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["nav"] = page
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]


def test_nav_button_changes_page(offline):
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    at.button(key="nav_About").click().run()
    assert not at.exception
    assert at.session_state["nav"] == "About"


def test_startup_runs_every_workflow(offline):
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.run()
    assert not at.exception
    assert at.session_state["risk_results"] is not None
    assert at.session_state["cloud_results"] is not None
    assert at.session_state["flood_results"] is not None


def test_run_all_completes_every_workflow(offline):
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    # Skip the startup run, so nothing is loaded and Run all has everything to do
    at.session_state["pipeline_auto_initialized"] = True
    at.run()
    assert at.session_state["cloud_results"] is None
    at.button(key="topbar_run_all").click().run()
    assert not at.exception
    assert at.session_state["risk_results"] is not None
    assert at.session_state["cloud_results"] is not None
    assert at.session_state["flood_results"] is not None


def test_live_slider_reruns_analysis_and_keeps_its_value(offline):
    at = AppTest.from_file(APP_PATH, default_timeout=120)
    at.session_state["nav"] = "Cloud Removal"
    at.run()
    first = at.session_state["cloud_results"]["run_id"]
    at.slider(key="w_cloud_bright").set_value(150).run()
    assert not at.exception
    assert at.session_state["cloud_results"]["run_id"] != first
    assert at.session_state["cloud_results"]["parameters"]["brightness_threshold"] == 150

    at.button(key="nav_Home").click().run()
    at.button(key="nav_Cloud Removal").click().run()
    assert not at.exception
    assert at.slider(key="w_cloud_bright").value == 150
