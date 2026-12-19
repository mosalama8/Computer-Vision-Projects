"""UI tests using Streamlit's headless AppTest runner (synthetic images only)."""
from pathlib import Path

import cv2
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from coincounter.synthetic import make_scene  # noqa: E402

from conftest import CARD_MM, PX_PER_MM  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
COINS = [(300, 300, 20.0), (520, 330, 25.0), (760, 300, 30.0),
         (350, 620, 25.0), (600, 640, 20.0), (880, 600, 30.0)]


def png(card=True):
    img = make_scene(COINS, px_per_mm=PX_PER_MM, seed=3,
                     card=(1250, 300, *CARD_MM, 8.0) if card else None)
    return cv2.imencode(".png", img)[1].tobytes()


def start(config="demo.yaml"):
    at = AppTest.from_file(APP, default_timeout=90).run()
    at.sidebar.selectbox[0].select(config).run()
    return at


def test_starts_with_guidance():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("reference object" in i.value for i in at.info)


def test_upload_shows_total_and_per_coin_results():
    at = start()
    at.file_uploader[0].upload("demo.png", png(), "image/png").run()
    assert not at.exception, at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Grand total"] == "13.00 DEMO"        # 2*0.5 + 2*1 + 2*5 = 13 (no warning mark)
    assert metrics["Coins counted / detected"] == "6 / 6"
    assert not at.error


def test_missing_reference_shows_calibration_error_not_a_crash():
    at = start()
    at.file_uploader[0].upload("nocard.png", png(card=False), "image/png").run()
    assert not at.exception, at.exception
    assert any("rectangle" in e.value.lower() for e in at.error)
    assert {m.label: m.value for m in at.metric}["Scale"] == "not calibrated"


def test_invalid_file_gives_friendly_error():
    at = start()
    at.file_uploader[0].upload("junk.png", b"not an image at all", "image/png").run()
    assert not at.exception
    assert any("Cannot process this image" in e.value for e in at.error)


def test_default_config_explains_unset_reference_size():
    at = start("default.yaml")
    at.file_uploader[0].upload("demo.png", png(), "image/png").run()
    assert not at.exception, at.exception
    text = " ".join(e.value for e in at.error)
    assert "width_mm" in text or "dimensions" in text


def test_ruler_mode_selectable_in_sidebar():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.selectbox[0].select("my_coins.yaml").run()
    assert not at.exception, at.exception
    assert any("tick" in n.label.lower() for n in at.sidebar.number_input)
