"""Headless smoke tests: every page renders without an exception (Streamlit AppTest)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import config

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted(p.name for p in (ROOT / "pages").glob("*.py"))

pytestmark = pytest.mark.skipif(not config.DROPOUT_MODEL_PATH.exists(), reason="models not trained")


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(str(ROOT / "pages" / page), default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_entry_point_renders():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception


def test_assessment_predict_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "t.db")
    at = AppTest.from_file(str(ROOT / "pages" / "student_assessment.py"), default_timeout=300)
    at.run()
    next(b for b in at.button if "Predict" in str(b.label)).click()
    at.run()
    assert not at.exception
    assert any("ep-result" in m.value for m in at.markdown)
