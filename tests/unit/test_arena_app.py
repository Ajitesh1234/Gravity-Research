"""Smoke test: the Streamlit app starts, renders and reacts to a scenario change without errors."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[2] / "arena" / "app.py"


def test_app_runs_and_switches_scenario(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARENA_RESULTS_DIR", str(tmp_path))  # empty folder -> sample data
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert any("SAMPLE DATA" in w.value for w in at.warning)

    at.selectbox[0].select("calm_2017").run()  # trained after this scenario -> in-sample warning
    assert not at.exception
    assert any("IN-SAMPLE" in w.value for w in at.warning)

    at.selectbox[0].select("covid_2020").run()
    assert not at.exception
    assert not any("IN-SAMPLE" in w.value for w in at.warning)


def test_app_leaderboard_view(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARENA_RESULTS_DIR", str(tmp_path))
    at = AppTest.from_file(str(APP), default_timeout=90).run()
    at.sidebar.radio[0].set_value("Leaderboard (all scenarios)").run()
    assert not at.exception
    assert len(at.dataframe) >= 1
    verdicts = [e.value for e in [*at.warning, *at.success]]
    assert any("Reality check" in v for v in verdicts)
