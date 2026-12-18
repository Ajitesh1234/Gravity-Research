"""Guard for the committed results/ folder: valid files, and every model really is out-of-sample."""

from __future__ import annotations

from pathlib import Path

import pytest

from arena.core import DEFAULT_EMBARGO_DAYS, load_results, run_table, validate_results

RESULTS = Path(__file__).resolve().parents[2] / "results"


@pytest.mark.skipif(not (RESULTS / "returns.parquet").exists(), reason="no committed results folder")
def test_committed_results_are_valid_and_out_of_sample() -> None:
    res = load_results(RESULTS)
    assert not res.is_sample
    validate_results(res)
    for sc in res.scenarios:
        ids = sorted(set(res.returns.loc[res.returns["scenario_id"] == sc.id, "model_id"]))
        table = run_table(res, sc, ids, DEFAULT_EMBARGO_DAYS)
        bad = table[table["_status_key"] == "in_sample"]
        assert bad.empty, f"{sc.id}: in-sample models {bad['model'].tolist()}"


@pytest.mark.skipif(not (RESULTS / "random_draws.parquet").exists(), reason="no random draws committed")
def test_committed_random_draws_cover_every_scenario() -> None:
    res = load_results(RESULTS)
    assert res.random_draws is not None
    counts = res.random_draws.groupby("scenario_id").size()
    assert set(counts.index) == {s.id for s in res.scenarios}
    assert (counts >= 100).all()
