"""Gravity Model Arena (Streamlit). Run from the repo root:

    streamlit run arena/app.py

Reads precomputed results from the folder in $ARENA_RESULTS_DIR (default: ./results).
If that folder has no results yet, it shows clearly-labelled SAMPLE data.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from arena.core import (  # noqa: E402
    DEFAULT_EMBARGO_DAYS,
    Results,
    drawdown_curve,
    equity_curve,
    load_results,
    metrics_table,
    run_table,
    wide_returns,
)

DISCLAIMER = "Research only. Not financial advice. Past performance does not predict future results."


@st.cache_data(show_spinner=False)
def _load(results_dir: str) -> Results:
    return load_results(results_dir)


def _pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x * 100:.1f}%"


def _num(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x:.2f}"


def main() -> None:
    st.set_page_config(page_title="Gravity Model Arena", layout="wide")
    st.title("Gravity Model Arena")
    st.caption(DISCLAIMER)

    results = _load(os.environ.get("ARENA_RESULTS_DIR", str(ROOT / "results")))
    if results.is_sample:
        st.warning("SAMPLE DATA: these are synthetic, randomly generated numbers for demonstration. Not real results.")

    with st.sidebar:
        st.header("Pick a scenario")
        by_id = {s.id: s for s in results.scenarios}
        scenario_id = st.selectbox("Market scenario", list(by_id), format_func=lambda i: by_id[i].name)
        scenario = by_id[scenario_id]

        available = sorted(set(results.returns.loc[results.returns["scenario_id"] == scenario_id, "model_id"]))
        model_ids = st.multiselect(
            "Models to compare",
            available,
            default=available,
            format_func=lambda m: results.models[m].name,
        )
        embargo = st.slider(
            "Embargo (days)",
            0,
            90,
            DEFAULT_EMBARGO_DAYS,
            help="A model counts as out-of-sample only if it finished training this many days before the scenario.",
        )

    st.subheader(scenario.name)
    st.write(f"{scenario.start} to {scenario.end} | type: {scenario.kind}")
    if scenario.notes:
        st.caption(scenario.notes)

    if not model_ids:
        st.info("Select at least one model in the sidebar.")
        return

    wide = wide_returns(results, scenario_id, model_ids)
    if wide.empty:
        st.info("No results for this selection.")
        return
    wide = wide.rename(columns={m: results.models[m].name for m in wide.columns})

    honesty = run_table(results, scenario, model_ids, embargo)
    if (honesty["_status_key"] == "in_sample").any():
        st.warning(
            "Some selected models were trained on data that overlaps this scenario. "
            "Their results are IN-SAMPLE and look better than they really are."
        )

    st.markdown("**Growth of 1 unit of capital**")
    st.line_chart(wide.apply(equity_curve))
    st.markdown("**Drawdown**")
    st.area_chart(wide.apply(drawdown_curve))

    st.markdown("**Metrics**")
    m = metrics_table(wide)
    shown = pd.DataFrame(
        {
            "Total return": m["total_return"].map(_pct),
            "Annualised return": m["ann_return"].map(_pct),
            "Annualised volatility": m["ann_vol"].map(_pct),
            "Sharpe (vs 0)": m["sharpe"].map(_num),
            "Max drawdown": m["max_drawdown"].map(_pct),
            "Avg worst 5% day (CVaR)": m["cvar_95"].map(_pct),
            "Hit rate": m["hit_rate"].map(_pct),
            "Days": m["n_days"].map(lambda d: f"{int(d)}"),
        }
    )
    st.dataframe(shown, width="stretch")

    st.markdown("**Is this test honest?**")
    st.dataframe(honesty.drop(columns=["_status_key"]), width="stretch", hide_index=True)

    with st.expander("Limitations"):
        st.markdown(
            "- Results are precomputed offline; this app does not train or trade.\n"
            "- Stock lists use today's constituents, so survivorship bias is reduced, not removed.\n"
            "- Costs and slippage are modelled, but real trading would differ.\n"
            "- A model is out-of-sample only if it was trained before the scenario started (see embargo)."
        )


main()
