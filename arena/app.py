"""Gravity Model Arena (Streamlit). Run from the repo root:

    streamlit run arena/app.py

Reads precomputed results from the folder in $ARENA_RESULTS_DIR (default: ./results).
If that folder has no results yet, it shows clearly-labelled SAMPLE data.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from arena import forward as fwd  # noqa: E402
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
from arena.stats import BENCH, leaderboard, scenario_comparison  # noqa: E402

DISCLAIMER = "Research only. Not financial advice. Past performance does not predict future results."


@st.cache_data(show_spinner=False)
def _load(results_dir: str) -> Results:
    return load_results(results_dir)


def _pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x * 100:.1f}%"


def _num(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x:.2f}"


def _p(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x:.3f}"


def _range(low: float, high: float) -> str:
    return "n/a" if pd.isna(low) or pd.isna(high) else f"{low * 100:.1f}% to {high * 100:.1f}%"


@st.cache_data(show_spinner="Running the luck checks ...")
def _comparison(results_dir: str, scenario_id: str, model_ids: tuple[str, ...]) -> pd.DataFrame:
    res = _load(results_dir)
    sc = next(s for s in res.scenarios if s.id == scenario_id)
    return scenario_comparison(res, sc, list(model_ids))


@st.cache_data(show_spinner="Running the luck checks ...")
def _leaderboard(results_dir: str, model_ids: tuple[str, ...]) -> tuple[pd.DataFrame, dict]:
    return leaderboard(_load(results_dir), list(model_ids))


def leaderboard_view(results: Results, results_dir: str) -> None:
    st.subheader("Leaderboard: all scenarios together")
    st.caption(
        "Every model is judged on ALL scenarios at once. The scenario windows do not overlap, "
        "so their daily returns are stitched together in time order."
    )
    pickable = [m for m in results.models if m != BENCH and m in set(results.returns["model_id"])]
    with st.sidebar:
        chosen = st.multiselect("Models", pickable, default=pickable, format_func=lambda m: results.models[m].name)
    if not chosen:
        st.info("Select at least one model in the sidebar.")
        return
    table, rc = _leaderboard(results_dir, tuple(chosen))
    if table.empty:
        st.info("Not enough results for a leaderboard.")
        return

    shown = pd.DataFrame(
        {
            "Model": table["model"],
            "Scenarios": table["scenarios"].astype(int),
            "Beat buy & hold": table["beat_buy_hold"].astype(int).astype(str)
            + " of "
            + table["scenarios"].astype(int).astype(str),
            "Beat random pickers": [
                "n/a" if pd.isna(p) else f"{int(w)} of {int(n)}"
                for w, p, n in zip(table["beat_random_median"], table["p_vs_random"], table["scenarios"], strict=True)
            ],
            "Luck chance vs random": table["p_vs_random"].map(_p),
            "Extra return per year vs buy & hold": table["excess_per_year"].map(_pct),
            "95% range": [_range(lo, hi) for lo, hi in zip(table["low"], table["high"], strict=True)],
            "Luck chance vs buy & hold": table["p_value"].map(_p),
            "Sharpe (vs 0)": table["sharpe"].map(_num),
        }
    )
    st.dataframe(shown, width="stretch", hide_index=True)

    if "p_value" in rc and not pd.isna(rc["p_value"]):
        p = rc["p_value"]
        if p < 0.05:
            st.success(
                f"Reality check across {len(rc['models'])} models: p = {p:.3f}. The best model ({rc['best_model']}) "
                "beats buy & hold by more than luck would usually allow."
            )
        else:
            st.warning(
                f"Reality check across {len(rc['models'])} models: p = {p:.3f}. NOT proven. If none of the models had "
                f"any skill, the best one would look at least this good about {p * 100:.0f}% of the time."
            )

    st.markdown("**Extra return vs buy & hold in each scenario (percentage points)**")
    rows = {}
    for sc in results.scenarios:
        w = wide_returns(results, sc.id, [*chosen, BENCH])
        if w.empty or BENCH not in w.columns:
            continue
        tot = (1 + w).prod() - 1
        rows[sc.name] = {results.models[m].name: (tot[m] - tot[BENCH]) * 100 for m in w.columns if m != BENCH}
    st.bar_chart(pd.DataFrame(rows).T)

    with st.expander("How to read this"):
        st.markdown(
            "- **Luck chance** (p-value): how often pure luck would produce a result at least this good. "
            "Below 0.05 is usually called significant; above 0.10 means not proven.\n"
            "- **Beat random pickers**: in how many scenarios the model's total return beat the MIDDLE random picker "
            "(200 random top-10 pickers with the same costs). The luck chance is a coin-flip (sign) test.\n"
            "- **Reality check**: corrects for having tried several models and showing the best one.\n"
            "- Random pickers usually trail buy & hold because they hold only 10 stocks and pay trading costs, "
            "so beating random is the fairer test for a stock-picking model."
        )


@st.cache_data(ttl=6 * 3600, show_spinner="Fetching the signal log and the latest prices ...")
def _live() -> fwd.LiveData:
    return fwd.load_live()


def forward_view() -> None:
    st.subheader("Forward test (live)")
    st.info(
        "The models were frozen on 16 Dec 2026. Every week a GitHub Actions job publishes new signals to a public log. "
        "This page scores them against what happened AFTER they were published, so nothing can be tuned after the fact. "
        "Rules written in advance: docs/FORWARD_TEST.md in the repository."
    )
    try:
        live = _live()
    except Exception as exc:  # network problems must not crash the page
        st.error(f"Could not reach GitHub right now ({type(exc).__name__}). Please refresh in a minute.")
        return
    per = fwd.evaluate_all(live)
    last_price = max((p["date"].max() for p in live.prices.values()), default=None)
    st.caption(
        f"Counted weekly snapshots: {len(live.run_dates)} | latest price date: "
        f"{'n/a' if last_price is None else last_price.date()} | refreshed {live.fetched_at}"
    )
    if per.empty:
        st.warning("No counted signal files yet.")
        return

    names = {
        "us_equity": "US stocks (what the models were trained on)",
        "india_equity": "India (never trained on these)",
        "crypto": "Crypto (never trained on these)",
    }
    rows = []
    for ac in fwd.ASSET_CLASSES:
        for h in fwd.HORIZONS:
            sm = fwd.summarize(per, ac, h)
            rows.append(
                {
                    "Market": names[ac],
                    "Holding period": f"{h} trading days",
                    "Matured snapshots": f"{sm.matured} of {sm.snapshots} (need {sm.needed})",
                    "Rank IC": "n/a"
                    if not sm.ic
                    else f"{sm.ic['mean']:.3f} ({sm.ic['low']:.3f} to {sm.ic['high']:.3f})",
                    "Top fifth vs average, per holding period": "n/a"
                    if not sm.top
                    else f"{sm.top['mean'] * 100:.2f}% ({sm.top['low'] * 100:.2f}% to {sm.top['high'] * 100:.2f}%)",
                    "Verdict": sm.verdict,
                }
            )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(
        "Top fifth = the 20% of stocks with the highest model probability, measured against the average of all scored stocks. "
        "Rank IC = how well the probability ordering matches the order of actual returns (0 = no skill)."
    )

    snap = per[(per["asset_class"] == fwd.PRIMARY) & (per["horizon"] == 5)].sort_values("run_date")
    if not snap.empty:
        st.markdown("**Weekly snapshots (US stocks, 5-day holding period)**")
        shown = pd.DataFrame(
            {
                "Signal file": [fwd.HISTORY_URL.format(d=pd.Timestamp(d).strftime("%Y%m%d")) for d in snap["run_date"]],
                "Stocks": snap["stocks"].astype(int),
                "Status": ["matured" if m == 1.0 else "waiting for prices" for m in snap["matured"]],
                "Rank IC": snap["ic"].map(_num),
                "Top fifth vs average": snap["top_fifth_excess"].map(_pct),
            }
        )
        st.dataframe(
            shown,
            width="stretch",
            hide_index=True,
            column_config={
                "Signal file": st.column_config.LinkColumn(
                    "Signal file (public history)", display_text=r"signals_(\d{8})\.csv"
                )
            },
        )
        done = snap[snap["matured"] == 1.0]
        if len(done) >= 2:
            st.markdown("**Cumulative extra return of the top fifth (US, 5-day snapshots, simple sum)**")
            st.line_chart(
                pd.Series(
                    done["top_fifth_excess"].cumsum().to_numpy(), index=pd.to_datetime(done["run_date"]).to_numpy()
                )
            )

    with st.expander("What counts, and when does the verdict arrive?"):
        st.markdown(
            "- Only signal files made by the final code and models count; the first is `signals_20261217.csv`. "
            "After that, one file per week (extra manual re-runs within 3 days are ignored).\n"
            "- Entry is the open of the first trading day after the signal's data date; exit is the close of the 5th or 20th trading day.\n"
            "- A verdict needs 12 matured weekly snapshots for the 5-day view and 24 for the 20-day view "
            "(20-day windows of weekly snapshots overlap, so they count for less). That is several months of waiting, on purpose.\n"
            "- Success is defined in advance: the US top fifth beats the average with a luck chance below 0.05. Anything else is 'not proven'."
        )


def institutional_view(results_dir: str) -> None:
    st.subheader("Institutional report")
    path = Path(results_dir) / "analytics.json"
    if not path.exists():
        st.info('This results set has no institutional report. Pick "Final test" under Results set.')
        return
    r = json.loads(path.read_text(encoding="utf-8"))
    names = r.get("names", {})
    models = list(r.get("quintiles", {}))
    st.caption(
        "Same one-shot final test (2015-2025 scenarios, S&P 500 members at the time). These numbers describe what the models did; "
        "they were not used to change anything."
    )

    st.markdown("**1. Do the stocks the model likes beat the ones it dislikes?**")
    q = r.get("quintiles", {})
    rows = []
    for m in models:
        v = q[m]
        sp = v["spread"]
        rows.append(
            {
                "Model": names.get(m, m),
                "Least liked fifth": _pct(v["quintile_means"][0]),
                "2nd": _pct(v["quintile_means"][1]),
                "3rd": _pct(v["quintile_means"][2]),
                "4th": _pct(v["quintile_means"][3]),
                "Most liked fifth": _pct(v["quintile_means"][4]),
                "Most minus least liked": f"{_pct(sp['mean'])} ({_pct(sp['low'])} to {_pct(sp['high'])})",
                "Luck chance": _p(sp["p_value"]),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(
        "Average extra return over the next 20 trading days versus the average member, by how much the model liked the stock. "
        "A real signal rises from left to right. With several models checked, a luck chance near 0.02 is weaker evidence than it looks."
    )
    pick = st.selectbox("Chart for", models, format_func=lambda m: names.get(m, m))
    st.bar_chart(pd.Series([x * 100 for x in q[pick]["quintile_means"]], index=["1 least", "2", "3", "4", "5 most"]))

    st.markdown("**2. What do trading costs do?** (yearly return versus holding all members equally)")
    c = r.get("costs", {})
    crow = []
    for m in models:
        v = c.get(m)
        if not v:
            continue
        crow.append(
            {
                "Model": names.get(m, m),
                "Before any costs": _pct(v["gross_excess_per_year"]),
                "Commission-free broker": _pct(v["nocomm_excess_per_year"]),
                "With repo cost model": _pct(v["net_excess_per_year"]),
                "95% range (repo costs)": _range(v["net_excess_low"], v["net_excess_high"]),
            }
        )
    if crow:
        st.dataframe(pd.DataFrame(crow), width="stretch", hide_index=True)
        st.caption(
            "The repo cost model charges about 15 bps per trade side, including a 0.1% commission. A commission-free broker is closer to 5 bps."
        )

    st.markdown("**3. Where do the returns come from?**")
    a = r.get("attribution", {})
    arow = []
    for m in [*models, "random_top_k"]:
        v = a.get(m)
        if not v:
            continue
        b = v["betas"]
        arow.append(
            {
                "Model": names.get(m, m),
                "Market": _num(b["MKT"]["beta"]),
                "Momentum": _num(b["MOM"]["beta"]),
                "Reversal (buys recent losers)": _num(b["REV"]["beta"]),
                "Low volatility": _num(b["LOWVOL"]["beta"]),
                "Left over per year (alpha)": f"{_pct(v['alpha_per_year'])} ({_pct(v['alpha_low'])} to {_pct(v['alpha_high'])})",
                "Luck chance": _p(v["alpha_p"]),
                "Explained": f"{v['r2'] * 100:.0f}%",
            }
        )
    st.dataframe(pd.DataFrame(arow), width="stretch", hide_index=True)
    best = min((a[m] for m in models if m in a), key=lambda v: v["alpha_p"], default=None)
    if best:
        st.caption(
            "Each row splits a model's daily returns into exposure to the market and to three well-known styles. "
            "A negative low-volatility number means it leans toward volatile stocks. 'Left over' is what styles do not explain. "
            f"The best luck chance among the models is {best['alpha_p']:.2f}: the left-over edge is not proven."
        )

    st.markdown("**4. Risk report** (against holding all members equally)")
    k = r.get("risk", {})
    rrow = []
    for m in [*models, "random_top_k", "buy_hold"]:
        v = k.get(m)
        if not v:
            continue
        rrow.append(
            {
                "Model": names.get(m, m),
                "Market sensitivity (beta)": _num(v["beta"]),
                "Volatility": _pct(v["ann_vol"]),
                "Worst drawdown": _pct(v["max_drawdown"]),
                "Tracking error": _pct(v["tracking_error"]),
                "Information ratio": _num(v["info_ratio"]),
                "Gain in up days": _num(v["up_capture"]),
                "Loss in down days": _num(v["down_capture"]),
            }
        )
    st.dataframe(pd.DataFrame(rrow), width="stretch", hide_index=True)
    st.caption(
        "Beta above 1 means the portfolio moves more than the market. 'Gain in up days' and 'Loss in down days' near the same number "
        "mean it took extra risk in both directions instead of protecting on the way down."
    )


def main() -> None:
    st.set_page_config(page_title="Gravity Model Arena", layout="wide")
    st.title("Gravity Model Arena")
    st.caption(DISCLAIMER)

    with st.sidebar:
        view = st.radio(
            "View", ["Scenario", "Leaderboard (all scenarios)", "Institutional report", "Forward test (live)"]
        )
    if view == "Forward test (live)":
        forward_view()
        return

    env_dir = os.environ.get("ARENA_RESULTS_DIR")
    sets = {
        "Original: 50 US stocks, 11 scenarios": ROOT / "results",
        "Final test: S&P 500 members, new vs current recipe": ROOT / "results_v2",
    }
    available = {name: path for name, path in sets.items() if (path / "returns.parquet").exists()}
    if env_dir or len(available) < 2:
        results_dir = env_dir or str(next(iter(available.values()), ROOT / "results"))
    else:
        with st.sidebar:
            choice = st.selectbox("Results set", list(available))
        results_dir = str(available[choice])
    results = _load(results_dir)
    if results.is_sample:
        st.warning("SAMPLE DATA: these are synthetic, randomly generated numbers for demonstration. Not real results.")

    if view == "Institutional report":
        institutional_view(results_dir)
        return
    if view != "Scenario":
        leaderboard_view(results, results_dir)
        return

    with st.sidebar:
        st.header("Pick a scenario")
        by_id = {s.id: s for s in results.scenarios}
        scenario_id = st.selectbox("Market scenario", list(by_id), format_func=lambda i: by_id[i].name)
        scenario = by_id[scenario_id]

        available_models = sorted(set(results.returns.loc[results.returns["scenario_id"] == scenario_id, "model_id"]))
        model_ids = st.multiselect(
            "Models to compare",
            available_models,
            default=available_models,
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

    st.markdown("**Skill or luck?**")
    cmp_ = _comparison(results_dir, scenario_id, tuple(model_ids))
    if cmp_.empty:
        st.caption("Needs the buy & hold benchmark to compare against.")
    else:
        luck = pd.DataFrame(
            {
                "Model": cmp_["model"],
                "Total return": cmp_["total_return"].map(_pct),
                "vs buy & hold": cmp_["vs_buy_hold"].map(_pct),
                "Extra return per year": cmp_["excess_per_year"].map(_pct),
                "95% range": [_range(lo, hi) for lo, hi in zip(cmp_["low"], cmp_["high"], strict=True)],
                "Luck chance": cmp_["p_value"].map(_p),
                "Beats % of random pickers": cmp_["beats_random_pct"].map(
                    lambda v: "n/a" if pd.isna(v) else f"{v:.0f}%"
                ),
            }
        )
        st.dataframe(luck, width="stretch", hide_index=True)
        st.caption(
            "Short windows give wide ranges: with a few months of data, even a real edge often cannot be told apart "
            "from luck. Luck chance = how often luck alone would do at least this well."
        )

    st.markdown("**Is this test honest?**")
    st.dataframe(honesty.drop(columns=["_status_key"]), width="stretch", hide_index=True)

    with st.expander("Limitations"):
        st.markdown(
            "- Results are precomputed offline; this app does not train or trade.\n"
            "- Stock lists use today's constituents, so survivorship bias is reduced, not removed.\n"
            "- Costs and slippage are modelled, but real trading would differ.\n"
            "- The LightGBM settings were tuned on data that includes these scenarios (settings only, not trained "
            "weights), a small optimistic bias. CatBoost and XGBoost use default config settings.\n"
            "- 11 hand-picked periods of one market is a small sample.\n"
            "- A model is out-of-sample only if it was trained before the scenario started (see embargo)."
        )


main()
