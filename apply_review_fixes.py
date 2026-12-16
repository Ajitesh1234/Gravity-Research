"""Apply all Phase-1 review fixes to Gravity-Research in one go.

Usage (from the repo root, e.g. D:\\Finance Models\\gravity-research):
    python apply_review_fixes.py

Safe by design:
  * every edit must match exactly once, otherwise NOTHING is written
  * backups are saved next to each file as <name>.bak_review
  * running it twice is harmless (it detects that fixes are already applied)
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path.cwd()
NB = ROOT / "research" / "colab_driver" / "run_all_pipeline.ipynb"
ENGINE = ROOT / "simulation" / "engine.py"
TEST = ROOT / "tests" / "unit" / "test_leakage.py"

errors: list[str] = []


def replace_once(text: str, old: str, new: str, label: str, count: int = 1) -> str:
    found = text.count(old)
    if found != count:
        errors.append(f"[{label}] expected {count} match(es), found {found}")
        return text
    return text.replace(old, new)


# --------------------------------------------------------------------------
# Notebook edits
# --------------------------------------------------------------------------
SPLIT_OLD = (
    "split = int(len(y) * 0.85)\n"
    "X_dev, y_dev, w_dev, ret_dev, dates_dev = X_raw[:split], y[:split], w[:split], fwd_ret[:split], dates_all[:split]\n"
    "X_oos, y_oos = X_raw[split:], y[split:]\n"
)
SPLIT_NEW = (
    "# Date-based split with a gap = label horizon, so no dev label overlaps the OOS period\n"
    "HORIZON = tb_cfg['max_holding_days']\n"
    "ud = np.unique(dates_all)\n"
    "oos_start = ud[int(len(ud) * 0.85)]\n"
    "dev_end = ud[int(len(ud) * 0.85) - HORIZON]\n"
    "dev_mask, oos_mask = dates_all < dev_end, dates_all >= oos_start\n"
    "X_dev, y_dev, w_dev, ret_dev, dates_dev = X_raw[dev_mask], y[dev_mask], w[dev_mask], fwd_ret[dev_mask], dates_all[dev_mask]\n"
    "X_oos, y_oos = X_raw[oos_mask], y[oos_mask]\n"
)

ES_OLD = (
    "def _split_inner_es(tr_idx: np.ndarray, purge_rows: int = 100) -> tuple[np.ndarray, np.ndarray]:\n"
    "    cut = max(int(len(tr_idx) * 0.85), 1)\n"
    "    es_start = min(cut + purge_rows, len(tr_idx) - 1)\n"
    "    return tr_idx[:cut], tr_idx[es_start:]\n"
)
ES_NEW = (
    "def _split_inner_es(tr_idx: np.ndarray, purge_dates: int = 20) -> tuple[np.ndarray, np.ndarray]:\n"
    "    d = dates_dev[tr_idx]\n"
    "    u = np.unique(d)\n"
    "    cut = u[int(len(u) * 0.85)]\n"
    "    es0 = u[min(int(len(u) * 0.85) + purge_dates, len(u) - 1)]\n"
    "    return tr_idx[d < cut], tr_idx[d >= es0]\n"
)

FINAL_ES_OLD = "es_split = int(len(y_dev) * 0.90)\n"
FINAL_ES_NEW = (
    "ud_dev = np.unique(dates_dev)\n"
    "cut_f = ud_dev[int(len(ud_dev) * 0.90)]\n"
    "es0_f = ud_dev[min(int(len(ud_dev) * 0.90) + HORIZON, len(ud_dev) - 1)]\n"
    "tr_f, va_f = np.flatnonzero(dates_dev < cut_f), np.flatnonzero(dates_dev >= es0_f)\n"
)

BACKTEST_NEW = '''import pandas as pd

eval_df = train_df.filter(pl.Series(oos_mask))


def _run_model_backtest(probs):
    sig = eval_df.select(['date', 'ticker']).with_columns([
        pl.Series('probability', np.asarray(probs, dtype=float)),
        pl.Series('signal', np.where(probs > 0.58, 1.0, np.where(probs < 0.42, -1.0, 0.0))),
    ])
    p = run_backtest(
        eval_df.select(['date', 'ticker', 'open', 'close', 'volume']),
        sig,
        sim_cfg,
        asset_class='us_equity',
        use_hysteresis=True,
        use_vol_kelly=True,
    )
    return p.returns().sum(axis=1), p  # portfolio return = SUM of per-stock contributions


strats = {
    'ensemble': oos_probs,
    'lgbm': f1.predict_proba(X_oos_s)[:, 1],
    'catboost': f2.predict_proba(X_oos_s)[:, 1],
    'xgboost': f3.predict_proba(X_oos_s)[:, 1],
    'mlp': f4.predict_proba(X_oos_s)[:, 1],
}
res = {k: _run_model_backtest(v) for k, v in strats.items()}
rets_df = pd.DataFrame({k: r[0] for k, r in res.items()})
pf = res['ensemble'][1]
port_series = rets_df['ensemble']
port_rets = port_series.to_numpy().ravel()

# Buy-and-hold benchmark (equal weight), scaled to the ensemble's average gross exposure
close_w = eval_df.pivot(on='ticker', index='date', values='close').sort('date').drop('date').to_pandas()
bench = close_w.pct_change().mean(axis=1).fillna(0.0).to_numpy() * float(pf.weights.abs().sum(axis=1).mean())

sr_ann = (rets_df.mean() / rets_df.std(ddof=1)) * np.sqrt(252)
sr_ann = sr_ann.replace([np.inf, -np.inf], np.nan).fillna(0.0)
total_trials = N_OPTUNA_TRIALS + 4
summary = compute_summary_metrics(port_rets)
psr = probabilistic_sharpe_ratio(port_rets)
dsr = deflated_sharpe_ratio(port_rets, n_trials=total_trials, trial_sharpes=sr_ann.to_numpy())
spa = hansens_spa_test(rets_df.to_numpy(), benchmark_returns=bench)
'''


def patch_notebook() -> str | None:
    raw = NB.read_text(encoding="utf-8")
    nb = json.loads(raw)
    changed = False
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell["source"])
        cid = cell.get("id", "")

        if cid == "tune-train-ensemble":
            if "oos_start" in src:
                print("  notebook: training cell already patched, skipping")
                continue
            s = src
            s = replace_once(s, SPLIT_OLD, SPLIT_NEW, "nb split")
            s = replace_once(s, ES_OLD, ES_NEW, "nb inner early-stop")
            s = replace_once(s, FINAL_ES_OLD, FINAL_ES_NEW, "nb final es_split")
            s = replace_once(s, "X_dev_s[:es_split]", "X_dev_s[tr_f]", "nb X tr", count=4)
            s = replace_once(s, "y_dev[:es_split]", "y_dev[tr_f]", "nb y tr", count=4)
            s = replace_once(s, "X_dev_s[es_split:]", "X_dev_s[va_f]", "nb X va", count=4)
            s = replace_once(s, "y_dev[es_split:]", "y_dev[va_f]", "nb y va", count=4)
            s = replace_once(s, "w_dev[:es_split]", "w_dev[tr_f]", "nb w tr", count=1)
            cell["source"] = s.splitlines(keepends=True)
            changed = True

        elif cid == "upload-simulate":
            if "_run_model_backtest" in src:
                print("  notebook: backtest cell already patched, skipping")
                continue
            start = src.find("eval_df = train_df.slice(")
            end_marker = "spa = hansens_spa_test(port_rets)\n"
            end = src.find(end_marker)
            if start == -1 or end == -1 or end < start:
                errors.append("[nb backtest] could not locate the block to replace")
                continue
            s = src[:start] + BACKTEST_NEW + src[end + len(end_marker):]
            cell["source"] = s.splitlines(keepends=True)
            changed = True

    if not changed:
        return None
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


# --------------------------------------------------------------------------
# engine.py edits
# --------------------------------------------------------------------------
def patch_engine() -> str | None:
    src = ENGINE.read_text(encoding="utf-8")
    if "max_gross_exposure" in src:
        print("  engine.py: already patched, skipping")
        return None
    s = src

    s = replace_once(
        s,
        "        med_dv = np.nanmedian(dollar_vol[dollar_vol > 1.0]) if np.any(dollar_vol > 1.0) else 1e7\n"
        "        liq_mult = np.clip(med_dv / dollar_vol, 0.5, 5.0)\n",
        "        # Past-20-day average dollar volume (shifted 1 day: no same-day volume, no full-sample median)\n"
        "        dv_df = pd.DataFrame(dollar_vol, index=dates, columns=tickers)\n"
        "        adv = dv_df.shift(1).rolling(20, min_periods=5).mean()\n"
        "        liq_mult = np.clip(\n"
        "            adv.rdiv(adv.median(axis=1), axis=0).fillna(1.0).to_numpy(dtype=np.float64), 0.5, 5.0\n"
        "        )\n",
        "engine liquidity",
    )

    s = replace_once(
        s,
        "    target_weights = target_pos * size_np\n",
        "    target_weights = target_pos * size_np\n"
        "    # Gross exposure cap (default 100% of capital)\n"
        "    gross = np.abs(target_weights).sum(axis=1, keepdims=True)\n"
        "    max_gross = float(risk_config.get(\"max_gross_exposure\", 1.0))\n"
        "    target_weights = target_weights * np.minimum(1.0, max_gross / np.maximum(gross, 1e-12))\n",
        "engine gross cap",
    )

    s = replace_once(
        s,
        "    mean_sharpe = float(np.nanmean(port.sharpe_ratio()))\n",
        "    sr = port.sharpe_ratio().to_numpy(dtype=float)\n"
        "    mean_sharpe = float(np.nanmean(sr)) if np.isfinite(sr).any() else float(\"nan\")\n",
        "engine empty slice",
    )
    return s


# --------------------------------------------------------------------------
# test_leakage.py edits
# --------------------------------------------------------------------------
NEW_TEST = '''def test_positive_control_detects_leak() -> None:
    """A feature that contains the future must be flagged (AUC ~ 1): proves the suite can see leaks."""
    df = _make_panel(n_days=100, tickers=("AAA", "BBB", "CCC"))
    feat = (
        compute_technical_features(df, {"windows": [5, 20]})
        .with_columns((pl.col("close").shift(-5).over("ticker") / pl.col("close")).alias("fwd5"))
        .drop_nulls(subset=["fwd5"])
    )
    y = (feat["fwd5"].to_numpy() > 1.0).astype(int)
    X = feat["fwd5"].to_numpy().reshape(-1, 1)
    cpcv = CombinatorialPurgedKFold(n_splits=4, n_test_groups=1, purge_gap=5, embargo_pct=0.02)
    aucs = []
    for tr, te in cpcv.split(X, y, groups=feat["date"].to_numpy()):
        clf = LogisticRegression(max_iter=200).fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    assert float(np.mean(aucs)) > 0.95
'''


def patch_test() -> str | None:
    src = TEST.read_text(encoding="utf-8")
    if "test_positive_control_detects_leak" in src:
        print("  test_leakage.py: already patched, skipping")
        return None
    name = "def test_forward_shifted_features_do_not_improve_on_random_walk("
    start = src.find(name)
    if start == -1:
        errors.append("[test] old forward-shift test not found")
        return None
    nxt = src.find("\n\n\ndef ", start)
    if nxt == -1:
        errors.append("[test] could not find the end of the old test")
        return None
    return src[:start] + NEW_TEST + src[nxt:]


# --------------------------------------------------------------------------
def main() -> int:
    for p in (NB, ENGINE, TEST):
        if not p.exists():
            print(f"ERROR: {p} not found. Run this from the repo root.")
            return 1

    print("Preparing edits...")
    results = {NB: patch_notebook(), ENGINE: patch_engine(), TEST: patch_test()}

    if errors:
        print("\nNOTHING WAS CHANGED. Problems found:")
        for e in errors:
            print("  -", e)
        print("\nSend this output to Claude.")
        return 1

    wrote = 0
    for path, new_text in results.items():
        if new_text is None:
            continue
        shutil.copy2(path, path.with_name(path.name + ".bak_review"))
        path.write_text(new_text, encoding="utf-8", newline="\n")
        print(f"  patched {path.relative_to(ROOT)}  (backup: {path.name}.bak_review)")
        wrote += 1

    print(f"\nDone. {wrote} file(s) changed.")
    print("Next: python -m pytest -q ; python -m ruff check . ; python -m mypy . --ignore-missing-imports")
    return 0


if __name__ == "__main__":
    sys.exit(main())
