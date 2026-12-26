"""
Classical time-series diagnostics for the simulated customers' monthly total spend.

    python -m ml.forecasting.diagnostics --data-dir data/raw          # writes docs/timeseries_diagnostics.md + docs/images/ts_*.png
    python -m ml.forecasting.diagnostics --max-customers 40           # quick run

Needs statsmodels and matplotlib (pip install statsmodels).

What it does
  1. Spike adjustment: one-off spikes (e.g. a large medical bill) distort every statistic and were being absorbed into STL's seasonal
     component, so they are replaced by the local median first. The rule is checked against the simulator's injected events.
  2. Stationarity: ADF (H0: unit root) and KPSS (H0: stationary) on each customer's 36-month series, raw and spike-adjusted, combined the
     usual way.
  3. Trend and seasonality: STL (period 12, fixed seasonal pattern, robust) on the adjusted series and the Hyndman strengths
        F_t = max(0, 1 - Var(R) / Var(T + R))      F_s = max(0, 1 - Var(R) / Var(S + R))
     compared with the same series with shuffled months (noise alone gives F_s of about 1/3 with only three yearly cycles).
  4. A sanity check against ground truth: do customers with an injected creep show stronger trend than customers with no events?
  5. Autocorrelation: average ACF of the adjusted levels and first differences, and Ljung-Box on the STL residuals.

Series definition: debits except Investments and Self Transfer, summed per calendar month (the idea of `v_monthly_summary.expenses`, using
the generator's true category instead of the noisy label).

Honest limits: 36 points per series give ADF and KPSS little power; the spike rule's two settings were chosen on this simulated data
using the injected events as the answer key, so they are tuned to it; the data is simulated, so seasonality and trend are what the
simulator put in.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pandas as pd

NON_SPEND = ("Investments", "Self Transfer")
PERIOD = 12                  # monthly data, yearly seasonality
ALPHA = 0.05
MAX_ADF_LAGS = 4             # 36 observations: do not let AIC pick a long lag structure
SPIKE_HALF_WINDOW = 2        # local median over 5 months
SPIKE_K = 5.0                # ... and more than 5 robust standard deviations above it
SPIKE_MIN_RATIO = 3.0        # ... and at least 3x the local median (upward spikes only)
EVENT_GROUPS = {"category_creep": "creep", "income_raise": "income raise", "job_loss": "job loss",
                "category_spike": "spike", "medical_emergency": "medical emergency"}
VERDICT_ORDER = ["stationary", "non-stationary", "tests disagree (both reject)", "inconclusive (neither rejects)", "not computed"]


def _sm() -> SimpleNamespace:
    """statsmodels, imported lazily so the pure helpers (and their tests) work without it."""
    try:
        from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
        from statsmodels.stats.diagnostic import acorr_ljungbox
        from statsmodels.tsa.seasonal import STL
        from statsmodels.tsa.stattools import acf, adfuller, kpss
    except ImportError as e:                                           # pragma: no cover
        raise SystemExit("This script needs statsmodels:  pip install statsmodels") from e
    return SimpleNamespace(plot_acf=plot_acf, plot_pacf=plot_pacf, acorr_ljungbox=acorr_ljungbox, STL=STL,
                           acf=acf, adfuller=adfuller, kpss=kpss)


# ------------------------------------------------------------------------------------------------ data
def monthly_spend(data_dir: Path) -> pd.DataFrame:
    """Months x customers matrix of monthly spending (missing months are zero)."""
    tx = pd.read_csv(Path(data_dir) / "transactions.csv", usecols=["customer_id", "txn_date", "amount", "type", "true_category"],
                     parse_dates=["txn_date"])
    d = tx[(tx["type"] == "debit") & ~tx["true_category"].isin(NON_SPEND)]
    m = d.groupby(["customer_id", d["txn_date"].dt.to_period("M")])["amount"].sum().unstack("customer_id")
    full = pd.period_range(m.index.min(), m.index.max(), freq="M")
    return m.reindex(full).fillna(0.0)


def customer_groups(events: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    """One row per customer: persona and a 0/1 flag per injected event type (plus `no events`)."""
    out = customers.set_index("customer_id")[["persona"]].copy()
    for etype, label in EVENT_GROUPS.items():
        has = set(events.loc[events["event_type"] == etype, "customer_id"])
        out[label] = out.index.isin(has).astype(int)
    out["no events"] = (out[list(EVENT_GROUPS.values())].sum(axis=1) == 0).astype(int)
    return out


# ------------------------------------------------------------------------------------------------ spike adjustment
def remove_spikes(x: np.ndarray, half_window: int = SPIKE_HALF_WINDOW, k: float = SPIKE_K, min_ratio: float = SPIKE_MIN_RATIO,
                  floor: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Hampel-style spike filter for upward one-off spikes. Returns (adjusted series, boolean flags).

    A month is a spike when it exceeds the median of its 2*half_window+1 neighbourhood by more than k robust standard deviations
    (MAD-based, with a floor of 2% of the typical level so that flat series are not flagged) AND is at least `min_ratio` times
    that median. Spikes are replaced by the local median. Level shifts, ramps and dips are deliberately left alone."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return x.copy(), np.zeros(0, dtype=bool)
    padded = np.pad(x, half_window, mode="reflect") if n > half_window else x            # reflect: a spike in the first / last month must not pad itself
    local = np.array([np.median(padded[i:i + 2 * half_window + 1]) for i in range(n)])
    r = x - local
    scale = max(1.4826 * float(np.median(np.abs(r - np.median(r)))), floor * float(np.median(np.abs(x))), 1e-9)
    flags = (r > k * scale) & (x >= min_ratio * local)
    return np.where(flags, local, x), flags


def adjust_spikes(spend: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(adjusted, flags) for every customer column."""
    clean, flags = {}, {}
    for c in spend.columns:
        clean[c], flags[c] = remove_spikes(spend[c].to_numpy(float))
    return pd.DataFrame(clean, index=spend.index), pd.DataFrame(flags, index=spend.index)


def spike_check(flags: pd.DataFrame, events: pd.DataFrame, groups: pd.DataFrame) -> dict:
    """How well do the flagged months match the simulator's injected one-off events, and how often are event-free customers flagged?"""
    rows = []
    for etype in ("medical_emergency", "category_spike"):
        hits = []
        for r in events[events["event_type"] == etype].itertuples():
            if r.customer_id not in flags.columns:
                continue
            months = pd.period_range(pd.Period(str(r.start_month)[:7], "M"), pd.Period(str(r.end_month)[:7], "M"), freq="M")
            m = flags.index.intersection(months)
            hits.append(bool(flags.loc[m, r.customer_id].any()) if len(m) else False)
        if hits:
            rows.append({"injected event": etype.replace("_", " "), "events": len(hits), "month flagged": float(np.mean(hits))})
    none_ids = [c for c in groups.index[groups["no events"] == 1] if c in flags.columns]
    return dict(table=pd.DataFrame(rows), n_no_events=len(none_ids),
                false_flag_rate=float(flags[none_ids].to_numpy().mean()) if none_ids else float("nan"),
                share_months=float(flags.to_numpy().mean()), share_customers=float(flags.any().mean()))


# ------------------------------------------------------------------------------------------------ per-series statistics
def stl_fit(x: np.ndarray, sm: SimpleNamespace):
    """STL with a fixed (periodic) seasonal pattern, like R's s.window = "periodic", fitted robustly. Spikes are removed beforehand,
    so this does not rely on the STL implementation to cope with them."""
    x = np.asarray(x, dtype=float)
    try:
        return sm.STL(x, period=PERIOD, seasonal=10 * len(x) + 1, seasonal_deg=0, robust=True).fit()
    except ValueError:                                   # an implementation that rejects very long windows: 13 already spans every cycle here
        return sm.STL(x, period=PERIOD, seasonal=13, seasonal_deg=0, robust=True).fit()


def strength(component: np.ndarray, resid: np.ndarray) -> float:
    """Hyndman's strength of a component: 1 - Var(R) / Var(component + R), floored at 0."""
    v = float(np.var(component + resid))
    return max(0.0, 1.0 - float(np.var(resid)) / v) if v > 0 else 0.0


def stationarity_label(adf_p: float, kpss_p: float, alpha: float = ALPHA) -> str:
    """Combine the two tests: ADF rejecting AND KPSS not rejecting is the clean 'stationary' case."""
    if np.isnan(adf_p) or np.isnan(kpss_p):
        return "not computed"
    adf_rejects, kpss_rejects = adf_p < alpha, kpss_p < alpha
    if adf_rejects and not kpss_rejects:
        return "stationary"
    if kpss_rejects and not adf_rejects:
        return "non-stationary"
    return "tests disagree (both reject)" if adf_rejects else "inconclusive (neither rejects)"


def _stationarity_p(x: np.ndarray, sm: SimpleNamespace) -> tuple[float, float]:
    adf = sm.adfuller(x, regression="c", autolag="AIC", maxlag=MAX_ADF_LAGS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                     # kpss warns when its p-value falls outside the lookup table
        k = sm.kpss(x, regression="c", nlags="auto")
    return float(adf[1]), float(k[1])


def analyse_series(x: np.ndarray, sm: Optional[SimpleNamespace] = None) -> dict:
    """Statistics for one raw series: stationarity tests on the raw and the spike-adjusted series, STL strengths and Ljung-Box on the adjusted one."""
    sm = sm or _sm()
    nan = float("nan")
    res = dict(adf_p=nan, kpss_p=nan, adf_p_clean=nan, kpss_p_clean=nan, trend_strength=nan, seasonal_strength=nan,
               ljung_box_p=nan, n_spikes=0, error="")
    x = np.asarray(x, dtype=float)
    if len(x) < 2 * PERIOD or np.std(x) < 1e-9:
        res["error"] = "series too short or constant"
        return res
    clean, flags = remove_spikes(x)
    res["n_spikes"] = int(flags.sum())
    try:
        res["adf_p"], res["kpss_p"] = _stationarity_p(x, sm)
        res["adf_p_clean"], res["kpss_p_clean"] = _stationarity_p(clean, sm) if flags.any() else (res["adf_p"], res["kpss_p"])
        fit = stl_fit(clean, sm)
        trend, seasonal, resid = (np.asarray(a, dtype=float) for a in (fit.trend, fit.seasonal, fit.resid))
        res["trend_strength"], res["seasonal_strength"] = strength(trend, resid), strength(seasonal, resid)
        lb = sm.acorr_ljungbox(resid, lags=[6], return_df=True)
        res["ljung_box_p"] = float(lb["lb_pvalue"].iloc[0])
    except Exception as e:                                  # a numerical failure on one series must not stop the run
        res["error"] = f"{type(e).__name__}: {e}"[:120]
    return res


def analyse_all(spend: pd.DataFrame, sm: Optional[SimpleNamespace] = None) -> pd.DataFrame:
    sm = sm or _sm()
    rows = {c: analyse_series(spend[c].to_numpy(float), sm) for c in spend.columns}
    df = pd.DataFrame.from_dict(rows, orient="index")
    df.index.name = "customer_id"
    df["stationarity"] = [stationarity_label(a, k) for a, k in zip(df["adf_p"], df["kpss_p"])]
    df["stationarity_clean"] = [stationarity_label(a, k) for a, k in zip(df["adf_p_clean"], df["kpss_p_clean"])]
    return df


def mean_acf(clean: pd.DataFrame, nlags: int = 12, sm: Optional[SimpleNamespace] = None) -> pd.DataFrame:
    """Average ACF over customers, computed on the spike-adjusted series."""
    sm = sm or _sm()
    raw, diff = [], []
    for c in clean.columns:
        x = clean[c].to_numpy(float)
        if np.std(x) < 1e-9:
            continue
        raw.append(np.asarray(sm.acf(x, nlags=nlags, fft=False))[1:])
        d = np.diff(x)
        if np.std(d) > 1e-9:
            diff.append(np.asarray(sm.acf(d, nlags=nlags, fft=False))[1:])
    return pd.DataFrame({"lag": np.arange(1, nlags + 1), "mean ACF of levels": np.mean(raw, axis=0),
                         "mean ACF of first differences": np.mean(diff, axis=0)})


def permutation_baseline(clean: pd.DataFrame, sm: Optional[SimpleNamespace] = None, seed: int = 0) -> dict:
    """STL strengths of the same (adjusted) series with the months shuffled, i.e. with no time structure at all.

    A strength is only evidence of structure if it is clearly above what noise alone produces, and with 3 observations per calendar
    month noise alone gives a seasonal strength of roughly one third."""
    sm = sm or _sm()
    rng = np.random.default_rng(seed)
    rows = []
    for c in clean.columns:
        x = clean[c].to_numpy(float)
        if np.std(x) < 1e-9:
            continue
        try:
            fit = stl_fit(rng.permutation(x), sm)
            trend, seasonal, resid = (np.asarray(a, dtype=float) for a in (fit.trend, fit.seasonal, fit.resid))
            rows.append((strength(trend, resid), strength(seasonal, resid)))
        except Exception:
            continue
    if not rows:
        return {}
    a = np.asarray(rows)
    return dict(n=len(a), median_Ft=float(np.median(a[:, 0])), p95_Ft=float(np.quantile(a[:, 0], 0.95)),
                median_Fs=float(np.median(a[:, 1])), p95_Fs=float(np.quantile(a[:, 1], 0.95)))


# ------------------------------------------------------------------------------------------------ summaries
def stationarity_table(df: pd.DataFrame) -> pd.DataFrame:
    raw, adj = df["stationarity"].value_counts(), df["stationarity_clean"].value_counts()
    t = pd.DataFrame({"raw": raw, "adjusted": adj}).fillna(0).astype(int)
    t = t.reindex([v for v in VERDICT_ORDER if v in t.index])
    return pd.DataFrame({"verdict": t.index, "customers (raw)": t["raw"].to_numpy(), "share (raw)": (t["raw"] / t["raw"].sum()).to_numpy(),
                         "customers (adjusted)": t["adjusted"].to_numpy(), "share (adjusted)": (t["adjusted"] / t["adjusted"].sum()).to_numpy()})


def strength_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = {"trend_strength": "trend strength F_t", "seasonal_strength": "seasonal strength F_s"}
    q = df[list(cols)].quantile([0.25, 0.5, 0.75]).T
    q.columns = ["p25", "median", "p75"]
    return q.rename(index=cols).rename_axis("measure").reset_index()


def group_table(df: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Per injected-event group (a customer can be in several): median strengths and the share flagged non-stationary after adjustment."""
    j = df.join(groups, how="inner")
    rows = []
    for label in [*EVENT_GROUPS.values(), "no events"]:
        g = j[j[label] == 1]
        if len(g):
            rows.append({"group": label, "customers": len(g), "median F_t": g["trend_strength"].median(),
                         "median F_s": g["seasonal_strength"].median(),
                         "share non-stationary (adjusted)": float((g["stationarity_clean"] == "non-stationary").mean())})
    return pd.DataFrame(rows)


def persona_table(df: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    j = df.join(groups[["persona"]], how="inner")
    t = j.groupby("persona").agg(customers=("persona", "size"), median_Ft=("trend_strength", "median"),
                                 median_Fs=("seasonal_strength", "median")).reset_index()
    return t.sort_values("median_Fs", ascending=False).reset_index(drop=True)


def creep_vs_none(df: pd.DataFrame, groups: pd.DataFrame) -> Optional[dict]:
    """One-sided Mann-Whitney: is trend strength larger for customers with an injected creep than for customers with no events?"""
    from scipy.stats import mannwhitneyu
    j = df.join(groups, how="inner")
    a, b = j.loc[j["creep"] == 1, "trend_strength"].dropna(), j.loc[j["no events"] == 1, "trend_strength"].dropna()
    if len(a) < 3 or len(b) < 3:
        return None
    u = mannwhitneyu(a, b, alternative="greater")
    return dict(n_creep=len(a), n_none=len(b), median_creep=float(a.median()), median_none=float(b.median()), p=float(u.pvalue))


# ------------------------------------------------------------------------------------------------ figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_decomposition(raw: pd.Series, clean: np.ndarray, flags: np.ndarray, title: str, path: Path,
                       sm: Optional[SimpleNamespace] = None) -> None:
    sm, plt = sm or _sm(), _plt()
    fit = stl_fit(clean, sm)
    idx = raw.index.to_timestamp()
    fig, axes = plt.subplots(4, 1, figsize=(9, 7), sharex=True)
    if flags.any():
        axes[0].plot(idx, raw.to_numpy(float), color="#8D99AE", label="observed")
        axes[0].plot(idx, clean, color="#2E86AB", label="spike-adjusted")
        axes[0].scatter(idx[flags], raw.to_numpy(float)[flags], color="#E5383B", marker="x", zorder=3, label="flagged spike")
        axes[0].legend(fontsize=8, loc="upper left")
    else:
        axes[0].plot(idx, raw.to_numpy(float), color="#2E86AB")
    axes[0].set_ylabel("Observed")
    for ax, (label, y) in zip(axes[1:], (("Trend", fit.trend), ("Seasonal", fit.seasonal), ("Residual", fit.resid))):
        ax.plot(idx, np.asarray(y), color="#2E86AB")
        ax.set_ylabel(label)
    for ax in axes:
        ax.grid(alpha=0.2)
    axes[0].set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_acf_pacf(values: np.ndarray, title: str, path: Path, sm: Optional[SimpleNamespace] = None) -> None:
    sm, plt = sm or _sm(), _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    sm.plot_acf(values, lags=12, ax=axes[0], title="ACF")
    sm.plot_pacf(values, lags=12, ax=axes[1], method="ywm", title="PACF")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_strengths(df: pd.DataFrame, groups: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    j = df.join(groups, how="inner").dropna(subset=["trend_strength", "seasonal_strength"])
    level_event = (j[["creep", "income raise", "job loss"]].sum(axis=1) > 0)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(j.loc[~level_event, "seasonal_strength"], j.loc[~level_event, "trend_strength"], s=14, alpha=0.6, color="#8D99AE",
               label="no creep / income change / job loss")
    ax.scatter(j.loc[level_event, "seasonal_strength"], j.loc[level_event, "trend_strength"], s=14, alpha=0.8, color="#F26419",
               label="has creep, income raise or job loss")
    ax.set_xlabel("seasonal strength F_s (spike-adjusted)")
    ax.set_ylabel("trend strength F_t (spike-adjusted)")
    ax.set_title("STL strengths per customer (simulated data)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def pick_samples(groups: pd.DataFrame, available: set) -> list[tuple[str, str]]:
    """(customer id, why): a customer with a category creep, a different one with a medical emergency, and one with no events at all."""
    picks: list[tuple[str, str]] = []
    for label, why in (("creep", "category creep"), ("medical emergency", "medical emergency (one-off spike)"),
                       ("no events", "no injected events")):
        taken = {c for c, _ in picks}
        ids = [c for c in groups.index[groups[label] == 1] if c in available and c not in taken]
        if ids:
            picks.append((ids[0], why))
    return picks


# ------------------------------------------------------------------------------------------------ report
def _block(df: pd.DataFrame, digits: int = 3) -> str:
    return "```\n" + df.round(digits).to_string(index=False) + "\n```\n"


def null_lines(res: pd.DataFrame, null: Optional[dict]) -> list[str]:
    if not null:
        return []
    above_fs = float((res["seasonal_strength"] > null["p95_Fs"]).mean())
    above_ft = float((res["trend_strength"] > null["p95_Ft"]).mean())
    return ["Reference: the same series with their months shuffled (no time structure) give a median F_t of "
            f"{null['median_Ft']:.2f} (95th percentile {null['p95_Ft']:.2f}) and a median F_s of {null['median_Fs']:.2f} "
            f"(95th percentile {null['p95_Fs']:.2f}). {above_ft:.0%} of customers have a trend strength and {above_fs:.0%} a seasonal "
            "strength above the shuffled 95th percentile; only those show more structure than noise alone would give.", ""]


def spike_lines(spikes: Optional[dict]) -> list[str]:
    if not spikes:
        return []
    lines = [f"{spikes['share_months']:.2%} of customer-months and {spikes['share_customers']:.0%} of customers were adjusted. "
             f"Among the {spikes['n_no_events']} customers with no injected events, {spikes['false_flag_rate']:.2%} of months were flagged."]
    if len(spikes["table"]):
        lines += ["", "Share of injected one-off events whose month was flagged:", "", _block(spikes["table"]),
                  "Category-level spikes are not expected to show here: they raise one category by 2-3x, which is a small change in "
                  "total spending. The overspend detector works per category.", ""]
    else:
        lines.append("")
    return lines


def build_report(spend: pd.DataFrame, res: pd.DataFrame, groups: pd.DataFrame, acf_df: pd.DataFrame, images: list[tuple[str, str]],
                 null: Optional[dict] = None, spikes: Optional[dict] = None) -> str:
    n_cust, n_months = spend.shape[1], spend.shape[0]
    st = stationarity_table(res)
    rej = lambda col: float((res[col] < ALPHA).mean())
    share = lambda col, v: float((res[col] == v).mean())
    lb_bad = float((res["ljung_box_p"] < ALPHA).mean())
    failed = int((res["error"] != "").sum())
    cv = creep_vs_none(res, groups)
    lines = [
        "# Time-series diagnostics (simulated customers)",
        "",
        f"{n_cust} customers x {n_months} months of total monthly spending (debits except investments and self-transfers). "
        "Generated by `python -m ml.forecasting.diagnostics`. "
        + (f"{failed} series could not be analysed." if failed else "Every series was analysed."),
        "",
        "## 1. Spike adjustment",
        "",
        "One-off spikes (for example a large medical bill) distort stationarity tests and, with only three yearly cycles, can be absorbed "
        "into STL's seasonal component, so they are replaced by the local median before testing and decomposing. A month counts as a spike "
        f"when it is at least {SPIKE_MIN_RATIO:g} times the median of the surrounding {2 * SPIKE_HALF_WINDOW + 1} months and more than "
        f"{SPIKE_K:g} robust standard deviations above it; upward spikes only, so level shifts, ramps and dips are left alone. The two "
        "settings were chosen on this simulated data, using the injected events as the answer key, so they are tuned to it.",
        "",
        *spike_lines(spikes),
        "## 2. Stationarity (ADF and KPSS, 5% level)",
        "",
        f"ADF (H0: unit root) rejects for {rej('adf_p'):.0%} of customers on the raw series and {rej('adf_p_clean'):.0%} after spike "
        f"adjustment; KPSS (H0: stationary) rejects for {rej('kpss_p'):.0%} raw and {rej('kpss_p_clean'):.0%} adjusted. Combined verdict "
        f"after adjustment: {share('stationarity_clean', 'stationary'):.0%} stationary, "
        f"{share('stationarity_clean', 'non-stationary'):.0%} non-stationary, "
        f"{share('stationarity_clean', 'tests disagree (both reject)'):.0%} tests disagree, the rest inconclusive.",
        "",
        _block(st),
        "## 3. Trend and seasonality (STL, period 12, fixed seasonal pattern, robust; spike-adjusted series)",
        "",
        "Strength runs from 0 (none) to 1 (the component explains almost all non-residual variation).",
        "",
        _block(strength_table(res)),
        *null_lines(res, null),
        "By customer persona (ordered by seasonal strength):",
        "",
        _block(persona_table(res, groups)),
        "## 4. Do the injected events show up in the diagnostics?",
        "",
        "A customer can belong to several groups, so rows overlap. `no events` is the control group.",
        "",
        _block(group_table(res, groups)),
    ]
    if cv:
        lines += [f"Customers with an injected category creep have a median trend strength of {cv['median_creep']:.2f} "
                  f"(n={cv['n_creep']}) against {cv['median_none']:.2f} for customers with no events (n={cv['n_none']}); "
                  f"one-sided Mann-Whitney p = {cv['p']:.3g}.", ""]
    lines += [
        "## 5. Autocorrelation (spike-adjusted series)",
        "",
        "Average ACF across customers, for the levels and for first differences:",
        "",
        _block(acf_df),
        f"Ljung-Box on the STL residuals (lag 6) flags remaining autocorrelation for {lb_bad:.0%} of customers at the 5% level.",
        "",
        "## 6. How this relates to the forecasting results",
        "",
        "These are observations, not a controlled test of why each forecaster won.",
        "",
        "* Stationarity tests disagree for a large share of customers, which is what level shifts (creep, income changes, job loss) "
        "would produce. In `docs/forecast_results.md` short-memory, robust forecasters (a 6-month median, exponential smoothing) beat "
        "naive last-month, and a pooled gradient-boosting model added a small further gain.",
        "* `seasonal_naive` (repeat the same month last year) did not beat `naive_last` there. A likely reason, not tested here, is that "
        "a single observation from a year ago is a noisy forecast even when a seasonal pattern exists; with 36 months a series holds only "
        "three cycles per calendar month.",
        "",
        "## Figures",
        "",
    ]
    for caption, rel in images:
        lines += [f"**{caption}**", "", f"![{caption}]({rel})", ""]
    lines += [
        "## Limits",
        "",
        "* 36 observations per series give ADF and KPSS low power; treat the shares as indicative, not as precise rates.",
        "* The data is simulated: trend and seasonality are what the simulator injected (festival windows, creeps, income changes).",
        "* The spike rule's settings are tuned to this simulation; real data would need its own check.",
        "* Tests are run on levels; no transformation (log, differencing) was applied before testing.",
        *(["* STL strengths are computed in-sample on three yearly cycles; compare them with the shuffled-months reference in "
           "section 3, not with zero."] if null else []),
        "",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ main
def run(data_dir: Path, out_dir: Path, images_dir: Path, samples: Optional[list[str]] = None, max_customers: Optional[int] = None,
        sm: Optional[SimpleNamespace] = None) -> dict:
    sm = sm or _sm()
    data_dir, out_dir, images_dir = Path(data_dir), Path(out_dir), Path(images_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    spend = monthly_spend(data_dir)
    if max_customers:
        spend = spend.iloc[:, :max_customers]
    customers = pd.read_csv(data_dir / "customers.csv", usecols=["customer_id", "persona"])
    events = pd.read_csv(data_dir / "injected_events.csv", usecols=["customer_id", "event_type", "start_month", "end_month"])
    groups = customer_groups(events, customers).loc[lambda g: g.index.isin(spend.columns)]

    clean, flags = adjust_spikes(spend)
    res = analyse_all(spend, sm)
    acf_df = mean_acf(clean, sm=sm)
    null = permutation_baseline(clean, sm)
    spikes = spike_check(flags, events, groups)

    chosen = [(c, "chosen by you") for c in samples] if samples else pick_samples(groups, set(spend.columns))
    images: list[tuple[str, str]] = []
    for cid, why in chosen:
        if cid not in spend.columns:
            continue
        plot_decomposition(spend[cid], clean[cid].to_numpy(float), flags[cid].to_numpy(bool),
                           f"STL decomposition, {cid} ({why}): monthly spend", images_dir / f"ts_decomposition_{cid}.png", sm)
        plot_acf_pacf(clean[cid].to_numpy(float), f"{cid} ({why}), spike-adjusted", images_dir / f"ts_acf_pacf_{cid}.png", sm)
        images += [(f"STL decomposition, {cid} ({why})", f"images/ts_decomposition_{cid}.png"),
                   (f"ACF and PACF, {cid} ({why})", f"images/ts_acf_pacf_{cid}.png")]
    plot_strengths(res, groups, images_dir / "ts_strengths.png")
    images.append(("Trend vs seasonal strength per customer", "images/ts_strengths.png"))

    (out_dir / "timeseries_diagnostics.md").write_text(build_report(spend, res, groups, acf_df, images, null, spikes), encoding="utf-8")
    res.round(4).to_csv(out_dir / "timeseries_diagnostics_by_customer.csv")
    return dict(customers=spend.shape[1], months=spend.shape[0], errors=int((res["error"] != "").sum()),
                spikes=int(flags.to_numpy().sum()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/raw", help="folder with transactions.csv, customers.csv, injected_events.csv")
    ap.add_argument("--out-dir", default="docs", help="where timeseries_diagnostics.md is written")
    ap.add_argument("--images-dir", default="docs/images")
    ap.add_argument("--sample", nargs="*", default=None, help="customer ids to plot (default: one with a creep, a medical emergency, no events)")
    ap.add_argument("--max-customers", type=int, default=None, help="analyse only the first N customers (quick test)")
    a = ap.parse_args()
    info = run(a.data_dir, a.out_dir, a.images_dir, a.sample, a.max_customers)
    print(f"Analysed {info['customers']} customers x {info['months']} months ({info['errors']} series failed, "
          f"{info['spikes']} spike months adjusted). Report: {Path(a.out_dir) / 'timeseries_diagnostics.md'}")


if __name__ == "__main__":
    main()
