"""
Classical time-series diagnostics for the simulated customers' monthly total spend.

    python -m ml.forecasting.diagnostics --data-dir data/raw          # writes docs/timeseries_diagnostics.md + docs/images/ts_*.png
    python -m ml.forecasting.diagnostics --max-customers 40           # quick run

Needs statsmodels and matplotlib (pip install statsmodels).

What it answers
  1. Stationarity: ADF (H0: unit root) and KPSS (H0: stationary) on every customer's 36-month series, combined the usual way.
  2. Trend and seasonality: STL decomposition (period 12, robust) and the Hyndman trend / seasonal strengths
        F_t = max(0, 1 - Var(R) / Var(T + R))      F_s = max(0, 1 - Var(R) / Var(S + R))
  3. A sanity check against the simulator's ground truth: do customers with an injected category creep / income change / job loss
     show stronger trend or more non-stationarity than customers with no events?
  4. Autocorrelation: average ACF of the levels and of first differences, and Ljung-Box on the STL residuals.

Series definition: debits except Investments and Self Transfer, summed per calendar month (the same idea as `v_monthly_summary.expenses`,
using the generator's true category instead of the noisy label).

Honest limits: 36 points per series give ADF and KPSS little power, so read the shares as indicative; level shifts from injected events
can look like unit roots; the data is simulated, so seasonality and trend are what the simulator put in.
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
EVENT_GROUPS = {"category_creep": "creep", "income_raise": "income raise", "job_loss": "job loss",
                "category_spike": "spike", "medical_emergency": "medical emergency"}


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


# ------------------------------------------------------------------------------------------------ per-series statistics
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


def analyse_series(x: np.ndarray, sm: Optional[SimpleNamespace] = None) -> dict:
    sm = sm or _sm()
    res = dict(adf_stat=np.nan, adf_p=np.nan, kpss_stat=np.nan, kpss_p=np.nan, trend_strength=np.nan, seasonal_strength=np.nan,
               ljung_box_p=np.nan, error="")
    x = np.asarray(x, dtype=float)
    if len(x) < 2 * PERIOD or np.std(x) < 1e-9:
        res["error"] = "series too short or constant"
        return res
    try:
        adf = sm.adfuller(x, regression="c", autolag="AIC", maxlag=MAX_ADF_LAGS)
        res["adf_stat"], res["adf_p"] = float(adf[0]), float(adf[1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                 # kpss warns when its p-value falls outside the lookup table
            k = sm.kpss(x, regression="c", nlags="auto")
        res["kpss_stat"], res["kpss_p"] = float(k[0]), float(k[1])
        fit = sm.STL(x, period=PERIOD, robust=True).fit()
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
    return df


def mean_acf(spend: pd.DataFrame, nlags: int = 12, sm: Optional[SimpleNamespace] = None) -> pd.DataFrame:
    sm = sm or _sm()
    raw, diff = [], []
    for c in spend.columns:
        x = spend[c].to_numpy(float)
        if np.std(x) < 1e-9:
            continue
        raw.append(np.asarray(sm.acf(x, nlags=nlags, fft=False))[1:])
        d = np.diff(x)
        if np.std(d) > 1e-9:
            diff.append(np.asarray(sm.acf(d, nlags=nlags, fft=False))[1:])
    return pd.DataFrame({"lag": np.arange(1, nlags + 1), "mean ACF of levels": np.mean(raw, axis=0),
                         "mean ACF of first differences": np.mean(diff, axis=0)})


# ------------------------------------------------------------------------------------------------ summaries
def stationarity_table(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["stationarity"].value_counts()
    return pd.DataFrame({"customers": counts, "share": counts / counts.sum()}).rename_axis("verdict").reset_index()


def strength_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = {"trend_strength": "trend strength F_t", "seasonal_strength": "seasonal strength F_s"}
    q = df[list(cols)].quantile([0.25, 0.5, 0.75]).T
    q.columns = ["p25", "median", "p75"]
    return q.rename(index=cols).rename_axis("measure").reset_index()


def group_table(df: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Per injected-event group (a customer can be in several): median strengths and the share flagged non-stationary."""
    j = df.join(groups, how="inner")
    rows = []
    for label in [*EVENT_GROUPS.values(), "no events"]:
        g = j[j[label] == 1]
        if len(g):
            rows.append({"group": label, "customers": len(g), "median F_t": g["trend_strength"].median(),
                         "median F_s": g["seasonal_strength"].median(),
                         "share non-stationary": float((g["stationarity"] == "non-stationary").mean())})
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


def plot_decomposition(series: pd.Series, title: str, path: Path, sm: Optional[SimpleNamespace] = None) -> None:
    sm, plt = sm or _sm(), _plt()
    fit = sm.STL(series.to_numpy(float), period=PERIOD, robust=True).fit()
    idx = series.index.to_timestamp()
    fig, axes = plt.subplots(4, 1, figsize=(9, 7), sharex=True)
    for ax, (label, y) in zip(axes, (("Observed", series.to_numpy(float)), ("Trend", np.asarray(fit.trend)),
                                     ("Seasonal", np.asarray(fit.seasonal)), ("Residual", np.asarray(fit.resid)))):
        ax.plot(idx, y, color="#2E86AB")
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    axes[0].set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_acf_pacf(series: pd.Series, title: str, path: Path, sm: Optional[SimpleNamespace] = None) -> None:
    sm, plt = sm or _sm(), _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    x = series.to_numpy(float)
    sm.plot_acf(x, lags=12, ax=axes[0], title="ACF")
    sm.plot_pacf(x, lags=12, ax=axes[1], method="ywm", title="PACF")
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
    ax.set_xlabel("seasonal strength F_s")
    ax.set_ylabel("trend strength F_t")
    ax.set_title("STL strengths per customer (simulated data)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def pick_samples(groups: pd.DataFrame, available: set) -> list[tuple[str, str]]:
    """(customer id, why) for a customer with a category creep, one with a job loss and one with no events at all."""
    picks = []
    for label, why in (("creep", "category creep"), ("job loss", "job loss"), ("no events", "no injected events")):
        ids = [c for c in groups.index[groups[label] == 1] if c in available]
        if ids:
            picks.append((ids[0], why))
    return picks


# ------------------------------------------------------------------------------------------------ report
def _block(df: pd.DataFrame, digits: int = 3) -> str:
    return "```\n" + df.round(digits).to_string(index=False) + "\n```\n"


def build_report(spend: pd.DataFrame, res: pd.DataFrame, groups: pd.DataFrame, acf_df: pd.DataFrame, images: list[tuple[str, str]]) -> str:
    n_cust, n_months = spend.shape[1], spend.shape[0]
    st = stationarity_table(res)
    share = lambda v: float(st.loc[st["verdict"] == v, "share"].sum())
    adf_rej, kpss_rej = float((res["adf_p"] < ALPHA).mean()), float((res["kpss_p"] < ALPHA).mean())
    lb_bad = float((res["ljung_box_p"] < ALPHA).mean())
    failed = int((res["error"] != "").sum())
    cv = creep_vs_none(res, groups)
    lines = [
        "# Time-series diagnostics (simulated customers)",
        "",
        f"{n_cust} customers x {n_months} months of total monthly spending (debits except investments and self-transfers). "
        f"Generated by `python -m ml.forecasting.diagnostics`. {failed} series could not be analysed." if failed else
        f"{n_cust} customers x {n_months} months of total monthly spending (debits except investments and self-transfers). "
        "Generated by `python -m ml.forecasting.diagnostics`. Every series was analysed.",
        "",
        "## 1. Stationarity (ADF and KPSS, 5% level)",
        "",
        f"ADF (H0: unit root) rejects for {adf_rej:.0%} of customers; KPSS (H0: stationary) rejects for {kpss_rej:.0%}. Combined: "
        f"{share('stationary'):.0%} stationary, {share('non-stationary'):.0%} non-stationary, the rest inconclusive or contradictory.",
        "",
        _block(st),
        "## 2. Trend and seasonality (STL, period 12, robust)",
        "",
        "Strength runs from 0 (none) to 1 (the component explains almost all non-residual variation).",
        "",
        _block(strength_table(res)),
        "By customer persona (ordered by seasonal strength):",
        "",
        _block(persona_table(res, groups)),
        "## 3. Do the injected events show up in the diagnostics?",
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
        "## 4. Autocorrelation",
        "",
        "Average ACF across customers, for the levels and for first differences:",
        "",
        _block(acf_df),
        f"Ljung-Box on the STL residuals (lag 6) flags remaining autocorrelation for {lb_bad:.0%} of customers at the 5% level.",
        "",
        "## 5. What this means for the forecasting design",
        "",
        "* Many series carry level shifts (creep, income changes, job loss), which stationarity tests read as non-stationarity. "
        "That favours robust, short-memory forecasters (a 6-month median, exponential smoothing) and a pooled model over fitting "
        "a separate ARIMA to each 36-point series.",
        "* Seasonality is present but modest per customer; with 36 months a series contains only three yearly cycles, which is why "
        "`seasonal_naive` did not beat `naive_last` in `docs/forecast_results.md` and why the pooled gradient-boosting model, which "
        "learns month-of-year effects across customers, helps.",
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
        "* Tests are run on levels; no transformation (log, differencing) was applied before testing.",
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
    events = pd.read_csv(data_dir / "injected_events.csv", usecols=["customer_id", "event_type"])
    groups = customer_groups(events, customers).loc[lambda g: g.index.isin(spend.columns)]

    res = analyse_all(spend, sm)
    acf_df = mean_acf(spend, sm=sm)

    chosen = [(c, "chosen by you") for c in samples] if samples else pick_samples(groups, set(spend.columns))
    images: list[tuple[str, str]] = []
    for cid, why in chosen:
        if cid not in spend.columns:
            continue
        title = f"{cid} ({why}): monthly spend"
        plot_decomposition(spend[cid], f"STL decomposition, {title}", images_dir / f"ts_decomposition_{cid}.png", sm)
        plot_acf_pacf(spend[cid], f"{cid} ({why})", images_dir / f"ts_acf_pacf_{cid}.png", sm)
        images += [(f"STL decomposition, {cid} ({why})", f"images/ts_decomposition_{cid}.png"),
                   (f"ACF and PACF, {cid} ({why})", f"images/ts_acf_pacf_{cid}.png")]
    plot_strengths(res, groups, images_dir / "ts_strengths.png")
    images.append(("Trend vs seasonal strength per customer", "images/ts_strengths.png"))

    (out_dir / "timeseries_diagnostics.md").write_text(build_report(spend, res, groups, acf_df, images), encoding="utf-8")
    res.round(4).to_csv(out_dir / "timeseries_diagnostics_by_customer.csv")
    return dict(customers=spend.shape[1], months=spend.shape[0], errors=int((res["error"] != "").sum()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/raw", help="folder with transactions.csv, customers.csv, injected_events.csv")
    ap.add_argument("--out-dir", default="docs", help="where timeseries_diagnostics.md is written")
    ap.add_argument("--images-dir", default="docs/images")
    ap.add_argument("--sample", nargs="*", default=None, help="customer ids to plot (default: one with a creep, a job loss, no events)")
    ap.add_argument("--max-customers", type=int, default=None, help="analyse only the first N customers (quick test)")
    a = ap.parse_args()
    info = run(a.data_dir, a.out_dir, a.images_dir, a.sample, a.max_customers)
    print(f"Analysed {info['customers']} customers x {info['months']} months ({info['errors']} series failed). "
          f"Report: {Path(a.out_dir) / 'timeseries_diagnostics.md'}")


if __name__ == "__main__":
    main()
