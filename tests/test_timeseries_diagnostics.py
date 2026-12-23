"""Tests for ml/forecasting/diagnostics.py. The pure helpers need only pandas / numpy / scipy; the tests marked statsmodels are skipped without it."""
import numpy as np
import pandas as pd
import pytest

from ml.forecasting import diagnostics as d


# ---------------------------------------------------------------- pure helpers
def test_strength_extremes():
    t = np.arange(36)
    seasonal = 300 * np.sin(2 * np.pi * t / 12)
    rng = np.random.default_rng(0)
    assert d.strength(seasonal, rng.normal(0, 1, 36)) > 0.99                 # component dwarfs the residual
    assert d.strength(rng.normal(0, 1, 36), rng.normal(0, 300, 36)) < 0.2    # residual dwarfs the component
    assert d.strength(np.zeros(36), np.zeros(36)) == 0.0                      # constant: defined as 0, not a division error
    assert 0.0 <= d.strength(seasonal, -seasonal * 1.5) <= 1.0                # never negative


@pytest.mark.parametrize("adf_p,kpss_p,label", [
    (0.001, 0.50, "stationary"), (0.60, 0.01, "non-stationary"),
    (0.001, 0.01, "tests disagree (both reject)"), (0.60, 0.50, "inconclusive (neither rejects)"),
    (np.nan, 0.5, "not computed"), (0.01, np.nan, "not computed")])
def test_stationarity_label(adf_p, kpss_p, label):
    assert d.stationarity_label(adf_p, kpss_p) == label


def _write_inputs(tmp_path):
    tx = pd.DataFrame({
        "customer_id": ["C1", "C1", "C1", "C1", "C1", "C2", "C2"],
        "txn_date": ["2024-01-05", "2024-01-20", "2024-03-02", "2024-01-09", "2024-01-10", "2024-01-15", "2024-03-15"],
        "amount": [100.0, 50.0, 70.0, 999.0, 888.0, 10.0, 20.0],
        "type": ["debit", "debit", "debit", "debit", "credit", "debit", "debit"],
        "true_category": ["Groceries", "EMI", "Rent", "Investments", "Salary", "Shopping", "Self Transfer"]})
    tx.to_csv(tmp_path / "transactions.csv", index=False)
    return tmp_path


def test_monthly_spend_excludes_non_spend_zero_fills_and_sums(tmp_path):
    spend = d.monthly_spend(_write_inputs(tmp_path))
    assert list(spend.index.astype(str)) == ["2024-01", "2024-02", "2024-03"]     # February has no rows: zero-filled, not missing
    assert spend.loc["2024-01", "C1"] == 150.0                                    # Groceries + EMI; investment and credit excluded
    assert spend.loc["2024-02", "C1"] == 0.0 and spend.loc["2024-03", "C1"] == 70.0
    assert spend.loc["2024-01", "C2"] == 10.0 and spend.loc["2024-03", "C2"] == 0.0   # Self Transfer excluded


def _groups():
    customers = pd.DataFrame({"customer_id": ["C1", "C2", "C3", "C4"], "persona": ["a", "a", "b", "b"]})
    events = pd.DataFrame({"customer_id": ["C1", "C1", "C2"], "event_type": ["category_creep", "job_loss", "category_spike"]})
    return d.customer_groups(events, customers)


def test_customer_groups_flags_and_control_group():
    g = _groups()
    assert g.loc["C1", "creep"] == 1 and g.loc["C1", "job loss"] == 1 and g.loc["C1", "no events"] == 0
    assert g.loc["C2", "spike"] == 1 and g.loc["C2", "creep"] == 0
    assert g.loc[["C3", "C4"], "no events"].tolist() == [1, 1]
    assert d.pick_samples(g, {"C1", "C3"}) == [("C1", "category creep"), ("C1", "job loss"), ("C3", "no injected events")]


def _results():
    n = 40
    rng = np.random.default_rng(1)
    ids = [f"C{i}" for i in range(1, n + 1)]
    df = pd.DataFrame({"adf_p": rng.uniform(0, 1, n), "kpss_p": rng.uniform(0, 1, n), "trend_strength": rng.uniform(0, 1, n),
                       "seasonal_strength": rng.uniform(0, 1, n), "ljung_box_p": rng.uniform(0, 1, n), "error": [""] * n}, index=ids)
    df.index.name = "customer_id"
    df["stationarity"] = [d.stationarity_label(a, k) for a, k in zip(df["adf_p"], df["kpss_p"])]
    customers = pd.DataFrame({"customer_id": ids, "persona": ["a", "b"] * (n // 2)})
    events = pd.DataFrame({"customer_id": ids[:10], "event_type": ["category_creep"] * 10})
    df.loc[ids[:10], "trend_strength"] = rng.uniform(0.7, 1.0, 10)                 # creep customers get a clearly higher trend strength
    return df, d.customer_groups(events, customers)


def test_group_persona_and_creep_tables():
    df, groups = _results()
    gt = d.group_table(df, groups)
    assert set(gt["group"]) == {"creep", "no events"} and gt.loc[gt["group"] == "creep", "customers"].iloc[0] == 10
    assert gt.loc[gt["group"] == "creep", "median F_t"].iloc[0] > gt.loc[gt["group"] == "no events", "median F_t"].iloc[0]
    pt = d.persona_table(df, groups)
    assert set(pt["persona"]) == {"a", "b"} and pt["median_Fs"].is_monotonic_decreasing
    cv = d.creep_vs_none(df, groups)
    assert cv["n_creep"] == 10 and cv["n_none"] == 30 and cv["p"] < 0.01
    assert d.creep_vs_none(df.iloc[:2], groups) is None                              # too few customers: no claim


def test_report_contains_every_section_and_the_computed_numbers():
    df, groups = _results()
    spend = pd.DataFrame(np.ones((36, len(df))), index=pd.period_range("2023-01", periods=36, freq="M"), columns=df.index)
    acf_df = pd.DataFrame({"lag": [1, 2], "mean ACF of levels": [0.3, 0.1], "mean ACF of first differences": [-0.4, 0.0]})
    text = d.build_report(spend, df, groups, acf_df, [("Caption", "images/x.png")])
    for heading in ("## 1. Stationarity", "## 2. Trend and seasonality", "## 3. Do the injected events", "## 4. Autocorrelation",
                    "## 5. What this means", "## Figures", "## Limits"):
        assert heading in text
    assert "40 customers x 36 months" in text and "Every series was analysed." in text and "![Caption](images/x.png)" in text
    assert "Mann-Whitney" in text
    df.loc["C5", "error"] = "ValueError: boom"
    assert "1 series could not be analysed." in d.build_report(spend, df, groups, acf_df, [])


# ---------------------------------------------------------------- need statsmodels (skipped when it is not installed)
def test_statsmodels_white_noise_is_stationary_with_weak_structure():
    pytest.importorskip("statsmodels")
    x = 1000 + np.random.default_rng(3).normal(0, 50, 36)
    r = d.analyse_series(x)
    assert r["error"] == "" and r["adf_p"] < 0.05
    assert r["trend_strength"] < 0.9 and r["seasonal_strength"] < 0.9


def test_statsmodels_trend_and_seasonality_are_recognised():
    pytest.importorskip("statsmodels")
    t = np.arange(36)
    rng = np.random.default_rng(4)
    trend = d.analyse_series(1000 + 100 * t + rng.normal(0, 20, 36))
    assert trend["error"] == "" and trend["kpss_p"] < 0.05 and trend["trend_strength"] > 0.8
    assert trend["trend_strength"] > trend["seasonal_strength"]
    seasonal = d.analyse_series(1000 + 300 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 20, 36))
    assert seasonal["error"] == "" and seasonal["seasonal_strength"] > 0.8
    assert seasonal["seasonal_strength"] > seasonal["trend_strength"]


def test_statsmodels_constant_and_short_series_are_reported_not_raised():
    pytest.importorskip("statsmodels")
    assert "constant" in d.analyse_series(np.full(36, 5.0))["error"]
    assert "short" in d.analyse_series(np.arange(10.0))["error"]
