"""Tests for ml/forecasting/diagnostics.py. The pure helpers need only pandas / numpy / scipy; the tests marked statsmodels are skipped without it."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ml.forecasting import diagnostics as d


def _flat(n=36, seed=0, sd=10.0, level=1000.0):
    return level + np.random.default_rng(seed).normal(0, sd, n)


# ---------------------------------------------------------------- strength / labels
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


# ---------------------------------------------------------------- spike adjustment
def test_a_one_off_spike_is_flagged_and_replaced_by_the_local_median_only():
    x = _flat()
    y = x.copy()
    y[20] *= 10
    clean, flags = d.remove_spikes(y)
    assert flags.sum() == 1 and flags[20] and flags.dtype == bool
    assert abs(clean[20] - np.median(y[18:23])) < 1e-9                         # replaced by the median of its 5-month neighbourhood
    assert np.array_equal(np.delete(clean, 20), np.delete(y, 20))              # every other month untouched


def test_spikes_in_the_first_and_last_month_are_caught():
    for i in (0, 35):
        y = _flat()
        y[i] *= 10
        assert d.remove_spikes(y)[1].tolist().count(True) == 1 and d.remove_spikes(y)[1][i]


def test_level_shifts_ramps_and_dips_are_left_alone():
    base = _flat(sd=10)
    step = base.copy(); step[18:] *= 1.6                                       # income raise
    ramp = base * np.linspace(1.0, 2.0, 36)                                    # category creep
    dip = base.copy(); dip[20:23] *= 0.3                                       # job loss
    for series in (step, ramp, dip):
        assert d.remove_spikes(series)[1].sum() == 0


def test_a_spike_smaller_than_the_minimum_ratio_is_not_flagged():
    y = _flat(sd=1.0)
    y[15] *= 2.0                                                               # clearly above the noise, but only 2x
    assert d.remove_spikes(y)[1].sum() == 0
    y[15] = _flat(sd=1.0)[15] * 3.5
    assert d.remove_spikes(y)[1][15]


def test_degenerate_inputs_are_safe():
    c, f = d.remove_spikes(np.full(36, 5.0))
    assert f.sum() == 0 and np.array_equal(c, np.full(36, 5.0))
    c, f = d.remove_spikes(np.array([]))
    assert len(c) == 0 and len(f) == 0
    assert d.remove_spikes(np.array([1.0, 50.0]))[1].dtype == bool             # very short input: no crash


def test_adjust_spikes_keeps_shape_and_labels():
    idx = pd.period_range("2023-01", periods=36, freq="M")
    spend = pd.DataFrame({"C1": _flat(), "C2": _flat(seed=1)}, index=idx)
    spend.loc[idx[10], "C2"] *= 12
    clean, flags = d.adjust_spikes(spend)
    assert clean.shape == spend.shape and list(clean.columns) == ["C1", "C2"] and clean.index.equals(idx)
    assert flags["C1"].sum() == 0 and flags["C2"].sum() == 1 and flags.loc[idx[10], "C2"]
    assert clean.loc[idx[10], "C2"] < 2000


def test_spike_check_matches_flags_against_injected_events():
    idx = pd.period_range("2024-01", periods=12, freq="M")
    flags = pd.DataFrame(False, index=idx, columns=["C1", "C2", "C3", "C4"])
    flags.loc[idx[3], "C1"] = True                                             # C1: flagged inside its medical-emergency month
    flags.loc[idx[7], "C4"] = True                                             # C4 (no events): a false flag
    events = pd.DataFrame({"customer_id": ["C1", "C2", "C3"],
                           "event_type": ["medical_emergency", "medical_emergency", "category_spike"],
                           "start_month": ["2024-04-01", "2024-06-01", "2024-02-01"],
                           "end_month": ["2024-04-01", "2024-06-01", "2024-03-01"]})
    customers = pd.DataFrame({"customer_id": ["C1", "C2", "C3", "C4"], "persona": ["a"] * 4})
    out = d.spike_check(flags, events, d.customer_groups(events, customers))
    t = out["table"].set_index("injected event")
    assert t.loc["medical emergency", "events"] == 2 and t.loc["medical emergency", "month flagged"] == 0.5
    assert t.loc["category spike", "month flagged"] == 0.0
    assert out["n_no_events"] == 1 and abs(out["false_flag_rate"] - 1 / 12) < 1e-9
    assert abs(out["share_months"] - 2 / 48) < 1e-9 and out["share_customers"] == 0.5


# ---------------------------------------------------------------- data and groups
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
    events = pd.DataFrame({"customer_id": ["C1", "C1", "C2", "C3"],
                           "event_type": ["category_creep", "job_loss", "category_spike", "medical_emergency"]})
    return d.customer_groups(events, customers)


def test_customer_groups_flags_and_control_group():
    g = _groups()
    assert g.loc["C1", "creep"] == 1 and g.loc["C1", "job loss"] == 1 and g.loc["C1", "no events"] == 0
    assert g.loc["C2", "spike"] == 1 and g.loc["C2", "creep"] == 0 and g.loc["C3", "medical emergency"] == 1
    assert g["no events"].tolist() == [0, 0, 0, 1]
    assert d.pick_samples(g, {"C1", "C3", "C4"}) == [("C1", "category creep"), ("C3", "medical emergency (one-off spike)"),
                                                     ("C4", "no injected events")]


def test_pick_samples_never_repeats_a_customer():
    customers = pd.DataFrame({"customer_id": ["C1", "C2", "C3"], "persona": ["a"] * 3})
    events = pd.DataFrame({"customer_id": ["C1", "C1", "C2"], "event_type": ["category_creep", "medical_emergency", "medical_emergency"]})
    g = d.customer_groups(events, customers)
    assert d.pick_samples(g, {"C1", "C2", "C3"}) == [("C1", "category creep"), ("C2", "medical emergency (one-off spike)"),
                                                     ("C3", "no injected events")]
    assert [c for c, _ in d.pick_samples(g, {"C1"})] == ["C1"]                        # only one available: one pick, not three


# ---------------------------------------------------------------- tables and report (synthetic results, no statsmodels)
def _results():
    n = 40
    rng = np.random.default_rng(1)
    ids = [f"C{i}" for i in range(1, n + 1)]
    df = pd.DataFrame({"adf_p": rng.uniform(0, 1, n), "kpss_p": rng.uniform(0, 1, n), "adf_p_clean": rng.uniform(0, 1, n),
                       "kpss_p_clean": rng.uniform(0, 1, n), "trend_strength": rng.uniform(0, 1, n),
                       "seasonal_strength": rng.uniform(0, 1, n), "ljung_box_p": rng.uniform(0, 1, n), "n_spikes": 0,
                       "error": [""] * n}, index=ids)
    df.index.name = "customer_id"
    df["stationarity"] = [d.stationarity_label(a, k) for a, k in zip(df["adf_p"], df["kpss_p"])]
    df["stationarity_clean"] = [d.stationarity_label(a, k) for a, k in zip(df["adf_p_clean"], df["kpss_p_clean"])]
    customers = pd.DataFrame({"customer_id": ids, "persona": ["a", "b"] * (n // 2)})
    events = pd.DataFrame({"customer_id": ids[:10], "event_type": ["category_creep"] * 10})
    df.loc[ids[:10], "trend_strength"] = rng.uniform(0.7, 1.0, 10)                 # creep customers get a clearly higher trend strength
    return df, d.customer_groups(events, customers)


def test_stationarity_table_has_raw_and_adjusted_columns_that_sum_to_one():
    df, _ = _results()
    t = d.stationarity_table(df)
    assert list(t.columns) == ["verdict", "customers (raw)", "share (raw)", "customers (adjusted)", "share (adjusted)"]
    assert abs(t["share (raw)"].sum() - 1) < 1e-9 and abs(t["share (adjusted)"].sum() - 1) < 1e-9
    assert t["customers (raw)"].sum() == 40 and t["customers (adjusted)"].sum() == 40


def test_group_persona_and_creep_tables():
    df, groups = _results()
    gt = d.group_table(df, groups)
    assert set(gt["group"]) == {"creep", "no events"} and gt.loc[gt["group"] == "creep", "customers"].iloc[0] == 10
    assert "share non-stationary (adjusted)" in gt.columns
    assert gt.loc[gt["group"] == "creep", "median F_t"].iloc[0] > gt.loc[gt["group"] == "no events", "median F_t"].iloc[0]
    pt = d.persona_table(df, groups)
    assert set(pt["persona"]) == {"a", "b"} and pt["median_Fs"].is_monotonic_decreasing
    cv = d.creep_vs_none(df, groups)
    assert cv["n_creep"] == 10 and cv["n_none"] == 30 and cv["p"] < 0.01
    assert d.creep_vs_none(df.iloc[:2], groups) is None                              # too few customers: no claim


def _report_inputs():
    df, groups = _results()
    spend = pd.DataFrame(np.ones((36, len(df))), index=pd.period_range("2023-01", periods=36, freq="M"), columns=df.index)
    acf_df = pd.DataFrame({"lag": [1, 2], "mean ACF of levels": [0.3, 0.1], "mean ACF of first differences": [-0.4, 0.0]})
    return spend, df, groups, acf_df


def test_report_contains_every_section_and_the_computed_numbers():
    spend, df, groups, acf_df = _report_inputs()
    text = d.build_report(spend, df, groups, acf_df, [("Caption", "images/x.png")])
    for heading in ("## 1. Spike adjustment", "## 2. Stationarity", "## 3. Trend and seasonality", "## 4. Do the injected events",
                    "## 5. Autocorrelation", "## 6. How this relates to the forecasting results", "## Figures", "## Limits"):
        assert heading in text
    assert "40 customers x 36 months" in text and "Every series was analysed." in text and "![Caption](images/x.png)" in text
    assert "Mann-Whitney" in text and "modest" not in text                         # no pre-written verdict on the data
    df.loc["C5", "error"] = "ValueError: boom"
    assert "1 series could not be analysed." in d.build_report(spend, df, groups, acf_df, [])


def test_report_states_the_shuffled_reference_and_the_spike_check():
    spend, df, groups, acf_df = _report_inputs()
    null = dict(n=40, median_Ft=0.2, p95_Ft=0.5, median_Fs=0.3, p95_Fs=0.6)
    spikes = dict(table=pd.DataFrame([{"injected event": "medical emergency", "events": 35, "month flagged": 1.0}]),
                  n_no_events=101, false_flag_rate=0.0, share_months=0.0033, share_customers=0.12)
    text = d.build_report(spend, df, groups, acf_df, [], null, spikes)
    assert "95th percentile 0.60" in text and "above the shuffled 95th percentile" in text
    assert "0.33% of customer-months" in text and "medical emergency" in text and "Category-level spikes are not expected" in text
    bare = d.build_report(spend, df, groups, acf_df, [])
    assert "shuffled" not in bare and "customer-months" not in bare                 # nothing is claimed without the numbers


# ---------------------------------------------------------------- STL settings and shuffled reference (fake STL, no statsmodels)
class _FakeSTL:
    """Records how it was called; returns trend / seasonal / residual shares of the input so strengths are known in advance."""
    calls = []

    def __init__(self, x, period=None, seasonal=7, seasonal_deg=1, robust=False):
        type(self).calls.append(dict(n=len(x), period=period, seasonal=seasonal, seasonal_deg=seasonal_deg, robust=robust))
        self.x = np.asarray(x, dtype=float)

    def fit(self):
        return SimpleNamespace(trend=0.5 * self.x, seasonal=0.25 * self.x, resid=0.25 * self.x)


def test_stl_fit_uses_a_fixed_robust_seasonal_pattern():
    _FakeSTL.calls = []
    d.stl_fit(np.arange(36.0), SimpleNamespace(STL=_FakeSTL))
    c = _FakeSTL.calls[0]
    assert c["period"] == 12 and c["seasonal_deg"] == 0 and c["robust"] is True and c["seasonal"] == 361 and c["seasonal"] % 2 == 1


def test_stl_fit_falls_back_when_the_long_window_is_rejected():
    class Picky(_FakeSTL):
        def __init__(self, x, period=None, seasonal=7, seasonal_deg=1, robust=False):
            if seasonal > 100:
                raise ValueError("seasonal window too long")
            super().__init__(x, period, seasonal, seasonal_deg, robust)

    _FakeSTL.calls = []
    d.stl_fit(np.arange(36.0), SimpleNamespace(STL=Picky))
    assert _FakeSTL.calls[-1]["seasonal"] == 13 and _FakeSTL.calls[-1]["seasonal_deg"] == 0


def test_permutation_baseline_is_deterministic_and_reports_the_reference_quantiles():
    sm = SimpleNamespace(STL=_FakeSTL)
    rng = np.random.default_rng(2)
    clean = pd.DataFrame(rng.uniform(100, 200, (36, 12)), columns=[f"C{i}" for i in range(12)])
    clean["C_const"] = 5.0                                                        # constant series are skipped, not an error
    a, b = d.permutation_baseline(clean, sm, seed=7), d.permutation_baseline(clean, sm, seed=7)
    assert a == b and a["n"] == 12
    assert abs(a["median_Ft"] - (1 - 1 / 9)) < 1e-9 and abs(a["median_Fs"] - 0.75) < 1e-9     # fake components: F_t = 8/9, F_s = 3/4
    assert a["p95_Fs"] >= a["median_Fs"] and d.permutation_baseline(clean.iloc[:, :0], sm) == {}


# ---------------------------------------------------------------- need statsmodels (skipped when it is not installed)
def test_statsmodels_white_noise_is_stationary_and_unadjusted():
    pytest.importorskip("statsmodels")
    x = 1000 + np.random.default_rng(3).normal(0, 50, 36)
    r = d.analyse_series(x)
    assert r["error"] == "" and r["adf_p"] < 0.05 and r["n_spikes"] == 0
    assert r["adf_p_clean"] == r["adf_p"] and r["kpss_p_clean"] == r["kpss_p"]        # no spike: raw and adjusted are the same series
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


def test_statsmodels_a_one_off_spike_is_removed_and_not_called_seasonal():
    pytest.importorskip("statsmodels")
    x = _flat(sd=20)
    x[26] += 20000                                    # a single medical-bill style spike in the third year only
    r = d.analyse_series(x)
    assert r["error"] == "" and r["n_spikes"] == 1
    assert r["seasonal_strength"] < 0.6               # pure noise gives about 1/3 with three cycles; a spike must not push it to ~1
    assert r["adf_p_clean"] < 0.05                    # adjusted series is plain noise around a level: stationary


def test_statsmodels_constant_and_short_series_are_reported_not_raised():
    pytest.importorskip("statsmodels")
    assert "constant" in d.analyse_series(np.full(36, 5.0))["error"]
    assert "short" in d.analyse_series(np.arange(10.0))["error"]
