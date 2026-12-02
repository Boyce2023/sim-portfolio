#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Unit tests for _small_sample_audit.py."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _small_sample_audit as ssa  # noqa: E402


def _make_synthetic_panel(n_waves: int = 17, n_stocks: int = 100, signal_strength: float = 0.0, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-06-01", periods=n_waves, freq="90D").strftime("%Y-%m-%d").tolist()
    rows = []
    for wi, dt in enumerate(dates):
        mkt_shock = rng.normal(0.03, 0.08)
        f1 = rng.normal(0.0, 1.0, size=n_stocks)
        f2 = rng.normal(0.0, 1.0, size=n_stocks)
        f_noise = rng.normal(0.0, 1.0, size=n_stocks)
        ret = mkt_shock + signal_strength * f1 + rng.normal(0.0, 0.08, size=n_stocks)
        im4x = 0.9 * mkt_shock + rng.normal(0.02, 0.05)
        for si in range(n_stocks):
            rows.append({
                "t0_date": dt,
                "t1_date": dt,
                "ticker": f"{300000 + si:06d}.SZ",
                "f1": f1[si],
                "f2": f2[si],
                "f_noise": f_noise[si],
                "score": 0.7 * f1[si] + 0.3 * f2[si],
                "ret_h5": ret[si],
                "im_4x_h5": im4x,
            })
    return pd.DataFrame(rows)


def test_eval_and_perm_null_vs_signal():
    # Pure noise cross-section with high market correlation should NOT yield inflated false positive rate!
    false_pos = 0
    for s in range(1, 31):
        df_null = _make_synthetic_panel(n_waves=17, n_stocks=150, signal_strength=0.0, seed=100 + s)
        perm_null = ssa.wave_clustered_permutation_test(df_null, "score", top_k=3, n_perm=400, seed=100 + s)
        if perm_null["p_one_sided_mean"] < 0.05:
            false_pos += 1
    assert false_pos <= 4, f"Inflated Type-I error under null: {false_pos}/30"

    df_check = _make_synthetic_panel(n_waves=17, n_stocks=300, signal_strength=0.0, seed=42)
    ev_null = ssa.eval_scorecard_waves(df_check, "score", top_k=3)
    assert ev_null["n_waves"] == 17
    assert ev_null["n_trades"] == 51

    # Strong cross-sectional signal should pass permutation test easily
    df_sig = _make_synthetic_panel(n_waves=17, n_stocks=100, signal_strength=0.06, seed=99)
    perm_sig = ssa.wave_clustered_permutation_test(df_sig, "score", top_k=1, n_perm=2000, seed=99)
    assert perm_sig["p_one_sided_mean"] < 0.01, f"Planted signal missed: {perm_sig}"


def test_paired_signflip_and_exact_wilcoxon():
    rng = np.random.default_rng(42)
    # No ties, 14 items -> compare exact Wilcoxon against scipy exact
    d_notie = np.array([0.04, 0.02, -0.01, 0.08, 0.03, 0.05, -0.02, 0.06, 0.01, 0.07, 0.035, -0.005, 0.025, 0.045])
    wt = ssa.exact_wilcoxon_and_ttest(d_notie)
    sp_1s = stats.wilcoxon(d_notie, alternative="greater", method="exact").pvalue
    sp_2s = stats.wilcoxon(d_notie, alternative="two-sided", method="exact").pvalue
    assert abs(wt["wilcoxon_p_one_sided"] - sp_1s) < 1e-4
    assert abs(wt["wilcoxon_p_two_sided"] - sp_2s) < 1e-4

    # Manual Walsh averages for Hodges-Lehmann
    walsh = [0.5 * (d_notie[i] + d_notie[j]) for i in range(len(d_notie)) for j in range(i, len(d_notie))]
    assert abs(wt["hodges_lehmann_pct"] - round(float(np.median(walsh)) * 100.0, 2)) < 1e-9

    # Ties & zeros handled cleanly without crashing
    d_ties = np.array([0.05, 0.05, 0.0, -0.02, 0.03, 0.05, -0.02, 0.04])
    wt_ties = ssa.exact_wilcoxon_and_ttest(d_ties)
    assert 0.0 <= wt_ties["wilcoxon_p_one_sided"] <= 1.0

    # Paired signflip exact enumeration vs MC
    a = np.linspace(0.01, 0.17, 17)
    b = np.zeros(17)
    sf = ssa.paired_wave_signflip_test(a, b, n_perm=5000, seed=42)
    assert sf["method"] == "exact_enum_2^17"
    assert abs(sf["p_exact_one_sided_mean"] - (1.0 / (1 << 17))) < 1e-5
    assert sf["p_mc_one_sided_mean"] < 0.001


def test_bootstrap_and_lowo():
    r = np.array([0.05, -0.02, 0.08, 0.12, -0.01, 0.04, 0.09, 0.03, 0.06, -0.03, 0.11, 0.07, 0.02, 0.05, 0.08, 0.01, 0.04])
    b = np.array([0.03, -0.05, 0.04, 0.10, -0.03, 0.02, 0.06, 0.01, 0.03, -0.06, 0.09, 0.05, 0.00, 0.02, 0.06, -0.01, 0.02])
    bs = ssa.wave_block_bootstrap_ci(r, n_boot=3000, ci=0.95, seed=42, benchmark_rets=b)
    assert bs["mean_ci_pct"][0] < bs["obs_mean_pct"] < bs["mean_ci_pct"][1]
    assert bs["excess_mean_ci_pp"][0] > 0
    assert bs["prob_mean_gt_0"] > 0.99

    df = _make_synthetic_panel(n_waves=8, n_stocks=30, signal_strength=0.05, seed=11)
    seen_folds = []

    def fit_pred(tr: pd.DataFrame, te: pd.DataFrame):
        assert set(tr["t0_date"]).isdisjoint(set(te["t0_date"]))
        seen_folds.append(te["t0_date"].iloc[0])
        beta = np.cov(tr["f1"], tr["ret_h5"])[0, 1] / np.var(tr["f1"])
        return beta * te["f1"].to_numpy(), {"beta": float(beta)}

    oof, details = ssa.lowo_nested_cv(df, fit_pred, return_details=True)
    assert len(seen_folds) == 8
    assert oof.notna().all()
    assert (details["n_train_waves"] == 7).all()


def test_cscv_pbo_and_dsr():
    rng = np.random.default_rng(123)
    # Pure noise across M=30 random strategies -> high PBO
    noise_mat = rng.normal(0.0, 0.08, size=(16, 30))
    res_noise = ssa.cscv_pbo_and_dsr(noise_mat, n_trials=30, n_splits=8, seed=1)
    assert res_noise["pbo"] is not None and 0.0 <= res_noise["pbo"] <= 1.0
    assert res_noise["n_cscv_splits"] == 70

    # Planted clear winner + losers -> low PBO, high DSR
    good_mat = rng.normal(0.0, 0.05, size=(16, 10))
    good_mat[:, 0] = rng.normal(0.10, 0.03, size=16)
    res_good = ssa.cscv_pbo_and_dsr(good_mat, n_trials=10, n_splits=8, seed=1)
    assert res_good["pbo"] < 0.10
    assert res_good["dsr"] > 0.90


def test_ablation_perturbation_and_gates():
    df = _make_synthetic_panel(n_waves=17, n_stocks=60, signal_strength=0.08, seed=5)
    # Plant f_bad negatively correlated with f1 and weight 1.5 so full score flips negative
    df["f_bad"] = -1.0 * df["f1"] + np.random.default_rng(5).normal(0, 0.2, len(df))
    ab = ssa.ablation_and_weight_perturbation(
        df,
        factor_weights={"f1": 1.0, "f_bad": 1.5},
        top_k=1,
        n_perturb=100,
        seed=5,
        score_mode="linear",
    )
    bad_row = [r for r in ab["ablation"] if r["dropped_factor"] == "f_bad"][0]
    assert bad_row["is_harmful_or_redundant"], f"Failed to detect harmful factor: {bad_row}"

    df["good_score"] = df["f1"]
    m_ev = ssa.eval_scorecard_waves(df, "good_score", top_k=1)
    perm = ssa.wave_clustered_permutation_test(df, "good_score", top_k=1, n_perm=500)
    gate_res = ssa.check_7_small_sample_gates({
        "model_eval": m_ev,
        "perm_test": perm,
        "is_baseline": True,
    })
    assert gate_res["gates"]["gate1_lowo_and_perm"]["status"] == "PASS"
    assert gate_res["overall"] in ("PASS", "CONDITIONAL", "FAIL")


if __name__ == "__main__":
    test_eval_and_perm_null_vs_signal()
    test_paired_signflip_and_exact_wilcoxon()
    test_bootstrap_and_lowo()
    test_cscv_pbo_and_dsr()
    test_ablation_perturbation_and_gates()
    print("ALL UNIT TESTS PASSED!")
