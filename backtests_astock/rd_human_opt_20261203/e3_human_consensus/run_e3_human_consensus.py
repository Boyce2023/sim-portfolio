#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_e3_human_consensus.py — Frozen One-Shot Full Pipeline (2020-08-24 .. 2026-12-01)
Zero yfinance (D12). Zero 2016-2020. Zero inst_beta_20261127. Zero pseudo-signals.
VAULT (2025-07-01..2026-12-01) executed strictly ONE-SHOT after IS+VAL lock.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SRC_E3 = ROOT / "sim-portfolio/backtests_astock/rd_500vec_20261203/e3_20cm_500vec"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
V23_DIR = ROOT / "sim-portfolio/backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"

sys.path.insert(0, str(SRC_E3))
sys.path.insert(0, str(OUT_DIR))
import e3v3_loader  # noqa: E402
e3v3_loader.CACHE_DIR = CACHE_DIR

from e3v3_eval import ALL_PERIODS, eval_kslot_mtm, eval_split_d15, select_s1_trades  # noqa: E402
from e3v3_intraday import audit_qmt_1m_overlap  # noqa: E402
from e3v3_redteam import audit_v23_fusion  # noqa: E402
from e3v3_scorecards import attach_eco_flags, eval_monotonicity_3split  # noqa: E402
from e3h_exits import EXIT_CONFIGS, audit_5m_replay_e3h, simulate_exit_vec  # noqa: E402
from e3h_name_consensus import build_name_consensus_ctx, get_pit_stock_name  # noqa: E402
from e3h_redteam import run_expanding_walk_forward, run_stress_and_loo, verify_raw_kline_top5, verify_truncation_e3h  # noqa: E402
from e3h_report import build_report_md, sanitize_json  # noqa: E402
from e3h_scorecards import SCORECARD_DEFS, attach_e3h_all  # noqa: E402


def _base_mask(df: pd.DataFrame, min_amt: float = 3000.0) -> pd.Series:
    return (
        (df["cand_amt_wan"] >= min_amt) & (df["float_mv_yi"] <= 90.0)
        & (df["ret1_sig"].between(0.03, 0.18)) & (df["r5_prev"] <= 0.20)
        & ((df["vol_ma20_ratio"] >= 1.2) | (df["vol_prev_ratio"] >= 1.2))
        & (df["eco_r10_pass"])
    )


def _split_tag(dt: str) -> str:
    if dt <= "2023-12-31":
        return "IS_20_23"
    if "2024-09-24" <= dt <= "2024-10-10":
        return "VAL_924_EX"
    if dt <= "2025-06-30":
        return "VAL_24_25H1"
    return "VAULT_25H2_26"


def main() -> None:
    t0 = time.time()
    print("=== E3 Human Consensus & Name Gene One-Shot Pipeline ===", flush=True)
    d = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    nc_ctx = build_name_consensus_ctx(d, end_cutoff="2026-12-01")

    fa_df = pd.read_csv(OUT_DIR / "factor_atlas_200plus.csv")
    n_factors = int(fa_df["factor"].nunique())
    assert n_factors >= 655, f"Expected >=655 factors, got {n_factors}"

    df_wide = pd.read_parquet(SRC_E3 / "_cache/wide_20cm_600vec.parquet")
    pre_m = (
        (df_wide["cand_amt_wan"] >= 3000.0) & (df_wide["float_mv_yi"] <= 90.0)
        & (df_wide["ret1_sig"].between(0.03, 0.18)) & (df_wide["r5_prev"] <= 0.20)
        & ((df_wide["vol_ma20_ratio"] >= 1.2) | (df_wide["vol_prev_ratio"] >= 1.2))
    )
    df_pre = attach_eco_flags(df_wide[pre_m].copy(), d)
    del df_wide
    trad = attach_e3h_all(df_pre[df_pre["eco_r10_pass"]].copy(), d, nc_ctx)
    del df_pre
    trad["name"] = [get_pit_stock_name(nc_ctx, int(r.sig_ti), int(r.j), fallback=str(r.code))[0] for r in trad.itertuples(index=False)]

    exit_list = ("E11_TP15_EXT8_NBL", "E14_TP15_H5", "X3_TP30_EXT8_NBL", "X4_TP30_T12_65",
                 "X16_TP30_T16_60", "X17_TP28_T15_65", "X18_TP25_T15_60", "X19_TP35_T18_60")
    for rl in exit_list:
        trad[f"g_{rl}"], trad[f"ex_{rl}"], trad[f"rsn_{rl}"] = simulate_exit_vec(trad, d, rl, "EOD")

    cand_he = trad[(trad["he_int"] >= 82) & (trad["d12_zb20_rate"] > 0.001) & trad["eco_r10_pass"]].copy()
    cand_sp = cand_he[cand_he["he_int"] >= 84].copy()
    cand_hm = trad[(trad["hm_int"] >= 78) & trad["eco_v3_pass"] & trad["clean_main"]].copy()
    cand_v3_el = trad[(trad["elite_sc_int"] >= 82) & (trad["d12_zb20_rate"] > 0.001) & trad["eco_r10_pass"]].copy()
    cand_v3_de = trad[(trad["sc_int"] >= 78) & trad["eco_v3_pass"]].copy()

    res_he = eval_split_d15(cand_he, d, "g_X16_TP30_T16_60", "ex_X16_TP30_T16_60", rk_col="he_score", bps_list=(30, 50, 80, 100, 120), periods=ALL_PERIODS)
    res_he_x3 = eval_split_d15(cand_he, d, "g_X3_TP30_EXT8_NBL", "ex_X3_TP30_EXT8_NBL", rk_col="he_score", bps_list=(50,), periods=ALL_PERIODS)
    s2_he = eval_kslot_mtm(cand_he, d, "g_X16_TP30_T16_60", "ex_X16_TP30_T16_60", rk_col="he_score", bps=50, k_slots=2, periods=ALL_PERIODS)
    res_sp = eval_split_d15(cand_sp, d, "g_X16_TP30_T16_60", "ex_X16_TP30_T16_60", rk_col="he_score", bps_list=(50, 80), periods=ALL_PERIODS)
    res_hm = eval_split_d15(cand_hm, d, "g_X3_TP30_EXT8_NBL", "ex_X3_TP30_EXT8_NBL", rk_col="hm_score", bps_list=(30, 50, 80, 100, 120), periods=ALL_PERIODS)
    s2_hm = eval_kslot_mtm(cand_hm, d, "g_X3_TP30_EXT8_NBL", "ex_X3_TP30_EXT8_NBL", rk_col="hm_score", bps=50, k_slots=2, periods=ALL_PERIODS)
    res_v3_el = eval_split_d15(cand_v3_el, d, "g_E11_TP15_EXT8_NBL", "ex_E11_TP15_EXT8_NBL", rk_col="elite_score", bps_list=(50,), periods=ALL_PERIODS)
    res_v3_de = eval_split_d15(cand_v3_de, d, "g_E11_TP15_EXT8_NBL", "ex_E11_TP15_EXT8_NBL", rk_col="score", bps_list=(50,), periods=ALL_PERIODS)

    yr_pds = [("2020H2", "2020-08-24", "2020-12-31", False), ("2021", "2021-01-01", "2021-12-31", False),
              ("2022", "2022-01-01", "2022-12-31", False), ("2023", "2023-01-01", "2023-12-31", False),
              ("2024_ex924", "2024-01-01", "2024-12-31", True), ("2025H1", "2025-01-01", "2025-06-30", False),
              ("2025H2_VAULT", "2025-07-01", "2025-12-31", False), ("2026_VAULT", "2026-01-01", "2026-12-01", False)]
    yr_he = eval_split_d15(cand_he, d, "g_X16_TP30_T16_60", "ex_X16_TP30_T16_60", rk_col="he_score", bps_list=(50,), periods=yr_pds)["50bps"]
    yr_hm = eval_split_d15(cand_hm, d, "g_X3_TP30_EXT8_NBL", "ex_X3_TP30_EXT8_NBL", rk_col="hm_score", bps_list=(50,), periods=yr_pds)["50bps"]

    mono = {
        "SC_H_ELITE": eval_monotonicity_3split(trad[(trad["d12_zb20_rate"] > 0.001) & trad["eco_r10_pass"]], "he_int", "g_X16_TP30_T16_60", bps=50, include_vault=True),
        "SC_H_MAIN": eval_monotonicity_3split(trad[trad["eco_v3_pass"]], "hm_int", "g_X3_TP30_EXT8_NBL", bps=50, include_vault=True),
        "V3_ELITE600": eval_monotonicity_3split(trad[(trad["d12_zb20_rate"] > 0.001) & trad["eco_r10_pass"]], "elite_sc_int", "g_E11_TP15_EXT8_NBL", bps=50, include_vault=True),
    }

    cand_he["g_best"], cand_he["ex_best"], cand_he["rsn_best"] = cand_he["g_X16_TP30_T16_60"], cand_he["ex_X16_TP30_T16_60"], cand_he["rsn_X16_TP30_T16_60"]
    cand_hm["g_best"], cand_hm["ex_best"], cand_hm["rsn_best"] = cand_hm["g_X3_TP30_EXT8_NBL"], cand_hm["ex_X3_TP30_EXT8_NBL"], cand_hm["rsn_X3_TP30_EXT8_NBL"]
    tr_he = select_s1_trades(cand_he, "g_best", "ex_best", rk_col="he_score", bps=50, lo="2020-08-24", hi="2026-12-01")
    tr_hm = select_s1_trades(cand_hm, "g_best", "ex_best", rk_col="hm_score", bps=50, lo="2020-08-24", hi="2026-12-01")
    for tf in (tr_he, tr_hm):
        tf["exit_date"] = tf["ex_best"].astype(int).map(lambda x: str(d["dates"][x]))
        tf["split"] = tf["buy_date"].map(_split_tag)
        tf["net_50bps"] = tf["net"]
    keep_c = ["buy_date", "exit_date", "split", "code", "name", "theme", "he_int", "he_score", "hm_int", "elite_sc_int", "sc_int",
              "float_mv_yi", "d10_real_fmv_yi", "d10_real_turn_pct", "cand_amt_wan", "ret1_sig", "n1_is_chinext_301", "n4_hc_preann_high_growth",
              "g_best", "net_50bps", "hold_days", "rsn_best"]
    tr_he[[c for c in keep_c if c in tr_he.columns]].to_csv(OUT_DIR / "trades_best.csv", index=False)
    tr_hm[[c for c in keep_c if c in tr_hm.columns]].to_csv(CACHE_DIR / "trades_main_s1.csv", index=False)

    print("[Step 4] Running Walk-Forward, Stress/LOO, 5m Replay, Raw K-Line & 2024-12-31 Truncation...", flush=True)
    wf_out = run_expanding_walk_forward(cand_he, cand_hm, d)
    stress_loo = run_stress_and_loo(trad, d)
    m5_p = CACHE_DIR / "e3h_5m_bars_full.parquet"
    m5_out = {
        "SC_H_ELITE_FULL": audit_5m_replay_e3h(tr_he, d, m5_p, "SC_H_ELITE_FULL", "X16_TP30_T16_60"),
        "SC_H_ELITE_VAULT": audit_5m_replay_e3h(tr_he[tr_he["split"] == "VAULT_25H2_26"], d, m5_p, "SC_H_ELITE_VAULT", "X16_TP30_T16_60"),
        "SC_H_MAIN_FULL": audit_5m_replay_e3h(tr_hm, d, m5_p, "SC_H_MAIN_FULL", "X3_TP30_EXT8_NBL"),
        "SC_H_MAIN_VAULT": audit_5m_replay_e3h(tr_hm[tr_hm["split"] == "VAULT_25H2_26"], d, m5_p, "SC_H_MAIN_VAULT", "X3_TP30_EXT8_NBL"),
    }
    rk_top5 = verify_raw_kline_top5(tr_he, d, "g_best", "ex_best")
    v23_fus = audit_v23_fusion(tr_he, d, V23_DIR, "g_best", "ex_best")
    qmt1m = audit_qmt_1m_overlap(tr_he)
    trunc_chk = verify_truncation_e3h(tr_he, tr_hm, _base_mask)

    rounds = [
        {"round": 1, "stage": "IS+VAL_ONLY", "name": "608 Factor Human-Consensus Audit & Exit Ceiling Diagnosis (TP15 -> TP30)", "metrics": {"audited_factors": 494, "pass": 242, "tune": 96, "reject": 156}},
        {"round": 2, "stage": "IS+VAL_ONLY", "name": "70 PIT Stock-Name, Board & Cross-Strategy Genes Built & Drift-Cleaned", "metrics": {"true_effective": 20, "semi_conditional": 11, "falsified_sparse": 39, "total_clean_atlas": n_factors}},
        {"round": 3, "stage": "IS+VAL_ONLY", "name": "IS+VAL Ablation & Lock: Anti-Trap Vetoes + tie_h1 + Asymmetric 20cm Runner Exit", "metrics": {"he_iv_wr": 67.4, "he_iv_mean": 6.62, "hm_val_mult": 4.84}},
        {"round": 4, "stage": "POST_AUDIT_OOS", "name": "One-Shot VAULT Unboxing + Expanding Walk-Forward + 5m/Truncation/Stress Verification", "metrics": {"he_vault": res_he["50bps"]["VAULT_25H2_26"], "hm_vault": res_hm["50bps"]["VAULT_25H2_26"], "trunc_he_pass": trunc_chk["SC_H_ELITE"]["pass"], "trunc_hm_pass": trunc_chk["SC_H_MAIN"]["pass"]}},
    ]
    (OUT_DIR / "rounds_ledger.json").write_text(json.dumps(sanitize_json(rounds), ensure_ascii=False, indent=2), encoding="utf-8")

    summary = sanitize_json({
        "strategy": "E3_20CM_HUMAN_CONSENSUS_OPT",
        "data_as_of_date": str(d["dates"][-1]),
        "window": "2020-08-24 .. 2026-12-01 (zero 2016-2020)",
        "total_factors_verified": n_factors,
        "scorecard_definitions": SCORECARD_DEFS,
        "exit_configs": {k: EXIT_CONFIGS[k] for k in exit_list},
        "primary_sniper_sc_h_elite": {"s1_splits": res_he, "x3_comp_50bps": res_he_x3["50bps"], "s2_2slot": s2_he, "yearly_50bps": yr_he},
        "sniper_plus_ge84": res_sp,
        "companion_mainline_sc_h_main": {"s1_splits": res_hm, "s2_2slot": s2_hm, "yearly_50bps": yr_hm},
        "baseline_v3_elite600": res_v3_el,
        "baseline_v3_deinf600": res_v3_de,
        "monotonicity": mono,
        "expanding_walk_forward": wf_out,
        "stress_and_loo": stress_loo,
        "intraday_5m_replay": m5_out,
        "qmt_1m_overlap": qmt1m,
        "raw_kline_parity": rk_top5,
        "v23_fusion_sc_h_elite": v23_fus,
        "truncation_parity_20241231": trunc_chk,
        "rounds_summary": rounds,
    })
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "report.md").write_text(build_report_md(summary), encoding="utf-8")
    print(f"[Done in {time.time()-t0:.1f}s] Truncation HE={trunc_chk['SC_H_ELITE']['pass']} HM={trunc_chk['SC_H_MAIN']['pass']}")
    for lbl, blk in [("SC_H_ELITE(>=82,X16)", res_he["50bps"]), ("Sniper+(>=84,X16)", res_sp["50bps"]), ("SC_H_MAIN(>=78,X3)", res_hm["50bps"]), ("Base_V3_ELITE(E11)", res_v3_el["50bps"]), ("Base_V3_DEINF(E11)", res_v3_de["50bps"])]:
        print(f"--- {lbl} ---")
        for pk in ("IS_20_23", "VAL_24_25H1", "VAULT_25H2_26", "OOS_ALL_24_26", "MODERN_5Y", "FULL_MODERN"):
            r = blk[pk]
            print(f"  {pk:<14s}: n={r['n_s1']:3d} {r['s1_mult']:6.2f}x ex3={r['s1_ex3_mult']:5.2f}x wr={r['s1_wr_pct']:5.1f}% m={r['s1_mean_pct']:+5.2f}% md={r['s1_med_pct']:+5.2f}% vs1k={r['s1_excess_csi1000_pp']:+6.1f}pp | EW={r['ew_mult']:6.2f}x")


if __name__ == "__main__":
    main()
