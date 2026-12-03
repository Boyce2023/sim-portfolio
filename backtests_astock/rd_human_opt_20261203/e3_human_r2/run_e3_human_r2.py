#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_e3_human_r2.py — Round 2 Frozen One-Shot Pipeline for e3_human_r2 (2020-08-24 .. 2026-12-01).
Preserves e3_human_consensus untouched. Zero yfinance (D12). Zero 2016-2020. Zero pseudo-signals.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SRC_E3 = ROOT / "sim-portfolio/backtests_astock/rd_500vec_20261203/e3_20cm_500vec"
R1_DIR = ROOT / "sim-portfolio/backtests_astock/rd_human_opt_20261203/e3_human_consensus"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
V23_DIR = ROOT / "sim-portfolio/backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"

sys.path.insert(0, str(SRC_E3))
sys.path.insert(0, str(R1_DIR))
sys.path.insert(0, str(OUT_DIR))
import e3v3_loader  # noqa: E402
e3v3_loader.CACHE_DIR = R1_DIR / "_cache"
import e3h_name_consensus  # noqa: E402
e3h_name_consensus.CACHE_DIR = R1_DIR / "_cache"

from e3v3_eval import ALL_PERIODS, eval_kslot_mtm, eval_split_d15, select_s1_trades  # noqa: E402
from e3v3_intraday import audit_qmt_1m_overlap  # noqa: E402
from e3v3_redteam import audit_v23_fusion  # noqa: E402
from e3v3_scorecards import attach_eco_flags, eval_monotonicity_3split  # noqa: E402
from e3h_exits import simulate_exit_vec as _sim_r1_unused  # noqa: E402
from e3h_redteam import verify_raw_kline_top5  # noqa: E402
from e3h_r2_exits import EXIT_CONFIGS, audit_5m_replay_r2, simulate_exit_vec  # noqa: E402
from e3h_r2_redteam import build_forward_mirror, run_expanding_wf_r2, run_r2_stress_and_loo, verify_truncation_r2  # noqa: E402
from e3h_r2_report import build_r2_report_md, sanitize_json  # noqa: E402
from e3h_r2_scorecards import SCORECARD_DEFS_R2, compute_sc_h_r2_all  # noqa: E402


def _mask30(df: pd.DataFrame) -> pd.Series:
    return ((df["cand_amt_wan"] >= 3000.0) & (df["float_mv_yi"] <= 90.0)
            & (df["ret1_sig"].between(0.03, 0.18)) & (df["r5_prev"] <= 0.20)
            & ((df["vol_ma20_ratio"] >= 1.2) | (df["vol_prev_ratio"] >= 1.2)) & (df["eco_r10_pass"]))


def _mask60(df: pd.DataFrame) -> pd.Series:
    return ((df["cand_amt_wan"] >= 6000.0) & (df["float_mv_yi"] <= 90.0)
            & (df["ret1_sig"].between(0.03, 0.18)) & (df["r5_prev"] <= 0.20)
            & ((df["vol_ma20_ratio"] >= 1.2) | (df["vol_prev_ratio"] >= 1.2)) & (df["eco_r10_pass"]))


def _split_tag(dt: str) -> str:
    if dt <= "2023-12-31": return "IS_20_23"
    if "2024-09-24" <= dt <= "2024-10-10": return "VAL_924_EX"
    return "VAL_24_25H1" if dt <= "2025-06-30" else "VAULT_25H2_26"


def main() -> None:
    t0 = time.time()
    print("=== E3 Round 2 Human Consensus Sniper Pipeline (e3_human_r2) ===", flush=True)
    for fn in ("factor_atlas_200plus.csv", "human_factor_audit.csv", "name_consensus_atlas.csv"):
        shutil.copy2(R1_DIR / fn, OUT_DIR / fn)
    n_factors = int(pd.read_csv(OUT_DIR / "factor_atlas_200plus.csv")["factor"].nunique())

    d = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    nc_ctx = e3h_name_consensus.build_name_consensus_ctx(d, end_cutoff="2026-12-01")

    df_w = pd.read_parquet(SRC_E3 / "_cache/wide_20cm_600vec.parquet")
    pre30 = (df_w["cand_amt_wan"] >= 3000.0) & (df_w["float_mv_yi"] <= 90.0) & (df_w["ret1_sig"].between(0.03, 0.18)) & (df_w["r5_prev"] <= 0.20) & ((df_w["vol_ma20_ratio"] >= 1.2) | (df_w["vol_prev_ratio"] >= 1.2))
    df_pre = attach_eco_flags(df_w[pre30].copy(), d)
    del df_w
    trad30 = compute_sc_h_r2_all(df_pre[df_pre["eco_r10_pass"]].copy(), d, nc_ctx)
    trad60 = compute_sc_h_r2_all(df_pre[_mask60(df_pre)].copy(), d, nc_ctx)
    del df_pre

    for tf in (trad30, trad60):
        tf["name"] = [e3h_name_consensus.get_pit_stock_name(nc_ctx, int(r.sig_ti), int(r.j), fallback=str(r.code))[0] for r in tf.itertuples(index=False)]

    ex_all = tuple(EXIT_CONFIGS.keys())
    for rl in ("X16_TP30_T16_60_EXT2", "X16_TP30_T16_60", "X16_TP30_T16_60_EXT3", "X3_TP30_EXT8_NBL_EXT2",
               "X3_TP30_EXT8_NBL", "X17_TP28_T15_65", "X18_TP25_T15_60", "X19_TP35_T18_60", "X4_TP30_T12_65",
               "E11_TP15_EXT8_NBL", "E14_TP15_H5"):
        trad60[f"g_{rl}"], trad60[f"ex_{rl}"], trad60[f"rsn_{rl}"] = simulate_exit_vec(trad60, d, rl, "EOD")
    for rl in ("X16_TP30_T16_60_EXT2", "X16_TP30_T16_60", "E11_TP15_EXT8_NBL"):
        trad30[f"g_{rl}"], trad30[f"ex_{rl}"], trad30[f"rsn_{rl}"] = simulate_exit_vec(trad30, d, rl, "EOD")

    cand_r2 = trad60[(trad60["he_r2_int"] >= 82) & (trad60["d12_zb20_rate"] > 0.001) & trad60["eco_r10_pass"]].copy()
    cand_r1 = trad30[(trad30["he_int"] >= 82) & (trad30["d12_zb20_rate"] > 0.001) & trad30["eco_r10_pass"]].copy()
    cand_r0 = trad30[(trad30["elite_sc_int"] >= 82) & (trad30["d12_zb20_rate"] > 0.001) & trad30["eco_r10_pass"]].copy()

    res_r2 = eval_split_d15(cand_r2, d, "g_X16_TP30_T16_60_EXT2", "ex_X16_TP30_T16_60_EXT2", rk_col="he_r2_score", bps_list=(30, 50, 80, 100, 120), periods=ALL_PERIODS)
    res_r2_x3 = eval_split_d15(cand_r2, d, "g_X3_TP30_EXT8_NBL", "ex_X3_TP30_EXT8_NBL", rk_col="he_r2_score", bps_list=(50,), periods=ALL_PERIODS)
    s2_r2 = eval_kslot_mtm(cand_r2, d, "g_X16_TP30_T16_60_EXT2", "ex_X16_TP30_T16_60_EXT2", rk_col="he_r2_score", bps=50, k_slots=2, periods=ALL_PERIODS)
    res_r1 = eval_split_d15(cand_r1, d, "g_X16_TP30_T16_60", "ex_X16_TP30_T16_60", rk_col="he_score", bps_list=(50,), periods=ALL_PERIODS)
    res_r0 = eval_split_d15(cand_r0, d, "g_E11_TP15_EXT8_NBL", "ex_E11_TP15_EXT8_NBL", rk_col="elite_score", bps_list=(50,), periods=ALL_PERIODS)

    yr_pds = [("2020H2", "2020-08-24", "2020-12-31", False), ("2021", "2021-01-01", "2021-12-31", False),
              ("2022", "2022-01-01", "2022-12-31", False), ("2023", "2023-01-01", "2023-12-31", False),
              ("2024_ex924", "2024-01-01", "2024-12-31", True), ("2025H1", "2025-01-01", "2025-06-30", False),
              ("2025H2_VAULT", "2025-07-01", "2025-12-31", False), ("2026_VAULT", "2026-01-01", "2026-12-01", False)]
    yr_r2 = eval_split_d15(cand_r2, d, "g_X16_TP30_T16_60_EXT2", "ex_X16_TP30_T16_60_EXT2", rk_col="he_r2_score", bps_list=(50,), periods=yr_pds)["50bps"]

    mono = {
        "SC_H_ELITE_R2": eval_monotonicity_3split(trad60[(trad60["d12_zb20_rate"] > 0.001) & trad60["eco_r10_pass"]], "he_r2_int", "g_X16_TP30_T16_60_EXT2", bps=50, include_vault=True),
        "SC_H_ELITE_R1": eval_monotonicity_3split(trad30[(trad30["d12_zb20_rate"] > 0.001) & trad30["eco_r10_pass"]], "he_int", "g_X16_TP30_T16_60", bps=50, include_vault=True),
    }

    cand_r2["g_best"], cand_r2["ex_best"], cand_r2["rsn_best"] = cand_r2["g_X16_TP30_T16_60_EXT2"], cand_r2["ex_X16_TP30_T16_60_EXT2"], cand_r2["rsn_X16_TP30_T16_60_EXT2"]
    tr_r2 = select_s1_trades(cand_r2, "g_best", "ex_best", rk_col="he_r2_score", bps=50, lo="2020-08-24", hi="2026-12-01")
    tr_r2["exit_date"] = tr_r2["ex_best"].astype(int).map(lambda x: str(d["dates"][x]))
    tr_r2["split"] = tr_r2["buy_date"].map(_split_tag)
    tr_r2["net_50bps"] = tr_r2["net"]
    keep_c = ["buy_date", "exit_date", "split", "code", "name", "theme", "he_r2_int", "he_r2_score", "he_int", "elite_sc_int",
              "float_mv_yi", "d10_real_fmv_yi", "d10_real_turn_pct", "cand_amt_wan", "d4_close_raw", "n1_is_chinext_301",
              "n4_hc_preann_high_growth", "g_best", "net_50bps", "hold_days", "rsn_best"]
    tr_r2[[c for c in keep_c if c in tr_r2.columns]].to_csv(OUT_DIR / "trades_best.csv", index=False)

    print("[Step 4 R2] Forward Mirror, Walk-Forward, Stress/Ablation, 5m Replay, 2024-12-31 Truncation...", flush=True)
    fm_info = build_forward_mirror(tr_r2, cand_r2, d, OUT_DIR)
    wf_r2 = run_expanding_wf_r2(cand_r2, cand_r1, d)
    stress_r2 = run_r2_stress_and_loo(trad30, trad60, d)
    m5_p = CACHE_DIR / "e3h_r2_5m_bars_full.parquet"
    m5_out = {
        "FULL": audit_5m_replay_r2(tr_r2, d, m5_p, "SC_H_ELITE_R2_FULL", "X16_TP30_T16_60_EXT2"),
        "VAULT": audit_5m_replay_r2(tr_r2[tr_r2["split"] == "VAULT_25H2_26"], d, m5_p, "SC_H_ELITE_R2_VAULT", "X16_TP30_T16_60_EXT2"),
    }
    rk_top5 = verify_raw_kline_top5(tr_r2, d, "g_best", "ex_best")
    v23_fus = audit_v23_fusion(tr_r2, d, V23_DIR, "g_best", "ex_best")
    qmt1m = audit_qmt_1m_overlap(tr_r2)
    trunc_chk = verify_truncation_r2(tr_r2, _mask60)

    rounds = [
        {"round": 1, "stage": "R1_LOCKED_BASELINE", "name": "R1 SC_H_ELITE (amt>=3000w, X16_EXT1)", "metrics": res_r1["50bps"]["FULL_MODERN"]},
        {"round": 2, "stage": "R2_IS_VAL_RESEARCH", "name": "IS+VAL Amt Plateau (6000w), p50/301 (-2,-2), EXT2 (+2%), Rejected Stag4 & tie_h2", "metrics": {"r2_is": res_r2["50bps"]["IS_20_23"], "r2_val": res_r2["50bps"]["VAL_24_25H1"]}},
        {"round": 3, "stage": "R2_VERIFIED_ALL", "name": "R2 Full Verification, Forward Mirror & 2024-12-31 Truncation", "metrics": {"r2_vault": res_r2["50bps"]["VAULT_25H2_26"], "r2_full": res_r2["50bps"]["FULL_MODERN"], "trunc_pass": trunc_chk["pass"]}},
    ]
    (OUT_DIR / "rounds_ledger.json").write_text(json.dumps(sanitize_json(rounds), ensure_ascii=False, indent=2), encoding="utf-8")

    summary = sanitize_json({
        "strategy": "E3_20CM_HUMAN_R2",
        "data_as_of_date": str(d["dates"][-1]),
        "window": "2020-08-24 .. 2026-12-01 (zero 2016-2020)",
        "total_factors_verified": n_factors,
        "scorecard_definitions": SCORECARD_DEFS_R2,
        "exit_configs": {k: EXIT_CONFIGS[k] for k in ex_all if k in trad60.columns or k in ("X16_TP30_T16_60_EXT2", "X3_TP30_EXT8_NBL", "E11_TP15_EXT8_NBL", "E14_TP15_H5")},
        "primary_r2_sc_h_elite": {"s1_splits": res_r2, "x3_ext0_comp_50bps": res_r2_x3["50bps"], "s2_2slot": s2_r2, "yearly_50bps": yr_r2},
        "r1_baseline_sc_h_elite": res_r1,
        "r0_baseline_v3_elite": res_r0,
        "monotonicity": mono,
        "expanding_walk_forward": wf_r2,
        "stress_and_ablation": stress_r2,
        "intraday_5m_replay": m5_out,
        "qmt_1m_overlap": qmt1m,
        "raw_kline_parity": rk_top5,
        "v23_fusion": v23_fus,
        "truncation_parity_20241231": trunc_chk,
        "forward_mirror_exports": fm_info,
        "rounds_summary": rounds,
    })
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "report.md").write_text(build_r2_report_md(summary), encoding="utf-8")

    print(f"[Done in {time.time()-t0:.1f}s] Truncation={trunc_chk['pass']} | 5m={m5_out['FULL']['matched_5m_mult_50bps']:.2f}x vs daily={m5_out['FULL']['matched_daily_mult_50bps']:.2f}x")
    for lbl, blk in [("R2_SC_H_ELITE(>=82,6kw,X16_EXT2)", res_r2["50bps"]), ("R2_Comp(X3_EXT0)", res_r2_x3["50bps"]), ("R1_SC_H_ELITE(3kw,X16_EXT1)", res_r1["50bps"]), ("R0_V3_ELITE(3kw,E11)", res_r0["50bps"])]:
        print(f"--- {lbl} ---")
        for pk in ("IS_20_23", "VAL_24_25H1", "VAULT_25H2_26", "OOS_ALL_24_26", "MODERN_5Y", "FULL_MODERN"):
            r = blk[pk]
            print(f"  {pk:<14s}: n={r['n_s1']:2d} {r['s1_mult']:5.2f}x ex3={r['s1_ex3_mult']:4.2f}x wr={r['s1_wr_pct']:4.1f}% m={r['s1_mean_pct']:+5.2f}% md={r['s1_med_pct']:+5.2f}% vs1k={r['s1_excess_csi1000_pp']:+6.1f}pp")


if __name__ == "__main__":
    main()
