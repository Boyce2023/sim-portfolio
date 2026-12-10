#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_plateau_and_tier0_check.py — Check VetoL4 plateau, G3_FG_RTurn diffs, High_WaiveV231 + VetoL4, and Tier-0 (s_5ban/s_duli_20cm) robustness."""
from __future__ import annotations
import os, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
ATT_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
for p in (SIM / "scripts", C_DIR, YF_DIR, ATT_DIR, OUT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _ice_lib as il, _yf_data_lib as ydl, step2b_9strat_swap_sim as s2b  # noqa: E402
import step3b_part2_sim as s3b, step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5, step4_s43_merged_sim_upgrade as st4  # noqa: E402


def main() -> None:
    assets = ydl.load_all_assets()
    dm = il.build_or_load_ice_table()
    cand = pd.read_parquet(OUT_DIR / "fangong_ice_candidates.parquet")
    bundle = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}

    d30 = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df30_9"], prev_m), 8.0)
    d80 = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df80_9"], prev_m), 8.0)
    ice_cols = ["date", "mkt_ice_streak", "mkt_ice_3d_max", "ice_3d_tight", "ice_3d_loose", "ice_3d_prom15"]
    for d in (d30, d80):
        d["sig_date"] = d["buy_date"].astype(str).str[:10].map(prev_m)
        im = d[["sig_date"]].merge(dm[ice_cols], left_on="sig_date", right_on="date", how="left")
        for c in ice_cols[1:]:
            d[c] = im[c].fillna(0).to_numpy(int)

    hx30, hx80 = st4.build_high_extra_records(dm, prev_m, d30, d80)
    hx30_w = hx30[(hx30["mkt_ice_3d_max"] >= 3) & (hx30["score"] >= 88)]
    hx80_w = hx80[(hx80["mkt_ice_3d_max"] >= 3) & (hx80["score"] >= 88)]
    fg_dates = set(d80[d80["sid"] == "s_fangong"]["buy_date"].astype(str).str[:10])
    clean_p = cand["t1_amt_yi"].ge(8.0) & cand["open_ret"].between(-0.055, 0.045)
    f30_rt = st4.build_fg_ice_df(cand, fg_dates, clean_p, ["t1_real_turn_pct"], [False], "mkt_ice_3d_max", 3, "t1", "30")
    f80_rt = st4.build_fg_ice_df(cand, fg_dates, clean_p, ["t1_real_turn_pct"], [False], "mkt_ice_3d_max", 3, "t1", "80")

    rk_base = s2b.make_custom_rank_key({**s4.S42_PRIO, "s_fangong_ice": 12.0}, "s4_default", None)
    print("=== 1) VetoL4 PLATEAU & COMBO WITH HighWaiveV231 (no FG) ===")
    p_rows = []
    for tag, col, th, add_h in [
        ("BASE", None, 99, False), ("VetoL4_Ice>=2", "mkt_ice_3d_max", 2, False),
        ("VetoL4_Ice>=3", "mkt_ice_3d_max", 3, False), ("VetoL4_Ice>=4", "mkt_ice_3d_max", 4, False),
        ("VetoL4_Tight>=3", "ice_3d_tight", 3, False), ("VetoL4_Loose>=3", "ice_3d_loose", 3, False),
        ("VetoL4_Prom15>=3", "ice_3d_prom15", 3, False), ("VetoL4_Cur>=3", "mkt_ice_streak", 3, False),
        ("VetoL4_Ice3+HighWaive", "mkt_ice_3d_max", 3, True), ("FG_RTurn_P12_Pre", None, 99, False),
    ]:
        x30, x80 = d30.copy(), d80.copy()
        if col is not None:
            x30 = x30[~((x30["sid"] == "s_20cm_l4_v11") & (x30[col] >= th))].copy()
            x80 = x80[~((x80["sid"] == "s_20cm_l4_v11") & (x80[col] >= th))].copy()
        if add_h:
            x30 = pd.concat([x30, hx30_w], ignore_index=True)
            x80 = pd.concat([x80, hx80_w], ignore_index=True)
        if tag == "FG_RTurn_P12_Pre":
            x30 = pd.concat([x30, f30_rt], ignore_index=True)
            x80 = pd.concat([x80, f80_rt], ignore_index=True)
        a, b = st4.run_s43_sim(assets, x30, x80, rk_base, lo_dt="2025-01-02", hi_dt="2026-12-03", fg_ice_preempt=True)
        rr, ln = st4.eval_sim_row(tag, a, b)
        p_rows.append(rr); print(ln)
        if tag in ("BASE", "FG_RTurn_P12_Pre"):
            if tag == "BASE":
                bk = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in b["tdf"].itertuples(index=False)}
            else:
                ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in b["tdf"].itertuples(index=False)}
                print(f"  [Diff FG_RTurn vs BASE] DROP={len(set(bk)-set(ck))} ADD={len(set(ck)-set(bk))}")
                for k in sorted(set(bk) - set(ck)): print(f"    DROP {k[0]} {k[1]:16s} {k[2]} {bk[k][0]} ({bk[k][1]:+.2f}%)")
                for k in sorted(set(ck) - set(bk)): print(f"    ADD  {k[0]} {k[1]:16s} {k[2]} {ck[k][0]} ({ck[k][1]:+.2f}%)")
    pd.DataFrame(p_rows).to_csv(OUT_DIR / "part5_plateau_results.csv", index=False)

    # 2) Tier-0 (s_5ban + s_duli_20cm) robustness check on 2026-07-01..2026-12-03
    d5_sz = bundle["df_5b"][bundle["df_5b"]["actionable_sz_avoid_sw"] & (bundle["df_5b"]["buy_date"] >= "2026-07-01")]
    d20_l6 = bundle["df_d20"][bundle["df_d20"]["l6b_switch_on"] & (bundle["df_d20"]["buy_date"] >= "2026-07-01")]
    t0_30 = pd.DataFrame(s3b._prep_t0_records(d5_sz, "s_5ban", "sig_streak", "2026-07-01", "2026-12-03") +
                         s3b._prep_t0_records(d20_l6, "s_duli_20cm", "rank_score", "2026-07-01", "2026-12-03"))
    t0_80 = pd.DataFrame(s3b._prep_t0_records(d5_sz.assign(net_ret=d5_sz["net_ret_080"], mtm_pairs_json=d5_sz["mtm_pairs_080_json"]), "s_5ban", "sig_streak", "2026-07-01", "2026-12-03") +
                         s3b._prep_t0_records(d20_l6.assign(net_ret=d20_l6["net_ret_080"], mtm_pairs_json=d20_l6["mtm_pairs_080_json"]), "s_duli_20cm", "rank_score", "2026-07-01", "2026-12-03"))
    pm_t0 = {**s4.S42_PRIO, "s_5ban": 0.1, "s_duli_20cm": 0.2, "s_fangong_ice": 12.0}
    rk_t0 = s2b.make_custom_rank_key(pm_t0, "s4_default", None)
    print("\n=== 2) TIER-0 (s_5ban + s_duli_20cm) ROBUSTNESS CHECK (2026-07-01..2026-12-03 | 80bps) ===")
    for nm, veto_l4, add_h, add_fg in [
        ("T0_BASE", False, False, False), ("T0_VetoL4_Ice3", True, False, False),
        ("T0_HighWaive_Ice3", False, True, False), ("T0_FG_StreakAmt_P12", False, False, True),
        ("T0_VetoL4+HighWaive", True, True, False),
    ]:
        x30 = pd.concat([d30, t0_30], ignore_index=True)
        x80 = pd.concat([d80, t0_80], ignore_index=True)
        if veto_l4:
            x30 = x30[~((x30["sid"] == "s_20cm_l4_v11") & (x30["mkt_ice_3d_max"] >= 3))]
            x80 = x80[~((x80["sid"] == "s_20cm_l4_v11") & (x80["mkt_ice_3d_max"] >= 3))]
        if add_h:
            x30 = pd.concat([x30, hx30_w], ignore_index=True); x80 = pd.concat([x80, hx80_w], ignore_index=True)
        if add_fg:
            f30_sa = st4.build_fg_ice_df(cand, fg_dates, clean_p, ["t1_max_streak_20d", "t1_amt_yi"], [False, False], "mkt_ice_3d_max", 3, "t1", "30")
            f80_sa = st4.build_fg_ice_df(cand, fg_dates, clean_p, ["t1_max_streak_20d", "t1_amt_yi"], [False, False], "mkt_ice_3d_max", 3, "t1", "80")
            x30 = pd.concat([x30, f30_sa], ignore_index=True); x80 = pd.concat([x80, f80_sa], ignore_index=True)
        a, b = st4.run_s43_sim(assets, x30, x80, rk_t0, lo_dt="2026-07-01", hi_dt="2026-12-03", fg_ice_preempt=True)
        s0 = s4.summarize_sim(b, b, "2026-07-01", "2026-12-03")
        q3 = s4.summarize_sim(b, b, "2026-07-01", "2026-09-30")
        q4 = s4.summarize_sim(b, b, "2026-10-01", "2026-12-03")
        print(f"  {nm:22s} | H2({s0['n']:2d}): {s0['x80']:5.2f}x (ex3={s0['ex3']:4.2f}x mdd={s0['mdd']:5.1f}% wr={s0['wr']:4.1f}%) | Q3:{q3['x80']:4.2f}x Q4:{q4['x80']:4.2f}x")


if __name__ == "__main__":
    main()
