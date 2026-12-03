#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_e2_human_r2.py — Round 2 Complete Locked Evaluation, Walk-Forward, Red-Team,
Baostock 5m 14:55 Execution Replay, V23.0 Synergy & Front-Sight-Glass Deliverables.
Zero yfinance (D12). Read-only SQLite. Zero post-VAULT tweaks.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OLD500 = SIM / "backtests_astock/rd_500vec_20261203/e2_monster_500vec"
R1_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_consensus"
R2_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_r2"
R2_CACHE = R2_DIR / "_cache"
for p in (OLD500, R1_DIR, R2_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _hub_500vec import load_price_hub
from _exits_500vec import build_sell_helpers
from _scorecard_human import HUMAN15_SPEC, DEEP11_SPEC
from _exits_and_cooldown_r2 import eval_d15_r2, simulate_mtm_daily_cd
from _build_r2_pools import build_liq08_r2, build_wide_r2, verify_20241231_truncation
from _eval_helpers_r2 import expanding_wf_track_a_r2, extract_trades_cd, rolling_halfyear_wf_track_b_r2
from _redteam_and_frontsight_r2 import red_team_r2, simulate_v23_eod_fusion_cd
from _front_sight_exporter_r2 import export_front_sight_glass
from _audit_5m_r2 import run_5m_1455_audit
from run_e2_human_consensus import EVAL_PERIODS_EXT
from run_e2_500vec import calc_nav_mdd_sharpe, load_v23_env, score_bin_monotonicity


def main() -> None:
    t0 = time.time()
    for fn in ("factor_atlas_200plus.csv", "human_factor_audit.csv", "name_consensus_atlas.csv"):
        shutil.copy2(R1_DIR / fn, R2_DIR / fn)

    hub = load_price_hub(end_cutoff="2026-12-01")
    d = hub["d"]
    dates, csi = d["dates"], d["csi300_c"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df_a, hub, nc_cols = build_liq08_r2(end_cutoff="2026-12-01", use_cache=True, hub=hub)
    df_w = build_wide_r2(end_cutoff="2026-12-01", use_cache=True, hub=hub)

    trunc_proof = verify_20241231_truncation(df_a, hub, nc_cols)
    (R2_CACHE / "truncation_proof_r2.json").write_text(json.dumps(trunc_proof, ensure_ascii=False, indent=2), encoding="utf-8")

    g16_a = (df_a["d8_mkt_ew_ret_5d"] > -0.03) & (df_a["d8_mkt_zhaban_rate_t"] < 0.36)
    g16_w = (df_w["mew5"] > -0.03) & (df_w["zb"] < 0.36)

    # Locked Hybrid (Track A-R2 All-Modern + Track B-Fixed 2024+)
    a_p = df_a[g16_a & (df_a["sc_human"] >= 82.0)].copy()
    a_p["rk_hyb"] = 100.0 + a_p["sc_human"]
    b_p = df_w[g16_w & (df_w["sc_deep_quant"] >= 76.0) & (df_w["date"] >= "2024-01-01")].copy()
    b_p["rk_hyb"] = b_p["sc_deep_quant"]
    hyb_cols = ["date", "code", "buy_ti_hub", "j_hub", "amt_t_yi", "cs_real_turn", "pit_name", "rk_hyb", "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn"]
    df_hyb = pd.concat([a_p[hyb_cols], b_p[hyb_cols]], ignore_index=True).sort_values(["buy_ti_hub", "rk_hyb"], ascending=[True, False]).drop_duplicates(["date", "code"]).reset_index(drop=True)

    specs = [
        ("R1_Baseline_Liq10_3DLOW_cd0", df_a[g16_a & (df_a["amt_t_yi"] >= 1.5) & (df_a["sc_human"] >= 82.0)], "sc_human", "TP16_D7_3DLOW_ret", "TP16_D7_3DLOW_ex", "TP16_D7_3DLOW_rsn", 0),
        ("E2_Human_R2_Primary", df_a[g16_a & (df_a["amt_t_yi"] >= 0.8) & (df_a["sc_human"] >= 82.0)], "sc_human", "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", 20),
        ("TrackA_R2_Liq10", df_a[g16_a & (df_a["amt_t_yi"] >= 1.5) & (df_a["sc_human"] >= 82.0)], "sc_human", "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", 20),
        ("TrackA_R2_TightAmt", df_a[g16_a & (df_a["amt_t_yi"] >= 0.8) & (df_a["amt_t_yi"] <= 3.5) & (df_a["sc_human"] >= 82.0)], "sc_human", "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", 20),
        ("TrackA_R2_Hi84", df_a[g16_a & (df_a["amt_t_yi"] >= 0.8) & (df_a["sc_human"] >= 84.0)], "sc_human", "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", 20),
        ("TrackA_R2_Hi85", df_a[g16_a & (df_a["amt_t_yi"] >= 0.8) & (df_a["sc_human"] >= 85.0)], "sc_human", "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", 20),
        ("TrackB_Fixed_AllMod", df_w[g16_w & (df_w["sc_deep_quant"] >= 76.0)], "sc_deep_quant", "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", 20),
        ("TrackB_Fixed_2024Plus", df_w[g16_w & (df_w["sc_deep_quant"] >= 76.0) & (df_w["date"] >= "2024-01-01")], "sc_deep_quant", "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", 20),
        ("Hybrid_AB_2024Plus", df_hyb, "rk_hyb", "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", 20),
    ]
    d15_matrix = {nm: eval_d15_r2(sub, rc, ec, rsn_c, rkc, dates, csi, EVAL_PERIODS_EXT, costs_bps=(30, 50, 80, 100, 120), cooldown_days=cd) for nm, sub, rkc, rc, ec, rsn_c, cd in specs}

    key_wins = ("IS_20_23", "VAL_EX924", "VAULT", "VAULT_25H2", "VAULT_26", "MOD_24_26_EX924", "MODERN_5Y", "FULL_MODERN", "REC_1Y")
    print("\n=== 1. ROUND 2 D15 MATRIX ===")
    for nm, *_ in specs:
        rows = []
        for wn in key_wins:
            w = d15_matrix[nm][wn]
            if w.get("days", 0) == 0 or "costs" not in w:
                rows.append({"window": wn, "csi": w.get("csi300_mult", 1.0), "n": 0})
                continue
            c30, c50, c80 = w["costs"]["30bps"], w["costs"]["50bps"], w["costs"]["80bps"]
            s = c30["s1"]
            rows.append({"window": wn, "csi": w["csi300_mult"], "n": s["n"], "wr%": s["wr_pct"], "mean%": s["mean_pct"], "plr": s["plr"], "mdd%": s["mdd_pct"], "30b": s["mult"], "ex3": s["ex3_mult"], "ex_pp": s["excess_pp"], "50b": c50["s1"]["mult"], "80b": c80["s1"]["mult"], "s2": c30["s2"]["mult"], "ew": c30["ew_mult"]})
        print(f"\n[{nm}]\n" + pd.DataFrame(rows).to_string(index=False))

    print("\n=== 2. YEAR-BY-YEAR S1 (2020H2..2026) ===")
    for nm, *_ in specs:
        pts = [f"{yk}:{(d15_matrix[nm][yk]['costs']['30bps']['s1']['mult']):.2f}x(n={d15_matrix[nm][yk]['costs']['30bps']['s1']['n']},w={d15_matrix[nm][yk]['costs']['30bps']['s1']['wr_pct']:.0f}%)" if "costs" in d15_matrix[nm][yk] else f"{yk}:0" for yk in ("Y2020H2", "Y2021", "Y2022", "Y2023", "Y2024_EX924", "Y2025", "Y2026")]
        print(f"  {nm:28s}: " + " | ".join(pts))

    # 3. Walk-Forward, Red-Team, Monotonicity, Trades Export, 5m Audit, V23 Fusion, Front-Sight-Glass
    wf_a = expanding_wf_track_a_r2(df_a[g16_a], d, rule="TP16_F8_D7", cd=20)
    wf_a_liq10 = expanding_wf_track_a_r2(df_a[g16_a & (df_a["amt_t_yi"] >= 1.5)], d, rule="TP16_F8_D7", cd=20)
    wf_b = rolling_halfyear_wf_track_b_r2(df_w[g16_w], d, rule="TP16_F8_D7", cd=20)
    rt = red_team_r2(df_a[g16_a & (df_a["amt_t_yi"] >= 0.8)], d, rule="TP16_F8_D7", thr=82.0, cd=20)
    mono_r2 = score_bin_monotonicity(df_a[g16_a], "sc_human", "TP16_F8_D7_ret", 30)
    mono_r1 = score_bin_monotonicity(df_a[g16_a & (df_a["amt_t_yi"] >= 1.5)], "sc_human", "TP16_D7_3DLOW_ret", 30)

    tr_best = extract_trades_cd(df_a[g16_a & (df_a["amt_t_yi"] >= 0.8) & (df_a["sc_human"] >= 82.0)], d, "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "sc_human", cooldown_days=20)
    tr_liq10 = extract_trades_cd(df_a[g16_a & (df_a["amt_t_yi"] >= 1.5) & (df_a["sc_human"] >= 82.0)], d, "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "sc_human", cooldown_days=20)
    tr_b = extract_trades_cd(df_w[g16_w & (df_w["sc_deep_quant"] >= 76.0) & (df_w["date"] >= "2024-01-01")], d, "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "sc_deep_quant", cooldown_days=20)
    tr_hyb = extract_trades_cd(df_hyb, d, "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "rk_hyb", cooldown_days=20)
    tr_best.drop(columns=["buy_ti_hub", "ex_ti_hub", "j_hub"]).to_csv(R2_DIR / "trades_best.csv", index=False, encoding="utf-8-sig")
    tr_liq10.drop(columns=["buy_ti_hub", "ex_ti_hub", "j_hub"]).to_csv(R2_DIR / "trades_track_a_liq10.csv", index=False, encoding="utf-8-sig")
    tr_b.drop(columns=["buy_ti_hub", "ex_ti_hub", "j_hub"]).to_csv(R2_DIR / "trades_track_b_fixed.csv", index=False, encoding="utf-8-sig")
    tr_hyb.drop(columns=["buy_ti_hub", "ex_ti_hub", "j_hub"]).to_csv(R2_DIR / "trades_hybrid_r2.csv", index=False, encoding="utf-8-sig")

    audit_5m = run_5m_1455_audit(tr_best, d, sh, R2_CACHE / "r2_trades_5m.parquet", tp=0.16, hard_stop=0.08, stall_day=7, max_hold=10)
    print("\n=== 3. BAOSTOCK 5M 14:55 EXECUTION REPLAY ===\n", json.dumps(audit_5m, indent=2, ensure_ascii=False))

    v23 = load_v23_env(d)
    cal5_arr = v23["cal_arr"]
    v23_pairs = set((str(r.code6), str(r.buy_date)) for r in v23["v23_tr"].itertuples(index=False))
    w_5y = [("FULL_5Y", cal5_arr >= "2021-11-16"), ("VAL_EX924", (cal5_arr >= "2024-01-01") & (cal5_arr <= "2025-06-30") & ((cal5_arr < "2024-09-24") | (cal5_arr > "2024-10-10"))), ("VAULT_5Y", cal5_arr >= "2025-07-01"), ("OOS_24_26", cal5_arr >= "2024-01-01")]
    v23_integ: dict[str, Any] = {"v23_baseline": {wn: calc_nav_mdd_sharpe(v23["dr_v23"][m]) for wn, m in w_5y}, "variants": {}}
    for nm in ("E2_Human_R2_Primary", "TrackA_R2_Liq10", "TrackB_Fixed_2024Plus", "Hybrid_AB_2024Plus"):
        _, sub, rkc, rc, ec, rsn_c, cd = next(s for s in specs if s[0] == nm)
        dr_30, ldg_30 = simulate_mtm_daily_cd(sub, d, rc, ec, rsn_c, rkc, rt_bps=30.0, cal_dates=cal5_arr, cooldown_days=cd)
        fus_30 = simulate_v23_eod_fusion_cd(sub, d, sh, v23, rc, ec, rsn_c, rkc, rt_bps=30.0, cooldown_days=cd)
        v23_integ["variants"][nm] = {
            "mtm_trades": int(len(ldg_30)), "overlap_exact": sum(1 for r in ldg_30.itertuples(index=False) if (r.code, r.entry_date) in v23_pairs),
            "daily_corr_vs_v23": round(float(np.corrcoef(dr_30, v23["dr_v23"])[0, 1]), 4),
            "standalone_mtm": {wn: calc_nav_mdd_sharpe(dr_30[m]) for wn, m in w_5y},
            "empty_slot_fusion_30bps": fus_30,
            "parallel_80_20": {wn: calc_nav_mdd_sharpe(0.80 * v23["dr_v23"][m] + 0.20 * dr_30[m]) for wn, m in w_5y},
            "parallel_70_30": {wn: calc_nav_mdd_sharpe(0.70 * v23["dr_v23"][m] + 0.30 * dr_30[m]) for wn, m in w_5y},
        }

    # 50/50 Dual-Track 2024+ MTM Blend (Track A-R2 + Track B-Fixed)
    m24 = cal5_arr >= "2024-01-01"
    dr_a2, _ = simulate_mtm_daily_cd(specs[1][1], d, "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "sc_human", rt_bps=30.0, cal_dates=cal5_arr, cooldown_days=20)
    dr_b2, _ = simulate_mtm_daily_cd(specs[7][1], d, "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "sc_deep_quant", rt_bps=30.0, cal_dates=cal5_arr, cooldown_days=20)
    blend_24 = {"mtm_2024_26_50_50": calc_nav_mdd_sharpe(0.5 * dr_a2[m24] + 0.5 * dr_b2[m24]), "track_a_2024_26": calc_nav_mdd_sharpe(dr_a2[m24]), "track_b_2024_26": calc_nav_mdd_sharpe(dr_b2[m24])}

    fs_summary = export_front_sight_glass(specs[1][1], tr_best, d, v23, "TP16_F8_D7_ret", "TP16_F8_D7_ex", "TP16_F8_D7_rsn", "sc_human", cooldown_days=20, strategy_id="E2_Human_R2", out_dir=R2_DIR)

    fa_df = pd.read_csv(R2_DIR / "factor_atlas_200plus.csv")
    rounds = [
        {"round": 1, "name": "R2手术一(去STOP_3DLOW防扫盘): TP16_F8_D7在IS+VAL锁定"},
        {"round": 2, "name": "R2手术二(20日STOP/STALL冷静锁+B轨装回G16)"},
        {"round": 3, "name": "R2手术三(amt>=0.8深缩量纯度+>=82平滑高原在IS+VAL锁定)"},
        {"round": 4, "name": "2024-12-31硬物理截断零误差验收+扩窗/半年滚动Walk-Forward"},
        {"round": 5, "name": "Baostock 5m 14:55实盘执行复盘+红队扰动消融+V23协同与单策略前视镜导出"},
    ]
    (R2_DIR / "rounds_ledger.json").write_text(json.dumps({"rounds": rounds}, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "strategy_id": "E2_Human_R2",
        "total_unique_pit_factors": int(fa_df["factor"].nunique()),
        "modern_time_window": "2020-08-24 .. 2026-12-01 (ZERO 2016-2020 data)",
        "honest_vault_label": "Post-Audit OOS（审后样本外）— 本轮三大手术规则、退出树、阈值与冷静锁全部在 <= 2025-06-30 IS+VAL 内物理锁定后一次开箱审后 VAULT",
        "locked_spec": {"pool": "Liq08 (is_20==0 & amt>=0.8 & days>=180 & true_veto_eod==0) + G16", "scorecard": "sc_human >= 82.0 (Base=40, 15 pillars)", "exit": "TP16_F8_D7 (TP +16% ZT ride_pass, Hard Stop -8% EOD, STALL_7D <+2%, MAX_10D)", "cooldown": "20 trading days on code after STOP* or STALL* exit"},
        "scorecard_track_a": HUMAN15_SPEC, "scorecard_track_b": DEEP11_SPEC,
        "monotonicity_is_oos_vault": {"e2_human_r2_tp16_f8": mono_r2, "r1_baseline_tp16_3dlow": mono_r1, "oos_alias": "VAL_EX924 + Post-Audit VAULT verified"},
        "d15_matrix": d15_matrix,
        "walk_forward": {"track_a_r2_expanding": wf_a, "track_a_r2_liq10_expanding": wf_a_liq10, "track_b_fixed_rolling_halfyear": wf_b},
        "red_team_r2": rt, "audit_5m_1455": audit_5m, "truncation_check_20241231": trunc_proof,
        "v23_integration": v23_integ, "dual_track_2024_blend": blend_24, "front_sight_glass": fs_summary, "rounds": rounds,
    }
    (R2_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[R2 COMPLETE in {time.time() - t0:.1f}s] -> {R2_DIR}")


if __name__ == "__main__":
    main()
