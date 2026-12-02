#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step_b5_is_scorecard_design.py
Strictly IS-only (<= 2024-12-31, NF_TRUNC) scorecard engineering & ablation:
  1. Inspect F2_InstQuality_Streak2 IS trades & check concentration / streak sensitivity
  2. Test clean, diversified discrete integer scorecards combining orthogonal IS-verified pillars:
     - Institutional Sponsorship & Clean Lockup (pm_hold, fh_cnt, f_clean_lockup, total_mv_yi)
     - Cold/Oversold Sector & Stock Contrarian Timing (f_sw2_dd60, f_sw1_zt_pct_5d, f_sw2_zt_pct_5d, r5)
     - Anti-Crowd / Low-Speculation Safety (f_light_chip_anti_crowd, turn60, xq5, amt_ratio20)
     - Open-Gap Discipline (-3.0% <= op_ret <= +1.5%)
     - Empty-Spell / Panic-Market Gating (streak_prev >= k or panic mkt_up < thr)
  3. Lock candidate discrete scorecards STRICTLY on IS before touching OOS!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202"
sys.path.insert(0, str(OUT_DIR))
import _adapter_sim_core as core  # noqa: E402


def main() -> None:
    t0 = time.time()
    env = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    nf_dir = env["nf_dir"]
    cal = env["cal"]
    T = env["T"]

    is_c = [t for t in range(1, T - 1) if env["c_strict_mask"][t]]
    t_arr = np.array(is_c, dtype=np.int32)
    nf_dates = np.load(nf_dir / "dates.npy").astype("<U10")
    nf_d2i = {str(d): i for i, d in enumerate(nf_dates)}
    nf_ts = np.array([nf_d2i[cal[t - 1]] for t in t_arr], dtype=np.int32)

    streak_prev = np.zeros(T, dtype=np.int32)
    cur = 0
    for t in range(T):
        streak_prev[t] = cur
        cur = 0 if env["st_busy"][t] else (cur + 1)
    sp_is = streak_prev[t_arr]

    _ts = lambda nm, dt=np.float32: np.asarray(np.load(nf_dir / f"{nm}.npy", mmap_mode="r")[nf_ts], dtype=dt)
    ht_ts = _ts("has_trade", bool); trad_ts = _ts("tradable_T", bool); isst_ts = _ts("is_st", bool); gov_ts = _ts("gov_block", bool)
    dl_ts = _ts("days_listed"); cr_ts = _ts("close_raw"); a20_ts = _ts("amt20_yi")
    op_t = env["op_ret"][t_arr]
    base_elig = (
        env["non_bj"][None, :] & ht_ts & trad_ts & (~isst_ts) & (~gov_ts)
        & (dl_ts >= 60) & (cr_ts >= 1.2) & (a20_ts >= 2.0)
        & env["ht"][t_arr] & env["buy_d"][t_arr] & (~env["is_st"][t_arr])
        & np.isfinite(env["ao"][t_arr]) & (env["ao"][t_arr] > 0) & np.isfinite(op_t)
    )

    r1 = _ts("r1"); r5 = _ts("r5"); r20 = _ts("r20"); dd60 = _ts("dd60"); turn60 = _ts("turn60")
    tmv = _ts("total_mv_yi"); fmv = _ts("float_mv_yi")
    pm_hold = _ts("pm_hold"); pm_p4 = _ts("pm_prev4q_max"); fh_cnt = _ts("fh_cnt")
    f_clean = _ts("f_clean_lockup"); f_sw2_dd60 = _ts("f_sw2_dd60"); f_sw1_zt5 = _ts("f_sw1_zt_pct_5d")
    f_sw2_zt5 = _ts("f_sw2_zt_pct_5d"); f_inst = _ts("f_heat_inst_lead"); f_sw2_pm20 = _ts("f_sw2_pct_ma20")
    f_margin = _ts("f_margin_sweet"); xq5 = _ts("xq_surge_5v60"); upsh1 = _ts("upsh_1d")
    ac_ts = _ts("adj_close"); m60_ts = _ts("ma60")
    mkt_up = np.sum(ht_ts & (r1 > 0), axis=1) / np.maximum(np.sum(ht_ts, axis=1), 1)

    # 1) Print actual IS trades of F2_InstQuality_Streak2
    picks_f2 = {}
    for k, t in enumerate(is_c):
        if sp_is[k] < 2:
            continue
        mk = base_elig[k] & (a20_ts[k] >= 5.0) & (pm_hold[k] >= 10.0) & (op_t[k] >= -0.05) & (op_t[k] <= 0.015)
        if mk.any():
            js = np.flatnonzero(mk)
            ord_i = np.lexsort((-a20_ts[k, js], -pm_hold[k, js]))[:3]
            picks_f2[t] = [{"j": int(js[i]), "code": str(env["codes"][js[i]]), "name": str(env["codes"][js[i]]), "strat": "F2", "score": float(pm_hold[k, js[i]])} for i in ord_i]
    sr_f2 = core.simulate_short_slot_overlay(env, picks_f2, entry_mode="C_STRICT", rt_bps=120)
    print("[StepB5] F2_InstQuality_Streak2 IS trades (120 bps):")
    print(sr_f2["ad_trades"][["entry_date", "exit_date", "hold_days", "code", "ret_pct", "exit_reason"]].to_string(index=False))

    # 2) Build & evaluate diversified IS discrete integer scorecards!
    # Scorecard Design (100% discrete integers, zero financials, zero low-vol, zero .BJ):
    # Base = 50, Gate: liquid non-BJ, a20 >= 3.0, -3% <= gap <= +1.5%, non-toxic, no recent overheat (xq5 < 2.5, r20 <= 0.25)
    # Pillar A (Institutional Anchoring):
    #   pm_hold >= 10 (+14), >= 5 (+8), >= 2 (+3)
    #   fh_cnt >= 150 (+8), >= 60 (+4)
    #   total_mv_yi >= 500 (+10), >= 200 (+5)
    # Pillar B (Cold Sector & Contrarian Timing):
    #   f_sw2_dd60 <= -0.15 (+10), <= -0.08 (+5)
    #   f_sw1_zt5 <= 0.008 (+6)
    #   r5 <= -0.03 (+5) else if r5 > 0.05 (-6)
    # Pillar C (Microstructure & Clean Lockup & Turnover):
    #   f_clean_lockup >= 0.7 (+6)
    #   turn60 <= 1.5 (+6) else if turn60 > 4.0 (-8)
    #   open_gap <= 0.0 (+4)
    sc_base = (
        50
        + np.where(pm_hold >= 10.0, 14, np.where(pm_hold >= 5.0, 8, np.where(pm_hold >= 2.0, 3, 0)))
        + np.where(fh_cnt >= 150.0, 8, np.where(fh_cnt >= 60.0, 4, 0))
        + np.where(tmv >= 500.0, 10, np.where(tmv >= 200.0, 5, 0))
        + np.where(f_sw2_dd60 <= -0.15, 10, np.where(f_sw2_dd60 <= -0.08, 5, 0))
        + np.where(f_sw1_zt5 <= 0.008, 6, 0)
        + np.where(r5 <= -0.03, 5, np.where(r5 > 0.05, -6, 0))
        + np.where(f_clean >= 0.7, 6, 0)
        + np.where(turn60 <= 1.5, 6, np.where(turn60 > 4.0, -8, 0))
        + np.where(op_t <= 0.0, 4, 0)
    ).astype(np.int32)

    # Also build a Pure-Price+Sector+Cap Scorecard (WITHOUT pm_hold/fh_cnt dependence for broader diversification!)
    sc_div = (
        50
        + np.where(tmv >= 400.0, 14, np.where(tmv >= 150.0, 8, np.where(tmv >= 80.0, 3, 0)))
        + np.where(f_sw2_dd60 <= -0.15, 12, np.where(f_sw2_dd60 <= -0.08, 6, 0))
        + np.where(f_sw1_zt5 <= 0.008, 8, 0)
        + np.where(f_sw2_zt5 <= 0.008, 6, 0)
        + np.where(r5 <= -0.04, 8, np.where(r5 <= -0.01, 4, np.where(r5 > 0.05, -6, 0)))
        + np.where(f_clean >= 0.7, 8, 0)
        + np.where(turn60 <= 1.5, 8, np.where(turn60 > 3.5, -8, 0))
        + np.where(pm_hold >= 5.0, 6, 0)
        + np.where(op_t <= 0.0, 5, 0)
    ).astype(np.int32)

    # Gate variants
    gate_core = (a20_ts >= 3.0) & (op_t >= -0.03) & (op_t <= 0.015) & (r20 <= 0.25) & (xq5 < 2.5)
    gate_liq5 = (a20_ts >= 5.0) & (op_t >= -0.03) & (op_t <= 0.015) & (r20 <= 0.25) & (xq5 < 2.5)

    rows = []
    for card_nm, sc_mat, g_mat in [
        ("SC_INST_CORE", sc_base, gate_core),
        ("SC_INST_LIQ5", sc_base, gate_liq5),
        ("SC_DIV_CORE", sc_div, gate_core),
        ("SC_DIV_LIQ5", sc_div, gate_liq5),
    ]:
        for streak_min in (0, 1, 2, 3):
            for thr in (75, 80, 85, 90, 95, 100):
                picks = {}
                for k, t in enumerate(is_c):
                    if sp_is[k] < streak_min:
                        continue
                    mk = base_elig[k] & g_mat[k] & (sc_mat[k] >= thr)
                    if not mk.any():
                        continue
                    js = np.flatnonzero(mk)
                    # Deterministic tie-break: score desc, then f_sw2_dd60 asc (deepest cold sector), then amt20 desc
                    ord_i = np.lexsort((-a20_ts[k, js], f_sw2_dd60[k, js], -sc_mat[k, js]))[:3]
                    picks[t] = [{"j": int(js[i]), "code": str(env["codes"][js[i]]), "name": str(env["codes"][js[i]]), "strat": card_nm, "score": float(sc_mat[k, js[i]])} for i in ord_i]
                if len(picks) < 8:
                    continue
                sr120 = core.simulate_short_slot_overlay(env, picks, entry_mode="C_STRICT", rt_bps=120)
                ev120 = core.eval_adapter_metrics(env, sr120)
                sr30 = core.simulate_short_slot_overlay(env, picks, entry_mode="C_STRICT", rt_bps=30)
                ev30 = core.eval_adapter_metrics(env, sr30)
                wis120 = ev120["windows"]["IS_21_24"]
                wis30 = ev30["windows"]["IS_21_24"]
                tr = sr120["ad_trades"]
                y22 = ev120["windows"].get("Y2022", {}).get("ratio_vs_base", 1.0)
                y23 = ev120["windows"].get("Y2023", {}).get("ratio_vs_base", 1.0)
                y24 = ev120["windows"].get("Y2024", {}).get("ratio_vs_base", 1.0)
                rows.append({
                    "card": card_nm, "stk_min": streak_min, "thr": thr,
                    "n_ad": wis120["n_ad"], "uniq": int(tr["code"].nunique()) if not tr.empty else 0,
                    "fill_pct": ev120["empty_filled_pct"], "hold": wis120["ad_avg_hold"],
                    "wr120": wis120["ad_wr_pct"], "mean120": wis120["ad_mean_pct"],
                    "r120_is": wis120["ratio_vs_base"], "ex3_120": wis120["ratio_ex_top3"],
                    "r30_is": wis30["ratio_vs_base"], "ex3_30": wis30["ratio_ex_top3"],
                    "mdd_is": wis120["mdd_pct"], "missed": ev120["n_missed_short"],
                    "y22": y22, "y23": y23, "y24": y24,
                })

    df = pd.DataFrame(rows).sort_values("r120_is", ascending=False).reset_index(drop=True)
    df.to_csv(OUT_DIR / "step_b5_is_scorecard_grid.csv", index=False)
    print(f"\n[StepB5] Top 30 IS Scorecard Configs (sorted by r120_is) | elapsed {time.time()-t0:.1f}s:")
    print(df.head(30).to_string(index=False))

    print("\n[StepB5] Top 15 with stk_min<=1 (higher coverage) sorted by r120_is:")
    print(df[df["stk_min"] <= 1].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
