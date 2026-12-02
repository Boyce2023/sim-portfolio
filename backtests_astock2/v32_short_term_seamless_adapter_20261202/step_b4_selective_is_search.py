#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step_b4_selective_is_search.py
Strictly IS-only (<= 2024-12-31, NF_TRUNC) selective rule & discrete scorecard search
inside the REAL non-overlapping V23.0 simulator at 120 bps CICC QMT switch friction (plus 30/60 bps).
Explores:
  1. Selective Regime Gates x Top-ranked NF_TRUNC factors
  2. Fresh-Ignition / Short-Burst S3-like rules (no G1B or relaxed)
  3. Quality Pullback / Oversold-Turn rules (sweet bands, avoiding falling knives)
  4. Cold-Sector / Institutional / Clean-Lockup / US-Mapping rules
ZERO OOS data is touched.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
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
    K = len(is_c)
    t_arr = np.array(is_c, dtype=np.int32)
    nf_dates = np.load(nf_dir / "dates.npy").astype("<U10")
    nf_d2i = {str(d): i for i, d in enumerate(nf_dates)}
    nf_ts = np.array([nf_d2i[cal[t - 1]] for t in t_arr], dtype=np.int32)

    # Streak prev
    streak_prev = np.zeros(T, dtype=np.int32)
    cur = 0
    for t in range(T):
        streak_prev[t] = cur
        cur = 0 if env["st_busy"][t] else (cur + 1)
    sp_is = streak_prev[t_arr]

    # Regime panel & W1B strictly <= 2024-12-31
    ts_dates = [cal[t - 1] for t in is_c]
    rp = pd.read_parquet(nf_dir / "regime_panel.parquet")
    rp["date"] = rp["date"].astype(str).str[:10]
    rp = rp[rp["date"] <= "2024-12-31"].set_index("date").reindex(ts_dates)
    sw2_ab20 = rp["sw2_ab20_ratio"].fillna(0.0).to_numpy(float)
    all_ab60 = rp["all_a_ab60_ratio"].fillna(0.0).to_numpy(float)
    c3_r60 = rp["csi300_r60_eod"].fillna(0.0).to_numpy(float)
    pol_w20 = rp["pol_win20"].fillna(0).to_numpy(int)

    w1b = pd.read_parquet(SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet")
    w1b["d"] = w1b["date"].astype(str).str[:10]
    w1b = w1b[w1b["d"] <= "2024-12-31"].sort_values("d").drop_duplicates("d").set_index("d")
    c3_c = w1b["dmp_csi300_close"].to_numpy(float)
    c3_m60 = pd.Series(c3_c).rolling(60).mean().to_numpy(float)
    cyb_c = w1b["dmp_chinext_close"].to_numpy(float)
    cyb_m60 = pd.Series(cyb_c).rolling(60).mean().to_numpy(float)
    w1b["c3_ab60"] = c3_c > c3_m60
    w1b["cyb_ab60"] = cyb_c > cyb_m60
    w1b["c3_r1"] = pd.Series(c3_c).pct_change().to_numpy(float)
    w1b["c3_r5"] = pd.Series(c3_c).pct_change(5).to_numpy(float)
    w1b_ts = w1b.reindex(ts_dates)
    c3_ab60 = w1b_ts["c3_ab60"].fillna(False).to_numpy(bool)
    cyb_ab60 = w1b_ts["cyb_ab60"].fillna(False).to_numpy(bool)
    c3_r1 = w1b_ts["c3_r1"].fillna(0.0).to_numpy(float)
    c3_r5 = w1b_ts["c3_r5"].fillna(0.0).to_numpy(float)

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

    r1 = _ts("r1"); r3 = _ts("r3"); r5 = _ts("r5"); r20 = _ts("r20"); r60 = _ts("r60")
    dd60 = _ts("dd60"); pos120 = _ts("pos120"); amt_r20 = _ts("amt_ratio20"); amt5v20 = _ts("amt5v20"); amt20v60 = _ts("amt20v60")
    turn60 = _ts("turn60"); upsh1 = _ts("upsh_1d"); upsh5 = _ts("upsh_5d"); fmv = _ts("float_mv_yi"); tmv = _ts("total_mv_yi")
    zt_ts = _ts("zt_flag", bool); ac_ts = _ts("adj_close"); ao_ts = _ts("adj_open"); ah_ts = _ts("adj_high"); al_ts = _ts("adj_low")
    m10_ts = _ts("ma10"); m20_ts = _ts("ma20"); m60_ts = _ts("ma60"); m20s = _ts("ma20_slope5"); hi60 = _ts("hi60")
    pm_hold = _ts("pm_hold"); pm_p4 = _ts("pm_prev4q_max"); fh_cnt = _ts("fh_cnt"); xq5 = _ts("xq_surge_5v60"); ret_lag = _ts("retail_lag_pct")
    f_lchip = _ts("f_light_chip_anti_crowd"); f_clean = _ts("f_clean_lockup"); f_inst = _ts("f_heat_inst_lead"); f_main = _ts("f_heat_mainline_z120")
    f_sw2_d5 = _ts("f_sw2_desoe_5d"); f_sw2_d20 = _ts("f_sw2_desoe_20d"); f_sw2_dd60 = _ts("f_sw2_dd60"); f_sw2_zt5 = _ts("f_sw2_zt_pct_5d")
    f_sw1_zt5 = _ts("f_sw1_zt_pct_5d"); f_sw2_pm20 = _ts("f_sw2_pct_ma20"); f_us_sc = _ts("f_us_scis_20d"); f_us_bk = _ts("f_us_bkt_r20")
    f_brk = _ts("f_fresh_brk_nochase"); f_wash = _ts("f_washout_ignition"); f_margin = _ts("f_margin_sweet"); f_br = _ts("f_br_cov_accel")
    f_pm_nf = _ts("f_pm_newface_anti_old"); f_fh_sq = _ts("f_fh_sweet_qoq")
    is_20cm = np.array([str(tk).startswith(("300", "301", "688", "689")) for tk in env["tickers"]], dtype=bool)[None, :]

    mkt_up = np.sum(ht_ts & (r1 > 0), axis=1) / np.maximum(np.sum(ht_ts, axis=1), 1)
    mkt_zt = np.sum(ht_ts & zt_ts, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        prev_oc = ac_ts / np.maximum(ao_ts, 1e-4) - 1.0
        lshad = (np.minimum(ao_ts, ac_ts) - al_ts) / np.maximum(ac_ts, 1e-4)
        bias10 = ac_ts / np.maximum(m10_ts, 1e-4) - 1.0
        bias20 = ac_ts / np.maximum(m20_ts, 1e-4) - 1.0

    results = []
    def _eval(name: str, mask_km: np.ndarray, rank_km: np.ndarray, cap_d: int | None = None, tp: float | None = None):
        picks = {}
        for k, t in enumerate(is_c):
            mk = base_elig[k] & mask_km[k] & np.isfinite(rank_km[k])
            if not mk.any():
                continue
            js = np.flatnonzero(mk)
            rk = rank_km[k, js]
            ord_i = np.lexsort((-a20_ts[k, js], -rk))[:3]
            picks[t] = [{"j": int(js[i]), "code": str(env["codes"][js[i]]), "name": str(env["codes"][js[i]]), "strat": name, "score": float(rk[i])} for i in ord_i]
        if len(picks) < 8:
            return
        sr120 = core.simulate_short_slot_overlay(env, picks, entry_mode="C_STRICT", rt_bps=120, max_hold_days=cap_d, tp_pct=tp)
        ev120 = core.eval_adapter_metrics(env, sr120, name)
        sr30 = core.simulate_short_slot_overlay(env, picks, entry_mode="C_STRICT", rt_bps=30, max_hold_days=cap_d, tp_pct=tp)
        ev30 = core.eval_adapter_metrics(env, sr30, name)
        w120 = ev120["windows"]["IS_21_24"]
        w30 = ev30["windows"]["IS_21_24"]
        y22 = ev120["windows"].get("Y2022", {}).get("ratio_vs_base", 1.0)
        y23 = ev120["windows"].get("Y2023", {}).get("ratio_vs_base", 1.0)
        y24 = ev120["windows"].get("Y2024", {}).get("ratio_vs_base", 1.0)
        tr = sr120["ad_trades"]
        results.append({
            "name": name, "n_ad": w120["n_ad"], "uniq": int(tr["code"].nunique()) if not tr.empty else 0,
            "fill_pct": ev120["empty_filled_pct"], "hold": w120["ad_avg_hold"],
            "wr120": w120["ad_wr_pct"], "mean120": w120["ad_mean_pct"], "med120": w120["ad_med_pct"],
            "r120_is": w120["ratio_vs_base"], "ex3_120": w120["ratio_ex_top3"],
            "r30_is": w30["ratio_vs_base"], "ex3_30": w30["ratio_ex_top3"],
            "mdd_is": w120["mdd_pct"], "missed": ev120["n_missed_short"],
            "y22": y22, "y23": y23, "y24": y24,
        })

    # Family 1: Cold-Sector / Deep Sector DD / Oversold Turn
    _eval("F1_SW2DD_Deep_LowGap", (f_sw2_dd60 <= -0.15) & (op_t >= -0.025) & (op_t <= 0.015), -f_sw2_dd60 + pm_hold * 0.01)
    _eval("F1_SW2DD_Deep_TurnPos", (f_sw2_dd60 <= -0.15) & (r1 > 0.01) & (op_t >= -0.02) & (op_t <= 0.02), -f_sw2_dd60 + r1 * 5.0)
    _eval("F1_SW2DD_Deep_PanicMkt", (f_sw2_dd60 <= -0.15) & (op_t >= -0.025) & (op_t <= 0.015) & (mkt_up[:, None] < 0.35), -f_sw2_dd60)
    _eval("F1_SW2DD_Deep_Bear", (f_sw2_dd60 <= -0.15) & (op_t >= -0.025) & (op_t <= 0.015) & (~(c3_ab60 | cyb_ab60))[:, None], -f_sw2_dd60)
    _eval("F1_SW2DD_Deep_Streak2", (f_sw2_dd60 <= -0.12) & (op_t >= -0.025) & (op_t <= 0.015) & (sp_is >= 2)[:, None], -f_sw2_dd60)
    _eval("F1_SW2DD_Deep_GapDown", (f_sw2_dd60 <= -0.15) & (op_t >= -0.03) & (op_t <= -0.003), -f_sw2_dd60 - op_t * 10.0)

    # Family 2: Institutional / Clean-Lockup / MegaCap Quality
    _eval("F2_InstQuality_GapDown", (a20_ts >= 5.0) & (pm_hold >= 10.0) & (op_t >= -0.03) & (op_t <= 0.0), pm_hold + f_clean * 5.0)
    _eval("F2_InstQuality_ColdSW1", (a20_ts >= 5.0) & (pm_hold >= 8.0) & (f_sw1_zt5 <= 0.01) & (op_t <= 0.01), pm_hold - f_sw2_dd60 * 20.0)
    _eval("F2_InstQuality_Streak2", (a20_ts >= 5.0) & (pm_hold >= 8.0) & (op_t <= 0.015) & (sp_is >= 2)[:, None], pm_hold)
    _eval("F2_InstQuality_MktDrop", (a20_ts >= 5.0) & (pm_hold >= 8.0) & (op_t <= 0.015) & (c3_r1 <= -0.008)[:, None], pm_hold)
    _eval("F2_CleanLock_Big_GapDown", (a20_ts >= 3.0) & (tmv >= 150) & (f_clean > 0.5) & (op_t >= -0.03) & (op_t <= 0.0), f_clean + tmv * 1e-4)
    _eval("F2_BigCap_Oversold_r5", (tmv >= 200) & (r5 <= -0.05) & (r5 >= -0.18) & (op_t >= -0.025) & (op_t <= 0.005), -r5 + tmv * 1e-4)

    # Family 3: S3-Style Fresh Breakout / Thrust (strictly anti-chase)
    _eval("F3_FreshBrk_20cm_Clean", is_20cm & (f_brk > 0.5) & (r20 <= 0.25) & (op_t >= -0.02) & (op_t <= 0.025) & (upsh1 <= 0.025), f_brk + f_inst * 0.5 + f_sw2_d20)
    _eval("F3_Brk_r1_3to8_Inst_NoChase", (r1 >= 0.03) & (r1 <= 0.085) & (r20 <= 0.18) & (ac_ts > m20_ts) & (amt_r20 >= 1.3) & (amt_r20 <= 3.5) & (upsh1 <= 0.02) & (op_t >= -0.015) & (op_t <= 0.02) & (f_inst >= 0.2), f_inst + f_sw2_d5)
    _eval("F3_Brk_20cm_r1_4to12_LowGap", is_20cm & (r1 >= 0.04) & (r1 <= 0.12) & (r20 <= 0.20) & (amt_r20 >= 1.5) & (upsh1 <= 0.02) & (op_t >= -0.02) & (op_t <= 0.02) & (pm_p4 <= 3), r1 * 10 + f_inst)
    _eval("F3_WashIgn_20cm_LowGap", is_20cm & (f_wash > 0.5) & (r1 >= 0.02) & (op_t >= -0.02) & (op_t <= 0.025) & (pm_p4 <= 3), f_wash + f_inst)
    _eval("F3_Bull_Brk_r1_3to7_Gap0_2", (c3_ab60 | cyb_ab60)[:, None] & (r1 >= 0.03) & (r1 <= 0.07) & (r20 <= 0.15) & (op_t >= 0.0) & (op_t <= 0.025) & (f_sw2_d5 >= 0.55) & (upsh1 <= 0.02), f_sw2_d5 + f_inst)

    # Family 4: US Chain Mapping & Sector Scissors (bear/bull)
    _eval("F4_US_Scis_Strong_LowGap", (f_us_sc >= 0.12) & (f_us_bk >= 0.05) & (ac_ts >= m20_ts * 0.99) & (r1 >= 0.015) & (op_t >= -0.02) & (op_t <= 0.025) & (pos120 <= 0.72), f_us_sc + f_inst * 0.2)
    _eval("F4_US_Scis_BearOnly", (~(c3_ab60 | cyb_ab60))[:, None] & (f_us_sc >= 0.10) & (f_us_bk >= 0.04) & (r1 >= 0.015) & (ac_ts >= m20_ts * 0.99) & (op_t <= 0.03), f_us_sc + f_inst * 0.2)
    _eval("F4_US_Scis_Streak1", (sp_is >= 1)[:, None] & (f_us_sc >= 0.10) & (f_us_bk >= 0.04) & (r1 >= 0.015) & (op_t <= 0.03), f_us_sc)

    # Family 5: Mean-Reversion Sweet Bands (NO extreme crash knives!)
    _eval("F5_Dip_Sweet_r3_m8_m4_GapDown", (r3 >= -0.10) & (r3 <= -0.04) & (ac_ts > m60_ts) & (op_t >= -0.03) & (op_t <= -0.005) & (xq5 < 2.0), -r3 + f_inst * 0.1)
    _eval("F5_Red3_TrendUp_GapDown", (r3 <= -0.04) & (r20 >= 0.05) & (ac_ts > m20_ts) & (op_t >= -0.03) & (op_t <= 0.005) & (upsh5 <= 0.04), -r3 + f_sw2_d20)
    _eval("F5_Pullback_AboveMA20_Gap0", (r1 <= -0.02) & (r1 >= -0.06) & (ac_ts > m20_ts) & (m20s > 0) & (amt_r20 <= 0.85) & (op_t >= -0.02) & (op_t <= 0.01), -r1 + f_sw2_d20)
    _eval("F5_PanicBounce_PolWin", (pol_w20 > 0)[:, None] & (r5 <= -0.06) & (r1 >= 0.01) & (op_t >= -0.02) & (op_t <= 0.025), -r5 + r1 * 5)
    _eval("F5_PanicMkt_LargeDip", (mkt_up[:, None] < 0.22) & (a20_ts >= 4.0) & (r1 <= -0.03) & (r1 >= -0.08) & (op_t >= -0.03) & (op_t <= 0.005), -r1 + tmv * 1e-4)

    # Family 6: Max-Hold Caps & TP variants on top candidates
    for cap in (2, 3, 5):
        _eval(f"F1_SW2DD_Deep_Cap{cap}", (f_sw2_dd60 <= -0.15) & (op_t >= -0.025) & (op_t <= 0.015), -f_sw2_dd60, cap_d=cap)
        _eval(f"F2_InstQuality_GapDown_Cap{cap}", (a20_ts >= 5.0) & (pm_hold >= 10.0) & (op_t >= -0.03) & (op_t <= 0.0), pm_hold, cap_d=cap)
    _eval("F1_SW2DD_Deep_TP4", (f_sw2_dd60 <= -0.15) & (op_t >= -0.025) & (op_t <= 0.015), -f_sw2_dd60, tp=0.04)
    _eval("F4_US_Scis_TP5", (f_us_sc >= 0.12) & (f_us_bk >= 0.05) & (ac_ts >= m20_ts * 0.99) & (r1 >= 0.015) & (op_t <= 0.025), f_us_sc, tp=0.05)

    df = pd.DataFrame(results).sort_values("r120_is", ascending=False).reset_index(drop=True)
    df.to_csv(OUT_DIR / "step_b4_selective_is.csv", index=False)
    print(f"[StepB4] IS Selective Search Results (sorted by r120_is) | elapsed {time.time()-t0:.1f}s | RSS={core.peak_rss_mb()} MB:")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
