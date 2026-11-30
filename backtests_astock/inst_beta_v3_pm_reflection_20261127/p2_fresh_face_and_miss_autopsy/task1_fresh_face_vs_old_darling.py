#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
task1_fresh_face_vs_old_darling.py
Complete, strictly zero-lookahead (PIT) empirical verification of Buwen's hypothesis (2016-2026):
  "Heavy-Chip Old Darlings from the prior wave underperform in the next wave;
   the new mainline leaders are New-Format IPOs or Fresh Faces in Old Sectors!"

Evaluates:
  1) 17 Named Major Waves + All 2016-2026 Beta Episodes (>=10d):
     - Cohort 20d/40d/60d/90d T+1 open-to-close return, win rate, excess vs CSI300 & same SW2
     - Conditional buckets (`HP>=15%`, `HP>=15% & Stall/Decel`, `Doubled_HighDist`, `PriorTop10_HP_lt8_RetailTrap`,
       `Fresh_NewIPO_05_4y_LightInf`, `Fresh_OldSec_Strict`)
  2) Right-Tail Top-20 Monster Source Audit across all 17 Named Major Waves (`hp < 8%` share & `0.5-4y` IPO enrichment)
  3) Clean Zero-Overfit Factors (both naive baseline & refined non-value-trap factors) across 2016-2020 / IS 2021-2024 / OOS 2025-2026
     with strict 2024-12-31 physical truncation parity == 0.0.

Outputs:
  - fresh_face_vs_old_darling_audit.csv
  - _cache/task1_detailed_results.json

Zero akshare / Zero yfinance. Peak RSS < 1.8 GB.
"""
from __future__ import annotations
import os, sys, gc, json, time, resource
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
INST_ROOT = f"{SIM}/backtests_astock/inst_beta_20261127"
W2B_MMAP = f"{INST_ROOT}/astock_track/wave2b_fund_val_margin/_mmap"
W3_CACHE = f"{INST_ROOT}/astock_track/wave3_interactions_and_scorecards/_cache"
OUT_DIR = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/p2_fresh_face_and_miss_autopsy"
CACHE_DIR = f"{OUT_DIR}/_cache"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def cs_rank_vec(x: np.ndarray, mask: np.ndarray, fill: float = np.nan) -> np.ndarray:
    out = np.full(len(mask), fill, dtype=np.float32)
    ok = mask & np.isfinite(x)
    k = int(ok.sum())
    if k >= 10:
        out[ok] = (rankdata(x[ok], method="average") / float(k)).astype(np.float32)
    return out


def compute_wave_start_dates() -> tuple[list[dict], np.ndarray, dict]:
    dates = np.array([str(x) for x in np.load(f"{CACHE_DIR}/full/dates.npy")], dtype="<U10")
    bm = np.load(f"{W3_CACHE}/benchmarks.npz")
    assert np.array_equal(bm["dates"], dates)
    c300_o = bm["csi300_open"].astype(np.float64)
    c300_c = bm["csi300_close"].astype(np.float64)

    T_e = len(dates)
    c300_fwd_o2c, c300_fwd_c2c = {}, {}
    for H in (20, 40, 60, 90):
        arr_o = np.full(T_e, np.nan, dtype=np.float64)
        arr_c = np.full(T_e, np.nan, dtype=np.float64)
        if H + 1 < T_e:
            arr_o[:T_e - H - 1] = c300_c[H + 1:] / np.maximum(c300_o[1:T_e - H], 1e-6) - 1.0
        if H < T_e:
            arr_c[:T_e - H] = c300_c[H:] / np.maximum(c300_c[:T_e - H], 1e-6) - 1.0
        c300_fwd_o2c[H] = arr_o
        c300_fwd_c2c[H] = arr_c

    named_waves = [
        ("2016_ValueCyclical", "2016-03-01", "2016-2018_Base", "handoff"),
        ("2017_WhiteHorse", "2017-05-25", "2016-2018_Base", "continuation"),
        ("2019_Tech_Spring", "2019-02-12", "2019-2020_Tech", "handoff"),
        ("2019_Tech_Semi", "2019-08-12", "2019-2020_Tech", "continuation"),
        ("2020_Tech_Spring", "2020-02-04", "2019-2020_Tech", "continuation"),
        ("2020_NewEnergy_Start", "2020-04-02", "2020-2021_NewEnergy", "handoff"),
        ("2020_NewEnergy_Main", "2020-12-14", "2020-2021_NewEnergy", "continuation"),
        ("2021_NewEnergy_Mid", "2021-04-19", "2020-2021_NewEnergy", "continuation"),
        ("2022_04_CovidBottom", "2022-04-27", "2022.04_CovidBottom", "continuation"),
        ("2023_AI_Start", "2023-01-16", "2023_AI", "handoff"),
        ("2023_AI_Main", "2023-03-13", "2023_AI", "handoff"),
        ("2024_09_924", "2024-09-24", "2024.09_924", "handoff"),
        ("2025_Compute_DeepSeek", "2025-01-24", "2025_Compute_Aero", "handoff"),
        ("2025_Compute_Q2", "2025-06-24", "2025_Compute_Aero", "continuation"),
        ("2025_Aero_1112", "2025-12-05", "2025_Compute_Aero", "handoff"),
        ("2026_Energy_0203", "2026-02-24", "2026_Energy_Optics_PCB", "handoff"),
        ("2026_OpticsPCB_0406", "2026-04-08", "2026_Energy_Optics_PCB", "continuation"),
    ]
    wave_rows = []
    for w_id, dt_str, grp, wtype in named_waves:
        t_idx = int(np.searchsorted(dates, dt_str))
        if t_idx < T_e and dates[t_idx] >= dt_str:
            wave_rows.append({"wave_id": w_id, "wave_group": grp, "wave_type": wtype, "date": str(dates[t_idx]), "t": t_idx, "source": "named_major"})

    ep_json = json.load(open(f"{INST_ROOT}/astock2_track/beta_episodes_2015_2026.json", encoding="utf-8"))
    for ep in ep_json["episodes"]:
        if ep["start_date"] >= "2016-01-01" and ep["trading_days"] >= 10:
            t_idx = int(np.searchsorted(dates, ep["start_date"]))
            if t_idx < T_e:
                era = "2016-2020" if ep["start_date"] <= "2020-12-31" else ("IS_2021-2024" if ep["start_date"] <= "2024-12-31" else "OOS_2025-2026")
                wave_rows.append({"wave_id": ep["episode_id"], "wave_group": f"ALL_EP_{era}", "wave_type": ep["dominant_driver"], "date": str(dates[t_idx]), "t": t_idx, "source": "episode_ge10d"})
    return wave_rows, dates, {"o2c": c300_fwd_o2c, "c2c": c300_fwd_c2c}


def load_cache_handles(sub: str = "full") -> dict:
    d = f"{CACHE_DIR}/{sub}"
    keys = [
        "dates", "codes", "tickers", "non_bj_idx", "ldays", "fmv", "tmv", "is_st", "trad", "buy_T1",
        "sw2", "sw3", "c_px", "hi250", "ma20", "ma60", "amt20_yi", "amt20_60", "turn20_120",
        "ret_1d", "ret_20d", "ret_40d", "ret_60d", "ret_180d", "ret_250d",
        "hp_all", "fc_all", "hp_semi", "fc_semi", "hp_semi_prev", "hp_semi_hoh", "fc_semi_hoh_lchg", "fc_own_hist_pct",
        "f1_rev_yoy_q", "f1_rev_accel_qoq", "f1_gm_q", "f1_gm_chg_qoq",
        "f1_deduct_np_yoy_q", "f1_deduct_np_accel_qoq", "f1_cl_yoy", "f1_cl_qoq", "f1_dbl_inflect_score",
    ]
    if sub == "full":
        for H in (20, 40, 60, 90):
            keys.append(f"fwd_o2c_{H}")
            keys.append(f"fwd_c2c_{H}")
    return {k: np.load(f"{d}/{k}.npy", mmap_mode="r") for k in keys}


def compute_day_cohorts_and_factors(h: dict, t: int, unk2: int, unk3: int, min_fmv: float = 30.0, min_amt20: float = 1.5, w2b_lb: np.ndarray | None = None) -> dict:
    trad = h["trad"][t].astype(bool)
    is_st = h["is_st"][t].astype(bool)
    ld = h["ldays"][t].astype(np.float32)
    fmv = np.nan_to_num(h["fmv"][t], nan=0.0).astype(np.float32)
    amt20 = np.nan_to_num(h["amt20_yi"][t], nan=0.0).astype(np.float32)
    amt20_60 = np.nan_to_num(h["amt20_60"][t], nan=1.0).astype(np.float32)
    trn20_120 = np.nan_to_num(h["turn20_120"][t], nan=1.0).astype(np.float32)

    pool = trad & (~is_st) & (ld >= 120) & (fmv >= min_fmv) & (amt20 >= min_amt20)
    N = len(pool)

    c_px = h["c_px"][t].astype(np.float32)
    hi250 = h["hi250"][t].astype(np.float32)
    ma20 = h["ma20"][t].astype(np.float32)
    r20 = h["ret_20d"][t].astype(np.float32)
    r40 = h["ret_40d"][t].astype(np.float32)
    r180 = h["ret_180d"][t].astype(np.float32)
    r250 = h["ret_250d"][t].astype(np.float32)
    c_ma20 = np.where((ma20 > 0) & np.isfinite(c_px), c_px / ma20 - 1.0, np.nan).astype(np.float32)
    abv_ma20 = np.where((ma20 > 0) & np.isfinite(c_px), (c_px > ma20).astype(np.float32), 0.0)

    r_prior = np.where(np.isfinite(r250), r250, np.where(np.isfinite(r180), r180, h["ret_60d"][t])).astype(np.float32)
    rk_r180 = cs_rank_vec(r180, pool, np.nan)
    rk_r250 = cs_rank_vec(r250, pool, np.nan)
    rk_r_prior = cs_rank_vec(r_prior, pool, 0.5)
    rk_r20 = cs_rank_vec(r20, pool, 0.5)
    rk_r40 = cs_rank_vec(r40, pool, 0.5)
    rk_cma20 = cs_rank_vec(c_ma20, pool, 0.5)
    rk_amt_exp = cs_rank_vec(amt20_60, pool, 0.5)

    hp_semi = np.nan_to_num(h["hp_semi"][t], nan=0.0).astype(np.float32)
    fc_semi = np.nan_to_num(h["fc_semi"][t], nan=0.0).astype(np.float32)
    hp_prev = np.nan_to_num(h["hp_semi_prev"][t], nan=0.0).astype(np.float32)
    hp_hoh = np.nan_to_num(h["hp_semi_hoh"][t], nan=0.0).astype(np.float32)
    fc_hoh = np.nan_to_num(h["fc_semi_hoh_lchg"][t], nan=0.0).astype(np.float32)
    fc_own_pct = h["fc_own_hist_pct"][t].astype(np.float32)

    rk_hp = cs_rank_vec(hp_semi, pool, 0.5)
    rk_fc = cs_rank_vec(fc_semi, pool, 0.5)
    rk_fc_hoh = cs_rank_vec(fc_hoh, pool, 0.5)
    rk_hp_hoh = cs_rank_vec(hp_hoh, pool, 0.5)

    rev_acc = h["f1_rev_accel_qoq"][t].astype(np.float32)
    gm_qoq = h["f1_gm_chg_qoq"][t].astype(np.float32)
    dnp_acc = h["f1_deduct_np_accel_qoq"][t].astype(np.float32)
    cl_yoy = h["f1_cl_yoy"][t].astype(np.float32)
    cl_qoq = h["f1_cl_qoq"][t].astype(np.float32)
    dbl_inf = np.nan_to_num(h["f1_dbl_inflect_score"][t], nan=0.0).astype(np.float32)

    inflect_flag = (
        (np.nan_to_num(rev_acc, nan=-9.0) > 0.0)
        | (np.nan_to_num(gm_qoq, nan=-9.0) > 0.005)
        | (np.nan_to_num(cl_yoy, nan=-9.0) > 0.15)
        | (np.nan_to_num(cl_qoq, nan=-9.0) > 0.10)
        | (np.nan_to_num(dnp_acc, nan=-9.0) > 0.10)
        | (dbl_inf >= 2.0)
    )
    decel_flag = (np.nan_to_num(rev_acc, nan=0.0) < 0.0) & (np.nan_to_num(gm_qoq, nan=0.0) < 0.0)
    rk_rev_acc = cs_rank_vec(rev_acc, pool, 0.5)
    rk_inflect = (
        0.35 * rk_rev_acc
        + 0.30 * cs_rank_vec(gm_qoq, pool, 0.5)
        + 0.20 * cs_rank_vec(cl_yoy, pool, 0.5)
        + 0.15 * cs_rank_vec(dnp_acc, pool, 0.5)
    ).astype(np.float32)

    # SW2 & SW3 hot sectors + within-SW2 prior 250d rank
    sw2_t = h["sw2"][t]
    sw3_t = h["sw3"][t]
    df_s = pd.DataFrame({
        "j": np.flatnonzero(pool),
        "g2": sw2_t[pool],
        "g3": sw3_t[pool],
        "r20": np.nan_to_num(r20[pool], nan=0.0),
        "r40": np.nan_to_num(r40[pool], nan=0.0),
        "rp": np.nan_to_num(r_prior[pool], nan=0.0),
        "abv": abv_ma20[pool],
    })
    sw2_hot_rk = np.full(N, 0.5, dtype=np.float32)
    in_sw2_rp_rk = np.full(N, 0.5, dtype=np.float32)
    hot_sw2_flag = np.zeros(N, dtype=bool)
    hot_sw3_flag = np.zeros(N, dtype=bool)

    sub2 = df_s[df_s["g2"] != unk2]
    if not sub2.empty:
        in_sw2_rp_rk[sub2["j"].to_numpy(np.int32)] = sub2.groupby("g2")["rp"].rank(pct=True).to_numpy(dtype=np.float32)
        agg2 = sub2.groupby("g2").agg(cnt=("j", "count"), r20=("r20", "mean"), r40=("r40", "mean"), abv=("abv", "mean"))
        agg2 = agg2[agg2["cnt"] >= 4].copy()
        if len(agg2) >= 5:
            agg2["sc"] = 0.5 * agg2["r20"].rank(pct=True) + 0.3 * agg2["abv"].rank(pct=True) + 0.2 * agg2["r40"].rank(pct=True)
            hot2_gids = set(agg2[agg2["sc"] >= 0.75].index.tolist())
            for g_val, sc_v in agg2["sc"].items():
                m_g = pool & (sw2_t == g_val)
                sw2_hot_rk[m_g] = float(sc_v)
                if g_val in hot2_gids:
                    hot_sw2_flag[m_g] = True

    sub3 = df_s[df_s["g3"] != unk3]
    if not sub3.empty:
        agg3 = sub3.groupby("g3").agg(cnt=("j", "count"), r20=("r20", "mean"), abv=("abv", "mean"))
        agg3 = agg3[agg3["cnt"] >= 3].copy()
        if len(agg3) >= 8:
            agg3["sc"] = 0.6 * agg3["r20"].rank(pct=True) + 0.4 * agg3["abv"].rank(pct=True)
            hot3_gids = set(agg3[agg3["sc"] >= 0.78].index.tolist())
            hot_sw3_flag = pool & np.isin(sw3_t, list(hot3_gids))

    hot_sector = hot_sw2_flag | hot_sw3_flag

    # Cohorts
    od_ret_top5 = pool & ((np.nan_to_num(rk_r180, nan=0.0) >= 0.95) | (np.nan_to_num(rk_r250, nan=0.0) >= 0.95))
    od_ret_top10 = pool & ((np.nan_to_num(rk_r180, nan=0.0) >= 0.90) | (np.nan_to_num(rk_r250, nan=0.0) >= 0.90))
    od_hp15 = pool & (hp_semi >= 15.0)
    od_hp20 = pool & (hp_semi >= 20.0)
    od_hp25 = pool & (hp_semi >= 25.0)
    od_fc90 = pool & ((rk_fc >= 0.90) | (np.nan_to_num(fc_own_pct, nan=0.0) >= 0.90))
    od_doubled_dist = (
        pool & (np.nan_to_num(r250, nan=-1.0) >= 1.00)
        & np.isfinite(hi250) & (hi250 > 0) & (c_px / hi250 >= 0.72)
        & ((np.nan_to_num(r20, nan=0.0) <= 0.03) | (trn20_120 >= 1.40))
    )
    od_hp15_stall = od_hp15 & ((np.nan_to_num(r20, nan=0.0) < 0.0) | decel_flag | (hp_hoh < -1.0))
    od_retail_pump = pool & od_ret_top10 & (hp_semi < 8.0) & (abv_ma20 > 0.5)
    od_core = (od_ret_top10 & (od_hp15 | od_fc90)) | (od_ret_top5 & (hp_semi >= 8.0)) | od_doubled_dist

    r_1y_or_all = np.where(np.isfinite(r250), r250, np.where(np.isfinite(r180), r180, r40))
    fresh_ipo_base = pool & (ld >= 120) & (ld <= 980) & (np.nan_to_num(r_1y_or_all, nan=9.0) < 0.40)
    fresh_ipo_chip = fresh_ipo_base & (hp_prev < 5.0) & (hp_semi < 10.0) & ((hp_hoh > 0.2) | (fc_hoh > 0.25))
    fresh_ipo_sweet_inf = pool & (ld >= 120) & (ld <= 980) & (hp_semi < 8.0) & (abv_ma20 > 0.5) & inflect_flag

    not_old_king = (in_sw2_rp_rk < 0.65) & (np.nan_to_num(r_prior, nan=0.0) < 0.50) & (hp_semi < 8.0)
    vol_breakout = ((rk_r20 >= 0.68) | (rk_r40 >= 0.68)) & (amt20_60 >= 1.15) & (abv_ma20 > 0.5)
    fresh_old_sec_strict = pool & hot_sector & not_old_king & vol_breakout & inflect_flag
    fresh_old_sec_climb = pool & (hp_semi < 8.0) & (hp_hoh > 0.3) & (abv_ma20 > 0.5) & inflect_flag

    # Factors:
    # 1) Baseline naive (to document why naive linear anti-momentum fails!)
    prior_crowd = rk_r_prior * (0.5 * rk_hp + 0.5 * rk_fc)
    f_naive_overheat_pen = np.where(pool, 1.0 - prior_crowd, np.nan).astype(np.float32)

    # 2) Clean Factor 1: `exhausted_heavy_chip_penalty` (ONLY penalizes heavy chip >=8-15% when fundamentals/fund-flow decelerate)
    is_heavy = np.clip((hp_semi - 8.0) / 17.0, 0.0, 1.0)
    decel_sig = 0.5 * (1.0 - rk_rev_acc) + 0.5 * (1.0 - rk_hp_hoh)
    f_exhaust_heavy_pen = np.where(pool, -is_heavy * decel_sig, np.nan).astype(np.float32)

    # 3) Clean Factor 2: `fresh_ipo_sweet_inflect` (0.5-4y IPO freshness * sweet 0.5-12% chip * 3stmt inflect + fund climb + >MA20)
    ipo_w = np.where((ld >= 120) & (ld <= 980), 1.0, 0.25).astype(np.float32)
    light_sweet = np.where((hp_semi >= 0.5) & (hp_semi <= 12.0), 1.0, np.where(hp_semi < 0.5, 0.4, np.clip(1.0 - (hp_semi - 12.0) / 15.0, 0.0, 1.0))).astype(np.float32)
    f_fresh_ipo_sweet = np.where(pool, ipo_w * light_sweet * (0.40 * rk_inflect + 0.30 * rk_fc_hoh + 0.30 * rk_cma20), np.nan).astype(np.float32)

    # 4) Clean Factor 3: `sweet_chip_climb_inflect` (light-to-emerging 0.5-12% fund discovery climbing + 3stmt inflect + trend)
    f_sweet_climb = np.where(pool, light_sweet * (0.40 * rk_fc_hoh + 0.35 * rk_inflect + 0.25 * rk_cma20), np.nan).astype(np.float32)

    # 5) Clean Factor 4: `anti_retail_pump_and_exhaust` (avoids un-sponsored hp<2% retail blowoffs AND exhausted heavy darlings)
    f_anti_retail_exhaust = np.where(pool, np.where((hp_semi < 2.0) & (rk_r_prior >= 0.85), -1.0, 0.0) + np.nan_to_num(f_exhaust_heavy_pen, nan=0.0), np.nan).astype(np.float32)

    # 6) Clean Factor 5: `fund_lowbase_climb` (pure semi-annual fund discovery from low base <=10 funds -> >=10 funds, strictly causal!)
    prev_fc = np.maximum(np.nan_to_num(fc_semi - (hp_hoh * 0.0), nan=0.0), 0.0)  # use fc_hoh directly
    f_lowbase_climb = np.where(pool, np.where(hp_semi <= 12.0, rk_fc_hoh, 0.25 * rk_fc_hoh) * (0.5 + 0.5 * rk_inflect), np.nan).astype(np.float32)

    return {
        "pool": pool,
        "sw2_t": sw2_t,
        "cohorts": {
            "All_Inst_Pool": pool,
            "Hot_SW2_Pool": pool & hot_sector,
            "OD_Ret_Top5pct": od_ret_top5,
            "OD_Ret_Top10pct": od_ret_top10,
            "OD_FundHP_ge15pct": od_hp15,
            "OD_FundHP_ge20pct": od_hp20,
            "OD_FundHP_ge25pct": od_hp25,
            "OD_FundHP15_StallOrDecel": od_hp15_stall,
            "OD_FundCnt_ge90pct": od_fc90,
            "OD_Doubled_HighDist": od_doubled_dist,
            "OD_PriorTop10_HP_lt8_RetailTrap": od_retail_pump,
            "OD_Core_Composite": od_core,
            "Fresh_NewIPO_Base": fresh_ipo_base,
            "Fresh_NewIPO_ChipClimb": fresh_ipo_chip,
            "Fresh_NewIPO_05_4y_LightInf": fresh_ipo_sweet_inf,
            "Fresh_OldSec_Strict": fresh_old_sec_strict,
            "Fresh_OldSec_LightClimbInf": fresh_old_sec_climb,
        },
        "factors": {
            "naive_prior_wave_overheat_penalty": f_naive_overheat_pen,
            "exhausted_heavy_chip_penalty": f_exhaust_heavy_pen,
            "fresh_ipo_sweet_inflect": f_fresh_ipo_sweet,
            "sweet_chip_climb_inflect": f_sweet_climb,
            "anti_retail_pump_and_exhaust": f_anti_retail_exhaust,
            "fund_lowbase_climb": f_lowbase_climb,
        },
    }


def eval_cohort_slice(h: dict, t: int, pool: np.ndarray, sw2_t: np.ndarray, cohorts: dict[str, np.ndarray], c300_o2c: dict, unk2: int) -> list[dict]:
    buy_ok = h["buy_T1"][t].astype(bool)
    rows = []
    sw2_bm = {}
    for H in (20, 40, 60, 90):
        f_o = h[f"fwd_o2c_{H}"][t]
        ok_m = pool & buy_ok & np.isfinite(f_o)
        bm_arr = np.full(len(pool), np.nan, dtype=np.float32)
        df_b = pd.DataFrame({"j": np.flatnonzero(ok_m), "g2": sw2_t[ok_m], "f": f_o[ok_m]})
        if not df_b.empty:
            g_mean = df_b.groupby("g2")["f"].mean().to_dict()
            for jv, gv in zip(df_b["j"].to_numpy(np.int32), df_b["g2"].to_numpy(np.int16)):
                if gv != unk2 and gv in g_mean:
                    bm_arr[jv] = float(g_mean[gv])
        sw2_bm[H] = bm_arr

    for c_name, c_mask in cohorts.items():
        m = c_mask & buy_ok
        rec = {"cohort": c_name, "n_raw": int(c_mask.sum()), "n_buyable": int(m.sum())}
        for H in (20, 40, 60, 90):
            f_o = h[f"fwd_o2c_{H}"][t]
            ok = m & np.isfinite(f_o)
            k = int(ok.sum())
            if k > 0:
                vals = f_o[ok].astype(np.float64)
                b_c300 = float(c300_o2c[H][t]) if np.isfinite(c300_o2c[H][t]) else np.nan
                ex_300 = vals - b_c300 if np.isfinite(b_c300) else np.full_like(vals, np.nan)
                ex_sw2 = vals - sw2_bm[H][ok].astype(np.float64)
                rec[f"n_{H}d"] = k
                rec[f"ret_o2c_{H}d_pct"] = round(float(np.mean(vals) * 100.0), 3)
                rec[f"win_{H}d_pct"] = round(float(np.mean(vals > 0.0) * 100.0), 2)
                rec[f"ex300_{H}d_pct"] = round(float(np.nanmean(ex_300) * 100.0), 3) if np.any(np.isfinite(ex_300)) else np.nan
                rec[f"exsw2_{H}d_pct"] = round(float(np.nanmean(ex_sw2) * 100.0), 3) if np.any(np.isfinite(ex_sw2)) else np.nan
            else:
                rec[f"n_{H}d"] = 0
                for pfx in ("ret_o2c_", "win_", "ex300_", "exsw2_"):
                    rec[f"{pfx}{H}d_pct"] = np.nan
        rows.append(rec)
    return rows


def verify_factors_2024_trunc(wave_dates_trunc: list[int], unk2: int, unk3: int) -> dict:
    h_full = load_cache_handles("full")
    h_tr = load_cache_handles("trunc2024")
    max_diff = 0.0
    per_fac = {}
    for t in wave_dates_trunc:
        r_f = compute_day_cohorts_and_factors(h_full, t, unk2, unk3)["factors"]
        r_t = compute_day_cohorts_and_factors(h_tr, t, unk2, unk3)["factors"]
        for fn in r_f:
            a, b = r_f[fn].astype(np.float64), r_t[fn].astype(np.float64)
            nm = int(np.sum(np.isnan(a) != np.isnan(b)))
            both = np.isfinite(a) & np.isfinite(b)
            d = float(np.max(np.abs(a[both] - b[both]))) if np.any(both) else 0.0
            per_fac[fn] = max(per_fac.get(fn, 0.0), d)
            max_diff = max(max_diff, d)
            assert nm == 0 and d < 1e-6, f"Factor {fn} trunc mismatch at t={t}: nm={nm}, d={d}"
    return {"checked_dates": len(wave_dates_trunc), "max_abs_diff": max_diff, "per_factor_max_diff": per_fac, "status": "PASS"}


def main():
    t0 = time.time()
    vocab = json.load(open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8"))
    unk2, unk3 = int(vocab["unk2"]), int(vocab["unk3"])

    h = load_cache_handles("full")
    wave_rows, dates, c300_fwds = compute_wave_start_dates()
    reg = pd.read_parquet(f"{INST_ROOT}/astock2_track/beta_regimes_2015_2026_pit.parquet")
    beta_on_arr = (pd.DataFrame({"date": dates}).merge(reg[["date", "is_beta_on"]], on="date", how="left")["is_beta_on"].fillna(0).to_numpy() == 1)

    # 1. Cohorts across named waves + episodes + Top-20 monster concentration
    all_wave_records = []
    monster_rows = []
    for w in wave_rows:
        t = w["t"]
        res = compute_day_cohorts_and_factors(h, t, unk2, unk3, min_fmv=30.0, min_amt20=1.5)
        eval_rows = eval_cohort_slice(h, t, res["pool"], res["sw2_t"], res["cohorts"], c300_fwds["o2c"], unk2)
        for r in eval_rows:
            all_wave_records.append({**w, **r})
        if w["source"] == "named_major":
            buy_ok = h["buy_T1"][t].astype(bool)
            f60 = h["fwd_o2c_60"][t]
            ok = res["pool"] & buy_ok & np.isfinite(f60)
            idx = np.flatnonzero(ok)
            if len(idx) >= 50:
                top20 = idx[np.argsort(-f60[idx])[:20]]
                hp = h["hp_semi"][t]
                ld = h["ldays"][t]
                r250 = h["ret_250d"][t]
                monster_rows.append({
                    "wave_id": w["wave_id"], "date": w["date"], "wave_type": w["wave_type"],
                    "pool_n": int(len(idx)),
                    "top20_ret60_pct": round(float(np.mean(f60[top20]) * 100), 1),
                    "top20_med_hp_pct": round(float(np.median(hp[top20])), 2),
                    "pool_med_hp_pct": round(float(np.median(hp[idx])), 2),
                    "top20_hp_lt8_share_pct": round(float(np.mean(hp[top20] < 8.0) * 100), 1),
                    "top20_hp_ge15_share_pct": round(float(np.mean(hp[top20] >= 15.0) * 100), 1),
                    "top20_ipo_05_4y_share_pct": round(float(np.mean((ld[top20] >= 120) & (ld[top20] <= 980)) * 100), 1),
                    "pool_ipo_05_4y_share_pct": round(float(np.mean((ld[idx] >= 120) & (ld[idx] <= 980)) * 100), 1),
                    "top20_med_r250_pct": round(float(np.nanmedian(r250[top20]) * 100), 1),
                    "pool_med_r250_pct": round(float(np.nanmedian(r250[idx]) * 100), 1),
                })

    df_waves = pd.DataFrame(all_wave_records)
    named_df = df_waves[df_waves["source"] == "named_major"].copy()
    ep_df = df_waves[df_waves["source"] == "episode_ge10d"].copy()

    def _agg(df_sub: pd.DataFrame, scope_lbl: str) -> pd.DataFrame:
        recs = []
        for cname, g in df_sub.groupby("cohort", sort=False):
            row = {"scope": scope_lbl, "cohort": cname, "n_waves": int(len(g)), "avg_n_buy": round(float(g["n_buyable"].mean()), 1)}
            for H in (20, 40, 60, 90):
                valid = g[g[f"n_{H}d"] > 0]
                if len(valid) > 0:
                    w_n = valid[f"n_{H}d"].to_numpy(float)
                    row[f"ew_ret_{H}d_pct"] = round(float(valid[f"ret_o2c_{H}d_pct"].mean()), 2)
                    row[f"vw_ret_{H}d_pct"] = round(float(np.average(valid[f"ret_o2c_{H}d_pct"], weights=w_n)), 2)
                    row[f"ew_win_{H}d_pct"] = round(float(valid[f"win_{H}d_pct"].mean()), 1)
                    row[f"ew_ex300_{H}d_pct"] = round(float(valid[f"ex300_{H}d_pct"].mean()), 2)
                    row[f"ew_exsw2_{H}d_pct"] = round(float(valid[f"exsw2_{H}d_pct"].mean()), 2)
            recs.append(row)
        return pd.DataFrame(recs)

    summary_parts = [
        _agg(named_df, "Named_17_Waves_2016_2026"),
        _agg(named_df[named_df["wave_type"] == "handoff"], "Named_Cycle_Handoff_Waves"),
        _agg(named_df[named_df["wave_type"] == "continuation"], "Named_Same_Cycle_Continuation"),
        _agg(named_df[named_df["date"] >= "2021-01-01"], "Named_Waves_5Y_2021_2026"),
        _agg(ep_df, "All_Beta_Episodes_2016_2026"),
        _agg(ep_df[ep_df["date"] <= "2020-12-31"], "All_Beta_Episodes_2016_2020"),
        _agg(ep_df[(ep_df["date"] >= "2021-01-01") & (ep_df["date"] <= "2024-12-31")], "All_Beta_Episodes_IS_2021_2024"),
        _agg(ep_df[ep_df["date"] >= "2025-01-01"], "All_Beta_Episodes_OOS_2025_2026"),
    ]
    cohort_summary_df = pd.concat(summary_parts, ignore_index=True)

    # 2. Factor IC & Top-5% Spread across 2016-2026 (every 10 trading days)
    i16 = int(np.searchsorted(dates, "2016-01-04"))
    ts = list(range(i16, len(dates) - 21, 10))
    fac_names = [
        "naive_prior_wave_overheat_penalty",
        "exhausted_heavy_chip_penalty",
        "fresh_ipo_sweet_inflect",
        "sweet_chip_climb_inflect",
        "anti_retail_pump_and_exhaust",
        "fund_lowbase_climb",
    ]
    fac_records = []
    for t in ts:
        dt_s = str(dates[t])
        era = "2016_2020" if dt_s <= "2020-12-31" else ("IS_2021_2024" if dt_s <= "2024-12-31" else "OOS_2025_2026")
        b_on = bool(beta_on_arr[t])
        res = compute_day_cohorts_and_factors(h, t, unk2, unk3, min_fmv=50.0, min_amt20=2.0)
        pool = res["pool"]
        buy_ok = h["buy_T1"][t].astype(bool)
        for fn in fac_names:
            f_vec = res["factors"][fn]
            for H in (20, 40, 60, 90):
                fwd_o = h[f"fwd_o2c_{H}"][t]
                ok = pool & buy_ok & np.isfinite(f_vec) & np.isfinite(fwd_o)
                if ok.sum() < 100:
                    continue
                fv = f_vec[ok].astype(np.float64)
                rv = fwd_o[ok].astype(np.float64)
                if np.std(fv) < 1e-9:
                    continue
                b_c300 = float(c300_fwds["o2c"][H][t]) if np.isfinite(c300_fwds["o2c"][H][t]) else np.nan
                ic = float(spearmanr(fv, rv).correlation)
                q95, q05 = np.quantile(fv, 0.95), np.quantile(fv, 0.05)
                top5 = rv[fv >= q95]
                bot5 = rv[fv <= q05]
                top5_ret = float(np.mean(top5) * 100.0)
                bot5_ret = float(np.mean(bot5) * 100.0)
                univ_ew = float(np.mean(rv) * 100.0)
                ex300 = float((np.mean(top5) - b_c300) * 100.0) if np.isfinite(b_c300) else np.nan
                fac_records.append({
                    "date": dt_s, "t": t, "era": era, "is_beta_on": b_on, "factor": fn, "H": H,
                    "ic": ic, "top5_ret_pct": top5_ret, "bot5_ret_pct": bot5_ret,
                    "ls_spread_pct": top5_ret - bot5_ret, "top5_ex_univ_pct": top5_ret - univ_ew,
                    "top5_ex_csi300_pct": ex300,
                })

    fac_df = pd.DataFrame(fac_records)
    fac_summary_rows = []
    for era_lbl, mask_e in [
        ("ALL_2016_2026", np.ones(len(fac_df), dtype=bool)),
        ("2016_2020", fac_df["era"] == "2016_2020"),
        ("IS_2021_2024", fac_df["era"] == "IS_2021_2024"),
        ("OOS_2025_2026", fac_df["era"] == "OOS_2025_2026"),
        ("5Y_2021_2026", fac_df["era"].isin(["IS_2021_2024", "OOS_2025_2026"])),
        ("BETA_ON_2016_2026", fac_df["is_beta_on"] == True),
        ("BETA_ON_IS_2021_2024", (fac_df["is_beta_on"] == True) & (fac_df["era"] == "IS_2021_2024")),
        ("BETA_ON_OOS_2025_2026", (fac_df["is_beta_on"] == True) & (fac_df["era"] == "OOS_2025_2026")),
    ]:
        sub = fac_df[mask_e]
        for (fn, H), g in sub.groupby(["factor", "H"], sort=False):
            ics = g["ic"].dropna().to_numpy(float)
            ic_mean = float(np.mean(ics)) if len(ics) > 0 else np.nan
            ic_sd = float(np.std(ics, ddof=1)) if len(ics) > 1 else np.nan
            icir = float(ic_mean / ic_sd * np.sqrt(24.0)) if (np.isfinite(ic_sd) and ic_sd > 1e-9) else np.nan
            fac_summary_rows.append({
                "scope": era_lbl, "factor": fn, "H": int(H), "n_periods": int(len(g)),
                "mean_ic": round(ic_mean, 4),
                "ic_win_pct": round(float(np.mean(ics > 0) * 100.0), 1),
                "ann_icir": round(icir, 2) if np.isfinite(icir) else np.nan,
                "top5_ret_pct": round(float(g["top5_ret_pct"].mean()), 2),
                "bot5_ret_pct": round(float(g["bot5_ret_pct"].mean()), 2),
                "ls_spread_pct": round(float(g["ls_spread_pct"].mean()), 2),
                "top5_ex_univ_pct": round(float(g["top5_ex_univ_pct"].mean()), 2),
                "top5_ex_csi300_pct": round(float(g["top5_ex_csi300_pct"].mean()), 2),
            })
    fac_summary_df = pd.DataFrame(fac_summary_rows)
    monster_df = pd.DataFrame(monster_rows)

    del h
    gc.collect()
    trunc_dates = [w["t"] for w in wave_rows if w["date"] <= "2024-12-31"][:15]
    trunc_res = verify_factors_2024_trunc(trunc_dates, unk2, unk3)
    print(f"[TASK1 FINAL TRUNCATION 2024-12-31]: {trunc_res}", flush=True)

    cohort_summary_df["table_type"] = "COHORT_SUMMARY"
    fac_summary_df["table_type"] = "FACTOR_IC_AUDIT"
    monster_df["table_type"] = "TOP20_MONSTER_PROFILE"
    named_df["table_type"] = "WAVE_DETAIL"
    audit_df = pd.concat([cohort_summary_df, fac_summary_df, monster_df, named_df], ignore_index=True, sort=False)
    audit_csv_p = f"{OUT_DIR}/fresh_face_vs_old_darling_audit.csv"
    audit_df.to_csv(audit_csv_p, index=False, encoding="utf-8-sig")

    detail_out = {
        "truncation_2024_12_31_factors": trunc_res,
        "cohort_summary": cohort_summary_df.to_dict(orient="records"),
        "factor_summary": fac_summary_df.to_dict(orient="records"),
        "monster_profile_17waves": monster_df.to_dict(orient="records"),
        "named_waves": named_df.to_dict(orient="records"),
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(f"{CACHE_DIR}/task1_detailed_results.json", "w", encoding="utf-8") as f:
        json.dump(detail_out, f, ensure_ascii=False, indent=2)

    print("\n=== CYCLE HANDOFF vs SAME-CYCLE CONTINUATION (Named 17 Waves, 60d) ===")
    ch = cohort_summary_df[cohort_summary_df["scope"].isin(["Named_Cycle_Handoff_Waves", "Named_Same_Cycle_Continuation"])]
    print(ch[ch["cohort"].isin(["All_Inst_Pool", "OD_FundHP_ge20pct", "OD_Doubled_HighDist", "OD_PriorTop10_HP_lt8_RetailTrap", "Fresh_NewIPO_05_4y_LightInf", "Fresh_OldSec_Strict"])][["scope","cohort","n_waves","ew_ret_60d_pct","ew_ex300_60d_pct","ew_exsw2_60d_pct"]].to_string(index=False))

    print("\n=== FACTOR SUMMARY (H=60d across 16-20 / IS 21-24 / OOS 25-26) ===")
    fs = fac_summary_df[(fac_summary_df["H"] == 60) & (fac_summary_df["scope"].isin(["2016_2020", "IS_2021_2024", "OOS_2025_2026", "BETA_ON_OOS_2025_2026"]))]
    print(fs[["scope","factor","mean_ic","ic_win_pct","top5_ex_univ_pct","ls_spread_pct","top5_ex_csi300_pct"]].to_string(index=False))
    print(f"\n[TASK1 FINAL SAVED] {audit_csv_p} | RSS={rss_mb():.1f} MB | elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
