#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w3a_monday_scorer.py
Generates Monday 2026-11-30 live open-execution scoring table (`w3a_monday_20261130_scores.csv`)
based on strictly PIT data as of Friday 2026-11-27 close:
  - Hard pool: amt20 >= 2.0 亿, float_mv >= 25.0 亿, non-BJ, non-ST, non-U/W, non-ZT, list_days >= 60
  - Computes W2C Top 40 orthogonal signals up to 2026-11-27 (broker coverage/cold-start,
    EPS rev, KPL first-add + MAINOP >= 30%, SW2 ind-rep & inst-lead)
  - Cross-checks 2026-11-26 W2C cached steel factor scores & Wave 6 hold/exit flags
  - Evaluates which Policy Bottom Triggers fired on 2026-11-27 close.
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.dont_write_bytecode = True
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
MON_DIR = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130"
PM_PARQ = SIM / "backtests_astock/inst_beta_v3_pm_reflection_20261127/top50_pm_quarterly_consensus_2016_2026.parquet"
S1_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
W1B_PARQ = S1_DIR / "w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
W2C_TOP40 = S1_DIR / "w2c_200_broker_concept_factors/_cache/w2c_top40_factors"
W3A_DIR = S1_DIR / "w3a_w2c_synergy_portfolio"

KPL_EXCLUDE_RE = re.compile(
    r"昨日|连板|涨停|跌停|新股|次新|ST板块|首板|反包|公告|回购|预增|高送转|分红|除权|复牌|退市|B股|沪股通|深股通|融资融券|微盘|其他"
)
TOP_BROKERS = {
    "中信证券", "中金公司", "华泰证券", "广发证券", "国泰君安", "海通证券",
    "招商证券", "申万宏源", "兴业证券", "长江证券", "东吴证券", "民生证券",
    "国信证券", "中信建投", "浙商证券", "天风证券", "开源证券", "国金证券",
}


def check_triggers_20261127() -> dict[str, bool]:
    w1b = pd.read_parquet(W1B_PARQ).sort_values("date").reset_index(drop=True)
    p = w1b.tail(15).copy()
    dd60 = p["bench_dd_60d"].fillna(0.0).to_numpy()
    dd60_m5 = p["w1b_bench_dd60_min5d"].fillna(0.0).to_numpy()
    dd60_m10 = p["bench_dd_60d"].fillna(0.0).rolling(10, min_periods=1).min().to_numpy()
    amtr20 = p["w1b_amt_ratio20"].fillna(1.0).to_numpy()
    amtj1 = p["w1b_amt_jump1d"].fillna(1.0).to_numpy()
    etf_s = p["etf_max_spike"].fillna(1.0).to_numpy()
    cl10 = p["pos_cluster_causal_10d"].fillna(0.0).to_numpy()
    hr5 = p["llm_is_hard_action_rescue_5d"].fillna(0.0).to_numpy()
    rwt10 = p["llm_rescue_wt_10d"].fillna(0.0).to_numpy()
    sm10 = p["llm_is_state_min_rescue_10d"].fillna(0.0).to_numpy()
    me_rw5 = p["me_t_rescue_weight_5d"].fillna(0.0).to_numpy()
    v3_e = p["v3_score_eod"].fillna(0.0).to_numpy()
    v3_l = p["v3_score_live"].fillna(0.0).to_numpy()
    v3_m5 = p["w1b_v3_max5_eod_or_live"].fillna(0.0).to_numpy()
    v3_m10 = p["w1b_v3_max10_eod_or_live"].fillna(0.0).to_numpy()
    v3_max8 = pd.Series(np.maximum(v3_l, v3_e)).rolling(8, min_periods=1).max().to_numpy()
    up_r = p["up_ratio"].fillna(0.5).to_numpy()
    pma20_m5 = p["w1b_pct_ma20_min5d"].fillna(0.5).to_numpy()
    dt_p5 = p["w1b_dt_prev5max"].fillna(0.0).to_numpy()
    c3 = p["csi300_cc_ret"].fillna(0.0).to_numpy()
    chx = p["chinext_cc_ret"].fillna(0.0).to_numpy()
    star = p["star50_cc_ret"].fillna(0.0).to_numpy()

    i = -1
    return {
        "date": str(p["date"].iloc[i]),
        "up_ratio_pct": round(float(up_r[i]) * 100.0, 2),
        "amt_ratio20": round(float(amtr20[i]), 3),
        "bench_dd60_pct": round(float(dd60[i]) * 100.0, 2),
        "v3_eod": float(v3_e[i]),
        "v3_live": float(v3_l[i]),
        "v3_max5": float(v3_m5[i]),
        "F6_01": bool((dd60[i] <= -0.08) and (amtr20[i] >= 1.20) and (cl10[i] >= 2)),
        "F6_16": bool((dd60_m5[i] <= -0.08) and (amtr20[i] >= 1.20) and (cl10[i] >= 2) and ((hr5[i] >= 1) or (v3_m5[i] >= 65))),
        "V3Pol_Combo": bool((v3_max8[i] >= 60.0) and ((me_rw5[i] >= 15.0) or (cl10[i] >= 2) or (rwt10[i] >= 20.0)) and ((dd60_m5[i] <= -0.06) or (pma20_m5[i] <= 0.22)) and ((amtr20[i] >= 1.15) or (amtj1[i] >= 1.25)) and (up_r[i] >= 0.72)),
        "F7_20": bool((((v3_m10[i] >= 60) and (sm10[i] >= 1)) or (rwt10[i] >= 28) or ((v3_m5[i] >= 75) and (cl10[i] >= 1))) and ((dd60[i] <= -0.08) or (pma20_m5[i] <= 0.16) or (dt_p5[i] >= 50)) and ((amtr20[i] >= 1.20) or (amtj1[i] >= 1.30)) and (up_r[i] >= 0.70)),
        "GT10": bool((v3_max8[i] >= 60.0) and (dd60_m10[i] <= -0.04) and ((amtr20[i] >= 1.15) or (amtj1[i] >= 1.35) or (etf_s[i] >= 2.0)) and (up_r[i] >= 0.83) and ((c3[i] >= 0.025) or (chx[i] >= 0.035) or (star[i] >= 0.035))),
        "S1_EOD_ge60": bool(v3_e[i] >= 60.0),
    }


def _rk_pct(arr: np.ndarray) -> np.ndarray:
    out = np.full(len(arr), 0.5, dtype=np.float64)
    ok = np.isfinite(arr)
    if np.sum(ok) >= 5:
        out[ok] = (rankdata(arr[ok], method="average") - 0.5) / float(np.sum(ok))
    return out


def build_monday_20261130_scores(top_champs: list[dict] | None = None, out_csv: Path | None = None) -> tuple[pd.DataFrame, dict]:
    trig_status = check_triggers_20261127()
    tf27 = pd.read_parquet(MON_DIR / "today_20261127_features.parquet")
    tf27["c6"] = tf27["c6"].astype(str).str.zfill(6)
    tf27["is_u_name"] = tf27["name"].astype(str).str.contains(r"-U|-W", regex=True)

    # Exact dd60, dd120, mr40 up to 2026-11-27 using W2B_RAW up to 2026-11-26 + ret_t0 on 11-27
    codes_w2b = np.array([str(c) for c in np.load(W2B_RAW / "codes.npy")], dtype="<U6")
    c6_to_j = {str(c): j for j, c in enumerate(codes_w2b)}
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    T_w2b = ac_mm.shape[0]

    ret27_j = np.zeros(len(codes_w2b), dtype=np.float64)
    for c6, rt in zip(tf27["c6"], tf27["ret_t0"]):
        j = c6_to_j.get(c6)
        if j is not None and pd.notna(rt):
            ret27_j[j] = float(rt)

    dd60_27 = np.full(len(codes_w2b), np.nan, dtype=np.float64)
    dd120_27 = np.full(len(codes_w2b), np.nan, dtype=np.float64)
    mr40_27 = np.full(len(codes_w2b), np.nan, dtype=np.float64)
    for c0 in range(0, len(codes_w2b), 1200):
        c1 = min(len(codes_w2b), c0 + 1200)
        ac_sub = pd.DataFrame(np.where(ht_mm[T_w2b - 270 :, c0:c1], ac_mm[T_w2b - 270 :, c0:c1], np.nan)).ffill().to_numpy(dtype=np.float64)
        px27 = ac_sub[-1] * (1.0 + ret27_j[c0:c1])
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            hi60_base = np.nanmax(ac_sub[-59:], axis=0)
            hi120_base = np.nanmax(ac_sub[-119:], axis=0)
            r40_s = ac_sub[40:] / np.maximum(ac_sub[:-40], 1e-6) - 1.0
            mr40_val = np.nanmax(r40_s[:-15], axis=0)
        hi60 = np.fmax(hi60_base, px27)
        hi120 = np.fmax(hi120_base, px27)
        dd60_27[c0:c1] = np.where(np.isfinite(px27) & np.isfinite(hi60) & (hi60 > 0), px27 / hi60 - 1.0, np.nan)
        dd120_27[c0:c1] = np.where(np.isfinite(px27) & np.isfinite(hi120) & (hi120 > 0), px27 / hi120 - 1.0, np.nan)
        mr40_27[c0:c1] = mr40_val

    # Filter hard live pool on 2026-11-27 (amt20 >= 2.0 亿!)
    tf27["dd60_t0"] = [float(dd60_27[c6_to_j[c]]) if c in c6_to_j else float(tf27.loc[i, "ret_20d_pre"] or 0.0) for i, c in enumerate(tf27["c6"])]
    tf27["dd120_t0"] = [float(dd120_27[c6_to_j[c]]) if c in c6_to_j else float(tf27.loc[i, "ret_60d_pre"] or 0.0) for i, c in enumerate(tf27["c6"])]
    tf27["mr40_t0"] = [float(mr40_27[c6_to_j[c]]) if c in c6_to_j else 0.0 for c in tf27["c6"]]

    pool = tf27[
        (tf27["is_bj"] == 0)
        & (tf27["is_st"] == 0)
        & (~tf27["is_u_name"])
        & (tf27["is_zt_t0"] == 0)
        & (tf27["float_mv_yi"] >= 25.0)
        & (tf27["amt20_pre_yi"] >= 2.0)
        & (tf27["list_days_t0"] >= 60)
    ].copy().reset_index(drop=True)

    # Reg-tox 90d & Preannounce negative veto <= 2026-11-27
    cutoff_d = "2026-11-27"
    d_90_ago = "2026-08-29"
    rt = pd.read_parquet(DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet", columns=["sec_code", "pub_datetime_cst", "title"])
    rt["d_only"] = rt["pub_datetime_cst"].astype(str).str[:10]
    rt = rt[(rt["d_only"] >= d_90_ago) & (rt["d_only"] <= cutoff_d)]
    rx_tox = re.compile(r"立案|监管|问询|关注函|处罚|警示|退市|违规|冻结|终止上市|风险提示")
    tox_set = set(rt[rt["title"].astype(str).str.contains(rx_tox, regex=True)]["sec_code"].astype(str).str.zfill(6))
    pool["reg_tox_90d"] = pool["c6"].isin(tox_set).astype(int)
    pool["preann_neg"] = pool["preann_type"].fillna("").isin(["预减", "首亏", "增亏", "续亏", "略减"]).astype(int)

    # Broker reports <= 2026-11-27 (exclude 头豹研究院)
    br = pd.read_parquet(
        DATA_DIR / "a_broker_reports_5y_pit.parquet",
        columns=["publish_date", "code", "title", "org_name", "org_code", "is_first_coverage", "rating_change_label", "eps_pred_y0"],
    )
    br["pdate"] = br["publish_date"].astype(str).str[:10]
    br = br[(br["pdate"] <= cutoff_d) & (br["org_name"].fillna("").astype(str).str.strip() != "头豹研究院")].copy()
    br["c6"] = br["code"].astype(str).str.zfill(6)
    br_60 = br[br["pdate"] >= "2026-09-01"].copy()
    br_pri = br[(br["pdate"] >= "2026-01-01") & (br["pdate"] < "2026-09-01")].copy()
    br_30 = br[br["pdate"] >= "2026-10-15"].copy()

    rx_miss = re.compile(r"(?:低于预期|不及预期|下调|承压|下滑|下降|亏损|减值)")
    rx_beat = re.compile(r"(?:超预期|上调|大幅增长|倍增|大增|扭亏|拐点|业绩高增|加速|放量|景气|创新高)")
    br_60["is_miss"] = br_60["title"].astype(str).str.contains(rx_miss, regex=True) | (br_60["rating_change_label"].astype(str) == "调低")
    br_60["is_top"] = br_60["org_name"].astype(str).isin(TOP_BROKERS)
    br_60["is_fc"] = br_60["is_first_coverage"].fillna(False).astype(bool)
    br_30["is_beat"] = br_30["title"].astype(str).str.contains(rx_beat, regex=True)

    g60 = br_60.groupby("c6").agg(
        br_cnt_60d=("pdate", "count"),
        br_uniq_60d=("org_name", "nunique"),
        br_fc_60d=("is_fc", "sum"),
        br_top_60d=("is_top", "sum"),
        br_miss_60d=("is_miss", "sum"),
        eps_now=("eps_pred_y0", "median"),
    )
    gpri = br_pri.groupby("c6").agg(br_pri_cnt=("pdate", "count"), eps_pri=("eps_pred_y0", "median"))
    g30 = br_30.groupby("c6").agg(br_cnt_30d=("pdate", "count"), br_beat_30d=("is_beat", "sum"))

    pool = pool.merge(g60, on="c6", how="left").merge(gpri, on="c6", how="left").merge(g30, on="c6", how="left")
    for col in ("br_cnt_60d", "br_uniq_60d", "br_fc_60d", "br_top_60d", "br_miss_60d", "br_pri_cnt", "br_cnt_30d", "br_beat_30d"):
        pool[col] = pool[col].fillna(0).astype(int)
    pool["cold_breakout"] = ((pool["br_pri_cnt"] <= 1) & (pool["br_uniq_60d"] >= 2)).astype(int)
    pool["eps_rev60"] = np.where(
        pool["eps_now"].notna() & pool["eps_pri"].notna() & (pool["eps_pri"] > 0.03),
        pool["eps_now"] / np.maximum(pool["eps_pri"], 0.03) - 1.0,
        np.nan,
    )

    # KPL Concepts & MAINOP <= 2026-11-27
    cb = pd.read_parquet(
        DATA_DIR / "a_concept_business_pit.parquet",
        columns=["record_type", "pit_avail_date", "report_date", "code", "item_name", "revenue_pct", "mainop_type", "notice_date_imputed"],
    )
    cb["pdate"] = cb["pit_avail_date"].astype(str).str[:10]
    cb = cb[cb["pdate"] <= cutoff_d].copy()
    cb["c6"] = cb["code"].astype(str).str.zfill(6)

    kpl = cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"].copy()
    kpl["pname"] = kpl["item_name"].astype(str).str.strip()
    kpl = kpl[(kpl["pname"].str.len() >= 2) & (~kpl["pname"].str.contains(KPL_EXCLUDE_RE, regex=True))]
    kpl_cum = kpl.groupby("c6").size().rename("kpl_cum_cnt")
    kpl_60 = kpl[kpl["pdate"] >= "2026-09-01"].groupby("c6").size().rename("kpl_new_60d")
    ir_conc = cb[(cb["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT") & (cb["pdate"] >= "2026-09-01")].groupby("c6").size().rename("ir_new_conc_60d")

    mp = cb[(cb["record_type"] == "MAINOP_PRODUCT_PIT") & (cb["mainop_type"].astype(str) == "2") & (cb["notice_date_imputed"].fillna(0) == 0)].copy()
    mp["item_s"] = mp["item_name"].astype(str).str.strip()
    mp = mp[~mp["item_s"].isin(["其他", "其他业务", "其他(补充)", "补充", "其它", "分部间抵销", "合计", ""])]
    mp["rev_pct"] = pd.to_numeric(mp["revenue_pct"], errors="coerce")
    mp = mp.sort_values(["c6", "pdate", "report_date"])
    latest_mp = mp.groupby(["c6", "pdate", "report_date"], as_index=False)["rev_pct"].max().groupby("c6").tail(1).set_index("c6")["rev_pct"].rename("mainop_top1_pct")

    pool = pool.merge(kpl_cum, on="c6", how="left").merge(kpl_60, on="c6", how="left").merge(ir_conc, on="c6", how="left").merge(latest_mp, on="c6", how="left")
    pool["kpl_cum_cnt"] = pool["kpl_cum_cnt"].fillna(0).astype(int)
    pool["kpl_new_60d"] = pool["kpl_new_60d"].fillna(0).astype(int)
    pool["ir_new_conc_60d"] = pool["ir_new_conc_60d"].fillna(0).astype(int)
    pool["mainop_top1_pct"] = pool["mainop_top1_pct"].fillna(0.0)
    pool["kpl_core30_flag"] = ((pool["kpl_new_60d"] > 0) & (pool["kpl_cum_cnt"] <= 10) & (pool["mainop_top1_pct"] >= 0.30)).astype(int)

    # SW2 W0-3 Heat <= 2026-11-27 & Top50 PM Q3 <= 2026-11-27
    heat = pd.read_parquet(DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet")
    h27 = heat[(heat["trade_date"] == cutoff_d) & (heat["theme_layer"] == "SW2")][["theme_name", "inst_lead_minus_retail_lag_3layer_t1", "retail_lag_pct_rank"]].rename(columns={"theme_name": "sw2"})
    if h27.empty:
        last_hd = str(heat["trade_date"].max())
        h27 = heat[(heat["trade_date"] == last_hd) & (heat["theme_layer"] == "SW2")][["theme_name", "inst_lead_minus_retail_lag_3layer_t1", "retail_lag_pct_rank"]].rename(columns={"theme_name": "sw2"})
    pool = pool.merge(h27, on="sw2", how="left")
    pool["inst_lead3"] = pool["inst_lead_minus_retail_lag_3layer_t1"].fillna(0.0)
    pool["sw2_retail_pct"] = pool["retail_lag_pct_rank"].fillna(0.5)

    pm = pd.read_parquet(PM_PARQ)
    pm = pm[(pm["pool_type"] == "prev_year_top50_pit") & (pm["pit_avail_date"].astype(str).str[:10] <= cutoff_d)]
    last_av = pm["pit_avail_date"].max()
    pm_lat = pm[pm["pit_avail_date"] == last_av][["stock_code", "n_top_pm_hold", "sum_weight_chg_pp"]].rename(columns={"stock_code": "c6"})
    pm_lat["c6"] = pm_lat["c6"].astype(str).str.zfill(6)
    pool = pool.merge(pm_lat, on="c6", how="left")
    pool["pm_hold_26q3"] = pool["n_top_pm_hold"].fillna(0).astype(int)
    pool["pm_wt_chg_pp"] = pool["sum_weight_chg_pp"].fillna(0.0)

    # Attach 2026-11-26 W2C cached steel factor cross-check
    w2c_meta = json.loads((W2C_TOP40 / "_meta.json").read_text(encoding="utf-8"))
    t_1126 = len(w2c_meta["dates_ev"]) - 1
    c2j_w2c = {str(c): j for j, c in enumerate(w2c_meta["codes"])}
    w2c_j = np.array([c2j_w2c.get(c, -1) for c in pool["c6"]], dtype=np.int32)
    for fn in ("d1_cold_breakout_x_20cm", "d4_kpl_core30_x_dd60", "d3_br_lead_sw2_ret_x_dd60", "d5_pol_low_kpl_core_prod30", "d5_golden_master_composite"):
        arr = np.load(W2C_TOP40 / f"{fn}.npy", mmap_mode="r")[t_1126]
        pool[f"cache1126_{fn}"] = [round(float(arr[j]), 4) if (j >= 0 and np.isfinite(arr[j])) else np.nan for j in w2c_j]

    # Compute W3A Live Champion Composite Scores on 2026-11-27 Close!
    rk_dd60 = _rk_pct(-pool["dd60_t0"].to_numpy())
    rk_mr40 = _rk_pct(pool["mr40_t0"].to_numpy())
    rk_br30 = _rk_pct(pool["br_cnt_30d"].to_numpy())
    rk_brsw2 = _rk_pct(rk_br30 - pool["sw2_retail_pct"].to_numpy())
    rk_cold = _rk_pct((0.2 + 0.8 * pool["cold_breakout"].to_numpy()) * (0.4 + 0.6 * pool["is_20cm"].to_numpy()) * rk_dd60)
    rk_kplcore = _rk_pct(np.where(pool["kpl_core30_flag"].to_numpy() > 0, 1.0 + rk_dd60, rk_dd60 - 1.0))
    rk_fc = _rk_pct(pool["br_fc_60d"].to_numpy())
    rk_fcmr = _rk_pct(rk_fc * rk_mr40)
    rk_fcrev = _rk_pct(rk_fc * _rk_pct(pool["rev_yoy"].fillna(0.0).to_numpy()))
    rk_eps = _rk_pct(pool["eps_rev60"].fillna(0.0).to_numpy())

    not_coll = ((pool["roe"].fillna(-999) > -15.0) | (pool["ocf_to_ni"].fillna(0) > 0.0)) & (pool["rev_yoy"].fillna(0) > -35.0)
    clean_mask = (pool["reg_tox_90d"] == 0) & (pool["preann_neg"] == 0) & (pool["br_miss_60d"] == 0) & not_coll

    pool["w3a_clean_gate"] = clean_mask.astype(int)
    pool["w3a_20cm_oversold_gate"] = (clean_mask & (pool["is_20cm"] == 1) & ((pool["dd60_t0"] <= -0.18) | (pool["dd120_t0"] <= -0.25)) & (pool["ret_t0"] >= 0.04) & (pool["vol_spike_t0"] >= 1.15)).astype(int)
    pool["w3a_score_shield"] = np.where(
        pool["w3a_20cm_oversold_gate"] == 1,
        ((0.1 + rk_cold) * (0.1 + rk_brsw2) * (0.1 + rk_kplcore) * (0.1 + rk_fcrev)) ** 0.25 + 0.15 * rk_eps + 0.12 * np.clip(pool["inst_lead3"], -1.0, 2.0) + 0.10 * pool["kpl_core30_flag"],
        -1.0,
    ).round(4)
    pool["w3a_score_kpl_sniper"] = np.where(
        (pool["w3a_20cm_oversold_gate"] == 1) & ((pool["kpl_core30_flag"] == 1) | (pool["cold_breakout"] == 1) | (pool["br_cnt_60d"] >= 2) | (pool["ir_new_conc_60d"] >= 1)),
        ((0.1 + rk_cold) * (0.1 + rk_kplcore) * (0.1 + rk_brsw2)) ** (1.0 / 3.0) + 0.15 * rk_eps,
        -1.0,
    ).round(4)
    pool["w3a_score_burst_relay"] = np.where(
        clean_mask & (pool["is_20cm"] == 1) & ((pool["mr40_t0"] >= 0.25) | (pool["ret_t0"] >= 0.05)) & ((pool["dd60_t0"] <= -0.15) | (pool["dd120_t0"] <= -0.22)) & (pool["ret_t0"] >= 0.035),
        ((0.1 + rk_fcmr) * (0.1 + rk_brsw2) * (0.1 + rk_kplcore)) ** (1.0 / 3.0) + 0.15 * rk_eps + 0.15 * np.clip(pool["inst_lead3"], -0.5, 2.5),
        -1.0,
    ).round(4)
    pool["w3a_allboard_score"] = np.where(
        clean_mask & (pool["dd60_t0"] <= -0.12) & (pool["ret_t0"] >= 0.03) & (pool["vol_spike_t0"] >= 1.10),
        ((0.1 + rk_kplcore) * (0.1 + rk_cold) * (0.1 + rk_brsw2) * (0.1 + rk_fcrev)) ** 0.25 + 0.20 * pool["is_20cm"] + 0.15 * rk_eps,
        -1.0,
    ).round(4)

    pool["w3a_master_rank_score"] = np.maximum.reduce([
        pool["w3a_score_shield"].to_numpy(),
        pool["w3a_score_kpl_sniper"].to_numpy(),
        pool["w3a_score_burst_relay"].to_numpy(),
        0.92 * pool["w3a_allboard_score"].to_numpy(),
    ]).round(4)

    # Wave 6 Exit Risk / Hold Shield tag for existing positions
    pool["w6_pm_exit_risk"] = ((pool["pm_hold_26q3"] >= 1) & (pool["pm_wt_chg_pp"] < -1.0)).astype(int)
    pool["w6_hold_shield_ok"] = ((pool["turnover"].fillna(0) < 0.08) & (pool["inst_lead3"] > -0.5) & (pool["w6_pm_exit_risk"] == 0)).astype(int)

    cols_keep = [
        "c6", "name", "sw1", "sw2", "is_20cm", "close", "ret_t0", "amt20_pre_yi", "vol_spike_t0",
        "float_mv_yi", "dd60_t0", "dd120_t0", "mr40_t0", "br_cnt_60d", "br_fc_60d", "br_top_60d",
        "cold_breakout", "eps_rev60", "kpl_new_60d", "kpl_cum_cnt", "ir_new_conc_60d", "mainop_top1_pct",
        "kpl_core30_flag", "inst_lead3", "pm_hold_26q3", "pm_wt_chg_pp", "w6_hold_shield_ok",
        "w3a_20cm_oversold_gate", "w3a_score_shield", "w3a_score_kpl_sniper", "w3a_score_burst_relay",
        "w3a_allboard_score", "w3a_master_rank_score",
        "cache1126_d1_cold_breakout_x_20cm", "cache1126_d4_kpl_core30_x_dd60", "cache1126_d3_br_lead_sw2_ret_x_dd60",
    ]
    out_df = pool[pool["w3a_master_rank_score"] > 0].sort_values("w3a_master_rank_score", ascending=False)[cols_keep].head(80).reset_index(drop=True)
    out_df.insert(0, "rank", np.arange(1, len(out_df) + 1))
    for c_pct in ("ret_t0", "dd60_t0", "dd120_t0", "mr40_t0"):
        out_df[c_pct] = (out_df[c_pct] * 100.0).round(2)
    out_df["amt20_pre_yi"] = out_df["amt20_pre_yi"].round(2)
    out_df["vol_spike_t0"] = out_df["vol_spike_t0"].round(2)
    out_df["float_mv_yi"] = out_df["float_mv_yi"].round(1)
    out_df["inst_lead3"] = out_df["inst_lead3"].round(3)

    if out_csv is None:
        out_csv = W3A_DIR / "w3a_monday_20261130_scores.csv"
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out_df, trig_status


if __name__ == "__main__":
    df_m, tr_s = build_monday_20261130_scores()
    print("2026-11-27 Trigger Status:", json.dumps(tr_s, ensure_ascii=False))
    print(f"Monday 2026-11-30 Top 15 (total={len(df_m)}):")
    print(df_m[["rank", "c6", "name", "sw2", "is_20cm", "ret_t0", "amt20_pre_yi", "dd60_t0", "br_cnt_60d", "kpl_new_60d", "kpl_core30_flag", "w3a_score_shield", "w3a_score_kpl_sniper", "w3a_score_burst_relay"]].head(15).to_string(index=False))
