#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
p3_d5_hyp80.py
Domain 5 (`B5_Research_80_Hypotheses`, exact 80 factors `b5_S2_D1_01..b5_S2_D8_10`):
Encodes EVERY hypothesis in `s2_rotation_hypotheses_80.json` strictly PIT, preserving exact
`era_scope` (`10y_full` vs `2021_plus_only`), aligning negative-direction rules so higher = Long Top-K,
tilting macro/regime scalar rules across their target S2 cohorts so cross-sectional `std > 0`,
and writing `_b5_80_audit.json`.
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import gc
import json
import re
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa

from s2_w2b_common import (
    DATA_DIR,
    LHB_DIR,
    RD029_CACHE,
    RESEARCH_DIR,
    S2_W1B_DIR,
    TOP_INST_BROKERS,
    W2B_DIR,
    W2B_RAW,
    DiskArrayStore,
    FactorCollector,
    build_sw123_pit,
    check_mem,
    cs_rank_pct,
    lag_mat,
    load_raw_slice,
    map_pub_dt_to_idx,
    map_report_dt_to_idx,
    match_concept_to_products,
    rolling_max,
    rolling_mean,
    rolling_sum,
    sqlite_ro,
    stream_pit_parquet,
)

KPL_EXCL_RX = re.compile(
    r"昨日|连板|涨停|跌停|新股|次新|ST板块|首板|反包|公告|回购|预增|高送转|分红|除权|复牌|退市|B股|沪股通|深股通|融资融券|微盘|其他|超跌|业绩增长|中报增长|一季报增长|三季报增长"
)


def _norm_cohort(mat: np.ndarray, trad: np.ndarray) -> np.ndarray:
    """Helper returning cross-sectional centered percentile [-0.5..+0.5] fallback."""
    return cs_rank_pct(mat, trad) - 0.5


def build_domain5_hyp80(ctx: dict, collector: FactorCollector, ds: DiskArrayStore) -> None:
    t0 = time.time()
    print("[S2-W2B-P3] Building Domain 5 (B5_Research_80_Hypotheses, 80 factors)...", flush=True)

    M = int(ds.get("M"))
    ev_req = ds["ev_req"]
    ge21_pos = ds["ge21_pos"]
    idx_21_req = ds["idx_21_req"]
    dates_req = ds["dates_req"]
    trad_e = ds["trad_e"].copy()
    ht_e = ds["ht_e"].copy()
    listed_e = ds["listed_e"].copy()
    sw1_e = ds["sw1_e"].copy()
    sw2_e = ds["sw2_e"].copy()
    vocab = ds.get("vocab")
    ds._lru.clear()

    dates_ev = ctx["dates_ev"]
    i21_ev, T_ev, N = ctx["i21_ev"], ctx["T_ev"], ctx["N"]
    T_21 = T_ev - i21_ev
    M21 = len(ge21_pos)
    cutoff = ctx["cutoff"]
    c6_j = ctx["c6_to_j"]

    sw1_names, sw2_names = vocab["sw1"], vocab["sw2"]
    sw1_to_id = {nm: i for i, nm in enumerate(sw1_names)}
    sw2_to_id = {nm: i for i, nm in enumerate(sw2_names)}
    K2 = len(sw2_names)
    s2_m = np.where((sw2_e >= 0) & (sw2_e < K2), sw2_e, K2)

    tmt_ids = [sw1_to_id[x] for x in ("电子", "通信", "计算机", "传媒") if x in sw1_to_id]
    ph_ids = [sw1_to_id["医药生物"]] if "医药生物" in sw1_to_id else []
    cons_ids = [sw1_to_id[x] for x in ("食品饮料", "美容护理", "社会服务", "商贸零售") if x in sw1_to_id]
    div_ids = [sw1_to_id[x] for x in ("银行", "公用事业", "煤炭", "交通运输") if x in sw1_to_id]
    is_tmt = np.isin(sw1_e, tmt_ids).astype(np.float32)
    is_pharma = np.isin(sw1_e, ph_ids).astype(np.float32)
    is_cons = np.isin(sw1_e, cons_ids).astype(np.float32)
    is_div = np.isin(sw1_e, div_ids).astype(np.float32)

    hyp_raw = json.load(open(RESEARCH_DIR / "wave2_pm_and_s2s3/s2_rotation_hypotheses_80.json", encoding="utf-8"))
    hyp_map = {h["factor_id"]: h for h in hyp_raw["factors"]}
    audit: list[dict] = []

    def _emit_h(fid: str, mat_full: np.ndarray, era_scope: str, cs_note: str) -> None:
        h = hyp_map[fid]
        out = np.where(ht_e, mat_full, np.nan).astype(np.float32)
        if era_scope == "2021_plus_only":
            pre = np.ones(M, dtype=bool)
            pre[ge21_pos] = False
            if pre.any():
                out[pre] = np.nan
        name = f"b5_{fid}"
        collector.add(name, "B5_Research_80_Hypotheses", out, f"[{fid}] {h['name']} ({h['expected_direction']})", "continuous", era_scope)
        audit.append({
            "factor_id": fid,
            "factor": name,
            "domain": h["domain"],
            "name": h["name"],
            "expected_direction": h["expected_direction"],
            "era_scope": era_scope,
            "cs_mapping": cs_note,
        })

    def _emit_21(fid: str, mat21: np.ndarray | None, cs_note: str) -> None:
        full = np.full((M, N), np.nan, dtype=np.float32)
        if M21 > 0 and mat21 is not None:
            full[ge21_pos] = mat21.astype(np.float32)
        _emit_h(fid, full, "2021_plus_only", cs_note)

    def _d(k: str) -> np.ndarray:
        return ds[k]

    # Shared cross-sectional S2 cohort rankings (10y_full)
    in_sw2_r20 = _d("in_sw2_r20")
    rk_r20 = _d("rk_r20")
    rk_dd60 = _d("rk_dd60")
    rk_spk5 = _d("rk_spk5")
    sw2_amt_sh_e = _d("sw2_amt_sh_e")
    cohort_uni = (0.60 * np.nan_to_num(in_sw2_r20, nan=0.5) + 0.40 * np.nan_to_num(cs_rank_pct(sw2_amt_sh_e, trad_e), nan=0.5)).astype(np.float32)
    cohort_ph_pref = (is_pharma * (0.5 + 0.5 * rk_dd60) - 0.5 * is_tmt + 0.1 * rk_dd60).astype(np.float32)
    cohort_tmt_pref = (is_tmt * (0.5 + 0.5 * rk_dd60) - 0.5 * is_pharma + 0.1 * rk_dd60).astype(np.float32)
    ds._lru.clear()

    # =========================================================================
    # Load 10y_full macro/regime panels (EOD-T <= cutoff)
    # =========================================================================
    dmp = pd.read_parquet(
        RD029_CACHE / "daily_market_panel_2000_20261125.parquet",
        columns=["date", "tmt_info_close", "pharma_close", "baijiu_close", "cons_opt_close", "csi_div_close", "chinext_close", "semi_etf_close"],
    )
    dmp["ds"] = dmp["date"].astype(str).str.slice(0, 10)
    dmp = dmp[dmp["ds"] <= cutoff].sort_values("ds").reset_index(drop=True)
    for col, nm in [("tmt_info_close", "tmt"), ("pharma_close", "ph"), ("baijiu_close", "bj"), ("cons_opt_close", "co"), ("csi_div_close", "dv"), ("chinext_close", "cx"), ("semi_etf_close", "sm")]:
        s = pd.to_numeric(dmp[col], errors="coerce")
        dmp[f"{nm}_r5"] = s / s.shift(5) - 1.0
        dmp[f"{nm}_r10"] = s / s.shift(10) - 1.0
        dmp[f"{nm}_r20"] = s / s.shift(20) - 1.0
        dmp[f"{nm}_r60"] = s / s.shift(60) - 1.0
    dmp["tmt_ma20"] = pd.to_numeric(dmp["tmt_info_close"], errors="coerce").rolling(20, min_periods=10).mean()
    dmp["tmt_below_ma20"] = (pd.to_numeric(dmp["tmt_info_close"], errors="coerce") < dmp["tmt_ma20"]).astype(np.float32)

    brd = pd.read_parquet(RD029_CACHE / "breadth_daily_2005_20261125.parquet", columns=["date", "ew_cc_ret", "pct_above_ma20", "total_amount_stk_yi", "broken_rate"])
    brd["ds"] = brd["date"].astype(str).str.slice(0, 10)
    brd = brd[brd["ds"] <= cutoff].sort_values("ds").reset_index(drop=True)
    brd["ew_vol_20d"] = pd.to_numeric(brd["ew_cc_ret"], errors="coerce").rolling(20, min_periods=10).std()
    brd["amt_pct_250d"] = pd.to_numeric(brd["total_amount_stk_yi"], errors="coerce").rolling(250, min_periods=60).rank(pct=True)

    mac = pd.read_parquet(RD029_CACHE / "macro_pain_daily_2005_20261125.parquet", columns=["date", "cn_cpi_yoy"])
    mac["ds"] = mac["date"].astype(str).str.slice(0, 10)
    mac = mac[mac["ds"] <= cutoff].sort_values("ds").reset_index(drop=True)

    s2r = pd.read_parquet(
        S2_W1B_DIR / "s2_4state_regime_2016_2026_pit.parquet",
        columns=[
            "date", "pharma_antipolicy_z_t1", "pharma_antipolicy_veto_t1",
            "macro_stimulus_cons_10d_t1", "macro_stimulus_cons_flag_t1",
            "tmt_top20_ab20_chg5", "zt_broken_rate_t1", "tmt_ret20", "pharma_ret20",
        ],
    )
    s2r = s2r[s2r["date"] <= cutoff].copy()

    df_m = pd.DataFrame({"ds": dates_req})
    df_m = df_m.merge(dmp.drop(columns=["date"]), on="ds", how="left")
    df_m = df_m.merge(brd.drop(columns=["date"]), on="ds", how="left")
    df_m = df_m.merge(mac.drop(columns=["date"]), on="ds", how="left")
    df_m = df_m.merge(s2r, left_on="ds", right_on="date", how="left")
    del dmp, brd, mac, s2r

    # =========================================================================
    # Load 2021+ Regime Daily & SW2 Industry Heat (`2021_plus_only`)
    # =========================================================================
    if M21 > 0:
        d21_dates = dates_req[ge21_pos]
        rg21 = pd.read_parquet(DATA_DIR / "pit_flash_ir_regime_daily_2021_2026.parquet")
        rg21 = rg21[rg21["trade_date"] <= cutoff].sort_values("trade_date").reset_index(drop=True)
        for c in ("sw2_heat_hhi_5d", "sw2_heat_hhi_20d", "n_unique_top1_20d", "n_unique_top3_20d", "n_surging_themes_z15", "mkt_top1_surge_z"):
            rg21[f"{c}_s1"] = pd.to_numeric(rg21[c], errors="coerce").shift(1)
        rg21["ent_med250"] = pd.to_numeric(rg21["heat_entropy_20d_t1"], errors="coerce").rolling(250, min_periods=40).median()
        rm21 = pd.DataFrame({"trade_date": d21_dates}).merge(rg21, on="trade_date", how="left")
        del rg21

        # SW2 Industry Heat (both _t1 and shift(1) raw cols strictly on T_21 grid)
        ht_df = pd.read_parquet(
            DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet",
            columns=[
                "trade_date", "theme_layer", "theme_id", "flash_avail_flag", "ir_avail_flag", "retail_avail_flag",
                "retail_sources_active", "broker_report_avail_flag", "inst_lead_minus_retail_lag_t1",
                "early_inst_golden_flag_t1", "inst_lead_pct_rank", "retail_lag_pct_rank", "flash_x_ir_resonance_t1",
                "overnight_burst", "overnight_share", "overnight_cnt", "bmo_cnt", "ir_surge_z_60d_t1",
                "ir_share_surge_20v60", "ir_overnight_cnt", "mainline_20d_z120_t1", "heat_z_60d_t1",
                "surge_ratio_5d_vs_60d_t1", "top3_streak_days_t1", "top3_streak_20d_t1", "top5_days_in_20d",
                "surge_pct_rank_60d", "broker_report_share_z_60d_t1", "retail_lag_z_t1", "retail_sector_share",
                "sw2_ew_ret_5d",
            ],
        )
        ht_df = ht_df[(ht_df["trade_date"] <= cutoff) & (ht_df["theme_layer"] == "SW2")].copy()
        d21_i = {str(d): i for i, d in enumerate(dates_ev[i21_ev:])}
        ht_df["di"] = ht_df["trade_date"].map(d21_i).fillna(-1).astype(np.int32)
        ht_df["ki"] = ht_df["theme_id"].map(sw2_to_id).fillna(-1).astype(np.int32)
        ht_df = ht_df[(ht_df["di"] >= 0) & (ht_df["ki"] >= 0)]
        di_h = ht_df["di"].to_numpy(np.int32)
        ki_h = ht_df["ki"].to_numpy(np.int32)
        s2_21 = s2_m[ge21_pos]

        def _ht_tbl(col: str, s1: bool = False) -> np.ndarray:
            m = np.full((T_21, K2 + 1), np.nan, dtype=np.float32)
            m[di_h, ki_h] = pd.to_numeric(ht_df[col], errors="coerce").to_numpy(np.float32)
            if s1:
                m = lag_mat(m, 1)
            return m

        def _ht_21(col: str, s1: bool = False) -> np.ndarray:
            return _ht_tbl(col, s1=s1)[idx_21_req[:, None], s2_21]

        # D1 (2021+ regime rules)
        tr_t1 = rm21["text_regime_t1"].fillna("").astype(str)
        s_d1_01 = np.where((tr_t1 == "UNIPOLAR_MAINLINE") & (rm21["top1_share_20d_t1"] >= 0.11) & (rm21["top3_share_20d_t1"] >= 0.28), 1.0, np.where(tr_t1 == "COLD_DISPERSED", 0.0, -1.0)).astype(np.float32)[:, None]
        _emit_21("S2_D1_01", np.where(s_d1_01 >= 0, (0.5 + s_d1_01) * cohort_uni[ge21_pos], -(rk_r20[ge21_pos] - 0.5)), "UNIPOLAR_MAINLINE favors mainline cohort; negative flips off chase")

        s_d1_02 = ((rm21["sw2_heat_hhi_5d_s1"] / np.maximum(rm21["sw2_heat_hhi_20d_s1"], 1e-6)) * rm21["heat_hhi_20d_t1"]).fillna(0.0).to_numpy(np.float32)[:, None]
        _emit_21("S2_D1_02", np.clip(s_d1_02 * 25.0, 0.1, 3.0) * cohort_uni[ge21_pos], "SW2 heat HHI concentration ratio x mainline cohort")

        s_d1_03 = (0.5 * rm21["top3_jaccard_5d_t1"] + 0.5 * rm21["top3_jaccard_20d_t1"] + 0.25 * rm21["top3_20v120_jaccard_5d_t1"]).fillna(0.0).to_numpy(np.float32)[:, None]
        _emit_21("S2_D1_03", (0.3 + s_d1_03) * cohort_uni[ge21_pos], "Top3 theme Jaccard persistence x mainline cohort")

        g_d1_04 = ((rm21["leader_turnover_20d_t1"] >= 0.58) & (rm21["n_unique_top1_20d_s1"] >= 9) & (rm21["n_unique_top3_20d_s1"] >= 14)).to_numpy(np.float32)[:, None]
        _emit_21("S2_D1_04", -((0.2 + g_d1_04) * (rk_r20[ge21_pos] - 0.5)) + 0.2 * g_d1_04 * (rk_dd60[ge21_pos] - 0.5), "FastRot churn gate penalizes extended chasing (negative direction)")

        s_d1_07 = (rm21["heat_entropy_20d_t1"] / np.maximum(rm21["ent_med250"], 1e-4)).fillna(1.0).to_numpy(np.float32)[:, None]
        _emit_21("S2_D1_07", -(np.clip(s_d1_07, 0.5, 2.0) * (rk_r20[ge21_pos] - 0.5)), "Elevated theme heat entropy penalizes multi-week breakout chase")

        s_d1_08 = (rm21["top1_streak_days_t1"] * (0.5 + rm21["top1_20v120_streak_t1"] / 10.0) / np.maximum(rm21["leader_turnover_20d_t1"] * 10.0, 1.0)).fillna(0.0).to_numpy(np.float32)[:, None]
        _emit_21("S2_D1_08", np.clip(0.3 + s_d1_08, 0.2, 4.0) * cohort_uni[ge21_pos], "Empirical theme half-life decay x mainline cohort")

        g_d1_09 = ((rm21["n_surging_themes_z15_s1"] >= 9) & (rm21["mkt_top1_surge_z_s1"] < 2.2)).to_numpy(np.float32)[:, None]
        _emit_21("S2_D1_09", -((0.2 + g_d1_09) * (rk_r20[ge21_pos] - 0.5)), "Surging theme count dispersion gate penalizes chase")

        ap21 = df_m["amt_pct_250d"].to_numpy(np.float32)[ge21_pos]
        ab21 = df_m["pct_above_ma20"].to_numpy(np.float32)[ge21_pos]
        g_d1_10 = ((ap21 < 0.35) & (ab21 < 0.45) & (rm21["top3_jaccard_5d_t1"].fillna(1.0).to_numpy() == 0)).astype(np.float32)[:, None]
        _emit_21("S2_D1_10", -((0.2 + g_d1_10) * (rk_r20[ge21_pos] - 0.5)) + 0.15 * g_d1_10 * (rk_dd60[ge21_pos] - 0.5), "Shrinking turnover fast-rot tactical gate penalizes chase")

        # D2 (10 SW2 heat lead-vs-retail-lag hypotheses, 2021+)
        lmr_t1 = _ht_21("inst_lead_minus_retail_lag_t1")
        rlz_t1 = _ht_21("retail_lag_z_t1")
        ir_rk1 = _ht_21("inst_lead_pct_rank", s1=True)
        rr_rk1 = _ht_21("retail_lag_pct_rank", s1=True)
        fl_av1 = _ht_21("flash_avail_flag", s1=True)
        ir_av1 = _ht_21("ir_avail_flag", s1=True)
        ret_av = np.where((_ht_21("retail_avail_flag", s1=True) > 0.5), 1.0, 0.0)

        _emit_21("S2_D2_01", np.where(ret_av > 0.5, lmr_t1, np.nan), "inst_lead_minus_retail_lag_t1 directly")
        _emit_21("S2_D2_02", _ht_21("early_inst_golden_flag_t1") * (ir_rk1 - rr_rk1), "early_inst_golden_flag_t1 * (inst_rk_lag1 - retail_rk_lag1)")
        _emit_21("S2_D2_03", np.where((fl_av1 > 0.5) & (ir_av1 > 0.5), _ht_21("flash_x_ir_resonance_t1"), np.nan), "flash_x_ir_resonance_t1")

        ob_m = _ht_tbl("overnight_burst", s1=True); os_m = _ht_tbl("overnight_share", s1=True)
        ev_ov = np.nan_to_num(_ht_tbl("bmo_cnt", s1=True), 0.0) + np.nan_to_num(_ht_tbl("overnight_cnt", s1=True), 0.0)
        z_ov = (ev_ov - lag_mat(rolling_mean(ev_ov, 60, min_p=15), 1)) / np.maximum(lag_mat(rolling_mean(np.abs(ev_ov - rolling_mean(ev_ov, 60, min_p=15)), 60, min_p=15), 1), 0.5)
        _emit_21("S2_D2_04", (ob_m * os_m + 0.5 * z_ov)[idx_21_req[:, None], s2_21], "Overnight/BMO flash burst lead")
        del ob_m, os_m, ev_ov, z_ov

        _emit_21("S2_D2_05", 0.6 * _ht_21("ir_surge_z_60d_t1") + 0.4 * np.clip(_ht_21("ir_share_surge_20v60", s1=True) - 1.0, -2.0, 3.0) + 0.2 * (_ht_21("ir_overnight_cnt", s1=True) > 0).astype(np.float32), "IR surge Z60 + 20v60 share accel")
        _emit_21("S2_D2_06", 0.5 * _ht_21("mainline_20d_z120_t1") + 0.3 * _ht_21("heat_z_60d_t1") + 0.2 * np.log1p(np.maximum(_ht_21("surge_ratio_5d_vs_60d_t1") - 1.0, 0.0)), "De-drifted mainline 20d z120 impulse")
        _emit_21("S2_D2_07", _ht_21("top3_streak_days_t1") + 0.5 * _ht_21("top3_streak_20d_t1") + 0.25 * _ht_21("top5_days_in_20d", s1=True) * _ht_21("surge_pct_rank_60d", s1=True), "SW2 flash top3 streak momentum")
        _emit_21("S2_D2_08", np.where(_ht_21("broker_report_avail_flag", s1=True) > 0.5, _ht_21("broker_report_share_z_60d_t1"), _ht_21("ir_surge_z_60d_t1")) - np.nan_to_num(rlz_t1, 0.0), "Broker/survey lead z minus retail lag z")
        _emit_21("S2_D2_09", -((rlz_t1 >= 2.0) & (rr_rk1 >= 0.85) & (lmr_t1 < 0.0)).astype(np.float32), "Retail lag blowoff climax exit trigger (negative)")

        rl_tbl = _ht_tbl("retail_lag_z_t1")
        rs_tbl = _ht_tbl("retail_sector_share", s1=True)
        vel_tbl = (rl_tbl - lag_mat(rl_tbl, 5)) * (rs_tbl / np.maximum(rolling_mean(rs_tbl, 60, min_p=15), 1e-4))
        _emit_21("S2_D2_10", -np.where(ret_av > 0.5, vel_tbl[idx_21_req[:, None], s2_21], np.nan).astype(np.float32), "Retail crowding overheat velocity veto (negative)")
        hz60_21 = _ht_21("heat_z_60d_t1")
        hz_l5 = lag_mat(_ht_tbl("heat_z_60d_t1"), 5)[idx_21_req[:, None], s2_21]
        sr_5_60 = _ht_21("surge_ratio_5d_vs_60d_t1")
        t3_strk21 = _ht_21("top3_streak_20d_t1")
        gold21 = _ht_21("early_inst_golden_flag_t1")
        fl_ir21 = _ht_21("flash_x_ir_resonance_t1")
        del rm21, ht_df, rl_tbl, rs_tbl, vel_tbl, fl_av1, ir_av1, ret_av, ir_rk1, rr_rk1
        gc.collect()
    else:
        for fid in [f"S2_D1_{k:02d}" for k in (1, 2, 3, 4, 7, 8, 9, 10)] + [f"S2_D2_{k:02d}" for k in range(1, 11)]:
            _emit_21(fid, None, "pre-2021 NaN")

    # D1_05 & D1_06 (`10y_full` market microstructure regime gates)
    _emit_h("S2_D1_05", (0.5 + np.clip(_d("sw2_top2_5m60_v") * 20.0, -0.4, 2.0))[:, None] * cohort_uni, "10y_full", "Top2 SW2 turnover share concentration x mainline cohort")
    ew_v = np.maximum(df_m["ew_vol_20d"].to_numpy(np.float32), 0.003)
    disp_r = np.nan_to_num(_d("sw2_disp_10d_v") / ew_v, 1.0)[:, None]
    _emit_h("S2_D1_06", np.clip(disp_r, 0.2, 4.0) * cohort_uni, "10y_full", "Cross-SW2 10d return dispersion / ew_vol x mainline cohort")

    # =========================================================================
    # KPL incremental + LHB + Three Statements + IR/Notices + Broker (for D3, D4, D7, D8)
    # =========================================================================
    # Causal 10y_full 3-statements + valuation + preannounce
    ts_rd = _d("ts_rd_to_rev"); ts_capex = _d("ts_capex_to_rev"); ts_clyoy = _d("ts_contract_liab_yoy")
    ts_ocf = _d("ts_ocf_to_ni"); ts_ryoy = _d("ts_rev_yoy"); ts_gm = _d("ts_gross_margin")
    fmv_e = _d("fmv_e"); ps_pit_e = _d("ps_pit_e"); pe_pit_e = _d("pe_pit_e")
    fh_cnt = _d("fh_cnt"); fh_mv = _d("fh_mv"); fh_qoq = _d("fh_qoq"); mg_ratio5_e = _d("mg_ratio5_e")
    ds._lru.clear()

    # =========================================================================
    # D5 (`S2_D5_01..10`) — Mix of 10y_full (`01..05, 09`) and 2021+ (`06, 07, 08, 10`)
    # =========================================================================
    flag_r10 = _d("flag_r10_e"); flag_fmv = _d("flag_fmv_e"); flag_ps = _d("flag_ps_e")
    flag_r1 = _d("flag_r1_e"); flag_zt3 = _d("flag_zt3d_e"); flag_mg5 = _d("flag_mg5_e")
    r10_e = _d("r10_e"); r1_e = _d("r1_e"); spk1_e = _d("spk1_e")
    sw2_ew_r10 = _d("sw2_ew_r10_e"); sw2_ab20 = _d("sw2_ab20_e"); sw2_ab20_c5 = _d("sw2_ab20_chg5_e")
    ds._lru.clear()

    _emit_h("S2_D5_01", np.where(flag_r10 >= 0.15, flag_r10 - r10_e, 0.0).astype(np.float32), "10y_full", "Flagship >=15% 10d breakout minus stock 10d ret")
    mv_el = ((fmv_e >= 25.0) & (flag_fmv / np.maximum(fmv_e, 1e-3) >= 3.0) & (flag_fmv / np.maximum(fmv_e, 1e-3) <= 10.0)).astype(np.float32)
    _emit_h("S2_D5_02", mv_el, "10y_full", "Leader-to-follower 3x..10x MV elasticity & >=25yi")
    _emit_h("S2_D5_03", ((r10_e < sw2_ew_r10) & (spk1_e >= 1.80) & (r1_e > 0.0)).astype(np.float32), "10y_full", "Follower relative 10d lag + >=1.8x volume up breakout")
    _emit_h("S2_D5_04", np.where((sw2_ab20 >= 0.20) & (sw2_ab20 <= 0.55), sw2_ab20_c5, 0.0).astype(np.float32), "10y_full", "SW2 Wave-2 breadth 20%-55% slope")
    _emit_h("S2_D5_05", np.where((pe_pit_e > 0) & (flag_ps > 0), 1.0 - ps_pit_e / np.maximum(flag_ps, 1e-3), np.nan).astype(np.float32), "10y_full", "Subsector bottleneck PIT PS discount vs flagship")

    mg_spread = mg_ratio5_e - flag_mg5
    _emit_h("S2_D5_09", cs_rank_pct(mg_spread, trad_e) - 0.5, "10y_full", "Stock vs flagship 5d margin net-buy intensity")
    del flag_r10, flag_fmv, flag_ps, mg_spread
    gc.collect()

    # =========================================================================
    # D7 (`S2_D7_01..10`) — 10y_full parts (`01, 02, 04, 06, 07, 10`)
    # =========================================================================
    healthy_tape = _d("healthy_tape_e")
    pullback_e = _d("pullback_ma5_10_e")
    upper_wick = _d("upper_wick_e")
    ma10_brk2 = _d("ma10_brk2_e")
    sw2_ew_r5 = _d("sw2_ew_r5_e")
    vol20_e = _d("vol20_e")
    sw2_vmed = _d("sw2_vol20_med_e")
    is_20_e = _d("is_20_e")
    ds._lru.clear()

    _emit_h("S2_D7_01", healthy_tape, "10y_full", "Healthy bullish candle 2%-18% turnover ex one-word YZ")
    _emit_h("S2_D7_02", pullback_e, "10y_full", "First pullback to rising MA5/MA10 with shrinking vol")
    _emit_h("S2_D7_04", -((upper_wick >= 0.60) & (spk1_e >= 2.50)).astype(np.float32), "10y_full", "Upper shadow >=60% + >=2.5x vol distribution veto (negative)")
    _emit_h("S2_D7_06", -(((sw2_ew_r5 < -0.04) & (sw2_ab20_c5 <= -0.25)) | (flag_r1 <= -0.07)).astype(np.float32), "10y_full", "Sector failure breadth collapse or flagship -7% cut (negative)")
    _emit_h("S2_D7_07", -ma10_brk2, "10y_full", "2-day close below MA10 structural breakdown cut (negative)")
    _emit_h("S2_D7_10", ((1.0 + 0.4 * is_20_e) * np.clip(vol20_e / np.maximum(sw2_vmed, 0.005), 0.2, 4.0)).astype(np.float32), "10y_full", "20cm ChiNext/STAR elasticity scaler")
    del vol20_e, sw2_vmed, is_20_e, ma10_brk2, flag_r1, sw2_ab20, sw2_ab20_c5, sw2_ew_r10

    # =========================================================================
    # D6 (`S2_D6_01..10`) — 10y_full price/fund rules + 2021+ text gates
    # =========================================================================
    tmt_r60 = df_m["tmt_r60"].fillna(0.0).to_numpy(np.float32)
    tmt_r20 = df_m["tmt_r20"].fillna(0.0).to_numpy(np.float32)
    tmt_r10 = df_m["tmt_r10"].fillna(0.0).to_numpy(np.float32)
    tmt_r5 = df_m["tmt_r5"].fillna(0.0).to_numpy(np.float32)
    tmt_sh_p250 = np.nan_to_num(_d("sw1_tmt_sh_p250_v"), nan=0.5)
    tmt_sh_p60 = np.nan_to_num(_d("sw1_tmt_sh_p60_v"), nan=0.5)
    tmt_bma20 = df_m["tmt_below_ma20"].fillna(0.0).to_numpy(np.float32)
    ph_vs_bj5 = (df_m["ph_r5"] - df_m["bj_r5"]).fillna(0.0).to_numpy(np.float32)
    ph_co_amt5 = np.nan_to_num(_d("sw1_ph_cons_amt_s5_v"), nan=0.0)
    dv_vs_ph10 = (df_m["dv_r10"] - df_m["ph_r10"]).fillna(0.0).to_numpy(np.float32)
    ph_vs_tmt20 = (df_m["ph_r20"] - df_m["tmt_r20"]).fillna(0.0).to_numpy(np.float32)
    ab20_pct = df_m["pct_above_ma20"].fillna(0.5).to_numpy(np.float32)
    cpi_v = df_m["cn_cpi_yoy"].fillna(1.0).to_numpy(np.float32)
    ds._lru.clear()

    # Pharma fund underweight 5y pct (precomputed strictly on full daily T_ev!) & qoq diff (`10y_full`)
    ph_sh_f = np.nan_to_num(_d("sw1_ph_fund_pct_v"), nan=0.5)
    ph_fqoq = np.array([float(np.nanmean(fh_qoq[t, (listed_e[t]) & (is_pharma[t] > 0.5)])) if np.any(listed_e[t] & (is_pharma[t] > 0.5)) else 0.0 for t in range(M)], dtype=np.float32)
    co_fqoq = np.array([float(np.nanmean(fh_qoq[t, (listed_e[t]) & (is_cons[t] > 0.5)])) if np.any(listed_e[t] & (is_cons[t] > 0.5)) else 0.0 for t in range(M)], dtype=np.float32)

    g_def01 = ((tmt_r60 > 0.05) & (tmt_sh_p250 >= 0.80) & (tmt_r10 < -0.04) & (tmt_bma20 > 0.5)).astype(np.float32)[:, None]
    _emit_h("S2_D6_01", (0.1 + g_def01) * cohort_ph_pref, "10y_full", "Crowded tech early break trigger -> Pharma preference")

    g_def02 = ((ph_vs_bj5 > 0.01) & (ph_co_amt5 > 0.003)).astype(np.float32)[:, None]
    _emit_h("S2_D6_02", (0.1 + g_def02) * cohort_ph_pref, "10y_full", "Pharma vs Baijiu/Cons relative flow spread -> Pharma")

    g_def03 = ((ph_sh_f < 0.35) & (ph_fqoq > co_fqoq)).astype(np.float32)[:, None]
    _emit_h("S2_D6_03", (0.1 + g_def03) * cohort_ph_pref, "10y_full", "Pharma fund underweight 5y contrarian")

    g_def07 = ((dv_vs_ph10 > 0.04) & (ab20_pct < 0.25)).astype(np.float32)[:, None]
    _emit_h("S2_D6_07", -(g_def07 * is_pharma) + g_def07 * is_div + 0.05 * rk_dd60, "10y_full", "Systemic liquidity panic -> exit Pharma to CSI Div (negative for Pharma)")

    g_def08 = (tmt_r20 <= -0.08).astype(np.float32)[:, None]
    _emit_h("S2_D6_08", -(0.2 + g_def08) * is_pharma + g_def08 * is_tmt + 0.05 * rk_dd60, "10y_full", "Late-stage TMT -8% trap veto: penalize Pharma & favor TMT")

    g_def09 = ((tmt_r20 <= -0.08) & (ph_vs_tmt20 >= 0.04) & (tmt_sh_p60 < 0.30)).astype(np.float32)[:, None]
    _emit_h("S2_D6_09", (0.1 + g_def09) * cohort_tmt_pref, "10y_full", "Pharma excess peak + TMT selling exhaustion -> rotate back to Tech")

    del pe_pit_e, ps_pit_e, fh_cnt, fh_mv, fh_qoq, mg_ratio5_e, r10_e, sw2_amt_sh_e, in_sw2_r20, rk_r20
    gc.collect()
    # =========================================================================
    # 2021+ Causal KPL, LHB, MAINOP, IR, Notices, Broker, Flash (D3, D4, D5_06..10, D6_04..10, D7_03..09, D8)
    # =========================================================================
    if M21 == 0:
        fids_21 = (
            [f"S2_D3_{k:02d}" for k in range(1, 11)]
            + [f"S2_D4_{k:02d}" for k in range(1, 11)]
            + ["S2_D5_06", "S2_D5_07", "S2_D5_08", "S2_D5_10", "S2_D6_04", "S2_D6_05", "S2_D6_06", "S2_D6_10", "S2_D7_03", "S2_D7_05", "S2_D7_08", "S2_D7_09"]
            + [f"S2_D8_{k:02d}" for k in range(1, 11)]
        )
        for fid in fids_21:
            _emit_21(fid, None, "pre-2021 NaN")
    else:
        req_ev21 = ev_req[ge21_pos]
        trad_21 = trad_e[ge21_pos]
        ht_21 = ht_e[ge21_pos]
        fmv_21 = fmv_e[ge21_pos]
        rk_dd60_21 = rk_dd60[ge21_pos]
        rk_spk5_21 = rk_spk5[ge21_pos]
        spk1_21 = spk1_e[ge21_pos]
        amt_21 = _d("amt_e")[ge21_pos]
        r1_21 = r1_e[ge21_pos]
        sw1_21 = sw1_e[ge21_pos]
        sw2_21 = sw2_e[ge21_pos]
        s2_21 = s2_m[ge21_pos]
        is_ph21 = is_pharma[ge21_pos]; is_co21 = is_cons[ge21_pos]; is_tm21 = is_tmt[ge21_pos]
        ds._lru.clear()

        # 1) MAINOP_PRODUCT_PIT (product HHI, new split >=25% GM & >=50% YoY, 120d TTL)
        cb = pd.read_parquet(
            DATA_DIR / "a_concept_business_pit.parquet",
            columns=["record_type", "pit_avail_date", "report_date", "notice_date_imputed", "code", "item_name", "revenue_pct", "gross_margin", "mainop_type"],
        )
        pa.default_memory_pool().release_unused()
        cb["pdate"] = cb["pit_avail_date"].astype(str).str.slice(0, 10)
        cb = cb[cb["pdate"] <= cutoff].copy()
        cb["cj"] = cb["code"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
        cb = cb[cb["cj"] >= 0].copy()

        pad_m = max(0, i21_ev - 280); T_m = T_ev - pad_m; req_m = (i21_ev - pad_m) + idx_21_req
        mp = cb[(cb["record_type"] == "MAINOP_PRODUCT_PIT") & (cb["mainop_type"].astype(str) == "2") & (cb["notice_date_imputed"].fillna(0).astype(int) == 0)].copy()
        mp["ei"] = np.searchsorted(dates_ev, mp["pdate"].to_numpy("<U10"), side="right").astype(np.int32)
        mp = mp[mp["ei"] < T_ev].copy()
        mp["item_s"] = mp["item_name"].astype(str).str.strip()
        mp = mp[~mp["item_s"].str.contains(r"^(?:其他|其它|合计|小计|分部间抵销|补充|抵销)", regex=True)].copy()
        mp["rev_pct"] = pd.to_numeric(mp["revenue_pct"], errors="coerce")
        mp["gm"] = pd.to_numeric(mp["gross_margin"], errors="coerce")
        mp = mp.sort_values(["cj", "ei", "report_date", "item_s"]).reset_index(drop=True)

        mp_top2_hhi = np.full((T_m, N), np.nan, dtype=np.float32)
        mp_top1_pct = np.full((T_m, N), np.nan, dtype=np.float32)
        mp_top2_sh = np.full((T_m, N), np.nan, dtype=np.float32)
        mp_wgm_yoy = np.full((T_m, N), np.nan, dtype=np.float32)
        mp_new_split_d = np.zeros((T_m, N), dtype=np.float32)
        prod_tl: dict[int, list[tuple[int, list[tuple[str, float]]]]] = defaultdict(list)

        for cj, grp in mp.groupby("cj", sort=False):
            seen_sem: list[set[str]] = []
            hist_mmdd: dict[str, float] = {}
            for (ei, rpt), fg in grp.groupby(["ei", "report_date"], sort=True):
                ei_i = int(ei); mi = ei_i - pad_m; mmdd_s = str(rpt)[5:10]
                pcts = fg["rev_pct"].dropna().to_numpy(np.float64)
                sp = np.sort(np.clip(pcts / 100.0 if (len(pcts) and np.nanmax(pcts) > 1.5) else pcts, 0.0, 1.0))[::-1]
                gms = fg["gm"].to_numpy(np.float64)
                gms = np.where(np.abs(gms) > 2.0, gms / 100.0, gms)
                wgm = float(np.nanmean(gms)) if np.isfinite(gms).any() else np.nan
                prior_4 = set().union(*seen_sem[-4:]) if seen_sem else set()
                prods_here = []
                split_hit = 0.0
                for r in fg.itertuples(index=False):
                    rp_v = float(r.rev_pct) if pd.notna(r.rev_pct) else 0.0
                    rp_n = float(np.clip(rp_v / 100.0 if rp_v > 1.5 else rp_v, 0.0, 1.0))
                    gm_v = float(r.gm) if pd.notna(r.gm) else np.nan
                    if np.isfinite(gm_v) and abs(gm_v) > 2.0: gm_v /= 100.0
                    prods_here.append((r.item_s, rp_n))
                    if len(seen_sem) >= 2 and r.item_s not in prior_4 and (np.isfinite(gm_v) and gm_v >= 0.25) and rp_n >= 0.05:
                        split_hit = 1.0
                if mi >= 0:
                    if len(sp):
                        mp_top1_pct[mi, cj] = np.float32(sp[0])
                        mp_top2_sh[mi, cj] = np.float32(sp[:2].sum())
                        mp_top2_hhi[mi, cj] = np.float32(np.sum(sp[:2] ** 2))
                    if mmdd_s in hist_mmdd and np.isfinite(wgm) and np.isfinite(hist_mmdd[mmdd_s]):
                        mp_wgm_yoy[mi, cj] = np.float32(wgm - hist_mmdd[mmdd_s])
                    if split_hit > 0:
                        mp_new_split_d[mi, cj] = 1.0
                seen_sem.append({p for p, _ in prods_here})
                hist_mmdd[mmdd_s] = wgm
                prod_tl[int(cj)].append((ei_i, prods_here))
        del mp, cb
        for arr in (mp_top2_hhi, mp_top1_pct, mp_top2_sh, mp_wgm_yoy):
            for c0 in range(0, N, 400):
                c1 = min(N, c0 + 400)
                arr[:, c0:c1] = pd.DataFrame(arr[:, c0:c1]).ffill(limit=260).to_numpy(np.float32)
        hhi2_21 = mp_top2_hhi[req_m].copy(); del mp_top2_hhi
        top1_21 = mp_top1_pct[req_m].copy(); del mp_top1_pct
        top2_21 = mp_top2_sh[req_m].copy(); del mp_top2_sh
        wgmy_21 = mp_wgm_yoy[req_m].copy(); del mp_wgm_yoy
        new_split_21 = (rolling_max(mp_new_split_d, 120, min_p=1)[req_m] > 0.5).astype(np.float32)
        del mp_new_split_d
        gc.collect()

        # 2) Incremental KPL (`kpl_plates_2018_2026_merged.jsonl`) - strictly chronological!
        ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
        listed_ev_f = np.zeros((T_ev, N), dtype=bool)
        for c0 in range(0, N, 600):
            c1 = min(N, c0 + 600)
            listed_ev_f[:, c0:c1] = (np.cumsum(np.array(ht_mm[:ctx["t_end"], ctx["col_keep"][c0:c1]], dtype=bool).astype(np.int16), axis=0) > 0)[ctx["i16"]:]
        del ht_mm
        ht_ev_f = load_raw_slice(ctx, "has_trade", eval_only=True)
        ac_ev_f = np.where(ht_ev_f, load_raw_slice(ctx, "adj_close", eval_only=True), np.nan).astype(np.float32)
        del ht_ev_f
        for c0 in range(0, N, 500):
            c1 = min(N, c0 + 500)
            ac_ev_f[:, c0:c1] = pd.DataFrame(ac_ev_f[:, c0:c1]).ffill().to_numpy(np.float32)

        raw_plates_by_day: list[list[tuple[str, list[int]]]] = [[] for _ in range(T_ev)]
        with open(DATA_DIR / "kpl_plates_2018_2026_merged.jsonl", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                ds_r = str(rec.get("date", ""))[:10]
                if ds_r > cutoff:
                    continue
                ei = int(np.searchsorted(dates_ev, ds_r, side="right"))
                if ei >= T_ev:
                    continue
                for pl in rec.get("plates", []):
                    pnm = str(pl.get("plate", "")).strip()
                    if len(pnm) < 2 or KPL_EXCL_RX.search(pnm):
                        continue
                    all_c = []
                    for st_row in pl.get("stocks", []):
                        cj = c6_j.get(str(st_row[0]).zfill(6))
                        if cj is not None and listed_ev_f[ei, cj]:
                            all_c.append(cj)
                    if all_c:
                        raw_plates_by_day[ei].append((pnm, all_c))

        pad_k = max(0, i21_ev - 25); T_k = T_ev - pad_k; req_k = (i21_ev - pad_k) + idx_21_req
        req_pos_by_ei = {int(req_ev21[p]): p for p in range(M21)}

        last_seen_plate: dict[tuple[int, str], int] = {}
        last_inc_day = np.full(N, -9999, dtype=np.int32)
        active_plates_250: dict[int, dict[str, int]] = defaultdict(dict)
        prior_inc_ret: dict[int, list[tuple[int, float]]] = defaultdict(list)

        k_first_21 = np.zeros((M21, N), dtype=np.float32)
        k_since_21 = np.full((M21, N), 999.0, dtype=np.float32)
        k_cnt250_21 = np.zeros((M21, N), dtype=np.float32)
        k_fade_flag = np.zeros((T_k, N), dtype=np.float32)
        k_unmatch_flag = np.zeros((T_k, N), dtype=np.float32)
        k_cohort_share = np.zeros((T_k, N), dtype=np.float32)

        amt_ev_f = load_raw_slice(ctx, "amount", eval_only=True).astype(np.float32)
        for ei in range(T_ev):
            p_req = req_pos_by_ei.get(ei, -1)
            ki = ei - pad_k
            for pnm, all_c in raw_plates_by_day[ei]:
                new_c = []
                for cj in all_c:
                    prev_e = last_seen_plate.get((cj, pnm), -9999)
                    if ei - prev_e >= 250:
                        new_c.append(cj)
                    last_seen_plate[(cj, pnm)] = ei
                    active_plates_250[cj][pnm] = ei
                if new_c:
                    amt_all = max(1e-3, float(np.nansum(amt_ev_f[ei, all_c])))
                    amt_new = float(np.nansum(amt_ev_f[ei, new_c]))
                    coh_val = float(len(new_c)) * (amt_new / amt_all)
                    for cj in new_c:
                        last_inc_day[cj] = ei
                        if p_req >= 0:
                            k_first_21[p_req, cj] = 1.0
                        if ki >= 0:
                            k_cohort_share[ki, cj] = max(k_cohort_share[ki, cj], coh_val)
                            done = [r5 for ep, r5 in prior_inc_ret[cj] if ep + 5 <= ei and np.isfinite(r5)]
                            if len(done) >= 2 and np.mean([1.0 if r < -0.01 else 0.0 for r in done]) >= 0.70:
                                k_fade_flag[ki, cj] = 1.0
                            tl = prod_tl.get(cj)
                            pr_l = None
                            if tl:
                                for pei, lst in tl:
                                    if pei <= ei: pr_l = lst
                                    else: break
                            if (not pr_l) or match_concept_to_products(pnm, pr_l) < 0.05:
                                k_unmatch_flag[ki, cj] = 1.0
                        r5_v = float(ac_ev_f[ei + 5, cj] / ac_ev_f[ei, cj] - 1.0) if (ei + 5 < T_ev and np.isfinite(ac_ev_f[ei, cj]) and ac_ev_f[ei, cj] > 0 and np.isfinite(ac_ev_f[ei + 5, cj])) else np.nan
                        prior_inc_ret[cj].append((ei, r5_v))
            if p_req >= 0:
                k_since_21[p_req] = (ei - last_inc_day).astype(np.float32)
                for cj, d_p in list(active_plates_250.items()):
                    stale = [p for p, pe in d_p.items() if ei - pe > 250]
                    for p in stale:
                        del d_p[p]
                    if d_p:
                        k_cnt250_21[p_req, cj] = float(len(d_p))
                    else:
                        del active_plates_250[cj]

        del ac_ev_f, amt_ev_f, listed_ev_f, raw_plates_by_day, last_seen_plate, active_plates_250, prior_inc_ret, prod_tl
        k_fade_21 = (rolling_sum(k_fade_flag, 15, min_p=1)[req_k] > 0.5).astype(np.float32)
        k_unm_21 = (rolling_sum(k_unmatch_flag, 15, min_p=1)[req_k] > 0.5).astype(np.float32)
        k_coh_21 = rolling_max(k_cohort_share, 5, min_p=1)[req_k].copy()
        del k_fade_flag, k_unmatch_flag, k_cohort_share
        gc.collect()

        # 3) CNINFO IR Q&A + Notices + Toxic + Pharma BD/VBP + Preannounce + ZT + LHB + Top50 PM
        pad_n = max(0, i21_ev - 200); T_n = T_ev - pad_n; req_n = (i21_ev - pad_n) + idx_21_req
        rules = json.load(open(RESEARCH_DIR / "chain_product_concept_rules.json", encoding="utf-8"))
        hv = rules["ir_hard_verify_keywords"]; ev_r = rules["ir_evasion_penalty_keywords"]
        neg_rx = re.compile(hv["negation_guard_window"]["negation_regex"])
        lb_c = int(hv["negation_guard_window"]["lookback_chars"]); la_c = int(hv["negation_guard_window"]["lookahead_chars"])
        h_grps = [(float(g["weight"]), re.compile(g["regex"])) for g in hv["groups"]]
        s_grps = [(float(g["penalty"]), re.compile(g["regex"])) for g in ev_r["groups"]]
        rx_nb = re.compile(hv["notice_title_boost_regex"]); rx_tox = re.compile(hv["toxic_notice_veto_regex"])
        rx_theme = re.compile(r"(订单|产能|扩产|定点|验证|认证|放量|国产替代|AI|算力|液冷|光模块|机器人)")
        rx_ph_bd = re.compile(r"(获批|临床试验|注册批件|BD|授权|FDA|NMPA)")
        rx_tech_ir = re.compile(r"(AI|算力|芯片|半导体|光模块|液冷|机器人|服务器)")

        ir_hard_d = np.zeros((T_n, N), dtype=np.float32); ir_evas_d = np.zeros((T_n, N), dtype=np.float32)
        ir_neg_d = np.zeros((T_n, N), dtype=np.float32); ir_thm_d = np.zeros((T_n, N), dtype=np.float32)
        ir_tot_d = np.zeros((T_n, N), dtype=np.float32); tech_ir_day = np.zeros(T_n, dtype=np.float32)

        conn_ir = sqlite_ro(DATA_DIR / "cninfo_ir_qa_5y_pit.db")
        cur_ir = conn_ir.execute("SELECT sec_code, pub_datetime_cst, title, full_text FROM ir_qa WHERE substr(pub_datetime_cst,1,10) <= ? AND fetch_status='DONE'", (cutoff,))
        ib = cur_ir.fetchmany(2500)
        while ib:
            eod = map_pub_dt_to_idx(np.array([r[1] or "" for r in ib], dtype=object), dates_ev, "15:00:00") - pad_n
            for i, (c6, _, ti, ft) in enumerate(ib):
                ei = int(eod[i])
                if ei < 0 or ei >= T_n: continue
                cj = c6_j.get(str(c6).zfill(6))
                if cj is None: continue
                txt = f"{ti or ''}\n{ft or ''}"
                h_sc = n_sc = tr_c = 0.0
                for wt, rx in h_grps:
                    for m in rx.finditer(txt):
                        if neg_rx.search(txt[max(0, m.start() - lb_c) : min(len(txt), m.end() + la_c)]):
                            n_sc += 3.0; tr_c += 1.0
                        else:
                            h_sc += wt
                for pen, rx in s_grps:
                    n_sc += len(rx.findall(txt)) * abs(pen)
                ir_hard_d[ei, cj] += h_sc; ir_evas_d[ei, cj] += n_sc; ir_neg_d[ei, cj] += tr_c
                ir_tot_d[ei, cj] += 1.0
                if rx_theme.search(str(ti or "")): ir_thm_d[ei, cj] += 1.0
                if h_sc > 0 and rx_tech_ir.search(txt): tech_ir_day[ei] += 1.0
            ib = cur_ir.fetchmany(2500)
        conn_ir.close()

        def _exp_sl(m: np.ndarray, hl: float) -> np.ndarray:
            o = np.zeros((T_n, N), dtype=np.float32); acc = np.zeros(N, dtype=np.float32); dec = np.float32(0.5 ** (1.0 / hl))
            for t in range(T_n):
                acc = acc * dec + m[t]; o[t] = acc
            return o[req_n].copy()

        ir_hard_30 = _exp_sl(ir_hard_d, 30.0); ir_evas_30 = _exp_sl(ir_evas_d, 30.0)
        ir_net_30 = (ir_hard_30 - ir_evas_30).astype(np.float32)
        ir_net_45 = (rolling_sum(ir_hard_d, 45, min_p=1)[req_n] - rolling_sum(ir_evas_d, 45, min_p=1)[req_n]).astype(np.float32)
        ir_neg_30 = rolling_sum(ir_neg_d, 30, min_p=1)[req_n].copy()
        del ir_hard_d, ir_evas_d, ir_neg_d

        not_b_d = np.zeros((T_n, N), dtype=np.float32); not_tx_d = np.zeros((T_n, N), dtype=np.float32)
        not_24h_tx = np.zeros((T_n, N), dtype=np.float32); ph_bd_day = np.zeros(T_n, dtype=np.float32)
        conn_n = sqlite_ro(DATA_DIR / "cninfo_notices_5y_pit.db")
        cur_n = conn_n.execute("SELECT sec_code, pub_datetime_cst, title FROM notices WHERE substr(pub_datetime_cst,1,10) <= ?", (cutoff,))
        nb = cur_n.fetchmany(20000)
        while nb:
            eod = map_pub_dt_to_idx(np.array([r[1] or "" for r in nb], dtype=object), dates_ev, "15:00:00") - pad_n
            for i, (c6, _, ti) in enumerate(nb):
                ei = int(eod[i])
                if ei < 0 or ei >= T_n: continue
                cj = c6_j.get(str(c6).zfill(6))
                if cj is None: continue
                s = str(ti or "")
                if rx_nb.search(s): not_b_d[ei, cj] += 1.0
                if rx_tox.search(s):
                    not_tx_d[ei, cj] += 1.0; not_24h_tx[ei, cj] += 1.0
                if rx_ph_bd.search(s): ph_bd_day[ei] += 1.0
            nb = cur_n.fetchmany(20000)
        conn_n.close()

        tx = pd.read_parquet(DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet", columns=["sec_code", "pub_datetime_cst"])
        pa.default_memory_pool().release_unused()
        tx = tx[tx["pub_datetime_cst"].astype(str).str.slice(0, 10) <= cutoff]
        if len(tx):
            tx_eod = map_pub_dt_to_idx(tx["pub_datetime_cst"].to_numpy(object), dates_ev, "15:00:00") - pad_n
            tx_cj = tx["sec_code"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).to_numpy(np.int32)
            ok_t = (tx_eod >= 0) & (tx_eod < T_n) & (tx_cj >= 0)
            if ok_t.any():
                np.add.at(not_tx_d, (tx_eod[ok_t], tx_cj[ok_t]), 1.0)
                np.add.at(not_24h_tx, (tx_eod[ok_t], tx_cj[ok_t]), 1.0)
        del tx
        not_b_60 = _exp_sl(not_b_d, 60.0); del not_b_d
        not_tox_30 = rolling_sum(not_tx_d, 30, min_p=1)[req_n].copy(); del not_tx_d
        not_tox_1d = not_24h_tx[req_n].copy(); del not_24h_tx

        # Broker reports for First Coverage & Theme Migration (D4_08, D4_09, W3)
        br = pd.read_parquet(DATA_DIR / "a_broker_reports_5y_pit.parquet", columns=["publish_date", "publish_datetime", "code", "org_name", "title"])
        pa.default_memory_pool().release_unused()
        br["pdate"] = br["publish_date"].astype(str).str.slice(0, 10)
        br = br[(br["pdate"] <= cutoff) & (br["org_name"].fillna("").astype(str).str.strip() != "头豹研究院")].copy()
        br["cj"] = br["code"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
        br = br[br["cj"] >= 0]
        br["ei"] = map_report_dt_to_idx(br["pdate"].to_numpy(object), br["publish_datetime"].to_numpy(object), dates_ev) - pad_n
        br = br[(br["ei"] >= 0) & (br["ei"] < T_n)]
        br_day = np.zeros((T_n, N), dtype=np.float32)
        br_thm = np.zeros((T_n, N), dtype=np.float32)
        b_ei = br["ei"].to_numpy(np.int32); b_cj = br["cj"].to_numpy(np.int32)
        b_thm = np.array([1.0 if rx_theme.search(str(t or "")) else 0.0 for t in br["title"]], dtype=np.float32)
        np.add.at(br_day, (b_ei, b_cj), 1.0); np.add.at(br_thm, (b_ei, b_cj), b_thm)
        del br, b_ei, b_cj, b_thm
        br_30 = rolling_sum(br_day, 30, min_p=1)[req_n].copy()
        br_150p30 = lag_mat(rolling_sum(br_day, 150, min_p=1), 30)[req_n].copy()
        br_thm_30 = (rolling_sum(br_thm + ir_thm_d, 30, min_p=1)[req_n] / np.maximum(br_30 + rolling_sum(ir_tot_d, 30, min_p=1)[req_n], 1.0)).astype(np.float32)
        br_thm_180 = (lag_mat(rolling_sum(br_thm + ir_thm_d, 150, min_p=1), 30)[req_n] / np.maximum(br_150p30 + lag_mat(rolling_sum(ir_tot_d, 150, min_p=1), 30)[req_n], 1.0)).astype(np.float32)
        br_fc_flag = ((br_150p30 <= 1.0) & (br_30 >= 3.0)).astype(np.float32)
        br_mig = (br_thm_30 - br_thm_180).astype(np.float32)
        del br_day, br_thm, ir_thm_d, ir_tot_d, br_150p30, br_thm_30, br_thm_180

        # LHB (`_20241231` when truncated!)
        lhb_fn = "lhb_stockday_5y_pit_20241231.parquet" if (ctx["is_truncated"] and cutoff == "2024-12-31") else "lhb_stockday_5y_pit_20261125.parquet"
        lhb = pd.read_parquet(LHB_DIR / lhb_fn, columns=["dt", "c6", "lhb_inst_net_yi", "lhb_lhasa_share", "lhb_on"])
        pa.default_memory_pool().release_unused()
        lhb = lhb[lhb["dt"].astype(str).str.slice(0, 10) <= cutoff].copy()
        l_ei = np.searchsorted(dates_ev, lhb["dt"].astype(str).str.slice(0, 10).to_numpy("<U10"), side="right").astype(np.int32) - pad_n
        l_cj = lhb["c6"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).to_numpy(np.int32)
        ok_l = (l_ei >= 0) & (l_ei < T_n) & (l_cj >= 0)
        l_inst = np.zeros((T_n, N), dtype=np.float32); l_lh = np.zeros((T_n, N), dtype=np.float32); l_on = np.zeros((T_n, N), dtype=np.float32)
        if ok_l.any():
            l_inst[l_ei[ok_l], l_cj[ok_l]] = lhb["lhb_inst_net_yi"].fillna(0.0).to_numpy(np.float32)[ok_l]
            l_lh[l_ei[ok_l], l_cj[ok_l]] = np.where(lhb["lhb_on"].to_numpy(np.float32)[ok_l] > 0, lhb["lhb_lhasa_share"].fillna(0.5).to_numpy(np.float32)[ok_l], 0.0)
            l_on[l_ei[ok_l], l_cj[ok_l]] = lhb["lhb_on"].fillna(0.0).to_numpy(np.float32)[ok_l]
        del lhb, l_ei, l_cj
        lhb_inst_10 = rolling_sum(l_inst, 10, min_p=1)[req_n].copy()
        lhb_inst_5 = rolling_sum(l_inst, 5, min_p=1)[req_n].copy()
        lhb_on_10 = rolling_sum(l_on, 10, min_p=1)[req_n].copy()
        lhb_on_5 = rolling_sum(l_on, 5, min_p=1)[req_n].copy()
        lhb_lh_10 = np.where(lhb_on_10 > 0, rolling_sum(l_lh, 10, min_p=1)[req_n] / np.maximum(lhb_on_10, 1.0), 0.5).astype(np.float32)
        lhb_lh_5 = np.where(lhb_on_5 > 0, rolling_sum(l_lh, 5, min_p=1)[req_n] / np.maximum(lhb_on_5, 1.0), 0.5).astype(np.float32)
        lhb_on_1 = l_on[req_n].copy(); lhb_lh_1 = np.where(lhb_on_1 > 0, l_lh[req_n], 0.5).astype(np.float32); lhb_inst_1 = l_inst[req_n].copy()
        del l_inst, l_lh, l_on, lhb_on_10, lhb_on_5

        # D3 (`S2_D3_01..10`)
        in_t0_15 = (k_since_21 >= 0.0) & (k_since_21 <= 15.0)
        _emit_21("S2_D3_01", k_first_21, "True first concept inclusion after >=250d absence")
        _emit_21("S2_D3_02", (in_t0_15 & (spk5_21_v := _d("spk5_e")[ge21_pos] >= 1.80)).astype(np.float32), "T+0..T+15 sweet-spot x >=1.8x volume")
        lhb_q = (lhb_inst_10 > 0.0) & (lhb_lh_10 < 0.35)
        _emit_21("S2_D3_03", (in_t0_15 & lhb_q).astype(np.float32), "First inclusion x LHB inst net>0 & Lhasa<35%")
        _emit_21("S2_D3_04", k_coh_21, "Fresh theme cohort 5d breadth x amount share")
        _emit_21("S2_D3_05", (in_t0_15 & (hz60_21 >= 1.0) & (lmr_t1 > 0.0)).astype(np.float32), "First inclusion x SW2 heat >=1.0z & inst_lead > retail_lag")
        _emit_21("S2_D3_06", (in_t0_15 & ((ir_net_45 + not_b_60) > 0.0) & (not_tox_30 == 0.0)).astype(np.float32), "First inclusion x 45d net IR+Notice confirm")
        _emit_21("S2_D3_07", -((k_cnt250_21 > 18.0) & k_unm_21.astype(bool)).astype(np.float32), "Serial >18 concepts collector w/o product match veto (negative)")
        _emit_21("S2_D3_08", np.clip((12.0 - k_cnt250_21) / 12.0, 0.0, 1.0).astype(np.float32), "Concept focus <=12 purity bonus")
        _emit_21("S2_D3_09", -k_fade_21, "Habitual 1-day-trip fade recidivist veto (negative)")
        _emit_21("S2_D3_10", -((k_since_21 > 25.0) & (k_since_21 < 200.0) & (not_b_60 == 0.0) & (new_split_21 < 0.5)).astype(np.float32), "Stale post-25d decay without new notice/product upgrade (negative)")

        # D4 (`S2_D4_01..10`)
        co_exp_21 = ((np.nan_to_num(wgmy_21, 0.0) >= 0.02).astype(np.float32) + (np.nan_to_num(ts_rd[ge21_pos], 0.0) >= 0.04).astype(np.float32) + (np.nan_to_num(ts_capex[ge21_pos], 0.0) >= 0.06).astype(np.float32) + (np.nan_to_num(ts_clyoy[ge21_pos], 0.0) >= 0.15).astype(np.float32)).astype(np.float32)
        pass_tr_21 = ((ts_ryoy[ge21_pos] >= 0.30) & (ts_gm[ge21_pos] < 0.12) & (np.nan_to_num(wgmy_21, 0.0) < 0.0) & (ts_rd[ge21_pos] < 0.02) & (ts_ocf[ge21_pos] < 0.30)).astype(np.float32)
        del ts_rd, ts_capex, ts_clyoy, ts_ocf, ts_ryoy, ts_gm

        _emit_21("S2_D4_01", np.where((top2_21 >= 0.65) & (top1_21 >= 0.10), hhi2_21, np.where(top1_21 < 0.05, 0.0, 0.5 * hhi2_21)).astype(np.float32), "Product top-2 revenue HHI purity")
        _emit_21("S2_D4_02", new_split_21, "New product line breakout >=25% GM & <=120d")
        _emit_21("S2_D4_03", co_exp_21, "GM+RD+CapEx+ContractLiab co-expansion [0..4]")
        _emit_21("S2_D4_04", -pass_tr_21, "Trading pass-through trap veto (negative)")
        _emit_21("S2_D4_05", (ir_hard_30 - ir_evas_30).astype(np.float32), "IR hard verify net score 30d decay (negation guarded)")
        _emit_21("S2_D4_06", (not_b_60 - 40.0 * (not_tox_30 > 0).astype(np.float32)).astype(np.float32), "Notice major contract 60d pulse minus 40*toxic")
        _emit_21("S2_D4_07", -ir_neg_30, "Negated hard-claim trap count (negative)")
        _emit_21("S2_D4_08", br_fc_flag, "First-time >=3 broker coverage inflection")
        _emit_21("S2_D4_09", br_mig, "Broker/IR title migration rate 30d vs 180d")

        w1 = np.clip(np.clip(np.nan_to_num(hhi2_21, 0.25) * 20.0, 0.0, 10.0) + 10.0 * new_split_21 + 2.5 * co_exp_21 - 30.0 * pass_tr_21, -30.0, 30.0)
        w2 = np.clip(2.2 * np.maximum(ir_hard_30, 0.0) + 2.5 * np.maximum(not_b_60, 0.0) - 1.8 * np.maximum(ir_evas_30, 0.0), -15.0, 30.0)
        w3 = np.clip(12.0 * br_fc_flag + 8.0 * (br_mig >= 0.50).astype(np.float32), 0.0, 20.0)
        w4 = np.clip(8.0 * (in_t0_15 & spk5_21_v).astype(np.float32) + 7.0 * (in_t0_15 & lhb_q).astype(np.float32) + 5.0 * (k_cnt250_21 <= 12.0).astype(np.float32), 0.0, 20.0)
        pen = (-35.0 * (not_tox_30 > 0).astype(np.float32) - 25.0 * ((k_cnt250_21 > 18.0) & k_unm_21.astype(bool) & (ir_hard_30 <= 0)).astype(np.float32) - 20.0 * k_fade_21).astype(np.float32)
        auth_21 = np.clip(w1 + w2 + w3 + w4 + pen, 0.0, 100.0).astype(np.float32)
        auth_gate = ((auth_21 >= 52.0) & ((auth_21 < 72.0) | in_t0_15 | (br_fc_flag > 0.5))).astype(np.float32)
        _emit_21("S2_D4_10", auth_gate, "Composite S2 Authenticity band [52..71 or early >=72]")
        del hhi2_21, top1_21, top2_21, wgmy_21, pass_tr_21, co_exp_21, w1, w2, w3, w4, pen

        # D5 remaining 2021+ (`06, 07, 08, 10`)
        _emit_21("S2_D5_06", (np.nan_to_num(hz_l5, 0.0) * np.maximum(np.nan_to_num(sr_5_60, 0.0) - 1.2, 0.0)).astype(np.float32), "Upstream lagged heat z x downstream surge")

        # D5_07: Top50 PM crossover diffusion (dedup per pit_avail_date x stock_code taking max(is_new_or_heavy_add))
        pm_df = pd.read_parquet(DATA_DIR / "top50_pm_holdings_2016_2026_pit.parquet", columns=["pit_avail_date", "stock_code", "is_ashare", "is_new_or_heavy_add"])
        pa.default_memory_pool().release_unused(); gc.collect()
        pm_df["pd"] = pm_df["pit_avail_date"].astype(str).str.slice(0, 10)
        pm_df = pm_df[(pm_df["pd"] <= cutoff) & (pm_df["is_ashare"].fillna(False))].copy()
        pm_df["cj"] = pm_df["stock_code"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
        pm_df = pm_df[pm_df["cj"] >= 0]
        pm_g = pm_df.groupby(["pd", "cj"], as_index=False)["is_new_or_heavy_add"].max()
        del pm_df
        pm_g["ei"] = np.searchsorted(dates_ev, pm_g["pd"].to_numpy("<U10"), side="right").astype(np.int32) - pad_n
        pm_g = pm_g[(pm_g["ei"] >= 0) & (pm_g["ei"] < T_n)]
        pm_m = np.full((T_n, N), np.nan, dtype=np.float32)
        pm_m[pm_g["ei"].to_numpy(np.int32), pm_g["cj"].to_numpy(np.int32)] = pm_g["is_new_or_heavy_add"].to_numpy(np.float32)
        del pm_g
        for c0 in range(0, N, 500):
            c1 = min(N, c0 + 500)
            pm_m[:, c0:c1] = pd.DataFrame(pm_m[:, c0:c1]).ffill(limit=150).to_numpy(np.float32)
        pm_new_21 = (np.nan_to_num(pm_m[req_n], 0.0) > 0.5)
        del pm_m
        _emit_21("S2_D5_07", ((_d("flag_fh_e")[ge21_pos] >= 3.0) & (pm_new_21 | (lhb_inst_10 > 0.0))).astype(np.float32), "Top50 PM flagship crossover x new_add/LHB_inst")
        del pm_new_21

        # Exact day-t causal SW1 mask (`T_n x N` bool) from Store2 so slice/cache_selected/trunc24 stay 0.0 identical!
        is_ph_tn = ds["is_ph_ev_full"][pad_n:].copy()
        is_co_tn = ds["is_co_ev_full"][pad_n:].copy()
        ds._lru.clear()

        # D5_08: Follower first ZT echo after flagship >=2 board
        zt_conn = sqlite_ro(DATA_DIR / "zt_micro_tape_5y_pit.db")
        zt_b1 = np.zeros((T_n, N), dtype=np.float32); zt_clean = np.zeros((T_n, N), dtype=np.float32)
        zt_brk = np.zeros(T_n, dtype=np.float32); zt_cnt_d = np.zeros(T_n, dtype=np.float32)
        ph_zt_brk = np.zeros(T_n, dtype=np.float32); ph_zt_cnt = np.zeros(T_n, dtype=np.float32)
        cur_z = zt_conn.execute("SELECT trade_date, sec_code, board_count, open_board_count, first_seal_time FROM zt_micro_tape WHERE trade_date <= ?", (cutoff,))
        zb = cur_z.fetchmany(20000)
        while zb:
            z_ei = np.searchsorted(dates_ev, np.array([str(r[0])[:10] for r in zb], dtype="<U10"), side="right").astype(np.int32) - pad_n
            for i, (_, c6, bc, obc, fst) in enumerate(zb):
                ei = int(z_ei[i])
                if ei < 0 or ei >= T_n: continue
                cj = c6_j.get(str(c6).zfill(6))
                if cj is None: continue
                bc_i = int(bc or 1); ob_i = int(obc or 0)
                if bc_i == 1 and ob_i <= 1: zt_b1[ei, cj] = 1.0
                if ob_i <= 2 and str(fst or "15:00:00") <= "14:00:00": zt_clean[ei, cj] = 1.0
                if ob_i >= 1 and bc_i >= 1:
                    zt_brk[ei] += 1.0
                    if is_ph_tn[ei, cj]: ph_zt_brk[ei] += 1.0
                zt_cnt_d[ei] += 1.0
                if is_ph_tn[ei, cj]: ph_zt_cnt[ei] += 1.0
            zb = cur_z.fetchmany(20000)
        zt_conn.close()
        _emit_21("S2_D5_08", ((flag_zt3[ge21_pos] > 0.5) & (zt_b1[req_n] > 0.5) & (_d("zt_20d_pre1")[ge21_pos] == 0.0)).astype(np.float32), "Follower clean first ZT within 3d of flagship >=2 board")
        _emit_21("S2_D5_10", -((_d("sw2_ab20_e")[ge21_pos] > 0.75) & (fmv_21 < 25.0) & (auth_21 < 52.0)).astype(np.float32), "Late Wave-4 crowded <25yi unverified veto (negative)")

        # D6_04, D6_05, D6_06, D6_10 (2021+ Pharma BD / AntiPolicy / Tech reignite)
        pe_df = pd.read_parquet(DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet", columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_TYPE"])
        pe_df["nd"] = pe_df["NOTICE_DATE"].astype(str).str.slice(0, 10)
        pe_df = pe_df[pe_df["nd"] <= cutoff]
        pe_pos = pe_df["PREDICT_TYPE"].isin(["预增", "略增", "扭亏", "续盈"]).to_numpy(bool)
        pe_ei = np.searchsorted(dates_ev, pe_df["nd"].to_numpy("<U10"), side="right").astype(np.int32) - pad_n
        pe_cj = pe_df["SECURITY_CODE"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).to_numpy(np.int32)
        ph_pe_d = np.zeros(T_n, dtype=np.float32); ph_tot_pe = np.zeros(T_n, dtype=np.float32)
        co_pe_d = np.zeros(T_n, dtype=np.float32); co_tot_pe = np.zeros(T_n, dtype=np.float32)
        ok_pe = (pe_ei >= 0) & (pe_ei < T_n) & (pe_cj >= 0)
        for ei_v, cj_v, ps_v in zip(pe_ei[ok_pe], pe_cj[ok_pe], pe_pos[ok_pe]):
            if is_ph_tn[ei_v, cj_v]:
                ph_tot_pe[ei_v] += 1.0; ph_pe_d[ei_v] += float(ps_v)
            elif is_co_tn[ei_v, cj_v]:
                co_tot_pe[ei_v] += 1.0; co_pe_d[ei_v] += float(ps_v)
        del pe_df, is_ph_tn, is_co_tn
        ph_pe_s = (pd.Series(ph_pe_d).rolling(30, min_periods=1).sum() / np.maximum(pd.Series(ph_tot_pe).rolling(30, min_periods=1).sum(), 1.0) - pd.Series(co_pe_d).rolling(30, min_periods=1).sum() / np.maximum(pd.Series(co_tot_pe).rolling(30, min_periods=1).sum(), 1.0)).to_numpy(np.float32)

        # Scan flash_news for Pharma BD vs VBP + Tech reignite (5d)
        fn_conn = sqlite_ro(DATA_DIR / "flash_news_5y_pit.db")
        rx_f_bd = re.compile(r"(创新药|出海|BD|授权)"); rx_f_vbp = re.compile(r"(集采降价|医疗反腐|医保谈判大幅降价|医药领域腐败)")
        rx_f_tk = re.compile(r"(半导体|光模块|算力|大模型|AI|国产替代|机器|液冷)")
        fn_bd_d = np.zeros(T_n, dtype=np.float32); fn_vbp_d = np.zeros(T_n, dtype=np.float32); fn_tk_d = np.zeros(T_n, dtype=np.float32)
        cur_f = fn_conn.execute("SELECT pub_datetime_cst, title, content FROM flash_news WHERE substr(pub_datetime_cst,1,10) >= ? AND substr(pub_datetime_cst,1,10) <= ?", (str(dates_ev[pad_n]), cutoff))
        fb = cur_f.fetchmany(25000)
        while fb:
            fe = map_pub_dt_to_idx(np.array([r[0] or "" for r in fb], dtype=object), dates_ev, "15:00:00") - pad_n
            for i, (_, ti, ct) in enumerate(fb):
                ei = int(fe[i])
                if ei < 0 or ei >= T_n: continue
                s = f"{ti or ''} {str(ct or '')[:120]}"
                if rx_f_bd.search(s): fn_bd_d[ei] += 1.0
                if rx_f_vbp.search(s): fn_vbp_d[ei] += 1.0
                if rx_f_tk.search(s): fn_tk_d[ei] += 1.0
            fb = cur_f.fetchmany(25000)
        fn_conn.close()

        s_bd = pd.Series(ph_bd_day).rolling(20, min_periods=1).sum()
        z_bd = ((s_bd - s_bd.rolling(60, min_periods=15).mean()) / np.maximum(s_bd.rolling(60, min_periods=15).std(), 0.5)).fillna(0.0).to_numpy(np.float32)
        bd_score_v = (z_bd + 0.5 * (pd.Series(fn_bd_d).rolling(10, min_periods=1).sum() - pd.Series(fn_vbp_d).rolling(10, min_periods=1).sum()).to_numpy(np.float32) + 0.5 * (ph_pe_s > 0.10).astype(np.float32))[req_n][:, None]
        _emit_21("S2_D6_04", (0.1 + np.clip(bd_score_v, 0.0, 5.0)) * cohort_ph_pref[ge21_pos], "Pharma BD/NMPA catalyst over VBP score")

        ph_anti_v = (df_m["pharma_antipolicy_veto_t1"].fillna(0.0).to_numpy(np.float32)[ge21_pos] > 0.5).astype(np.float32)[:, None]
        _emit_21("S2_D6_05", -(ph_anti_v * is_ph21) + 0.05 * rk_dd60_21, "Pharma anti-policy >=2.5sigma circuit-breaker veto")

        stim_f = ((df_m["macro_stimulus_cons_flag_t1"].fillna(0.0).to_numpy(np.float32)[ge21_pos] > 0.5) | ((cpi_v[ge21_pos] >= 1.2) & (ph_anti_v[:, 0] > 0.5))).astype(np.float32)[:, None]
        _emit_21("S2_D6_06", -(stim_f * is_ph21) + stim_f * is_co21 + 0.05 * rk_dd60_21, "Macro stimulus/CPI consumer override over Pharma")

        tk_s5 = pd.Series(fn_tk_d + tech_ir_day).rolling(5, min_periods=1).sum()
        tk_z = ((tk_s5 - tk_s5.rolling(60, min_periods=15).mean()) / np.maximum(tk_s5.rolling(60, min_periods=15).std(), 1.0)).fillna(0.0).to_numpy(np.float32)[req_n]
        ph_brk5 = (pd.Series(ph_zt_brk).rolling(5, min_periods=1).sum() / np.maximum(pd.Series(ph_zt_cnt).rolling(5, min_periods=1).sum(), 1.0)).to_numpy(np.float32)[req_n]
        t20_chg5 = df_m["tmt_top20_ab20_chg5"].fillna(0.0).to_numpy(np.float32)[ge21_pos]
        reig_sc = ((t20_chg5 >= 0.20).astype(np.float32) + (tk_z > 1.0).astype(np.float32) + (ph_brk5 >= 0.35).astype(np.float32))[:, None]
        _emit_21("S2_D6_10", (0.1 + reig_sc) * cohort_tmt_pref[ge21_pos], "Tech reignite MA20 reclaim + wire/IR + Pharma break confirmation")

        # D7 remaining 2021+ (`03, 05, 08, 09`)
        had_zt5 = (_d("zt_5d_e")[ge21_pos] > 0.5)
        zt_cl21 = (zt_clean[req_n] > 0.5)
        _emit_21("S2_D7_03", ((amt_21 >= 3e8) & ((~had_zt5) | zt_cl21)).astype(np.float32), "Clean seal <=2 opens <=14:00 & >=300M RMB liquidity")
        _emit_21("S2_D7_05", -((lhb_on_1 > 0.5) & (lhb_lh_1 >= 0.45) & (lhb_inst_1 <= 0.0)).astype(np.float32), "LHB Lhasa >=45% & inst_net <=0 exit flag (negative)")
        _emit_21("S2_D7_08", -((_d("r20_e")[ge21_pos] < _d("sw2_ew_r10_e")[ge21_pos]) & (hz60_21 < 0.0)).astype(np.float32), "10d lag behind SW2 as heat cools exit (negative)")
        _emit_21("S2_D7_09", -(not_tox_1d >= 1.0).astype(np.float32), "24h toxic notice & insider reduce instant exit (negative)")

        # D8 (`S2_D8_01..10`)
        h21_e = healthy_tape[ge21_pos]; p21_e = pullback_e[ge21_pos]; mve21 = mv_el[ge21_pos]
        _emit_21("S2_D8_01", ((gold21 > 0.5) * in_t0_15.astype(np.float32) * (auth_21 >= 52.0).astype(np.float32) * h21_e).astype(np.float32), "Golden S2 4-pillar ignition")
        uni_on = (s_d1_01[:, 0] > 0.5)[:, None] & (t3_strk21 >= 1.0)
        _emit_21("S2_D8_02", (uni_on & (mve21 > 0.5) & (fl_ir21 > 0.0) & ((p21_e > 0.5) | ((r1_21 > 0.0) & (spk1_21 >= 1.8)))).astype(np.float32), "Unipolar opportunity year Wave-2 punch")
        fast_on = ((s_d1_01[:, 0] <= 0.0) | (g_d1_04[:, 0] > 0.5))[:, None]
        _emit_21("S2_D8_03", (fast_on & (lmr_t1 >= 1.5) & (auth_21 >= 60.0) & (p21_e > 0.5)).astype(np.float32), "FastRot sniper >=60 auth + >=1.5 LMR + pullback")
        _emit_21("S2_D8_04", -(fast_on & (rlz_t1 >= 1.5) & (k_cnt250_21 > 15.0) & (spk1_21 >= 2.2)).astype(np.float32), "FastRot false breakout >=2.2x vol chase trap veto (negative)")
        _emit_21("S2_D8_05", (np.clip(lmr_t1, 0.0, 4.0) * br_fc_flag * (1.0 + 0.5 * new_split_21 + 0.5 * (ir_net_30 >= 4.0).astype(np.float32))).astype(np.float32), "Inst lead x first broker survey x new product split")

        d8_06_gate = (g_def01[ge21_pos, 0] > 0.5) & (g_def08[ge21_pos, 0] < 0.5) & (ph_anti_v[:, 0] < 0.5) & (stim_f[:, 0] < 0.5)
        _emit_21("S2_D8_06", (0.1 + d8_06_gate[:, None].astype(np.float32) * (auth_21 >= 52.0).astype(np.float32) * (bd_score_v > 0.0).astype(np.float32)) * cohort_ph_pref[ge21_pos], "Tech crash -> authentic BD/NMPA Pharma combo")
        d8_07_gate = ((g_def09[ge21_pos, 0] > 0.5) & (reig_sc[:, 0] >= 2.0))[:, None] & (auth_21 >= 60.0)
        _emit_21("S2_D8_07", (0.1 + d8_07_gate.astype(np.float32)) * cohort_tmt_pref[ge21_pos], "Oversold rebound back to >=60-auth Tech bottleneck")
        _emit_21("S2_D8_08", (((lhb_inst_5 > 0.0) & (lhb_lh_5 < 0.35)).astype(np.float32) * (ir_net_30 > 0.0).astype(np.float32) * (rlz_t1 < 1.5).astype(np.float32)).astype(np.float32), "LHB inst x IR hard verify x uncrowded retail")
        _emit_21("S2_D8_09", -((rlz_t1 >= 2.0) & ((lmr_t1 < 0.0) | ((upper_wick[ge21_pos] >= 0.60) & (spk1_21 >= 2.50)) | ((lhb_on_1 > 0.5) & (lhb_lh_1 >= 0.45) & (lhb_inst_1 <= 0.0)))).astype(np.float32), "Retail climax + upper wick / Lhasa distribution exit (negative)")
        _emit_21("S2_D8_10", ((_d("r20_e")[ge21_pos] >= 0.15) & (auth_21 >= 72.0) & (fmv_21 >= 60.0)).astype(np.float32), "S2-to-S3 graduation readiness >=72 auth & >=60yi")

    # Assert exact 80 hypotheses and write audit JSON in slice full mode
    assert len(audit) == 80, f"Expected 80 B5 factors, got {len(audit)}"
    if collector.mode == "slice" and not ctx["is_truncated"]:
        with open(W2B_DIR / "_b5_80_audit.json", "w", encoding="utf-8") as f:
            json.dump({"total_encoded": len(audit), "audit": audit}, f, ensure_ascii=False, indent=2)

    gc.collect()
    check_mem("W2B_P3_Domain5")
    print(f"[S2-W2B-P3 D5 DONE] {len(collector.registry)} factors in {time.time()-t0:.1f}s", flush=True)
