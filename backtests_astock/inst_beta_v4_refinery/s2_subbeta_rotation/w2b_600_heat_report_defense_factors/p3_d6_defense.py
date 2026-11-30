#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
p3_d6_defense.py
Domain 6 (`B6_TechBreak_Defense_Rebound`, 75 factors):
  - 6A (30): Exact `DEF_01..DEF_30` defensive & reversal triggers from `chain_product_concept_rules.json`
  - 6B (22): Full 5-State Defensive Switching (`S0_TECH_ATTACK -> S1_DEFENSE_PHARMA -> S1B_MACRO_CONS_DIV -> S2_DIV_CASH_FLOOR -> S3_ROTATE_BACK_TECH`) + continuous `10y_full` adaptive blends (`cov~100%`)
  - 6C (23): Pharma Quality/R&D/GM/Preannounce/BD/Underweight selection vs Consumer/Dividend override vs `tmt20d <= -8%` oversold TMT bottleneck snapback!
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import gc
import re
import time

import numpy as np
import pandas as pd
import pyarrow as pa

from s2_w2b_common import (
    DATA_DIR,
    LHB_DIR,
    RD029_CACHE,
    S2_W1B_DIR,
    DiskArrayStore,
    FactorCollector,
    build_sw123_pit,
    check_mem,
    cs_rank_pct,
    map_pub_dt_to_idx,
    rolling_max,
    rolling_sum,
    sqlite_ro,
)


def build_domain6_defense(ctx: dict, collector: FactorCollector, ds: DiskArrayStore) -> None:
    t0 = time.time()
    print("[S2-W2B-P3] Building Domain 6 (B6_TechBreak_Defense_Rebound, 75 factors)...", flush=True)

    M = int(ds.get("M"))
    ge21_pos = ds["ge21_pos"]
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
    M21 = len(ge21_pos)
    cutoff = ctx["cutoff"]
    c6_j = ctx["c6_to_j"]

    sw1_names, sw2_names = vocab["sw1"], vocab["sw2"]
    sw1_to_id = {nm: i for i, nm in enumerate(sw1_names)}
    sw2_to_id = {nm: i for i, nm in enumerate(sw2_names)}
    tmt_ids = [sw1_to_id[x] for x in ("电子", "通信", "计算机", "传媒") if x in sw1_to_id]
    ph_ids = [sw1_to_id["医药生物"]] if "医药生物" in sw1_to_id else []
    cons_ids = [sw1_to_id[x] for x in ("食品饮料", "美容护理", "社会服务", "商贸零售") if x in sw1_to_id]
    div_ids = [sw1_to_id[x] for x in ("银行", "公用事业", "煤炭", "交通运输") if x in sw1_to_id]
    ph_innov_s2 = [sw2_to_id[x] for x in ("化学制药", "生物制品", "医疗服务", "医疗器械") if x in sw2_to_id]
    tmt_hard_s2 = [sw2_to_id[x] for x in ("半导体", "通信设备", "元件", "消费电子", "计算机设备") if x in sw2_to_id]

    is_tmt = np.isin(sw1_e, tmt_ids).astype(np.float32)
    is_ph = np.isin(sw1_e, ph_ids).astype(np.float32)
    is_co = np.isin(sw1_e, cons_ids).astype(np.float32)
    is_dv = np.isin(sw1_e, div_ids).astype(np.float32)
    is_ph_inn = np.isin(sw2_e, ph_innov_s2).astype(np.float32)
    is_tmt_hd = np.isin(sw2_e, tmt_hard_s2).astype(np.float32)

    def _d(k: str) -> np.ndarray:
        return ds[k]

    def _emit(nm: str, mat: np.ndarray, desc: str = "", era: str = "10y_full", gr: str = "continuous") -> None:
        out = np.where(ht_e, mat, np.nan).astype(np.float32)
        if era == "2021_plus_only":
            pre = np.ones(M, dtype=bool)
            pre[ge21_pos] = False
            if pre.any():
                out[pre] = np.nan
        collector.add(nm, "B6_TechBreak_Defense_Rebound", out, desc, gr, era)

    def _emit21(nm: str, mat21: np.ndarray | None, desc: str = "") -> None:
        full = np.full((M, N), np.nan, dtype=np.float32)
        if M21 > 0 and mat21 is not None:
            full[ge21_pos] = mat21
        _emit(nm, full, desc, "2021_plus_only")

    # Stock-level continuous quality / elasticity / oversold anchors (`10y_full`)
    rk_dd60 = _d("rk_dd60")
    rk_r20 = _d("rk_r20")
    rk_r5 = _d("rk_r5")
    rk_spk5 = _d("rk_spk5")
    in_sw2_r20 = _d("in_sw2_r20")
    prev_ldr = _d("prev_ldr")
    r20_e = _d("r20_e")
    fmv_e = _d("fmv_e")
    vol20_e = _d("vol20_e")
    is_20_e = _d("is_20_e")
    ts_rd = _d("ts_rd_to_rev"); ts_gm = _d("ts_gross_margin"); ts_ocf = _d("ts_ocf_to_ni")
    ts_ryoy = _d("ts_rev_yoy"); ts_cly = _d("ts_contract_liab_yoy")
    fh_mv = _d("fh_mv"); fh_qoq = _d("fh_qoq"); mg_ratio5_e = _d("mg_ratio5_e")
    ds._lru.clear()

    rk_rd = np.nan_to_num(cs_rank_pct(ts_rd, trad_e), nan=0.4)
    rk_gm = np.nan_to_num(cs_rank_pct(ts_gm, trad_e), nan=0.4)
    rk_ocf = np.nan_to_num(cs_rank_pct(ts_ocf, trad_e), nan=0.4)
    rk_ryoy = np.nan_to_num(cs_rank_pct(ts_ryoy, trad_e), nan=0.4)
    rk_cly = np.nan_to_num(cs_rank_pct(ts_cly, trad_e), nan=0.4)
    rk_mg5 = np.nan_to_num(cs_rank_pct(mg_ratio5_e, trad_e), nan=0.5)
    rk_lowvol = np.nan_to_num(cs_rank_pct(-vol20_e, trad_e), nan=0.5)
    rk_fqoq = np.nan_to_num(cs_rank_pct(fh_qoq, trad_e), nan=0.5)
    ph_mid_el = ((fmv_e >= 40.0) & (fmv_e <= 300.0)).astype(np.float32)

    ph_stock_alpha = (0.28 * rk_rd + 0.22 * rk_gm + 0.18 * rk_dd60 + 0.15 * rk_mg5 + 0.17 * (0.5 + 0.5 * ph_mid_el) * rk_spk5).astype(np.float32)
    co_stock_alpha = (0.30 * rk_gm + 0.25 * rk_ocf + 0.25 * rk_dd60 + 0.20 * rk_spk5).astype(np.float32)
    dv_stock_alpha = (0.45 * rk_lowvol + 0.35 * rk_ocf + 0.20 * rk_dd60).astype(np.float32)
    tmt_snap_alpha = (0.35 * rk_dd60 + 0.25 * rk_rd + 0.20 * rk_spk5 + 0.20 * (0.3 + 0.7 * is_20_e) * rk_ryoy).astype(np.float32)
    attack_base = (0.40 * np.nan_to_num(in_sw2_r20, nan=0.5) + 0.35 * prev_ldr + 0.25 * rk_spk5).astype(np.float32)

    ph_coh = (is_ph * (0.4 + 0.6 * ph_stock_alpha) - 0.5 * is_tmt + 0.05 * ph_stock_alpha).astype(np.float32)
    co_coh = (is_co * (0.4 + 0.6 * co_stock_alpha) - 0.3 * is_tmt + 0.05 * co_stock_alpha).astype(np.float32)
    dv_coh = (is_dv * (0.4 + 0.6 * dv_stock_alpha) - 0.4 * is_tmt + 0.05 * dv_stock_alpha).astype(np.float32)
    tmt_coh = (is_tmt * (0.4 + 0.6 * tmt_snap_alpha) - 0.5 * is_ph + 0.05 * tmt_snap_alpha).astype(np.float32)

    # =========================================================================
    # Load EOD-T Defense Panels (strictly <= cutoff)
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
    dmp["tmt_bma20"] = (pd.to_numeric(dmp["tmt_info_close"], errors="coerce") < pd.to_numeric(dmp["tmt_info_close"], errors="coerce").rolling(20, min_periods=10).mean()).astype(np.float32)

    brd = pd.read_parquet(RD029_CACHE / "breadth_daily_2005_20261125.parquet", columns=["date", "pct_above_ma20", "total_amount_stk_yi", "broken_rate"])
    brd["ds"] = brd["date"].astype(str).str.slice(0, 10)
    brd = brd[brd["ds"] <= cutoff].sort_values("ds").reset_index(drop=True)
    brd["ab20_chg5"] = pd.to_numeric(brd["pct_above_ma20"], errors="coerce") - pd.to_numeric(brd["pct_above_ma20"], errors="coerce").shift(5)
    brd["brk_5d_c"] = pd.to_numeric(brd["broken_rate"], errors="coerce") - pd.to_numeric(brd["broken_rate"], errors="coerce").shift(5)
    brd["brk_z60"] = (brd["brk_5d_c"] - brd["brk_5d_c"].rolling(60, min_periods=15).mean()) / np.maximum(brd["brk_5d_c"].rolling(60, min_periods=15).std(), 0.02)

    mac = pd.read_parquet(RD029_CACHE / "macro_pain_daily_2005_20261125.parquet", columns=["date", "cn_cpi_yoy", "cn_ppi_minus_cpi"])
    mac["ds"] = mac["date"].astype(str).str.slice(0, 10)
    mac = mac[mac["ds"] <= cutoff].sort_values("ds").reset_index(drop=True)

    s2r = pd.read_parquet(
        S2_W1B_DIR / "s2_4state_regime_2016_2026_pit.parquet",
        columns=[
            "date", "csi300_ab60_eod", "csi300_r60_eod", "all_a_ab60_ratio", "mkt_amt_pct250",
            "tmt_below_ma10", "tmt_vol_stall", "tmt_top20_ab20_chg5",
            "pharma_antipolicy_z_t1", "pharma_antipolicy_veto_t1",
            "macro_stimulus_cons_10d_t1", "macro_stimulus_cons_flag_t1",
            "tmt_oversold_rebound_gate_t1", "s2_state_t1", "s3_def_target_t1",
        ],
    )
    s2r = s2r[s2r["date"] <= cutoff].copy()

    df_m = pd.DataFrame({"ds": dates_req})
    df_m = df_m.merge(dmp.drop(columns=["date"]), on="ds", how="left")
    df_m = df_m.merge(brd.drop(columns=["date"]), on="ds", how="left")
    df_m = df_m.merge(mac.drop(columns=["date"]), on="ds", how="left")
    df_m = df_m.merge(s2r, left_on="ds", right_on="date", how="left")
    del dmp, brd, mac, s2r

    tmt_r60 = df_m["tmt_r60"].fillna(0.0).to_numpy(np.float32)
    tmt_r20 = df_m["tmt_r20"].fillna(0.0).to_numpy(np.float32)
    tmt_r10 = df_m["tmt_r10"].fillna(0.0).to_numpy(np.float32)
    tmt_r5 = df_m["tmt_r5"].fillna(0.0).to_numpy(np.float32)
    tmt_bma20 = df_m["tmt_bma20"].fillna(0.0).to_numpy(np.float32)
    tmt_bma10 = df_m["tmt_below_ma10"].fillna(0.0).to_numpy(np.float32)
    tmt_vstall = df_m["tmt_vol_stall"].fillna(0.0).to_numpy(np.float32)
    tmt_sh_p250 = np.nan_to_num(_d("sw1_tmt_sh_p250_v"), nan=0.5)
    tmt_sh_p60 = np.nan_to_num(_d("sw1_tmt_sh_p60_v"), nan=0.5)
    cx_sm5 = (0.5 * df_m["cx_r5"].fillna(0.0) + 0.5 * df_m["sm_r5"].fillna(0.0)).to_numpy(np.float32)
    ab20_pct = df_m["pct_above_ma20"].fillna(0.5).to_numpy(np.float32)
    ab20_chg5 = df_m["ab20_chg5"].fillna(0.0).to_numpy(np.float32)
    brk_z60 = df_m["brk_z60"].fillna(0.0).to_numpy(np.float32)
    ph_co_amt5 = np.nan_to_num(_d("sw1_ph_cons_amt_s5_v"), nan=0.0)
    ph_vs_bj5 = (df_m["ph_r5"] - df_m["bj_r5"]).fillna(0.0).to_numpy(np.float32)
    ph_vs_co10 = (df_m["ph_r10"] - df_m["co_r10"]).fillna(0.0).to_numpy(np.float32)
    ph_vs_tmt5 = (df_m["ph_r5"] - df_m["tmt_r5"]).fillna(0.0).to_numpy(np.float32)
    ph_vs_tmt20 = (df_m["ph_r20"] - df_m["tmt_r20"]).fillna(0.0).to_numpy(np.float32)
    dv_vs_ph10 = (df_m["dv_r10"] - df_m["ph_r10"]).fillna(0.0).to_numpy(np.float32)
    cpi_v = df_m["cn_cpi_yoy"].fillna(1.0).to_numpy(np.float32)
    t20_chg5 = df_m["tmt_top20_ab20_chg5"].fillna(0.0).to_numpy(np.float32)
    ds._lru.clear()

    # Pure 10y_full TMT margin & Pharma margin spread
    tmt_mg5 = np.array([float(np.nanmean(mg_ratio5_e[t, listed_e[t] & (is_tmt[t] > 0.5)])) if np.any(listed_e[t] & (is_tmt[t] > 0.5)) else 0.0 for t in range(M)], dtype=np.float32)
    ph_mg5 = np.array([float(np.nanmean(mg_ratio5_e[t, listed_e[t] & (is_ph[t] > 0.5)])) if np.any(listed_e[t] & (is_ph[t] > 0.5)) else 0.0 for t in range(M)], dtype=np.float32)
    ph_fund_pct5y = np.nan_to_num(_d("sw1_ph_fund_pct_v"), nan=0.5)
    ph_fqoq = np.array([float(np.nanmean(fh_qoq[t, listed_e[t] & (is_ph[t] > 0.5)])) if np.any(listed_e[t] & (is_ph[t] > 0.5)) else 0.0 for t in range(M)], dtype=np.float32)
    co_fqoq = np.array([float(np.nanmean(fh_qoq[t, listed_e[t] & (is_co[t] > 0.5)])) if np.any(listed_e[t] & (is_co[t] > 0.5)) else 0.0 for t in range(M)], dtype=np.float32)

    # Preannounce 30d Pharma vs Cons positive diff (`10y_full`)
    pe_df = pd.read_parquet(DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet", columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_TYPE"])
    pa.default_memory_pool().release_unused()
    pe_df["nd"] = pe_df["NOTICE_DATE"].astype(str).str.slice(0, 10)
    pe_df = pe_df[pe_df["nd"] <= cutoff]
    pe_pos = pe_df["PREDICT_TYPE"].isin(["预增", "略增", "扭亏", "续盈"]).to_numpy(bool)
    is_ph_ev = ds["is_ph_ev_full"].copy()
    is_co_ev = ds["is_co_ev_full"].copy()
    ds._lru.clear()
    pa.default_memory_pool().release_unused(); gc.collect()
    pe_ei = np.searchsorted(dates_ev, pe_df["nd"].to_numpy("<U10"), side="right").astype(np.int32)
    pe_cj = pe_df["SECURITY_CODE"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).to_numpy(np.int32)
    ph_pe_d = np.zeros(T_ev, dtype=np.float32); ph_tot_pe = np.zeros(T_ev, dtype=np.float32)
    co_pe_d = np.zeros(T_ev, dtype=np.float32); co_tot_pe = np.zeros(T_ev, dtype=np.float32)
    stk_pe_pos_d = np.zeros((T_ev, N), dtype=np.float32)
    ok_pe = (pe_ei >= 0) & (pe_ei < T_ev) & (pe_cj >= 0)
    for ei_v, cj_v, ps_v in zip(pe_ei[ok_pe], pe_cj[ok_pe], pe_pos[ok_pe]):
        if ps_v: stk_pe_pos_d[ei_v, cj_v] = 1.0
        if is_ph_ev[ei_v, cj_v]: ph_tot_pe[ei_v] += 1.0; ph_pe_d[ei_v] += float(ps_v)
        elif is_co_ev[ei_v, cj_v]: co_tot_pe[ei_v] += 1.0; co_pe_d[ei_v] += float(ps_v)
    del pe_df
    ev_req = ds["ev_req"]
    ph_pe_diff_v = (pd.Series(ph_pe_d).rolling(30, min_periods=1).sum() / np.maximum(pd.Series(ph_tot_pe).rolling(30, min_periods=1).sum(), 1.0) - pd.Series(co_pe_d).rolling(30, min_periods=1).sum() / np.maximum(pd.Series(co_tot_pe).rolling(30, min_periods=1).sum(), 1.0)).to_numpy(np.float32)[ev_req]
    stk_pe_pos_30 = rolling_max(stk_pe_pos_d, 30, min_p=1)[ev_req].copy()
    del stk_pe_pos_d, ph_pe_d, ph_tot_pe, co_pe_d, co_tot_pe

    # Core Defense & Rebound Masks (10y_full EOD-T)
    def_early_v = ((tmt_r60 > 0.03) & (tmt_sh_p250 >= 0.65) & (tmt_bma20 > 0.5) & (tmt_r20 >= -0.08)).astype(np.float32)
    tmt_neg8_v = (tmt_r20 < -0.08).astype(np.float32)
    def_strict_v = ((tmt_r60 > 0.03) & (tmt_sh_p250 >= 0.65) & (tmt_bma10 > 0.5) & (tmt_bma20 > 0.5) & ((tmt_r5 < -0.02) | (tmt_r10 < -0.03) | (tmt_vstall > 0.5)) & (tmt_r20 >= -0.08)).astype(np.float32)
    div_panic_v = ((dv_vs_ph10 > 0.04) & (ab20_pct < 0.25)).astype(np.float32)

    # =========================================================================
    # 6A: DEF_01 .. DEF_30 (10y_full + 2021_plus_only)
    # =========================================================================
    _emit("b6_def01_tmt_prior60_crowd", (0.1 + (tmt_r60 > 0.05).astype(np.float32)[:, None]) * ph_coh, "DEF_01: TMT prior60 > 5% crowd tilts defense")
    _emit("b6_def02_tmt_turn_share_pct", (0.1 + (tmt_sh_p250 >= 0.80).astype(np.float32)[:, None]) * ph_coh, "DEF_02: TMT amt share 250d >= 80th pct")
    _emit("b6_def03_tmt_early_break10", (0.1 + (tmt_r10 < -0.04).astype(np.float32)[:, None]) * ph_coh, "DEF_03: TMT 10d break < -4% into Pharma")
    _emit("b6_def04_tmt_ma20_break", (0.1 + tmt_bma20[:, None]) * ph_coh, "DEF_04: TMT below MA20 defensive switch")
    _emit("b6_def05_cx_semi_drop5", (0.1 + (cx_sm5 < -0.035).astype(np.float32)[:, None]) * ph_coh, "DEF_05: ChiNext+Semi resonance 5d drop < -3.5%")
    _emit("b6_def07_tmt_margin_repay5", (0.1 + (tmt_mg5 < -0.002).astype(np.float32)[:, None]) * ph_coh, "DEF_07: TMT 5d margin repayment outflow < -0.2%")
    _emit("b6_def08_mkt_breadth_shock", (0.1 + (ab20_chg5 < -0.15).astype(np.float32)[:, None]) * ph_coh, "DEF_08: Market MA20 breadth 5d shock < -15%")
    _emit("b6_def09_ph_vs_cons_amt5", (0.1 + (ph_co_amt5 > 0.003).astype(np.float32)[:, None]) * ph_coh, "DEF_09: Pharma vs Cons 5d amount share shift > +0.3%")
    _emit("b6_def10_ph_vs_bj_ret5", (0.1 + (ph_vs_bj5 > 0.01).astype(np.float32)[:, None]) * ph_coh, "DEF_10: Pharma vs Baijiu 5d rel strength > +1%")
    _emit("b6_def11_ph_vs_co_ret10", (0.1 + (ph_vs_co10 > 0.01).astype(np.float32)[:, None]) * ph_coh, "DEF_11: Pharma vs ConsOpt 10d rel strength > +1%")
    _emit("b6_def12_ph_vs_tmt_sweet5", (0.1 + ((ph_vs_tmt5 >= 0.01) & (ph_vs_tmt5 <= 0.06)).astype(np.float32)[:, None]) * ph_coh, "DEF_12: Pharma vs TMT 5d sweet spread +1%..+6%")
    _emit("b6_def13_ph_fund_underwt", (0.1 + (ph_fund_pct5y < 0.35).astype(np.float32)[:, None]) * ph_coh, "DEF_13: Pharma 5y fund underweight < 35th pct")
    _emit("b6_def14_ph_vs_co_fqoq", (0.1 + (ph_fqoq > co_fqoq).astype(np.float32)[:, None]) * ph_coh, "DEF_14: Pharma vs Cons fund_cnt_qoq diff > 0")
    _emit("b6_def15_ph_vs_tmt_mg5", (0.1 + ((ph_mg5 - tmt_mg5) > 0.0).astype(np.float32)[:, None]) * ph_coh, "DEF_15: Pharma vs TMT 5d margin inflow spread")
    _emit("b6_def17_ph_preann_pos_diff", (0.1 + (ph_pe_diff_v > 0.10).astype(np.float32)[:, None]) * ph_coh, "DEF_17: Pharma vs Cons preannounce beat diff > 10%")
    _emit("b6_def22_cpi_weak_gate", (0.1 + ((cpi_v < 1.2) & (def_early_v > 0.5)).astype(np.float32)[:, None]) * ph_coh, "DEF_22: Weak CPI < 1.2% favors Pharma over Baijiu")
    _emit("b6_def24_div_panic_floor", -(div_panic_v[:, None] * is_ph) + (0.1 + div_panic_v[:, None]) * dv_coh, "DEF_24: Div panic > +4% & breadth < 25% -> CSI Div floor")
    _emit("b6_def25_tmt_neg8_exit_ph", (0.1 + tmt_neg8_v[:, None]) * tmt_coh, "DEF_25: TMT 20d <= -8% exhausts Pharma & flips Tech")
    _emit("b6_def26_ph_excess_peak_rev", (0.1 + ((tmt_neg8_v > 0.5) & (ph_vs_tmt20 >= 0.04)).astype(np.float32)[:, None]) * tmt_coh, "DEF_26: Pharma +4% excess over TMT at -8% triggers reversal")
    _emit("b6_def27_tmt_turn_reset60", (0.1 + ((tmt_neg8_v > 0.5) & (tmt_sh_p60 < 0.30)).astype(np.float32)[:, None]) * tmt_coh, "DEF_27: TMT 60d turnover reset < 30th pct confirms bottom")
    _emit("b6_def28_tmt_top20_reclaim", (0.1 + (t20_chg5 >= 0.20).astype(np.float32)[:, None]) * tmt_coh, "DEF_28: Top20 TMT leader MA20 reclaim 5d +20%")

    # 2021+ DB scans for remaining DEF rules (`DEF_06, 16, 18, 19, 20, 21, 23, 29, 30`)
    if M21 > 0:
        pad_n = max(0, i21_ev - 200); T_n = T_ev - pad_n; req_n = (i21_ev - pad_n) + ds["idx_21_req"]
        ds._lru.clear()
        zt_conn = sqlite_ro(DATA_DIR / "zt_micro_tape_5y_pit.db")
        zt_brk = np.zeros(T_n, dtype=np.float32); zt_tot = np.zeros(T_n, dtype=np.float32)
        zt_stk = np.zeros(T_n, dtype=np.float32); ph_brk = np.zeros(T_n, dtype=np.float32); ph_zt = np.zeros(T_n, dtype=np.float32)
        cur_z = zt_conn.execute("SELECT trade_date, sec_code, board_count, open_board_count FROM zt_micro_tape WHERE trade_date <= ?", (cutoff,))
        zb = cur_z.fetchmany(20000)
        while zb:
            z_ei = np.searchsorted(dates_ev, np.array([str(r[0])[:10] for r in zb], dtype="<U10"), side="right").astype(np.int32) - pad_n
            for i, (_, c6, bc, obc) in enumerate(zb):
                ei = int(z_ei[i])
                if ei < 0 or ei >= T_n: continue
                cj = c6_j.get(str(c6).zfill(6))
                if cj is None: continue
                bc_i = int(bc or 1); ob_i = int(obc or 0)
                zt_tot[ei] += 1.0
                if ob_i >= 1: zt_brk[ei] += 1.0
                if bc_i > zt_stk[ei]: zt_stk[ei] = float(bc_i)
                if is_ph_ev[pad_n + ei, cj]:
                    ph_zt[ei] += 1.0
                    if ob_i >= 1: ph_brk[ei] += 1.0
            zb = cur_z.fetchmany(20000)
        zt_conn.close()

        br_r = pd.Series(zt_brk / np.maximum(zt_tot, 1.0)).diff(5)
        st_r = pd.Series(zt_stk).diff(5)
        def06_v = (((br_r - br_r.rolling(60, min_periods=15).mean()) / np.maximum(br_r.rolling(60, min_periods=15).std(), 0.05)) - ((st_r - st_r.rolling(60, min_periods=15).mean()) / np.maximum(st_r.rolling(60, min_periods=15).std(), 0.5))).fillna(0.0).to_numpy(np.float32)[req_n]
        _emit21("b6_def06_zt_streak_collapse", (0.1 + (def06_v > 1.0).astype(np.float32)[:, None]) * ph_coh[ge21_pos], "DEF_06: ZT broken rate & max streak collapse")

        lhb_fn = "lhb_stockday_5y_pit_20241231.parquet" if (ctx["is_truncated"] and cutoff == "2024-12-31") else "lhb_stockday_5y_pit_20261125.parquet"
        lhb = pd.read_parquet(LHB_DIR / lhb_fn, columns=["dt", "c6", "lhb_inst_net_yi"])
        pa.default_memory_pool().release_unused()
        lhb = lhb[lhb["dt"].astype(str).str.slice(0, 10) <= cutoff]
        l_ei = np.searchsorted(dates_ev, lhb["dt"].astype(str).str.slice(0, 10).to_numpy("<U10"), side="right").astype(np.int32) - pad_n
        l_cj = lhb["c6"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).to_numpy(np.int32)
        l_in = lhb["lhb_inst_net_yi"].fillna(0.0).to_numpy(np.float32)
        ph_lhb_d = np.zeros(T_n, dtype=np.float32); tot_lhb_d = np.zeros(T_n, dtype=np.float32)
        stk_lhb_d = np.zeros((T_n, N), dtype=np.float32)
        ok_l = (l_ei >= 0) & (l_ei < T_n) & (l_cj >= 0) & (l_in > 0.0)
        for ei_v, cj_v, iv in zip(l_ei[ok_l], l_cj[ok_l], l_in[ok_l]):
            tot_lhb_d[ei_v] += 1.0; stk_lhb_d[ei_v, cj_v] += iv
            if is_ph_ev[pad_n + ei_v, cj_v]: ph_lhb_d[ei_v] += 1.0
        del lhb
        def16_v = (pd.Series(ph_lhb_d).rolling(10, min_periods=1).sum() / np.maximum(pd.Series(tot_lhb_d).rolling(10, min_periods=1).sum(), 1.0)).to_numpy(np.float32)[req_n]
        _emit21("b6_def16_ph_lhb_inst_share", (0.1 + (def16_v > 0.12).astype(np.float32)[:, None]) * ph_coh[ge21_pos], "DEF_16: Pharma LHB institutional buy share > 12%")
        stk_lhb_10 = rolling_sum(stk_lhb_d, 10, min_p=1)[req_n].copy(); del stk_lhb_d

        rx_bd = re.compile(r"(获批|临床试验|注册批件|BD|授权|FDA|NMPA)"); rx_red = re.compile(r"(减持)")
        ph_bd_d = np.zeros(T_n, dtype=np.float32); ph_red_d = np.zeros(T_n, dtype=np.float32)
        stk_ph_bd_d = np.zeros((T_n, N), dtype=np.float32)
        conn_n = sqlite_ro(DATA_DIR / "cninfo_notices_5y_pit.db")
        cur_n = conn_n.execute("SELECT sec_code, pub_datetime_cst, title FROM notices WHERE substr(pub_datetime_cst,1,10) <= ?", (cutoff,))
        nb = cur_n.fetchmany(20000)
        while nb:
            eod = map_pub_dt_to_idx(np.array([r[1] or "" for r in nb], dtype=object), dates_ev, "15:00:00") - pad_n
            for i, (c6, _, ti) in enumerate(nb):
                ei = int(eod[i])
                if ei < 0 or ei >= T_n: continue
                cj = c6_j.get(str(c6).zfill(6))
                if cj is None or not is_ph_ev[pad_n + ei, cj]: continue
                s = str(ti or "")
                if rx_bd.search(s): ph_bd_d[ei] += 1.0; stk_ph_bd_d[ei, cj] += 1.0
                if rx_red.search(s): ph_red_d[ei] += 1.0
            nb = cur_n.fetchmany(20000)
        conn_n.close()
        bd_s20 = pd.Series(ph_bd_d).rolling(20, min_periods=1).sum()
        def18_v = ((bd_s20 - bd_s20.rolling(60, min_periods=15).mean()) / np.maximum(bd_s20.rolling(60, min_periods=15).std(), 0.5)).fillna(0.0).to_numpy(np.float32)[req_n]
        _emit21("b6_def18_ph_nmpa_bd_density", (0.1 + (def18_v > 0.5).astype(np.float32)[:, None]) * ph_coh[ge21_pos], "DEF_18: Pharma NMPA/BD notice density z > 0.5")
        stk_ph_bd30 = rolling_sum(stk_ph_bd_d, 30, min_p=1)[req_n].copy(); del stk_ph_bd_d

        ph_ir_d = np.zeros(T_n, dtype=np.float32); tk_ir_d = np.zeros(T_n, dtype=np.float32)
        rx_tk_kw = re.compile(r"(AI|算力|芯片|半导体|光模块|液冷|机器人)")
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
                if is_ph_ev[pad_n + ei, cj]: ph_ir_d[ei] += 1.0
                if rx_tk_kw.search(f"{ti or ''} {str(ft or '')[:150]}"): tk_ir_d[ei] += 1.0
            ib = cur_ir.fetchmany(2500)
        conn_ir.close()
        ph_ir_15 = pd.Series(ph_ir_d).rolling(15, min_periods=1).sum()
        ph_ir_45p = pd.Series(ph_ir_d).shift(15).rolling(45, min_periods=5).sum() / 3.0
        def19_v = (ph_ir_15 / np.maximum(ph_ir_45p, 1.0) - 1.0).fillna(0.0).to_numpy(np.float32)[req_n]
        _emit21("b6_def19_ph_ir_accel15", (0.1 + (def19_v > 0.25).astype(np.float32)[:, None]) * ph_coh[ge21_pos], "DEF_19: Pharma 15d IR Q&A acceleration > +25%")

        fn_conn = sqlite_ro(DATA_DIR / "flash_news_5y_pit.db")
        rx_f_bd = re.compile(r"(创新药|出海|BD|授权)"); rx_f_vbp = re.compile(r"(集采降价|医疗反腐|医保谈判大幅降价)")
        rx_f_anti = re.compile(r"(医疗反腐|医药领域腐败|集采拟中选降价超)"); rx_f_stim = re.compile(r"(扩大内需|促进消费|政治局稳增长|家电以旧换新)")
        rx_f_tk = re.compile(r"(半导体|光模块|算力|大模型|AI|国产替代|机器|液冷)")
        f_bd = np.zeros(T_n, dtype=np.float32); f_vbp = np.zeros(T_n, dtype=np.float32)
        f_anti = np.zeros(T_n, dtype=np.float32); f_stim = np.zeros(T_n, dtype=np.float32); f_tk = np.zeros(T_n, dtype=np.float32)
        cur_f = fn_conn.execute("SELECT pub_datetime_cst, title, content FROM flash_news WHERE substr(pub_datetime_cst,1,10) >= ? AND substr(pub_datetime_cst,1,10) <= ?", (str(dates_ev[pad_n]), cutoff))
        fb = cur_f.fetchmany(25000)
        while fb:
            fe = map_pub_dt_to_idx(np.array([r[0] or "" for r in fb], dtype=object), dates_ev, "15:00:00") - pad_n
            for i, (_, ti, ct) in enumerate(fb):
                ei = int(fe[i])
                if ei < 0 or ei >= T_n: continue
                s = f"{ti or ''} {str(ct or '')[:120]}"
                if rx_f_bd.search(s): f_bd[ei] += 1.0
                if rx_f_vbp.search(s): f_vbp[ei] += 1.0
                if rx_f_anti.search(s): f_anti[ei] += 1.0
                if rx_f_stim.search(s): f_stim[ei] += 1.0
                if rx_f_tk.search(s): f_tk[ei] += 1.0
            fb = cur_f.fetchmany(25000)
        fn_conn.close()

        def20_v = (pd.Series(f_bd).rolling(10, min_periods=1).sum() - pd.Series(f_vbp).rolling(10, min_periods=1).sum()).to_numpy(np.float32)[req_n]
        _emit21("b6_def20_ph_flash_bd_vs_vbp", (0.1 + (def20_v > 0.0).astype(np.float32)[:, None]) * ph_coh[ge21_pos], "DEF_20: Flash BD innovation minus VBP count > 0")
        anti5 = pd.Series(f_anti).rolling(5, min_periods=1).sum()
        def21_z = ((anti5 - anti5.rolling(180, min_periods=20).mean()) / np.maximum(anti5.rolling(180, min_periods=20).std(), 0.5)).fillna(0.0).to_numpy(np.float32)[req_n]
        _emit21("b6_def21_ph_antipolicy_veto", -((def21_z >= 2.5).astype(np.float32)[:, None] * is_ph[ge21_pos]) + 0.05 * rk_dd60[ge21_pos], "DEF_21: Pharma anti-policy >=2.5z veto")
        def23_f = (pd.Series(f_stim).rolling(10, min_periods=1).sum() >= 3.0).to_numpy(np.float32)[req_n]
        _emit21("b6_def23_macro_stim_cons", -(def23_f[:, None] * is_ph[ge21_pos]) + (0.05 + def23_f[:, None]) * co_coh[ge21_pos], "DEF_23: Macro stimulus >=3 hits switches Pharma -> Cons")

        ph_br5 = (pd.Series(ph_brk).rolling(5, min_periods=1).sum() / np.maximum(pd.Series(ph_zt).rolling(5, min_periods=1).sum(), 1.0)).to_numpy(np.float32)[req_n]
        red_p90 = pd.Series(ph_red_d).rolling(5, min_periods=1).sum()
        red_q90 = red_p90.rolling(250, min_periods=30).quantile(0.90)
        def29_f = ((ph_br5 >= 0.35) | (red_p90 >= red_q90).fillna(False).to_numpy(bool)[req_n]).astype(np.float32)
        _emit21("b6_def29_ph_distrib_exit", -(def29_f[:, None] * is_ph[ge21_pos]) + (0.05 + def29_f[:, None]) * tmt_coh[ge21_pos], "DEF_29: Pharma limit-up break/reduce distribution -> exit back to Tech")

        tk_s5 = pd.Series(f_tk + tk_ir_d).rolling(5, min_periods=1).sum()
        def30_z = ((tk_s5 - tk_s5.rolling(60, min_periods=15).mean()) / np.maximum(tk_s5.rolling(60, min_periods=15).std(), 1.0)).fillna(0.0).to_numpy(np.float32)[req_n]
        _emit21("b6_def30_tech_reignite_pulse", (0.1 + (def30_z > 1.0).astype(np.float32)[:, None]) * tmt_coh[ge21_pos], "DEF_30: Tech wire + IR reignite pulse > 1.0z")
    else:
        for nm in ("b6_def06_zt_streak_collapse", "b6_def16_ph_lhb_inst_share", "b6_def18_ph_nmpa_bd_density", "b6_def19_ph_ir_accel15", "b6_def20_ph_flash_bd_vs_vbp", "b6_def21_ph_antipolicy_veto", "b6_def23_macro_stim_cons", "b6_def29_ph_distrib_exit", "b6_def30_tech_reignite_pulse"):
            _emit21(nm, None, "pre-2021 NaN")
        stk_lhb_10 = None; stk_ph_bd30 = None

    # =========================================================================
    # 6B (22 factors): 5-State Machine + Continuous `10y_full` Adaptive Blends
    # =========================================================================
    anti_10y = (df_m["pharma_antipolicy_veto_t1"].fillna(0.0).to_numpy(np.float32) > 0.5)
    stim_10y = (df_m["macro_stimulus_cons_flag_t1"].fillna(0.0).to_numpy(np.float32) > 0.5)
    s1b_flag = ((def_early_v > 0.5) & (stim_10y | anti_10y)).astype(np.float32)
    s1_ph_flag = ((def_early_v > 0.5) & (~stim_10y) & (~anti_10y) & (div_panic_v < 0.5)).astype(np.float32)
    s2_div_flag = ((def_early_v > 0.5) & (div_panic_v > 0.5)).astype(np.float32)
    s3_tech_flag = (tmt_neg8_v > 0.5).astype(np.float32)

    # Pure adaptive blending (`cov ~ 100%`, exact 5-state switching!)
    state_blend = np.where(
        s3_tech_flag[:, None] > 0.5, tmt_coh,
        np.where(s2_div_flag[:, None] > 0.5, dv_coh,
                 np.where(s1b_flag[:, None] > 0.5, co_coh,
                          np.where(s1_ph_flag[:, None] > 0.5, ph_coh, attack_base)))
    ).astype(np.float32)

    # Smooth regime weights (always continuous!)
    w_tmt_os = np.clip((-tmt_r20 - 0.04) / 0.08, 0.0, 1.0)[:, None]
    w_def_early = (def_early_v * (1.0 - w_tmt_os[:, 0]))[:, None]
    w_att = np.maximum(0.0, 1.0 - w_tmt_os - w_def_early)

    _emit("b6_state_master_5state_blend", state_blend, "5-State S0 Attack -> S1 Pharma -> S1B Cons -> S2 Div -> S3 TMT Rebound (10y)")
    _emit("b6_state_smooth_regime_router", (w_att * attack_base + w_def_early * np.where(stim_10y[:, None] | anti_10y[:, None], co_coh, ph_coh) + w_tmt_os * tmt_coh).astype(np.float32), "Smooth continuous state-probability router (10y)")
    _emit("b6_state_def_pharma_vs_tmt", (w_def_early * ph_coh + (1.0 - w_def_early) * attack_base).astype(np.float32), "Early tech break -> Pharma blend vs attack baseline")
    _emit("b6_state_def_strict_s3_switch", np.where(def_strict_v[:, None] > 0.5, ph_coh, np.where(s3_tech_flag[:, None] > 0.5, tmt_coh, attack_base)).astype(np.float32), "Strict Defense 16d -> Pharma, TMT<-8% -> Tech, else Attack")
    _emit("b6_state_tmt_neg8_snapback_blend", np.where(s3_tech_flag[:, None] > 0.5, tmt_coh, attack_base).astype(np.float32), "tmt20d <= -8% flips full portfolio to oversold TMT bottlenecks")
    _emit("b6_state_ph_short_shield_on_neg8", np.where(s3_tech_flag[:, None] > 0.5, is_tmt * tmt_snap_alpha - is_ph, np.where(s1_ph_flag[:, None] > 0.5, is_ph * ph_stock_alpha, attack_base)).astype(np.float32), "Explicit Pharma entry at early break & immediate cut at TMT -8%")
    _emit("b6_state_cons_stim_override", np.where(s1b_flag[:, None] > 0.5, co_coh, np.where(s1_ph_flag[:, None] > 0.5, ph_coh, attack_base)).astype(np.float32), "Macro stimulus / anti-policy Consumer defensive override")
    _emit("b6_state_div_crash_shield", np.where(div_panic_v[:, None] > 0.5, dv_coh, state_blend).astype(np.float32), "Systemic liquidity panic CSI Dividend shield overlay")
    _emit("b6_state_def_ph_innov_focus", np.where(s1_ph_flag[:, None] > 0.5, is_ph_inn * ph_stock_alpha + 0.1 * rk_dd60 - 0.5 * is_tmt, attack_base).astype(np.float32), "Defensive switch specifically favoring Innovative Pharma SW2")
    _emit("b6_state_rev_tmt_hard_focus", np.where(s3_tech_flag[:, None] > 0.5, is_tmt_hd * tmt_snap_alpha + 0.1 * rk_dd60 - 0.5 * is_ph, attack_base).astype(np.float32), "TMT -8% snapback favoring Semiconductor/Optical/PCB Hardware SW2")
    _emit("b6_state_dual_alpha_spread", ((0.2 + s1_ph_flag[:, None]) * is_ph * ph_stock_alpha + (0.2 + s3_tech_flag[:, None]) * is_tmt * tmt_snap_alpha + 0.15 * attack_base).astype(np.float32), "Continuous dual-regime Pharma-Break + TMT-Rebound + Attack")
    _emit("b6_state_tmt_crowd_pen_attack", (attack_base - 0.5 * (tmt_sh_p250 >= 0.75)[:, None] * (tmt_bma20 > 0.5)[:, None] * is_tmt * rk_r20).astype(np.float32), "Penalizes extended TMT leaders when TMT share crowded >=75% & <MA20")
    _emit("b6_state_tmt_rebound_x_20cm", np.where(s3_tech_flag[:, None] > 0.5, is_tmt * (0.4 + 0.6 * is_20_e) * tmt_snap_alpha, attack_base).astype(np.float32), "TMT -8% rebound weighted toward 20cm STAR/ChiNext bottlenecks")
    _emit("b6_state_tmt_rebound_x_dd60_rd", np.where(s3_tech_flag[:, None] > 0.5, is_tmt * (0.5 * rk_dd60 + 0.5 * rk_rd) - 0.5 * is_ph, rk_dd60 * 0.3 + rk_rd * 0.3 + attack_base * 0.4).astype(np.float32), "High-R&D oversold dd60 amplified during TMT <-8% snapback")
    _emit("b6_state_def_ph_preann_beat", np.where(s1_ph_flag[:, None] > 0.5, is_ph * (0.3 + 0.7 * stk_pe_pos_30) * ph_stock_alpha, attack_base).astype(np.float32), "Defensive Pharma boosted by positive 30d earnings preannouncement")
    _emit("b6_state_def_ph_cpi_weak", np.where((s1_ph_flag[:, None] > 0.5) & (cpi_v[:, None] < 1.2), is_ph * ph_stock_alpha - 0.3 * is_co, state_blend).astype(np.float32), "Weak CPI <1.2% amplifies Pharma over Baijiu/Consumer")
    _emit("b6_state_def_ph_ex4_cut", np.where((tmt_r20[:, None] < -0.08) & (ph_vs_tmt20[:, None] >= 0.04), tmt_coh, state_blend).astype(np.float32), "Exhaustion exit R3: TMT<-8% & Pharma-TMT>=+4% forces Tech flip")
    _emit("b6_state_tmt_vol_stall_early", np.where((tmt_vstall[:, None] > 0.5) & (tmt_sh_p250[:, None] >= 0.65) & (tmt_r20[:, None] >= -0.08), ph_coh, state_blend).astype(np.float32), "TMT volume stall early warning shifts proactively to Pharma")
    _emit("b6_state_tmt_reclaim_ma20_accel", np.where((t20_chg5[:, None] >= 0.15) & (tmt_r20[:, None] < 0.0), tmt_coh, state_blend).astype(np.float32), "Top20 TMT MA20 reclaim >=+15% jump confirms offense")
    _emit("b6_state_ph_low_fund_crowd_edge", np.where(s1_ph_flag[:, None] > 0.5, is_ph * (0.4 + 0.6 * rk_fqoq) * rk_rd, attack_base).astype(np.float32), "Defensive Pharma rising institutional fund qoq + R&D")
    _emit("b6_state_def_pure_non_chased_ph", np.where(s1_ph_flag[:, None] > 0.5, is_ph * (r20_e < 0.15).astype(np.float32) * ph_stock_alpha, attack_base).astype(np.float32), "Defensive switch avoiding chasing already-extended >15% Pharma")
    _emit("b6_state_balanced_3way_rotator", (0.5 * attack_base + 0.25 * (0.2 + s1_ph_flag[:, None]) * ph_coh + 0.25 * (0.2 + s3_tech_flag[:, None]) * tmt_coh).astype(np.float32), "3-way continuous Defense/Attack/Rebound rotator")

    # =========================================================================
    # 6C (23 factors): Dedicated Defensive Sleeve & TMT Rebound Alpha Selectors
    # =========================================================================
    _emit("b6_ph_rd_gm_quality_rank", (is_ph * (0.5 * rk_rd + 0.5 * rk_gm) + 0.1 * (0.5 * rk_rd + 0.5 * rk_gm)).astype(np.float32), "Pharma sector R&D + gross margin quality tilt")
    _emit("b6_ph_rd_x_dd60_elastic", (is_ph * rk_rd * rk_dd60 * (0.5 + 0.5 * ph_mid_el) + 0.1 * rk_dd60).astype(np.float32), "Pharma high-R&D mid-cap oversold elasticity")
    _emit("b6_ph_margin_inflow_spk", (is_ph * rk_mg5 * rk_spk5 + 0.1 * rk_spk5).astype(np.float32), "Pharma margin net-buy inflow x volume spike")
    _emit("b6_ph_preann_beat_rank", (is_ph * (0.3 + 0.7 * stk_pe_pos_30) * ph_stock_alpha + 0.1 * stk_pe_pos_30).astype(np.float32), "Pharma positive earnings preannouncement selector")
    _emit("b6_ph_contract_liab_ryoy", (is_ph * (0.5 * rk_cly + 0.5 * rk_ryoy) + 0.1 * rk_cly).astype(np.float32), "Pharma contract liability + revenue YoY growth")
    _emit("b6_ph_innov_x_early_break", ((0.2 + def_early_v[:, None]) * is_ph_inn * ph_stock_alpha + 0.1 * attack_base).astype(np.float32), "Innovative Pharma (ChemBio/Device) weighted by early break")
    _emit("b6_ph_mid40_300_lowr20", (is_ph * ph_mid_el * (r20_e < 0.10).astype(np.float32) * ph_stock_alpha + 0.05 * rk_dd60).astype(np.float32), "40-300yi non-extended Pharma leader selector")
    _emit("b6_ph_anti_tmt_neg8_decay", (-tmt_neg8_v[:, None] * is_ph * rk_r20 + 0.1 * rk_dd60).astype(np.float32), "Penalizes holding extended Pharma once TMT <= -8%")

    _emit("b6_co_stim_quality_selector", ((0.15 + s1b_flag[:, None]) * is_co * co_stock_alpha + 0.05 * co_stock_alpha).astype(np.float32), "Macro stimulus / anti-policy Consumer quality selector")
    _emit("b6_co_ocf_gm_lowvol_def", (is_co * (0.4 * rk_ocf + 0.4 * rk_gm + 0.2 * rk_lowvol) + 0.1 * rk_ocf).astype(np.float32), "Consumer OCF + GM + low-volatility defense")
    _emit("b6_dv_panic_lowvol_shield", ((0.15 + div_panic_v[:, None]) * is_dv * dv_stock_alpha + 0.05 * dv_stock_alpha).astype(np.float32), "High-dividend low-vol cash-floor defensive shield")
    _emit("b6_dv_ocf_anti_drawdown", (is_dv * (0.5 * rk_lowvol + 0.5 * rk_ocf) + 0.1 * rk_lowvol).astype(np.float32), "Dividend sector OCF + minimum-volatility defense")

    _emit("b6_tmt_rev_rd_dd60_snap", ((0.2 + tmt_neg8_v[:, None]) * is_tmt * (0.45 * rk_dd60 + 0.35 * rk_rd + 0.20 * rk_spk5) + 0.1 * rk_dd60).astype(np.float32), "TMT -8% snapback: R&D + dd60 + volume breakout")
    _emit("b6_tmt_rev_hard_20cm_snap", ((0.2 + tmt_neg8_v[:, None]) * is_tmt_hd * (0.4 + 0.6 * is_20_e) * rk_dd60 + 0.1 * rk_dd60).astype(np.float32), "TMT -8% snapback: 20cm Semiconductor/CPO/PCB bottleneck")
    _emit("b6_tmt_rev_margin_turn", ((0.2 + tmt_neg8_v[:, None]) * is_tmt * (0.5 * rk_mg5 + 0.5 * rk_dd60) + 0.1 * rk_mg5).astype(np.float32), "TMT -8% snapback: margin leverage turnaround")
    _emit("b6_tmt_rev_turn_reset_sel", ((0.2 + (tmt_sh_p60 < 0.35).astype(np.float32)[:, None]) * is_tmt * tmt_snap_alpha + 0.1 * rk_dd60).astype(np.float32), "TMT turnover reset <35th pct high-R&D accumulation")
    _emit("b6_tmt_rev_clyoy_capex_snap", ((0.2 + tmt_neg8_v[:, None]) * is_tmt * (0.4 * rk_cly + 0.3 * rk_ryoy + 0.3 * rk_dd60) + 0.1 * rk_cly).astype(np.float32), "TMT -8% snapback backed by ContractLiab + RevYoY")
    _emit("b6_tmt_rev_mid_in_sw2_laggard", ((0.2 + tmt_neg8_v[:, None]) * is_tmt * (1.0 - np.nan_to_num(in_sw2_r20, nan=0.5)) * rk_rd + 0.1 * rk_dd60).astype(np.float32), "TMT -8% oversold intra-SW2 laggard with R&D moat")
    _emit("b6_tmt_rev_lowpos_break_vol", ((0.2 + tmt_neg8_v[:, None]) * is_tmt * (0.5 * rk_spk5 + 0.5 * rk_r5) + 0.1 * rk_spk5).astype(np.float32), "TMT -8% early 5d price+volume reversal ignition")
    _emit("b6_tmt_rev_leader_reclaim", ((0.2 + (t20_chg5 >= 0.10).astype(np.float32)[:, None]) * is_tmt * prev_ldr * tmt_snap_alpha + 0.1 * prev_ldr).astype(np.float32), "TMT top20 MA20 reclaim x prev_leader quality")

    if M21 > 0 and stk_lhb_10 is not None and stk_ph_bd30 is not None:
        rk_lhb21 = np.nan_to_num(cs_rank_pct(stk_lhb_10, trad_e[ge21_pos]), nan=0.3)
        _emit21("b6_ph_bd_notice_stock_alpha", ((0.2 + def_early_v[ge21_pos, None]) * is_ph[ge21_pos] * (0.5 * (stk_ph_bd30 > 0).astype(np.float32) + 0.5 * ph_stock_alpha[ge21_pos]) + 0.05 * ph_stock_alpha[ge21_pos]).astype(np.float32), "2021+ Pharma stock-level BD/NMPA approval selector")
        _emit21("b6_ph_lhb_inst_def_combo", ((0.2 + def_early_v[ge21_pos, None]) * is_ph[ge21_pos] * (0.5 * rk_lhb21 + 0.5 * ph_stock_alpha[ge21_pos]) + 0.05 * rk_lhb21).astype(np.float32), "2021+ Pharma LHB institutional accumulation during tech break")
        _emit21("b6_tmt_rev_lhb_rebound", ((0.2 + tmt_neg8_v[ge21_pos, None]) * is_tmt[ge21_pos] * (0.4 * rk_lhb21 + 0.6 * tmt_snap_alpha[ge21_pos]) + 0.05 * rk_lhb21).astype(np.float32), "2021+ TMT -8% snapback backed by LHB institutional buying")
    else:
        for nm in ("b6_ph_bd_notice_stock_alpha", "b6_ph_lhb_inst_def_combo", "b6_tmt_rev_lhb_rebound"):
            _emit21(nm, None, "pre-2021 NaN")

    gc.collect()
    check_mem("W2B_P3_Domain6")
    print(f"[S2-W2B-P3 D6 DONE] {len(collector.registry)} factors in {time.time()-t0:.1f}s", flush=True)
