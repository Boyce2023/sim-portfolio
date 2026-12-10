#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Full 42-factor TGB30 mid-term/trend/mainline evaluation against L5.0 (L5_CORE_CLEAN)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb30_l50_eval_20261210"
OUT_DIR.mkdir(parents=True, exist_ok=True)
if str(L50_DIR) not in sys.path:
    sys.path.insert(0, str(L50_DIR))

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402


def build_pit_context(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Attach strictly PIT stock & SW2 theme features required by all 42 TGB30 formulas."""
    n = len(df)
    key_df = pd.DataFrame({"date": df["date"].astype(str), "code6": df["code6"].astype(str)})

    # 1. Extra stock columns from stock_flow_chip_pit.parquet (strictly same-day EOD T)
    sfc = pd.read_parquet(
        ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "is_dt", "zdjk_active", "real_free_mcap_yi", "open_ret",
                 "intraday_ret", "high", "open", "close", "lhb_quant_net_yi", "is_zt", "is_yizi"],
    )
    sfc["date"] = pd.to_datetime(sfc["date"]).dt.strftime("%Y-%m-%d")
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    # Daily market aggregates from full universe (strictly PIT EOD T)
    mkt_dt = sfc.groupby("date")["is_dt"].sum().sort_index()
    mkt_dt_prev = mkt_dt.shift(1)
    mkt_yizi = (sfc["is_zt"].fillna(0) * sfc["is_yizi"].fillna(0)).groupby(sfc["date"]).sum()
    sfc_u = sfc.drop_duplicates(["date", "code6"])
    m_sfc = key_df.merge(sfc_u, on=["date", "code6"], how="left", sort=False)

    # 2. SW2 theme metrics from mainline_reflexivity_pit.parquet (strictly PIT EOD T & lags)
    mr = pd.read_parquet(
        ROOT / "sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet",
        columns=["trade_date", "theme_layer", "theme_name", "F_big_core_net",
                 "F_rel_strength_1d", "F_zt_1d", "F_up_dn_spread_ratio", "mkt_amt_yi"],
    )
    mr = mr[mr["theme_layer"] == "SW2"].copy()
    mr["date"] = pd.to_datetime(mr["trade_date"]).dt.strftime("%Y-%m-%d")
    mr["sw2"] = mr["theme_name"].astype(str)
    mr = mr.sort_values(["sw2", "date"]).drop_duplicates(["date", "sw2"])
    mr["t2_zt_prev"] = mr.groupby("sw2")["F_zt_1d"].shift(1)
    mr["t2_big_prev"] = mr.groupby("sw2")["F_big_core_net"].shift(1)
    mr["t2_rel_rk"] = mr.groupby("date")["F_rel_strength_1d"].rank(ascending=False, method="min")
    mr["t2_rel_pct"] = mr.groupby("date")["F_rel_strength_1d"].rank(pct=True)
    mr["t2_rel_top20_3d"] = (
        mr.groupby("sw2")["t2_rel_pct"].transform(lambda s: s.rolling(3, min_periods=3).min()) >= 0.80
    ).astype(np.int8)
    mr["t2_brd_prev3"] = mr.groupby("sw2")["F_up_dn_spread_ratio"].transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())
    zt_themes_daily = (mr["F_zt_1d"].fillna(0) >= 3).groupby(mr["date"]).sum()
    mkt_amt_daily = mr.groupby("date")["mkt_amt_yi"].median()
    m_sw = pd.DataFrame({"date": key_df["date"], "sw2": df["sw2"].astype(str)}).merge(
        mr[["date", "sw2", "F_big_core_net", "F_rel_strength_1d", "F_zt_1d", "F_up_dn_spread_ratio",
            "t2_zt_prev", "t2_big_prev", "t2_rel_rk", "t2_rel_pct", "t2_rel_top20_3d", "t2_brd_prev3"]],
        on=["date", "sw2"], how="left", sort=False,
    )

    # 3. Stock lags (strictly causal per code6)
    ord_i = np.lexsort((key_df["date"].to_numpy(), key_df["code6"].to_numpy()))
    inv_i = np.empty_like(ord_i)
    inv_i[ord_i] = np.arange(n)
    cs = key_df["code6"].to_numpy()[ord_i]
    def _lag(arr: np.ndarray, k: int) -> np.ndarray:
        s = arr[ord_i]
        ok = np.concatenate((np.zeros(k, bool), cs[k:] == cs[:-k]))
        return np.where(ok, np.roll(s, k), np.nan)[inv_i]

    avm = df["amt_vs_ma20"].fillna(0).to_numpy(np.float64)
    dm20 = df["dist_ma20"].fillna(0).to_numpy(np.float64)
    sw2_yizi = df.groupby(["date", "sw2"])["is_yizi"].transform("sum").fillna(0).to_numpy(np.float64)
    d_str = key_df["date"]
    hi = m_sfc["high"].to_numpy(np.float64)
    op = m_sfc["open"].to_numpy(np.float64)
    cl = m_sfc["close"].to_numpy(np.float64)

    return {
        "ret1": df["ret1"].fillna(0).to_numpy(np.float64),
        "ret5": df["ret5"].fillna(0).to_numpy(np.float64),
        "ret10": df["ret10"].fillna(0).to_numpy(np.float64),
        "ret20": df["ret20"].fillna(0).to_numpy(np.float64),
        "ret60": df["ret60"].fillna(0).to_numpy(np.float64),
        "dd20": df["dd20"].fillna(0).to_numpy(np.float64),
        "dm5": df["dist_ma5"].fillna(0).to_numpy(np.float64),
        "dm20": dm20, "dm20_l1": _lag(dm20, 1), "dm20_l2": _lag(dm20, 2), "dm20_l3": _lag(dm20, 3),
        "dm60": df["dist_ma60"].fillna(0).to_numpy(np.float64),
        "streak": df["streak"].fillna(0).to_numpy(np.float64),
        "is_zt": df["is_zt"].fillna(0).to_numpy(np.float64),
        "is_yizi": df["is_yizi"].fillna(0).to_numpy(np.float64),
        "is_20cm": df["is_20cm"].fillna(0).to_numpy(np.float64),
        "is_dt": m_sfc["is_dt"].fillna(0).to_numpy(np.float64),
        "zdjk": m_sfc["zdjk_active"].fillna(0).to_numpy(np.float64),
        "zt20": df["zt_cnt_20d"].fillna(0).to_numpy(np.float64),
        "zt60": df["zt_cnt_60d"].fillna(0).to_numpy(np.float64),
        "rfmv": m_sfc["real_free_mcap_yi"].fillna(df["float_mv_yi"]).fillna(0).to_numpy(np.float64),
        "fmv": df["float_mv_yi"].fillna(0).to_numpy(np.float64),
        "amt": df["amt_yi"].fillna(0).to_numpy(np.float64),
        "avm": avm, "prev_avm": _lag(avm, 1),
        "amt20": np.where(avm > 0.05, df["amt_yi"].fillna(0).to_numpy(np.float64) / avm, 0.0),
        "tr_ratio": df["real_turn_ratio"].fillna(0).to_numpy(np.float64),
        "fund": df["fund_cnt"].fillna(0).to_numpy(np.float64),
        "pm1": df["pm1_cnt"].fillna(0).to_numpy(np.float64),
        "reg10": df["reg_risk_10d"].fillna(0).to_numpy(np.float64),
        "t0_op": m_sfc["open_ret"].fillna(0).to_numpy(np.float64),
        "t0_intra": m_sfc["intraday_ret"].fillna(0).to_numpy(np.float64),
        "up_shad_c": np.where(cl > 0, (hi - cl) / cl, 0.0),
        "hi_op": np.where(op > 0, (hi - op) / op, 0.0),
        "quant": m_sfc["lhb_quant_net_yi"].fillna(0).to_numpy(np.float64),
        "gap": df["t1_open_gap_pct"].fillna(99.0).to_numpy(np.float64) / 100.0,
        "t2_big": m_sw["F_big_core_net"].fillna(0).to_numpy(np.float64),
        "t2_big_p": m_sw["t2_big_prev"].fillna(0).to_numpy(np.float64),
        "t2_rel": m_sw["F_rel_strength_1d"].fillna(0).to_numpy(np.float64),
        "t2_zt": m_sw["F_zt_1d"].fillna(0).to_numpy(np.float64),
        "t2_zt_p": m_sw["t2_zt_prev"].fillna(0).to_numpy(np.float64),
        "t2_brd": m_sw["F_up_dn_spread_ratio"].fillna(0).to_numpy(np.float64),
        "t2_brd_p3": m_sw["t2_brd_prev3"].fillna(0).to_numpy(np.float64),
        "t2_rk": m_sw["t2_rel_rk"].fillna(99).to_numpy(np.float64),
        "t2_pct": m_sw["t2_rel_pct"].fillna(0).to_numpy(np.float64),
        "t2_top20_3d": m_sw["t2_rel_top20_3d"].fillna(0).to_numpy(np.float64),
        "sw2_yizi": sw2_yizi,
        "mkt_dt": d_str.map(mkt_dt).fillna(0).to_numpy(np.float64),
        "mkt_dt_p": d_str.map(mkt_dt_prev).fillna(0).to_numpy(np.float64),
        "mkt_yizi": d_str.map(mkt_yizi).fillna(0).to_numpy(np.float64),
        "mkt_amt_r": df["mkt_amt_ratio"].fillna(1.0).to_numpy(np.float64),
        "mkt_amt_yi": d_str.map(mkt_amt_daily).fillna(10000.0).to_numpy(np.float64),
        "mkt_zth": d_str.map(zt_themes_daily).fillna(0).to_numpy(np.float64),
    }


def build_all_42_masks(c: dict[str, np.ndarray]) -> list[tuple[str, str, np.ndarray, tuple[float, float]]]:
    """Return list of (id_name, dir_tag, signal_mask_on_T_and_open, (gap_lo_pct, gap_hi_pct))."""
    g = c["gap"]
    # Estimate open vs MA5 for #09: open / ma5 - 1 = (1 + gap) * (1 + dm5) - 1
    open_vs_ma5 = (1.0 + g) * (1.0 + c["dm5"]) - 1.0
    std = (-2.0, 4.5)
    return [
        ("01_96am_div_rebound", "POS", (c["t2_zt_p"] >= 4) & (c["t2_big_p"] >= 1) & (c["t2_zt"] <= 0.5 * c["t2_zt_p"]) & (c["t2_rel"] < 0) & (c["ret5"] >= 0.10) & (c["avm"] >= 1.2) & (c["ret1"] > -0.05) & (c["is_dt"] == 0), (-2.0, 5.0)),
        ("02_96am_noladder_dip", "REV", (c["zt20"] >= 2) & (c["is_zt"] == 0) & (c["ret1"] < -0.02) & (c["dm5"] < 0) & (c["t2_zt"] <= 2) & (g <= -0.03), (-10.0, -3.0)),
        ("03_hl_cap_20d_brk", "POS", (c["rfmv"] >= 60) & (c["amt"] >= 20) & (c["avm"] >= 1.5) & (c["dd20"] >= -0.02) & (c["dm5"] > 0) & (c["dm20"] > 0.08) & (c["streak"] <= 2) & (c["is_yizi"] == 0) & (c["zdjk"] == 0) & (c["t2_big"] > 0) & (c["t2_rel"] > 0), std),
        ("04_hl_old_dbltop", "REV", (c["zt20"] >= 5) & (c["dd20"] <= -0.15) & (c["ret5"] <= -0.10) & (c["dm5"] < 0) & (c["t2_rel"] < 0), std),
        ("05_xtd_ma20_dip", "POS", (c["rfmv"] >= 50) & (c["amt20"] >= 10) & (c["zt60"] >= 1) & (c["ret60"] >= 0.20) & (c["dm20"] >= -0.03) & (c["dm20"] <= 0.03) & (c["dm60"] > 0) & (c["t2_big"] > 0), (-3.5, 0.5)),
        ("06_xb_shrink_fakebrk", "REV", (c["fund"] >= 10) & (c["fmv"] >= 100) & (c["ret1"] > 0.03) & (c["dm20"] > 0.05) & (c["avm"] < 1.1) & (c["t2_big"] <= 0), std),
        ("07_xb_inst_ma20_sup", "POS", (c["fund"] >= 5) & (c["pm1"] >= 1) & (c["ret20"] > 0.10) & (c["dm20"] >= -0.03) & (c["dm20"] <= 0.02) & (c["ret1"] < 0.02) & (c["t2_top20_3d"] == 1) & (c["t2_big"] > 0), std),
        ("08_xb_cnt_inst_drop", "REV", (c["fund"] >= 10) & (c["fmv"] >= 150) & (c["ret5"] > 0.05) & (c["t2_brd_p3"] < 0) & (c["t2_big_p"] <= 0) & (c["t2_big"] > 0), std),
        ("09_hc_ma5_div_dip", "POS", (c["t2_rk"] <= 5) & (c["t2_big"] > 0) & (c["rfmv"] >= 50) & (c["amt20"] >= 8) & (c["zt20"] >= 2) & (c["ret20"] >= 0.15) & (c["dm20"] > 0) & (c["is_zt"] == 0) & (c["ret1"] < 0.05) & (open_vs_ma5 >= -0.03) & (open_vs_ma5 <= 0.03), (-5.0, 0.0)),
        ("10_mg_big_resist", "POS", (c["fmv"] >= 80) & (c["amt"] >= 15) & (c["dm20"] >= 0.05) & (c["dm5"] >= 0) & (c["ret1"] > 0) & (c["mkt_dt"] > c["mkt_dt_p"]) & (c["t2_brd"] < 0), std),
        ("11_xy_mid_flatdip", "POS", ((c["t2_rk"] <= 5) | (c["t2_big"] > 0)) & (c["fmv"] >= 80) & (c["amt20"] >= 8) & (c["streak"] <= 1) & (c["zt20"] >= 1) & (c["dm20"] > 0) & (c["ret20"] > 0.10), (-5.0, 1.5)),
        ("12_pcw_mid_repair", "POS", (c["t2_big"] >= 1) & (c["t2_rel"] > 0) & (c["rfmv"] >= 80) & (c["amt20"] >= 8) & (c["zt20"] >= 1) & (c["streak"] == 0) & (c["dm5"] >= -0.03) & (c["dm5"] <= 0.06), (-3.0, 1.5)),
        ("13_pcw_dodge_reg", "POS", (c["zt20"] >= 2) & (c["streak"] == 0) & (c["ret1"] >= -0.02) & (c["ret1"] <= 0.06) & (c["dm20"] > 0.05) & (c["reg10"] == 0) & (c["zdjk"] == 0) & (c["tr_ratio"] >= 1.2), std),
        ("14_kkl_baotuan_ma20", "POS", (c["zt20"] >= 4) & (c["is_yizi"] == 0) & (c["amt20"] >= 5) & (c["dm20"] > 0.05) & (c["dd20"] > -0.15) & (c["t2_rel"] > 0), std),
        ("15_ns_cap_ma5_dodge", "POS", (c["zt20"] >= 4) & (c["rfmv"] >= 30) & (c["is_zt"] == 0) & (c["is_dt"] == 0) & (c["dm5"] >= -0.03) & (c["dm5"] <= 0.05) & (c["zdjk"] == 0) & (c["reg10"] == 0), std),
        ("16_ns_inst_brk_ma20", "REV", (c["rfmv"] >= 100) & (c["fund"] >= 20) & (c["dm20"] < 0) & (c["ret5"] <= -0.05) & (c["t2_big"] < 0), std),
        ("17_zg_ma5_under_dip", "POS", (c["is_zt"] == 0) & (c["zt20"] >= 2) & (c["dm5"] >= -0.02) & (c["dm5"] <= 0.06) & (c["amt"] >= 8) & (c["avm"] >= 1.1) & (c["reg10"] == 0) & (c["t2_rk"] <= 5) & (c["t2_big"] > 0), (-5.0, -0.5)),
        ("18_zg_inst_weak_reb", "REV", ((c["fund"] >= 10) | (c["pm1"] >= 1)) & (c["dm20"] < -0.02) & (c["ret1"] > 0) & (c["ret1"] < 0.05) & (c["avm"] < 1.0) & (c["ret10"] < -0.05), std),
        ("19_yb_bigcap_grind", "REV", (c["fmv"] >= 150) & (c["t2_big"] > 0) & (c["mkt_yizi"] < 10) & ((c["reg10"] > 0) | (c["zdjk"] == 1)) & (c["dm20"] > 0.08), std),
        ("20_jl_inst_plat_reb", "POS", (c["rfmv"] >= 150) & (c["fund"] >= 20) & (c["dm20"] >= -0.05) & (c["dd20"] >= -0.15) & (c["ret1"] > 0.01) & (c["dm5"] > 0) & (c["t2_big"] >= 2) & (c["t2_rel"] > 0), std),
        ("21_jl_hi_upshadow", "REV", (c["up_shad_c"] >= 0.04) & (c["hi_op"] >= 0.05) & (c["t0_intra"] < 0.02) & (c["tr_ratio"] > 1.5) & (c["dm20"] > 0.08), std),
        ("22_jl_big_hiop_trap", "REV", (c["rfmv"] >= 150) & (c["fund"] >= 20) & (c["t0_op"] > 0.01) & (c["t0_intra"] < -0.02) & (g > 0.015), (1.5, 9.5)),
        ("23_zr_yizi_turn_mid", "POS", (c["sw2_yizi"] >= 1) & (c["t2_pct"] >= 0.70) & (c["rfmv"] >= 50) & (c["is_yizi"] == 0) & (c["avm"] >= 1.5), (-2.0, 4.0)),
        ("24_jf_shrink_zt_brk", "POS", (c["is_zt"] == 1) & (c["zt20"] >= 3) & (c["dd20"] >= -0.03) & (c["tr_ratio"] <= 1.2) & (c["rfmv"] >= 40) & (c["fund"] >= 3) & (c["t2_big"] > 0), std),
        ("25_dw_stage1_to_2", "POS", (c["zt20"] >= 1) & (c["streak"] == 0) & (c["ret5"] > 0) & (c["dm5"] >= -0.04) & (c["dm5"] <= 0.08) & (c["dm20"] > 0) & (c["is_dt"] == 0) & (c["fmv"] >= 20) & (c["fmv"] <= 250) & (c["t2_rel"] > 0) & (c["t2_big"] >= 0), (-5.0, 5.0)),
        ("26_dw_cap_mismatch", "REV", (c["rfmv"] >= 300) & (c["fmv"] >= 600) & (c["ret5"] >= 0.15) & (c["tr_ratio"] > 2.0) & (c["t2_brd"] < 0.0), std),
        ("27_gq_20cm_deep_dip", "POS", (c["is_20cm"] == 1) & (c["ret20"] > 0.25) & (c["dm20"] > 0) & (c["avm"] > 1.0) & (c["quant"] > 0), (-15.0, -3.0)),
        ("28_gq_20cm_dbl_Spt", "REV", (c["is_20cm"] == 1) & (c["ret60"] >= 1.00) & (c["dm5"] < 0) & (c["dd20"] <= -0.08) & (c["tr_ratio"] > 1.5), std),
        ("29_xc_mid_anchor", "POS", (c["t2_big"] > 0) & (c["t2_rel"] >= 0) & (c["dm20"] >= 0) & (c["rfmv"] >= 50) & (c["ret20"] > 0), std),
        ("30_zq_vol_auth_mid", "POS", (c["rfmv"] >= 80) & (c["amt"] >= 15) & (c["avm"] >= 1.5) & (c["t2_big"] > 0) & (c["t2_rel"] > 0) & (c["ret10"] > 0.05) & (c["ret10"] <= 0.30), std),
        ("31_zq_broken_reb", "POS", (c["zt20"] >= 2) & (c["is_zt"] == 0) & (c["rfmv"] >= 50) & (c["dd20"] >= -0.15) & (c["dm5"] >= -0.02) & (c["t2_rel"] > 0) & (c["t2_big"] >= 0), (-2.0, 3.0)),
        ("32_mcx_under_wave2", "POS", (c["zt20"] >= 2) & (c["amt20"] >= 10) & (c["dd20"] >= -0.18) & (c["dd20"] <= -0.04) & (c["dm20"] >= -0.03) & (c["t2_rk"] <= 5), (-4.0, -0.5)),
        ("33_mcx_shrink_rot", "REV", (c["mkt_amt_r"] < 0.90) & (c["mkt_zth"] >= 5) & (c["t0_intra"] < -0.02) & (c["streak"] == 0) & (g > 0.01), (1.0, 9.5)),
        ("34_dj_mild_div_dip", "POS", (c["t2_pct"] >= 0.70) & (c["t2_big"] > 0) & (c["rfmv"] >= 40) & (c["rfmv"] <= 200) & (c["ret20"] > 0.15) & (c["dd20"] > -0.10) & (c["is_zt"] == 0) & (c["is_dt"] == 0) & (c["ret1"] >= -0.04) & (c["ret1"] <= 0.04) & (c["tr_ratio"] > 1.0) & (c["dm5"] > -0.03), (-4.0, 1.0)),
        ("35_jg_def_diverge", "POS", (c["mkt_dt"] >= 5) & (c["t2_zt"] >= 3) & (c["t2_big"] >= 0) & (c["dm20"] > -0.05) & (c["dm20"] < 0.15) & (c["ret20"] < 0.25) & (c["avm"] > 1.3), std),
        ("36_ybw_ma20_3d_brk", "POS", (c["dm20_l1"] < 0) & (c["dm20_l2"] < 0) & (c["dm20_l3"] < 0) & (c["dm20"] > 0) & (c["ret1"] >= 0.03) & (c["avm"] >= 1.3) & (c["t2_big"] > 0), std),
        ("37_ay_retreat_1zt", "POS", (c["streak"] == 1) & (c["is_zt"] == 1) & (c["rfmv"] >= 50) & (c["amt"] >= 12) & (c["ret20"] < 0.25) & (c["mkt_dt"] >= 10), std),
        ("38_ot_20cm_ma5_dip", "POS", (c["is_20cm"] == 1) & (c["ret20"] >= 0.25) & (c["zt20"] >= 1) & (c["is_dt"] == 0) & (c["dm5"] >= -0.02) & (c["dm5"] <= 0.05) & (c["t2_pct"] >= 0.50), (-4.0, 1.0)),
        ("39_ot_15k_bigcap", "REV", (c["mkt_amt_yi"] < 15000.0) & (c["t2_big"] <= 0) & (c["fmv"] >= 300.0) & (c["dm20"] >= 0.10), std),
        ("39R_ot_rel_bigcap", "REV", (c["mkt_amt_r"] < 0.90) & (c["t2_big"] <= 0) & (c["fmv"] >= 300.0) & (c["dm20"] >= 0.10), std),
        ("40_mk_dragon_crash", "POS", (c["zt20"] >= 4) & (c["ret20"] >= 0.40) & (c["is_dt"] == 0) & (c["t2_rk"] <= 5), (-9.5, -5.0)),
        ("41_zdy_big_red_dip", "POS", (c["fmv"] >= 100) & (c["amt"] >= 20) & (c["zt20"] >= 1) & (c["ret1"] < 0) & (c["dm5"] >= -0.03) & (c["dm5"] <= 0.03) & (c["reg10"] == 0) & (c["t2_rk"] <= 5), (-4.0, 0.0)),
        ("42_zdy_big_drop", "REV", (c["amt"] >= 50) & (c["fmv"] >= 150) & (c["ret20"] >= 0.30) & (c["t0_intra"] <= -0.02) & (c["t2_big"] < 0), std),
    ]


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    end_date = "2026-12-02"
    px = ref._get_px("2026-12-09")
    m2 = s4a.build_m2_seesaw_pit(px, "2026-12-09")
    m3 = s4a.build_m3_resid_pit(px, "2026-12-09")
    bun = s4a.build_pit_bundle(df, px, end_date, m2_daily=m2, m3_mat=m3)
    base = s4a.apply_spec(df, bun, "L5_CORE_CLEAN")

    ctx = build_pit_context(df)
    factors = build_all_42_masks(ctx)
    d = df["date"].astype(str).to_numpy()
    ex924 = ~((d >= "2024-09-24") & (d <= "2024-10-08"))
    w_tr = (d >= "2021-01-01") & (d <= "2023-12-31")
    w_vl = (d >= "2024-01-01") & (d <= "2025-12-31") & ex924
    w_26 = (d >= "2026-01-01") & (d <= "2026-12-02")
    w_dv = w_tr | w_vl

    hyg_base = (
        (df["buyable_t1o"].fillna(0).to_numpy() == 1)
        & (df["tox_90d_t1_0925"].fillna(0).to_numpy() == 0)
        & (df["reg_risk_10d"].fillna(0).to_numpy() == 0)
    )
    gap_pct = df["t1_open_gap_pct"].fillna(99.0).to_numpy(np.float64)
    hyg_std = hyg_base & (gap_pct >= -2.0) & (gap_pct <= 4.5)
    r10 = df["fwd_l41exit_10d_net30"].to_numpy(np.float64) * 100.0
    r5 = df["fwd_open_5d_net30"].to_numpy(np.float64) * 100.0
    b_df = pd.DataFrame({"d": d[hyg_std], "r10": r10[hyg_std], "r5": r5[hyg_std]}).groupby("d").mean()
    b10 = pd.Series(d).map(b_df["r10"]).to_numpy(np.float64)
    b5 = pd.Series(d).map(b_df["r5"]).to_numpy(np.float64)

    l5p = base["sc"] >= 95.0
    l5_hyg = l5p & hyg_std & np.isfinite(r10)
    l5_dv_mean = float(r10[l5_hyg & w_dv].mean())

    s1_rows = []
    f_map: dict[str, tuple[str, np.ndarray, tuple[float, float]]] = {}
    for nm, tag, m_raw, (glo, ghi) in factors:
        f_map[nm] = (tag, m_raw, (glo, ghi))
        mg = m_raw & hyg_base & (gap_pct >= glo) & (gap_pct <= ghi) & np.isfinite(r10)
        rec: dict[str, Any] = {"Factor": nm, "Dir": tag, "N_row": int(mg.sum()), "N_day": int(len(np.unique(d[mg])))}
        for wn, wm in [("TR", w_tr), ("VL", w_vl), ("O26", w_26)]:
            mw = mg & wm
            if mw.sum() == 0:
                rec[f"{wn}_d"], rec[f"{wn}_a10"], rec[f"{wn}_a5"], rec[f"{wn}_r10"] = 0, np.nan, np.nan, np.nan
            else:
                tmp = pd.DataFrame({"d": d[mw], "r10": r10[mw], "a10": r10[mw] - b10[mw], "a5": r5[mw] - b5[mw]}).groupby("d").mean()
                rec[f"{wn}_d"] = len(tmp)
                rec[f"{wn}_a10"] = round(float(tmp["a10"].mean()), 2)
                rec[f"{wn}_a5"] = round(float(tmp["a5"].mean()), 2)
                rec[f"{wn}_r10"] = round(float(tmp["r10"].mean()), 2)
        # Conditional inside L5_CORE_CLEAN (ignoring custom gap when testing on L5 std pool)
        mh_l5 = l5_hyg & m_raw
        rec["L5_n"] = int(mh_l5.sum())
        rec["L5_dv"] = round(float(r10[mh_l5 & w_dv].mean()), 2) if (mh_l5 & w_dv).sum() >= 5 else np.nan
        rec["L5_26"] = round(float(r10[mh_l5 & w_26].mean()), 2) if (mh_l5 & w_26).sum() >= 1 else np.nan
        rec["L5_dv_diff"] = round(rec["L5_dv"] - l5_dv_mean, 2) if pd.notna(rec["L5_dv"]) else np.nan
        s1_rows.append(rec)

    s1 = pd.DataFrame(s1_rows)
    s1.to_csv(OUT_DIR / "all42_stage1_audit.csv", index=False)
    print(f"=== STAGE 1: ALL 43 FACTORS (L5_dv_base={l5_dv_mean:+.2f}%) ===")
    print("Top 12 by DEV25 standalone a10 (avg of TR_a10 & VL_a10):")
    s1["dv_a10"] = (s1["TR_a10"].fillna(-99) + s1["VL_a10"].fillna(-99)) / 2.0
    cols_p = ["Factor", "Dir", "N_day", "TR_a10", "VL_a10", "O26_a10", "TR_a5", "VL_a5", "O26_a5", "L5_n", "L5_dv", "L5_26", "L5_dv_diff"]
    print(s1.sort_values("dv_a10", ascending=False).head(12)[cols_p].to_string(index=False))
    print("\nFactors hitting L5_CORE_CLEAN >= 10 times (sorted by L5_dv_diff):")
    print(s1[s1["L5_n"] >= 10].sort_values("L5_dv_diff")[cols_p].to_string(index=False))
    print("\nStrongest Negative REV/Veto standalone (bottom 10 by dv_a10):")
    print(s1.sort_values("dv_a10").head(10)[cols_p].to_string(index=False))

    # Stage 2: Select advancing candidates strictly on DEV25 (ZERO 2026 peeking!)
    br = base["br"]
    rk_abps = df["mkt_rk_abps"].fillna(0).to_numpy(np.float64)
    c6_mask = (br != "POL") & (ctx["prev_avm"] < 1.5) & (ctx["avm"] >= 1.8)
    variants: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("L5_CORE_CLEAN", base["sc"].copy(), base["hd"].copy()),
        ("B1_C6_NONPOL_V1D", np.where(l5p & c6_mask, -1e9, base["sc"]), base["hd"].copy()),
    ]
    # Auto-pick L5_n >= 15 with |L5_dv_diff| >= 1.0 (DEV25 only) for VETO or BOOST
    for _, row in s1[(s1["L5_n"] >= 15) & (s1["L5_dv_diff"].abs() >= 1.0)].iterrows():
        nm = row["Factor"]
        _, m_raw, _ = f_map[nm]
        if row["L5_dv_diff"] <= -1.0:
            variants.append((f"VETO_{nm[:13]}", np.where(l5p & m_raw, -1e9, base["sc"]), base["hd"].copy()))
            variants.append((f"VNP_{nm[:14]}", np.where(l5p & (br != "POL") & m_raw, -1e9, base["sc"]), base["hd"].copy()))
        else:
            sc_b = base["sc"].copy()
            sc_b[l5p & m_raw] += 3.0
            variants.append((f"BST_{nm[:14]}", sc_b, base["hd"].copy()))
    # Auto-pick POS factors with both TR_a10 > 0 and VL_a10 > 0 (or top 3 POS by dv_a10)
    pos_s = s1[(s1["Dir"] == "POS") & (s1["TR_d"] >= 10) & (s1["VL_d"] >= 10)]
    pos_adv = pos_s[(pos_s["TR_a10"] > 0) & (pos_s["VL_a10"] > 0)]
    if len(pos_adv) == 0:
        pos_adv = pos_s.sort_values("dv_a10", ascending=False).head(3)
    l5_has_day = pd.Series(l5p).groupby(df["date"]).transform("any").to_numpy()
    for _, row in pos_adv.head(6).iterrows():
        nm = row["Factor"]
        _, m_raw, (glo, ghi) = f_map[nm]
        sc_a = base["sc"].copy()
        hd_a = base["hd"].copy()
        add_m = (~l5_has_day) & m_raw & (gap_pct >= glo) & (gap_pct <= ghi)
        sc_a[add_m] = 95.0 + rk_abps[add_m] * 3.0
        hd_a[add_m] = 10
        variants.append((f"ADD_{nm[:14]}", sc_a, hd_a))

    ref_rows = []
    p5_ref = None
    for nm, sc, hd in variants:
        r = rext.evaluate_strategy_ext(
            df, sc, hd, sweet_lo=-2.0, sweet_hi=4.5, thr=95.0,
            tier_vec=base["tr"], tie_vec=base["tie"], veto_mask=base["veto"],
            px=px, l48_p5_ref=p5_ref, end_date=end_date, return_vectors=False,
        )
        if nm == "L5_CORE_CLEAN":
            p5_ref = r["perturb5_raw_mults"]
        ew, s2, p5f, p5o = r["EW_Top1"], r["TwoSlot"]["30bps"], r["MC50_Perturb5"]["FULL"], r["MC50_Perturb5"]["OOS26"]
        ref_rows.append({
            "Spec": nm, "nD": int(ew["n_signal_days"]),
            "EW_TR": ew["TRAIN_30"]["mult"], "EW_VL": ew["VAL_30"]["mult"], "EW_26": ew["OOS26_30"]["mult"],
            "EW_FU": ew["FULL_30"]["mult"], "EW120": ew["FULL_120"]["mult"],
            "2S_FU": s2["FULL"]["mult"], "2S_26": s2["OOS26"]["mult"],
            "P5Med": p5f["Perturb5_Med"], "Act1S": p5f["Actual_Start0"], "Act26": p5o["Actual_Start0"],
        })
    rdf = pd.DataFrame(ref_rows)
    rdf.to_csv(OUT_DIR / "all42_stage2_referee.csv", index=False)
    print("\n=== STAGE 2: L5_CORE_CLEAN REFEREE SHOWDOWN ===")
    print(rdf.to_string(index=False))
    print(f"\nDone in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
