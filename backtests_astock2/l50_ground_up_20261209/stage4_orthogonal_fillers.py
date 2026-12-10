#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""stage4_orthogonal_fillers.py — Stage 4 Orthogonal Bear-Gap Fillers & Live-Week (2026-12-09) Audit."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
PROD_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
D1_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_attention_split_and_merged_20261209"
OV_TOOL_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207"
SCRIPTS_DIR = ROOT / "sim-portfolio/scripts"

for _p in (str(OUT_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402
from l50_feature_builders import TOX_STRICT_RE, _to_days  # noqa: E402
from stage3_architectures import (  # noqa: E402
    _clip01,
    fit_4peak_train_stats,
    score_l5b_4peak,
    score_l5c_surgical_l48,
    score_l5c0_from_l48,
)

FORBIDDEN_COLS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq")
BAN_DEF_SW1 = frozenset({
    "银行", "公用事业", "交通运输", "石油石化", "农林牧渔",
    "食品饮料", "煤炭", "家用电器", "建筑装饰", "钢铁", "环保",
})


def calc_d_close_outcomes(
    px: dict[str, Any], sig_ti: np.ndarray, jj: np.ndarray, h_days: int, i1_cut: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact D{h_days} close net-30bps return and hold offset with DT-defer."""
    ht, ao, ac = px["ht"], px["ao"], px["ac_ff"]
    dt_l, sell_o = px["is_locked_dt"], px["sellable_open"]
    cb, cs = calc_fee_rates(30.0)
    M = len(sig_ti)
    er = np.full(M, np.nan, dtype=np.float64)
    ed = np.full(M, -1, dtype=np.int16)
    for i in range(M):
        et = int(sig_ti[i]) + 1
        m = int(jj[i])
        tgt = et + h_days - 1
        if tgt > i1_cut or et >= i1_cut:
            continue
        p_in = float(ao[et, m])
        if not (np.isfinite(p_in) and p_in > 0):
            continue
        ex_t, ex_px = tgt, float(ac[tgt, m])
        if dt_l[tgt, m]:
            found = False
            for k in range(tgt + 1, i1_cut + 1):
                if ht[k, m] and sell_o[k, m] and np.isfinite(ao[k, m]) and ao[k, m] > 0:
                    ex_t, ex_px = k, float(ao[k, m])
                    found = True
                    break
            if not found:
                continue
        if np.isfinite(ex_px) and ex_px > 0:
            er[i] = (ex_px * (1.0 - cs)) / (p_in * (1.0 + cb)) - 1.0
            ed[i] = int(ex_t - et)
    return er, ed


def load_full_f1_extra_rows(px: dict[str, Any], df_master: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Load 20cm ZT + Inst LHB >= 0.8yi rows omitted from master_panel due to abps < 2.0."""
    dates = px["dates"]
    T = len(dates)
    sf = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "mkt", "is_st", "listed_days", "is_zt", "is_yizi", "amt_yi", "lhb_inst_net_yi", "reg_risk_10d", "ret"],
        filters=[("date", ">=", "2021-01-04"), ("date", "<=", cutoff)],
    )
    sf = sf[
        (sf["mkt"] == "20cm") & (~sf["is_st"].fillna(True)) & (sf["listed_days"] >= 20)
        & (sf["is_zt"] == 1) & (sf["is_yizi"] == 0) & (sf["lhb_inst_net_yi"] >= 0.799) & (sf["reg_risk_10d"] == 0)
    ].copy()
    sf["date"] = sf["date"].astype(str).str[:10]
    sf["code6"] = sf["code6"].astype(str).str.zfill(6)
    existing = set(zip(df_master["date"].astype(str), df_master["code6"].astype(str)))
    sf = sf[~sf.apply(lambda r: (r["date"], r["code6"]) in existing, axis=1)].copy()
    if sf.empty:
        return pd.DataFrame()
    sf["sig_ti"] = sf["date"].map(px["d2i"]).fillna(-1).astype(np.int32)
    sf["j"] = sf["code6"].map(px["c2m"]).fillna(-1).astype(np.int32)
    sf = sf[(sf["sig_ti"] >= 0) & (sf["j"] >= 0)].sort_values(["date", "code6"]).reset_index(drop=True)
    if sf.empty:
        return pd.DataFrame()
    st_arr = sf["sig_ti"].to_numpy(np.int32)
    jj_arr = sf["j"].to_numpy(np.int32)
    ent_s = np.minimum(st_arr + 1, T - 1)
    ao_e = px["ao"][ent_s, jj_arr].astype(np.float64)
    pac_e = px["pac"][ent_s, jj_arr].astype(np.float64)
    sf["buyable_t1o"] = ((st_arr + 1 < T) & px["ht"][ent_s, jj_arr] & px["buyable_open"][ent_s, jj_arr] & np.isfinite(ao_e) & (ao_e > 0)).astype(np.int8)
    sf["t1_open_gap_pct"] = np.where((st_arr + 1 < T) & (ao_e > 0) & (pac_e > 0), np.round((ao_e / pac_e - 1.0) * 100.0, 2), 0.0).astype(np.float32)

    con = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    tx = pd.read_sql_query(
        "SELECT sec_code, title, pub_datetime_cst FROM notices WHERE trade_date_avail <= ? "
        "AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%退市风险%' OR title LIKE '%违法违规%' OR title LIKE '%风险提示%')",
        con, params=(cutoff,),
    )
    con.close()
    tx["c6"] = tx["sec_code"].astype(str).str[:6].str.zfill(6)
    tx = tx[tx["c6"].isin(set(sf["code6"])) & tx["title"].astype(str).str.contains(TOX_STRICT_RE)].copy()
    tx["eff"] = np.where(
        tx["pub_datetime_cst"].astype(str).str[11:16] <= "09:25",
        tx["pub_datetime_cst"].astype(str).str[:10],
        pd.to_datetime(tx["pub_datetime_cst"].astype(str).str[:10]).add(pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"),
    )
    tx["eff_d"] = _to_days(tx["eff"])
    tx_by_c = {c: np.sort(g["eff_d"].to_numpy(np.int32)) for c, g in tx.groupby("c6", sort=False)}
    next_fb = (pd.Timestamp(cutoff) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    t1_ord = _to_days(np.where(st_arr + 1 < T, dates[ent_s], next_fb))
    tox = np.zeros(len(sf), dtype=np.int8)
    for i, (c, tq) in enumerate(zip(sf["code6"], t1_ord)):
        ev = tx_by_c.get(c)
        if ev is not None and np.searchsorted(ev, tq, side="right") > np.searchsorted(ev, tq - 90, side="right"):
            tox[i] = 1
    sf["tox_90d_t1_0925"] = tox
    sf["is_20cm"] = np.int8(1)
    sf["ret1"] = sf["ret"].fillna(0.0).to_numpy(np.float32)
    sf["lhb_inst_1d"] = (sf["lhb_inst_net_yi"] / np.maximum(sf["amt_yi"], 0.05)).astype(np.float32)
    sf["f1_inst_yi"] = sf["lhb_inst_net_yi"].astype(np.float32)
    return sf


def apply_f1_causal_switch(
    df: pd.DataFrame, sc_raw: np.ndarray, er_v: np.ndarray, ed_v: np.ndarray,
    slo: float, shi: float, thr: float = 95.0,
) -> np.ndarray:
    """Apply A1 strictly causal ON/OFF switch (settled <= sig_ti only)."""
    buy_ok = (df["buyable_t1o"].to_numpy() == 1)
    gap = df["t1_open_gap_pct"].to_numpy()
    m = (sc_raw >= thr) & buy_ok & (gap >= slo) & (gap <= shi) & np.isfinite(er_v) & (ed_v > 0)
    if not m.any():
        return sc_raw.copy()
    sub = pd.DataFrame({
        "sig_ti": df.loc[m, "sig_ti"].to_numpy(np.int32),
        "sc": sc_raw[m],
        "c6": df.loc[m, "code6"].astype(str).to_numpy(),
        "ret": er_v[m],
        "ex_ti": df.loc[m, "sig_ti"].to_numpy(np.int32) + 1 + ed_v[m].astype(np.int32),
    }).sort_values(["sig_ti", "sc", "c6"], ascending=[True, False, True]).drop_duplicates("sig_ti")

    settled: list[tuple[int, float]] = []
    is_on = True
    on_sigs: set[int] = set()
    for r in sub.itertuples(index=False):
        hist = [x[1] for x in settled if x[0] <= r.sig_ti]
        if is_on and len(hist) >= 2:
            if (hist[-1] < -0.03 and hist[-2] < -0.03) or (
                len(hist) >= 3 and sum(1 for x in hist[-3:] if x < 0.0) >= 2 and float(np.mean(hist[-3:])) < 0.0
            ):
                is_on = False
        elif (not is_on) and len(hist) >= 1:
            if hist[-1] > 0.03 or (len(hist) >= 2 and hist[-1] > 0.01 and hist[-2] > 0.01):
                is_on = True
        settled.append((int(r.ex_ti), float(r.ret)))
        if is_on:
            on_sigs.add(int(r.sig_ti))
    return np.where((sc_raw >= thr) & df["sig_ti"].isin(on_sigs).to_numpy(), sc_raw, -1e9)


def build_stage4_specs(
    df_in: pd.DataFrame, px: dict[str, Any], i1_cut: int,
    p4_stats_train: list[tuple[float, float]], cutoff: str,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, Any]]:
    """Build all Stage 4 baselines, F1..F4 fillers, empty-day combinations, and 2-slot specs."""
    df_extra = load_full_f1_extra_rows(px, df_in, cutoff)
    if not df_extra.empty:
        fill_cols: dict[str, Any] = {}
        for col in df_in.columns:
            if col not in df_extra.columns:
                dtp = df_in[col].dtype
                if col in ("sc_l48", "tie_l48"):
                    fill_cols[col] = np.full(len(df_extra), -1e9 if col == "sc_l48" else 0.0, dtype=np.float32)
                elif col in ("br_l48", "sw1", "sw2"):
                    fill_cols[col] = np.full(len(df_extra), "NONE" if col == "br_l48" else "未知", dtype=object)
                elif str(dtp).startswith("int"):
                    fill_cols[col] = np.zeros(len(df_extra), dtype=np.int32)
                else:
                    fill_cols[col] = np.full(len(df_extra), np.nan, dtype=np.float32)
        fill_cols["is_extra_f1"] = np.ones(len(df_extra), dtype=bool)
        df_extra = pd.concat([df_extra, pd.DataFrame(fill_cols, index=df_extra.index)], axis=1)
        df = df_in.copy()
        df["is_extra_f1"] = False
        df = pd.concat([df, df_extra[df.columns]], ignore_index=True).sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    else:
        df = df_in.copy()
        df["is_extra_f1"] = False

    is_orig = ~df["is_extra_f1"].to_numpy(bool)
    df_orig = df.loc[is_orig].reset_index(drop=True)
    b_orig = score_l5b_4peak(df_orig, p4_stats_train)
    c1_orig = score_l5c_surgical_l48(df_orig, b_orig["z2"])
    c0_orig = score_l5c0_from_l48(df_orig, c1_orig)

    N = len(df)
    def _expand(arr: np.ndarray, fill: Any) -> np.ndarray:
        out = np.full(N, fill, dtype=arr.dtype)
        out[is_orig] = arr
        return out

    sc_c0 = _expand(c0_orig["sc_norot"], -1e9)
    hd_c0 = _expand(c0_orig["hd"], 10)
    tr_c0 = _expand(c0_orig["tr"], 0)
    tie_c0 = _expand(c0_orig["tie"], 0.0)
    sc_c0_rot_nd5 = _expand(c0_orig["sc_nodef5"], -1e9)
    z2 = _expand(b_orig["z2"], -1e9)

    sig_ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    er3, ed3 = calc_d_close_outcomes(px, sig_ti, jj, 3, i1_cut)
    er4, ed4 = calc_d_close_outcomes(px, sig_ti, jj, 4, i1_cut)
    er5, ed5 = calc_d_close_outcomes(px, sig_ti, jj, 5, i1_cut)

    buy_std = (df["buyable_t1o"].to_numpy() == 1) & (df["t1_open_gap_pct"].to_numpy() >= -2.0) & (df["t1_open_gap_pct"].to_numpy() <= 4.5)
    c0_dates = set(df.loc[(sc_c0 >= 95.0) & buy_std, "date"].astype(str))
    m_empty_c0 = ~df["date"].astype(str).isin(c0_dates).to_numpy()

    # F1: 20cm ZT + Inst LHB >= 0.8yi (full pool including extra abps < 2.0 rows)
    inst_yi = np.where(is_orig, df["lhb_inst_1d"].to_numpy(np.float64) * df["amt_yi"].to_numpy(np.float64), df.get("f1_inst_yi", pd.Series(0.0)).fillna(0.0).to_numpy(np.float64))
    m_f1 = (
        (df["is_20cm"].to_numpy() == 1) & (df["is_zt"].to_numpy() == 1) & (df["is_yizi"].to_numpy() == 0)
        & (df["reg_risk_10d"].to_numpy() == 0) & (df["tox_90d_t1_0925"].to_numpy() == 0)
        & (inst_yi >= 0.799)
    )
    sc_f1_raw = np.where(m_f1, 95.0 + inst_yi, -1e9)
    sc_f1_sw = apply_f1_causal_switch(df, sc_f1_raw, er3, ed3, -19.9, 9.0, 95.0)

    # F2: T0_TAPE_SPRING
    f2_stk = (
        is_orig & (df["is_20cm"].to_numpy() == 1) & (df["amt_yi"].to_numpy() >= 2.0)
        & (df["dd60"].to_numpy() <= -0.20) & (df["upper_shadow"].to_numpy() < 0.25)
        & (df["ret1"].to_numpy() >= 0.05) & (df["is_zt"].to_numpy() == 0)
        & (df["tox_90d_t1_0925"].to_numpy() == 0) & (df["reg_risk_10d"].to_numpy() == 0)
    )
    f2_rank = np.maximum(95.0 + (df["ret1"].to_numpy() - df["sw2_r5"].to_numpy() - 0.5 * df["dd20"].to_numpy()) + 1.0, 95.0)
    m_f2_prompt = f2_stk & ((df["ew_dd20"].to_numpy() <= -0.07) | (df["c3_dd120"].to_numpy() <= -0.08)) & (df["mkt_up_ratio"].to_numpy() >= 0.72) & (df["mkt_amt_ratio"].to_numpy() >= 1.05)
    m_f2_ew = f2_stk & (df["ew_dd20"].to_numpy() <= -0.07) & (df["mkt_up_ratio"].to_numpy() >= 0.72) & (df["mkt_amt_ratio"].to_numpy() >= 1.05)
    sc_f2_prompt = np.where(m_f2_prompt, f2_rank, -1e9)
    sc_f2_ew = np.where(m_f2_ew, f2_rank, -1e9)

    # F3: GROWTH_ROT_REBUILT (ban all 11 defensive/dividend/slow industries)
    ban11 = df["sw1"].isin(BAN_DEF_SW1).to_numpy()
    m_f3_pr = (
        is_orig & (~ban11) & (df["is_zt"].to_numpy() == 0) & (df["is_yizi"].to_numpy() == 0)
        & (df["tox_90d_t1_0925"].to_numpy() == 0) & (df["reg_risk_10d"].to_numpy() == 0)
        & (df["abps"].to_numpy() >= 5.0) & (df["fund_full_cnt"].to_numpy() >= 35.0) & (df["amp20"].to_numpy() >= 0.035)
        & (df["real_turn_20d"].to_numpy() >= 2.0) & (df["real_turn_20d"].to_numpy() <= 9.0)
        & (df["ma20_gt_ma60"].to_numpy() == 1) & (df["brk_180d"].to_numpy() >= 0.88) & (df["lhb_lasa_1d"].to_numpy() <= 14.0)
    )
    sc_f3_pr_v = (
        30.0 * _clip01(9.0 - df["real_turn_20d"].to_numpy(), 0.0, 7.0)
        + 25.0 * _clip01(0.25 - df["dist_ma60"].to_numpy(), 0.0, 0.25)
        + 20.0 * _clip01(df["brk_180d"].to_numpy(), 0.88, 1.0)
        + 15.0 * _clip01(np.log1p(df["fund_full_cnt"].to_numpy()), np.log1p(35.0), np.log1p(600.0))
        + 10.0 * (df["reg_dual"].to_numpy() == 1).astype(np.float64)
    )
    sc_f3_prompt = np.where(m_f3_pr & (sc_f3_pr_v >= 72.0), 95.0 + (sc_f3_pr_v - 72.0), -1e9)

    m_f3_reb = (
        is_orig & (~ban11) & (df["reg_dual"].to_numpy() == 1) & (df["is_zt"].to_numpy() == 0) & (df["is_yizi"].to_numpy() == 0)
        & (df["tox_90d_t1_0925"].to_numpy() == 0) & (df["reg_risk_10d"].to_numpy() == 0)
        & (df["abps"].to_numpy() >= 2.5) & (df["fund_full_cnt"].to_numpy() >= 35.0) & (df["amp20"].to_numpy() >= 0.030)
        & (df["real_turn_20d"].to_numpy() >= 1.0) & (df["real_turn_20d"].to_numpy() <= 5.0)
        & (df["brk_180d"].to_numpy() >= 0.86) & (df["lhb_lasa_1d"].to_numpy() <= 14.0)
        & (df["dist_ma20"].to_numpy() >= -0.01) & (df["dist_ma60"].to_numpy() <= 0.18) & (df["ret60"].to_numpy() <= 0.22)
    )
    sc_f3_reb_v = (
        25.0 * _clip01(df["brk_180d"].to_numpy(), 0.86, 1.0)
        + 25.0 * _clip01(5.0 - df["real_turn_20d"].to_numpy(), 0.0, 4.0)
        + 20.0 * (1.0 - 2.0 * np.abs(_clip01(df["sw2_pct_r20"].to_numpy(), 0.20, 1.0) - 0.65))
        + 15.0 * _clip01(0.18 - df["dist_ma60"].to_numpy(), 0.0, 0.22)
        + 15.0 * _clip01(-df["c3_dd120"].to_numpy(), 0.0, 0.14)
    )
    sc_f3_rebuilt = np.where(m_f3_reb & (sc_f3_reb_v >= 72.0), 95.0 + (sc_f3_reb_v - 72.0), -1e9)
    sc_f3_l48nb = np.where(is_orig & (df["br_l48"].to_numpy() == "ROT") & (~ban11) & (df["sc_l48"].to_numpy() >= 95.0), df["sc_l48"].to_numpy(np.float64), -1e9)
    tie_l48nb = df["tie_l48"].to_numpy(np.float64)

    # F4: LOW_BASE_ZT_STRICT & Peak 2 ZT
    m_f4_s = (
        is_orig & ((df["dist_ma20"].to_numpy() <= -0.017) | (df["dist_ma60"].to_numpy() <= -0.02))
        & (df["is_zt"].to_numpy() == 1) & (df["is_yizi"].to_numpy() == 0)
        & (df["amt_yi"].to_numpy() >= 6.0) & (df["amt_yi"].to_numpy() <= 80.0)
        & ((df["fund_full_cnt"].to_numpy() >= 40.0) | (df["lhb_inst_1d"].to_numpy() > 0.0))
        & (df["lhb_lasa_1d"].to_numpy() <= 12.0) & (df["real_turn_20d"].to_numpy() <= 10.0)
        & (df["tox_90d_t1_0925"].to_numpy() == 0) & (df["reg_risk_10d"].to_numpy() == 0)
    )
    sc_f4_v = (
        30.0 * _clip01(-df["dist_ma20"].to_numpy(), 0.0, 0.14)
        + 25.0 * _clip01(-df["dist_ma60"].to_numpy(), 0.0, 0.25)
        + 25.0 * _clip01(3.5 - df["amt_vs_ma5"].to_numpy(), 0.0, 2.8)
        + 20.0 * _clip01(10.0 - df["real_turn_20d"].to_numpy(), 0.0, 8.0)
    )
    sc_f4_strict = np.where(m_f4_s & (sc_f4_v >= 55.0), 95.0 + (sc_f4_v - 55.0), -1e9)
    sc_f4_peak2 = np.where(z2 >= 62.0, 95.0 + (z2 - 62.0), -1e9)

    hd3 = np.full(N, 3, dtype=np.int16)
    hd4 = np.full(N, 4, dtype=np.int16)
    hd5 = np.full(N, 5, dtype=np.int16)
    hd8 = np.full(N, 8, dtype=np.int16)
    hd10 = np.full(N, 10, dtype=np.int16)
    z_tr = np.zeros(N, dtype=np.int32)
    veto_l48 = is_orig & (df["br_l48"].to_numpy() == "ROT") & (df["rot_cons_veto_l48"].to_numpy() == 1)

    standalones: dict[str, dict[str, Any]] = {
        "L4.8_BASE": {"sc": df["sc_l48"].to_numpy(np.float64), "hd": df["hd_l48"].to_numpy(np.int16), "tr": df["tr_l48"].to_numpy(np.int32), "tie": df["tie_l48"].to_numpy(np.float64), "veto": veto_l48, "slo": -2.0, "shi": 4.5, "er": None, "ed": None, "hold_desc": "8-20d", "group": "Base"},
        "L5_C0_NO_ROT": {"sc": sc_c0, "hd": hd_c0, "tr": tr_c0, "tie": tie_c0, "veto": None, "slo": -2.0, "shi": 4.5, "er": None, "ed": None, "hold_desc": "10-20d", "group": "Base"},
        "L5_C0_ROT_NO_DEF5": {"sc": sc_c0_rot_nd5, "hd": hd_c0, "tr": tr_c0, "tie": tie_c0, "veto": None, "slo": -2.0, "shi": 4.5, "er": None, "ed": None, "hold_desc": "8-20d", "group": "Base"},
        "F1_20CM_INST_D3_SW": {"sc": sc_f1_raw, "hd": hd3, "tr": z_tr, "tie": None, "veto": None, "slo": -2.0, "shi": 4.5, "er": er3, "ed": ed3, "hold_desc": "D3_cls", "group": "Standalone"},
        "F1_20CM_INST_D4_UNCAP": {"sc": sc_f1_raw, "hd": hd4, "tr": z_tr, "tie": None, "veto": None, "slo": -19.9, "shi": 9.0, "er": er4, "ed": ed4, "hold_desc": "D4_cls", "group": "Standalone"},
        "F1_20CM_INST_D3_SWITCH": {"sc": sc_f1_sw, "hd": hd3, "tr": z_tr, "tie": None, "veto": None, "slo": -19.9, "shi": 9.0, "er": er3, "ed": ed3, "hold_desc": "D3_sw", "group": "Standalone"},
        "F2_TAPE_PROMPT_D5": {"sc": sc_f2_prompt, "hd": hd5, "tr": z_tr, "tie": None, "veto": None, "slo": -19.9, "shi": 6.0, "er": er5, "ed": ed5, "hold_desc": "D5_cls", "group": "Standalone"},
        "F2_TAPE_EWDD20_D5": {"sc": sc_f2_ew, "hd": hd5, "tr": z_tr, "tie": None, "veto": None, "slo": -19.9, "shi": 6.0, "er": er5, "ed": ed5, "hold_desc": "D5_cls", "group": "Standalone"},
        "F3_GROWTH_ROT_PROMPT": {"sc": sc_f3_prompt, "hd": hd8, "tr": z_tr, "tie": None, "veto": None, "slo": -2.0, "shi": 4.5, "er": None, "ed": None, "hold_desc": "8d", "group": "Standalone"},
        "F3_GROWTH_ROT_REBUILT": {"sc": sc_f3_rebuilt, "hd": hd8, "tr": z_tr, "tie": None, "veto": None, "slo": -2.0, "shi": 4.5, "er": None, "ed": None, "hold_desc": "8d", "group": "Standalone"},
        "F3_L48_ROT_NOBAN11": {"sc": sc_f3_l48nb, "hd": hd8, "tr": z_tr, "tie": tie_l48nb, "veto": None, "slo": -2.0, "shi": 4.5, "er": None, "ed": None, "hold_desc": "8d", "group": "Standalone"},
        "F4_LOW_BASE_ZT_STRICT": {"sc": sc_f4_strict, "hd": hd10, "tr": z_tr, "tie": None, "veto": None, "slo": -2.0, "shi": 4.5, "er": None, "ed": None, "hold_desc": "10d", "group": "Standalone"},
        "F4_PEAK2_ZT": {"sc": sc_f4_peak2, "hd": hd10, "tr": z_tr, "tie": None, "veto": None, "slo": -2.0, "shi": 4.5, "er": None, "ed": None, "hold_desc": "10d", "group": "Standalone"},
    }

    def _make_empty_fill(f_key: str, rot_swap: bool = False) -> dict[str, Any]:
        fsp = standalones[f_key]
        f_sc = fsp["sc"]
        gap = df["t1_open_gap_pct"].to_numpy()
        c0_ok = (sc_c0 >= 95.0) & buy_std
        m_f_gap = m_empty_c0 & (f_sc >= 95.0) & (gap >= fsp["slo"]) & (gap <= fsp["shi"])
        c_sc = np.where(c0_ok, sc_c0, np.where(m_f_gap, f_sc, -1e9))
        c_hd = np.where(c0_ok, hd_c0, fsp["hd"]).astype(np.int16)
        c_tr = np.where(c0_ok, tr_c0, 0).astype(np.int32)
        c_tie = np.where(c0_ok, tie_c0, 0.0 if fsp["tie"] is None else fsp["tie"]).astype(np.float64)
        c_er = None if fsp["er"] is None else np.where(c0_ok, np.nan, fsp["er"])
        c_ed = None if fsp["ed"] is None else np.where(c0_ok, -1, fsp["ed"]).astype(np.int16)
        slo_u = min(-2.0, fsp["slo"])
        shi_u = max(4.5, fsp["shi"])
        return {
            "sc": c_sc, "hd": c_hd, "tr": c_tr, "tie": c_tie, "veto": None,
            "slo": slo_u, "shi": shi_u, "er": c_er, "ed": c_ed,
            "hold_desc": f"C0+{fsp['hold_desc']}", "group": "EmptyFill",
            "rot_swap": rot_swap, "is_rot_row": (~c0_ok) & m_f_gap, "c0_dates": c0_dates,
        }

    combos: dict[str, dict[str, Any]] = {}
    for fk, nm in [
        ("F1_20CM_INST_D3_SW", "C0_FILL_F1_D3_SW"),
        ("F1_20CM_INST_D4_UNCAP", "C0_FILL_F1_D4_UNCAP"),
        ("F1_20CM_INST_D3_SWITCH", "C0_FILL_F1_D3_SWITCH"),
        ("F2_TAPE_PROMPT_D5", "C0_FILL_F2_PROMPT"),
        ("F2_TAPE_EWDD20_D5", "C0_FILL_F2_EWDD20"),
        ("F3_GROWTH_ROT_PROMPT", "C0_FILL_F3_PROMPT"),
        ("F3_GROWTH_ROT_REBUILT", "C0_FILL_F3_REBUILT"),
        ("F3_L48_ROT_NOBAN11", "C0_FILL_F3_L48NOBAN11"),
        ("F4_LOW_BASE_ZT_STRICT", "C0_FILL_F4_STRICT"),
        ("F4_PEAK2_ZT", "C0_FILL_F4_PEAK2"),
    ]:
        combos[nm] = _make_empty_fill(fk, rot_swap=False)
    combos["C0_FILL_F3_REBUILT_D4SWAP"] = _make_empty_fill("F3_GROWTH_ROT_REBUILT", rot_swap=True)
    combos["C0_FILL_F3_L48NOBAN11_D4SWAP"] = _make_empty_fill("F3_L48_ROT_NOBAN11", rot_swap=True)

    # Multi-filler priority: L5_C0 > F2 (systemic spring) > F3 (growth ROT)
    for f2_k, nm in [("F2_TAPE_EWDD20_D5", "C0_FILL_F2EW_F3L48"), ("F2_TAPE_PROMPT_D5", "C0_FILL_F2P_F3L48")]:
        sp2, sp3 = standalones[f2_k], standalones["F3_L48_ROT_NOBAN11"]
        gap = df["t1_open_gap_pct"].to_numpy()
        m2 = m_empty_c0 & (sp2["sc"] >= 95.0) & (gap >= sp2["slo"]) & (gap <= sp2["shi"])
        d_has_2 = df["date"].astype(str).isin(set(df.loc[m2, "date"].astype(str))).to_numpy()
        m3 = m_empty_c0 & (~d_has_2) & (sp3["sc"] >= 95.0) & (gap >= -2.0) & (gap <= 4.5)
        c0_bad = (sc_c0 >= 95.0) & ((gap < -2.0) | (gap > 4.5))
        c_sc = np.where((sc_c0 >= 95.0) & (~c0_bad), sc_c0, np.where(m2, sp2["sc"], np.where(m3, sp3["sc"], -1e9)))
        c_hd = np.where(sc_c0 >= 95.0, hd_c0, np.where(m2, sp2["hd"], sp3["hd"])).astype(np.int16)
        c_tr = np.where(sc_c0 >= 95.0, tr_c0, np.where(m2, 1, 0)).astype(np.int32)
        c_tie = np.where(sc_c0 >= 95.0, tie_c0, np.where(m3, sp3["tie"], 0.0)).astype(np.float64)
        c_er = np.where(m2, sp2["er"], np.nan)
        c_ed = np.where(m2, sp2["ed"], -1).astype(np.int16)
        combos[nm] = {
            "sc": c_sc, "hd": c_hd, "tr": c_tr, "tie": c_tie, "veto": None,
            "slo": -19.9, "shi": 6.0, "er": c_er, "ed": c_ed,
            "hold_desc": "C0+F2+F3", "group": "EmptyFill",
            "rot_swap": False, "is_rot_row": m3, "c0_dates": c0_dates,
        }

    all_specs = {**standalones, **combos}
    aux_meta = {"sc_c0": sc_c0, "c0_dates": c0_dates, "er3": er3, "ed3": ed3, "er4": er4, "ed4": ed4, "er5": er5, "ed5": ed5}
    return df, all_specs, aux_meta


def _sim_1slot_rot_swap_run(
    px: dict[str, Any], df: pd.DataFrame, sp: dict[str, Any], i0: int, i1_cut: int,
    p_drop: float = 0.0, seed: int = 42,
) -> dict[str, Any]:
    """Single-slot replay with ROT-only D4..6 < 0% conditional swap into non-ROT L5_C0."""
    dates, c300 = px["dates"], px["c300_c"]
    t1, _, sig_ti, _, _, hd_v, jj = ref._pick_and_sort_pool(
        df, sp["sc"], sp["hd"], sp["er"], sp["ed"], sp["slo"], sp["shi"], 95.0, sp["tr"], sp["tie"], sp["veto"], i1_cut,
    )
    is_rot_row = sp["is_rot_row"]
    c0_tis = {int(px["d2i"][d]) for d in sp["c0_dates"] if d in px["d2i"]}
    ht, ao, ac_ff, is_zt, sell_o = px["ht"], px["ao"], px["ac_ff"], px["is_zt"], px["sellable_open"]
    c_buy, c_sell = calc_fee_rates(30.0)
    rng = np.random.default_rng(seed) if p_drop > 0.0 else None
    cash, pos, last_ex = 1.0, None, -999
    T_w = i1_cut - i0 + 1
    dr, hf = np.zeros(T_w, dtype=np.float64), np.zeros(T_w, dtype=np.float64)
    trades: list[dict[str, Any]] = []

    for wt, t in enumerate(range(i0, i1_cut + 1)):
        prev_eq = 1.0 if wt == 0 else (cash if pos is None else pos["sh"] * pos["last_ac"])
        if pos is not None and pos["pending"]:
            m = pos["m"]
            if ht[t, m] and sell_o[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                ex_px = float(ao[t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                trades.append({"entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[t]), "ret": proc / pos["cb"] - 1.0})
                cash = proc
                was_sw = pos["swapped"]
                pos = None
                last_ex = t - 1 if was_sw else t
        if t < i1_cut and pos is None and (t - last_ex >= 1) and (t in t1):
            ds_t = str(dates[t])
            if not (ref.CUTOFF_924_LO <= ds_t <= ref.CUTOFF_924_HI):
                if not (rng is not None and rng.random() < p_drop):
                    r0 = t1[t]
                    if int(sig_ti[r0]) >= i0:
                        m = int(jj[r0])
                        px_e = float(ao[t, m])
                        pos = {
                            "m": m, "ent_t": t, "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e,
                            "last_ac": px_e, "pk": 0.0, "pending": False, "hb": int(hd_v[r0]),
                            "is_rot": bool(is_rot_row[r0]), "swapped": False,
                        }
                        cash = 0.0
        if pos is not None:
            m = pos["m"]
            hf[wt] = 1.0
            cur_ac = float(ac_ff[t, m]) if (ht[t, m] and np.isfinite(ac_ff[t, m]) and ac_ff[t, m] > 0) else pos["last_ac"]
            pos["last_ac"] = cur_ac
            end_eq = pos["sh"] * cur_ac
            if t == i1_cut:
                proc = end_eq * (1.0 - c_sell)
                trades.append({"entry_date": str(dates[pos["ent_t"]]), "exit_date": str(dates[t]), "ret": proc / pos["cb"] - 1.0})
                end_eq = proc
            elif not pos["pending"]:
                cr = cur_ac / pos["px_in"] - 1.0
                pos["pk"] = max(pos["pk"], cr)
                age = t - pos["ent_t"] + 1
                zt_d = bool(is_zt[t, m])
                if not (zt_d and age < pos["hb"] + 3):
                    win = ac_ff[max(0, t - 4) : t + 1, m]
                    fin = np.isfinite(win) & (win > 0)
                    m5 = float(np.mean(win[fin])) if fin.sum() >= 3 else cur_ac
                    if (not zt_d and age >= 4 and pos["pk"] >= 0.20 and cr < pos["pk"] - 0.09 and cur_ac < m5 * 0.998) or (age >= pos["hb"]):
                        pos["pending"] = True
                if (not pos["pending"]) and pos["is_rot"] and (not zt_d) and (age in (4, 5, 6)) and (cr < 0.0) and (t in c0_tis):
                    pos["pending"] = True
                    pos["swapped"] = True
        else:
            end_eq = cash
        dr[wt] = end_eq / max(prev_eq, 1e-12) - 1.0
    return ref._slice_metrics(dates[i0 : i1_cut + 1], dr, hf, c300[i0 : i1_cut + 1], pd.DataFrame(trades), str(dates[i0]), str(dates[i1_cut]))


def eval_2slot_partner(
    px: dict[str, Any], df: pd.DataFrame, sp1: dict[str, Any], sp2: dict[str, Any],
    p30_1: np.ndarray, p30_2: np.ndarray, n_days_u: int,
    l48_p5_ref: dict[str, list[float]] | None, end_date: str = "2026-12-02",
) -> dict[str, Any]:
    """Evaluate independent 2-Slot pairing (Slot 1 = L5_C0 50%, Slot 2 = Filler 50%)."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0 = int(np.searchsorted(dates, "2021-01-04", side="left"))
    i0_val = int(np.searchsorted(dates, "2024-01-01", side="left"))
    i0_o26 = int(np.searchsorted(dates, "2026-01-01", side="left"))

    _, p1, sig_ti, _, _, hd1_v, jj = ref._pick_and_sort_pool(df, sp1["sc"], sp1["hd"], sp1["er"], sp1["ed"], sp1["slo"], sp1["shi"], 95.0, sp1["tr"], sp1["tie"], sp1["veto"], i1_cut)
    _, p2, _, _, _, hd2_v, _ = ref._pick_and_sort_pool(df, sp2["sc"], sp2["hd"], sp2["er"], sp2["ed"], sp2["slo"], sp2["shi"], 95.0, sp2["tr"], sp2["tie"], sp2["veto"], i1_cut)

    t_cache: dict[tuple[int, int, int, float], tuple[int, np.ndarray, float]] = {}

    def _sim(i_start: int, rt_bps: float, p_drop: float, seed: int) -> dict[str, Any]:
        c_buy, c_sell = calc_fee_rates(rt_bps)
        c_b30, c_s30 = calc_fee_rates(30.0)
        f_fee = ((1.0 - c_sell) / (1.0 - c_s30)) * ((1.0 + c_b30) / (1.0 + c_buy)) if abs(rt_bps - 30.0) > 1e-6 else 1.0
        T_w = i1_cut - i_start + 1
        slot_dr = np.zeros((2, T_w), dtype=np.float64)
        slot_act = np.zeros((2, T_w), dtype=bool)
        busy, held_j = [-1, -1], [-1, -1]
        trades: list[dict[str, Any]] = []
        rng = np.random.default_rng(seed) if p_drop > 0.0 else None
        pools, hds = (p1, p2), (hd1_v, hd2_v)
        ers, eds = (sp1["er"], sp2["er"]), (sp1["ed"], sp2["ed"])
        for t in range(i_start, i1_cut):
            ds_t = str(dates[t])
            if ref.CUTOFF_924_LO <= ds_t <= ref.CUTOFF_924_HI:
                continue
            for k in (0, 1):
                if t <= busy[k] or t not in pools[k]:
                    continue
                if rng is not None and rng.random() < p_drop:
                    continue
                other_j = held_j[1 - k] if busy[1 - k] >= t else -1
                chosen = -1
                for rid in pools[k][t]:
                    if int(sig_ti[rid]) >= i_start and int(jj[rid]) != other_j:
                        chosen = int(rid)
                        break
                if chosen < 0:
                    continue
                m = int(jj[chosen])
                h_k = int(hds[k][chosen])
                key = (t, chosen, h_k, float(rt_bps))
                if key not in t_cache:
                    er_v = float(ers[k][chosen]) if (ers[k] is not None and np.isfinite(ers[k][chosen])) else None
                    ed_v = int(eds[k][chosen]) if (eds[k] is not None and eds[k][chosen] > 0) else None
                    if er_v is not None and abs(rt_bps - 30.0) > 1e-6:
                        er_v = (1.0 + er_v) * f_fee - 1.0
                    t_cache[key] = ref._trace_trade_px(px, m, t, i1_cut, h_k, float(px["ao"][t, m]), c_buy, c_sell, er_v, ed_v)
                ex_t, d_rets, net_r = t_cache[key]
                dur = min(len(d_rets), i1_cut - t + 1)
                slot_dr[k, t - i_start : t - i_start + dur] = d_rets[:dur]
                slot_act[k, t - i_start : t - i_start + dur] = True
                busy[k] = int(ex_t)
                held_j[k] = m
                trades.append({"entry_date": ds_t, "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": float(net_r)})
        p_dr = np.mean(slot_dr, axis=0)
        p_hf = np.any(slot_act, axis=0).astype(np.float64)
        tr_df = pd.DataFrame(trades)
        d_sub, c_sub = dates[i_start : i1_cut + 1], c300[i_start : i1_cut + 1]
        return {
            nm: ref._slice_metrics(d_sub, p_dr, p_hf, c_sub, tr_df, lo, hi)
            for nm, lo, hi in [("TRAIN", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31"),
                               ("OOS26", "2026-01-01", str(dates[i1_cut])), ("FULL", "2021-01-04", str(dates[i1_cut]))]
        }

    s2_30 = _sim(i0, 30.0, 0.0, 42)
    s2_120 = _sim(i0, 120.0, 0.0, 42)
    runs_f = [_sim(i0, 30.0, 0.05, 42 + s)["FULL"]["mult"] for s in range(50)]
    runs_v = [_sim(i0_val, 30.0, 0.05, 42 + s)["FULL"]["mult"] for s in range(50)]
    runs_o = [_sim(i0_o26, 30.0, 0.05, 42 + s)["OOS26"]["mult"] for s in range(50)]

    ew_p30 = 0.5 * (p30_1 + p30_2)
    hf_ew = ((np.abs(p30_1) > 0) | (np.abs(p30_2) > 0)).astype(np.float64)
    d_cut, c_cut = dates[: i1_cut + 1], c300[: i1_cut + 1]
    empty_t = pd.DataFrame(columns=["entry_date", "exit_date", "ret"])
    ew_m: dict[str, Any] = {"n_signal_days": n_days_u}
    for nm, lo, hi in [("TRAIN", "2021-01-04", "2023-12-31"), ("VAL", "2024-01-01", "2025-12-31"),
                       ("OOS26", "2026-01-01", str(d_cut[-1])), ("FULL", "2021-01-04", str(d_cut[-1]))]:
        ew_m[f"{nm}_30"] = ref._slice_metrics(d_cut, ew_p30, hf_ew, c_cut, empty_t, lo, hi)
        ew_m[f"{nm}_120"] = s2_120[nm]
    ref_f = np.asarray(l48_p5_ref["FULL"], dtype=np.float64) if l48_p5_ref else None
    mf = np.asarray(runs_f, dtype=np.float64)
    return {
        "EW_Top1": ew_m,
        "Ranking_Gradient": {"top1_mean_pct": 0.0, "top1_minus_pool_pct": 0.0},
        "MC50_Perturb5": {
            "FULL": {
                "Perturb5_Med": round(float(np.median(mf)), 2),
                "Perturb5_P10": round(float(np.percentile(mf, 10)), 2),
                "Perturb5_P90": round(float(np.percentile(mf, 90)), 2),
                "Perturb5_Ratio": round(float(np.percentile(mf, 10)) / max(float(s2_30["FULL"]["mult"]), 1e-9), 3),
                "Actual_Start0": s2_30["FULL"]["mult"], "Actual_Start0_Ex3": s2_30["FULL"]["ex3_mult"],
                "Actual_Start0_MDD": s2_30["FULL"]["mdd_pct"],
                "Beat_L48_Pct": round(float(np.mean(mf > ref_f) * 100.0), 1) if ref_f is not None else 0.0,
            },
            "VAL_OOS": {"Perturb5_Med": round(float(np.median(runs_v)), 2), "Perturb5_P10": round(float(np.percentile(runs_v, 10)), 2)},
            "OOS26": {"Perturb5_Med": round(float(np.median(runs_o)), 2), "Perturb5_P10": round(float(np.percentile(runs_o, 10)), 2)},
        },
        "TwoSlot": {"30bps": s2_30, "120bps": s2_120},
        "ThreeSlot": {"30bps": s2_30, "120bps": s2_120},
    }


def eval_spec_full(
    px: dict[str, Any], df: pd.DataFrame, sp: dict[str, Any],
    l48_p5_ref: dict[str, list[float]] | None, end_date: str = "2026-12-02",
) -> dict[str, Any]:
    """Evaluate any Stage 4 spec using l50_referee_ext (plus rot_swap 1-slot override if enabled)."""
    res = rext.evaluate_strategy_ext(
        df, sp["sc"], sp["hd"], exit_ret_vec=sp["er"], exit_days_vec=sp["ed"],
        sweet_lo=sp["slo"], sweet_hi=sp["shi"], thr=95.0,
        tier_vec=sp["tr"], tie_vec=sp["tie"], veto_mask=sp["veto"],
        px=px, l48_p5_ref=l48_p5_ref, end_date=end_date, return_vectors=True,
    )
    if sp["er"] is not None:
        hd_arr = np.asarray(sp["hd"], dtype=np.int16)
        fwd_l41 = np.select(
            [hd_arr == 8, hd_arr == 15, hd_arr == 20],
            [df["fwd_l41exit_8d_net30"].to_numpy(np.float64),
             df["fwd_l41exit_15d_net30"].to_numpy(np.float64),
             df["fwd_l41exit_20d_net30"].to_numpy(np.float64)],
            default=df["fwd_l41exit_10d_net30"].to_numpy(np.float64),
        )
        ref_r = np.where(np.isfinite(sp["er"]), sp["er"], fwd_l41)
        dates = px["dates"]
        i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
        t1_by_ent, _, _, _, _, _, _ = ref._pick_and_sort_pool(
            df, sp["sc"], sp["hd"], sp["er"], sp["ed"], sp["slo"], sp["shi"], 95.0, sp["tr"], sp["tie"], sp["veto"], i1_cut,
        )
        vals = [float(ref_r[r0]) * 100.0 for et, r0 in t1_by_ent.items() if np.isfinite(ref_r[r0]) and not (ref.CUTOFF_924_LO <= str(dates[et]) <= ref.CUTOFF_924_HI)]
        if vals:
            res["Ranking_Gradient"]["top1_mean_pct"] = round(float(np.mean(vals)), 3)
    if sp.get("rot_swap"):
        dates, c300 = px["dates"], px["c300_c"]
        i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
        i0_f = int(np.searchsorted(dates, "2021-01-04", side="left"))
        i0_v = int(np.searchsorted(dates, "2024-01-01", side="left"))
        i0_o = int(np.searchsorted(dates, "2026-01-01", side="left"))
        ref_f = np.asarray(l48_p5_ref["FULL"], dtype=np.float64) if l48_p5_ref else None
        for tag, i0_w in [("FULL", i0_f), ("VAL_OOS", i0_v), ("OOS26", i0_o)]:
            act = _sim_1slot_rot_swap_run(px, df, sp, i0_w, i1_cut, 0.0, 42)
            runs = [_sim_1slot_rot_swap_run(px, df, sp, i0_w, i1_cut, 0.05, 42 + s)["mult"] for s in range(50)]
            m_arr = np.asarray(runs, dtype=np.float64)
            med, p10, p90 = float(np.median(m_arr)), float(np.percentile(m_arr, 10)), float(np.percentile(m_arr, 90))
            res["MC50_Perturb5"][tag] = {
                "Perturb5_Med": round(med, 2), "Perturb5_P10": round(p10, 2), "Perturb5_P90": round(p90, 2),
                "Perturb5_Ratio": round(p10 / max(float(act["mult"]), 1e-9), 3),
                "Actual_Start0": act["mult"], "Actual_Start0_Ex3": act["ex3_mult"], "Actual_Start0_MDD": act["mdd_pct"],
                "Beat_L48_Pct": round(float(np.mean(m_arr > ref_f) * 100.0), 1) if (tag == "FULL" and ref_f is not None) else 0.0,
            }
    return res


def _corr_pair(p_a: np.ndarray, p_b: np.ndarray, dates: np.ndarray, lo: str, hi: str) -> float:
    m = (dates >= lo) & (dates <= hi) & ~((dates >= ref.CUTOFF_924_LO) & (dates <= ref.CUTOFF_924_HI))
    a, b = p_a[m], p_b[m]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


def _flatten_row(
    name: str, group: str, hold_desc: str, res: dict[str, Any],
    p30_c0: np.ndarray | None = None, d_c0: set[str] | None = None, dates_cut: np.ndarray | None = None,
) -> dict[str, Any]:
    ew = res["EW_Top1"]
    p5f = res["MC50_Perturb5"]["FULL"]
    p5v = res["MC50_Perturb5"]["VAL_OOS"]
    p5o = res["MC50_Perturb5"]["OOS26"]
    s2 = res["TwoSlot"]["30bps"]
    s2_120 = res["TwoSlot"]["120bps"]
    rg = res["Ranking_Gradient"]
    corr_full, corr_vo, jacc = 1.0, 1.0, 1.0
    if p30_c0 is not None and "_ew_p30" in res and dates_cut is not None and d_c0 is not None:
        p_x = res["_ew_p30"]
        corr_full = _corr_pair(p_x, p30_c0, dates_cut, "2021-01-04", str(dates_cut[-1]))
        corr_vo = _corr_pair(p_x, p30_c0, dates_cut, "2024-01-01", str(dates_cut[-1]))
        dx = set(res.get("_sig_entry_dates") or [])
        jacc = round(len(dx & d_c0) / max(len(dx | d_c0), 1), 3)
    return {
        "Group": group, "Model": name, "Hold": hold_desc, "nDays": ew["n_signal_days"],
        "EW_TR": ew["TRAIN_30"]["mult"], "EW_VAL": ew["VAL_30"]["mult"],
        "EW_OOS26": ew["OOS26_30"]["mult"], "EW_FULL": ew["FULL_30"]["mult"],
        "EW_120": ew["FULL_120"]["mult"], "EW_WR": ew["FULL_30"]["wr_pct"],
        "EW_WR26": ew["OOS26_30"]["wr_pct"], "EW_MDD": ew["FULL_30"]["mdd_pct"],
        "P5_Med": p5f["Perturb5_Med"], "P5_P10": p5f["Perturb5_P10"], "P5_Ratio": p5f["Perturb5_Ratio"],
        "VAL_P5_Med": p5v["Perturb5_Med"], "OOS26_P5_Med": p5o["Perturb5_Med"],
        "Act_1S": p5f["Actual_Start0"], "Act_MDD": p5f["Actual_Start0_MDD"],
        "2S_FULL": s2["FULL"]["mult"], "2S_VAL": s2["VAL"]["mult"], "2S_OOS26": s2["OOS26"]["mult"],
        "2S_MDD": s2["FULL"]["mdd_pct"], "2S_Cal": s2["FULL"]["calmar"], "2S_120": s2_120["FULL"]["mult"],
        "Top1_Mean": rg["top1_mean_pct"], "Corr_C0": corr_full, "CorrVO_C0": corr_vo, "Jacc_C0": jacc,
    }


def verify_trunc_2024_stage4(
    df_full: pd.DataFrame, df_orig_raw: pd.DataFrame, specs_full: dict[str, dict[str, Any]], keys_to_check: list[str],
) -> dict[str, Any]:
    """Verify strictly <= 2024-12-31 truncation gives 100% bit-identical scores & picks for surviving fillers."""
    px_t = ref._get_px("2024-12-31")
    i1_t = len(px_t["dates"]) - 1
    df_t_orig = df_orig_raw[df_orig_raw["date"] <= "2024-12-31"].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    p4_t = fit_4peak_train_stats(df_t_orig)
    df_t, specs_t, _ = build_stage4_specs(df_t_orig, px_t, i1_t, p4_t, "2024-12-31")
    m_f24 = (df_full["date"].astype(str) <= "2024-12-31").to_numpy()
    dates_t = df_t["date"].astype(str).to_numpy()
    c6_t = df_t["code6"].astype(str).to_numpy()
    gap_t = df_t["t1_open_gap_pct"].to_numpy()
    buy_t = df_t["buyable_t1o"].to_numpy() == 1
    out: dict[str, Any] = {}
    for nm in keys_to_check:
        sp_f, sp_t = specs_full[nm], specs_t[nm]
        sc_f24 = np.asarray(sp_f["sc"], dtype=np.float64)[m_f24]
        sc_t24 = np.asarray(sp_t["sc"], dtype=np.float64)
        # Verify identical row counts up to 2024-12-31
        assert len(sc_f24) == len(sc_t24), f"Row mismatch {nm}: {len(sc_f24)} vs {len(sc_t24)}"
        diff = float(np.max(np.abs(np.where(sc_f24 > -1e8, sc_f24, 0.0) - np.where(sc_t24 > -1e8, sc_t24, 0.0))))
        m_g = buy_t & (gap_t >= sp_t["slo"]) & (gap_t <= sp_t["shi"])
        p1 = pd.DataFrame({"d": dates_t[(sc_f24 >= 95.0) & m_g], "sc": sc_f24[(sc_f24 >= 95.0) & m_g], "c": c6_t[(sc_f24 >= 95.0) & m_g]}).sort_values(["d", "sc", "c"], ascending=[True, False, True]).drop_duplicates("d")
        p2 = pd.DataFrame({"d": dates_t[(sc_t24 >= 95.0) & m_g], "sc": sc_t24[(sc_t24 >= 95.0) & m_g], "c": c6_t[(sc_t24 >= 95.0) & m_g]}).sort_values(["d", "sc", "c"], ascending=[True, False, True]).drop_duplicates("d")
        picks_ok = bool(p1.reset_index(drop=True).equals(p2.reset_index(drop=True)))
        out[nm] = {"max_score_diff": round(diff, 10), "picks_ok": picks_ok, "pass": bool(diff < 1e-6 and picks_ok)}
    del df_t, df_t_orig, specs_t
    gc.collect()
    return out


def _sim_live_trade_through_1209(
    ad_sub: pd.DataFrame, cal_ext: list[str], sig_date: str, c6: str, hb: int,
    c_buy: float, c_sell: float, fixed_d_close: int | None = None,
) -> dict[str, Any]:
    """Compute exact T+1 open, model exit (<= 2026-12-09), and MTM return through 2026-12-09 close."""
    tk = f"{c6}.{'SH' if c6.startswith(('6', '9')) else 'SZ'}"
    g = ad_sub[ad_sub["ticker"] == tk].sort_values("ds").reset_index(drop=True)
    if g.empty or sig_date not in cal_ext:
        return {"entry_date": "", "status": "NO_DATA"}
    si = cal_ext.index(sig_date)
    if si + 1 >= len(cal_ext):
        return {"entry_date": "", "status": "NO_T1"}
    ent_d = cal_ext[si + 1]
    idx_e_arr = np.flatnonzero(g["ds"].to_numpy() == ent_d)
    if not len(idx_e_arr):
        return {"entry_date": ent_d, "status": "SUSPENDED_T1"}
    ei = int(idx_e_arr[0])
    qr = np.where(g["close"] > 0, np.where(g["adj_close"].notna() & (g["adj_close"] > 0), g["adj_close"], g["close"]) / g["close"], 1.0)
    ao = (g["open"].to_numpy(np.float64) * qr)
    ac = np.where(g["adj_close"].notna() & (g["adj_close"] > 0), g["adj_close"], g["close"]).astype(np.float64)
    cl_raw = g["close"].to_numpy(np.float64)
    qf = np.where(g["qfq_factor"].notna() & (g["qfq_factor"] > 0), g["qfq_factor"], 1.0 / np.maximum(qr, 1e-6)).astype(np.float64)
    hi_raw, lo_raw = g["high"].to_numpy(np.float64), g["low"].to_numpy(np.float64)
    pac = ac[ei - 1] if ei > 0 else ao[ei]
    px_in = float(ao[ei])
    gap_pct = round((px_in / pac - 1.0) * 100.0, 2) if pac > 0 else 0.0
    c_last = float(ac[-1])
    d_last = str(g["ds"].iat[-1])
    mtm_gross = (c_last / px_in - 1.0) * 100.0
    mtm_net = ((c_last * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0) * 100.0

    # Check fixed D-close or L4.1 exit <= 2026-12-09
    ex_d, ex_ret_net, status = "", np.nan, f"OPEN_MTM_{d_last}"
    lim = 0.20 if c6.startswith(("300", "301", "688", "689")) else 0.10
    if fixed_d_close is not None:
        tgt = ei + fixed_d_close - 1
        if tgt < len(g):
            ex_px = float(ac[tgt])
            ex_d = str(g["ds"].iat[tgt])
            ex_ret_net = ((ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0) * 100.0
            status = f"CLOSED_D{fixed_d_close}"
    else:
        pk, pending = 0.0, False
        for k in range(ei, len(g)):
            if pending and float(g["volume"].iat[k]) > 0:
                ex_px = float(ao[k])
                ex_d = str(g["ds"].iat[k])
                ex_ret_net = ((ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0) * 100.0
                status = "CLOSED_L41"
                break
            cur_ac = float(ac[k])
            cr = cur_ac / px_in - 1.0
            pk = max(pk, cr)
            age = k - ei + 1
            ref_p = float(ac[k - 1] * qf[k]) if k > 0 else cl_raw[k]
            zt_px = np.floor(ref_p * (1.0 + lim) * 100.0 + 0.5 + 1e-9) / 100.0
            zt_d = bool(cl_raw[k] >= zt_px - 0.005)
            if not (zt_d and age < hb + 3):
                win = ac[max(0, k - 4) : k + 1]
                m5 = float(np.mean(win)) if len(win) >= 3 else cur_ac
                if (not zt_d and age >= 4 and pk >= 0.20 and cr < pk - 0.09 and cur_ac < m5 * 0.998) or (age >= hb):
                    pending = True
    return {
        "entry_date": ent_d, "entry_open": round(float(g["open"].iat[ei]), 2),
        "prev_close": round(float(g["close"].iat[ei - 1]), 2) if ei > 0 else np.nan,
        "open_gap_pct": gap_pct, "in_sweet_gap": int(-2.0 <= gap_pct <= 4.5),
        "close_1209": round(float(g["close"].iat[-1]), 2),
        "mtm_1209_gross_pct": round(mtm_gross, 2), "mtm_1209_net30_pct": round(mtm_net, 2),
        "model_exit_date": ex_d, "model_exit_net30_pct": (round(ex_ret_net, 2) if np.isfinite(ex_ret_net) else np.nan),
        "status": status,
    }


def build_live_week_audit(
    df_full: pd.DataFrame, specs_full: dict[str, dict[str, Any]], p4_stats: list[tuple[float, float]],
) -> pd.DataFrame:
    """Audit ALL 2026-11-09..2026-12-08 daily Top-1 picks & spotlight stocks through 2026-12-09 close."""
    for p in (str(PROD_DIR), str(D1_DIR), str(OV_TOOL_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import l41_live_engine as l41  # noqa: E402
    import l46_rules as l46  # noqa: E402
    import l48_attention_rules as l48  # noqa: E402
    import build_zsxq_pit_theme_overlay as bov  # noqa: E402

    ad_sub = pd.read_parquet(
        DATA_DIR / "cn_hk_price_db/a_daily.parquet",
        columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "qfq_factor"],
        filters=[("date", ">=", pd.Timestamp("2026-10-20")), ("date", "<=", pd.Timestamp("2026-12-09"))],
    )
    ad_sub["ds"] = pd.to_datetime(ad_sub["date"]).dt.strftime("%Y-%m-%d")
    cal_ext = sorted(ad_sub["ds"].unique().tolist())
    max_ad_date = cal_ext[-1]

    # Load sanity panel (2026-12-03..2026-12-08) and score L5_B / L5_C1 / L5_C2
    df_san = pd.read_parquet(OUT_DIR / "l50_sanity_20261208.parquet")
    b_san = score_l5b_4peak(df_san, p4_stats)
    c1_san = score_l5c_surgical_l48(df_san, b_san["z2"])
    # Check F1 on 2026-11-09..12-08 from stock_flow_chip_pit
    sf_dec = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "mkt", "is_st", "listed_days", "is_zt", "is_yizi", "amt_yi", "lhb_inst_net_yi", "reg_risk_10d"],
        filters=[("date", ">=", "2026-11-09"), ("date", "<=", "2026-12-08")],
    )
    sf_dec["ds"] = sf_dec["date"].astype(str).str[:10]
    sf_dec["c6"] = sf_dec["code6"].astype(str).str.zfill(6)
    f1_live = sf_dec[
        (sf_dec["mkt"] == "20cm") & (~sf_dec["is_st"].fillna(True)) & (sf_dec["listed_days"] >= 20)
        & (sf_dec["is_zt"] == 1) & (sf_dec["is_yizi"] == 0) & (sf_dec["lhb_inst_net_yi"] >= 0.799) & (sf_dec["reg_risk_10d"] == 0)
    ].sort_values(["ds", "lhb_inst_net_yi"], ascending=[True, False])

    # Run live L4.8 & L4.7 for 2026-12-01..2026-12-08 BEFORE importing astock_data_layer (which installs yfinance guard)
    dec_ds = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08"]
    env = l41.build_l41_env(as_of_date="2026-12-08", eval_dates=dec_ds, warmup_cal_days=580, allow_live_fetch=False)
    aux = l46.build_l46_aux_ctx(env, "2026-12-08")
    l48_ctx = l48.build_l48_ctx("2026-12-08")
    live_l48: dict[str, list[dict[str, Any]]] = {}
    live_l47: dict[str, list[dict[str, Any]]] = {}
    for ds in dec_ds:
        ov_p = Path(f"/tmp/ov_{ds.replace('-', '')}.parquet")
        if not ov_p.exists():
            bov.build_overlay(as_of=ds, k_thr=3, min_share=0.15, out_overlay=ov_p, out_master_shadow=None)
        r48 = l41.score_day(env, ds, apply_t1_open_filter=False, aux=aux, overlay_pq=ov_p, l48_ctx=l48_ctx, apply_l48=True)
        r47 = l41.score_day(env, ds, apply_t1_open_filter=False, aux=aux, overlay_pq=ov_p, apply_l48=False)
        live_l48[ds] = r48["passed"]
        live_l47[ds] = r47["passed"]

    import astock_data_layer as adl
    spot_c6 = ["688795", "688257", "300394", "688041", "300568", "300757", "688025", "688200"]
    live_q = adl.get_batch_prices(spot_c6)
    for c6 in spot_c6:
        tk = f"{c6}.{'SH' if c6.startswith(('6', '9')) else 'SZ'}"
        ad_c = float(ad_sub[(ad_sub["ticker"] == tk) & (ad_sub["ds"] == max_ad_date)]["close"].iloc[0])
        em_p = float((live_q.get(c6) or {}).get("price", np.nan))
        if np.isfinite(em_p) and abs(ad_c - em_p) > 0.05:
            print(f"[WARN 12-09 price diff] {c6}: a_daily={ad_c} vs adl={em_p}")

    c_buy, c_sell = calc_fee_rates(30.0)
    rows_out: list[dict[str, Any]] = []
    sig_dates = [d for d in cal_ext if "2026-11-09" <= d <= "2026-12-08"]

    def _add_pick(model_nm: str, d_sig: str, c6: str, nm: str, br: str, sc: float, hb: int, rk: int, fix_d: int | None = None, note: str = "") -> None:
        sim = _sim_live_trade_through_1209(ad_sub, cal_ext, d_sig, c6, hb, c_buy, c_sell, fixed_d_close=fix_d)
        rows_out.append({
            "signal_date": d_sig, "model": model_nm, "rank": rk, "code6": c6, "name": nm,
            "branch": br, "score": round(float(sc), 2), "hold_base": hb, "note": note, **sim,
        })

    # Precompute master panel F2..F4 & C0/L4.8 up to 2026-12-01
    for d in sig_dates:
        # 1. L4.8_BASE & L5_C0_NO_ROT
        if d <= "2026-12-01":
            m_d = (df_full["date"].astype(str) == d).to_numpy()
            for m_nm, sp_k in [("L4.8_BASE", "L4.8_BASE"), ("L5_C0_NO_ROT", "L5_C0_NO_ROT"), ("F3_L48_ROT_NOBAN11", "F3_L48_ROT_NOBAN11"), ("F4_PEAK2_ZT", "F4_PEAK2_ZT")]:
                sp = specs_full[sp_k]
                m_ok = m_d & (sp["sc"] >= 95.0)
                if sp["veto"] is not None:
                    m_ok &= (~sp["veto"])
                idxs = np.flatnonzero(m_ok)
                if len(idxs):
                    tr_v = sp["tr"][idxs]
                    tie_v = np.zeros(len(idxs)) if sp["tie"] is None else np.nan_to_num(sp["tie"][idxs], nan=0.0)
                    c6_v = df_full["code6"].astype(str).to_numpy()[idxs]
                    ord_i = idxs[np.lexsort((c6_v, -tie_v, -sp["sc"][idxs], -tr_v))]
                    for rk_i, r_idx in enumerate(ord_i[:2], 1):
                        br_v = str(df_full["br_l48"].iat[r_idx]) if m_nm in ("L4.8_BASE", "L5_C0_NO_ROT") else m_nm
                        _add_pick(m_nm, d, str(df_full["code6"].iat[r_idx]), str(df_full["name"].iat[r_idx]), br_v, float(sp["sc"][r_idx]), int(sp["hd"][r_idx]), rk_i)
        else:
            for rk_i, r in enumerate(live_l48.get(d, [])[:2], 1):
                _add_pick("L4.8_BASE", d, str(r["code"]).zfill(6), str(r["name"]), str(r["branch"]), float(r["score"]), int(r["hold_days"]), rk_i)
                if str(r["branch"]) != "ROT":
                    _add_pick("L5_C0_NO_ROT", d, str(r["code"]).zfill(6), str(r["name"]), str(r["branch"]), float(r["score"]), int(r["hold_days"]), rk_i)
            if d == "2026-12-08":
                for rk_i, r in enumerate(live_l47.get(d, [])[:2], 1):
                    _add_pick("L4.7_LIVE", d, str(r["code"]).zfill(6), str(r["name"]), str(r["branch"]), float(r["score"]), int(r["hold_days"]), rk_i)

        # 2. L5_C1_CLEAN & L5_C2_PLUS_ZT & L5_B_4PEAK
        if d <= "2026-12-02":
            sub_df = df_full[(df_full["date"].astype(str) == d) & (~df_full["is_extra_f1"])].reset_index(drop=True)
            b_d = score_l5b_4peak(sub_df, p4_stats)
            c1_d = score_l5c_surgical_l48(sub_df, b_d["z2"])
        else:
            sub_df = df_san[df_san["date"].astype(str) == d].reset_index(drop=True)
            m_s = (df_san["date"].astype(str) == d).to_numpy()
            b_d = {"sc_l5b": b_san["sc_l5b"][m_s], "hd_l5b": b_san["hd_l5b"][m_s], "z2": b_san["z2"][m_s]}
            c1_d = {k: v[m_s] for k, v in c1_san.items() if isinstance(v, np.ndarray)}
        ban11_s = sub_df["sw1"].isin(BAN_DEF_SW1).to_numpy()
        m_f2_s = (sub_df["is_20cm"].to_numpy() == 1) & (sub_df["amt_yi"].to_numpy() >= 2.0) & (sub_df["dd60"].to_numpy() <= -0.20) & (sub_df["upper_shadow"].to_numpy() < 0.25) & (sub_df["ret1"].to_numpy() >= 0.05) & (sub_df["is_zt"].to_numpy() == 0) & (sub_df["tox_90d_t1_0925"].to_numpy() == 0) & (sub_df["reg_risk_10d"].to_numpy() == 0) & ((sub_df["ew_dd20"].to_numpy() <= -0.07) | (sub_df["c3_dd120"].to_numpy() <= -0.08)) & (sub_df["mkt_up_ratio"].to_numpy() >= 0.72) & (sub_df["mkt_amt_ratio"].to_numpy() >= 1.05)
        sc_f2_s = np.where(m_f2_s, np.maximum(95.0 + sub_df["ret1"].to_numpy() - sub_df["sw2_r5"].to_numpy() - 0.5 * sub_df["dd20"].to_numpy() + 1.0, 95.0), -1e9)
        m_f3_s = (~ban11_s) & (sub_df["reg_dual"].to_numpy() == 1) & (sub_df["is_zt"].to_numpy() == 0) & (sub_df["is_yizi"].to_numpy() == 0) & (sub_df["tox_90d_t1_0925"].to_numpy() == 0) & (sub_df["reg_risk_10d"].to_numpy() == 0) & (sub_df["abps"].to_numpy() >= 2.5) & (sub_df["fund_full_cnt"].to_numpy() >= 35.0) & (sub_df["amp20"].to_numpy() >= 0.030) & (sub_df["real_turn_20d"].to_numpy() >= 1.0) & (sub_df["real_turn_20d"].to_numpy() <= 5.0) & (sub_df["brk_180d"].to_numpy() >= 0.86) & (sub_df["lhb_lasa_1d"].to_numpy() <= 14.0) & (sub_df["dist_ma20"].to_numpy() >= -0.01) & (sub_df["dist_ma60"].to_numpy() <= 0.18) & (sub_df["ret60"].to_numpy() <= 0.22)
        sc_f3_v = 25.0 * _clip01(sub_df["brk_180d"].to_numpy(), 0.86, 1.0) + 25.0 * _clip01(5.0 - sub_df["real_turn_20d"].to_numpy(), 0.0, 4.0) + 20.0 * (1.0 - 2.0 * np.abs(_clip01(sub_df["sw2_pct_r20"].to_numpy(), 0.20, 1.0) - 0.65)) + 15.0 * _clip01(0.18 - sub_df["dist_ma60"].to_numpy(), 0.0, 0.22) + 15.0 * _clip01(-sub_df["c3_dd120"].to_numpy(), 0.0, 0.14)
        sc_f3_s = np.where(m_f3_s & (sc_f3_v >= 72.0), 95.0 + (sc_f3_v - 72.0), -1e9)
        sc_f4_s = np.where(b_d["z2"] >= 62.0, 95.0 + (b_d["z2"] - 62.0), -1e9)
        for m_nm, sc_v, br_v, hd_v, tr_v, thr_v, fx_d in [
            ("L5_C1_CLEAN", c1_d["sc_c1"], c1_d["br_c1"], c1_d["hd_c1"], c1_d["tr_c1"], 95.0, None),
            ("L5_C2_PLUS_ZT", c1_d["sc_c2"], c1_d["br_c1"], c1_d["hd_c2"], c1_d["tr_c2"], 95.0, None),
            ("L5_B_4PEAK", b_d["sc_l5b"], np.full(len(sub_df), "4PEAK", dtype=object), b_d["hd_l5b"], np.zeros(len(sub_df), dtype=np.int32), 62.0, None),
            ("F2_TAPE_PROMPT_D5", sc_f2_s, np.full(len(sub_df), "F2_TAPE", dtype=object), np.full(len(sub_df), 5, dtype=np.int16), np.zeros(len(sub_df), dtype=np.int32), 95.0, 5),
            ("F3_GROWTH_ROT_REBUILT", sc_f3_s, np.full(len(sub_df), "F3_ROT", dtype=object), np.full(len(sub_df), 8, dtype=np.int16), np.zeros(len(sub_df), dtype=np.int32), 95.0, None),
            ("F4_PEAK2_ZT", sc_f4_s, np.full(len(sub_df), "F4_ZT", dtype=object), np.full(len(sub_df), 10, dtype=np.int16), np.zeros(len(sub_df), dtype=np.int32), 95.0, None),
        ]:
            if m_nm == "F4_PEAK2_ZT" and d <= "2026-12-01":
                continue
            idxs = np.flatnonzero(sc_v >= thr_v)
            if len(idxs):
                c6_v = sub_df["code6"].astype(str).to_numpy()[idxs]
                ord_i = idxs[np.lexsort((c6_v, -sc_v[idxs], -tr_v[idxs]))]
                for rk_i, r_idx in enumerate(ord_i[:2], 1):
                    _add_pick(m_nm, d, str(sub_df["code6"].iat[r_idx]), str(sub_df["name"].iat[r_idx]), str(br_v[r_idx]), float(sc_v[r_idx]), int(hd_v[r_idx]), rk_i, fix_d=fx_d)

        # 3. F1 live signals on d
        f1_d = f1_live[f1_live["ds"] == d]
        if not f1_d.empty:
            r0 = f1_d.iloc[0]
            _add_pick("F1_20CM_INST", d, str(r0["c6"]), str(r0["name"]), "F1_INST", float(r0["lhb_inst_net_yi"]), 3, 1, fix_d=3, note="D3_cls")

    # 4. Explicit Spotlight rows requested by Buwen
    hg_row = df_san[(df_san["date"].astype(str) == "2026-12-08") & (df_san["code6"] == "688041")]
    hg_sc = float(c1_san["sc_c1"][hg_row.index[0]]) if not hg_row.empty else 0.0
    spot_reqs = [
        ("SPOTLIGHT_1208", "2026-12-08", "688795", "摩尔线程", "L48_#1/C1_#2", 96.65, 15, 1),
        ("SPOTLIGHT_1208", "2026-12-08", "688257", "新锐股份", "L47_#1/L48_#2", 95.01, 15, 2),
        ("SPOTLIGHT_1208", "2026-12-08", "300394", "天孚通信", "C1_#1/B_#1", 112.60, 15, 3),
        ("SPOTLIGHT_1208", "2026-12-08", "688041", "海光信息", "WATCH_SEMI", max(hg_sc, 0.0), 15, 4),
        ("SPOTLIGHT_1201_03", "2026-12-01", "300568", "星源材质", "L48_#1", 97.04, 15, 1),
        ("SPOTLIGHT_1201_03", "2026-12-02", "300757", "罗博特科", "L48_#1", 103.65, 15, 1),
        ("SPOTLIGHT_1201_03", "2026-12-02", "688200", "华峰测控", "L48_#2", 100.70, 15, 2),
        ("SPOTLIGHT_1201_03", "2026-12-03", "688025", "杰普特", "L48_#1/C1_#1", 97.88, 15, 1),
    ]
    for m_nm, d_sig, c6, nm, br, sc, hb, rk in spot_reqs:
        _add_pick(m_nm, d_sig, c6, nm, br, sc, hb, rk, note="Explicit_Audit")

    return pd.DataFrame(rows_out)


def write_stage4_report(
    res_df: pd.DataFrame, live_df: pd.DataFrame, trunc_res: dict[str, Any], elapsed_s: float,
) -> None:
    """Write crisp, ruthlessly honest Stage 4 fillers & live-week 2026-12-09 report."""
    lines = [
        "# L5.0 Stage 4: Orthogonal Bear-Gap Fillers & Live-Week (2026-12-09) Audit",
        "",
        f"> **Strict Compliance**: Zero `yfinance`, zero financial valuation parameters, zero `fund_cnt_qoq`, SQLite `mode=ro`. Part 1 calibrated strictly on `TRAIN (2021-2023)` + `VAL (2024-2025)` then evaluated in ONE blind pass (`2021-01-04..2026-12-02` via `l50_referee_ext`, `30bps` primary + `120bps`). Part 2 audits realized returns through `2026-12-09` close (`a_daily.parquet` + `astock_data_layer`). Runtime: {elapsed_s:.1f}s.",
        "",
        "## 1. Part 1 Blind Comparison Table (Baselines, Standalone Fillers, Empty-Day Combos, & 2-Slot Pairs)",
        "",
        "| Group | Model | Hold | nDays | EW_TR | EW_VAL | EW_OOS26 | EW_FULL | EW_120 | EW_WR | P5_Med | P5_P10 | P5_Ratio | Act_1S | 2S_FULL | 2S_VAL | 2S_OOS26 | 2S_MDD | 2S_Cal | Top1_Mean | Corr_C0 | CorrVO_C0 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in res_df.iterrows():
        lines.append(
            f"| {r['Group']} | `{r['Model']}` | {r['Hold']} | {int(r['nDays'])} | "
            f"{r['EW_TR']:.2f}x | {r['EW_VAL']:.2f}x | {r['EW_OOS26']:.2f}x | {r['EW_FULL']:.2f}x | {r['EW_120']:.2f}x | {r['EW_WR']:.1f}% | "
            f"{r['P5_Med']:.2f}x | {r['P5_P10']:.2f}x | {r['P5_Ratio']:.3f} | {r['Act_1S']:.2f}x | "
            f"{r['2S_FULL']:.2f}x | {r['2S_VAL']:.2f}x | {r['2S_OOS26']:.2f}x | {r['2S_MDD']:.1f}% | {r['2S_Cal']:.2f} | "
            f"{r['Top1_Mean']:+.2f}% | {r['Corr_C0']:.3f} | {r['CorrVO_C0']:.3f} |"
        )

    lines.extend(["", "## 2. `trunc_2024-12-31` Zero-Leakage Parity Check", ""])
    for nm, st in trunc_res.items():
        lines.append(f"- `{nm}`: pass={st['pass']} (max_score_diff={st['max_score_diff']}, picks_ok={st['picks_ok']})")

    lines.extend([
        "", "## 3. Part 2 Live-Week Ground-Truth Audit (`2026-12-01..2026-12-09` Close)", "",
        "| SignalDate | Model | Rank | Code | Name | Branch | Score | EntryDate | Open | Gap% | Sweet | Close_1209 | MTM_Gross% | MTM_Net30% | ModelExit | Status |",
        "|---|---|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    sub_l = live_df[(live_df["signal_date"] >= "2026-12-01") | (live_df["model"].str.startswith("SPOTLIGHT"))].copy()
    for _, r in sub_l.iterrows():
        ex_s = f"{r['model_exit_date']}({r['model_exit_net30_pct']:+.2f}%)" if pd.notna(r["model_exit_net30_pct"]) else "-"
        mtm_g = f"{r['mtm_1209_gross_pct']:+.2f}%" if pd.notna(r["mtm_1209_gross_pct"]) else "-"
        mtm_n = f"{r['mtm_1209_net30_pct']:+.2f}%" if pd.notna(r["mtm_1209_net30_pct"]) else "-"
        gap_s = f"{r['open_gap_pct']:+.2f}%" if pd.notna(r["open_gap_pct"]) else "-"
        lines.append(
            f"| {r['signal_date']} | `{r['model']}` | {int(r['rank'])} | {r['code6']} | {r['name']} | {r['branch']} | "
            f"{r['score']:.2f} | {r['entry_date']} | {r['entry_open']} | {gap_s} | {int(r['in_sweet_gap']) if pd.notna(r['in_sweet_gap']) else 0} | "
            f"{r['close_1209']} | {mtm_g} | {mtm_n} | {ex_s} | {r['status']} |"
        )
    (OUT_DIR / "stage4_fillers_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    end_date = "2026-12-02"
    df_orig = pd.read_parquet(OUT_DIR / "l50_master_panel_2021_2026.parquet")
    bad = [c for c in df_orig.columns if any(k in c.lower() for k in FORBIDDEN_COLS)]
    assert not bad, f"Forbidden columns: {bad}"
    assert "yfinance" not in sys.modules, "D12 VIOLATION"

    px = ref._get_px(end_date)
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_cut = dates[: i1_cut + 1]
    p4_stats = fit_4peak_train_stats(df_orig)
    df_full, all_specs, aux_meta = build_stage4_specs(df_orig, px, i1_cut, p4_stats, end_date)
    print(f"[Build Done] rows={len(df_full)} (extra_F1={len(df_full)-len(df_orig)}) | elapsed={time.time()-t0:.1f}s")

    # Reference L4.8_BASE
    l48_res = eval_spec_full(px, df_full, all_specs["L4.8_BASE"], None, end_date)
    l48_p5_ref = l48_res["perturb5_raw_mults"]
    c0_res = eval_spec_full(px, df_full, all_specs["L5_C0_NO_ROT"], l48_p5_ref, end_date)
    p30_c0 = c0_res["_ew_p30"]
    d_c0 = set(c0_res["_sig_entry_dates"])

    all_res: dict[str, dict[str, Any]] = {"L4.8_BASE": l48_res, "L5_C0_NO_ROT": c0_res}
    rows_out: list[dict[str, Any]] = [
        _flatten_row("L4.8_BASE", "Base", all_specs["L4.8_BASE"]["hold_desc"], l48_res, p30_c0, d_c0, dates_cut),
        _flatten_row("L5_C0_NO_ROT", "Base", all_specs["L5_C0_NO_ROT"]["hold_desc"], c0_res, p30_c0, d_c0, dates_cut),
    ]

    for nm, sp in all_specs.items():
        if nm in ("L4.8_BASE", "L5_C0_NO_ROT"):
            continue
        res = eval_spec_full(px, df_full, sp, l48_p5_ref, end_date)
        all_res[nm] = res
        rows_out.append(_flatten_row(nm, sp["group"], sp["hold_desc"], res, p30_c0, d_c0, dates_cut))
        print(f"  [{sp['group']:10s}] {nm:28s}: EW_TR={res['EW_Top1']['TRAIN_30']['mult']:5.2f}x VAL={res['EW_Top1']['VAL_30']['mult']:5.2f}x OOS26={res['EW_Top1']['OOS26_30']['mult']:5.2f}x FULL={res['EW_Top1']['FULL_30']['mult']:5.2f}x | P5={res['MC50_Perturb5']['FULL']['Perturb5_Med']:6.2f}x | 2S={res['TwoSlot']['30bps']['FULL']['mult']:5.2f}x")

    # Independent 2-Slot pairings (Slot 1 = L5_C0, Slot 2 = Filler)
    pair_list = [
        ("S2_C0_PLUS_F1_D3SW", "F1_20CM_INST_D3_SW"),
        ("S2_C0_PLUS_F1_D4UN", "F1_20CM_INST_D4_UNCAP"),
        ("S2_C0_PLUS_F2_PROMPT", "F2_TAPE_PROMPT_D5"),
        ("S2_C0_PLUS_F2_EWDD20", "F2_TAPE_EWDD20_D5"),
        ("S2_C0_PLUS_F3_PROMPT", "F3_GROWTH_ROT_PROMPT"),
        ("S2_C0_PLUS_F3_REBUILT", "F3_GROWTH_ROT_REBUILT"),
        ("S2_C0_PLUS_F3_L48NB11", "F3_L48_ROT_NOBAN11"),
        ("S2_C0_PLUS_F4_STRICT", "F4_LOW_BASE_ZT_STRICT"),
        ("S2_C0_PLUS_F4_PEAK2", "F4_PEAK2_ZT"),
    ]
    for pnm, fk in pair_list:
        r2 = eval_2slot_partner(
            px, df_full, all_specs["L5_C0_NO_ROT"], all_specs[fk],
            p30_c0, all_res[fk]["_ew_p30"],
            len(d_c0 | set(all_res[fk]["_sig_entry_dates"])), l48_p5_ref, end_date,
        )
        rows_out.append(_flatten_row(pnm, "2SlotPair", f"C0+{all_specs[fk]['hold_desc']}", r2))
        print(f"  [2SlotPair ] {pnm:28s}: 2S_FULL={r2['TwoSlot']['30bps']['FULL']['mult']:5.2f}x VAL={r2['TwoSlot']['30bps']['VAL']['mult']:4.2f}x OOS26={r2['TwoSlot']['30bps']['OOS26']['mult']:4.2f}x MDD={r2['TwoSlot']['30bps']['FULL']['mdd_pct']:5.1f}% Cal={r2['TwoSlot']['30bps']['FULL']['calmar']:4.2f}")

    res_df = pd.DataFrame(rows_out)
    res_df.to_csv(OUT_DIR / "stage4_fillers_results.csv", index=False)

    # Zero-leakage trunc_2024-12-31 parity on surviving & core fillers
    trunc_keys = [
        "L5_C0_NO_ROT", "F1_20CM_INST_D3_SW", "F2_TAPE_PROMPT_D5", "F2_TAPE_EWDD20_D5",
        "F3_GROWTH_ROT_REBUILT", "F3_L48_ROT_NOBAN11", "F4_LOW_BASE_ZT_STRICT", "F4_PEAK2_ZT",
        "C0_FILL_F2_EWDD20", "C0_FILL_F3_L48NOBAN11", "C0_FILL_F4_PEAK2",
    ]
    trunc_res = verify_trunc_2024_stage4(df_full, df_orig, all_specs, trunc_keys)

    # Part 2: Live Week 2026-11-09..2026-12-09 Close Audit
    live_df = build_live_week_audit(df_full, all_specs, p4_stats)
    live_df.to_csv(OUT_DIR / "stage4_live_week_20261209.csv", index=False)

    write_stage4_report(res_df, live_df, trunc_res, time.time() - t0)
    print(f"[STAGE 4 DONE] elapsed={time.time()-t0:.1f}s | trunc_all_pass={all(v['pass'] for v in trunc_res.values())}")


if __name__ == "__main__":
    main()
