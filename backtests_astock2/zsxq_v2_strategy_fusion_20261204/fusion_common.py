#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""fusion_common.py — Strictly causal PIT loaders & ZSXQ solid/macro feature builders."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import ctypes
import gc
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

WORK_DIR = Path(__file__).resolve().parent
CACHE_DIR = WORK_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
FS_DIR = DATA_DIR / "feature_store"

ZSXQ_UPG_DIR = SIM / "backtests_astock2/zsxq_pit_upgrade_20261204"
L45_DIR = SIM / "backtests_astock2/l45_unified_synthesis_20261204"
TD_DIR = SIM / "backtests_astock2/v4_wave0_data_builders"
L41_DIR = SIM / "backtests_astock/v3_long_term_strategy"
for _p in (str(ZSXQ_UPG_DIR), str(TD_DIR), str(L41_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import zsxq_common as zc  # noqa: E402
import step2_build_pit_feature_stores as s2  # noqa: E402
import w0_3_theme_dictionary as td  # noqa: E402
import w0_3_scanners as sc_mod  # noqa: E402

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

IS_LO, IS_HI = "2025-02-13", "2026-02-28"
OOS_LO, OOS_HI = "2026-03-01", "2026-12-03"
COST_BPS = 0.0030

RE_DIGIT_FACT = re.compile(
    r'(?:\d+(?:\.\d+)?\s*(?:%|％|亿|万|千|倍|元|美元|美金|万吨|吨|GW|GWh|MW|MWh|TWh|nm|mm|Gbps|Tbps|颗|片|台|套|辆|架|个点|pct|bps))'
    r'|(?:(?:同比|环比|上调|调涨|涨价|翻倍|订单|扩产|中标|签约|报价)[^。\n]{0,12}\d+)'
)

T2_CAUSAL_COLS = [
    "trade_date", "theme_layer", "theme_id", "theme_name", "n_const",
    "amt_yi", "amt_share", "amt_surge_20d", "F_amt_share_1d_chg", "F_amt_share_2d_chg",
    "F_up_dn_spread_ratio", "F_rel_spread_ratio_2d", "F_big_core_net",
    "F_zt_breadth_2d", "F_early_seal_ratio_2d", "F_consec_zt_2d",
    "F_lhb_inst_cnt_2d", "F_lhb_inst_net_2d_yi", "F_margin_net_2d_chg",
    "F_rel_strength_1d", "F_rel_strength_2d", "ex_5d_prior", "ex_10d_prior",
    "theme_r1", "theme_rel_5d", "theme_rel_10d", "F_news_delta_7d", "F_ir_z60",
    "F_broker_z60", "F_reg_suppression_5d", "F_rotation_velocity",
    "F_catalyst_waves_10d", "F_news_to_flow_spiral", "F_spiral_break_alert",
    "F_diffusion_new_5d", "F_diffusion_relay_5d",
    "score_track1_info", "score_track2_money", "score_track4_reflex",
]
assert not any(c.startswith("fwd_") for c in T2_CAUSAL_COLS), "FORBIDDEN fwd_*!"


def rolling_z60_1d(arr: np.ndarray, min_periods: int = 10, min_sd: float = 0.01) -> np.ndarray:
    """Strictly causal rolling [t-60..t-1] Z-score for 1D series."""
    T = len(arr)
    ok = np.isfinite(arr)
    x = np.where(ok, arr, 0.0).astype(np.float64)
    cs_k = np.cumsum(ok.astype(np.int32))
    cs_x = np.cumsum(x)
    cs_x2 = np.cumsum(x * x)
    out = np.zeros(T, dtype=np.float32)
    for t in range(1, T):
        if not ok[t]:
            continue
        hi, lo = t - 1, t - 61
        cnt = int(cs_k[hi] - (cs_k[lo] if lo >= 0 else 0))
        if cnt < min_periods:
            continue
        mu = (cs_x[hi] - (cs_x[lo] if lo >= 0 else 0.0)) / cnt
        var = max((cs_x2[hi] - (cs_x2[lo] if lo >= 0 else 0.0)) / cnt - mu * mu, 0.0)
        sd = max(np.sqrt(var), min_sd)
        out[t] = float((x[t] - mu) / sd)
    return out


def load_cal_dates(lo: str, cutoff: str) -> list[str]:
    tbl = pq.read_table(
        FS_DIR / "stock_flow_chip_pit.parquet",
        columns=["date"],
        filters=[("date", ">=", lo), ("date", "<=", cutoff)],
    )
    return sorted(set(str(x) for x in tbl.column("date").unique().to_pylist()))


def build_zsxq_post_derived(cutoff: str, use_cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly PIT (<= cutoff) daily market macro & theme solid-number metrics."""
    tag = cutoff.replace("-", "")
    p_mkt = CACHE_DIR / f"zsxq_mkt_daily_{tag}.parquet"
    p_th = CACHE_DIR / f"zsxq_theme_digit_{tag}.parquet"
    if use_cache and p_mkt.exists() and p_th.exists():
        return pd.read_parquet(p_mkt), pd.read_parquet(p_th)

    cal = load_cal_dates("2025-02-13", cutoff)
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}

    codes_raw = pq.read_table(
        FS_DIR / "stock_flow_chip_pit.parquet",
        columns=["code6"],
        filters=[("date", ">=", "2025-02-13"), ("date", "<=", cutoff)],
    ).column("code6").unique().to_pylist()
    codes = sorted(str(c).zfill(6) for c in codes_raw)
    c2j = {c: j for j, c in enumerate(codes)}

    t2_sw2 = pq.read_table(
        FS_DIR / "mainline_reflexivity_pit.parquet",
        columns=["theme_name"],
        filters=[("trade_date", ">=", "2025-02-13"), ("trade_date", "<=", cutoff), ("theme_layer", "==", "SW2")],
    ).column("theme_name").unique().to_pylist()
    sw2_list = sorted(str(x) for x in t2_sw2)
    sub_ids = [x[0] for x in td.SUB_THEME_DEFS]
    sub_names = [x[1] for x in td.SUB_THEME_DEFS]
    K2, KS = len(sw2_list), len(sub_ids)
    gold_sub_i = sub_ids.index("SUB_GOLD_PRECIOUS")
    gold_sw2_i = sw2_list.index("贵金属")

    stock_sw2, sub_mask = s2._build_pit_membership(cal, codes, sw2_list, cutoff)

    df_z = pd.read_parquet(
        ZSXQ_UPG_DIR / "_cleaned_zsxq_pit.parquet",
        columns=[
            "date", "eod_trade_date", "is_empty_or_ad", "is_recap",
            "is_cluster_head", "is_policy_macro", "is_stock_risk",
            "sentiment", "pit_listed_tickers", "stripped_text",
        ],
    )
    df_z = df_z[
        (df_z["date"] <= cutoff) & (df_z["eod_trade_date"] <= cutoff)
        & (~df_z["is_empty_or_ad"]) & (~df_z["is_recap"]) & (df_z["is_cluster_head"])
    ].reset_index(drop=True)

    lib, ac_obj, pat_meta = sc_mod.build_ac_matcher(True, cutoff, set(), sw2_list, include_stock_names=False)
    out_buf = (ctypes.c_int32 * 512)()

    mkt_tot = np.zeros(T, dtype=np.float64)
    mkt_rk_al = np.zeros(T, dtype=np.float64)
    mkt_st_rk = np.zeros(T, dtype=np.float64)
    mkt_pol = np.zeros(T, dtype=np.float64)
    mkt_bull = np.zeros(T, dtype=np.float64)
    mkt_bear = np.zeros(T, dtype=np.float64)
    mkt_dig = np.zeros(T, dtype=np.float64)

    sw2_dig = np.zeros((T, K2), dtype=np.float32)
    sub_dig = np.zeros((T, KS), dtype=np.float32)
    sw2_tot = np.zeros((T, K2), dtype=np.float32)
    sub_tot = np.zeros((T, KS), dtype=np.float32)

    for r in df_z.itertuples(index=False):
        ti = d2i.get(str(r.eod_trade_date))
        if ti is None:
            continue
        txt = str(r.stripped_text or "")
        has_dig = bool(RE_DIGIT_FACT.search(txt))
        sent = str(r.sentiment or "")
        mkt_tot[ti] += 1.0
        if sent == "risk_alert":
            mkt_rk_al[ti] += 1.0
        elif sent == "bullish":
            mkt_bull[ti] += 1.0
        elif sent == "bearish":
            mkt_bear[ti] += 1.0
        if bool(r.is_stock_risk):
            mkt_st_rk[ti] += 1.0
        if bool(r.is_policy_macro):
            mkt_pol[ti] += 1.0
        if has_dig:
            mkt_dig[ti] += 1.0

        b = txt.encode("utf-8", errors="ignore")
        n_hits = lib.ac_scan_unique(ac_obj, b, len(b), out_buf, 512)
        kw_subs: set[int] = set()
        kw_sw2s: set[int] = set()
        for k_i in range(n_hits):
            s_ids, w_ids, _ = pat_meta[out_buf[k_i]]
            if s_ids:
                kw_subs.update(s_ids)
            if w_ids:
                kw_sw2s.update(w_ids)
        if "黄金" in txt and sc_mod.RE_GOLD.search(txt):
            kw_subs.add(gold_sub_i)
            kw_sw2s.add(gold_sw2_i)

        tks_s = str(r.pit_listed_tickers or "")
        if tks_s:
            for c in tks_s.split(","):
                j = c2j.get(c)
                if j is None:
                    continue
                wi = int(stock_sw2[ti, j])
                if wi >= 0:
                    kw_sw2s.add(wi)
                sm = int(sub_mask[ti, j])
                while sm:
                    lsb = sm & -sm
                    kw_subs.add(lsb.bit_length() - 1)
                    sm ^= lsb

        for k in kw_sw2s:
            sw2_tot[ti, k] += 1.0
            if has_dig:
                sw2_dig[ti, k] += 1.0
        for k in kw_subs:
            sub_tot[ti, k] += 1.0
            if has_dig:
                sub_dig[ti, k] += 1.0

    lib.ac_free(ac_obj)
    del df_z, stock_sw2, sub_mask
    gc.collect()

    rk_sh = np.where(mkt_tot > 0, mkt_rk_al / np.maximum(mkt_tot, 1.0), 0.0)
    st_rk_sh = np.where(mkt_tot > 0, mkt_st_rk / np.maximum(mkt_tot, 1.0), 0.0)
    pol_sh = np.where(mkt_tot > 0, mkt_pol / np.maximum(mkt_tot, 1.0), 0.0)
    bull_sh = np.where(mkt_tot > 0, mkt_bull / np.maximum(mkt_tot, 1.0), 0.0)
    dig_sh = np.where(mkt_tot > 0, mkt_dig / np.maximum(mkt_tot, 1.0), 0.0)

    df_mkt = pd.DataFrame({
        "trade_date": cal,
        "mkt_valid_indep_posts": mkt_tot.astype(np.int32),
        "mkt_risk_alert_posts": mkt_rk_al.astype(np.int32),
        "mkt_stock_risk_posts": mkt_st_rk.astype(np.int32),
        "mkt_policy_macro_posts": mkt_pol.astype(np.int32),
        "mkt_risk_alert_share": rk_sh.astype(np.float32),
        "mkt_stock_risk_share": st_rk_sh.astype(np.float32),
        "mkt_policy_macro_share": pol_sh.astype(np.float32),
        "mkt_bullish_share": bull_sh.astype(np.float32),
        "mkt_digit_share": dig_sh.astype(np.float32),
        "mkt_risk_alert_z60": rolling_z60_1d(rk_sh, 10, 0.01),
        "mkt_policy_macro_z60": rolling_z60_1d(mkt_pol, 10, 1.0),
        "mkt_policy_share_z60": rolling_z60_1d(pol_sh, 10, 0.01),
    })

    avail = np.array([d < "2026-12-04" for d in cal], dtype=bool)
    z_dig_sw2, _ = s2._rolling_prior_stats(sw2_dig, avail, 60, 10, 0.25)
    z_dig_sub, _ = s2._rolling_prior_stats(sub_dig, avail, 60, 10, 0.25)

    def _pack_th(layer: str, ids: list[str], dig: np.ndarray, tot: np.ndarray, zd: np.ndarray) -> pd.DataFrame:
        K = len(ids)
        ti_idx = np.repeat(np.arange(T, dtype=np.int32), K)
        ki_idx = np.tile(np.arange(K, dtype=np.int32), T)
        cal_arr = np.array(cal, dtype=object)
        id_arr = np.array(ids, dtype=object)
        ratio = np.where(tot > 0, dig / np.maximum(tot, 1.0), 0.0)
        return pd.DataFrame({
            "trade_date": cal_arr[ti_idx],
            "theme_layer": layer,
            "theme_id": id_arr[ki_idx],
            "eod_digit_indep_cnt": dig.ravel().astype(np.int32),
            "eod_digit_ratio": np.round(ratio.ravel(), 4).astype(np.float32),
            "eod_digit_z60": np.round(zd.ravel(), 4).astype(np.float32),
        })

    df_th_dig = pd.concat([
        _pack_th("SW2", sw2_list, sw2_dig, sw2_tot, z_dig_sw2),
        _pack_th("SUB_THEME", sub_ids, sub_dig, sub_tot, z_dig_sub),
    ], ignore_index=True)

    df_mkt.to_parquet(p_mkt, index=False, compression="zstd")
    df_th_dig.to_parquet(p_th, index=False, compression="zstd")
    return df_mkt, df_th_dig


def load_theme_panel(cutoff: str = "2026-12-03", use_cache: bool = True) -> pd.DataFrame:
    """Load strictly PIT theme panel (ZSXQ + Table 2 causal + digit metrics, zero fwd_* cols)."""
    _, df_dig = build_zsxq_post_derived(cutoff, use_cache=use_cache)
    z_th = pd.read_parquet(
        FS_DIR / "zsxq_theme_pit_features.parquet",
        filters=[("trade_date", ">=", "2025-02-13"), ("trade_date", "<=", cutoff)],
    )
    z_th = z_th[z_th["eod_avail_flag"] == 1].reset_index(drop=True)
    mr = pd.read_parquet(
        FS_DIR / "mainline_reflexivity_pit.parquet",
        columns=T2_CAUSAL_COLS,
        filters=[("trade_date", ">=", "2025-02-13"), ("trade_date", "<=", cutoff)],
    )
    assert not any(c.startswith("fwd_") for c in mr.columns)
    mr = mr.drop(columns=["theme_name", "score_track2_money", "F_amt_share_2d_chg", "F_spiral_break_alert"])
    m = z_th.merge(mr, on=["trade_date", "theme_layer", "theme_id"], how="left")
    m = m.merge(df_dig, on=["trade_date", "theme_layer", "theme_id"], how="left")
    m = m.sort_values(["theme_layer", "theme_id", "trade_date"]).reset_index(drop=True)
    return m


def load_bench_indices(cutoff: str = "2026-12-03") -> dict[str, pd.DataFrame]:
    """Load 4 benchmark indices strictly <= cutoff."""
    df = pd.read_parquet(CACHE_DIR / "bench_indices_2024_20261203.parquet")
    df = df[df["trade_date"] <= cutoff].copy()
    return {
        sid: g.sort_values("trade_date").reset_index(drop=True)
        for sid, g in df.groupby("index_code")
    }


def load_stock_hub(cutoff: str = "2026-12-03", lo_date: str = "2024-11-01") -> dict[str, Any]:
    """Build strictly causal (<= cutoff) stock matrices + PIT theme membership + CSI300 benchmark."""
    cal = load_cal_dates(lo_date, cutoff)
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}

    t1_cols = [
        "date", "code6", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "amt_20d_mean", "turn_pct",
        "dist_ma5", "dist_ma20", "dd_from_20d_high", "ret_20d",
        "is_zt", "is_yizi", "is_dt", "streak",
        "reg_letter_10d", "zdjk_active", "tox_90d", "fund_cnt",
    ]
    t1 = pq.read_table(
        FS_DIR / "stock_flow_chip_pit.parquet",
        columns=t1_cols,
        filters=[("date", ">=", lo_date), ("date", "<=", cutoff)],
    ).to_pandas()
    t1 = t1[t1["mkt"].isin(["SH10", "SZ10", "20cm"])].reset_index(drop=True)
    codes = sorted(t1["code6"].astype(str).str.zfill(6).unique().tolist())
    N = len(codes)
    c2j = {c: j for j, c in enumerate(codes)}

    ti = t1["date"].astype(str).map(d2i).to_numpy(np.int32)
    jj = t1["code6"].astype(str).str.zfill(6).map(c2j).to_numpy(np.int32)
    qfq = np.where(t1["qfq_factor"].to_numpy(np.float32) > 0, t1["qfq_factor"].to_numpy(np.float32), 1.0)

    ht = np.zeros((T, N), dtype=bool)
    ao = np.full((T, N), np.nan, dtype=np.float32)
    ah = np.full((T, N), np.nan, dtype=np.float32)
    al = np.full((T, N), np.nan, dtype=np.float32)
    ac = np.full((T, N), np.nan, dtype=np.float32)
    pac = np.full((T, N), np.nan, dtype=np.float32)
    ret = np.full((T, N), np.nan, dtype=np.float32)
    op_ret = np.full((T, N), np.nan, dtype=np.float32)
    amt_yi = np.zeros((T, N), dtype=np.float32)
    amt20 = np.full((T, N), np.nan, dtype=np.float32)
    turn_pct = np.zeros((T, N), dtype=np.float32)
    dist_ma5 = np.full((T, N), np.nan, dtype=np.float32)
    dist_ma20 = np.full((T, N), np.nan, dtype=np.float32)
    dd20 = np.full((T, N), np.nan, dtype=np.float32)
    ret20 = np.full((T, N), np.nan, dtype=np.float32)
    is_st = np.ones((T, N), dtype=bool)
    is_zt = np.zeros((T, N), dtype=bool)
    is_yz = np.zeros((T, N), dtype=bool)
    is_dt = np.zeros((T, N), dtype=bool)
    hit_zt = np.zeros((T, N), dtype=bool)
    streak = np.zeros((T, N), dtype=np.int16)
    listed_days = np.zeros((T, N), dtype=np.int32)
    reg_bad = np.zeros((T, N), dtype=bool)
    fund_cnt = np.zeros((T, N), dtype=np.int32)

    ht[ti, jj] = True
    ao[ti, jj] = (t1["open"].to_numpy(np.float32) / qfq)
    ah[ti, jj] = (t1["high"].to_numpy(np.float32) / qfq)
    al[ti, jj] = (t1["low"].to_numpy(np.float32) / qfq)
    ac[ti, jj] = t1["adj_close"].to_numpy(np.float32)
    pac[ti, jj] = (t1["pre_close"].to_numpy(np.float32) / qfq)
    ret[ti, jj] = t1["ret"].to_numpy(np.float32)
    op_ret[ti, jj] = t1["open_ret"].to_numpy(np.float32)
    amt_yi[ti, jj] = t1["amt_yi"].fillna(0.0).to_numpy(np.float32)
    amt20[ti, jj] = t1["amt_20d_mean"].to_numpy(np.float32)
    turn_pct[ti, jj] = t1["turn_pct"].fillna(0.0).to_numpy(np.float32)
    dist_ma5[ti, jj] = t1["dist_ma5"].to_numpy(np.float32)
    dist_ma20[ti, jj] = t1["dist_ma20"].to_numpy(np.float32)
    dd20[ti, jj] = t1["dd_from_20d_high"].to_numpy(np.float32)
    ret20[ti, jj] = t1["ret_20d"].to_numpy(np.float32)
    is_st[ti, jj] = t1["is_st"].fillna(True).to_numpy(bool)
    is_zt[ti, jj] = t1["is_zt"].fillna(False).to_numpy(bool)
    is_yz[ti, jj] = t1["is_yizi"].fillna(False).to_numpy(bool)
    is_dt[ti, jj] = t1["is_dt"].fillna(False).to_numpy(bool)
    streak[ti, jj] = t1["streak"].fillna(0).to_numpy(np.int16)
    listed_days[ti, jj] = t1["listed_days"].fillna(0).to_numpy(np.int32)
    reg_bad[ti, jj] = (
        (t1["reg_letter_10d"].fillna(0).to_numpy() > 0)
        | t1["zdjk_active"].fillna(False).to_numpy(bool)
        | t1["tox_90d"].fillna(False).to_numpy(bool)
    )
    fund_cnt[ti, jj] = t1["fund_cnt"].fillna(0).to_numpy(np.int32)

    is_20_row = (t1["mkt"] == "20cm").to_numpy()
    lim_row = np.where(t1["is_st"].fillna(True).to_numpy(), 0.05, np.where(is_20_row, 0.20, 0.10))
    pre_c = t1["pre_close"].to_numpy(np.float64)
    zt_px_row = np.floor(pre_c * (1.0 + lim_row) * 100.0 + 0.5) / 100.0
    hz_row = (~t1["is_st"].fillna(True).to_numpy()) & (pre_c > 0) & (t1["high"].to_numpy(np.float64) >= zt_px_row - 0.005) & (t1["listed_days"].fillna(0).to_numpy() > 5)
    hit_zt[ti, jj] = hz_row

    ac_ff = pd.DataFrame(ac).ffill().to_numpy(np.float32)
    is_20 = np.array([c.startswith(("30", "688", "689")) for c in codes], dtype=bool)
    lim = np.where(is_st, 0.05, np.where(is_20[None, :], 0.20, 0.10)).astype(np.float32)
    eq_hl = np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)
    one_zt = ht & eq_hl & (op_ret >= lim - 0.004)
    one_dt = ht & eq_hl & (op_ret <= -lim + 0.004)
    buyable = ht & (~is_st) & (~one_zt) & (~is_yz) & np.isfinite(ao) & (ao > 0) & (op_ret < lim - 0.0025)
    sellable = ht & (~one_dt) & np.isfinite(ao) & (ao > 0) & (op_ret > -lim + 0.0025)

    sw2_list = sorted(pq.read_table(
        FS_DIR / "mainline_reflexivity_pit.parquet",
        columns=["theme_name"],
        filters=[("trade_date", ">=", "2025-02-13"), ("trade_date", "<=", cutoff), ("theme_layer", "==", "SW2")],
    ).column("theme_name").unique().to_pylist())
    sub_ids = [x[0] for x in td.SUB_THEME_DEFS]
    stock_sw2, sub_mask = s2._build_pit_membership(cal, codes, sw2_list, cutoff)

    bench = load_bench_indices(cutoff)
    c3_df = bench["sh000300"].set_index("trade_date")
    c3_o = np.array([float(c3_df.loc[d, "open"]) if d in c3_df.index else np.nan for d in cal], dtype=np.float64)
    c3_c = np.array([float(c3_df.loc[d, "close"]) if d in c3_df.index else np.nan for d in cal], dtype=np.float64)

    del t1
    gc.collect()
    return {
        "cal": cal, "dates": np.array(cal, dtype=object), "T": T, "N": N,
        "d2i": d2i, "c2j": c2j, "codes": np.array(codes, dtype=object), "is_20": is_20,
        "sw2_list": sw2_list, "sub_ids": sub_ids, "stock_sw2": stock_sw2, "sub_mask": sub_mask,
        "ht": ht, "ao": ao, "ah": ah, "al": al, "ac": ac, "ac_ff": ac_ff, "pac": pac,
        "ret": ret, "op_ret": op_ret, "amt_yi": amt_yi, "amt20": amt20, "turn_pct": turn_pct,
        "dist_ma5": dist_ma5, "dist_ma20": dist_ma20, "dd20": dd20, "ret20": ret20,
        "is_st": is_st, "is_zt": is_zt, "is_yz": is_yz, "is_dt": is_dt, "hit_zt": hit_zt,
        "streak": streak, "listed_days": listed_days, "reg_bad": reg_bad, "fund_cnt": fund_cnt,
        "buyable": buyable, "sellable": sellable, "lim": lim, "c300_o": c3_o, "c300_c": c3_c,
    }
