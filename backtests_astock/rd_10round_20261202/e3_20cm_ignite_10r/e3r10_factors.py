#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3v2_factors_200plus.py
Enriches Engine 3 V2 candidate pools with 240+ strictly causal PIT factors across 9 cross-source
dimensions, runs IS (2021-2023) full factor discovery + cross-year stability + OOS coverage
drift audit, and writes factor_atlas_200plus.csv.
Zero yfinance (D12). All SQLite strictly ?mode=ro. Zero lookahead on LHB/Youzi/Margin/Heat.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from e3r10_themes import build_bj_old_to_92_map, resolve_code6, compile_theme_matchers, match_text_to_themes
from e3r10_eval import EX924_LO, EX924_HI

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

VAL_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
MARGIN_PARQ = DATA_DIR / "a_margin_pit_2015_2026.parquet"
HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
YOUZI_PARQ = SIM / "backtests_astock2/rd016_famous_youzi_seats_20261117/ths_pit_youzi_5y.parquet"
LHB_PARQ = SIM / "backtests_astock2/rd016_famous_youzi_seats_20261117/clean_lhb_5y.parquet"
ZT_TAPE_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
COMM_DB = DATA_DIR / "astock_community_5y_pit.db"
W2B_DIR = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"


def build_extra_factor_context(d: dict[str, Any], end_cutoff: str | None = "2026-12-01") -> dict[str, Any]:
    """
    Load auxiliary PIT sources (SW2, Valuation PE/PB/TotalMV, Margin, Youzi/LHB, ZT micro tape,
    Industry Heat 79-col, Community posts, KPL/IR recency) into fast indexed lookups.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"trunc_{end_cutoff}" if end_cutoff else "full"
    cpath = CACHE_DIR / f"e3r10_aux_ctx_{tag}.pkl"
    if cpath.exists():
        import pickle
        with open(cpath, "rb") as f:
            return pickle.load(f)

    t0 = time.time()
    dates = d["dates"]
    T, N, K = d["T"], d["N"], d["K"]
    d2i, c2j, t2j, th2k = d["d2i"], d["c2j"], d["t2j"], d["th2k"]
    print(f"[Atlas Ctx 1/5] Computing extra price/tech & SW2 matrices ({T}x{N})...", flush=True)

    # Extra price/tech matrices: r20, r60, pos250, dd20, dd60, dd120, bias_ma5/10/20/60, vol_compress, amp_5d, amt_ma20, turn_ma5/20, turn_rk60
    ac_ff = d["adj_close_ff"]
    ah, al, ht = d["adj_high"], d["adj_low"], d["has_trade"]
    amt, vol, turn = d["amt"], d["vol"], d["turn"]

    def _shift_ret(k_lag: int) -> np.ndarray:
        prev = np.vstack([np.full((k_lag, N), np.nan, dtype=np.float32), ac_ff[:-k_lag]])
        return np.where(prev > 0, ac_ff / prev - 1.0, np.nan).astype(np.float32)

    r60 = _shift_ret(60)
    ma60 = pd.DataFrame(ac_ff).rolling(60, min_periods=20).mean().to_numpy(dtype=np.float32)
    hi250 = pd.DataFrame(np.where(ht, ah, np.nan)).rolling(250, min_periods=20).max().to_numpy(dtype=np.float32)
    lo250 = pd.DataFrame(np.where(ht, al, np.nan)).rolling(250, min_periods=20).min().to_numpy(dtype=np.float32)
    pos250 = np.where(hi250 > lo250, (ac_ff - lo250) / (hi250 - lo250), 0.5).astype(np.float32)

    hi20 = pd.DataFrame(np.where(ht, ah, np.nan)).rolling(20, min_periods=5).max().to_numpy(dtype=np.float32)
    hi60 = pd.DataFrame(np.where(ht, ah, np.nan)).rolling(60, min_periods=10).max().to_numpy(dtype=np.float32)
    hi120 = pd.DataFrame(np.where(ht, ah, np.nan)).rolling(120, min_periods=20).max().to_numpy(dtype=np.float32)
    lo20 = pd.DataFrame(np.where(ht, al, np.nan)).rolling(20, min_periods=5).min().to_numpy(dtype=np.float32)
    lo60 = pd.DataFrame(np.where(ht, al, np.nan)).rolling(60, min_periods=10).min().to_numpy(dtype=np.float32)
    dd20 = np.where(hi20 > 0, ac_ff / hi20 - 1.0, 0.0).astype(np.float32)
    dd60 = np.where(hi60 > 0, ac_ff / hi60 - 1.0, 0.0).astype(np.float32)
    dd120 = np.where(hi120 > 0, ac_ff / hi120 - 1.0, 0.0).astype(np.float32)
    reb20 = np.where(lo20 > 0, ac_ff / lo20 - 1.0, 0.0).astype(np.float32)
    reb60 = np.where(lo60 > 0, ac_ff / lo60 - 1.0, 0.0).astype(np.float32)

    std5 = pd.DataFrame(d["ret1"]).rolling(5, min_periods=3).std().to_numpy(dtype=np.float32)
    std20 = pd.DataFrame(d["ret1"]).rolling(20, min_periods=10).std().to_numpy(dtype=np.float32)
    vol_compress = np.where(std20 > 1e-6, std5 / std20, 1.0).astype(np.float32)
    prev_hi20 = np.vstack([np.full((1, N), np.nan, dtype=np.float32), hi20[:-1]])
    prev_hi60 = np.vstack([np.full((1, N), np.nan, dtype=np.float32), hi60[:-1]])
    ma3_vol_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), pd.DataFrame(np.where(ht, vol, np.nan)).rolling(3, min_periods=2).mean().to_numpy(dtype=np.float32)[:-1]])
    ma20_vol_only = pd.DataFrame(np.where(ht, vol, np.nan)).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    vol_3v20 = np.where(ma20_vol_only > 0, ma3_vol_prev / ma20_vol_only, 1.0).astype(np.float32)

    day_amp = np.where(ht & (d["ref_prev_c"] > 0), (d["high_raw"] - d["low_raw"]) / d["ref_prev_c"], np.nan).astype(np.float32)
    amp_5d = pd.DataFrame(day_amp).rolling(5, min_periods=2).mean().to_numpy(dtype=np.float32)
    amt_ma20 = pd.DataFrame(np.where(ht, amt, np.nan)).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    turn_ma5 = pd.DataFrame(np.where(ht, turn, np.nan)).rolling(5, min_periods=2).mean().to_numpy(dtype=np.float32)
    turn_ma20 = pd.DataFrame(np.where(ht, turn, np.nan)).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    zt_cnt_250 = pd.DataFrame(d["is_zt"].astype(np.float32)).rolling(250, min_periods=1).sum().to_numpy(dtype=np.float32)
    zt_20_30_tot = np.sum(d["is_zt"] & (d["is_20_mat"] | d["is_30_mat"]) & ht & (~d["is_st"]), axis=1)

    # Extra theme persistence columns: th_ew_r20, th_rk_r20, th_zt_10d, th_zt_20d, th_top20_days5, th_top20_days10, th_top10_streak, th_echelon, th_n_2b, th_n_3b, th_bj_cnt, th_c20_cnt
    th_zt_10d = pd.DataFrame(d["th_zt_cnt"]).rolling(10, min_periods=1).sum().to_numpy(dtype=np.int16)
    th_zt_20d = pd.DataFrame(d["th_zt_cnt"]).rolling(20, min_periods=1).sum().to_numpy(dtype=np.int16)
    top20_flag = (d["th_rk_r1"] >= 0.80).astype(np.int8)
    th_top20_days5 = pd.DataFrame(top20_flag).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int8)
    th_top20_days10 = pd.DataFrame(top20_flag).rolling(10, min_periods=1).sum().to_numpy(dtype=np.int8)
    th_top10_streak = np.zeros((T, K), dtype=np.int16)
    for ti_d in range(1, T):
        is_t10 = (d["th_rk_r1"][ti_d] >= 0.90) | (d["th_zt_cnt"][ti_d] >= 3)
        th_top10_streak[ti_d] = np.where(is_t10, th_top10_streak[ti_d - 1] + 1, 0)

    # SW2 daily returns & ranks
    w2b_dates = np.load(W2B_DIR / "dates.npy", allow_pickle=True).astype(str)
    w2b_tickers = np.load(W2B_DIR / "tickers.npy", allow_pickle=True).astype(str)
    w2b_sw2 = np.load(W2B_DIR / "sw_l2.npy")
    sw_vocab = json.load(open(W2B_DIR / "sw_vocab.json", encoding="utf-8"))
    unk2 = int(sw_vocab["unk2"])
    sw2 = np.full((T, N), unk2, dtype=np.int16)
    w_d_idx = np.array([d2i.get(str(dt), -1) for dt in w2b_dates], dtype=np.int32)
    w_t_idx = np.array([t2j.get(str(tk), -1) for tk in w2b_tickers], dtype=np.int32)
    vd, vt = w_d_idx >= 0, w_t_idx >= 0
    sw2[np.ix_(w_d_idx[vd], w_t_idx[vt])] = w2b_sw2[np.ix_(vd, vt)]
    last_w_ti = d2i.get("2026-11-26", T - 1)
    for ti_post in range(last_w_ti + 1, T):
        sw2[ti_post] = sw2[last_w_ti]

    sw2_r1 = np.zeros((T, N), dtype=np.float32)
    sw2_r5 = np.zeros((T, N), dtype=np.float32)
    sw2_r20 = np.zeros((T, N), dtype=np.float32)
    sw2_rk5 = np.full((T, N), 0.5, dtype=np.float32)
    sw2_rk20 = np.full((T, N), 0.5, dtype=np.float32)
    sw2_zt = np.zeros((T, N), dtype=np.int16)
    for ti_d in range(25, T):
        ok = ht[ti_d] & (~d["is_st"][ti_d]) & (sw2[ti_d] != unk2)
        if not ok.any():
            continue
        js_ok = np.flatnonzero(ok)
        df_s = pd.DataFrame({
            "g": sw2[ti_d, js_ok],
            "r1": d["ret1"][ti_d, js_ok],
            "r5": d["r5"][ti_d, js_ok],
            "r20": d["r20"][ti_d, js_ok],
            "zt": d["is_zt"][ti_d, js_ok].astype(int),
        })
        grp = df_s.groupby("g").agg(r1=("r1", "mean"), r5=("r5", "mean"), r20=("r20", "mean"), zt=("zt", "sum"), n=("r1", "count"))
        gv = grp[grp["n"] >= 3]
        rk5_d = gv["r5"].rank(pct=True).to_dict() if len(gv) >= 5 else {}
        rk20_d = gv["r20"].rank(pct=True).to_dict() if len(gv) >= 5 else {}
        r1_d = grp["r1"].fillna(0.0).to_dict()
        r5_d = grp["r5"].fillna(0.0).to_dict()
        r20_d = grp["r20"].fillna(0.0).to_dict()
        zt_d = grp["zt"].to_dict()
        g_arr = sw2[ti_d, js_ok]
        for idx_k, jj in enumerate(js_ok):
            gg = int(g_arr[idx_k])
            sw2_r1[ti_d, jj] = r1_d.get(gg, 0.0)
            sw2_r5[ti_d, jj] = r5_d.get(gg, 0.0)
            sw2_r20[ti_d, jj] = r20_d.get(gg, 0.0)
            sw2_rk5[ti_d, jj] = rk5_d.get(gg, 0.5)
            sw2_rk20[ti_d, jj] = rk20_d.get(gg, 0.5)
            sw2_zt[ti_d, jj] = zt_d.get(gg, 0)

    print("[Atlas Ctx 2/5] Loading Valuation (total_mv/PE/PB), Margin & ZT micro tape...", flush=True)
    # Valuation matrices (float32)
    tot_mv = np.full((T, N), np.nan, dtype=np.float32)
    pe_pit = np.full((T, N), np.nan, dtype=np.float32)
    pb_pit = np.full((T, N), np.nan, dtype=np.float32)
    pf_val = pq.ParquetFile(VAL_PARQ)
    for b in pf_val.iter_batches(batch_size=500_000, columns=["date", "ticker", "total_mv_yi", "peTTM_pit", "pbMRQ_pit"]):
        vb = b.to_pandas()
        vb = vb[(vb["date"] >= str(dates[0])) & vb["ticker"].isin(t2j)]
        if end_cutoff:
            vb = vb[vb["date"] <= end_cutoff]
        if vb.empty:
            continue
        vti = vb["date"].map(d2i).to_numpy()
        vtj = vb["ticker"].map(t2j).to_numpy()
        ok = pd.notna(vti) & pd.notna(vtj)
        vti, vtj = vti[ok].astype(np.int32), vtj[ok].astype(np.int32)
        tot_mv[vti, vtj] = vb.loc[ok, "total_mv_yi"].to_numpy(dtype=np.float32)
        pe_pit[vti, vtj] = vb.loc[ok, "peTTM_pit"].to_numpy(dtype=np.float32)
        pb_pit[vti, vtj] = vb.loc[ok, "pbMRQ_pit"].to_numpy(dtype=np.float32)
    tot_mv = np.where(np.isfinite(tot_mv) & (tot_mv > 0), tot_mv, d["float_mv"]).astype(np.float32)
    tot_mv = pd.DataFrame(tot_mv).ffill().to_numpy(dtype=np.float32)
    pe_pit = pd.DataFrame(pe_pit).ffill().to_numpy(dtype=np.float32)
    pb_pit = pd.DataFrame(pb_pit).ffill().to_numpy(dtype=np.float32)

    # Margin lookup by (pit_avail_ti, j)
    margin_rzyezb = np.full((T, N), np.nan, dtype=np.float32)
    margin_rzye = np.full((T, N), np.nan, dtype=np.float32)
    margin_rzjme = np.full((T, N), np.nan, dtype=np.float32)
    pf_mg = pq.ParquetFile(MARGIN_PARQ)
    for b in pf_mg.iter_batches(batch_size=500_000, columns=["pit_avail_date", "code", "rzye", "rzjme", "rzyezb"]):
        mb = b.to_pandas()
        mb["dt"] = mb["pit_avail_date"].astype(str).str[:10]
        mb = mb[mb["dt"] >= str(dates[0])]
        if end_cutoff:
            mb = mb[mb["dt"] <= end_cutoff]
        if mb.empty:
            continue
        mti = mb["dt"].map(d2i).to_numpy()
        mtj = mb["code"].astype(str).str.zfill(6).map(c2j).to_numpy()
        ok = pd.notna(mti) & pd.notna(mtj)
        mti, mtj = mti[ok].astype(np.int32), mtj[ok].astype(np.int32)
        margin_rzyezb[mti, mtj] = mb.loc[ok, "rzyezb"].to_numpy(dtype=np.float32)
        margin_rzye[mti, mtj] = mb.loc[ok, "rzye"].to_numpy(dtype=np.float32)
        margin_rzjme[mti, mtj] = mb.loc[ok, "rzjme"].to_numpy(dtype=np.float32)
    margin_rzye = pd.DataFrame(margin_rzye).ffill(limit=5).to_numpy(dtype=np.float32)
    margin_rzyezb = pd.DataFrame(margin_rzyezb).ffill(limit=5).to_numpy(dtype=np.float32)
    margin_rzjme5 = pd.DataFrame(margin_rzjme).fillna(0.0).rolling(5, min_periods=1).sum().to_numpy(dtype=np.float32)
    margin_rzye_5ago = np.vstack([np.full((5, N), np.nan, dtype=np.float32), margin_rzye[:-5]])
    margin_chg5 = np.where(margin_rzye_5ago > 0, margin_rzye / margin_rzye_5ago - 1.0, 0.0).astype(np.float32)
    margin_rzye_20ago = np.vstack([np.full((20, N), np.nan, dtype=np.float32), margin_rzye[:-20]])
    margin_chg20 = np.where(margin_rzye_20ago > 0, margin_rzye / margin_rzye_20ago - 1.0, 0.0).astype(np.float32)

    # ZT micro tape (2021+) -> (ti, j) seal_yi, open_cnt, early_seal
    zt_seal_yi = np.zeros((T, N), dtype=np.float32)
    zt_open_cnt = np.zeros((T, N), dtype=np.int16)
    zt_early_seal = np.zeros((T, N), dtype=np.int8)
    con_zt = sqlite3.connect(f"file:{ZT_TAPE_DB}?mode=ro", uri=True)
    q_zt = "SELECT trade_date, sec_code, seal_amount, open_board_count, first_seal_time FROM zt_micro_tape"
    if end_cutoff:
        q_zt += f" WHERE trade_date <= '{end_cutoff}'"
    for dt_s, c6, samt, obc, fst in con_zt.execute(q_zt):
        ti_z = d2i.get(str(dt_s)[:10])
        jj_z = c2j.get(str(c6).zfill(6))
        if ti_z is not None and jj_z is not None:
            zt_seal_yi[ti_z, jj_z] = float(samt or 0.0) / 1e8
            zt_open_cnt[ti_z, jj_z] = int(obc or 0)
            fst_s = str(fst or "")
            if fst_s and fst_s < "10:00:00":
                zt_early_seal[ti_z, jj_z] = 1
    con_zt.close()

    print("[Atlas Ctx 3/5] Loading Youzi & LHB 5Y flows (strictly lagged T-1 for EOD)...", flush=True)
    yz_all = np.zeros((T, N), dtype=np.float32)
    yz_cap = np.zeros((T, N), dtype=np.float32)
    yz_org = np.zeros((T, N), dtype=np.float32)
    yz_icons = np.zeros((T, N), dtype=np.int16)
    yz_cnt = np.zeros((T, N), dtype=np.int8)
    yz_df = pd.read_parquet(YOUZI_PARQ, columns=["date", "stock_code", "all_inflow", "cap_inflow", "org_inflow", "n_capital_icons"])
    yz_df["dt"] = yz_df["date"].astype(str).str[:10]
    if end_cutoff:
        yz_df = yz_df[yz_df["dt"] <= end_cutoff]
    yz_df = yz_df.groupby(["dt", "stock_code"], as_index=False).agg(
        all_inflow=("all_inflow", "sum"),
        cap_inflow=("cap_inflow", "sum"),
        org_inflow=("org_inflow", "sum"),
        n_icons=("n_capital_icons", "max"),
    )
    for r in yz_df.itertuples(index=False):
        ti_y = d2i.get(r.dt)
        jj_y = c2j.get(str(r.stock_code).zfill(6))
        if ti_y is not None and jj_y is not None:
            yz_all[ti_y, jj_y] = float(r.all_inflow or 0.0) / 1e4
            yz_cap[ti_y, jj_y] = float(r.cap_inflow or 0.0) / 1e4
            yz_org[ti_y, jj_y] = float(r.org_inflow or 0.0) / 1e4
            yz_icons[ti_y, jj_y] = int(r.n_icons or 0)
            yz_cnt[ti_y, jj_y] = 1
    del yz_df

    # LHB Lhasa count
    lhb_lhasa = np.zeros((T, N), dtype=np.int16)
    lhb_df = pd.read_parquet(LHB_PARQ, columns=["date", "stock_code", "dept_name", "BUY"])
    lhb_df["dt"] = lhb_df["date"].astype(str).str[:10]
    if end_cutoff:
        lhb_df = lhb_df[lhb_df["dt"] <= end_cutoff]
    lhb_lh = lhb_df[(lhb_df["BUY"] > 0) & lhb_df["dept_name"].astype(str).str.contains("拉萨|山南|昌都", na=False)]
    lhb_lh = lhb_lh.groupby(["dt", "stock_code"], as_index=False).size()
    for r in lhb_lh.itertuples(index=False):
        ti_l = d2i.get(r.dt)
        jj_l = c2j.get(str(r.stock_code).zfill(6))
        if ti_l is not None and jj_l is not None:
            lhb_lhasa[ti_l, jj_l] = int(r.size)
    del lhb_df, lhb_lh

    # Rolling stock youzi/lhb
    yz_cnt_10d = pd.DataFrame(yz_cnt).rolling(10, min_periods=1).sum().to_numpy(dtype=np.int16)
    yz_cap_10d = pd.DataFrame(yz_cap).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float32)
    yz_org_10d = pd.DataFrame(yz_org).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float32)
    yz_all_5d = pd.DataFrame(yz_all).rolling(5, min_periods=1).sum().to_numpy(dtype=np.float32)
    lhb_lh_5d = pd.DataFrame(lhb_lhasa).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int16)

    # Theme-level aggregated Youzi/Org inflow & Dragon micro tape (T x K)
    th_yz_cap = np.zeros((T, K), dtype=np.float32)
    th_yz_cnt_day = np.zeros((T, K), dtype=np.int16)
    th_yz_org = np.zeros((T, K), dtype=np.float32)
    th_yz_icons = np.zeros((T, K), dtype=np.int32)
    th_lhasa = np.zeros((T, K), dtype=np.int32)
    th_drag_seal_yi = np.zeros((T, K), dtype=np.float32)
    th_drag_open_cnt = np.zeros((T, K), dtype=np.int16)
    th_drag_early_seal = np.zeros((T, K), dtype=np.int8)
    th_echelon_depth = np.zeros((T, K), dtype=np.int16)
    th_n_2b_plus = np.zeros((T, K), dtype=np.int16)
    th_n_3b_plus = np.zeros((T, K), dtype=np.int16)

    theme_avail_ti = d["theme_avail_ti"]
    k_stocks = [(np.flatnonzero(theme_avail_ti[:, k] < 999999), theme_avail_ti[theme_avail_ti[:, k] < 999999, k]) for k in range(K)]
    for ti_d in range(20, T):
        for k in range(K):
            js, avs = k_stocks[k]
            u = js[avs < ti_d]
            if len(u) == 0:
                continue
            th_yz_cap[ti_d, k] = float(np.sum(yz_cap[ti_d, u]))
            th_yz_cnt_day[ti_d, k] = int(np.sum(yz_cnt[ti_d, u]))
            th_yz_org[ti_d, k] = float(np.sum(yz_org[ti_d, u]))
            th_yz_icons[ti_d, k] = int(np.sum(yz_icons[ti_d, u]))
            th_lhasa[ti_d, k] = int(np.sum(lhb_lhasa[ti_d, u]))
            # Dragon ZT micro tape & echelon depth
            zt_u = u[d["is_zt"][ti_d, u]]
            if len(zt_u):
                stks = d["streak"][ti_d, zt_u]
                th_echelon_depth[ti_d, k] = int(len(np.unique(stks)))
                th_n_2b_plus[ti_d, k] = int(np.sum(stks >= 2))
                th_n_3b_plus[ti_d, k] = int(np.sum(stks >= 3))
                drag_j = int(zt_u[np.argmax(stks)])
                th_drag_seal_yi[ti_d, k] = float(zt_seal_yi[ti_d, drag_j])
                th_drag_open_cnt[ti_d, k] = int(zt_open_cnt[ti_d, drag_j])
                th_drag_early_seal[ti_d, k] = int(zt_early_seal[ti_d, drag_j])

    th_yz_cap_3d = pd.DataFrame(th_yz_cap).rolling(3, min_periods=1).sum().to_numpy(dtype=np.float32)
    th_yz_cnt_3d = pd.DataFrame(th_yz_cnt_day).rolling(3, min_periods=1).sum().to_numpy(dtype=np.int16)
    th_yz_org_3d = pd.DataFrame(th_yz_org).rolling(3, min_periods=1).sum().to_numpy(dtype=np.float32)
    th_yz_icons_3d = pd.DataFrame(th_yz_icons).rolling(3, min_periods=1).sum().to_numpy(dtype=np.int32)
    th_lhasa_3d = pd.DataFrame(th_lhasa).rolling(3, min_periods=1).sum().to_numpy(dtype=np.int32)

    print("[Atlas Ctx 4/5] Loading full Industry Heat 79-col & Community (drift-audited)...", flush=True)
    heat_cols = [
        "trade_date", "theme_layer", "theme_name", "flash_cnt", "flash_share_5d",
        "surge_ratio_5d_vs_60d", "heat_z_20d", "heat_z_60d", "mainline_20d_z120",
        "top3_streak_days", "top5_days_in_20d", "ir_cnt_5d", "ir_surge_z_60d",
        "flash_x_ir_resonance", "broker_report_share", "broker_report_share_z_60d",
        "inst_ind_lead_z", "retail_lag_z", "inst_lead_minus_retail_lag",
        "early_inst_golden_flag", "inst_ind_lead_z_3layer", "inst_lead_minus_retail_lag_3layer",
    ]
    hdf = pd.read_parquet(HEAT_PARQ, columns=heat_cols)
    hdf = hdf[hdf["theme_layer"] == "SUB_THEME"].copy()
    if end_cutoff:
        hdf = hdf[hdf["trade_date"].astype(str).str[:10] <= end_cutoff]
    matchers = compile_theme_matchers()
    h2t = matchers["heat_to_themes"]
    heat_tensor = np.zeros((T, K, 19), dtype=np.float32)
    h_num_cols = heat_cols[3:]
    for r in hdf.itertuples(index=False):
        ths = h2t.get(str(r.theme_name), [])
        ti_h = d2i.get(str(r.trade_date)[:10])
        if not ths or ti_h is None:
            continue
        vals = np.array([float(getattr(r, c)) if pd.notna(getattr(r, c)) else 0.0 for c in h_num_cols], dtype=np.float32)
        for th in ths:
            kk = th2k.get(th)
            if kk is not None:
                # Take max across subthemes mapped to same canonical theme
                heat_tensor[ti_h, kk] = np.maximum(heat_tensor[ti_h, kk], vals)

    # Community post counts (eastmoney_guba + xueqiu)
    comm_gb = np.zeros((T, N), dtype=np.int16)
    comm_xq = np.zeros((T, N), dtype=np.int16)
    con_cm = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
    q_cm = "SELECT source, symbol, substr(pub_datetime_cst,1,10) as dt, count(*) as cnt FROM community_posts WHERE source IN ('eastmoney_guba','guba','xueqiu') GROUP BY source, symbol, dt"
    for src, sym, dt_s, cnt in con_cm.execute(q_cm):
        if not dt_s or (end_cutoff and dt_s > end_cutoff):
            continue
        ti_c = d2i.get(str(dt_s))
        jj_c = c2j.get(str(sym)[-6:].zfill(6))
        if ti_c is not None and jj_c is not None:
            if src == "xueqiu":
                comm_xq[ti_c, jj_c] += int(cnt)
            else:
                comm_gb[ti_c, jj_c] += int(cnt)
    con_cm.close()
    comm_gb_5d = pd.DataFrame(comm_gb).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int16)
    comm_gb_20d = pd.DataFrame(comm_gb).rolling(20, min_periods=1).sum().to_numpy(dtype=np.int16)
    comm_xq_5d = pd.DataFrame(comm_xq).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int16)
    comm_xq_20d = pd.DataFrame(comm_xq).rolling(20, min_periods=1).sum().to_numpy(dtype=np.int16)

    print("[Atlas Ctx 5/5] Indexing KPL_FIRST_ADD & IR_MENTION recency lookup...", flush=True)
    # Build sorted list of addition dates per (j, k) for fast recency check
    kpl_add_tis: dict[tuple[int, int], list[int]] = defaultdict(list)
    kpl_add_emg: dict[tuple[int, int], bool] = {}
    kpl_add_days: dict[tuple[int, int], int] = {}
    for ev in d["c1_events"]:
        jj = c2j.get(ev["code"])
        if jj is None:
            continue
        t_av = d2i.get(ev["tradable_t1_date"])
        if t_av is None:
            continue
        for th in ev["themes"]:
            kk = th2k.get(th)
            if kk is not None:
                kpl_add_tis[(jj, kk)].append(t_av)
                kpl_add_emg[(jj, kk)] = bool(ev["is_emerging_year_add"])
                kpl_add_days[(jj, kk)] = int(ev["total_appear_days"])

    ir_add_tis: dict[tuple[int, int], list[int]] = defaultdict(list)
    ir_all_tis: dict[int, list[int]] = defaultdict(list)
    for ev in d["c2_events"]:
        jj = c2j.get(ev["code"])
        kk = th2k.get(ev["theme"])
        t_av = d2i.get(ev["safe_eod_date"])
        if jj is not None and kk is not None and t_av is not None:
            ir_add_tis[(jj, kk)].append(t_av)
            ir_all_tis[jj].append(t_av)
    for k_d in kpl_add_tis:
        kpl_add_tis[k_d].sort()
    for k_d in ir_add_tis:
        ir_add_tis[k_d].sort()
    for j_k in ir_all_tis:
        ir_all_tis[j_k].sort()

    ctx = {
        "r60": r60, "ma60": ma60, "pos250": pos250,
        "dd20": dd20, "dd60": dd60, "dd120": dd120, "reb20": reb20, "reb60": reb60,
        "vol_compress": vol_compress, "amp_5d": amp_5d, "amt_ma20": amt_ma20,
        "turn_ma5": turn_ma5, "turn_ma20": turn_ma20, "zt_cnt_250": zt_cnt_250,
        "zt_20_30_tot": zt_20_30_tot,
        "th_zt_10d": th_zt_10d, "th_zt_20d": th_zt_20d,
        "th_top20_days5": th_top20_days5, "th_top20_days10": th_top20_days10,
        "th_top10_streak": th_top10_streak,
        "sw2_r1": sw2_r1, "sw2_r5": sw2_r5, "sw2_r20": sw2_r20,
        "sw2_rk5": sw2_rk5, "sw2_rk20": sw2_rk20, "sw2_zt": sw2_zt,
        "tot_mv": tot_mv, "pe_pit": pe_pit, "pb_pit": pb_pit,
        "margin_rzyezb": margin_rzyezb, "margin_rzye": margin_rzye,
        "margin_rzjme5": margin_rzjme5, "margin_chg5": margin_chg5, "margin_chg20": margin_chg20,
        "yz_cnt_10d": yz_cnt_10d, "yz_cap_10d": yz_cap_10d, "yz_org_10d": yz_org_10d,
        "yz_all_5d": yz_all_5d, "lhb_lh_5d": lhb_lh_5d,
        "prev_hi20": prev_hi20, "prev_hi60": prev_hi60, "vol_3v20": vol_3v20,
        "th_yz_cnt_3d": th_yz_cnt_3d,
        "th_yz_cap": th_yz_cap, "th_yz_org": th_yz_org, "th_yz_icons": th_yz_icons,
        "th_lhasa": th_lhasa, "th_yz_cap_3d": th_yz_cap_3d, "th_yz_org_3d": th_yz_org_3d,
        "th_yz_icons_3d": th_yz_icons_3d, "th_lhasa_3d": th_lhasa_3d,
        "th_drag_seal_yi": th_drag_seal_yi, "th_drag_open_cnt": th_drag_open_cnt,
        "th_drag_early_seal": th_drag_early_seal, "th_echelon_depth": th_echelon_depth,
        "th_n_2b_plus": th_n_2b_plus, "th_n_3b_plus": th_n_3b_plus,
        "heat_tensor": heat_tensor, "h_num_cols": h_num_cols,
        "comm_gb_5d": comm_gb_5d, "comm_gb_20d": comm_gb_20d,
        "comm_xq_5d": comm_xq_5d, "comm_xq_20d": comm_xq_20d,
        "kpl_add_tis": dict(kpl_add_tis), "kpl_add_emg": kpl_add_emg, "kpl_add_days": kpl_add_days,
        "ir_add_tis": dict(ir_add_tis), "ir_all_tis": dict(ir_all_tis),
    }
    import pickle
    with open(cpath, "wb") as f:
        pickle.dump(ctx, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Atlas Ctx Done] Built in {time.time() - t0:.1f}s.", flush=True)
    return ctx


def enrich_candidates_240(df: pd.DataFrame, d: dict[str, Any], ctx: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """
    Vectorized enrichment producing 240+ strictly PIT features across 9 dimensions.
    Returns (enriched_df, dim_to_feature_names).
    """
    if df.empty:
        return df, {}
    t0 = time.time()
    n = len(df)
    sig_ti = df["sig_ti"].to_numpy(dtype=np.int32)
    buy_ti = df["buy_ti"].to_numpy(dtype=np.int32)
    jj = df["j"].to_numpy(dtype=np.int32)
    kk = df["theme_k"].to_numpy(dtype=np.int32)
    is_eod = (df["buy_mode"].to_numpy() == "EOD")
    # Lagged index for post-close data (LHB/Youzi/Heat/ZT-tape): T-1 for EOD, sig_ti for OPEN
    lag_ti = np.where(is_eod, np.maximum(0, sig_ti - 1), sig_ti)
    pre_ti = np.maximum(0, sig_ti - 1)

    f: dict[str, np.ndarray] = {}
    dims: dict[str, list[str]] = {
        "D1_ThemePersistence": [],
        "D2_DragonHighLow": [],
        "D3_StagnationTech": [],
        "D4_SizeLiquidityVal": [],
        "D5_NewAddPurity": [],
        "D6_HeatCommunity": [],
        "D7_YouziInstMargin": [],
        "D8_MarketRegime": [],
        "D9_Interactions": [],
    }

    def add(dim_k: str, name: str, arr: Any) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        a = np.where(np.isfinite(a), a, 0.0)
        f[name] = a
        if name not in dims[dim_k]:
            dims[dim_k].append(name)
        return a

    # --- D1: Theme Persistence & Echelon Strength ---
    add("D1_ThemePersistence", "d1_th_ew_r1", d["th_ew_r1"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_ew_r3", d["th_ew_r3"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_ew_r5", d["th_ew_r5"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_ew_r10", d["th_ew_r10"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_rk_r1", d["th_rk_r1"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_rk_r3", d["th_rk_r3"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_rk_r5", d["th_rk_r5"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_rk_r10", d["th_rk_r10"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_rk_r1_prev", d["th_rk_r1"][pre_ti, kk])
    add("D1_ThemePersistence", "d1_th_rk_r5_prev", d["th_rk_r5"][pre_ti, kk])
    add("D1_ThemePersistence", "d1_th_rk5_ge90", d["th_rk_r5"][sig_ti, kk] >= 0.90)
    add("D1_ThemePersistence", "d1_th_rk5_ge85", d["th_rk_r5"][sig_ti, kk] >= 0.85)
    add("D1_ThemePersistence", "d1_th_rk3_ge85", d["th_rk_r3"][sig_ti, kk] >= 0.85)
    add("D1_ThemePersistence", "d1_th_ex_mkt_1d", f["d1_th_ew_r1"] - d["mkt_ew_ret"][sig_ti])
    csi_r5 = d["csi300_r5"][sig_ti]
    add("D1_ThemePersistence", "d1_th_ex_csi_5d", f["d1_th_ew_r5"] - csi_r5)
    add("D1_ThemePersistence", "d1_th_zt_cnt", d["th_zt_cnt"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_zt_3d", d["th_zt_3d"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_zt_5d", d["th_zt_5d"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_zt_10d", ctx["th_zt_10d"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_zt_20d", ctx["th_zt_20d"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_zt_accel", f["d1_th_zt_cnt"] / (f["d1_th_zt_5d"] / 5.0 + 0.25))
    add("D1_ThemePersistence", "d1_th_hot_days_5d", d["th_hot_days_5d"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_hot_streak", d["th_hot_streak"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_top20_days5", ctx["th_top20_days5"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_top20_days10", ctx["th_top20_days10"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_top10_streak", ctx["th_top10_streak"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_echelon_depth", ctx["th_echelon_depth"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_n_2b_plus", ctx["th_n_2b_plus"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_n_3b_plus", ctx["th_n_3b_plus"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_bj_peer_up", d["th_bj_peer_up"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_th_c20_peer_zt", d["th_c20_peer_zt"][sig_ti, kk])
    add("D1_ThemePersistence", "d1_sw2_r1", ctx["sw2_r1"][sig_ti, jj])
    add("D1_ThemePersistence", "d1_sw2_r5", ctx["sw2_r5"][sig_ti, jj])
    add("D1_ThemePersistence", "d1_sw2_r20", ctx["sw2_r20"][sig_ti, jj])
    add("D1_ThemePersistence", "d1_sw2_rk5", ctx["sw2_rk5"][sig_ti, jj])
    add("D1_ThemePersistence", "d1_sw2_rk20", ctx["sw2_rk20"][sig_ti, jj])
    add("D1_ThemePersistence", "d1_sw2_zt", ctx["sw2_zt"][sig_ti, jj])

    # --- D2: Dragon State & High-Low Forced Switch ---
    add("D2_DragonHighLow", "d2_drag_streak", d["th_dragon_streak"][sig_ti, kk])
    add("D2_DragonHighLow", "d2_drag_streak_prev", d["th_dragon_streak"][pre_ti, kk])
    add("D2_DragonHighLow", "d2_drag_streak_ge3", d["th_dragon_streak"][sig_ti, kk] >= 3)
    add("D2_DragonHighLow", "d2_drag_streak_ge4", d["th_dragon_streak"][sig_ti, kk] >= 4)
    add("D2_DragonHighLow", "d2_drag_streak_ge5", d["th_dragon_streak"][sig_ti, kk] >= 5)
    add("D2_DragonHighLow", "d2_drag_r10", d["th_dragon_r10"][sig_ti, kk])
    add("D2_DragonHighLow", "d2_drag_r20", d["th_dragon_r20"][sig_ti, kk])
    add("D2_DragonHighLow", "d2_drag_r10_ge50", d["th_dragon_r10"][sig_ti, kk] >= 0.50)
    add("D2_DragonHighLow", "d2_drag_r20_ge80", d["th_dragon_r20"][sig_ti, kk] >= 0.80)
    add("D2_DragonHighLow", "d2_drag_min_hr10", d["th_dragon_min_hr10"][sig_ti, kk])
    add("D2_DragonHighLow", "d2_drag_hr10_le25", d["th_dragon_min_hr10"][sig_ti, kk] <= 25.0)
    add("D2_DragonHighLow", "d2_drag_hr10_le15", d["th_dragon_min_hr10"][sig_ti, kk] <= 15.0)
    add("D2_DragonHighLow", "d2_drag_hr10_pressure", np.clip(100.0 - f["d2_drag_min_hr10"], 0.0, 120.0))
    add("D2_DragonHighLow", "d2_drag_yizi", d["th_dragon_yizi"][sig_ti, kk])
    add("D2_DragonHighLow", "d2_drag_yizi_prev", d["th_dragon_yizi"][pre_ti, kk])
    add("D2_DragonHighLow", "d2_drag_yizi_2d", d["th_dragon_yizi"][sig_ti, kk] | d["th_dragon_yizi"][pre_ti, kk])
    add("D2_DragonHighLow", "d2_drag_wave2", d["th_dragon_wave2"][sig_ti, kk])
    add("D2_DragonHighLow", "d2_drag_wave2_2d", d["th_dragon_wave2"][sig_ti, kk] | d["th_dragon_wave2"][pre_ti, kk])
    add("D2_DragonHighLow", "d2_drag_break", d["th_dragon_break"][sig_ti, kk])
    add("D2_DragonHighLow", "d2_drag_break_prev", d["th_dragon_break"][pre_ti, kk])
    add("D2_DragonHighLow", "d2_drag_seal_yi_lag", ctx["th_drag_seal_yi"][lag_ti, kk])
    add("D2_DragonHighLow", "d2_drag_open_cnt_lag", ctx["th_drag_open_cnt"][lag_ti, kk])
    add("D2_DragonHighLow", "d2_drag_early_seal_lag", ctx["th_drag_early_seal"][lag_ti, kk])
    add("D2_DragonHighLow", "d2_drag_any_switch", (f["d2_drag_hr10_le25"] > 0.5) | (f["d2_drag_wave2"] > 0.5) | (f["d2_drag_yizi"] > 0.5) | (f["d2_drag_break"] > 0.5))
    add("D2_DragonHighLow", "d2_drag_streak_x_zt3d", f["d2_drag_streak"] * f["d1_th_zt_3d"])
    add("D2_DragonHighLow", "d2_drag_r20_x_persist", f["d2_drag_r20"] * f["d1_th_hot_streak"])
    add("D2_DragonHighLow", "d2_drag_crowded_ge6b", d["th_dragon_streak"][sig_ti, kk] >= 6)
    add("D2_DragonHighLow", "d2_drag_no_ech_gap", (f["d2_drag_streak"] >= 3) & (f["d1_th_n_2b_plus"] <= 1))

    # --- D3: Stagnation, Chip Position & Volume-Price ---
    r1_s = d["ret1"][sig_ti, jj]
    r1_p1 = d["ret1"][pre_ti, jj]
    r1_p2 = d["ret1"][np.maximum(0, sig_ti - 2), jj]
    r3_s = d["r3"][sig_ti, jj]
    r5_s = d["r5"][sig_ti, jj]
    r10_s = d["r10"][sig_ti, jj]
    r20_s = d["r20"][sig_ti, jj]
    r60_s = ctx["r60"][sig_ti, jj]
    r5_p = df["r5_prev"].to_numpy(dtype=np.float32)
    r10_p = df["r10_prev"].to_numpy(dtype=np.float32)

    add("D3_StagnationTech", "d3_ret1_sig", r1_s)
    add("D3_StagnationTech", "d3_ret1_prev1", r1_p1)
    add("D3_StagnationTech", "d3_ret1_prev2", r1_p2)
    add("D3_StagnationTech", "d3_open_gap_sig", d["open_gap"][sig_ti, jj])
    add("D3_StagnationTech", "d3_open_gap_buy", df["open_gap_buy"].to_numpy(dtype=np.float32))
    add("D3_StagnationTech", "d3_r3_sig", r3_s)
    add("D3_StagnationTech", "d3_r5_prev", r5_p)
    add("D3_StagnationTech", "d3_r10_prev", r10_p)
    add("D3_StagnationTech", "d3_r20_sig", r20_s)
    add("D3_StagnationTech", "d3_r60_sig", r60_s)
    add("D3_StagnationTech", "d3_lag_vs_th1", r1_s - f["d1_th_ew_r1"])
    add("D3_StagnationTech", "d3_lag_vs_th3", r3_s - f["d1_th_ew_r3"])
    add("D3_StagnationTech", "d3_lag_vs_th5", r5_p - f["d1_th_ew_r5"])
    add("D3_StagnationTech", "d3_lag_vs_th10", r10_p - f["d1_th_ew_r10"])
    add("D3_StagnationTech", "d3_lag_vs_drag10", r10_p - f["d2_drag_r10"])
    add("D3_StagnationTech", "d3_lag_vs_drag20", np.nan_to_num(r20_s) - f["d2_drag_r20"])
    add("D3_StagnationTech", "d3_lag_vs_sw2_5d", r5_p - f["d1_sw2_r5"])
    add("D3_StagnationTech", "d3_stag_r5_lt5", r5_p < 0.05)
    add("D3_StagnationTech", "d3_stag_r5_lt10", r5_p < 0.10)
    add("D3_StagnationTech", "d3_stag_r10_lt10", r10_p < 0.10)
    add("D3_StagnationTech", "d3_pos20", d["pos20"][sig_ti, jj])
    add("D3_StagnationTech", "d3_pos60", d["pos60"][sig_ti, jj])
    add("D3_StagnationTech", "d3_pos120", d["pos120"][sig_ti, jj])
    add("D3_StagnationTech", "d3_pos250", ctx["pos250"][sig_ti, jj])
    add("D3_StagnationTech", "d3_dd20", ctx["dd20"][sig_ti, jj])
    add("D3_StagnationTech", "d3_dd60", ctx["dd60"][sig_ti, jj])
    add("D3_StagnationTech", "d3_dd120", ctx["dd120"][sig_ti, jj])
    add("D3_StagnationTech", "d3_reb20", ctx["reb20"][sig_ti, jj])
    add("D3_StagnationTech", "d3_reb60", ctx["reb60"][sig_ti, jj])
    ac_s = d["adj_close_ff"][sig_ti, jj]
    ac_p = d["adj_close_ff"][pre_ti, jj]
    ma5_s, ma10_s, ma20_s, ma60_s = d["ma5"][sig_ti, jj], d["ma10"][sig_ti, jj], d["ma20"][sig_ti, jj], ctx["ma60"][sig_ti, jj]
    ma20_p = d["ma20"][pre_ti, jj]
    add("D3_StagnationTech", "d3_bias_ma5", np.where(ma5_s > 0, ac_s / ma5_s - 1.0, 0.0))
    add("D3_StagnationTech", "d3_bias_ma10", np.where(ma10_s > 0, ac_s / ma10_s - 1.0, 0.0))
    add("D3_StagnationTech", "d3_bias_ma20", np.where(ma20_s > 0, ac_s / ma20_s - 1.0, 0.0))
    add("D3_StagnationTech", "d3_bias_ma60", np.where(ma60_s > 0, ac_s / ma60_s - 1.0, 0.0))
    add("D3_StagnationTech", "d3_ma_bull", (ma5_s > ma10_s) & (ma10_s > ma20_s))
    add("D3_StagnationTech", "d3_ma_squeeze", np.where(ma20_s > 0, np.abs(ma5_s - ma20_s) / ma20_s, 0.0))
    add("D3_StagnationTech", "d3_cross_ma20", (ac_s > ma20_s) & (ac_p <= ma20_p))
    add("D3_StagnationTech", "d3_vol_compress", ctx["vol_compress"][sig_ti, jj])
    add("D3_StagnationTech", "d3_amp_5d", ctx["amp_5d"][sig_ti, jj])
    add("D3_StagnationTech", "d3_vol_prev_ratio", d["vol_prev_ratio"][sig_ti, jj])
    add("D3_StagnationTech", "d3_vol_ma5_ratio", d["vol_ma5_ratio"][sig_ti, jj])
    add("D3_StagnationTech", "d3_vol_ma20_ratio", d["vol_ma20_ratio"][sig_ti, jj])
    add("D3_StagnationTech", "d3_vol_pre_shrink", np.where(d["vol_ma20_ratio"][pre_ti, jj] > 0, d["vol_ma5_ratio"][pre_ti, jj] / np.maximum(d["vol_ma20_ratio"][pre_ti, jj], 0.1), 1.0))
    add("D3_StagnationTech", "d3_clv", d["clv"][sig_ti, jj])
    add("D3_StagnationTech", "d3_upper_shadow", d["upper_shadow"][sig_ti, jj])
    add("D3_StagnationTech", "d3_zt_cnt_60d", d["zt_cnt_60d"][sig_ti, jj])
    add("D3_StagnationTech", "d3_zt_cnt_250d", ctx["zt_cnt_250"][sig_ti, jj])

    # --- D4: Size, Liquidity, Valuation ---
    fmv = d["float_mv"][sig_ti, jj]
    tmv = ctx["tot_mv"][sig_ti, jj]
    amt_w = d["amt"][sig_ti, jj] / 1e4
    amt5_w = d["amt_ma5"][sig_ti, jj] / 1e4
    amt20_w = ctx["amt_ma20"][sig_ti, jj] / 1e4
    trn = d["turn"][sig_ti, jj] * 100.0
    trn5 = ctx["turn_ma5"][sig_ti, jj] * 100.0
    trn20 = ctx["turn_ma20"][sig_ti, jj] * 100.0
    pe_v = ctx["pe_pit"][sig_ti, jj]
    pb_v = ctx["pb_pit"][sig_ti, jj]

    add("D4_SizeLiquidityVal", "d4_fmv_yi", fmv)
    add("D4_SizeLiquidityVal", "d4_log_fmv", np.log1p(np.maximum(fmv, 0.0)))
    add("D4_SizeLiquidityVal", "d4_tot_mv_yi", tmv)
    add("D4_SizeLiquidityVal", "d4_float_ratio", np.where(tmv > 0, np.clip(fmv / tmv, 0.0, 1.0), 1.0))
    add("D4_SizeLiquidityVal", "d4_mv_lt_20", fmv < 20.0)
    add("D4_SizeLiquidityVal", "d4_mv_lt_35", fmv < 35.0)
    add("D4_SizeLiquidityVal", "d4_mv_lt_60", fmv < 60.0)
    add("D4_SizeLiquidityVal", "d4_mv_sweet_10_40", (fmv >= 10.0) & (fmv <= 40.0))
    add("D4_SizeLiquidityVal", "d4_amt_wan", amt_w)
    add("D4_SizeLiquidityVal", "d4_log_amt", np.log1p(np.maximum(amt_w, 0.0)))
    add("D4_SizeLiquidityVal", "d4_amt_ma5_wan", amt5_w)
    add("D4_SizeLiquidityVal", "d4_amt_ma20_wan", amt20_w)
    add("D4_SizeLiquidityVal", "d4_amt_ge_3000w", amt_w >= 3000.0)
    add("D4_SizeLiquidityVal", "d4_amt_ge_5000w", amt_w >= 5000.0)
    add("D4_SizeLiquidityVal", "d4_amt_surge_1v5", np.where(amt5_w > 0, amt_w / amt5_w, 1.0))
    add("D4_SizeLiquidityVal", "d4_amt_ratio_5v20", np.where(amt20_w > 0, amt5_w / amt20_w, 1.0))
    add("D4_SizeLiquidityVal", "d4_turn_pct", trn)
    add("D4_SizeLiquidityVal", "d4_turn_ma5_pct", trn5)
    add("D4_SizeLiquidityVal", "d4_turn_ma20_pct", trn20)
    add("D4_SizeLiquidityVal", "d4_turn_surge", np.where(trn20 > 0, trn / trn20, 1.0))
    add("D4_SizeLiquidityVal", "d4_turn_sweet", (trn >= 2.0) & (trn <= 12.0))
    add("D4_SizeLiquidityVal", "d4_close_raw", d["close_raw"][sig_ti, jj])
    add("D4_SizeLiquidityVal", "d4_pe_profitable", np.isfinite(pe_v) & (pe_v > 0) & (pe_v < 200))
    add("D4_SizeLiquidityVal", "d4_pb_mrq", np.clip(np.nan_to_num(pb_v, nan=3.0), 0.0, 30.0))
    add("D4_SizeLiquidityVal", "d4_days_listed", d["days_listed"][sig_ti, jj])

    # --- D5: New Addition & Concept Purity ---
    days_since_kpl = np.full(n, 999.0, dtype=np.float32)
    days_since_ir = np.full(n, 999.0, dtype=np.float32)
    ir_cnt_all = np.zeros(n, dtype=np.float32)
    kpl_emg = np.zeros(n, dtype=np.float32)
    kpl_tot_d = np.zeros(n, dtype=np.float32)

    kpl_map = ctx["kpl_add_tis"]
    kpl_emg_m = ctx["kpl_add_emg"]
    kpl_days_m = ctx["kpl_add_days"]
    ir_map = ctx["ir_add_tis"]
    ir_all_m = ctx["ir_all_tis"]

    for idx_i in range(n):
        j_i = int(jj[idx_i])
        k_i = int(kk[idx_i])
        t_i = int(sig_ti[idx_i])
        b_i = int(buy_ti[idx_i])
        # KPL first add: strictly <= b_i for tradable_t1_date
        kl = kpl_map.get((j_i, k_i))
        if kl:
            pos = int(np.searchsorted(kl, b_i, side="right")) - 1
            if pos >= 0:
                days_since_kpl[idx_i] = float(b_i - kl[pos])
                kpl_emg[idx_i] = 1.0 if kpl_emg_m.get((j_i, k_i), False) else 0.0
                kpl_tot_d[idx_i] = float(kpl_days_m.get((j_i, k_i), 1))
        # IR mention: strictly <= t_i (if EOD, safe_eod_date <= sig_ti; if OPEN, safe_open_date <= buy_ti)
        chk_t = t_i if is_eod[idx_i] else b_i
        irl = ir_map.get((j_i, k_i))
        if irl:
            pos = int(np.searchsorted(irl, chk_t, side="right")) - 1
            if pos >= 0:
                days_since_ir[idx_i] = float(chk_t - irl[pos])
        ira = ir_all_m.get(j_i)
        if ira:
            p_hi = int(np.searchsorted(ira, chk_t, side="right"))
            p_lo = int(np.searchsorted(ira, max(0, chk_t - 60), side="left"))
            ir_cnt_all[idx_i] = float(p_hi - p_lo)

    src_mask = df["src_mask"].to_numpy(dtype=np.int8)
    n_linked = df["n_linked_themes"].to_numpy(dtype=np.float32)
    mpct = df["mainop_pct"].to_numpy(dtype=np.float32)
    dl_arr = f["d4_days_listed"]
    et_arr = df["entry_type"].astype(str).to_numpy()

    add("D5_NewAddPurity", "d5_days_since_kpl", np.minimum(days_since_kpl, 250.0))
    add("D5_NewAddPurity", "d5_kpl_add_3d", days_since_kpl <= 3.0)
    add("D5_NewAddPurity", "d5_kpl_add_5d", days_since_kpl <= 5.0)
    add("D5_NewAddPurity", "d5_kpl_add_10d", days_since_kpl <= 10.0)
    add("D5_NewAddPurity", "d5_kpl_add_20d", days_since_kpl <= 20.0)
    add("D5_NewAddPurity", "d5_kpl_emg_yr", kpl_emg)
    add("D5_NewAddPurity", "d5_kpl_hist_days", np.minimum(kpl_tot_d, 30.0))
    add("D5_NewAddPurity", "d5_days_since_ir", np.minimum(days_since_ir, 250.0))
    add("D5_NewAddPurity", "d5_ir_in_1d", days_since_ir <= 1.0)
    add("D5_NewAddPurity", "d5_ir_in_3d", days_since_ir <= 3.0)
    add("D5_NewAddPurity", "d5_ir_in_5d", days_since_ir <= 5.0)
    add("D5_NewAddPurity", "d5_ir_in_10d", days_since_ir <= 10.0)
    add("D5_NewAddPurity", "d5_ir_in_20d", days_since_ir <= 20.0)
    add("D5_NewAddPurity", "d5_ir_in_60d", days_since_ir <= 60.0)
    add("D5_NewAddPurity", "d5_ir_cnt_60d", ir_cnt_all)
    add("D5_NewAddPurity", "d5_any_newadd_10d", (days_since_kpl <= 10.0) | (days_since_ir <= 10.0))
    add("D5_NewAddPurity", "d5_any_newadd_20d", (days_since_kpl <= 20.0) | (days_since_ir <= 20.0))
    add("D5_NewAddPurity", "d5_mainop_pct", mpct)
    add("D5_NewAddPurity", "d5_has_mainop", (src_mask & 4) > 0)
    add("D5_NewAddPurity", "d5_has_ir", (src_mask & 2) > 0)
    add("D5_NewAddPurity", "d5_has_kpl", (src_mask & 1) > 0)
    add("D5_NewAddPurity", "d5_mainop_ge20", mpct >= 20.0)
    add("D5_NewAddPurity", "d5_mainop_ge50", mpct >= 50.0)
    add("D5_NewAddPurity", "d5_n_linked_themes", n_linked)
    add("D5_NewAddPurity", "d5_pure_theme_le2", n_linked <= 2.0)
    add("D5_NewAddPurity", "d5_multi_src_confirm", ((src_mask & 1) > 0).astype(int) + ((src_mask & 2) > 0).astype(int) + ((src_mask & 4) > 0).astype(int) >= 2)
    add("D5_NewAddPurity", "d5_old_cold_new_theme", (dl_arr >= 250.0) & ((days_since_ir <= 20.0) | (days_since_kpl <= 20.0)))

    # --- D6: Cross-Source Heat & Community ---
    h_vals = ctx["heat_tensor"][lag_ti, kk, :]  # strictly lagged!
    for hi_idx, hname in enumerate(ctx["h_num_cols"]):
        add("D6_HeatCommunity", f"d6_{hname}", h_vals[:, hi_idx])
    add("D6_HeatCommunity", "d6_comm_gb_5d", ctx["comm_gb_5d"][lag_ti, jj])
    add("D6_HeatCommunity", "d6_comm_gb_20d", ctx["comm_gb_20d"][lag_ti, jj])
    add("D6_HeatCommunity", "d6_comm_xq_5d", ctx["comm_xq_5d"][lag_ti, jj])
    add("D6_HeatCommunity", "d6_comm_xq_20d", ctx["comm_xq_20d"][lag_ti, jj])

    # --- D7: Youzi / Inst Flows & Margin ---
    add("D7_YouziInstMargin", "d7_yz_cnt_10d", ctx["yz_cnt_10d"][lag_ti, jj])
    add("D7_YouziInstMargin", "d7_yz_cap_10d", ctx["yz_cap_10d"][lag_ti, jj])
    add("D7_YouziInstMargin", "d7_yz_org_10d", ctx["yz_org_10d"][lag_ti, jj])
    add("D7_YouziInstMargin", "d7_yz_all_5d", ctx["yz_all_5d"][lag_ti, jj])
    add("D7_YouziInstMargin", "d7_lhb_lh_5d", ctx["lhb_lh_5d"][lag_ti, jj])
    add("D7_YouziInstMargin", "d7_th_yz_cap_1d", ctx["th_yz_cap"][lag_ti, kk])
    add("D7_YouziInstMargin", "d7_th_yz_cap_3d", ctx["th_yz_cap_3d"][lag_ti, kk])
    add("D7_YouziInstMargin", "d7_th_yz_org_1d", ctx["th_yz_org"][lag_ti, kk])
    add("D7_YouziInstMargin", "d7_th_yz_org_3d", ctx["th_yz_org_3d"][lag_ti, kk])
    add("D7_YouziInstMargin", "d7_th_yz_icons_3d", ctx["th_yz_icons_3d"][lag_ti, kk])
    add("D7_YouziInstMargin", "d7_th_lhasa_3d", ctx["th_lhasa_3d"][lag_ti, kk])
    add("D7_YouziInstMargin", "d7_th_inst_vs_lhasa", ctx["th_yz_org_3d"][lag_ti, kk] - ctx["th_lhasa_3d"][lag_ti, kk] * 1000.0)
    mg_zb = ctx["margin_rzyezb"][buy_ti, jj]
    mg_e = ctx["margin_rzye"][buy_ti, jj] / 1e8
    add("D7_YouziInstMargin", "d7_has_margin", np.isfinite(mg_e) & (mg_e > 0))
    add("D7_YouziInstMargin", "d7_rzyezb", mg_zb)
    add("D7_YouziInstMargin", "d7_rzye_yi", mg_e)
    add("D7_YouziInstMargin", "d7_rzjme_5d_wan", ctx["margin_rzjme5"][buy_ti, jj] / 1e4)
    add("D7_YouziInstMargin", "d7_rz_chg_5d", ctx["margin_chg5"][buy_ti, jj])
    add("D7_YouziInstMargin", "d7_rz_chg_20d", ctx["margin_chg20"][buy_ti, jj])

    # --- D8: Market & Board Sentiment Regime ---
    csi300 = d["csi300_c"]
    csi1000 = d["csi1000_c"]
    bj_idx = d["bj_ew_idx"]
    ti_m5 = np.maximum(0, sig_ti - 5)
    ti_m20 = np.maximum(0, sig_ti - 20)
    ti_m1 = pre_ti
    csi300_r1 = csi300[sig_ti] / np.maximum(csi300[ti_m1], 1e-6) - 1.0
    csi300_r20 = csi300[sig_ti] / np.maximum(csi300[ti_m20], 1e-6) - 1.0
    csi1000_r5 = csi1000[sig_ti] / np.maximum(csi1000[ti_m5], 1e-6) - 1.0
    csi1000_r20 = csi1000[sig_ti] / np.maximum(csi1000[ti_m20], 1e-6) - 1.0
    bj_r1 = d["bj_ew_ret"][sig_ti]
    bj_r5 = d["bj_ew_r5"][sig_ti]
    bj_r20 = bj_idx[sig_ti] / np.maximum(bj_idx[ti_m20], 1e-6) - 1.0
    mkt_ew_5 = pd.Series(np.cumprod(1.0 + np.nan_to_num(d["mkt_ew_ret"]))).pct_change(5).fillna(0.0).to_numpy()[sig_ti]
    mkt_amt_ma5 = pd.Series(d["mkt_amt"]).rolling(5, min_periods=1).mean().to_numpy()[sig_ti]
    mkt_amt_ma20 = pd.Series(d["mkt_amt"]).rolling(20, min_periods=1).mean().to_numpy()[sig_ti]

    add("D8_MarketRegime", "d8_csi300_r1", csi300_r1)
    add("D8_MarketRegime", "d8_csi300_r5", csi_r5)
    add("D8_MarketRegime", "d8_csi300_r20", csi300_r20)
    add("D8_MarketRegime", "d8_csi300_pos", csi_r5 > 0.0)
    add("D8_MarketRegime", "d8_csi1000_r5", csi1000_r5)
    add("D8_MarketRegime", "d8_csi1000_r20", csi1000_r20)
    add("D8_MarketRegime", "d8_bj_ew_r1", bj_r1)
    add("D8_MarketRegime", "d8_bj_ew_r5", bj_r5)
    add("D8_MarketRegime", "d8_bj_ew_r20", bj_r20)
    add("D8_MarketRegime", "d8_bj_r5_pos", bj_r5 > 0.0)
    add("D8_MarketRegime", "d8_mkt_ew_r1", d["mkt_ew_ret"][sig_ti])
    add("D8_MarketRegime", "d8_mkt_ew_r5", mkt_ew_5)
    add("D8_MarketRegime", "d8_mkt_zt_tot", d["mkt_zt_tot"][sig_ti])
    add("D8_MarketRegime", "d8_mkt_zt_20_30", ctx["zt_20_30_tot"][sig_ti])
    add("D8_MarketRegime", "d8_mkt_dt_tot", d["mkt_dt_tot"][sig_ti])
    add("D8_MarketRegime", "d8_mkt_zt_dt_ratio", d["mkt_zt_tot"][sig_ti] / np.maximum(d["mkt_dt_tot"][sig_ti], 1.0))
    add("D8_MarketRegime", "d8_mkt_amt_yi", d["mkt_amt"][sig_ti])
    add("D8_MarketRegime", "d8_mkt_amt_5v20", mkt_amt_ma5 / np.maximum(mkt_amt_ma20, 1.0))

    # --- D9: Second-Order Physical Interactions ---
    add("D9_Interactions", "d9_persist_x_lag5", f["d1_th_hot_streak"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_hr10_x_lag5", f["d2_drag_hr10_pressure"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_wave2_x_lag10", f["d2_drag_wave2"] * (-f["d3_lag_vs_drag10"]))
    add("D9_Interactions", "d9_persist_x_ignite", f["d1_th_hot_streak"] * f["d3_vol_ma20_ratio"] * np.maximum(r1_s, 0.0))
    add("D9_Interactions", "d9_newir10_x_smallmv", f["d5_ir_in_10d"] / np.maximum(fmv, 5.0))
    add("D9_Interactions", "d9_newir20_x_hot_x_lag", f["d5_ir_in_20d"] * f["d1_th_rk_r5"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_kpl5_x_lowpos_x_small", f["d5_kpl_add_5d"] * (1.0 - f["d3_pos60"]) * f["d4_mv_lt_60"])
    add("D9_Interactions", "d9_drag3b_x_lowpos_x_vol", f["d2_drag_streak_ge3"] * (1.0 - f["d3_pos60"]) * f["d3_vol_prev_ratio"])
    add("D9_Interactions", "d9_bjpeer_x_lag5", f["d1_th_bj_peer_up"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_c20peer_x_lag5", f["d1_th_c20_peer_zt"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_instheat_x_lag5", f["d6_inst_lead_minus_retail_lag"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_th_yz_x_smallmv", f["d7_th_yz_cap_3d"] / np.maximum(fmv, 5.0))
    add("D9_Interactions", "d9_wash_x_volsurge", (f["d3_pos20"] < 0.45) * f["d3_vol_ma20_ratio"])
    add("D9_Interactions", "d9_low120_x_ma20cross", (f["d3_pos120"] <= 0.50) * f["d3_cross_ma20"])
    add("D9_Interactions", "d9_th_rk5_x_zt3d", f["d1_th_rk_r5"] * f["d1_th_zt_3d"])
    add("D9_Interactions", "d9_yizi_x_lag5", f["d2_drag_yizi"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_break_x_lag5", f["d2_drag_break"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_mainop20_x_hot_x_lag", f["d5_mainop_ge20"] * f["d1_th_rk_r5"] * (-f["d3_lag_vs_th5"]))
    add("D9_Interactions", "d9_ret_per_turn_x_clv", (r1_s / np.maximum(trn, 0.5)) * f["d3_clv"])
    add("D9_Interactions", "d9_turnsweet_x_hot", f["d4_turn_sweet"] * f["d1_th_rk_r5"])
    add("D9_Interactions", "d9_small25_x_stag8", (fmv <= 25.0) * (r5_p <= 0.08) * f["d1_th_rk_r5"])
    add("D9_Interactions", "d9_heatsurge_x_stag", f["d6_surge_ratio_5d_vs_60d"] * (-r5_p))

    # --- EXTRA 42 STRICT PIT FACTORS (Total ~286 across 9 dims) ---
    # D1 extra
    th20_c = d["th_20cm_zt_cnt"][sig_ti, kk].astype(np.float32)
    th10_c = d["th_10cm_zt_cnt"][sig_ti, kk].astype(np.float32)
    thzb_c = d["th_zb_cnt"][sig_ti, kk].astype(np.float32)
    add("D1_ThemePersistence", "d1_th_20cm_zt_cnt", th20_c)
    add("D1_ThemePersistence", "d1_th_10cm_zt_cnt", th10_c)
    add("D1_ThemePersistence", "d1_th_20cm_share", th20_c / np.maximum(1.0, f["d1_th_zt_cnt"]))
    add("D1_ThemePersistence", "d1_th_zb_cnt", thzb_c)
    add("D1_ThemePersistence", "d1_th_zb_rate", thzb_c / np.maximum(1.0, f["d1_th_zt_cnt"] + thzb_c))
    add("D1_ThemePersistence", "d1_th_r1_accel", f["d1_th_ew_r1"] - f["d1_th_ew_r3"] / 3.0)
    add("D1_ThemePersistence", "d1_th_c20_10_resonate", (th20_c >= 1.0) & (th10_c >= 2.0))

    # D3 extra
    o_raw = d["open_raw"][sig_ti, jj]
    h_raw = d["high_raw"][sig_ti, jj]
    l_raw = d["low_raw"][sig_ti, jj]
    c_raw = d["close_raw"][sig_ti, jj]
    rng_raw = np.maximum(h_raw - l_raw, 1e-6)
    typ_adj = (d["adj_high"][sig_ti, jj] + d["adj_low"][sig_ti, jj] + ac_s) / 3.0
    add("D3_StagnationTech", "d3_vp_slope_3d", r3_s / np.maximum(f["d3_amp_5d"], 0.02))
    add("D3_StagnationTech", "d3_body_ratio", (c_raw - o_raw) / rng_raw)
    add("D3_StagnationTech", "d3_open_to_close", np.where(o_raw > 0, c_raw / o_raw - 1.0, 0.0))
    add("D3_StagnationTech", "d3_lower_shadow", (np.minimum(o_raw, c_raw) - l_raw) / rng_raw)
    add("D3_StagnationTech", "d3_break_20d_high", ac_s >= ctx["prev_hi20"][sig_ti, jj] * 0.99)
    add("D3_StagnationTech", "d3_break_60d_high", ac_s >= ctx["prev_hi60"][sig_ti, jj] * 0.99)
    add("D3_StagnationTech", "d3_tight_base_5d", ctx["amp_5d"][pre_ti, jj] <= 0.045)
    add("D3_StagnationTech", "d3_vol_ratio_3v20", ctx["vol_3v20"][sig_ti, jj])
    add("D3_StagnationTech", "d3_close_vs_vwap_proxy", np.where(typ_adj > 0, ac_s / typ_adj - 1.0, 0.0))
    add("D3_StagnationTech", "d3_prev_pos60", d["pos60"][pre_ti, jj])

    # D4 extra
    add("D4_SizeLiquidityVal", "d4_subnew_1y", (dl_arr >= 20.0) & (dl_arr <= 250.0))
    add("D4_SizeLiquidityVal", "d4_subnew_2y", (dl_arr >= 20.0) & (dl_arr <= 500.0))
    add("D4_SizeLiquidityVal", "d4_no_overhead_60", f["d3_dd60"] > -0.10)
    add("D4_SizeLiquidityVal", "d4_deep_drawdown_120", f["d3_dd120"] < -0.35)
    add("D4_SizeLiquidityVal", "d4_chip_vacuum", (1.0 - f["d3_prev_pos60"]) / np.maximum(f["d4_turn_ma20_pct"], 0.5))
    add("D4_SizeLiquidityVal", "d4_price_lt_20", c_raw < 20.0)

    # D5 extra
    add("D5_NewAddPurity", "d5_ir_accel_7v60", (days_since_ir <= 7.0) & (ir_cnt_all <= 2.0))
    add("D5_NewAddPurity", "d5_kpl_ir_resonate", (days_since_kpl <= 20.0) & (days_since_ir <= 20.0))
    add("D5_NewAddPurity", "d5_newadd_hot_resonate", f["d5_any_newadd_20d"] * f["d1_th_rk_r1"])

    # D7 extra
    add("D7_YouziInstMargin", "d7_th_yz_net_ratio", (f["d7_th_yz_cap_3d"] + f["d7_th_yz_org_3d"]) / np.maximum(f["d7_th_lhasa_3d"] * 1000.0 + 1000.0, 1000.0))
    add("D7_YouziInstMargin", "d7_th_yz_sweep_cnt", ctx["th_yz_cnt_3d"][lag_ti, kk])
    add("D7_YouziInstMargin", "d7_stock_yz_prev10", f["d7_yz_cnt_10d"] > 0.5)
    add("D7_YouziInstMargin", "d7_th_org_gt_cap", (f["d7_th_yz_org_3d"] > f["d7_th_yz_cap_3d"]) & (f["d7_th_yz_org_3d"] > 5000.0))

    # D8 extra
    chx_s = pd.Series(d["chinext_c"])
    chx_r5 = chx_s.pct_change(5).fillna(0.0).to_numpy(dtype=np.float32)
    chx_ma20 = chx_s.rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    chx_vs_ma20 = np.where(chx_ma20 > 0, d["chinext_c"] / chx_ma20 - 1.0, 0.0).astype(np.float32)
    c1k_s = pd.Series(csi1000)
    c1k_ma20 = c1k_s.rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    c1k_vs_ma20 = np.where(c1k_ma20 > 0, csi1000 / c1k_ma20 - 1.0, 0.0).astype(np.float32)
    add("D8_MarketRegime", "d8_yest_zt20_open_prem", d["yest_zt20_open_prem"][sig_ti])
    add("D8_MarketRegime", "d8_yest_zt20_close_prem", d["yest_zt20_close_prem"][sig_ti])
    add("D8_MarketRegime", "d8_yest_zt20_wr", d["yest_zt20_wr"][sig_ti])
    add("D8_MarketRegime", "d8_mkt_zb_rate", d["mkt_zb_rate"][sig_ti])
    add("D8_MarketRegime", "d8_chinext_r5", chx_r5[sig_ti])
    add("D8_MarketRegime", "d8_chinext_vs_ma20", chx_vs_ma20[sig_ti])
    add("D8_MarketRegime", "d8_csi1000_vs_ma20", c1k_vs_ma20[sig_ti])

    # D9 extra
    add("D9_Interactions", "d9_20cm_prem_x_th_hot", f["d8_yest_zt20_close_prem"] * f["d1_th_rk_r1"])
    add("D9_Interactions", "d9_chip_break_x_smallmv", f["d3_break_20d_high"] * (20.0 / np.maximum(fmv, 5.0)))
    add("D9_Interactions", "d9_ignite_body_x_vol", f["d3_open_to_close"] * f["d3_vol_ma20_ratio"] * f["d3_clv"])
    add("D9_Interactions", "d9_echelon20_x_stag", f["d1_th_20cm_zt_cnt"] * (-f["d3_r10_prev"]))
    add("D9_Interactions", "d9_subnew_x_hot", f["d4_subnew_2y"] * f["d1_th_ew_r1"])
    add("D9_Interactions", "d9_tight_base_x_ignite", (1.0 / np.maximum(ctx["amp_5d"][pre_ti, jj], 0.02)) * np.maximum(r1_s, 0.0))

    out_df = pd.concat([df.reset_index(drop=True), pd.DataFrame(f)], axis=1)
    tot_f = sum(len(v) for v in dims.values())
    print(f"[Enrich Done] {n} rows enriched with {tot_f} PIT factors across 9 dims in {time.time() - t0:.1f}s.", flush=True)
    return out_df, dims


def run_200plus_factor_atlas_is(
    df: pd.DataFrame,
    dims: dict[str, list[str]],
    ret_col: str,
    pool_name: str,
    is_lo: str = "2020-08-24",
    is_hi: str = "2023-12-31",
    oos_lo: str = "2024-01-01",
    oos_hi: str = "2025-06-30",
) -> pd.DataFrame:
    """
    Scan ALL 240+ factors strictly inside IS(2021-2023) using:
    - Top-30% vs Bottom-70% (or True vs False for binary) net mean spread & Welch t-stat
    - Spearman rank IC in IS and per-year IS stability (2021, 2022, 2023 sign consistency)
    - Coverage drift audit (non-zero / True share in IS vs blind OOS_ex924)
    Note: Blind OOS spread is ONLY recorded for post-hoc audit, NEVER used for selection!
    """
    work = df[np.isfinite(df[ret_col])].copy()
    is_df = work[(work["buy_date"] >= is_lo) & (work["buy_date"] <= is_hi)]
    oos_df = work[
        (work["buy_date"] >= oos_lo)
        & (work["buy_date"] <= oos_hi)
        & (~((work["buy_date"] >= EX924_LO) & (work["buy_date"] <= EX924_HI)))
    ]

    if is_df.empty:
        return pd.DataFrame()

    y_is = is_df[ret_col].to_numpy(dtype=float)
    yr_is = is_df["buy_date"].str[:4].to_numpy()
    y_oos = oos_df[ret_col].to_numpy(dtype=float) if not oos_df.empty else np.array([])

    records = []
    for dim_name, fnames in dims.items():
        for fn in fnames:
            x_is = is_df[fn].to_numpy(dtype=float)
            x_oos = oos_df[fn].to_numpy(dtype=float) if not oos_df.empty else np.array([])
            uniq = np.unique(x_is)
            is_bin = len(uniq) <= 2

            if is_bin:
                m_is = x_is > 0.5
                m_oos = x_oos > 0.5 if len(x_oos) else np.array([], dtype=bool)
                cov_is = float(m_is.mean() * 100.0)
                cov_oos = float(m_oos.mean() * 100.0) if len(m_oos) else 0.0
                rule_str = "==1"
            else:
                # Top 30% threshold calibrated strictly on IS!
                q70 = float(np.nanpercentile(x_is, 70))
                m_is = x_is >= q70
                if m_is.mean() > 0.85 or m_is.mean() < 0.05:
                    q_med = float(np.nanmedian(x_is))
                    m_is = x_is > q_med
                    thr_used = q_med
                else:
                    thr_used = q70
                m_oos = (x_oos >= thr_used) if len(x_oos) else np.array([], dtype=bool)
                cov_is = float(m_is.mean() * 100.0)
                cov_oos = float(m_oos.mean() * 100.0) if len(m_oos) else 0.0
                rule_str = f">={thr_used:.3f}"

            n_t, n_f = int(m_is.sum()), int((~m_is).sum())
            if n_t < 10 or n_f < 10 or np.std(x_is) < 1e-9:
                records.append({
                    "pool": pool_name, "dim": dim_name, "factor": fn, "rule_is": rule_str,
                    "n_is_true": n_t, "n_is_false": n_f,
                    "cov_is_pct": round(cov_is, 1), "cov_oos_pct": round(cov_oos, 1),
                    "is_spread_pp": np.nan, "t_stat": np.nan, "is_ic": np.nan,
                    "is_yr_same_sign": 0, "oos_blind_spread_pp": np.nan,
                })
                continue

            r_t, r_f = y_is[m_is], y_is[~m_is]
            sp_is = float((r_t.mean() - r_f.mean()) * 100.0)
            t_val, p_val = stats.ttest_ind(r_t, r_f, equal_var=False)
            ic_val, _ = stats.spearmanr(x_is, y_is)

            # Year-by-year stability inside IS (2021, 2022, 2023)
            same_sign = 0
            n_yr_valid = 0
            for yr in ("2020", "2021", "2022", "2023"):
                ym = yr_is == yr
                mt_y = m_is & ym
                mf_y = (~m_is) & ym
                if mt_y.sum() >= 5 and mf_y.sum() >= 5:
                    n_yr_valid += 1
                    sp_y = y_is[mt_y].mean() - y_is[mf_y].mean()
                    if (sp_y > 0 and sp_is > 0) or (sp_y < 0 and sp_is < 0):
                        same_sign += 1

            sp_oos = np.nan
            if len(m_oos) and m_oos.sum() >= 5 and (~m_oos).sum() >= 5:
                sp_oos = float((y_oos[m_oos].mean() - y_oos[~m_oos].mean()) * 100.0)

            records.append({
                "pool": pool_name, "dim": dim_name, "factor": fn, "rule_is": rule_str,
                "n_is_true": n_t, "n_is_false": n_f,
                "cov_is_pct": round(cov_is, 1), "cov_oos_pct": round(cov_oos, 1),
                "cov_drift_ratio": round(cov_oos / max(cov_is, 0.1), 2),
                "is_true_mean_pct": round(float(r_t.mean() * 100.0), 2),
                "is_false_mean_pct": round(float(r_f.mean() * 100.0), 2),
                "is_true_wr_pct": round(float((r_t > 0).mean() * 100.0), 1),
                "is_spread_pp": round(sp_is, 2),
                "t_stat": round(float(t_val), 2),
                "p_val": round(float(p_val), 4),
                "is_ic": round(float(ic_val), 4) if np.isfinite(ic_val) else 0.0,
                "is_yr_same_sign": f"{same_sign}/{n_yr_valid}",
                "oos_blind_spread_pp": round(sp_oos, 2) if np.isfinite(sp_oos) else np.nan,
            })

    res_df = pd.DataFrame(records)
    if not res_df.empty:
        res_df["abs_t"] = res_df["t_stat"].abs()
        res_df = res_df.sort_values("abs_t", ascending=False).drop(columns=["abs_t"]).reset_index(drop=True)
    return res_df
