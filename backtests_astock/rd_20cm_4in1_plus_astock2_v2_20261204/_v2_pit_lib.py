#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_v2_pit_lib.py — Strictly PIT (<= max_dt, T-1 / 09:25 causal) loaders for A1-A4 features."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
BASE_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
OUT_DIR = SIM / "backtests_astock/rd_20cm_4in1_plus_astock2_v2_20261204"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
MR_PQ = SIM / "data/feature_store/mainline_reflexivity_pit.parquet"
ZS_V2_PQ = SIM / "data/feature_store/zsxq_v2_event_state_pit.parquet"
MP_PQ = SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/market_panel_pit.parquet"


def build_stock_sfc_pit(target_c6: set[str], max_dt: str) -> pd.DataFrame:
    """Compute strictly T-1 PIT stock features (ret_60d, turn_20d, spike_fade_cnt) <= max_dt."""
    cols = [
        "date", "code6", "mkt", "adj_close", "ret_5d", "ret_20d", "ret_60d",
        "turn_pct", "turn_20d_mean", "amt_20d_mean", "amt_yi", "real_free_mcap_yi", "is_zt", "streak",
    ]
    sfc = pd.read_parquet(
        SFC_PQ,
        columns=cols,
        filters=[("date", ">=", "2024-01-01"), ("date", "<=", max_dt)],
    )
    sfc = sfc[(sfc["mkt"] != "30cm") & sfc["code6"].isin(target_c6)].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    rows = []
    for c6, g in sfc.groupby("code6", sort=False):
        dts = g["date"].astype(str).to_numpy()
        ac = g["adj_close"].to_numpy(np.float64)
        mkt = str(g["mkt"].iloc[0])
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        stk = g["streak"].fillna(0).to_numpy(np.int16)
        r20 = g["ret_20d"].fillna(0.0).to_numpy(np.float64)
        r60 = g["ret_60d"].fillna(0.0).to_numpy(np.float64)
        t20 = g["turn_20d_mean"].fillna(0.0).to_numpy(np.float64)
        a20 = g["amt_20d_mean"].fillna(0.0).to_numpy(np.float64)

        n = len(dts)
        pac = np.empty(n, dtype=np.float64)
        pac[0] = ac[0]
        pac[1:] = ac[:-1]
        ret1 = np.where(pac > 0, ac / pac - 1.0, 0.0)
        sp_thr = 0.15 if mkt == "20cm" else 0.095
        is_sp = is_zt | (ret1 >= sp_thr)
        r20_pr = np.zeros(n, dtype=np.float64)
        r20_pr[1:] = r20[:-1]
        iso_sp = is_sp & (r20_pr < 0.25) & (stk <= 2)

        sf250 = np.zeros(n, dtype=np.int32)
        sf120 = np.zeros(n, dtype=np.int32)
        for t in range(1, n):
            if dts[t] < "2025-02-01":
                continue
            lo = max(1, t - 250)
            sp_idx = np.flatnonzero(iso_sp[lo:t]) + lo
            c250, c120, last_s = 0, 0, -999
            for s in sp_idx:
                if s - last_s < 8:
                    continue
                hi_u = min(t + 1, s + 11)
                if hi_u <= s + 1:
                    continue
                p0, p1 = pac[s], ac[s]
                if p1 <= p0:
                    continue
                sub_ac = ac[s + 1 : hi_u]
                if np.any((sub_ac > 0) & (sub_ac <= p0 + 0.30 * (p1 - p0))):
                    c250 += 1
                    if s >= t - 120:
                        c120 += 1
                    last_s = s
            sf250[t], sf120[t] = c250, c120

        # Shift by 1 so row dt gets T-1 close values (100% known before T 09:25)
        for i in range(1, n):
            if dts[i] >= "2025-02-13":
                rows.append((dts[i], c6, float(r60[i - 1]), float(t20[i - 1]), float(a20[i - 1]), int(sf250[i - 1]), int(sf120[i - 1])))

    return pd.DataFrame(rows, columns=["dt", "c6", "sfc_prev_ret_60d", "sfc_prev_turn_20d_mean", "sfc_prev_amt_20d_mean", "spike_fade_250d", "spike_fade_120d"])


def build_sw2_0925_and_mr_pit(max_dt: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build strictly causal (T-1 MR/ZS + T 09:25 SW2 auction rank) tables <= max_dt."""
    mp = pd.read_parquet(
        MP_PQ,
        columns=["dt", "c6", "sw2", "is_st", "is_20cm", "open_ret", "prev_amt_yi"],
        filters=[("dt", ">=", "2025-02-01"), ("dt", "<=", max_dt)],
    )
    mp = mp[mp["c6"].str.startswith(("00", "60", "30", "688", "689")) & (~mp["is_st"].eq(True))].sort_values(["c6", "dt"], kind="mergesort")
    mp["prev_sw2"] = mp.groupby("c6")["sw2"].shift(1)
    cal = sorted(mp["dt"].unique())
    nxt_map = {cal[i]: cal[i + 1] for i in range(len(cal) - 1)}

    # T 09:25 SW2 auction strength using T-1 sw2 membership
    v = mp[mp["prev_sw2"].notna() & mp["open_ret"].notna()].copy()
    v["op_zt"] = np.where(v["is_20cm"].eq(True), v["open_ret"] >= 0.195, v["open_ret"] >= 0.096).astype(np.float64)
    g = v.groupby(["dt", "prev_sw2"], as_index=False).agg(
        sw2_n=("open_ret", "size"),
        sw2_0925_open_mean=("open_ret", "mean"),
        sw2_0925_zt_cnt=("op_zt", "sum"),
        sw2_prev_amt_med=("prev_amt_yi", "median"),
    )
    g = g[g["sw2_n"] >= 3].rename(columns={"prev_sw2": "sw2_id"})

    # Mainline reflexivity (drop ALL fwd_* cols; shift trade_date -> next dt via nxt_map)
    mr_cols = [
        "trade_date", "theme_layer", "theme_id", "score_track4_reflex", "score_track2_money",
        "score_track1_info", "F_flash_1d_z60", "amt_surge_20d", "F_rel_spread_ratio_2d", "F_spiral_break_alert",
    ]
    mr = pd.read_parquet(MR_PQ, columns=mr_cols, filters=[("trade_date", ">=", "2025-02-01"), ("trade_date", "<=", max_dt)])
    mr["dt"] = mr["trade_date"].astype(str).map(nxt_map)
    mr = mr.dropna(subset=["dt"]).drop(columns=["trade_date"])

    mr_sw2 = mr[mr["theme_layer"] == "SW2"].drop(columns=["theme_layer"]).rename(columns={"theme_id": "sw2_id"})
    mr_sub = mr[mr["theme_layer"] == "SUB_THEME"].drop(columns=["theme_layer"]).rename(columns={"theme_id": "cli_sub"})

    # Combine T 09:25 open rank + T-1 SW2 score_track4_reflex into 09:25 composite percentile rank
    sw_0925 = g.merge(mr_sw2[["dt", "sw2_id", "score_track4_reflex"]], on=["dt", "sw2_id"], how="left")
    sw_0925["score_track4_reflex"] = sw_0925["score_track4_reflex"].fillna(0.0)
    sw_0925["_op_rk"] = sw_0925.groupby("dt")["sw2_0925_open_mean"].rank(pct=True)
    sw_0925["_zt_rk"] = sw_0925.groupby("dt")["sw2_0925_zt_cnt"].rank(pct=True)
    sw_0925["_t4_rk"] = sw_0925.groupby("dt")["score_track4_reflex"].rank(pct=True)
    sw_0925["_comb"] = 0.40 * sw_0925["_op_rk"] + 0.30 * sw_0925["_zt_rk"] + 0.30 * sw_0925["_t4_rk"]
    sw_0925["sw2_0925_comp_rk"] = sw_0925.groupby("dt")["_comb"].rank(pct=True)
    sw_0925 = sw_0925[["dt", "sw2_id", "sw2_0925_open_mean", "sw2_0925_zt_cnt", "sw2_0925_comp_rk", "sw2_prev_amt_med"]]

    # zsxq_v2_event_state_pit (shift trade_date -> next dt via nxt_map, strictly T-1 close)
    zs_cols = [
        "trade_date", "theme_layer", "theme_id", "sm_S_negdiv_5d", "sm_neg_div_day",
        "F2_08_resp_neg_div_3d_sum", "F2_09_resp_neg_div_5d_sum", "F4_21_is_state5_break",
        "sm_lifecycle_code", "F2_17_resp_confirm_minus_neg_5d",
    ]
    zs = pd.read_parquet(ZS_V2_PQ, columns=zs_cols, filters=[("trade_date", ">=", "2025-02-01"), ("trade_date", "<=", max_dt)])
    zs["dt"] = zs["trade_date"].astype(str).map(nxt_map)
    zs = zs.dropna(subset=["dt"]).drop(columns=["trade_date"])

    stock_sw2_map = mp[mp["dt"] >= "2025-02-13"][["dt", "c6", "prev_sw2"]].rename(columns={"prev_sw2": "sw2_eff"})
    return stock_sw2_map, sw_0925, mr_sw2, mr_sub, zs
