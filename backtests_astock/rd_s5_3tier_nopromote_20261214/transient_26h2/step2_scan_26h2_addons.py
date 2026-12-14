#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_scan_26h2_addons.py — Scan Prototypes A/B/C/D (<=3 hard rules) on 2026H2 & high-volume idle days."""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
CB_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_tgb_top10_w1_20261211/track_cb")
for _p in (HERE, CB_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import _common_26h2 as c26  # noqa: E402
import _cb_common as cbc  # noqa: E402


def build_base_data(ctx: dict[str, Any], busy_info: dict[str, Any]) -> dict[str, Any]:
    """Load strict-PIT SFC, SW2 MR surge, non-val PB, and main portfolio busy/overlap sets."""
    sfc_cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
        "ret_5d", "ret_10d", "ret_20d", "dd_from_20d_high", "dist_ma5", "dist_ma20",
        "amt_20d_mean", "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d",
        "first_seal_hhmm", "reopen_cnt", "reg_risk_10d", "reg_letter_10d",
        "halt_10d", "zdjk_active", "tox_90d",
    ]
    sfc = pq.read_table(c26.SFC_PQ, columns=sfc_cols, filters=[("mkt", "in", ["SH10", "SZ10", "20cm"])]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)
    sfc["real_turn"] = np.where(
        sfc["real_free_mcap_yi"].fillna(0.0) > 0.0,
        sfc["amt_yi"].astype(float) / sfc["real_free_mcap_yi"].astype(float) * 100.0,
        sfc["turn_pct"].astype(float),
    )

    # Causal space_10d100 / space_30d200 for codes hitting streak>=2 or 20cm>=10亿 (A1..A4 exclusion!)
    zt_codes = set(sfc.loc[(sfc["streak"] >= 2) | ((sfc["mkt"] == "20cm") & (sfc["amt_20d_mean"].fillna(0.0) >= 10.0)), "code6"].unique())
    sp_map, rst_map = c26.compute_abn_series_for_codes(sfc[sfc["code6"].isin(zt_codes)], ctx["cal"], ctx["idx_maps"])
    sp_min_arr = np.full(len(sfc), 999.0, dtype=float)
    for idx_r, (d, c) in enumerate(zip(sfc["date"], sfc["code6"])):
        v = sp_map.get((d, c))
        if v is not None:
            sp_min_arr[idx_r] = min(v[0], v[1])
    sfc["min_abn_space"] = sp_min_arr

    # Strict PIT SW2 mainline_reflexivity attach (trade_date == sig_date)
    if str(c26.SIM / "backtests_astock/rd_tgb_top10_w1_20261211/track_cb") not in sys.path:
        sys.path.insert(0, str(c26.SIM / "backtests_astock/rd_tgb_top10_w1_20261211/track_cb"))
    iv = cbc.load_sw2_pit_intervals()
    mr = pq.read_table(c26.MR_PQ, columns=["trade_date", "theme_layer", "theme_name", "amt_surge_20d", "F_zt_1d", "score_track4_reflex"], filters=[("theme_layer", "==", "SW2")]).to_pandas()
    mr["trade_date"] = mr["trade_date"].astype(str).str[:10]
    mr_map = dict(zip(zip(mr["trade_date"], mr["theme_name"].astype(str)), zip(mr["amt_surge_20d"].astype(float), mr["F_zt_1d"].astype(float), mr["score_track4_reflex"].astype(float))))

    # Policy-bottom non-valuation fields (only through 2026-11-27 max)
    pb = pq.read_table(c26.PB_PQ, columns=["date", "v3_score_live", "fn_t_policy_pulse_z20", "csi300_dd60", "s2_four_gate_on"]).to_pandas()
    pb["date"] = pb["date"].astype(str).str[:10]
    pb_map = {str(r.date): (float(r.v3_score_live or 0.0), float(r.fn_t_policy_pulse_z20 or 0.0), float(r.csi300_dd60 or 0.0), int(r.s2_four_gate_on or 0)) for r in pb.itertuples(index=False)}

    # Overlap reference sets from S4.5 M3+M2 narrow triggers
    t_main = pd.concat([busy_info["t3"], busy_info["v3_n"][~busy_info["v3_n"]["is_untrig"].fillna(False)]], ignore_index=True)
    ov_sets = {
        "main_picked": set(zip(busy_info["t3"]["buy_date"].astype(str).str[:10], busy_info["t3"]["code6"].astype(str).str.zfill(6))),
        "s_3to4_pool": set(zip(t_main.loc[t_main["sid"] == "s_3to4", "buy_date"].astype(str).str[:10], t_main.loc[t_main["sid"] == "s_3to4", "code6"].astype(str).str.zfill(6))),
        "s_2to3_pool": set(zip(t_main.loc[t_main["sid"] == "s_2to3", "buy_date"].astype(str).str[:10], t_main.loc[t_main["sid"] == "s_2to3", "code6"].astype(str).str.zfill(6))),
        "s_20cm_pool": set(zip(t_main.loc[t_main["sid"].str.startswith("s_20cm"), "buy_date"].astype(str).str[:10], t_main.loc[t_main["sid"].str.startswith("s_20cm"), "code6"].astype(str).str.zfill(6))),
    }
    busy_0925 = set(busy_info["busy_0925"]) | {"2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"}
    return {"sfc": sfc, "iv": iv, "mr_map": mr_map, "pb_map": pb_map, "rst_map": rst_map, "ov_sets": ov_sets, "busy_0925": busy_0925}


def _sim_hold_n(
    dts: list[str], opens: np.ndarray, highs: np.ndarray, closes: np.ndarray,
    adj_c: np.ndarray, qfs: np.ndarray, is_dt: np.ndarray, is_yz: np.ndarray,
    b0: int, hold_days: int = 1, fee_rt: float = c26.FEE_80,
) -> dict[str, Any]:
    """Causal exit at b0+hold_days close (deferring limit-down cleanly)."""
    n = len(dts)
    qf0 = float(qfs[b0]) if float(qfs[b0]) > 0 else 1.0
    buy_adj = float(opens[b0]) / qf0
    if buy_adj <= 0.0 or not np.isfinite(buy_adj) or b0 + 1 >= n:
        return {"ok": False}
    k = min(b0 + hold_days, n - 1)
    if bool(is_dt[k]) and k < n - 1:
        kd = k + 1
        while kd < n - 1 and bool(is_yz[kd] and is_dt[kd]):
            kd += 1
        ex_k, ex_px, ex_hh = kd, float(opens[kd]), 925
    else:
        ex_k, ex_px, ex_hh = k, float(closes[k]), 1500
    qfe = float(qfs[ex_k]) if float(qfs[ex_k]) > 0 else 1.0
    ex_adj = ex_px / qfe
    nr = (ex_adj / buy_adj) * (1.0 - fee_rt) - 1.0
    segs = c26.build_daily_mtm_segs(dts, adj_c, b0, ex_k, buy_adj, ex_adj, fee_rt)
    return {"ok": True, "exit_date": str(dts[ex_k])[:10], "exit_hhmm": ex_hh, "net_ret": float(nr), "mtm": segs}


def build_proto_ad_candidates(ctx: dict[str, Any], bdata: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract Prototype A (3->4 sector surge) and Prototype D (2->3 tail-seal / divergence) candidates."""
    sfc = bdata["sfc"]
    sub10 = sfc[sfc["mkt"].isin(["SH10", "SZ10"])].copy()
    c_need = set(sub10.loc[sub10["streak"].isin([2, 3]) & sub10["is_zt"].fillna(False) & (~sub10["is_st"].fillna(True)), "code6"].unique())
    sub10 = sub10[sub10["code6"].isin(c_need)].sort_values(["code6", "date"], kind="mergesort")
    bms = {"60": ctx["idx_maps"]["sh000002"], "00": ctx["idx_maps"]["sz399107"]}

    rows_a, rows_d = [], []
    for c6, g in sub10.groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        dts = g["date"].tolist()
        op = g["open"].to_numpy(float); hi = g["high"].to_numpy(float); cl = g["close"].to_numpy(float)
        ac = g["adj_close"].to_numpy(float); qf = g["qfq_factor"].to_numpy(float)
        opr = g["open_ret"].to_numpy(float); amt = g["amt_yi"].to_numpy(float)
        rt = g["real_turn"].to_numpy(float); ld = g["listed_days"].fillna(0.0).to_numpy(float)
        iz = g["is_zt"].fillna(False).to_numpy(bool); idt = g["is_dt"].fillna(False).to_numpy(bool)
        iyz = g["is_yizi"].fillna(False).to_numpy(bool); st = g["is_st"].fillna(True).to_numpy(bool)
        stk = g["streak"].fillna(0).to_numpy(int)
        zd = g["zdjk_active"].fillna(False).to_numpy(bool); hl = g["halt_10d"].fillna(0).to_numpy(int)
        rl = g["reg_letter_10d"].fillna(0).to_numpy(int); tx = g["tox_90d"].fillna(False).to_numpy(bool)
        sp = g["min_abn_space"].to_numpy(float)
        fseal = g["first_seal_hhmm"].fillna(-1.0).to_numpy(float)
        ro = g["reopen_cnt"].fillna(0.0).to_numpy(float)
        nms = g["name"].astype(str).tolist()
        t10, t30 = bdata["rst_map"].get(c6, ([], []))
        idx_m = bms.get(c6[:2], bms["00"])
        m = len(dts)
        for i in range(m - 1):
            sd, bd = dts[i], dts[i + 1]
            if ctx["next_map"].get(sd) != bd or ld[i] <= 20 or st[i] or st[i + 1]: continue
            if (not iz[i]) or (stk[i] not in (2, 3)): continue
            if zd[i] or hl[i] != 0 or rl[i] != 0 or tx[i] or sp[i] <= 18.0: continue
            b0 = i + 1
            if iyz[b0] or op[b0] <= 0.0 or not np.isfinite(opr[b0]): continue
            sw2 = cbc.lookup_sw2_pit(c6, sd, bdata["iv"])
            mrec = bdata["mr_map"].get((sd, sw2), (np.nan, np.nan, np.nan))
            ex93 = c26.sim_zt_ride_93(dts, op, hi, cl, ac, qf, iz, idt, iyz, b0, c6, idx_m, t10, t30, c26.FEE_80, 8)
            ex2 = c26.sim_simple2_dt(dts, op, hi, cl, ac, qf, iz, idt, iyz, b0, c26.FEE_80, 8)
            if not ex93["ok"]: continue
            rec = {
                "sig_date": sd, "buy_date": bd, "buy_hhmm": 925, "exit_date": ex93["exit_date"], "exit_hhmm": ex93["exit_hhmm"],
                "code6": c6, "name": nms[i], "score": float(amt[i]), "net_ret_080": float(ex93["net_ret"]),
                "net_ret_s2": float(ex2["net_ret"]) if ex2["ok"] else np.nan,
                "exit_date_s2": ex2["exit_date"] if ex2["ok"] else ex93["exit_date"],
                "exit_hhmm_s2": ex2["exit_hhmm"] if ex2["ok"] else ex93["exit_hhmm"],
                "mtm_pairs_json": json.dumps(ex93["mtm"]), "hs_hold_ret": c26.calc_hs_hold_ret(sd, ex93["exit_date"], ctx["idx_maps"]["sh000300"]),
                "sig_yizi": bool(iyz[i]), "open_ret": float(opr[b0]), "amt_yi": float(amt[i]),
                "real_turn": float(rt[i]), "first_seal": float(fseal[i]), "reopen_cnt": int(ro[i]),
                "mr_amt_surge_20d": float(mrec[0]), "mr_zt_1d": float(mrec[1]),
                "t1_mkt_t": float(ctx["mkt_t_map"].get(sd, np.nan)), "t1_adv_pct": float(ctx["adv_map"].get(sd, np.nan)),
                "main_idle_0925": bool(bd not in bdata["busy_0925"]),
            }
            if stk[i] == 3: rows_a.append(rec)
            else: rows_d.append(rec)
    return pd.DataFrame(rows_a), pd.DataFrame(rows_d)


def build_proto_b_20cm(ctx: dict[str, Any], bdata: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prototype B: 20cm capacity (amt_20d_mean>=10亿, real_free_mcap>=50亿, non-microcap, zero poison/A1-A4)."""
    sfc = bdata["sfc"]
    s20 = sfc[sfc["mkt"] == "20cm"].copy()
    c_need = set(s20.loc[(s20["amt_20d_mean"].fillna(0.0) >= 10.0) & (~s20["is_st"].fillna(True)), "code6"].unique())
    s20 = s20[s20["code6"].isin(c_need)].sort_values(["code6", "date"], kind="mergesort")
    rows_zt, rows_tr = [], []
    for c6, g in s20.groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        dts = g["date"].tolist()
        op = g["open"].to_numpy(float); hi = g["high"].to_numpy(float); cl = g["close"].to_numpy(float)
        ac = g["adj_close"].to_numpy(float); qf = g["qfq_factor"].to_numpy(float)
        opr = g["open_ret"].to_numpy(float); amt = g["amt_yi"].to_numpy(float)
        a20 = g["amt_20d_mean"].fillna(0.0).to_numpy(float)
        rfm = g["real_free_mcap_yi"].fillna(0.0).to_numpy(float)
        rt = g["real_turn"].to_numpy(float); tp = g["turn_pct"].fillna(0.0).to_numpy(float)
        r20 = g["ret_20d"].fillna(-9.0).to_numpy(float); dm20 = g["dist_ma20"].fillna(-9.0).to_numpy(float)
        ld = g["listed_days"].fillna(0.0).to_numpy(float)
        iz = g["is_zt"].fillna(False).to_numpy(bool); idt = g["is_dt"].fillna(False).to_numpy(bool)
        iyz = g["is_yizi"].fillna(False).to_numpy(bool); st = g["is_st"].fillna(True).to_numpy(bool)
        stk = g["streak"].fillna(0).to_numpy(int)
        zd = g["zdjk_active"].fillna(False).to_numpy(bool); hl = g["halt_10d"].fillna(0).to_numpy(int)
        rl = g["reg_letter_10d"].fillna(0).to_numpy(int); tx = g["tox_90d"].fillna(False).to_numpy(bool)
        sp = g["min_abn_space"].to_numpy(float); nms = g["name"].astype(str).tolist()
        m = len(dts)
        for i in range(m - 1):
            sd, bd = dts[i], dts[i + 1]
            if ctx["next_map"].get(sd) != bd or ld[i] < 20 or st[i] or st[i + 1]: continue
            if a20[i] < 10.0 or rfm[i] < 50.0: continue
            if zd[i] or hl[i] != 0 or rl[i] != 0 or tx[i] or sp[i] <= 18.0: continue
            b0 = i + 1
            if iyz[b0] or op[b0] <= 0.0 or not np.isfinite(opr[b0]): continue
            is_zt_cand = bool(iz[i])
            is_tr_cand = bool((not iz[i]) and r20[i] >= 0.20 and dm20[i] > 0.0 and rt[i] >= 10.0 and (-0.05 <= opr[b0] <= 0.03))
            if not (is_zt_cand or is_tr_cand): continue
            ex_s2 = c26.sim_simple2_dt(dts, op, hi, cl, ac, qf, iz, idt, iyz, b0, c26.FEE_80, 8)
            ex_t3 = _sim_hold_n(dts, op, hi, cl, ac, qf, idt, iyz, b0, 3, c26.FEE_80)
            if not (ex_s2["ok"] and ex_t3["ok"]): continue
            rec = {
                "sig_date": sd, "buy_date": bd, "buy_hhmm": 925, "exit_date": ex_s2["exit_date"], "exit_hhmm": ex_s2["exit_hhmm"],
                "code6": c6, "name": nms[i], "score": float(amt[i]), "net_ret_080": float(ex_s2["net_ret"]),
                "net_ret_t3": float(ex_t3["net_ret"]), "exit_date_t3": ex_t3["exit_date"],
                "mtm_pairs_json": json.dumps(ex_s2["mtm"]), "hs_hold_ret": c26.calc_hs_hold_ret(sd, ex_s2["exit_date"], ctx["idx_maps"]["sh000300"]),
                "sig_yizi": bool(iyz[i]), "streak": int(stk[i]), "open_ret": float(opr[b0]),
                "amt_yi": float(amt[i]), "amt_20d_mean": float(a20[i]), "real_free_yi": float(rfm[i]),
                "real_turn": float(rt[i]), "turn_pct": float(tp[i]), "ret_20d": float(r20[i]),
                "t1_mkt_t": float(ctx["mkt_t_map"].get(sd, np.nan)), "main_idle_0925": bool(bd not in bdata["busy_0925"]),
            }
            if is_zt_cand: rows_zt.append(rec)
            else: rows_tr.append(rec)
    return pd.DataFrame(rows_zt), pd.DataFrame(rows_tr)


def build_proto_c_breadth_policy(ctx: dict[str, Any], bdata: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Prototype C: 3-bucket breadth rotation (<35%, 35-65%, >=65%) + policy-bottom signals (<=3 rules)."""
    sfc = bdata["sfc"]
    sub = sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"]) & (~sfc["is_st"].fillna(True)) & (sfc["listed_days"].fillna(0) >= 30)].copy()
    sub = sub.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    # Vectorized T+1 / T+3 close maps per stock
    g = sub.groupby("code6", sort=False)
    for k in (1, 2, 3):
        sub[f"f{k}_dt"] = g["date"].shift(-k)
        sub[f"f{k}_op"] = g["open"].shift(-k)
        sub[f"f{k}_cl"] = g["close"].shift(-k)
        sub[f"f{k}_ac"] = g["adj_close"].shift(-k)
        sub[f"f{k}_qf"] = g["qfq_factor"].shift(-k)
        sub[f"f{k}_idt"] = g["is_dt"].shift(-k)
        sub[f"f{k}_iyz"] = g["is_yizi"].shift(-k)
    sub["t1_adv"] = sub["date"].map(ctx["adv_map"])
    sub["t1_mkt_t"] = sub["date"].map(ctx["mkt_t_map"])
    # Next-day buyable filter (f1 is buy_date, so sig_date = date, buy_date = f1_dt)
    sub = sub[
        (sub["f1_dt"] == sub["date"].map(ctx["next_map"]))
        & (sub["f1_op"] > 0) & (~sub["f1_iyz"].fillna(False))
        & (~sub["zdjk_active"].fillna(False)) & (sub["halt_10d"].fillna(0) == 0)
        & (sub["reg_letter_10d"].fillna(0) == 0) & (~sub["tox_90d"].fillna(False))
    ].copy()
    sub["buy_open_ret"] = sub["f1_op"] / sub["close"] - 1.0
    sub["buy_adj"] = sub["f1_op"] / np.where(sub["f1_qf"] > 0, sub["f1_qf"], 1.0)
    # Hold 1d (T+1 close = f2_cl) and Hold 3d (T+3 close = f4_cl? Wait: buy on f1 open -> D1=f1, D2=f2, D3=f3!)
    sub["ret_d2_80"] = (sub["f2_ac"] / sub["buy_adj"]) * (1.0 - c26.FEE_80) - 1.0
    sub["ret_d3_80"] = (sub["f3_ac"] / sub["buy_adj"]) * (1.0 - c26.FEE_80) - 1.0
    # Defer limit-down on D2 using f3 open if f2_idt==True
    sub["ret_d2_def80"] = np.where(
        sub["f2_idt"].fillna(False) & sub["f3_op"].notna() & (sub["f3_op"] > 0),
        ((sub["f3_op"] / np.where(sub["f3_qf"] > 0, sub["f3_qf"], 1.0)) / sub["buy_adj"]) * (1.0 - c26.FEE_80) - 1.0,
        sub["ret_d2_80"],
    )
    sub["f4_op"] = g["open"].shift(-4).loc[sub.index] if False else np.nan
    sub["ret_d3_def80"] = sub["ret_d3_80"]
    sub["pb_tup"] = sub["date"].map(bdata["pb_map"])
    sub["pb_v3"] = sub["pb_tup"].apply(lambda x: x[0] if isinstance(x, tuple) else np.nan)
    sub["pb_pulse"] = sub["pb_tup"].apply(lambda x: x[1] if isinstance(x, tuple) else np.nan)
    sub["pb_dd60"] = sub["pb_tup"].apply(lambda x: x[2] if isinstance(x, tuple) else np.nan)
    sub["pb_g4"] = sub["pb_tup"].apply(lambda x: x[3] if isinstance(x, tuple) else 0)
    sub["buy_date"] = sub["f1_dt"]
    sub["sig_date"] = sub["date"]
    sub["buy_hhmm"] = 925
    sub["main_idle_0925"] = ~sub["buy_date"].isin(bdata["busy_0925"])

    def _pack(df_in: pd.DataFrame, exit_col_dt: str, ret_col: str, sort_col: str) -> pd.DataFrame:
        d = df_in[df_in[ret_col].notna()].copy()
        d["exit_date"] = d[exit_col_dt]
        d["exit_hhmm"] = 1500
        d["score"] = d[sort_col].astype(float)
        d["net_ret_080"] = d[ret_col].astype(float)
        return d

    m10 = sub["mkt"].isin(["SH10", "SZ10"])
    c_lt35_ov = sub[m10 & (sub["t1_adv"] < 35.0) & (sub["ret_5d"] <= -0.12) & (sub["amt_yi"] >= 3.0) & (sub["buy_open_ret"] <= -0.01)]
    c_lt35_c30 = sub[(sub["t1_adv"] < 35.0) & (sub["amt_yi"] >= 30.0) & (sub["ret_20d"] >= 0.20) & (sub["dist_ma20"] > 0.0) & (sub["buy_open_ret"] <= -0.01)]
    c_mid_1b = sub[m10 & (sub["t1_adv"] >= 35.0) & (sub["t1_adv"] < 65.0) & (sub["streak"] == 1) & (sub["amt_yi"] >= 8.0) & (~sub["is_yizi"].fillna(False)) & sub["buy_open_ret"].between(-0.02, 0.04)]
    c_hi_rel = sub[m10 & (sub["t1_adv"] >= 65.0) & sub["streak"].isin([1, 2]) & (sub["amt_yi"] >= 8.0) & (~sub["is_yizi"].fillna(False)) & sub["buy_open_ret"].between(-0.02, 0.05)]
    c_pol = sub[(sub["pb_pulse"] >= 1.5) | (sub["pb_v3"] >= 133.0) | (sub["pb_g4"] == 1)]
    c_pol_c30 = c_pol[(c_pol["amt_yi"] >= 20.0) & (c_pol["ret_5d"] <= 0.05) & (c_pol["buy_open_ret"].between(-0.03, 0.03))]
    return {
        "PC1_Lt35_Oversold5d": _pack(c_lt35_ov, "f2_dt", "ret_d2_def80", "amt_yi"),
        "PC2_Lt35_Core30_0925_D2": _pack(c_lt35_c30, "f2_dt", "ret_d2_def80", "amt_yi"),
        "PC2b_Lt35_Core30_0925_D3": _pack(c_lt35_c30, "f3_dt", "ret_d3_80", "amt_yi"),
        "PC3_Mid35_65_1bNonYZ": _pack(c_mid_1b, "f2_dt", "ret_d2_def80", "amt_yi"),
        "PC4_Ge65_12bRelay": _pack(c_hi_rel, "f2_dt", "ret_d2_def80", "amt_yi"),
        "PC5_PolicyPulse_Core20": _pack(c_pol_c30, "f3_dt", "ret_d3_80", "amt_yi"),
    }


def eval_proto_suite(
    name: str, proto: str, df: pd.DataFrame, ctx: dict[str, Any], bdata: dict[str, Any],
    ret_col: str = "net_ret_080", ex_dt_col: str = "exit_date", ex_hh_col: str = "exit_hhmm",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cal, c3r = ctx["cal"], ctx["c3_ret"]
    work = df.copy()
    if ret_col != "net_ret_080":
        work["net_ret_080"] = work[ret_col].astype(float)
    if ex_dt_col != "exit_date":
        work["exit_date"] = work[ex_dt_col]
    if ex_hh_col != "exit_hhmm":
        work["exit_hhmm"] = work[ex_hh_col]

    rows = []
    for pnm, lo, hi in [c26.PERIODS[0], c26.PERIODS[1], c26.PERIODS[2], c26.PERIODS[3], c26.PERIODS[5]]:
        cal_p = [d for d in cal if lo <= d <= hi]
        sd = work[(work["buy_date"] >= lo) & (work["buy_date"] <= hi)]
        st = c26.summarize_bucket(sd, cal_p, c3r)
        st.update({"proto": proto, "variant": name, "slice_type": "PERIOD", "slice": pnm})
        rows.append(st)
    for ptag, lo, hi in [("ALL", "2021-01-04", "2026-12-11"), ("26H2", "2026-07-01", "2026-12-11")]:
        cal_p = [d for d in cal if lo <= d <= hi]
        sd = work[(work["buy_date"] >= lo) & (work["buy_date"] <= hi)]
        for vbk, vfn in c26.VOL_BUCKETS:
            st = c26.summarize_bucket(sd[vfn(sd["t1_mkt_t"])], cal_p, c3r)
            st.update({"proto": proto, "variant": name, "slice_type": f"VOL_{ptag}", "slice": vbk})
            rows.append(st)
    for itag, lo, hi in [("Idle_M3_2Y", "2025-02-13", "2026-12-11"), ("Idle_26H2", "2026-07-01", "2026-12-11")]:
        cal_p = [d for d in cal if lo <= d <= hi]
        sd = work[(work["buy_date"] >= lo) & (work["buy_date"] <= hi) & work["main_idle_0925"]]
        st = c26.summarize_bucket(sd, cal_p, c3r)
        st.update({"proto": proto, "variant": name, "slice_type": "IDLE", "slice": itag})
        rows.append(st)

    # Exact overlap check on 2025-02-13..2026-12-03 and 2026-07-01..2026-12-03
    ov_m3 = work[(work["buy_date"] >= "2025-02-13") & (work["buy_date"] <= "2026-12-03")]
    ov_h2 = work[(work["buy_date"] >= "2026-07-01") & (work["buy_date"] <= "2026-12-03")]
    pairs_m3 = set(zip(ov_m3["buy_date"], ov_m3["code6"]))
    pairs_h2 = set(zip(ov_h2["buy_date"], ov_h2["code6"]))
    ov_info = {
        "proto": proto, "variant": name, "n_m3": len(ov_m3), "n_h2": len(ov_h2),
        "ov_main_picked_m3%": round(len(pairs_m3 & bdata["ov_sets"]["main_picked"]) / max(len(pairs_m3), 1) * 100.0, 1),
        "ov_s3to4_m3%": round(len(pairs_m3 & bdata["ov_sets"]["s_3to4_pool"]) / max(len(pairs_m3), 1) * 100.0, 1),
        "ov_s2to3_m3%": round(len(pairs_m3 & bdata["ov_sets"]["s_2to3_pool"]) / max(len(pairs_m3), 1) * 100.0, 1),
        "ov_s20cm_m3%": round(len(pairs_m3 & bdata["ov_sets"]["s_20cm_pool"]) / max(len(pairs_m3), 1) * 100.0, 1),
        "ov_main_picked_h2%": round(len(pairs_h2 & bdata["ov_sets"]["main_picked"]) / max(len(pairs_h2), 1) * 100.0, 1),
        "ov_s3to4_h2%": round(len(pairs_h2 & bdata["ov_sets"]["s_3to4_pool"]) / max(len(pairs_h2), 1) * 100.0, 1),
        "ov_s2to3_h2%": round(len(pairs_h2 & bdata["ov_sets"]["s_2to3_pool"]) / max(len(pairs_h2), 1) * 100.0, 1),
    }
    return rows, ov_info


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    busy_info = c26.load_main_portfolio_busy_info()
    bdata = build_base_data(ctx, busy_info)

    # Check main portfolio idle-day distribution in 2026H2 (112 days) by breadth and volume
    h2_days = [d for d in ctx["cal"] if "2026-07-01" <= d <= "2026-12-11"]
    idle_h2 = [d for d in h2_days if d not in bdata["busy_0925"]]
    print(f"2026H2 days={len(h2_days)}, main_idle_0925={len(idle_h2)} ({len(idle_h2)/len(h2_days)*100:.1f}%)")

    df_a, df_d = build_proto_ad_candidates(ctx, bdata)
    df_b_zt, df_b_tr = build_proto_b_20cm(ctx, bdata)
    dict_c = build_proto_c_breadth_policy(ctx, bdata)

    # Audit first_seal_hhmm non-null rate on df_d
    for pnm, lo, hi in [("Y21_24", "2021-01-04", "2024-12-31"), ("Y2025", "2025-01-01", "2025-12-31"), ("2026H1", "2026-01-01", "2026-06-30"), ("2026H2", "2026-07-01", "2026-12-11")]:
        sd = df_d[(df_d["buy_date"] >= lo) & (df_d["buy_date"] <= hi)]
        nn = int((sd["first_seal"] > 0).sum())
        print(f"  2to3 first_seal coverage {pnm:6s}: {nn}/{len(sd)} ({nn/max(len(sd),1)*100:.1f}%), >=1430: {int((sd['first_seal']>=1430).sum())}")

    specs: list[tuple[str, str, pd.DataFrame, str, str, str]] = [
        ("ProtoA", "PA0_Base3to4", df_a, "net_ret_080", "exit_date", "exit_hhmm"),
        ("ProtoA", "PA1_Surge18_NonYZ", df_a[(df_a["mr_amt_surge_20d"] >= 1.8) & (~df_a["sig_yizi"])], "net_ret_080", "exit_date", "exit_hhmm"),
        ("ProtoA", "PA2_Surge18_NonYZ_T17", df_a[(df_a["mr_amt_surge_20d"] >= 1.8) & (~df_a["sig_yizi"]) & (df_a["t1_mkt_t"] >= 1.7)], "net_ret_080", "exit_date", "exit_hhmm"),
        ("ProtoA", "PA3_Surge18_NonYZ_T20", df_a[(df_a["mr_amt_surge_20d"] >= 1.8) & (~df_a["sig_yizi"]) & (df_a["t1_mkt_t"] >= 2.0)], "net_ret_080", "exit_date", "exit_hhmm"),
        ("ProtoA", "PA4_Surge15_Op36_T17", df_a[(df_a["mr_amt_surge_20d"] >= 1.5) & df_a["open_ret"].between(-0.03, 0.06) & (df_a["t1_mkt_t"] >= 1.7)], "net_ret_080", "exit_date", "exit_hhmm"),
        ("ProtoA", "PA5_Surge18_AllSig_T17", df_a[(df_a["mr_amt_surge_20d"] >= 1.8) & (df_a["t1_mkt_t"] >= 1.7)], "net_ret_080", "exit_date", "exit_hhmm"),
        ("ProtoB", "PB1_20cmZT10B_Simple2", df_b_zt[(~df_b_zt["sig_yizi"]) & (df_b_zt["open_ret"] <= 0.08)], "net_ret_080", "exit_date", "exit_hhmm"),
        ("ProtoB", "PB2_20cmZT10B_T3", df_b_zt[(~df_b_zt["sig_yizi"]) & (df_b_zt["open_ret"] <= 0.08)], "net_ret_t3", "exit_date_t3", "exit_hhmm"),
        ("ProtoB", "PB3_20cmZT10B_RT12_T17", df_b_zt[(~df_b_zt["sig_yizi"]) & (df_b_zt["real_turn"] >= 12.0) & (df_b_zt["t1_mkt_t"] >= 1.7)], "net_ret_080", "exit_date", "exit_hhmm"),
        ("ProtoB", "PB4_20cmZT10B_T20_Op36", df_b_zt[(~df_b_zt["sig_yizi"]) & df_b_zt["open_ret"].between(-0.03, 0.06) & (df_b_zt["t1_mkt_t"] >= 2.0)], "net_ret_080", "exit_date", "exit_hhmm"),
        ("ProtoB", "PB5_20cmTrend10B_T3_T17", df_b_tr[df_b_tr["t1_mkt_t"] >= 1.7], "net_ret_t3", "exit_date_t3", "exit_hhmm"),
        ("ProtoD", "PD0_Base2to3", df_d, "net_ret_080", "exit_date", "exit_hhmm"),
        ("ProtoD", "PD1_Tail1430_ZT93", df_d[df_d["first_seal"] >= 1430], "net_ret_080", "exit_date", "exit_hhmm"),
        ("ProtoD", "PD1s2_Tail1430_S2", df_d[df_d["first_seal"] >= 1430], "net_ret_s2", "exit_date_s2", "exit_hhmm_s2"),
        ("ProtoD", "PD2_Tail1430_RT30", df_d[(df_d["first_seal"] >= 1430) & (df_d["real_turn"] >= 30.0)], "net_ret_080", "exit_date", "exit_hhmm"),
        ("ProtoD", "PD3_Tail1430_Reopen", df_d[(df_d["first_seal"] >= 1430) & (df_d["reopen_cnt"] >= 1)], "net_ret_080", "exit_date", "exit_hhmm"),
        ("ProtoD", "PD4_Tail1430_T17", df_d[(df_d["first_seal"] >= 1430) & (df_d["t1_mkt_t"] >= 1.7)], "net_ret_080", "exit_date", "exit_hhmm"),
        ("ProtoD", "PD5_Tail1400_RT30", df_d[(df_d["first_seal"] >= 1400) & (df_d["real_turn"] >= 30.0)], "net_ret_080", "exit_date", "exit_hhmm"),
        ("ProtoD", "PD6_Div35_Reopen_Op53", df_d[(df_d["real_turn"] >= 35.0) & (df_d["reopen_cnt"] >= 1) & df_d["open_ret"].between(-0.05, 0.03)], "net_ret_080", "exit_date", "exit_hhmm"),
    ]
    for cnm, cdf in dict_c.items():
        specs.append(("ProtoC", cnm, cdf, "net_ret_080", "exit_date", "exit_hhmm"))

    all_rows, ov_rows = [], []
    for proto, nm, sub_df, rc, edc, ehc in specs:
        r_list, ov = eval_proto_suite(nm, proto, sub_df, ctx, bdata, rc, edc, ehc)
        all_rows.extend(r_list)
        ov_rows.append(ov)

    res_df = pd.DataFrame(all_rows)
    ov_df = pd.DataFrame(ov_rows)
    res_df.to_csv(c26.OUT_DIR / "addons_scan_summary.csv", index=False)
    ov_df.to_csv(c26.OUT_DIR / "addons_overlap_summary.csv", index=False)
    df_a.to_parquet(c26.OUT_DIR / "proto_a_candidates.parquet", index=False)
    df_d.to_parquet(c26.OUT_DIR / "proto_d_candidates.parquet", index=False)
    df_b_zt.to_parquet(c26.OUT_DIR / "proto_b_zt_candidates.parquet", index=False)

    print(f"[step2 DONE in {time.time()-t0:.1f}s]")
    p_show = res_df[(res_df["slice_type"] == "PERIOD") & (res_df["slice"].isin(["Y21_24", "Y2025", "2026H1", "2026H2"]))]
    print(p_show[["proto", "variant", "slice", "n", "wr%", "dew_avg80%", "plr", "max_loss%", "s1_nav80x", "s1_st1_nav80x", "s1_st3_nav80x", "ex300_pp"]].to_string(index=False))
    print("\n=== OVERLAP & IDLE 26H2 ===")
    idle26 = res_df[(res_df["slice_type"] == "IDLE") & (res_df["slice"] == "Idle_26H2")][["variant", "n", "wr%", "avg80%", "s1_nav80x"]]
    print(ov_df.merge(idle26, on="variant", how="left").to_string(index=False))


if __name__ == "__main__":
    main()
