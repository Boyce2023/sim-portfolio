#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1b_4subaccounts_audit.py — Audit s_duli_4b, s_5ban, s_duli_20cm, and Core30 MA5 across periods/vol/idle."""
from __future__ import annotations

import json
import math
import os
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
S41_DIR = HERE.parent.parent / "rd_s41_11strat_collision_matrix_20261204"
for _p in (HERE, S41_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import _common_26h2 as c26  # noqa: E402
import dual_core_temp_radar as dctr  # noqa: E402
import step1b_extract_tier0 as ex5b  # noqa: E402
import step1c_extract_duli20cm as ex20  # noqa: E402


def build_duli4b_trades(ctx: dict[str, Any]) -> pd.DataFrame:
    """Strictly PIT s_duli_4b V1.1: prev_streak==4, ~is_st, zdjk==0, halt==0, open<5%, hi<9.5%, -9.5%<ret<0%, rturn>=40%, close buy -> zt_ride."""
    cols = [
        "date", "code6", "name", "mkt", "is_st", "open", "high", "close",
        "adj_close", "qfq_factor", "ret", "open_ret", "pre_close", "amt_yi",
        "turn_pct", "real_free_mcap_yi", "is_zt", "is_dt", "is_yizi", "streak",
        "zdjk_active", "halt_10d",
    ]
    df = pq.read_table(c26.SFC_PQ, columns=cols, filters=[("mkt", "in", ["SH10", "SZ10"])]).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    # Filter only codes that EVER had streak == 4
    c4 = set(df.loc[(df["streak"] == 4) & (~df["is_st"].fillna(True)), "code6"].unique())
    df = df[df["code6"].isin(c4)].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    df["real_turn"] = np.where(
        df["real_free_mcap_yi"].fillna(0.0) > 0.0,
        df["amt_yi"].astype(float) / df["real_free_mcap_yi"].astype(float) * 100.0,
        df["turn_pct"].astype(float),
    )

    rows = []
    for c6, g in df.groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        dts = g["date"].tolist()
        op = g["open"].to_numpy(float)
        hi = g["high"].to_numpy(float)
        cl = g["close"].to_numpy(float)
        pc = g["pre_close"].to_numpy(float)
        ac = g["adj_close"].to_numpy(float)
        qf = g["qfq_factor"].to_numpy(float)
        rt = g["ret"].to_numpy(float)
        opr = g["open_ret"].to_numpy(float)
        rturn = g["real_turn"].to_numpy(float)
        iz = g["is_zt"].fillna(False).to_numpy(bool)
        idt = g["is_dt"].fillna(False).to_numpy(bool)
        iyz = g["is_yizi"].fillna(False).to_numpy(bool)
        stk = g["streak"].to_numpy(int)
        st = g["is_st"].fillna(True).to_numpy(bool)
        zd = g["zdjk_active"].fillna(False).to_numpy(bool)
        hl = g["halt_10d"].fillna(0).to_numpy(int)
        nms = g["name"].astype(str).tolist()
        m = len(dts)
        for i in range(1, m - 1):
            if ctx["prev_map"].get(dts[i]) != dts[i - 1]:
                continue
            if st[i] or st[i - 1] or stk[i - 1] != 4 or (not iz[i - 1]) or zd[i - 1] or hl[i - 1] != 0:
                continue
            hi_r = (hi[i] / pc[i] - 1.0) if pc[i] > 0 else 9.0
            if not (opr[i] < 0.05 and hi_r < 0.095 and (-0.095 < rt[i] < 0.0) and rturn[i] >= 40.0):
                continue
            # Buy at close[i] (14:55~15:00) -> zt_ride starting i+1
            ex = c26.sim_simple2_dt(dts, op, hi, cl, ac, qf, iz, idt, iyz, i, fee_rt=c26.FEE_80, max_hold=8, entry_close=True)
            if not ex["ok"]:
                continue
            # Also ride T+1 ZT chain when entry_close=True: if T+1 is ZT, continue until break!
            k = i + 1
            while k < m - 1 and (k - i) < 8 and iz[k] and (not idt[k]):
                k += 1
            if k > i + 1:
                ex_k = k
                if idt[ex_k] and ex_k < m - 1:
                    kd = ex_k + 1
                    while kd < m - 1 and (iyz[kd] and idt[kd]): kd += 1
                    ex_k, ex_px, ex_hh = kd, float(op[kd]), 925
                else:
                    ex_px, ex_hh = float(cl[ex_k]), 1500
                qfe = float(qf[ex_k]) if float(qf[ex_k]) > 0 else 1.0
                ex_adj = ex_px / qfe
                buy_adj = float(ac[i])
                nr = (ex_adj / buy_adj) * (1.0 - c26.FEE_80) - 1.0
                segs = c26.build_daily_mtm_segs(dts, ac, i + 1, ex_k, buy_adj, ex_adj, c26.FEE_80)
                ex = {"ok": True, "exit_date": dts[ex_k], "exit_hhmm": ex_hh, "net_ret": float(nr), "mtm": segs}
            rows.append({
                "sig_date": dts[i], "buy_date": dts[i], "buy_hhmm": 1455, "exit_date": ex["exit_date"], "exit_hhmm": ex["exit_hhmm"],
                "code6": c6, "name": nms[i], "score": float(rturn[i]), "net_ret_080": float(ex["net_ret"]),
                "mtm_pairs_json": json.dumps(ex["mtm"]), "hs_hold_ret": c26.calc_hs_hold_ret(dts[i], ex["exit_date"], ctx["idx_maps"]["sh000300"]),
                "t1_mkt_t": float(ctx["t1_mkt_map"].get(dts[i], np.nan)),
            })
    return pd.DataFrame(rows)


def build_5ban_and_duli20cm(ctx: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract s_5ban & s_duli_20cm over 2025-01-01..2026-12-11 using exact production logic."""
    cal_all = ctx["cal"]
    # Load SFC from 2024-11-01 to ensure 20d/streak warmup for 2025-01-01+
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi",
        "ret_20d", "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d",
        "lhb_inst_net_yi", "lhb_inst_net_1d_yi", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active",
    ]
    df = pq.read_table(c26.SFC_PQ, columns=cols, filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2024-11-01")]).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    c5_codes = set(df.loc[df["mkt"].isin(["SH10", "SZ10"]) & (df["streak"] >= 5), "code6"].unique())
    c20_codes = set(df.loc[(df["mkt"] == "20cm") & df["is_zt"].fillna(False), "code6"].unique())
    sub_all = df[df["code6"].isin(c5_codes | c20_codes)].copy()
    _, rst_map = c26.compute_abn_series_for_codes(sub_all[sub_all["code6"].isin(c5_codes)], cal_all, ctx["idx_maps"])
    resets_10d = {c: v[0] for c, v in rst_map.items()}

    # Build 5ban using ex5b.extract_5ban_2026 logic starting from 2025-01-01
    # Temporarily compute on >=2024-11-01 by patching date check via local loop copy or filtering df
    df_10 = sub_all[sub_all["code6"].isin(c5_codes)].copy()
    # Check 2026-01-01+ via ex5b first, AND run same logic for 2025!
    # Wait: in ex5b.extract_5ban_2026, "2026-01-01" is hardcoded, so patch via replace in-memory or simple clean loop:
    import inspect
    src5 = inspect.getsource(ex5b.extract_5ban_2026).replace('"2026-01-01"', '"2025-01-01"')
    ns5: dict[str, Any] = {"np": np, "pd": pd, "json": json, "dctr": dctr, "_build_5b_mtm": ex5b._build_5b_mtm}
    exec(src5, ns5)
    t5b = ns5["extract_5ban_2026"](df_10, "2026-12-12", ctx["idx_maps"], resets_10d)
    if not t5b.empty:
        t5b = t5b[t5b["is_settled"]].copy()
        t5b["net_ret_080"] = t5b["net_ret_080"].astype(float)
        t5b["mtm_pairs_json"] = t5b["mtm_pairs_080_json"]
        t5b["score"] = t5b["amt_yi_sig"].astype(float)
        t5b["buy_hhmm"] = 925
        t5b["t1_mkt_t"] = t5b["signal_date"].map(ctx["mkt_t_map"])
        t5b["hs_hold_ret"] = [c26.calc_hs_hold_ret(s, e, ctx["idx_maps"]["sh000300"]) for s, e in zip(t5b["signal_date"], t5b["exit_date"])]

    # Build duli20cm from 2025-01-01 using ex20 logic + local Table 2 + LHB
    _, t2_status, _, df_t2, t2_cal = dctr._load_table2_bundle("2026-12-12", ctx["idx_maps"])
    lhb_1d = dctr._load_lhb_1d_detail("2026-12-12")
    src20 = inspect.getsource(ex20.extract_duli20cm_2026).replace('"2026-01-01"', '"2025-01-01"')
    ns20: dict[str, Any] = {"np": np, "pd": pd, "json": json, "math": math, "dctr": dctr, "_build_20cm_mtm": ex20._build_20cm_mtm}
    exec(src20, ns20)
    t20 = ns20["extract_duli20cm_2026"](sub_all, "2026-12-12", lhb_1d, df_t2, t2_cal, t2_status)
    if not t20.empty:
        t20 = t20[t20["is_settled"]].copy()
        t20["net_ret_080"] = t20["net_ret_080"].astype(float)
        t20["mtm_pairs_json"] = t20["mtm_pairs_080_json"]
        t20["score"] = t20["rank_score"].astype(float)
        t20["buy_hhmm"] = 925
        t20["t1_mkt_t"] = t20["signal_date"].map(ctx["mkt_t_map"])
        t20["hs_hold_ret"] = [c26.calc_hs_hold_ret(s, e, ctx["idx_maps"]["sh000300"]) for s, e in zip(t20["signal_date"], t20["exit_date"])]
    return t5b, t20


def build_core30_ma5_trades(ctx: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build Core30 MA5 subaccount trades strictly PIT 2025-01-01..2026-12-11 using 5m union bars."""
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close",
        "ret", "open_ret", "amt_yi", "ret_20d", "dist_ma20",
        "is_zt", "is_dt", "zdjk_active", "reg_letter_10d", "tox_90d",
    ]
    sfc = pq.read_table(c26.SFC_PQ, columns=cols, filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2024-11-01")]).to_pandas()
    sfc["c6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc = sfc.sort_values(["c6", "date"], kind="mergesort").drop_duplicates(["c6", "date"], keep="last").reset_index(drop=True)
    sfc["adj_mult"] = np.where(sfc["close"] > 0, sfc["adj_close"] / sfc["close"], 1.0)
    g = sfc.groupby("c6", sort=False)
    sfc["ma5_adj"] = g["adj_close"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    clean_cs = (~sfc["is_st"].fillna(True)) & (sfc["listed_days"].fillna(0) >= 20)
    sfc["ret20_rk"] = sfc["ret_20d"].where(clean_cs).groupby(sfc["date"]).rank(pct=True)

    for c in ("date", "is_st", "amt_yi", "ret20_rk", "dist_ma20", "adj_close", "ma5_adj", "zdjk_active", "reg_letter_10d", "tox_90d"):
        sfc[f"t1_{c}"] = g[c].shift(1)
    sfc["t1_adv_pct"] = sfc["t1_date"].map(ctx["adv_map"])
    sfc["t1_mkt_t"] = sfc["t1_date"].map(ctx["mkt_t_map"])
    sfc["today_adj_mult_pit"] = np.where((sfc["pre_close"] > 0) & sfc["t1_adj_close"].notna(), sfc["t1_adj_close"] / sfc["pre_close"], sfc["adj_mult"])

    mask_pool = (
        (sfc["date"] >= "2025-01-01") & (sfc["date"] <= "2026-12-11")
        & (sfc["t1_date"] == sfc["date"].map(ctx["prev_map"]))
        & (~sfc["is_st"].fillna(True)) & (~sfc["t1_is_st"].fillna(True))
        & (sfc["listed_days"].fillna(0) >= 30)
        & (~sfc["t1_zdjk_active"].fillna(False)) & (sfc["t1_reg_letter_10d"].fillna(0) == 0) & (~sfc["t1_tox_90d"].fillna(False))
        & (sfc["close"] > 0) & (sfc["open"] > 0)
        & (sfc["t1_amt_yi"].fillna(0.0) >= 30.0) & (sfc["t1_ret20_rk"].fillna(0.0) >= 0.95)
        & (sfc["t1_dist_ma20"].fillna(-1.0) > 0.0) & sfc["t1_ma5_adj"].notna()
        & (sfc["t1_adj_close"] >= sfc["t1_ma5_adj"] * 0.995)
        & (sfc["t1_adv_pct"].fillna(50.0) < 35.0)
    )
    cand = sfc.loc[mask_pool].copy().reset_index(drop=True)
    cands_codes = set(cand["c6"].unique())

    # Load union 5m bars from Core30 + all_strat + astock2 + intraday + s45_lowopen covering 2025..2026-12-11
    op_map = dict(zip(zip(sfc["c6"], sfc["date"]), sfc["open"].astype(float)))
    cl_map = dict(zip(zip(sfc["c6"], sfc["date"]), sfc["close"].astype(float)))
    bars: dict[tuple[str, str], np.ndarray] = {}
    files_5m = [
        c26.SIM / "data/wave2_core30_dip_5m_pit.parquet",
        c26.SIM / "data/all_strategies_5m_complete_pit.parquet",
        c26.SIM / "data/wave2_astock2_5m_pit.parquet",
        c26.SIM / "data/wave2_intraday_5m_pit.parquet",
        c26.SIM / "data/wave2_s45_lowopen_5m_pit.parquet",
    ]
    for fp in files_5m:
        if not fp.exists():
            continue
        p5 = pq.read_table(fp, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume"], filters=[("date", ">=", "2025-01-01")]).to_pandas()
        p5["date"] = p5["date"].astype(str).str[:10]
        p5["c6"] = p5["c6"].astype(str).str.zfill(6)
        p5 = p5[p5["c6"].isin(cands_codes)].sort_values(["c6", "date", "hhmm_int"], kind="mergesort")
        c6v, dtv = p5["c6"].to_numpy(), p5["date"].to_numpy()
        mat = p5[["hhmm_int", "open", "high", "low", "close", "volume"]].to_numpy(float)
        chg = np.flatnonzero((c6v[1:] != c6v[:-1]) | (dtv[1:] != dtv[:-1])) + 1
        for s, e in zip(np.concatenate(([0], chg)), np.concatenate((chg, [len(c6v)]))):
            k = (str(c6v[s]), str(dtv[s]))
            if k not in bars and e - s == 48:
                so, sc = op_map.get(k, 0.0), cl_map.get(k, 0.0)
                if so > 0 and abs(mat[s, 1] - so) / so <= 0.02 and sc > 0 and abs(mat[e - 1, 4] - sc) / sc <= 0.02:
                    bars[k] = mat[s:e]

    # Pre-index stock daily arrays for fast X9 exit simulation
    stk_c: dict[str, dict[str, Any]] = {}
    for c6, g in sfc[sfc["c6"].isin(cands_codes)].groupby("c6", sort=False):
        dts = g["date"].tolist()
        stk_c[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float), "close": g["close"].to_numpy(float),
            "pre_close": g["pre_close"].to_numpy(float), "adj_close": g["adj_close"].to_numpy(float),
            "adj_mult": g["adj_mult"].to_numpy(float), "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool), "mkt": str(g["mkt"].iloc[-1]),
        }

    def _sim_x9(c6: str, bd: str, buy_px: float) -> dict[str, Any] | None:
        s = stk_c.get(c6)
        if not s: return None
        i0 = s["d2i"].get(bd); n = len(s["dates"])
        if i0 is None or i0 + 1 >= n or buy_px <= 0: return None
        mult = 0.80 if s["mkt"] == "20cm" else 0.90
        def _dtl(j: int) -> bool:
            dp = math.floor(s["pre_close"][j] * mult * 100.0 + 0.5) / 100.0
            return s["open"][j] <= dp + 0.005 and s["high"][j] <= dp + 0.005
        def _def(k: int, wo: bool) -> tuple[int, int, float]:
            k = min(k, n - 1)
            if wo:
                j = k
                while j < n - 1 and _dtl(j): j += 1
                return j, 925, float(s["open"][j])
            if (not s["is_dt"][k]) and (not _dtl(k)): return k, 1500, float(s["close"][k])
            j = min(k + 1, n - 1)
            while j < n - 1 and _dtl(j): j += 1
            return (j, 925, float(s["open"][j])) if j > k else (j, 1500, float(s["close"][j]))
        c0_adj = float(s["adj_close"][i0]); t1_op_adj = float(s["open"][i0 + 1] * s["adj_mult"][i0 + 1])
        if _dtl(i0 + 1) or (c0_adj > 0 and t1_op_adj / c0_adj - 1.0 < -0.02): ed_i, ex_hh, ex_px = _def(i0 + 1, True)
        elif c0_adj > 0 and float(s["adj_close"][i0 + 1]) / c0_adj - 1.0 < 0.0: ed_i, ex_hh, ex_px = _def(i0 + 1, False)
        else: ed_i, ex_hh, ex_px = _def(min(i0 + 3, n - 1), False)
        buy_adj = buy_px * float(s["adj_mult"][i0]); ex_adj = ex_px * float(s["adj_mult"][ed_i])
        nr = (ex_adj / buy_adj) * (1.0 - c26.FEE_80) - 1.0
        segs = [[str(s["dates"][i0]), float(c0_adj / buy_adj)]]
        prev_a = c0_adj
        for k in range(i0 + 1, ed_i):
            ck = float(s["adj_close"][k]); segs.append([str(s["dates"][k]), float(ck / prev_a)]); prev_a = ck
        segs.append([str(s["dates"][ed_i]), float((1.0 + nr) / max(prev_a / buy_adj, 1e-12))])
        return {"exit_date": str(s["dates"][ed_i]), "exit_hhmm": ex_hh, "net_ret": float(nr), "mtm": segs}

    rows_prod, rows_l4a = [], []
    cov_stats = {"tot": len(cand), "has5m": 0}
    for r in cand.itertuples(index=False):
        c6, bd, mkt = str(r.c6), str(r.date), str(r.mkt)
        arr = bars.get((c6, bd))
        if arr is None: continue
        cov_stats["has5m"] += 1
        pc, op_px = float(r.pre_close), float(r.open)
        zt_px = math.floor(pc * (1.20 if mkt == "20cm" else 1.10) * 100.0 + 0.5) / 100.0 - 0.005
        dt_px = math.floor(pc * (0.80 if mkt == "20cm" else 0.90) * 100.0 + 0.5) / 100.0 + 0.005
        ma5_pit = float(r.t1_ma5_adj) / float(r.today_adj_mult_pit) if float(r.today_adj_mult_pit) > 0 else np.nan
        if not np.isfinite(ma5_pit): continue
        op_ret = op_px / pc - 1.0 if pc > 0 else 0.0
        for t in range(47):
            ht = int(arr[t, 0])
            if not (935 <= ht <= 1125) or arr[t, 5] <= 0: continue
            lt, ct = float(arr[t, 3]), float(arr[t, 4])
            ret_t = ct / pc - 1.0
            if (lt <= ma5_pit * 1.003) and (ct > dt_px) and (ret_t <= 0.01):
                o1, v1 = float(arr[t + 1, 1]), float(arr[t + 1, 5])
                if ct >= zt_px or o1 <= 0 or v1 <= 0 or o1 >= zt_px: break
                ex = _sim_x9(c6, bd, o1)
                if ex is None: break
                rec = {
                    "sig_date": str(r.t1_date), "buy_date": bd, "buy_hhmm": int(arr[t + 1, 0]),
                    "exit_date": ex["exit_date"], "exit_hhmm": ex["exit_hhmm"], "code6": c6, "name": str(r.name),
                    "score": float(r.t1_amt_yi), "net_ret_080": ex["net_ret"], "mtm_pairs_json": json.dumps(ex["mtm"]),
                    "hs_hold_ret": c26.calc_hs_hold_ret(str(r.t1_date), ex["exit_date"], ctx["idx_maps"]["sh000300"]),
                    "t1_mkt_t": float(r.t1_mkt_t) if pd.notna(r.t1_mkt_t) else np.nan, "open_ret": op_ret,
                }
                rows_l4a.append(rec)
                if op_ret <= -0.005: rows_prod.append(rec)
                break
    return pd.DataFrame(rows_prod), pd.DataFrame(rows_l4a), cov_stats


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    busy_info = c26.load_main_portfolio_busy_info()
    busy_0925 = set(busy_info["busy_0925"]) | {"2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"}
    busy_eod = set(busy_info["busy_eod"]) | {"2026-12-04", "2026-12-08", "2026-12-10", "2026-12-11"}

    d4 = build_duli4b_trades(ctx)
    t5b, t20 = build_5ban_and_duli20cm(ctx)
    c30_prod, c30_l4a, cov_c30 = build_core30_ma5_trades(ctx)
    d4.to_parquet(c26.OUT_DIR / "duli4b_trades.parquet", index=False)
    t5b.to_parquet(c26.OUT_DIR / "5ban_trades.parquet", index=False)
    t20.to_parquet(c26.OUT_DIR / "duli20cm_trades.parquet", index=False)
    c30_prod.to_parquet(c26.OUT_DIR / "core30_ma5_trades.parquet", index=False)

    tracks: dict[str, tuple[pd.DataFrame, bool]] = {
        "s_duli_4b": (d4, True),
        "s_5ban_AllAct": (t5b[t5b["actionable_all10_avoid_sw"]].copy(), False),
        "s_5ban_SZ_NoAmtCap": (t5b[t5b["actionable_sz_avoid_sw"]].copy(), False),
        "s_5ban_SZ_Lt22T": (t5b[t5b["actionable_sz_avoid_sw"] & (t5b["t1_mkt_t"] < 2.2)].copy(), False),
        "s_duli_20cm_All": (t20.copy(), False),
        "s_duli_20cm_L6bON": (t20[t20["l6b_switch_on"]].copy(), False),
        "Core30_MA5_Prod": (c30_prod, False),
        "Core30_MA5_NoOpCap": (c30_l4a, False),
    }

    cal, c3r = ctx["cal"], ctx["c3_ret"]
    periods = [("Y21_24", "2021-01-04", "2024-12-31"), ("Y2025", "2025-01-01", "2025-12-31"),
               ("2026H1", "2026-01-01", "2026-06-30"), ("2026H2", "2026-07-01", "2026-12-11"),
               ("26H2_1015", "2026-10-15", "2026-12-11"), ("ALL_25_26", "2025-01-01", "2026-12-11")]
    rows = []
    for tnm, (tdf, is_tail) in tracks.items():
        if not tdf.empty:
            tdf["main_idle"] = (~tdf["buy_date"].isin(busy_eod if is_tail else busy_0925))
            if is_tail:
                # Check if T+1 morning main portfolio is also idle (no blocking of T+1 main!)
                tdf["t1_bd"] = tdf["buy_date"].map(ctx["next_map"])
                tdf["no_blk_t1_main"] = tdf["main_idle"] & (~tdf["t1_bd"].isin(busy_0925))
        for pnm, lo, hi in periods:
            if pnm == "Y21_24" and tnm != "s_duli_4b": continue
            cal_p = [d for d in cal if lo <= d <= hi]
            sd = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)] if not tdf.empty else tdf
            st = c26.summarize_bucket(sd, cal_p, c3r)
            st.update({"variant": tnm, "slice_type": "PERIOD", "slice": pnm})
            rows.append(st)
        for ptag, lo, hi in [("25_26", "2025-01-01", "2026-12-11"), ("26H2", "2026-07-01", "2026-12-11")]:
            cal_p = [d for d in cal if lo <= d <= hi]
            sd = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)] if not tdf.empty else tdf
            for vbk, vfn in c26.VOL_BUCKETS:
                st = c26.summarize_bucket(sd[vfn(sd["t1_mkt_t"])] if not sd.empty else sd, cal_p, c3r)
                st.update({"variant": tnm, "slice_type": f"VOL_{ptag}", "slice": vbk})
                rows.append(st)
        for itag, lo, hi, col in [("Idle_M3_2Y", "2025-02-13", "2026-12-11", "main_idle"), ("Idle_26H2", "2026-07-01", "2026-12-11", "main_idle")]:
            cal_p = [d for d in cal if lo <= d <= hi]
            sd = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi) & tdf[col]] if not tdf.empty else tdf
            st = c26.summarize_bucket(sd, cal_p, c3r)
            st.update({"variant": tnm, "slice_type": "IDLE", "slice": itag})
            rows.append(st)

    sub_df = pd.DataFrame(rows)
    abn_df = pd.read_csv(c26.OUT_DIR / "abn12_purify_summary.csv")
    all_df = pd.concat([abn_df, sub_df], ignore_index=True)
    all_df.to_csv(c26.OUT_DIR / "s5_subaccount_purify.csv", index=False)

    print(f"[step1b DONE in {time.time()-t0:.1f}s] Core30 5m cov={cov_c30['has5m']}/{cov_c30['tot']} ({cov_c30['has5m']/max(cov_c30['tot'],1)*100:.1f}%)")
    show = sub_df[(sub_df["slice_type"] == "PERIOD") & (sub_df["slice"].isin(["Y2025", "2026H1", "2026H2", "26H2_1015"]))]
    print(show[["variant", "slice", "n", "wr%", "dew_avg80%", "plr", "max_loss%", "s1_nav80x", "ex300_pp"]].to_string(index=False))
    print("\n=== IDLE FILL VALUE (26H2 & M3_2Y) ===")
    print(sub_df[sub_df["slice_type"] == "IDLE"][["variant", "slice", "n", "wr%", "avg80%", "s1_nav80x", "ex300_pp"]].to_string(index=False))
    print("\n=== VOL_26H2 FOR 4 SUB-ACCOUNTS ===")
    sv = sub_df[(sub_df["slice_type"] == "VOL_26H2") & sub_df["variant"].isin(["s_duli_4b", "s_5ban_SZ_NoAmtCap", "s_5ban_SZ_Lt22T", "s_duli_20cm_L6bON", "Core30_MA5_Prod"])]
    print(sv[["variant", "slice", "n", "wr%", "avg80%", "s1_nav80x"]].to_string(index=False))
    print("\n=== s_duli_4b 2026-10-15..12-11 trades ===")
    print(d4[d4["buy_date"] >= "2026-10-15"][["buy_date", "exit_date", "code6", "name", "t1_mkt_t", "main_idle", "no_blk_t1_main", "net_ret_080"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
