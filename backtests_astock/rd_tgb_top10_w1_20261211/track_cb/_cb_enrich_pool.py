#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_cb_enrich_pool.py — Enrich C/B1 supersets with PIT SW2, T2, A1..A4 & E1/E2/E3 exits."""
from __future__ import annotations

import json, pickle, sys, time
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _cb_common import CACHE_DIR, IDX_JSON, load_sw2_pit_intervals, load_t2_sw2_ranks, lookup_sw2_pit
from _cb_exits import sim_trade_exit
from _cb_pit_abn import compute_abn_series_for_stock, load_fund_yoy_pit, load_zdjk_checker, lookup_fund_yoy


def _build_bars_and_abn(bars_df: pd.DataFrame, cal: list[str]) -> tuple[dict[str, dict], dict[tuple[str, str], tuple[float, float]]]:
    idx_raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))
    bench_k = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}
    imaps = {p2: [float(idx_raw[sym].get(d, 0.0)) for d in cal] for p2, sym in bench_k.items()}
    d2i_cal = {d: i for i, d in enumerate(cal)}
    dc_map, abn_map = {}, {}
    for c6, g in bars_df.groupby("code6", sort=False):
        g = g.sort_values("date", kind="mergesort")
        dts = g["date"].tolist()
        op, hi, lo, cl = g["open"].to_numpy(float), g["high"].to_numpy(float), g["low"].to_numpy(float), g["close"].to_numpy(float)
        pc, ac, qf = g["pre_close"].to_numpy(float), g["adj_close"].to_numpy(float), g["qfq_factor"].to_numpy(float)
        ld = g["listed_days"].fillna(0).to_numpy(float)
        is20 = (g["mkt"].iloc[0] == "20cm")
        lim = 0.20 if is20 else 0.10
        dt_px = np.round(pc * (1.0 - lim), 2)
        is_dt = g["is_dt"].fillna(False).to_numpy(bool) | ((pc > 0) & (cl <= dt_px + 1e-6) & (ld > 5))
        is_yz_dt = is_dt & (np.abs(hi - lo) < 1e-6)
        is_op_dt = (pc > 0) & (op <= dt_px + 1e-6) & (ld > 5)
        adjf = np.where((cl > 0) & (ac > 0), ac / cl, np.where(qf > 0, 1.0 / qf, np.nan))
        ma5 = pd.Series(ac).rolling(5, min_periods=5).mean().to_numpy(float)
        dc_map[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)}, "open": op, "close": cl,
            "adjf": adjf, "ao": op * adjf, "ac": ac, "ma5": ma5,
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool), "is_dt_exact": is_dt,
            "is_yizi_dt": is_yz_dt, "is_open_dt": is_op_dt,
        }
        p2 = c6[:2]
        if p2 in imaps:
            sp10, sp30 = compute_abn_series_for_stock(dts, ac.tolist(), ld.tolist(), [d2i_cal[d] for d in dts], imaps[p2])
            for d in dts:
                abn_map[(d, c6)] = (sp10[d], sp30[d])
    return dc_map, abn_map


def _enrich_one(df: pd.DataFrame, dc_map: dict, abn_map: dict, sw_iv: dict, t2_mp: dict, f_yoy: dict, zdjk_fn) -> pd.DataFrame:
    d = df.copy()
    sws, r_nb, r_s4, s4nb, s4, s2, fyoy, zd_all, sp10, sp30 = [], [], [], [], [], [], [], [], [], []
    ex_cols: dict[str, list] = {f"{m}_{f}_{k}": [] for m in ("E1", "E2", "E2b", "E3", "E3b") for f in ("80", "120") for k in ("r", "ed", "eh", "mtm")}
    m_map = {"E1": "E1_T1Close", "E2": "E2_T1Cut_T2C", "E2b": "E2b_T12Cut_T2C", "E3": "E3_T1Cut_T3MA5", "E3b": "E3b_T1Cut_T3MA5_ZTRide"}
    for row in d.itertuples(index=False):
        c6, bd, t1d = row.code6, row.buy_date, str(row.t1_date)
        sw = lookup_sw2_pit(c6, t1d, sw_iv)
        rk_nb, rk_s4, v_nb, v_s4, v_s2 = t2_mp.get((t1d, sw), (999, 999, np.nan, np.nan, np.nan))
        sws.append(sw); r_nb.append(rk_nb); r_s4.append(rk_s4); s4nb.append(v_nb); s4.append(v_s4); s2.append(v_s2)
        fyoy.append(lookup_fund_yoy(c6, t1d, f_yoy))
        zd_all.append(bool(row.t1_zdjk_active) or bool(zdjk_fn(t1d, bd, c6)))
        a10, a30 = abn_map.get((t1d, c6), (100.0, 200.0))
        sp10.append(a10); sp30.append(a30)
        dc = dc_map[c6]
        for mk, mfull in m_map.items():
            for fk, fee in (("80", 0.0080), ("120", 0.0120)):
                res = sim_trade_exit(dc, bd, mfull, fee=fee)
                ex_cols[f"{mk}_{fk}_r"].append(res["net_ret"])
                ex_cols[f"{mk}_{fk}_ed"].append(res["exit_date"])
                ex_cols[f"{mk}_{fk}_eh"].append(res["exit_hhmm"])
                ex_cols[f"{mk}_{fk}_mtm"].append(res["mtm"] if fk == "80" else None)
    d["t1_sw2"], d["t1_mr_rk_nb"], d["t1_mr_rk_s4"] = sws, r_nb, r_s4
    d["t1_mr_s4_nb"], d["t1_mr_s4"], d["t1_mr_s2"] = s4nb, s4, s2
    d["t1_fund_yoy"], d["t1_zdjk_any"], d["space_10d100_t1"], d["space_30d200_t1"] = fyoy, zd_all, sp10, sp30
    for k, v in ex_cols.items():
        if not k.endswith("_120_mtm"):
            d[k] = v
    return d


if __name__ == "__main__":
    t0 = time.time()
    pkg = pickle.load(open(CACHE_DIR / "_raw_supersets.pkl", "rb"))
    dc_map, abn_map = _build_bars_and_abn(pkg["bars_df"], pkg["cal"])
    sw_iv, t2_mp, f_yoy, zdjk_fn = load_sw2_pit_intervals(), load_t2_sw2_ranks(), load_fund_yoy_pit(), load_zdjk_checker()
    enr_c = _enrich_one(pkg["sup_c"], dc_map, abn_map, sw_iv, t2_mp, f_yoy, zdjk_fn)
    enr_b1 = _enrich_one(pkg["sup_b1"], dc_map, abn_map, sw_iv, t2_mp, f_yoy, zdjk_fn)
    with open(CACHE_DIR / "_enriched_pools.pkl", "wb") as f:
        pickle.dump({"cal": pkg["cal"], "prev_mkt": pkg["prev_mkt"], "sup_c": enr_c, "sup_b1": enr_b1}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Enrich DONE] sup_c={len(enr_c)}, sup_b1={len(enr_b1)}, {time.time()-t0:.1f}s")
