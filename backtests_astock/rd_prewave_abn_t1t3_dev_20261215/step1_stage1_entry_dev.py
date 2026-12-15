#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_stage1_entry_dev.py — Stage 1: Compare Route A (T+1 09:25) vs Route B (T+1 14:55) strictly on 2021-2025 DEV ONLY."""
from __future__ import annotations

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

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
import _lib_prewave as lp  # noqa: E402
import _lib_sim as ls  # noqa: E402


def _run_route_grid(
    pool_dev: pd.DataFrame, stk_map: dict, imaps: dict, cal: list[str],
    c3_px: dict, c3_ret: dict, d2prev: dict,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    # Pre-simulate base exit tags per (sig_date, code6) on 2021-2025 ONLY
    # Route A: entry_close=False, Route B: entry_close=True
    sim_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in pool_dev.itertuples(index=False):
        stk = stk_map.get(r.code6)
        if not stk or r.t1_date not in stk["d2i"] or not r.t1_is_next_td:
            continue
        bi = stk["d2i"][r.t1_date]
        imap_arr = imaps[r.code6[:2]]
        # Route A buyable check
        if (not r.t1_is_st) and (not (r.t1_is_yizi and r.t1_is_zt)) and r.t1_open_ret < 0.095:
            for tag, cfg in [("A_s2", {"hold_cap": 1, "zt_ride": True}), ("A_h2", {"hold_cap": 2, "zt_ride": True})]:
                ex = ls.sim_trade_daily(stk, bi, False, imap_arr, cfg)
                if ex.get("ok") and ex["exit_date"] <= "2025-12-31":
                    sim_cache[(r.sig_date, r.code6, tag)] = {**ex, "sig_date": r.sig_date, "code6": r.code6, "name": r.name, "t_amt_yi": r.t_amt_yi}
        # Route B buyable check (T+1 not ST, not ZT, not DT, A14 ok on T+1)
        if (not r.t1_is_st) and (not r.t1_is_zt) and (not r.t1_is_dt) and r.a14_t1_ok:
            for tag, cfg in [("B_h1", {"hold_cap": 1, "zt_ride": True}), ("B_h2", {"hold_cap": 2, "zt_ride": True})]:
                ex = ls.sim_trade_daily(stk, bi, True, imap_arr, cfg)
                if ex.get("ok") and ex["exit_date"] <= "2025-12-31":
                    sim_cache[(r.sig_date, r.code6, tag)] = {**ex, "sig_date": r.t1_date, "code6": r.code6, "name": r.name, "t_amt_yi": r.t1_amt_yi}

    def _eval_mask(route: str, variant: str, tag: str, mask: pd.Series) -> None:
        sub_p = pool_dev[mask]
        recs = [sim_cache[(r.sig_date, r.code6, tag)] for r in sub_p.itertuples(index=False) if (r.sig_date, r.code6, tag) in sim_cache]
        df_tr = pd.DataFrame(recs).drop_duplicates(["buy_date", "code6"]) if recs else pd.DataFrame()
        m21 = ls.eval_d15(df_tr, cal, c3_px, c3_ret, d2prev, "2021-02-01", "2024-12-31", 1, 80)
        m25 = ls.eval_d15(df_tr, cal, c3_px, c3_ret, d2prev, "2025-01-01", "2025-12-31", 1, 80)
        rows.append({
            "route": route, "variant": variant, "exit_tag": tag,
            "n_2124": m21["n_raw"], "wr_2124%": m21["wr%"], "dew_2124%": m21["dew%"], "avg_2124%": m21["avg%"], "nav80_2124": m21["nav"], "ex300_2124": m21["dew_ex300_pp"],
            "n_25": m25["n_raw"], "wr_25%": m25["wr%"], "dew_25%": m25["dew%"], "avg_25%": m25["avg%"], "plr_25": m25["plr"],
            "bl7_25%": m25["bl7%"], "nav80_25": m25["nav"], "ex1_25": m25["ex1_nav"], "mdd_25%": m25["mdd%"], "c300_25": m25["c300x"], "ex300_25pp": m25["ex300_pp"],
        })

    base_a14 = pool_dev["a14_t_ok"] & (pool_dev["sp10_t"] > 0.0)
    pw_12 = (pool_dev["wave_class"] == "PreWave_1_8d") & pool_dev["pre_stk"].isin([1, 2])
    pw_all = pool_dev["wave_class"] == "PreWave_1_8d"
    fb_all = pool_dev["wave_class"] == "Clean_FlatBase"

    # Reference baselines (PreWave vs FlatBase, <=5B vs >=6B)
    for lbl, m in [
        ("REF_FlatBase_<=5B_sp12", base_a14 & fb_all & (pool_dev["streak"] <= 5) & (pool_dev["sp10_t"] <= 12.0)),
        ("REF_FlatBase_AllH_sp12", base_a14 & fb_all & (pool_dev["sp10_t"] <= 12.0)),
        ("REF_PW12_ge6B_sp12", base_a14 & pw_12 & (pool_dev["streak"] >= 6) & (pool_dev["sp10_t"] <= 12.0)),
        ("REF_PW12_3_5B_sp12", base_a14 & pw_12 & pool_dev["streak"].between(3, 5) & (pool_dev["sp10_t"] <= 12.0)),
    ]:
        _eval_mask("REF_A", lbl, "A_h2", m)
        _eval_mask("REF_B", lbl, "B_h2", m)

    # Route A coarse grids (<=3 core physical rules, 2021-2025 DEV ONLY)
    h_opts = [("3_5B", pool_dev["streak"].between(3, 5)), ("2_5B", pool_dev["streak"].between(2, 5)),
              ("4_5B", pool_dev["streak"].between(4, 5)), ("AllH", pool_dev["streak"] >= 2)]
    sp_opts = [("sp10", 10.0), ("sp12", 12.0), ("sp15", 15.0)]
    mkt_opts = [("AllMkt", pd.Series(True, index=pool_dev.index)),
                ("Mkt>=1.3T", pool_dev["mkt_t"] >= 1.3),
                ("Mkt>=1.5T", pool_dev["mkt_t"] >= 1.5),
                ("Mkt[1.3,2.2)", (pool_dev["mkt_t"] >= 1.3) & (pool_dev["mkt_t"] < 2.2))]
    amt_opts = [("AllAmt", pd.Series(True, index=pool_dev.index)),
                ("Amt>=5yi", pool_dev["t_amt_yi"] >= 5.0),
                ("Amt>=8yi", pool_dev["t_amt_yi"] >= 8.0)]
    op_opts = [("AllOp", pd.Series(True, index=pool_dev.index)),
               ("Op<=5%", pool_dev["t1_open_ret"] <= 0.05),
               ("Op[-5,+3]%", pool_dev["t1_open_ret"].between(-0.05, 0.03)),
               ("Op[-3,+5]%", pool_dev["t1_open_ret"].between(-0.03, 0.05)),
               ("Op>0%", pool_dev["t1_open_ret"] > 0.0),
               ("Op<=0%", pool_dev["t1_open_ret"] <= 0.0)]

    for pwn, pwm in [("PW12", pw_12), ("PWAll", pw_all)]:
        for hn, hm in h_opts:
            for spn, spv in sp_opts:
                if pwn == "PWAll" and spn != "sp12":
                    continue
                for etag in ("A_s2", "A_h2"):
                    _eval_mask("RouteA", f"{pwn}_{hn}_{spn}", etag, base_a14 & pwm & hm & (pool_dev["sp10_t"] <= spv))
    for mn, mm in mkt_opts:
        for an, am in amt_opts:
            for on, om in op_opts:
                m = base_a14 & pw_12 & pool_dev["streak"].between(3, 5) & (pool_dev["sp10_t"] <= 12.0) & mm & am & om
                for etag in ("A_s2", "A_h2"):
                    _eval_mask("RouteA", f"PW12_3_5B_sp12_{mn}_{an}_{on}", etag, m)
    for on, om in op_opts:
        for etag in ("A_s2", "A_h2"):
            _eval_mask("RouteA", f"PW12_2_5B_sp12_Mkt1.3T_Amt5_{on}", etag, base_a14 & pw_12 & pool_dev["streak"].between(2, 5) & (pool_dev["sp10_t"] <= 12.0) & (pool_dev["mkt_t"] >= 1.3) & (pool_dev["t_amt_yi"] >= 5.0) & om)
            _eval_mask("RouteA", f"PW12_3_5B_sp15_Mkt1.3T_Amt5_{on}", etag, base_a14 & pw_12 & pool_dev["streak"].between(3, 5) & (pool_dev["sp10_t"] <= 15.0) & (pool_dev["mkt_t"] >= 1.3) & (pool_dev["t_amt_yi"] >= 5.0) & om)

    # Route B coarse grids (T+1 14:55 confirm break-board & avoid abnormal)
    tail_opts = [
        ("AllNoZT", pd.Series(True, index=pool_dev.index)),
        ("Red(ret>0)", pool_dev["t1_ret"] > 0.0),
        ("Yang(C>O)", pool_dev["t1_c_gt_o"]),
        ("RedOrYang", (pool_dev["t1_ret"] > 0.0) | pool_dev["t1_c_gt_o"]),
        ("Shrink", pool_dev["t1_amt_yi"] < pool_dev["t_amt_yi"]),
        ("Green(ret<=0)", pool_dev["t1_ret"] <= 0.0),
    ]
    for pwn, pwm in [("PW12", pw_12), ("PWAll", pw_all)]:
        for hn, hm in h_opts:
            for spn, spv in sp_opts:
                if pwn == "PWAll" and spn != "sp12":
                    continue
                for etag in ("B_h1", "B_h2"):
                    _eval_mask("RouteB", f"{pwn}_{hn}_{spn}_AllNoZT", etag, base_a14 & pwm & hm & (pool_dev["sp10_t"] <= spv))
    for mn, mm in mkt_opts:
        for an, am in amt_opts:
            for tn, tm in tail_opts:
                m = base_a14 & pw_12 & pool_dev["streak"].between(3, 5) & (pool_dev["sp10_t"] <= 12.0) & mm & am & tm
                for etag in ("B_h1", "B_h2"):
                    _eval_mask("RouteB", f"PW12_3_5B_sp12_{mn}_{an}_{tn}", etag, m)
    for tn, tm in tail_opts:
        for etag in ("B_h1", "B_h2"):
            _eval_mask("RouteB", f"PW12_2_5B_sp12_Mkt1.3T_Amt5_{tn}", etag, base_a14 & pw_12 & pool_dev["streak"].between(2, 5) & (pool_dev["sp10_t"] <= 12.0) & (pool_dev["mkt_t"] >= 1.3) & (pool_dev["t_amt_yi"] >= 5.0) & tm)
            _eval_mask("RouteB", f"PW12_3_5B_sp15_Mkt1.3T_Amt5_{tn}", etag, base_a14 & pw_12 & pool_dev["streak"].between(3, 5) & (pool_dev["sp10_t"] <= 15.0) & (pool_dev["mkt_t"] >= 1.3) & (pool_dev["t_amt_yi"] >= 5.0) & tm)

    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    bms, c3_px, c3_ret, d2prev = lp.load_indices()
    cal = sorted(c3_px.keys())
    imaps = {k: np.array([float(bms[k].get(d, 0.0)) for d in cal], dtype=np.float64) for k in ("60", "00")}

    pool = pd.read_parquet(lp.CACHE_DIR / "prewave_mother_pool.parquet")
    pool_dev = pool[pool["t1_date"] <= "2025-12-31"].copy().reset_index(drop=True)
    cand_ohlc = pd.read_parquet(lp.CACHE_DIR / "prewave_cand_ohlc.parquet")
    cand_ohlc = cand_ohlc[cand_ohlc["date"] <= "2025-12-31"].copy()
    stk_map = ls.build_stk_dict(cand_ohlc, cal)
    del cand_ohlc, pool

    res = _run_route_grid(pool_dev, stk_map, imaps, cal, c3_px, c3_ret, d2prev)
    res.to_csv(lp.OUT_DIR / "stage1_route_a_vs_b_dev21_25.csv", index=False)
    print(f"[step1 DONE in {time.time()-t0:.1f}s] rows={len(res)}")
    print("\n=== REF BASELINES (2021-2025 DEV ONLY) ===")
    print(res[res["route"].str.startswith("REF")][["route", "variant", "n_2124", "dew_2124%", "nav80_2124", "n_25", "wr_25%", "dew_25%", "avg_25%", "nav80_25", "c300_25"]].to_string(index=False))
    print("\n=== TOP ROUTE A (2025 n>=10, sort by nav80_25) ===")
    ra = res[(res["route"] == "RouteA") & (res["n_25"] >= 10)].sort_values("nav80_25", ascending=False).head(15)
    print(ra[["variant", "exit_tag", "n_2124", "dew_2124%", "nav80_2124", "n_25", "wr_25%", "dew_25%", "avg_25%", "bl7_25%", "nav80_25", "ex1_25", "mdd_25%"]].to_string(index=False))
    print("\n=== TOP ROUTE B (2025 n>=8, sort by nav80_25) ===")
    rb = res[(res["route"] == "RouteB") & (res["n_25"] >= 8)].sort_values("nav80_25", ascending=False).head(15)
    print(rb[["variant", "exit_tag", "n_2124", "dew_2124%", "nav80_2124", "n_25", "wr_25%", "dew_25%", "avg_25%", "bl7_25%", "nav80_25", "ex1_25", "mdd_25%"]].to_string(index=False))


if __name__ == "__main__":
    main()
