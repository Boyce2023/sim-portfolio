#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_stage2_exit_dev.py — Stage 2: Exit Matrix + 5m Matched-Sample Validation strictly on 2021-2025 DEV ONLY."""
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
import pyarrow.parquet as pq

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
import _lib_prewave as lp  # noqa: E402
import _lib_sim as ls  # noqa: E402

M5_UNION_FILES = [
    lp.M5_MAIN_PQ,
    lp.SIM / "data/cand_5m_bars_v15_complete.parquet",
    lp.SIM / "data/wave2_paofu_20cm_5m_pit.parquet",
    lp.SIM / "data/wave2_s45_lowopen_5m_pit.parquet",
    lp.SIM / "data/wave2_laiwuying_5m_pit.parquet",
    lp.SIM / "data/wave2_core30_dip_5m_pit.parquet",
    lp.SIM / "data/wave2_intraday_5m_pit.parquet",
    lp.SIM / "data/wave2_astock2_5m_pit.parquet",
]


def _load_5m_dict(codes: set[str], files: list[Path], max_date: str = "2025-12-31") -> dict[tuple[str, str], np.ndarray]:
    bars: dict[tuple[str, str], np.ndarray] = {}
    c_list = sorted(codes)
    if not c_list:
        return bars
    for fp in files:
        if not fp.exists():
            continue
        names = set(pq.ParquetFile(fp).schema_arrow.names)
        dcol = "date" if "date" in names else "dt"
        df = pq.read_table(fp, columns=["c6", dcol, "hhmm_int", "open", "high", "low", "close", "volume"], filters=[("c6", "in", c_list)]).to_pandas()
        if df.empty:
            continue
        df["c6"] = df["c6"].astype(str).str.zfill(6)
        df["dt10"] = df[dcol].astype(str).str[:10]
        df = df[df["dt10"] <= max_date].sort_values(["c6", "dt10", "hhmm_int"], kind="mergesort")
        c6v, dtv = df["c6"].to_numpy(), df["dt10"].to_numpy()
        mat = df[["hhmm_int", "open", "high", "low", "close", "volume"]].to_numpy(float)
        chg = np.flatnonzero((c6v[1:] != c6v[:-1]) | (dtv[1:] != dtv[:-1])) + 1
        for s, e in zip(np.concatenate(([0], chg)), np.concatenate((chg, [len(c6v)]))):
            k = (str(c6v[s]), str(dtv[s]))
            if k not in bars and e - s >= 45:
                bars[k] = mat[s:e]
    return bars


def _sim_5m_check(
    sub_p: pd.DataFrame, stk_map: dict, imaps: dict, bars_5m: dict, entry_close: bool, exit_mode: str,
) -> list[dict[str, Any]]:
    rows = []
    for r in sub_p.itertuples(index=False):
        stk = stk_map.get(r.code6)
        if not stk or r.t1_date not in stk["d2i"] or not r.t1_is_next_td:
            continue
        bi = stk["d2i"][r.t1_date]
        n = len(stk["dts"])
        if bi + 2 >= n:
            continue
        if entry_close:
            if r.t1_is_st or r.t1_is_zt or r.t1_is_dt or (not r.a14_t1_ok):
                continue
            b_arr = bars_5m.get((r.code6, r.t1_date))
            if b_arr is None:
                continue
            idx_1455 = min(np.searchsorted(b_arr[:, 0], 1455), len(b_arr) - 1)
            px_1455 = float(b_arr[idx_1455, 4])
            qf0 = float(stk["qf"][bi])
            buy_adj = px_1455 / max(qf0, 1e-9)
        else:
            if r.t1_is_st or (r.t1_is_yizi and r.t1_is_zt) or r.t1_open_ret >= 0.095:
                continue
            buy_adj = float(stk["ao"][bi])

        # Evaluate day k_dec = bi+1 (1d) or bi+2 (2d): check 5m bars on non-ZT decision day
        if exit_mode in ("daily_h1", "daily_h2"):
            hc = 1 if exit_mode == "daily_h1" else 2
            ex = ls.sim_trade_daily(stk, bi, entry_close, imaps[r.code6[:2]], {"hold_cap": hc, "zt_ride": True})
            if ex.get("ok"):
                rows.append({"sig_date": r.sig_date, "code6": r.code6, "ret80": ex["net_ret_080"]})
            continue
        if exit_mode == "entry_1455_daily_h2":
            ex = ls.sim_trade_daily(stk, bi, True, imaps[r.code6[:2]], {"hold_cap": 2, "zt_ride": True})
            if ex.get("ok"):
                adj_r = ((1.0 + ex["gross_ret"]) * float(stk["ac"][bi]) / buy_adj) * 0.992 - 1.0
                rows.append({"sig_date": r.sig_date, "code6": r.code6, "ret80": float(adj_r)})
            continue

        # Matched 5m exit on D+1 (bi+1) or D+2 (bi+2)
        target_off = 1 if exit_mode.startswith("D1_") else 2
        k_dec = bi + target_off
        # If ZT on intermediate day(s), ride ZT via daily
        if target_off == 2 and bool(stk["is_zt"][bi + 1]):
            ex = ls.sim_trade_daily(stk, bi, entry_close, imaps[r.code6[:2]], {"hold_cap": 2, "zt_ride": True})
            if ex.get("ok"):
                adj_r = ((1.0 + ex["gross_ret"]) * (float(stk["ac"][bi]) if entry_close else float(stk["ao"][bi])) / buy_adj) * 0.992 - 1.0
                rows.append({"sig_date": r.sig_date, "code6": r.code6, "ret80": float(adj_r)})
            continue
        d_arr = bars_5m.get((r.code6, stk["dts"][k_dec]))
        if d_arr is None:
            continue
        zt_px = lp.zt_px_half_up(float(stk["pc"][k_dec]), "SH10", bool(stk["is_st"][k_dec]))
        dt_px = lp.dt_px_half_up(float(stk["pc"][k_dec]), "SH10", bool(stk["is_st"][k_dec]))
        if bool(stk["is_yz"][k_dec]) and bool(stk["is_dt"][k_dec]):
            ex_k, ex_px, _, _ = ls._defer_open(stk, k_dec + 1)
        elif exit_mode.endswith("_1345") or exit_mode.endswith("_1455"):
            hh = 1345 if exit_mode.endswith("_1345") else 1455
            idx = min(np.searchsorted(d_arr[:, 0], hh), len(d_arr) - 1)
            px = float(d_arr[idx, 4])
            if px >= zt_px - 0.005:
                ex = ls.sim_trade_daily(stk, bi, entry_close, imaps[r.code6[:2]], {"hold_cap": target_off, "zt_ride": True})
                if ex.get("ok"):
                    adj_r = ((1.0 + ex["gross_ret"]) * (float(stk["ac"][bi]) if entry_close else float(stk["ao"][bi])) / buy_adj) * 0.992 - 1.0
                    rows.append({"sig_date": r.sig_date, "code6": r.code6, "ret80": float(adj_r)})
                continue
            elif px <= dt_px + 0.005:
                _, ex_px, _, _ = ls._defer_open(stk, k_dec + 1)
            else:
                ex_px = px / max(float(stk["qf"][k_dec]), 1e-9)
        elif exit_mode.endswith("_1030vwap"):
            vol = np.maximum(d_arr[:, 5], 0.0)
            vwap = np.where(np.cumsum(vol) > 0, np.cumsum(d_arr[:, 4] * vol) / np.maximum(np.cumsum(vol), 1e-9), d_arr[:, 4])
            ex_px = None
            buy_raw = buy_adj * float(stk["qf"][k_dec])
            for j in range(1, len(d_arr) - 1):
                if int(d_arr[j, 0]) >= 1030 and d_arr[j, 4] < zt_px - 0.011 and d_arr[j, 4] < vwap[j] and d_arr[j, 4] < buy_raw:
                    nx_op = float(d_arr[j + 1, 1])
                    if nx_op > dt_px + 0.005:
                        ex_px = nx_op / max(float(stk["qf"][k_dec]), 1e-9)
                        break
            if ex_px is None:
                _, ex_px, _, _ = ls._defer_close(stk, k_dec)
        rows.append({"sig_date": r.sig_date, "code6": r.code6, "ret80": float((ex_px / buy_adj) * 0.992 - 1.0)})
    return rows


def main() -> None:
    t0 = time.time()
    bms, c3_px, c3_ret, d2prev = lp.load_indices()
    cal = sorted(c3_px.keys())
    imaps = {k: np.array([float(bms[k].get(d, 0.0)) for d in cal], dtype=np.float64) for k in ("60", "00")}
    pool = pd.read_parquet(lp.CACHE_DIR / "prewave_mother_pool.parquet")
    p_dev = pool[pool["t1_date"] <= "2025-12-31"].copy().reset_index(drop=True)
    cand_ohlc = pd.read_parquet(lp.CACHE_DIR / "prewave_cand_ohlc.parquet")
    cand_ohlc = cand_ohlc[cand_ohlc["date"] <= "2025-12-31"].copy()
    stk_map = ls.build_stk_dict(cand_ohlc, cal)
    del cand_ohlc, pool

    a14 = p_dev["a14_t_ok"] & (p_dev["sp10_t"] > 0.0) & (p_dev["sp10_t"] <= 12.0)
    pw12 = (p_dev["wave_class"] == "PreWave_1_8d") & p_dev["pre_stk"].isin([1, 2])
    pwall = p_dev["wave_class"] == "PreWave_1_8d"
    skeletons = [
        ("RA_PW12_3_5B_sp12", False, a14 & pw12 & p_dev["streak"].between(3, 5)),
        ("RA_PWAll_3_5B_sp12", False, a14 & pwall & p_dev["streak"].between(3, 5)),
        ("RA_PW12_3_5B_Mkt1.3T", False, a14 & pw12 & p_dev["streak"].between(3, 5) & (p_dev["mkt_t"] >= 1.3)),
        ("RA_PWAll_2_5B_Mkt1.3T", False, a14 & pwall & p_dev["streak"].between(2, 5) & (p_dev["mkt_t"] >= 1.3)),
        ("RB_PW12_3_5B_sp12", True, a14 & pw12 & p_dev["streak"].between(3, 5)),
        ("RB_PWAll_3_5B_sp12", True, a14 & pwall & p_dev["streak"].between(3, 5)),
        ("RB_PW12_2_5B_sp12", True, a14 & pw12 & p_dev["streak"].between(2, 5)),
        ("RB_PWAll_2_5B_sp12", True, a14 & pwall & p_dev["streak"].between(2, 5)),
        ("RB_PW12_3_5B_Mkt1.3T", True, a14 & pw12 & p_dev["streak"].between(3, 5) & (p_dev["mkt_t"] >= 1.3)),
        ("RB_PWAll_2_5B_Mkt1.3T", True, a14 & pwall & p_dev["streak"].between(2, 5) & (p_dev["mkt_t"] >= 1.3)),
        ("RB_PW12_3_5B_Red", True, a14 & pw12 & p_dev["streak"].between(3, 5) & (p_dev["t1_ret"] > 0.0)),
    ]
    exits = [
        ("H1_Open", {"hold_cap": 1, "zt_ride": True, "d1_open_sell": True}),
        ("H1_Fixed", {"hold_cap": 1, "zt_ride": False}),
        ("H1_ZTRide", {"hold_cap": 1, "zt_ride": True}),
        ("H2_Fixed", {"hold_cap": 2, "zt_ride": False}),
        ("H2_ZTRide", {"hold_cap": 2, "zt_ride": True}),
        ("H3_Fixed", {"hold_cap": 3, "zt_ride": False}),
        ("H3_ZTRide", {"hold_cap": 3, "zt_ride": True}),
        ("H2_ZT_Abn93", {"hold_cap": 2, "zt_ride": True, "abn_dev": 0.93}),
        ("H2_ZT_Abn95", {"hold_cap": 2, "zt_ride": True, "abn_dev": 0.95}),
        ("H2_ZT_Abn97", {"hold_cap": 2, "zt_ride": True, "abn_dev": 0.97}),
        ("H2_ZT_WeakCut3", {"hold_cap": 2, "zt_ride": True, "weak_open_cut": -0.03}),
        ("H2_ZT_WeakCut5", {"hold_cap": 2, "zt_ride": True, "weak_open_cut": -0.05}),
        ("H2_ZT_Abn95_WC5", {"hold_cap": 2, "zt_ride": True, "abn_dev": 0.95, "weak_open_cut": -0.05}),
        ("H3_ZT_Abn95", {"hold_cap": 3, "zt_ride": True, "abn_dev": 0.95}),
    ]
    mat = []
    for snm, is_cl, msk in skeletons:
        sub = p_dev[msk]
        for enm, cfg in exits:
            if is_cl and enm == "H1_Open":
                continue
            recs = []
            for r in sub.itertuples(index=False):
                stk = stk_map.get(r.code6)
                if not stk or r.t1_date not in stk["d2i"] or not r.t1_is_next_td:
                    continue
                ok_e = (not r.t1_is_st and not r.t1_is_zt and not r.t1_is_dt and r.a14_t1_ok) if is_cl else (not r.t1_is_st and not (r.t1_is_yizi and r.t1_is_zt) and r.t1_open_ret < 0.095)
                if not ok_e:
                    continue
                ex = ls.sim_trade_daily(stk, stk["d2i"][r.t1_date], is_cl, imaps[r.code6[:2]], cfg)
                if ex.get("ok") and ex["exit_date"] <= "2025-12-31":
                    recs.append({**ex, "sig_date": r.t1_date if is_cl else r.sig_date, "code6": r.code6, "name": r.name, "t_amt_yi": r.t1_amt_yi if is_cl else r.t_amt_yi})
            df_t = pd.DataFrame(recs).drop_duplicates(["buy_date", "code6"]) if recs else pd.DataFrame()
            m21 = ls.eval_d15(df_t, cal, c3_px, c3_ret, d2prev, "2021-02-01", "2024-12-31", 1, 80)
            m25 = ls.eval_d15(df_t, cal, c3_px, c3_ret, d2prev, "2025-01-01", "2025-12-31", 1, 80)
            m25_120 = ls.eval_d15(df_t, cal, c3_px, c3_ret, d2prev, "2025-01-01", "2025-12-31", 1, 120)
            mat.append({"skel": snm, "exit": enm, "n21": m21["n_raw"], "wr21%": m21["wr%"], "dew21%": m21["dew%"], "nav21": m21["nav"],
                        "n25": m25["n_raw"], "wr25%": m25["wr%"], "avg25%": m25["avg%"], "dew25%": m25["dew%"], "plr25": m25["plr"],
                        "bl7_25%": m25["bl7%"], "nav80_25": m25["nav"], "ex1_25": m25["ex1_nav"], "nav120_25": m25_120["nav"], "mdd25%": m25["mdd%"]})
    mdf = pd.DataFrame(mat)
    mdf.to_csv(lp.OUT_DIR / "stage2_exit_matrix_dev21_25.csv", index=False)

    # 5m matched-sample check on dev (all_strategies_5m_complete_pit & union)
    sub_5m_base = p_dev[a14 & pwall & p_dev["streak"].between(2, 5)]
    codes_5 = set(sub_5m_base["code6"].unique())
    b_main = _load_5m_dict(codes_5, [lp.M5_MAIN_PQ])
    b_union = _load_5m_dict(codes_5, M5_UNION_FILES)
    print(f"[step2] 5m bars loaded: main={len(b_main)}, union={len(b_union)}")
    rows_5m = []
    for lib_nm, b_d in [("main_5m", b_main), ("union_5m", b_union)]:
        for r_nm, is_cl in [("RouteA_PWAll_3_5B", False), ("RouteB_PWAll_2_5B", True)]:
            s_p = p_dev[a14 & pwall & (p_dev["streak"].between(3, 5) if not is_cl else p_dev["streak"].between(2, 5))]
            r_h1 = _sim_5m_check(s_p, stk_map, imaps, b_d, is_cl, "daily_h1")
            r_h2 = _sim_5m_check(s_p, stk_map, imaps, b_d, is_cl, "daily_h2")
            modes_chk = [("D1_1345", r_h1), ("D1_1455", r_h1), ("D1_1030vwap", r_h1), ("D2_1345", r_h2), ("D2_1455", r_h2)]
            if is_cl:
                modes_chk.append(("entry_1455_daily_h2", r_h2))
            for em, r_ref in modes_chk:
                r_m = _sim_5m_check(s_p, stk_map, imaps, b_d, is_cl, em)
                k_m = {(x["sig_date"], x["code6"]): x["ret80"] for x in r_m}
                k_r = {(x["sig_date"], x["code6"]): x["ret80"] for x in r_ref}
                common = sorted(set(k_m) & set(k_r))
                if common:
                    am = np.array([k_m[k] for k in common]) * 100.0
                    ar = np.array([k_r[k] for k in common]) * 100.0
                    rows_5m.append({"lib": lib_nm, "route": r_nm, "mode": em, "n_match": len(common), "wr_5m%": round(float((am>0).mean()*100),1),
                                    "avg_5m%": round(float(am.mean()),2), "avg_daily%": round(float(ar.mean()),2), "diff_pp": round(float(am.mean()-ar.mean()),2)})
    pd.DataFrame(rows_5m).to_csv(lp.OUT_DIR / "stage2_5m_matched_dev21_25.csv", index=False)
    print(f"[step2 DONE in {time.time()-t0:.1f}s]")
    for snm in ["RA_PW12_3_5B_sp12", "RA_PW12_3_5B_Mkt1.3T", "RB_PW12_3_5B_sp12", "RB_PWAll_2_5B_sp12", "RB_PW12_3_5B_Mkt1.3T"]:
        print(f"\n=== {snm} ===")
        print(mdf[mdf["skel"] == snm][["exit", "n21", "dew21%", "nav21", "n25", "wr25%", "avg25%", "nav80_25", "ex1_25", "mdd25%"]].to_string(index=False))
    print("\n=== 5M MATCHED CHECK ===")
    print(pd.DataFrame(rows_5m).to_string(index=False))


if __name__ == "__main__":
    main()
