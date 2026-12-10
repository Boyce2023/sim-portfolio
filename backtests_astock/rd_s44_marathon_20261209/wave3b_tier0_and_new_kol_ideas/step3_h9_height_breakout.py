#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_h9_height_breakout.py — H9: 5Y PIT backtest of height-suppression breakout leaders (3->4 & 2->3)."""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w3b_lib as w3  # noqa: E402


def sim_trade_from_sfc(
    g: dict[str, np.ndarray],
    b0: int,
    buy_px: float,
    mode: str,  # "t1_close" | "zt_ride"
) -> dict[str, Any]:
    """Causal exit on daily OHLC+ZT+DT arrays with D15 limit-down deferral."""
    n = len(g["dates"])
    if b0 + 1 >= n or not np.isfinite(buy_px) or buy_px <= 0:
        return {"ok": False}
    buy_adj = buy_px / g["qfq"][b0]

    def _defer(k: int) -> tuple[int, float, int]:
        k = min(k, n - 1)
        if (not bool(g["is_dt"][k])) or k >= n - 1:
            return k, float(g["close"][k]), 1500
        kd = k + 1
        while kd < n - 1 and bool(g["is_yizi_dt"][kd]):
            kd += 1
        return kd, float(g["open"][kd]), 925

    if mode == "t1_close":
        ex_k, ex_px, ex_hh = _defer(b0 + 1)
    else:
        if not bool(g["is_zt"][b0]):
            ex_k, ex_px, ex_hh = _defer(b0 + 1)
        else:
            k = b0 + 1
            while k < n - 1 and (k - b0) <= 8:
                if bool(g["is_zt"][k]):
                    k += 1
                    continue
                ex_k, ex_px, ex_hh = _defer(k)
                break
            else:
                ex_k, ex_px, ex_hh = _defer(min(n - 1, k))

    ex_adj = ex_px / g["qfq"][ex_k]
    raw_ret = ex_adj / buy_adj - 1.0
    return {
        "ok": True,
        "exit_date": str(g["dates"][ex_k]),
        "exit_hhmm": int(ex_hh),
        "raw_ret": float(raw_ret),
    }


def load_zt_tape_ts() -> dict[tuple[str, str], int]:
    con = sqlite3.connect(w3.ZT_DB)
    df = pd.read_sql("SELECT trade_date, sec_code, first_seal_ts FROM zt_micro_tape", con)
    con.close()
    df["trade_date"] = df["trade_date"].astype(str).str[:10]
    df["code6"] = df["sec_code"].astype(str).str[:6].str.zfill(6)
    mp: dict[tuple[str, str], int] = {}
    for r in df.itertuples(index=False):
        if pd.notna(r.first_seal_ts):
            mp[(r.trade_date, r.code6)] = int(r.first_seal_ts)
    return mp


def extract_h9_candidates(sfc: pd.DataFrame, dm: pd.DataFrame, ts_map: dict[tuple[str, str], int], hs_map: dict[str, float]) -> pd.DataFrame:
    dm = dm.sort_values("date").reset_index(drop=True)
    dm["date"] = dm["date"].astype(str).str[:10]
    for cap in (3, 4):
        le = dm["mkt_max_streak"] <= cap
        dm[f"le{cap}_consec"] = le.groupby((~le).cumsum()).cumsum()
    # Map previous day's suppression streak onto buy_date = t
    prev_map = dm.set_index("date")[["mkt_max_streak", "le3_consec", "le4_consec", "mkt_ice_3d_max", "mkt_zb_rate"]].to_dict("index")
    cal = sorted(dm["date"].tolist())
    prev_dt_map = {cal[i]: cal[i - 1] for i in range(1, len(cal))}

    # Identify candidate codes that ever have streak >= 2 on non-ST SH10/SZ10
    sub = sfc[sfc["mkt"].isin(["SH10", "SZ10"])].copy()
    sub = sub.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    # Build per-code arrays only for codes that ever hit streak >= 2
    hit_codes = set(sub.loc[sub["streak"] >= 2, "code6"].unique())
    sub = sub[sub["code6"].isin(hit_codes)].copy()

    rows: list[dict[str, Any]] = []
    for c6, g in sub.groupby("code6", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        dts = g["date"].to_numpy()
        names = g["name"].to_numpy()
        op = g["open"].to_numpy(float)
        hi = g["high"].to_numpy(float)
        cl = g["close"].to_numpy(float)
        pc = g["pre_close"].to_numpy(float)
        qf = np.where(np.isfinite(g["qfq_factor"].to_numpy(float)) & (g["qfq_factor"].to_numpy(float) > 0), g["qfq_factor"].to_numpy(float), 1.0)
        amt = g["amt_yi"].to_numpy(float)
        st = g["is_st"].to_numpy(bool)
        zt = g["is_zt"].to_numpy(bool)
        yz = g["is_yizi"].to_numpy(bool)
        dt_arr = g["is_dt"].to_numpy(bool)
        stk = g["streak"].to_numpy(int)
        or_arr = g["open_ret"].to_numpy(float)
        zdjk = g["zdjk_active"].fillna(False).to_numpy(bool)
        let10 = g["reg_letter_10d"].fillna(0).to_numpy(int)
        halt10 = g["halt_10d"].fillna(0).to_numpy(int)
        fsh = pd.to_numeric(g["first_seal_hhmm"], errors="coerce").to_numpy(float)
        sr = pd.to_numeric(g["seal_ratio"], errors="coerce").to_numpy(float)
        yz_dt = dt_arr & (hi <= np.round(pc * 0.90, 2) + 0.011)
        g_dict = {"dates": dts, "open": op, "close": cl, "qfq": qf, "is_zt": zt, "is_dt": dt_arr, "is_yizi_dt": yz_dt}

        for i in range(1, n - 1):
            bd = str(dts[i])
            pd_exp = prev_dt_map.get(bd)
            if pd_exp is None or str(dts[i - 1]) != pd_exp:
                continue
            p_stk = int(stk[i - 1])
            if p_stk not in (2, 3, 4):
                continue
            if st[i] or st[i - 1] or yz[i] or zdjk[i - 1] or let10[i - 1] > 0 or halt10[i - 1] > 0:
                continue
            if not (np.isfinite(amt[i - 1]) and amt[i - 1] >= 5.0 and op[i] > 0 and pc[i] > 0):
                continue
            pm = prev_map.get(pd_exp)
            if not pm or (pm["le3_consec"] < 1 and pm["le4_consec"] < 2):
                continue
            zt_px = float(np.floor(pc[i] * 1.10 * 100.0 + 0.5) / 100.0)
            touch_zt = bool(hi[i] >= zt_px - 0.011)
            ex_open_t1 = sim_trade_from_sfc(g_dict, i, float(op[i]), "t1_close")
            ex_open_ztr = sim_trade_from_sfc(g_dict, i, float(op[i]), "zt_ride")
            ex_zt_t1 = sim_trade_from_sfc(g_dict, i, zt_px, "t1_close") if touch_zt else {"ok": False}
            ex_zt_ztr = sim_trade_from_sfc(g_dict, i, zt_px, "zt_ride") if touch_zt else {"ok": False}

            hs_base = hs_map.get(pd_exp, 0.0)
            hs_o = (hs_map.get(ex_open_ztr.get("exit_date", ""), 0.0) / hs_base - 1.0) if (ex_open_ztr["ok"] and hs_base > 0 and hs_map.get(ex_open_ztr["exit_date"], 0.0) > 0) else 0.0
            hs_z = (hs_map.get(ex_zt_ztr.get("exit_date", ""), 0.0) / hs_base - 1.0) if (ex_zt_ztr.get("ok") and hs_base > 0 and hs_map.get(ex_zt_ztr["exit_date"], 0.0) > 0) else 0.0

            rows.append({
                "sig_date": pd_exp, "buy_date": bd, "code6": c6, "name": str(names[i]),
                "prev_streak": p_stk, "mkt_max_t1": int(pm["mkt_max_streak"]),
                "le3_consec": int(pm["le3_consec"]), "le4_consec": int(pm["le4_consec"]),
                "amt_t1": float(amt[i - 1]), "amt_t": float(amt[i]),
                "open_ret%": round(float(or_arr[i] * 100.0), 2),
                "touch_zt": touch_zt, "sealed_zt": bool(zt[i]), "is_zhaban": bool(touch_zt and not zt[i]),
                "first_seal_hhmm": float(fsh[i]) if np.isfinite(fsh[i]) else np.nan,
                "first_seal_ts": ts_map.get((bd, c6), 9999999999) if zt[i] else 9999999999,
                "seal_ratio_t": float(sr[i]) if np.isfinite(sr[i]) else np.nan,
                "ret_open_t1": ex_open_t1.get("raw_ret", np.nan),
                "ret_open_ztr": ex_open_ztr.get("raw_ret", np.nan),
                "ret_zt_t1": ex_zt_t1.get("raw_ret", np.nan),
                "ret_zt_ztr": ex_zt_ztr.get("raw_ret", np.nan),
                "hs_open_ztr": hs_o, "hs_zt_ztr": hs_z,
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Daily rank by amt_t1 and first_seal_ts (only among ZT stocks for first_seal_rank, and count attempts/touch per day)
    grp_cols = ["buy_date", "prev_streak"]
    df["n_cands_day"] = df.groupby(grp_cols)["code6"].transform("count")
    df["n_touch_day"] = df.groupby(grp_cols)["touch_zt"].transform("sum")
    df["n_seal_day"] = df.groupby(grp_cols)["sealed_zt"].transform("sum")
    df["seal_rank"] = df.groupby(grp_cols)["first_seal_ts"].rank(method="min")
    return df


def run_h9() -> None:
    t0 = time.time()
    sfc = pd.read_parquet(
        w3.SFC_PQ,
        columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "close", "pre_close", "qfq_factor",
                 "open_ret", "amt_yi", "is_zt", "is_yizi", "is_dt", "streak", "first_seal_hhmm", "seal_ratio",
                 "zdjk_active", "reg_letter_10d", "halt_10d"],
    )
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    dm = w3.il.build_or_load_ice_table()
    ts_map = load_zt_tape_ts()
    hs_map, _, _ = w3.hdc.load_hs300_nav()

    h9 = extract_h9_candidates(sfc, dm, ts_map, hs_map)
    h9.to_parquet(w3.CACHE_DIR / "h9_candidates_5y.parquet", index=False)

    periods = [
        ("P1_21_24", "2021-01-01", "2024-12-31"),
        ("P2_2025", "2025-01-01", "2025-12-31"),
        ("P3_26_0109", "2026-01-01", "2026-09-30"),
        ("P4_26_1015p", "2026-10-15", "2026-12-08"),
        ("ALL_5Y", "2021-01-01", "2026-12-08"),
    ]
    specs = [
        ("H9_3to4_le3c2_OpenAll", (h9["prev_streak"] == 3) & (h9["le3_consec"] >= 2), "ret_open_ztr", "hs_open_ztr"),
        ("H9_3to4_le3c2_OpenT1", (h9["prev_streak"] == 3) & (h9["le3_consec"] >= 2), "ret_open_t1", "hs_open_ztr"),
        ("H9_3to4_le3c2_OpenSole", (h9["prev_streak"] == 3) & (h9["le3_consec"] >= 2) & (h9["n_cands_day"] == 1), "ret_open_ztr", "hs_open_ztr"),
        ("H9_3to4_le3c2_TouchZT_All_InclZB", (h9["prev_streak"] == 3) & (h9["le3_consec"] >= 2) & h9["touch_zt"], "ret_zt_ztr", "hs_zt_ztr"),
        ("H9_3to4_le3c2_TouchZT_T1", (h9["prev_streak"] == 3) & (h9["le3_consec"] >= 2) & h9["touch_zt"], "ret_zt_t1", "hs_zt_ztr"),
        ("H9_3to4_le3c2_TouchZT_SoleTouch", (h9["prev_streak"] == 3) & (h9["le3_consec"] >= 2) & h9["touch_zt"] & (h9["n_touch_day"] == 1), "ret_zt_ztr", "hs_zt_ztr"),
        ("H9_3to4_le3c2_FirstSeal_InSample", (h9["prev_streak"] == 3) & (h9["le3_consec"] >= 2) & h9["sealed_zt"] & (h9["seal_rank"] == 1), "ret_zt_ztr", "hs_zt_ztr"),
        ("H9_3to4_le3c3_TouchZT_All", (h9["prev_streak"] == 3) & (h9["le3_consec"] >= 3) & h9["touch_zt"], "ret_zt_ztr", "hs_zt_ztr"),
        ("H9_3to4_le3c1_TouchZT_All", (h9["prev_streak"] == 3) & (h9["le3_consec"] >= 1) & h9["touch_zt"], "ret_zt_ztr", "hs_zt_ztr"),
        ("H9_3to4_le4c2_OpenAll", (h9["prev_streak"] == 3) & (h9["le4_consec"] >= 2), "ret_open_ztr", "hs_open_ztr"),
        ("H9_3to4_le4c2_TouchZT_All", (h9["prev_streak"] == 3) & (h9["le4_consec"] >= 2) & h9["touch_zt"], "ret_zt_ztr", "hs_zt_ztr"),
        ("H9_2to3_le3c2_OpenAll", (h9["prev_streak"] == 2) & (h9["le3_consec"] >= 2), "ret_open_ztr", "hs_open_ztr"),
        ("H9_2to3_le3c2_TouchZT_All", (h9["prev_streak"] == 2) & (h9["le3_consec"] >= 2) & h9["touch_zt"], "ret_zt_ztr", "hs_zt_ztr"),
        ("H9_2to3_le3c3_TouchZT_All", (h9["prev_streak"] == 2) & (h9["le3_consec"] >= 3) & h9["touch_zt"], "ret_zt_ztr", "hs_zt_ztr"),
        ("H9_4to5_AfterLe3c2_OpenAll", (h9["prev_streak"] == 4) & (h9["le4_consec"] >= 2), "ret_open_ztr", "hs_open_ztr"),
    ]
    out_rows = []
    for snm, sm, rc, hsc in specs:
        for pnm, lo, hi in periods:
            sub = h9[sm & (h9["buy_date"] >= lo) & (h9["buy_date"] <= hi)].copy()
            st = w3.calc_pool_stats(sub, rc, hsc, 0.0080)
            st30 = w3.calc_pool_stats(sub, rc, hsc, 0.0030)
            st["avg30%"] = st30["avg%"]
            st.update({"spec": snm, "period": pnm})
            out_rows.append(st)
    pd.DataFrame(out_rows).to_csv(w3.OUT_DIR / "h9_height_breakout_5y.csv", index=False)

    # Overlap & conditional performance inside unified_all11 (s_3to4 / s_2to3) & df80_9
    dm_s = dm.sort_values("date").reset_index(drop=True)
    dm_s["date"] = dm_s["date"].astype(str).str[:10]
    for cap in (3, 4):
        le = dm_s["mkt_max_streak"] <= cap
        dm_s[f"le{cap}_consec"] = le.groupby((~le).cumsum()).cumsum()
    uni = pd.read_parquet(w3.ABN_DIR / "unified_all11_with_abn.parquet")
    uni["buy_date"] = uni["buy_date"].astype(str).str[:10]
    uni["code6"] = uni["code6"].astype(str).str.zfill(6)
    dm_prev = dm_s.set_index("date")[["mkt_max_streak", "le3_consec", "le4_consec"]]
    uni = uni.merge(dm_prev, left_on="sig_date", right_index=True, how="left")
    h9_34_keys = set(zip(h9.loc[(h9["prev_streak"] == 3) & (h9["le3_consec"] >= 2), "buy_date"], h9.loc[(h9["prev_streak"] == 3) & (h9["le3_consec"] >= 2), "code6"]))
    h9_23_keys = set(zip(h9.loc[(h9["prev_streak"] == 2) & (h9["le3_consec"] >= 2), "buy_date"], h9.loc[(h9["prev_streak"] == 2) & (h9["le3_consec"] >= 2), "code6"]))
    ov_rows = []
    for stg in ("s_3to4", "s_2to3", "s_4to5"):
        u_s = uni[uni["strategy"] == stg]
        u_keys = set(zip(u_s["buy_date"], u_s["code6"]))
        k_match = len(u_keys & h9_34_keys) if stg == "s_3to4" else (len(u_keys & h9_23_keys) if stg == "s_2to3" else 0)
        for tag, cond in [
            ("ALL", pd.Series(True, index=u_s.index)),
            ("le3_c2", u_s["le3_consec"].fillna(0) >= 2),
            ("not_le3_c2", u_s["le3_consec"].fillna(0) < 2),
            ("le3_c1", u_s["le3_consec"].fillna(0) >= 1),
            ("le4_c2", u_s["le4_consec"].fillna(0) >= 2),
            ("not_le4_c2", u_s["le4_consec"].fillna(0) < 2),
        ]:
            ss = u_s[cond]
            r = ss["ret_80"].to_numpy(float) if not ss.empty else np.array([])
            ov_rows.append({
                "strategy": stg, "bucket": tag, "n": len(r), "key_overlap_le3c2": k_match if tag == "le3_c2" else np.nan,
                "wr80%": round(float((r > 0).mean() * 100), 1) if len(r) else 0.0,
                "avg80%": round(float(r.mean() * 100), 2) if len(r) else 0.0,
                "bl7%": round(float((r <= -0.07).mean() * 100), 1) if len(r) else 0.0,
                "nav80_x": round(float(np.prod(1.0 + r)), 2) if len(r) else 1.0,
            })
    pd.DataFrame(ov_rows).to_csv(w3.OUT_DIR / "h9_s3to4_s2to3_overlap.csv", index=False)
    print(f"[H9 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    run_h9()
