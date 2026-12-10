#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_kit_gate1.py — Gate 1 Unbiased Full-Market Single-Factor Scanner (D15 + Crash & Top-5 Strip)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from _kit_core import FEE_RT, d15_eval, load_csi300


def build_unbiased_board_transitions(
    sfc: pd.DataFrame,
    factor_cols: list[str],
    lo_dt: str = "2021-02-01",
    hi_dt: str = "2026-12-03",
) -> pd.DataFrame:
    """Build all buyable 10cm & 20cm board transitions strictly excluding unbuyable yizi opens."""
    _, _, c3_ret = load_csi300()
    c3_dts = sorted(c3_ret.keys())
    prev2 = {c3_dts[i]: c3_dts[i - 2] for i in range(2, len(c3_dts))}
    recs: list[dict[str, Any]] = []
    for c6, g in sfc.groupby("code6", sort=False):
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        if not is_zt.any():
            continue
        dts = g["date"].tolist()
        is_20 = (g["mkt"].iloc[0] == "20cm")
        op_lim = 0.195 if is_20 else 0.095
        is_st = g["is_st"].fillna(False).to_numpy(bool)
        ldays = g["listed_days"].fillna(0).to_numpy(int)
        op, cl = g["open"].to_numpy(float), g["close"].to_numpy(float)
        ac = g["adj_close"].to_numpy(float)
        op_r = g["open_ret"].fillna(0.0).to_numpy(float)
        amt = g["amt_yi"].fillna(0.0).to_numpy(float)
        is_yz = g["is_yizi"].fillna(False).to_numpy(bool)
        is_dt = g["is_dt"].fillna(False).to_numpy(bool)
        stk = g["streak"].fillna(0).to_numpy(int)
        f_arrs = {fc: g[fc].to_numpy() for fc in factor_cols}
        n = len(dts)
        for i in range(2, n - 1):
            k = int(stk[i - 1])
            if (not is_zt[i - 1]) or k < 1:
                continue
            bd = dts[i]
            if bd < lo_dt or bd > hi_dt or is_st[i - 1] or is_st[i] or ldays[i - 1] <= 20:
                continue
            if op[i] <= 0 or cl[i] <= 0 or amt[i] <= 0 or (is_yz[i] and is_zt[i]) or op_r[i] >= op_lim:
                continue
            ao = ac[i] * (op[i] / cl[i])
            if ao <= 0:
                continue
            ex_i = i + 1
            if is_zt[i]:
                while ex_i < n - 1 and is_zt[ex_i]:
                    ex_i += 1
            while ex_i < n - 1 and (is_yz[ex_i] and is_dt[ex_i]):
                ex_i += 1
            nr = (ac[ex_i] / ao) * (1.0 - FEE_RT) - 1.0
            if not np.isfinite(nr):
                continue
            d0 = i - k - 1
            b_grp = ("20cm_1进2" if k == 1 else "20cm_2板+") if is_20 else (
                "10cm_1进2" if k == 1 else ("10cm_2进3" if k == 2 else ("10cm_3进4" if k == 3 else "10cm_4进5+"))
            )
            row = {
                "buy_date": bd, "exit_date": dts[ex_i], "code6": c6, "grp": b_grp, "k": k, "is_20": is_20,
                "t1_amt_yi": float(amt[i - 1]), "open_ret": float(op_r[i]), "net_ret": float(nr),
                "d0_prev_zt": bool(d0 > 0 and is_zt[d0 - 1]),
                "d0_c3_ret": float(c3_ret.get(prev2.get(bd, ""), 0.0)),
            }
            for fc in factor_cols:
                row[fc] = f_arrs[fc][i]
            recs.append(row)
    return pd.DataFrame(recs)


def run_gate1_fullmarket(
    fm: pd.DataFrame,
    buckets_10: list[tuple[str, Callable[[pd.DataFrame], pd.Series]]],
    buckets_20: list[tuple[str, Callable[[pd.DataFrame], pd.Series]]] | None = None,
    out_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Gate 1: Unbiased 2-era scan across all 10cm/20cm board ladders + crash-day & top-5 strip."""
    c300, d2prev, _ = load_csi300()
    b20 = buckets_20 if buckets_20 is not None else buckets_10
    archetypes = [
        ("10cm_1进2", fm[fm["grp"] == "10cm_1进2"], buckets_10),
        ("10cm_1进2_断板首阴反包", fm[(fm["grp"] == "10cm_1进2") & fm["d0_prev_zt"]], buckets_10),
        ("10cm_2进3", fm[fm["grp"] == "10cm_2进3"], buckets_10),
        ("10cm_3进4", fm[fm["grp"] == "10cm_3进4"], buckets_10),
        ("10cm_4进5+", fm[fm["grp"] == "10cm_4进5+"], buckets_10),
        ("20cm_1进2", fm[fm["grp"] == "20cm_1进2"], b20),
        ("20cm_2板+", fm[fm["grp"] == "20cm_2板+"], b20),
    ]
    rows: list[dict[str, Any]] = []
    hits: list[dict[str, Any]] = []

    for gname, gdf, bks in archetypes:
        if gdf.empty:
            continue
        base_dew: dict[str, float] = {}
        for ep, em in [("21-24", gdf["buy_date"] < "2025-01-01"), ("25-26", gdf["buy_date"] >= "2025-01-01"), ("5Y", pd.Series(True, index=gdf.index))]:
            se = gdf[em]
            st_b = d15_eval(se, c300, d2prev, f"{gname}|{ep}|BASE")
            st_b.update({"grp": gname, "epoch": ep, "bucket": "BASE", "dew_spread_pp": 0.0, "indep_dew%": st_b.get("dew_avg%"), "ex_top5_dew%": st_b.get("dew_avg%")})
            base_dew[ep] = float(st_b.get("dew_avg%", 0.0) or 0.0)
            rows.append(st_b)

        for bname, fn in bks:
            ep_spreads: dict[str, float] = {}
            ep_indep: dict[str, float] = {}
            ep_extop5: dict[str, float] = {}
            for ep, em in [("21-24", gdf["buy_date"] < "2025-01-01"), ("25-26", gdf["buy_date"] >= "2025-01-01"), ("5Y", pd.Series(True, index=gdf.index))]:
                se = gdf[em]
                sub = se[fn(se).fillna(False).to_numpy(bool)]
                st = d15_eval(sub, c300, d2prev, f"{gname}|{ep}|{bname}")
                dew = float(st.get("dew_avg%", np.nan)) if st["n_raw"] > 0 else np.nan
                sp = round(dew - base_dew[ep], 2) if np.isfinite(dew) else np.nan
                # Individual non-crash days (D0 CSI300 > -1.5%)
                sub_ind = sub[sub["d0_c3_ret"] > -0.015]
                ind_dew = round(float(sub_ind.groupby("buy_date")["net_ret"].mean().mean() * 100.0), 2) if not sub_ind.empty else np.nan
                # Strip top-5 busiest days (anti rescue-day clustering)
                if not sub.empty:
                    top5_dts = set(sub["buy_date"].value_counts().head(5).index)
                    sub_x5 = sub[~sub["buy_date"].isin(top5_dts)]
                    x5_dew = round(float(sub_x5.groupby("buy_date")["net_ret"].mean().mean() * 100.0), 2) if not sub_x5.empty else np.nan
                else:
                    x5_dew = np.nan
                st.update({"grp": gname, "epoch": ep, "bucket": bname, "dew_spread_pp": sp, "indep_dew%": ind_dew, "ex_top5_dew%": x5_dew})
                rows.append(st)
                if ep in ("21-24", "25-26") and np.isfinite(sp) and st["days"] >= 15:
                    ep_spreads[ep] = sp
                    ep_indep[ep] = ind_dew - base_dew[ep] if np.isfinite(ind_dew) else np.nan
                    ep_extop5[ep] = x5_dew - base_dew[ep] if np.isfinite(x5_dew) else np.nan
            if "21-24" in ep_spreads and "25-26" in ep_spreads:
                s1, s2 = ep_spreads["21-24"], ep_spreads["25-26"]
                i1, i2 = ep_indep.get("21-24", np.nan), ep_indep.get("25-26", np.nan)
                x1, x2 = ep_extop5.get("21-24", np.nan), ep_extop5.get("25-26", np.nan)
                same_dir = (s1 >= 0.30 and s2 >= 0.30) or (s1 <= -0.30 and s2 <= -0.30)
                ind_ok = np.isfinite(i1) and np.isfinite(i2) and ((i1 > 0 and i2 > 0) if s1 > 0 else (i1 < 0 and i2 < 0))
                x5_ok = np.isfinite(x1) and np.isfinite(x2) and ((x1 > 0 and x2 > 0) if s1 > 0 else (x1 < 0 and x2 < 0))
                if same_dir and ind_ok and x5_ok:
                    hits.append({
                        "grp": gname, "bucket": bname, "dir": "POS" if s1 > 0 else "REV",
                        "sp_21_24_pp": s1, "sp_25_26_pp": s2, "indep_sp_25_26_pp": round(i2, 2),
                    })

    res_df = pd.DataFrame(rows)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(out_dir / "gate1_fullmarket.csv", index=False)
    verdict = {"gate": "Gate1_FullMarket", "pass": len(hits) > 0, "n_robust_cells": len(hits), "robust_cells": hits}
    return res_df, verdict
