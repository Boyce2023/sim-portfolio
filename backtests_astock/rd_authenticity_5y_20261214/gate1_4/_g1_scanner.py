#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_g1_scanner.py — Gate 1 Unbiased Full-Market 5-Bucket/Event Scanner across 7 Board Archetypes."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from _g_common import is_binary_series
from _t1_common import d15_eval_full, load_csi300


def _make_factor_buckets(fm: pd.DataFrame, col: str) -> list[tuple[str, Callable[[pd.DataFrame], pd.Series]]]:
    s = fm[col]
    if is_binary_series(s):
        vals = sorted(set(np.round(s.dropna().astype(float), 6)))
        bks = []
        if any(v > 0 for v in vals):
            bks.append((f"{col}==1", lambda d, c=col: d[c] > 0.5))
        if any(v == 0 for v in vals):
            bks.append((f"{col}==0", lambda d, c=col: d[c] == 0))
        if any(v < 0 for v in vals):
            bks.append((f"{col}<0", lambda d, c=col: d[c] < -0.5))
        return bks

    fin = s.dropna()
    if fin.empty:
        return []
    zero_frac = float((fin == 0).mean())
    na_frac = float(s.isna().mean())
    if zero_frac + na_frac >= 0.25:
        pos = fin[fin > 0]
        if len(pos) < 50:
            return [(f"{col}>0", lambda d, c=col: d[c].fillna(0) > 0), (f"{col}==0", lambda d, c=col: d[c].fillna(0) <= 0)]
        qs = np.unique(np.quantile(pos, [0.0, 0.25, 0.50, 0.75, 1.0]))
        bks = [(f"{col}|B0_ZERO", lambda d, c=col: d[c].fillna(0) <= 0)]
        for j in range(len(qs) - 1):
            lo, hi = float(qs[j]), float(qs[j + 1])
            if j == 0:
                bks.append((f"{col}|Q{j+1}({lo:.3g}..{hi:.3g})", lambda d, c=col, l=lo, h=hi: (d[c] > 0) & (d[c] <= h)))
            else:
                bks.append((f"{col}|Q{j+1}({lo:.3g}..{hi:.3g})", lambda d, c=col, l=lo, h=hi: (d[c] > l) & (d[c] <= h)))
        return bks

    qs = np.unique(np.quantile(fin, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]))
    if len(qs) < 3:
        med = float(fin.median())
        return [(f"{col}<=med({med:.3g})", lambda d, c=col, m=med: d[c] <= m), (f"{col}>med({med:.3g})", lambda d, c=col, m=med: d[c] > m)]
    bks = []
    for j in range(len(qs) - 1):
        lo, hi = float(qs[j]), float(qs[j + 1])
        if j == 0:
            bks.append((f"{col}|Q{j+1}({lo:.3g}..{hi:.3g})", lambda d, c=col, h=hi: d[c] <= h))
        else:
            bks.append((f"{col}|Q{j+1}({lo:.3g}..{hi:.3g})", lambda d, c=col, l=lo, h=hi: (d[c] > l) & (d[c] <= h)))
    return bks


def _eval_g1_cell(gdf: pd.DataFrame, bname: str, mfn: Any, base_dew: dict[str, float], c300: dict, d2p: dict, gname: str) -> list[dict]:
    sub = gdf[mfn(gdf).fillna(False).to_numpy(bool)]
    eps = [("21-24", sub["buy_date"] < "2025-01-01"), ("25", (sub["buy_date"] >= "2025-01-01") & (sub["buy_date"] <= "2025-12-31")),
           ("26_OOS", sub["buy_date"] >= "2026-01-01"), ("25-26", sub["buy_date"] >= "2025-01-01"), ("5Y", pd.Series(True, index=sub.index))]
    out = []
    for ep, em in eps:
        se = sub[em]
        st = d15_eval_full(se, c300, d2p, f"{gname}|{ep}|{bname}")
        dew = st["dew_avg%"] if st["n_raw"] > 0 else np.nan
        sp = round(dew - base_dew[ep], 2) if (np.isfinite(dew) and np.isfinite(base_dew[ep])) else np.nan
        se_i = se[se["d0_c3_ret"] > -0.015]
        ind_dew = round(float(se_i.groupby("buy_date")["net_ret_080"].mean().mean() * 100.0), 2) if not se_i.empty else np.nan
        top5 = set(se["buy_date"].value_counts().head(5).index) if not se.empty else set()
        se_x5 = se[~se["buy_date"].isin(top5)] if not se.empty else se
        x5_dew = round(float(se_x5.groupby("buy_date")["net_ret_080"].mean().mean() * 100.0), 2) if not se_x5.empty else np.nan
        st.update({"grp": gname, "epoch": ep, "bucket": bname, "dew_spread_pp": sp, "indep_dew%": ind_dew,
                   "indep_sp_pp": round(ind_dew - base_dew[ep], 2) if (np.isfinite(ind_dew) and np.isfinite(base_dew[ep])) else np.nan,
                   "ex_top5_dew%": x5_dew, "ex_top5_sp_pp": round(x5_dew - base_dew[ep], 2) if (np.isfinite(x5_dew) and np.isfinite(base_dew[ep])) else np.nan})
        out.append(st)
    return out


def run_gate1_scan(fm: pd.DataFrame, f_cols: list[str]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    c300, d2prev, _ = load_csi300()
    archetypes = [
        ("10cm_1B->2B", fm[fm["grp"] == "10cm_1B->2B"]),
        ("10cm_1B->2B_首阴反包", fm[(fm["grp"] == "10cm_1B->2B") & fm["d0_prev_zt"]]),
        ("10cm_2B->3B", fm[fm["grp"] == "10cm_2B->3B"]),
        ("10cm_3B->4B", fm[fm["grp"] == "10cm_3B->4B"]),
        ("10cm_4B+", fm[fm["grp"] == "10cm_4B+"]),
        ("20cm_1B", fm[fm["grp"] == "20cm_1B"]),
        ("20cm_2B+", fm[fm["grp"] == "20cm_2B+"]),
    ]
    buckets = [(col, bname, bfn) for col in f_cols for bname, bfn in _make_factor_buckets(fm, col)]
    rows: list[dict[str, Any]] = []
    for gname, gdf in archetypes:
        if gdf.empty:
            continue
        b_rows = _eval_g1_cell(gdf, "00_BASE", lambda d: pd.Series(True, index=d.index), {e: 0.0 for e in ("21-24", "25", "26_OOS", "25-26", "5Y")}, c300, d2prev, gname)
        b_dew = {r["epoch"]: float(r["dew_avg%"] or 0.0) for r in b_rows}
        for r in b_rows:
            r["factor"] = "BASE"
            r["dew_spread_pp"] = 0.0
            r["indep_sp_pp"] = round((r["indep_dew%"] or 0.0) - b_dew[r["epoch"]], 2) if np.isfinite(r["indep_dew%"]) else np.nan
            r["ex_top5_sp_pp"] = round((r["ex_top5_dew%"] or 0.0) - b_dew[r["epoch"]], 2) if np.isfinite(r["ex_top5_dew%"]) else np.nan
        rows.extend(b_rows)
        for col, bname, bfn in buckets:
            for r in _eval_g1_cell(gdf, bname, bfn, b_dew, c300, d2prev, gname):
                r["factor"] = col
                rows.append(r)

    res = pd.DataFrame(rows)
    hits: list[dict[str, Any]] = []
    piv = res[res["epoch"].isin(["21-24", "25-26", "26_OOS"])].pivot(
        index=["grp", "factor", "bucket"], columns="epoch", values=["n_raw", "dew_avg%", "dew_spread_pp", "indep_sp_pp", "ex_top5_sp_pp"]
    )
    for (g, f, b), row in piv.iterrows():
        if b == "00_BASE":
            continue
        s1, s2 = row[("dew_spread_pp", "21-24")], row[("dew_spread_pp", "25-26")]
        i1, i2 = row[("indep_sp_pp", "21-24")], row[("indep_sp_pp", "25-26")]
        x1, x2 = row[("ex_top5_sp_pp", "21-24")], row[("ex_top5_sp_pp", "25-26")]
        n1, n2 = row[("n_raw", "21-24")], row[("n_raw", "25-26")]
        if n1 >= 15 and n2 >= 15 and np.isfinite(s1) and np.isfinite(s2):
            pos = (s1 >= 0.30 and s2 >= 0.30 and i1 > 0 and i2 > 0 and x1 > 0 and x2 > 0)
            neg = (s1 <= -0.30 and s2 <= -0.30 and i1 < 0 and i2 < 0 and x1 < 0 and x2 < 0)
            if pos or neg:
                hits.append({"grp": g, "factor": f, "bucket": b, "dir": "POS" if pos else "REV",
                             "n_21_24": int(n1), "sp_21_24": round(float(s1), 2),
                             "n_25_26": int(n2), "sp_25_26": round(float(s2), 2),
                             "sp_26_oos": round(float(row[("dew_spread_pp", "26_OOS")]), 2)})
    return res, hits
