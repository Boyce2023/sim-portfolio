#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_l1_into_l4_merge.py — Strict DEV/OOS & perturbation audit of merging L1 factors/window into L4 V1.1."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
W8 = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w8_factor_prune_20cm/_cache"
ADAILY_PQ = SIM / "data/a_daily_pit_2020_2026.parquet"


def calc_days_since_peak_60d_pit(df: pd.DataFrame) -> pd.Series:
    """Exact PIT days_since_peak_60d as of sig_date (no future leak) via astock_pit_loader (includes delisted)."""
    if str(SIM / "scripts") not in sys.path:
        sys.path.insert(0, str(SIM / "scripts"))
    import astock_pit_loader as apl
    codes = sorted(df["code6"].astype(str).str.zfill(6).unique().tolist())
    adf = apl.load_adaily_pit(
        start_date="2020-08-01", end_date="2026-12-18",
        include_delisted=True, validate=False, as_pandas=False,
    )
    cols = adf.columns
    ccol = "ticker" if "ticker" in cols else ("code6" if "code6" in cols else "code")
    dcol = "date" if "date" in cols else "trade_date"
    hcol = "high" if "high" in cols else "high_adj"
    adj_col = "qfq_factor" if "qfq_factor" in cols else ("adj_factor" if "adj_factor" in cols else None)
    adf = (
        adf.with_columns(
            pl.col(ccol).cast(pl.String).str.slice(0, 6).alias("_c6"),
            pl.col(dcol).cast(pl.String).str.slice(0, 10).alias("_dt"),
        )
        .filter(pl.col("_c6").is_in(codes))
        .select(["_c6", "_dt", hcol] + ([adj_col] if adj_col else []))
        .to_pandas()
    )
    if adj_col:
        adf["_h"] = adf[hcol].astype(float) * adf[adj_col].astype(float)
    else:
        adf["_h"] = adf[hcol].astype(float)
    adf = adf.sort_values(["_c6", "_dt"])
    by_c = {c: (g["_dt"].to_numpy(), g["_h"].to_numpy(float)) for c, g in adf.groupby("_c6")}
    out = []
    for r in df.itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        sdt = str(r.sig_date)[:10]
        if c6 not in by_c:
            out.append(np.nan)
            continue
        dts, hs = by_c[c6]
        idx = int(np.searchsorted(dts, sdt, side="right")) - 1
        if idx < 1:
            out.append(np.nan)
            continue
        lo = max(0, idx - 59)
        w = hs[lo : idx + 1]
        # rightmost peak
        pk_rel = int(len(w) - 1 - np.argmax(w[::-1]))
        out.append(float((len(w) - 1) - pk_rel))
    return pd.Series(out, index=df.index)


def eval_split(d: pd.DataFrame, mask: pd.Series, label: str, rcol: str = "net_ret_120") -> dict:
    sub = d[mask].copy()
    sub["buy_date"] = sub["buy_date"].astype(str).str[:10]
    res = {"label": label}
    for wn, cond in [
        ("ALL5Y", sub["buy_date"] >= "2021-11-16"),
        ("DEV", (sub["buy_date"] >= "2021-11-16") & (sub["buy_date"] <= "2024-12-31")),
        ("OOS", sub["buy_date"] >= "2025-01-01"),
        ("2026", sub["buy_date"] >= "2026-01-01"),
    ]:
        g = sub[cond]
        if g.empty:
            res[wn] = (0, 0.0, 0.0, 0.0)
            continue
        rv = g[rcol].to_numpy(float)
        # daily equal-weight avg
        dew = g.groupby("buy_date")[rcol].mean().to_numpy(float)
        wr = float((rv > 0).mean() * 100)
        avg = float(rv.mean() * 100)
        dew_nav = float(np.prod(1.0 + dew))
        res[wn] = (len(rv), round(wr, 1), round(avg, 2), round(dew_nav, 2))
    return res


def fmt_row(res: dict) -> str:
    parts = [f"{res['label']:26s}"]
    for wn in ("ALL5Y", "DEV", "OOS", "2026"):
        n, wr, avg, nav = res[wn]
        parts.append(f"{wn}:n={n:3d} wr={wr:4.1f}% avg={avg:+5.2f}% nav={nav:6.2f}x")
    return " | ".join(parts)


def main() -> None:
    l4 = pd.read_parquet(W8 / "l4_5y_pool.parquet")
    l1 = pd.read_parquet(W8 / "l1_5y_pool.parquet")
    l4["buy_date"] = l4["buy_date"].astype(str).str[:10]
    l1["buy_date"] = l1["buy_date"].astype(str).str[:10]
    l4["code6"] = l4["code6"].astype(str).str.zfill(6)
    l1["code6"] = l1["code6"].astype(str).str.zfill(6)
    l4["key"] = l4["buy_date"] + "_" + l4["code6"]
    l1["key"] = l1["buy_date"] + "_" + l1["code6"]

    m = l4.merge(l1[["key", "k_mon_pts", "d_p2_siph", "yz09", "score_l1", "score"]].rename(columns={"score": "l1_score"}), on="key", how="left")
    m["dsp60"] = calc_days_since_peak_60d_pit(m)
    m = m[(m["buy_date"] >= "2021-11-16") & (m["gates_active"].astype(bool))].copy()
    print(f"L4 active-gates 5Y pool: n={len(m)}, dsp60_notna={int(m['dsp60'].notna().sum())}")

    # Baseline L4 (score >= 70)
    base_mask = m["score"] >= 70.0
    print("\n=== [B1-B3] MERGE L1 FACTORS INTO L4 V1.1 (TWO-SIDED SYMMETRIC CHECK ON ALL ACTIVE-GATE CANDS) ===")
    print(fmt_row(eval_split(m, base_mask, "L4_BASE (thr>=70)")))

    tests = [
        ("B1 +0.5*k_mon_pts", m["score"] + 0.5 * m["k_mon_pts"].fillna(0.0)),
        ("B1 +1.0*k_mon_pts", m["score"] + 1.0 * m["k_mon_pts"].fillna(0.0)),
        ("B1 +1.5*k_mon_pts", m["score"] + 1.5 * m["k_mon_pts"].fillna(0.0)),
        ("B2 +0.5*d_p2_siph", m["score"] + 0.5 * m["d_p2_siph"].fillna(0.0)),
        ("B2 +1.0*d_p2_siph", m["score"] + 1.0 * m["d_p2_siph"].fillna(0.0)),
        ("B2 +1.5*d_p2_siph", m["score"] + 1.5 * m["d_p2_siph"].fillna(0.0)),
        ("B3 OH3 dsp60>20 -2", m["score"] - 2.0 * (m["dsp60"] > 20).astype(float)),
        ("B3 OH3 dsp60>20 -4", m["score"] - 4.0 * (m["dsp60"] > 20).astype(float)),
        ("B3 OH3 dsp60>20 -6", m["score"] - 6.0 * (m["dsp60"] > 20).astype(float)),
        ("B1+B2 (1.0*k+1.0*siph)", m["score"] + m["k_mon_pts"].fillna(0.0) + m["d_p2_siph"].fillna(0.0)),
        ("B1+B2+B3(1k+1s-4oh3)", m["score"] + m["k_mon_pts"].fillna(0.0) + m["d_p2_siph"].fillna(0.0) - 4.0 * (m["dsp60"] > 20).astype(float)),
    ]
    for lbl, new_sc in tests:
        nm = new_sc >= 70.0
        print(fmt_row(eval_split(m, nm, lbl)))
        prom = m[(~base_mask) & nm]
        drop = m[base_mask & (~nm)]
        def _s(df_sub):
            if df_sub.empty:
                return "n=0"
            d_dev = df_sub[df_sub["buy_date"] <= "2024-12-31"]["net_ret_120"]
            d_oos = df_sub[df_sub["buy_date"] >= "2025-01-01"]["net_ret_120"]
            return (
                f"n={len(df_sub)}(DEV:{len(d_dev)}/{(d_dev.mean()*100 if len(d_dev) else 0):+.2f}% "
                f"OOS:{len(d_oos)}/{(d_oos.mean()*100 if len(d_oos) else 0):+.2f}%)"
            )
        print(f"    -> PROMOTED: {_s(prom)} | DROPPED: {_s(drop)}")

    # B4: Shallow open extension analysis on L1 pool (open_ret in (-3%, 0%], with vs without margin_elig, L1 score >= 70)
    print("\n=== [B4] SHALLOW OPEN (-3%, 0%] & NON-MARGIN BUCKETS (DOES EXPANDING L4 WINDOW WORK?) ===")
    l1_5y = l1[(l1["buy_date"] >= "2021-11-16") & (l1["gates_active"].astype(bool)) & (l1["elig_a"].astype(bool))].copy()
    l1_5y["dsp60"] = calc_days_since_peak_60d_pit(l1_5y)
    l1_5y["s62_l1_sc"] = l1_5y["score"] - 4.0 * (l1_5y["dsp60"] > 20).astype(float)
    for lbl, cond in [
        ("L1_S62 ALL (sc>=70)", l1_5y["s62_l1_sc"] >= 70.0),
        ("L1_S62 deep[-10,-3]&Mrg", (l1_5y["s62_l1_sc"] >= 70.0) & (l1_5y["open_ret"] >= -0.10) & (l1_5y["open_ret"] <= -0.03) & l1_5y["margin_elig"].astype(bool)),
        ("L1_S62 deep[-10,-3]&NoM", (l1_5y["s62_l1_sc"] >= 70.0) & (l1_5y["open_ret"] >= -0.10) & (l1_5y["open_ret"] <= -0.03) & (~l1_5y["margin_elig"].astype(bool))),
        ("L1_S62 shal(-3,0]&Mrg", (l1_5y["s62_l1_sc"] >= 70.0) & (l1_5y["open_ret"] > -0.03) & (l1_5y["open_ret"] <= 0.0) & l1_5y["margin_elig"].astype(bool)),
        ("L1_S62 shal(-3,0]&NoM", (l1_5y["s62_l1_sc"] >= 70.0) & (l1_5y["open_ret"] > -0.03) & (l1_5y["open_ret"] <= 0.0) & (~l1_5y["margin_elig"].astype(bool))),
        ("L1_S62 pos(>0%)", (l1_5y["s62_l1_sc"] >= 70.0) & (l1_5y["open_ret"] > 0.0)),
    ]:
        print(fmt_row(eval_split(l1_5y, cond, lbl)))


if __name__ == "__main__":
    main()
