#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_layer1_volume_scan_all11.py — Exhaustive Layer 1 PIT scan of 4 volume classes across all 11 strategies."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True
OUT_DIR = Path(__file__).resolve().parent


def _spearman(x: pd.Series, y: pd.Series) -> tuple[float, int]:
    m = x.notna() & y.notna()
    n = int(m.sum())
    if n < 5 or x[m].nunique() < 3:
        return np.nan, n
    return float(x[m].rank().corr(y[m].rank())), n


def _split_stats(sub: pd.DataFrame, mask: pd.Series) -> dict:
    m = mask.notna()
    sub = sub[m]; sv = mask[m].astype(bool)
    g1, g0 = sub[sv], sub[~sv]
    n1, n0 = len(g1), len(g0)
    a1 = float(g1["ret_30"].mean() * 100.0) if n1 else np.nan
    a0 = float(g0["ret_30"].mean() * 100.0) if n0 else np.nan
    w1 = float((g1["ret_30"] > 0).mean() * 100.0) if n1 else np.nan
    w0 = float((g0["ret_30"] > 0).mean() * 100.0) if n0 else np.nan
    p_wins, p_n, p_diff = 0, 0, []
    if n1 >= 2 and n0 >= 2:
        for _, gd in sub.assign(_sv=sv.values).groupby("buy_date", sort=False):
            m1 = gd["_sv"].values
            if m1.any() and (~m1).any():
                d = float(gd.loc[m1, "ret_30"].mean() - gd.loc[~m1, "ret_30"].mean()) * 100.0
                p_diff.append(d); p_n += 1
                if d > 0: p_wins += 1
    return {
        "n1": n1, "n0": n0, "a1": a1, "a0": a0, "sp": (a1 - a0) if (n1 and n0) else np.nan,
        "w1": w1, "w0": w0, "pn": p_n, "pwr": round(p_wins / p_n * 100, 1) if p_n else np.nan,
        "pdiff": round(float(np.mean(p_diff)), 2) if p_n else np.nan,
    }


def build_binary_cuts(df: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    cuts: dict[str, tuple[str, pd.Series]] = {}
    # Class A: 量本身 (amt_yi & amt_mkt_bps)
    for thr in (1.5, 2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0):
        cuts[f"A_amt_lt_{thr:g}"] = ("A", df["amt_yi"] < thr)
        cuts[f"A_amt_ge_{thr:g}"] = ("A", df["amt_yi"] >= thr)
    for thr in (3.0, 5.0, 10.0, 20.0):
        cuts[f"A_bps_ge_{thr:g}"] = ("A", df["amt_mkt_bps"] >= thr)
    # Class B: 量与市值比例 (real_turn vs turn_pct)
    for thr in (15, 20, 25, 30, 35, 40, 50, 60, 70):
        cuts[f"B_rturn_ge_{thr}"] = ("B_real", pd.Series(np.where(df["real_turn"].notna(), df["real_turn"] >= thr, np.nan), index=df.index))
    for thr in (8, 10, 15, 20, 25, 30, 35):
        cuts[f"B_nturn_ge_{thr}"] = ("B_nom", df["turn_pct"] >= thr)
    # Class C: 量与近期平均量比例 (20d, 5d_ex, 1d)
    for thr in (0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0):
        cuts[f"C_r20_ge_{thr:g}"] = ("C_20d", df["amt_ratio_20d"] >= thr)
        cuts[f"C_r5ex_ge_{thr:g}"] = ("C_5dex", df["amt_ratio_5d_ex"] >= thr)
    for thr in (0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0):
        cuts[f"C_r1d_ge_{thr:g}"] = ("C_1d", df["amt_ratio_1d"] >= thr)
    return cuts


def scan_buckets(df: pd.DataFrame) -> pd.DataFrame:
    bucket_defs = [
        ("A_amt_yi", "amt_yi", [0, 2, 5, 10, 20, 1e9], ["<2亿", "2-5亿", "5-10亿", "10-20亿", ">=20亿"]),
        ("B_real_turn", "real_turn", [0, 15, 25, 40, 60, 1e9], ["<15%", "15-25%", "25-40%", "40-60%", ">=60%"]),
        ("B_turn_pct", "turn_pct", [0, 8, 15, 25, 35, 1e9], ["<8%", "8-15%", "15-25%", "25-35%", ">=35%"]),
        ("C_ratio_20d", "amt_ratio_20d", [0, 0.8, 1.5, 3.0, 5.0, 1e9], ["<0.8x", "0.8-1.5x", "1.5-3x", "3-5x", ">=5x"]),
        ("C_ratio_5d_ex", "amt_ratio_5d_ex", [0, 0.8, 1.5, 2.5, 4.0, 1e9], ["<0.8x", "0.8-1.5x", "1.5-2.5x", "2.5-4x", ">=4x"]),
        ("C_ratio_1d", "amt_ratio_1d", [0, 0.6, 1.0, 1.5, 2.5, 1e9], ["<0.6x缩", "0.6-1x", "1-1.5x", "1.5-2.5x", ">=2.5x爆"]),
    ]
    rows = []
    strats = ["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_fangong",
              "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_5ban", "s_duli_20cm"]
    for st in strats:
        gp = df[(df["strategy"] == st) & df["is_pass"]].copy()
        for per, m_per in [("IS_2025", gp["buy_date"].str[:4] == "2025"),
                           ("DEV_21_25", gp["buy_date"] < "2026-01-01"),
                           ("OOS_2026", gp["buy_date"] >= "2026-01-01")]:
            sub = gp[m_per].copy()
            if len(sub) < 3:
                continue
            for fnm, col, bins, lbs in bucket_defs:
                s = pd.cut(sub[col], bins=bins, labels=lbs, right=False)
                for lb in lbs:
                    g = sub[s == lb]
                    if len(g) == 0:
                        continue
                    rows.append({
                        "strategy": st, "period": per, "factor": fnm, "bucket": lb,
                        "n": len(g), "avg_ret30": round(float(g["ret_30"].mean() * 100), 2),
                        "med_ret30": round(float(g["ret_30"].median() * 100), 2),
                        "wr": round(float((g["ret_30"] > 0).mean() * 100), 1),
                    })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "layer1_volume_buckets_all11.csv", index=False)
    return out


def horserace_real_vs_nom(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    strats = ["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_fangong",
              "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_5ban", "s_duli_20cm"]
    cols = ["amt_yi", "amt_mkt_bps", "real_turn", "turn_pct", "amt_ratio_20d", "amt_ratio_5d_ex", "amt_ratio_1d"]
    for st in strats:
        gp = df[(df["strategy"] == st) & df["is_pass"]].copy()
        for col in cols:
            r25, n25 = _spearman(gp.loc[gp["buy_date"].str[:4] == "2025", col], gp.loc[gp["buy_date"].str[:4] == "2025", "ret_30"])
            rdv, ndv = _spearman(gp.loc[gp["buy_date"] < "2026-01-01", col], gp.loc[gp["buy_date"] < "2026-01-01", "ret_30"])
            r26, n26 = _spearman(gp.loc[gp["buy_date"] >= "2026-01-01", col], gp.loc[gp["buy_date"] >= "2026-01-01", "ret_30"])
            ral, nal = _spearman(gp[col], gp["ret_30"])
            rows.append({
                "strategy": st, "factor": col,
                "ic_2025": round(r25, 4) if pd.notna(r25) else np.nan, "n25": n25,
                "ic_dev21_25": round(rdv, 4) if pd.notna(rdv) else np.nan, "ndev": ndv,
                "ic_2026": round(r26, 4) if pd.notna(r26) else np.nan, "n26": n26,
                "ic_all": round(ral, 4) if pd.notna(ral) else np.nan, "nall": nal,
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "layer1_real_vs_nominal_turn_horserace.csv", index=False)
    return out


def scan_fangong_within_wave(df: pd.DataFrame) -> None:
    fg = df[(df["strategy"] == "s_fangong") & df["is_pass"]].copy()
    cols = ["amt_yi", "real_turn", "turn_pct", "amt_ratio_20d", "amt_ratio_5d_ex", "amt_ratio_1d"]
    rows = []
    for col in cols:
        ics_dev, ics_26, ics_25 = [], [], []
        for bd, g in fg.groupby("buy_date", sort=True):
            r, n = _spearman(g[col], g["ret_30"])
            if pd.isna(r): continue
            if bd < "2026-01-01": ics_dev.append(r)
            if bd.startswith("2025"): ics_25.append(r)
            if bd >= "2026-01-01": ics_26.append(r)
        rows.append({
            "factor": col,
            "mean_ic_dev": round(float(np.mean(ics_dev)), 4) if ics_dev else np.nan, "waves_dev": len(ics_dev),
            "mean_ic_2025": round(float(np.mean(ics_25)), 4) if ics_25 else np.nan, "waves_25": len(ics_25),
            "mean_ic_2026": round(float(np.mean(ics_26)), 4) if ics_26 else np.nan, "waves_26": len(ics_26),
        })
    pd.DataFrame(rows).to_csv(OUT_DIR / "layer1_fangong_within_wave_ic.csv", index=False)


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "unified_all11_volume_pit.parquet")
    scan_buckets(df)
    hr = horserace_real_vs_nom(df)
    scan_fangong_within_wave(df)

    cuts = build_binary_cuts(df)
    rows = []
    strats = ["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_fangong",
              "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_5ban", "s_duli_20cm"]
    for st in strats:
        gp = df[(df["strategy"] == st) & df["is_pass"]].copy()
        is_t0 = st in ("s_5ban", "s_duli_20cm")
        for cid, (cls_tag, mask_all) in cuts.items():
            s = mask_all.loc[gp.index]
            if is_t0:
                s26 = _split_stats(gp, s)
                rows.append({
                    "strategy": st, "cut": cid, "cls": cls_tag,
                    "n25_1": 0, "n25_0": 0, "sp25": np.nan, "wr25_1": np.nan, "wr25_0": np.nan,
                    "ndev_1": 0, "ndev_0": 0, "sp_dev": np.nan,
                    "n26_1": s26["n1"], "n26_0": s26["n0"], "sp26": round(s26["sp"], 2) if pd.notna(s26["sp"]) else np.nan,
                    "wr26_1": round(s26["w1"], 1) if pd.notna(s26["w1"]) else np.nan, "wr26_0": round(s26["w0"], 1) if pd.notna(s26["w0"]) else np.nan,
                    "pn": s26["pn"], "pwr": s26["pwr"], "pdiff": s26["pdiff"],
                    "same_25_26": False, "same_dev_26": False,
                })
                continue
            s25 = _split_stats(gp[gp["buy_date"].str[:4] == "2025"], s[gp["buy_date"].str[:4] == "2025"])
            sdv = _split_stats(gp[gp["buy_date"] < "2026-01-01"], s[gp["buy_date"] < "2026-01-01"])
            s26 = _split_stats(gp[gp["buy_date"] >= "2026-01-01"], s[gp["buy_date"] >= "2026-01-01"])
            sa = _split_stats(gp, s)
            same25 = pd.notna(s25["sp"]) and pd.notna(s26["sp"]) and (s25["sp"] * s26["sp"] > 0)
            samedv = pd.notna(sdv["sp"]) and pd.notna(s26["sp"]) and (sdv["sp"] * s26["sp"] > 0)
            rows.append({
                "strategy": st, "cut": cid, "cls": cls_tag,
                "n25_1": s25["n1"], "n25_0": s25["n0"], "sp25": round(s25["sp"], 2) if pd.notna(s25["sp"]) else np.nan,
                "wr25_1": round(s25["w1"], 1) if pd.notna(s25["w1"]) else np.nan, "wr25_0": round(s25["w0"], 1) if pd.notna(s25["w0"]) else np.nan,
                "ndev_1": sdv["n1"], "ndev_0": sdv["n0"], "sp_dev": round(sdv["sp"], 2) if pd.notna(sdv["sp"]) else np.nan,
                "n26_1": s26["n1"], "n26_0": s26["n0"], "sp26": round(s26["sp"], 2) if pd.notna(s26["sp"]) else np.nan,
                "wr26_1": round(s26["w1"], 1) if pd.notna(s26["w1"]) else np.nan, "wr26_0": round(s26["w0"], 1) if pd.notna(s26["w0"]) else np.nan,
                "pn": sa["pn"], "pwr": sa["pwr"], "pdiff": sa["pdiff"],
                "same_25_26": same25, "same_dev_26": samedv,
            })
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "layer1_volume_binary_scan_all11.csv", index=False)
    print(f"Saved Layer 1 CSVs ({len(res)} binary rows). Dual-period hits (|sp25|>=2 & |sp26|>=2 & same_25_26 & min_N>=3):")
    hits = res[res["same_25_26"] & (res["n25_1"] >= 3) & (res["n25_0"] >= 3) & (res["n26_1"] >= 3) & (res["n26_0"] >= 3) & (res["sp25"].abs() >= 2.0) & (res["sp26"].abs() >= 2.0)].copy()
    hits["comb"] = hits["sp25"].abs() + hits["sp26"].abs()
    for st, g in hits.groupby("strategy", sort=False):
        print(f"\n[{st}]")
        for r in g.sort_values("comb", ascending=False).head(6).itertuples(index=False):
            print(f"  {r.cut:18s} | 25({r.n25_1:3d}/{r.n25_0:3d})={r.sp25:+6.2f}pp WR({r.wr25_1}/{r.wr25_0}) | DEV={r.sp_dev:+6.2f}pp | 26({r.n26_1:3d}/{r.n26_0:3d})={r.sp26:+6.2f}pp WR({r.wr26_1}/{r.wr26_0}) | same_dev_26={r.same_dev_26}")
    print("\n[Tier-0 2026-07+ (|sp26|>=3 & min_N>=3)]:")
    t0h = res[res["strategy"].isin(["s_5ban", "s_duli_20cm"]) & (res["n26_1"] >= 3) & (res["n26_0"] >= 3) & (res["sp26"].abs() >= 3.0)]
    for r in t0h.sort_values(["strategy", "sp26"], ascending=[True, False]).itertuples(index=False):
        print(f"  {r.strategy:12s} {r.cut:18s} | 26({r.n26_1:2d}/{r.n26_0:2d})={r.sp26:+6.2f}pp WR({r.wr26_1}/{r.wr26_0})")


if __name__ == "__main__":
    main()
