#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2d_is_table1_plus_table2_scan.py
Attach strictly PIT Table 1 (`stock_flow_chip_pit.parquet`, 62 stock-level cols at sig_date <= buy_date-1)
plus engineered cross-features (stock-vs-theme relative flow, chip lock, LHB, margin, fund, seal),
and scan ALL ~130 atomic features STRICTLY IN-SAMPLE (<= 2024-12-31) across all 8 strategies!
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
T1_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
IS_CUT = "2024-12-31"

T1_COLS = [
    "date", "code6", "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct",
    "float_mv_yi", "lock_top10_pct", "real_free_mcap_yi", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
    "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60", "turn_20d_mean", "amt_20d_mean",
    "is_zt", "is_yizi", "streak", "zt_cnt_20d", "zt_cnt_60d", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
    "lhb_listed", "lhb_inst_net_yi", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi",
    "lhb_lasa_buy_pct", "lhb_north_net_yi", "margin_elig", "rzye_yi", "rzmre_yi", "rzjme_yi", "rz_amt_share",
    "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    "fund_cnt", "fund_cnt_qoq", "fund_hold_pct_float", "top50_pm_cnt",
]


def attach_t1(pools: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    need_c6 = sorted({c for df in pools.values() for c in df["c6"].astype(str).str.zfill(6).unique()})
    tbl = pq.read_table(T1_PQ, columns=T1_COLS, filters=[("code6", "in", need_c6)])
    t1 = tbl.to_pandas().rename(columns={"date": "ml_sig_date", "code6": "c6"})
    for bcol in ["is_zt", "is_yizi", "lhb_listed", "margin_elig", "zdjk_active", "tox_90d"]:
        if bcol in t1.columns:
            t1[bcol] = t1[bcol].astype("float32")
    t1 = t1.drop_duplicates(["ml_sig_date", "c6"])
    t1_ren = {c: f"t1_{c}" for c in t1.columns if c not in ("ml_sig_date", "c6")}
    t1 = t1.rename(columns=t1_ren)

    out = {}
    for k, df in pools.items():
        m = df.merge(t1, on=["ml_sig_date", "c6"], how="left")
        # Cross-layer stock-vs-theme features (strictly PIT <= sig_date)
        m["cx_amt_share_in_theme"] = m["t1_amt_yi"] / np.maximum(m["bs_amt_sh"] * 1e4, 1.0)
        m["cx_stk_minus_theme_ret5"] = m["t1_ret_5d"] - m["bs_ex5"]
        m["cx_inst_plus_bcn"] = (m["t1_lhb_inst_net_yi"].fillna(0) >= 0.3).astype(float) + m["any_bcn08"].astype(float)
        m["cx_lasa_div_inst"] = m["t1_lhb_lasa_buy_pct"].fillna(0) - np.where(m["t1_lhb_inst_net_yi"].fillna(0) > 0, 20.0, 0.0)
        m["cx_rz_surge"] = m["t1_rzjme_yi"].fillna(0) / np.maximum(m["t1_amt_yi"].fillna(1.0), 0.1)
        out[k] = m
    return out


def scan_t1_cols(df: pd.DataFrame, cols: list[str], ret_col: str = "net_ret_030") -> list[dict[str, Any]]:
    sub = df[df[ret_col].notna()].copy()
    if len(sub) < 15:
        return []
    r = sub[ret_col].to_numpy(float)
    res = []
    for c in cols:
        if c not in sub.columns:
            continue
        x = pd.to_numeric(sub[c], errors="coerce").to_numpy(float)
        ok = np.isfinite(x)
        if ok.sum() < 15 or np.std(x[ok]) < 1e-12:
            continue
        xv, rv = x[ok], r[ok]
        rho, pval = spearmanr(xv, rv)
        uniq = np.unique(xv)
        if len(uniq) <= 2:
            hm, lm = xv == uniq.max(), xv == uniq.min()
            hl, ll = f"=={uniq.max():.0f}", f"=={uniq.min():.0f}"
        else:
            q33, q67 = np.quantile(xv, [0.333, 0.667])
            if q67 <= q33:
                med = np.median(xv)
                hm, lm = xv > med, xv <= med
                hl, ll = f">{med:.3g}", f"<={med:.3g}"
            else:
                hm, lm = xv >= q67, xv <= q33
                hl, ll = f">={q67:.3g}", f"<={q33:.3g}"
        if hm.sum() < 4 or lm.sum() < 4:
            continue
        rh, rl = rv[hm], rv[lm]
        res.append({
            "col": c, "n": int(len(rv)), "ic": round(float(rho), 4), "p": round(float(pval), 4),
            "hl": hl, "hn": int(len(rh)), "hwr": round(float((rh > 0).mean() * 100), 1), "hm": round(float(rh.mean() * 100), 2),
            "ll": ll, "ln": int(len(rl)), "lwr": round(float((rl > 0).mean() * 100), 1), "lm": round(float(rl.mean() * 100), 2),
            "diff": round(float((rh.mean() - rl.mean()) * 100), 2),
        })
    res.sort(key=lambda d: abs(d["ic"]), reverse=True)
    return res


def main() -> None:
    pools = pickle.load(open(CACHE_DIR / "rich_pools_full.pkl", "rb"))
    pools_t1 = attach_t1(pools)
    with open(CACHE_DIR / "rich_pools_full_t12.pkl", "wb") as f:
        pickle.dump(pools_t1, f, protocol=pickle.HIGHEST_PROTOCOL)

    # STRICTLY SLICE IS <= 2024-12-31 BEFORE SCANNING!
    is_p = {k: v[v["buy_date"] <= IS_CUT].copy().reset_index(drop=True) for k, v in pools_t1.items()}
    del pools, pools_t1
    scan_cols = [c for c in is_p["20cm"].columns if c.startswith(("t1_", "cx_"))]

    cohorts = [
        ("20cm_Elig_V231", is_p["20cm"][is_p["20cm"]["elig_v231"]], "net_ret_030"),
        ("20cm_Edge_74_79", is_p["20cm"][(is_p["20cm"]["sc_v23"] >= 74.0) & (is_p["20cm"]["sc_v23"] < is_p["20cm"]["thr_v231"])], "net_ret_030"),
        ("1to2_Elig_V20", is_p["1to2"][is_p["1to2"]["elig_v231"]], "net_ret_030"),
        ("1to2_Edge_270_304", is_p["1to2"][(~is_p["1to2"]["elig_v231"]) & (is_p["1to2"]["sc_v20"] >= 270.0)], "net_ret_030"),
        ("2to3_Elig_M2>=90", is_p["2to3"][is_p["2to3"]["elig_v231"]], "net_ret_030"),
        ("2to3_Edge_82_89", is_p["2to3"][(is_p["2to3"]["sc_m2"] >= 82.0) & (is_p["2to3"]["sc_m2"] < 90.0)], "net_ret_030"),
        ("3to4_Elig_M4>=90", is_p["3to4"][is_p["3to4"]["elig_v231"]], "net_ret_030"),
        ("high_v5_All", is_p["high_v5"], "net_ret_030"),
        ("pry_Elig", is_p["pry"][is_p["pry"]["elig_v231"]], "net_ret_030"),
        ("fangong_Union22", is_p["fangong"][is_p["fangong"]["in_union22"]], "ret_h5"),
    ]
    summary = {}
    for nm, cdf, rcol in cohorts:
        rows = scan_t1_cols(cdf, scan_cols, ret_col=rcol)
        summary[nm] = rows
        print(f"\n=== [IS Table 1+Cross] {nm} (n={len(cdf)}) Top 6 ===", flush=True)
        for d in rows[:6]:
            print(f"  {d['col']:24s} | IC={d['ic']:+.4f} (p={d['p']:.4f}) | HI({d['hl']:>7s},n={d['hn']:3d}): wr={d['hwr']:4.1f}% {d['hm']:+5.2f}% | LO({d['ll']:>7s},n={d['ln']:3d}): wr={d['lwr']:4.1f}% {d['lm']:+5.2f}% | diff={d['diff']:+6.2f}pp")
    (CACHE_DIR / "step2d_is_t1_scan.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
