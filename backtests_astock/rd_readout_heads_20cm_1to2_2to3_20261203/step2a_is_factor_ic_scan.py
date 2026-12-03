#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2a_is_factor_ic_scan.py
STRICTLY IN-SAMPLE (<= 2024-12-31 ONLY) fine-grained atomic factor scan
across ALL 8 strategies (both eligible pools AND near-threshold edge pools).
Zero 2025-2026 data is touched!
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
IS_CUT = "2024-12-31"

ATOM_COLS = [
    "dual_t4", "dual_t4_nb", "dual_t2", "sw2_t4", "sw2_t4_nb", "sw2_t2",
    "bs_t4", "bs_t4_nb", "bs_t2", "bs_rk_t4", "bs_rk_nb",
    "any_q1", "any_q2", "any_q12", "any_q3", "any_q4", "all_q3", "bs_is_q12", "bs_is_q4",
    "any_brk", "bs_brk", "bs_nb_brk", "sw2_brk",
    "any_bcn08", "any_bcn05", "bs_bcn08", "sw2_bcn08",
    "bs_sp", "bs_nb_sp", "max_sp", "bs_cw", "max_cw", "bs_diff",
    "bs_amt_sh1", "bs_amt_sh2", "bs_amt_surge", "bs_amt_sh",
    "bs_sp_1d", "bs_sp_2d", "bs_rel_sp_2d",
    "bs_big_up", "bs_big_net", "bs_big_up2d", "max_big_up2d",
    "bs_zt1", "bs_zt2", "bs_el20_2d", "bs_early_r2", "bs_consec2",
    "bs_lhb_cnt", "bs_lhb_net", "bs_rel1", "bs_rel2", "bs_ex5", "bs_ex10",
    "bs_rot_vel", "bs_rk_rot", "bs_rk_amt2",
    "bs_news7", "bs_flash1", "bs_ir_z", "bs_reg5", "bs_us_dec",
    "bs_oth_top1_r1", "bs_oth_zt_sh", "bs_oth_yz_sh", "bs_ext_yz_sh", "bs_ext_yz_cnt",
    "sw2_sp", "sw2_amt_sh2", "sw2_big_up2d", "sw2_oth_yz_sh",
    "mkt_rot_intensity", "mkt_top1_t4", "mkt_top3_t4", "mkt_n_brk", "mkt_n_q1", "mkt_ext_yizi_cnt",
]


def scan_cohort(df: pd.DataFrame, ret_col: str, label: str) -> list[dict[str, Any]]:
    sub = df[df[ret_col].notna()].copy()
    if len(sub) < 12:
        return []
    r = sub[ret_col].to_numpy(float)
    out = []
    for c in ATOM_COLS:
        if c not in sub.columns:
            continue
        x = pd.to_numeric(sub[c], errors="coerce").to_numpy(float)
        ok = np.isfinite(x)
        if ok.sum() < 12 or np.std(x[ok]) < 1e-12:
            continue
        xv, rv = x[ok], r[ok]
        rho, pval = spearmanr(xv, rv)
        uniq = np.unique(xv)
        if len(uniq) <= 2:
            hi_m = xv == uniq.max()
            lo_m = xv == uniq.min()
            hi_lbl, lo_lbl = f"=={uniq.max():.0f}", f"=={uniq.min():.0f}"
        else:
            q33, q67 = np.quantile(xv, [0.333, 0.667])
            if q67 <= q33:
                med = np.median(xv)
                hi_m = xv > med
                lo_m = xv <= med
                hi_lbl, lo_lbl = f">{med:.3g}", f"<={med:.3g}"
            else:
                hi_m = xv >= q67
                lo_m = xv <= q33
                hi_lbl, lo_lbl = f">={q67:.3g}", f"<={q33:.3g}"
        if hi_m.sum() < 3 or lo_m.sum() < 3:
            continue
        rh, rl = rv[hi_m], rv[lo_m]
        out.append({
            "cohort": label, "col": c, "n": int(len(rv)),
            "ic": round(float(rho), 4), "p": round(float(pval), 4),
            "hi_lbl": hi_lbl, "hi_n": int(len(rh)), "hi_wr": round(float((rh > 0).mean() * 100), 1), "hi_mean": round(float(rh.mean() * 100), 2),
            "lo_lbl": lo_lbl, "lo_n": int(len(rl)), "lo_wr": round(float((rl > 0).mean() * 100), 1), "lo_mean": round(float(rl.mean() * 100), 2),
            "spread_pp": round(float((rh.mean() - rl.mean()) * 100), 2),
            "hi_nuke": round(float((rh <= -0.05).mean() * 100), 1), "lo_nuke": round(float((rl <= -0.05).mean() * 100), 1),
        })
    out.sort(key=lambda d: abs(d["ic"]), reverse=True)
    return out


def main() -> None:
    pools = pickle.load(open(CACHE_DIR / "rich_pools_full.pkl", "rb"))
    # STRICTLY SLICE <= 2024-12-31 IMMEDIATELY!
    is_pools = {k: v[v["buy_date"] <= IS_CUT].copy().reset_index(drop=True) for k, v in pools.items()}
    del pools

    cohorts: list[tuple[str, pd.DataFrame, str]] = [
        ("20cm_Elig_V231", is_pools["20cm"][is_pools["20cm"]["elig_v231"]], "net_ret_030"),
        ("20cm_Base80", is_pools["20cm"][is_pools["20cm"]["sc_v23"] >= is_pools["20cm"]["thr_v231"]], "net_ret_030"),
        ("20cm_Edge_74_79", is_pools["20cm"][(is_pools["20cm"]["sc_v23"] >= 74.0) & (is_pools["20cm"]["sc_v23"] < is_pools["20cm"]["thr_v231"])], "net_ret_030"),
        ("20cm_All_ge74", is_pools["20cm"][is_pools["20cm"]["sc_v23"] >= 74.0], "net_ret_030"),

        ("1to2_Elig_V20", is_pools["1to2"][is_pools["1to2"]["elig_v231"]], "net_ret_030"),
        ("1to2_Edge_270_304", is_pools["1to2"][(~is_pools["1to2"]["elig_v231"]) & (is_pools["1to2"]["sc_v20"] >= 270.0)], "net_ret_030"),
        ("1to2_All_ge270", is_pools["1to2"][is_pools["1to2"]["sc_v20"] >= 270.0], "net_ret_030"),

        ("2to3_Elig_M2>=90", is_pools["2to3"][is_pools["2to3"]["elig_v231"]], "net_ret_030"),
        ("2to3_Edge_82_89", is_pools["2to3"][(is_pools["2to3"]["sc_m2"] >= 82.0) & (is_pools["2to3"]["sc_m2"] < 90.0)], "net_ret_030"),
        ("2to3_All_ge82", is_pools["2to3"][is_pools["2to3"]["sc_m2"] >= 82.0], "net_ret_030"),

        ("3to4_Elig_M4>=90", is_pools["3to4"][is_pools["3to4"]["elig_v231"]], "net_ret_030"),
        ("3to4_Edge_80_89", is_pools["3to4"][is_pools["3to4"]["m4_mask"] & (is_pools["3to4"]["sc_m4"] >= 80.0) & (is_pools["3to4"]["sc_m4"] < 90.0)], "net_ret_030"),

        ("high_Elig", is_pools["high"][is_pools["high"]["elig_v231"]], "net_ret_030"),
        ("high_v5_All", is_pools["high_v5"], "net_ret_030"),

        ("pry_Elig", is_pools["pry"][is_pools["pry"]["elig_v231"]], "net_ret_030"),
        ("pry_Mask_ge145", is_pools["pry"][is_pools["pry"]["m1_mask"] & (is_pools["pry"]["sc_m1"] >= 145.0)], "net_ret_030"),

        ("4to5_Wide_ge105", is_pools["4to5_wide"][is_pools["4to5_wide"]["sc_v20_45"] >= 105.0], "net_ret_030"),
        ("fangong_Union22", is_pools["fangong"][is_pools["fangong"]["in_union22"]], "ret_h5"),
    ]

    all_res = {}
    for cname, cdf, rcol in cohorts:
        rows = scan_cohort(cdf, rcol, cname)
        all_res[cname] = rows
        print(f"\n=== {cname} (n={len(cdf)}, IS ONLY <=2024-12-31) Top 8 Atomic Factors ===", flush=True)
        for d in rows[:8]:
            print(f"  {d['col']:18s} | IC={d['ic']:+.4f} (p={d['p']:.4f}) | HI({d['hi_lbl']:>7s},n={d['hi_n']:3d}): wr={d['hi_wr']:4.1f}% mean={d['hi_mean']:+5.2f}% nk={d['hi_nuke']:4.1f}% | LO({d['lo_lbl']:>7s},n={d['lo_n']:3d}): wr={d['lo_wr']:4.1f}% mean={d['lo_mean']:+5.2f}% nk={d['lo_nuke']:4.1f}% | diff={d['spread_pp']:+6.2f}pp")

    (CACHE_DIR / "step2a_is_factor_scan.json").write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
