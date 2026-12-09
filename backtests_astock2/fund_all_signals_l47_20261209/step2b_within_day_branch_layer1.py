#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_within_day_branch_layer1.py — Confounder-free within-(date, branch) & per-branch Layer 1 audit."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT_DIR = Path(__file__).resolve().parent
PQ_PATH = OUT_DIR / "cand_pool_f5a.parquet"
assert "yfinance" not in sys.modules, "D12 VIOLATION"


def add_within_day_branch_excess(df: pd.DataFrame) -> pd.DataFrame:
    """Compute within-(date, branch) demeaned returns so macro days / branch mix cannot confound."""
    out = df.copy()
    for rc in ("ret_t10", "ret_t15", "ret_l47"):
        grp_m = out.groupby(["date", "branch"])[rc].transform("mean")
        grp_n = out.groupby(["date", "branch"])[rc].transform("count")
        out[f"wdb_{rc}"] = np.where(grp_n >= 2, out[rc] - grp_m, np.nan)
    return out


def eval_wdb(df: pd.DataFrame, col: str, dim_id: str, split: str, univ: str, mode: str = "q5") -> list[dict[str, Any]]:
    sub = df[df[col].notna() & df["wdb_ret_t10"].notna()].copy()
    if len(sub) < 40:
        return []
    if mode == "q5":
        if sub[col].nunique() < 3:
            return []
        rk = sub[col].rank(method="first")
        nb = min(5, max(2, len(sub) // 25))
        sub["_b"] = pd.qcut(rk, nb, labels=[f"Q{i+1}" for i in range(nb)])
        order = [f"Q{i+1}" for i in range(nb)]
    elif mode == "pm_hold":
        sub["_b"] = np.where(sub[col] >= 2, "2+", np.where(sub[col] == 1, "1", "0"))
        order = ["0", "1", "2+"]
    elif mode == "bin01":
        sub["_b"] = np.where(sub[col] > 0.5, "1", "0")
        order = ["0", "1"]
    elif mode == "pm_nh":
        sub["_b"] = np.where(sub[col] >= 2, "2+", np.where(sub[col] == 1, "1", "0"))
        order = ["0", "1", "2+"]
    else:
        return []

    sp10 = float(spearmanr(sub[col], sub["wdb_ret_t10"]).statistic) if sub[col].nunique() >= 2 else np.nan
    s15 = sub[sub["wdb_ret_t15"].notna()]
    sp15 = float(spearmanr(s15[col], s15["wdb_ret_t15"]).statistic) if len(s15) >= 30 and s15[col].nunique() >= 2 else np.nan
    rows = []
    for k in order:
        g = sub[sub["_b"] == k]
        if len(g) == 0:
            continue
        # Daily-equal-weighted mean of within-(date, branch) excess return
        g_day10 = g.groupby("date")["wdb_ret_t10"].mean()
        g_day15 = g[g["wdb_ret_t15"].notna()].groupby("date")["wdb_ret_t15"].mean()
        g_dayl = g[g["wdb_ret_l47"].notna()].groupby("date")["wdb_ret_l47"].mean()
        rows.append({
            "dim": dim_id, "univ": univ, "split": split, "bin": k,
            "n_rows": int(len(g)), "n_days": int(len(g_day10)),
            "wdb10_row_pp": round(float(g["wdb_ret_t10"].mean() * 100.0), 2),
            "wdb10_day_pp": round(float(g_day10.mean() * 100.0), 2),
            "wdb15_day_pp": round(float(g_day15.mean() * 100.0), 2) if len(g_day15) else np.nan,
            "wdbl47_day_pp": round(float(g_dayl.mean() * 100.0), 2) if len(g_dayl) else np.nan,
            "raw10_pct": round(float(g["ret_t10"].mean() * 100.0), 2),
            "sp10": round(sp10, 4) if np.isfinite(sp10) else np.nan,
            "sp15": round(sp15, 4) if np.isfinite(sp15) else np.nan,
        })
    return rows


def main() -> None:
    df = pd.read_parquet(PQ_PATH)
    df = df[df["buy_ok"] & df["gap_ok"] & (~df["is_924"]) & (~df["rot_veto"])].copy()

    # Branch subsets inside PASS95 and ALL_ELIG
    specs_u = [
        ("PASS95_ALL", df[df["pass95"]]),
        ("PASS95_POL", df[df["pass95"] & (df["branch"] == "POL")]),
        ("PASS95_NP", df[df["pass95"] & (df["branch"] != "POL")]),
        ("SC85_NP", df[(df["sc0"] >= 85.0) & (df["branch"] != "POL")]),
        ("ELIG_SG_PB_US", df[df["branch"].isin(["SG", "PB", "US"])]),
        ("ELIG_POL", df[df["branch"] == "POL"]),
        ("ELIG_ROT", df[df["branch"] == "ROT"]),
    ]

    specs_f = [
        ("D01_fc_pct_mkt", "fc_cur_pct_mkt", "q5"),
        ("D01_fc_full_pct", "fc_full_pct_mkt", "q5"),
        ("D02_fc_yoy", "fc_yoy", "q5"),
        ("D02_fc_yoy_log", "fc_yoy_log", "q5"),
        ("D03_hp_pct_mkt", "hp_cur_pct_mkt", "q5"),
        ("D03_hp_yoy", "hp_yoy", "q5"),
        ("D04_mv_rfm_pct", "mv_rfm_cur_pct_mkt", "q5"),
        ("D04_mv_rfm_full", "mv_rfm_full", "q5"),
        ("D05_new_inst_raw", "new_inst_cur", "bin01"),
        ("D05_yoy_new", "yoy_new_cur", "bin01"),
        ("D06_pm_hold", "pm_hold", "pm_hold"),
        ("D07_pm_new", "pm_new", "pm_nh"),
        ("D08_pm_ha", "pm_ha", "bin01"),
        ("D08_pm_nh", "pm_nh", "pm_nh"),
        ("D09_pm_sum_w", "pm_sum_w", "q5"),
        ("D09_pm_max_w", "pm_max_w", "q5"),
        ("D10_pm_wchg_pp", "pm_wchg_pp", "q5"),
        ("D10_pm_wchg_net", "pm_wchg_net", "q5"),
        ("D11_em_chg_pct", "em_chg_pct", "q5"),
        ("D11_sh_yoy_log", "sh_yoy_log", "q5"),
    ]

    all_rows = []
    for unm, sub_u in specs_u:
        sub_u = add_within_day_branch_excess(sub_u)
        for sp_nm, sp_m in [
            ("DEV5Y", (sub_u["date"] >= "2021-01-04") & (sub_u["date"] <= "2025-12-31")),
            ("OOS26", (sub_u["date"] >= "2026-01-01") & (sub_u["date"] <= "2026-12-02")),
        ]:
            part = sub_u[sp_m]
            for dim_id, col, mode in specs_f:
                all_rows.extend(eval_wdb(part, col, dim_id, sp_nm, unm, mode))

    res = pd.DataFrame(all_rows)
    res.to_csv(OUT_DIR / "layer1_within_day_branch.csv", index=False)

    for unm in ["PASS95_ALL", "PASS95_POL", "SC85_NP", "ELIG_SG_PB_US", "ELIG_POL", "ELIG_ROT"]:
        print(f"\n=== WITHIN-(DATE,BRANCH) SUMMARY: {unm} ===")
        su = res[res["univ"] == unm]
        for dim_id, g in su.groupby("dim", sort=False):
            gd = g[g["split"] == "DEV5Y"]
            go = g[g["split"] == "OOS26"]
            if gd.empty:
                continue
            db, dt = gd.iloc[0], gd.iloc[-1]
            if not go.empty and len(go) >= 2:
                ob, ot = go.iloc[0], go.iloc[-1]
                o_s = f"OOS({ob['bin']}->{ot['bin']}): wdb10={ob['wdb10_day_pp']:+.2f}->{ot['wdb10_day_pp']:+.2f}pp (wdb15={ob['wdb15_day_pp']:+.2f}->{ot['wdb15_day_pp']:+.2f}, sp={ot['sp10']})"
            else:
                o_s = "OOS:small_N"
            print(f"  {dim_id:18s} | DEV({db['bin']}->{dt['bin']}, n={db['n_rows']}/{dt['n_rows']}): wdb10={db['wdb10_day_pp']:+.2f}->{dt['wdb10_day_pp']:+.2f}pp (wdb15={db['wdb15_day_pp']:+.2f}->{dt['wdb15_day_pp']:+.2f}, sp={dt['sp10']}) | {o_s}")


if __name__ == "__main__":
    main()
