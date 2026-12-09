#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0b_layer1_per_branch.py — Cross-sectional per-branch Layer-1 audit of 5 attention factors."""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
PQ_PATH = OUT_DIR / "cand_attention_f5a.parquet"
assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _stats(g: pd.DataFrame) -> dict[str, float | int]:
    gl = g[g["ret_l47"].notna()]
    g10 = g[g["ret_t10"].notna()]
    if len(gl) == 0:
        return {"n": 0, "l47": np.nan, "ex300": np.nan, "wr": np.nan, "t10": np.nan}
    return {
        "n": int(len(gl)),
        "l47": round(float(gl["ret_l47"].mean() * 100.0), 2),
        "ex300": round(float(gl["ex300_l47"].mean() * 100.0), 2),
        "wr": round(float((gl["ret_l47"] > 0).mean() * 100.0), 1),
        "t10": round(float(g10["ret_t10"].mean() * 100.0), 2) if len(g10) else np.nan,
    }


def main() -> None:
    df = pd.read_parquet(PQ_PATH)
    clean = df[df["buy_ok"] & df["gap_ok"] & (~df["is_924"]) & (~df["rot_veto"])].copy()

    factors = [
        ("A_zsxq_hot7_c5", lambda d: (d["gap_any"] <= 7) & (d["cnt30_any"] >= 5), "2025-05-15"),
        ("A_zsxq_silent", lambda d: (d["gap_any"] > 14) | (d["cnt30_any"] < 3), "2025-05-15"),
        ("A_zsxq_foc30", lambda d: d["gap_foc"] <= 30, "2025-05-15"),
        ("B_lhb60_ge1", lambda d: d["lhb_cnt60"] >= 1, "2021-01-04"),
        ("B_lhb_inst60_ge1", lambda d: d["lhb_inst_cnt60"] >= 1, "2021-01-04"),
        ("C_zt60_ge1", lambda d: d["zt_cnt_60d"] >= 1, "2021-01-04"),
        ("C_zt60_1to4", lambda d: (d["zt_cnt_60d"] >= 1) & (d["zt_cnt_60d"] <= 4), "2021-01-04"),
        ("C_zt60_ge6", lambda d: d["zt_cnt_60d"] >= 6, "2021-01-04"),
        ("D_brok30", lambda d: d["brok_gap"] <= 30, "2021-01-04"),
        ("D_brok_org2", lambda d: d["brok_n_orgs_90d"] >= 2, "2021-01-04"),
        ("D_brok90_zero", lambda d: d["brok_cnt90"] == 0, "2021-01-04"),
        ("E_crowd350_pm0", lambda d: (d["fc_full"] >= 350) & (d["pm_nh"] == 0), "2021-01-04"),
        ("E_pm_nh_ge1", lambda d: d["pm_nh"] >= 1, "2021-01-04"),
    ]

    rows = []
    for br in ["POL", "US", "SG", "PB", "ROT"]:
        for univ, um in [("PASS95", clean["pass95"] & (clean["branch"] == br)), ("SC85", (clean["sc0"] >= 85.0) & (clean["branch"] == br))]:
            sub_u = clean[um]
            for sp_nm, lo, hi in [
                ("DEV5Y", "2021-01-04", "2025-12-31"),
                ("Z25_26", "2025-05-15", "2026-12-02"),
                ("OOS26", "2026-01-01", "2026-12-02"),
            ]:
                part = sub_u[(sub_u["date"] >= lo) & (sub_u["date"] <= hi)]
                if len(part) < 5:
                    continue
                for fnm, cond_fn, min_dt in factors:
                    if hi < min_dt:
                        continue
                    sub_f = part[part["date"] >= min_dt]
                    if len(sub_f) < 5:
                        continue
                    m = cond_fn(sub_f)
                    st = _stats(sub_f[m])
                    sf = _stats(sub_f[~m])
                    rows.append({
                        "branch": br, "univ": univ, "split": sp_nm, "factor": fnm,
                        "n_T": st["n"], "l47_T": st["l47"], "ex_T": st["ex300"], "wr_T": st["wr"], "t10_T": st["t10"],
                        "n_F": sf["n"], "l47_F": sf["l47"], "ex_F": sf["ex300"], "wr_F": sf["wr"], "t10_F": sf["t10"],
                        "diff_l47": round((st["l47"] or 0) - (sf["l47"] or 0), 2) if (st["n"] >= 2 and sf["n"] >= 2) else np.nan,
                    })
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "layer1_per_branch_attention.csv", index=False)
    print(f"Saved layer1_per_branch_attention.csv ({len(res)} rows)")


if __name__ == "__main__":
    main()
