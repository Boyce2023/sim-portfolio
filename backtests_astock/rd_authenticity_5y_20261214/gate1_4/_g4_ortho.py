#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_g4_ortho.py — Gate 4 Orthogonality check across 10cm atom_cols, 20cm internal cols & s_high features."""
from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pandas as pd

from _g_common import W2A_DIR
from _g23_10cm_a import _attach_mat
from step1_shigh_ablation import FACTORS_22, compute_factor_breakdown
from step3_gate23_20cm_and_gate4 import L1_INTERNAL_COLS, L2_INTERNAL_COLS, L4_INTERNAL_COLS


def _corr_rows(strat: str, mat: np.ndarray, f_cols: list[str], df: pd.DataFrame, cols: list[str]) -> list[dict[str, Any]]:
    out = []
    for fi, fn in enumerate(f_cols):
        fv = mat[:, fi].astype(float)
        for col in cols:
            if col not in df.columns:
                continue
            s = df[col]
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]
            av = pd.to_numeric(s, errors="coerce").fillna(0.0).to_numpy(float)
            m = np.isfinite(fv) & np.isfinite(av)
            if m.sum() < 20 or np.std(fv[m]) < 1e-12 or np.std(av[m]) < 1e-12:
                continue
            corr = float(np.corrcoef(fv[m], av[m])[0, 1])
            fb, ab = fv[m] != 0, av[m] != 0
            u = int((fb | ab).sum())
            jacc = int((fb & ab).sum()) / u if u > 0 else 0.0
            out.append({
                "strategy": strat, "factor": fn, "atom_col": col,
                "corr": round(corr, 4), "abs_corr": round(abs(corr), 4),
                "jaccard": round(jacc, 4), "flag_dup": bool(abs(corr) >= 0.60 or jacc >= 0.70),
            })
    return out


def run_gate4_all(
    lu: dict, f_cols: list[str], strong_lu: dict, leg_dfs_20: dict[str, pd.DataFrame],
    hv_ok: pd.DataFrame, prev_map: dict[str, str], key_on: str = "buy_date",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    dt_map = {
        "1to2": ("w2a_1to2_data.pkl", "df_h", "d2_dt" if key_on == "buy_date" else "dt_str"),
        "2to3": ("w2a_2to3_data.pkl", "df_h", "dt" if key_on == "buy_date" else "sig_date"),
        "3to4": ("w2a_3to4_data.pkl", "df_all", "dt" if key_on == "buy_date" else "sig_date"),
        "4to5": ("w2a_4to5_data.pkl", "df_all", "dt"),
    }
    for sname, (fn, dfk, dtc) in dt_map.items():
        d = pickle.load(open(W2A_DIR / "_cache" / fn, "rb"))
        df = d[dfk]
        pm = prev_map if (sname == "4to5" and key_on == "sig_date") else None
        mat, _ = _attach_mat(df, dtc, "c6", lu, len(f_cols), strong_lu, None, pm)
        rows.extend(_corr_rows(sname, mat, f_cols, df, d.get("atom_cols", [])))
        del d

    dt20 = "dt" if key_on == "buy_date" else "sig_date"
    for lnm, cols in [("L4_F061_S45", L4_INTERNAL_COLS), ("L2_C2", L2_INTERNAL_COLS), ("L1", L1_INTERNAL_COLS)]:
        df_l = leg_dfs_20[lnm]
        mat, _ = _attach_mat(df_l, dt20, "c6", lu, len(f_cols), strong_lu)
        rows.extend(_corr_rows(lnm, mat, f_cols, df_l, cols))

    sh_bd = pd.DataFrame([compute_factor_breakdown(r) for _, r in hv_ok.iterrows()], index=hv_ok.index)
    sh_full = hv_ok.reset_index(drop=True).copy()
    for c in sh_bd.columns:
        sh_full[c] = sh_bd[c].to_numpy()
    sh_cols = FACTORS_22 + ["d1_to", "real_turn_pct", "amt_yi", "lock_top10_pct"]
    mat_sh, _ = _attach_mat(sh_full, "buy_date" if key_on == "buy_date" else "sig_date", "code6", lu, len(f_cols), strong_lu)
    rows.extend(_corr_rows("s_high_S45", mat_sh, f_cols, sh_full, sh_cols))

    res = pd.DataFrame(rows).sort_values(["abs_corr", "jaccard"], ascending=[False, False]) if rows else pd.DataFrame()
    dups = res[res["flag_dup"]].to_dict("records") if not res.empty else []
    by_factor: dict[str, dict[str, Any]] = {}
    if not res.empty:
        for fn, grp in res.groupby("factor"):
            top = grp.iloc[0]
            by_factor[str(fn)] = {
                "pass": not bool(grp["flag_dup"].any()),
                "max_abs_corr": float(top["abs_corr"]),
                "max_corr_pair": f"{top['strategy']}:{top['atom_col']}",
                "max_jaccard": float(grp["jaccard"].max()),
            }
    return res, {"n_rows": len(res), "n_dups": len(dups), "dups_top10": dups[:10], "by_factor": by_factor}
