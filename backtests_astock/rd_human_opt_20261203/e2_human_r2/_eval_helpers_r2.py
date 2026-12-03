#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_eval_helpers_r2.py — Round 2 Trade Extractor, Walk-Forward, Red-Team Perturb/Ablation & V23 Cooldown Fusion.
Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

OLD500 = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_500vec_20261203/e2_monster_500vec")
R1_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_human_opt_20261203/e2_human_consensus")
R2_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_human_opt_20261203/e2_human_r2")
for p in (OLD500, R1_DIR, R2_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _scorecard_human import compute_sc_human
from _exits_and_cooldown_r2 import _is_cooldown_trigger, eval_d15_r2, simulate_k_slots_cd
from run_e2_500vec import calc_nav_mdd_sharpe


def extract_trades_cd(
    df_sub: pd.DataFrame,
    d: dict[str, Any],
    ret_col: str,
    ex_col: str,
    rsn_col: str,
    rank_col: str,
    tie_col: str = "amt_t_yi",
    cooldown_days: int = 20,
    cooldown_mode: str = "stop_or_stall",
) -> pd.DataFrame:
    """Extract chronological S1 trades enforcing STOP/STALL same-stock cooldown lock."""
    dates, ac = d["dates"], d["adj_close"]
    sub = df_sub.dropna(subset=[ret_col, rank_col]).copy()
    sub = sub[sub[ex_col] >= 0].sort_values(["buy_ti_hub", rank_col, tie_col, "code"], ascending=[True, False, False, False])
    sf = -1
    cd_until: dict[str, int] = {}
    rows = []
    for r in sub.itertuples(index=False):
        bti = int(r.buy_ti_hub)
        c_str = str(r.code)
        if bti < sf:
            continue
        if cooldown_days > 0 and bti <= cd_until.get(c_str, -9999):
            continue
        eti = int(getattr(r, ex_col))
        rsn = str(getattr(r, rsn_col))
        g_ret = float(getattr(r, ret_col))
        sf = eti + 1
        if cooldown_days > 0 and _is_cooldown_trigger(rsn, g_ret, cooldown_mode):
            cd_until[c_str] = max(cd_until.get(c_str, -9999), eti + cooldown_days)
        bdt, edt = str(dates[bti]), str(dates[eti])
        seg = "IS" if bdt <= "2023-12-31" else (("VAL_924" if "2024-09-24" <= bdt <= "2024-10-10" else "VAL_EX924") if bdt <= "2025-06-30" else "POST_AUDIT_VAULT")
        j = int(r.j_hub)
        p_in = float(ac[bti, j])
        nm_val = getattr(r, "pit_name", "") or getattr(r, "name", "")
        dd_val = getattr(r, "pull_dd_pct", getattr(r, "dd_t", getattr(r, "d2_dd_pk_t", 0.0)))
        vpk_val = getattr(r, "d2_vol_ratio_pk", getattr(r, "vpk", 0.0))
        rows.append({
            "entry_date": bdt, "exit_date": edt, "segment": seg, "code": c_str, "pit_name": str(nm_val),
            "score": round(float(getattr(r, rank_col)), 2), "hold_days": int(eti - bti), "exit_rsn": rsn,
            "p_in_adj": round(p_in, 4), "p_out_adj": round(p_in * (1.0 + g_ret), 4),
            "gross_ret_pct": round(g_ret * 100, 3),
            "net30_ret_pct": round(((1.0 + g_ret) * 0.997 - 1.0) * 100, 3),
            "net50_ret_pct": round(((1.0 + g_ret) * 0.995 - 1.0) * 100, 3),
            "net80_ret_pct": round(((1.0 + g_ret) * 0.992 - 1.0) * 100, 3),
            "amt_t_yi": round(float(r.amt_t_yi), 2), "real_turn": round(float(r.cs_real_turn), 2),
            "dd_pct": round(float(dd_val) * 100, 2), "vpk": round(float(vpk_val), 3),
            "buy_ti_hub": bti, "ex_ti_hub": eti, "j_hub": j,
        })
    return pd.DataFrame(rows)


def expanding_wf_track_a_r2(df_sub: pd.DataFrame, d: dict[str, Any], rule: str = "TP16_F8_D7", cd: int = 20) -> list[dict[str, Any]]:
    """Expanding-Window Walk-Forward selecting threshold strictly on trailing train window -> pure OOS year."""
    folds = [
        ("Fold1_24_EX924", ("2020-08-24", "2023-12-31", None), ("2024-01-01", "2024-12-31", "short")),
        ("Fold1_24_ALL", ("2020-08-24", "2023-12-31", None), ("2024-01-01", "2024-12-31", None)),
        ("Fold2_25", ("2020-08-24", "2024-12-31", "short"), ("2025-01-01", "2025-12-31", None)),
        ("Fold3_26", ("2020-08-24", "2025-12-31", "short"), ("2026-01-01", "2026-12-01", None)),
    ]
    out = []
    for fnm, tr_sp, ts_sp in folds:
        best_thr, best_obj = 82.0, -1e9
        for thr in (80.0, 81.0, 82.0, 83.0, 84.0):
            ev = eval_d15_r2(df_sub[df_sub["sc_human"] >= thr], f"{rule}_ret", f"{rule}_ex", f"{rule}_rsn", "sc_human", d["dates"], d["csi300_c"], {"TR": tr_sp}, costs_bps=(30,), cooldown_days=cd)["TR"]["costs"]["30bps"]["s1"]
            if ev["n"] >= 30:
                obj = ev["mult"] * (ev["wr_pct"] / 100.0) / max(ev["mdd_pct"], 5.0)
                if obj > best_obj:
                    best_obj, best_thr = obj, thr
        oos = eval_d15_r2(df_sub[df_sub["sc_human"] >= best_thr], f"{rule}_ret", f"{rule}_ex", f"{rule}_rsn", "sc_human", d["dates"], d["csi300_c"], {"TS": ts_sp}, costs_bps=(30,), cooldown_days=cd)["TS"]
        s1 = oos["costs"]["30bps"]["s1"]
        out.append({"fold": fnm, "selected_thr": best_thr, "csi_mult": oos["csi300_mult"], **s1})
    return out


def rolling_halfyear_wf_track_b_r2(df_w_g16: pd.DataFrame, d: dict[str, Any], rule: str = "TP16_F8_D7", cd: int = 20) -> dict[str, Any]:
    halves = [
        ("24H1", ("2024-01-01", "2024-06-30", None)),
        ("24H2_EX924", ("2024-07-01", "2024-12-31", "short")),
        ("25H1", ("2025-01-01", "2025-06-30", None)),
        ("25H2", ("2025-07-01", "2025-12-31", None)),
        ("26H1", ("2026-01-01", "2026-06-30", None)),
        ("26H2", ("2026-07-01", "2026-12-01", None)),
    ]
    sub = df_w_g16[df_w_g16["sc_deep_quant"] >= 70.0].copy()
    fixed_rows, wf_rows = [], []
    for idx, (hnm, hsp) in enumerate(halves):
        rf: dict[str, Any] = {"half": hnm}
        for thr in (74.0, 76.0, 78.0):
            ev = eval_d15_r2(sub[sub["sc_deep_quant"] >= thr], f"{rule}_ret", f"{rule}_ex", f"{rule}_rsn", "sc_deep_quant", d["dates"], d["csi300_c"], {hnm: hsp}, costs_bps=(30,), cooldown_days=cd)[hnm]
            if thr == 76.0:
                rf["csi_mult"] = ev["csi300_mult"]
            if "costs" in ev:
                s1, s2 = ev["costs"]["30bps"]["s1"], ev["costs"]["30bps"]["s2"]
                rf[f"ge{int(thr)}_s1"] = f"n={s1['n']},wr={s1['wr_pct']:.0f}%,m={s1['mean_pct']:+.2f}%,{s1['mult']:.2f}x"
                rf[f"ge{int(thr)}_s2"] = f"{s2['mult']:.2f}x"
            else:
                rf[f"ge{int(thr)}_s1"], rf[f"ge{int(thr)}_s2"] = "n=0", "1.00x"
        fixed_rows.append(rf)
        if idx >= 1:
            tr_end = halves[idx - 1][1][1]
            tr_sp = ("2024-01-01", tr_end, "short" if tr_end >= "2024-10-10" else None)
            best_thr, best_obj = 76.0, -1e9
            for thr in (72.0, 74.0, 76.0, 78.0):
                tev = eval_d15_r2(sub[sub["sc_deep_quant"] >= thr], f"{rule}_ret", f"{rule}_ex", f"{rule}_rsn", "sc_deep_quant", d["dates"], d["csi300_c"], {"TR": tr_sp}, costs_bps=(30,), cooldown_days=cd)["TR"]["costs"]["30bps"]["s1"]
                if tev["n"] >= 8:
                    obj = tev["mult"] * (tev["wr_pct"] / 100.0)
                    if obj > best_obj:
                        best_obj, best_thr = obj, thr
            oev = eval_d15_r2(sub[sub["sc_deep_quant"] >= best_thr], f"{rule}_ret", f"{rule}_ex", f"{rule}_rsn", "sc_deep_quant", d["dates"], d["csi300_c"], {hnm: hsp}, costs_bps=(30,), cooldown_days=cd)[hnm]
            s1o = oev["costs"]["30bps"]["s1"] if "costs" in oev else {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "mult": 1.0, "excess_pp": 0.0}
            wf_rows.append({"oos_half": hnm, "train_window": f"2024-01..{tr_end}", "picked_thr": best_thr, "csi_mult": oev["csi300_mult"], **s1o})
    return {"fixed_by_half": fixed_rows, "rolling_wf_select": wf_rows}
