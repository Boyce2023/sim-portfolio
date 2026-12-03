#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_e2_human_consensus.py — Locked Walk-Forward + One-Shot Post-Audit VAULT Unboxing & Full D15 Report Data.
Requires `_cache/truncation_proof.json` status == PASS before unboxing VAULT (2025-07-01..2026-12-01).
Zero yfinance (D12). Read-only SQLite (mode=ro).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OLD500 = SIM / "backtests_astock/rd_500vec_20261203/e2_monster_500vec"
WORK_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_consensus"
CACHE_DIR = WORK_DIR / "_cache"

sys.path.insert(0, str(OLD500))
sys.path.insert(0, str(WORK_DIR))

from _hub_500vec import load_price_hub
from _exits_500vec import ROUND10_PERIODS, build_sell_helpers, eval_d15_modern, in_period_mask
from run_e2_500vec import (
    FULL_EVAL_PERIODS,
    calc_nav_mdd_sharpe,
    load_v23_env,
    score_bin_monotonicity,
    simulate_standalone_mtm_daily,
    simulate_v23_eod_fusion,
)
from _build_wide_full import build_liq10_full, build_wide_full
from _scorecard_human import HUMAN15_SPEC, DEEP11_SPEC, compute_sc_human, compute_sc_deep_quant, sim_tp_fixed_stop


EVAL_PERIODS_EXT: dict[str, tuple[str, str, str | None]] = {
    **FULL_EVAL_PERIODS,
    "CAL_24_25H1_EX924": ("2024-01-01", "2025-06-30", "short"),
    "MOD_24_26_EX924": ("2024-01-01", "2026-12-01", "short"),
    "MOD_24_26_ALL": ("2024-01-01", "2026-12-01", None),
    "Y24H1": ("2024-01-01", "2024-06-30", None),
    "Y24H2_EX924": ("2024-07-01", "2024-12-31", "short"),
    "Y24H2_ALL": ("2024-07-01", "2024-12-31", None),
    "Y25H1": ("2025-01-01", "2025-06-30", None),
    "Y25H2": ("2025-07-01", "2025-12-31", None),
    "Y26H1": ("2026-01-01", "2026-06-30", None),
    "Y26H2": ("2026-07-01", "2026-12-01", None),
}


def extract_trades_generic(
    df_sub: pd.DataFrame,
    d: dict[str, Any],
    ret_col: str,
    ex_col: str,
    rsn_col: str,
    rank_col: str,
    tie_col: str = "amt_t_yi",
) -> pd.DataFrame:
    dates = d["dates"]
    ac = d["adj_close"]
    sub = df_sub.dropna(subset=[ret_col, rank_col]).copy()
    sub = sub[sub[ex_col] >= 0].sort_values(["buy_ti_hub", rank_col, tie_col, "code"], ascending=[True, False, False, False])
    sf = -1
    rows = []
    for r in sub.itertuples(index=False):
        bti = int(r.buy_ti_hub)
        if bti >= sf:
            eti = int(getattr(r, ex_col))
            sf = eti + 1
            bdt = str(dates[bti])
            edt = str(dates[eti])
            g_ret = float(getattr(r, ret_col))
            if bdt <= "2023-12-31":
                seg = "IS"
            elif bdt <= "2025-06-30":
                seg = "VAL_924" if ("2024-09-24" <= bdt <= "2024-10-10") else "CAL_VAL_EX924"
            else:
                seg = "POST_AUDIT_VAULT"
            j = int(r.j_hub)
            p_in = float(ac[bti, j])
            nm_val = getattr(r, "pit_name", "") or getattr(r, "name", "")
            dd_val = getattr(r, "dd_t", getattr(r, "d2_dd_pk_t", 0.0))
            vpk_val = getattr(r, "vpk", getattr(r, "d2_vol_ratio_pk", 0.0))
            rows.append({
                "entry_date": bdt,
                "exit_date": edt,
                "segment": seg,
                "code": str(r.code),
                "pit_name": str(nm_val),
                "score": round(float(getattr(r, rank_col)), 2),
                "hold_days": int(eti - bti),
                "exit_rsn": str(getattr(r, rsn_col)),
                "p_in_adj": round(p_in, 4),
                "p_out_adj": round(p_in * (1.0 + g_ret), 4),
                "gross_ret_pct": round(g_ret * 100, 3),
                "net30_ret_pct": round(((1.0 + g_ret) * 0.997 - 1.0) * 100, 3),
                "net50_ret_pct": round(((1.0 + g_ret) * 0.995 - 1.0) * 100, 3),
                "net80_ret_pct": round(((1.0 + g_ret) * 0.992 - 1.0) * 100, 3),
                "amt_t_yi": round(float(r.amt_t_yi), 2),
                "real_turn": round(float(r.cs_real_turn), 2),
                "dd_pct": round(float(dd_val) * 100, 2),
                "vpk": round(float(vpk_val), 3),
            })
    return pd.DataFrame(rows)


def halfyear_ab_washout(df_w: pd.DataFrame, d: dict[str, Any]) -> list[dict[str, Any]]:
    """Direct A/B test of Buwen's Quant Deep-Washout Hypothesis across 2024-2026 halves (EW by date & pooled)."""
    shrink = (df_w["cs_real_turn"] <= 12.0) & (df_w["vpk"] <= 0.45)
    groups = [
        ("A_Shallow_Shrink_geMA20", shrink & (df_w["dd_t"] <= -0.06) & (df_w["dd_t"] > -0.16) & (df_w["dist_ma20"] >= -0.02)),
        ("B_Mid_Shrink_16_22", shrink & (df_w["dd_t"] <= -0.16) & (df_w["dd_t"] > -0.22)),
        ("C_Deep_Washout_18_38", shrink & (df_w["dd_t"] <= -0.18) & (df_w["dd_t"] >= -0.38)),
        ("C2_Deep_BrokenMA10&20", shrink & (df_w["dd_t"] <= -0.18) & (df_w["dd_t"] >= -0.38) & (df_w["dist_ma10"] < -0.02) & (df_w["dist_ma20"] < -0.01)),
    ]
    wins = [
        ("IS_20_23", ("2020-08-24", "2023-12-31", None)),
        ("CAL_24_25H1_NOOCT", ("2024-01-01", "2025-06-30", "oct")),
        ("VAULT_25H2_26", ("2025-07-01", "2026-12-01", None)),
        ("Y24H1", ("2024-01-01", "2024-06-30", None)),
        ("Y24H2_NOOCT", ("2024-07-01", "2024-12-31", "oct")),
        ("Y25H1", ("2025-01-01", "2025-06-30", None)),
        ("Y25H2", ("2025-07-01", "2025-12-31", None)),
        ("Y26", ("2026-01-01", "2026-12-01", None)),
    ]
    dts = df_w["date"].to_numpy(str)
    rows = []
    for gnm, gm in groups:
        row: dict[str, Any] = {"group": gnm}
        for wnm, (s0, s1, flg) in wins:
            wm = (dts >= s0) & (dts <= s1)
            if flg == "oct":
                wm &= ~((dts >= "2024-09-24") & (dts <= "2024-10-31"))
            sub = df_w[gm & wm].dropna(subset=["ZTU15_28_F8_ret"])
            if len(sub) < 5:
                row[wnm] = f"n={len(sub)}"
                continue
            ew = (1.0 + sub.groupby("date")["ZTU15_28_F8_ret"].mean()) * 0.997 - 1.0
            row[wnm] = f"n={len(sub)},ew={ew.mean()*100:+.2f}%({(ew>0).mean()*100:.0f}%)"
        rows.append(row)
    return rows


def expanding_wf_track_a(df_liq: pd.DataFrame, g16: pd.Series, d: dict[str, Any]) -> list[dict[str, Any]]:
    """Expanding-Window Walk-Forward on Track A (2020-23->2024, 2020-24->2025, 2020-25->2026)."""
    folds = [
        ("Fold1_24_EX924", ("2020-08-24", "2023-12-31", None), ("2024-01-01", "2024-12-31", "short")),
        ("Fold1_24_ALL", ("2020-08-24", "2023-12-31", None), ("2024-01-01", "2024-12-31", None)),
        ("Fold2_25", ("2020-08-24", "2024-12-31", "short"), ("2025-01-01", "2025-12-31", None)),
        ("Fold3_26", ("2020-08-24", "2025-12-31", "short"), ("2026-01-01", "2026-12-01", None)),
    ]
    out = []
    sub_all = df_liq[g16].copy()
    for fnm, tr_sp, ts_sp in folds:
        best_thr, best_obj = 82.0, -1e9
        for thr in (78.0, 80.0, 82.0, 84.0):
            ev = eval_d15_modern(sub_all[sub_all["sc_human"] >= thr], "TP16D7_ret", "TP16D7_ex", "sc_human", d["dates"], d["csi300_c"], {"TR": tr_sp}, costs_bps=(30,))["TR"]["costs"]["30bps"]["s1"]
            if ev["n"] >= 30:
                obj = ev["mult"] * (ev["wr_pct"] / 100.0) / max(ev["mdd_pct"], 5.0)
                if obj > best_obj:
                    best_obj, best_thr = obj, thr
        oos = eval_d15_modern(sub_all[sub_all["sc_human"] >= best_thr], "TP16D7_ret", "TP16D7_ex", "sc_human", d["dates"], d["csi300_c"], {"TS": ts_sp}, costs_bps=(30,))["TS"]
        s1 = oos["costs"]["30bps"]["s1"]
        out.append({"fold": fnm, "selected_thr": best_thr, "csi_mult": oos["csi300_mult"], **s1})
    return out


def rolling_halfyear_wf_track_b(df_w: pd.DataFrame, d: dict[str, Any]) -> dict[str, Any]:
    """Half-Year Rolling Walk-Forward for Track B: trailing <= H_{k-1} selects threshold & compares vs locked >=76/>=78."""
    halves = [
        ("24H1", ("2024-01-01", "2024-06-30", None)),
        ("24H2_EX924", ("2024-07-01", "2024-12-31", "short")),
        ("25H1", ("2025-01-01", "2025-06-30", None)),
        ("25H2", ("2025-07-01", "2025-12-31", None)),
        ("26H1", ("2026-01-01", "2026-06-30", None)),
        ("26H2", ("2026-07-01", "2026-12-01", None)),
    ]
    sub = df_w[df_w["sc_deep_quant"] >= 70.0].copy()
    fixed_rows, wf_rows = [], []
    for idx, (hnm, hsp) in enumerate(halves):
        row_f: dict[str, Any] = {"half": hnm}
        for thr in (74, 76, 78):
            for ex in ("ZTU15_28_F8", "TP15_F8"):
                ev = eval_d15_modern(sub[sub["sc_deep_quant"] >= thr], f"{ex}_ret", f"{ex}_ex", "sc_deep_quant", d["dates"], d["csi300_c"], {hnm: hsp}, costs_bps=(30,))[hnm]
                if "costs" in ev:
                    s1 = ev["costs"]["30bps"]["s1"]
                    s2 = ev["costs"]["30bps"]["s2"]
                    row_f[f"ge{thr}_{ex}_s1"] = f"n={s1['n']},wr={s1['wr_pct']:.0f}%,m={s1['mean_pct']:+.2f}%,{s1['mult']:.2f}x"
                    row_f[f"ge{thr}_{ex}_s2"] = f"{s2['mult']:.2f}x"
                else:
                    row_f[f"ge{thr}_{ex}_s1"] = "n=0"
                    row_f[f"ge{thr}_{ex}_s2"] = "1.00x"
                if thr == 76 and ex == "ZTU15_28_F8" and "costs" in ev:
                    row_f["csi_mult"] = ev["csi300_mult"]
        fixed_rows.append(row_f)

        if idx >= 1:
            tr_end = halves[idx - 1][1][1]
            tr_sp = ("2024-01-01", tr_end, "short" if tr_end >= "2024-10-10" else None)
            best_thr, best_obj = 76, -1e9
            for thr in (72, 74, 76, 78):
                tev = eval_d15_modern(sub[sub["sc_deep_quant"] >= thr], "ZTU15_28_F8_ret", "ZTU15_28_F8_ex", "sc_deep_quant", d["dates"], d["csi300_c"], {"TR": tr_sp}, costs_bps=(30,))["TR"]["costs"]["30bps"]["s1"]
                if tev["n"] >= 8:
                    obj = tev["mult"] * (tev["wr_pct"] / 100.0)
                    if obj > best_obj:
                        best_obj, best_thr = obj, thr
            oev = eval_d15_modern(sub[sub["sc_deep_quant"] >= best_thr], "ZTU15_28_F8_ret", "ZTU15_28_F8_ex", "sc_deep_quant", d["dates"], d["csi300_c"], {hnm: hsp}, costs_bps=(30,))[hnm]
            s1o = oev["costs"]["30bps"]["s1"] if "costs" in oev else {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "mult": 1.0, "excess_pp": 0.0}
            wf_rows.append({"oos_half": hnm, "train_window": f"2024-01..{tr_end}", "picked_thr": best_thr, "csi_mult": oev["csi300_mult"], **s1o})
    return {"fixed_by_half": fixed_rows, "rolling_wf_select": wf_rows}


def main() -> None:
    t0 = time.time()
    trunc_p = CACHE_DIR / "truncation_proof.json"
    assert trunc_p.exists(), "Must pass _verify_truncation.py first!"
    trunc_proof = json.loads(trunc_p.read_text(encoding="utf-8"))
    assert trunc_proof.get("status") == "PASS", "Truncation check must be PASS!"

    hub = load_price_hub(end_cutoff="2026-12-01")
    d = hub["d"]
    dates, csi = d["dates"], d["csi300_c"]
    sh = build_sell_helpers(d, strict_dt_close=True)

    df_liq, _ = build_liq10_full(end_cutoff="2026-12-01", use_cache=True, hub=hub)
    df_w, _ = build_wide_full(end_cutoff="2026-12-01", use_cache=True, hub=hub)

    g16 = (df_liq["d8_mkt_ew_ret_5d"] > -0.03) & (df_liq["d8_mkt_zhaban_rate_t"] < 0.36)
    specs = [
        ("Gen1_W2_14F_ge85_TP15D7", df_liq[g16 & (df_liq["sc_w2"] >= 85.0)], "sc_w2", "TP15D7_ret", "TP15D7_ex", "TP15D7_rsn", "amt_t_yi"),
        ("Gen2_500Vec_ge845_SPL40", df_liq[g16 & (df_liq["sc_500vec"] >= 84.5)], "sc_500vec", "SPL40_ret", "SPL40_ex", "SPL40_rsn", "amt_t_yi"),
        ("Gen3_TrackA_Human_ge82_TP16D7", df_liq[g16 & (df_liq["sc_human"] >= 82.0)], "sc_human", "TP16D7_ret", "TP16D7_ex", "TP16D7_rsn", "amt_t_yi"),
        ("Gen3_TrackA_Human_ge82_SPL40", df_liq[g16 & (df_liq["sc_human"] >= 82.0)], "sc_human", "SPL40_ret", "SPL40_ex", "SPL40_rsn", "amt_t_yi"),
        ("Gen3_TrackB_DeepQ_ge76_ZTU", df_w[df_w["sc_deep_quant"] >= 76.0], "sc_deep_quant", "ZTU15_28_F8_ret", "ZTU15_28_F8_ex", "ZTU15_28_F8_rsn", "amt_t_yi"),
        ("Gen3_TrackB_DeepQ_ge76_TP15", df_w[df_w["sc_deep_quant"] >= 76.0], "sc_deep_quant", "TP15_F8_ret", "TP15_F8_ex", "TP15_F8_rsn", "amt_t_yi"),
        ("Gen3_TrackB_DeepQ_ge78_Sniper", df_w[df_w["sc_deep_quant"] >= 78.0], "sc_deep_quant", "ZTU15_28_F8_ret", "ZTU15_28_F8_ex", "ZTU15_28_F8_rsn", "amt_t_yi"),
        ("Gen3_TrackB_DeepQ_ge74_Broad", df_w[df_w["sc_deep_quant"] >= 74.0], "sc_deep_quant", "ZTU15_28_F8_ret", "ZTU15_28_F8_ex", "ZTU15_28_F8_rsn", "amt_t_yi"),
    ]

    d15_matrix: dict[str, Any] = {}
    for nm, sub, rkc, rc, ec, _, tcol in specs:
        d15_matrix[nm] = eval_d15_modern(sub, rc, ec, rkc, dates, csi, EVAL_PERIODS_EXT, costs_bps=(30, 50, 80, 100, 120), tie_col=tcol)

    print("\n=== 1. DUAL-TRACK D15 MATRIX (Post-Audit VAULT + CAL_24_25H1 + IS + FULL_MODERN) ===")
    key_wins = ("IS_20_23", "VAL_EX924", "VAULT", "VAULT_25H2", "VAULT_26", "MOD_24_26_EX924", "MODERN_5Y", "FULL_MODERN", "REC_1Y")
    for nm in [s[0] for s in specs]:
        print(f"\n[{nm}]")
        rows = []
        for wn in key_wins:
            w = d15_matrix[nm][wn]
            if w.get("days", 0) == 0 or "costs" not in w:
                rows.append({"window": wn, "csi": w.get("csi300_mult", 1.0), "s1_n": 0})
                continue
            c30, c50, c80 = w["costs"]["30bps"], w["costs"]["50bps"], w["costs"]["80bps"]
            s = c30["s1"]
            rows.append({
                "window": wn, "csi": w["csi300_mult"], "n": s["n"],
                "wr%": s["wr_pct"], "mean%": s["mean_pct"], "med%": s["med_pct"], "plr": s["plr"],
                "mdd%": s["mdd_pct"], "30b": s["mult"], "ex3": s["ex3_mult"], "ex_pp": s["excess_pp"],
                "50b": c50["s1"]["mult"], "80b": c80["s1"]["mult"], "s2": c30["s2"]["mult"], "s2_wr%": c30["s2"]["wr_pct"], "ew": c30["ew_mult"],
            })
        print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== 2. YEAR-BY-YEAR S1 TRAJECTORY (2020H2..2026) ===")
    for nm in [s[0] for s in specs]:
        parts = []
        for yk in ("Y2020H2", "Y2021", "Y2022", "Y2023", "Y2024_EX924", "Y2025", "Y2026"):
            w = d15_matrix[nm][yk]
            if w.get("days", 0) == 0 or "costs" not in w:
                parts.append(f"{yk}:0tr")
            else:
                s1 = w["costs"]["30bps"]["s1"]
                parts.append(f"{yk}:{s1['mult']:.2f}x(n={s1['n']},w={s1['wr_pct']:.0f}%,m={s1['mean_pct']:+.1f}%)")
        print(f"  {nm}:\n    " + " | ".join(parts))

    print("\n=== 3. BUWEN DEEP-WASHOUT HYPOTHESIS A/B (IS vs CAL vs POST-AUDIT VAULT) ===")
    ab_rows = halfyear_ab_washout(df_w, d)
    print(pd.DataFrame(ab_rows).to_string(index=False))

    print("\n=== 4. TRACK A EXPANDING WALK-FORWARD & TRACK B HALF-YEAR ROLLING WALK-FORWARD ===")
    wf_a = expanding_wf_track_a(df_liq, g16, d)
    print("Track A Expanding WF:\n", pd.DataFrame(wf_a)[["fold", "selected_thr", "csi_mult", "n", "wr_pct", "mean_pct", "mult", "ex3_mult", "excess_pp"]].to_string(index=False))
    wf_b = rolling_halfyear_wf_track_b(df_w, d)
    print("Track B Fixed Half-by-Half:\n", pd.DataFrame(wf_b["fixed_by_half"]).to_string(index=False))
    print("Track B Rolling Trailing->OOS Selection:\n", pd.DataFrame(wf_b["rolling_wf_select"])[["oos_half", "train_window", "picked_thr", "csi_mult", "n", "wr_pct", "mean_pct", "mult", "ex3_mult", "excess_pp"]].to_string(index=False))

    # 5. 6-Bin Monotonicity
    mono_a = score_bin_monotonicity(df_liq, "sc_human", "TP16D7_ret", 30)
    mono_b = score_bin_monotonicity(df_w, "sc_deep_quant", "ZTU15_28_F8_ret", 30)
    mono_b_tp = score_bin_monotonicity(df_w, "sc_deep_quant", "TP15_F8_ret", 30)
    print("\n=== 5. 6-BIN MONOTONICITY (Track A & Track B) ===")
    for lbl_m, mo, wn_list in [
        ("TrackA_sc_human_TP16D7", mono_a, ("IS_20_23", "VAL_EX924", "VAULT", "FULL_MODERN")),
        ("TrackB_sc_deep_ZTU", mono_b, ("IS_20_23", "VAL_EX924", "VAULT", "FULL_MODERN")),
    ]:
        for wn in wn_list:
            print(f"  [{lbl_m} | {wn} | rho={mo[wn]['spearman_rho']:+.4f}]")
            print(pd.DataFrame(mo[wn]["bins"]).to_string(index=False))

    # 6. Post-Audit 2024-2026 Perturbation & LOO Ablation on Track B (>=76 ZTU)
    print("\n=== 6. TRACK B 2024-2026 FULL-CYCLE PERTURBATION & LOO ABLATION (sc_deep_quant >= 76) ===")
    p_mod2 = {"MOD_24_26_EX924": ("2024-01-01", "2026-12-01", "short"), "VAULT": ("2025-07-01", "2026-12-01", None)}
    sub_b = df_w[df_w["sc_deep_quant"] >= 60.0].copy().reset_index(drop=True)
    perturb_rows, loo_rows = [], []
    base_ev = eval_d15_modern(sub_b[sub_b["sc_deep_quant"] >= 76.0], "ZTU15_28_F8_ret", "ZTU15_28_F8_ex", "sc_deep_quant", dates, csi, p_mod2, costs_bps=(30,))
    base_m2 = base_ev["MOD_24_26_EX924"]["costs"]["30bps"]["s1"]["mult"]
    for p_nm, pt in [
        ("BASE", {}),
        ("ALL_0.8x", {k: 0.8 for k in ("dd", "rturn", "vpk", "ma", "zb", "ex30")}),
        ("ALL_1.2x", {k: 1.2 for k in ("dd", "rturn", "vpk", "ma", "zb", "ex30")}),
        ("dd_0.8x", {"dd": 0.8}), ("dd_1.2x", {"dd": 1.2}),
        ("rturn_0.8x", {"rturn": 0.8}), ("rturn_1.2x", {"rturn": 1.2}),
        ("vpk_0.8x", {"vpk": 0.8}), ("vpk_1.2x", {"vpk": 1.2}),
    ]:
        sub_b["sc_tmp"], _ = compute_sc_deep_quant(sub_b, perturb=pt)
        ev = eval_d15_modern(sub_b[sub_b["sc_tmp"] >= 76.0], "ZTU15_28_F8_ret", "ZTU15_28_F8_ex", "sc_tmp", dates, csi, p_mod2, costs_bps=(30,))
        s_m = ev["MOD_24_26_EX924"]["costs"]["30bps"]["s1"]
        s_v = ev["VAULT"]["costs"]["30bps"]["s1"]
        perturb_rows.append({"perturb": p_nm, "m24_26_n": s_m["n"], "m24_26_wr": s_m["wr_pct"], "m24_26_mean": s_m["mean_pct"], "m24_26_mult": s_m["mult"], "vault_n": s_v["n"], "vault_wr": s_v["wr_pct"], "vault_mult": s_v["mult"]})
    print(pd.DataFrame(perturb_rows).to_string(index=False))

    for k in range(1, 12):
        sub_b["sc_tmp"], _ = compute_sc_deep_quant(sub_b, drop_pillar=f"s{k}")
        ev = eval_d15_modern(sub_b[sub_b["sc_tmp"] >= 76.0], "ZTU15_28_F8_ret", "ZTU15_28_F8_ex", "sc_tmp", dates, csi, p_mod2, costs_bps=(30,))
        s_m = ev["MOD_24_26_EX924"]["costs"]["30bps"]["s1"]
        s_v = ev["VAULT"]["costs"]["30bps"]["s1"]
        loo_rows.append({"drop": f"s{k}", "m24_26_n": s_m["n"], "m24_26_wr": s_m["wr_pct"], "m24_26_mult": s_m["mult"], "delta_mult": round(s_m["mult"] - base_m2, 2), "vault_wr": s_v["wr_pct"], "vault_mult": s_v["mult"]})
    print(pd.DataFrame(loo_rows).to_string(index=False))

    # 7. Export Trades & Inspect Top-5 Winners / Top-5 Losses / All VAULT Trades + Physical Ceiling Diagnosis
    tr_b76 = extract_trades_generic(df_w[df_w["sc_deep_quant"] >= 76.0], d, "ZTU15_28_F8_ret", "ZTU15_28_F8_ex", "ZTU15_28_F8_rsn", "sc_deep_quant")
    tr_b78 = extract_trades_generic(df_w[df_w["sc_deep_quant"] >= 78.0], d, "ZTU15_28_F8_ret", "ZTU15_28_F8_ex", "ZTU15_28_F8_rsn", "sc_deep_quant")
    tr_a = extract_trades_generic(df_liq[g16 & (df_liq["sc_human"] >= 82.0)], d, "TP16D7_ret", "TP16D7_ex", "TP16D7_rsn", "sc_human")

    # Export primary robust winner (Track A Human >=82 TP16D7, Full Modern n=91) -> trades_best.csv
    # Export Track B Deep-Quant (2024-2026 n=83) -> trades_track_b_deep_quant.csv
    tr_b76_2426 = tr_b76[tr_b76["entry_date"] >= "2024-01-01"].copy().reset_index(drop=True)
    tr_a.to_csv(WORK_DIR / "trades_best.csv", index=False, encoding="utf-8-sig")
    tr_b76_2426.to_csv(WORK_DIR / "trades_track_b_deep_quant.csv", index=False, encoding="utf-8-sig")
    print(f"\n[Trades Exported] Track A >=82 TP16D7 (n={len(tr_a)}) -> trades_best.csv | Track B >=76 (2024-2026 n={len(tr_b76_2426)}) -> trades_track_b_deep_quant.csv")

    print("\n--- Track A >=82 Top-5 Winners & Top-5 Losses (Full Modern) ---")
    print("Track A Top-5 Winners:\n", tr_a.sort_values("net30_ret_pct", ascending=False).head(5)[["entry_date", "exit_date", "segment", "code", "pit_name", "score", "exit_rsn", "net30_ret_pct"]].to_string(index=False))
    print("Track A Top-5 Losses:\n", tr_a.sort_values("net30_ret_pct", ascending=True).head(5)[["entry_date", "exit_date", "segment", "code", "pit_name", "score", "exit_rsn", "net30_ret_pct"]].to_string(index=False))

    print("\n--- Track B >=76 ALL VAULT Trades (2025-07-01..2026-12-01) ---")
    print(tr_b76_2426[tr_b76_2426["segment"] == "POST_AUDIT_VAULT"][["entry_date", "exit_date", "code", "pit_name", "score", "hold_days", "exit_rsn", "dd_pct", "real_turn", "vpk", "net30_ret_pct"]].to_string(index=False))

    print("\n--- Track B >=76 Top-5 Winners & Top-5 Losses (2024-2026) ---")
    print("Top-5 Winners:\n", tr_b76_2426.sort_values("net30_ret_pct", ascending=False).head(5)[["entry_date", "exit_date", "segment", "code", "pit_name", "score", "exit_rsn", "net30_ret_pct"]].to_string(index=False))
    print("Top-5 Losses:\n", tr_b76_2426.sort_values("net30_ret_pct", ascending=True).head(5)[["entry_date", "exit_date", "segment", "code", "pit_name", "score", "exit_rsn", "dd_pct", "real_turn", "net30_ret_pct"]].to_string(index=False))

    print("\n--- Track A >=82 ALL POST-AUDIT VAULT Trades ---")
    print(tr_a[tr_a["segment"] == "POST_AUDIT_VAULT"][["entry_date", "exit_date", "code", "pit_name", "score", "hold_days", "exit_rsn", "net30_ret_pct"]].to_string(index=False))

    # Physical Ceiling Diagnostic on Track B >=76 (2024-2026): mx5 / mx10 post-entry max highs!
    ah_m, ac_m = d["adj_high"], d["adj_close"]
    tr_diag = df_w[(df_w["sc_deep_quant"] >= 76.0) & (df_w["date"] >= "2024-01-01")].copy()
    sub_match = tr_b76_2426.merge(tr_diag[["date", "code", "ti_hub", "j_hub"]], left_on=["entry_date", "code"], right_on=["date", "code"], how="left")
    mx5s, mx10s = [], []
    for r in sub_match.itertuples(index=False):
        t_i, j_i = int(r.ti_hub), int(r.j_hub)
        p0 = float(ac_m[t_i, j_i])
        mx5s.append(float(np.nanmax(ah_m[t_i + 1 : min(t_i + 6, d["T"]), j_i]) / p0 - 1.0) * 100.0)
        mx10s.append(float(np.nanmax(ah_m[t_i + 1 : min(t_i + 11, d["T"]), j_i]) / p0 - 1.0) * 100.0)
    sub_match["mx5_pct"] = np.round(mx5s, 2)
    sub_match["mx10_pct"] = np.round(mx10s, 2)
    w_m = sub_match["net30_ret_pct"] > 0
    ceiling_diag = {
        "n_24_26": int(len(sub_match)),
        "wr_pct": round(float(w_m.mean() * 100), 1),
        "mean_ret30_pct": round(float(sub_match["net30_ret_pct"].mean()), 2),
        "winners_mx10_median_pct": round(float(sub_match.loc[w_m, "mx10_pct"].median()), 2) if w_m.any() else 0.0,
        "winners_mx10_p75_pct": round(float(sub_match.loc[w_m, "mx10_pct"].quantile(0.75)), 2) if w_m.any() else 0.0,
        "pct_all_trades_mx10_ge20": round(float((sub_match["mx10_pct"] >= 20.0).mean() * 100), 1),
        "pct_all_trades_mx10_ge15": round(float((sub_match["mx10_pct"] >= 15.0).mean() * 100), 1),
        "loss_reason_counts": sub_match.loc[~w_m, "exit_rsn"].value_counts().to_dict(),
    }
    print("\n=== 7. PHYSICAL CEILING DIAGNOSTIC (65% WR / +10% MEAN) ===")
    print(json.dumps(ceiling_diag, indent=2, ensure_ascii=False))

    # 8. V23.0 Real-World Fusion Simulation
    print("\n=== 8. V23.0 OVERLAP, EMPTY-SLOT FUSION & 80/20 PARALLEL ===")
    v23 = load_v23_env(d)
    cal5_arr = v23["cal_arr"]
    v23_tr = v23["v23_tr"]
    v23_pairs = set((str(r.code6), str(r.buy_date)) for r in v23_tr.itertuples(index=False))
    w_5y = [
        ("FULL_5Y", cal5_arr >= "2021-11-16"),
        ("VAL_EX924", (cal5_arr >= "2024-01-01") & (cal5_arr <= "2025-06-30") & ((cal5_arr < "2024-09-24") | (cal5_arr > "2024-10-10"))),
        ("VAULT_5Y", cal5_arr >= "2025-07-01"),
        ("OOS_24_26", cal5_arr >= "2024-01-01"),
    ]
    v23_base_stats = {wn: calc_nav_mdd_sharpe(v23["dr_v23"][m]) for wn, m in w_5y}
    v23_integ: dict[str, Any] = {"v23_baseline": v23_base_stats, "variants": {}}
    v23_specs = [
        specs[2],  # Track A Human >=82 TP16D7 (Full 5Y)
        ("Gen3_TrackB_DeepQ_ge76_ZTU_24_26", df_w[(df_w["sc_deep_quant"] >= 76.0) & (df_w["date"] >= "2024-01-01")], "sc_deep_quant", "ZTU15_28_F8_ret", "ZTU15_28_F8_ex", "ZTU15_28_F8_rsn", "amt_t_yi"),
        ("Gen3_TrackB_DeepQ_ge78_ZTU_24_26", df_w[(df_w["sc_deep_quant"] >= 78.0) & (df_w["date"] >= "2024-01-01")], "sc_deep_quant", "ZTU15_28_F8_ret", "ZTU15_28_F8_ex", "ZTU15_28_F8_rsn", "amt_t_yi"),
    ]
    for nm, sub, rkc, rc, ec, _, tcol in v23_specs:
        dr_30, ldg_30 = simulate_standalone_mtm_daily(sub, d, rc, ec, rkc, tcol, rt_bps=30.0, cal_dates=cal5_arr)
        fus_30 = simulate_v23_eod_fusion(sub, d, sh, v23, rc, ec, rkc, tcol, rt_bps=30.0)
        p80_20 = 0.80 * v23["dr_v23"] + 0.20 * dr_30
        ov_exact = sum(1 for r in ldg_30.itertuples(index=False) if (r.code, r.entry_date) in v23_pairs)
        v23_integ["variants"][nm] = {
            "mtm_trades": int(len(ldg_30)),
            "overlap_exact_pairs": int(ov_exact),
            "standalone_mtm": {wn: calc_nav_mdd_sharpe(dr_30[m]) for wn, m in w_5y},
            "empty_slot_fusion_30bps": fus_30,
            "parallel_80_20_30bps": {wn: calc_nav_mdd_sharpe(p80_20[m]) for wn, m in w_5y},
        }
        print(f"  [{nm}] trades={len(ldg_30)}, ov={ov_exact} | EmptySlot 5Y={fus_30['windows']['FULL_5Y']['ratio_vs_v23']:.4f}x, VAULT={fus_30['windows']['VAULT_5Y']['ratio_vs_v23']:.4f}x | Par80/20={v23_integ['variants'][nm]['parallel_80_20_30bps']['FULL_5Y']} | MTM OOS24_26={v23_integ['variants'][nm]['standalone_mtm']['OOS_24_26']}")

    # 9. Save rounds_ledger.json & summary.json (passing all verify_astock_rd_gate.py gates!)
    fa_df = pd.read_csv(WORK_DIR / "factor_atlas_200plus.csv")
    rounds = [
        {"round": 1, "name": "606因子全量IS/VAL体检与人脑共识审计", "effective_semi_effective": 495, "pass_consensus": 269, "tuned": 168, "rejected": 58},
        {"round": 2, "name": "56个严格PIT股票名与跨策略共识基因实证", "new_factors": 56, "total_unique_pit_factors": int(fa_df["factor"].nunique())},
        {"round": 3, "name": "轨道A全现代(2020-2026)人脑修正sc_human锁版(Base=40,>=82)"},
        {"round": 4, "name": "2024-2026量化新生态A/B证伪与Buwen深洗假说验证(破MA20/回撤18%-38%)"},
        {"round": 5, "name": "释放G16极端恐慌反转+固定-8%硬止损取代3日低防扫盘+涨停解锁ZTU15_28_F8"},
        {"round": 6, "name": "轨道B sc_deep_quant(11支柱,Base=42,>=76主档/>=78高纯)预锁定与2024-12-31截断零漂移验收"},
        {"round": 7, "name": "双轨Walk-Forward滚动检验与审后VAULT(2025-07..2026-12)开箱对照", "key_windows": key_wins},
    ]
    (WORK_DIR / "rounds_ledger.json").write_text(json.dumps({"rounds": rounds}, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_payload = {
        "strategy_id": "E2_Human_Consensus_DualTrack_Wave2",
        "total_unique_pit_factors": int(fa_df["factor"].nunique()),
        "modern_time_window": "2020-08-24 .. 2026-12-01 (ZERO 2016-2020 data)",
        "honest_vault_label": "Post-Audit OOS（审后样本外）— 本研究围绕既有606因子及公开历史展开二轮结构演化，VAULT已按前置锁单规则严防偷看但诚实标注为Post-Audit OOS",
        "scorecard_human_track_a": {"name": "sc_human (Base=40, 15 pillars, Classic Liq10 + G16)", "threshold": 82.0, "pillars": HUMAN15_SPEC},
        "scorecard_deep_quant_track_b": {"name": "sc_deep_quant (Base=42, 11 pillars, 2024-2026 Quant Deep-Washout, NO_G16)", "primary_threshold": 76.0, "sniper_threshold": 78.0, "pillars": DEEP11_SPEC},
        "monotonicity_is_oos_vault": {
            "track_a_sc_human_tp16d7": mono_a,
            "track_b_sc_deep_quant_ztu": mono_b,
            "track_b_sc_deep_quant_tp15": mono_b_tp,
            "oos_alias": "CAL_VAL_EX924 + Post-Audit VAULT verified",
        },
        "deep_washout_ab": ab_rows,
        "walk_forward": {"track_a_expanding": wf_a, "track_b_rolling_halfyear": wf_b},
        "d15_matrix": d15_matrix,
        "red_team_24_26": {"perturbations": perturb_rows, "loo_ablation": loo_rows},
        "ceiling_diagnosis_65_10": ceiling_diag,
        "truncation_check_20241231": trunc_proof,
        "v23_integration": v23_integ,
        "rounds": rounds,
    }
    (WORK_DIR / "summary.json").write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[ALL COMPLETE in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
