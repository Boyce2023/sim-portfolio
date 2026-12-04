#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_freeze_l43_iv.py — Evaluate E0, A1..A2, B1..B3, C1..C2 on IS+VAL (<= 2025-06-30, ZERO VAULT) and freeze D1."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L43 = Path(__file__).resolve().parent
sys.path.insert(0, str(L43))

from l43_common import (  # noqa: E402
    B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, EX_C6, IS_HI, IS_LO, L43_CACHE,
    VAL_HI, VAL_LO, adjust_entry_scores, build_l43_ctx,
    compute_daily_max_nonclx_sc, compute_row_sw2_flags, load_gap_pct_only,
    load_l41_pool, load_px_hub, prepare_l41_extras, prepare_w10_features,
    score_l41_scheme, slice_d15_metrics, compute_cscv_pbo,
)
from l43_sim_engine import (  # noqa: E402
    build_l41_queue, eval_paired_diff_l43, prepare_ma5, run_l43_sim,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION"

BASE_SPECS: dict[str, dict[str, Any]] = {
    "E0": {
        "label": "E0: L4.1 B1 Baseline (Fixed Clocks + ThickTrail)",
        "entry": {"entry_mode": "none"},
        "exit": {"exit_mode": "e0", **EX_C6},
    },
    "A1": {
        "label": "A1_EntryVeto_Climax (SW2 ex10>=10%&amt>=2.2 OR ex10>=5%&amt>=2.5)",
        "entry": {"entry_mode": "a1_veto"},
        "exit": {"exit_mode": "e0", **EX_C6},
    },
    "A2": {
        "label": "A2_EntrySoftPen_Climax (Clx-6 / InfoWeak-4 / Brk-3, cap-8)",
        "entry": {"entry_mode": "a2_soft", "pen_clx": 6.0, "pen_iw": 4.0, "pen_brk": 3.0, "pen_cap": 8.0},
        "exit": {"exit_mode": "e0", **EX_C6},
    },
    "B1": {
        "label": "B1_EarlyHarvest_Climax (age>=4 & cr>=8% & SW2 Climax/InfoBrk)",
        "entry": {"entry_mode": "none"},
        "exit": {"exit_mode": "b1_harvest", **EX_C6},
    },
    "B2": {
        "label": "B2_HealthExtend_5d (at H_base cr>=5%&SW2 healthy -> max +5d)",
        "entry": {"entry_mode": "none"},
        "exit": {"exit_mode": "b2_extend", **EX_C6, "b2_max_ext": 5},
    },
    "B3": {
        "label": "B3_Harvest_Plus_HealthExt (B1 + B2)",
        "entry": {"entry_mode": "none"},
        "exit": {"exit_mode": "b3_combo", **EX_C6, "b2_max_ext": 5},
    },
    "C1": {
        "label": "C1_E0_StagnantSwitch (>=5d & cr<+2% & B1>=105 non-climax)",
        "entry": {"entry_mode": "none"},
        "exit": {"exit_mode": "c_switch", **EX_C6, "switch_sc": 105.0, "stag_min_age": 5, "stag_max_ret": 0.02, "stag_strict_lt": True},
    },
    "C2": {
        "label": "C2_E0_StagnantSwitch_Strict (>=5d & cr<=0% & B1>=108 non-climax)",
        "entry": {"entry_mode": "none"},
        "exit": {"exit_mode": "c_switch", **EX_C6, "switch_sc": 108.0, "stag_min_age": 5, "stag_max_ret": 0.00, "stag_strict_lt": False},
    },
}


def build_paired_inputs(
    df: pd.DataFrame, ds: np.ndarray, tie: np.ndarray, gap: np.ndarray,
    sc_base: np.ndarray, hd_base: np.ndarray, tier_base: np.ndarray,
    sc_new: np.ndarray, thr: float = 95.0, min_gap: float = -2.0, max_gap: float = 4.5,
) -> dict[str, np.ndarray]:
    sig_old = (sc_base >= thr) & (gap >= min_gap) & (gap <= max_gap)
    sig_new = (sc_new >= thr) & (gap >= min_gap) & (gap <= max_gap)

    df_old_all = pd.DataFrame({
        "ds": ds[sig_old], "tier": tier_base[sig_old], "sc": sc_base[sig_old], "tie": tie[sig_old],
        "ent": df["sig_ti"].to_numpy(np.int32)[sig_old] + 1,
        "jj": df["j"].to_numpy(np.int32)[sig_old], "hd": hd_base[sig_old],
        "new_ok": sig_new[sig_old],
    })
    df_old_t1 = df_old_all.sort_values(["ds", "tier", "sc", "tie"], ascending=[True, False, False, False], kind="mergesort").groupby("ds", sort=True).first().reset_index()

    df_new_sub = pd.DataFrame({
        "ds": ds[sig_new], "tier": tier_base[sig_new], "sc": sc_new[sig_new], "tie": tie[sig_new],
        "ent": df["sig_ti"].to_numpy(np.int32)[sig_new] + 1,
        "jj": df["j"].to_numpy(np.int32)[sig_new], "hd": hd_base[sig_new],
    })
    df_new_t1 = df_new_sub.sort_values(["ds", "tier", "sc", "tie"], ascending=[True, False, False, False], kind="mergesort").groupby("ds", sort=True).first().reset_index()
    new_map = {str(r.ds): (int(r.ent), int(r.jj), int(r.hd)) for r in df_new_t1.itertuples(index=False)}

    ent_1n = np.zeros(len(df_old_t1), dtype=np.int32)
    jj_1n = np.full(len(df_old_t1), -1, dtype=np.int32)
    hd_1n = np.zeros(len(df_old_t1), dtype=np.int16)
    for i, r in enumerate(df_old_t1.itertuples(index=False)):
        e_v, j_v, h_v = new_map.get(str(r.ds), (int(r.ent), -1, 0))
        ent_1n[i], jj_1n[i], hd_1n[i] = e_v, j_v, h_v

    return {
        "ds_a": df_old_all["ds"].to_numpy(),
        "ent_ao": df_old_all["ent"].to_numpy(np.int32), "jj_ao": df_old_all["jj"].to_numpy(np.int32), "hd_ao": df_old_all["hd"].to_numpy(np.int16),
        "ent_an": df_old_all["ent"].to_numpy(np.int32),
        "jj_an": np.where(df_old_all["new_ok"].to_numpy(), df_old_all["jj"].to_numpy(np.int32), -1),
        "hd_an": np.where(df_old_all["new_ok"].to_numpy(), df_old_all["hd"].to_numpy(np.int16), 0),
        "ds_1": df_old_t1["ds"].to_numpy(),
        "ent_1o": df_old_t1["ent"].to_numpy(np.int32), "jj_1o": df_old_t1["jj"].to_numpy(np.int32), "hd_1o": df_old_t1["hd"].to_numpy(np.int16),
        "ent_1n": ent_1n, "jj_1n": jj_1n, "hd_1n": hd_1n,
    }


def main() -> None:
    px = load_px_hub(VAL_HI)
    df = load_l41_pool("iv")
    assert str(df["date"].max()) <= VAL_HI, "VAULT leakage forbidden!"
    gap = load_gap_pct_only("iv")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc_base, hd_base, br_base, rcnt_base, tier_base = score_l41_scheme(feat, extras, B1_SPEC)
    ma5_arr = prepare_ma5(px)
    ctx = build_l43_ctx(px, VAL_HI)
    flags = compute_row_sw2_flags(df, ctx)
    max_sc_base = compute_daily_max_nonclx_sc(df, sc_base, flags["is_climax"], ctx["T"], B1_SPEC["thr"])

    cfg_e0 = BASE_SPECS["E0"]["exit"]
    iv_summary: dict[str, Any] = {}
    daily_cols: list[np.ndarray] = []

    print("=== [L4.3 Stage 1: Strictly IS+VAL (<= 2025-06-30, ZERO VAULT)] ===")
    for eid, sp in BASE_SPECS.items():
        sc_cur = adjust_entry_scores(sc_base, flags, sp["entry"])
        max_sc_cur = max_sc_base if sp["entry"]["entry_mode"] == "none" else compute_daily_max_nonclx_sc(df, sc_cur, flags["is_climax"], ctx["T"], B1_SPEC["thr"])
        qd = build_l41_queue(df, px, sc_cur, B1_SPEC["thr"], hd_base, br_base, feat["tie_ortho"], rcnt_base, tier_arr=tier_base, end_cutoff=VAL_HI)
        riv = run_l43_sim(px, qd, ma5_arr, ctx, max_sc_cur, IS_LO, VAL_HI, 30.0, B1_SPEC["thr"], sp["exit"], True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
        assert riv["n_code6_ties"] == 0, f"{eid} code6 tie violation"

        mi = slice_d15_metrics(riv, IS_LO, IS_HI, False)
        mv = slice_d15_metrics(riv, VAL_LO, VAL_HI, True)
        ma = slice_d15_metrics(riv, IS_LO, VAL_HI, True)
        pi = build_paired_inputs(df, feat["ds"], feat["tie_ortho"], gap, sc_base, hd_base, tier_base, sc_cur, B1_SPEC["thr"], B1_SPEC["min_gap"], B1_SPEC["max_gap"])
        pda = eval_paired_diff_l43(px, ma5_arr, ctx, pi["ds_a"], pi["ent_ao"], pi["jj_ao"], pi["hd_ao"], pi["ent_an"], pi["jj_an"], pi["hd_an"], max_sc_base, max_sc_cur, cfg_e0, sp["exit"])
        pdt = eval_paired_diff_l43(px, ma5_arr, ctx, pi["ds_1"], pi["ent_1o"], pi["jj_1o"], pi["hd_1o"], pi["ent_1n"], pi["jj_1n"], pi["hd_1n"], max_sc_base, max_sc_cur, cfg_e0, sp["exit"])

        daily_cols.append(riv["daily_ret"])
        iv_summary[eid] = {
            "label": sp["label"], "is_mult": mi["mult"], "val_mult": mv["mult"], "iv_mult": ma["mult"],
            "ex3_mult": ma["ex3_mult"], "mdd_pct": ma["mdd_pct"], "calmar": ma["calmar"], "n": ma["n"],
            "pd_top1_is": pdt["is"], "pd_top1_val": pdt["val_ex924"], "pd_top1_iv": pdt["iv"], "pd_all_iv": pda["iv"],
        }
        print(
            f"  {eid:3s} | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x IV={ma['mult']:5.2f}x(ex3={ma['ex3_mult']:5.2f}x,mdd={ma['mdd_pct']:5.1f}%,cal={ma['calmar']:4.2f},n={ma['n']:2d})"
            f" | T1_IV={pdt['iv']['d_mean_pp']:+5.3f}pp (chg={pdt['iv']['n_chg']},wr={pdt['iv']['chg_wr_pct']:5.1f}%,ex1={pdt['iv']['d_ex1_pp']:+5.3f}pp)"
            f" [IS={pdt['is']['d_mean_pp']:+5.3f},VAL={pdt['val_ex924']['d_mean_pp']:+5.3f}]"
        )

    e0_iv = iv_summary["E0"]
    winners_by_grp: dict[str, list[str]] = {"A": [], "B": [], "C": []}
    for eid in ("A1", "A2", "B1", "B2", "B3", "C1", "C2"):
        r = iv_summary[eid]
        beat_slot = (r["iv_mult"] > e0_iv["iv_mult"]) and (r["calmar"] >= e0_iv["calmar"] * 0.98)
        beat_pd = (r["pd_top1_iv"]["d_mean_pp"] > 0.0) and (r["pd_top1_iv"]["n_chg"] > 0)
        if beat_slot and beat_pd:
            winners_by_grp[eid[0]].append(eid)

    print("IS+VAL winners passing BOTH slot(IV > E0 & Calmar>=0.98*E0) AND Top1 paired_diff > 0:", winners_by_grp)

    specs = dict(BASE_SPECS)
    active_grps = [g for g, lst in winners_by_grp.items() if lst]
    if len(active_grps) >= 2:
        # Pick best per group by IV mult
        best_a = max(winners_by_grp["A"], key=lambda k: iv_summary[k]["iv_mult"]) if winners_by_grp["A"] else None
        best_b = max(winners_by_grp["B"], key=lambda k: iv_summary[k]["iv_mult"]) if winners_by_grp["B"] else None
        best_c = max(winners_by_grp["C"], key=lambda k: iv_summary[k]["iv_mult"]) if winners_by_grp["C"] else None
        ent_cfg = dict(BASE_SPECS[best_a]["entry"]) if best_a else {"entry_mode": "none"}
        ex_cfg = {"exit_mode": "combo" if best_b and best_c else BASE_SPECS[best_b or best_c]["exit"]["exit_mode"], **EX_C6}
        if best_b:
            ex_cfg.update({k: v for k, v in BASE_SPECS[best_b]["exit"].items() if k != "exit_mode"})
            ex_cfg["use_b1"] = BASE_SPECS[best_b]["exit"]["exit_mode"] in ("b1_harvest", "b3_combo")
            ex_cfg["use_b2"] = BASE_SPECS[best_b]["exit"]["exit_mode"] in ("b2_extend", "b3_combo")
        if best_c:
            ex_cfg.update({k: v for k, v in BASE_SPECS[best_c]["exit"].items() if k != "exit_mode"})
        parts = [x for x in (best_a, best_b, best_c) if x]
        specs["D1"] = {"label": f"D1_ISVAL_Combo ({'+'.join(parts)})", "entry": ent_cfg, "exit": ex_cfg}
        d1_status = f"COMBO_FROZEN: {'+'.join(parts)}"
    elif len(active_grps) == 1:
        only_lst = winners_by_grp[active_grps[0]]
        best_one = max(only_lst, key=lambda k: iv_summary[k]["iv_mult"])
        d1_status = f"SINGLE_GROUP_ONLY ({best_one}) -> NO_CROSS_GROUP_COMBO"
    else:
        d1_status = "NO_ISVAL_WINNER"

    print(f"D1 Freeze Verdict on IS+VAL: {d1_status}")
    pbo = compute_cscv_pbo(np.column_stack(daily_cols), S=8)
    print(f"CSCV PBO on IS+VAL across {len(daily_cols)} specs: {pbo:.4f}")
    out = {"frozen_at_cutoff": VAL_HI, "d1_status": d1_status, "winners_by_grp": winners_by_grp, "cscv_pbo_iv": pbo, "specs": specs, "iv_summary": iv_summary}
    (L43_CACHE / "l43_frozen_specs.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
