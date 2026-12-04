#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_freeze_l44_iv.py — Freeze L4.4 specs & IS+VAL winner combo strictly on <= 2025-06-30 (ZERO VAULT)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L44 = Path(__file__).resolve().parent
sys.path.insert(0, str(L44))

from l44_common import (  # noqa: E402
    B1_SPEC, EX_C6, IS_HI, IS_LO, L44_CACHE, VAL_HI, VAL_LO, build_l43_ctx,
    build_l44_ctx, compute_best_comp_rk, compute_cscv_pbo,
    compute_daily_max_nonclx_sc, compute_row_sw2_flags, extract_row_0925_feats,
    load_gap_pct_only, load_l41_pool, load_px_hub, prepare_l41_extras,
    prepare_w10_features, score_l41_scheme, slice_d15_metrics,
)
from l44_schemes import BASE_SPECS, apply_l44_scheme  # noqa: E402
from l43_sim_engine import (  # noqa: E402
    build_l41_queue, eval_paired_diff_l43, prepare_ma5, run_l43_sim,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def build_paired_inputs_l44(
    df: pd.DataFrame, px: dict[str, Any], ds: np.ndarray, tie: np.ndarray, gap: np.ndarray,
    sc_base: np.ndarray, hd_base: np.ndarray, tier_base: np.ndarray,
    sc_new: np.ndarray, tier_new: np.ndarray,
    thr: float = 95.0, min_gap: float = -2.0, max_gap: float = 4.5,
) -> dict[str, np.ndarray]:
    """Build union-day Daily-Top1 & union-signal All-Signals paired diff arrays."""
    T = int(px["T"])
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    ent_ti = np.minimum(sig_ti + 1, T - 1)
    jj = df["j"].to_numpy(np.int32)
    buyable = (sig_ti + 1 < T - 1) & px["buyable_open"][ent_ti, jj] & (px["ao"][ent_ti, jj] > 0)
    sw_ok = (gap >= min_gap) & (gap <= max_gap) & buyable

    sig_o = (sc_base >= thr) & sw_ok
    sig_n = (sc_new >= thr) & sw_ok
    sig_u = sig_o | sig_n

    df_all = pd.DataFrame({
        "ds": ds[sig_u], "ent": ent_ti[sig_u], "jj": jj[sig_u],
        "hd_o": np.where(sig_o[sig_u], hd_base[sig_u], 0),
        "jj_o": np.where(sig_o[sig_u], jj[sig_u], -1),
        "hd_n": np.where(sig_n[sig_u], hd_base[sig_u], 0),
        "jj_n": np.where(sig_n[sig_u], jj[sig_u], -1),
    })

    df_o1 = pd.DataFrame({
        "ds": ds[sig_o], "tier": tier_base[sig_o], "sc": sc_base[sig_o], "tie": tie[sig_o],
        "ent": ent_ti[sig_o], "jj": jj[sig_o], "hd": hd_base[sig_o],
    }).sort_values(["ds", "tier", "sc", "tie"], ascending=[True, False, False, False], kind="mergesort").groupby("ds", sort=True).first()

    df_n1 = pd.DataFrame({
        "ds": ds[sig_n], "tier": tier_new[sig_n], "sc": sc_new[sig_n], "tie": tie[sig_n],
        "ent": ent_ti[sig_n], "jj": jj[sig_n], "hd": hd_base[sig_n],
    }).sort_values(["ds", "tier", "sc", "tie"], ascending=[True, False, False, False], kind="mergesort").groupby("ds", sort=True).first()

    all_ds = sorted(set(df_o1.index) | set(df_n1.index))
    n1 = len(all_ds)
    eo, jo, ho = np.zeros(n1, np.int32), np.full(n1, -1, np.int32), np.zeros(n1, np.int16)
    en, jn, hn = np.zeros(n1, np.int32), np.full(n1, -1, np.int32), np.zeros(n1, np.int16)
    for i, d_v in enumerate(all_ds):
        ro = df_o1.loc[d_v] if d_v in df_o1.index else None
        rn = df_n1.loc[d_v] if d_v in df_n1.index else None
        eo[i] = int(ro["ent"]) if ro is not None else int(rn["ent"])
        jo[i] = int(ro["jj"]) if ro is not None else -1
        ho[i] = int(ro["hd"]) if ro is not None else 0
        en[i] = int(rn["ent"]) if rn is not None else int(ro["ent"])
        jn[i] = int(rn["jj"]) if rn is not None else -1
        hn[i] = int(rn["hd"]) if rn is not None else 0

    return {
        "ds_a": df_all["ds"].to_numpy(),
        "ent_ao": df_all["ent"].to_numpy(np.int32), "jj_ao": df_all["jj_o"].to_numpy(np.int32), "hd_ao": df_all["hd_o"].to_numpy(np.int16),
        "ent_an": df_all["ent"].to_numpy(np.int32), "jj_an": df_all["jj_n"].to_numpy(np.int32), "hd_an": df_all["hd_n"].to_numpy(np.int16),
        "ds_1": np.array(all_ds), "ent_1o": eo, "jj_1o": jo, "hd_1o": ho, "ent_1n": en, "jj_1n": jn, "hd_1n": hn,
    }


def _eval_iv_spec(
    eid: str, sp: dict[str, Any], px: dict[str, Any], df: pd.DataFrame, gap: np.ndarray,
    feat: dict[str, Any], rf: dict[str, Any], ctx43: dict[str, Any], ctx44: dict[str, Any],
    ma5: np.ndarray, max_sc: np.ndarray, sc_base: np.ndarray, hd_base: np.ndarray,
    br_base: np.ndarray, rcnt_base: np.ndarray, tier_base: np.ndarray, def_rk: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    sc_cur, tier_cur, top_k = apply_l44_scheme(feat, rf, ctx43, ctx44, sc_base, br_base, rcnt_base, tier_base, sp, def_rk)
    qd = build_l41_queue(df, px, sc_cur, B1_SPEC["thr"], hd_base, br_base, feat["tie_ortho"], rcnt_base, tier_arr=tier_cur, end_cutoff=VAL_HI, top_k=top_k)
    riv = run_l43_sim(px, qd, ma5, ctx43, max_sc, IS_LO, VAL_HI, 30.0, B1_SPEC["thr"], sp["exit"], True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
    assert riv["n_code6_ties"] == 0, f"{eid} code6 tie violation"
    mi, mv, ma = slice_d15_metrics(riv, IS_LO, IS_HI, False), slice_d15_metrics(riv, VAL_LO, VAL_HI, True), slice_d15_metrics(riv, IS_LO, VAL_HI, True)
    pi = build_paired_inputs_l44(df, px, feat["ds"], feat["tie_ortho"], gap, sc_base, hd_base, tier_base, sc_cur, tier_cur, B1_SPEC["thr"], B1_SPEC["min_gap"], B1_SPEC["max_gap"])
    e0_exit = BASE_SPECS["E0"]["exit"]
    pda = eval_paired_diff_l43(px, ma5, ctx43, pi["ds_a"], pi["ent_ao"], pi["jj_ao"], pi["hd_ao"], pi["ent_an"], pi["jj_an"], pi["hd_an"], max_sc, max_sc, e0_exit, sp["exit"])
    pdt = eval_paired_diff_l43(px, ma5, ctx43, pi["ds_1"], pi["ent_1o"], pi["jj_1o"], pi["hd_1o"], pi["ent_1n"], pi["jj_1n"], pi["hd_1n"], max_sc, max_sc, e0_exit, sp["exit"])
    rec = {
        "label": sp["label"], "is_mult": mi["mult"], "val_mult": mv["mult"], "iv_mult": ma["mult"],
        "ex3_mult": ma["ex3_mult"], "mdd_pct": ma["mdd_pct"], "calmar": ma["calmar"], "n": ma["n"],
        "pd_top1_is": pdt["is"], "pd_top1_val": pdt["val_ex924"], "pd_top1_iv": pdt["iv"], "pd_all_iv": pda["iv"],
    }
    print(f"  {eid:4s} | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x IV={ma['mult']:5.2f}x(ex3={ma['ex3_mult']:5.2f}x,mdd={ma['mdd_pct']:5.1f}%,cal={ma['calmar']:4.2f},n={ma['n']:2d}) | T1_IV={pdt['iv']['d_mean_pp']:+5.3f}pp(chg={pdt['iv']['n_chg']:3d},wr={pdt['iv']['chg_wr_pct']:5.1f}%,ex1={pdt['iv']['d_ex1_pp']:+5.3f}pp) [IS={pdt['is']['d_mean_pp']:+5.3f},VAL={pdt['val_ex924']['d_mean_pp']:+5.3f}]")
    return rec, riv["daily_ret"]


def main() -> None:
    px = load_px_hub(VAL_HI)
    df = load_l41_pool("iv")
    assert str(df["date"].max()) <= VAL_HI, "VAULT leakage forbidden!"
    gap = load_gap_pct_only("iv")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc_base, hd_base, br_base, rcnt_base, tier_base = score_l41_scheme(feat, extras, B1_SPEC)
    ma5 = prepare_ma5(px)
    ctx43 = build_l43_ctx(px, VAL_HI)
    flags43 = compute_row_sw2_flags(df, ctx43)
    max_sc = compute_daily_max_nonclx_sc(df, sc_base, flags43["is_climax"], ctx43["T"], B1_SPEC["thr"])
    ctx44 = build_l44_ctx(px, ctx43, VAL_HI)
    rf = extract_row_0925_feats(df, ctx44)
    def_rk = compute_best_comp_rk(ctx44, rf)

    iv_summary: dict[str, Any] = {}
    daily_cols: list[np.ndarray] = []
    print("=== [L4.4 Stage 1: Strictly IS+VAL (<= 2025-06-30, ZERO VAULT)] ===")
    for eid, sp in BASE_SPECS.items():
        rec, dr = _eval_iv_spec(eid, sp, px, df, gap, feat, rf, ctx43, ctx44, ma5, max_sc, sc_base, hd_base, br_base, rcnt_base, tier_base, def_rk)
        iv_summary[eid] = rec
        daily_cols.append(dr)

    e0_iv = iv_summary["E0"]
    winners_by_grp: dict[str, list[str]] = {"M": [], "A": [], "S": []}
    for eid in BASE_SPECS:
        if eid == "E0":
            continue
        r = iv_summary[eid]
        beat_slot = (r["iv_mult"] > e0_iv["iv_mult"]) and (r["calmar"] >= e0_iv["calmar"] * 0.98)
        beat_pd = (r["pd_top1_iv"]["d_mean_pp"] > 0.0) and (r["pd_top1_iv"]["d_ex1_pp"] > 0.0) and (r["pd_top1_iv"]["n_chg"] > 0)
        if beat_slot and beat_pd:
            winners_by_grp[eid[0]].append(eid)

    print("IS+VAL winners passing BOTH slot(IV > E0 & Calmar>=0.98*E0) AND Top1 paired_diff (>0 mean & >0 ex1):", winners_by_grp)
    specs = dict(BASE_SPECS)
    active_grps = [g for g, lst in winners_by_grp.items() if lst]

    if len(active_grps) >= 2:
        best_per_grp = {g: max(winners_by_grp[g], key=lambda k: iv_summary[k]["iv_mult"]) for g in active_grps}
        combo_cfg: dict[str, Any] = {"m_mode": "none", "a_mode": "none", "s_mode": "none"}
        parts = []
        for g in ("M", "A", "S"):
            if g in best_per_grp:
                k = best_per_grp[g]
                parts.append(k)
                combo_cfg.update({ck: cv for ck, cv in BASE_SPECS[k]["cfg"].items() if ck not in ("m_mode", "a_mode", "s_mode") or cv != "none"})
        specs["C1"] = {"label": f"C1_ISVAL_Combo ({'+'.join(parts)})", "cfg": combo_cfg, "exit": BASE_SPECS["E0"]["exit"]}
        c1_status = f"COMBO_FROZEN: {'+'.join(parts)}"
        rec_c1, dr_c1 = _eval_iv_spec("C1", specs["C1"], px, df, gap, feat, rf, ctx43, ctx44, ma5, max_sc, sc_base, hd_base, br_base, rcnt_base, tier_base, def_rk)
        iv_summary["C1"] = rec_c1; daily_cols.append(dr_c1)
        if len(active_grps) >= 3:
            c2_cfg = {"m_mode": "none", "a_mode": "none", "s_mode": "none"}
            for g in ("M", "A"):
                c2_cfg.update({ck: cv for ck, cv in BASE_SPECS[best_per_grp[g]]["cfg"].items() if ck not in ("m_mode", "a_mode", "s_mode") or cv != "none"})
            p2 = [best_per_grp["M"], best_per_grp["A"]]
            specs["C2"] = {"label": f"C2_Parsimonious ({'+'.join(p2)})", "cfg": c2_cfg, "exit": BASE_SPECS["E0"]["exit"]}
            rec_c2, dr_c2 = _eval_iv_spec("C2", specs["C2"], px, df, gap, feat, rf, ctx43, ctx44, ma5, max_sc, sc_base, hd_base, br_base, rcnt_base, tier_base, def_rk)
            iv_summary["C2"] = rec_c2; daily_cols.append(dr_c2)
    else:
        c1_status = "NO_ISVAL_WINNER" if not active_grps else f"SINGLE_GROUP_ONLY ({winners_by_grp[active_grps[0]][0]})"

    pbo = compute_cscv_pbo(np.column_stack(daily_cols), S=8)
    print(f"C1 Freeze Verdict on IS+VAL: {c1_status} | CSCV PBO={pbo:.4f}")
    out = {"frozen_at_cutoff": VAL_HI, "c1_status": c1_status, "winners_by_grp": winners_by_grp, "cscv_pbo_iv": pbo, "specs": specs, "iv_summary": iv_summary}
    (L44_CACHE / "l44_frozen_specs.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
