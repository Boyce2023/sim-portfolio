#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_blind_unbox_l44b.py — Single Blind VAULT Unboxing & Five-Gate Audit for L4.4-B."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L44B = Path(__file__).resolve().parent
if str(L44B) not in sys.path:
    sys.path.insert(0, str(L44B))

from l44b_audit import build_vault_trades_diff, run_loo_ablation, run_mc50_and_25pct, verify_l44b_trunc_parity  # noqa: E402
from l44b_common import (  # noqa: E402
    ANCHORS_12, CUTOFF_924_HI, CUTOFF_924_LO, EX_C6, FORBIDDEN_FWD_COLS,
    FORBIDDEN_OLD_SHELLS, IS_HI, IS_LO, L44B_CACHE, VAL_HI, VAL_LO, VLT_HI,
    VLT_LO, build_l41_queue, build_t2_theme_mats, load_gap_pct_only,
    load_l41_fwd, load_l41_mkt_ew, load_l41_pool, load_px_hub,
    prepare_l41_extras, prepare_w10_features, rss_mb, run_l41_sim,
    slice_d15_metrics,
)
from l44b_paired import compute_top1_paired_diff  # noqa: E402
from l44b_project import build_d5_open0925, project_t2_atoms_to_df  # noqa: E402
from l44b_scorers import score_l44b_scheme  # noqa: E402
from step1a_iv_diagnostics import eval_daily_top1_ew  # noqa: E402
from w10_audit_helpers import branch_breakdown, verify_raw_trades  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"

MODELS = ["E0", "D_CLEAN", "D_STAGE", "D_BRANCH", "D_OPEN", "D_SPARSE2", "D_SPARSE2_OPEN"]
RECENT_3Y_LO = "2024-01-01"
RECENT_1Y_LO = "2025-12-03"


def main() -> None:
    t0 = time.time()
    iv_chk = json.loads((L44B_CACHE / "l44b_iv_check.json").read_text())

    px = load_px_hub(VLT_HI)
    df = load_l41_pool("full")
    assert FORBIDDEN_FWD_COLS.isdisjoint(set(df.columns))
    assert FORBIDDEN_OLD_SHELLS.isdisjoint(set(df.columns))
    fwd = load_l41_fwd("full")
    mkt_df = load_l41_mkt_ew("full")
    gap = load_gap_pct_only("full")
    feat = prepare_w10_features(df, px)
    tctx = build_t2_theme_mats(px, VLT_HI)
    proj = project_t2_atoms_to_df(df, tctx)
    d5 = build_d5_open0925(px, tctx, df, proj)
    del tctx
    gc.collect()

    ds = feat["ds"]
    msk_is = (ds >= IS_LO) & (ds <= IS_HI)
    msk_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
    msk_vlt = (ds >= VLT_LO) & (ds <= VLT_HI)
    msk_full = msk_is | msk_val | msk_vlt
    fwd_cols = {h: fwd[f"fwd_{h}d"].to_numpy(float) for h in (5, 8, 10, 15, 20)}
    mkt_maps = {h: dict(zip(mkt_df["date"].astype(str), mkt_df[f"ew_{h}d"].astype(float))) for h in (5, 8, 10, 15, 20)}
    c3_vlt_mult = round(float(slice_d15_metrics(
        {"dates": px["dates"], "daily_ret": np.zeros(px["T"]), "held_frac": np.zeros(px["T"]), "trades": pd.DataFrame(), "c300": px["c300_c"]},
        VLT_LO, VLT_HI, False,
    )["csi300_mult"]), 4)

    sc_e0, hd_e0, br_e0, _, _ = score_l44b_scheme(feat, proj, d5, "E0")
    results: dict[str, Any] = {}
    full_trades: dict[str, pd.DataFrame] = {}
    rows_matrix: list[dict[str, Any]] = []
    pd_rows: list[dict[str, Any]] = []

    print("=== [1. Single Blind VAULT Unboxing: L4.4-B (E0 + 6 Challengers)] ===")
    for mid in MODELS:
        sc, hd, br, rc, tr = score_l44b_scheme(feat, proj, d5, mid)
        qd = build_l41_queue(df, px, sc, 95.0, hd, br, feat["tie_ortho"], rc, tier_arr=tr, end_cutoff=VLT_HI)
        r30 = run_l41_sim(px, qd, IS_LO, VLT_HI, 30.0, 95.0, EX_C6, {}, True, -2.0, 4.5)
        r30_in = run_l41_sim(px, qd, IS_LO, VLT_HI, 30.0, 95.0, EX_C6, {}, False, -2.0, 4.5)
        r80 = run_l41_sim(px, qd, IS_LO, VLT_HI, 80.0, 95.0, EX_C6, {}, True, -2.0, 4.5)
        r120 = run_l41_sim(px, qd, IS_LO, VLT_HI, 120.0, 95.0, EX_C6, {}, True, -2.0, 4.5)
        assert r30["n_code6_ties"] == 0, f"{mid} code6 tie violation"
        full_trades[mid] = r30["trades"]

        m_full = slice_d15_metrics(r30, IS_LO, VLT_HI, True)
        m_incl = slice_d15_metrics(r30_in, IS_LO, VLT_HI, False)
        m_is = slice_d15_metrics(r30, IS_LO, IS_HI, False)
        m_val = slice_d15_metrics(r30, VAL_LO, VAL_HI, True)
        m_vlt = slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
        m_3y = slice_d15_metrics(run_l41_sim(px, qd, RECENT_3Y_LO, VLT_HI, 30.0, 95.0, EX_C6, {}, True, -2.0, 4.5), RECENT_3Y_LO, VLT_HI, True)
        m_1y = slice_d15_metrics(run_l41_sim(px, qd, RECENT_1Y_LO, VLT_HI, 30.0, 95.0, EX_C6, {}, True, -2.0, 4.5), RECENT_1Y_LO, VLT_HI, True)
        m80_f, m80_v = slice_d15_metrics(r80, IS_LO, VLT_HI, True), slice_d15_metrics(r80, VLT_LO, VLT_HI, True)
        m120_f, m120_v = slice_d15_metrics(r120, IS_LO, VLT_HI, True), slice_d15_metrics(r120, VLT_LO, VLT_HI, True)

        if mid == "E0":
            assert abs(m_full["mult"] - 115.49) < 0.05 and abs(m_incl["mult"] - 167.29) < 0.05 and abs(m_vlt["mult"] - 2.80) < 0.02, f"E0 anchor mismatch: {m_full['mult']}, {m_incl['mult']}, {m_vlt['mult']}"

        yr_m = {str(yr): slice_d15_metrics(run_l41_sim(px, qd, f"{yr}-01-01", "2026-12-02" if yr == 2026 else f"{yr}-12-31", 30.0, 95.0, EX_C6, {}, True, -2.0, 4.5), f"{yr}-01-01", "2026-12-02" if yr == 2026 else f"{yr}-12-31", yr == 2024)["mult"] for yr in range(2021, 2027)}
        anc_m = [slice_d15_metrics(run_l41_sim(px, qd, sd, VLT_HI, 30.0, 95.0, EX_C6, {}, True, -2.0, 4.5), sd, VLT_HI, True)["mult"] for sd in ANCHORS_12]

        t1_is = eval_daily_top1_ew(sc, feat["tie_ortho"], gap, ds, br, hd, fwd_cols, mkt_maps, 95.0, -2.0, 4.5, msk_is)
        t1_val = eval_daily_top1_ew(sc, feat["tie_ortho"], gap, ds, br, hd, fwd_cols, mkt_maps, 95.0, -2.0, 4.5, msk_val)
        t1_vlt = eval_daily_top1_ew(sc, feat["tie_ortho"], gap, ds, br, hd, fwd_cols, mkt_maps, 95.0, -2.0, 4.5, msk_vlt)
        t1_full = eval_daily_top1_ew(sc, feat["tie_ortho"], gap, ds, br, hd, fwd_cols, mkt_maps, 95.0, -2.0, 4.5, msk_full)

        pd_s, _ = compute_top1_paired_diff(px, df, ds, feat["tie_ortho"], gap, sc_e0, hd_e0, br_e0, sc, hd, br, include_vault=True)
        raw_aud = verify_raw_trades(r30["trades"], 30.0)
        assert raw_aud["same_day_swaps"] == 0 and raw_aud["vol_violations"] == 0

        results[mid] = {
            "slot_30_full": m_full, "full_incl924": m_incl, "slot_30_is": m_is, "slot_30_val": m_val, "slot_30_vlt": m_vlt,
            "recent_3y": m_3y, "recent_1y": m_1y, "slot_80_full": m80_f["mult"], "slot_80_vlt": m80_v["mult"],
            "slot_120_full": m120_f["mult"], "slot_120_vlt": m120_v["mult"], "yearly_mult": yr_m,
            "anchors_12": {"mults": anc_m, "min": round(min(anc_m), 4), "med": round(float(np.median(anc_m)), 4), "max": round(max(anc_m), 4)},
            "top1_ew": {"is": t1_is, "val": t1_val, "vlt": t1_vlt, "full": t1_full},
            "paired_diff": pd_s, "branches_full": branch_breakdown(r30["trades"], IS_LO, VLT_HI),
            "branches_vlt": branch_breakdown(r30["trades"], VLT_LO, VLT_HI), "raw_audit": raw_aud,
        }
        rows_matrix.append({
            "model_id": mid, "full_30_mult": m_full["mult"], "full_incl924_mult": m_incl["mult"],
            "full_ex3": m_full["ex3_mult"], "full_ex5": m_full["ex5_mult"], "full_mdd_pct": m_full["mdd_pct"],
            "full_calmar": m_full["calmar"], "full_cagr_pct": m_full["cagr_pct"], "full_wr_pct": m_full["wr_pct"],
            "full_pnl_ratio": m_full["pnl_ratio"], "full_c300_excess_pct": m_full["csi300_excess_pct"], "full_n": m_full["n"],
            "is_30_mult": m_is["mult"], "val_30_mult": m_val["mult"], "vlt_30_mult": m_vlt["mult"],
            "vlt_ex3": m_vlt["ex3_mult"], "vlt_mdd_pct": m_vlt["mdd_pct"], "vlt_calmar": m_vlt["calmar"],
            "vlt_n": m_vlt["n"], "vlt_wr_pct": m_vlt["wr_pct"], "vlt_pnl_ratio": m_vlt["pnl_ratio"],
            "vlt_mean_pct": m_vlt["mean_pct"], "vlt_c300_excess_pct": m_vlt["csi300_excess_pct"],
            "rec3y_mult": m_3y["mult"], "rec3y_excess_pct": m_3y["csi300_excess_pct"],
            "rec1y_mult": m_1y["mult"], "rec1y_excess_pct": m_1y["csi300_excess_pct"],
            "t1_is_pct": t1_is["mean"], "t1_val_pct": t1_val["mean"], "t1_vlt_pct": t1_vlt["mean"],
            "t1_vlt_alpha": t1_vlt["alpha"], "t1_full_pct": t1_full["mean"], "t1_full_alpha": t1_full["alpha"],
            "anc12_min": results[mid]["anchors_12"]["min"], "anc12_med": results[mid]["anchors_12"]["med"],
            "full_80_mult": m80_f["mult"], "vlt_80_mult": m80_v["mult"], "full_120_mult": m120_f["mult"], "vlt_120_mult": m120_v["mult"],
        })
        for sl_nm in ("is", "val_ex924", "iv", "vault"):
            pd_rows.append({"model_id": mid, "slice": sl_nm, **pd_s[sl_nm]})
        pv = pd_s["vault"]
        print(
            f"  {mid:14s} | FULL={m_full['mult']:6.2f}x(in924={m_incl['mult']:6.2f}x,mdd={m_full['mdd_pct']:5.1f}%,cal={m_full['calmar']:4.2f})"
            f" | VLT={m_vlt['mult']:4.2f}x(ex3={m_vlt['ex3_mult']:4.2f}x,mdd={m_vlt['mdd_pct']:5.1f}%,n={m_vlt['n']:2d})"
            f" | T1_VLT={t1_vlt['mean']:+.2f}%(a={t1_vlt['alpha']:+.2f}%) | PD_VLT: chg={pv['n_chg']:2d} d={pv['d_chg_pct']:+.2f}%(wr={pv['chg_wr_pct']:4.1f}%)"
        )

    print("\n=== [2. 50x Random Day-Drop + +-10% Joint MC & 30x +-25% Perturbation] ===")
    mc_summary, p25_summary = run_mc50_and_25pct(MODELS, df, px, feat, proj, d5, results, c3_vlt_mult)
    for mid in MODELS:
        ms = mc_summary[mid]
        p25 = p25_summary.get(mid, {})
        print(f"  MC {mid:14s}: nom={ms['nom_full']:6.2f}x -> med={ms['full_med']:6.2f}x (ret={ms['retention_pct']:5.1f}%) | VLT_med={ms['vlt_med']:4.2f}x (>C300:{ms['vlt_beat_c300_pct']:5.1f}%) | p25_pert={p25}")

    print("\n=== [3. Leave-One-Out Ablation on D_OPEN & D_SPARSE2_OPEN] ===", flush=True)
    loo_rows = run_loo_ablation(df, px, feat, proj, d5, gap, compute_top1_paired_diff)
    for r in loo_rows:
        print(f"  {r['base_model']:14s} | {r['ablation']:16s}: FULL={r['full_mult']:6.2f}x VLT={r['vlt_mult']:4.2f}x | PD_IV={r['pd_iv_d_pct']:+.2f}%({r['pd_iv_chg']}) PD_VLT={r['pd_vlt_d_pct']:+.2f}%({r['pd_vlt_chg']})")

    vlt_diff_df = build_vault_trades_diff(MODELS, full_trades)
    vlt_diff_df.to_csv(L44B / "vault_trades_diff.csv", index=False)
    for mid, tdf in full_trades.items():
        tdf.to_csv(L44B_CACHE / f"trades_{mid}.csv", index=False)

    del df, fwd, feat, proj, d5, px, mkt_df
    gc.collect()
    trunc_parity = verify_l44b_trunc_parity(MODELS, full_trades)
    print(f"\n=== [4. 2024/12/31 Physical Truncation Parity] ===\n  all_exact={all(v['exact_match'] for v in trunc_parity.values())} | max_diff={max(v['max_ret_diff'] for v in trunc_parity.values())}")
    assert all(v["exact_match"] for v in trunc_parity.values()), f"Truncation parity FAILED: {trunc_parity}"

    pd.DataFrame(rows_matrix).to_csv(L44B / "showdown_matrix.csv", index=False)
    pd.DataFrame(pd_rows).to_csv(L44B / "paired_diff.csv", index=False)
    summary_obj = {
        "frozen_at_cutoff": VAL_HI, "cscv_pbo_iv": iv_chk["pbo"], "csi300_vlt_mult": c3_vlt_mult,
        "results": results, "mc_50": mc_summary, "pert_25pct": p25_summary,
        "loo_ablation": loo_rows, "trunc_parity": trunc_parity,
        "runtime_sec": round(time.time() - t0, 1), "peak_rss_mb": rss_mb(),
    }
    (L44B / "summary.json").write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False))
    print(f"\n[L4.4-B BLIND UNBOX DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
