#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_blind_unbox_l42.py — Single Blind VAULT Unboxing & Full Forensic Audit for L4.2."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L42 = Path(__file__).resolve().parent
sys.path.insert(0, str(L42))

from l42_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, FORBIDDEN_FWD_COLS,
    FORBIDDEN_OLD_SHELLS, IS_HI, IS_LO, L42_CACHE, VAL_HI, VAL_LO, VLT_HI,
    VLT_LO, build_exit_ctx, load_l41_fwd, load_l41_pool, load_px_hub,
    prepare_l41_extras, prepare_w10_features, rss_mb, score_l41_scheme,
    slice_d15_metrics,
)
from l42_sim_engine import (  # noqa: E402
    build_l41_queue, eval_l42_paired_diff, eval_single_signal_l42,
    prepare_ext_siphon, prepare_px_tech, run_l42_sim,
)
from w10_audit_helpers import branch_breakdown, verify_raw_trades  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def verify_l42_trunc_parity(
    specs: dict[str, dict[str, Any]], full_trades: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    px_tr = load_px_hub("2024-12-31")
    df_tr = load_l41_pool("trunc")
    feat_tr = prepare_w10_features(df_tr, px_tr)
    ext_tr = prepare_l41_extras(df_tr)
    sc_t, hd_t, br_t, rc_t, tr_t = score_l41_scheme(feat_tr, ext_tr, B1_SPEC)
    qd_t = build_l41_queue(df_tr, px_tr, sc_t, B1_SPEC["thr"], hd_t, br_t, feat_tr["tie_ortho"], rc_t, tier_arr=tr_t, end_cutoff="2024-12-31")
    tech_t = prepare_px_tech(px_tr)
    ctx_t = build_exit_ctx(px_tr, "2024-12-31")
    siph_t = prepare_ext_siphon(ctx_t, df_tr, sc_t)

    out: dict[str, Any] = {}
    for eid, sp in specs.items():
        rt = run_l42_sim(px_tr, qd_t, tech_t, ctx_t, siph_t, IS_LO, "2024-12-31", 30.0, B1_SPEC["thr"], sp["cfg"], True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
        tr_trunc = rt["trades"]
        tr_trunc = tr_trunc[tr_trunc["exit_reason"] != "HOLDING_OPEN_EOD"] if not tr_trunc.empty else tr_trunc
        tr_f = full_trades[eid]
        tr_f = tr_f[(tr_f["exit_date"].astype(str) <= "2024-12-31") & (tr_f["exit_reason"] != "HOLDING_OPEN_EOD")] if not tr_f.empty else tr_f
        same_n = len(tr_trunc) == len(tr_f)
        max_d, same_tk, same_dt = 0.0, False, False
        if same_n and len(tr_trunc) > 0:
            same_tk = bool((tr_trunc["code"].to_numpy() == tr_f["code"].to_numpy()).all())
            same_dt = bool((tr_trunc["entry_date"].to_numpy() == tr_f["entry_date"].to_numpy()).all())
            max_d = float(np.max(np.abs(tr_trunc["ret"].to_numpy(float) - tr_f["ret"].to_numpy(float))))
        out[eid] = {"n_trunc": int(len(tr_trunc)), "n_full": int(len(tr_f)), "exact_match": bool(same_n and same_tk and same_dt and max_d < 1e-6), "max_ret_diff": round(max_d, 8)}
    return out


def build_vault_winners_table(
    px: dict[str, Any], tech: dict[str, np.ndarray], ctx: dict[str, Any], siph: dict[str, np.ndarray],
    e0_trades: pd.DataFrame, specs: dict[str, dict[str, Any]], full_trades: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compare all VAULT E0 trades (paired entry + actual single-slot status) across all exit schemes."""
    vlt = e0_trades[e0_trades["entry_date"].astype(str) >= VLT_LO].copy().reset_index(drop=True)
    if vlt.empty:
        return pd.DataFrame()
    ent_v = vlt["ent_t"].to_numpy(np.int32)
    jj_v = np.array([px["c2m"][str(c).zfill(6)] for c in vlt["code"]], dtype=np.int32)
    h_v = np.array([{"POL": 15, "US": 20, "SG": 10, "PB": 10, "ROT": 8}[s] for s in vlt["strat"]], dtype=np.int16)

    out_rows = []
    paired_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    slot_lookup: dict[str, dict[tuple[str, str], tuple[int, float, str]]] = {}
    for eid, sp in specs.items():
        paired_cache[eid] = eval_single_signal_l42(px, tech, ctx, siph, ent_v, jj_v, h_v, sp["cfg"])
        tr_s = full_trades[eid]
        mp: dict[tuple[str, str], tuple[int, float, str]] = {}
        for r in tr_s.itertuples(index=False):
            mp[(str(r.entry_date), str(r.code).zfill(6))] = (int(r.hold_days), float(r.ret_pct), str(r.exit_reason))
        slot_lookup[eid] = mp

    for idx, r in vlt.iterrows():
        key = (str(r.entry_date), str(r.code).zfill(6))
        row: dict[str, Any] = {
            "entry_date": r["entry_date"], "code": str(r["code"]).zfill(6), "name": str(r["name"]),
            "strat": r["strat"], "sw2": r["sw2"], "score": round(float(r["score"]), 2),
            "e0_hold": int(r["hold_days"]), "e0_ret_pct": float(r["ret_pct"]),
            "e0_peak_pct": float(r["peak_held_pct"]), "e0_reason": str(r["exit_reason"]),
        }
        for eid in specs:
            if eid == "E0":
                continue
            rets_e, hds_e, rsns_e = paired_cache[eid]
            row[f"{eid}_pair_hold"] = int(hds_e[idx])
            row[f"{eid}_pair_ret_pct"] = round(float(rets_e[idx]) * 100.0, 2)
            row[f"{eid}_pair_reason"] = str(rsns_e[idx])
            if key in slot_lookup[eid]:
                sh, sr, srs = slot_lookup[eid][key]
                row[f"{eid}_slot_status"] = f"CAUGHT({sh}d,{sr:+.1f}%,{srs})"
            else:
                row[f"{eid}_slot_status"] = "SKIPPED_SLOT_BUSY"
        out_rows.append(row)
    return pd.DataFrame(out_rows)


def _perturb_cfg(cfg: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    out = dict(cfg)
    pk_s = float(rng.uniform(0.9, 1.1))
    dd_s = float(rng.uniform(0.9, 1.1))
    if out.get("mode") == "e0":
        out["harv_pk"] = float(out["harv_pk"]) * pk_s
        out["harv_dd"] = float(out["harv_dd"]) * dd_s
    else:
        for k in ("launch_thr", "flat_cr", "tier2_pk", "tier2_dd", "crash_r1", "crash_r2", "cliff_dd", "ext_t4_thr", "t4_gap", "own_fade_t4"):
            if k in out and out[k] is not None:
                out[k] = float(out[k]) * float(rng.uniform(0.9, 1.1))
    return out


def main() -> None:
    t0 = time.time()
    frozen = json.loads((L42_CACHE / "l42_frozen_specs.json").read_text())
    specs: dict[str, dict[str, Any]] = frozen["specs"]

    px = load_px_hub(VLT_HI)
    df = load_l41_pool("full")
    assert FORBIDDEN_FWD_COLS.isdisjoint(set(df.columns))
    assert FORBIDDEN_OLD_SHELLS.isdisjoint(set(df.columns))
    fwd = load_l41_fwd("full")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc, hd, br, rcnt, tier = score_l41_scheme(feat, extras, B1_SPEC)
    qd = build_l41_queue(df, px, sc, B1_SPEC["thr"], hd, br, feat["tie_ortho"], rcnt, tier_arr=tier, end_cutoff=VLT_HI)
    tech = prepare_px_tech(px)
    ctx = build_exit_ctx(px, VLT_HI)
    siph = prepare_ext_siphon(ctx, df, sc)

    c3_vlt_mult = round(float(slice_d15_metrics({"dates": px["dates"], "daily_ret": np.zeros(px["T"]), "held_frac": np.zeros(px["T"]), "trades": pd.DataFrame(), "c300": px["c300_c"]}, VLT_LO, VLT_HI, False)["csi300_mult"]), 4)
    gap = fwd["gap_pct"].to_numpy(float)
    sig_m = (sc >= B1_SPEC["thr"]) & (gap >= B1_SPEC["min_gap"]) & (gap <= B1_SPEC["max_gap"])
    df_sig = pd.DataFrame({
        "ds": feat["ds"][sig_m], "tier": tier[sig_m], "sc": sc[sig_m], "tie": feat["tie_ortho"][sig_m],
        "ent": df["sig_ti"].to_numpy(np.int32)[sig_m] + 1, "jj": df["j"].to_numpy(np.int32)[sig_m], "hd": hd[sig_m],
    })
    df_t1 = df_sig.sort_values(["ds", "tier", "sc", "tie"], ascending=[True, False, False, False], kind="mergesort").groupby("ds", sort=True).first().reset_index()

    ds_a, ent_a, jj_a, hd_a = df_sig["ds"].to_numpy(), df_sig["ent"].to_numpy(np.int32), df_sig["jj"].to_numpy(np.int32), df_sig["hd"].to_numpy(np.int16)
    ds_1, ent_1, jj_1, hd_1 = df_t1["ds"].to_numpy(), df_t1["ent"].to_numpy(np.int32), df_t1["jj"].to_numpy(np.int32), df_t1["hd"].to_numpy(np.int16)
    cfg_e0 = specs["E0"]["cfg"]

    results: dict[str, Any] = {}
    full_trades: dict[str, pd.DataFrame] = {}
    rows_matrix: list[dict[str, Any]] = []
    pd_rows: list[dict[str, Any]] = []

    print("=== [1. Single Blind VAULT Unboxing: L4.2 (E0..E5 & Buwen Physical Breaks)] ===")
    for eid, sp in specs.items():
        cfg = sp["cfg"]
        r30 = run_l42_sim(px, qd, tech, ctx, siph, IS_LO, VLT_HI, 30.0, B1_SPEC["thr"], cfg, True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
        r30_in924 = run_l42_sim(px, qd, tech, ctx, siph, IS_LO, VLT_HI, 30.0, B1_SPEC["thr"], cfg, False, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
        r80 = run_l42_sim(px, qd, tech, ctx, siph, IS_LO, VLT_HI, 80.0, B1_SPEC["thr"], cfg, True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
        r120 = run_l42_sim(px, qd, tech, ctx, siph, IS_LO, VLT_HI, 120.0, B1_SPEC["thr"], cfg, True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
        assert r30["n_code6_ties"] == 0, f"{eid} code6 tie violation"
        full_trades[eid] = r30["trades"]

        m_full = slice_d15_metrics(r30, IS_LO, VLT_HI, True)
        m_incl = slice_d15_metrics(r30_in924, IS_LO, VLT_HI, False)
        m_is_s = slice_d15_metrics(r30, IS_LO, IS_HI, False)
        m_val_s = slice_d15_metrics(r30, VAL_LO, VAL_HI, True)
        m_vlt_s = slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
        m80_f, m80_v = slice_d15_metrics(r80, IS_LO, VLT_HI, True), slice_d15_metrics(r80, VLT_LO, VLT_HI, True)
        m120_f, m120_v = slice_d15_metrics(r120, IS_LO, VLT_HI, True), slice_d15_metrics(r120, VLT_LO, VLT_HI, True)

        yr_mults = {}
        for yr in range(2021, 2027):
            ylo, yhi = (f"{yr}-01-01", "2026-12-02") if yr == 2026 else (f"{yr}-01-01", f"{yr}-12-31")
            r_yr = run_l42_sim(px, qd, tech, ctx, siph, ylo, yhi, 30.0, B1_SPEC["thr"], cfg, True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
            yr_mults[str(yr)] = slice_d15_metrics(r_yr, ylo, yhi, yr == 2024)["mult"]

        anc_m, anc_mdd = [], []
        for sd in ANCHORS_12:
            ra = run_l42_sim(px, qd, tech, ctx, siph, sd, VLT_HI, 30.0, B1_SPEC["thr"], cfg, True, B1_SPEC["min_gap"], B1_SPEC["max_gap"])
            ma_s = slice_d15_metrics(ra, sd, VLT_HI, True)
            anc_m.append(ma_s["mult"]); anc_mdd.append(ma_s["mdd_pct"])

        pda = eval_l42_paired_diff(px, tech, ctx, siph, ds_a, ent_a, jj_a, hd_a, cfg_e0, cfg, include_vault=True)
        pdt = eval_l42_paired_diff(px, tech, ctx, siph, ds_1, ent_1, jj_1, hd_1, cfg_e0, cfg, include_vault=True)
        raw_aud = verify_raw_trades(r30["trades"], 30.0)
        avg_h = round(float(r30["trades"]["hold_days"].mean()), 2) if not r30["trades"].empty else 0.0
        avg_hv = round(float(r30["trades"][r30["trades"]["entry_date"] >= VLT_LO]["hold_days"].mean()), 2) if not r30["trades"].empty else 0.0

        results[eid] = {
            "label": sp["label"], "n_code6_ties": r30["n_code6_ties"],
            "slot_30_full": m_full, "full_incl924_mult": m_incl["mult"],
            "slot_30_is": m_is_s, "slot_30_val": m_val_s, "slot_30_vlt": m_vlt_s,
            "slot_80_full": m80_f["mult"], "slot_80_vlt": m80_v["mult"],
            "slot_120_full": m120_f["mult"], "slot_120_vlt": m120_v["mult"],
            "avg_hold_full": avg_h, "avg_hold_vlt": avg_hv,
            "yearly_mult": yr_mults,
            "anchors_12": {"mults": anc_m, "min": round(min(anc_m), 4), "med": round(float(np.median(anc_m)), 4), "max": round(max(anc_m), 4), "worst_mdd": round(min(anc_mdd), 2)},
            "pd_all": pda, "pd_top1": pdt,
            "exit_reasons_vlt": r30["trades"][r30["trades"]["entry_date"] >= VLT_LO]["exit_reason"].value_counts().to_dict() if not r30["trades"].empty else {},
            "branches_vlt": branch_breakdown(r30["trades"], VLT_LO, VLT_HI),
            "raw_audit": raw_aud,
        }
        rows_matrix.append({
            "eid": eid, "label": sp["label"],
            "full_30_mult": m_full["mult"], "full_incl924_mult": m_incl["mult"],
            "full_ex3": m_full["ex3_mult"], "full_ex5": m_full["ex5_mult"],
            "full_mdd_pct": m_full["mdd_pct"], "full_calmar": m_full["calmar"], "full_n": m_full["n"], "avg_hold_full": avg_h,
            "is_30_mult": m_is_s["mult"], "val_30_mult": m_val_s["mult"],
            "vlt_30_mult": m_vlt_s["mult"], "vlt_ex3": m_vlt_s["ex3_mult"],
            "vlt_mdd_pct": m_vlt_s["mdd_pct"], "vlt_n": m_vlt_s["n"], "avg_hold_vlt": avg_hv,
            "vlt_wr_pct": m_vlt_s["wr_pct"], "vlt_mean_pct": m_vlt_s["mean_pct"], "vlt_c300_excess_pct": m_vlt_s["csi300_excess_pct"],
            "full_80_mult": m80_f["mult"], "vlt_80_mult": m80_v["mult"],
            "full_120_mult": m120_f["mult"], "vlt_120_mult": m120_v["mult"],
            "anc12_min": results[eid]["anchors_12"]["min"], "anc12_med": results[eid]["anchors_12"]["med"], "anc12_max": results[eid]["anchors_12"]["max"],
            "ties_code6": r30["n_code6_ties"],
        })
        for scope, pd_obj in [("ALL_SIGNALS", pda), ("DAILY_TOP1", pdt)]:
            for sl_nm in ("is", "val_ex924", "iv", "vault"):
                s = pd_obj[sl_nm]
                pd_rows.append({"eid": eid, "scope": scope, "slice": sl_nm, **s})
        print(f"  {eid:4s} | FULL={m_full['mult']:6.2f}x(in924={m_incl['mult']:6.2f}x,ex3={m_full['ex3_mult']:5.2f}x,mdd={m_full['mdd_pct']:5.1f}%,cal={m_full['calmar']:4.2f},n={m_full['n']:2d},h={avg_h:4.1f}) | VLT={m_vlt_s['mult']:4.2f}x(ex3={m_vlt_s['ex3_mult']:4.2f}x,mdd={m_vlt_s['mdd_pct']:5.1f}%,n={m_vlt_s['n']:2d},h={avg_hv:4.1f}) | T1_VLT={pdt['vault']['d_mean_pp']:+5.2f}p | 12a={results[eid]['anchors_12']['med']:4.2f}x")

    print("\n=== [2. 50x Neutral Joint +-10% Monte Carlo across All 11 Exit Schemes] ===")
    rng = np.random.default_rng(20261204)
    mc_store: dict[str, dict[str, list[float]]] = {e: {"full": [], "vlt": [], "mdd": []} for e in specs}
    for _ in range(50):
        mc = {k: float(rng.uniform(0.9, 1.1)) for k in ("f_pol", "f_us", "f_pb", "f_ign", "f_rot", "f_res", "f_rot_sp")}
        dt = float(rng.uniform(-2.0, 2.0))
        g_sc = float(rng.uniform(0.9, 1.1))
        scm, hdm, brm, rcm, trm = score_l41_scheme(feat, extras, B1_SPEC, mc)
        thm = float(B1_SPEC["thr"]) + dt
        qm = build_l41_queue(df, px, scm, thm, hdm, brm, feat["tie_ortho"], rcm, tier_arr=trm, end_cutoff=VLT_HI)
        siph_m = prepare_ext_siphon(ctx, df, scm)
        for eid, sp in specs.items():
            ecm = _perturb_cfg(sp["cfg"], rng)
            rm = run_l42_sim(px, qm, tech, ctx, siph_m, IS_LO, VLT_HI, 30.0, thm, ecm, True, B1_SPEC["min_gap"], float(B1_SPEC["max_gap"]) * g_sc)
            mf, mv = slice_d15_metrics(rm, IS_LO, VLT_HI, True), slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
            mc_store[eid]["full"].append(mf["mult"]); mc_store[eid]["vlt"].append(mv["mult"]); mc_store[eid]["mdd"].append(mf["mdd_pct"])

    mc_summary: dict[str, Any] = {}
    for eid in specs:
        nom_f = results[eid]["slot_30_full"]["mult"]
        arr_f, arr_v, arr_m = np.array(mc_store[eid]["full"]), np.array(mc_store[eid]["vlt"]), np.array(mc_store[eid]["mdd"])
        f_med, v_med = float(np.median(arr_f)), float(np.median(arr_v))
        ret_pct = round(f_med / max(nom_f, 1e-6) * 100.0, 1)
        gt1 = round(float((arr_v > 1.0).mean() * 100.0), 1)
        beat_c3 = round(float((arr_v > c3_vlt_mult).mean() * 100.0), 1)
        mc_summary[eid] = {"nom_full": nom_f, "full_med": round(f_med, 2), "retention_pct": ret_pct, "full_p25": round(float(np.quantile(arr_f, 0.25)), 2), "vlt_med": round(v_med, 2), "vlt_gt1_pct": gt1, "vlt_beat_c300_pct": beat_c3, "worst_mdd_pct": round(float(np.min(arr_m)), 2)}
        print(f"  MC {eid:4s}: nom={nom_f:6.2f}x -> med={f_med:6.2f}x (ret={ret_pct:5.1f}%) | VLT_med={v_med:4.2f}x (>1x:{gt1:5.1f}%, >C300:{beat_c3:5.1f}%) | worst_mdd={mc_summary[eid]['worst_mdd_pct']:5.1f}%")

    vlt_winners = build_vault_winners_table(px, tech, ctx, siph, full_trades["E0"], specs, full_trades)
    vlt_winners.to_csv(L42 / "vault_big_winners_comparison.csv", index=False)
    for eid, tdf in full_trades.items():
        tdf.to_csv(L42_CACHE / f"trades_{eid}.csv", index=False)

    del df, fwd, feat, extras, tech, ctx, siph, px
    gc.collect()
    trunc_parity = verify_l42_trunc_parity(specs, full_trades)
    print(f"\n=== [3. 2024/12/31 Physical Truncation Parity] ===\n  all_exact={all(v['exact_match'] for v in trunc_parity.values())} | max_diff={max(v['max_ret_diff'] for v in trunc_parity.values())}")

    pd.DataFrame(rows_matrix).to_csv(L42 / "showdown_matrix.csv", index=False)
    pd.DataFrame(pd_rows).to_csv(L42 / "exit_paired_diff.csv", index=False)
    out_all = {
        "frozen_at_cutoff": frozen["frozen_at_cutoff"], "base_entry": frozen["base_entry"],
        "cscv_pbo_iv": frozen["cscv_pbo_iv"], "csi300_vlt_mult": c3_vlt_mult,
        "results": results, "mc_50": mc_summary, "trunc_parity": trunc_parity,
        "runtime_sec": round(time.time() - t0, 1), "peak_rss_mb": rss_mb(),
    }
    (L42_CACHE / "l42_unbox_results.json").write_text(json.dumps(out_all, indent=2, ensure_ascii=False))
    print(f"\n[L4.2 BLIND UNBOX DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
