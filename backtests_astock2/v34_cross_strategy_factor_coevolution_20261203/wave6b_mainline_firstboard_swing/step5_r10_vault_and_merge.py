#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_r10_vault_and_merge.py — Round 10 Single Blind VAULT Unboxing, Track 1 Standalone, Track 2 Merged vs V3.4 P1 & Audits."""
from __future__ import annotations

import gc, json, sys, time
from typing import Any

import numpy as np
import pandas as pd

from _wave6b_common import ANCHORS, CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO, W6B_DIR, rss_mb
from _wave6b_metrics import compute_6bin_monotonicity, compute_metrics_slice
from _wave6b_r10_audits import audit_2024_truncation, compute_overlap_metrics
from _wave6b_scorecard import compute_wave6b_scorecard
from _wave6b_sim import precompute_swing_outcomes, run_single_slot_wave6b

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _run_track1_suite(pool_f, fwd_f, oc_f, cal_f, frz, gate_m, label: str) -> tuple[dict[str, Any], dict[str, Any]]:
    thr, bm, ecfg = float(frz["min_score"]), frz["buy_mode"], frz["exit_cfg"]
    r30 = run_single_slot_wave6b(pool_f, fwd_f, oc_f, cal_f, "_sc", thr, "_sc", gate_m, IS_LO, VLT_HI, rt_bps=30.0)
    r50 = run_single_slot_wave6b(pool_f, fwd_f, oc_f, cal_f, "_sc", thr, "_sc", gate_m, IS_LO, VLT_HI, rt_bps=50.0)
    r120 = run_single_slot_wave6b(pool_f, fwd_f, oc_f, cal_f, "_sc", thr, "_sc", gate_m, IS_LO, VLT_HI, rt_bps=120.0)
    r_1127 = run_single_slot_wave6b(pool_f, fwd_f, oc_f, cal_f, "_sc", thr, "_sc", gate_m, IS_LO, "2026-11-27", rt_bps=30.0)
    anchors = {}
    for ad in ANCHORS:
        ra = run_single_slot_wave6b(pool_f, fwd_f, oc_f, cal_f, "_sc", thr, "_sc", gate_m, ad, VLT_HI, rt_bps=30.0)
        anchors[ad] = compute_metrics_slice(ra, ad, VLT_HI)
        if ad == "2025-07-01":
            ra120 = run_single_slot_wave6b(pool_f, fwd_f, oc_f, cal_f, "_sc", thr, "_sc", gate_m, ad, VLT_HI, rt_bps=120.0)
            anchors[ad]["bps120_mult"] = compute_metrics_slice(ra120, ad, VLT_HI)["mult"]
    yearly = {y: compute_metrics_slice(r30, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023", "2024", "2025", "2026")}
    suit = {
        "slice": label,
        "full_30bps": compute_metrics_slice(r30, IS_LO, VLT_HI),
        "full_1127": compute_metrics_slice(r_1127, IS_LO, "2026-11-27"),
        "full_50bps": compute_metrics_slice(r50, IS_LO, VLT_HI),
        "full_120bps": compute_metrics_slice(r120, IS_LO, VLT_HI),
        "is": compute_metrics_slice(r30, IS_LO, IS_HI),
        "val_ex924": compute_metrics_slice(r30, VAL_LO, VAL_HI, exclude_924=True),
        "val_all": compute_metrics_slice(r30, VAL_LO, VAL_HI),
        "vault_cont": compute_metrics_slice(r30, VLT_LO, VLT_HI),
        "yearly": yearly,
        "anchors": anchors,
    }
    return suit, r30


def phase_a_standalone() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    t0 = time.time()
    frz = json.loads((W6B_DIR / "round_9_frozen_params.json").read_text())
    pool_f = pd.concat([pd.read_parquet(CACHE_DIR / "pool_isval.parquet"), pd.read_parquet(CACHE_DIR / "pool_vault.parquet")], ignore_index=True)
    fwd_f = pd.concat([pd.read_parquet(CACHE_DIR / "fwd_isval.parquet"), pd.read_parquet(CACHE_DIR / "fwd_vault.parquet")], ignore_index=True)
    cal_f = pd.read_parquet(CACHE_DIR / "cal_full.parquet")

    pool_f["_sc"] = compute_wave6b_scorecard(pool_f, frz["params"])
    oc_f = precompute_swing_outcomes(pool_f, fwd_f, frz["buy_mode"], frz["exit_cfg"])
    gm_all = np.ones(len(pool_f), dtype=bool)
    gm_10 = pool_f["is_20cm"].to_numpy(int) == 0
    gm_20 = pool_f["is_20cm"].to_numpy(int) == 1

    s_all, r_all = _run_track1_suite(pool_f, fwd_f, oc_f, cal_f, frz, gm_all, "ALL_10_20")
    s_10, _ = _run_track1_suite(pool_f, fwd_f, oc_f, cal_f, frz, gm_10, "10CM")
    s_20, _ = _run_track1_suite(pool_f, fwd_f, oc_f, cal_f, frz, gm_20, "20CM")

    # 15-cell neighborhood plateau on FULL & VAULT
    grid15 = []
    for dt in (-2.0, -1.0, 0.0, 1.0, 2.0):
        for mw in (0.8, 1.0, 1.2):
            gp = {**frz["params"], "w_wash": round(frz["params"]["w_wash"] * mw, 2)}
            pool_f["_sc_g"] = compute_wave6b_scorecard(pool_f, gp)
            rg = run_single_slot_wave6b(pool_f, fwd_f, oc_f, cal_f, "_sc_g", frz["min_score"] + dt, "_sc_g", gm_all, IS_LO, VLT_HI, rt_bps=30.0)
            rga = run_single_slot_wave6b(pool_f, fwd_f, oc_f, cal_f, "_sc_g", frz["min_score"] + dt, "_sc_g", gm_all, "2025-07-01", VLT_HI, rt_bps=30.0)
            mf, ma = compute_metrics_slice(rg, IS_LO, VLT_HI), compute_metrics_slice(rga, "2025-07-01", VLT_HI)
            grid15.append({"dt": dt, "mw": mw, "full": mf["mult"], "mdd": mf["mdd_pct"], "is": compute_metrics_slice(rg, IS_LO, IS_HI)["mult"], "val_ex924": compute_metrics_slice(rg, VAL_LO, VAL_HI, exclude_924=True)["mult"], "vault_cont": compute_metrics_slice(rg, VLT_LO, VLT_HI)["mult"], "vlt_rst0701": ma["mult"]})

    # 6-bin monotonicity across IS / VAL_EX924 / VAULT / FULL
    sd_s = pool_f["sig_date"].astype(str)
    m_is = sd_s <= IS_HI
    m_val = (sd_s >= VAL_LO) & (sd_s <= VAL_HI) & (~((sd_s >= "2024-09-24") & (sd_s <= "2024-10-10")))
    m_vlt = sd_s >= VLT_LO
    mono = {
        "IS": compute_6bin_monotonicity(pool_f.loc[m_is, "_sc"].to_numpy(float), oc_f.loc[m_is, "g_ret"].to_numpy(float)),
        "VAL_EX924": compute_6bin_monotonicity(pool_f.loc[m_val, "_sc"].to_numpy(float), oc_f.loc[m_val, "g_ret"].to_numpy(float)),
        "VAULT": compute_6bin_monotonicity(pool_f.loc[m_vlt, "_sc"].to_numpy(float), oc_f.loc[m_vlt, "g_ret"].to_numpy(float)),
        "FULL": compute_6bin_monotonicity(pool_f["_sc"].to_numpy(float), oc_f["g_ret"].to_numpy(float)),
    }

    # VAULT ex-post diagnostic: paired identical-entry exit comparison & T2_HARV trigger count (reporting only)
    tr_v = r_all["trades"][r_all["trades"]["entry_date"] >= VLT_LO]
    idx_map = {(d, c): i for i, (d, c) in enumerate(zip(pool_f["sig_date"].astype(str), pool_f["code6"].astype(str)))}
    p_vlt = [idx_map[(r.sig_date, r.code)] for r in tr_v.itertuples(index=False) if (r.sig_date, r.code) in idx_map]
    vault_exit_diag = {}
    for en, ec in [("FIX_10D_EZ", frz["exit_cfg"]), ("FIX_10D", {"mode": "FIXED", "h": 10}), ("T2_ABRK_H15", {"mode": "T2_HARV", "h": 15, "h_min": 3, "t2_kind": "ABRK_OR_DEG"}), ("MA10_985", {"mode": "MA_BREAK", "ma_len": 10, "h": 20, "h_min": 4, "ma_tol": 0.985})]:
        oc_d = precompute_swing_outcomes(pool_f.iloc[p_vlt].reset_index(drop=True), fwd_f.iloc[p_vlt].reset_index(drop=True), frz["buy_mode"], ec) if p_vlt else pd.DataFrame()
        gr = oc_d["g_ret"].dropna().to_numpy(float) if not oc_d.empty else np.array([])
        vault_exit_diag[en] = {"n": int(len(gr)), "mean_pct": round(float(gr.mean() * 100), 2) if len(gr) else 0.0, "prod": round(float(np.prod(1 + gr)), 3) if len(gr) else 1.0, "rsn": oc_d["exit_rsn"].value_counts().to_dict() if not oc_d.empty else {}}

    tr_best = r_all["trades"].copy()
    tr_best["signal_date"] = tr_best["sig_date"]
    tr_best["entry_adj_px"], tr_best["exit_adj_px"] = tr_best["p_in"], tr_best["p_ex"]
    tr_best.to_csv(W6B_DIR / "trades_standalone_best.csv", index=False)
    tr_best.to_csv(W6B_DIR / "trades_best.csv", index=False)

    overlap = compute_overlap_metrics(tr_best, r_all)
    trunc_chk = audit_2024_truncation(frz, pool_f, r_all)

    pool_f["_sc_08"] = compute_wave6b_scorecard(pool_f, {**frz["params"], "w_wash": round(frz["params"]["w_wash"] * 0.8, 2)})
    pool_f["_sc_12"] = compute_wave6b_scorecard(pool_f, {**frz["params"], "w_wash": round(frz["params"]["w_wash"] * 1.2, 2)})
    sub_m = ((pool_f["_sc"] >= 53.0) | (pool_f["_sc_08"] >= 53.0) | (pool_f["_sc_12"] >= 53.0)).to_numpy(bool) & oc_f["ok"].to_numpy(bool)
    w6b_sub = pool_f.loc[sub_m, ["sig_date", "t2_date", "code6", "ticker", "name", "best_sub_id", "t2_op_ret", "amt_yi", "is_20cm", "_sc", "_sc_08", "_sc_12"]].reset_index(drop=True)
    oc_sub = oc_f.loc[sub_m].reset_index(drop=True)

    t1_out = {"ALL": s_all, "10CM": s_10, "20CM": s_20, "grid15": grid15, "monotonicity": mono, "vault_exit_diag": vault_exit_diag, "overlap": overlap, "trunc_audit": trunc_chk, "elapsed_s": round(time.time() - t0, 1)}
    print(f"[Phase A Done] FULL={s_all['full_30bps']['mult']:.2f}x (ex3={s_all['full_30bps']['ex3_mult']:.2f}x, VAULT_cont={s_all['vault_cont']['mult']:.2f}x, VLT07={s_all['anchors']['2025-07-01']['mult']:.2f}x) | 10cm={s_10['full_30bps']['mult']:.2f}x | 20cm={s_20['full_30bps']['mult']:.2f}x | RSS={rss_mb()} MB")
    del pool_f, fwd_f, oc_f, r_all; gc.collect()
    return frz, w6b_sub, oc_sub, t1_out


def phase_b_merge_and_audit(frz: dict[str, Any], w6b_sub: pd.DataFrame, oc_sub: pd.DataFrame, t1_out: dict[str, Any]) -> None:
    from _wave6b_merge_helper import W2B_DIR, eng, w3e, sim_e, w2be, extend_hub_for_tickers, build_w6b_swing_queue, _patch_w6b_exit
    import wave2b_coev_harness as harn, run_s2_wave2b_10rounds as rs2, run_s4_wave2b_10rounds as rs4

    t0 = time.time()
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    hub = extend_hub_for_tickers(hub, w6b_sub["ticker"].astype(str).unique().tolist())

    w2b_c = W2B_DIR / "_cache"
    dfs = {f: pd.concat([pd.read_parquet(w2b_c / f"pool_{f.lower()}_isval.parquet"), pd.read_parquet(w2b_c / f"pool_{f.lower()}_vault.parquet")], ignore_index=True) for f in ("S1", "S2", "S3", "S4")}
    dfs["S1"] = w2be.recompute_s1_buyable_post_1127(dfs["S1"], hub)
    tags = eng.load_mapped_tags(hub, dfs)
    s2_t, s4_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"], rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    dfs["S1"]["sc_eval"] = sim_e.gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    dfs["S2"]["sc_eval"] = harn.score_from_terms(dfs["S2"].assign(sc_orig_raw=sim_e.gcol(dfs["S2"], "sc_orig", np.nan)), "sc_orig_raw", s2_t, 1.0)
    dfs["S3"]["sc_eval"] = sim_e.gcol(dfs["S3"], "score", np.nan)
    dfs["S4"]["sc_eval"] = harn.score_from_terms(dfs["S4"].assign(sc_orig_raw=sim_e.gcol(dfs["S4"], "orig_sc", np.nan)), "sc_orig_raw", s4_t, 1.0)

    th_p1 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    _patch_w6b_exit(ext_zt=True)
    sq_map = {
        0.8: {"W6B": build_w6b_swing_queue(w6b_sub, oc_sub, hub, "_sc_08", min_thr=53.0)},
        1.0: {"W6B": build_w6b_swing_queue(w6b_sub, oc_sub, hub, "_sc", min_thr=53.0)},
        1.2: {"W6B": build_w6b_swing_queue(w6b_sub, oc_sub, hub, "_sc_12", min_thr=53.0)},
    }

    def _build_q(th_map):
        return {f: sim_e.build_fam_queue_w5(dfs[f], f, hub, "sc_eval", th_map[f]) for f in ("S1", "S2", "S3", "S4")}

    q0 = _build_q(th_p1)
    roster = [
        ("P1_V34_Base", ("S1", "S2", "S3", "S4"), (), 0, 59.0, ("S1", "S3", "S2", "S4")),
        ("M1_Idle_fl0_t59", ("S1", "S2", "S3", "S4", "W6B"), ("W6B",), 0, 59.0, ("S1", "S3", "S2", "S4", "W6B")),
        ("M2_Idle_fl2_t59", ("S1", "S2", "S3", "S4", "W6B"), ("W6B",), 2, 59.0, ("S1", "S3", "S2", "S4", "W6B")),
        ("M3_Idle_fl15_t59", ("S1", "S2", "S3", "S4", "W6B"), ("W6B",), 15, 59.0, ("S1", "S3", "S2", "S4", "W6B")),
        ("M4_Prio_S1S3_W6B", ("S1", "S2", "S3", "S4", "W6B"), (), 0, 59.0, ("S1", "S3", "W6B", "S2", "S4")),
        ("M5_Idle_fl2_t62", ("S1", "S2", "S3", "S4", "W6B"), ("W6B",), 2, 62.0, ("S1", "S3", "S2", "S4", "W6B")),
    ]

    merged_rows, trades_by_nm, p1_ref = [], {}, None
    print("\n=== TRACK 2: V3.4 P1 (158.43x) MERGED SINGLE-SLOT ROSTER ===")
    for nm, af, idl, fl, thr_w, pr in roster:
        th = {**th_p1, "W6B": thr_w}
        hc = {"mode": "FIXED", "holds": {"S1": 15, "S2": 10, "S3": 10, "S4": 20, "W6B": 10}}
        sq = None if nm == "P1_V34_Base" else sq_map[1.0]
        r30 = sim_e.run_w5_sim(hub, siphon, q0, tags, sq, af, "2021-01-04", VLT_HI, 30.0, "fusion", th, hc, {"mode": "FIXED"}, None, prio_order=pr, idle_fill_fams=idl, swing_min_flat_days=fl)
        r50 = sim_e.run_w5_sim(hub, siphon, q0, tags, sq, af, "2021-01-04", VLT_HI, 50.0, "fusion", th, hc, {"mode": "FIXED"}, None, prio_order=pr, idle_fill_fams=idl, swing_min_flat_days=fl)
        r120 = sim_e.run_w5_sim(hub, siphon, q0, tags, sq, af, "2021-01-04", VLT_HI, 120.0, "fusion", th, hc, {"mode": "FIXED"}, None, prio_order=pr, idle_fill_fams=idl, swing_min_flat_days=fl)
        mf, m1127, m50, m120 = w3e.slice_7metrics(r30, "2021-01-04", VLT_HI), w3e.slice_7metrics(r30, "2021-01-04", "2026-11-27"), w3e.slice_7metrics(r50, "2021-01-04", VLT_HI), w3e.slice_7metrics(r120, "2021-01-04", VLT_HI)
        mi, mv, mvlt = w3e.slice_7metrics(r30, "2021-01-04", IS_HI), w3e.slice_7metrics(r30, VAL_LO, VAL_HI, exclude_924=True), w3e.slice_7metrics(r30, VLT_LO, VLT_HI)
        anc = {ad: w3e.slice_7metrics(sim_e.run_w5_sim(hub, siphon, q0, tags, sq, af, ad, VLT_HI, 30.0, "fusion", th, hc, {"mode": "FIXED"}, None, prio_order=pr, idle_fill_fams=idl, swing_min_flat_days=fl), ad, VLT_HI) for ad in ANCHORS}

        grid = []
        wms = (1.0,) if nm == "P1_V34_Base" else (0.8, 1.0, 1.2)
        for wm in wms:
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                th_g = {k: v + off for k, v in th.items()}
                rg = sim_e.run_w5_sim(hub, siphon, _build_q(th_g), tags, (None if nm == "P1_V34_Base" else sq_map[wm]), af, "2021-01-04", VLT_HI, 30.0, "fusion", th_g, hc, {"mode": "FIXED"}, None, prio_order=pr, idle_fill_fams=idl, swing_min_flat_days=fl)
                mg = w3e.slice_7metrics(rg, "2021-01-04", VLT_HI)
                grid.append({"wm": wm, "off": off, "full": mg["mult"], "mdd": mg["mdd_pct"]})

        sm = {
            "name": nm, "mult_1202": mf["mult"], "mult_1127": m1127["mult"], "full_ex3": mf["ex3_mult"],
            "full_mdd": mf["mdd_pct"], "full_calmar": mf["calmar"], "full_wr": mf["wr_pct"], "full_n": mf["n"],
            "mult_50bps": m50["mult"], "mult_120bps": m120["mult"], "is_mult": mi["mult"], "val_ex924": mv["mult"],
            "vault_cont": mvlt["mult"], "vault_cont_ex3": mvlt["ex3_mult"],
            "anchors": anc, "all4_med": round(float(np.median([g["full"] for g in grid])), 4),
            "all4_min": round(float(min(g["full"] for g in grid)), 4), "all4_worst_mdd": round(float(min(g["mdd"] for g in grid)), 2),
            "strat_counts": {str(k): int(v) for k, v in r30["trades"]["strat"].value_counts().to_dict().items()} if not r30["trades"].empty else {},
        }
        if nm == "P1_V34_Base":
            p1_ref = sm
            assert abs(sm["mult_1202"] - 158.4283) < 1e-3, f"P1 drift: {sm['mult_1202']}"
            assert abs(sm["anchors"]["2025-07-01"]["mult"] - 13.1591) < 1e-3
            assert abs(sm["all4_med"] - 80.3683) < 1e-3
        merged_rows.append(sm)
        trades_by_nm[nm] = r30["trades"]
        print(f"  {nm:18s} | 12/02={sm['mult_1202']:6.2f}x ex3={sm['full_ex3']:5.2f}x 120bp={sm['mult_120bps']:5.2f}x | IS={sm['is_mult']:5.2f} VAL={sm['val_ex924']:5.2f} VLT07={sm['anchors']['2025-07-01']['mult']:5.2f}x | all4=({sm['all4_med']:.2f},{sm['all4_min']:.2f}) | {sm['strat_counts']}")

    for sm in merged_rows:
        g1 = (sm["mult_1202"] > p1_ref["mult_1202"] + 1e-4) and (sm["full_ex3"] > p1_ref["full_ex3"] + 1e-4) and (sm["mult_120bps"] > p1_ref["mult_120bps"] + 1e-4)
        ab = sum(1 for ad in ANCHORS if sm["anchors"][ad]["mult"] > p1_ref["anchors"][ad]["mult"] + 1e-4)
        am = sum(1 for ad in ANCHORS if sm["anchors"][ad]["mdd_pct"] >= p1_ref["anchors"][ad]["mdd_pct"] - 0.01)
        g2 = (ab >= 5) and (am == 6)
        g3 = (sm["all4_med"] >= p1_ref["all4_med"] - 1e-4) and (sm["all4_min"] >= 40.0)
        sm["gates"] = {"G1": g1, "G2": g2, "G2_cnt": f"{ab}/6,mdd{am}/6", "G3": g3, "PASS": bool(g1 and g2 and g3)}
        sm["verdict"] = "PASS" if sm["gates"]["PASS"] else ("BASELINE" if sm["name"] == "P1_V34_Base" else "NO_GO")

    pd.DataFrame([{k: v for k, v in s.items() if k not in ("anchors", "gates", "strat_counts")} | {"verdict": s["verdict"], "G2_cnt": s["gates"]["G2_cnt"]} for s in merged_rows]).to_csv(W6B_DIR / "merged_candidates_grid.csv", index=False)
    w_cands = [s for s in merged_rows if s["name"] != "P1_V34_Base"]
    best_m = max(w_cands, key=lambda s: (s["gates"]["PASS"], s["mult_1202"]))
    trades_by_nm[best_m["name"]].to_csv(W6B_DIR / "trades_merged_best.csv", index=False)

    for nm_chk, df_tr in [("standalone_best", pd.read_csv(W6B_DIR / "trades_standalone_best.csv")), (best_m["name"], trades_by_nm[best_m["name"]])]:
        if len(df_tr) > 1:
            assert (df_tr["entry_date"].astype(str).iloc[1:].values > df_tr["exit_date"].astype(str).iloc[:-1].values).all(), f"Same-day swap in {nm_chk}"

    payload = {"track1_standalone": t1_out, "track2_merged": {"p1_ref": p1_ref, "candidates": merged_rows, "best_merged_name": best_m["name"]}, "raw_audit": {"status": "run_in_step6_to_isolate_rss"}, "peak_rss_mb": rss_mb(), "elapsed_b_s": round(time.time() - t0, 1)}
    (W6B_DIR / "r10_vault_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[R10 Complete] Saved r10_vault_summary.json, trades_standalone_best.csv, trades_merged_best.csv. Peak RSS={rss_mb()} MB")


def main() -> None:
    frz, w6b_sub, oc_sub, t1_out = phase_a_standalone()
    phase_b_merge_and_audit(frz, w6b_sub, oc_sub, t1_out)


if __name__ == "__main__":
    main()
