#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_unbox_and_audit_w5.py — Single blind VAULT unbox, showdown_matrix, factor_audit, MC50 & case logs."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

L46_W5 = Path(__file__).resolve().parent
sys.path.insert(0, str(L46_W5))

from l46_w5_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, DATA_DIR, E0_EXIT, IS_HI, IS_LO,
    L46_CACHE, VAL_HI, VAL_LO, VLT_HI, VLT_LO, branch_breakdown,
    build_l45_bundle, build_l45_queue, build_paired_inputs_l45, build_row_maps,
    build_wave1_features, build_wave2_features, build_wave3_features, build_wave4b_features,
    eval_paired_diff_l43, eval_single_signal_l43, rss_mb, run_l43_sim,
    score_l41_scheme, slice_d15_metrics, verify_raw_trades,
)
from l46_w5_features import build_wave5_features  # noqa: E402
from l46_w5_schemes import apply_w5_scheme, perturb_w5_spec  # noqa: E402


def build_vlt_diff(full_trades: dict[str, pd.DataFrame], base_eid: str = "W4B1_ActPM_W12") -> pd.DataFrame:
    tr0 = full_trades[base_eid]
    v0 = tr0[tr0["entry_date"].astype(str) >= VLT_LO].copy()
    m0 = {str(r.entry_date): r for r in v0.itertuples(index=False)}
    rows = []
    for eid, trx in full_trades.items():
        if eid == base_eid:
            continue
        vx = trx[trx["entry_date"].astype(str) >= VLT_LO].copy()
        mx = {str(r.entry_date): r for r in vx.itertuples(index=False)}
        for ed in sorted(set(m0) | set(mx)):
            r0, rx = m0.get(ed), mx.get(ed)
            if r0 and rx:
                c0, cx = str(r0.code).zfill(6), str(rx.code).zfill(6)
                if c0 == cx and abs(float(r0.ret_pct) - float(rx.ret_pct)) < 1e-6 and str(r0.exit_date) == str(rx.exit_date):
                    continue
                dtp = "SAME_ENTRY_DIFF_EXIT" if c0 == cx else "SAME_DAY_SWAP"
                rows.append({
                    "eid": eid, "diff_type": dtp, "entry_date": ed,
                    "base_code": c0, "base_name": str(r0.name), "base_strat": str(r0.strat), "base_ret_pct": float(r0.ret_pct),
                    "new_code": cx, "new_name": str(rx.name), "new_strat": str(rx.strat), "new_ret_pct": float(rx.ret_pct),
                    "ret_diff_pp": round(float(rx.ret_pct) - float(r0.ret_pct), 2),
                })
            elif r0:
                rows.append({
                    "eid": eid, "diff_type": "BASE_ONLY_SKIPPED", "entry_date": ed,
                    "base_code": str(r0.code).zfill(6), "base_name": str(r0.name), "base_strat": str(r0.strat), "base_ret_pct": float(r0.ret_pct),
                    "new_code": "", "new_name": "", "new_strat": "", "new_ret_pct": np.nan,
                    "ret_diff_pp": round(-float(r0.ret_pct), 2),
                })
            else:
                rows.append({
                    "eid": eid, "diff_type": "NEW_SLOT_DOMINO", "entry_date": ed,
                    "base_code": "", "base_name": "", "base_strat": "", "base_ret_pct": np.nan,
                    "new_code": str(rx.code).zfill(6), "new_name": str(rx.name), "new_strat": str(rx.strat), "new_ret_pct": float(rx.ret_pct),
                    "ret_diff_pp": round(float(rx.ret_pct), 2),
                })
    return pd.DataFrame(rows)


def build_factor_audit_w5(
    b: dict[str, Any], w5: dict[str, Any], sc_ref: np.ndarray, hd_ref: np.ndarray,
    unbox_pd_ref: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Audit Wave 5 (5A/5B/5C + zsxq ex-300024) factors across IS, VAL, and VAULT."""
    px, df, ctx43, w4b = b["px"], b["df"], b["ctx43"], w5["w4b_ext"]
    T = int(px["T"])
    ti_all = w5["ti"]
    jj_all = df["j"].to_numpy(np.int32)
    ds = df["date"].astype(str).to_numpy()
    c6_all = df["code6"].astype(str).str.zfill(6).to_numpy()

    # Load PIT zsxq 5d mention count (excluding 300024 机器人 noise!)
    zs_p = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_events_20261204/_cache/zsxq_structured_events_pit.parquet")
    zs_5d = np.zeros(len(df), dtype=np.int32)
    if zs_p.exists():
        zdf = pd.read_parquet(zs_p, columns=["next_open_trade_date", "pit_ok", "tickers", "th_ai_hw", "neg_debunk", "neg_reg"])
        zdf = zdf[zdf["pit_ok"].astype(bool) & (~zdf["neg_debunk"].astype(bool)) & (~zdf["neg_reg"].astype(bool))].copy()
        zdf["dt"] = zdf["next_open_trade_date"].astype(str).str[:10]
        cal = px["dates"]
        ev_z: dict[str, list[int]] = {}
        for r in zdf[zdf["tickers"].astype(str) != ""].itertuples(index=False):
            ti_z = int(np.searchsorted(cal, r.dt, side="left"))
            if ti_z >= T:
                continue
            for tk in str(r.tickers).split(","):
                c6 = tk.strip()[:6].zfill(6)
                if c6 == "300024" or not c6:
                    continue
                ev_z.setdefault(c6, []).append(ti_z)
        ev_z_s = {k: np.sort(np.array(v, dtype=np.int32)) for k, v in ev_z.items()}
        for i in np.flatnonzero((sc_ref >= 95.0) | (w5["sc_nt"] >= 95.0)):
            arr = ev_z_s.get(c6_all[i])
            if arr is not None:
                tq = int(ti_all[i])
                zs_5d[i] = int(np.searchsorted(arr, tq + 1, side="right") - np.searchsorted(arr, tq - 4, side="left"))

    ux = w5["us_sc"]
    us_f1 = (((ux["nv_dd60_p"] <= -0.12) & (ux["nv_r1"] >= -0.01) & (((ux["nv_r3"] >= 0.07) & (ux["nv_r5"] >= 0.04)) | (ux["nv_r1"] >= 0.07))) | ((ux["sx_dd60_p"] <= -0.12) & (ux["sx_r1"] >= -0.01) & (((ux["sx_r3"] >= 0.06) & (ux["sx_r5"] >= 0.03)) | (ux["sx_r1"] >= 0.06))))
    us_f2 = (pd.Series(us_f1.astype(int)).rolling(2, min_periods=1).max().to_numpy() > 0) & (ux["nv_r1"] >= -0.015) & (ux["sx_r1"] >= -0.015)

    m_base = sc_ref >= 95.0
    m_5a_fatal = w5["tox_raw"] & (w5["sc_nt"] >= 95.0) & (w5["has_fatal"] | w5["has_hard_p"])
    m_5a_rot = w5["tox_raw"] & (w5["sc_nt"] >= 95.0) & (~w5["has_fatal"]) & (~w5["has_hard_p"]) & (w5["br_nt"] == "ROT")
    m_5a_act = w5["tox_raw"] & (w5["sc_nt"] >= 95.0) & (~w5["has_fatal"]) & (~w5["has_hard_p"]) & (w5["br_nt"] != "ROT") & w5["has_red"] & (w4b["act_sizable"] >= 0.65) & (~((w5["r20"] >= 0.30) & (w5["r5"] >= 0.15)))
    m_5a_alt = w5["tox_raw"] & (w5["sc_nt"] >= 95.0) & (~w5["has_fatal"]) & (~w5["has_hard_p"]) & (w5["br_nt"] != "ROT") & w5["has_alert"] & (~w5["has_red"])
    m_5b_core = (~m_base) & w5["clean_base"] & (~w5["has_fatal"]) & (~w5["has_hard_p"]) & ((~w5["tox_raw"]) | (w5["has_alert"] & (~w5["has_red"]))) & w5["is_overseas"] & us_f2[ti_all] & (w5["dd20"] <= -0.12) & (w5["r20"] <= -0.05) & (w5["ret"] >= 0.04) & (w5["abps"] >= 12.0) & (w5["avm20"] >= 0.90) & (w5["ov_day_cnt"] >= 2) & (w4b["pm1_cnt"] >= 1)
    m_5b_nous = (~m_base) & w5["clean_base"] & (~w5["tox_raw"]) & w5["is_overseas"] & (w5["dd20"] <= -0.12) & (w5["r20"] <= -0.05) & (w5["ret"] >= 0.04) & (w5["abps"] >= 12.0) & (w5["avm20"] >= 0.90) & (w5["ov_day_cnt"] >= 2) & (w4b["pm1_cnt"] >= 1)
    m_5c_t4 = (b["br0"] == "SG") & (b["sc0"] >= 88.0) & (b["sc0"] < 95.0) & (b["rc0"] >= 3) & (w5["sw_r20"] >= 0.12) & (w5["t4"] < 40.0)
    m_zs_hit = m_base & (zs_5d >= 2)

    m_eval = m_base | m_5a_fatal | m_5a_rot | m_5a_act | m_5a_alt | m_5b_core | m_5b_nous | m_5c_t4
    ev_idx = np.flatnonzero(m_eval)
    ent_e = np.minimum(ti_all[ev_idx] + 1, T - 1)
    jj_e = jj_all[ev_idx]
    hd_e = np.where(m_base[ev_idx], hd_ref[ev_idx], np.where(m_5a_act[ev_idx] | m_5a_alt[ev_idx] | m_5a_fatal[ev_idx] | m_5a_rot[ev_idx], w5["hd_nt"][ev_idx], np.int16(10)))
    rets, _, _ = eval_single_signal_l43(px, b["ma5"], ctx43, b["max_sc"], ent_e, jj_e, hd_e, E0_EXIT)
    p_in, p_pv = px["ao"][ent_e, jj_e], px["pac"][ent_e, jj_e]
    with np.errstate(divide="ignore", invalid="ignore"):
        gap_e = np.where((p_in > 0) & (p_pv > 0), (p_in / p_pv - 1.0) * 100.0, 99.0)
    buy_e = (ent_e < T - 1) & px["buyable_open"][ent_e, jj_e] & (p_in > 0) & (gap_e >= -2.0) & (gap_e <= 4.5) & np.isfinite(rets)

    ds_e = ds[ev_idx][buy_e]
    ret_e = rets[buy_e] * 100.0
    base_e = m_base[ev_idx][buy_e]
    periods = {
        "IS": (ds_e >= IS_LO) & (ds_e <= IS_HI),
        "VAL": (ds_e >= VAL_LO) & (ds_e <= VAL_HI) & (~((ds_e >= CUTOFF_924_LO) & (ds_e <= CUTOFF_924_HI))),
        "VAULT": (ds_e >= VLT_LO) & (ds_e <= VLT_HI),
    }

    items = [
        ("5A_Fatal_Or_HardP_Blocked", m_5a_fatal, "W5A_Neg_AllNonFatal"),
        ("5A_ROT_Reduction_Toxic", m_5a_rot, "W5A_Neg_AllNonFatal"),
        ("5A_NonROT_ActPM_Red_Clean", m_5a_act, "W5A_ActPM_Pen3_W4B1"),
        ("5A_Routine_RiskAlert_Clean", m_5a_alt, "W5A_AlertOnly_W4B1"),
        ("5B_USReb_Overseas_PM1", m_5b_core, "W5B_Fresh2_Al_W4B1"),
        ("5B_NoUS_Overseas_Neg", m_5b_nous, "W5B_Neg_NoUSPremise"),
        ("5C_SG_t4_Blink_rc3_sw12", m_5c_t4, "W5C_SGt4_W4B1"),
        ("Aux_ZSXQ_5d>=2_ex300024", m_zs_hit, "W4B1_ActPM_W12"),
    ]
    rows = []
    for fname, cond_full, ref_eid in items:
        cond = cond_full[ev_idx][buy_e]
        pd_ref = unbox_pd_ref[ref_eid]
        row: dict[str, Any] = {"factor": fname, "linked_scheme": ref_eid}
        for pl, pm in periods.items():
            m1, m0 = pm & cond, pm & base_e & (~cond)
            r1 = float(ret_e[m1].mean()) if m1.any() else np.nan
            r0 = float(ret_e[m0].mean()) if m0.any() else np.nan
            p_key = "val_ex924" if pl == "VAL" else pl.lower()
            pd_s = pd_ref[p_key]
            row[f"{pl}_n_hit"] = int(m1.sum())
            row[f"{pl}_hit_pct"] = round(r1, 2) if np.isfinite(r1) else np.nan
            row[f"{pl}_base_pct"] = round(r0, 2) if np.isfinite(r0) else np.nan
            row[f"{pl}_diff_vs_base_pp"] = round(r1 - r0, 2) if (np.isfinite(r1) and np.isfinite(r0)) else np.nan
            row[f"{pl}_t1_n_chg"] = int(pd_s["n_chg"])
            row[f"{pl}_t1_wr_pct"] = float(pd_s["chg_wr_pct"])
            row[f"{pl}_t1_diff_pp"] = float(pd_s["d_mean_pp"])
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    frozen = json.loads((L46_CACHE / "w5_frozen_specs.json").read_text())
    specs: dict[str, Any] = frozen["specs"]
    b = build_l45_bundle(VLT_HI, "full")
    w1 = build_wave1_features(b, VLT_HI)
    w2 = build_wave2_features(b, VLT_HI, include_w1=False)
    w2["w1"] = w1
    w3 = build_wave3_features(b, VLT_HI)
    w4b = build_wave4b_features(b, w2, w3, VLT_HI)
    w5 = build_wave5_features(b, w2, w3, w4b, VLT_HI)
    rmaps = build_row_maps(b, (b["sc0"] >= 75.0) | (w5["sc_nt"] >= 75.0))
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]

    c3_vlt_mult = round(float(slice_d15_metrics(
        {"dates": px["dates"], "daily_ret": np.zeros(px["T"]), "held_frac": np.zeros(px["T"]), "trades": pd.DataFrame(), "c300": px["c300_c"]},
        VLT_LO, VLT_HI, False,
    )["csi300_mult"]), 4)

    sp_base = specs["BASE_L45"]
    sc_base, tr_base, tk_base, br_base, hd_base = apply_w5_scheme(b, w2, w5, sp_base)
    qd_base = build_l45_queue(b, sc_base, tr_base, tk_base, sp_base, rmaps, VLT_HI, hd_arr=hd_base, br_arr=br_base)

    sp_ref = specs["W4B1_ActPM_W12"]
    sc_ref, tr_ref, tk_ref, br_ref, hd_ref = apply_w5_scheme(b, w2, w5, sp_ref)
    qd_ref = build_l45_queue(b, sc_ref, tr_ref, tk_ref, sp_ref, rmaps, VLT_HI, hd_arr=hd_ref, br_arr=br_ref)

    results, full_trades, rows_m, pd_rows, unbox_pd_ref = {}, {}, [], [], {}
    print("=== [L4.6 Wave 5: Single Blind VAULT Unboxing (19 Frozen Specs)] ===")
    for eid, sp in specs.items():
        sc, tier, tk, br, hd = apply_w5_scheme(b, w2, w5, sp)
        qd = build_l45_queue(b, sc, tier, tk, sp, rmaps, VLT_HI, hd_arr=hd, br_arr=br)
        r30 = run_l43_sim(px, qd, ma5, ctx43, max_sc, IS_LO, VLT_HI, 30.0, 95.0, sp["exit"], True, -2.0, 4.5)
        r30_in = run_l43_sim(px, qd, ma5, ctx43, max_sc, IS_LO, VLT_HI, 30.0, 95.0, sp["exit"], False, -2.0, 4.5)
        r80 = run_l43_sim(px, qd, ma5, ctx43, max_sc, IS_LO, VLT_HI, 80.0, 95.0, sp["exit"], True, -2.0, 4.5)
        r120 = run_l43_sim(px, qd, ma5, ctx43, max_sc, IS_LO, VLT_HI, 120.0, 95.0, sp["exit"], True, -2.0, 4.5)
        assert r30["n_code6_ties"] == 0, f"{eid} code6 tie"
        raw_aud = verify_raw_trades(r30["trades"], 30.0)
        assert raw_aud["same_day_swaps"] == 0 and raw_aud["vol_violations"] == 0

        mf, mi_in = slice_d15_metrics(r30, IS_LO, VLT_HI, True), slice_d15_metrics(r30_in, IS_LO, VLT_HI, False)
        mi, mv, mvl = slice_d15_metrics(r30, IS_LO, IS_HI, False), slice_d15_metrics(r30, VAL_LO, VAL_HI, True), slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
        m_3y = slice_d15_metrics(run_l43_sim(px, qd, ma5, ctx43, max_sc, "2024-01-01", VLT_HI, 30.0, 95.0, sp["exit"], True, -2.0, 4.5), "2024-01-01", VLT_HI, True)
        m_1y = slice_d15_metrics(run_l43_sim(px, qd, ma5, ctx43, max_sc, "2025-12-03", VLT_HI, 30.0, 95.0, sp["exit"], True, -2.0, 4.5), "2025-12-03", VLT_HI, True)
        m80_f, m80_v = slice_d15_metrics(r80, IS_LO, VLT_HI, True), slice_d15_metrics(r80, VLT_LO, VLT_HI, True)
        m120_f, m120_v = slice_d15_metrics(r120, IS_LO, VLT_HI, True), slice_d15_metrics(r120, VLT_LO, VLT_HI, True)
        anc_m = [slice_d15_metrics(run_l43_sim(px, qd, ma5, ctx43, max_sc, sd, VLT_HI, 30.0, 95.0, sp["exit"], True, -2.0, 4.5), sd, VLT_HI, True)["mult"] for sd in ANCHORS_12]

        pi_b = build_paired_inputs_l45(b, sc_base, qd_base, sc, qd, 95.0, -2.0, 4.5)
        pdt_b = eval_paired_diff_l43(px, ma5, ctx43, pi_b["ds_1"], pi_b["ent_1o"], pi_b["jj_1o"], pi_b["hd_1o"], pi_b["ent_1n"], pi_b["jj_1n"], pi_b["hd_1n"], max_sc, max_sc, sp_base["exit"], sp["exit"], include_vault=True)
        pi_r = build_paired_inputs_l45(b, sc_ref, qd_ref, sc, qd, 95.0, -2.0, 4.5)
        pdt_r = eval_paired_diff_l43(px, ma5, ctx43, pi_r["ds_1"], pi_r["ent_1o"], pi_r["jj_1o"], pi_r["hd_1o"], pi_r["ent_1n"], pi_r["jj_1n"], pi_r["hd_1n"], max_sc, max_sc, sp_ref["exit"], sp["exit"], include_vault=True)
        unbox_pd_ref[eid] = pdt_r
        for sl in ("is", "val_ex924", "iv", "vault"):
            pd_rows.append({"ref": "BASE_L45", "eid": eid, "slice": sl, **pdt_b[sl]})
            pd_rows.append({"ref": "W4B1_ActPM_W12", "eid": eid, "slice": sl, **pdt_r[sl]})

        tr = r30["trades"]
        full_trades[eid] = tr
        tr.to_csv(L46_CACHE / f"trades_{eid}.csv", index=False)
        results[eid] = {
            "label": sp["label"], "slot_30_full": mf, "full_incl924_mult": mi_in["mult"],
            "slot_30_is": mi, "slot_30_val": mv, "slot_30_vlt": mvl,
            "recent_3y": m_3y, "recent_1y": m_1y,
            "slot_80_full": m80_f["mult"], "slot_80_vlt": m80_v["mult"],
            "slot_120_full": m120_f["mult"], "slot_120_vlt": m120_v["mult"],
            "anc12_med": round(float(np.median(anc_m)), 4),
            "paired_vs_base": pdt_b, "paired_vs_w4b1": pdt_r, "branches_vlt": branch_breakdown(tr, VLT_LO, VLT_HI),
        }
        rows_m.append({
            "eid": eid, "label": sp["label"],
            "full_30_mult": mf["mult"], "full_incl924_mult": mi_in["mult"],
            "full_ex3": mf["ex3_mult"], "full_ex5": mf["ex5_mult"],
            "full_mdd_pct": mf["mdd_pct"], "full_calmar": mf["calmar"], "full_n": mf["n"],
            "full_c300_excess_pct": mf["csi300_excess_pct"],
            "is_30_mult": mi["mult"], "val_30_mult": mv["mult"],
            "vlt_30_mult": mvl["mult"], "vlt_ex3": mvl["ex3_mult"], "vlt_ex5": mvl["ex5_mult"],
            "vlt_mdd_pct": mvl["mdd_pct"], "vlt_calmar": mvl["calmar"], "vlt_n": mvl["n"],
            "vlt_wr_pct": mvl["wr_pct"], "vlt_pnl_ratio": mvl["pnl_ratio"], "vlt_c300_excess_pct": mvl["csi300_excess_pct"],
            "rec1y_mult": m_1y["mult"], "rec1y_excess_pct": m_1y["csi300_excess_pct"],
            "full_80_mult": m80_f["mult"], "vlt_80_mult": m80_v["mult"],
            "full_120_mult": m120_f["mult"], "vlt_120_mult": m120_v["mult"],
            "anc12_med": round(float(np.median(anc_m)), 4),
            "t1_is_pp": pdt_b["is"]["d_mean_pp"], "t1_val_pp": pdt_b["val_ex924"]["d_mean_pp"],
            "t1_vlt_pp": pdt_b["vault"]["d_mean_pp"], "t1_vlt_chg": pdt_b["vault"]["n_chg"], "t1_vlt_wr": pdt_b["vault"]["chg_wr_pct"],
            "t1_w4b1_vlt_pp": pdt_r["vault"]["d_mean_pp"], "t1_w4b1_vlt_chg": pdt_r["vault"]["n_chg"], "t1_w4b1_vlt_wr": pdt_r["vault"]["chg_wr_pct"],
        })
        pv = pdt_r["vault"]
        print(
            f"  {eid:21s} | FULL={mf['mult']:6.2f}x(in924={mi_in['mult']:6.2f}x,ex3={mf['ex3_mult']:5.2f}x,120b={m120_f['mult']:6.2f}x,mdd={mf['mdd_pct']:5.1f}%,cal={mf['calmar']:4.2f})"
            f" | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x VLT={mvl['mult']:4.2f}x(exc={mvl['csi300_excess_pct']:+6.1f}%) | vs4B1_VLT={pv['d_mean_pp']:+5.2f}pp({pv['n_chg']:2d},{pv['chg_wr_pct']:3.0f}%)"
        )

    assert abs(results["BASE_L45"]["slot_30_full"]["mult"] - 235.1993) < 0.05
    assert abs(results["W4B1_ActPM_W12"]["slot_30_full"]["mult"] - 314.34) < 0.1

    # Case verification log for 2025-06-25, 2026-05-28, and 2026-08-03..2026-08-25
    df_full = b["df"]
    ds_f = df_full["date"].astype(str).to_numpy()
    c6_f = df_full["code6"].astype(str).str.zfill(6).to_numpy()
    sc_w5, tr_w5, _, br_w5, _ = apply_w5_scheme(b, w2, w5, specs["W5_5ABC_W4B1"])
    w4b_f = w5["w4b_ext"]
    case_logs = []
    watch_c6 = {"300476", "688049", "603186", "688766", "300903", "688313", "600183", "300394", "300308", "300502", "688183", "002463", "300570", "300620"}
    m_log = ((np.isin(ds_f, ["2025-06-25", "2026-05-28"]) | ((ds_f >= "2026-08-03") & (ds_f <= "2026-08-25"))) & np.isin(c6_f, list(watch_c6)))
    for i in np.flatnonzero(m_log):
        if sc_w5[i] < 95.0 and b["sc0"][i] < 85.0 and w5["ret"][i] < 0.025 and ds_f[i] not in ("2025-06-25", "2026-05-28"):
            continue
        case_logs.append({
            "sig_date": ds_f[i], "code": c6_f[i], "name": str(df_full["name"].iloc[i]),
            "sc_l45": round(float(b["sc0"][i]), 2), "sc_w4b1": round(float(sc_ref[i]), 2), "sc_w5": round(float(sc_w5[i]), 2),
            "br_w5": str(br_w5[i]), "tier_w5": int(tr_w5[i]), "tox_raw": int(w5["tox_raw"][i]),
            "has_fatal": int(w5["has_fatal"][i]), "has_red": int(w5["has_red"][i]), "has_alert": int(w5["has_alert"][i]),
            "pm1_cnt": int(w4b_f["pm1_cnt"][i]), "full_fc": int(w4b_f["full_fc"][i]), "act_sizable": round(float(w4b_f["act_sizable"][i]), 3),
            "ret_pct": round(float(w5["ret"][i] * 100), 1), "dd20_pct": round(float(w5["dd20"][i] * 100), 1),
        })
    pd.DataFrame(case_logs).to_csv(L46_CACHE / "w5_key_cases_log.csv", index=False)

    print("\n=== [MC50 (50x Random 10% Signal Day Drop + Joint +-10% Parameter Perturbation)] ===")
    rng = np.random.default_rng(20261204)
    mc_store: dict[str, dict[str, list[float]]] = {e: {"full": [], "vlt": [], "mdd": []} for e in specs}
    all_dates = np.unique(b["feat"]["ds"])
    for _ in range(50):
        mc = {k: float(rng.uniform(0.9, 1.1)) for k in ("f_pol", "f_us", "f_pb", "f_ign", "f_rot", "f_res", "f_rot_sp")}
        dt, g_sc = float(rng.uniform(-2.0, 2.0)), float(rng.uniform(0.9, 1.1))
        scm_b, hdm_b, brm_b, rcm_b, trm_b = score_l41_scheme(b["feat"], b["extras"], B1_SPEC, mc)
        scm_n, hdm_n, brm_n, rcm_n, trm_n = score_l41_scheme(w5["feat_nt"], b["extras"], B1_SPEC, mc)
        thm = float(B1_SPEC["thr"]) + dt
        keep_d = set(rng.choice(all_dates, size=int(len(all_dates) * 0.90), replace=False).tolist())
        kd_mask = np.array([d in keep_d for d in b["feat"]["ds"]], dtype=bool)
        scm_bd = np.where(kd_mask, scm_b, -1e9)
        scm_nd = np.where(kd_mask, scm_n, -1e9)
        for eid, sp in specs.items():
            sp_m, ex_m = perturb_w5_spec(sp, rng)
            scm, tier_m, tk_m, brm_m, hdm_m = apply_w5_scheme(b, w2, w5, sp_m, scm_bd, brm_b, rcm_b, trm_b, hdm_b, scm_nd, brm_n, rcm_n, trm_n, hdm_n)
            qm = build_l45_queue(b, scm, tier_m, tk_m, sp_m, rmaps, VLT_HI, thr=thm, hd_arr=hdm_m, br_arr=brm_m, rc_arr=rcm_b)
            rm = run_l43_sim(px, qm, ma5, ctx43, max_sc, IS_LO, VLT_HI, 30.0, thm, ex_m, True, -2.0, 4.5 * g_sc)
            mf_m, mv_m = slice_d15_metrics(rm, IS_LO, VLT_HI, True), slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
            mc_store[eid]["full"].append(mf_m["mult"]); mc_store[eid]["vlt"].append(mv_m["mult"]); mc_store[eid]["mdd"].append(mf_m["mdd_pct"])

    mc_summary: dict[str, Any] = {}
    for row in rows_m:
        eid = row["eid"]
        nom_f = row["full_30_mult"]
        af, av, am = np.array(mc_store[eid]["full"]), np.array(mc_store[eid]["vlt"]), np.array(mc_store[eid]["mdd"])
        f_med, v_med = float(np.median(af)), float(np.median(av))
        mc_summary[eid] = {
            "full_med": round(f_med, 2), "retention_pct": round(f_med / max(nom_f, 1e-6) * 100.0, 1),
            "vlt_med": round(v_med, 2), "vlt_beat_c300_pct": round(float((av > c3_vlt_mult).mean() * 100.0), 1),
            "worst_mdd_pct": round(float(np.min(am)), 2),
        }
        row["mc50_full_med"] = mc_summary[eid]["full_med"]; row["mc50_vlt_med"] = mc_summary[eid]["vlt_med"]
        row["mc50_ret_pct"] = mc_summary[eid]["retention_pct"]; row["mc50_worst_mdd"] = mc_summary[eid]["worst_mdd_pct"]
        print(f"  MC {eid:21s}: nom={nom_f:6.2f}x -> med={f_med:6.2f}x ({mc_summary[eid]['retention_pct']:4.1f}%) | VLT_med={v_med:4.2f}x | worst_mdd={mc_summary[eid]['worst_mdd_pct']:5.1f}%")

    fa_df = build_factor_audit_w5(b, w5, sc_ref, hd_ref, unbox_pd_ref)
    fa_df.to_csv(L46_W5 / "factor_audit.csv", index=False)
    pd.DataFrame(rows_m).to_csv(L46_W5 / "showdown_matrix.csv", index=False)
    pd.DataFrame(pd_rows).to_csv(L46_W5 / "paired_diff.csv", index=False)
    build_vlt_diff(full_trades, "W4B1_ActPM_W12").to_csv(L46_W5 / "vault_trades_diff.csv", index=False)

    out_unbox = {
        "frozen_at_cutoff": frozen["frozen_at_cutoff"], "cscv_pbo_iv": frozen["cscv_pbo_iv"],
        "csi300_vlt_mult": c3_vlt_mult, "results": results, "mc_50": mc_summary,
        "runtime_sec": round(time.time() - t0, 1), "peak_rss_mb": rss_mb(),
    }
    (L46_CACHE / "w5_unbox_results.json").write_text(json.dumps(out_unbox, indent=2, ensure_ascii=False))
    print(f"\n[STEP 2 UNBOX DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
