#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""group_b_pol_audit.py — Group B: 5-branch 5Y anatomy, PB0 cold-POL audit & PB1..PB5 ablation."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from audit_features import (
    B1_SPEC, E0_EXIT, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    build_l45_queue, build_paired_inputs_l45, eval_paired_diff_l43,
    score_l41_scheme, slice_d15_metrics,
)
from l46_final_common import pwl
from l46_final_schemes import (
    FROZEN_FINAL_SPECS, apply_final_scheme, apply_w2_scheme,
    perturb_final_spec, run_final_sim, sample_mc_world,
)
from l43_sim_engine import eval_single_signal_l43

OUT_DIR = Path(__file__).resolve().parent


def compute_branch_5y_table(
    ctx: dict[str, Any], tr_base: pd.DataFrame, qd_base: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute exact 5Y (2021-2026) and slice win rate, avg win/loss, payoff ratio & compound contribution."""
    b = ctx["b"]
    px = b["px"]
    dates = px["dates"]

    def _agg(df_in: pd.DataFrame) -> list[dict[str, Any]]:
        out = []
        for br in ("POL", "US", "SG", "PB", "ROT"):
            g = df_in[df_in["strat"] == br]
            if g.empty:
                out.append({"branch": br, "n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "avg_win_pct": 0.0, "avg_loss_pct": 0.0, "payoff_ratio": 0.0, "compound_mult": 1.0})
                continue
            r = g["ret"].to_numpy(np.float64)
            w, l = r[r > 0], r[r <= 0]
            aw = float(w.mean() * 100.0) if len(w) else 0.0
            al = float(l.mean() * 100.0) if len(l) else 0.0
            pr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and abs(l.mean()) > 1e-9) else (9.99 if len(w) else 0.0)
            out.append({
                "branch": br, "n": int(len(g)),
                "wr_pct": round(float((r > 0).mean() * 100.0), 1),
                "mean_pct": round(float(r.mean() * 100.0), 2),
                "avg_win_pct": round(aw, 2), "avg_loss_pct": round(al, 2),
                "payoff_ratio": round(pr, 2),
                "compound_mult": round(float(np.prod(1.0 + r)), 4),
            })
        return out

    # Also evaluate all Top1 eligible signals across 2021-2026 (unblocked by slot occupancy)
    ents, jjs, hds, brs, eds = [], [], [], [], []
    for et in sorted(qd_base.keys()):
        ed = str(dates[et])
        if "2024-09-24" <= ed <= "2024-10-10":
            continue
        for c in qd_base[et]:
            if float(c["score"]) >= 95.0 and -2.0 <= float(c["gap_pct"]) <= 4.5:
                sd = str(dates[int(c["sig_t"])])
                if "2024-09-24" <= sd <= "2024-10-10":
                    continue
                ents.append(et); jjs.append(int(c["m"])); hds.append(int(c["hold_days"]))
                brs.append(str(c["branch"])); eds.append(ed)
                break
    rets_top1, _, _ = eval_single_signal_l43(
        px, b["ma5"], b["ctx43"], b["max_sc"],
        np.array(ents, dtype=np.int32), np.array(jjs, dtype=np.int32), np.array(hds, dtype=np.int16), E0_EXIT, 30.0,
    )
    df_top1 = pd.DataFrame({"strat": brs, "entry_date": eds, "ret": rets_top1}).dropna()

    ed_tr = tr_base["entry_date"].astype(str)
    return {
        "executed_full": _agg(tr_base),
        "executed_is": _agg(tr_base[(ed_tr >= IS_LO) & (ed_tr <= IS_HI)]),
        "executed_val": _agg(tr_base[(ed_tr >= VAL_LO) & (ed_tr <= VAL_HI)]),
        "executed_vault": _agg(tr_base[(ed_tr >= VLT_LO) & (ed_tr <= VLT_HI)]),
        "top1_signal_full": _agg(df_top1),
    }


def run_pb0_audit(
    ctx: dict[str, Any], yctx: dict[str, Any], tr_base: pd.DataFrame, qd_base: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Audit all cold POL rcnt==1 signals & executed trades where sw2_t4<35 & sw2_pct_r20<0.25."""
    b, w4a, w45 = ctx["b"], ctx["w4a"], ctx["w45"]
    df, px, rf, feat = b["df"], b["px"], b["rf"], b["feat"]
    sp = FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    sc, tier, tk, br, hd = apply_final_scheme(ctx, sp)

    ds_all = df["date"].astype(str).to_numpy()
    c6_all = df["code6"].astype(str).str.zfill(6).to_numpy()
    ti_all = np.clip(df["sig_ti"].to_numpy(np.int32), 0, px["T"] - 1)
    jj_all = df["j"].to_numpy(np.int32)
    dates = px["dates"]

    # Recompute exact dim1..dim4 from B1 features cleanly
    c8, iw = feat["comp8"], feat["in_w8"]
    sc_pol_c = np.where(iw, c8["sc_pol"] + float(sp["cfg"].get("pol_off", -22.0)), -1e9)
    sc_us_c = np.where(iw, c8["sc_us"] + float(sp["cfg"].get("us_off", -10.0)), -1e9)
    sc_sg_c = np.where(iw, c8["sc_sg"] + float(sp["cfg"].get("sg_off", 0.0)), -1e9)
    sc_pb_c = np.where(iw, c8["sc_pb"] + float(sp["cfg"].get("pb_off", -12.0)), -1e9)
    rot_e = feat["sc_rot_v10"] > -1e8
    sc_rot_c = np.where(rot_e, feat["sc_rot_v10"] + float(sp["cfg"].get("rot_off", -3.0)), -1e9)
    stk_c = np.vstack([sc_pol_c, sc_us_c, sc_sg_c, sc_pb_c, sc_rot_c])
    dim1 = ((stk_c >= 86.0).sum(axis=0) >= 2).astype(int)
    fyl = feat["fyl"]
    dim2 = ((feat["t2_dual"] >= 58.0) | (feat["sw_r20"] >= 0.80)).astype(int)
    dim3 = ((feat["b180"] >= 0.92) | (sc_sg_c >= 86.0) | (sc_pb_c >= 86.0)).astype(int)
    dim4 = ((feat["lasa"] <= 12.0) & ((feat["inst1"] >= 0.02) | (feat["inst10"] >= 0.05) | (fyl >= 0.30))).astype(int)

    mkt_str = ((b["ctx43"]["t4"] >= 60.0) & (b["ctx43"]["t2"] >= 55.0)).any(axis=1)[ti_all]
    buyable = (ti_all + 1 < px["T"] - 1) & px["buyable_open"][np.minimum(ti_all + 1, px["T"] - 1), jj_all] & (px["ao"][np.minimum(ti_all + 1, px["T"] - 1), jj_all] > 0)
    gap_ok = (b["gap"] >= -2.0) & (b["gap"] <= 4.5)
    ex924 = ~((ds_all >= "2024-09-24") & (ds_all <= "2024-10-10"))

    exec_set = {(str(r.signal_date), str(r.code).zfill(6)): float(r.ret_pct) for r in tr_base.itertuples(index=False)}
    top1_set = set()
    for et, cands in qd_base.items():
        for c in cands:
            if float(c["score"]) >= 95.0 and -2.0 <= float(c["gap_pct"]) <= 4.5:
                top1_set.add((str(dates[int(c["sig_t"])]), str(c["code"]).zfill(6)))
                break

    cold_m = (
        (sc >= 95.0) & (br == "POL") & buyable & gap_ok & ex924
        & (rf["row_sw2_t4"] < 35.0) & (feat["sw_r20"] < 0.25) & (b["rc0"] == 1)
    )
    idxs = np.flatnonzero(cold_m)
    ents = np.minimum(ti_all[idxs] + 1, px["T"] - 1)
    rets_s, holds_s, rsns_s = eval_single_signal_l43(px, b["ma5"], b["ctx43"], b["max_sc"], ents, jj_all[idxs], hd[idxs], E0_EXIT, 30.0)

    rows = []
    for k_i, idx in enumerate(idxs):
        sd = str(ds_all[idx]); c6 = str(c6_all[idx]); ti = int(ti_all[idx])
        ed = str(dates[ents[k_i]])
        sl = "IS" if sd <= IS_HI else ("VAL" if sd <= VAL_HI else "VAULT")
        rows.append({
            "slice": sl, "signal_date": sd, "entry_date": ed, "code": c6,
            "name": str(df["name"].iloc[idx]), "sw2": str(w4a["sw2_nm"][idx]),
            "score": round(float(sc[idx]), 2), "sw2_t4": round(float(rf["row_sw2_t4"][idx]), 2),
            "sw2_pct_r20": round(float(feat["sw_r20"][idx]), 3), "rcnt": int(b["rc0"][idx]),
            "dim1": int(dim1[idx]), "dim2": int(dim2[idx]), "dim3": int(dim3[idx]), "dim4": int(dim4[idx]),
            "mkt_str": bool(mkt_str[idx]), "pm1_cnt": int(w45["pm1_cnt"][idx]),
            "fund_cnt": int(round(float(w45["full_fc"][idx]))), "fund_yoy_log": round(float(fyl[idx]), 3),
            "zsxq_90": int(w4a["zsxq_90"][idx]),
            "c3_dd120_pct": round(float(df["csi300_dd120"].iloc[idx]) * 100.0, 2),
            "ew_dd20_pct": round(float(df["ew_dd20"].iloc[idx]) * 100.0, 2),
            "ew_dd60_pct": round(float(yctx["ew_dd60"][ti]) * 100.0, 2),
            "is_top1": (sd, c6) in top1_set,
            "in_executed_slot": (sd, c6) in exec_set,
            "ret_pct": round(float(rets_s[k_i]) * 100.0, 2) if np.isfinite(rets_s[k_i]) else np.nan,
            "exit_reason": str(rsns_s[k_i]),
        })
    df_pb0 = pd.DataFrame(rows)
    def _sum(sub: pd.DataFrame) -> dict[str, Any]:
        sub = sub.dropna(subset=["ret_pct"])
        if sub.empty:
            return {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "pm1_zero_n": 0, "pm1_zero_wr": 0.0, "pm1_zero_mean": 0.0}
        z = sub[sub["pm1_cnt"] == 0]
        return {
            "n": int(len(sub)),
            "wr_pct": round(float((sub["ret_pct"] > 0).mean() * 100.0), 1),
            "mean_pct": round(float(sub["ret_pct"].mean()), 2),
            "pm1_zero_n": int(len(z)),
            "pm1_zero_wr": round(float((z["ret_pct"] > 0).mean() * 100.0), 1) if len(z) else 0.0,
            "pm1_zero_mean": round(float(z["ret_pct"].mean()), 2) if len(z) else 0.0,
        }
    return {
        "all_signals": _sum(df_pb0),
        "top1_signals": _sum(df_pb0[df_pb0["is_top1"]]),
        "executed_slot": _sum(df_pb0[df_pb0["in_executed_slot"]]),
        "rows": rows,
    }


def build_group_b_specs() -> dict[str, dict[str, Any]]:
    return {
        "B0_BASE": {"label": "Frozen L4.6 T10_Lean4_Spread", "b_mode": "none"},
        "PB1_M1_Rcnt2": {"label": "PB1: Tighten M1 POL exemption rcnt>=1 -> rcnt>=2", "b_mode": "m1_rcnt2"},
        "PB2a_NoPassiveETF_Block": {"label": "PB2a: Block POL when pm1==0 & sw2_t4<35 & sw_r20<0.25 (all days)", "b_mode": "pb2_block", "t4_th": 35.0, "sw_th": 0.25},
        "PB2b_NoPassiveETF_MktStr": {"label": "PB2b: Block POL when pm1==0 & sw2_t4<35 & sw_r20<0.25 & mkt_str", "b_mode": "pb2_mktstr", "t4_th": 35.0, "sw_th": 0.25},
        "PB2c_NoPassiveETF_Pen10": {"label": "PB2c: -10pt penalty (unclamped) when pm1==0 & sw2_t4<35 & sw_r20<0.25", "b_mode": "pb2_pen", "t4_th": 35.0, "sw_th": 0.25, "pen_val": 10.0},
        "PB3a_POL_Spread5_MktStr": {"label": "PB3a: Apply W4A_Spread(w=5, unclamped) to POL when mkt_str", "b_mode": "pb3_spread", "w_pol": 5.0},
        "PB3b_POL_Spread10_MktStr": {"label": "PB3b: Apply W4A_Spread(w=10, unclamped) to POL when mkt_str", "b_mode": "pb3_spread", "w_pol": 10.0},
        "PB3c_POL_ColdThemePen10": {"label": "PB3c: -10pt penalty (unclamped) on POL when mkt_str & fine_sub_buw<0.30", "b_mode": "pb3_coldpen", "ft_th": 0.30, "pen_val": 10.0},
        "PB4_DropPOL": {"label": "PB4: Remove POL branch completely", "b_mode": "drop_pol"},
        "PB5a_POL_C3DD15": {"label": "PB5a: POL only when csi300_dd120 <= -15%", "b_mode": "pb5_c3dd15", "c3_th": -0.15},
        "PB5b_POL_C3DD12_or_EW12": {"label": "PB5b: POL only when c3_dd120<=-12% | ew_dd20<=-12% | ew_dd60<=-15%", "b_mode": "pb5_or", "c3_th": -0.12, "ew20_th": -0.12, "ew60_th": -0.15},
        "PB5c_POL_EW12_or_EW60_15": {"label": "PB5c: POL only when ew_dd20<=-12% | ew_dd60<=-15%", "b_mode": "pb5_ew", "ew20_th": -0.12, "ew60_th": -0.15},
        "PB5d_POL_C3DD12_and_EW10": {"label": "PB5d: POL only when c3_dd120<=-12% & (ew_dd20<=-10% | ew_dd60<=-12%)", "b_mode": "pb5_and", "c3_th": -0.12, "ew20_th": -0.10, "ew60_th": -0.12},
        "PB5e_C3DD12_NoColdETF": {"label": "PB5e: PB5b major pullback AND block cold passive-ETF (PB2a)", "b_mode": "pb5_nocold", "c3_th": -0.12, "ew20_th": -0.12, "ew60_th": -0.15, "t4_th": 35.0, "sw_th": 0.25},
    }


def apply_group_b_scheme(
    ctx: dict[str, Any], yctx: dict[str, Any], sp: dict[str, Any], b_cfg: dict[str, Any],
    sc_in: np.ndarray | None = None, br_in: np.ndarray | None = None,
    rc_in: np.ndarray | None = None, tr_in: np.ndarray | None = None, hd_in: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Exact L4.6 T10_Lean4_Spread scorer with causal Group B POL gates before W5B queue-empty check."""
    b, w2, w4a, w45 = ctx["b"], ctx["w2"], ctx["w4a"], ctx["w45"]
    cfg = sp["cfg"]
    b_mode = str(b_cfg.get("b_mode", "none"))

    sc_0 = (b["sc0"] if sc_in is None else sc_in).astype(np.float64, copy=True)
    br_0 = (b["br0"] if br_in is None else br_in).copy()
    rc_0 = (b["rc0"] if rc_in is None else rc_in).copy()
    tr_0 = (b["tr0"] if tr_in is None else tr_in).copy()
    hd_0 = (b["hd0"] if hd_in is None else hd_in).copy()

    # 1. W5C
    if str(cfg.get("w5c_mode", "none")) == "sg_t4":
        sw_th = float(cfg.get("w5c_sw_th", 0.12))
        t4_fl = float(cfg.get("w5c_t4_fl", 2.0))
        t4_pwl = pwl(w45["t4"], [20.0, 40.0, 60.0, 80.0], [-8.0, 2.0, 10.0, 16.0])
        m_t4 = (br_0 == "SG") & (sc_0 >= 88.0) & (sc_0 < 95.0) & (rc_0 >= 3) & (w45["sw_r20"] >= sw_th) & (w45["t4"] < 40.0)
        adj_t4 = np.where(m_t4, np.maximum(0.0, t4_fl - t4_pwl), 0.0)
        cross = (sc_0 < 92.0) & (sc_0 + adj_t4 >= 92.0)
        sc_0 = np.where(sc_0 > -1e8, sc_0 + adj_t4 + np.where(cross, 6.0, 0.0), -1e9)

    # 2. L4.5 Base + M1 + W2C
    sc, tier, top_k, br, _ = apply_w2_scheme(b, w2, sp, sc_0, br_0, rc_0, tr_0)
    hd = hd_0

    # Group B POL filters applied BEFORE W4A and BEFORE W5B checks empty queue
    rf, feat, ctx43, df = b["rf"], b["feat"], b["ctx43"], b["df"]
    ti = w45["ti"]
    is_pol = br == "POL"
    mkt_str = ((ctx43["t4"] >= float(cfg["m1_mk_t4"])) & (ctx43["t2"] >= float(cfg["m1_mk_t2"]))).any(axis=1)[rf["sig_ti"]]

    if b_mode == "m1_rcnt2":
        ok_pol = (rf["row_sw2_t4"] >= float(cfg["m1_t4"])) | (feat["sw_r20"] >= float(cfg["m1_sw"])) | (rc_0 >= 2)
        sc = np.where(is_pol & mkt_str & (~ok_pol), np.float64(-1e9), sc)
    elif b_mode in ("pb2_block", "pb2_mktstr", "pb2_pen"):
        cold_etf = is_pol & (w45["pm1_cnt"] == 0) & (rf["row_sw2_t4"] < float(b_cfg.get("t4_th", 35.0))) & (feat["sw_r20"] < float(b_cfg.get("sw_th", 0.25)))
        if b_mode == "pb2_block":
            sc = np.where(cold_etf, np.float64(-1e9), sc)
        elif b_mode == "pb2_mktstr":
            sc = np.where(cold_etf & mkt_str, np.float64(-1e9), sc)
        else:
            sc = np.where(cold_etf & (sc >= 95.0), sc - float(b_cfg.get("pen_val", 10.0)), sc)
    elif b_mode == "drop_pol":
        sc = np.where(is_pol, np.float64(-1e9), sc)
    elif b_mode.startswith("pb5_"):
        c3dd = pd.to_numeric(df["csi300_dd120"], errors="coerce").fillna(0.0).to_numpy(np.float32)
        ew20 = pd.to_numeric(df["ew_dd20"], errors="coerce").fillna(0.0).to_numpy(np.float32)
        ew60 = yctx["ew_dd60"][ti]
        c3_th = float(b_cfg.get("c3_th", -0.12))
        ew20_th = float(b_cfg.get("ew20_th", -0.12))
        ew60_th = float(b_cfg.get("ew60_th", -0.15))
        if b_mode == "pb5_c3dd15":
            allow = c3dd <= c3_th
        elif b_mode == "pb5_or":
            allow = (c3dd <= c3_th) | (ew20 <= ew20_th) | (ew60 <= ew60_th)
        elif b_mode == "pb5_ew":
            allow = (ew20 <= ew20_th) | (ew60 <= ew60_th)
        elif b_mode == "pb5_and":
            allow = (c3dd <= c3_th) & ((ew20 <= ew20_th) | (ew60 <= ew60_th))
        else:  # pb5_nocold
            cold_etf = (w45["pm1_cnt"] == 0) & (rf["row_sw2_t4"] < float(b_cfg.get("t4_th", 35.0))) & (feat["sw_r20"] < float(b_cfg.get("sw_th", 0.25)))
            allow = ((c3dd <= c3_th) | (ew20 <= ew20_th) | (ew60 <= ew60_th)) & (~cold_etf)
        sc = np.where(is_pol & (~allow), np.float64(-1e9), sc)

    # 3. W4A_Spread (Non-POL clamped >=95.01, plus optional PB3 POL fine-theme spread/penalty)
    elig = sc >= 95.0
    is_np = br != "POL"
    w_fine = float(cfg.get("w4_w_fine", 0.0))
    if str(cfg.get("w4_fine_mode", "none")) != "none" and w_fine > 0.0:
        rk_arr = w4a["fine_sub_buw"]
        adj_f = np.where(is_np, w_fine * (rk_arr - 0.5) * 2.0, 0.0)
        adj_f = np.where(w4a["b2_bad"], np.minimum(adj_f, 0.0), adj_f)
        sc = np.where(elig, np.maximum(sc + adj_f, 95.01), sc)

    if b_mode == "pb3_spread":
        w_pol = float(b_cfg.get("w_pol", 5.0))
        adj_p = np.where(is_pol & (sc >= 95.0) & mkt_str, w_pol * (w4a["fine_sub_buw"] - 0.5) * 2.0, 0.0)
        sc = np.where(sc > -1e8, sc + adj_p, sc)
    elif b_mode == "pb3_coldpen":
        m_cp = is_pol & (sc >= 95.0) & mkt_str & (w4a["fine_sub_buw"] < float(b_cfg.get("ft_th", 0.30)))
        sc = np.where(m_cp, sc - float(b_cfg.get("pen_val", 10.0)), sc)

    # 4. W5B (US hardware rebound -> empty queue only)
    if str(cfg.get("w5b_mode", "none")) == "fresh2_al":
        T = int(w45["T"])
        ux = w45["us_sc"]
        dd60_th = float(cfg.get("w5b_dd60_th", -0.12))
        us_f1 = (
            ((ux["nv_dd60_p"] <= dd60_th) & (ux["nv_r1"] >= -0.01) & (((ux["nv_r3"] >= 0.07) & (ux["nv_r5"] >= 0.04)) | (ux["nv_r1"] >= 0.07)))
            | ((ux["sx_dd60_p"] <= dd60_th) & (ux["sx_r1"] >= -0.01) & (((ux["sx_r3"] >= 0.06) & (ux["sx_r5"] >= 0.03)) | (ux["sx_r1"] >= 0.06)))
        )
        us_ok = (pd.Series(us_f1.astype(int)).rolling(2, min_periods=1).max().to_numpy() > 0) & (ux["nv_r1"] >= -0.015) & (ux["sx_r1"] >= -0.015)
        has_day = np.zeros(T, dtype=bool)
        m95 = sc >= 95.0
        if m95.any():
            has_day[ti[m95]] = True
        tox_ok = (~w45["has_fatal"]) & (~w45["has_hard_p"]) & ((~w45["tox_raw"]) | (w45["has_alert"] & (~w45["has_red"])))
        m_5b = (
            (sc < 95.0) & w45["clean_base"] & tox_ok & w45["is_overseas"] & us_ok[ti]
            & (w45["dd20"] <= float(cfg.get("w5b_dd20_th", -0.12)))
            & (w45["r20"] <= float(cfg.get("w5b_r20_hi", -0.05)))
            & (w45["ret"] >= 0.04) & (w45["abps"] >= float(cfg.get("w5b_abps_th", 12.0)))
            & (w45["avm20"] >= 0.90) & (w45["ov_day_cnt"] >= int(cfg.get("w5b_ov_cnt", 2)))
            & (w45["pm1_cnt"] >= 1) & (~has_day[ti])
        )
        sc_5b = (
            90.0 + pwl(-w45["dd20"], [0.12, 0.22, 0.35], [0.0, 5.0, 9.0])
            + pwl(w45["ret"], [0.04, 0.08, 0.15], [0.0, 4.0, 8.0])
            + pwl(w45["abps"], [10.0, 25.0, 60.0], [0.0, 4.0, 7.0])
            + pwl(w45["pm1_cnt"], [1.0, 4.0, 10.0], [0.0, 3.0, 6.0])
        )
        sc = np.where(m_5b, np.maximum(sc_5b, 95.01), sc)
        tier = np.where(m_5b, np.int32(0), tier)
        br = np.where(m_5b, "US", br)
        hd = np.where(m_5b, np.int16(10), hd)

    return sc, tier, top_k, br, hd


def run_group_b_suite(
    ctx: dict[str, Any], yctx: dict[str, Any], tr_base: pd.DataFrame, run_mc: bool = True, n_mc: int = 50,
) -> dict[str, Any]:
    t0 = time.time()
    b, rmaps = ctx["b"], ctx["rmaps"]
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    sp_champ = FROZEN_FINAL_SPECS["T10_Lean4_Spread"]

    sc_b0, tr_b0, tk_b0, br_b0, hd_b0 = apply_group_b_scheme(ctx, yctx, sp_champ, {"b_mode": "none"})
    qd_b0 = build_l45_queue(b, sc_b0, tr_b0, tk_b0, sp_champ, rmaps, VLT_HI, hd_arr=hd_b0, br_arr=br_b0)

    branch_5y = compute_branch_5y_table(ctx, tr_base, qd_b0)
    pb0_audit = run_pb0_audit(ctx, yctx, tr_base, qd_b0)

    specs = build_group_b_specs()
    rows_m: list[dict[str, Any]] = []
    pol_cases: list[dict[str, Any]] = []
    m_b0_tr = {str(r.entry_date): r for r in tr_base.itertuples(index=False)}

    print(f"\n=== [Group B: {len(specs)} POL Variants on Frozen L4.6 T10_Lean4_Spread] ===")
    for bid, b_cfg in specs.items():
        sc, tier, tk, br, hd = apply_group_b_scheme(ctx, yctx, sp_champ, b_cfg)
        qd = build_l45_queue(b, sc, tier, tk, sp_champ, rmaps, VLT_HI, hd_arr=hd, br_arr=br)
        r30 = run_final_sim(ctx, qd, sp_champ, IS_LO, VLT_HI, 30.0, 95.0, True, -2.0, 4.5)
        r80 = run_final_sim(ctx, qd, sp_champ, IS_LO, VLT_HI, 80.0, 95.0, True, -2.0, 4.5)
        r120 = run_final_sim(ctx, qd, sp_champ, IS_LO, VLT_HI, 120.0, 95.0, True, -2.0, 4.5)
        mf, mi = slice_d15_metrics(r30, IS_LO, VLT_HI, True), slice_d15_metrics(r30, IS_LO, IS_HI, False)
        mv, mvl = slice_d15_metrics(r30, VAL_LO, VAL_HI, True), slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
        m80_f, m120_f, m120_v = slice_d15_metrics(r80, IS_LO, VLT_HI, True), slice_d15_metrics(r120, IS_LO, VLT_HI, True), slice_d15_metrics(r120, VLT_LO, VLT_HI, True)

        pi = build_paired_inputs_l45(b, sc_b0, qd_b0, sc, qd, 95.0, -2.0, 4.5)
        pdt = eval_paired_diff_l43(
            px, ma5, ctx43, pi["ds_1"], pi["ent_1o"], pi["jj_1o"], pi["hd_1o"],
            pi["ent_1n"], pi["jj_1n"], pi["hd_1n"], max_sc, max_sc, E0_EXIT, sp_champ["exit"], include_vault=True,
        )
        if bid != "B0_BASE":
            mx = {str(r.entry_date): r for r in r30["trades"].itertuples(index=False)}
            for ed in sorted(set(m_b0_tr) | set(mx)):
                r0, rx = m_b0_tr.get(ed), mx.get(ed)
                if r0 and rx and str(r0.code).zfill(6) == str(rx.code).zfill(6):
                    continue
                pol_cases.append({
                    "variant_id": bid, "entry_date": ed,
                    "base_code": str(r0.code).zfill(6) if r0 else "", "base_name": str(r0.name) if r0 else "",
                    "base_strat": str(r0.strat) if r0 else "", "base_ret_pct": float(r0.ret_pct) if r0 else np.nan,
                    "new_code": str(rx.code).zfill(6) if rx else "", "new_name": str(rx.name) if rx else "",
                    "new_strat": str(rx.strat) if rx else "", "new_ret_pct": float(rx.ret_pct) if rx else np.nan,
                })

        rows_m.append({
            "variant_id": bid, "label": b_cfg["label"],
            "full_30_mult": mf["mult"], "full_ex3": mf["ex3_mult"], "full_ex5": mf["ex5_mult"],
            "full_mdd_pct": mf["mdd_pct"], "full_calmar": mf["calmar"], "full_n": mf["n"],
            "full_wr_pct": mf["wr_pct"], "full_pnl_ratio": mf["pnl_ratio"],
            "full_c300_excess_pct": mf["csi300_excess_pct"],
            "is_30_mult": mi["mult"], "val_30_mult": mv["mult"],
            "vlt_30_mult": mvl["mult"], "vlt_ex3": mvl["ex3_mult"],
            "vlt_mdd_pct": mvl["mdd_pct"], "vlt_calmar": mvl["calmar"], "vlt_n": mvl["n"],
            "vlt_wr_pct": mvl["wr_pct"], "vlt_c300_excess_pct": mvl["csi300_excess_pct"],
            "full_80_mult": m80_f["mult"], "full_120_mult": m120_f["mult"], "vlt_120_mult": m120_v["mult"],
            "t1_is_pp": pdt["is"]["d_mean_pp"], "t1_is_chg": pdt["is"]["n_chg"],
            "t1_val_pp": pdt["val_ex924"]["d_mean_pp"], "t1_val_chg": pdt["val_ex924"]["n_chg"],
            "t1_vlt_pp": pdt["vault"]["d_mean_pp"], "t1_vlt_chg": pdt["vault"]["n_chg"],
        })
        print(
            f"  {bid:26s} | FULL={mf['mult']:6.2f}x (120b={m120_f['mult']:6.2f}x,mdd={mf['mdd_pct']:5.1f}%,cal={mf['calmar']:4.2f})"
            f" | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x VLT={mvl['mult']:4.2f}x | n={mf['n']:2d}"
        )

    if run_mc:
        print(f"\n=== [Group B MC{n_mc}: Paired CRN (10% day drop + +-10% entry/exit/PB params)] ===")
        rng = np.random.default_rng(202612042)
        all_dates = np.unique(b["feat"]["ds"])
        mc_store: dict[str, dict[str, list[float]]] = {bid: {"full": [], "vlt": [], "mdd": []} for bid in specs}
        pb_keys = ("t4_th", "sw_th", "pen_val", "w_pol", "ft_th", "c3_th", "ew20_th", "ew60_th")
        t_mc = time.time()
        for it in range(n_mc):
            world = sample_mc_world(rng, all_dates)
            pb_mults = {k: float(rng.uniform(0.9, 1.1)) for k in pb_keys}
            scm_b, hdm_b, brm_b, rcm_b, trm_b = score_l41_scheme(b["feat"], b["extras"], B1_SPEC, world["mc_w"])
            thm = float(B1_SPEC["thr"]) + world["dt"]
            kd_mask = np.array([d in world["keep_d"] for d in b["feat"]["ds"]], dtype=bool)
            scm_bd = np.where(kd_mask, scm_b, -1e9)
            sp_m, _ = perturb_final_spec(sp_champ, world)
            for bid, b_cfg in specs.items():
                bc_m = dict(b_cfg)
                for k in pb_keys:
                    if k in bc_m:
                        bc_m[k] = float(bc_m[k]) * pb_mults[k]
                scm, tier_m, tk_m, brm_m, hdm_m = apply_group_b_scheme(ctx, yctx, sp_m, bc_m, scm_bd, brm_b, rcm_b, trm_b, hdm_b)
                qm = build_l45_queue(b, scm, tier_m, tk_m, sp_m, rmaps, VLT_HI, thr=thm, hd_arr=hdm_m, br_arr=brm_m, rc_arr=rcm_b)
                rm = run_final_sim(ctx, qm, sp_m, IS_LO, VLT_HI, 30.0, thm, True, -2.0, 4.5 * world["g_sc"])
                mf_m, mv_m = slice_d15_metrics(rm, IS_LO, VLT_HI, True), slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
                mc_store[bid]["full"].append(mf_m["mult"])
                mc_store[bid]["vlt"].append(mv_m["mult"])
                mc_store[bid]["mdd"].append(mf_m["mdd_pct"])
            if (it + 1) % 10 == 0:
                print(f"  Group B MC{n_mc} progress: {it+1}/{n_mc} ({time.time()-t_mc:.1f}s)")

        b_af, b_av = np.array(mc_store["B0_BASE"]["full"]), np.array(mc_store["B0_BASE"]["vlt"])
        for row in rows_m:
            bid = row["variant_id"]
            af, av, am = np.array(mc_store[bid]["full"]), np.array(mc_store[bid]["vlt"]), np.array(mc_store[bid]["mdd"])
            row["mc50_full_med"] = round(float(np.median(af)), 2)
            row["mc50_vlt_med"] = round(float(np.median(av)), 2)
            row["mc50_worst_mdd"] = round(float(np.min(am)), 2)
            row["mc50_beat_l46_pct"] = round(float((af > b_af).mean() * 100.0), 1)
            row["mc50_vlt_beat_l46_pct"] = round(float((av > b_av).mean() * 100.0), 1)

    pd.DataFrame(rows_m).to_csv(OUT_DIR / "pol_variants.csv", index=False)
    return {
        "pol_variants": rows_m, "branch_5y": branch_5y, "pb0_audit": pb0_audit,
        "pol_cases": pd.DataFrame(pol_cases), "elapsed_sec": round(time.time() - t0, 1),
    }
