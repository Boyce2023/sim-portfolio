#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_w4a_schemes.py — Wave 4A frozen scheme specs, scorer, defense sim & MC perturber."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from l46_w4a_common import E0_EXIT, calc_fee_rates, run_l43_sim
from l46_w2_schemes import BASE_L45_CFG, W1C3_OVR, apply_w2_scheme, perturb_w2_spec
from l43_sim_engine import _eval_exit_l43
from w10_sim_engine import _compute_mae
from l46_w4a_features import CONS_NARROW

W2AC_OVR: dict[str, Any] = {
    **W1C3_OVR,
    "w2a_mode": "sg_recov_safe", "w2a_r20_th": 0.01, "w2a_ma20_th": 0.50, "w2a_t4_th": 45.0, "w2a_off": 7.0,
    "w2c_w_lag": 5.0, "w2c_w_bon": 1.5,
}
W4A_CORE_OVR: dict[str, Any] = {
    **W2AC_OVR,
    "w4_fine_mode": "sub_buw", "w4_w_fine": 10.0, "w4_swd_pen": 8.0, "w4_pwr_pen": 8.0, "w4_cyz_pen": 10.0,
}


def _sp(label: str, use_w1c3: bool = False, **overrides: Any) -> dict[str, Any]:
    cfg = {**BASE_L45_CFG, **overrides}
    return {"label": label, "use_w1c3": use_w1c3, "cfg": cfg, "exit": E0_EXIT}


FROZEN_W4A_SPECS: dict[str, dict[str, Any]] = {
    "BASE_L45": _sp("L4.5 Baseline (S3_C2_Rot)"),
    "W2C_LagOnly_Pen5": _sp("W2C Core: 60d Wave-2 Laggard (-5pt)", w2c_w_lag=5.0, w2c_w_bon=0.0),
    "W1C3_Plus_W2AC": _sp("W1+W2 Winner (W1_C3 + W2A_Safe + W2C_Full)", use_w1c3=True, **W2AC_OVR),
    "W4A1_FineSubSW3": _sp("4A-1: SUB+SW3 Fine Theme (NP, w=8, B2safe)", w4_fine_mode="sub_sw3", w4_w_fine=8.0),
    "W4A1_FineBuwen": _sp("4A-1: SUB+BuwenMaster Fine Theme (NP, w=10, B2safe)", w4_fine_mode="sub_buw", w4_w_fine=10.0),
    "W4A1_Spread_SWD_Pwr": _sp("4A-1: FineBuwen(10) + SWDevBull(-8) + BigPwr(-8)", w4_fine_mode="sub_buw", w4_w_fine=10.0, w4_swd_pen=8.0, w4_pwr_pen=8.0),
    "W4A1_CounterLeader": _sp("4A-1+: Bear Counter-Trend Leader Unlock (BuwTop15, t4>=55)", w4_cl_mode="buw15", w4_cl_t4=55.0),
    "W4A2_ConsYZ_Pen10": _sp("4A-2: Consumer Youzi (fc<20|zt) Soft -10pt", w4_cyz_pen=10.0),
    "W4A2_ConsYZ_Veto": _sp("4A-2: Consumer Youzi (fc<20|zt) Hard Veto", w4_cyz_veto=True),
    "W4A2_FakeBear_Prem": _sp("4A-2: Premise W2B FakeBear (-6pt HiVol Only)", w4_fb_prem_w=6.0, w4_fb_r20_th=-0.01, w4_fb_ma20_th=0.42),
    "W4A2_CovFilter_NP6": _sp("4A-2: SmallCap(<100亿)+ZeroCov(Broker<=1,ZSXQ=0,fc<20) -6pt", w4_cov_pen=6.0),
    "W4A_Core": _sp("4A Core (NoDef): W12 + FineBuw(10) + SWD(-8) + Pwr(-8) + ConsYZ(-10)", use_w1c3=True, **W4A_CORE_OVR),
    "W4A_Core_Wide12": _sp("4A Core Wide(12): W4A_Core w_fine=12.0", use_w1c3=True, **{**W4A_CORE_OVR, "w4_w_fine": 12.0}),
    "W4A_Core_Plus_CL": _sp("4A Core + CounterLeader Unlock", use_w1c3=True, **{**W4A_CORE_OVR, "w4_cl_mode": "buw15", "w4_cl_t4": 55.0}),
    "W4A_Core_Plus_Prem": _sp("4A Core + CounterLeader + Premise FakeBear", use_w1c3=True, **{**W4A_CORE_OVR, "w4_cl_mode": "buw15", "w4_cl_t4": 55.0, "w4_fb_prem_w": 6.0, "w4_fb_r20_th": -0.01, "w4_fb_ma20_th": 0.42}),
    "W4A_Def_ConsWeak_Cash": _sp("4A Def(b): Cash on ConsTop1(ma20<0.35)|WeakNP(ma20<0.20)", use_w1c3=True, **{**W4A_CORE_OVR, "w4_def_mode": "cash", "w4_def_trig": "cons_weak", "w4_def_c_ma20": 0.35, "w4_def_w_ma20": 0.20}),
    "W4A_Def_ConsWeak_BOC": _sp("4A Def(c): BOC(601988>MA20,5d) on ConsTop1|WeakNP", use_w1c3=True, **{**W4A_CORE_OVR, "w4_def_mode": "boc", "w4_def_trig": "cons_weak", "w4_def_c_ma20": 0.35, "w4_def_w_ma20": 0.20, "w4_boc_hold": 5}),
    "W4A_Def_EmptyWeak_BOC": _sp("4A Def(c2): BOC(601988>MA20,10d) on EmptyExtreme(ma20<0.18)", use_w1c3=True, **{**W4A_CORE_OVR, "w4_def_mode": "boc", "w4_def_trig": "empty_weak", "w4_def_w_ma20": 0.18, "w4_boc_hold": 10}),
}


def apply_w4a_scheme(
    bundle: dict[str, Any], w4a: dict[str, Any], sp: dict[str, Any],
    sc_in: np.ndarray | None = None, br_in: np.ndarray | None = None,
    rc_in: np.ndarray | None = None, tr_in: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Apply L4.5/W1/W2 base + Wave 4A adjustments strictly causally."""
    w2 = w4a["w2"]
    sc, tier, top_k, br, hd = apply_w2_scheme(bundle, w2, sp, sc_in, br_in, rc_in, tr_in)
    cfg = sp["cfg"]
    ti = w4a["ti"]
    reg_d = w2["reg_dual"][ti]

    # 1. Bear Counter-Trend Leading Industry Unlock (when ~reg_dual)
    cl_mode = str(cfg.get("w4_cl_mode", "none"))
    if cl_mode == "buw15":
        cl_cond = (~reg_d) & (w4a["r_th_rk20"] >= 0.85) & (w4a["r_th_r20"] >= 0.05) & (w4a["t2_sw2_t4"] >= float(cfg.get("w4_cl_t4", 55.0))) & w4a["inst_act"]
        sc_c = np.where(cl_cond & (w2["sc_rot_noreg"] >= 95.0), w2["sc_rot_noreg"], -1e9)
        u = (sc_c >= 95.0) & (sc_c > sc)
        tier = np.where(u, 2 * (bundle["def_rk"] >= float(cfg["a1_top_rk"])).astype(np.int32) + 1, tier)
        sc = np.where(u, sc_c, sc)
        br = np.where(u, "ROT", br)
        hd = np.where(u, np.int16(10), hd)

    is_np = br != "POL"

    # 2. Premise-based Fake-Stable Bear Guard (high-vol only; exempts low-vol dividend)
    fb_w = float(cfg.get("w4_fb_prem_w", 0.0))
    if fb_w > 0.0:
        th50 = w2["th50"]
        bear_i = np.clip((-th50["med_r20"][ti] + float(cfg.get("w4_fb_r20_th", -0.01))) / 0.05, 0.0, 1.0) * np.clip((float(cfg.get("w4_fb_ma20_th", 0.42)) - th50["pct_ma20"][ti]) / 0.15, 0.0, 1.0)
        fake_i = bear_i * np.clip((w2["c300_dd120"][ti] + 0.14) / 0.08, 0.0, 1.0)
        sc = np.where(sc >= 95.0, sc - fb_w * fake_i * is_np * w4a["is_hi_vol"], sc)

    # 3. Soft adjustments within >=95 pool (clamped >= 95.01 so zero forced cash!)
    adj = np.zeros(len(sc), dtype=np.float64)
    f_mode = str(cfg.get("w4_fine_mode", "none"))
    w_fine = float(cfg.get("w4_w_fine", 0.0))
    if f_mode != "none" and w_fine > 0.0:
        rk_arr = w4a["fine_sub_sw3"] if f_mode == "sub_sw3" else w4a["fine_sub_buw"]
        adj_f = np.where(is_np, w_fine * (rk_arr - 0.5) * 2.0, 0.0)
        adj += np.where(w4a["b2_bad"], np.minimum(adj_f, 0.0), adj_f)

    swd_pen = float(cfg.get("w4_swd_pen", 0.0))
    if swd_pen > 0.0:
        adj -= np.where(w4a["is_sw_dev"] & reg_d, swd_pen, 0.0)

    pwr_pen = float(cfg.get("w4_pwr_pen", 0.0))
    if pwr_pen > 0.0:
        adj -= np.where(w4a["is_big_pwr"], pwr_pen, 0.0)

    cyz_pen = float(cfg.get("w4_cyz_pen", 0.0))
    cons_yz = w4a["is_cons_nr"] & ((w2["fc"] < 20.0) | w4a["is_zt"])
    if cyz_pen > 0.0:
        adj -= np.where(cons_yz, cyz_pen, 0.0)

    cov_pen = float(cfg.get("w4_cov_pen", 0.0))
    if cov_pen > 0.0:
        adj -= np.where(w4a["cov_zero_sm100"] & is_np, cov_pen, 0.0)

    elig = sc >= 95.0
    sc = np.where(elig, np.maximum(sc + adj, 95.01), sc)

    if bool(cfg.get("w4_cyz_veto", False)):
        sc = np.where(cons_yz, np.float64(-1e9), sc)

    return sc, tier, top_k, br, hd


def run_w4a_sim(
    bundle: dict[str, Any], w4a: dict[str, Any], qd: dict[int, list[dict[str, Any]]],
    sp: dict[str, Any], start_date: str, end_date: str,
    rt_bps: float = 30.0, thr: float = 95.0, exclude_924: bool = True,
    min_gap_pct: float = -2.0, max_gap_pct: float = 4.5,
) -> dict[str, Any]:
    """Run L4.3 simulator when def_mode=='none', or strictly causal defense wrapper for Cash/BOC."""
    cfg = sp["cfg"]
    def_mode = str(cfg.get("w4_def_mode", "none"))
    px, ma5, ctx43, max_sc = bundle["px"], bundle["ma5"], bundle["ctx43"], bundle["max_sc"]
    if def_mode == "none":
        return run_l43_sim(px, qd, ma5, ctx43, max_sc, start_date, end_date, rt_bps, thr, sp["exit"], exclude_924, min_gap_pct, max_gap_pct)

    trig_type = str(cfg.get("w4_def_trig", "cons_weak"))
    c_ma20 = float(cfg.get("w4_def_c_ma20", 0.35))
    w_ma20 = float(cfg.get("w4_def_w_ma20", 0.20))
    bh = int(round(float(cfg.get("w4_boc_hold", 5))))
    w2 = w4a["w2"]
    th50 = w2["th50"]
    boc_ok = w4a["boc_ok"]
    j_boc = int(w4a["j_boc"])

    dates = px["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = calc_fee_rates(rt_bps)

    def _pick(t: int, skip_cons: bool = False) -> dict[str, Any] | None:
        if exclude_924 and ("2024-09-24" <= str(dates[t]) <= "2024-10-10"):
            return None
        for cand in qd.get(t, []):
            if cand["sig_t"] < i0 or cand["score"] < float(thr):
                continue
            if exclude_924 and ("2024-09-24" <= str(dates[cand["sig_t"]]) <= "2024-10-10"):
                continue
            if cand["gap_pct"] > max_gap_pct or cand["gap_pct"] < min_gap_pct:
                continue
            if skip_cons and cand["sw2"] in CONS_NARROW:
                continue
            return cand
        return None

    cash, pos, last_exit_t = 1.0, None, -999
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    trades: list[dict[str, Any]] = []
    n_code6_ties = 0

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = 1.0 if wt == 0 else (cash if pos is None else (pos["sh"] * pos["last_ac"]))

        if pos is not None and pos["pending"]:
            m = pos["m"]
            if px["ht"][t, m] and px["sellable_open"][t, m] and np.isfinite(px["ao"][t, m]) and px["ao"][t, m] > 0:
                ex_px = float(px["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                net_r = float(proc / pos["cb"] - 1.0)
                mae_l, mae_c = _compute_mae(px, pos["ent_t"], t, m, pos["px_in"])
                trades.append({
                    "strat": pos["branch"], "ticker": str(px["tickers"][m]), "code": str(px["codes"][m]),
                    "name": pos["name"], "sw2": pos["sw2"],
                    "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]), "entry_hhmm": 925,
                    "exit_date": str(dates[t]), "exit_hhmm": 925,
                    "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(t),
                    "hold_days": int(t - pos["ent_t"]), "score": float(pos["sc"]),
                    "res_cnt": int(pos["res_cnt"]), "pick_rank": int(pos["rank"]),
                    "open_gap_pct": float(pos["gap"]), "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
                    "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
                    "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
                    "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": pos["reason"],
                })
                cash = proc; pos = None; last_exit_t = t

        if t < i1 and pos is None and (t - last_exit_t >= 1):
            c = _pick(t)
            st = t - 1
            act = "PASS"
            if st >= i0 and not (exclude_924 and ("2024-09-24" <= str(dates[t]) <= "2024-10-10")):
                p20, mr20 = float(th50["pct_ma20"][st]), float(th50["med_r20"][st])
                if trig_type == "cons_weak":
                    hit = ((c is not None and c["sw2"] in CONS_NARROW and p20 < c_ma20) or (c is not None and c["branch"] != "POL" and p20 < w_ma20 and mr20 < -0.02))
                else:  # empty_weak
                    hit = (c is None) and (p20 < w_ma20) and (mr20 < -0.02)
                if hit:
                    if def_mode == "cash":
                        act = "SKIP"
                    elif def_mode == "boc":
                        act = "BOC" if bool(boc_ok[st]) else ("SKIP" if c is not None else "PASS")

            if act == "BOC" and px["ht"][t, j_boc] and px["buyable_open"][t, j_boc] and np.isfinite(px["ao"][t, j_boc]) and px["ao"][t, j_boc] > 0:
                px_e = float(px["ao"][t, j_boc])
                pos = {
                    "branch": "DEF_BOC", "m": j_boc, "sig_t": st, "ent_t": t,
                    "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                    "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "", "b2_ext": False,
                    "sc": 0.0, "res_cnt": 0, "rank": 1, "gap": 0.0, "name": "中国银行", "sw2": "国有大型银行Ⅱ",
                    "H_base": bh, "is_def": True,
                }
                cash = 0.0
            elif act == "PASS" and c is not None:
                if c.get("tied_code6", False):
                    n_code6_ties += 1
                px_e = float(c["p_in"])
                pos = {
                    "branch": c["branch"], "m": int(c["m"]), "sig_t": int(c["sig_t"]), "ent_t": t,
                    "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                    "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "", "b2_ext": False,
                    "sc": float(c["score"]), "res_cnt": int(c["res_cnt"]), "rank": int(c["rank"]),
                    "gap": float(c["gap_pct"]), "name": c["name"], "sw2": c["sw2"], "H_base": int(c["hold_days"]),
                    "is_def": False,
                }
                cash = 0.0

        if pos is not None:
            m = pos["m"]
            held_vec[wt] = 1.0
            ht_t = bool(px["ht"][t, m])
            cur_ac = float(px["ac_ff"][t, m]) if (ht_t and np.isfinite(px["ac_ff"][t, m]) and px["ac_ff"][t, m] > 0) else pos["last_ac"]
            cur_ah = float(px["ah"][t, m]) if (ht_t and np.isfinite(px["ah"][t, m]) and px["ah"][t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            end_eq = pos["sh"] * cur_ac
            if not pos["pending"]:
                if pos.get("is_def", False):
                    age = t - pos["ent_t"] + 1
                    if age >= pos["H_base"]:
                        pos["pending"] = True; pos["reason"] = f"DEF_TIME_{pos['H_base']}D"
                    elif t + 1 <= i1 and _pick(t + 1, skip_cons=True) is not None:
                        pos["pending"] = True; pos["reason"] = "DEF_RECOVER_SIG"
                else:
                    trig, rsn = _eval_exit_l43(pos, t, px, ma5, ctx43, max_sc, sp["exit"])
                    if trig:
                        pos["pending"] = True; pos["reason"] = rsn
        else:
            end_eq = cash

        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        m = pos["m"]
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        net_r = float(proc / pos["cb"] - 1.0)
        mae_l, mae_c = _compute_mae(px, pos["ent_t"], i1, m, pos["px_in"])
        trades.append({
            "strat": pos["branch"], "ticker": str(px["tickers"][m]), "code": str(px["codes"][m]),
            "name": pos["name"], "sw2": pos["sw2"],
            "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]), "entry_hhmm": 925,
            "exit_date": str(dates[i1]), "exit_hhmm": 1500,
            "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(i1),
            "hold_days": int(i1 - pos["ent_t"]), "score": float(pos["sc"]),
            "res_cnt": int(pos["res_cnt"]), "pick_rank": int(pos["rank"]),
            "open_gap_pct": float(pos["gap"]), "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": "HOLDING_OPEN_EOD",
        })

    return {
        "dates": dates_w, "daily_ret": pret, "held_frac": held_vec,
        "trades": pd.DataFrame(trades), "c300": px["c300_c"][i0 : i1 + 1],
        "n_code6_ties": n_code6_ties,
    }


def perturb_w4a_spec(sp: dict[str, Any], rng: np.random.Generator) -> tuple[dict[str, Any], dict[str, Any]]:
    """Joint +-10% perturbation of L4.5/W1/W2 and Wave 4A thresholds/weights."""
    sp2, ex = perturb_w2_spec(sp, rng)
    cfg = dict(sp2["cfg"])
    for k in ("w4_w_fine", "w4_swd_pen", "w4_pwr_pen", "w4_cyz_pen", "w4_cl_t4", "w4_fb_prem_w", "w4_cov_pen", "w4_def_c_ma20", "w4_def_w_ma20"):
        if k in cfg:
            cfg[k] = float(cfg[k]) * float(rng.uniform(0.9, 1.1))
    return {"label": sp["label"], "use_w1c3": sp.get("use_w1c3", False), "cfg": cfg, "exit": ex}, ex
