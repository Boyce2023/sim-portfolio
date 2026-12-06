#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""pol_t2_common.py — Read-only adapter, PIT policy counterattack loader, POL fix scorer & T+2 sim."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
FINAL_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l46_final_synthesis_audit_20261204")
AUDIT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l46_youzi_crash_exit_and_pol_audit_20261204")
for _p in (str(THIS_DIR), str(FINAL_DIR), str(AUDIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from l46_final_common import (  # noqa: E402
    B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, E0_EXIT, IS_HI, IS_LO,
    VAL_HI, VAL_LO, VLT_HI, VLT_LO, build_final_context, build_l45_queue,
    calc_fee_rates, eval_paired_diff_l43, pwl, rss_mb, score_l41_scheme,
    slice_d15_metrics, verify_raw_trades,
)
from l46_final_schemes import (  # noqa: E402
    FROZEN_FINAL_SPECS, apply_final_scheme, apply_w2_scheme,
    perturb_final_spec, sample_mc_world,
)
from l43_sim_engine import _eval_exit_l43, eval_single_signal_l43  # noqa: E402
from w10_sim_engine import _compute_mae  # noqa: E402

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
POLICY_DIR = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1"
EVENTS_PQ = POLICY_DIR / "master_events_v2_latest.parquet"
PANEL_PQ = POLICY_DIR / "daily_market_panel_v2_latest.parquet"

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"


def build_policy_ctx(ctx: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Build strictly PIT (<= cutoff) policy + market counterattack arrays & (sig_t, m) lookup."""
    b, w45 = ctx["b"], ctx["w45"]
    px, df = b["px"], b["df"]
    T = int(px["T"])
    d2i = px["d2i"]

    ev = pd.read_parquet(EVENTS_PQ, columns=["event_date", "tradable_date", "market_rescue_signal"])
    ev = ev[ev["tradable_date"].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}$")].copy()
    ev = ev[(ev["tradable_date"].astype(str) <= cutoff) & (ev["event_date"].astype(str) <= cutoff)]

    has_p2_day = np.zeros(T, dtype=bool)
    for td, sig in zip(ev["tradable_date"].astype(str), ev["market_rescue_signal"]):
        if int(sig) == 2 and td in d2i:
            has_p2_day[d2i[td]] = True
    has_p2_5td = pd.Series(has_p2_day.astype(int)).rolling(6, min_periods=1).max().to_numpy() > 0

    dp = pd.read_parquet(
        PANEL_PQ,
        columns=["date", "up_ratio", "bench_cc_ret", "amount_ratio_20d", "etf_nt_weighted_flow_5d_yi"],
    )
    dp["ds"] = pd.to_datetime(dp["date"]).dt.strftime("%Y-%m-%d")
    dp = dp[dp["ds"] <= cutoff]

    up_ratio_t = np.zeros(T, dtype=np.float64)
    bench_ret_t = np.zeros(T, dtype=np.float64)
    amt_r20_t = np.ones(T, dtype=np.float64)
    etf_flow5d_t = np.zeros(T, dtype=np.float64)
    for ds_v, ur, br_r, ar, ef in zip(
        dp["ds"], dp["up_ratio"], dp["bench_cc_ret"],
        dp["amount_ratio_20d"], dp["etf_nt_weighted_flow_5d_yi"],
    ):
        if ds_v in d2i:
            ti = d2i[ds_v]
            up_ratio_t[ti] = float(ur) if np.isfinite(ur) else 0.0
            bench_ret_t[ti] = float(br_r) if np.isfinite(br_r) else 0.0
            amt_r20_t[ti] = float(ar) if np.isfinite(ar) else 1.0
            etf_flow5d_t[ti] = float(ef) if np.isfinite(ef) else 0.0

    ew20_row = pd.to_numeric(df["ew_dd20"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    ti_all = w45["ti"]
    jj_all = df["j"].to_numpy(np.int32)
    row_lookup: dict[tuple[int, int], int] = {}
    for i in range(len(df)):
        if b["sc0"][i] >= 50.0:
            row_lookup[(int(ti_all[i]), int(jj_all[i]))] = i

    return {
        "has_p2_5td": has_p2_5td,
        "up_ratio_t": up_ratio_t,
        "bench_ret_t": bench_ret_t,
        "amt_r20_t": amt_r20_t,
        "etf_flow5d_t": etf_flow5d_t,
        "ew20_row": ew20_row,
        "row_lookup": row_lookup,
    }


def apply_pol_fix_scheme(
    ctx: dict[str, Any], pctx: dict[str, Any], sp: dict[str, Any], pf_cfg: dict[str, Any],
    sc_in: np.ndarray | None = None, br_in: np.ndarray | None = None,
    rc_in: np.ndarray | None = None, tr_in: np.ndarray | None = None, hd_in: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Apply frozen L4.6 T10_Lean4_Spread with Part-1 POL fix before W4A & W5B."""
    b, w2, w4a, w45 = ctx["b"], ctx["w2"], ctx["w4a"], ctx["w45"]
    rf, feat = b["rf"], b["feat"]
    cfg = sp["cfg"]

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

    # 2. L4.5 + W2C
    sc, tier, top_k, br, _ = apply_w2_scheme(b, w2, sp, sc_0, br_0, rc_0, tr_0)
    hd = hd_0

    # 2.5 Part-1 POL Fixes
    pf_mode = str(pf_cfg.get("pf_mode", "none"))
    is_pol = br == "POL"
    t4_th = float(pf_cfg.get("t4_th", 35.0))
    sw_th = float(pf_cfg.get("sw_th", 0.25))
    cold_etf = is_pol & (w45["pm1_cnt"] == 0) & (rf["row_sw2_t4"] < t4_th) & (feat["sw_r20"] < sw_th)

    if pf_mode == "heavy_pen":
        pen_v = float(pf_cfg.get("pen_val", 25.0))
        sc = np.where(cold_etf & (sc >= 95.0), sc - pen_v, sc)
    elif pf_mode in ("rerank", "rerank_clamped"):
        pm1 = w45["pm1_cnt"]
        b1 = float(pf_cfg.get("pm_bon1", 5.0))
        b3 = float(pf_cfg.get("pm_bon3", 8.0))
        fc_th = float(pf_cfg.get("fc_th", 80.0))
        pen_r = float(pf_cfg.get("pen_val", 15.0))
        bonus = np.where(pm1 >= 3, b3, np.where(pm1 >= 1, b1, 0.0))
        pen_arr = np.where((pm1 == 0) & (w45["full_fc"] >= fc_th) & (rf["row_sw2_t4"] < t4_th), pen_r, 0.0)
        if pf_mode == "rerank_clamped":
            sc = np.where(is_pol & (sc >= 95.0), np.maximum(sc + bonus - pen_arr, 95.01), sc)
        else:
            sc = np.where(is_pol & (sc >= 95.0), sc + bonus - pen_arr, sc)
    elif pf_mode == "tier_demote_cold":
        tier = np.where(cold_etf, np.int32(-1), tier)
    elif pf_mode == "tier_demote_pm0":
        tier = np.where(is_pol & (w45["pm1_cnt"] == 0), np.int32(-1), tier)
    elif pf_mode in ("counter_all_drop", "counter_pm0_drop", "counter_cold_drop"):
        ti = w45["ti"]
        bench_th = float(pf_cfg.get("bench_th", 0.015))
        up_th = float(pf_cfg.get("up_th", 0.80))
        ew_th = float(pf_cfg.get("ew_th", -0.12))
        gate = pctx["has_p2_5td"][ti] | (pctx["bench_ret_t"][ti] >= bench_th) | (pctx["up_ratio_t"][ti] >= up_th) | (pctx["ew20_row"] <= ew_th)
        if pf_mode == "counter_all_drop":
            sc = np.where(is_pol & (~gate), np.float64(-1e9), sc)
        elif pf_mode == "counter_pm0_drop":
            sc = np.where(is_pol & (w45["pm1_cnt"] == 0) & (~gate), np.float64(-1e9), sc)
        else:
            sc = np.where(cold_etf & (~gate), np.float64(-1e9), sc)

    # 3. W4A_Spread
    elig = sc >= 95.0
    is_np = br != "POL"
    w_fine = float(cfg.get("w4_w_fine", 0.0))
    if str(cfg.get("w4_fine_mode", "none")) != "none" and w_fine > 0.0:
        adj_f = np.where(is_np, w_fine * (w4a["fine_sub_buw"] - 0.5) * 2.0, 0.0)
        adj_f = np.where(w4a["b2_bad"], np.minimum(adj_f, 0.0), adj_f)
        sc = np.where(elig, np.maximum(sc + adj_f, 95.01), sc)

    # 4. W5B
    if str(cfg.get("w5b_mode", "none")) == "fresh2_al":
        T = int(w45["T"])
        ti = w45["ti"]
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


def run_pol_t2_sim(
    ctx: dict[str, Any], qd: dict[int, list[dict[str, Any]]],
    start_date: str, end_date: str, rt_bps: float = 30.0, thr: float = 95.0,
    exclude_924: bool = True, min_gap_pct: float = -2.0, max_gap_pct: float = 4.5,
    veto_fn: Callable[[dict[str, Any]], bool] | None = None,
    t2_rule_fn: Callable[[str, dict[str, Any], float], Any] | None = None,
) -> dict[str, Any]:
    """Causal single-slot simulator supporting Top1 day-veto AND branch-adaptive T+2 entry."""
    b = ctx["b"]
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    dates = px["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = calc_fee_rates(rt_bps)

    cash, pos, last_exit_t = 1.0, None, -999
    pending_t2: tuple[dict[str, Any], int] | None = None
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    trades: list[dict[str, Any]] = []
    n_code6_ties = 0

    def _pick(t: int) -> dict[str, Any] | None:
        if exclude_924 and ("2024-09-24" <= str(dates[t]) <= "2024-10-10"):
            return None
        for cand in qd.get(t, []):
            if cand["sig_t"] < i0 or cand["score"] < float(thr):
                continue
            if exclude_924 and ("2024-09-24" <= str(dates[cand["sig_t"]]) <= "2024-10-10"):
                continue
            if cand["gap_pct"] > max_gap_pct or cand["gap_pct"] < min_gap_pct:
                continue
            if veto_fn is not None and veto_fn(cand):
                return None
            return cand
        return None

    def _open_pos(c: dict[str, Any], ent_t: int, px_e: float, cash_in: float) -> dict[str, Any]:
        return {
            "branch": c["branch"], "m": int(c["m"]), "sig_t": int(c["sig_t"]), "ent_t": ent_t,
            "px_in": px_e, "cb": cash_in, "sh": (cash_in / (1.0 + c_buy)) / px_e, "last_ac": px_e,
            "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "", "b2_ext": False,
            "sc": float(c["score"]), "res_cnt": int(c["res_cnt"]), "rank": int(c["rank"]),
            "gap": float(c["gap_pct"]), "name": c["name"], "sw2": c["sw2"], "H_base": int(c["hold_days"]),
        }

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
            entered = False
            if t2_rule_fn is not None and pending_t2 is not None:
                cand2, t1 = pending_t2
                pending_t2 = None
                if t == t1 + 1 and not (exclude_924 and ("2024-09-24" <= str(dates[t]) <= "2024-10-10")):
                    m2 = int(cand2["m"])
                    if px["ht"][t, m2] and px["buyable_open"][t, m2] and np.isfinite(px["ao"][t, m2]) and px["ao"][t, m2] > 0:
                        d1_oc = float(px["ac_ff"][t1, m2] / px["ao"][t1, m2] - 1.0) if (px["ht"][t1, m2] and px["ao"][t1, m2] > 0) else 0.0
                        if bool(t2_rule_fn("confirm_t2", cand2, d1_oc)):
                            pos = _open_pos(cand2, t, float(px["ao"][t, m2]), cash)
                            cash = 0.0; entered = True
            if not entered:
                c = _pick(t)
                if c is not None:
                    act = "buy_t1" if t2_rule_fn is None else str(t2_rule_fn("on_t1", c, 0.0))
                    if act == "buy_t1":
                        if c.get("tied_code6", False):
                            n_code6_ties += 1
                        pos = _open_pos(c, t, float(c["p_in"]), cash)
                        cash = 0.0
                    elif act == "wait_t2":
                        pending_t2 = (c, t)
        else:
            pending_t2 = None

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
                trig, rsn = _eval_exit_l43(pos, t, px, ma5, ctx43, max_sc, E0_EXIT)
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
        "trades": pd.DataFrame(trades), "c300": px["c300_c"][i0 : i1 + 1], "n_code6_ties": n_code6_ties,
    }


def eval_paired_top1_with_veto(
    ctx: dict[str, Any], qd_base: dict[int, list[dict[str, Any]]],
    qd_new: dict[int, list[dict[str, Any]]], veto_new_fn: Callable[[dict[str, Any]], bool] | None = None,
    thr: float = 95.0, min_gap: float = -2.0, max_gap: float = 4.5,
) -> dict[str, Any]:
    """Paired Daily-Top1 diff respecting veto-to-cash when #1 passed candidate triggers veto."""
    b = ctx["b"]
    px = b["px"]
    dates = px["dates"]

    def _top1(qd: dict[int, list[dict[str, Any]]], vf: Callable[[dict[str, Any]], bool] | None) -> dict[str, tuple[int, int, int]]:
        mp: dict[str, tuple[int, int, int]] = {}
        for et, cands in qd.items():
            for c in cands:
                if min_gap <= float(c["gap_pct"]) <= max_gap and float(c["score"]) >= thr:
                    d_s = str(dates[int(c["sig_t"])])
                    if vf is not None and vf(c):
                        mp[d_s] = (int(et), -1, 0)
                    else:
                        mp[d_s] = (int(et), int(c["m"]), int(c["hold_days"]))
                    break
        return mp

    mo, mn = _top1(qd_base, None), _top1(qd_new, veto_new_fn)
    all_ds = sorted(set(mo) | set(mn))
    n1 = len(all_ds)
    eo, jo, ho = np.zeros(n1, np.int32), np.full(n1, -1, np.int32), np.zeros(n1, np.int16)
    en, jn, hn = np.zeros(n1, np.int32), np.full(n1, -1, np.int32), np.zeros(n1, np.int16)
    for i, d_v in enumerate(all_ds):
        ro, rn = mo.get(d_v), mn.get(d_v)
        eo[i] = ro[0] if ro is not None else rn[0]
        jo[i] = ro[1] if ro is not None else -1
        ho[i] = ro[2] if ro is not None else 0
        en[i] = rn[0] if rn is not None else ro[0]
        jn[i] = rn[1] if rn is not None else -1
        hn[i] = rn[2] if rn is not None else 0

    return eval_paired_diff_l43(
        px, b["ma5"], b["ctx43"], np.array(all_ds), eo, jo, ho, en, jn, hn,
        b["max_sc"], b["max_sc"], E0_EXIT, E0_EXIT, include_vault=True,
    )
