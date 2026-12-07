#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""rot_midhold_cut_lib.py — ROT-only mid-hold stop-loss sim & 28-trade diagnostics."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
SPLIT_DIR = Path(
    "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_us_chain_split_20261207"
)
P2_DIR = Path(
    "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l46_pol_rerank_and_t2_branch_entry_20261204"
)
W2_DIR = Path(
    "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_missed_wave2_sub_zsxq_5m_20261204"
)
for _p in (str(SPLIT_DIR), str(P2_DIR), str(W2_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import us_chain_split_lib as ulib  # noqa: E402
import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
from l43_sim_engine import _eval_exit_l43  # noqa: E402
from w10_sim_engine import _compute_mae  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"

CONS_SW1 = {"食品饮料", "商贸零售", "社会服务", "美容护理", "纺织服饰", "家用电器"}
SLIM4 = {"drop_dim1": True, "drop_demine_lasa": True, "drop_rot_overheat": True}
ZCFG = {"mode": "combo_rk_np_z90v", "th": 140.0}


def build_v1_bundle(cutoff: str, pool_mode: str, sw1_map: dict[str, str]) -> dict[str, Any]:
    """Build strictly PIT V1_SPLIT_3PURE context, scores, and queue."""
    base_ctx = c2.build_final_context(cutoff, pool_mode)
    base_pctx = p2c.build_policy_ctx(base_ctx, cutoff)
    base_zf = s2.attach_zsxq_to_l461(base_ctx, cutoff)
    w8_aux = ulib.load_w8_aux_for_pool(base_ctx["b"]["df"], cutoff, pool_mode)
    cf, pf, zf = ulib.rebuild_ctx_for_us_variant(
        base_ctx, base_pctx, base_zf, w8_aux, cutoff, ulib.V1_CHAINS, ulib.map_v1,
    )
    b = cf["b"]
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc, tier, tk, br, hd = c2.apply_l47_scheme(cf, pf, sp, pf_cfg, abl=SLIM4)
    sc = s2.apply_zsxq_overlay(sc, br, zf, ZCFG)
    qd = p2c.build_l45_queue(b, sc, tier, tk, sp, cf["rmaps"], cutoff, hd_arr=hd, br_arr=br)
    veto_fn = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in CONS_SW1)
    return {"ctx": cf, "sc": sc, "tier": tier, "br": br, "hd": hd, "qd": qd, "veto_fn": veto_fn}


def build_nonrot_evening_flags(
    ctx: dict[str, Any], sc: np.ndarray, br: np.ndarray, qd: dict[int, list[dict[str, Any]]],
    cutoff: str, min_gap: float = -2.0, max_gap: float = 4.5,
) -> dict[str, np.ndarray]:
    """Daily PIT flags: whether a non-ROT L4.7 candidate >= 95 passes on evening t."""
    b = ctx["b"]
    df, px = b["df"], b["px"]
    T = int(px["T"])
    dates = px["dates"]
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    ds_all = df["date"].astype(str).to_numpy()
    non924 = ~((ds_all >= "2024-09-24") & (ds_all <= "2024-10-10"))
    nonrot_sc95 = np.zeros(T, dtype=bool)
    m_ev = (
        np.isfinite(sc) & (sc >= 95.0)
        & np.isin(br, ["POL", "US", "SG", "PB"])
        & (ds_all <= cutoff) & non924 & (sig_ti >= 0) & (sig_ti < T - 2)
    )
    if m_ev.any():
        nonrot_sc95[sig_ti[m_ev]] = True

    nonrot_qd95 = np.zeros(T, dtype=bool)
    for et, cands in qd.items():
        st = et - 1
        if not (0 <= st < T - 2):
            continue
        if "2024-09-24" <= str(dates[st]) <= "2024-10-10":
            continue
        if "2024-09-24" <= str(dates[et]) <= "2024-10-10":
            continue
        for c in cands:
            if float(c["score"]) >= 95.0 and str(c["branch"]) != "ROT" and (min_gap <= float(c["gap_pct"]) <= max_gap):
                nonrot_qd95[st] = True
                break
    return {"nonrot_sc95": nonrot_sc95, "nonrot_qd95": nonrot_qd95}


def run_rot_cut_sim(
    ctx: dict[str, Any], qd: dict[int, list[dict[str, Any]]],
    start_date: str, end_date: str, rt_bps: float = 30.0,
    veto_fn: Callable[[dict[str, Any]], bool] | None = None,
    rot_rule_fn: Callable[[dict[str, Any], int, dict[str, Any], np.ndarray, float, dict[str, Any]], tuple[bool, str]] | None = None,
    rot_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Exact mirror of p2c.run_pol_t2_sim with optional ROT-only mid-hold exit hook."""
    b = ctx["b"]
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    dates = px["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = p2c.calc_fee_rates(rt_bps)
    rctx = rot_ctx or {}

    cash, pos, last_exit_t = 1.0, None, -999
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    trades: list[dict[str, Any]] = []
    n_code6_ties = 0

    def _pick(t: int) -> dict[str, Any] | None:
        if "2024-09-24" <= str(dates[t]) <= "2024-10-10":
            return None
        for cand in qd.get(t, []):
            if cand["sig_t"] < i0 or cand["score"] < 95.0:
                continue
            if "2024-09-24" <= str(dates[cand["sig_t"]]) <= "2024-10-10":
                continue
            if cand["gap_pct"] > 4.5 or cand["gap_pct"] < -2.0:
                continue
            if veto_fn is not None and veto_fn(cand):
                return None
            return cand
        return None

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
            if c is not None:
                if c.get("tied_code6", False):
                    n_code6_ties += 1
                px_e = float(c["p_in"])
                pos = {
                    "branch": c["branch"], "m": int(c["m"]), "sig_t": int(c["sig_t"]), "ent_t": t,
                    "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                    "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "", "b2_ext": False,
                    "sc": float(c["score"]), "res_cnt": int(c["res_cnt"]), "rank": int(c["rank"]),
                    "gap": float(c["gap_pct"]), "name": c["name"], "sw2": c["sw2"], "H_base": int(c["hold_days"]),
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
                trig, rsn = _eval_exit_l43(pos, t, px, ma5, ctx43, max_sc, p2c.E0_EXIT)
                if (not trig) and (rot_rule_fn is not None) and (pos["branch"] == "ROT") and (not bool(px["is_zt"][t, m])):
                    trig, rsn = rot_rule_fn(pos, t, px, ma5, cur_ac, rctx)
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


def extract_rot_paths(
    ctx: dict[str, Any], base_trades: pd.DataFrame, ev_flags: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Build per-day D1..D8 close return & diagnostic table for all 28 baseline ROT trades."""
    b = ctx["b"]
    px, ma5 = b["px"], b["ma5"]
    rot = base_trades[base_trades["strat"] == "ROT"].copy()
    rows = []
    for tr_idx, r in enumerate(rot.itertuples(index=False), 1):
        m = int(px["c2m"][str(r.code).zfill(6)])
        ent_t = int(r.ent_t)
        px_in = float(r.entry_adj_px)
        row: dict[str, Any] = {
            "rot_idx": tr_idx, "code": str(r.code).zfill(6), "name": r.name, "sw2": r.sw2,
            "entry_date": r.entry_date, "exit_date": r.exit_date, "ret_pct": float(r.ret_pct),
            "is_winner": int(float(r.ret) > 0), "peak_held_pct": float(r.peak_held_pct),
            "mae_low_pct": float(r.mae_low_pct),
        }
        pk_h, last_ac = 0.0, px_in
        for age in range(1, 9):
            t = ent_t + age - 1
            ht_t = bool(px["ht"][t, m])
            cur_ac = float(px["ac_ff"][t, m]) if (ht_t and np.isfinite(px["ac_ff"][t, m]) and px["ac_ff"][t, m] > 0) else last_ac
            cur_ah = float(px["ah"][t, m]) if (ht_t and np.isfinite(px["ah"][t, m]) and px["ah"][t, m] > 0) else cur_ac
            last_ac = cur_ac
            pk_h = max(pk_h, cur_ah / px_in - 1.0)
            cr_pct = round((cur_ac / px_in - 1.0) * 100.0, 2)
            ma5_v = float(ma5[t, m]) if np.isfinite(ma5[t, m]) else cur_ac
            row[f"D{age}_cls_pct"] = cr_pct
            if age in (3, 4, 5, 6):
                row[f"D{age}_below_ma5"] = int(cur_ac < ma5_v)
                row[f"D{age}_pk_pct"] = round(pk_h * 100.0, 2)
                row[f"D{age}_nonrot_ev"] = int(bool(ev_flags["nonrot_sc95"][t]))
                row[f"D{age}_nonrot_qd"] = int(bool(ev_flags["nonrot_qd95"][t]))
                row[f"D{age}_zt"] = int(bool(px["is_zt"][t, m]))
                row[f"D{age}_ht"] = int(ht_t)
                if t + 1 < int(px["T"]):
                    ao_nxt = float(px["ao"][t + 1, m])
                    row[f"D{age + 1}_open_pct"] = round((ao_nxt / px_in - 1.0) * 100.0, 2) if np.isfinite(ao_nxt) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def eval_variant_d15(
    vid: str, full_b: dict[str, Any], tr_b: dict[str, Any],
    rot_rule_fn: Any, rot_ctx_f: dict[str, Any], rot_ctx_t: dict[str, Any],
    base_tr: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run full (0/30/120bps) + 2024-12-31 truncation parity and compute all D15 metrics."""
    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    cf, qdf, vf = full_b["ctx"], full_b["qd"], full_b["veto_fn"]
    ct, qdt, vt = tr_b["ctx"], tr_b["qd"], tr_b["veto_fn"]

    r30 = run_rot_cut_sim(cf, qdf, c2.IS_LO, full_cut, 30.0, vf, rot_rule_fn, rot_ctx_f)
    r0 = run_rot_cut_sim(cf, qdf, c2.IS_LO, full_cut, 0.0, vf, rot_rule_fn, rot_ctx_f)
    r120 = run_rot_cut_sim(cf, qdf, c2.IS_LO, full_cut, 120.0, vf, rot_rule_fn, rot_ctx_f)
    rt = run_rot_cut_sim(ct, qdt, c2.IS_LO, trunc_cut, 30.0, vt, rot_rule_fn, rot_ctx_t)

    t_full_24 = r30["trades"][r30["trades"]["exit_date"] <= trunc_cut].copy()
    t_tr = rt["trades"]
    trunc_ok = (len(t_full_24) == len(t_tr)) and all(
        a.code == b.code and a.entry_date == b.entry_date and abs(a.ret - b.ret) < 1e-12
        for a, b in zip(t_full_24.itertuples(index=False), t_tr.itertuples(index=False))
    )

    m5_0 = p2c.slice_d15_metrics(r0, c2.IS_LO, full_cut, True)
    m4_0 = p2c.slice_d15_metrics(r0, "2022-01-01", full_cut, True)
    m3_0 = p2c.slice_d15_metrics(r0, "2024-01-01", full_cut, True)
    mo_0 = p2c.slice_d15_metrics(r0, c2.VLT_LO, full_cut, True)

    m5_30 = p2c.slice_d15_metrics(r30, c2.IS_LO, full_cut, True)
    m4_30 = p2c.slice_d15_metrics(r30, "2022-01-01", full_cut, True)
    m3_30 = p2c.slice_d15_metrics(r30, "2024-01-01", full_cut, True)
    mo_30 = p2c.slice_d15_metrics(r30, c2.VLT_LO, full_cut, True)

    m5_120 = p2c.slice_d15_metrics(r120, c2.IS_LO, full_cut, True)
    m4_120 = p2c.slice_d15_metrics(r120, "2022-01-01", full_cut, True)
    m3_120 = p2c.slice_d15_metrics(r120, "2024-01-01", full_cut, True)
    mo_120 = p2c.slice_d15_metrics(r120, c2.VLT_LO, full_cut, True)

    tr = r30["trades"].copy()
    rot_sub = tr[tr["strat"] == "ROT"]
    rot_cuts = int(rot_sub["exit_reason"].astype(str).str.startswith("ROT_").sum())
    rot_mult = float(np.prod(1.0 + rot_sub["ret"].to_numpy(np.float64))) if len(rot_sub) else 1.0
    rot_wr = float((rot_sub["ret"] > 0).mean() * 100.0) if len(rot_sub) else 0.0

    metrics = {
        "id": vid,
        "5Y_0bps": round(m5_0["mult"], 2), "5Y_30bps": round(m5_30["mult"], 2), "5Y_120bps": round(m5_120["mult"], 2),
        "5Y_Ex3_30bps": round(m5_30["ex3_mult"], 2), "5Y_ex300_30bps": round(m5_30["csi300_excess_pct"], 1),
        "4Y_0bps": round(m4_0["mult"], 2), "4Y_30bps": round(m4_30["mult"], 2), "4Y_120bps": round(m4_120["mult"], 2),
        "3Y_0bps": round(m3_0["mult"], 2), "3Y_30bps": round(m3_30["mult"], 2), "3Y_120bps": round(m3_120["mult"], 2),
        "3Y_ex300_30bps": round(m3_30["csi300_excess_pct"], 1),
        "OOS_0bps": round(mo_0["mult"], 2), "OOS_30bps": round(mo_30["mult"], 2), "OOS_120bps": round(mo_120["mult"], 2),
        "OOS_ex300_30bps": round(mo_30["csi300_excess_pct"], 1), "OOS_ex300_120bps": round(mo_120["csi300_excess_pct"], 1),
        "MDD_pct": round(m5_30["mdd_pct"], 2), "Calmar": round(m5_30["calmar"], 2),
        "OOS_MDD_pct": round(mo_30["mdd_pct"], 2), "OOS_Calmar": round(mo_30["calmar"], 2),
        "n_trades": int(m5_30["n"]), "WR_pct": round(m5_30["wr_pct"], 1),
        "OOS_n": int(mo_30["n"]), "OOS_WR_pct": round(mo_30["wr_pct"], 1),
        "rot_n": int(len(rot_sub)), "rot_cuts": rot_cuts, "rot_wr_pct": round(rot_wr, 1), "rot_mult": round(rot_mult, 3),
        "trunc_ok": bool(trunc_ok),
    }
    diffs = build_rot_trade_diffs(base_tr, tr) if base_tr is not None else pd.DataFrame()
    return {"metrics": metrics, "trades": tr, "diffs": diffs}


def build_rot_trade_diffs(base_tr: pd.DataFrame, new_tr: pd.DataFrame) -> pd.DataFrame:
    bm = {str(r.entry_date): r for r in base_tr.itertuples(index=False)}
    nm = {str(r.entry_date): r for r in new_tr.itertuples(index=False)}
    rows = []
    for dt in sorted(set(bm) | set(nm)):
        a, x = bm.get(dt), nm.get(dt)
        if a is None or x is None or a.code != x.code or abs(a.ret - x.ret) > 1e-6 or a.exit_date != x.exit_date:
            dtype = "ADDED" if a is None else ("REMOVED" if x is None else ("REPLACED" if a.code != x.code else "CUT_CHANGED"))
            rows.append({
                "entry_date": dt, "diff_type": dtype,
                "base_code": a.code if a else "", "base_name": a.name if a else "", "base_strat": a.strat if a else "",
                "base_hold": int(a.hold_days) if a else None, "base_exit": a.exit_date if a else "",
                "base_ret_pct": round(float(a.ret) * 100.0, 2) if a else None, "base_reason": a.exit_reason if a else "",
                "new_code": x.code if x else "", "new_name": x.name if x else "", "new_strat": x.strat if x else "",
                "new_hold": int(x.hold_days) if x else None, "new_exit": x.exit_date if x else "",
                "new_ret_pct": round(float(x.ret) * 100.0, 2) if x else None, "new_reason": x.exit_reason if x else "",
            })
    return pd.DataFrame(rows)
