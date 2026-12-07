#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""rolling_pit_bt_lib.py — Strictly causal rolling-PIT concept correlation & L4.7 hypothesis tester."""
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
UPG_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207")
US_SPLIT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_us_chain_split_20261207")
for _p in (str(THIS_DIR), str(UPG_DIR), str(US_SPLIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import us_chain_split_lib as ulib  # noqa: E402
import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import zsxq_theme_lib as ztl  # noqa: E402
import run_zsxq_theme_backtest as rzt  # noqa: E402
import dominant_concept_bt_lib as dlib  # noqa: E402
import dual_fusion_bt_lib as flib  # noqa: E402
from l43_sim_engine import _eval_exit_l43  # noqa: E402
from w10_sim_engine import _compute_mae  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CONS_SW1 = rzt.CONS_SW1
SLIM4 = rzt.SLIM4
ZCFG = rzt.ZCFG
ZSXQ_LO = rzt.ZSXQ_LO


def compute_causal_rolling_corr_and_signals(
    ex_1d: np.ndarray, ex_3d: np.ndarray, ex_5d: np.ndarray, ex_20d: np.ndarray,
    sub_mask: np.ndarray, win: int = 250, min_p: int = 120,
    sis_thr: float = 0.35, see_thr: float = -0.25, max_jacc: float = 1.0,
) -> dict[str, np.ndarray]:
    """Compute strictly causal trailing <= t-1 rolling correlation & sister/seesaw signals."""
    T, KS = ex_1d.shape
    sis_r3 = np.full((T, KS), np.nan, dtype=np.float32)
    sis_r5 = np.full((T, KS), np.nan, dtype=np.float32)
    sis_r20 = np.full((T, KS), np.nan, dtype=np.float32)
    sis_all_neg = np.zeros((T, KS), dtype=bool)
    sis_all_r5_neg = np.zeros((T, KS), dtype=bool)
    sis_n = np.zeros((T, KS), dtype=np.int16)
    see_r5 = np.full((T, KS), np.nan, dtype=np.float32)
    see_max_r5 = np.full((T, KS), np.nan, dtype=np.float32)
    see_n = np.zeros((T, KS), dtype=np.int16)

    bits = [np.uint64(1) << np.uint64(s) for s in range(KS)]
    for t in range(min_p, T):
        lo = max(0, t - win)
        sub_x = ex_1d[lo:t]
        if not np.isnan(sub_x).any():
            xc = sub_x - sub_x.mean(axis=0, keepdims=True)
            sd = np.sqrt((xc * xc).sum(axis=0, keepdims=True))
            denom = sd.T @ sd
            with np.errstate(divide="ignore", invalid="ignore"):
                cmat = (xc.T @ xc) / np.where(denom > 0, denom, np.nan)
        else:
            cmat = pd.DataFrame(sub_x).corr(min_periods=min_p).to_numpy(np.float64)
        np.fill_diagonal(cmat, np.nan)
        if max_jacc < 1.0:
            m_prev = sub_mask[t - 1]
            b_arr = np.array([(m_prev & bits[s]) != 0 for s in range(KS)])  # (KS, N)
            cnts = b_arr.sum(axis=1)
            inter = b_arr.astype(np.int32) @ b_arr.T.astype(np.int32)
            union = cnts[:, None] + cnts[None, :] - inter
            jacc = inter / np.maximum(union, 1)
            cmat = np.where(jacc < max_jacc, cmat, np.nan)

        e3, e5, e20 = ex_3d[t], ex_5d[t], ex_20d[t]
        for i in range(KS):
            row = cmat[i]
            # Top-3 sisters >= sis_thr
            cand_s = np.flatnonzero(np.isfinite(row) & (row >= sis_thr))
            if len(cand_s):
                cand_s = cand_s[np.argsort(-row[cand_s])[:3]]
                v_s = [s for s in cand_s if np.isfinite(e5[s]) and np.isfinite(e20[s])]
                if v_s:
                    sis_n[t, i] = len(v_s)
                    sis_r5[t, i] = float(np.mean(e5[v_s]))
                    sis_r20[t, i] = float(np.mean(e20[v_s]))
                    sis_all_neg[t, i] = bool(np.all(e5[v_s] < 0.0) and np.all(e20[v_s] < 0.0))
                    sis_all_r5_neg[t, i] = bool(np.all(e5[v_s] < 0.0))
                v_s3 = [s for s in cand_s if np.isfinite(e3[s])]
                if v_s3:
                    sis_r3[t, i] = float(np.mean(e3[v_s3]))
            # Top-3 seesaw opponents <= see_thr
            cand_o = np.flatnonzero(np.isfinite(row) & (row <= see_thr))
            if len(cand_o):
                cand_o = cand_o[np.argsort(row[cand_o])[:3]]
                v_o = [k for k in cand_o if np.isfinite(e5[k])]
                if v_o:
                    see_n[t, i] = len(v_o)
                    see_r5[t, i] = float(np.mean(e5[v_o]))
                    see_max_r5[t, i] = float(np.max(e5[v_o]))

    return {
        "sis_r3": sis_r3, "sis_r5": sis_r5, "sis_r20": sis_r20,
        "sis_all_neg": sis_all_neg, "sis_all_r5_neg": sis_all_r5_neg, "sis_n": sis_n,
        "see_r5": see_r5, "see_max_r5": see_max_r5, "see_n": see_n,
    }


def extract_row_primary_sub(
    ctx: dict[str, Any], cutoff: str, plan: dict[str, Any] | None = None,
) -> np.ndarray:
    """Return strictly causal primary SUB_THEME index (0..59, -1 if none) for every row of df."""
    b = ctx["b"]
    df, px = b["df"], b["px"]
    cal = px["dates"]
    codes = px["codes"]
    T = int(px["T"])
    ti_all = np.clip(df["sig_ti"].to_numpy(np.int32), 0, T - 1)
    jj_all = df["j"].to_numpy(np.int32)
    row_sub = np.where(b["proj"]["has_sub"], b["proj"]["b_idx"], -1).astype(np.int16)
    if plan is None or cutoff < ZSXQ_LO:
        return row_sub

    ds_all = df["date"].astype(str).to_numpy()
    m_rep = (ds_all >= ZSXQ_LO) & plan["rep_flag"][ti_all, jj_all]
    if not m_rep.any():
        return row_sub

    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    fam_to_mem = {fi: [ztl.SUB_TO_IDX[m] for m in ztl.FAM_TO_MEMBERS[fid]] for fi, fid in enumerate(ztl.FAM_IDS)}
    fam_to_anc = {fi: ztl.SUB_TO_IDX[ztl.FAM_TO_ANCHOR[fid]] for fi, fid in enumerate(ztl.FAM_IDS)}

    raw_ev = pd.read_parquet(dlib.RAW_V2_EV_PQ)
    raw_ev = raw_ev[raw_ev["activation_date"].astype(str) <= cutoff].copy()
    raw_ev["ti"] = np.searchsorted(cal, raw_ev["activation_date"].astype(str).to_numpy(), side="left").astype(np.int32)
    raw_ev["j"] = raw_ev["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
    raw_ev = raw_ev[(raw_ev["ti"] < T) & (raw_ev["j"] >= 0)].sort_values(["j", "ti", "theme_idx"], kind="mergesort")

    # For each (j, ti) track cum_cnt per sub_idx
    raw_lu: dict[int, list[tuple[int, dict[int, int]]]] = {}
    for j, g in raw_ev.groupby("j", sort=False):
        st_c: dict[int, int] = {}
        lst: list[tuple[int, dict[int, int]]] = []
        for ti_s, tg in g.groupby("ti", sort=False):
            for r in tg.itertuples(index=False):
                st_c[int(r.theme_idx)] = int(r.cum_cnt)
            lst.append((int(ti_s), dict(st_c)))
        raw_lu[int(j)] = lst

    import bisect
    for ri in np.flatnonzero(m_rep):
        t_v, j_v = int(ti_all[ri]), int(jj_all[ri])
        fi = int(plan["rep_ids"][t_v, j_v, 0])
        mems = fam_to_mem[fi]
        if len(mems) == 1:
            row_sub[ri] = np.int16(mems[0])
        else:
            best_s = fam_to_anc[fi]
            lst = raw_lu.get(j_v)
            if lst:
                pos = bisect.bisect_right([x[0] for x in lst], t_v) - 1
                if pos >= 0:
                    cnts = lst[pos][1]
                    best_s = max(mems, key=lambda s: (cnts.get(s, 0), -s))
            row_sub[ri] = np.int16(best_s)
    return row_sub


def run_l47_sim_h4(
    ctx: dict[str, Any], qd: dict[int, list[dict[str, Any]]],
    start_date: str, end_date: str, rt_bps: float = 30.0, thr: float = 95.0,
    veto_fn: Callable[[dict[str, Any]], bool] | None = None,
    h4_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Causal single-slot simulator with optional H4 sister-cluster exit warning."""
    if h4_cfg is None:
        return p2c.run_pol_t2_sim(ctx, qd, start_date, end_date, rt_bps, thr, True, -2.0, 4.5, veto_fn, None)

    b = ctx["b"]
    px, ma5, ctx43, max_sc = b["px"], b["ma5"], b["ctx43"], b["max_sc"]
    dates = px["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = p2c.calc_fee_rates(rt_bps)

    sis_r3 = h4_cfg["sis_r3"]
    sub_lut = h4_cfg["sub_lut"]
    min_age = int(h4_cfg.get("min_age", 3))
    r3_thr = float(h4_cfg.get("r3_thr", -0.04))
    max_cr = float(h4_cfg.get("max_cr", 99.0))

    cash, pos, last_exit_t = 1.0, None, -999
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    trades: list[dict[str, Any]] = []

    def _pick(t: int) -> dict[str, Any] | None:
        if "2024-09-24" <= str(dates[t]) <= "2024-10-10":
            return None
        for cand in qd.get(t, []):
            if cand["sig_t"] < i0 or cand["score"] < float(thr):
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
                    "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]),
                    "exit_date": str(dates[t]), "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(t),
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
                px_e = float(c["p_in"])
                sub_i = sub_lut.get((int(c["sig_t"]), str(c["code"]).zfill(6)), -1)
                pos = {
                    "branch": c["branch"], "m": int(c["m"]), "sig_t": int(c["sig_t"]), "ent_t": t,
                    "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                    "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "", "b2_ext": False,
                    "sc": float(c["score"]), "res_cnt": int(c["res_cnt"]), "rank": int(c["rank"]),
                    "gap": float(c["gap_pct"]), "name": c["name"], "sw2": c["sw2"],
                    "H_base": int(c["hold_days"]), "sub_i": int(sub_i),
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
                if not trig:
                    age = t - pos["ent_t"] + 1
                    si = pos["sub_i"]
                    is_zt = bool(px["is_zt"][t, m])
                    cr = cur_ac / pos["px_in"] - 1.0
                    if (not is_zt) and age >= min_age and si >= 0 and cr < max_cr:
                        sr3 = float(sis_r3[t, si])
                        if np.isfinite(sr3) and sr3 <= r3_thr:
                            trig, rsn = True, "H4_SISTER_WARN"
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
            "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]),
            "exit_date": str(dates[i1]), "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(i1),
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
    }


def eval_variant_d15(
    ctx: dict[str, Any], pctx: dict[str, Any], zf: dict[str, Any],
    sw1_map: dict[str, str], cutoff: str,
    sc_mod: np.ndarray | None = None, br_mod: np.ndarray | None = None,
    hd_mod: np.ndarray | None = None, tier_mod: np.ndarray | None = None,
    h4_cfg: dict[str, Any] | None = None, is_trunc: bool = False,
) -> dict[str, Any]:
    b = ctx["b"]
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    if sc_mod is None:
        sc, tier, tk, br, hd = c2.apply_l47_scheme(ctx, pctx, sp, pf_cfg, abl=SLIM4)
        sc = s2.apply_zsxq_overlay(sc, br, zf, ZCFG)
    else:
        sc, tier, tk, br, hd = sc_mod, tier_mod, int(sp["cfg"].get("top_k", 999)), br_mod, hd_mod

    qd = p2c.build_l45_queue(b, sc, tier, tk, sp, ctx["rmaps"], cutoff, hd_arr=hd, br_arr=br)
    veto_fn = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in CONS_SW1)
    r30 = run_l47_sim_h4(ctx, qd, c2.IS_LO, cutoff, 30.0, 95.0, veto_fn, h4_cfg)
    if is_trunc:
        return {"trades": r30["trades"]}

    r0 = run_l47_sim_h4(ctx, qd, c2.IS_LO, cutoff, 0.0, 95.0, veto_fn, h4_cfg)
    r120 = run_l47_sim_h4(ctx, qd, c2.IS_LO, cutoff, 120.0, 95.0, veto_fn, h4_cfg)
    rw30 = run_l47_sim_h4(ctx, qd, ZSXQ_LO, cutoff, 30.0, 95.0, veto_fn, h4_cfg)

    m5_0 = p2c.slice_d15_metrics(r0, c2.IS_LO, cutoff, True)
    m5_30 = p2c.slice_d15_metrics(r30, c2.IS_LO, cutoff, True)
    m5_120 = p2c.slice_d15_metrics(r120, c2.IS_LO, cutoff, True)
    m4_30 = p2c.slice_d15_metrics(r30, "2022-01-01", cutoff, True)
    m3_30 = p2c.slice_d15_metrics(r30, "2024-01-01", cutoff, True)
    mo_30 = p2c.slice_d15_metrics(r30, c2.VLT_LO, cutoff, True)
    mo_120 = p2c.slice_d15_metrics(r120, c2.VLT_LO, cutoff, True)
    mw_30 = p2c.slice_d15_metrics(rw30, ZSXQ_LO, cutoff, True)

    tr = r30["trades"].copy()
    return {
        "metrics": {
            "5Y_0bps": round(m5_0["mult"], 2), "5Y_30bps": round(m5_30["mult"], 2), "5Y_120bps": round(m5_120["mult"], 2),
            "5Y_ex3": round(m5_30["ex3_mult"], 2), "5Y_ex300": round(m5_30["csi300_excess_pct"], 1),
            "4Y_30bps": round(m4_30["mult"], 2), "3Y_30bps": round(m3_30["mult"], 2),
            "OOS_30bps": round(mo_30["mult"], 2), "OOS_120bps": round(mo_120["mult"], 2),
            "OOS_MDD_pct": round(mo_30["mdd_pct"], 2), "OOS_Calmar": round(mo_30["calmar"], 2),
            "OOS_n": int(mo_30["n"]), "OOS_WR_pct": round(mo_30["wr_pct"], 1),
            "WIN_30bps": round(mw_30["mult"], 2), "WIN_MDD_pct": round(mw_30["mdd_pct"], 2),
            "WIN_Calmar": round(mw_30["calmar"], 2), "WIN_n": int(mw_30["n"]), "WIN_WR_pct": round(mw_30["wr_pct"], 1),
            "MDD_pct": round(m5_30["mdd_pct"], 2), "Calmar": round(m5_30["calmar"], 2),
            "n_trades": int(m5_30["n"]), "WR_pct": round(m5_30["wr_pct"], 1),
        },
        "trades": tr,
        "trades_2024": tr[tr["exit_date"] <= "2024-12-31"].copy(),
    }


def diff_trades_full(vid: str, base_tr: pd.DataFrame, new_tr: pd.DataFrame) -> list[dict[str, Any]]:
    bm = {str(r.entry_date): r for r in base_tr.itertuples(index=False)}
    nm = {str(r.entry_date): r for r in new_tr.itertuples(index=False)}
    out: list[dict[str, Any]] = []
    for dt in sorted(set(bm) | set(nm)):
        a, x = bm.get(dt), nm.get(dt)
        if a is None or x is None or a.code != x.code or abs(a.ret - x.ret) > 1e-6 or a.strat != x.strat or a.exit_date != x.exit_date:
            dtype = "ADDED" if a is None else ("REMOVED" if x is None else ("REPLACED" if a.code != x.code else "CHANGED"))
            out.append({
                "variant_id": vid, "entry_date": dt, "diff_type": dtype,
                "base_code": a.code if a else "", "base_name": a.name if a else "",
                "base_strat": a.strat if a else "", "base_exit": a.exit_date if a else "",
                "base_reason": getattr(a, "exit_reason", "") if a else "",
                "base_ret_pct": round(float(a.ret) * 100.0, 2) if a else None,
                "new_code": x.code if x else "", "new_name": x.name if x else "",
                "new_strat": x.strat if x else "", "new_exit": x.exit_date if x else "",
                "new_reason": getattr(x, "exit_reason", "") if x else "",
                "new_ret_pct": round(float(x.ret) * 100.0, 2) if x else None,
            })
    return out
