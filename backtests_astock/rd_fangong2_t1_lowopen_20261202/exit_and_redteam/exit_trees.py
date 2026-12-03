#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
exit_trees.py — Exact A-share T+1 exit engine for E1..E6 and D15 evaluation.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

EXIT_NAMES = [
    "E1_T2_Open",
    "E2_T2_Close",
    "E3_D1_TP8",
    "E3_D1_TP10",
    "E3_Pin_TP8",
    "E3_Pin_TP10",
    "E4_3to4_Tree",
    "E5_MA5_D5",
    "E5_MA5_D6",
    "E6_D3",
    "E6_D4",
    "E6_D5",
    "E6_D6",
]


def _defer_open(m: dict[str, Any], start_tr: int, j: int, T: int) -> tuple[int, float]:
    so, sc = m["sellable_open"], m["sellable_close"]
    for tr in range(start_tr, min(start_tr + 20, T)):
        if so[tr, j]:
            return tr, float(m["ao"][tr, j])
        if tr > start_tr and sc[tr, j]:
            return tr, float(m["ac"][tr, j])
    for tr in range(start_tr, T):
        if m["ht"][tr, j] and np.isfinite(m["ac"][tr, j]):
            return tr, float(m["ac"][tr, j])
    return min(start_tr, T - 1), float(m["ac"][min(start_tr, T - 1), j])


def _defer_close(m: dict[str, Any], start_tr: int, j: int, T: int) -> tuple[int, float]:
    sc = m["sellable_close"]
    for tr in range(start_tr, min(start_tr + 25, T)):
        if sc[tr, j]:
            return tr, float(m["ac"][tr, j])
    for tr in range(start_tr, T):
        if m["ht"][tr, j] and np.isfinite(m["ac"][tr, j]):
            return tr, float(m["ac"][tr, j])
    tr_f = min(start_tr, T - 1)
    return tr_f, float(m["ac"][tr_f, j])


def _ride_zt_close(m: dict[str, Any], start_tr: int, j: int, T: int, max_tr: int = 12) -> tuple[int, float]:
    ht, is_zt, sc = m["ht"], m["is_zt"], m["sellable_close"]
    for tr in range(start_tr, min(start_tr + max_tr, T)):
        if not ht[tr, j]:
            continue
        if (not is_zt[tr, j]) and sc[tr, j]:
            return tr, float(m["ac"][tr, j])
    return _defer_close(m, min(start_tr + max_tr, T - 1), j, T)


def _try_tp(m: dict[str, Any], tr: int, j: int, tgt_adj: float, tp_buf: float = 0.003) -> tuple[bool, float, str]:
    if not m["ht"][tr, j]:
        return False, np.nan, ""
    ao_v, ah_v = float(m["ao"][tr, j]), float(m["ah"][tr, j])
    zt_v = float(m["zt_px_adj"][tr, j])
    if m["sellable_open"][tr, j] and np.isfinite(ao_v) and ao_v >= tgt_adj:
        return True, ao_v, "gap_tp"
    if np.isfinite(zt_v) and tgt_adj <= zt_v + 1e-6 and np.isfinite(ah_v) and ah_v >= tgt_adj * (1.0 + tp_buf):
        return True, tgt_adj, "intra_tp"
    return False, np.nan, ""


def simulate_exit_single(d: dict[str, Any], m_base: dict[str, Any], ti: int, j: int, mode: str) -> dict[str, Any] | None:
    T = d["T"]
    t1 = ti + 1
    if t1 + 1 >= T:
        return None
    ao, ah, ac = d["adj_open"], d["adj_high"], d["adj_close"]
    ht, is_zt, is_dt = d["has_trade"], d["is_zt"], d["is_dt"]
    p_in = float(ao[t1, j])
    if not (p_in > 0 and np.isfinite(p_in)):
        return None
    m = {**m_base, "ao": ao, "ah": ah, "ac": ac, "ht": ht, "is_zt": is_zt, "is_dt": is_dt}

    ex_ti, ex_px, reason = -1, np.nan, ""
    t2 = ti + 2

    if mode == "E1_T2_Open":
        ex_ti, ex_px = _defer_open(m, t2, j, T)
        reason = "E1_open"
    elif mode == "E2_T2_Close":
        ex_ti, ex_px = _defer_close(m, t2, j, T)
        reason = "E2_close"
    elif mode.startswith("E3_"):
        use_pin = "_Pin_" in mode
        tp2_base = 0.10 if mode.endswith("TP10") else 0.08
        gap_t1 = float(ao[t1, j] / ac[ti, j] - 1.0)
        d1_close = float(ac[t1, j])
        d1_ret = d1_close / p_in - 1.0
        d1_clv = float(d["clv"][t1, j])
        risk_hit = bool(d["mkt_dt_tot"][t1] >= 20 or d["mkt_ew_ret"][t1] <= -0.02)

        if is_zt[t1, j]:
            ex_ti, ex_px = _ride_zt_close(m, t2, j, T)
            reason = "E3_B1_zt_ride"
        elif (d1_ret <= -0.05) or bool(is_dt[t1, j]):
            ex_ti, ex_px = _defer_close(m, t2, j, T)
            reason = "E3_B4_deep_d2c"
        elif (d1_ret >= 0.05) and (d1_clv >= 0.65):
            tp2 = min(tp2_base, 0.06) if risk_hit else tp2_base
            ref2 = p_in if use_pin else d1_close
            if ht[t2, j] and is_zt[t2, j]:
                ex_ti, ex_px = _ride_zt_close(m, t2, j, T)
                reason = "E3_B2_zt_ride"
            else:
                hit, px_h, r_h = _try_tp(m, t2, j, ref2 * (1.0 + tp2))
                if hit:
                    ex_ti, ex_px, reason = t2, px_h, f"E3_B2_d2_{r_h}"
                elif (not risk_hit) and (ti + 3 < T):
                    t3 = ti + 3
                    if ht[t3, j] and is_zt[t3, j]:
                        ex_ti, ex_px = _ride_zt_close(m, t3, j, T)
                        reason = "E3_B2_d3zt"
                    else:
                        ref3 = p_in if use_pin else float(ac[t2, j])
                        hit3, px3, r3 = _try_tp(m, t3, j, ref3 * (1.0 + tp2))
                        if hit3:
                            ex_ti, ex_px, reason = t3, px3, f"E3_B2_d3_{r3}"
                        else:
                            ex_ti, ex_px = _defer_close(m, t3, j, T)
                            reason = "E3_B2_d3c"
                else:
                    ex_ti, ex_px = _defer_close(m, t2, j, T)
                    reason = "E3_B2_d2c"
        else:
            tp3 = float(np.clip(1.5 * abs(gap_t1), 0.05, 0.12))
            if risk_hit:
                tp3 = min(tp3, 0.07)
            ref3 = p_in if use_pin else d1_close
            hit, px_h, r_h = _try_tp(m, t2, j, ref3 * (1.0 + tp3))
            if hit:
                ex_ti, ex_px, reason = t2, px_h, f"E3_B3_{r_h}"
            elif ht[t2, j] and is_zt[t2, j]:
                ex_ti, ex_px = _ride_zt_close(m, t2, j, T)
                reason = "E3_B3_zt"
            else:
                ex_ti, ex_px = _defer_close(m, t2, j, T)
                reason = "E3_B3_d2c"
    elif mode == "E4_3to4_Tree":
        d1_zt = bool(is_zt[t1, j])
        d1_weak = bool(ac[t1, j] < ao[t1, j])
        d2_gap = float(ao[t2, j] / ac[t1, j] - 1.0) if (ht[t2, j] and ac[t1, j] > 0) else -1.0
        if (not d1_zt) and (d1_weak or d2_gap < 0.0):
            ex_ti, ex_px = _defer_open(m, t2, j, T)
            reason = "E4_fast_cut"
        else:
            grace_used = False
            tgt = min(ti + 10, T - 1)
            for tr in range(t2, min(ti + 11, T)):
                if not ht[tr, j]:
                    continue
                if is_zt[tr, j]:
                    continue
                true_yang = (ac[tr, j] > ao[tr, j]) and (d["ret1"][tr, j] >= 0.0)
                if (not grace_used) and true_yang:
                    grace_used = True
                    continue
                tgt = tr
                break
            ex_ti, ex_px = _defer_close(m, tgt, j, T)
            reason = "E4_ride_close"
    elif mode in ("E5_MA5_D5", "E5_MA5_D6"):
        max_ti = ti + (5 if mode == "E5_MA5_D5" else 6)
        tgt = min(max_ti, T - 1)
        ma5 = d["ma5"]
        for tr in range(t2, min(max_ti + 1, T)):
            if not ht[tr, j]:
                continue
            if is_zt[tr, j]:
                continue
            if np.isfinite(ma5[tr, j]) and ac[tr, j] < ma5[tr, j]:
                tgt = tr
                break
        ex_ti, ex_px = _defer_close(m, tgt, j, T)
        reason = mode
    elif mode in ("E6_D3", "E6_D4", "E6_D5", "E6_D6"):
        off = int(mode[-1])
        ex_ti, ex_px = _defer_close(m, min(ti + off, T - 1), j, T)
        reason = mode
    else:
        raise ValueError(f"Unknown exit mode {mode}")

    if not (np.isfinite(ex_px) and ex_px > 0 and ex_ti >= t2):
        return None
    gross = float(ex_px / p_in - 1.0)
    return {"ti": ti, "t1": t1, "ex_ti": int(ex_ti), "j": int(j), "gross_ret": gross, "hold_days": int(ex_ti - t1), "reason": reason}


def eval_event_series(
    events_df: pd.DataFrame,
    d: dict[str, Any],
    rt_bps: float = 30.0,
    ex3: bool = False,
    ex924: bool = False,
) -> dict[str, Any]:
    """Compute D15 metrics across windows for an event basket series (columns: ds_t, t1, ex_ti_max, gross_ret)."""
    if events_df.empty:
        return {}
    df = events_df.copy()
    if ex924:
        df = df[~((df["ds_t"] >= "2024-09-24") & (df["ds_t"] <= "2024-11-15"))]
    if df.empty:
        return {}

    fee = rt_bps / 10000.0
    df["net_ret"] = (1.0 + df["gross_ret"]) * (1.0 - fee) - 1.0
    if ex3 and len(df) > 3:
        top3_idx = df["net_ret"].nlargest(3).index
        df = df.drop(index=top3_idx)
    elif ex3:
        df = df.iloc[0:0]
    if df.empty:
        return {"n_ev": 0}

    wins = [
        ("FULL_10Y", "2016-01-01", "2026-12-01"),
        ("PRE_16_20", "2016-01-01", "2020-12-31"),
        ("IS_21_23", "2021-01-01", "2023-12-31"),
        ("OOS_FULL", "2024-01-01", "2026-12-01"),
        ("REC_25_26", "2025-01-01", "2026-12-01"),
    ]
    dates = d["dates"]
    csi = d["csi300_c"]
    out = {}
    for wn, lo, hi in wins:
        sub = df[(df["ds_t"] >= lo) & (df["ds_t"] <= hi)].sort_values("t1")
        if sub.empty:
            out[wn] = {"n_ev": 0}
            continue
        r_ew = sub["net_ret"].to_numpy(float)
        ew_mult = float(np.prod(1.0 + r_ew))
        # Sequential non-overlapping single-slot rotation
        s1_rets, prev_ex = [], -1
        for row in sub.itertuples(index=False):
            if row.t1 > prev_ex:
                s1_rets.append(float(row.net_ret))
                prev_ex = int(row.ex_ti_max)
        r_s1 = np.array(s1_rets, dtype=float)
        s1_mult = float(np.prod(1.0 + r_s1))
        # Window CSI300 benchmark
        m_d = (dates >= lo) & (dates <= hi)
        if ex924:
            m_d &= ~((dates >= "2024-09-24") & (dates <= "2024-11-15"))
        idxs = np.flatnonzero(m_d)
        csi_mult = float(csi[idxs[-1]] / csi[max(0, idxs[0] - 1)]) if len(idxs) > 0 else 1.0
        pos_r = r_ew[r_ew > 0]
        neg_r = r_ew[r_ew <= 0]
        pl_ratio = float(pos_r.mean() / abs(neg_r.mean())) if (len(pos_r) and len(neg_r) and abs(neg_r.mean()) > 1e-9) else (9.99 if len(pos_r) else 0.0)
        out[wn] = {
            "n_ev": int(len(sub)),
            "n_s1": int(len(r_s1)),
            "n_stocks": int(sub["n_stk"].sum()),
            "wr_pct": round(float((r_ew > 0).mean() * 100.0), 1),
            "mean_gross_pct": round(float(sub["gross_ret"].mean() * 100.0), 2),
            "mean_net_pct": round(float(r_ew.mean() * 100.0), 2),
            "med_net_pct": round(float(np.median(r_ew) * 100.0), 2),
            "pl_ratio": round(pl_ratio, 2),
            "ew_mult": round(ew_mult, 4),
            "s1_mult": round(s1_mult, 4),
            "csi300_mult": round(csi_mult, 4),
            "s1_excess_pp": round((s1_mult - csi_mult) * 100.0, 1),
            "ew_excess_pp": round((ew_mult - csi_mult) * 100.0, 1),
            "avg_hold": round(float(sub["hold_days"].mean()), 2),
        }
    return out
