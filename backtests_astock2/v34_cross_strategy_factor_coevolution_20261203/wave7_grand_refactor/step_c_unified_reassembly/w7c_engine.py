#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w7c_engine.py — Wave 7C Unified Single-Slot Simulator, Hub Extension & Policy/Unified Arbitration."""
from __future__ import annotations

import gc
import sys
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from w7c_common import DATA_DIR, gcol, rss_mb
import w3b_engine as eng
import w5_sim_engine as sim_e
import wave3_unified_engine as w3e
from step1_decomposition_atlas import query_daily_t2_state

assert "yfinance" not in sys.modules, "D12 VIOLATION"
STOCK_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"


def extend_hub_for_tickers_lean(hub: dict[str, Any], req_tickers: list[str]) -> dict[str, Any]:
    """Extend w3b_px_hub in-place (low Peak RSS) for any missing A-share tickers (e.g. W6B/W6A)."""
    missing = sorted({str(t) for t in req_tickers if str(t) not in hub["t2m"]})
    if not missing:
        return hub
    dates = hub["dates"]
    T, M0 = int(hub["T"]), int(hub["M"])
    K = len(missing)
    d2i = hub["d2i"]

    ht = np.zeros((T, K), dtype=bool)
    ao = np.full((T, K), np.nan, dtype=np.float32)
    ah = np.full((T, K), np.nan, dtype=np.float32)
    al = np.full((T, K), np.nan, dtype=np.float32)
    ac_ff = np.full((T, K), np.nan, dtype=np.float32)
    amt = np.zeros((T, K), dtype=np.float32)
    turn = np.zeros((T, K), dtype=np.float32)
    is_st = np.zeros((T, K), dtype=bool)
    is_zt = np.zeros((T, K), dtype=bool)
    is_dt = np.zeros((T, K), dtype=bool)
    hi_r = np.full((T, K), np.nan, dtype=np.float32)
    lo_r = np.full((T, K), np.nan, dtype=np.float32)
    pc_r = np.full((T, K), np.nan, dtype=np.float32)

    miss_c6 = {tk[:6]: i for i, tk in enumerate(missing)}
    cols = ["date", "code6", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "amt_yi", "turn_pct", "is_st", "is_zt", "is_dt"]
    c6_set = set(miss_c6)
    for bi, batch in enumerate(pq.ParquetFile(STOCK_PQ).iter_batches(batch_size=150_000, columns=cols)):
        b = batch.to_pandas()
        del batch
        b = b[b["code6"].isin(c6_set)]
        if b.empty:
            continue
        ti = b["date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
        jj = b["code6"].map(miss_c6).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (jj >= 0)
        if not ok.any():
            continue
        ti, jj = ti[ok], jj[ok]
        b = b.loc[ok]
        qfq = np.where(b["qfq_factor"].to_numpy(np.float32) > 0, b["qfq_factor"].to_numpy(np.float32), 1.0)
        op, hi, lo, cl, pc = b["open"].to_numpy(np.float32), b["high"].to_numpy(np.float32), b["low"].to_numpy(np.float32), b["close"].to_numpy(np.float32), b["pre_close"].to_numpy(np.float32)
        ac = b["adj_close"].to_numpy(np.float32)
        ok_p = np.isfinite(op) & (op > 0) & np.isfinite(cl) & (cl > 0) & np.isfinite(ac) & (ac > 0)
        ht[ti[ok_p], jj[ok_p]] = True
        ao[ti, jj], ah[ti, jj], al[ti, jj] = op / qfq, hi / qfq, lo / qfq
        ac_ff[ti, jj] = ac
        hi_r[ti, jj], lo_r[ti, jj], pc_r[ti, jj] = hi, lo, pc
        amt[ti, jj] = np.nan_to_num(b["amt_yi"].to_numpy(np.float32), 0.0) * 1e8
        turn[ti, jj] = np.nan_to_num(b["turn_pct"].to_numpy(np.float32), 0.0)
        is_st[ti, jj] = b["is_st"].fillna(False).to_numpy(bool)
        is_zt[ti, jj] = b["is_zt"].fillna(False).to_numpy(bool)
        is_dt[ti, jj] = b["is_dt"].fillna(False).to_numpy(bool)
        if bi % 10 == 9:
            pa.default_memory_pool().release_unused()
    pa.default_memory_pool().release_unused()

    for m in range(K):
        last = np.nan
        for t in range(T):
            v = ac_ff[t, m]
            if np.isfinite(v) and v > 0:
                last = v
            elif np.isfinite(last):
                ac_ff[t, m] = last
    pac = np.vstack([np.full((1, K), np.nan, dtype=np.float32), ac_ff[:-1]])
    bid = np.array([3 if t[:3] in ("688", "689") else (2 if t[:3] in ("300", "301") else 1) for t in missing], dtype=np.int8)
    is20_m = (bid[None, :] == 3) | ((bid[None, :] == 2) & (dates[:, None] >= "2020-08-24"))
    lim_e = np.where(is_st, np.where((~is20_m) & (dates[:, None] < "2026-07-06"), 0.05, np.where(is20_m, 0.20, 0.10)), np.where(is20_m, 0.20, 0.10)).astype(np.float32)
    is_ldt = is_dt & (hi_r <= np.round(pc_r * (1.0 - lim_e) + 1e-9, 2) + 0.005)
    op_ret = np.where(ht & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float32)
    one_dt = ht & (np.abs(hi_r - lo_r) <= np.maximum(hi_r * 1e-4, 1e-4)) & (op_ret <= -lim_e + 0.0025)
    one_zt = ht & (np.abs(hi_r - lo_r) <= np.maximum(hi_r * 1e-4, 1e-4)) & (op_ret >= lim_e - 0.0025)
    sell_o = ht & (~one_dt) & (op_ret > -lim_e + 0.0025) & np.isfinite(ao) & (ao > 0)
    buy_o = ht & (~is_st) & (~one_zt) & (op_ret < lim_e - 0.0025) & np.isfinite(ao) & (ao > 0)
    del hi_r, lo_r, pc_r, op_ret, one_dt, one_zt

    hub["M"] = M0 + K
    hub["t2m"].update({tk: M0 + i for i, tk in enumerate(missing)})
    hub["c2m"].update({tk[:6]: M0 + i for i, tk in enumerate(missing)})
    hub["tickers"] = np.concatenate([hub["tickers"], np.array(missing, dtype=hub["tickers"].dtype)])
    hub["codes"] = np.concatenate([hub["codes"], np.array([t[:6] for t in missing], dtype=hub["codes"].dtype)])
    hub["board_id"] = np.concatenate([hub["board_id"], bid])
    hub["last_idx"] = np.concatenate([hub["last_idx"], np.array([int(np.flatnonzero(ht[:, m])[-1]) if ht[:, m].any() else -1 for m in range(K)], dtype=np.int32)])

    for nm, arr in [
        ("is_20_mat", is20_m), ("ht", ht), ("ao", ao), ("ah", ah), ("al", al),
        ("ac_ff", ac_ff), ("pac", pac), ("amt", amt), ("turn", turn),
        ("sw2", np.full((T, K), -1, dtype=np.int16)), ("is_st", is_st),
        ("buyable_v3", buy_o), ("sellable_open_v3", sell_o), ("zt_px_adj", pac * (1.0 + lim_e)),
        ("is_zt", is_zt), ("is_dt", is_dt), ("is_locked_dt", is_ldt),
        ("buyable_open_e", buy_o), ("sellable_open_e", sell_o),
        ("sellable_close_strict", ht & (~is_dt) & np.isfinite(ac_ff)),
        ("sellable_close_nonldt", ht & (~is_ldt) & np.isfinite(ac_ff)),
    ]:
        old = hub.pop(nm)
        hub[nm] = np.hstack([old, arr])
        del old
    gc.collect()
    return hub


def build_ent_queue_from_df(
    df: pd.DataFrame,
    hub: dict[str, Any],
    fam: str,
    sc_col: str,
    thr: float,
    date_col: str,
    ent_offset: int,
    tie_col: str | None = None,
    extra_filter: np.ndarray | None = None,
    hold_col: str | None = None,
    u_score_col: str | None = None,
    pol_col: str | None = None,
    is_v3_s2: bool = False,
    is_s4: bool = False,
    tags: dict[tuple[int, int], bool] | None = None,
    end_cutoff: str | None = None,
) -> dict[int, list[dict[str, Any]]]:
    """Unified strictly causal candidate queue keyed by `ent_t` (validates buyability at `ent_t`)."""
    d2i, t2m, T = hub["d2i"], hub["t2m"], int(hub["T"])
    sc = gcol(df, sc_col, -999.0)
    m_ok = np.isfinite(sc) & (sc >= float(thr))
    if extra_filter is not None:
        m_ok &= np.asarray(extra_filter, dtype=bool)
    if is_s4 and "orig_pass_gate" in df.columns:
        m_ok &= df["orig_pass_gate"].to_numpy(bool)
    if end_cutoff is not None:
        m_ok &= df[date_col].astype(str).to_numpy() <= end_cutoff
    if not m_ok.any():
        return {}

    sub = df.loc[m_ok].copy()
    sub["w_sc"] = sc[m_ok]
    sub["w_tie"] = gcol(sub, tie_col, 0.0) if tie_col else sub["w_sc"]
    sub["w_usc"] = gcol(sub, u_score_col, 0.0) if u_score_col else sub["w_sc"]
    sub["w_h_ov"] = gcol(sub, hold_col, -1.0) if hold_col else -1.0
    sub["w_pol"] = gcol(sub, pol_col, 0.0) if pol_col else 0.0
    sub = sub.sort_values([date_col, "w_sc", "w_tie", "ticker"], ascending=[True, False, False, True], kind="mergesort")

    q: dict[int, list[dict[str, Any]]] = {}
    ao, ht = hub["ao"], hub["ht"]
    bv3, boe = hub["buyable_v3"], hub["buyable_open_e"]
    has_bn = "buyable_next" in sub.columns
    has_t2b = "t2_buyable_open" in sub.columns
    has_t1b = "t1_buyable_open" in sub.columns
    has_gap = "gap_pct" in sub.columns
    has_nm = "name" in sub.columns
    has_sw2 = "sw2" in sub.columns

    for ds, grp in sub.groupby(date_col, sort=False):
        sig_t = d2i.get(str(ds), -1)
        ent_t = sig_t + int(ent_offset)
        if sig_t < 0 or ent_t >= T - 1:
            continue
        lst: list[dict[str, Any]] = []
        for rk, r in enumerate(grp.head(12).itertuples(index=False), 1):
            tk = str(r.ticker)
            m = t2m.get(tk, -1)
            if m < 0:
                continue
            if tags is not None and fam in ("S1", "S2", "S3") and tags.get((sig_t, m), False):
                continue
            if ent_offset == 1:
                if has_bn and not bool(r.buyable_next):
                    continue
                if has_t1b and not bool(r.t1_buyable_open):
                    continue
                if is_v3_s2 and not bool(ht[ent_t, m] and bv3[ent_t, m]):
                    continue
                if (not is_v3_s2) and fam not in ("S1", "S3", "S4") and not bool(ht[ent_t, m] and boe[ent_t, m]):
                    continue
            else:
                if has_t2b and not bool(r.t2_buyable_open):
                    continue
                if not bool(ht[ent_t, m] and boe[ent_t, m]):
                    continue
            px_e = float(ao[ent_t, m])
            if not np.isfinite(px_e) or px_e <= 0:
                continue
            gp = float(r.gap_pct) if (has_gap and pd.notna(r.gap_pct)) else 0.0
            lst.append({
                "m": int(m), "sig_t": int(sig_t), "ent_t": int(ent_t),
                "score": float(r.w_sc), "u_score": float(r.w_usc), "tie": float(r.w_tie), "rank": rk,
                "p_in": px_e, "gap_pct": gp, "buy_mode": "OPEN",
                "name": str(r.name) if has_nm else tk[:6],
                "sw2": str(r.sw2) if has_sw2 else fam,
                "hold_override": int(r.w_h_ov) if r.w_h_ov > 0 else None,
                "pol_amp": float(r.w_pol),
            })
        if lst:
            q[int(ent_t)] = lst
    return q


def run_w7c_sim(
    hub: dict[str, Any],
    siphon: dict[str, Any] | None,
    queues: dict[str, dict[int, list[dict[str, Any]]]],
    active_fams: tuple[str, ...],
    start_date: str,
    end_date: str,
    rt_bps: float = 30.0,
    thrs: dict[str, float] | None = None,
    holds: dict[str, int] | None = None,
    arb_mode: str = "PRIO",
    prio_order: tuple[str, ...] = ("S1", "S3", "S2", "S4", "W6B", "W6B_A", "ERBO", "CM20", "W6A"),
    idle_fill_fams: tuple[str, ...] = (),
    min_flat_days: int = 0,
    exit_cfg: dict[str, Any] | None = None,
    slim_ctx: dict[str, Any] | None = None,
    pol_ext_days: int = 0,
    zt_ext_fams: tuple[str, ...] = (),
    zt_ext_max: int = 5,
    s1_cooldown: int = 8,
) -> dict[str, Any]:
    """Unified strictly causal 100% single-slot simulator (zero same-day 09:25 switch)."""
    thrs = thrs or {}
    holds = holds or {"S1": 15, "S2": 10, "S3": 10, "S4": 20, "W6B": 10, "W6B_A": 8, "ERBO": 4, "CM20": 4, "W6A": 5}
    exit_cfg = exit_cfg or {"mode": "FIXED"}
    dates = hub["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = w3e.calc_fee_rates(rt_bps, fee_mode="fusion")
    prio_rk = {st: -k for k, st in enumerate(prio_order)}

    cash = 1.0
    pos: dict[str, Any] | None = None
    last_exit_t = -999
    last_s1_sig = -999
    flat_days = 0
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    owner_vec = np.empty(T_w, dtype=object)
    owner_vec[:] = "CASH"
    trades: list[dict[str, Any]] = []

    def _pick(t: int) -> tuple[str, dict[str, Any]] | None:
        cands: dict[str, dict[str, Any]] = {}
        for fam in active_fams:
            if fam in idle_fill_fams and flat_days < min_flat_days:
                continue
            thr_f = float(thrs.get(fam, -999.0))
            lst = queues.get(fam, {}).get(t, [])
            for c in lst:
                if c["sig_t"] < i0:
                    continue
                if fam == "S1" and (c["sig_t"] - last_s1_sig < s1_cooldown):
                    continue
                if float(c["score"]) >= thr_f:
                    cands[fam] = c
                    break
        if not cands:
            return None
        primary = {k: v for k, v in cands.items() if k not in idle_fill_fams}
        pool = primary if primary else cands
        if arb_mode == "UNIFIED_U":
            # Respect any fixed top priority (e.g. S1/S4 if in fixed_top) else pick highest u_score!
            wf = max(pool.keys(), key=lambda f: (round(float(pool[f]["u_score"]), 4), prio_rk.get(f, -99)))
            return wf, pool[wf]
        wf = max(pool.keys(), key=lambda f: prio_rk.get(f, -99))
        return wf, pool[wf]

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        if wt == 0:
            prev_eq = 1.0

        exited_today = False
        if pos is not None and pos["pending"]:
            m = pos["m"]
            sell_ok = hub["sellable_open_v3"][t, m] if pos["strat"] in ("S1", "S2", "S3", "S4") else hub["sellable_open_e"][t, m]
            if hub["ht"][t, m] and sell_ok and np.isfinite(hub["ao"][t, m]) and hub["ao"][t, m] > 0:
                ex_px = float(hub["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                net_r = float(proc / pos["cb"] - 1.0)
                mae_l, mae_c = w3e._compute_mae(hub, pos["ent_t"], t, m, pos["px_in"], inc_ex=False)
                trades.append({
                    "strat": pos["strat"], "ticker": str(hub["tickers"][m]), "code": str(hub["codes"][m]),
                    "name": pos["name"], "sw2": pos["sw2"],
                    "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]), "entry_hhmm": 925,
                    "exit_date": str(dates[t]), "exit_hhmm": 925,
                    "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(t),
                    "hold_days": int(t - pos["ent_t"]), "score": float(pos["sc"]), "u_score": float(pos["u_sc"]),
                    "pick_rank": int(pos["rank"]), "open_gap_pct": float(pos["gap"]),
                    "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
                    "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
                    "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
                    "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": pos["reason"],
                })
                cash = proc
                pos = None
                last_exit_t = t
                exited_today = True
                flat_days = 0

        if pos is None and not exited_today:
            flat_days += 1

        if t < i1 and pos is None and (t - last_exit_t >= 1):
            picked = _pick(t)
            if picked is not None:
                wf, c = picked
                if wf == "S1":
                    last_s1_sig = int(c["sig_t"])
                hb = int(c["hold_override"]) if c.get("hold_override") is not None else int(holds.get(wf, 10))
                if pol_ext_days > 0 and float(c.get("pol_amp", 0.0)) > 0.5:
                    hb += int(pol_ext_days)
                px_e = float(c["p_in"])
                pos = {
                    "strat": wf, "m": int(c["m"]), "sig_t": int(c["sig_t"]), "ent_t": t,
                    "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                    "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "",
                    "sc": float(c["score"]), "u_sc": float(c["u_score"]), "rank": int(c["rank"]),
                    "gap": float(c["gap_pct"]), "name": c["name"], "sw2": c["sw2"],
                    "H_base": hb, "H_mid": max(2, hb // 2), "H_max": hb + zt_ext_max,
                }
                cash = 0.0
                flat_days = 0

        if pos is not None:
            m = pos["m"]
            held_vec[wt] = 1.0
            owner_vec[wt] = pos["strat"]
            ht_t = bool(hub["ht"][t, m])
            cur_ac = float(hub["ac_ff"][t, m]) if (ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0) else pos["last_ac"]
            cur_ah = float(hub["ah"][t, m]) if (ht_t and np.isfinite(hub["ah"][t, m]) and hub["ah"][t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            end_eq = pos["sh"] * cur_ac
            if not pos["pending"]:
                age = t - pos["ent_t"] + 1
                is_zt = bool(hub["is_zt"][t, m])
                trig, rsn = sim_e.eval_w5_t2_exit(pos, t, hub, siphon, slim_ctx, exit_cfg)
                if trig and pos["strat"] in zt_ext_fams and is_zt and age < pos["H_base"] + zt_ext_max and rsn.startswith("TIME_EXIT"):
                    trig = False
                    rsn = ""
                if trig:
                    pos["pending"] = True
                    pos["reason"] = rsn
        else:
            end_eq = cash

        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        m = pos["m"]
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        net_r = float(proc / pos["cb"] - 1.0)
        mae_l, mae_c = w3e._compute_mae(hub, pos["ent_t"], i1, m, pos["px_in"], inc_ex=False)
        trades.append({
            "strat": pos["strat"], "ticker": str(hub["tickers"][m]), "code": str(hub["codes"][m]),
            "name": pos["name"], "sw2": pos["sw2"],
            "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]), "entry_hhmm": 925,
            "exit_date": str(dates[i1]), "exit_hhmm": 1500,
            "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(i1),
            "hold_days": int(i1 - pos["ent_t"]), "score": float(pos["sc"]), "u_score": float(pos["u_sc"]),
            "pick_rank": int(pos["rank"]), "open_gap_pct": float(pos["gap"]),
            "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": "HOLDING_OPEN_EOD",
        })

    return {
        "dates": dates_w, "daily_ret": pret, "held_frac": held_vec, "owner": owner_vec,
        "trades": pd.DataFrame(trades), "c300": hub["c300_c"][i0 : i1 + 1],
    }
