#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w8b_sim.py — Wave 8B Unified Zero-Leakage Single-Slot Simulator & Paired Lock Evaluator."""
from __future__ import annotations

import gc
import sys
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from w8b_common import DATA_DIR, gcol, pwl, rss_mb
import w3b_engine as eng
import w5_sim_engine as sim_e
import wave3_unified_engine as w3e
from step1_decomposition_atlas import query_daily_t2_state

assert "yfinance" not in sys.modules, "D12 VIOLATION"
STOCK_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"


def extend_hub_lean(hub: dict[str, Any], req_tickers: list[str], cutoff: str = "2026-12-02") -> dict[str, Any]:
    """Extend hub in-place with low Peak RSS for any missing tickers."""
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
    for bi, batch in enumerate(pq.ParquetFile(STOCK_PQ).iter_batches(batch_size=50_000, columns=cols)):
        b = batch.to_pandas()
        del batch
        b = b[(b["date"].astype(str) <= cutoff) & b["code6"].isin(c6_set)]
        if b.empty:
            continue
        ti = b["date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
        jj = b["code6"].map(miss_c6).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (jj >= 0)
        if not ok.any():
            continue
        ti, jj, b = ti[ok], jj[ok], b.loc[ok]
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


def build_v3_queue_exact(
    df: pd.DataFrame,
    fam: str,
    hub: dict[str, Any],
    sc_col: str,
    thr: float,
    tie_col: str | None = None,
    pol_flag_col: str = "pol_clean_amp",
    pol_sup_col: str = "pol_clean_super",
    pol_sec_col: str = "pol_clean_sec",
    u_score_col: str | None = None,
    tags: dict[tuple[int, int], bool] | None = None,
    end_cutoff: str | None = None,
) -> dict[int, list[dict[str, Any]]]:
    """Exact V3/W5 tie-breaking queue keyed by ent_t (= sig_t + 1)."""
    d2i, t2m, T = hub["d2i"], hub["t2m"], int(hub["T"])
    sc = gcol(df, sc_col, -999.0)
    m_ok = np.isfinite(sc) & (sc >= float(thr))
    if fam == "S4" and "orig_pass_gate" in df.columns:
        m_ok &= df["orig_pass_gate"].to_numpy(bool)
    if end_cutoff is not None:
        m_ok &= df["date"].astype(str).to_numpy() <= end_cutoff
    if not m_ok.any():
        return {}

    sub = df.loc[m_ok].copy()
    sub["w_sc"] = sc[m_ok]
    sub["w_usc"] = gcol(sub, u_score_col, 0.0) if u_score_col else sub["w_sc"]
    sub["w_pflag"] = gcol(sub, pol_flag_col, 0.0)
    sub["w_psup"] = gcol(sub, pol_sup_col, 0.0)
    sub["w_psec"] = gcol(sub, pol_sec_col, 0.0)

    if tie_col is not None and tie_col in sub.columns:
        sub["w_tie"] = gcol(sub, tie_col, 0.0)
        if fam == "S1":
            scols, sasc, top_k = ["date", "w_tie", "w_sc", "pol_sc", "r1", "amt20_yi", "j"], [True, False, False, False, False, False, True], 5
        elif fam == "S2":
            scols, sasc, top_k = ["date", "w_tie", "w_sc", "tie_orig", "j"], [True, False, False, False, True], 12
        elif fam == "S3":
            scols, sasc, top_k = ["date", "w_tie", "w_sc"], [True, False, False], 5
        else:
            scols, sasc, top_k = ["date", "w_tie", "w_sc", "j"], [True, False, False, True], 5
    else:
        if fam == "S1":
            scols, sasc, top_k = ["date", "w_sc", "pol_sc", "r1", "amt20_yi", "j"], [True, False, False, False, False, True], 5
        elif fam == "S2":
            scols, sasc, top_k = ["date", "w_sc", "tie_orig", "j"], [True, False, False, True], 12
        elif fam == "S3":
            scols, sasc, top_k = ["date", "w_sc"], [True, False], 5
        else:
            scols, sasc, top_k = ["date", "w_sc", "j"], [True, False, True], 5

    scols = [c for c in scols if c in sub.columns]
    sasc = sasc[: len(scols)]
    sub = sub.sort_values(scols, ascending=sasc, kind="mergesort")

    ao, ht, bv3 = hub["ao"], hub["ht"], hub["buyable_v3"]
    has_bn = "buyable_next" in sub.columns
    has_gp = "gap_pct" in sub.columns
    q: dict[int, list[dict[str, Any]]] = {}
    for ds, grp in sub.groupby("date", sort=False):
        sig_t = d2i.get(str(ds), -1)
        ent_t = sig_t + 1
        if sig_t < 0 or ent_t >= T - 1:
            continue
        lst: list[dict[str, Any]] = []
        for rk, r in enumerate(grp.head(top_k).itertuples(index=False), 1):
            m = t2m.get(str(r.ticker), -1)
            if m < 0:
                continue
            if tags is not None and fam in ("S1", "S2", "S3") and tags.get((sig_t, m), False):
                continue
            if has_bn and not bool(r.buyable_next):
                continue
            if fam == "S2" and not (ht[ent_t, m] and bv3[ent_t, m]):
                continue
            px_e = float(ao[ent_t, m])
            if not np.isfinite(px_e) or px_e <= 0:
                continue
            lst.append({
                "m": int(m), "sig_t": int(sig_t), "ent_t": int(ent_t),
                "score": float(r.w_sc), "u_score": float(r.w_usc),
                "p_in": px_e, "gap_pct": float(r.gap_pct) if (has_gp and pd.notna(r.gap_pct)) else 0.0,
                "rank": rk, "name": str(getattr(r, "name", str(r.ticker)[:6])),
                "sw2": str(getattr(r, "sw2", fam)),
                "pol_flag": float(r.w_pflag), "pol_sup": float(r.w_psup), "pol_sec": float(r.w_psec),
            })
        if lst:
            q[int(ent_t)] = lst
    return q


def build_w7b_queue_exact(
    df: pd.DataFrame,
    hub: dict[str, Any],
    sc_col: str,
    thr: float,
    buy_mode: str = "MODE_B",
    tie_col: str | None = None,
    pol_flag_col: str = "pol_clean_amp",
    pol_sup_col: str = "pol_clean_super",
    pol_sec_col: str = "pol_clean_sec",
    u_score_col: str | None = None,
    extra_mask: np.ndarray | None = None,
    end_cutoff: str | None = None,
) -> dict[int, list[dict[str, Any]]]:
    """Causal W7B First-Board queue (MODE_A -> t1_date, MODE_B -> t2_date)."""
    d2i, t2m, T = hub["d2i"], hub["t2m"], int(hub["T"])
    sc = gcol(df, sc_col, -999.0)
    ed_col = "t1_date" if buy_mode == "MODE_A" else "t2_date"
    op_col = "t1_op_ret" if buy_mode == "MODE_A" else "t2_op_ret"
    m_ok = np.isfinite(sc) & (sc >= float(thr))
    if buy_mode == "MODE_A":
        m_ok &= df["t1_buyable_open"].to_numpy(bool)
    else:
        m_ok &= df["t1_eod_ok"].to_numpy(bool) & df["t2_buyable_open"].to_numpy(bool)
    if extra_mask is not None:
        m_ok &= np.asarray(extra_mask, dtype=bool)
    if end_cutoff is not None:
        m_ok &= df["sig_date"].astype(str).to_numpy() <= end_cutoff
    if not m_ok.any():
        return {}

    sub = df.loc[m_ok].copy()
    sub["w_sc"] = sc[m_ok]
    sub["w_tie"] = gcol(sub, tie_col, 0.0) if (tie_col and tie_col in sub.columns) else sub["w_sc"]
    sub["w_usc"] = gcol(sub, u_score_col, 0.0) if (u_score_col and u_score_col in sub.columns) else sub["w_sc"]
    sub["w_pflag"] = gcol(sub, pol_flag_col, 0.0)
    sub["w_psup"] = gcol(sub, pol_sup_col, 0.0)
    sub["w_psec"] = gcol(sub, pol_sec_col, 0.0)
    sub = sub.sort_values([ed_col, "w_sc", "w_tie", "code6"], ascending=[True, False, False, True], kind="mergesort")

    ao, ht, boe = hub["ao"], hub["ht"], hub["buyable_open_e"]
    q: dict[int, list[dict[str, Any]]] = {}
    for ed_s, grp in sub.groupby(ed_col, sort=False):
        ent_t = d2i.get(str(ed_s)[:10], -1)
        if ent_t < 0 or ent_t >= T - 1:
            continue
        lst: list[dict[str, Any]] = []
        for rk, r in enumerate(grp.head(10).itertuples(index=False), 1):
            sig_t = d2i.get(str(r.sig_date)[:10], -1)
            m = t2m.get(str(r.ticker), -1)
            if sig_t < 0 or m < 0:
                continue
            if not (ht[ent_t, m] and boe[ent_t, m]):
                continue
            px_e = float(ao[ent_t, m])
            if not np.isfinite(px_e) or px_e <= 0:
                continue
            gp = float(getattr(r, op_col, 0.0) or 0.0) * 100.0
            lst.append({
                "m": int(m), "sig_t": int(sig_t), "ent_t": int(ent_t),
                "score": float(r.w_sc), "u_score": float(r.w_usc),
                "p_in": px_e, "gap_pct": round(gp, 2),
                "rank": rk, "name": str(getattr(r, "name", str(r.code6))),
                "sw2": str(getattr(r, "sw2_name", getattr(r, "best_sub_id", "W7B"))),
                "pol_flag": float(r.w_pflag), "pol_sup": float(r.w_psup), "pol_sec": float(r.w_psec),
            })
        if lst:
            q[int(ent_t)] = lst
    return q


def _eval_w8b_exit(
    pos: dict[str, Any],
    t: int,
    hub: dict[str, Any],
    siphon: dict[str, Any] | None,
    slim_ctx: dict[str, Any] | None,
    exit_cfg: dict[str, Any],
) -> tuple[bool, str]:
    m = pos["m"]
    age = t - pos["ent_t"] + 1
    hb = int(pos["H_base"])
    h_ext = int(pos.get("H_pol_ext", hb))
    pol_mode = str(exit_cfg.get("pol_mode", "NONE"))  # NONE | FIXED_EXT | TREND_EXT
    harv_on = bool(exit_cfg.get("harv_on", False))
    zt_ext_fams = set(exit_cfg.get("zt_ext_fams", ()))
    zt_ext_max = int(exit_cfg.get("zt_ext_max", 5))

    ht_t = bool(hub["ht"][t, m])
    cur_ac = float(hub["ac_ff"][t, m]) if (ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0) else pos["last_ac"]
    cr = cur_ac / pos["px_in"] - 1.0
    pos["peak_close"] = max(pos["peak_close"], cr)
    pk = pos["peak_close"]
    is_zt = bool(hub["is_zt"][t, m])

    ac5 = hub["ac_ff"][max(0, t - 4) : t + 1, m]
    ma5 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
    below_ma5 = cur_ac < ma5 * float(exit_cfg.get("ma5_tol", 0.998))
    st = query_daily_t2_state(slim_ctx, str(hub["dates"][t]), str(hub["codes"][m])[:6]) if slim_ctx is not None else None

    if harv_on and not is_zt and st is not None:
        if age >= 4 and pk >= 0.15 and cr < pk - 0.06 and below_ma5 and (st["brk"] > 0.5 or st["deg_q1_q34"] > 0.5):
            return True, "W5_HARV_BRK"

    # Policy hold extension handling
    is_pol = pos.get("pol_hit", False)
    if is_pol and h_ext > hb and pol_mode == "TREND_EXT":
        # Mode B: At or past H_base, extend ONLY while trend is healthy & spiral not broken!
        if age < hb:
            return False, ""
        if age < h_ext:
            min_cr = float(exit_cfg.get("trend_min_cr", 0.00))
            spiral_ok = True if st is None else (st["brk"] < 0.5)
            healthy = is_zt or ((cr > min_cr) and (not below_ma5) and spiral_ok)
            if healthy:
                return False, ""
            return True, f"POL_TREND_EXIT_{age}D"
        # At >= h_ext, check optional ZT continuation
        if pos["strat"] in zt_ext_fams and is_zt and age < h_ext + zt_ext_max:
            return False, ""
        return True, f"POL_MAX_EXIT_{h_ext}D"

    eff_hb = h_ext if (is_pol and h_ext > hb and pol_mode == "FIXED_EXT") else hb
    if age < eff_hb:
        return False, ""
    if pos["strat"] in zt_ext_fams and is_zt and age < eff_hb + zt_ext_max:
        return False, ""
    return True, (f"POL_EXT_{eff_hb}D" if (is_pol and h_ext > hb and pol_mode == "FIXED_EXT") else f"TIME_EXIT_{eff_hb}D")


def run_w8b_sim(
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
    prio_order: tuple[str, ...] = ("S1", "S3", "S2", "S4", "W7B"),
    arb_params: dict[str, Any] | None = None,
    idle_fill_fams: tuple[str, ...] = (),
    min_flat_days: int = 0,
    exit_cfg: dict[str, Any] | None = None,
    slim_ctx: dict[str, Any] | None = None,
    pol_ext_cfg: dict[str, int] | None = None,
    pol_cond_mode: str = "CLEAN_AND",  # CLEAN_AND | CLEAN_TIER2 | CLEAN_S1_SEC | NONE
    s1_cooldown: int = 8,
) -> dict[str, Any]:
    """Unified 100% single-slot simulator with zero same-day 09:25 switch and bug-free policy support."""
    thrs = thrs or {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    holds = holds or {"S1": 15, "S2": 10, "S3": 10, "S4": 20, "W7B": 4}
    arb_params = arb_params or {}
    exit_cfg = exit_cfg or {"pol_mode": "NONE", "harv_on": False}
    pol_ext_cfg = pol_ext_cfg or {}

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
    trades: list[dict[str, Any]] = []

    def _pol_hit(c: dict[str, Any]) -> bool:
        if pol_cond_mode == "NONE":
            return False
        if pol_cond_mode == "CLEAN_TIER2":
            return float(c.get("pol_sup", 0.0)) >= 4.0 and float(c.get("pol_sec", 0.0)) >= 2.0
        if pol_cond_mode == "CLEAN_S1_SEC":
            return float(c.get("pol_flag", 0.0)) > 0.5 and float(c.get("pol_sec", 0.0)) >= 2.5
        return float(c.get("pol_flag", 0.0)) > 0.5

    def _pick(t: int) -> tuple[str, dict[str, Any]] | None:
        cands: dict[str, dict[str, Any]] = {}
        for fam in active_fams:
            if fam in idle_fill_fams and flat_days < min_flat_days:
                continue
            thr_f = float(thrs.get(fam, -999.0))
            for c in queues.get(fam, {}).get(t, []):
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

        if arb_mode == "JOINT_S23":
            if "S1" in pool:
                return "S1", pool["S1"]
            if "S2" in pool and "S3" in pool:
                c2, c3 = pool["S2"], pool["S3"]
                u2 = float(c2.get("u_score", c2["score"]))
                u3 = float(c3.get("u_score", c3["score"]))
                bias3 = float(arb_params.get("s3_bias", 0.0))
                if u3 + bias3 >= u2:
                    return "S3", c3
                return "S2", c2
            if "S3" in pool:
                return "S3", pool["S3"]
            if "S2" in pool:
                return "S2", pool["S2"]
        elif arb_mode == "UNIFIED_U":
            if "S1" in pool and bool(arb_params.get("s1_first", True)):
                return "S1", pool["S1"]
            wf = max(pool.keys(), key=lambda f: (round(float(pool[f].get("u_score", pool[f]["score"])), 4), prio_rk.get(f, -99)))
            return wf, pool[wf]
        elif arb_mode == "DYN_W7B":
            if "S1" in pool:
                return "S1", pool["S1"]
            if "S4" in pool and not bool(arb_params.get("u_over_s4", False)):
                return "S4", pool["S4"]
            if "W7B" in pool:
                cw = pool["W7B"]
                uw = float(cw.get("u_score", cw["score"]))
                if "S3" in pool:
                    c3 = pool["S3"]
                    if float(c3["score"]) < float(arb_params.get("s3_cap", 120.0)) and uw >= float(arb_params.get("w7b_ov_u", 78.0)):
                        return "W7B", cw
                    return "S3", c3
                if "S2" in pool:
                    c2 = pool["S2"]
                    if float(c2["score"]) < float(arb_params.get("s2_cap", 93.0)) and uw >= float(arb_params.get("w7b_ov_u", 76.0)):
                        return "W7B", cw
                    return "S2", c2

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
                    "pol_hit": bool(pos["pol_hit"]), "pick_rank": int(pos["rank"]), "open_gap_pct": float(pos["gap"]),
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
                hb = int(holds.get(wf, 10))
                p_hit = _pol_hit(c)
                h_ext = hb + int(pol_ext_cfg.get(wf, 0)) if p_hit else hb
                px_e = float(c["p_in"])
                pos = {
                    "strat": wf, "m": int(c["m"]), "sig_t": int(c["sig_t"]), "ent_t": t,
                    "px_in": px_e, "cb": cash, "sh": (cash / (1.0 + c_buy)) / px_e, "last_ac": px_e,
                    "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "",
                    "sc": float(c["score"]), "u_sc": float(c.get("u_score", c["score"])),
                    "rank": int(c["rank"]), "gap": float(c["gap_pct"]), "name": c["name"], "sw2": c["sw2"],
                    "H_base": hb, "H_pol_ext": h_ext, "pol_hit": p_hit,
                }
                cash = 0.0
                flat_days = 0

        if pos is not None:
            m = pos["m"]
            held_vec[wt] = 1.0
            ht_t = bool(hub["ht"][t, m])
            cur_ac = float(hub["ac_ff"][t, m]) if (ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0) else pos["last_ac"]
            cur_ah = float(hub["ah"][t, m]) if (ht_t and np.isfinite(hub["ah"][t, m]) and hub["ah"][t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            end_eq = pos["sh"] * cur_ac
            if not pos["pending"]:
                trig, rsn = _eval_w8b_exit(pos, t, hub, siphon, slim_ctx, exit_cfg)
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
            "pol_hit": bool(pos["pol_hit"]), "pick_rank": int(pos["rank"]), "open_gap_pct": float(pos["gap"]),
            "entry_adj_px": float(pos["px_in"]), "exit_adj_px": ex_px,
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": "HOLDING_OPEN_EOD",
        })

    return {
        "dates": dates_w, "daily_ret": pret, "held_frac": held_vec,
        "trades": pd.DataFrame(trades), "c300": hub["c300_c"][i0 : i1 + 1],
    }


def eval_locked_entry_paired(
    base_trades: pd.DataFrame,
    hub: dict[str, Any],
    slim_ctx: dict[str, Any] | None,
    pol_key_set: set[tuple[str, int, int]],
    target_fams: tuple[str, ...],
    h_ext_map: dict[str, int],
    pol_mode: str = "FIXED_EXT",
    harv_on: bool = False,
    trend_min_cr: float = 0.0,
    end_limit_date: str | None = None,
) -> dict[str, Any]:
    """Zero-domino paired exit evaluation locking base_trades' exact entries."""
    c_buy, c_sell = w3e.calc_fee_rates(30.0, fee_mode="fusion")
    T = int(hub["T"]) if end_limit_date is None else int(np.searchsorted(hub["dates"], end_limit_date, side="right"))
    base_holds = {"S1": 15, "S2": 10, "S3": 10, "S4": 20, "W7B": 4}
    ecfg = {"pol_mode": pol_mode, "harv_on": harv_on, "trend_min_cr": trend_min_cr}

    recs = []
    for row in base_trades.itertuples(index=False):
        if end_limit_date is not None and str(row.entry_date) > end_limit_date:
            continue
        m = hub["t2m"][str(row.ticker)]
        key = (str(row.strat), int(row.sig_t), int(m))
        hit = (str(row.strat) in target_fams) and (key in pol_key_set)
        if not hit and not harv_on:
            new_r = float(row.ret)
        else:
            hb = base_holds.get(str(row.strat), 10)
            hx = h_ext_map.get(str(row.strat), hb) if hit else hb
            pos = {
                "strat": str(row.strat), "m": int(m), "sig_t": int(row.sig_t), "ent_t": int(row.ent_t),
                "px_in": float(row.entry_adj_px), "last_ac": float(row.entry_adj_px),
                "peak_close": 0.0, "H_base": hb, "H_pol_ext": hx, "pol_hit": hit,
            }
            ex_px = None
            for t in range(int(row.ent_t), T):
                ht_t = bool(hub["ht"][t, m])
                if ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0:
                    pos["last_ac"] = float(hub["ac_ff"][t, m])
                trig, _ = _eval_w8b_exit(pos, t, hub, None, slim_ctx, ecfg)
                if trig:
                    for t_nx in range(t + 1, T):
                        if hub["ht"][t_nx, m] and hub["sellable_open_v3"][t_nx, m] and np.isfinite(hub["ao"][t_nx, m]) and hub["ao"][t_nx, m] > 0:
                            ex_px = float(hub["ao"][t_nx, m])
                            break
                    break
            if ex_px is None:
                ex_px = float(pos["last_ac"])
            new_r = (ex_px * (1.0 - c_sell)) / (float(row.entry_adj_px) * (1.0 + c_buy)) - 1.0
        recs.append({"strat": row.strat, "entry_date": str(row.entry_date), "hit": hit, "orig_ret": float(row.ret), "new_ret": float(new_r)})

    rdf = pd.DataFrame(recs)
    full_m = float(np.prod(1.0 + rdf["new_ret"])) if not rdf.empty else 1.0
    base_m = float(np.prod(1.0 + rdf["orig_ret"])) if not rdf.empty else 1.0
    hits = rdf[rdf["hit"]]
    return {
        "n_trades": len(rdf), "n_hits": int(len(hits)),
        "base_mult": round(base_m, 4), "locked_mult": round(full_m, 4),
        "net_gain_ratio": round(full_m / max(base_m, 1e-9), 4),
        "hit_orig_mean_pct": round(float(hits["orig_ret"].mean() * 100.0), 2) if len(hits) else 0.0,
        "hit_new_mean_pct": round(float(hits["new_ret"].mean() * 100.0), 2) if len(hits) else 0.0,
        "hit_win_improve": f"{int((hits['new_ret'] > hits['orig_ret'] + 1e-6).sum())}/{len(hits)}" if len(hits) else "0/0",
    }
