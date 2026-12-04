#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w5_sim_engine.py — Wave 5 Unified Causal Simulator, Readout Primitives & Gate Evaluators.

Strictly enforces:
  - Zero yfinance (D12).
  - Zero same-day 09:25 switch (ent_t > prev ex_t).
  - Zero fwd_* column usage.
  - Supports custom priority / conditional arbitration, swing drought gates,
    Pure De-Mining (delta <= 0), IS-frozen Zero-Mean Centered readouts,
    In-Gate Intra-Day Tie-Re-Ranking, and Causal Table 2 / Siphon Exits.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W5_DIR = Path(__file__).resolve().parent
COEV_DIR = W5_DIR.parent
W4A_DIR = COEV_DIR / "wave4a_core4_mainline_reflexivity"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3C_DIR = COEV_DIR / "wave3b_adversarial_critic"

for _p in (str(W5_DIR), str(W4A_DIR), str(W2B_DIR), str(W3_DIR), str(W3B_DIR), str(W3C_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave2b_engine as w2be  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import w3b_engine as eng  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
from step1_decomposition_atlas import query_daily_t2_state  # noqa: E402


def gcol(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.float64)
    v = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64)
    return np.where(np.isfinite(v), v, default)


def eval_smooth_delta(
    df: pd.DataFrame,
    terms: list[dict[str, Any]],
    w_mult: float = 1.0,
) -> np.ndarray:
    if abs(w_mult) < 1e-12 or not terms:
        return np.zeros(len(df), dtype=np.float64)
    delta = np.zeros(len(df), dtype=np.float64)
    for t in terms:
        delta += float(t["w"]) * harn.eval_term(df, t)
    return float(w_mult) * delta


def apply_pure_demine(
    df: pd.DataFrame,
    base_col: str,
    terms: list[dict[str, Any]],
    w_mult: float = 1.0,
) -> np.ndarray:
    """Pure de-mining readout: delta <= 0 strictly, never boosts weak setups above threshold."""
    base = gcol(df, base_col, 0.0)
    if abs(w_mult) < 1e-12 or not terms:
        return base
    delta = np.zeros(len(df), dtype=np.float64)
    for t in terms:
        v = float(t["w"]) * harn.eval_term(df, t)
        delta += np.minimum(0.0, v)
    return base + float(w_mult) * np.minimum(0.0, delta)


def compute_frozen_is_mean(
    df: pd.DataFrame,
    base_col: str,
    thr_ref: float,
    terms: list[dict[str, Any]],
    fam: str = "",
) -> float:
    """Compute centering constant mu strictly on IS (<=2023-12-31) near-threshold pool."""
    if not terms:
        return 0.0
    ds = df["date"].astype(str).to_numpy()
    sc = gcol(df, base_col, -999.0)
    m = (ds <= "2023-12-31") & (sc >= thr_ref - 3.0)
    if fam == "S4" and "orig_pass_gate" in df.columns:
        m &= df["orig_pass_gate"].to_numpy(bool)
    if m.sum() < 5:
        m = ds <= "2023-12-31"
    raw = eval_smooth_delta(df, terms, 1.0)
    return float(np.mean(raw[m])) if m.any() else 0.0


def apply_zero_mean_centered(
    df: pd.DataFrame,
    base_col: str,
    terms: list[dict[str, Any]],
    mu_is: float = 0.0,
    w_mult: float = 1.0,
    cap: float = 2.0,
) -> np.ndarray:
    """Zero-mean centered readout using IS-frozen mu (exact 0.0 truncation drift)."""
    base = gcol(df, base_col, 0.0)
    if abs(w_mult) < 1e-12 or not terms:
        return base
    raw = eval_smooth_delta(df, terms, 1.0)
    centered = np.clip(raw - float(mu_is), -abs(cap), abs(cap))
    return base + float(w_mult) * centered


def build_fam_queue_w5(
    df: pd.DataFrame,
    fam: str,
    hub: dict[str, Any],
    sc_col: str,
    thr: float,
    tie_override_col: str | None = None,
    elite_col: str | None = None,
    end_cutoff: str | None = None,
) -> dict[int, list[dict[str, Any]]]:
    """Wave 5 deterministic signal queue, matching V3.3/W2B when tie_override_col=None."""
    if tie_override_col is None and elite_col is None:
        return w2be.build_fam_queue(df, fam, hub, sc_col, thr, end_cutoff=end_cutoff)

    d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
    sc_arr = pd.to_numeric(df[sc_col], errors="coerce").to_numpy(np.float64)
    m_keep = np.isfinite(sc_arr) & (sc_arr >= float(thr))
    if fam == "S4" and "orig_pass_gate" in df.columns:
        m_keep &= df["orig_pass_gate"].to_numpy(bool)
    if end_cutoff is not None:
        m_keep &= df["date"].astype(str).to_numpy() <= end_cutoff

    if tie_override_col is not None:
        if fam == "S1":
            sort_cols, sort_asc, top_k = ["date", tie_override_col, sc_col, "pol_sc", "r1", "amt20_yi", "j"], [True, False, False, False, False, False, True], 5
        elif fam == "S2":
            sort_cols, sort_asc, top_k = ["date", tie_override_col, sc_col, "tie_orig", "j"], [True, False, False, False, True], 12
        elif fam == "S3":
            sort_cols, sort_asc, top_k = ["date", tie_override_col, sc_col], [True, False, False], 5
        else:
            sort_cols, sort_asc, top_k = ["date", tie_override_col, sc_col, "j"], [True, False, False, True], 5
    else:
        if fam == "S1":
            sort_cols, sort_asc, top_k = ["date", sc_col, "pol_sc", "r1", "amt20_yi", "j"], [True, False, False, False, False, True], 5
        elif fam == "S2":
            sort_cols, sort_asc, top_k = ["date", sc_col, "tie_orig", "j"], [True, False, False, True], 12
        elif fam == "S3":
            sort_cols, sort_asc, top_k = ["date", sc_col], [True, False], 5
        else:
            sort_cols, sort_asc, top_k = ["date", sc_col, "j"], [True, False, True], 5

    extra = [c for c in (tie_override_col, elite_col) if c is not None]
    need_cols = list(dict.fromkeys(sort_cols + ["date", "ticker", sc_col, "buyable_next", "gap_pct", "name", "sw2"] + extra))
    keep_cols = [c for c in need_cols if c in df.columns]
    sub = df.loc[m_keep, keep_cols].copy()
    if sub.empty:
        return {}

    sub = sub.sort_values(sort_cols, ascending=sort_asc, kind="mergesort")
    q: dict[int, list[dict[str, Any]]] = {}
    has_gap = "gap_pct" in sub.columns
    has_buy = "buyable_next" in sub.columns
    has_el = elite_col is not None and elite_col in sub.columns
    for ds, g in sub.groupby("date", sort=False):
        ts = d2i.get(str(ds), -1)
        if ts < 0 or ts >= T - 1:
            continue
        lst: list[dict[str, Any]] = []
        for rk, r in enumerate(g.head(top_k).itertuples(index=False), 1):
            m = t2m.get(str(r.ticker), -1)
            if m < 0:
                continue
            gp = float(r.gap_pct) if (has_gap and pd.notna(r.gap_pct)) else 0.0
            bn = bool(r.buyable_next) if has_buy else True
            el = bool(getattr(r, elite_col)) if has_el else False
            lst.append({
                "m": int(m),
                "score": float(getattr(r, sc_col)),
                "rank": rk,
                "buyable_next": bn,
                "gap_pct": gp,
                "name": str(r.name),
                "sw2": str(r.sw2),
                "elite": el,
            })
        if lst:
            q[int(ts)] = lst
    return q


def eval_w5_t2_exit(
    pos: dict[str, Any],
    t: int,
    hub: dict[str, Any],
    siphon: dict[str, Any] | None,
    slim_ctx: dict[str, Any] | None,
    exit_cfg: dict[str, Any],
) -> tuple[bool, str]:
    """Strictly causal <= T close evaluation for T+1 09:25 exit."""
    mode = exit_cfg.get("mode", "FIXED")
    if mode in ("FIXED", "CROSS_SIPHON", "COMBINED", "SELF_ONLY"):
        if mode == "SELF_ONLY":
            # Delegate to w3b_engine FIXED/SELF behavior
            trig, rsn, _, _ = eng.compute_exit_scorecard(pos, t, hub, siphon, {**exit_cfg, "mode": "SELF"})
            return trig, rsn
        trig, rsn, _, _ = eng.compute_exit_scorecard(pos, t, hub, siphon, exit_cfg)
        return trig, rsn

    m = pos["m"]
    age = t - pos["ent_t"] + 1
    hb = pos["H_base"]
    ht_t = bool(hub["ht"][t, m])
    cur_ac = float(hub["ac_ff"][t, m]) if (ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0) else pos["last_ac"]
    cr = cur_ac / pos["px_in"] - 1.0
    pos["peak_close"] = max(pos["peak_close"], cr)
    pk = pos["peak_close"]
    is_zt = bool(hub["is_zt"][t, m])

    t0_5 = max(0, t - 4)
    ac5 = hub["ac_ff"][t0_5 : t + 1, m]
    ma5 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
    below_ma5 = cur_ac < ma5 * 0.998

    st = query_daily_t2_state(slim_ctx, str(hub["dates"][t]), str(hub["codes"][m])[:6]) if slim_ctx is not None else None

    if mode == "W5_T2_HARV_ONLY":
        if not is_zt and st is not None:
            if age >= 4 and pk >= 0.15 and cr < pk - 0.06 and below_ma5 and (st["brk"] > 0.5 or st["deg_q1_q34"] > 0.5):
                return True, "W5_HARV_BRK"
        return (age >= hb), f"TIME_EXIT_{hb}D"

    if mode == "W5_T2_HARV_BRK":
        # Pure de-mining harvest / dead-money break:
        # 1) Never cut ZT or strong winners unless spiral break + below MA5 + pullback
        if not is_zt and st is not None:
            if age >= 4 and pk >= 0.15 and cr < pk - 0.06 and below_ma5 and (st["brk"] > 0.5 or st["deg_q1_q34"] > 0.5):
                return True, "W5_HARV_BRK"
            if age >= 5 and cr < -0.02 and below_ma5 and (st["brk"] > 0.5 and st["qc"] in (3.0, 4.0)):
                return True, "W5_DEAD_Q34_BRK"
        return (age >= hb), f"TIME_EXIT_{hb}D"

    if mode == "W5_T2_S1_ADAPT":
        if pos["strat"] == "S1" and not is_zt and st is not None:
            if age >= 10 and cr < 0.0 and below_ma5 and (st["brk"] > 0.5 or st["qc"] in (3.0, 4.0)):
                return True, "W5_S1_EARLY_BRK"
            if age >= hb and age < 22 and st["qc"] in (1.0, 2.0) and st["spiral"] >= 1.5 and st["brk"] < 0.5 and cr > 0.10:
                return False, ""
        return (age >= hb), f"TIME_EXIT_{hb}D"

    if mode == "W5_HYBRID_HARV_SIP":
        # Combines W3B CrossSiphon_Harv15 + T2_HARV_BRK
        trig_sip, rsn_sip, _, _ = eng.compute_exit_scorecard(pos, t, hub, siphon, exit_cfg.get("w3b_cfg", {"mode": "FIXED"}))
        if trig_sip and rsn_sip != f"TIME_EXIT_{hb}D":
            return True, rsn_sip
        if not is_zt and st is not None:
            if age >= 4 and pk >= 0.15 and cr < pk - 0.06 and below_ma5 and (st["brk"] > 0.5 or st["deg_q1_q34"] > 0.5):
                return True, "W5_HARV_BRK"
        return (age >= hb), f"TIME_EXIT_{hb}D"

    return (age >= hb), f"TIME_EXIT_{hb}D"


def run_w5_sim(
    hub: dict[str, Any],
    siphon: dict[str, Any] | None,
    v3_sigs: dict[str, dict[int, list[dict[str, Any]]]],
    v3_tags: dict[tuple[int, int], bool],
    swing_sigs: dict[str, dict[int, list[dict[str, Any]]]] | None = None,
    active_fams: tuple[str, ...] = ("S1", "S2", "S3", "S4"),
    start_date: str = eng.IS_LO,
    end_date: str = eng.VAULT_HI,
    rt_bps: float = 30.0,
    fee_mode: str = "fusion",
    v3_thrs: dict[str, float] | None = None,
    hold_cfg: dict[str, Any] | None = None,
    exit_cfg: dict[str, Any] | None = None,
    slim_ctx: dict[str, Any] | None = None,
    prio_order: tuple[str, ...] = ("S1", "S3", "S2", "S4", "ERBO", "CM20"),
    arb_mode: str = "PRIO",
    arb_params: dict[str, Any] | None = None,
    idle_fill_fams: tuple[str, ...] = (),
    swing_min_flat_days: int = 0,
) -> dict[str, Any]:
    """Zero-same-day-swap strict single-slot simulator for Wave 5."""
    swing_sigs = swing_sigs or {}
    v3_thrs = v3_thrs or {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    hold_cfg = hold_cfg or {"mode": "FIXED", "holds": {"S1": 15, "S2": 10, "S3": 10, "S4": 20, "ERBO": 4, "CM20": 3}}
    exit_cfg = exit_cfg or {"mode": "FIXED"}
    arb_params = arb_params or {}

    dates = hub["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = w3e.calc_fee_rates(rt_bps, fee_mode=fee_mode)
    mkt_bull_arr = eng.build_ew_regime(siphon, hub) if siphon is not None else np.ones(hub["T"], dtype=bool)
    prio_rk = {st: -k for k, st in enumerate(prio_order)}

    cash = 1.0
    pos: dict[str, Any] | None = None
    last_exit_t = -999
    last_s1_sig = -999
    flat_days = 0
    swing_block_until = {"ERBO": -999, "CM20": -999}
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    owner_vec = np.empty(T_w, dtype=object)
    owner_vec[:] = "CASH"
    trades: list[dict[str, Any]] = []

    def _try_v3(t: int, fam: str) -> tuple | None:
        if fam not in active_fams:
            return None
        ts = t - 1
        if ts < i0:
            return None
        if fam == "S1" and (ts - last_s1_sig < 8):
            return None
        raw = v3_sigs.get(fam, {}).get(ts, [])
        if not raw:
            return None
        thr = v3_thrs[fam]
        if fam in ("S1", "S2", "S3"):
            cands = [c for c in raw if float(c["score"]) >= thr and not v3_tags.get((ts, c["m"]), False)]
        else:
            cands = [c for c in raw if float(c["score"]) >= thr]
        if not cands:
            return None
        if fam == "S2":
            bc = [c for c in cands if bool(hub["ht"][t, c["m"]] and hub["buyable_v3"][t, c["m"]] and np.isfinite(hub["ao"][t, c["m"]]) and hub["ao"][t, c["m"]] > 0)]
            for rk_i, c in enumerate(bc[:3], 1):
                if c["buyable_next"]:
                    return c, float(hub["ao"][t, c["m"]]), float(c["gap_pct"]), rk_i, ts, thr
            return None
        for rk_i, c in enumerate(cands[:3], 1):
            if c["buyable_next"]:
                return c, float(hub["ao"][t, c["m"]]), float(c["gap_pct"]), rk_i, ts, thr
        return None

    def _try_swing(t: int, fam: str, bmode: str) -> dict[str, Any] | None:
        if fam not in active_fams or t < swing_block_until.get(fam, -999):
            return None
        thr_sw = float(v3_thrs.get(fam, -999.0))
        for c in swing_sigs.get(fam, {}).get(t, []):
            if c["buy_mode"] == bmode and c["sig_t"] >= i0 and float(c["score"]) >= thr_sw:
                return c
        return None

    def _pick_winner(cand_map: dict[str, tuple[str, Any]]) -> tuple[str, str, Any] | None:
        if not cand_map:
            return None
        primary = {k: v for k, v in cand_map.items() if k not in idle_fill_fams}
        pool = primary if primary else cand_map
        if arb_mode == "COND_S2_OVER_S3" and ("S2" in pool and "S3" in pool):
            if "S1" in pool:
                return "S1", pool["S1"][0], pool["S1"][1]
            c2 = pool["S2"][1][0]
            c3 = pool["S3"][1][0]
            s3_hi = float(arb_params.get("s3_hi", 121.0))
            s2_hi = float(arb_params.get("s2_hi", 92.2))
            if (c3.get("elite", False) or float(c3["score"]) >= s3_hi) and float(c2["score"]) < s2_hi:
                return "S3", pool["S3"][0], pool["S3"][1]
            return "S2", pool["S2"][0], pool["S2"][1]
        if arb_mode == "S1_S2_S3_S4_ELITE" and ("S2" in pool and "S3" in pool) and ("S1" not in pool):
            c3 = pool["S3"][1][0]
            if c3.get("elite", False):
                return "S3", pool["S3"][0], pool["S3"][1]
            return "S2", pool["S2"][0], pool["S2"][1]
        wf = max(pool.keys(), key=lambda f: prio_rk.get(f, -99))
        return wf, pool[wf][0], pool[wf][1]

    def _buy_shares(cb_amt: float, px_e: float) -> float:
        if fee_mode == "coev":
            return (cb_amt * (1.0 - c_buy)) / px_e
        return (cb_amt / (1.0 + c_buy)) / px_e

    def _rec(p: dict[str, Any], ex_t: int, ex_px: float, proc: float, rsn: str, eh: int) -> None:
        net_r = float(proc / p["cb"] - 1.0)
        mae_l, mae_c = w3e._compute_mae(hub, p["ent_t"], ex_t, p["m"], p["px_in"], inc_ex=False)
        trades.append({
            "strat": p["strat"], "ticker": str(hub["tickers"][p["m"]]), "code": str(hub["codes"][p["m"]]),
            "name": p["name"], "sw2": p["sw2"],
            "signal_date": str(dates[p["sig_t"]]), "entry_date": str(dates[p["ent_t"]]), "entry_hhmm": int(p["buy_hhmm"]),
            "exit_date": str(dates[ex_t]), "exit_hhmm": int(eh),
            "sig_t": int(p["sig_t"]), "ent_t": int(p["ent_t"]), "ex_t": int(ex_t),
            "hold_days": int(ex_t - p["ent_t"]), "score": float(p["sc"]), "pick_rank": int(p["rank"]),
            "open_gap_pct": float(p["gap"]), "entry_adj_px": float(p["px_in"]), "exit_adj_px": float(ex_px),
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(p["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": rsn,
        })

    def _open_pos(fam: str, typ: str, obj: Any, cb_amt: float, t_ent: int) -> dict[str, Any]:
        nonlocal last_s1_sig
        if typ == "V3":
            c, px_e, gap_v, rk_i, ts, thr_e = obj
            m = int(c["m"]); sc_v = float(c["score"])
            if fam == "S1":
                last_s1_sig = ts
            buy_hhmm = 925; init_ac = px_e; nm, sw2_n = c["name"], c["sw2"]
        else:
            c = obj; m = int(c["m"]); px_e = float(c["p_in"])
            gap_v, rk_i, ts = float(c["gap_pct"]), int(c["rank"]), int(c["sig_t"])
            thr_e = float(v3_thrs.get(fam, 82.0)); sc_v = float(c["score"])
            buy_hhmm = 1455 if c["buy_mode"] == "EOD" else 925
            init_ac = float(hub["ac_ff"][t_ent, m]) if (buy_hhmm == 1455 and np.isfinite(hub["ac_ff"][t_ent, m])) else px_e
            nm, sw2_n = c["name"], c["sw2"]
        is20 = bool(int(hub["board_id"][m]) in (2, 3))
        bull = bool(mkt_bull_arr[ts]) if 0 <= ts < len(mkt_bull_arr) else True
        hb, hm, hx = eng.resolve_structural_hold(fam, sc_v, thr_e, is20, bull, hold_cfg)
        if fam == "S4" and bull and "s4_bull_hold" in hold_cfg:
            hb = int(hold_cfg["s4_bull_hold"])
        return {
            "kind": typ, "strat": fam, "m": m, "sig_t": ts, "ent_t": t_ent, "buy_hhmm": buy_hhmm,
            "px_in": px_e, "cb": cb_amt, "sh": _buy_shares(cb_amt, px_e), "last_ac": init_ac,
            "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "", "is_swap_exit": False,
            "sc": sc_v, "rank": rk_i, "gap": gap_v, "name": nm, "sw2": sw2_n,
            "H_base": hb, "H_mid": hm, "H_max": hx,
        }

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        if wt == 0:
            prev_eq = 1.0

        exited_0925_today = False
        if pos is not None and pos["pending"]:
            m = pos["m"]
            sell_ok = hub["sellable_open_v3"][t, m] if pos["kind"] == "V3" else hub["sellable_open_e"][t, m]
            if hub["ht"][t, m] and sell_ok and np.isfinite(hub["ao"][t, m]) and hub["ao"][t, m] > 0:
                ex_px = float(hub["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                rsn = pos["reason"]
                _rec(pos, t, ex_px, proc, rsn, 925)
                if pos["strat"] == "ERBO" and ("DEAD" in rsn or "FAT" in rsn or "SL" in rsn):
                    swing_block_until["ERBO"] = max(swing_block_until["ERBO"], t + 3)
                cash = proc
                pos = None
                last_exit_t = t
                exited_0925_today = True
                flat_days = 0

        if pos is None and not exited_0925_today:
            flat_days += 1

        if t < i1 and pos is None and (t - last_exit_t >= 1):
            m_cands = {}
            for f in active_fams:
                if f in ("S1", "S2", "S3", "S4"):
                    v = _try_v3(t, f)
                    if v is not None:
                        m_cands[f] = ("V3", v)
                else:
                    if flat_days >= swing_min_flat_days:
                        v = _try_swing(t, f, "OPEN")
                        if v is not None:
                            m_cands[f] = ("SWING", v)
            if m_cands:
                wf, typ, obj = _pick_winner(m_cands)
                pos = _open_pos(wf, typ, obj, cash, t)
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
                trig, rsn = eval_w5_t2_exit(pos, t, hub, siphon, slim_ctx, exit_cfg)
                if trig:
                    pos["pending"] = True
                    pos["reason"] = rsn
        else:
            end_eq = cash

        if pos is None and t < i1 and (not exited_0925_today) and (t - last_exit_t >= 1) and flat_days >= swing_min_flat_days:
            eod_cands = {f: _try_swing(t, f, "EOD") for f in active_fams if f not in ("S1", "S2", "S3", "S4")}
            eod_cands = {k: v for k, v in eod_cands.items() if v is not None}
            if eod_cands:
                wf = max(eod_cands.keys(), key=lambda f: prio_rk.get(f, -99))
                pos = _open_pos(wf, "SWING", eod_cands[wf], cash, t)
                cash = 0.0
                flat_days = 0
                end_eq = pos["sh"] * pos["last_ac"]
                if owner_vec[wt] == "CASH":
                    owner_vec[wt] = f"{wf}_EOD_IN"

        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        _rec(pos, i1, ex_px, proc, "HOLDING_OPEN_EOD", 1500)

    return {
        "dates": dates_w, "daily_ret": pret, "held_frac": held_vec, "owner": owner_vec,
        "trades": pd.DataFrame(trades), "c300": hub["c300_c"][i0 : i1 + 1],
    }
