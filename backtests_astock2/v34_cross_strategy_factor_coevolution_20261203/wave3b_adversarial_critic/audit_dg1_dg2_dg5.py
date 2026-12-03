#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Independent Adversarial Audit: Death Gates 1, 2, and 5."""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

AUDIT_DIR = Path(__file__).resolve().parent
COEV_DIR = AUDIT_DIR.parent
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"

for _p in (str(W3B_DIR), str(COEV_DIR), str(W2B_DIR), str(W3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w3b_engine as eng
import w3b_r10_vault_showdown as r10
import w3b_r1_to_r9 as r19
import wave2b_engine as w2be
import wave2b_coev_harness as harn
import wave3_unified_engine as w3e
import run_s2_wave2b_10rounds as rs2
import run_s3_wave2b_10rounds as rs3
import run_s4_wave2b_10rounds as rs4


def run_strict_sim(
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
    swap_cfg: dict[str, Any] | None = None,
    idle_fill_fams: tuple[str, ...] = (),
    yield_s4_to: tuple[str, ...] = ("S1", "S2", "S3"),
    yield_swing_to: tuple[str, ...] = (),
    allow_same_day_swap: bool = False,
) -> dict[str, Any]:
    """Strict simulator: if allow_same_day_swap=False, NO entry on the same day as any exit (ent_t > prev_ex_t)."""
    if allow_same_day_swap:
        return eng.run_w3b_sim(
            hub, siphon, v3_sigs, v3_tags, swing_sigs, active_fams,
            start_date, end_date, rt_bps, fee_mode, v3_thrs,
            idle_fill_fams=idle_fill_fams, hold_cfg=hold_cfg, exit_cfg=exit_cfg,
            swap_cfg=swap_cfg, yield_s4_to=yield_s4_to, yield_swing_to=yield_swing_to,
        )

    # Identical to eng.run_w3b_sim EXCEPT preempt_pick same-day re-entry is FORBIDDEN!
    swing_sigs = swing_sigs or {}
    v3_thrs = v3_thrs or {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    hold_cfg = hold_cfg or {"mode": "FIXED"}
    exit_cfg = exit_cfg or {"mode": "FIXED"}
    dates = hub["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = w3e.calc_fee_rates(rt_bps, fee_mode=fee_mode)
    mkt_bull_arr = eng.build_ew_regime(siphon, hub) if siphon is not None else np.ones(hub["T"], dtype=bool)
    prio_order = ("S1", "S3", "S2", "S4", "ERBO", "CM20")
    prio_rk = {st: -k for k, st in enumerate(prio_order)}

    cash = 1.0
    pos: dict[str, Any] | None = None
    last_exit_t = -999
    last_s1_sig = -999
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
        for c in swing_sigs.get(fam, {}).get(t, []):
            if c["buy_mode"] == bmode and c["sig_t"] >= i0:
                return c
        return None

    def _pick_winner(cand_map: dict[str, tuple[str, Any]]) -> tuple[str, str, Any] | None:
        if not cand_map:
            return None
        primary = {k: v for k, v in cand_map.items() if k not in idle_fill_fams}
        pool = primary if primary else cand_map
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

        # Step 1: if yield_s4_to / yield_swing_to is enabled, it ONLY sets pending exit (NO same-day buy!)
        if pos is not None and t > pos["ent_t"] and not pos["pending"]:
            if pos["kind"] == "V3" and pos["strat"] == "S4" and yield_s4_to:
                yp = {f: ("V3", _try_v3(t, f)) for f in yield_s4_to}
                yp = {k: v for k, v in yp.items() if v[1] is not None}
                if yp and t < i1:
                    wf, _, _ = _pick_winner(yp)
                    pos["pending"] = True
                    pos["reason"] = f"YIELD_R2_TO_{wf}"
            elif pos["kind"] == "SWING" and yield_swing_to:
                yp = {}
                for f in yield_swing_to:
                    v = _try_v3(t, f) if f in ("S1", "S2", "S3", "S4") else _try_swing(t, f, "OPEN")
                    if v is not None:
                        yp[f] = ("V3" if f in ("S1", "S2", "S3", "S4") else "SWING", v)
                if yp and t < i1:
                    wf, _, _ = _pick_winner(yp)
                    pos["pending"] = True
                    pos["reason"] = f"YIELD_SWING_TO_{wf}"

        # Step 2: Execute pending 09:25 open sell -> cash stays frozen today (last_exit_t = t)!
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

        # Step 3: Morning 09:25 Entry ONLY if t - last_exit_t >= 1 (ent_t > prev ex_t!)
        if t < i1 and pos is None and (t - last_exit_t >= 1):
            m_cands = {}
            for f in active_fams:
                v = _try_v3(t, f) if f in ("S1", "S2", "S3", "S4") else _try_swing(t, f, "OPEN")
                if v is not None:
                    m_cands[f] = ("V3" if f in ("S1", "S2", "S3", "S4") else "SWING", v)
            if m_cands:
                wf, typ, obj = _pick_winner(m_cands)
                pos = _open_pos(wf, typ, obj, cash, t)
                cash = 0.0

        # Step 4: 15:00 Close MTM + Causal Exit Evaluation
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
                trig, rsn, _, _ = eng.compute_exit_scorecard(pos, t, hub, siphon, exit_cfg)
                if trig:
                    pos["pending"] = True
                    pos["reason"] = rsn
        else:
            end_eq = cash

        # Step 5: 14:55 EOD Swing Entry ONLY if t - last_exit_t >= 1 (strictly no same-day re-entry!)
        if pos is None and t < i1 and (not exited_0925_today) and (t - last_exit_t >= 1):
            eod_cands = {f: _try_swing(t, f, "EOD") for f in active_fams if f not in ("S1", "S2", "S3", "S4")}
            eod_cands = {k: v for k, v in eod_cands.items() if v is not None}
            if eod_cands:
                wf = max(eod_cands.keys(), key=lambda f: prio_rk.get(f, -99))
                pos = _open_pos(wf, "SWING", eod_cands[wf], cash, t)
                cash = 0.0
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


def eval_isolated_paired_exits(
    base_trades: pd.DataFrame,
    hub: dict[str, Any],
    siphon: dict[str, Any],
    exit_cfg: dict[str, Any],
    hold_cfg: dict[str, Any],
    v3_thrs: dict[str, float],
    rt_bps: float = 30.0,
) -> pd.DataFrame:
    """Lock exact entry dates/tickers from base_trades and simulate ONLY the exit rule in isolation."""
    c_buy, c_sell = w3e.calc_fee_rates(rt_bps, fee_mode="fusion")
    mkt_bull_arr = eng.build_ew_regime(siphon, hub)
    T = hub["T"]
    rows = []
    for idx, tr in base_trades.iterrows():
        fam = str(tr["strat"])
        m = int(hub["t2m"][str(tr["ticker"])])
        sig_t = int(tr["sig_t"])
        ent_t = int(tr["ent_t"])
        px_in = float(tr["entry_adj_px"])
        sc_v = float(tr["score"])
        thr_e = float(v3_thrs[fam])
        is20 = bool(int(hub["board_id"][m]) in (2, 3))
        bull = bool(mkt_bull_arr[sig_t]) if 0 <= sig_t < len(mkt_bull_arr) else True
        hb, hm, hx = eng.resolve_structural_hold(fam, sc_v, thr_e, is20, bull, hold_cfg)

        pos = {
            "kind": "V3", "strat": fam, "m": m, "sig_t": sig_t, "ent_t": ent_t,
            "px_in": px_in, "last_ac": px_in, "peak_h": 0.0, "peak_close": 0.0,
            "pending": False, "reason": "", "H_base": hb, "H_mid": hm, "H_max": hx,
        }
        ex_t = T - 1
        ex_px = px_in
        rsn = "HOLDING_OPEN_EOD"
        for t in range(ent_t, T):
            if pos["pending"]:
                if hub["ht"][t, m] and hub["sellable_open_v3"][t, m] and np.isfinite(hub["ao"][t, m]) and hub["ao"][t, m] > 0:
                    ex_t = t
                    ex_px = float(hub["ao"][t, m])
                    rsn = pos["reason"]
                    break
            ht_t = bool(hub["ht"][t, m])
            cur_ac = float(hub["ac_ff"][t, m]) if (ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0) else pos["last_ac"]
            pos["last_ac"] = cur_ac
            if not pos["pending"]:
                trig, r_out, _, _ = eng.compute_exit_scorecard(pos, t, hub, siphon, exit_cfg)
                if trig:
                    pos["pending"] = True
                    pos["reason"] = r_out
        else:
            ex_t = T - 1
            ex_px = float(pos["last_ac"])
        net_r = (ex_px * (1.0 - c_sell)) / (px_in / (1.0 + c_buy)) - 1.0
        rows.append({
            "trade_idx": idx, "strat": fam, "code": tr["code"], "name": tr["name"],
            "entry_date": tr["entry_date"], "base_exit_date": tr["exit_date"],
            "base_ret": float(tr["ret"]), "base_reason": tr["exit_reason"],
            "new_exit_date": str(hub["dates"][ex_t]), "new_ex_t": ex_t,
            "new_hold_days": int(ex_t - ent_t), "new_ret": float(net_r), "new_reason": rsn,
            "ret_diff_pp": round((net_r - float(tr["ret"])) * 100.0, 2),
        })
    return pd.DataFrame(rows)


def main() -> None:
    print("=== Loading Wave 3B Hub, Siphon & Pools (Read-Only) ===")
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    v3_dfs, df_eb, df_cm = r10.load_full_pools(hub, cutoff=None)
    tags = r10.load_tags_fast(hub, v3_dfs)

    f4 = ("S1", "S2", "S3", "S4")
    f5 = ("S1", "S2", "S3", "S4", "CM20")
    f6 = ("S1", "S2", "S3", "S4", "ERBO", "CM20")
    base_thrs = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "ERBO": 88.0, "CM20": 82.0}

    m_configs = [
        ("A0_M0_V33_Base", f4, "M0", r10.HOLD_FX, {"mode": "FIXED"}, {"mode": "NONE"}, (), (), 82.0),
        ("A1_M3_W2B_Base", f4, "M3", r10.HOLD_FX, {"mode": "FIXED"}, {"mode": "NONE"}, (), (), 82.0),
        ("B1_W3B_CliffOnly_Fx", f4, "W3B", r10.HOLD_FX, {"mode": "FIXED"}, {"mode": "NONE"}, (), (), 82.0),
        ("B2_W3B_HoldSplit_ExitFix", f4, "W3B", r10.HOLD_SPLIT, {"mode": "FIXED"}, {"mode": "NONE"}, (), (), 82.0),
        ("C1_Exit_SelfOnly_Fat25Clx", f4, "W3B", r10.HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "climax_fat": True}, {"mode": "NONE"}, (), (), 82.0),
        ("C2_Exit_CrossSiphon_Harv15", f4, "W3B", r10.HOLD_SPLIT, {"mode": "SELF_SIP", "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 36.0}, {"mode": "NONE"}, (), (), 82.0),
        ("C3_Exit_Combined_SipMod", f4, "W3B", r10.HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "sip_mod": True, "climax_fat": True}, {"mode": "NONE"}, (), (), 82.0),
        ("C4_Exit_HarvSip_Swap", f4, "W3B", r10.HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "sip_on": True, "sip_scope": "HARV", "harv_min": 0.12, "sip_thr": 38.0}, {"mode": "SIPHON_SWAP"}, (), (), 82.0),
        ("D1_5Way_CM20_90_Yld_Fat", f5, "W3B", r10.HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "climax_fat": True}, {"mode": "NONE"}, ("CM20",), f4, 90.0),
        ("D2_6Way_All_82_Yld_Fat", f6, "W3B", r10.HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "climax_fat": True}, {"mode": "NONE"}, ("ERBO", "CM20"), f4, 82.0),
    ]

    vq_cache = {}
    for sp in ("M0", "M3", "W3B"):
        vq_cache[(sp, 82.0)] = r10.make_queues(hub, v3_dfs, df_eb, df_cm, sp, 1.0, 0.0, 82.0, False, True, "S2_2B", "W3B_SEC", need_swing=True)
    vq_cache[("W3B", 90.0)] = r10.make_queues(hub, v3_dfs, df_eb, df_cm, "W3B", 1.0, 0.0, 90.0, False, True, "S2_2B", "W3B_SEC", need_swing=True)

    # =================== DEATH GATE 1: SAME-MINUTE 09:25 SELL-BUY AUDIT ===================
    print("\n================ [DEATH GATE 1] SAME-MINUTE 09:25 SWAP AUDIT ================")
    dg1_results: dict[str, Any] = {}
    orig_sims: dict[str, Any] = {}
    clean_sims: dict[str, Any] = {}

    for nm, fams, sp, hc, ec, swp, idle_f, y_sw, cmt in m_configs:
        vq, sq = vq_cache[(sp, cmt)]
        th = {**base_thrs, "CM20": cmt}
        # 1) Original W3B sim
        ro = run_strict_sim(hub, siphon, vq, tags, sq, fams, eng.IS_LO, eng.VAULT_HI, 30.0, "fusion", th, hc, ec, swp, idle_f, ("S1", "S2", "S3"), y_sw, allow_same_day_swap=True)
        orig_sims[nm] = ro
        tr_o = ro["trades"]
        same_day_mask = (tr_o["ent_t"].to_numpy()[1:] == tr_o["ex_t"].to_numpy()[:-1]) if len(tr_o) > 1 else np.array([], dtype=bool)
        n_same_day = int(same_day_mask.sum())
        same_day_rows = []
        for idx in np.flatnonzero(same_day_mask):
            prev_r = tr_o.iloc[idx]
            next_r = tr_o.iloc[idx + 1]
            same_day_rows.append({
                "date": str(next_r["entry_date"]),
                "sold": f"{prev_r['strat']}:{prev_r['code']}({prev_r['name']}) [{prev_r['exit_reason']}] {prev_r['ret_pct']}%",
                "bought": f"{next_r['strat']}:{next_r['code']}({next_r['name']}) ret={next_r['ret_pct']}%",
            })

        # 2) Strict ent_t > prev_ex_t WITH YIELD_R2 exit trigger (no same-day buy)
        rc = run_strict_sim(hub, siphon, vq, tags, sq, fams, eng.IS_LO, eng.VAULT_HI, 30.0, "fusion", th, hc, ec, {"mode": "NONE"}, idle_f, ("S1", "S2", "S3"), (), allow_same_day_swap=False)
        clean_sims[nm] = rc
        assert int((rc["trades"]["ent_t"].to_numpy()[1:] <= rc["trades"]["ex_t"].to_numpy()[:-1]).sum()) == 0, f"Clean check failed on {nm}"

        # 3) Strict ent_t > prev_ex_t WITHOUT YIELD_R2 (since S4 cannot swap same day)
        rny = run_strict_sim(hub, siphon, vq, tags, sq, fams, eng.IS_LO, eng.VAULT_HI, 30.0, "fusion", th, hc, ec, {"mode": "NONE"}, idle_f, (), (), allow_same_day_swap=False)

        mo = {s: w3e.slice_7metrics(ro, lo, hi, ex9) for s, lo, hi, ex9 in [
            ("IS", eng.IS_LO, eng.IS_HI, False), ("VAL", eng.VAL_LO, eng.VAL_HI, True),
            ("VAULT", eng.VAULT_LO, eng.VAULT_HI, False), ("FULL_1202", eng.IS_LO, eng.VAULT_HI, False),
        ]}
        mc = {s: w3e.slice_7metrics(rc, lo, hi, ex9) for s, lo, hi, ex9 in [
            ("IS", eng.IS_LO, eng.IS_HI, False), ("VAL", eng.VAL_LO, eng.VAL_HI, True),
            ("VAULT", eng.VAULT_LO, eng.VAULT_HI, False), ("FULL_1202", eng.IS_LO, eng.VAULT_HI, False),
        ]}
        mny = {s: w3e.slice_7metrics(rny, lo, hi, ex9) for s, lo, hi, ex9 in [
            ("IS", eng.IS_LO, eng.IS_HI, False), ("VAL", eng.VAL_LO, eng.VAL_HI, True),
            ("VAULT", eng.VAULT_LO, eng.VAULT_HI, False), ("FULL_1202", eng.IS_LO, eng.VAULT_HI, False),
        ]}

        # 120bps on clean
        rc120 = run_strict_sim(hub, siphon, vq, tags, sq, fams, eng.IS_LO, eng.VAULT_HI, 120.0, "fusion", th, hc, ec, {"mode": "NONE"}, idle_f, ("S1", "S2", "S3"), (), allow_same_day_swap=False)
        mc120 = w3e.slice_7metrics(rc120, eng.IS_LO, eng.VAULT_HI)

        dg1_results[nm] = {
            "n_same_day_0925": n_same_day, "same_day_details": same_day_rows,
            "orig": mo, "clean_strict_t1": mc, "clean_no_yield": mny, "clean_120bps": mc120,
        }
        print(
            f"  {nm:26s} | same_day={n_same_day:2d} | ORIG={mo['FULL_1202']['mult']:7.3f}x(VLT={mo['VAULT']['mult']:.3f}x,MDD={mo['FULL_1202']['mdd_pct']}%,Cal={mo['FULL_1202']['calmar']:.2f}) "
            f"-> CLEAN(T+1)={mc['FULL_1202']['mult']:7.3f}x(VLT={mc['VAULT']['mult']:.3f}x,MDD={mc['FULL_1202']['mdd_pct']}%,Cal={mc['FULL_1202']['calmar']:.2f}) "
            f"| NO_YLD={mny['FULL_1202']['mult']:7.3f}x(VLT={mny['VAULT']['mult']:.3f}x)"
        )
        for sd_r in same_day_rows[:10]:
            print(f"      [09:25 SAME-DAY] {sd_r['date']} | {sd_r['sold']} -> {sd_r['bought']}")

    # 15-cell neighborhood on Clean T+1 for A1, B2, C1, C2
    dg1_grid15 = {}
    for nm, sp, hc, ec in [
        ("A1_M3_W2B_Base", "M3", r10.HOLD_FX, {"mode": "FIXED"}),
        ("B2_W3B_HoldSplit_ExitFix", "W3B", r10.HOLD_SPLIT, {"mode": "FIXED"}),
        ("C1_Exit_SelfOnly_Fat25Clx", "W3B", r10.HOLD_SPLIT, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "climax_fat": True}),
        ("C2_Exit_CrossSiphon_Harv15", "W3B", r10.HOLD_SPLIT, {"mode": "SELF_SIP", "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 36.0}),
    ]:
        cells = []
        for wm in (0.8, 1.0, 1.2):
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                vq, sq = r10.make_queues(hub, v3_dfs, df_eb, df_cm, sp, wm, off, 82.0, False, True, "S2_2B", "W3B_SEC", need_swing=False)
                th = {k: v + off for k, v in base_thrs.items()}
                rt = run_strict_sim(hub, siphon, vq, tags, sq, f4, eng.IS_LO, eng.VAULT_HI, 30.0, "fusion", th, hc, ec, {"mode": "NONE"}, (), ("S1", "S2", "S3"), (), allow_same_day_swap=False)
                cells.append({
                    "wm": wm, "off": off,
                    "full_1202": w3e.slice_7metrics(rt, eng.IS_LO, eng.VAULT_HI)["mult"],
                    "vault": w3e.slice_7metrics(rt, eng.VAULT_LO, eng.VAULT_HI)["mult"],
                    "val": w3e.slice_7metrics(rt, eng.VAL_LO, eng.VAL_HI, True)["mult"],
                    "is": w3e.slice_7metrics(rt, eng.IS_LO, eng.IS_HI)["mult"],
                })
        dg1_grid15[nm] = {
            "full1202_min15": round(min(x["full_1202"] for x in cells), 4),
            "full1202_med15": round(float(np.median([x["full_1202"] for x in cells])), 4),
            "vault_min15": round(min(x["vault"] for x in cells), 4),
            "vault_med15": round(float(np.median([x["vault"] for x in cells])), 4),
        }
        print(f"  [Clean T+1 Grid15] {nm:26s}: {dg1_grid15[nm]}")

    # =================== DEATH GATE 2: ATTRIBUTION & VAULT MYSTERY ===================
    print("\n================ [DEATH GATE 2] 101.7x -> 640x/690x ATTRIBUTION & VAULT MYSTERY ================")
    b2_tr_orig = orig_sims["B2_W3B_HoldSplit_ExitFix"]["trades"]
    c1_tr_orig = orig_sims["C1_Exit_SelfOnly_Fat25Clx"]["trades"]
    c2_tr_orig = orig_sims["C2_Exit_CrossSiphon_Harv15"]["trades"]

    # 2A: Paired exit attribution on B2's exact entries (zero domino)
    paired_c1 = eval_isolated_paired_exits(b2_tr_orig, hub, siphon, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "climax_fat": True}, r10.HOLD_SPLIT, base_thrs)
    paired_c2 = eval_isolated_paired_exits(b2_tr_orig, hub, siphon, {"mode": "SELF_SIP", "sip_on": True, "sip_scope": "HARV", "harv_min": 0.15, "sip_thr": 36.0}, r10.HOLD_SPLIT, base_thrs)
    paired_c3 = eval_isolated_paired_exits(b2_tr_orig, hub, siphon, {"mode": "SELF_FAT", "fat_arm": 0.25, "fat_keep": 0.75, "sip_mod": True, "climax_fat": True}, r10.HOLD_SPLIT, base_thrs)

    def _paired_summary(dfp: pd.DataFrame, lbl: str) -> dict[str, Any]:
        b_mult = float(np.prod(1.0 + dfp["base_ret"].to_numpy()))
        n_mult = float(np.prod(1.0 + dfp["new_ret"].to_numpy()))
        chg = dfp[dfp["new_ex_t"] != dfp["new_ex_t"].index]  # placeholder fixed below
        chg = dfp[dfp["base_exit_date"] != dfp["new_exit_date"]].copy()
        print(f"  [Paired-Entry {lbl:8s}] N={len(dfp)} | B2_prod={b_mult:.3f}x -> PureExit_prod={n_mult:.3f}x (ratio={n_mult/b_mult:.3f}x) | Changed={len(chg)} trades | WR: {(dfp['base_ret']>0).mean()*100:.1f}%->{(dfp['new_ret']>0).mean()*100:.1f}% | Mean: {dfp['base_ret'].mean()*100:.2f}%->{dfp['new_ret'].mean()*100:.2f}%")
        for r in chg.itertuples(index=False):
            print(f"      {r.entry_date} {r.strat} {r.code} {r.name:6s}: B2({r.base_exit_date},{r.base_ret*100:+.2f}%,{r.base_reason}) -> {lbl}({r.new_exit_date},{r.new_ret*100:+.2f}%,{r.new_reason}) | diff={r.ret_diff_pp:+.2f}pp")
        return {
            "n": len(dfp), "b2_prod": round(b_mult, 4), "pure_exit_prod": round(n_mult, 4),
            "pure_exit_ratio": round(n_mult / b_mult, 4),
            "n_changed": len(chg),
            "base_wr_pct": round(float((dfp["base_ret"] > 0).mean() * 100.0), 2),
            "new_wr_pct": round(float((dfp["new_ret"] > 0).mean() * 100.0), 2),
            "base_mean_pct": round(float(dfp["base_ret"].mean() * 100.0), 2),
            "new_mean_pct": round(float(dfp["new_ret"].mean() * 100.0), 2),
            "changed_trades": chg.to_dict("records"),
        }

    p_c1 = _paired_summary(paired_c1, "C1_Fat25")
    p_c2 = _paired_summary(paired_c2, "C2_Harv")
    p_c3 = _paired_summary(paired_c3, "C3_Mod")

    # 2B: SIPHON_HARV exact breakdown across IS / VAL / VAULT & VAULT-Isolated (cash=1.0 on 2025-07-01)
    siphon_harv_c2 = c2_tr_orig[c2_tr_orig["exit_reason"] == "SIPHON_HARV"].copy()
    print(f"\n  [C2 SIPHON_HARV Triggers] Total={len(siphon_harv_c2)} | IS={int((siphon_harv_c2['exit_date']<=eng.IS_HI).sum())} | VAL={int(((siphon_harv_c2['exit_date']>=eng.VAL_LO)&(siphon_harv_c2['exit_date']<=eng.VAL_HI)).sum())} | VAULT={int((siphon_harv_c2['entry_date']>=eng.VAULT_LO).sum())} (by exit_date>={eng.VAULT_LO}: {int((siphon_harv_c2['exit_date']>=eng.VAULT_LO).sum())})")
    for r in siphon_harv_c2.itertuples(index=False):
        print(f"      {r.strat} {r.code} {r.name}: ent={r.entry_date} ex={r.exit_date} hold={r.hold_days}d ret={r.ret_pct:+.2f}%")

    # Also check ALL non-TIME/non-YIELD exits in C1 and C2 inside VAULT
    c1_vlt = c1_tr_orig[c1_tr_orig["entry_date"] >= eng.VAULT_LO]
    c2_vlt = c2_tr_orig[c2_tr_orig["entry_date"] >= eng.VAULT_LO]
    b2_vlt = b2_tr_orig[b2_tr_orig["entry_date"] >= eng.VAULT_LO]
    print(f"  [VAULT Exit Reason Counts] B2={b2_vlt['exit_reason'].value_counts().to_dict()}")
    print(f"  [VAULT Exit Reason Counts] C1={c1_vlt['exit_reason'].value_counts().to_dict()}")
    print(f"  [VAULT Exit Reason Counts] C2={c2_vlt['exit_reason'].value_counts().to_dict()}")

    # Run VAULT-Reset (start_date=2025-07-01 flat) to eliminate pre-VAULT phase shift!
    vault_reset = {}
    for nm, fams, sp, hc, ec, swp, idle_f, y_sw, cmt in m_configs[:7]:
        vq, sq = vq_cache[(sp, cmt)]
        th = {**base_thrs, "CM20": cmt}
        r_vr_orig = run_strict_sim(hub, siphon, vq, tags, sq, fams, eng.VAULT_LO, eng.VAULT_HI, 30.0, "fusion", th, hc, ec, swp, idle_f, ("S1", "S2", "S3"), y_sw, allow_same_day_swap=True)
        r_vr_clean = run_strict_sim(hub, siphon, vq, tags, sq, fams, eng.VAULT_LO, eng.VAULT_HI, 30.0, "fusion", th, hc, ec, {"mode": "NONE"}, idle_f, ("S1", "S2", "S3"), (), allow_same_day_swap=False)
        m_vo = w3e.slice_7metrics(r_vr_orig, eng.VAULT_LO, eng.VAULT_HI)
        m_vc = w3e.slice_7metrics(r_vr_clean, eng.VAULT_LO, eng.VAULT_HI)
        vault_reset[nm] = {"vault_reset_orig": m_vo, "vault_reset_clean": m_vc}
        print(f"  [VAULT-Reset 2025-07-01 Flat] {nm:26s} | Reset_Orig={m_vo['mult']:.3f}x({m_vo['n']}t,mdd={m_vo['mdd_pct']}%) | Reset_Clean={m_vc['mult']:.3f}x({m_vc['n']}t,mdd={m_vc['mdd_pct']}%)")

    # Trace B2 vs C2 trade timeline divergence & slot-domino counterfactual
    print("\n  [Domino Chain Trace: B2 vs C2 (2021..2026)]")
    b2_set = {(r.entry_date, r.code): r for r in b2_tr_orig.itertuples(index=False)}
    c2_only = c2_tr_orig[~c2_tr_orig.apply(lambda r: (r["entry_date"], r["code"]) in b2_set, axis=1)]
    c2_set = {(r.entry_date, r.code): r for r in c2_tr_orig.itertuples(index=False)}
    b2_only = b2_tr_orig[~b2_tr_orig.apply(lambda r: (r["entry_date"], r["code"]) in c2_set, axis=1)]
    print(f"    Overlapping identical-entry trades: {len(c2_tr_orig) - len(c2_only)} / {len(c2_tr_orig)} in C2 vs {len(b2_tr_orig)} in B2")
    print(f"    C2-only trades count={len(c2_only)}, prod_mult={np.prod(1.0 + c2_only['ret'].to_numpy()):.3f}x")
    print(f"    B2-only trades count={len(b2_only)}, prod_mult={np.prod(1.0 + b2_only['ret'].to_numpy()):.3f}x")
    print("    Top 12 C2-only trades (would NOT exist without earlier exit/phase shift):")
    for r in c2_only.sort_values("ret", ascending=False).head(12).itertuples(index=False):
        print(f"      {r.entry_date} {r.strat} {r.code} {r.name:6s} -> {r.exit_date} ({r.ret_pct:+.2f}%) [{r.exit_reason}]")
    print("    Top 12 B2-only trades (missed by C2 due to phase shift):")
    for r in b2_only.sort_values("ret", ascending=False).head(12).itertuples(index=False):
        print(f"      {r.entry_date} {r.strat} {r.code} {r.name:6s} -> {r.exit_date} ({r.ret_pct:+.2f}%) [{r.exit_reason}]")

    # Also check B2 vs C1 overlap & C1-only trades
    c1_set = {(r.entry_date, r.code): r for r in c1_tr_orig.itertuples(index=False)}
    c1_only = c1_tr_orig[~c1_tr_orig.apply(lambda r: (r["entry_date"], r["code"]) in b2_set, axis=1)]
    b2_not_c1 = b2_tr_orig[~b2_tr_orig.apply(lambda r: (r["entry_date"], r["code"]) in c1_set, axis=1)]
    print(f"\n    [B2 vs C1] Overlapping={len(c1_tr_orig)-len(c1_only)}/{len(c1_tr_orig)} | C1-only={len(c1_only)} prod={np.prod(1.0+c1_only['ret'].to_numpy()):.3f}x | B2-only={len(b2_not_c1)} prod={np.prod(1.0+b2_not_c1['ret'].to_numpy()):.3f}x")
    for r in c1_only.sort_values("ret", ascending=False).head(8).itertuples(index=False):
        print(f"      C1-only: {r.entry_date} {r.strat} {r.code} {r.name:6s} -> {r.exit_date} ({r.ret_pct:+.2f}%) [{r.exit_reason}]")

    # Compare B2 vs C2 in VAULT specifically
    print("\n  [B2 vs C2 VAULT Trade Comparison (2025-07-01 .. 2026-12-02)]")
    print("  B2 VAULT trades:", [(r.entry_date, r.code, r.name, r.ret_pct) for r in b2_vlt.itertuples(index=False)])
    print("  C2 VAULT trades:", [(r.entry_date, r.code, r.name, r.ret_pct) for r in c2_vlt.itertuples(index=False)])

    # =================== DEATH GATE 5: STANDALONE UPGRADES AUDIT ===================
    print("\n================ [DEATH GATE 5] STANDALONE 4 UPGRADES ADVERSARIAL AUDIT ================")
    dg5_out = {}

    # 5.1 S3_W3B_YiziSecIn20 vs S3_2A_Base + 15-cell grid
    s3_grid = {}
    for mode_lbl, s3m in [("S3_2A_Base", "2A"), ("S3_No688_YiziTurn", "YIZI"), ("S3_W3B_YiziSecIn20", "W3B_SEC")]:
        cells = []
        tr0 = None
        for wm in (0.8, 1.0, 1.2):
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                vq, _ = r10.make_queues(hub, v3_dfs, df_eb, df_cm, "W3B", wm, off, 82.0, False, True, "S2_2B", s3m, need_swing=False)
                th = {**base_thrs, "S3": 118.0 + off}
                sim = run_strict_sim(hub, siphon, vq, tags, None, ("S3",), eng.IS_LO, eng.VAULT_HI, 30.0, "fusion", th, r10.HOLD_FX, {"mode": "FIXED"}, allow_same_day_swap=False)
                if wm == 1.0 and off == 0.0:
                    tr0 = sim["trades"]
                cells.append({
                    "wm": wm, "off": off,
                    "is": w3e.slice_7metrics(sim, eng.IS_LO, eng.IS_HI)["mult"],
                    "val": w3e.slice_7metrics(sim, eng.VAL_LO, eng.VAL_HI, True)["mult"],
                    "vault": w3e.slice_7metrics(sim, eng.VAULT_LO, eng.VAULT_HI)["mult"],
                    "full": w3e.slice_7metrics(sim, eng.IS_LO, eng.VAULT_HI)["mult"],
                    "ex3": w3e.slice_7metrics(sim, eng.IS_LO, eng.VAULT_HI)["ex3_mult"],
                })
        s3_grid[mode_lbl] = {
            "is_min15": min(c["is"] for c in cells), "val_min15": min(c["val"] for c in cells),
            "vlt_min15": min(c["vault"] for c in cells), "full_min15": min(c["full"] for c in cells),
            "full_med15": round(float(np.median([c["full"] for c in cells])), 4),
            "trades_center": tr0,
        }
        print(f"  [S3 {mode_lbl:20s}] full_min15={s3_grid[mode_lbl]['full_min15']:.2f}x med15={s3_grid[mode_lbl]['full_med15']:.2f}x | IS_min15={s3_grid[mode_lbl]['is_min15']:.2f}x VAL_min15={s3_grid[mode_lbl]['val_min15']:.2f}x VLT_min15={s3_grid[mode_lbl]['vlt_min15']:.2f}x")
    # Diff trades between S3_2A and S3_W3B_YiziSecIn20
    t_s3a = s3_grid["S3_2A_Base"]["trades_center"]
    t_s3b = s3_grid["S3_W3B_YiziSecIn20"]["trades_center"]
    set_3a = {(r.entry_date, r.code): r.ret_pct for r in t_s3a.itertuples(index=False)}
    set_3b = {(r.entry_date, r.code): r.ret_pct for r in t_s3b.itertuples(index=False)}
    print("    S3 diff (in W3B not 2A):", [(k, set_3b[k]) for k in sorted(set(set_3b) - set(set_3a))])
    print("    S3 diff (in 2A not W3B):", [(k, set_3a[k]) for k in sorted(set(set_3a) - set(set_3b))])
    dg5_out["S3"] = {k: {kk: vv for kk, vv in v.items() if kk != "trades_center"} for k, v in s3_grid.items()}

    # 5.2 S2_W3B_Lhasa20 vs S2_2B_Base + 15-cell grid + exact trade diff
    s2_grid = {}
    for s2k in ("S2_2B", "S2_W3B_Lhasa20"):
        cells = []; tr0 = None
        for wm in (0.8, 1.0, 1.2):
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                vq, _ = r10.make_queues(hub, v3_dfs, df_eb, df_cm, "W3B", wm, off, 82.0, False, True, s2k, "W3B_SEC", need_swing=False)
                th = {**base_thrs, "S2": 91.0 + off}
                sim = run_strict_sim(hub, siphon, vq, tags, None, ("S2",), eng.IS_LO, eng.VAULT_HI, 30.0, "fusion", th, r10.HOLD_FX, {"mode": "FIXED"}, allow_same_day_swap=False)
                if wm == 1.0 and off == 0.0:
                    tr0 = sim["trades"]
                cells.append({
                    "wm": wm, "off": off,
                    "is": w3e.slice_7metrics(sim, eng.IS_LO, eng.IS_HI)["mult"],
                    "val": w3e.slice_7metrics(sim, eng.VAL_LO, eng.VAL_HI, True)["mult"],
                    "vault": w3e.slice_7metrics(sim, eng.VAULT_LO, eng.VAULT_HI)["mult"],
                    "full": w3e.slice_7metrics(sim, eng.IS_LO, eng.VAULT_HI)["mult"],
                })
        s2_grid[s2k] = {
            "is_min15": min(c["is"] for c in cells), "val_min15": min(c["val"] for c in cells),
            "vlt_min15": min(c["vault"] for c in cells), "full_min15": min(c["full"] for c in cells),
            "full_med15": round(float(np.median([c["full"] for c in cells])), 4),
            "trades_center": tr0,
        }
        print(f"  [S2 {s2k:20s}] full_min15={s2_grid[s2k]['full_min15']:.2f}x med15={s2_grid[s2k]['full_med15']:.2f}x | IS_min15={s2_grid[s2k]['is_min15']:.2f}x VAL_min15={s2_grid[s2k]['val_min15']:.2f}x VLT_min15={s2_grid[s2k]['vlt_min15']:.2f}x")
    t_s2a = s2_grid["S2_2B"]["trades_center"]
    t_s2b = s2_grid["S2_W3B_Lhasa20"]["trades_center"]
    set_2a = {(r.entry_date, r.code): (r.name, r.ret_pct) for r in t_s2a.itertuples(index=False)}
    set_2b = {(r.entry_date, r.code): (r.name, r.ret_pct) for r in t_s2b.itertuples(index=False)}
    print("    S2 diff (in Lhasa20 not 2B):", [(k, set_2b[k]) for k in sorted(set(set_2b) - set(set_2a))])
    print("    S2 diff (in 2B not Lhasa20):", [(k, set_2a[k]) for k in sorted(set(set_2a) - set(set_2b))])
    dg5_out["S2"] = {k: {kk: vv for kk, vv in v.items() if kk != "trades_center"} for k, v in s2_grid.items()}

    # 5.3 S4 HoldSplit vs S4 Fx20
    vq_s4, _ = vq_cache[("W3B", 82.0)]
    sim_s4_fx = run_strict_sim(hub, siphon, vq_s4, tags, None, ("S4",), eng.IS_LO, eng.VAULT_HI, 30.0, "fusion", base_thrs, r10.HOLD_FX, {"mode": "FIXED"}, allow_same_day_swap=False)
    sim_s4_sp = run_strict_sim(hub, siphon, vq_s4, tags, None, ("S4",), eng.IS_LO, eng.VAULT_HI, 30.0, "fusion", base_thrs, r10.HOLD_SPLIT, {"mode": "FIXED"}, allow_same_day_swap=False)
    print("  [S4 HoldSplit vs Fx20] Trades diff:")
    for r_fx, r_sp in zip(sim_s4_fx["trades"].itertuples(index=False), sim_s4_sp["trades"].itertuples(index=False)):
        if r_fx.code != r_sp.code or abs(r_fx.ret_pct - r_sp.ret_pct) > 1e-6 or r_fx.hold_days != r_sp.hold_days:
            print(f"    Fx: {r_fx.entry_date} {r_fx.code} {r_fx.name} {r_fx.hold_days}d {r_fx.ret_pct:+.2f}% | Sp: {r_sp.entry_date} {r_sp.code} {r_sp.name} {r_sp.hold_days}d {r_sp.ret_pct:+.2f}%")
    if len(sim_s4_sp["trades"]) > len(sim_s4_fx["trades"]):
        print("    Extra S4 HoldSplit trades:", sim_s4_sp["trades"].iloc[len(sim_s4_fx["trades"]):][["entry_date", "code", "name", "hold_days", "ret_pct"]].to_dict("records"))

    # 5.4 CM20 Top90 OpenH7 vs Base82 OpenH7 (15-cell grid around 82 vs 90!)
    cm_grid = {}
    for cmt in (82.0, 90.0):
        cells = []
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            _, sq_c = r10.make_queues(hub, v3_dfs, df_eb, df_cm, "W3B", 1.0, off, cmt, False, True, "S2_2B", "W3B_SEC", need_swing=True)
            th = {**base_thrs, "CM20": cmt + off}
            sim = run_strict_sim(hub, siphon, {}, tags, sq_c, ("CM20",), eng.IS_LO, eng.VAULT_HI, 30.0, "coev", th, r10.HOLD_FX, {"mode": "FIXED"}, allow_same_day_swap=False)
            cells.append({
                "thr": cmt + off,
                "is": w3e.slice_7metrics(sim, eng.IS_LO, eng.IS_HI)["mult"],
                "val": w3e.slice_7metrics(sim, eng.VAL_LO, eng.VAL_HI, True)["mult"],
                "vault": w3e.slice_7metrics(sim, eng.VAULT_LO, eng.VAULT_HI)["mult"],
                "full": w3e.slice_7metrics(sim, eng.IS_LO, eng.VAULT_HI)["mult"],
            })
        cm_grid[f"CM20_thr{int(cmt)}"] = cells
        print(f"  [CM20 thr={int(cmt)} +-2] " + " | ".join(f"{c['thr']:.0f}:F={c['full']:.2f}/IS={c['is']:.2f}/VAL={c['val']:.2f}/VLT={c['vault']:.2f}" for c in cells))

    # Save structured JSON
    summary_out = {
        "dg1_same_day_swap": dg1_results,
        "dg1_clean_grid15": dg1_grid15,
        "dg2_paired_exit": {"C1": p_c1, "C2": p_c2, "C3": p_c3},
        "dg2_vault_reset": vault_reset,
        "dg2_siphon_harv_c2": siphon_harv_c2.to_dict("records"),
        "dg5_standalone": {**dg5_out, "cm20_thr_sweep": cm_grid},
    }
    (AUDIT_DIR / "dg1_dg2_dg5_results.json").write_text(json.dumps(summary_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DG1/DG2/DG5 Done] RSS={eng.rss_mb()} MB -> saved dg1_dg2_dg5_results.json")


if __name__ == "__main__":
    main()
