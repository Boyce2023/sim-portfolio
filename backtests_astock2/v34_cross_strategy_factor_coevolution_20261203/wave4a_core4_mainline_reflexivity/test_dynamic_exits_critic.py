#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""test_dynamic_exits_critic.py — IS+VAL Role 3 (Hold Mod) & Role 4 (Dynamic Exit) Calibration.

STRICT VAULT SEAL: R1-R9 evaluates ONLY IS (2021-01-04..2023-12-31) & VAL_EX924 (2024-01-01..2025-06-30).
Tests BOTH:
  1) Paired-entry locked-buy-point isolation (zero domino effect: exact same entry_date+code pairs)
  2) Full M3_clean (clean_no_yield, zero same-day 09:25 swap) portfolio impact via causal T->T+1 09:25 exit
Locks qualifying specs for Round 10 3-Gate Critic Audit (paired ratio >= 1.10, VAULT triggers >= 3, VAULT-Reset beat).
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W4_DIR = Path(__file__).resolve().parent
COEV_DIR = W4_DIR.parent
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3C_DIR = COEV_DIR / "wave3b_adversarial_critic"

for _p in (str(W4_DIR), str(W2B_DIR), str(W3_DIR), str(W3B_DIR), str(W3C_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import readout_s1_policy as rs1w  # noqa: E402
import readout_s2_rotation as rs2w  # noqa: E402
import readout_s3_mainwave as rs3w  # noqa: E402
import readout_s4_usmap as rs4w  # noqa: E402
import wave2b_engine as w2be  # noqa: E402
import w3b_engine as eng  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
from audit_dg1_dg2_dg5 import run_strict_sim  # noqa: E402
from step1_decomposition_atlas import eval_paired_role3_or_role4, query_daily_t2_state  # noqa: E402


def eval_exit_rule_strict(strat: str, hd: int, bh: int, cr: float, peak_h: float, st: dict[str, float] | None, mode: str) -> tuple[bool, str]:
    """Causal <=T evening / T+1 09:25 open exit evaluation."""
    if mode == "FIXED":
        return (hd >= bh), f"TIME_EXIT_{bh}D"

    if mode == "S1_ADAPT_15_35":
        if strat != "S1":
            return (hd >= bh), f"TIME_EXIT_{bh}D"
        # Default 15d; extend up to 35d ONLY if genuine Q1/Q2 + Spiral>=1.5 + strong profit >15% + NoBrk
        if hd < 10:
            return False, ""
        if hd >= 35:
            return True, "S1_MAX_35D"
        if st is not None and st["brk"] > 0.5 and cr > 0.0:
            return True, "S1_SPIRAL_BRK"
        if hd >= 15:
            if st is not None and st["qc"] in (1.0, 2.0) and st["spiral"] >= 1.5 and st["brk"] < 0.5 and cr > 0.15:
                return False, ""
            return True, "S1_ADAPT_15D"
        return False, ""

    if mode == "R4_STALL_Q3Q4_BRK":
        if hd >= bh:
            return True, f"TIME_EXIT_{bh}D"
        if hd >= 3 and cr < 0.02 and st is not None and (st["qc"] in (3.0, 4.0) or st["brk"] > 0.5):
            return True, "W4A_STALL_Q3Q4_BRK"
        return False, ""

    if mode == "R4_GIVEBACK_BRK":
        if hd >= bh:
            return True, f"TIME_EXIT_{bh}D"
        if hd >= 4 and peak_h >= 0.08 and cr < peak_h - 0.06 and st is not None and (st["brk"] > 0.5 or st["deg_q1_q34"] > 0.5 or st["qc"] == 4.0):
            return True, "W4A_GIVEBACK_BRK"
        return False, ""

    if mode == "R4_STRICT_DEGRADE":
        if hd >= bh:
            return True, f"TIME_EXIT_{bh}D"
        if hd >= 3 and st is not None and (st["deg_q1_q34"] > 0.5 or (st["brk"] > 0.5 and cr < 0.05)):
            return True, "W4A_STRICT_DEGRADE"
        return False, ""

    if mode == "R3_S4_HOLDMOD":
        eff_h = bh
        if strat == "S4" and st is not None:
            if st["qc"] in (1.0, 2.0) and st["spiral"] >= 1.5 and st["brk"] < 0.5 and cr > 0.03:
                eff_h = bh + 3
            elif st["qc"] in (3.0, 4.0) or st["brk"] > 0.5:
                eff_h = max(12, bh - 3)
        return (hd >= eff_h), f"R3_S4_HM_{eff_h}D"

    if mode == "R3_ALL_HOLDMOD":
        eff_h = bh
        if st is not None:
            if strat in ("S2", "S3"):
                if st["qc"] in (1.0, 2.0) and st["spiral"] >= 1.5 and st["brk"] < 0.5 and cr > 0.04:
                    eff_h = bh + 2
                elif (st["qc"] == 4.0 or st["brk"] > 0.5) and cr < 0.02:
                    eff_h = max(4, bh - 2)
            elif strat == "S4":
                if st["qc"] in (1.0, 2.0) and st["spiral"] >= 1.5 and st["brk"] < 0.5 and cr > 0.03:
                    eff_h = bh + 3
                elif st["qc"] in (3.0, 4.0) or st["brk"] > 0.5:
                    eff_h = max(12, bh - 3)
        return (hd >= eff_h), f"R3_ALL_HM_{eff_h}D"

    return (hd >= bh), f"TIME_EXIT_{bh}D"


def run_m3_with_table2_exit(
    hub: dict[str, Any],
    siphon: dict[str, Any],
    v3_sigs: dict[str, dict[int, list[dict[str, Any]]]],
    v3_tags: dict[tuple[int, int], bool],
    slim_ctx: dict[str, Any],
    start_date: str,
    end_date: str,
    v3_thrs: dict[str, float],
    base_holds: dict[str, int],
    exit_mode: str,
    rt_bps: float = 30.0,
    yield_s4_to: tuple[str, ...] = (),
    allow_same_day_swap: bool = False,
) -> dict[str, Any]:
    """Run clean_no_yield / orig_yield_r2 M3 with causal Table 2 exit evaluation at <=T close -> T+1 09:25."""
    dates = hub["dates"]
    codes = hub["codes"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = w3e.calc_fee_rates(rt_bps, fee_mode="fusion")

    cash = 1.0
    pos: dict[str, Any] | None = None
    last_exit_t = -999
    last_s1_sig = -999
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    owner_vec = np.empty(T_w, dtype=object)
    owner_vec[:] = "CASH"
    trades: list[dict[str, Any]] = []
    prio_rk = {"S1": 0, "S3": -1, "S2": -2, "S4": -3}

    def _try_v3(t: int, fam: str) -> tuple | None:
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

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        if wt == 0:
            prev_eq = 1.0

        # Yield S4 to S1/S2/S3 (if orig_yield_r2)
        if pos is not None and t > pos["ent_t"] and not pos["pending"] and pos["strat"] == "S4" and yield_s4_to:
            yp = {f: _try_v3(t, f) for f in yield_s4_to}
            yp = {k: v for k, v in yp.items() if v is not None}
            if yp and t < i1:
                wf = max(yp.keys(), key=lambda f: prio_rk[f])
                pos["pending"] = True
                pos["reason"] = f"YIELD_R2_TO_{wf}"

        # Execute pending 09:25 sell
        if pos is not None and pos["pending"]:
            m = pos["m"]
            if hub["ht"][t, m] and hub["sellable_open_v3"][t, m] and np.isfinite(hub["ao"][t, m]) and hub["ao"][t, m] > 0:
                ex_px = float(hub["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                net_r = proc / pos["cb"] - 1.0
                trades.append({
                    "strat": pos["strat"], "ticker": str(hub["tickers"][m]), "code": str(codes[m]),
                    "name": pos["name"], "sw2": pos["sw2"],
                    "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]), "entry_hhmm": 925,
                    "exit_date": str(dates[t]), "exit_hhmm": 925,
                    "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(t),
                    "hold_days": int(t - pos["ent_t"]), "score": float(pos["sc"]), "pick_rank": int(pos["rank"]),
                    "open_gap_pct": float(pos["gap"]), "entry_adj_px": float(pos["px_in"]), "exit_adj_px": float(ex_px),
                    "ret": float(net_r), "ret_pct": round(net_r * 100.0, 2),
                    "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
                    "exit_reason": pos["reason"],
                })
                cash = proc
                pos = None
                last_exit_t = t

        # Entry at 09:25 (same-day swap ONLY when yield_s4_to + allow_same_day_swap=True)
        can_enter = (pos is None) and (t < i1) and ((t - last_exit_t >= 1) or allow_same_day_swap)
        if can_enter:
            cands_m = {}
            for f in ("S1", "S2", "S3", "S4"):
                v = _try_v3(t, f)
                if v is not None:
                    cands_m[f] = v
            if cands_m:
                wf = max(cands_m.keys(), key=lambda f: prio_rk[f])
                c, px_e, gap_v, rk_i, ts, _ = cands_m[wf]
                if wf == "S1":
                    last_s1_sig = ts
                m = c["m"]
                sh = (cash / (1.0 + c_buy)) / px_e
                pos = {
                    "strat": wf, "m": m, "sig_t": ts, "ent_t": t, "px_in": px_e,
                    "cb": cash, "sh": sh, "last_ac": px_e, "peak_h": 0.0,
                    "pending": False, "reason": "", "sc": float(c["score"]),
                    "rank": int(rk_i), "gap": float(gap_v),
                    "name": c["name"], "sw2": c["sw2"], "H_base": int(base_holds[wf]),
                }
                cash = 0.0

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
                hd = t - pos["ent_t"] + 1
                cr = cur_ac / pos["px_in"] - 1.0
                st = query_daily_t2_state(slim_ctx, str(dates[t]), str(codes[m])[:6]) if exit_mode != "FIXED" else None
                trig, rsn = eval_exit_rule_strict(pos["strat"], hd, pos["H_base"], cr, pos["peak_h"], st, exit_mode)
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
        net_r = proc / pos["cb"] - 1.0
        trades.append({
            "strat": pos["strat"], "ticker": str(hub["tickers"][m]), "code": str(codes[m]),
            "name": pos["name"], "sw2": pos["sw2"],
            "signal_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]), "entry_hhmm": 925,
            "exit_date": str(dates[i1]), "exit_hhmm": 1500,
            "sig_t": int(pos["sig_t"]), "ent_t": int(pos["ent_t"]), "ex_t": int(i1),
            "hold_days": int(i1 - pos["ent_t"]), "score": float(pos["sc"]), "pick_rank": int(pos["rank"]),
            "open_gap_pct": float(pos["gap"]), "entry_adj_px": float(pos["px_in"]), "exit_adj_px": float(ex_px),
            "ret": float(net_r), "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(pos["peak_h"]) * 100.0, 2),
            "exit_reason": "HOLDING_OPEN_EOD",
        })

    return {
        "dates": dates_w,
        "daily_ret": pret,
        "held_frac": held_vec,
        "owner": owner_vec,
        "trades": pd.DataFrame(trades),
        "c300": hub["c300_c"][i0 : i1 + 1],
    }


def main() -> None:
    t0 = time.time()
    cache_dir = W4_DIR / "_cache"
    with open(cache_dir / "w4a_slim_t2_20250630.pkl", "rb") as f:
        slim_ctx = pickle.load(f)
    dfs = {f: pd.read_parquet(cache_dir / f"w4a_iv_{f.lower()}.parquet") for f in ("S1", "S2", "S3", "S4")}
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    tags = eng.load_mapped_tags(hub, dfs)

    # Use locked W4A scores for S1(H15), S2(2B), S3(W2A_R8_LB_AntiChokePure), S4(2B)
    sp1 = rs1w.get_locked_spec("h15")
    sp2 = rs2w.get_locked_spec("B")
    sp3 = rs3w.get_locked_spec("B")
    sp4 = rs4w.get_locked_spec()
    for fam, mod, sp in [("S1", rs1w, sp1), ("S2", rs2w, sp2), ("S3", rs3w, sp3), ("S4", rs4w, sp4)]:
        dfs[fam]["sc_w4a"] = mod.apply_readout(dfs[fam], sp, 1.0)
    thrs = {"S1": float(sp1["thr"]), "S2": float(sp2["thr"]), "S3": float(sp3["thr"]), "S4": float(sp4["thr"])}
    q_map = {f: w2be.build_fam_queue(dfs[f], f, hub, "sc_w4a", thrs[f], end_cutoff="2025-06-30") for f in ("S1", "S2", "S3", "S4")}
    holds = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}

    modes = ["FIXED", "S1_ADAPT_15_35", "R4_STALL_Q3Q4_BRK", "R4_GIVEBACK_BRK", "R4_STRICT_DEGRADE", "R3_S4_HOLDMOD", "R3_ALL_HOLDMOD"]
    base_res = run_m3_with_table2_exit(hub, siphon, q_map, tags, slim_ctx, "2021-01-04", "2025-06-30", thrs, holds, "FIXED")
    ref_res = run_strict_sim(hub, siphon, q_map, tags, None, ("S1", "S2", "S3", "S4"), "2021-01-04", "2025-06-30", 30.0, "fusion", thrs, {"mode": "FIXED", "holds": holds}, {"mode": "FIXED"}, yield_s4_to=(), allow_same_day_swap=False)
    diff_fixed = float(np.max(np.abs(base_res["daily_ret"] - ref_res["daily_ret"])))
    print(f"[Parity Check FIXED vs run_strict_sim] max_daily_ret_diff = {diff_fixed:.2e}")
    assert diff_fixed < 1e-12, f"Simulator mismatch: {diff_fixed}"
    base_tr = base_res["trades"]

    out = {}
    print("=== STEP 3: PAIRED LOCKED ISOLATION + FULL M3 EXIT/HOLD ABLATION (IS+VAL STRICT LOCKED) ===")
    for md in modes:
        # 1) M3 clean_no_yield with causal T->T+1 exit
        res = run_m3_with_table2_exit(hub, siphon, q_map, tags, slim_ctx, "2021-01-04", "2025-06-30", thrs, holds, md)
        mi = w3e.slice_7metrics(res, "2021-01-04", "2023-12-31")
        mv = w3e.slice_7metrics(res, "2024-01-01", "2025-06-30", exclude_924=True)
        miv = w3e.slice_7metrics(res, "2021-01-04", "2025-06-30", exclude_924=False)
        n_trig = int((~res["trades"]["exit_reason"].str.startswith("TIME_EXIT")).sum()) if not res["trades"].empty else 0

        # 2) Paired-entry zero-domino isolation on exact base_tr trades (IS & VAL)
        d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
        ao, ac = hub["ao"], hub["ac_ff"]
        c_buy, c_sell = w3e.calc_fee_rates(30.0, fee_mode="fusion")
        b_is, n_is, b_va, n_va, chg_iv = [], [], [], [], 0
        for row in base_tr.itertuples(index=False):
            ent_t = d2i.get(str(row.entry_date), -1)
            m = t2m.get(str(row.ticker), -1)
            if ent_t < 0 or m < 0:
                continue
            bh = int(row.hold_days)
            px_in = float(ao[ent_t, m])
            if not np.isfinite(px_in) or px_in <= 0:
                continue
            ex_t_b = min(ent_t + bh, T - 1)
            while ex_t_b < T - 1 and not (hub["ht"][ex_t_b, m] and hub["sellable_open_v3"][ex_t_b, m]):
                ex_t_b += 1
            br = (float(ao[ex_t_b, m]) * (1 - c_sell)) / (px_in * (1 + c_buy)) - 1.0

            ex_t_n = ex_t_b
            pk_h = 0.0
            for t_d in range(ent_t, min(ent_t + max(bh + 5, 36), T - 1)):
                hd = t_d - ent_t + 1
                ca = float(ac[t_d, m]) if np.isfinite(ac[t_d, m]) else px_in
                ah = float(hub["ah"][t_d, m]) if np.isfinite(hub["ah"][t_d, m]) else ca
                pk_h = max(pk_h, ah / px_in - 1.0)
                st = query_daily_t2_state(slim_ctx, str(hub["dates"][t_d]), str(row.code)[:6]) if md != "FIXED" else None
                trig, _ = eval_exit_rule_strict(str(row.strat), hd, holds[str(row.strat)], ca / px_in - 1.0, pk_h, st, md)
                if trig:
                    tx = t_d + 1
                    while tx < T - 1 and not (hub["ht"][tx, m] and hub["sellable_open_v3"][tx, m]):
                        tx += 1
                    ex_t_n = tx
                    break
            nr = (float(ao[ex_t_n, m]) * (1 - c_sell)) / (px_in * (1 + c_buy)) - 1.0
            if ex_t_n != ex_t_b:
                chg_iv += 1
            if str(row.entry_date) <= "2023-12-31":
                b_is.append(br); n_is.append(nr)
            else:
                b_va.append(br); n_va.append(nr)

        p_is_r = float(np.prod(1 + np.array(n_is)) / max(np.prod(1 + np.array(b_is)), 1e-6)) if b_is else 1.0
        p_va_r = float(np.prod(1 + np.array(n_va)) / max(np.prod(1 + np.array(b_va)), 1e-6)) if b_va else 1.0
        p_comb = round(p_is_r * p_va_r, 4)

        out[md] = {
            "m3_is": mi["mult"], "m3_vx": mv["mult"], "m3_iv": miv["mult"], "n_trig_m3": n_trig,
            "paired_is_ratio": round(p_is_r, 4), "paired_val_ratio": round(p_va_r, 4),
            "paired_comb_ratio": p_comb, "paired_chg": chg_iv,
            "iv_pass_candidate": bool(md == "FIXED" or (p_is_r >= 1.00 and p_va_r >= 1.00 and p_comb >= 1.08)),
        }
        print(f"  {md:20s} | M3: IS={mi['mult']:.2f} VALex={mv['mult']:.2f} IV={miv['mult']:.2f} (trig={n_trig:2d}) | Paired: IS={p_is_r:.3f}x VAL={p_va_r:.3f}x Comb={p_comb:.3f}x (chg={chg_iv})")

    with open(cache_dir / "r1_r9_exits_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Exits Done] Peak RSS={eng.rss_mb()} MB in {time.time()-t0:.1f}s")
    assert eng.rss_mb() < 1800.0


if __name__ == "__main__":
    main()
