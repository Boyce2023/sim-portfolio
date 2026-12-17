#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""task2_3_buy_ladder_and_strategies.py — Re-test OPEN_DIRECT pre-bury ladder, ask1/2/5 live sweep, adverse selection, per-strategy breakdown, BREAKOUT & TAIL_DIRECT."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_s61_loader as cl  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact 3s Orderbook Simulator (5-level ask1..ask5 sweep for 23.4w & 50w)
# ---------------------------------------------------------------------------
def _sweep_ask_book(row: Any, limit_px: float, target_cash: float, has_5lvl: bool = True) -> tuple[int, float, float]:
    """Sweep ask1..ask5 (in lots*100 shares) up to limit_px and target_cash.
    Returns (filled_shares, total_cost, vwap).
    """
    levels = 5 if has_5lvl else 1
    rem_cash = float(target_cash)
    tot_sh = 0
    tot_amt = 0.0
    for lv in range(1, levels + 1):
        ap = float(getattr(row, f"ask{lv}", 0.0) or 0.0)
        av_lots = float(getattr(row, f"askv{lv}", 0.0) or 0.0)
        if ap <= 0.0 or av_lots <= 0.0 or ap > limit_px + 1e-9:
            break
        avail_sh = int(av_lots * 100)
        max_afford = int(rem_cash // (ap * 100.0)) * 100
        take_sh = min(avail_sh, max_afford)
        if take_sh <= 0:
            break
        tot_sh += take_sh
        cost = take_sh * ap
        tot_amt += cost
        rem_cash -= cost
        if rem_cash < ap * 100.0:
            break
    vwap = (tot_amt / tot_sh) if tot_sh > 0 else np.nan
    return tot_sh, tot_amt, vwap


def sim_3s_open_direct(
    gtk: pd.DataFrame,
    op: float,
    zt: float,
    mode: str,
    pre_pct: float | None,
    chase_cap_pct: float | None,
    live_ask_level: int = 5,
    start_hms: str = "093000",
    target_cash: float = 234000.0,
    has_5lvl: bool = True,
) -> dict[str, Any]:
    """Simulate OPEN_DIRECT on 3s ticks with 5-level orderbook sweep, 2% cage, and 3s cancel-thaw delay.

    mode:
      - 'prebury': 09:26 pre-bury at pre_pct, 09:30:00 InsA cage check, 09:30:03 InsB cancel (+3s thaw -> 09:30:06).
      - 'live_ask': no pre-bury; enter at start_hms (e.g. 093003) using ask{live_ask_level} capped by 2% cage & chase_cap_pct.
    """
    if np.isfinite(zt) and op >= zt - 0.005:
        return {"filled": False, "px": np.nan, "fill_frac": 0.0, "ins_a": False, "ins_b": False, "how": "yizi_open"}

    cont = gtk[gtk["hhmmss_ms"] >= "093000"].reset_index(drop=True)
    if cont.empty:
        return {"filled": False, "px": np.nan, "fill_frac": 0.0, "ins_a": False, "ins_b": False, "how": "no_ticks"}

    max_ok = zt if (chase_cap_pct is not None and chase_cap_pct >= 99.0) else (
        cl.round2(op * (1.0 + (chase_cap_pct if chase_cap_pct is not None else pre_pct) / 100.0))
    )
    if np.isfinite(zt) and zt > 0:
        max_ok = min(max_ok, zt)

    def _hms_sec(hms_s: str) -> int:
        s = str(hms_s)[:6]
        return int(s[:2]) * 3600 + int(s[2:4]) * 60 + int(s[4:6])

    tot_sh = 0
    tot_amt = 0.0
    rem_cash = float(target_cash)
    ins_a = False
    ins_b = False

    if mode == "prebury":
        pre_px = cl.calc_pre_bury_px(op, zt, float(pre_pct), floor_006=True)
        tk0 = cont.iloc[0]
        a0 = float(tk0["ask1"])
        start_idx = 0
        lim_px = pre_px

        # 09:30:00 InsA cage check
        if a0 > 0 and cl.is_ins_a_reject(pre_px, a0):
            ins_a = True
            t0_s = _hms_sec(tk0["hhmmss_ms"])
            for i in range(1, len(cont)):
                if _hms_sec(cont.loc[i, "hhmmss_ms"]) - t0_s >= 3:
                    start_idx = i
                    r_re = cont.iloc[i]
                    a_re = float(r_re["ask1"])
                    cage_re = cl.calc_cage_buy_px(a_re if a_re > 0 else float(r_re["last"]), zt, safe_mode=True)
                    lim_px = min(max_ok, cage_re)
                    break
        else:
            # Immediate 09:30:00 sweep against pre_px
            sh0, amt0, _ = _sweep_ask_book(tk0, pre_px, rem_cash, has_5lvl=has_5lvl)
            if sh0 > 0:
                tot_sh += sh0
                tot_amt += amt0
                rem_cash -= amt0
                if rem_cash < max(100.0 * pre_px, 2000.0):
                    return {"filled": True, "px": tot_amt / tot_sh, "fill_frac": 1.0,
                            "ins_a": False, "ins_b": False, "how": "pre_093000"}
            start_idx = 1

        # Walk ticks from start_idx onward; at >= 09:30:03 check InsB if not filled
        thaw_until_s = -1
        for i in range(start_idx, len(cont)):
            row = cont.iloc[i]
            hms = str(row["hhmmss_ms"])[:6]
            sec = _hms_sec(hms)
            if sec < thaw_until_s:
                continue
            a1 = float(row["ask1"])
            lp = float(row["last"])
            eff_a = a1 if a1 > 0 else lp
            if (chase_cap_pct is not None) and (not ins_b) and (not ins_a) and hms >= "093003":
                if max_ok > pre_px and eff_a > pre_px + 0.005 and eff_a <= max_ok + 1e-9:
                    ins_b = True
                    # 09:30:03 cancel + >=3s thaw -> re-order at sec + 3
                    thaw_until_s = sec + 3
                    continue
            if ins_b and sec >= thaw_until_s:
                # Re-order capped by min(2% safe cage, max_ok)
                cage_b = cl.calc_cage_buy_px(eff_a, zt, safe_mode=True)
                lim_px = min(max_ok, cage_b)
            sh_i, amt_i, _ = _sweep_ask_book(row, lim_px, rem_cash, has_5lvl=has_5lvl)
            if sh_i > 0:
                tot_sh += sh_i
                tot_amt += amt_i
                rem_cash -= amt_i
                if rem_cash < max(100.0 * lim_px, 2000.0):
                    return {"filled": True, "px": tot_amt / tot_sh, "fill_frac": round(tot_amt / target_cash, 3),
                            "ins_a": ins_a, "ins_b": ins_b, "how": "insB_fill" if ins_b else ("insA_fill" if ins_a else "pre_pull")}
        if tot_sh > 0:
            return {"filled": True, "px": tot_amt / tot_sh, "fill_frac": round(tot_amt / target_cash, 3),
                    "ins_a": ins_a, "ins_b": ins_b, "how": "partial_fill"}
        return {"filled": False, "px": np.nan, "fill_frac": 0.0, "ins_a": ins_a, "ins_b": ins_b, "how": "miss_0930_15m"}

    else:
        # live_ask at start_hms using ask{live_ask_level} capped by 2% cage & max_ok
        sub = cont[cont["hhmmss_ms"] >= start_hms].reset_index(drop=True)
        if sub.empty:
            return {"filled": False, "px": np.nan, "fill_frac": 0.0, "ins_a": False, "ins_b": False, "how": "no_start_tick"}
        r0 = sub.iloc[0]
        a1_0 = float(r0["ask1"])
        lp_0 = float(r0["last"])
        # If ZT sealed at start_hms (ask1==0 and last>=zt), cannot sweep; wait for open
        lv_col = f"ask{live_ask_level}" if (has_5lvl and f"ask{live_ask_level}" in sub.columns) else "ask1"
        target_ask = float(r0[lv_col]) if float(r0[lv_col]) > 0 else (a1_0 if a1_0 > 0 else lp_0)
        cage_0 = cl.calc_cage_buy_px(a1_0 if a1_0 > 0 else lp_0, zt, safe_mode=False)
        lim_px = min(max_ok, cage_0, target_ask)
        if a1_0 <= 0 and np.isfinite(zt) and lp_0 >= zt - 0.005:
            lim_px = min(max_ok, zt)

        sh0, amt0, _ = _sweep_ask_book(r0, lim_px, rem_cash, has_5lvl=has_5lvl)
        if sh0 > 0:
            tot_sh += sh0
            tot_amt += amt0
            rem_cash -= amt0
            if rem_cash < max(100.0 * lim_px, 2000.0):
                return {"filled": True, "px": tot_amt / tot_sh, "fill_frac": 1.0,
                        "ins_a": False, "ins_b": False, "how": f"live_ask{live_ask_level}"}

        # If not fully filled (e.g. ask1 depth insufficient or ask1 > lim_px), simulate optional 1-time chase after 3s if chase_cap_pct allows
        if chase_cap_pct is not None and len(sub) > 1:
            t0_s = _hms_sec(r0["hhmmss_ms"])
            for i in range(1, len(sub)):
                ri = sub.iloc[i]
                sec_i = _hms_sec(ri["hhmmss_ms"])
                a1_i = float(ri["ask1"])
                lp_i = float(ri["last"])
                if sec_i - t0_s >= 3 and (not ins_b) and a1_i > lim_px + 0.005 and a1_i <= max_ok + 1e-9:
                    ins_b = True
                    # 3s cancel + thaw -> re-order at sec_i + 3
                    thaw_s = sec_i + 3
                    for j in range(i + 1, len(sub)):
                        rj = sub.iloc[j]
                        if _hms_sec(rj["hhmmss_ms"]) >= thaw_s:
                            a1_j = float(rj["ask1"])
                            lp_j = float(rj["last"])
                            lim_px = min(max_ok, cl.calc_cage_buy_px(a1_j if a1_j > 0 else lp_j, zt, safe_mode=True))
                            break
                sh_i, amt_i, _ = _sweep_ask_book(ri, lim_px, rem_cash, has_5lvl=has_5lvl)
                if sh_i > 0:
                    tot_sh += sh_i
                    tot_amt += amt_i
                    rem_cash -= amt_i
                    if rem_cash < max(100.0 * lim_px, 2000.0):
                        return {"filled": True, "px": tot_amt / tot_sh, "fill_frac": round(tot_amt / target_cash, 3),
                                "ins_a": False, "ins_b": ins_b, "how": "live_chase_or_pull"}
        if tot_sh > 0:
            return {"filled": True, "px": tot_amt / tot_sh, "fill_frac": round(tot_amt / target_cash, 3),
                    "ins_a": False, "ins_b": ins_b, "how": "live_partial"}
        return {"filled": False, "px": np.nan, "fill_frac": 0.0, "ins_a": False, "ins_b": ins_b, "how": "live_miss"}


# ---------------------------------------------------------------------------
# 2. 1m & 5m Simulators for OPEN_DIRECT Ladder
# ---------------------------------------------------------------------------
def sim_1m_open_direct(
    m: dict[str, Any],
    op: float,
    zt: float,
    mode: str,
    pre_pct: float | None,
    chase_cap_pct: float | None,
    spread_bps: float = 38.6,
) -> dict[str, Any]:
    """Simulate OPEN_DIRECT on 1m bars with 2% cage & 3s InsB cancel-thaw delay."""
    if np.isfinite(zt) and op >= zt - 0.005:
        return {"filled": False, "px": np.nan, "ins_a": False, "ins_b": False, "how": "yizi_open"}
    b1 = m["by_hhmm"].get(931)
    if b1 is None:
        return {"filled": False, "px": np.nan, "ins_a": False, "ins_b": False, "how": "no_931"}
    o1, h1, l1, c1 = float(b1.open), float(b1.high), float(b1.low), float(b1.close)
    ask_o1 = cl.round2(o1 * (1.0 + spread_bps / 1e4))
    if np.isfinite(zt) and zt > 0:
        ask_o1 = min(ask_o1, zt)

    max_ok = zt if (chase_cap_pct is not None and chase_cap_pct >= 99.0) else (
        cl.round2(op * (1.0 + (chase_cap_pct if chase_cap_pct is not None else pre_pct) / 100.0))
    )
    if np.isfinite(zt) and zt > 0:
        max_ok = min(max_ok, zt)

    ins_a, ins_b = False, False
    if mode == "prebury":
        pre_px = cl.calc_pre_bury_px(op, zt, float(pre_pct), floor_006=True)
        lim_px = pre_px
        ins_a = cl.is_ins_a_reject(pre_px, ask_o1)
        if ins_a:
            re_px = min(max_ok, cl.calc_cage_buy_px(ask_o1, zt, safe_mode=True))
            if l1 <= re_px + 1e-9 and not (np.isfinite(zt) and c1 >= zt - 0.005 and l1 >= zt - 0.005):
                return {"filled": True, "px": min(re_px, max(ask_o1, l1)), "ins_a": True, "ins_b": False, "how": "insA_re"}
            lim_px = re_px
        elif ask_o1 <= pre_px + 1e-9 and not (np.isfinite(zt) and o1 >= zt - 0.005):
            return {"filled": True, "px": ask_o1, "ins_a": False, "ins_b": False, "how": "pre_0930"}
        elif chase_cap_pct is not None and max_ok > pre_px and ask_o1 <= max_ok + 1e-9:
            ins_b = True
            # 09:30:03 cancel + 3s thaw -> effective price moves ~35% into bar1 close
            est_5s = cl.round2(ask_o1 + 0.35 * (c1 - ask_o1))
            if est_5s <= max_ok + 1e-9 and not (np.isfinite(zt) and est_5s >= zt - 0.005 and c1 >= zt - 0.005):
                fill_px = min(max_ok, cl.calc_cage_buy_px(est_5s, zt, safe_mode=True), est_5s)
                return {"filled": True, "px": fill_px, "ins_a": False, "ins_b": True, "how": "insB_fill"}
            lim_px = max_ok
    else:
        # live_093003 without pre-bury: enter ~3s into bar1
        est_3s = cl.round2(ask_o1 + 0.20 * (c1 - ask_o1))
        if np.isfinite(zt) and zt > 0:
            est_3s = min(est_3s, zt)
        lim_px = min(max_ok, cl.calc_cage_buy_px(est_3s, zt, safe_mode=True))
        if est_3s <= max_ok + 1e-9 and not (np.isfinite(zt) and est_3s >= zt - 0.005 and c1 >= zt - 0.005):
            return {"filled": True, "px": est_3s, "ins_a": False, "ins_b": False, "how": "live_093003"}

    if l1 <= lim_px + 1e-9 and not (np.isfinite(zt) and l1 >= zt - 0.005):
        return {"filled": True, "px": min(lim_px, o1) if o1 <= lim_px else lim_px, "ins_a": ins_a, "ins_b": ins_b, "how": "m1_pull"}
    for i, hh in enumerate(m["hhmm"]):
        if hh > 931 and m["low"][i] <= lim_px + 1e-9:
            if not (np.isfinite(zt) and m["low"][i] >= zt - 0.005):
                return {"filled": True, "px": lim_px, "ins_a": ins_a, "ins_b": ins_b, "how": "later_pull"}
    return {"filled": False, "px": np.nan, "ins_a": ins_a, "ins_b": ins_b, "how": "unfilled"}


def sim_5m_open_direct(
    b5: dict[int, tuple[float, float, float, float]],
    op: float,
    zt: float,
    mode: str,
    pre_pct: float | None,
    chase_cap_pct: float | None,
    spread_bps: float = 38.6,
) -> dict[str, Any]:
    """Simulate OPEN_DIRECT on 5m bars avoiding the b1_open==daily_open trap."""
    if np.isfinite(zt) and op >= zt - 0.005:
        return {"filled": False, "px": np.nan, "how": "yizi_open"}
    if 935 not in b5:
        return {"filled": False, "px": np.nan, "how": "no_935"}
    b1_o, b1_h, b1_l, b1_c = b5[935]
    post_lows = [v[2] for hh, v in b5.items() if hh > 935]
    post_low = min(post_lows) if post_lows else np.nan
    b1_zt_sealed = bool(np.isfinite(zt) and b1_l >= zt - 0.005 and b1_c >= zt - 0.005)

    max_ok = zt if (chase_cap_pct is not None and chase_cap_pct >= 99.0) else (
        cl.round2(op * (1.0 + (chase_cap_pct if chase_cap_pct is not None else pre_pct) / 100.0))
    )
    if np.isfinite(zt) and zt > 0:
        max_ok = min(max_ok, zt)

    ask_est = cl.round2(op * (1.0 + spread_bps / 1e4))
    if np.isfinite(zt) and zt > 0:
        ask_est = min(ask_est, zt)

    if mode == "prebury":
        pre_px = cl.calc_pre_bury_px(op, zt, float(pre_pct), floor_006=True)
        # Strict causal rule for pre_0.0: require bar1 strict dip < op - 0.005 or post_low <= op + 0.005
        if pre_pct == 0.0:
            if (b1_l < op - 0.005 or (np.isfinite(post_low) and post_low <= op + 0.005)) and not b1_zt_sealed:
                return {"filled": True, "px": pre_px, "how": "pre0_dip_fill"}
            lim_px = max_ok
        else:
            if ask_est <= pre_px + 1e-9 and not b1_zt_sealed:
                return {"filled": True, "px": ask_est, "how": "pre_open_fill"}
            if b1_l <= pre_px + 1e-9 and not b1_zt_sealed:
                return {"filled": True, "px": pre_px, "how": "pre_b1_pull"}
            lim_px = max_ok
    else:
        # live_093003 without pre-bury: price moves ~15% toward b1_c by 09:30:03
        est_3s = cl.round2(ask_est + 0.15 * (b1_c - ask_est))
        if np.isfinite(zt) and zt > 0:
            est_3s = min(est_3s, zt)
        if est_3s <= max_ok + 1e-9 and not (np.isfinite(zt) and est_3s >= zt - 0.005 and b1_c >= zt - 0.005):
            return {"filled": True, "px": est_3s, "how": "live_3s_fill"}
        lim_px = max_ok

    # Chase / pullback check
    if chase_cap_pct is not None and max_ok > (cl.calc_pre_bury_px(op, zt, float(pre_pct or 0.0)) if mode == "prebury" else -1):
        if b1_l <= lim_px + 1e-9 and not b1_zt_sealed:
            px_f = min(lim_px, max(ask_est, b1_c)) if b1_c <= lim_px else lim_px
            return {"filled": True, "px": px_f, "how": "b1_chase_fill"}
        if np.isfinite(post_low) and post_low <= lim_px + 1e-9:
            return {"filled": True, "px": lim_px, "how": "post_pull_fill"}
    elif np.isfinite(post_low) and post_low <= lim_px + 1e-9:
        return {"filled": True, "px": lim_px, "how": "post_pull_fill"}
    return {"filled": False, "px": np.nan, "how": "unfilled"}


# ---------------------------------------------------------------------------
# 3. Evaluation Drivers
# ---------------------------------------------------------------------------
def _build_eval_rows(df: pd.DataFrame, dmap: dict) -> list[dict[str, Any]]:
    rows = []
    for r in df.itertuples(index=False):
        k = (r.c6, r.buy_date)
        db = dmap.get(k)
        if db is None:
            continue
        op = float(db["open"])
        orig_px = float(r.orig_trig_px) if hasattr(r, "orig_trig_px") and pd.notna(r.orig_trig_px) and r.orig_trig_px > 0 else op
        rows.append({
            "strategy_id": r.strategy_id,
            "c6": r.c6,
            "buy_date": r.buy_date,
            "open_d": op,
            "zt_px": db["zt_px"],
            "pre_c": db["pre_c"],
            "orig_px": orig_px,
            "orig_ret": float(r.orig_ret),
            "is_transient": bool(r.is_transient),
        })
    return rows


def run_3s_ladder(pool_df: pd.DataFrame, dmap: dict, tk3_map: dict, tk22_map: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Task 2 on all S6.1 OPEN_DIRECT samples covered by 3s ticks (both 5-level Dec archive and 22-tick Nov)."""
    od = pool_df[pool_df["buy_mode"] == "OPEN_DIRECT"].drop_duplicates(["c6", "buy_date"]).copy()
    all_rows = _build_eval_rows(od, dmap)
    rows_5lvl = [r for r in all_rows if (r["c6"], r["buy_date"]) in tk3_map]
    rows_all3s = [r for r in all_rows if (r["c6"], r["buy_date"]) in tk3_map or (r["c6"], r["buy_date"]) in tk22_map]

    cfgs = [
        ("pre_0.0_noInsB", "prebury", 0.0, None, 1, "093000"),
        ("pre_0.5_noInsB", "prebury", 0.5, None, 1, "093000"),
        ("pre_1.0_noInsB", "prebury", 1.0, None, 1, "093000"),
        ("pre_1.5_noInsB", "prebury", 1.5, None, 1, "093000"),
        ("pre_1.8_noInsB", "prebury", 1.8, None, 1, "093000"),
        ("pre_1.5_insB2.0", "prebury", 1.5, 2.0, 1, "093000"),
        ("pre_1.5_insB3.5_cur", "prebury", 1.5, 3.5, 1, "093000"),
        ("pre_1.5_insB_unlim", "prebury", 1.5, 99.0, 1, "093000"),
        ("pre_1.8_insB3.5", "prebury", 1.8, 3.5, 1, "093000"),
        ("live93003_ask1_cap2.0", "live_ask", None, 2.0, 1, "093003"),
        ("live93003_ask2_cap2.0", "live_ask", None, 2.0, 2, "093003"),
        ("live93003_ask5_cap2.0", "live_ask", None, 2.0, 5, "093003"),
        ("live93003_ask1_cap3.5", "live_ask", None, 3.5, 1, "093003"),
        ("live93003_ask2_cap3.5", "live_ask", None, 3.5, 2, "093003"),
        ("live93003_ask5_cap3.5", "live_ask", None, 3.5, 5, "093003"),
        ("live93003_ask5_unlim", "live_ask", None, 99.0, 5, "093003"),
    ]

    summary_rows = []
    detail_rows = []
    for ds_name, rset, cap_cash in [("S61_3s_5lvl_only_23w", rows_5lvl, 234000.0),
                                     ("S61_3s_5lvl_only_50w", rows_5lvl, 500000.0),
                                     ("S61_3s_combined_23w", rows_all3s, 234000.0)]:
        for cname, mode, pre_p, ch_p, alvl, shms in cfgs:
            f_mask, f_rets, slips, ins_a_n, ins_b_n, full_n = [], [], [], 0, 0, 0
            for rm in rset:
                k = (rm["c6"], rm["buy_date"])
                has5 = k in tk3_map
                gtk = tk3_map[k] if has5 else tk22_map[k]
                sim = sim_3s_open_direct(gtk, rm["open_d"], rm["zt_px"], mode, pre_p, ch_p, alvl, shms, cap_cash, has5)
                ins_a_n += int(sim["ins_a"])
                ins_b_n += int(sim["ins_b"])
                f_mask.append(bool(sim["filled"]))
                if sim["filled"]:
                    px = float(sim["px"])
                    f_rets.append((1.0 + rm["orig_ret"]) * (rm["orig_px"] / px) - 1.0)
                    slips.append((px / rm["open_d"] - 1.0) * 1e4)
                    if sim["fill_frac"] >= 0.98:
                        full_n += 1
                if ds_name == "S61_3s_combined_23w" and cname in ("pre_0.0_noInsB", "pre_1.5_insB3.5_cur", "live93003_ask5_cap3.5"):
                    detail_rows.append({
                        "config": cname, "strategy_id": rm["strategy_id"], "c6": rm["c6"], "buy_date": rm["buy_date"],
                        "open_d": rm["open_d"], "filled": sim["filled"], "fill_px": round(float(sim["px"]), 3) if sim["filled"] else np.nan,
                        "slip_bps": round((float(sim["px"]) / rm["open_d"] - 1.0) * 1e4, 1) if sim["filled"] else np.nan,
                        "orig_ret_pct": round(rm["orig_ret"] * 100.0, 2),
                        "how": sim["how"], "has_5lvl": has5,
                    })
            st = cl.calc_adv_sel_stats(rset, f_mask, f_rets, slips)
            st["dataset"] = ds_name
            st["config"] = cname
            st["full_fill_pct"] = round(full_n / len(rset) * 100.0, 2) if rset else 0.0
            st["insA_pct"] = round(ins_a_n / len(rset) * 100.0, 2) if rset else 0.0
            st["insB_pct"] = round(ins_b_n / len(rset) * 100.0, 2) if rset else 0.0
            summary_rows.append(st)
    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows)


def run_1m_ladder(slot_df: pd.DataFrame, pool_df: pd.DataFrame, dmap: dict, m1_map: dict) -> pd.DataFrame:
    """Run full pre-bury + live_093003 ladder on S6.1 1m OPEN_DIRECT trades (slot & pool)."""
    cfgs = [
        ("pre_0.0_noInsB", "prebury", 0.0, None),
        ("pre_0.5_noInsB", "prebury", 0.5, None),
        ("pre_1.0_noInsB", "prebury", 1.0, None),
        ("pre_1.5_noInsB", "prebury", 1.5, None),
        ("pre_1.8_noInsB", "prebury", 1.8, None),
        ("pre_1.5_insB2.0", "prebury", 1.5, 2.0),
        ("pre_1.5_insB3.5_cur", "prebury", 1.5, 3.5),
        ("pre_1.5_insB_unlim", "prebury", 1.5, 99.0),
        ("pre_1.8_insB3.5", "prebury", 1.8, 3.5),
        ("live93003_cap2.0", "live", None, 2.0),
        ("live93003_cap3.5", "live", None, 3.5),
        ("live93003_unlim", "live", None, 99.0),
    ]
    out_rows = []
    for ds_name, base_df in [
        ("S61_slot_1m_OD", slot_df[slot_df["buy_mode"] == "OPEN_DIRECT"].drop_duplicates(["c6", "buy_date"])),
        ("S61_pool_1m_OD", pool_df[pool_df["buy_mode"] == "OPEN_DIRECT"].drop_duplicates(["c6", "buy_date"])),
        ("S61_perm_pool_1m_OD", pool_df[(pool_df["buy_mode"] == "OPEN_DIRECT") & (~pool_df["is_transient"])].drop_duplicates(["c6", "buy_date"])),
    ]:
        rows_meta = [r for r in _build_eval_rows(base_df, dmap) if (r["c6"], r["buy_date"]) in m1_map]
        for spread_bps in (0.0, 38.6):
            for cname, mode, pre_p, ch_p in cfgs:
                f_mask, f_rets, slips, ins_a_n, ins_b_n = [], [], [], 0, 0
                for rm in rows_meta:
                    sim = sim_1m_open_direct(m1_map[(rm["c6"], rm["buy_date"])], rm["open_d"], rm["zt_px"],
                                             mode, pre_p, ch_p, spread_bps)
                    ins_a_n += int(sim["ins_a"])
                    ins_b_n += int(sim["ins_b"])
                    f_mask.append(bool(sim["filled"]))
                    if sim["filled"]:
                        px = float(sim["px"])
                        f_rets.append((1.0 + rm["orig_ret"]) * (rm["orig_px"] / px) - 1.0)
                        slips.append((px / rm["open_d"] - 1.0) * 1e4)
                st = cl.calc_adv_sel_stats(rows_meta, f_mask, f_rets, slips)
                st["dataset"] = ds_name
                st["spread_bps"] = spread_bps
                st["config"] = cname
                st["insA_pct"] = round(ins_a_n / len(rows_meta) * 100.0, 2) if rows_meta else 0.0
                st["insB_pct"] = round(ins_b_n / len(rows_meta) * 100.0, 2) if rows_meta else 0.0
                out_rows.append(st)
    return pd.DataFrame(out_rows)


def run_5m_ladder_and_by_strategy(slot_df: pd.DataFrame, pool_df: pd.DataFrame, dmap: dict, b5_map: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run 5Y/OOS permanent & active-window transient OPEN_DIRECT ladder + per-strategy breakdown."""
    cfgs = [
        ("pre_0.0_noInsB", "prebury", 0.0, None),
        ("pre_0.5_noInsB", "prebury", 0.5, None),
        ("pre_1.0_noInsB", "prebury", 1.0, None),
        ("pre_1.5_noInsB", "prebury", 1.5, None),
        ("pre_1.8_noInsB", "prebury", 1.8, None),
        ("pre_1.5_insB2.0", "prebury", 1.5, 2.0),
        ("pre_1.5_insB3.5_cur", "prebury", 1.5, 3.5),
        ("pre_1.5_insB_unlim", "prebury", 1.5, 99.0),
        ("pre_1.8_insB3.5", "prebury", 1.8, 3.5),
        ("live93003_cap2.0", "live", None, 2.0),
        ("live93003_cap3.5", "live", None, 3.5),
    ]

    # A. Aggregate Permanent (5Y + OOS 2024+)
    agg_rows = []
    perm_slot = slot_df[(slot_df["buy_mode"] == "OPEN_DIRECT") & (~slot_df["is_transient"])].drop_duplicates(["c6", "buy_date"])
    perm_pool = pool_df[(pool_df["buy_mode"] == "OPEN_DIRECT") & (~pool_df["is_transient"])].drop_duplicates(["c6", "buy_date"])
    for ds_name, base_df in [
        ("S61_perm_slot_5Y", perm_slot),
        ("S61_perm_slot_OOS24", perm_slot[perm_slot["buy_date"] >= "2024-01-01"]),
        ("S61_perm_pool_5Y", perm_pool),
        ("S61_perm_pool_OOS24", perm_pool[perm_pool["buy_date"] >= "2024-01-01"]),
    ]:
        rows_meta = [r for r in _build_eval_rows(base_df, dmap) if (r["c6"], r["buy_date"]) in b5_map and 935 in b5_map[(r["c6"], r["buy_date"])]]
        for spread_bps in (38.6, 75.0):
            for cname, mode, pre_p, ch_p in cfgs:
                f_mask, f_rets, slips = [], [], []
                for rm in rows_meta:
                    sim = sim_5m_open_direct(b5_map[(rm["c6"], rm["buy_date"])], rm["open_d"], rm["zt_px"],
                                             mode, pre_p, ch_p, spread_bps)
                    f_mask.append(bool(sim["filled"]))
                    if sim["filled"]:
                        px = float(sim["px"])
                        f_rets.append((1.0 + rm["orig_ret"]) * (rm["orig_px"] / px) - 1.0)
                        slips.append((px / rm["open_d"] - 1.0) * 1e4)
                st = cl.calc_adv_sel_stats(rows_meta, f_mask, f_rets, slips)
                st["dataset"] = ds_name
                st["spread_bps"] = spread_bps
                st["config"] = cname
                agg_rows.append(st)

    # B. Per-Strategy Breakdown (Task 3): each permanent strategy over 5Y & OOS, transient strictly in active window!
    strat_rows = []
    strats_od = [
        ("s_20cm_l4_v11", "PERMANENT_5Y"),
        ("s_20cm_l2_inst", "PERMANENT_5Y"),
        ("s_20cm_l1_lowopen", "PERMANENT_5Y"),
        ("s_2to3", "PERMANENT_5Y"),
        ("s_4to5", "PERMANENT_5Y"),
        ("s_1to2", "PERMANENT_5Y"),
        ("s_3to4", "PERMANENT_5Y"),
        ("s_high", "PERMANENT_5Y"),
        ("s_abn12", "PERMANENT_5Y"),
        ("s_abn12_ge13T", "PERMANENT_OOS25"),
        ("s_fangong_legs", "PERMANENT_5Y"),
        ("s_5ban", "TRANSIENT_2607+"),
        ("s_duli_20cm", "TRANSIENT_2607+"),
        ("s_duli_kayidong", "TRANSIENT_2610+"),
    ]
    key_cfgs = [
        ("pre_0.0_noInsB", "prebury", 0.0, None),
        ("pre_0.5_noInsB", "prebury", 0.5, None),
        ("pre_1.0_noInsB", "prebury", 1.0, None),
        ("pre_1.5_noInsB", "prebury", 1.5, None),
        ("pre_1.5_insB2.0", "prebury", 1.5, 2.0),
        ("pre_1.5_insB3.5_cur", "prebury", 1.5, 3.5),
        ("pre_1.8_insB3.5", "prebury", 1.8, 3.5),
    ]
    for sid, win_tag in strats_od:
        sub_p = pool_df[(pool_df["strategy_id"] == sid) & (pool_df["buy_mode"] == "OPEN_DIRECT")].copy()
        if sid in cl.TRANSIENT_START:
            sub_p = sub_p[sub_p["buy_date"] >= cl.TRANSIENT_START[sid]]
        rows_meta = [r for r in _build_eval_rows(sub_p, dmap) if (r["c6"], r["buy_date"]) in b5_map and 935 in b5_map[(r["c6"], r["buy_date"])]]
        if not rows_meta:
            continue
        for cname, mode, pre_p, ch_p in key_cfgs:
            f_mask, f_rets, slips = [], [], []
            for rm in rows_meta:
                sim = sim_5m_open_direct(b5_map[(rm["c6"], rm["buy_date"])], rm["open_d"], rm["zt_px"],
                                         mode, pre_p, ch_p, spread_bps=38.6)
                f_mask.append(bool(sim["filled"]))
                if sim["filled"]:
                    px = float(sim["px"])
                    f_rets.append((1.0 + rm["orig_ret"]) * (rm["orig_px"] / px) - 1.0)
                    slips.append((px / rm["open_d"] - 1.0) * 1e4)
            st = cl.calc_adv_sel_stats(rows_meta, f_mask, f_rets, slips)
            st["strategy_id"] = sid
            st["window"] = win_tag
            st["config"] = cname
            strat_rows.append(st)

    return pd.DataFrame(agg_rows), pd.DataFrame(strat_rows)


# ---------------------------------------------------------------------------
# 4. BREAKOUT (s_1to2 / s_3to4 / s_high) & TAIL_DIRECT (14:55 s_duli_4b)
# ---------------------------------------------------------------------------
def run_breakout_audit(slot_df: pd.DataFrame, dmap: dict, m1_map: dict, b5_map: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit intraday BREAKOUT trigger slippage & BUY_BREAKOUT_CHASE_ONCE necessity on 1m & 5m."""
    bk = slot_df[slot_df["buy_mode"] == "BREAKOUT"].copy()
    rows_1m, rows_5m = [], []

    for r in bk.itertuples(index=False):
        k = (r.c6, r.buy_date)
        db = dmap.get(k)
        if db is None or not pd.notna(r.orig_trig_px) or r.orig_trig_px <= 0:
            continue
        trig_px = float(r.orig_trig_px)
        zt = float(db["zt_px"])
        cage_cap = cl.calc_cage_buy_px(trig_px, zt, safe_mode=False)
        cancel_h = 1030 if r.strategy_id == "s_3to4" else 1130
        orig_ret = float(r.orig_ret)

        if k in m1_map:
            m = m1_map[k]
            hh, o_arr, h_arr, l_arr, c_arr = m["hhmm"], m["open"], m["high"], m["low"], m["close"]
            hit_idx = next((i for i in range(len(hh)) if 931 <= hh[i] <= cancel_h and h_arr[i] >= trig_px - 1e-6), None)
            if hit_idx is not None:
                to, th, tl, tc = float(o_arr[hit_idx]), float(h_arr[hit_idx]), float(l_arr[hit_idx]), float(c_arr[hit_idx])
                later_lows = [float(l_arr[j]) for j in range(hit_idx + 1, len(hh)) if hh[j] <= cancel_h]
                min_later = min(later_lows) if later_lows else np.inf
                eff_cage = cage_cap if to <= cage_cap else cl.calc_cage_buy_px(to, zt, safe_mode=False)
                # Static +2% cage: fills if bar stays <= eff_cage or pulls back <= eff_cage before cancel_h
                static_miss = bool(tc > eff_cage + 1e-6 and min_later > eff_cage + 1e-6)
                px_static = np.nan if static_miss else min(eff_cage, max(trig_px, to) if to > trig_px else min(th, (max(trig_px, to) + tc) * 0.5))
                # CHASE_ONCE=True: cancels after 3s and chases at new cage(ask1); only misses if bar seals ZT and never reopens
                seal_zt_miss = bool(np.isfinite(zt) and tc >= zt - 0.005 and to < zt - 0.005 and min_later >= zt - 0.005 and th >= zt - 0.005 and tc > eff_cage + 1e-6)
                px_chase = np.nan if seal_zt_miss else (min(zt, max(trig_px, (to + tc) * 0.5)) if static_miss else px_static)
                rows_1m.append({
                    "strategy_id": r.strategy_id, "c6": r.c6, "buy_date": r.buy_date,
                    "trig_hhmm": int(hh[hit_idx]), "trig_px": trig_px, "zt_px": zt, "cage_cap": eff_cage,
                    "gap_above_trig": bool(to > trig_px + 1e-6),
                    "exceed_2pct_high": bool(th > eff_cage + 1e-6),
                    "hit_zt_bar": bool(np.isfinite(zt) and th >= zt - 0.005),
                    "seal_zt_bar": bool(np.isfinite(zt) and tc >= zt - 0.005),
                    "static_miss": static_miss,
                    "chase_rescued": bool(static_miss and not seal_zt_miss),
                    "chase_still_miss": seal_zt_miss,
                    "slip_static_bps": round((px_static / trig_px - 1.0) * 1e4, 1) if np.isfinite(px_static) else np.nan,
                    "slip_chase_bps": round((px_chase / trig_px - 1.0) * 1e4, 1) if np.isfinite(px_chase) else np.nan,
                    "orig_ret_pct": round(orig_ret * 100.0, 2),
                    "ret_static_pct": round(((1.0 + orig_ret) * (trig_px / px_static) - 1.0) * 100.0, 2) if np.isfinite(px_static) else np.nan,
                    "ret_chase_pct": round(((1.0 + orig_ret) * (trig_px / px_chase) - 1.0) * 100.0, 2) if np.isfinite(px_chase) else np.nan,
                })

        if k in b5_map:
            bm = b5_map[k]
            hits = sorted(hh for hh, v in bm.items() if 935 <= hh <= cancel_h and v[1] >= trig_px - 1e-6)
            if hits:
                h0 = hits[0]
                to, th, tl, tc = bm[h0]
                later_lows = [bm[hh][2] for hh in bm if h0 < hh <= cancel_h]
                min_later = min(later_lows) if later_lows else np.inf
                eff_cage = cage_cap if to <= cage_cap else cl.calc_cage_buy_px(to, zt, safe_mode=False)
                static_miss = bool(tc > eff_cage + 1e-6 and min_later > eff_cage + 1e-6)
                px_static = np.nan if static_miss else min(eff_cage, max(trig_px, to) if to > trig_px else min(eff_cage, max(trig_px, (to + tc) * 0.5)))
                seal_zt_miss = bool(np.isfinite(zt) and tc >= zt - 0.005 and min_later >= zt - 0.005 and tc > eff_cage + 1e-6)
                px_chase = np.nan if seal_zt_miss else (min(zt, max(trig_px, (to + tc) * 0.5)) if static_miss else px_static)
                rows_5m.append({
                    "strategy_id": r.strategy_id, "c6": r.c6, "buy_date": r.buy_date,
                    "trig_5m_hhmm": h0, "trig_px": trig_px, "zt_px": zt,
                    "gap_above_trig": bool(to > trig_px + 1e-6),
                    "exceed_2pct_high": bool(th > eff_cage + 1e-6),
                    "seal_zt_bar": bool(np.isfinite(zt) and tc >= zt - 0.005),
                    "static_miss": static_miss,
                    "chase_rescued": bool(static_miss and not seal_zt_miss),
                    "slip_static_bps": round((px_static / trig_px - 1.0) * 1e4, 1) if np.isfinite(px_static) else np.nan,
                    "slip_chase_bps": round((px_chase / trig_px - 1.0) * 1e4, 1) if np.isfinite(px_chase) else np.nan,
                    "orig_ret_pct": round(orig_ret * 100.0, 2),
                    "ret_static_pct": round(((1.0 + orig_ret) * (trig_px / px_static) - 1.0) * 100.0, 2) if np.isfinite(px_static) else np.nan,
                    "ret_chase_pct": round(((1.0 + orig_ret) * (trig_px / px_chase) - 1.0) * 100.0, 2) if np.isfinite(px_chase) else np.nan,
                })

    def _agg_bk(df_in: pd.DataFrame, freq: str) -> pd.DataFrame:
        if df_in.empty:
            return pd.DataFrame()
        out = []
        for sid, grp in list(df_in.groupby("strategy_id")) + [("ALL_BREAKOUT", df_in)]:
            n = len(grp)
            st_fill = grp["ret_static_pct"].dropna()
            ch_fill = grp["ret_chase_pct"].dropna()
            rescued = grp[grp["chase_rescued"]]
            out.append({
                "freq": freq, "strategy_id": sid, "n": n,
                "gap_above_trig_pct": round(grp["gap_above_trig"].mean() * 100.0, 1),
                "exceed_2pct_high_pct": round(grp["exceed_2pct_high"].mean() * 100.0, 1),
                "seal_zt_bar_pct": round(grp["seal_zt_bar"].mean() * 100.0, 1),
                "static_fill_pct": round(len(st_fill) / n * 100.0, 1),
                "static_slip_bps": round(float(grp["slip_static_bps"].mean()), 1) if grp["slip_static_bps"].notna().any() else None,
                "static_opp_ret_pct": round(float(st_fill.sum() / n), 2),
                "chase_fill_pct": round(len(ch_fill) / n * 100.0, 1),
                "chase_slip_bps": round(float(grp["slip_chase_bps"].mean()), 1) if grp["slip_chase_bps"].notna().any() else None,
                "chase_opp_ret_pct": round(float(ch_fill.sum() / n), 2),
                "rescued_n": int(len(rescued)),
                "rescued_orig_ret_pct": round(float(rescued["orig_ret_pct"].mean()), 2) if len(rescued) else None,
            })
        return pd.DataFrame(out)

    agg_df = pd.concat([_agg_bk(pd.DataFrame(rows_1m), "1m_1Y"), _agg_bk(pd.DataFrame(rows_5m), "5m_5Y")], ignore_index=True)
    return agg_df, pd.DataFrame(rows_5m)


def run_tail_direct_audit(dmap: dict, tk3_map: dict, b5_map: dict) -> pd.DataFrame:
    """Audit 14:55 TAIL_DIRECT s_duli_4b (strictly active 2026-10+ N=6, plus 2026 full ref N=16)."""
    d4b = pd.read_parquet(cl.SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track3_20cm_4b/duli4b/opt_trades.parquet",
                          columns=["code6", "name", "buy_date", "net_ret_080", "buy_px"])
    # Also include 601579 2026-12-11 from s6['t2_d4b']
    import pickle
    s6 = pickle.load(open(cl.SIM / "backtests_astock/rd_duli_kayidong_transient_20261215/_cache/s6_ext_2026_1214.pkl", "rb"))
    rows = []
    seen = set()
    for df_s, src in [(s6["t2_d4b"], "s6_t2_d4b"), (d4b, "d4b_opt")]:
        for r in df_s.itertuples(index=False):
            c6 = str(r.code6).zfill(6)
            bd = str(r.buy_date)[:10]
            if bd < "2026-01-01" or (c6, bd) in seen:
                continue
            seen.add((c6, bd))
            db = dmap.get((c6, bd))
            b5 = b5_map.get((c6, bd), {})
            ret = float(getattr(r, "net_ret", np.nan) if hasattr(r, "net_ret") else getattr(r, "net_ret_080", np.nan))
            close_d = float(db["close"]) if db else np.nan
            b1455 = b5.get(1455)
            b1500 = b5.get(1500)
            slip_1455_vs_c = round((b1455[3] / close_d - 1.0) * 1e4, 1) if (b1455 and close_d > 0) else np.nan
            ask1_1455_bps = np.nan
            ask5_vwap_bps = np.nan
            if (c6, bd) in tk3_map:
                gtk = tk3_map[(c6, bd)]
                sub = gtk[gtk["hhmmss_ms"] >= "145500"]
                if not sub.empty:
                    r0 = sub.iloc[0]
                    a1 = float(r0["ask1"])
                    if a1 > 0 and close_d > 0:
                        ask1_1455_bps = round((a1 / close_d - 1.0) * 1e4, 1)
                    _, _, vw = _sweep_ask_book(r0, min(db["zt_px"], a1 * 1.02) if a1 > 0 else db["zt_px"], 234000.0, True)
                    if np.isfinite(vw) and close_d > 0:
                        ask5_vwap_bps = round((vw / close_d - 1.0) * 1e4, 1)
            rows.append({
                "c6": c6, "name": getattr(r, "name", ""), "buy_date": bd,
                "window": "ACTIVE_2610+" if bd >= "2026-10-01" else "2026_PRE_REF",
                "close_d": close_d,
                "b1455_o": b1455[0] if b1455 else np.nan,
                "b1455_c": b1455[3] if b1455 else np.nan,
                "b1500_o": b1500[0] if b1500 else np.nan,
                "slip_1455c_vs_close_bps": slip_1455_vs_c,
                "tk3_1455_ask1_vs_close_bps": ask1_1455_bps,
                "tk3_1455_23w_vwap_vs_close_bps": ask5_vwap_bps,
                "orig_ret_pct": round(ret * 100.0, 2),
            })
    return pd.DataFrame(rows).sort_values("buy_date").reset_index(drop=True)


def main() -> None:
    slot_df, pool_df = cl.load_s61_universes()
    needed = set(zip(pool_df["c6"], pool_df["buy_date"])) | set(zip(slot_df["c6"], slot_df["buy_date"]))
    # Add d4b 2026 ref pairs
    d4b = pd.read_parquet(cl.SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track3_20cm_4b/duli4b/opt_trades.parquet", columns=["code6", "buy_date"])
    needed |= set(zip(d4b["code6"].astype(str).str.zfill(6), d4b["buy_date"].astype(str).str[:10]))

    dmap = cl.load_daily_context(needed)
    m1_map = cl.load_1m_context(needed)
    tk3_map, tk22_map = cl.load_3s_context(needed)
    b5_map, _ = cl.load_5m_context(needed)

    df_3s, df_3s_det = run_3s_ladder(pool_df, dmap, tk3_map, tk22_map)
    df_3s.to_csv(cl.OUT / "t2_open_direct_3s_ladder.csv", index=False)
    df_3s_det.to_csv(cl.OUT / "t2_open_direct_3s_details.csv", index=False)

    df_1m = run_1m_ladder(slot_df, pool_df, dmap, m1_map)
    df_1m.to_csv(cl.OUT / "t2_open_direct_1m_ladder.csv", index=False)

    df_5m, df_strat = run_5m_ladder_and_by_strategy(slot_df, pool_df, dmap, b5_map)
    df_5m.to_csv(cl.OUT / "t2_open_direct_5m_ladder.csv", index=False)
    df_strat.to_csv(cl.OUT / "t3_per_strategy_open_direct.csv", index=False)

    df_bk_agg, df_bk_det = run_breakout_audit(slot_df, dmap, m1_map, b5_map)
    df_bk_agg.to_csv(cl.OUT / "t3_breakout_audit.csv", index=False)
    df_bk_det.to_csv(cl.OUT / "t3_breakout_5m_details.csv", index=False)

    df_tail = run_tail_direct_audit(dmap, tk3_map, b5_map)
    df_tail.to_csv(cl.OUT / "t3_tail_direct_duli4b.csv", index=False)

    print("=== 3s Orderbook Ladder (S61_3s_5lvl_only_23w & S61_3s_combined_23w) ===")
    sub3 = df_3s[df_3s["dataset"].isin(["S61_3s_5lvl_only_23w", "S61_3s_combined_23w"])]
    print(sub3[["dataset", "config", "n_total", "n_filled", "fill_pct", "full_fill_pct", "slip_mean_bps",
                "filled_ret_mean_pct", "missed_ret_mean_pct", "adverse_sel_spread_pct", "opp_expected_ret_pct"]].to_string(index=False))

    print("\n=== 1m Ladder (S61_pool_1m_OD, spread=38.6bps) ===")
    sub1 = df_1m[(df_1m["dataset"] == "S61_pool_1m_OD") & (df_1m["spread_bps"] == 38.6)]
    print(sub1[["config", "n_total", "n_filled", "fill_pct", "slip_mean_bps", "insA_pct", "insB_pct",
                "filled_ret_mean_pct", "missed_ret_mean_pct", "adverse_sel_spread_pct", "opp_expected_ret_pct"]].to_string(index=False))

    print("\n=== 5m Permanent Pool (S61_perm_pool_5Y & OOS24, spread=38.6bps) ===")
    sub5 = df_5m[(df_5m["dataset"].isin(["S61_perm_pool_5Y", "S61_perm_pool_OOS24"])) & (df_5m["spread_bps"] == 38.6)]
    print(sub5[["dataset", "config", "n_total", "n_filled", "fill_pct", "slip_mean_bps",
                "filled_ret_mean_pct", "missed_ret_mean_pct", "adverse_sel_spread_pct", "opp_expected_ret_pct"]].to_string(index=False))

    print("\n=== BREAKOUT Audit ===")
    print(df_bk_agg.to_string(index=False))
    print("\n=== TAIL_DIRECT s_duli_4b ===")
    print(df_tail.to_string(index=False))


if __name__ == "__main__":
    main()
