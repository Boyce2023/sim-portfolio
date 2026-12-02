#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Proposition C (09:26 pre-bury + InsA/InsB), D (Fangong 1m caps), E (Breakout 1m traps)."""
import numpy as np
import pandas as pd
import audit_lib as al
from prop_ab import build_0925_frame


def sim_prop_c_tick(gtk: pd.DataFrame, op: float, zt: float, tol_pct: float,
                    use_ins_b: bool, raise_cap_on_gt: bool = False) -> dict:
    """Simulate exact 09:26 pre-bury + InsA + 09:30:03 InsB on 3s tick sequence."""
    pre_px = al.pre_bury_px(op, zt, 1.5 if use_ins_b else min(1.5, tol_pct))
    max_ok = al.round2(op * (1.0 + tol_pct / 100.0))
    if np.isfinite(zt) and zt > 0:
        max_ok = min(max_ok, zt)
    cont = gtk[gtk["hhmmss_ms"] >= "093000"].reset_index(drop=True)
    if cont.empty:
        return {"filled": False, "reason": "no_cont_tick"}

    tk0 = cont.iloc[0]
    a0 = float(tk0["ask1"])
    ins_a, ins_b, start_idx = False, False, 0

    if a0 > 0 and al.is_ins_a_reject(pre_px, a0):
        ins_a = True
        t0_hms = str(tk0["hhmmss_ms"])[:6]
        t0_s = int(t0_hms[:2]) * 3600 + int(t0_hms[2:4]) * 60 + int(t0_hms[4:6])
        for idx in range(1, len(cont)):
            h = str(cont.loc[idx, "hhmmss_ms"])[:6]
            s = int(h[:2]) * 3600 + int(h[2:4]) * 60 + int(h[4:6])
            if s - t0_s >= 2:
                a_re = float(cont.loc[idx, "ask1"])
                if 0 < a_re <= max_ok + 1e-9:
                    return {"filled": True, "px": a_re, "ins_a": True, "ins_b": False, "how": "insA_requote"}
                start_idx = idx
                break

    lim_px = pre_px
    for idx in range(start_idx, len(cont)):
        row = cont.iloc[idx]
        hms = str(row["hhmmss_ms"])[:6]
        a1, lp = float(row["ask1"]), float(row["last"])
        if use_ins_b and (not ins_b) and hms >= "093003":
            eff_a = a1 if a1 > 0 else lp
            if max_ok > pre_px and eff_a > pre_px + 0.005 and eff_a <= max_ok + 1e-9 and a1 > 0:
                ins_b = True
                if idx + 1 < len(cont):
                    a_next = float(cont.loc[idx + 1, "ask1"])
                    if 0 < a_next <= max_ok + 1e-9:
                        return {"filled": True, "px": a_next, "ins_a": ins_a, "ins_b": True, "how": "insB_chase"}
                    lim_px = max_ok
                    continue
                return {"filled": True, "px": eff_a, "ins_a": ins_a, "ins_b": True, "how": "insB_chase"}
            elif raise_cap_on_gt and max_ok > pre_px:
                lim_px = max_ok
        if 0 < a1 <= lim_px + 1e-9:
            return {"filled": True, "px": a1, "ins_a": ins_a, "ins_b": ins_b,
                    "how": "insA_pull" if ins_a else ("insB_pull" if ins_b else "pre_bury")}
    return {"filled": False, "px": np.nan, "ins_a": ins_a, "ins_b": ins_b, "how": "miss_0940"}


def sim_prop_c_m1(m: dict, op: float, zt: float, tol_pct: float,
                  use_ins_b: bool, spread_bps: float = 0.0,
                  raise_cap_on_gt: bool = False) -> dict:
    """Simulate 09:26 pre-bury + InsA + 09:30:03 InsB on 1-minute bars."""
    pre_px = al.pre_bury_px(op, zt, 1.5 if use_ins_b else min(1.5, tol_pct))
    max_ok = al.round2(op * (1.0 + tol_pct / 100.0))
    if np.isfinite(zt) and zt > 0:
        max_ok = min(max_ok, zt)

    b1 = m["by_hhmm"][931]
    o1, h1, l1, c1 = float(b1.open), float(b1.high), float(b1.low), float(b1.close)
    ask_o1 = al.round2(o1 * (1.0 + spread_bps / 1e4))
    if np.isfinite(zt) and zt > 0:
        ask_o1 = min(ask_o1, zt)

    ins_a = al.is_ins_a_reject(pre_px, ask_o1)
    ins_b, lim_px = False, pre_px

    if ins_a:
        if ask_o1 <= max_ok + 1e-9:
            return {"filled": True, "px": ask_o1, "ins_a": True, "ins_b": False, "how": "insA"}
    elif ask_o1 <= pre_px + 1e-9 and not (np.isfinite(zt) and o1 >= zt - 0.005):
        return {"filled": True, "px": ask_o1, "ins_a": False, "ins_b": False, "how": "pre_bury_0930"}
    elif use_ins_b and max_ok > pre_px:
        if ask_o1 <= max_ok + 1e-9:
            ins_b = True
            chase_px = min(max_ok, al.round2(max(ask_o1, min(h1, (ask_o1 + c1) * 0.5))))
            if not (np.isfinite(zt) and chase_px >= zt - 0.005 and c1 >= zt - 0.005):
                return {"filled": True, "px": chase_px, "ins_a": False, "ins_b": True, "how": "insB"}
            lim_px = max_ok
        elif raise_cap_on_gt:
            lim_px = max_ok

    if l1 <= lim_px + 1e-9 and not (np.isfinite(zt) and l1 >= zt - 0.005):
        return {"filled": True, "px": min(lim_px, o1) if o1 <= lim_px else lim_px, "ins_a": ins_a, "ins_b": ins_b, "how": "m1_pull"}
    hh, lows = m["hhmm"], m["low"]
    for i in range(len(hh)):
        if hh[i] > 931 and lows[i] <= lim_px + 1e-9:
            if not (np.isfinite(zt) and lows[i] >= zt - 0.005):
                return {"filled": True, "px": lim_px, "ins_a": ins_a, "ins_b": ins_b, "how": "later_pull"}
    return {"filled": False, "px": np.nan, "ins_a": ins_a, "ins_b": ins_b, "how": "unfilled"}


def _eval_prop_c_frame(edf: pd.DataFrame, ctx: dict, spread_bps: float = 0.0) -> dict:
    if edf.empty:
        return {"n": 0}
    cfgs = [
        ("pre15_no_insB", 1.5, False, False),
        ("pre15_insB_25_exec", 2.5, True, False),
        ("pre15_insB_35_exec", 3.5, True, False),
        ("pre15_insB_35_hang", 3.5, True, True),
    ]
    out = {"n": int(len(edf))}
    for cname, tol, ub, rh in cfgs:
        rets, slips, ins_a_cnt, ins_b_cnt = [], [], 0, 0
        for r in edf.itertuples(index=False):
            m = ctx["m1_map"][(r.c6, r.buy_date)]
            sim = sim_prop_c_m1(m, r.open_d, r.zt_px, tol, ub, spread_bps, rh)
            ins_a_cnt += int(sim["ins_a"])
            ins_b_cnt += int(sim["ins_b"])
            if sim["filled"]:
                px = sim["px"]
                rets.append((1.0 + r.orig_ret) * (r.orig_px / px) - 1.0)
                slips.append((px / r.open_d - 1.0) * 100.0)
        st = al.calc_stats(np.array(rets), total_denom=len(edf))
        st["insA_cnt"] = ins_a_cnt
        st["insA_pct"] = round(ins_a_cnt / len(edf) * 100.0, 2)
        st["insB_cnt"] = ins_b_cnt
        st["insB_pct"] = round(ins_b_cnt / len(edf) * 100.0, 2)
        st["actual_slip_mean_pct"] = round(float(np.mean(slips)), 3) if slips else None
        st["actual_slip_mean_bps"] = round(float(np.mean(slips) * 100.0), 1) if slips else None
        out[cname] = st
    return out


def calc_prop_c(ctx: dict) -> dict:
    buy_0925_pairs = set()
    for d in ctx["ds_1y"]:
        if d["is_0925_direct"]:
            buy_0925_pairs |= set(zip(d["df"]["c6"], d["df"]["buy_date"]))

    tk_res = {}
    for lbl, cond_fn in [("all_22_ticks", lambda k: True), ("buy_0925_ticks", lambda k: k in buy_0925_pairs)]:
        sub_keys = [k for k in sorted(ctx["tk_map"].keys()) if cond_fn(k)]
        sub_out = {"n": len(sub_keys)}
        for cname, tol, ub, rh in [
            ("pre15_no_insB", 1.5, False, False),
            ("pre15_insB_25_exec", 2.5, True, False),
            ("pre15_insB_35_exec", 3.5, True, False),
            ("pre15_insB_35_hang", 3.5, True, True),
        ]:
            slips, ia, ib, fills, details = [], 0, 0, 0, []
            for k in sub_keys:
                op = float(ctx["m1_map"][k]["by_hhmm"][930].open)
                zt = ctx["dmap"][k]["zt_px"]
                sim = sim_prop_c_tick(ctx["tk_map"][k], op, zt, tol, ub, rh)
                ia += int(sim["ins_a"])
                ib += int(sim["ins_b"])
                if sim["filled"]:
                    fills += 1
                    slips.append((sim["px"] / op - 1.0) * 100.0)
                details.append({"pair": f"{k[0]}_{k[1]}", "filled": sim["filled"], "how": sim["how"],
                                "px": sim["px"] if sim["filled"] else None,
                                "slip_pct": round((sim["px"] / op - 1.0) * 100.0, 2) if sim["filled"] else None})
            sub_out[cname] = {
                "fill_n": fills, "fill_pct": round(fills / len(sub_keys) * 100.0, 2) if sub_keys else 0.0,
                "insA_n": ia, "insA_pct": round(ia / len(sub_keys) * 100.0, 2) if sub_keys else 0.0,
                "insB_n": ib, "insB_pct": round(ib / len(sub_keys) * 100.0, 2) if sub_keys else 0.0,
                "actual_slip_mean_pct": round(float(np.mean(slips)), 3) if slips else None,
                "actual_slip_mean_bps": round(float(np.mean(slips) * 100.0), 1) if slips else None,
                "details": details,
            }
        tk_res[lbl] = sub_out

    spreads_bps = []
    for k, gtk in ctx["tk_map"].items():
        op = float(ctx["m1_map"][k]["by_hhmm"][930].open)
        o1 = float(ctx["m1_map"][k]["by_hhmm"][931].open)
        t0 = gtk[gtk["hhmmss_ms"] >= "093000"].iloc[0]
        if t0["ask1"] > 0:
            spreads_bps.append((float(t0["ask1"]) - o1) / op * 1e4)
    emp_spread_bps = float(np.mean(spreads_bps)) if spreads_bps else 38.6

    m1_base, m1_spread = {}, {}
    canon_frames = []
    for d in ctx["ds_1y"]:
        if not d["is_0925_direct"]:
            continue
        edf = build_0925_frame(d["df"], ctx, d["id"])
        if d["id"] in al.CANON_0925_IDS:
            canon_frames.append(edf)
        m1_base[d["id"]] = _eval_prop_c_frame(edf, ctx, spread_bps=0.0)
        m1_spread[d["id"]] = _eval_prop_c_frame(edf, ctx, spread_bps=emp_spread_bps)
    pooled = pd.concat(canon_frames, ignore_index=True).drop_duplicates(["c6", "buy_date"])
    m1_base["POOLED_0925_V23_8STRAT"] = _eval_prop_c_frame(pooled, ctx, spread_bps=0.0)
    m1_spread["POOLED_0925_V23_8STRAT"] = _eval_prop_c_frame(pooled, ctx, spread_bps=emp_spread_bps)

    return {
        "tick_22_sim": tk_res,
        "empirical_ask1_vs_m1open_spread_bps": {"mean": round(emp_spread_bps, 1), "med": round(float(np.median(spreads_bps)), 1)},
        "m1_1y_o1_benchmark": m1_base,
        "m1_1y_spread_adjusted": m1_spread,
    }


def _sim_fangong_1m_cap(m: dict, op: float, zt: float, orig_ret: float, cap_pct: float,
                        max_hhmm: int = 1500, strict_no_flash: bool = False, spread_bps: float = 0.0) -> dict:
    cap = al.round2(op * (1.0 + cap_pct / 100.0))
    if np.isfinite(zt) and zt > 0:
        cap = min(cap, zt)
    hh, lows = m["hhmm"], m["low"]
    b1 = m["by_hhmm"][931]
    o1 = al.round2(float(b1.open) * (1.0 + spread_bps / 1e4))
    if o1 <= cap + 1e-9 and not (np.isfinite(zt) and o1 >= zt - 0.005):
        return {"filled": True, "hhmm": 930, "px": o1, "ret": (1.0 + orig_ret) * (op / o1) - 1.0, "slip_pct": (o1 / op - 1.0) * 100.0}
    start_hh = 932 if strict_no_flash else 931
    for i in range(len(hh)):
        h_i = int(hh[i])
        if start_hh <= h_i <= max_hhmm and lows[i] <= cap + 1e-9:
            if not (np.isfinite(zt) and lows[i] >= zt - 0.005):
                return {"filled": True, "hhmm": h_i, "px": cap, "ret": (1.0 + orig_ret) * (op / cap) - 1.0, "slip_pct": (cap / op - 1.0) * 100.0}
    return {"filled": False, "hhmm": None, "px": np.nan, "ret": np.nan, "slip_pct": np.nan}


def calc_prop_d(ctx: dict) -> dict:
    caps = (0.5, 1.5, 2.5, 3.0, 3.5)
    cohorts = {}
    ds_map = {d["id"]: d for d in ctx["ds_1y"]}
    for cid in ("8a_fangong_tape17", "8b_fangong_union22", "8c_fangong_v23_5w"):
        df = ds_map[cid]["df"].sort_values(["buy_date", "c6"])
        c_res = {"n": int(len(df)), "orig_open": al.calc_stats(df["ret"].to_numpy()),
                 "eod_limit": {}, "strict_no_flash": {}, "spread39_limit": {}, "am1030_limit": {}}
        for mode_k, max_h, snf, sp in [
            ("eod_limit", 1500, False, 0.0),
            ("strict_no_flash", 1500, True, 0.0),
            ("spread39_limit", 1500, False, 38.6),
            ("am1030_limit", 1030, False, 0.0),
        ]:
            for cap_pct in caps:
                rets, slips = [], []
                for r in df.itertuples(index=False):
                    m = ctx["m1_map"][(r.c6, r.buy_date)]
                    op = float(m["by_hhmm"][930].open)
                    zt = ctx["dmap"][(r.c6, r.buy_date)]["zt_px"]
                    sim = _sim_fangong_1m_cap(m, op, zt, float(r.ret), cap_pct, max_h, snf, sp)
                    if sim["filled"]:
                        rets.append(sim["ret"])
                        slips.append(sim["slip_pct"])
                st = al.calc_stats(np.array(rets), total_denom=len(df))
                st["slip_mean_pct"] = round(float(np.mean(slips)), 3) if slips else None
                c_res[mode_k][f"cap_{cap_pct:.1f}"] = st
        cohorts[cid] = c_res

    tape17_keys = set(zip(ds_map["8a_fangong_tape17"]["df"]["c6"], ds_map["8a_fangong_tape17"]["df"]["buy_date"]))
    v23_keys = set(zip(ds_map["8c_fangong_v23_5w"]["df"]["c6"], ds_map["8c_fangong_v23_5w"]["df"]["buy_date"]))
    trade_details = []
    for r in ds_map["8b_fangong_union22"]["df"].sort_values(["buy_date", "c6"]).itertuples(index=False):
        k = (r.c6, r.buy_date)
        m, db = ctx["m1_map"][k], ctx["dmap"][k]
        op, zt = float(m["by_hhmm"][930].open), db["zt_px"]
        b1, b5 = m["by_hhmm"][931], m["by_hhmm"][935]
        rec = {
            "c6": r.c6, "buy_date": r.buy_date,
            "in_tape17": k in tape17_keys, "in_v23_5w": k in v23_keys,
            "open": op, "m1_o": float(b1.open), "m1_h": float(b1.high), "m1_l": float(b1.low), "m1_c": float(b1.close),
            "m5_c": float(b5.close), "day_l": db["low"], "day_h": db["high"],
            "orig_ret_pct": round(float(r.ret) * 100.0, 2),
        }
        for cp in caps:
            s_eod = _sim_fangong_1m_cap(m, op, zt, float(r.ret), cp, 1500, False, 0.0)
            tag = str(cp).replace(".", "")
            rec[f"c{tag}_fill"] = s_eod["filled"]
            rec[f"c{tag}_hhmm"] = s_eod["hhmm"]
            rec[f"c{tag}_px"] = round(s_eod["px"], 2) if s_eod["filled"] else None
            rec[f"c{tag}_ret"] = round(s_eod["ret"] * 100.0, 2) if s_eod["filled"] else None
        trade_details.append(rec)
    return {"cohorts": cohorts, "union22_15_trades": trade_details}


def calc_prop_e(ctx: dict) -> dict:
    ds_map = {d["id"]: d for d in ctx["ds_1y"]}
    strats, all_rows = {}, []
    for sid, cancel_hhmm in [("1b_1to2_all_v20", 1130), ("3c_3to4_all_slot", 1030), ("7b_high_all", 1130)]:
        df = ds_map[sid]["df"]
        bk = df[df["buy_hhmm"] != 925].sort_values(["buy_date", "c6"]).copy()
        recs = []
        for r in bk.itertuples(index=False):
            k = (r.c6, r.buy_date)
            m, db = ctx["m1_map"][k], ctx["dmap"][k]
            trig_px, zt = float(r.orig_buy_px), db["zt_px"]
            cage_cap = al.calc_cage_cap(trig_px, zt)
            hh, opens, highs, lows, closes = m["hhmm"], m["open"], m["high"], m["low"], m["close"]
            hit_idx = next((i for i in range(len(hh)) if 931 <= hh[i] <= cancel_hhmm and highs[i] >= trig_px - 1e-6), None)
            if hit_idx is None:
                hit_idx = next((i for i in range(len(hh)) if hh[i] >= 931 and highs[i] >= trig_px - 1e-6), 0)
            t_hhmm = int(hh[hit_idx])
            to, th, tl, tc = float(opens[hit_idx]), float(highs[hit_idx]), float(lows[hit_idx]), float(closes[hit_idx])
            later_lows = [float(lows[j]) for j in range(hit_idx + 1, len(hh)) if hh[j] <= cancel_hhmm]
            min_later = min(later_lows) if later_lows else np.inf
            px_gap = max(trig_px, to)
            px_close = min(zt, tc) if tc >= trig_px else max(trig_px, 0.5 * (to + tc))
            eff_cage_ref = cage_cap if to <= cage_cap else al.calc_cage_cap(to, zt)
            px_cage = min(th, eff_cage_ref)
            orig_ret = float(r.ret)
            rec = {
                "strat_id": sid, "c6": r.c6, "buy_date": r.buy_date, "ledger_hhmm": int(r.buy_hhmm),
                "trig_1m_hhmm": t_hhmm, "trig_px": trig_px, "zt_px": zt, "cage_cap": cage_cap,
                "bar_o": to, "bar_h": th, "bar_l": tl, "bar_c": tc,
                "gap_above_trig": bool(to > trig_px + 1e-6),
                "surge_from_trig_pct": round((th / trig_px - 1.0) * 100.0, 2),
                "surge_from_open_pct": round((th / to - 1.0) * 100.0, 2),
                "close_vs_trig_pct": round((tc / trig_px - 1.0) * 100.0, 2),
                "exceed_2pct_high": bool(th > cage_cap + 1e-6),
                "hit_zt_bar": bool(np.isfinite(zt) and th >= zt - 0.005),
                "seal_zt_bar": bool(np.isfinite(zt) and tc >= zt - 0.005),
                "cage_miss_never_back": bool(tc > cage_cap + 1e-6 and min_later > cage_cap + 1e-6),
                "orig_ret": orig_ret,
                "slip_gap_bps": round((px_gap / trig_px - 1.0) * 1e4, 1),
                "slip_close_bps": round((px_close / trig_px - 1.0) * 1e4, 1),
                "slip_cage_bps": round((px_cage / trig_px - 1.0) * 1e4, 1),
                "ret_gap": (1.0 + orig_ret) * (trig_px / px_gap) - 1.0,
                "ret_close": (1.0 + orig_ret) * (trig_px / px_close) - 1.0,
                "ret_cage": (1.0 + orig_ret) * (trig_px / px_cage) - 1.0,
            }
            recs.append(rec)
            all_rows.append(rec)
        strats[sid] = _agg_prop_e(pd.DataFrame(recs))
    return {"strategies": strats, "pooled_all_breakout": _agg_prop_e(pd.DataFrame(all_rows)), "trades": all_rows}


def _agg_prop_e(rdf: pd.DataFrame) -> dict:
    n = int(len(rdf))
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "gap_above_trig_n": int(rdf["gap_above_trig"].sum()),
        "gap_above_trig_pct": round(float(rdf["gap_above_trig"].mean() * 100.0), 2),
        "exceed_2pct_high_n": int(rdf["exceed_2pct_high"].sum()),
        "exceed_2pct_high_pct": round(float(rdf["exceed_2pct_high"].mean() * 100.0), 2),
        "hit_zt_bar_n": int(rdf["hit_zt_bar"].sum()),
        "hit_zt_bar_pct": round(float(rdf["hit_zt_bar"].mean() * 100.0), 2),
        "seal_zt_bar_n": int(rdf["seal_zt_bar"].sum()),
        "seal_zt_bar_pct": round(float(rdf["seal_zt_bar"].mean() * 100.0), 2),
        "cage_miss_never_back_n": int(rdf["cage_miss_never_back"].sum()),
        "cage_miss_never_back_pct": round(float(rdf["cage_miss_never_back"].mean() * 100.0), 2),
        "surge_from_trig_pct_med": round(float(rdf["surge_from_trig_pct"].median()), 2),
        "surge_from_trig_pct_mean": round(float(rdf["surge_from_trig_pct"].mean()), 2),
        "slip_gap_bps_mean": round(float(rdf["slip_gap_bps"].mean()), 1),
        "slip_close_bps_mean": round(float(rdf["slip_close_bps"].mean()), 1),
        "slip_cage_bps_mean": round(float(rdf["slip_cage_bps"].mean()), 1),
        "orig_stats": al.calc_stats(rdf["orig_ret"].to_numpy()),
        "gap_stats": al.calc_stats(rdf["ret_gap"].to_numpy()),
        "close_stats": al.calc_stats(rdf["ret_close"].to_numpy()),
        "cage_stats": al.calc_stats(rdf["ret_cage"].to_numpy()),
    }
