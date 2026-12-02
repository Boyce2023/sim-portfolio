#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Proposition A (1st-min surge chase vs crash knife) & Proposition B (sell+buy latency & swap)."""
import numpy as np
import pandas as pd
import audit_lib as al

BINS = [
    ("ge_p25", ">= +2.5%", lambda x: x >= 0.025),
    ("p05_p25", "+0.5% to +2.5%", lambda x: (x >= 0.005) & (x < 0.025)),
    ("m10_p05", "-1.0% to +0.5%", lambda x: (x > -0.010) & (x < 0.005)),
    ("m30_m10", "-3.0% to -1.0%", lambda x: (x > -0.030) & (x <= -0.010)),
    ("le_m30", "<= -3.0%", lambda x: x <= -0.030),
]


def build_0925_frame(df: pd.DataFrame, ctx: dict, sid: str = "") -> pd.DataFrame:
    rows = []
    for r in df.itertuples(index=False):
        k = (r.c6, r.buy_date)
        m = ctx["m1_map"].get(k)
        db = ctx["dmap"].get(k)
        if m is None or db is None:
            continue
        b0, b1 = m["by_hhmm"][930], m["by_hhmm"][931]
        b2, b5 = m["by_hhmm"][932], m["by_hhmm"][935]
        op = float(b0.open)
        zt = db["zt_px"]
        orig_px = float(r.orig_buy_px) if pd.notna(r.orig_buy_px) and r.orig_buy_px > 0 else op
        orig_ret = float(r.ret)
        m1_c, m1_l, m1_h, m1_o = float(b1.close), float(b1.low), float(b1.high), float(b1.open)
        m2_c, m5_c = float(b2.close), float(b5.close)
        zt_seal_m1 = bool(np.isfinite(zt) and m1_c >= zt - 0.005)
        rows.append({
            "strat_id": sid, "c6": r.c6, "buy_date": r.buy_date,
            "orig_px": orig_px, "orig_ret": orig_ret, "open_d": op, "zt_px": zt,
            "m1_o": m1_o, "m1_h": m1_h, "m1_l": m1_l, "m1_c": m1_c,
            "m2_c": m2_c, "m5_c": m5_c,
            "m1_ret": m1_c / op - 1.0, "m1_low_dev": m1_l / op - 1.0, "m1_high_dev": m1_h / op - 1.0,
            "ret_m1o": (1.0 + orig_ret) * (orig_px / m1_o) - 1.0,
            "ret_m1c": (1.0 + orig_ret) * (orig_px / m1_c) - 1.0,
            "ret_m2c": (1.0 + orig_ret) * (orig_px / m2_c) - 1.0,
            "ret_m5c": (1.0 + orig_ret) * (orig_px / m5_c) - 1.0,
            "zt_seal_m1o": bool(np.isfinite(zt) and m1_o >= zt - 0.005),
            "zt_seal_m1": zt_seal_m1,
            "zt_seal_m2": bool(np.isfinite(zt) and m2_c >= zt - 0.005),
            "zt_seal_m5": bool(np.isfinite(zt) and m5_c >= zt - 0.005),
        })
    return pd.DataFrame(rows)


def slice_5bins(edf: pd.DataFrame, col: str) -> dict:
    if edf.empty:
        return {}
    out = {}
    vals = edf[col].to_numpy(float)
    for bkey, blbl, fn in BINS:
        sub = edf[fn(vals)]
        fill = sub[~sub["zt_seal_m1"]]
        out[bkey] = {
            "label": blbl, "n": int(len(sub)),
            "zt_seal_m1_n": int(sub["zt_seal_m1"].sum()),
            "orig_open": al.calc_stats(sub["orig_ret"].to_numpy()),
            "at_m1_close_all": al.calc_stats(sub["ret_m1c"].to_numpy()),
            "at_m1_close_fillable": al.calc_stats(fill["ret_m1c"].to_numpy(), total_denom=len(sub)),
        }
    return out


def calc_prop_a(ctx: dict) -> dict:
    res = {"strategies": {}, "extremes": {}}
    canon_frames, pool_frames = [], []
    for d in ctx["ds_1y"]:
        if not d["is_0925_direct"]:
            continue
        edf = build_0925_frame(d["df"], ctx, d["id"])
        if d["id"] in al.CANON_0925_IDS:
            canon_frames.append(edf)
        if d["id"] in al.POOL_0925_IDS:
            pool_frames.append(edf)
        res["strategies"][d["id"]] = {
            "order": d["order"], "name": d["name"], "n": int(len(edf)),
            "base_open": al.calc_stats(edf["orig_ret"].to_numpy()) if len(edf) else {},
            "base_m1c_fill": al.calc_stats(edf.loc[~edf["zt_seal_m1"], "ret_m1c"].to_numpy(), total_denom=len(edf)) if len(edf) else {},
            "by_m1_close": slice_5bins(edf, "m1_ret"),
            "by_m1_low": slice_5bins(edf, "m1_low_dev"),
            "by_m1_high": slice_5bins(edf, "m1_high_dev"),
        }

    pooled = pd.concat(canon_frames, ignore_index=True).drop_duplicates(["c6", "buy_date"])
    pooled_all = pd.concat(pool_frames, ignore_index=True).drop_duplicates(["c6", "buy_date"])
    for key, nm, frame in [
        ("POOLED_0925_V23_8STRAT", "汇总. V23八策略09:25直买去重并集(不含五板)", pooled),
        ("POOLED_0925_PASSING_POOL", "汇总. V23八策略全过线池09:25去重并集(不含五板)", pooled_all),
    ]:
        res["strategies"][key] = {
            "order": "ALL", "name": nm, "n": int(len(frame)),
            "base_open": al.calc_stats(frame["orig_ret"].to_numpy()),
            "base_m1c_fill": al.calc_stats(frame.loc[~frame["zt_seal_m1"], "ret_m1c"].to_numpy(), total_denom=len(frame)),
            "by_m1_close": slice_5bins(frame, "m1_ret"),
            "by_m1_low": slice_5bins(frame, "m1_low_dev"),
            "by_m1_high": slice_5bins(frame, "m1_high_dev"),
        }

    cols = ["strat_id", "c6", "buy_date", "open_d", "m1_l", "m1_h", "m1_c", "m1_ret", "m1_low_dev", "orig_ret", "ret_m1c"]
    surge = pooled_all[pooled_all["m1_ret"] >= 0.025].sort_values("ret_m1c").head(3)
    crash = pooled_all[pooled_all["m1_ret"] <= -0.030].sort_values("ret_m1c").head(3)
    crash_low = pooled_all[pooled_all["m1_low_dev"] <= -0.030].sort_values("ret_m1c").head(3)
    res["extremes"] = {
        "worst3_surge_m1_ge_p25": surge[cols].round(4).to_dict("records"),
        "worst3_crash_m1_le_m30": crash[cols].round(4).to_dict("records"),
        "worst3_crash_low_le_m30": crash_low[cols].round(4).to_dict("records"),
    }
    return res


def _tick_at(gtk: pd.DataFrame, target_hms: str) -> pd.Series:
    sub = gtk[gtk["hhmmss_ms"] >= target_hms]
    return sub.iloc[0] if len(sub) else gtk.iloc[-1]


def calc_prop_b(ctx: dict) -> dict:
    # B1. Sell-side 1Y M1 across exit_dates
    ex_sets = {"V23_CANON_EXITS": set(), "V23_ALL_EXITS": set(), "EXIT_0925_ONLY": set(), "5B_G3_EXITS": set()}
    for d in ctx["ds_1y"]:
        df = d["df_all"]
        sub = df[(df["ex_dt"] >= al.W_START) & (df["ex_dt"] <= al.W_END)]
        if d["id"] in ("1b_1to2_all_v20", "2a_2to3_slot", "3c_3to4_all_slot", "4_slot_4to5", "5a_pry_slot", "6a_20cm_S82", "7b_high_all", "9_v22_champ_0925"):
            ex_sets["V23_CANON_EXITS"] |= set(zip(sub["c6"], sub["ex_dt"]))
        if not d["id"].startswith("5b_G3") and d["id"] != "5b_aux94":
            ex_sets["V23_ALL_EXITS"] |= set(zip(sub["c6"], sub["ex_dt"]))
            if "ex_hhmm" in sub.columns:
                s925 = sub[sub["ex_hhmm"].str.startswith("925")]
                ex_sets["EXIT_0925_ONLY"] |= set(zip(s925["c6"], s925["ex_dt"]))
        elif d["id"] == "5b_G3_Base_All":
            ex_sets["5B_G3_EXITS"] |= set(zip(sub["c6"], sub["ex_dt"]))

    sell_m1 = {}
    worst_liq = []
    for kname, pset in ex_sets.items():
        recs = []
        for c6, dt in sorted(pset):
            m, db = ctx["m1_map"].get((c6, dt)), ctx["dmap"].get((c6, dt))
            if m is None or db is None:
                continue
            b0, b1, b2, b5 = m["by_hhmm"][930], m["by_hhmm"][931], m["by_hhmm"][932], m["by_hhmm"][935]
            op, dt_px = float(b0.open), db["dt_px"]
            a930, a931 = float(b0.amount) / 1e4, float(b1.amount) / 1e4
            recs.append({
                "c6": c6, "dt": dt, "open": op, "amt_930_w": a930, "amt_931_w": a931,
                "ratio_234_931_pct": 23.4 / a931 * 100.0 if a931 > 0 else np.inf,
                "m1_c_dd_pct": (float(b1.close) / op - 1.0) * 100.0,
                "m1_l_dd_pct": (float(b1.low) / op - 1.0) * 100.0,
                "m2_c_dd_pct": (float(b2.close) / op - 1.0) * 100.0,
                "m5_c_dd_pct": (float(b5.close) / op - 1.0) * 100.0,
                "dt_930": bool(np.isfinite(dt_px) and op <= dt_px + 0.005),
                "dt_931": bool(np.isfinite(dt_px) and float(b1.close) <= dt_px + 0.005),
            })
        rdf = pd.DataFrame(recs)
        if kname == "V23_CANON_EXITS" and len(rdf):
            worst_liq = rdf.sort_values("amt_931_w").head(5).round(2).to_dict("records")
        sell_m1[kname] = {
            "n": int(len(rdf)),
            "amt_0930_w": al.dist_stats(rdf["amt_930_w"].to_numpy()) if len(rdf) else {},
            "amt_0931_w": al.dist_stats(rdf["amt_931_w"].to_numpy()) if len(rdf) else {},
            "pct_931_lt_23_4w": round(float((rdf["amt_931_w"] < 23.4).mean() * 100), 2) if len(rdf) else None,
            "pct_931_lt_100w": round(float((rdf["amt_931_w"] < 100.0).mean() * 100), 2) if len(rdf) else None,
            "pct_931_lt_234w_gt10pct": round(float((rdf["amt_931_w"] < 234.0).mean() * 100), 2) if len(rdf) else None,
            "pct_931_lt_468w_gt5pct": round(float((rdf["amt_931_w"] < 468.0).mean() * 100), 2) if len(rdf) else None,
            "ratio_234w_to_931_pct": al.dist_stats(rdf["ratio_234_931_pct"].to_numpy()) if len(rdf) else {},
            "m1_c_dd_pct": al.dist_stats(rdf["m1_c_dd_pct"].to_numpy()) if len(rdf) else {},
            "m1_l_dd_pct": al.dist_stats(rdf["m1_l_dd_pct"].to_numpy()) if len(rdf) else {},
            "m2_c_dd_pct": al.dist_stats(rdf["m2_c_dd_pct"].to_numpy()) if len(rdf) else {},
            "m5_c_dd_pct": al.dist_stats(rdf["m5_c_dd_pct"].to_numpy()) if len(rdf) else {},
            "dt_930_cnt": int(rdf["dt_930"].sum()) if len(rdf) else 0,
            "dt_931_cnt": int(rdf["dt_931"].sum()) if len(rdf) else 0,
        }

    # B1+B2 Tick micro (N=22 all pairs, plus EXIT & BUY subsets)
    all_exit_union = ex_sets["V23_ALL_EXITS"] | ex_sets["5B_G3_EXITS"]
    tk_rows = []
    for (c6, dt), gtk in sorted(ctx["tk_map"].items()):
        op = float(ctx["m1_map"][(c6, dt)]["by_hhmm"][930].open)
        zt = ctx["dmap"][(c6, dt)]["zt_px"]
        t925 = gtk[gtk["hhmmss_ms"] < "093000"].tail(1)
        amt925 = float(t925["amount"].iloc[0]) if len(t925) else float(ctx["m1_map"][(c6, dt)]["by_hhmm"][930].amount)
        t0 = gtk[gtk["hhmmss_ms"] >= "093000"].iloc[0]
        bid1_amt0 = float(t0["bid1"] * t0["bidv1"] * 100.0) / 1e4
        # Time to clear 23.4w at 25% & 50% of continuous traded amount (plus initial bid1_amt0)
        cont = gtk[gtk["hhmmss_ms"] >= "093000"]
        t_10k_25 = t_20k_25 = t_all_25 = t_all_50 = np.nan
        t0_hms = str(t0["hhmmss_ms"])[:6]
        def _sec_from_930(hms):
            return (int(hms[:2])*3600 + int(hms[2:4])*60 + int(hms[4:6])) - (9*3600 + 30*60)
        for tr in cont.itertuples(index=False):
            cum_w = max(0.0, (float(tr.amount) - amt925) / 1e4)
            sec = _sec_from_930(str(tr.hhmmss_ms)[:6])
            if np.isnan(t_10k_25) and (bid1_amt0 + cum_w * 0.25) >= 1.0: t_10k_25 = sec
            if np.isnan(t_20k_25) and (bid1_amt0 + cum_w * 0.25) >= 2.0: t_20k_25 = sec
            if np.isnan(t_all_25) and (bid1_amt0 + cum_w * 0.25) >= 23.4: t_all_25 = sec
            if np.isnan(t_all_50) and (bid1_amt0 + cum_w * 0.50) >= 23.4: t_all_50 = sec
        row = {
            "c6": c6, "dt": dt, "is_exit": (c6, dt) in all_exit_union,
            "bid1_amt0_w": bid1_amt0, "can_clear_1shot_234w": bid1_amt0 >= 23.4,
            "t_10k_25pct_s": t_10k_25, "t_20k_25pct_s": t_20k_25,
            "t_234k_25pct_s": t_all_25, "t_234k_50pct_s": t_all_50,
        }
        for lbl, hms in [("t0", "093000"), ("t03", "093003"), ("t06", "093006"), ("t15", "093015"), ("t30", "093030"), ("t60", "093100")]:
            tk_r = _tick_at(gtk, hms)
            a1, b1, lp = float(tk_r["ask1"]), float(tk_r["bid1"]), float(tk_r["last"])
            cum_w = max(0.0, (float(tk_r["amount"]) - amt925) / 1e4)
            zt_lk = bool(a1 <= 0 or (np.isfinite(zt) and lp >= zt - 0.005 and a1 <= 0))
            eff_a = a1 if a1 > 0 else lp
            row[f"ask_slip_{lbl}_pct"] = (eff_a / op - 1.0) * 100.0
            row[f"bid_slip_{lbl}_pct"] = ((b1 if b1 > 0 else lp) / op - 1.0) * 100.0
            row[f"zt_lock_{lbl}"] = zt_lk
            row[f"gt35_{lbl}"] = bool((eff_a / op - 1.0) > 0.035)
            row[f"cum_amt_{lbl}_w"] = cum_w
        tk_rows.append(row)
    tk_df = pd.DataFrame(tk_rows)

    def _agg_tk(sub: pd.DataFrame) -> dict:
        if sub.empty:
            return {"n": 0}
        ts = {}
        for lbl in ("t0", "t03", "t06", "t15", "t30", "t60"):
            ts[lbl] = {
                "ask_slip_mean_pct": round(float(sub[f"ask_slip_{lbl}_pct"].mean()), 3),
                "ask_slip_med_pct": round(float(sub[f"ask_slip_{lbl}_pct"].median()), 3),
                "bid_slip_mean_pct": round(float(sub[f"bid_slip_{lbl}_pct"].mean()), 3),
                "zt_lock_pct": round(float(sub[f"zt_lock_{lbl}"].mean() * 100), 1),
                "gt35_pct": round(float(sub[f"gt35_{lbl}"].mean() * 100), 1),
                "cum_amt_med_w": round(float(sub[f"cum_amt_{lbl}_w"].median()), 1),
            }
        return {
            "n": int(len(sub)),
            "bid1_amt0_w": al.dist_stats(sub["bid1_amt0_w"].to_numpy()),
            "pct_1shot_ge_234w": round(float(sub["can_clear_1shot_234w"].mean() * 100), 2),
            "pct_forced_split_lt_234w": round(float((~sub["can_clear_1shot_234w"]).mean() * 100), 2),
            "t_10k_25pct_s_med": round(float(sub["t_10k_25pct_s"].median()), 1),
            "t_234k_25pct_s_med": round(float(sub["t_234k_25pct_s"].median()), 1),
            "t_234k_25pct_s_p75": round(float(sub["t_234k_25pct_s"].quantile(0.75)), 1),
            "t_234k_50pct_s_med": round(float(sub["t_234k_50pct_s"].median()), 1),
            "timeline": ts,
        }

    # B2. Buy-side 1Y M1 latency curve
    buy_m1 = {}
    canon_frames = []
    for d in ctx["ds_1y"]:
        if not d["is_0925_direct"]:
            continue
        edf = build_0925_frame(d["df"], ctx, d["id"])
        if d["id"] in al.CANON_0925_IDS:
            canon_frames.append(edf)
        if d["id"] in al.CANON_0925_IDS or d["id"] in ("5b_G3_Base_All", "9_v22_champ_0925"):
            buy_m1[d["id"]] = _summarize_buy_delay_m1(edf)
    pooled_buy = pd.concat(canon_frames, ignore_index=True).drop_duplicates(["c6", "buy_date"])
    buy_m1["POOLED_0925_V23_8STRAT"] = _summarize_buy_delay_m1(pooled_buy)

    return {
        "sell_side_1y_m1": sell_m1,
        "sell_side_worst5_liq": worst_liq,
        "tick_small_sample_22": {"all_22": _agg_tk(tk_df), "exit_subset": _agg_tk(tk_df[tk_df["is_exit"]]), "buy_subset": _agg_tk(tk_df[~tk_df["is_exit"]]), "rows": tk_df.round(3).to_dict("records")},
        "buy_side_1y_m1": buy_m1,
    }


def _summarize_buy_delay_m1(edf: pd.DataFrame) -> dict:
    n = int(len(edf))
    if n == 0:
        return {"n": 0}
    out = {"n": n}
    for lbl, pcol, rcol, zcol in [
        ("093000_open", "open_d", "orig_ret", None),
        ("093000_tk0", "m1_o", "ret_m1o", "zt_seal_m1o"),
        ("093100_1m", "m1_c", "ret_m1c", "zt_seal_m1"),
        ("093200_2m", "m2_c", "ret_m2c", "zt_seal_m2"),
        ("093500_5m", "m5_c", "ret_m5c", "zt_seal_m5"),
    ]:
        slip = (edf[pcol] / edf["open_d"] - 1.0) * 100.0
        fill = edf if zcol is None else edf[~edf[zcol]]
        zt_cnt = 0 if zcol is None else int(edf[zcol].sum())
        gt35 = float(((edf[pcol] / edf["open_d"] - 1.0) > 0.035).mean() * 100.0)
        out[lbl] = {
            "slip_mean_pct": round(float(slip.mean()), 3),
            "slip_mean_bps": round(float(slip.mean() * 100.0), 1),
            "slip_med_pct": round(float(slip.median()), 3),
            "zt_locked_n": zt_cnt, "zt_locked_pct": round(zt_cnt / n * 100.0, 2),
            "gt35_pct": round(gt35, 2),
            "cond_ret": al.calc_stats(fill[rcol].to_numpy(), total_denom=n),
        }
    return out
