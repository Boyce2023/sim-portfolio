#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 3: 100% Neutral, Bidirectional (Positive + Reverse) PIT Evaluation of
Short-Term Desk's 9 Cross-Horizon Proposals on V3.2 Long-Term Framework.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import _v32_sim_engine as vs


def _causal_fwd_ret(env, ts: int, m: int, H: int, c_b: float = 0.00125, c_s: float = 0.00175) -> float:
    et = ts + 1
    if et >= env.T - 1:
        return np.nan
    px_e = float(env.ao[et, m])
    if not (env.ht[et, m] and env.buy_d[et, m] and np.isfinite(px_e) and px_e > 0):
        return np.nan
    xt = min(et + H, env.T - 1)
    while xt < env.T and not (env.ht[xt, m] and env.sell_d[xt, m] and np.isfinite(env.ao[xt, m]) and env.ao[xt, m] > 0):
        xt += 1
    if xt >= env.T:
        return np.nan
    return (float(env.ao[xt, m]) * (1.0 - c_s)) / (px_e * (1.0 + c_b)) - 1.0


def _build_candidate_pool_df(ctx: dict, feats: dict) -> pd.DataFrame:
    env = ctx["env"]
    dates = env.dates
    rows = []
    unk2 = feats["unk2"]
    for fam, (sig_key, thr_v, H_nat) in vs.V32_SPEC.items():
        for ts_i, lst in ctx["sigs"][sig_key].items():
            per = "IS" if str(dates[ts_i]) <= "2024-12-31" else "OOS"
            for c in lst:
                if int(c["score"]) < thr_v or int(c["rank"]) > 3 or not bool(c["buyable_next"]):
                    continue
                m = int(c["m"])
                r_nat = _causal_fwd_ret(env, ts_i, m, H_nat)
                if not np.isfinite(r_nat):
                    continue
                r10 = _causal_fwd_ret(env, ts_i, m, 10)
                r20 = _causal_fwd_ret(env, ts_i, m, 20)
                r40 = _causal_fwd_ret(env, ts_i, m, 40)
                k2 = int(feats["env_sw2"][ts_i, m])
                sz_c = int(feats["sec_zt_cnt"][ts_i, k2]) if (0 <= k2 < feats["K2"] and k2 != unk2) else 0
                sy_c = int(feats["sec_yizi_cnt"][ts_i, k2]) if (0 <= k2 < feats["K2"] and k2 != unk2) else 0
                sy_r = float(sy_c / sz_c) if sz_c > 0 else 0.0
                tfmv = float(feats["env_true_fmv"][ts_i, m])
                guil = bool(feats["dt_60d_consec"][ts_i, m] >= 2 or feats["worst_r5_60d"][ts_i, m] <= -0.25)
                guil_hi = guil and bool(feats["pos120_max_60d"][ts_i, m] >= 0.70)
                fb_op_ts = float(feats["fb_avg_open_ts"][ts_i]) if np.isfinite(feats["fb_avg_open_ts"][ts_i]) else np.nan
                fb_op_nx = float(feats["fb_avg_open_next"][ts_i]) if np.isfinite(feats["fb_avg_open_next"][ts_i]) else np.nan
                fb_pr = float(feats["fb_promo"][ts_i]) if np.isfinite(feats["fb_promo"][ts_i]) else np.nan
                rows.append({
                    "strat": fam, "period": per, "ts": int(ts_i), "m": m,
                    "signal_date": str(dates[ts_i]), "ticker": str(env.tickers[m]),
                    "is_20cm": str(env.tickers[m]).startswith(("300", "301", "688", "689")),
                    "ret_nat": r_nat, "ret_10": r10, "ret_20": r20, "ret_40": r40,
                    "i1_red_freeze": bool(feats["l_red_freeze"][ts_i]),
                    "i1_infight": bool(feats["l_infight"][ts_i]),
                    "i1_green_gold": bool(feats["l_green_gold"][ts_i]),
                    "i1_climax": bool(feats["l_climax"][ts_i]),
                    "i1_rd049_floor": bool(feats["rd049_red_floor"][ts_i] or feats["x_score"][ts_i] >= 42.0),
                    "i2_streak_le2": int(feats["max_streak"][ts_i]) <= 2,
                    "i2_streak_le3": int(feats["max_streak"][ts_i]) <= 3,
                    "i2_streak_ge6": int(feats["max_streak"][ts_i]) >= 6,
                    "i2_fb_promo_lt10": bool(np.isfinite(fb_pr) and fb_pr < 10.0),
                    "i2_fb_open_ts_neg": bool(np.isfinite(fb_op_ts) and fb_op_ts < 0.0),
                    "i2_fb_open_ts_ge25": bool(np.isfinite(fb_op_ts) and fb_op_ts >= 2.5),
                    "i2_fb_open_nx_neg": bool(np.isfinite(fb_op_nx) and fb_op_nx < 0.0),
                    "i3_zt20_ge12": int(feats["zt20_cnt"][ts_i]) >= 12,
                    "i3_zt20_ge16": int(feats["zt20_cnt"][ts_i]) >= 16,
                    "i3_zt20_ge20": int(feats["zt20_cnt"][ts_i]) >= 20,
                    "i4_t0_tape": bool(feats["t0_tape"][ts_i]),
                    "i4_vol_broad": bool(feats["vol_broad_up"][ts_i]),
                    "i5_yizi_cnt_ge2": sy_c >= 2,
                    "i5_yizi_cnt_ge3": sy_c >= 3,
                    "i5_yizi_rat50_c2": (sz_c >= 2 and sy_r >= 0.50),
                    "i5_yizi_rat50_yz2": (sy_c >= 2 and sy_r >= 0.50),
                    "i6_tfmv_lt30": bool(np.isfinite(tfmv) and tfmv < 30.0),
                    "i6_tfmv_30_80": bool(np.isfinite(tfmv) and 30.0 <= tfmv < 80.0),
                    "i6_tfmv_80_200": bool(np.isfinite(tfmv) and 80.0 <= tfmv < 200.0),
                    "i6_tfmv_ge200": bool(np.isfinite(tfmv) and tfmv >= 200.0),
                    "i6_consec_dt2": bool(feats["dt_60d_consec"][ts_i, m] >= 2),
                    "i6_r5_m25": bool(feats["worst_r5_60d"][ts_i, m] <= -0.25),
                    "i6_guillotine": guil,
                    "i6_guillotine_hi": guil_hi,
                    "i7_reduce_plan": bool(feats["tox_reduce_plan"][ts_i, m]),
                    "i7_reduce_any": bool(feats["tox_reduce_any"][ts_i, m]),
                    "i7_reg_inq": bool(feats["tox_reg_inq"][ts_i, m]),
                    "i7_clarify": bool(feats["tox_clarify"][ts_i, m]),
                    "i7_unlock_big": bool(feats["tox_unlock_big"][ts_i, m]),
                    "i7_any4": bool(feats["tox_any4"][ts_i, m]),
                    "i7_uniform_src": bool(feats["tox_uniform_src"][ts_i, m]),
                })
    return pd.DataFrame(rows)


def _cand_stats_table(cdf: pd.DataFrame) -> list[dict]:
    tags = [c for c in cdf.columns if c.startswith(("i1_", "i2_", "i3_", "i4_", "i5_", "i6_", "i7_"))]
    out = []
    for tag in tags:
        for sc_nm, sub0 in [("ALL4", cdf), ("S2", cdf[cdf["strat"] == "S2"]), ("S3", cdf[cdf["strat"] == "S3"])]:
            for per in ("IS", "OOS"):
                sub = sub0[sub0["period"] == per]
                h = sub[sub[tag].astype(bool)]
                ms = sub[~sub[tag].astype(bool)]
                hm = float(h["ret_nat"].mean() * 100.0) if len(h) else None
                mm = float(ms["ret_nat"].mean() * 100.0) if len(ms) else None
                h20 = float(h["ret_20"].mean() * 100.0) if (len(h) and h["ret_20"].notna().any()) else None
                m20 = float(ms["ret_20"].mean() * 100.0) if (len(ms) and ms["ret_20"].notna().any()) else None
                out.append({
                    "tag": tag, "scope": sc_nm, "period": per,
                    "hit_n": int(len(h)),
                    "hit_wr": round(float((h["ret_nat"] > 0).mean() * 100.0), 1) if len(h) else None,
                    "hit_mean_nat": round(hm, 2) if hm is not None else None,
                    "miss_n": int(len(ms)),
                    "miss_wr": round(float((ms["ret_nat"] > 0).mean() * 100.0), 1) if len(ms) else None,
                    "miss_mean_nat": round(mm, 2) if mm is not None else None,
                    "spread_nat_pp": round(hm - mm, 2) if (hm is not None and mm is not None) else None,
                    "spread_20d_pp": round(h20 - m20, 2) if (h20 is not None and m20 is not None) else None,
                })
    return out


def _item4_s1_left_vs_t0tape(ctx: dict, feats: dict) -> dict:
    """Dedicated 10/20/40/60d event study comparing S1 original left-side vs T0_TAPE / VOL_BROAD_UP right-side."""
    env = ctx["env"]
    dates, T = env.dates, env.T
    s1_sigs = ctx["sigs"]["S1"]
    s1_thr = 133

    # Reconstruct non-overlapping S1 wave entry triggers (8d cooldown as in V3.2)
    wave_ts = []
    last_s1 = -999
    for ts in sorted(s1_sigs.keys()):
        if ts - last_s1 < 8:
            continue
        cands = [c for c in s1_sigs[ts] if int(c["score"]) >= s1_thr and bool(c["buyable_next"])]
        if cands:
            wave_ts.append((ts, cands[0]))
            last_s1 = ts

    def _eval_pick(ts_pick: int, m_idx: int) -> dict | None:
        et = ts_pick + 1
        if et >= T - 1 or not (env.ht[et, m_idx] and env.buy_d[et, m_idx] and np.isfinite(env.ao[et, m_idx]) and env.ao[et, m_idx] > 0):
            return None
        px_in = float(env.ao[et, m_idx])
        res = {"sig_date": str(dates[ts_pick]), "ticker": str(env.tickers[m_idx]), "per": "IS" if str(dates[ts_pick]) <= "2024-12-31" else "OOS"}
        for H in (10, 20, 40, 60):
            res[f"ret_{H}d"] = _causal_fwd_ret(env, ts_pick, m_idx, H)
        # Mode A 40d peak
        j_last = int(env.last_idx[m_idx]) if env.last_idx[m_idx] >= 0 else T - 1
        w_hi = min(et + 39, j_last, T - 1)
        best_ah = -1.0
        for k in range(et + 1, w_hi + 1):
            if env.ht[k, m_idx] and env.sell_d[k, m_idx]:
                ah_k = float(env.ah[k, m_idx])
                if np.isfinite(ah_k) and ah_k > best_ah:
                    best_ah = ah_k
        res["peak_40d"] = ((best_ah * (1.0 - 0.00175)) / (px_in * (1.0 + 0.00125)) - 1.0) if best_ah > 0 else res["ret_40d"]
        # MTM MaxDD over 40d hold
        hi40 = min(et + 40, j_last, T - 1)
        ac_seg = np.where(env.ac_ff[et:hi40 + 1, m_idx] > 0, env.ac_ff[et:hi40 + 1, m_idx], px_in)
        eq = np.r_[1.0, ac_seg / px_in]
        pk = np.maximum.accumulate(eq)
        res["mdd_40d"] = float(np.min(eq / pk - 1.0))
        return res

    # Build 4 comparison cohorts
    orig_recs = []
    wait_t0_orig_tk = []
    wait_t0_rescore = []
    wait_vol_orig_tk = []
    for ts0, c0 in wave_ts:
        r0_ev = _eval_pick(ts0, int(c0["m"]))
        if r0_ev:
            orig_recs.append(r0_ev)
        # Look forward up to 10 trading days for T0_TAPE
        t_conf = None
        for k in range(ts0, min(T - 1, ts0 + 11)):
            if bool(feats["t0_tape"][k]):
                t_conf = k
                break
        if t_conf is not None:
            rt0 = _eval_pick(t_conf, int(c0["m"]))
            if rt0:
                wait_t0_orig_tk.append(rt0)
            cands_c = [c for c in s1_sigs.get(t_conf, []) if int(c["score"]) >= s1_thr and bool(c["buyable_next"])]
            m_use = int(cands_c[0]["m"]) if cands_c else int(c0["m"])
            rt_rs = _eval_pick(t_conf, m_use)
            if rt_rs:
                wait_t0_rescore.append(rt_rs)
        # Look forward up to 10 trading days for VOL_BROAD_UP
        v_conf = None
        for k in range(ts0, min(T - 1, ts0 + 11)):
            if bool(feats["vol_broad_up"][k]):
                v_conf = k
                break
        if v_conf is not None:
            rv0 = _eval_pick(v_conf, int(c0["m"]))
            if rv0:
                wait_vol_orig_tk.append(rv0)

    # Direct T0_TAPE days: pick nearest S1 candidate within [t0-5, t0]
    direct_t0 = []
    for ts_t0 in np.flatnonzero(feats["t0_tape"]):
        if ts_t0 >= T - 1:
            continue
        best_c = None
        for k in range(ts_t0, max(-1, ts_t0 - 6), -1):
            lst = [c for c in s1_sigs.get(int(k), []) if bool(c["buyable_next"])]
            if lst:
                best_c = lst[0]
                break
        if best_c:
            rd = _eval_pick(int(ts_t0), int(best_c["m"]))
            if rd:
                direct_t0.append(rd)

    def _agg(nm: str, recs: list[dict]) -> dict:
        if not recs:
            return {"variant": nm, "n": 0}
        df = pd.DataFrame(recs)
        out = {"variant": nm, "n": int(len(df)),
               "n_is": int((df["per"] == "IS").sum()), "n_oos": int((df["per"] == "OOS").sum())}
        for H in (10, 20, 40, 60):
            s = df[f"ret_{H}d"].dropna()
            out[f"mean_{H}d_pct"] = round(float(s.mean() * 100.0), 2) if len(s) else None
            out[f"wr_{H}d_pct"] = round(float((s > 0).mean() * 100.0), 1) if len(s) else None
        out["peak_40d_pct"] = round(float(df["peak_40d"].mean() * 100.0), 2)
        out["avg_mdd40_pct"] = round(float(df["mdd_40d"].mean() * 100.0), 2)
        return out

    # Build shifted S1 signals dict for V3.2 integration test (S1 only fires after T0_TAPE or VOL_BROAD_UP confirmation)
    s1_shifted_t0: dict[int, list[dict]] = {}
    s1_shifted_vol: dict[int, list[dict]] = {}
    for ts0, c0 in wave_ts:
        for k in range(ts0, min(T - 1, ts0 + 11)):
            if bool(feats["t0_tape"][k]):
                cands_k = s1_sigs.get(k, [])
                if cands_k:
                    s1_shifted_t0[k] = cands_k
                else:
                    c_cp = dict(c0)
                    et_k = k + 1
                    ok_b = bool(env.ht[et_k, c_cp["m"]] and env.buy_d[et_k, c_cp["m"]] and np.isfinite(env.ao[et_k, c_cp["m"]]) and env.ao[et_k, c_cp["m"]] > 0)
                    c_cp["buyable_next"] = ok_b
                    s1_shifted_t0[k] = [c_cp]
                break
        for k in range(ts0, min(T - 1, ts0 + 11)):
            if bool(feats["vol_broad_up"][k]):
                cands_k = s1_sigs.get(k, [])
                if cands_k:
                    s1_shifted_vol[k] = cands_k
                else:
                    c_cp = dict(c0)
                    et_k = k + 1
                    ok_b = bool(env.ht[et_k, c_cp["m"]] and env.buy_d[et_k, c_cp["m"]] and np.isfinite(env.ao[et_k, c_cp["m"]]) and env.ao[et_k, c_cp["m"]] > 0)
                    c_cp["buyable_next"] = ok_b
                    s1_shifted_vol[k] = [c_cp]
                break

    return {
        "event_table": [
            _agg("S1_LEFT_ORIG", orig_recs),
            _agg("S1_WAIT_T0TAPE_ORIG_TK", wait_t0_orig_tk),
            _agg("S1_WAIT_T0TAPE_RESCORE", wait_t0_rescore),
            _agg("S1_WAIT_VOLBROAD_10D", wait_vol_orig_tk),
            _agg("RIGHT_T0TAPE_DIRECT", direct_t0),
        ],
        "s1_shifted_t0": s1_shifted_t0,
        "s1_shifted_vol": s1_shifted_vol,
    }


def _items8_9_counterfactuals(ctx: dict, feats: dict, base_b: dict) -> dict:
    """Matched counterfactual on V3.2_BASE trades where Item 8 (leader break) or Item 9 (climax) fires."""
    env = ctx["env"]
    tr = base_b["trades"]
    unk2, K2 = feats["unk2"], feats["K2"]
    c_b, c_s = 0.00125, 0.00175

    def _exit_at(ent_t: int, trig_t: int, m: int, px_in: float) -> float | None:
        xt = trig_t + 1
        while xt < env.T and not (env.ht[xt, m] and env.sell_d[xt, m] and np.isfinite(env.ao[xt, m]) and env.ao[xt, m] > 0):
            xt += 1
        if xt >= env.T:
            return None
        return (float(env.ao[xt, m]) * (1.0 - c_s)) / (px_in * (1.0 + c_b)) - 1.0

    ldr_cf, clm_cf, ty_cf = [], [], []
    for r in tr.itertuples(index=False):
        if str(r.exit_reason) == "HOLDING_OPEN_EOD":
            continue
        m = ctx["tk2m"][str(r.ticker)]
        ent_t, ex_t = int(r.ent_t), int(r.ex_t)
        px_in = float(r.entry_adj_px)
        hold_ret = float(r.ret)
        H = {"S1": 40, "S2": 10, "S3": 10, "S4": 20}[str(r.orig_strat)]
        late_start = ent_t + max(3, H // 2) - 1

        # Item 8: first leader breakdown in [ent_t, ex_t - 1]
        for t in range(ent_t, ex_t):
            k2 = int(feats["env_sw2"][t, m])
            if 0 <= k2 < K2 and k2 != unk2 and bool(feats["sec_leader_break_1st"][t, k2]):
                er = _exit_at(ent_t, t, m, px_in)
                if er is not None:
                    ldr_cf.append({"strat": r.orig_strat, "per": "IS" if r.signal_date <= "2024-12-31" else "OOS",
                                   "early_pct": er * 100.0, "hold_pct": hold_ret * 100.0, "diff_pp": (er - hold_ret) * 100.0})
                break

        # Item 9: climax fake-yin or upsh>5% (vs true-yang) in late hold [late_start, ex_t - 1]
        found_clm, found_ty = False, False
        for t in range(max(ent_t + 1, late_start), ex_t):
            a_t = float(feats["env_amt_y"][t, m])
            a20_p = float(feats["env_amt20_prev"][t, m])
            if not (np.isfinite(a_t) and np.isfinite(a20_p) and a20_p > 0 and a_t > 3.0 * a20_p):
                continue
            ao_t = float(env.ao[t, m]); ac_t = float(env.ac_ff[t, m]); ah_t = float(env.ah[t, m])
            if not (np.isfinite(ao_t) and ao_t > 0 and np.isfinite(ac_t) and ac_t > 0):
                continue
            top_b = max(ao_t, ac_t)
            upsh = (ah_t - top_b) / top_b if (np.isfinite(ah_t) and ah_t > top_b) else 0.0
            is_yin = ac_t < ao_t
            is_clm = is_yin or (upsh > 0.05)
            is_ty = (ac_t > ao_t) and (upsh <= 0.05) and (float(feats["env_r1"][t, m]) > 0)
            if is_clm and not found_clm:
                er = _exit_at(ent_t, t, m, px_in)
                if er is not None:
                    clm_cf.append({"strat": r.orig_strat, "per": "IS" if r.signal_date <= "2024-12-31" else "OOS",
                                   "early_pct": er * 100.0, "hold_pct": hold_ret * 100.0, "diff_pp": (er - hold_ret) * 100.0})
                found_clm = True
            if is_ty and not found_ty:
                er = _exit_at(ent_t, t, m, px_in)
                if er is not None:
                    ty_cf.append({"strat": r.orig_strat, "per": "IS" if r.signal_date <= "2024-12-31" else "OOS",
                                  "early_pct": er * 100.0, "hold_pct": hold_ret * 100.0, "diff_pp": (er - hold_ret) * 100.0})
                found_ty = True

    def _sum_cf(lst: list[dict]) -> dict:
        if not lst:
            return {"n": 0}
        df = pd.DataFrame(lst)
        out = {"n": int(len(df)), "early_mean_pct": round(float(df["early_pct"].mean()), 2),
               "hold_mean_pct": round(float(df["hold_pct"].mean()), 2),
               "early_minus_hold_pp": round(float(df["diff_pp"].mean()), 2),
               "early_beat_pct": round(float((df["diff_pp"] > 0).mean() * 100.0), 1)}
        for per in ("IS", "OOS"):
            sub = df[df["per"] == per]
            out[f"{per}_n"] = int(len(sub))
            out[f"{per}_diff_pp"] = round(float(sub["diff_pp"].mean()), 2) if len(sub) else None
        return out

    return {"leader_break_cf": _sum_cf(ldr_cf), "climax_late_3x_cf": _sum_cf(clm_cf), "true_yang_late_3x_cf": _sum_cf(ty_cf)}


def run_module3(ctx: dict, feats: dict, base_b: dict, base_a: dict) -> dict:
    """Run all 9 short-term proposals (candidate pool + V3.2 positive & reverse)."""
    env = ctx["env"]
    sp = vs.V32_SPEC
    rows: list[dict] = []

    cdf = _build_candidate_pool_df(ctx, feats)
    cand_stats = _cand_stats_table(cdf)
    item4_ev = _item4_s1_left_vs_t0tape(ctx, feats)
    cf_8_9 = _items8_9_counterfactuals(ctx, feats, base_b)

    def _eval_cfg(item_grp: str, nm: str, direction: str, **sim_kw) -> dict:
        rb, eb = vs.sim_v32(ctx, strat_spec=sim_kw.pop("strat_spec", sp), mode="PURE_TIME_NO_SL",
                           arbiter_mode="IDLE_FILLER", yield_rule="R2",
                           s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", base_res=base_b, **sim_kw)
        ra, ea = vs.sim_v32(ctx, strat_spec=sim_kw.get("strat_spec_a", sp), mode="PEAK_IN_WINDOW",
                           arbiter_mode="IDLE_FILLER", yield_rule="R2",
                           s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", base_res=base_a,
                           **{k: v for k, v in sim_kw.items() if k != "strat_spec_a"})
        ext = {"direction": direction}
        rows.append(vs.flatten_metrics_row(item_grp, nm, "Mode_B", eb, ext))
        rows.append(vs.flatten_metrics_row(item_grp, nm, "Mode_A", ea, ext))
        return {"name": nm, "group": item_grp, "direction": direction, "B": eb, "A": ea, "rb": rb, "sim_kw": sim_kw}

    results_map: list[dict] = []
    # Reference V32_BASE
    results_map.append(_eval_cfg("M3_BASE", "V32_BASE", "BASE"))

    # Item 1: Short-term traffic light (RD049-style)
    i1_tests = [
        ("I1_POS_PAUSE_RED_ALL", "POS", lambda ts, t, f: "pause" if feats["l_red_freeze"][ts] else "ok", ("S1", "S2", "S3", "S4")),
        ("I1_POS_PAUSE_RED_S2S3", "POS", lambda ts, t, f: "pause" if feats["l_red_freeze"][ts] else "ok", ("S2", "S3")),
        ("I1_POS_PAUSE_INFIGHT_ALL", "POS", lambda ts, t, f: "pause" if (feats["l_red_freeze"][ts] or feats["l_infight"][ts]) else "ok", ("S1", "S2", "S3", "S4")),
        ("I1_POS_PAUSE_INFIGHT_S2S3", "POS", lambda ts, t, f: "pause" if (feats["l_red_freeze"][ts] or feats["l_infight"][ts]) else "ok", ("S2", "S3")),
        ("I1_POS_PAUSE_RD049_FLOOR", "POS", lambda ts, t, f: "pause" if (feats["rd049_red_floor"][ts] or feats["x_score"][ts] >= 42.0) else "ok", ("S1", "S2", "S3", "S4")),
        ("I1_REV_PAUSE_CLIMAX_ALL", "REV", lambda ts, t, f: "pause" if feats["l_climax"][ts] else "ok", ("S1", "S2", "S3", "S4")),
        ("I1_REV_PAUSE_CLIMAX_S2S3", "REV", lambda ts, t, f: "pause" if feats["l_climax"][ts] else "ok", ("S2", "S3")),
        ("I1_REV_PAUSE_GREEN_ALL", "REV", lambda ts, t, f: "pause" if feats["l_green_gold"][ts] else "ok", ("S1", "S2", "S3", "S4")),
        ("I1_REV_PAUSE_GREEN_S2S3", "REV", lambda ts, t, f: "pause" if feats["l_green_gold"][ts] else "ok", ("S2", "S3")),
        ("I1_REV_ONLY_FREEZE_S2S3", "REV", lambda ts, t, f: "pause" if not feats["l_red_freeze"][ts] else "ok", ("S2", "S3")),
    ]
    for nm, dr, fn, tf in i1_tests:
        results_map.append(_eval_cfg("M3_I1_TRAFFIC", nm, dr, mkt_rule_fn=fn, mkt_target_fams=tf))

    # Item 2: Max streak + fb_promo + fb_avg_open
    i2_tests = [
        ("I2_POS_PAUSE_STK_GE6_ALL", "POS", lambda ts, t, f: "pause" if feats["max_streak"][ts] >= 6 else "ok", ("S1", "S2", "S3", "S4")),
        ("I2_POS_PAUSE_STK_GE6_S2S3", "POS", lambda ts, t, f: "pause" if feats["max_streak"][ts] >= 6 else "ok", ("S2", "S3")),
        ("I2_REV_PAUSE_STK_LE3_ALL", "REV", lambda ts, t, f: "pause" if feats["max_streak"][ts] <= 3 else "ok", ("S1", "S2", "S3", "S4")),
        ("I2_REV_PAUSE_STK_LE3_S2S3", "REV", lambda ts, t, f: "pause" if feats["max_streak"][ts] <= 3 else "ok", ("S2", "S3")),
        ("I2_POS_PAUSE_STK_LE2_ALL", "POS", lambda ts, t, f: "pause" if feats["max_streak"][ts] <= 2 else "ok", ("S1", "S2", "S3", "S4")),
        ("I2_POS_PAUSE_FBPROMO_LT10", "POS", lambda ts, t, f: "pause" if (np.isfinite(feats["fb_promo"][ts]) and feats["fb_promo"][ts] < 10.0) else "ok", ("S1", "S2", "S3", "S4")),
        ("I2_REV_PAUSE_FBPROMO_GE25", "REV", lambda ts, t, f: "pause" if (np.isfinite(feats["fb_promo"][ts]) and feats["fb_promo"][ts] >= 25.0) else "ok", ("S1", "S2", "S3", "S4")),
        ("I2_POS_PAUSE_FBOPEN_TS_NEG", "POS", lambda ts, t, f: "pause" if (np.isfinite(feats["fb_avg_open_ts"][ts]) and feats["fb_avg_open_ts"][ts] < 0.0) else "ok", ("S1", "S2", "S3", "S4")),
        ("I2_REV_PAUSE_FBOPEN_TS_GE25", "REV", lambda ts, t, f: "pause" if (np.isfinite(feats["fb_avg_open_ts"][ts]) and feats["fb_avg_open_ts"][ts] >= 2.5) else "ok", ("S1", "S2", "S3", "S4")),
        ("I2_POS_PAUSE_FBOPEN_NX_NEG", "POS", lambda ts, t, f: "pause" if (np.isfinite(feats["fb_avg_open_next"][ts]) and feats["fb_avg_open_next"][ts] < 0.0) else "ok", ("S1", "S2", "S3", "S4")),
        ("I2_REV_PAUSE_FBOPEN_NX_GE25", "REV", lambda ts, t, f: "pause" if (np.isfinite(feats["fb_avg_open_next"][ts]) and feats["fb_avg_open_next"][ts] >= 2.5) else "ok", ("S1", "S2", "S3", "S4")),
    ]
    for nm, dr, fn, tf in i2_tests:
        results_map.append(_eval_cfg("M3_I2_STREAK_FB", nm, dr, mkt_rule_fn=fn, mkt_target_fams=tf))

    # Item 3: 20cm limit-up count >= 12 / 16 / 20
    for k20 in (12, 16, 20):
        results_map.append(_eval_cfg("M3_I3_ZT20", f"I3_POS_PAUSE_ZT20_GE{k20}_ALL", "POS",
                                     mkt_rule_fn=lambda ts, t, f, kk=k20: "pause" if feats["zt20_cnt"][ts] >= kk else "ok",
                                     mkt_target_fams=("S1", "S2", "S3", "S4")))
        results_map.append(_eval_cfg("M3_I3_ZT20", f"I3_POS_PAUSE_ZT20_GE{k20}_S2S3", "POS",
                                     mkt_rule_fn=lambda ts, t, f, kk=k20: "pause" if feats["zt20_cnt"][ts] >= kk else "ok",
                                     mkt_target_fams=("S2", "S3")))
        results_map.append(_eval_cfg("M3_I3_ZT20", f"I3_POS_SKIP20CM_ZT20_GE{k20}", "POS",
                                     cand_filter_fn=lambda ts, t, f, c, kk=k20: "skip" if (feats["zt20_cnt"][ts] >= kk and str(env.tickers[c["m"]]).startswith(("300", "301", "688", "689"))) else True))
    results_map.append(_eval_cfg("M3_I3_ZT20", "I3_REV_PAUSE_ZT20_LE3_ALL", "REV",
                                 mkt_rule_fn=lambda ts, t, f: "pause" if feats["zt20_cnt"][ts] <= 3 else "ok",
                                 mkt_target_fams=("S1", "S2", "S3", "S4")))
    results_map.append(_eval_cfg("M3_I3_ZT20", "I3_REV_ONLY_ZT20_GE12_ALL", "REV",
                                 mkt_rule_fn=lambda ts, t, f: "pause" if feats["zt20_cnt"][ts] < 12 else "ok",
                                 mkt_target_fams=("S1", "S2", "S3", "S4")))

    # Item 4: S1 left-side vs T0_TAPE / VOL_BROAD_UP right-side
    s1_t0_sigs = {**ctx["sigs"], "S1": item4_ev["s1_shifted_t0"]}
    s1_vl_sigs = {**ctx["sigs"], "S1": item4_ev["s1_shifted_vol"]}
    results_map.append(_eval_cfg("M3_I4_S1_T0TAPE", "I4_POS_S1_WAIT_T0TAPE_10D", "POS", sigs_override=s1_t0_sigs))
    results_map.append(_eval_cfg("M3_I4_S1_T0TAPE", "I4_POS_S1_WAIT_VOLBROAD_10D", "POS", sigs_override=s1_vl_sigs))
    results_map.append(_eval_cfg("M3_I4_S1_T0TAPE", "I4_POS_S1_REQ_T0TAPE_5D", "POS",
                                 mkt_rule_fn=lambda ts, t, f: "pause" if not feats["t0_tape"][max(0, ts - 5):ts + 1].any() else "ok",
                                 mkt_target_fams=("S1",)))
    results_map.append(_eval_cfg("M3_I4_S1_T0TAPE", "I4_REV_S1_SKIP_T0TAPE_DAY", "REV",
                                 mkt_rule_fn=lambda ts, t, f: "pause" if feats["t0_tape"][ts] else "ok",
                                 mkt_target_fams=("S1",)))
    results_map.append(_eval_cfg("M3_I4_S1_T0TAPE", "I4_REV_S1_SKIP_VOLBROAD_DAY", "REV",
                                 mkt_rule_fn=lambda ts, t, f: "pause" if feats["vol_broad_up"][ts] else "ok",
                                 mkt_target_fams=("S1",)))

    # Item 5: SW2 same-sector yizi clustering
    unk2, K2 = feats["unk2"], feats["K2"]

    def _yizi_fn(min_yz: int, min_zt: int, min_rat: float, invert: bool = False):
        def _fn(ts, t, fam, c):
            k2 = int(feats["env_sw2"][ts, c["m"]])
            if not (0 <= k2 < K2 and k2 != unk2):
                return "skip" if invert else True
            sz = int(feats["sec_zt_cnt"][ts, k2])
            sy = int(feats["sec_yizi_cnt"][ts, k2])
            rat = sy / sz if sz > 0 else 0.0
            hit = (sy >= min_yz) and (sz >= min_zt) and (rat >= min_rat)
            if invert:
                return True if hit else "skip"
            return "skip" if hit else True
        return _fn

    results_map.append(_eval_cfg("M3_I5_YIZI", "I5_POS_SKIP_YIZI_GE2", "POS", cand_filter_fn=_yizi_fn(2, 2, 0.0, False)))
    results_map.append(_eval_cfg("M3_I5_YIZI", "I5_POS_SKIP_YIZI_GE3", "POS", cand_filter_fn=_yizi_fn(3, 3, 0.0, False)))
    results_map.append(_eval_cfg("M3_I5_YIZI", "I5_POS_SKIP_YIZIRAT50_ZT2", "POS", cand_filter_fn=_yizi_fn(1, 2, 0.50, False)))
    results_map.append(_eval_cfg("M3_I5_YIZI", "I5_POS_SKIP_YIZIRAT50_YZ2", "POS", cand_filter_fn=_yizi_fn(2, 2, 0.50, False)))
    results_map.append(_eval_cfg("M3_I5_YIZI", "I5_REV_ONLY_YIZI_GE1", "REV", cand_filter_fn=_yizi_fn(1, 1, 0.0, True)))
    results_map.append(_eval_cfg("M3_I5_YIZI", "I5_REV_BONUS10_YIZI_GE2", "REV",
                                 cand_filter_fn=lambda ts, t, f, c: ("bonus", 10) if (0 <= int(feats["env_sw2"][ts, c["m"]]) < K2 and int(feats["env_sw2"][ts, c["m"]]) != unk2 and int(feats["sec_yizi_cnt"][ts, int(feats["env_sw2"][ts, c["m"]])]) >= 2) else True))

    # Item 6: True Free-Float MV tiers + 60d chip cleanliness (guillotine)
    def _mv_fn(lo_yi: float | None, hi_yi: float | None, invert: bool = False):
        def _fn(ts, t, fam, c):
            v = float(feats["env_true_fmv"][ts, c["m"]])
            if not np.isfinite(v):
                return True
            inside = ((lo_yi is None) or (v >= lo_yi)) and ((hi_yi is None) or (v < hi_yi))
            if invert:
                return "skip" if inside else True
            return True if inside else "skip"
        return _fn

    results_map.append(_eval_cfg("M3_I6_MV_CHIP", "I6_POS_SKIP_TFMV_LT30", "POS", cand_filter_fn=_mv_fn(30.0, None)))
    results_map.append(_eval_cfg("M3_I6_MV_CHIP", "I6_POS_SKIP_TFMV_LT50", "POS", cand_filter_fn=_mv_fn(50.0, None)))
    results_map.append(_eval_cfg("M3_I6_MV_CHIP", "I6_POS_SKIP_TFMV_GE200", "POS", cand_filter_fn=_mv_fn(None, 200.0)))
    results_map.append(_eval_cfg("M3_I6_MV_CHIP", "I6_POS_ONLY_TFMV_30_200", "POS", cand_filter_fn=_mv_fn(30.0, 200.0)))
    results_map.append(_eval_cfg("M3_I6_MV_CHIP", "I6_REV_ONLY_TFMV_LT50", "REV", cand_filter_fn=_mv_fn(None, 50.0)))
    results_map.append(_eval_cfg("M3_I6_MV_CHIP", "I6_REV_ONLY_TFMV_GE150", "REV", cand_filter_fn=_mv_fn(150.0, None)))

    results_map.append(_eval_cfg("M3_I6_MV_CHIP", "I6_POS_SKIP_CONSEC_DT2", "POS",
                                 cand_filter_fn=lambda ts, t, f, c: "skip" if feats["dt_60d_consec"][ts, c["m"]] >= 2 else True))
    results_map.append(_eval_cfg("M3_I6_MV_CHIP", "I6_POS_SKIP_R5_LE_M25", "POS",
                                 cand_filter_fn=lambda ts, t, f, c: "skip" if feats["worst_r5_60d"][ts, c["m"]] <= -0.25 else True))
    results_map.append(_eval_cfg("M3_I6_MV_CHIP", "I6_POS_SKIP_GUILLOTINE_ALL", "POS",
                                 cand_filter_fn=lambda ts, t, f, c: "skip" if (feats["dt_60d_consec"][ts, c["m"]] >= 2 or feats["worst_r5_60d"][ts, c["m"]] <= -0.25) else True))
    results_map.append(_eval_cfg("M3_I6_MV_CHIP", "I6_POS_SKIP_GUILLOTINE_S2S3", "POS",
                                 cand_filter_fn=lambda ts, t, f, c: "skip" if (feats["dt_60d_consec"][ts, c["m"]] >= 2 or feats["worst_r5_60d"][ts, c["m"]] <= -0.25) else True,
                                 cand_target_fams=("S2", "S3")))
    results_map.append(_eval_cfg("M3_I6_MV_CHIP", "I6_POS_SKIP_HIGH_GUILLOTINE", "POS",
                                 cand_filter_fn=lambda ts, t, f, c: "skip" if ((feats["dt_60d_consec"][ts, c["m"]] >= 2 or feats["worst_r5_60d"][ts, c["m"]] <= -0.25) and feats["pos120_max_60d"][ts, c["m"]] >= 0.70) else True))
    results_map.append(_eval_cfg("M3_I6_MV_CHIP", "I6_POS_SKIP_DT60_CNT2", "POS",
                                 cand_filter_fn=lambda ts, t, f, c: "skip" if feats["dt_60d_cnt"][ts, c["m"]] >= 2 else True))
    results_map.append(_eval_cfg("M3_I6_MV_CHIP", "I6_REV_ONLY_GUILLOTINE", "REV",
                                 cand_filter_fn=lambda ts, t, f, c: True if (feats["dt_60d_consec"][ts, c["m"]] >= 2 or feats["worst_r5_60d"][ts, c["m"]] <= -0.25) else "skip"))
    results_map.append(_eval_cfg("M3_I6_MV_CHIP", "I6_REV_BONUS10_GUILLOTINE", "REV",
                                 cand_filter_fn=lambda ts, t, f, c: ("bonus", 10) if (feats["dt_60d_consec"][ts, c["m"]] >= 2 or feats["worst_r5_60d"][ts, c["m"]] <= -0.25) else True))

    # Item 7: 90d fine-grained PIT CNINFO 4-category toxic notices
    for nm, col in [
        ("I7_POS_SKIP_REDUCE_PLAN", "tox_reduce_plan"),
        ("I7_POS_SKIP_REDUCE_ANY", "tox_reduce_any"),
        ("I7_POS_SKIP_REG_INQ", "tox_reg_inq"),
        ("I7_POS_SKIP_CLARIFY", "tox_clarify"),
        ("I7_POS_SKIP_UNLOCK_BIG", "tox_unlock_big"),
        ("I7_POS_SKIP_UNLOCK_ALL", "tox_unlock_all"),
        ("I7_POS_SKIP_ANY4", "tox_any4"),
        ("I7_POS_SKIP_UNIFORM_SRC", "tox_uniform_src"),
    ]:
        results_map.append(_eval_cfg("M3_I7_NOTICES", nm, "POS",
                                     cand_filter_fn=lambda ts, t, f, c, cc=col: "skip" if feats[cc][ts, c["m"]] else True))
    results_map.append(_eval_cfg("M3_I7_NOTICES", "I7_POS_SKIP_ANY4_S2S3", "POS",
                                 cand_filter_fn=lambda ts, t, f, c: "skip" if feats["tox_any4"][ts, c["m"]] else True,
                                 cand_target_fams=("S2", "S3")))
    results_map.append(_eval_cfg("M3_I7_NOTICES", "I7_REV_BONUS10_ANY4", "REV",
                                 cand_filter_fn=lambda ts, t, f, c: ("bonus", 10) if feats["tox_any4"][ts, c["m"]] else True))
    results_map.append(_eval_cfg("M3_I7_NOTICES", "I7_REV_BONUS10_REDUCE", "REV",
                                 cand_filter_fn=lambda ts, t, f, c: ("bonus", 10) if feats["tox_reduce_plan"][ts, c["m"]] else True))

    # Item 8: Mainline leader first breakdown contagion exit
    def _ldr_exit_fn(use_1st: bool = True, fams: tuple = ("S1", "S2", "S3", "S4"), exclude_self: bool = False, only_losing: bool = False):
        mat = feats["sec_leader_break_1st"] if use_1st else feats["sec_leader_break_raw"]
        def _fn(t: int, pos: dict):
            if pos["orig_strat"] not in fams or t < pos["ent_t"]:
                return None
            m = pos["m"]
            k2 = int(feats["env_sw2"][t, m])
            if not (0 <= k2 < K2 and k2 != unk2):
                return None
            if not bool(mat[t, k2]):
                return None
            if exclude_self and feats["j2m"].get(int(feats["sec_leader_j"][t, k2]), -1) == m:
                return None
            if only_losing and pos["last_ac"] >= pos["px_in"]:
                return None
            return "EXIT_LDR_BREAK"
        return _fn

    results_map.append(_eval_cfg("M3_I8_LDR_EXIT", "I8_POS_EXIT_LDR_1ST_ALL", "POS", dyn_exit_fn=_ldr_exit_fn(True, ("S1", "S2", "S3", "S4"))))
    results_map.append(_eval_cfg("M3_I8_LDR_EXIT", "I8_POS_EXIT_LDR_1ST_S2S3", "POS", dyn_exit_fn=_ldr_exit_fn(True, ("S2", "S3"))))
    results_map.append(_eval_cfg("M3_I8_LDR_EXIT", "I8_POS_EXIT_LDR_1ST_NOSELF", "POS", dyn_exit_fn=_ldr_exit_fn(True, ("S1", "S2", "S3", "S4"), exclude_self=True)))
    results_map.append(_eval_cfg("M3_I8_LDR_EXIT", "I8_POS_EXIT_LDR_RAW_ALL", "POS", dyn_exit_fn=_ldr_exit_fn(False, ("S1", "S2", "S3", "S4"))))
    results_map.append(_eval_cfg("M3_I8_LDR_EXIT", "I8_POS_EXIT_LDR_1ST_LOSING", "POS", dyn_exit_fn=_ldr_exit_fn(True, ("S1", "S2", "S3", "S4"), only_losing=True)))
    # Reverse for Item 8: exit when leader is NOT broken? Or exit only on leader break for S1/S4? Better: test skipping entry on days when sector leader broke!
    results_map.append(_eval_cfg("M3_I8_LDR_EXIT", "I8_REV_SKIP_ENTRY_ON_LDR_BRK", "REV",
                                 cand_filter_fn=lambda ts, t, f, c: "skip" if (0 <= int(feats["env_sw2"][ts, c["m"]]) < K2 and int(feats["env_sw2"][ts, c["m"]]) != unk2 and bool(feats["sec_leader_break_1st"][ts, int(feats["env_sw2"][ts, c["m"]])])) else True))

    # Item 9: End-of-hold volume climax fake yin / long upper shadow vs true yang hold
    def _climax_exit_fn(vol_mult: float = 3.0, late_only: bool = True, kind: str = "BOTH", fams: tuple = ("S1", "S2", "S3", "S4")):
        def _fn(t: int, pos: dict):
            if pos["orig_strat"] not in fams:
                return None
            hd = t - pos["ent_t"] + 1
            if hd < 2:
                return None
            if late_only and hd < max(3, pos["H"] // 2):
                return None
            m = pos["m"]
            a_t = float(feats["env_amt_y"][t, m])
            a20_p = float(feats["env_amt20_prev"][t, m])
            if not (np.isfinite(a_t) and np.isfinite(a20_p) and a20_p > 0 and a_t > vol_mult * a20_p):
                return None
            ao_t = float(env.ao[t, m]); ac_t = float(env.ac_ff[t, m]); ah_t = float(env.ah[t, m])
            if not (np.isfinite(ao_t) and ao_t > 0 and np.isfinite(ac_t) and ac_t > 0):
                return None
            top_b = max(ao_t, ac_t)
            upsh = (ah_t - top_b) / top_b if (np.isfinite(ah_t) and ah_t > top_b) else 0.0
            is_yin = ac_t < ao_t
            is_upsh = upsh > 0.05
            is_ty = (ac_t > ao_t) and (not is_upsh) and (float(feats["env_r1"][t, m]) > 0)
            if kind == "BOTH" and (is_yin or is_upsh):
                return "EXIT_CLIMAX_KLINE"
            if kind == "YIN" and is_yin:
                return "EXIT_CLIMAX_YIN"
            if kind == "UPSH" and is_upsh:
                return "EXIT_CLIMAX_UPSH"
            if kind == "REV_TRUEYANG" and is_ty:
                return "EXIT_REV_TRUEYANG"
            return None
        return _fn

    results_map.append(_eval_cfg("M3_I9_CLIMAX_KLINE", "I9_POS_EXIT_CLIMAX_LATE_3X", "POS", dyn_exit_fn=_climax_exit_fn(3.0, True, "BOTH")))
    results_map.append(_eval_cfg("M3_I9_CLIMAX_KLINE", "I9_POS_EXIT_CLIMAX_ANYDAY_3X", "POS", dyn_exit_fn=_climax_exit_fn(3.0, False, "BOTH")))
    results_map.append(_eval_cfg("M3_I9_CLIMAX_KLINE", "I9_POS_EXIT_CLIMAX_LATE_25X", "POS", dyn_exit_fn=_climax_exit_fn(2.5, True, "BOTH")))
    results_map.append(_eval_cfg("M3_I9_CLIMAX_KLINE", "I9_POS_EXIT_FAKEYIN_LATE_3X", "POS", dyn_exit_fn=_climax_exit_fn(3.0, True, "YIN")))
    results_map.append(_eval_cfg("M3_I9_CLIMAX_KLINE", "I9_POS_EXIT_UPSH5_LATE_3X", "POS", dyn_exit_fn=_climax_exit_fn(3.0, True, "UPSH")))
    results_map.append(_eval_cfg("M3_I9_CLIMAX_KLINE", "I9_POS_EXIT_CLIMAX_S2S3_LATE_3X", "POS", dyn_exit_fn=_climax_exit_fn(3.0, True, "BOTH", ("S2", "S3"))))
    results_map.append(_eval_cfg("M3_I9_CLIMAX_KLINE", "I9_REV_EXIT_TRUEYANG_LATE_3X", "REV", dyn_exit_fn=_climax_exit_fn(3.0, True, "REV_TRUEYANG")))

    return {
        "m3_rows": rows,
        "cand_stats": cand_stats,
        "item4_event_study": item4_ev["event_table"],
        "item4_shifted_sigs": {"t0": item4_ev["s1_shifted_t0"], "vol": item4_ev["s1_shifted_vol"]},
        "counterfactuals_8_9": cf_8_9,
        "results_map": results_map,
    }
