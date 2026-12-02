#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 1 (Cross-Strategy Interactions, 6-Year Breakdown, Correlation, Cash-Day Protection)
& Module 2 (81-combo Holding-Period Plateau + S4_V2 10-Module LOFO & Pairwise Redundancy).
Zero accounting, purely causal.
"""
from __future__ import annotations

import itertools
import numpy as np
import pandas as pd

import _core_sim as cs
import _v32_sim_engine as vs


def _yearly_stats_for_res(ctx: dict, res: dict, strat_lbl: str, mode_lbl: str) -> list[dict]:
    env = ctx["env"]
    dates = env.dates
    tr = res["trades"]
    dr = res["daily_ret"]
    hf = res["held_frac"]
    T = env.T

    c3_r = np.zeros(T, dtype=np.float64)
    c3_r[1:] = env.c3c[1:] / env.c3c[:-1] - 1.0
    c1k_r = np.zeros(T, dtype=np.float64)
    c1k_r[1:] = env.c1000c[1:] / env.c1000c[:-1] - 1.0
    cnx_r = np.zeros(T, dtype=np.float64)
    cnx_r[1:] = env.chinext_c[1:] / env.chinext_c[:-1] - 1.0

    rows = []
    years = sorted({str(d)[:4] for d in dates})
    scopes = [(yr, f"{yr}-01-01", f"{yr}-12-31") for yr in years] + [
        ("IS_21_24", "2021-01-04", "2024-12-31"),
        ("OOS_25_26", "2025-01-01", "2026-11-27"),
        ("5Y_22_26", "2022-01-01", "2026-11-27"),
    ]
    for sc_nm, lo, hi in scopes:
        m = (dates >= lo) & (dates <= hi)
        if not m.any():
            continue
        p = dr[m]
        c3 = c3_r[m].copy()
        c1k = c1k_r[m].copy()
        cnx = cnx_r[m].copy()
        if lo == "2021-01-04":
            c3[0] = 0.0; c1k[0] = 0.0; cnx[0] = 0.0
        nav = np.cumprod(1.0 + p)
        mult = float(nav[-1])
        ret_pct = (mult - 1.0) * 100.0
        pk = np.maximum.accumulate(np.r_[1.0, nav])
        mdd = float(np.min(np.r_[1.0, nav] / np.maximum(pk, 1e-12) - 1.0)) * 100.0

        c3_ret = (float(np.cumprod(1.0 + c3)[-1]) - 1.0) * 100.0
        c1k_ret = (float(np.cumprod(1.0 + c1k)[-1]) - 1.0) * 100.0
        cnx_ret = (float(np.cumprod(1.0 + cnx)[-1]) - 1.0) * 100.0

        skip0 = 1 if lo == "2021-01-04" else 0
        h_s = hf[m][skip0:]
        cash_m = (h_s == 0.0)
        cash_days = int(cash_m.sum())
        tot_days = int(len(h_s))
        c3_cash = (float(np.prod(1.0 + c3[skip0:][cash_m])) - 1.0) * 100.0 if cash_days > 0 else 0.0
        cnx_cash = (float(np.prod(1.0 + cnx[skip0:][cash_m])) - 1.0) * 100.0 if cash_days > 0 else 0.0

        sub = tr[(tr["signal_date"] >= lo) & (tr["signal_date"] <= hi)] if not tr.empty else tr
        n_tr = int(len(sub))
        wr = float((sub["ret"] > 0).mean() * 100.0) if n_tr else None
        mean_r = float(sub["ret"].mean() * 100.0) if n_tr else None
        rows.append({
            "strategy": strat_lbl, "mode": mode_lbl, "scope": sc_nm,
            "n_trades": n_tr, "win_rate_pct": round(wr, 1) if wr is not None else None,
            "mean_ret_pct": round(mean_r, 2) if mean_r is not None else None,
            "mult": round(mult, 3), "ret_pct": round(ret_pct, 2), "mdd_pct": round(mdd, 2),
            "csi300_ret_pct": round(c3_ret, 2), "excess_csi300_pct": round(ret_pct - c3_ret, 2),
            "csi1000_ret_pct": round(c1k_ret, 2), "chinext_ret_pct": round(cnx_ret, 2),
            "total_days": tot_days, "cash_days": cash_days,
            "cash_pct": round(cash_days / max(tot_days, 1) * 100.0, 1),
            "cash_days_csi300_pct": round(c3_cash, 2),
            "cash_days_chinext_pct": round(cnx_cash, 2),
        })
    return rows


def run_module1(ctx: dict, base_b: dict, base_a: dict) -> dict:
    """Run all 5 parts of Module 1 and return rows + summary dict."""
    rows: list[dict] = []
    sp = vs.V32_SPEC

    def _run_both(grp: str, nm: str, **kw):
        rb, eb = vs.sim_v32(ctx, mode="PURE_TIME_NO_SL", base_res=base_b, **kw)
        ra, ea = vs.sim_v32(ctx, mode="PEAK_IN_WINDOW", base_res=base_a, **kw)
        rows.append(vs.flatten_metrics_row(grp, nm, "Mode_B", eb))
        rows.append(vs.flatten_metrics_row(grp, nm, "Mode_A", ea))
        return rb, eb, ra, ea

    # Baseline V3.2_BASE
    _run_both("M1_BASE", "V32_BASE", strat_spec=sp, arbiter_mode="IDLE_FILLER", yield_rule="R2",
              s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip")

    # 1.1 Arbitration order comparison
    arb_cfgs = [
        ("ARB_A3B_IDLE_FILLER_BASE", "IDLE_FILLER", "R2"),
        ("ARB_A3B_EQUAL_R2", "A3b_EQUAL", "R2"),
        ("ARB_A3B_EQUAL_R0", "A3b_EQUAL", "R0"),
        ("ARB_P_S1_S3_S2_S4_R2", "P_S1_S3_S2_S4", "R2"),
        ("ARB_P_S3_S1_S2_S4_R2", "P_S3_S1_S2_S4", "R2"),
        ("ARB_P_S1_S2_S3_S4_R2", "P_S1_S2_S3_S4", "R2"),
        ("ARB_P_S1_S3_S2_S4_R0", "P_S1_S3_S2_S4", "R0"),
        ("ARB_P_S3_S1_S2_S4_R0", "P_S3_S1_S2_S4", "R0"),
    ]
    for nm, arb, yr in arb_cfgs:
        _run_both("M1_1_ARBITER", nm, strat_spec=sp, arbiter_mode=arb, yield_rule=yr,
                  s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip")

    # 1.2 Same-strategy 1-8d higher-score swap (standalone + V3.2 merged)
    for fam in ("S1", "S2", "S3", "S4"):
        sub_sp = {fam: sp[fam]}
        s5a_f = (fam,) if fam in ("S1", "S2", "S3") else ()
        _run_both("M1_2_SWAP_STANDALONE", f"{fam}_NOSWAP", strat_spec=sub_sp, arbiter_mode="IDLE_FILLER",
                  yield_rule="R0", s5a_target_fams=s5a_f, s5a_mode="skip" if s5a_f else None, swap_fams=())
        _run_both("M1_2_SWAP_STANDALONE", f"{fam}_SWAP1_8D_GAPM3", strat_spec=sub_sp, arbiter_mode="IDLE_FILLER",
                  yield_rule="R0", s5a_target_fams=s5a_f, s5a_mode="skip" if s5a_f else None,
                  swap_fams=(fam,), swap_min_gap=-3.0)
        _run_both("M1_2_SWAP_STANDALONE", f"{fam}_SWAP1_8D_ANYGAP", strat_spec=sub_sp, arbiter_mode="IDLE_FILLER",
                  yield_rule="R0", s5a_target_fams=s5a_f, s5a_mode="skip" if s5a_f else None,
                  swap_fams=(fam,), swap_min_gap=None)

    for lbl, sfams, mgap in [
        ("V32_SWAP_S1_GAPM3", ("S1",), -3.0),
        ("V32_SWAP_S1_ANYGAP", ("S1",), None),
        ("V32_SWAP_S2_GAPM3", ("S2",), -3.0),
        ("V32_SWAP_S3_GAPM3", ("S3",), -3.0),
        ("V32_SWAP_S4_GAPM3", ("S4",), -3.0),
        ("V32_SWAP_S1_S3_GAPM3", ("S1", "S3"), -3.0),
        ("V32_SWAP_ALL4_GAPM3", ("S1", "S2", "S3", "S4"), -3.0),
        ("V32_SWAP_ALL4_ANYGAP", ("S1", "S2", "S3", "S4"), None),
    ]:
        _run_both("M1_2_SWAP_V32", lbl, strat_spec=sp, arbiter_mode="IDLE_FILLER", yield_rule="R2",
                  s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", swap_fams=sfams, swap_min_gap=mgap)

    # 1.3 Cross-strategy yield expansion (S2 weak yield -> S1 / S3)
    yield_cfgs = [
        ("YIELD_BASE_S4_R2_ONLY", "R2", None, 0.0, 1),
        ("YIELD_NONE_R0", "R0", None, 0.0, 1),
        ("YIELD_S2_LOSS_TO_S1_S3", "R2", "S1_S3", 0.0, 1),
        ("YIELD_S2_LOSS3_TO_S1_S3", "R2", "S1_S3", -0.03, 1),
        ("YIELD_S2_WEAK2_TO_S1_S3", "R2", "S1_S3", 0.02, 1),
        ("YIELD_S2_D3LOSS_TO_S1_S3", "R2", "S1_S3", 0.0, 3),
        ("YIELD_S2_ALL_TO_S1_S3", "R2", "S1_S3", 99.0, 1),
        ("YIELD_S2_LOSS_TO_S1_ONLY", "R2", "S1", 0.0, 1),
        ("YIELD_S2_LOSS_TO_S3_ONLY", "R2", "S3", 0.0, 1),
        ("YIELD_S2_ALL_TO_S1_ONLY", "R2", "S1", 99.0, 1),
    ]
    for nm, yr, s2yr, s2thr, s2md in yield_cfgs:
        _run_both("M1_3_YIELD", nm, strat_spec=sp, arbiter_mode="IDLE_FILLER", yield_rule=yr,
                  s2_yield_rule=s2yr, s2_yield_thr=s2thr, s2_yield_min_days=s2md,
                  s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip")

    # 1.4 s5a_strict per-strategy ablation (skip vs pen -10 / -15)
    _run_both("M1_4_S5A_ABL", "S5A_NONE", strat_spec=sp, arbiter_mode="IDLE_FILLER", yield_rule="R2",
              s5a_target_fams=(), s5a_mode=None)
    for tgt_nm, tgt_fams in [
        ("S2_ONLY", ("S2",)),
        ("S3_ONLY", ("S3",)),
        ("S1_ONLY", ("S1",)),
        ("S4_ONLY", ("S4",)),
        ("S2_S3", ("S2", "S3")),
        ("S1_S2_S3_BASE", ("S1", "S2", "S3")),
        ("S1_S2_S3_S4", ("S1", "S2", "S3", "S4")),
    ]:
        _run_both("M1_4_S5A_ABL", f"S5A_SKIP_{tgt_nm}", strat_spec=sp, arbiter_mode="IDLE_FILLER", yield_rule="R2",
                  s5a_target_fams=tgt_fams, s5a_mode="skip")
        for pen_v in (10, 15):
            _run_both("M1_4_S5A_ABL", f"S5A_PEN{pen_v}_{tgt_nm}", strat_spec=sp, arbiter_mode="IDLE_FILLER", yield_rule="R2",
                      s5a_target_fams=tgt_fams, s5a_mode="pen", s5a_pen=pen_v)

    # 1.5 6-year breakdown + cash-day benchmark protection + 4-strategy daily return correlation
    yearly_rows: list[dict] = []
    standalone_b_ret: dict[str, np.ndarray] = {}
    standalone_a_ret: dict[str, np.ndarray] = {}
    standalone_b_held: dict[str, np.ndarray] = {}

    for fam in ("S1", "S2", "S3", "S4"):
        sub_sp = {fam: sp[fam]}
        s5f = (fam,) if fam in ("S1", "S2", "S3") else ()
        rb_s, _ = vs.sim_v32(ctx, strat_spec=sub_sp, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER",
                             yield_rule="R0", s5a_target_fams=s5f, s5a_mode="skip" if s5f else None)
        ra_s, _ = vs.sim_v32(ctx, strat_spec=sub_sp, mode="PEAK_IN_WINDOW", arbiter_mode="IDLE_FILLER",
                             yield_rule="R0", s5a_target_fams=s5f, s5a_mode="skip" if s5f else None)
        standalone_b_ret[fam] = rb_s["daily_ret"]
        standalone_a_ret[fam] = ra_s["daily_ret"]
        standalone_b_held[fam] = rb_s["held_frac"]
        yearly_rows.extend(_yearly_stats_for_res(ctx, rb_s, f"{fam}_STANDALONE", "Mode_B"))
        yearly_rows.extend(_yearly_stats_for_res(ctx, ra_s, f"{fam}_STANDALONE", "Mode_A"))

    yearly_rows.extend(_yearly_stats_for_res(ctx, base_b, "V32_BASE", "Mode_B"))
    yearly_rows.extend(_yearly_stats_for_res(ctx, base_a, "V32_BASE", "Mode_A"))

    # 4-strategy daily correlation matrices (full 2021-2026 & 5Y 2022-2026)
    dates = ctx["env"].dates
    m5y = (dates >= "2022-01-01") & (dates <= "2026-11-27")
    df_b_full = pd.DataFrame(standalone_b_ret)
    df_b_5y = df_b_full.loc[m5y]
    df_a_5y = pd.DataFrame(standalone_a_ret).loc[m5y]
    corr_b_full = df_b_full.corr().round(4).to_dict()
    corr_b_5y = df_b_5y.corr().round(4).to_dict()
    corr_a_5y = df_a_5y.corr().round(4).to_dict()

    # Active-day overlap matrix (Mode B)
    overlap_mat = {}
    for f1 in ("S1", "S2", "S3", "S4"):
        overlap_mat[f1] = {}
        h1 = standalone_b_held[f1][m5y] > 0
        for f2 in ("S1", "S2", "S3", "S4"):
            h2 = standalone_b_held[f2][m5y] > 0
            overlap_mat[f1][f2] = int((h1 & h2).sum())

    return {
        "m1_rows": rows,
        "yearly_rows": yearly_rows,
        "corr_b_full": corr_b_full,
        "corr_b_5y": corr_b_5y,
        "corr_a_5y": corr_a_5y,
        "active_overlap_5y": overlap_mat,
    }


def _sdict_from_e4(ctx: dict, sub: pd.DataFrame, score_arr: np.ndarray, thr: int) -> dict[int, list[dict]]:
    env = ctx["env"]
    T, tk2m = env.T, ctx["tk2m"]
    m = score_arr >= thr
    if not m.any():
        return {}
    ta = sub["ts"].to_numpy(int)[m]
    tka = sub["ticker"].to_numpy(str)[m]
    sca = score_arr[m]
    r20a = sub["r20v"].to_numpy(float)[m]
    d_map: dict[int, list[dict]] = {}
    for k in range(len(ta)):
        ts, tk = int(ta[k]), str(tka[k])
        if tk not in tk2m:
            continue
        m_idx = tk2m[tk]
        ent_t = ts + 1
        ok_b, gap_pct = False, 0.0
        if ent_t < T:
            ok_px = bool(env.ht[ent_t, m_idx] and env.buy_d[ent_t, m_idx] and np.isfinite(env.ao[ent_t, m_idx]) and env.ao[ent_t, m_idx] > 0)
            px_e = float(env.ao[ent_t, m_idx]) if ok_px else np.nan
            pac_v = float(env.pac[ent_t, m_idx])
            ref_px = pac_v if (np.isfinite(pac_v) and pac_v > 0) else float(env.ac_ff[ts, m_idx])
            if ok_px and np.isfinite(ref_px) and ref_px > 0:
                gap = px_e / ref_px - 1.0
                ok_b = not (gap > 0.08 or (r20a[k] > 0.0 and gap > 0.05))
                gap_pct = round(gap * 100.0, 2)
        d_map.setdefault(ts, []).append({
            "m": m_idx, "score": int(sca[k]), "rank": 1, "buyable_next": ok_b,
            "gap_pct": gap_pct, "name": tk, "sw2": "NA",
        })
    for ts, lst in d_map.items():
        lst.sort(key=lambda x: (x["score"], -x["m"]), reverse=True)
        for rk, it in enumerate(lst, 1):
            it["rank"] = rk
    return d_map


def run_module2(ctx: dict, base_b: dict, base_a: dict) -> dict:
    """Run Module 2: 81-combo holding-period plateau & S4_BEAR_V2 10-module ablation/redundancy."""
    rows: list[dict] = []

    # 2.1 Joint Holding-Period Plateau: S1(20/30/40) x S2(10/15/20) x S3(10/15/20) x S4(15/20/25)
    grid = list(itertools.product((20, 30, 40), (10, 15, 20), (10, 15, 20), (15, 20, 25)))
    plateau_b = []
    plateau_a = []
    for h1, h2, h3, h4 in grid:
        sp_g = {"S1": ("S1", 133, h1), "S2": ("S2", 91, h2), "S3": ("S3", 118, h3), "S4": ("S4_BEAR_V2", 118, h4)}
        nm = f"H_S1_{h1}_S2_{h2}_S3_{h3}_S4_{h4}"
        _, eb = vs.sim_v32(ctx, strat_spec=sp_g, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER",
                           yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", base_res=base_b)
        _, ea = vs.sim_v32(ctx, strat_spec=sp_g, mode="PEAK_IN_WINDOW", arbiter_mode="IDLE_FILLER",
                           yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", base_res=base_a)
        ext = {"h1": h1, "h2": h2, "h3": h3, "h4": h4}
        rows.append(vs.flatten_metrics_row("M2_1_HOLD_PLATEAU", nm, "Mode_B", eb, ext))
        rows.append(vs.flatten_metrics_row("M2_1_HOLD_PLATEAU", nm, "Mode_A", ea, ext))
        plateau_b.append((h1, h2, h3, h4, eb["IS"]["mult"], eb["OOS"]["mult"], eb["5Y"]["mult"], eb["5Y"]["mdd_pct"], eb["5Y"]["ex_top3_mult"]))
        plateau_a.append((h1, h2, h3, h4, ea["IS"]["mult"], ea["OOS"]["mult"], ea["5Y"]["mult"], ea["5Y"]["mdd_pct"]))

    pb_df = pd.DataFrame(plateau_b, columns=["h1", "h2", "h3", "h4", "IS_B", "OOS_B", "5Y_B", "MDD_B", "EX3_B"])
    pa_df = pd.DataFrame(plateau_a, columns=["h1", "h2", "h3", "h4", "IS_A", "OOS_A", "5Y_A", "MDD_A"])
    plateau_summary = {
        "n_combos": len(grid),
        "Mode_B_IS_p10_p50_p90": [round(float(np.percentile(pb_df["IS_B"], p)), 3) for p in (10, 50, 90)],
        "Mode_B_OOS_p10_p50_p90": [round(float(np.percentile(pb_df["OOS_B"], p)), 3) for p in (10, 50, 90)],
        "Mode_B_5Y_p10_p50_p90": [round(float(np.percentile(pb_df["5Y_B"], p)), 3) for p in (10, 50, 90)],
        "Mode_B_pct_beat_V3_BASE_both_ISOOS": round(float(((pb_df["IS_B"] > 1.107) & (pb_df["OOS_B"] > 1.162)).mean() * 100.0), 1),
        "Mode_B_pct_IS_ge2_OOS_ge2": round(float(((pb_df["IS_B"] >= 2.0) & (pb_df["OOS_B"] >= 2.0)).mean() * 100.0), 1),
        "Mode_B_top5": pb_df.sort_values("5Y_B", ascending=False).head(5).to_dict(orient="records"),
        "Mode_A_5Y_p10_p50_p90": [round(float(np.percentile(pa_df["5Y_A"], p)), 1) for p in (10, 50, 90)],
    }

    # 2.2 S4_BEAR_V2 10-Module Ablation, Correlation, Pairwise Drop (45 pairs) & 2x2 Interaction
    e4 = ctx["e4_df"].copy()
    v2_cols = ["b_sc20", "b_ux20", "b_us60", "b_i3", "b_s2d", "b_crw", "b_ign", "b_trpos", "b_clm", "b_br"]

    # Attach 20d causal return on e4_df for correlation & 2x2 interaction tables
    env = ctx["env"]
    tk2m = ctx["tk2m"]
    c_b, c_s = 0.00125, 0.00175
    fwd20 = np.full(len(e4), np.nan, dtype=np.float64)
    buy_ok_e4 = np.zeros(len(e4), dtype=bool)
    for idx_r, r in enumerate(e4.itertuples(index=False)):
        tk = str(r.ticker)
        if tk not in tk2m:
            continue
        m_i = tk2m[tk]
        et = int(r.ts) + 1
        if et >= env.T - 1:
            continue
        if not (env.ht[et, m_i] and env.buy_d[et, m_i] and np.isfinite(env.ao[et, m_i]) and env.ao[et, m_i] > 0):
            continue
        px_e = float(env.ao[et, m_i])
        pac_v = float(env.pac[et, m_i])
        ref_px = pac_v if (np.isfinite(pac_v) and pac_v > 0) else float(env.ac_ff[int(r.ts), m_i])
        if not (np.isfinite(ref_px) and ref_px > 0):
            continue
        gap = px_e / ref_px - 1.0
        if gap > 0.08 or (float(r.r20v) > 0.0 and gap > 0.05):
            continue
        xt = et + 20
        while xt < env.T and not (env.ht[xt, m_i] and env.sell_d[xt, m_i] and np.isfinite(env.ao[xt, m_i]) and env.ao[xt, m_i] > 0):
            xt += 1
        if xt < env.T:
            buy_ok_e4[idx_r] = True
            fwd20[idx_r] = (float(env.ao[xt, m_i]) * (1.0 - c_s)) / (px_e * (1.0 + c_b)) - 1.0
    e4["fwd20"] = fwd20
    e4_b = e4[buy_ok_e4].copy()
    e4_corr = e4_b[v2_cols].corr().round(3).to_dict()

    # Flag high-correlation pairs |r| >= 0.25
    high_corr_pairs = []
    for c1, c2 in itertools.combinations(v2_cols, 2):
        rv = float(e4_b[c1].corr(e4_b[c2]))
        if abs(rv) >= 0.20:
            high_corr_pairs.append({"f1": c1, "f2": c2, "corr": round(rv, 3)})

    # Single-factor LOFO in BOTH S4 standalone and V3.2 integrated
    sc_base = e4["sc_v2"].to_numpy(np.int32)
    sd_base = _sdict_from_e4(ctx, e4, sc_base, 118)
    _, eb_s4_0 = vs.sim_v32(ctx, strat_spec={"S4": ("CUSTOM", 118, 20)}, mode="PURE_TIME_NO_SL",
                            arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_mode=None, sigs_override={"CUSTOM": sd_base})
    _, ea_s4_0 = vs.sim_v32(ctx, strat_spec={"S4": ("CUSTOM", 118, 20)}, mode="PEAK_IN_WINDOW",
                            arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_mode=None, sigs_override={"CUSTOM": sd_base})
    rows.append(vs.flatten_metrics_row("M2_2_S4_LOFO_STANDALONE", "S4_V2_FULL_118", "Mode_B", eb_s4_0))
    rows.append(vs.flatten_metrics_row("M2_2_S4_LOFO_STANDALONE", "S4_V2_FULL_118", "Mode_A", ea_s4_0))

    lofo_impact = []
    for col in v2_cols:
        sub_sc = sc_base - e4[col].to_numpy(np.int32)
        mw = int(round(e4[e4["sc_v2"] >= 118][col].mean()))
        t_adj = 118 - mw
        sd = _sdict_from_e4(ctx, e4, sub_sc, t_adj)
        _, eb_s = vs.sim_v32(ctx, strat_spec={"S4": ("CUSTOM", t_adj, 20)}, mode="PURE_TIME_NO_SL",
                              arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_mode=None, sigs_override={"CUSTOM": sd})
        _, ea_s = vs.sim_v32(ctx, strat_spec={"S4": ("CUSTOM", t_adj, 20)}, mode="PEAK_IN_WINDOW",
                              arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_mode=None, sigs_override={"CUSTOM": sd})
        rows.append(vs.flatten_metrics_row("M2_2_S4_LOFO_STANDALONE", f"DROP_{col}_adj{t_adj}", "Mode_B", eb_s, {"dropped": col, "adj_thr": t_adj}))
        rows.append(vs.flatten_metrics_row("M2_2_S4_LOFO_STANDALONE", f"DROP_{col}_adj{t_adj}", "Mode_A", ea_s, {"dropped": col, "adj_thr": t_adj}))

        sp_m = {"S1": ("S1", 133, 40), "S2": ("S2", 91, 10), "S3": ("S3", 118, 10), "S4": ("CUSTOM", t_adj, 20)}
        sigs_m = {**ctx["sigs"], "CUSTOM": sd}
        _, eb_v = vs.sim_v32(ctx, strat_spec=sp_m, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER",
                              yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
                              sigs_override=sigs_m, base_res=base_b)
        _, ea_v = vs.sim_v32(ctx, strat_spec=sp_m, mode="PEAK_IN_WINDOW", arbiter_mode="IDLE_FILLER",
                              yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
                              sigs_override=sigs_m, base_res=base_a)
        rows.append(vs.flatten_metrics_row("M2_2_S4_LOFO_V32", f"V32_DROP_{col}_adj{t_adj}", "Mode_B", eb_v, {"dropped": col, "adj_thr": t_adj}))
        rows.append(vs.flatten_metrics_row("M2_2_S4_LOFO_V32", f"V32_DROP_{col}_adj{t_adj}", "Mode_A", ea_v, {"dropped": col, "adj_thr": t_adj}))
        lofo_impact.append({
            "module": col, "mean_w": mw, "adj_thr": t_adj,
            "S4_IS_B": eb_s["IS"]["mult"], "S4_OOS_B": eb_s["OOS"]["mult"], "S4_5Y_B": eb_s["5Y"]["mult"],
            "V32_IS_B": eb_v["IS"]["mult"], "V32_OOS_B": eb_v["OOS"]["mult"], "V32_5Y_B": eb_v["5Y"]["mult"],
            "V32_5Y_A": ea_v["5Y"]["mult"],
        })

    # All 45 Pairwise Leave-Two-Out ablations on S4 standalone + suspect subsets in V3.2
    pair_rows = []
    for c1, c2 in itertools.combinations(v2_cols, 2):
        sub_sc = sc_base - e4[c1].to_numpy(np.int32) - e4[c2].to_numpy(np.int32)
        mw12 = int(round(e4[e4["sc_v2"] >= 118][[c1, c2]].sum(axis=1).mean()))
        t_adj = 118 - mw12
        sd = _sdict_from_e4(ctx, e4, sub_sc, t_adj)
        _, eb_p = vs.sim_v32(ctx, strat_spec={"S4": ("CUSTOM", t_adj, 20)}, mode="PURE_TIME_NO_SL",
                              arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_mode=None, sigs_override={"CUSTOM": sd})
        rows.append(vs.flatten_metrics_row("M2_2_S4_PAIR_DROP", f"DROP_{c1}__{c2}_adj{t_adj}", "Mode_B", eb_p))
        pair_rows.append({
            "pair": f"{c1}+{c2}", "adj_thr": t_adj,
            "IS_B": eb_p["IS"]["mult"], "OOS_B": eb_p["OOS"]["mult"], "5Y_B": eb_p["5Y"]["mult"],
            "dIS_vs_full": round(eb_p["IS"]["mult"] - eb_s4_0["IS"]["mult"], 3),
            "dOOS_vs_full": round(eb_p["OOS"]["mult"] - eb_s4_0["OOS"]["mult"], 3),
        })

    # Key 3-factor subset redundancy checks (e.g., dropping weak/marginal modules together)
    triple_tests = [
        ("DROP_ux20_us60_br", ["b_ux20", "b_us60", "b_br"]),
        ("DROP_us60_ign_br", ["b_us60", "b_ign", "b_br"]),
        ("DROP_ux20_trpos_br", ["b_ux20", "b_trpos", "b_br"]),
        ("DROP_sc20_i3_s2d_CORE", ["b_sc20", "b_i3", "b_s2d"]),
    ]
    triple_rows = []
    for tnm, cols_t in triple_tests:
        sub_sc = sc_base - e4[cols_t].sum(axis=1).to_numpy(np.int32)
        mw_t = int(round(e4[e4["sc_v2"] >= 118][cols_t].sum(axis=1).mean()))
        t_adj = 118 - mw_t
        sd = _sdict_from_e4(ctx, e4, sub_sc, t_adj)
        _, eb_t = vs.sim_v32(ctx, strat_spec={"S4": ("CUSTOM", t_adj, 20)}, mode="PURE_TIME_NO_SL",
                              arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_mode=None, sigs_override={"CUSTOM": sd})
        sp_m = {"S1": ("S1", 133, 40), "S2": ("S2", 91, 10), "S3": ("S3", 118, 10), "S4": ("CUSTOM", t_adj, 20)}
        _, eb_vt = vs.sim_v32(ctx, strat_spec=sp_m, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER",
                               yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip",
                               sigs_override={**ctx["sigs"], "CUSTOM": sd}, base_res=base_b)
        rows.append(vs.flatten_metrics_row("M2_2_S4_TRIPLE_DROP", tnm, "Mode_B", eb_t))
        rows.append(vs.flatten_metrics_row("M2_2_S4_TRIPLE_V32", f"V32_{tnm}", "Mode_B", eb_vt))
        triple_rows.append({
            "name": tnm, "adj_thr": t_adj,
            "S4_IS_B": eb_t["IS"]["mult"], "S4_OOS_B": eb_t["OOS"]["mult"], "S4_5Y_B": eb_t["5Y"]["mult"],
            "V32_IS_B": eb_vt["IS"]["mult"], "V32_OOS_B": eb_vt["OOS"]["mult"], "V32_5Y_B": eb_vt["5Y"]["mult"],
        })

    # Key 2x2 interaction contingency on e4_b forward 20d returns
    inter_pairs = [("b_sc20", "b_i3", 10, 1), ("b_sc20", "b_s2d", 10, 4),
                   ("b_crw", "b_clm", 7, 0), ("b_ux20", "b_us60", 4, 1), ("b_ign", "b_trpos", 7, 0)]
    inter_2x2 = []
    for f1, f2, c1_cut, c2_cut in inter_pairs:
        for per_lbl, sub_p in [("IS", e4_b[e4_b["date"] <= "2024-12-31"]), ("OOS", e4_b[e4_b["date"] >= "2025-01-01"])]:
            h1 = sub_p[f1] >= c1_cut if f1 != "b_clm" else sub_p[f1] == 0
            h2 = sub_p[f2] >= c2_cut if f2 != "b_clm" else sub_p[f2] == 0
            cells = {}
            for k1, m1 in [("H", h1), ("L", ~h1)]:
                for k2, m2 in [("H", h2), ("L", ~h2)]:
                    s_cell = sub_p[m1 & m2]["fwd20"]
                    cells[f"{k1}{k2}"] = {"n": int(len(s_cell)), "mean_pct": round(float(s_cell.mean() * 100.0), 2) if len(s_cell) else None}
            inter_2x2.append({"pair": f"{f1}x{f2}", "period": per_lbl, **cells})

    return {
        "m2_rows": rows,
        "plateau_summary": plateau_summary,
        "s4_corr": e4_corr,
        "s4_high_corr_pairs": high_corr_pairs,
        "s4_lofo": lofo_impact,
        "s4_pair_drop_top_improve": sorted(pair_rows, key=lambda x: x["dIS_vs_full"] + x["dOOS_vs_full"], reverse=True)[:8],
        "s4_triple_drop": triple_rows,
        "s4_inter_2x2": inter_2x2,
    }
