#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""group_a_youzi_exit.py — Group A: Youzi leader crash, spiral break, momentum decay & consensus-to-divergence exits."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from audit_features import (
    ANCHORS_12, B1_SPEC, E0_EXIT, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    build_l45_queue, rss_mb, score_l41_scheme, slice_d15_metrics,
)
from audit_sim import (
    eval_daily_ew_signals, eval_paired_exit_only, perturb_ex_cfg, run_group_a_sim, sample_ex_mults,
)
from l46_final_schemes import (
    FROZEN_FINAL_SPECS, apply_final_scheme, perturb_final_spec, sample_mc_world,
)

OUT_DIR = __import__("pathlib").Path(__file__).resolve().parent


def build_group_a_specs() -> dict[str, dict[str, Any]]:
    base = {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09}
    def _x(label: str, mode: str, **kw: Any) -> dict[str, Any]:
        return {"label": label, "cfg": {**base, "mode": mode, **kw}}

    return {
        "E0_BASE": _x("Frozen L4.6 E0 (ThickTrail 20%/9% + ZT-Ride 3d)", "e0_base"),
        "XA1_Naked": _x("XA1: Same-SW2 >=2B leader CRASH_HARD -> t+1o", "xa1_naked"),
        "XA2_Naked3B": _x("XA2: Same-SW2 >=3B leader CRASH_HARD -> t+1o", "xa2_naked3b"),
        "XA3_FineTheme": _x("XA3: Same FineTheme >=2B leader CRASH_HARD -> t+1o", "xa3_finetheme"),
        "XB1_OwnWeak": _x("XB1: SW2 >=2B leader CRASH_HARD + OwnWeak(c<MA5|ret<=-2%)", "xb1_ownweak", own_ret_th=-0.02),
        "XB2_ProfitLock": _x("XB2: SW2 >=2B leader crash + age>=3 + ProfitLock", "xb2_profitlock", pl_ret=0.06, pl_pk=0.12, pl_dd=0.05),
        "XB3_Echelon": _x("XB3: Echelon>=2 crash OR mkt_pzt_nuke>=20%+leader crash", "xb3_echelon", pzt_nuke_th=0.20),
        "XB4_DomOnly": _x("XB4: XB1_OwnWeak domestic only (exempt US)", "xb4_domonly", own_ret_th=-0.02),
        "XB5_TightTrail": _x("XB5: Leader crash tightens ThickTrail(10%/5%+MA5)", "xb5_tighttrail", tight_pk=0.10, tight_dd=0.05),
        "XB6_ShortClock": _x("XB6: Leader crash on age>=4 + flat/losing(<=2%) & <MA5", "xb6_shortclock", xb6_age=4, xb6_ret=0.02),
        "XC1_True3B_YinCrash": _x("XC1: SW2 >=3B turn leader limit-down or gap<=-5%+red<=-7%", "xc1_true3b_yincrash"),
        "XC1_FT_True3B": _x("XC1_FT: FineTheme >=3B turn leader YinCrash", "xc1_ft_true3b"),
        "XC2_SpiralBreak_2D": _x("XC2: SW2 highest turn leader 2d fall + ZT >=3->=1", "xc2_spiralbreak_2d"),
        "XC3_BrkNuke_CloseGreen": _x("XC3: SW2 >=2B turn leader touch-ZT nuke >=8% & red", "xc3_brknuke_neg"),
        "XC4_Resonance_OwnWeak": _x("XC4: (XC1|XC2) + OwnWeak(<MA5|ret<=-2%)", "xc4_res_ownweak", own_ret_th=-0.02),
        "XC5_DomOnly_Resonance": _x("XC5: XC4 domestic only + Trap2(skip if sw2_zt>=2)", "xc5_dom_res_trap2", own_ret_th=-0.02),
        "XM1a_DecayCut": _x("XM1a: age>=4 r3<=0 & ret<=1% & <MA5 & sec weak -> cut", "xm1a_decay_cut", xm1_min_age=4, xm1_max_ret=0.01, xm1_rk5=0.50),
        "XM1b_DecayPlusExtend": _x("XM1b: XM1a decay cut + strong 5d & sec breadth extend", "xm1b_decay_extend", xm1_min_age=4, xm1_max_ret=0.01, xm1_rk5=0.50, xm1_ext_r5=0.05, xm1_max_ext=5),
        "XM1c_ExtendOnly": _x("XM1c: Strong 5d momentum & sec breadth extend only", "xm1c_extend_only", xm1_ext_r5=0.05, xm1_max_ext=5),
        "XM2a_WaveEnd_OwnWeak": _x("XM2a: WaveAge>=5+SecBigDiv+OwnWeak OR MktBigDiv", "xm2a_wave_end", wm_age=5, sec_amt_th=1.35, mkt_amt_th=1.20, mkt_adv_th=0.35, mkt_brk_th=0.35, pzt_nuke_th=0.20, mkt_nuke_th=0.15, own_ret_th=-0.02),
        "XM2b_MktBigDiv_Cut": _x("XM2b: Market BigDiv + <MA5 & ret<=-2%", "xm2b_mkt_bigdiv", mkt_amt_th=1.20, mkt_adv_th=0.35, mkt_brk_th=0.35, pzt_nuke_th=0.20, mkt_nuke_th=0.15, own_ret_th=-0.02),
        "XD1_SectorConsToDiv": _x("XD1: Gain-agnostic Sector ConsToDiv (p5>=3% -> vol+wash+neg)", "xd1_sec_constodiv", c2d_sec_p5=0.03, c2d_sec_amt=1.25, c2d_sec_wash=0.25),
        "XD2_MarketConsToDiv": _x("XD2: Gain-agnostic Market ConsToDiv (amt>=1.05x, adv<32%, nuke)", "xd2_mkt_constodiv", c2d_mkt_amt=1.05, c2d_mkt_adv=0.32, c2d_mkt_nuke=0.10, c2d_mkt_brk=0.35),
        "XD2b_MktConsToDiv_Weak": _x("XD2b: Market ConsToDiv + OwnWeakOpen(<open|<MA5|ret<=-1.5%)", "xd2b_mkt_constodiv_weak", c2d_mkt_amt=1.05, c2d_mkt_adv=0.32, c2d_mkt_nuke=0.10, c2d_mkt_brk=0.35, own_ret_th=-0.015),
        "XD3a_Combined_Pure": _x("XD3a: Gain-agnostic (XD1 | XD2 | XC2)", "xd3a_combined_pure", c2d_sec_p5=0.03, c2d_sec_amt=1.25, c2d_sec_wash=0.25, c2d_mkt_amt=1.05, c2d_mkt_adv=0.32, c2d_mkt_nuke=0.10, c2d_mkt_brk=0.35),
        "XD3b_Combined_Weak": _x("XD3b: (XD1 | XD2 | XC1 | XC2) + OwnWeak", "xd3b_combined_weak", c2d_sec_p5=0.03, c2d_sec_amt=1.25, c2d_sec_wash=0.25, c2d_mkt_amt=1.05, c2d_mkt_adv=0.32, c2d_mkt_nuke=0.10, c2d_mkt_brk=0.35, own_ret_th=-0.02),
        "XD3c_DomOnly_Div": _x("XD3c: XD3b domestic only (exempt US)", "xd3c_dom_only", c2d_sec_p5=0.03, c2d_sec_amt=1.25, c2d_sec_wash=0.25, c2d_mkt_amt=1.05, c2d_mkt_adv=0.32, c2d_mkt_nuke=0.10, c2d_mkt_brk=0.35, own_ret_th=-0.02),
    }


def compute_wave_duration_stats(ctx: dict[str, Any], yctx: dict[str, Any], tr_base: pd.DataFrame) -> dict[str, Any]:
    """Compute empirical SW2 wave durations and L4.6 trades' wave_age by branch."""
    wa = yctx["sw2_wave_age"]
    peaks = wa[:-1][(wa[:-1] > 0) & (wa[1:] == 0)]
    multi = peaks[peaks >= 2]
    b = ctx["b"]
    px = b["px"]
    sw2_idx = yctx["sw2_idx"]
    sw2_unk = yctx["sw2_unk"]
    br_stats = []
    for br, g in tr_base.groupby("strat"):
        ent_ages, ex_ages, p5_rets = [], [], []
        for r in g.itertuples(index=False):
            m = int(px["c2m"][str(r.code).zfill(6)])
            st = int(r.sig_t)
            et = int(r.ent_t)
            xt = min(int(r.ex_t), int(px["T"]) - 1)
            sk = int(sw2_idx[st, m])
            if 0 <= sk < px["N"] and sk != sw2_unk:
                ent_ages.append(int(wa[st, sk]))
                ex_ages.append(int(wa[xt, sk]))
                p5_rets.append(float(yctx["sw2_prev5_ret"][st, sk] * 100.0))
        br_stats.append({
            "branch": str(br), "n": int(len(g)),
            "ent_wave_age_med": round(float(np.median(ent_ages)), 1) if ent_ages else 0.0,
            "ent_wave_age_mean": round(float(np.mean(ent_ages)), 2) if ent_ages else 0.0,
            "ex_wave_age_med": round(float(np.median(ex_ages)), 1) if ex_ages else 0.0,
            "ex_wave_age_mean": round(float(np.mean(ex_ages)), 2) if ex_ages else 0.0,
            "ent_sec_p5_med_pct": round(float(np.median(p5_rets)), 2) if p5_rets else 0.0,
        })
    return {
        "all_waves_n": int(len(peaks)),
        "all_waves_mean": round(float(peaks.mean()), 2),
        "all_waves_quantiles": [float(x) for x in np.quantile(peaks, [0.25, 0.50, 0.75, 0.90])],
        "multi_day_waves_n": int(len(multi)),
        "multi_day_waves_mean": round(float(multi.mean()), 2) if len(multi) else 0.0,
        "multi_day_waves_quantiles": [float(x) for x in np.quantile(multi, [0.25, 0.50, 0.75, 0.90])] if len(multi) else [],
        "by_branch": br_stats,
    }


def run_group_a_suite(
    ctx: dict[str, Any], yctx: dict[str, Any], run_mc: bool = True, n_mc: int = 50,
) -> dict[str, Any]:
    t0 = time.time()
    b, rmaps = ctx["b"], ctx["rmaps"]
    px, ma5, ctx43 = b["px"], b["ma5"], b["ctx43"]

    sp_champ = FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    sc_ch, tier_ch, tk_ch, br_ch, hd_ch = apply_final_scheme(ctx, sp_champ)
    qd_ch = build_l45_queue(b, sc_ch, tier_ch, tk_ch, sp_champ, rmaps, VLT_HI, hd_arr=hd_ch, br_arr=br_ch)

    specs = build_group_a_specs()
    r0 = run_group_a_sim(px, qd_ch, ma5, ctx43, yctx, IS_LO, VLT_HI, 30.0, 95.0, specs["E0_BASE"]["cfg"], True, -2.0, 4.5)
    base_trades = r0["trades"]
    wave_stats = compute_wave_duration_stats(ctx, yctx, base_trades)

    rows_m: list[dict[str, Any]] = []
    paired_cases: list[pd.DataFrame] = []
    ew_base = eval_daily_ew_signals(px, ma5, ctx43, yctx, qd_ch, specs["E0_BASE"]["cfg"], 30.0)

    print(f"=== [Group A: {len(specs)} Exit Variants on Frozen L4.6 T10_Lean4_Spread] ===")
    for xid, xsp in specs.items():
        ecfg = xsp["cfg"]
        r30 = run_group_a_sim(px, qd_ch, ma5, ctx43, yctx, IS_LO, VLT_HI, 30.0, 95.0, ecfg, True, -2.0, 4.5)
        r80 = run_group_a_sim(px, qd_ch, ma5, ctx43, yctx, IS_LO, VLT_HI, 80.0, 95.0, ecfg, True, -2.0, 4.5)
        r120 = run_group_a_sim(px, qd_ch, ma5, ctx43, yctx, IS_LO, VLT_HI, 120.0, 95.0, ecfg, True, -2.0, 4.5)

        mf = slice_d15_metrics(r30, IS_LO, VLT_HI, True)
        mi = slice_d15_metrics(r30, IS_LO, IS_HI, False)
        mv = slice_d15_metrics(r30, VAL_LO, VAL_HI, True)
        mvl = slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
        m80_f = slice_d15_metrics(r80, IS_LO, VLT_HI, True)
        m120_f = slice_d15_metrics(r120, IS_LO, VLT_HI, True)
        m120_v = slice_d15_metrics(r120, VLT_LO, VLT_HI, True)

        pd_stats, pd_df = eval_paired_exit_only(px, ma5, ctx43, yctx, base_trades, qd_ch, ecfg, 30.0)
        if xid != "E0_BASE":
            sub_c = pd_df[pd_df["triggered"] | (pd_df["entry_date"] >= "2025-07-01")].copy()
            sub_c.insert(0, "variant_id", xid)
            paired_cases.append(sub_c)

        ew_m = ew_base if xid == "E0_BASE" else eval_daily_ew_signals(px, ma5, ctx43, yctx, qd_ch, ecfg, 30.0)
        pf, pi, pv, pvl = pd_stats["full"], pd_stats["is"], pd_stats["val"], pd_stats["vault"]
        row = {
            "variant_id": xid, "label": xsp["label"],
            "full_30_mult": mf["mult"], "full_ex3": mf["ex3_mult"], "full_ex5": mf["ex5_mult"],
            "full_mdd_pct": mf["mdd_pct"], "full_calmar": mf["calmar"], "full_n": mf["n"],
            "full_wr_pct": mf["wr_pct"], "full_pnl_ratio": mf["pnl_ratio"],
            "full_c300_excess_pct": mf["csi300_excess_pct"],
            "is_30_mult": mi["mult"], "val_30_mult": mv["mult"],
            "vlt_30_mult": mvl["mult"], "vlt_ex3": mvl["ex3_mult"],
            "vlt_mdd_pct": mvl["mdd_pct"], "vlt_calmar": mvl["calmar"], "vlt_n": mvl["n"],
            "vlt_wr_pct": mvl["wr_pct"], "vlt_c300_excess_pct": mvl["csi300_excess_pct"],
            "full_80_mult": m80_f["mult"], "full_120_mult": m120_f["mult"], "vlt_120_mult": m120_v["mult"],
            "ew_full_mean_pct": ew_m["full_mean_pct"], "ew_vlt_mean_pct": ew_m["vlt_mean_pct"],
            "ew_diff_full_pp": round(ew_m["full_mean_pct"] - ew_base["full_mean_pct"], 3),
            "ew_diff_vlt_pp": round(ew_m["vlt_mean_pct"] - ew_base["vlt_mean_pct"], 3),
            "pair_n_trig": pf["n_trig"], "pair_trig_wr_pct": pf["trig_wr_pct"],
            "pair_trig_mean_pp": pf["trig_mean_pp"], "pair_all_mean_pp": pf["all_mean_pp"],
            "pair_is_trig": pi["n_trig"], "pair_is_mean_pp": pi["trig_mean_pp"], "pair_is_wr": pi["trig_wr_pct"],
            "pair_val_trig": pv["n_trig"], "pair_val_mean_pp": pv["trig_mean_pp"], "pair_val_wr": pv["trig_wr_pct"],
            "pair_vlt_trig": pvl["n_trig"], "pair_vlt_mean_pp": pvl["trig_mean_pp"], "pair_vlt_wr": pvl["trig_wr_pct"],
        }
        rows_m.append(row)
        print(
            f"  {xid:24s} | FULL={mf['mult']:6.2f}x (120b={m120_f['mult']:6.2f}x,mdd={mf['mdd_pct']:5.1f}%,cal={mf['calmar']:4.2f})"
            f" | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x VLT={mvl['mult']:4.2f}x | PairTrig={pf['n_trig']:2d}({pf['trig_wr_pct']:4.1f}%,{pf['trig_mean_pp']:+5.2f}pp) EWd={row['ew_diff_full_pp']:+5.2f}pp"
        )

    if run_mc:
        print(f"\n=== [Group A MC{n_mc}: Paired CRN (10% day drop + +-10% entry & exit perturbation)] ===")
        rng = np.random.default_rng(202612041)
        all_dates = np.unique(b["feat"]["ds"])
        mc_store: dict[str, dict[str, list[float]]] = {x: {"full": [], "vlt": [], "mdd": []} for x in specs}
        t_mc = time.time()
        for it in range(n_mc):
            world = sample_mc_world(rng, all_dates)
            ex_mults = sample_ex_mults(rng)
            scm_b, hdm_b, brm_b, rcm_b, trm_b = score_l41_scheme(b["feat"], b["extras"], B1_SPEC, world["mc_w"])
            thm = float(B1_SPEC["thr"]) + world["dt"]
            kd_mask = np.array([d in world["keep_d"] for d in b["feat"]["ds"]], dtype=bool)
            scm_bd = np.where(kd_mask, scm_b, -1e9)
            sp_m, _ = perturb_final_spec(sp_champ, world)
            scm, tier_m, tk_m, brm_m, hdm_m = apply_final_scheme(ctx, sp_m, scm_bd, brm_b, rcm_b, trm_b, hdm_b)
            qm = build_l45_queue(b, scm, tier_m, tk_m, sp_m, rmaps, VLT_HI, thr=thm, hd_arr=hdm_m, br_arr=brm_m, rc_arr=rcm_b)
            for xid, xsp in specs.items():
                ex_m = perturb_ex_cfg(xsp["cfg"], world, ex_mults)
                rm = run_group_a_sim(px, qm, ma5, ctx43, yctx, IS_LO, VLT_HI, 30.0, thm, ex_m, True, -2.0, 4.5 * world["g_sc"])
                mf_m, mv_m = slice_d15_metrics(rm, IS_LO, VLT_HI, True), slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
                mc_store[xid]["full"].append(mf_m["mult"])
                mc_store[xid]["vlt"].append(mv_m["mult"])
                mc_store[xid]["mdd"].append(mf_m["mdd_pct"])
            if (it + 1) % 10 == 0:
                print(f"  Group A MC{n_mc} progress: {it+1}/{n_mc} ({time.time()-t_mc:.1f}s)")

        b_af = np.array(mc_store["E0_BASE"]["full"])
        b_av = np.array(mc_store["E0_BASE"]["vlt"])
        for row in rows_m:
            xid = row["variant_id"]
            af, av, am = np.array(mc_store[xid]["full"]), np.array(mc_store[xid]["vlt"]), np.array(mc_store[xid]["mdd"])
            row["mc50_full_med"] = round(float(np.median(af)), 2)
            row["mc50_vlt_med"] = round(float(np.median(av)), 2)
            row["mc50_worst_mdd"] = round(float(np.min(am)), 2)
            row["mc50_beat_l46_pct"] = round(float((af > b_af).mean() * 100.0), 1)
            row["mc50_vlt_beat_l46_pct"] = round(float((av > b_av).mean() * 100.0), 1)

    df_out = pd.DataFrame(rows_m)
    df_out.to_csv(OUT_DIR / "exit_variants.csv", index=False)
    df_cases = pd.concat(paired_cases, ignore_index=True) if paired_cases else pd.DataFrame()
    return {
        "exit_variants": rows_m, "wave_stats": wave_stats,
        "base_trades": base_trades, "cases_a": df_cases, "elapsed_sec": round(time.time() - t0, 1),
    }
