#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""part1_pol_fixes.py — Part 1: Surgical PF1..PF7 fixes for cold passive-ETF POL & MC50."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from pol_t2_common import (
    B1_SPEC, FROZEN_FINAL_SPECS, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    apply_pol_fix_scheme, build_l45_queue, eval_paired_top1_with_veto,
    perturb_final_spec, run_pol_t2_sim, sample_mc_world, score_l41_scheme,
    slice_d15_metrics,
)

OUT_DIR = Path(__file__).resolve().parent


def build_pf_specs() -> dict[str, dict[str, Any]]:
    return {
        "E0_BASE": {"label": "Frozen L4.6 T10_Lean4_Spread", "pf_mode": "none", "veto_mode": "none"},
        "PF1_VetoToCash_Top1": {
            "label": "PF1: Veto day to cash if #1 passed is cold passive-ETF POL",
            "pf_mode": "none", "veto_mode": "cold_etf", "t4_th": 35.0, "sw_th": 0.25,
        },
        "PF2_HeavyPen_25": {
            "label": "PF2: -25pt unclamped penalty on cold passive-ETF POL",
            "pf_mode": "heavy_pen", "veto_mode": "none", "t4_th": 35.0, "sw_th": 0.25, "pen_val": 25.0,
        },
        "PF3_HeavyPen_35": {
            "label": "PF3: -35pt unclamped penalty on cold passive-ETF POL",
            "pf_mode": "heavy_pen", "veto_mode": "none", "t4_th": 35.0, "sw_th": 0.25, "pen_val": 35.0,
        },
        "PF4_POL_ActivePM_Rerank": {
            "label": "PF4: Inside POL +5/+8 active PM, -15 cold passive-ETF (unclamped)",
            "pf_mode": "rerank", "veto_mode": "none", "pm_bon1": 5.0, "pm_bon3": 8.0, "fc_th": 80.0, "t4_th": 35.0, "pen_val": 15.0,
        },
        "PF4b_POL_ActivePM_Clamped": {
            "label": "PF4b: Same as PF4 but clamped >= 95.01",
            "pf_mode": "rerank_clamped", "veto_mode": "none", "pm_bon1": 5.0, "pm_bon3": 8.0, "fc_th": 80.0, "t4_th": 35.0, "pen_val": 15.0,
        },
        "PF5_POL_ActivePM_Plus_Veto": {
            "label": "PF5: PF4 rerank + PF1 cold passive-ETF veto-to-cash",
            "pf_mode": "rerank", "veto_mode": "cold_etf", "pm_bon1": 5.0, "pm_bon3": 8.0, "fc_th": 80.0, "t4_th": 35.0, "sw_th": 0.25, "pen_val": 15.0,
        },
        "PF5b_ActivePM_Plus_PM0Veto": {
            "label": "PF5b: PF4 rerank + veto any resulting pm1==0 POL (diagnostic)",
            "pf_mode": "rerank", "veto_mode": "pm0_pol", "pm_bon1": 5.0, "pm_bon3": 8.0, "fc_th": 80.0, "t4_th": 35.0, "pen_val": 15.0,
        },
        "PF6_POL_TierDemote": {
            "label": "PF6: Demote cold passive-ETF POL to tier=-1 (< non-POL) & veto if no higher tier",
            "pf_mode": "tier_demote_cold", "veto_mode": "neg_tier", "t4_th": 35.0, "sw_th": 0.25,
        },
        "PF6b_AllPM0_TierDemote": {
            "label": "PF6b: Demote ALL pm1==0 POL to tier=-1 & veto if no higher tier (diagnostic)",
            "pf_mode": "tier_demote_pm0", "veto_mode": "neg_tier",
        },
        "PF7a_AllPOL_CounterGate": {
            "label": "PF7a: Gate ALL POL on +2 policy [t-5,t] or counterattack ignition",
            "pf_mode": "counter_all_drop", "veto_mode": "none", "bench_th": 0.015, "up_th": 0.80, "ew_th": -0.12,
        },
        "PF7b_PM0_CounterGate": {
            "label": "PF7b: Gate pm1==0 POL on +2 policy [t-5,t] or counterattack ignition (drop failed)",
            "pf_mode": "counter_pm0_drop", "veto_mode": "none", "bench_th": 0.015, "up_th": 0.80, "ew_th": -0.12,
        },
        "PF7c_ColdETF_CounterGate": {
            "label": "PF7c: Gate cold passive-ETF POL on +2 policy [t-5,t] or counterattack ignition",
            "pf_mode": "counter_cold_drop", "veto_mode": "none", "t4_th": 35.0, "sw_th": 0.25, "bench_th": 0.015, "up_th": 0.80, "ew_th": -0.12,
        },
        "PF7d_PM0_CounterGate_VetoCash": {
            "label": "PF7d: Veto day to cash if #1 passed is pm1==0 POL failing counterattack gate",
            "pf_mode": "none", "veto_mode": "pm0_counter", "bench_th": 0.015, "up_th": 0.80, "ew_th": -0.12,
        },
    }


def make_veto_fn(
    ctx: dict[str, Any], pctx: dict[str, Any], pf_cfg: dict[str, Any],
) -> Callable[[dict[str, Any]], bool] | None:
    vm = str(pf_cfg.get("veto_mode", "none"))
    if vm == "none":
        return None
    if vm == "neg_tier":
        return lambda c: int(c["tier"]) < 0

    b, w45 = ctx["b"], ctx["w45"]
    rf, feat = b["rf"], b["feat"]
    lookup = pctx["row_lookup"]
    t4_th = float(pf_cfg.get("t4_th", 35.0))
    sw_th = float(pf_cfg.get("sw_th", 0.25))
    bench_th = float(pf_cfg.get("bench_th", 0.015))
    up_th = float(pf_cfg.get("up_th", 0.80))
    ew_th = float(pf_cfg.get("ew_th", -0.12))

    def _vf(c: dict[str, Any]) -> bool:
        if c["branch"] != "POL":
            return False
        i = lookup.get((int(c["sig_t"]), int(c["m"])), -1)
        if i < 0:
            return False
        if int(w45["pm1_cnt"][i]) != 0:
            return False
        if vm == "pm0_pol":
            return True
        if vm == "cold_etf":
            return (float(rf["row_sw2_t4"][i]) < t4_th) and (float(feat["sw_r20"][i]) < sw_th)
        if vm == "pm0_counter":
            ti = int(c["sig_t"])
            gate = (
                bool(pctx["has_p2_5td"][ti])
                or (float(pctx["bench_ret_t"][ti]) >= bench_th)
                or (float(pctx["up_ratio_t"][ti]) >= up_th)
                or (float(pctx["ew20_row"][i]) <= ew_th)
            )
            return not gate
        return False

    return _vf


def _fmt_trade_on_date(tr: pd.DataFrame, ed: str) -> str:
    sub = tr[tr["entry_date"].astype(str) == ed]
    if sub.empty:
        return "CASH (0.00%)"
    r = sub.iloc[0]
    return f"{str(r['code']).zfill(6)} {r['name']}({r['strat']}) {float(r['ret_pct']):+.2f}%"


def run_part1_suite(
    ctx: dict[str, Any], pctx: dict[str, Any], worlds: list[dict[str, Any]],
) -> dict[str, Any]:
    t0 = time.time()
    b, rmaps = ctx["b"], ctx["rmaps"]
    sp_champ = FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    specs = build_pf_specs()

    sc_b0, tr_b0, tk_b0, br_b0, hd_b0 = apply_pol_fix_scheme(ctx, pctx, sp_champ, specs["E0_BASE"])
    qd_b0 = build_l45_queue(b, sc_b0, tr_b0, tk_b0, sp_champ, rmaps, VLT_HI, hd_arr=hd_b0, br_arr=br_b0)
    r_b0 = run_pol_t2_sim(ctx, qd_b0, IS_LO, VLT_HI, 30.0, 95.0, True, -2.0, 4.5, None, None)
    m_b0 = {str(r.entry_date): r for r in r_b0["trades"].itertuples(index=False)}

    rows_m: list[dict[str, Any]] = []
    diffs_all: dict[str, list[dict[str, Any]]] = {}

    print(f"\n=== [Part 1: {len(specs)} Cold Passive-ETF POL Fix Variants on L4.6 T10_Lean4_Spread] ===")
    for pf_id, pf_cfg in specs.items():
        sc, tier, tk, br, hd = apply_pol_fix_scheme(ctx, pctx, sp_champ, pf_cfg)
        qd = build_l45_queue(b, sc, tier, tk, sp_champ, rmaps, VLT_HI, hd_arr=hd, br_arr=br)
        vf = make_veto_fn(ctx, pctx, pf_cfg)

        r30 = run_pol_t2_sim(ctx, qd, IS_LO, VLT_HI, 30.0, 95.0, True, -2.0, 4.5, vf, None)
        r120 = run_pol_t2_sim(ctx, qd, IS_LO, VLT_HI, 120.0, 95.0, True, -2.0, 4.5, vf, None)
        mf = slice_d15_metrics(r30, IS_LO, VLT_HI, True)
        mi = slice_d15_metrics(r30, IS_LO, IS_HI, False)
        mv = slice_d15_metrics(r30, VAL_LO, VAL_HI, True)
        mvl = slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
        m120_f = slice_d15_metrics(r120, IS_LO, VLT_HI, True)
        m120_v = slice_d15_metrics(r120, VLT_LO, VLT_HI, True)

        pdt = eval_paired_top1_with_veto(ctx, qd_b0, qd, vf, 95.0, -2.0, 4.5)
        tr = r30["trades"]

        if pf_id != "E0_BASE":
            mx = {str(r.entry_date): r for r in tr.itertuples(index=False)}
            d_list = []
            for ed in sorted(set(m_b0) | set(mx)):
                r0, rx = m_b0.get(ed), mx.get(ed)
                if r0 and rx and str(r0.code).zfill(6) == str(rx.code).zfill(6) and abs(float(r0.ret_pct) - float(rx.ret_pct)) < 1e-6:
                    continue
                d_list.append({
                    "entry_date": ed,
                    "base": f"{str(r0.code).zfill(6)} {r0.name}({r0.strat}) {float(r0.ret_pct):+.2f}%" if r0 else "NONE",
                    "new": f"{str(rx.code).zfill(6)} {rx.name}({rx.strat}) {float(rx.ret_pct):+.2f}%" if rx else "CASH",
                })
            diffs_all[pf_id] = d_list

        rows_m.append({
            "variant_id": pf_id, "label": pf_cfg["label"],
            "full_30_mult": mf["mult"], "full_120_mult": m120_f["mult"],
            "full_ex3": mf["ex3_mult"], "full_ex5": mf["ex5_mult"],
            "full_mdd_pct": mf["mdd_pct"], "full_calmar": mf["calmar"], "full_n": mf["n"],
            "full_wr_pct": mf["wr_pct"], "full_pnl_ratio": mf["pnl_ratio"],
            "full_c300_excess_pct": mf["csi300_excess_pct"],
            "is_30_mult": mi["mult"], "val_30_mult": mv["mult"],
            "vlt_30_mult": mvl["mult"], "vlt_120_mult": m120_v["mult"], "vlt_ex3": mvl["ex3_mult"],
            "vlt_mdd_pct": mvl["mdd_pct"], "vlt_calmar": mvl["calmar"], "vlt_n": mvl["n"],
            "vlt_wr_pct": mvl["wr_pct"], "vlt_c300_excess_pct": mvl["csi300_excess_pct"],
            "t1_is_pp": pdt["is"]["d_mean_pp"], "t1_is_chg": pdt["is"]["n_chg"],
            "t1_val_pp": pdt["val_ex924"]["d_mean_pp"], "t1_val_chg": pdt["val_ex924"]["n_chg"],
            "t1_vlt_pp": pdt["vault"]["d_mean_pp"], "t1_vlt_chg": pdt["vault"]["n_chg"],
            "trade_2025_04_14": _fmt_trade_on_date(tr, "2025-04-14"),
            "trade_2026_10_21": _fmt_trade_on_date(tr, "2026-10-21"),
            "n_exec_diffs": len(diffs_all.get(pf_id, [])),
        })
        print(
            f"  {pf_id:30s} | FULL={mf['mult']:6.2f}x(120b={m120_f['mult']:6.2f}x,mdd={mf['mdd_pct']:5.1f}%,cal={mf['calmar']:4.2f})"
            f" | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x VLT={mvl['mult']:4.2f}x(exc={mvl['csi300_excess_pct']:+5.1f}%)"
            f" | 0414={rows_m[-1]['trade_2025_04_14']} | 1021={rows_m[-1]['trade_2026_10_21']}"
        )

    # Paired CRN MC50 across all Part 1 variants
    n_mc = len(worlds)
    print(f"\n=== [Part 1 MC{n_mc}: Paired CRN (10% day drop + +-10% L4.6 & PF params)] ===")
    mc_store: dict[str, dict[str, list[float]]] = {pid: {"full": [], "vlt": [], "mdd": []} for pid in specs}
    pf_keys = ("t4_th", "sw_th", "pen_val", "pm_bon1", "pm_bon3", "fc_th", "bench_th", "up_th", "ew_th")
    t_mc = time.time()
    for it, w_item in enumerate(worlds):
        world, scm_bd, brm_b, rcm_b, trm_b, hdm_b, thm, pf_mults = (
            w_item["world"], w_item["scm_bd"], w_item["brm_b"], w_item["rcm_b"],
            w_item["trm_b"], w_item["hdm_b"], w_item["thm"], w_item["pf_mults"],
        )
        sp_m, _ = perturb_final_spec(sp_champ, world)
        for pf_id, pf_cfg in specs.items():
            pf_m = dict(pf_cfg)
            for k in pf_keys:
                if k in pf_m:
                    pf_m[k] = float(pf_m[k]) * pf_mults[k]
            scm, tier_m, tk_m, brm_m, hdm_m = apply_pol_fix_scheme(ctx, pctx, sp_m, pf_m, scm_bd, brm_b, rcm_b, trm_b, hdm_b)
            qm = build_l45_queue(b, scm, tier_m, tk_m, sp_m, rmaps, VLT_HI, thr=thm, hd_arr=hdm_m, br_arr=brm_m, rc_arr=rcm_b)
            vf_m = make_veto_fn(ctx, pctx, pf_m)
            rm = run_pol_t2_sim(ctx, qm, IS_LO, VLT_HI, 30.0, thm, True, -2.0, 4.5 * world["g_sc"], vf_m, None)
            mf_m = slice_d15_metrics(rm, IS_LO, VLT_HI, True)
            mv_m = slice_d15_metrics(rm, VLT_LO, VLT_HI, True)
            mc_store[pf_id]["full"].append(mf_m["mult"])
            mc_store[pf_id]["vlt"].append(mv_m["mult"])
            mc_store[pf_id]["mdd"].append(mf_m["mdd_pct"])
        if (it + 1) % 10 == 0:
            print(f"  Part 1 MC{n_mc} progress: {it+1}/{n_mc} ({time.time()-t_mc:.1f}s)")

    b_af, b_av = np.array(mc_store["E0_BASE"]["full"]), np.array(mc_store["E0_BASE"]["vlt"])
    for row in rows_m:
        pid = row["variant_id"]
        af, av, am = np.array(mc_store[pid]["full"]), np.array(mc_store[pid]["vlt"]), np.array(mc_store[pid]["mdd"])
        row["mc50_full_med"] = round(float(np.median(af)), 2)
        row["mc50_vlt_med"] = round(float(np.median(av)), 2)
        row["mc50_worst_mdd"] = round(float(np.min(am)), 2)
        row["mc50_beat_l46_pct"] = round(float((af > b_af).mean() * 100.0), 1)
        row["mc50_vlt_beat_l46_pct"] = round(float((av > b_av).mean() * 100.0), 1)

    pd.DataFrame(rows_m).to_csv(OUT_DIR / "pol_fix_variants.csv", index=False)
    return {"pol_fix_variants": rows_m, "exec_diffs": diffs_all, "elapsed_sec": round(time.time() - t0, 1)}
