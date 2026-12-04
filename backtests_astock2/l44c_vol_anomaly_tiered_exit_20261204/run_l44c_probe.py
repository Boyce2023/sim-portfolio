#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_l44c_probe.py — Inspect 20d vol/vol-of-vol/anomaly & test graduated exits on L4.1/L4.4."""
from __future__ import annotations

import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
L44A = THIS.parent / "l44_mainline_0925_fusion_20261204"
L43 = THIS.parent / "l43_resonance_climax_and_clock_switches_20261204"
L41 = THIS.parent / "l41_spiral_resonance_sorting_exits_20261203"
W10 = THIS.parent / "v40_a1_plus_nested_rotation_20261203"
for p in (THIS, L44A, L43, L41, W10):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from l43_common import (
    B1_SPEC, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    build_l43_ctx, load_gap_pct_only, load_l41_pool, load_px_hub,
    prepare_l41_extras, prepare_w10_features, score_l41_scheme,
)
from l44_common import build_l44_ctx, compute_best_comp_rk, extract_row_0925_feats
from l44_schemes import apply_l44_scheme
from l41_sim_engine import build_l41_queue
from l44c_vol_features import build_vol_anomaly_mats
from l44c_sim import sim_single_trade

assert "yfinance" not in sys.modules, "D12 VIOLATION"

MODES = [
    "E0", "V1_VolAdaptive", "V2_VolVarTighten", "V3_AnomalyGuard",
    "V4_GraduatedTier_Full", "V5_Split_Tranche", "V6_VolVar_GradSplit",
]


def run_slot_sim(px: dict, vm: dict, qd: dict, mode: str, lo: str, hi: str, ex924: bool = True) -> dict:
    dates, d2i = px["dates"], px["d2i"]
    T = int(px["T"])
    t_lo = int(np.searchsorted(dates, lo, side="left"))
    t_hi = int(np.searchsorted(dates, hi, side="right")) - 1
    eq, pk_eq, mdd = 1.0, 1.0, 0.0
    next_free = t_lo
    recs = []
    for ent_t in range(t_lo, min(t_hi + 1, T - 1)):
        if ent_t < next_free:
            continue
        ed = str(dates[ent_t])
        if ex924 and "2024-09-24" <= ed <= "2024-10-10":
            continue
        cands = qd.get(ent_t)
        if not cands:
            continue
        chosen = None
        for c in cands:
            if int(c["sig_t"]) < t_lo:
                continue
            sd = str(dates[int(c["sig_t"])])
            if ex924 and "2024-09-24" <= sd <= "2024-10-10":
                continue
            gp = float(c["gap_pct"])
            if -2.0 <= gp <= 4.5:
                chosen = c
                break
        if chosen is None:
            continue
        res = sim_single_trade(px, vm, ent_t, int(chosen["m"]), int(chosen["hold_days"]), mode, 30.0)
        ex_t = int(res["ex_t"])
        next_free = ex_t + 1  # zero same-day switch
        r = float(res["ret"])
        eq *= max(1.0 + r, 0.01)
        pk_eq = max(pk_eq, eq)
        mdd = min(mdd, eq / pk_eq - 1.0)
        recs.append({
            "entry_date": ed, "exit_date": str(dates[ex_t]), "code": str(px["codes"][int(chosen["m"])]),
            "strat": str(chosen["branch"]), "m": int(chosen["m"]), "ent_t": ent_t, "hb": int(chosen["hold_days"]),
            "ret": r, "pk": float(res["pk_close"]), "hold": int(res["hold_days"]), "reason": res["reason"],
            "a20_in": res["a20_in"], "cv_in": res["cv_in"], "tranches": res["tranches"],
        })
    df_r = pd.DataFrame(recs)
    def _sl(a: str, b: str) -> tuple[float, int, float]:
        if df_r.empty: return 1.0, 0, 0.0
        sub = df_r[(df_r["entry_date"] >= a) & (df_r["entry_date"] <= b)]
        if sub.empty: return 1.0, 0, 0.0
        return float(np.prod(1.0 + sub["ret"])), len(sub), float((sub["ret"] > 0).mean() * 100.0)
    is_m, is_n, _ = _sl(IS_LO, IS_HI)
    val_m, val_n, _ = _sl(VAL_LO, VAL_HI)
    vlt_m, vlt_n, vlt_wr = _sl(VLT_LO, VLT_HI)
    yrs = max((pd.Timestamp(hi) - pd.Timestamp(lo)).days / 365.25, 0.5)
    cagr = eq ** (1.0 / yrs) - 1.0
    cal = cagr / max(abs(mdd), 1e-4)
    return {
        "full": round(eq, 2), "mdd": round(mdd * 100, 2), "calmar": round(cal, 2), "n": len(df_r),
        "is": round(is_m, 2), "val": round(val_m, 2), "vlt": round(vlt_m, 2), "vlt_n": vlt_n, "vlt_wr": round(vlt_wr, 1),
        "wr": round(float((df_r["ret"] > 0).mean() * 100), 1) if not df_r.empty else 0.0,
        "avg_h": round(float(df_r["hold"].mean()), 1) if not df_r.empty else 0.0,
        "trades": df_r,
    }


def main() -> None:
    px = load_px_hub(VLT_HI)
    vm = build_vol_anomaly_mats(px)
    df = load_l41_pool("full")
    gap = load_gap_pct_only("full")
    feat = prepare_w10_features(df, px)
    ctx43 = build_l43_ctx(px, VLT_HI)
    ctx44 = build_l44_ctx(px, ctx43, VLT_HI)
    extras = prepare_l41_extras(df)
    sc_base, hd_base, br_base, rcnt_base, tier_base = score_l41_scheme(feat, extras, B1_SPEC)
    qd_e0 = build_l41_queue(df, px, sc_base, B1_SPEC["thr"], hd_base, br_base, feat["tie_ortho"], rcnt_base, tier_arr=tier_base, end_cutoff=VLT_HI, top_k=8)

    # Also build C2 queue from frozen specs
    fspec = json.loads((L44A / "_cache/l44_frozen_specs.json").read_text())["specs"]["C2"]
    rf = extract_row_0925_feats(df, ctx44)
    def_rk = compute_best_comp_rk(ctx44, rf)
    sc_c2, tier_c2, tk_c2 = apply_l44_scheme(feat, rf, ctx43, ctx44, sc_base, br_base, rcnt_base, tier_base, fspec, def_rk)
    qd_c2 = build_l41_queue(df, px, sc_c2, B1_SPEC["thr"], hd_base, br_base, feat["tie_ortho"], rcnt_base, tier_arr=tier_c2, end_cutoff=VLT_HI, top_k=tk_c2)

    # Part 1: Anatomy of volatility, vol-of-vol, anomaly & giveback on E0's 83 entries
    base_e0 = run_slot_sim(px, vm, qd_e0, "E0", IS_LO, VLT_HI)
    tr0 = base_e0["trades"].copy()
    tr0["giveback"] = tr0["pk"] - tr0["ret"]
    # compute max dev10, dev30, max amp_z during hold
    mx_d10, mx_d30, mx_az, r20_in = [], [], [], []
    for r in tr0.itertuples(index=False):
        t0, t1, m = r.ent_t, min(r.ent_t + r.hold, px["T"] - 1), r.m
        mx_d10.append(float(np.nanmax(vm["dev10"][t0 : t1 + 1, m])))
        mx_d30.append(float(np.nanmax(vm["dev30"][t0 : t1 + 1, m])))
        mx_az.append(float(np.nanmax(vm["amp_z"][t0 : t1 + 1, m])))
        r20_in.append(float(vm["rng20"][max(0, t0 - 1), m]))
    tr0["max_dev10"], tr0["max_dev30"], tr0["max_az"], tr0["rng20_in"] = mx_d10, mx_d30, mx_az, r20_in

    print("=== PART 1: L4.1/L4.4 HOLD VOLATILITY & ANOMALY ANATOMY (n=%d) ===" % len(tr0))
    print(f"  amp20_in (20d avg daily amp): p25={tr0['a20_in'].quantile(0.25)*100:.1f}% med={tr0['a20_in'].median()*100:.1f}% p75={tr0['a20_in'].quantile(0.75)*100:.1f}% max={tr0['a20_in'].max()*100:.1f}%")
    print(f"  vol-of-vol CV (std/mean)    : p25={tr0['cv_in'].quantile(0.25):.2f} med={tr0['cv_in'].median():.2f} p75={tr0['cv_in'].quantile(0.75):.2f}")
    print(f"  rng20_in (20d high/low-1)   : med={tr0['rng20_in'].median()*100:.1f}% p75={tr0['rng20_in'].quantile(0.75)*100:.1f}%")
    print(f"  Near severe anomaly hits    : dev10>=72% n={(tr0['max_dev10']>=0.72).sum()} | dev10>=100% n={(tr0['max_dev10']>=1.0).sum()} | dev30>=150% n={(tr0['max_dev30']>=1.5).sum()}")
    print(f"  Vol-of-vol spike (amp_z>=2) : n={(tr0['max_az']>=2.0).sum()}/{len(tr0)} | amp_z>=2.5 n={(tr0['max_az']>=2.5).sum()}")
    tr0["vol_grp"] = pd.qcut(tr0["a20_in"], 3, labels=["LowVol", "MidVol", "HighVol"])
    for g, sub in tr0.groupby("vol_grp", observed=False):
        print(f"  {str(g):8s} n={len(sub):2d} | amp20={sub['a20_in'].mean()*100:4.1f}% | pk={sub['pk'].mean()*100:5.1f}% ret={sub['ret'].mean()*100:5.1f}% giveback={sub['giveback'].mean()*100:4.1f}% wr={(sub['ret']>0).mean()*100:4.1f}%")

    # Part 2A: Pure Exit Paired-Diff on exact same 83 entries (zero domino!)
    print("\n=== PART 2A: PURE EXIT PAIRED-DIFF ON EXACT SAME 83 E0 ENTRIES (ZERO DOMINO) ===")
    for mode in MODES:
        rs_all, rs_iv, rs_vlt, gbs, hits = [], [], [], [], 0
        for r in tr0.itertuples(index=False):
            o = sim_single_trade(px, vm, r.ent_t, r.m, r.hb, mode, 30.0)
            rs_all.append(o["ret"]); gbs.append(o["pk_close"] - o["ret"])
            if o["reason"] != f"TIME_EXIT_{r.hb}D" or o["tranches"] > 0: hits += 1
            (rs_vlt if r.entry_date >= VLT_LO else rs_iv).append(o["ret"])
        rs_all, rs_iv, rs_vlt = np.array(rs_all), np.array(rs_iv), np.array(rs_vlt)
        print(f"  {mode:22s} | mean={rs_all.mean()*100:+5.2f}% (IV={rs_iv.mean()*100:+5.2f}% VLT={rs_vlt.mean()*100:+5.2f}%) | wr={(rs_all>0).mean()*100:4.1f}% | giveback={np.mean(gbs)*100:4.1f}% | early/split={hits:2d}")

    # Part 2B: Full Single-Slot Showdown on BOTH E0 and L4.4-C2
    out_rows = []
    for base_nm, qd in [("L4.1_E0", qd_e0), ("L4.4_C2", qd_c2)]:
        print(f"\n=== PART 2B: FULL SINGLE-SLOT SHOWDOWN ON {base_nm} ===")
        for mode in MODES:
            res = run_slot_sim(px, vm, qd, mode, IS_LO, VLT_HI)
            print(f"  {mode:22s} | FULL={res['full']:6.2f}x IS={res['is']:5.2f}x VAL={res['val']:4.2f}x VLT={res['vlt']:4.2f}x | MDD={res['mdd']:6.2f}% Cal={res['calmar']:4.2f} | wr={res['wr']:4.1f}% vlt_wr={res['vlt_wr']:4.1f}% h={res['avg_h']:4.1f}d")
            out_rows.append({"base": base_nm, "mode": mode, **{k: v for k, v in res.items() if k != "trades"}})
    pd.DataFrame(out_rows).to_csv(THIS / "l44c_showdown.csv", index=False)
    tr0.to_csv(THIS / "l44c_e0_vol_anatomy.csv", index=False)

if __name__ == "__main__":
    main()
