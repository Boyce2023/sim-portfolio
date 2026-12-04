#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_l44b2_keep_gate.py — Keep L4.1 E0 hard entry gate intact; test reflexivity rerank/veto inside."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
L43 = THIS.parent / "l43_resonance_climax_and_clock_switches_20261204"
L41 = THIS.parent / "l41_spiral_resonance_sorting_exits_20261203"
W10 = THIS.parent / "v40_a1_plus_nested_rotation_20261203"
for p in (THIS, L43, L41, W10):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from l43_common import (
    B1_SPEC, EX_C6, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO,
    load_l41_pool, load_px_hub, prepare_l41_extras, prepare_w10_features,
    score_l41_scheme, slice_d15_metrics,
)
from l41_sim_engine import build_l41_queue, run_l41_sim
from l44b_common import build_t2_theme_mats
from l44b_project import project_t2_atoms_to_df

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def eval_scheme(name: str, px: dict, df: pd.DataFrame, feat: dict, sc: np.ndarray, hd: np.ndarray, br: np.ndarray, rcnt: np.ndarray, tier: np.ndarray) -> dict:
    qd = build_l41_queue(df, px, sc, B1_SPEC["thr"], hd, br, feat["tie_ortho"], rcnt, tier_arr=tier, end_cutoff=VLT_HI, top_k=8)
    r = run_l41_sim(px, qd, IS_LO, VLT_HI, 30.0, B1_SPEC["thr"], EX_C6, {}, True, -2.0, 4.5)
    mf = slice_d15_metrics(r, IS_LO, VLT_HI, True)
    mi = slice_d15_metrics(r, IS_LO, IS_HI, False)
    mv = slice_d15_metrics(r, VAL_LO, VAL_HI, True)
    mvl = slice_d15_metrics(r, VLT_LO, VLT_HI, True)
    print(f"  {name:24s} | FULL={mf['mult']:6.2f}x (ex3={mf['ex3_mult']:5.2f}x) | IS={mi['mult']:5.2f}x VAL={mv['mult']:4.2f}x VLT={mvl['mult']:4.2f}x (ex3={mvl['ex3_mult']:4.2f}x) | MDD={mf['mdd_pct']:6.1f}% Cal={mf['calmar']:4.2f} | n={mf['n']:2d} vlt_wr={mvl['wr_pct']:4.1f}%")
    return {"name": name, "full": mf["mult"], "is": mi["mult"], "val": mv["mult"], "vlt": mvl["mult"], "mdd": mf["mdd_pct"], "calmar": mf["calmar"], "n": mf["n"], "trades": r["trades"]}


def main() -> None:
    px = load_px_hub(VLT_HI)
    df = load_l41_pool("full")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc0, hd0, br0, rc0, tr0 = score_l41_scheme(feat, extras, B1_SPEC)
    tctx = build_t2_theme_mats(px, VLT_HI)
    proj = project_t2_atoms_to_df(df, tctx)

    elig = sc0 >= 95.0  # HARD GATE: strictly zero new weak stocks allowed!
    d1 = proj["d1_inst_dual"]
    d2 = proj["d2_breadth_dual"]
    q2 = proj["is_q2_pri"].astype(np.float64)
    q3 = proj["is_q3_pri"].astype(np.float64)
    brk = proj["brk_f_max"].astype(np.float64)
    ovh = proj["ovh_f_max"].astype(np.float64)
    d2_z = np.clip((d2 - 40.0) / 20.0, -1.5, 2.0)

    print("=== L4.4B2: KEEP E0 HARD GATE (ZERO NEW WEAK STOCKS) ===")
    r0 = eval_scheme("K0_E0_Baseline", px, df, feat, sc0, hd0, br0, rc0, tr0)

    # K1: strictly same elig>=95 pool, only rerank tie/order using D2 breadth (+0..6 pts inside >=95)
    sc_k1 = np.where(elig, sc0 + 3.0 * np.clip(d2_z, 0.0, 2.0), -1e9)
    eval_scheme("K1_KeepGate_RerankD2", px, df, feat, sc_k1, hd0, br0, rc0, tr0)

    # K2: strictly same elig>=95 pool, only veto Q3 empty noise / spiral break / climax overheat
    bad_hard = (q3 > 0.5) | (ovh > 0.5)
    sc_k2a = np.where(elig & (~bad_hard), sc0, -1e9)
    eval_scheme("K2a_KeepGate_VetoQ3Ovh", px, df, feat, sc_k2a, hd0, br0, rc0, tr0)

    bad_all = (q3 > 0.5) | (brk > 0.5) | (ovh > 0.5)
    sc_k2b = np.where(elig & (~bad_all), sc0, -1e9)
    eval_scheme("K2b_KeepGate_VetoQ3BrkOv", px, df, feat, sc_k2b, hd0, br0, rc0, tr0)

    # K3: Keep E0>=95 + require D1>=20 on SG/PB (never relax E0) + D2 rerank + soft penalty on Q3/ovh/brk (stays >=95 only if no cleaner cand)
    sc_k3 = np.where(elig, sc0 + 2.5 * d2_z + 1.5 * q2 - 4.0 * q3 - 3.0 * ovh - 2.0 * brk, -1e9)
    sc_k3 = np.where(elig, np.maximum(sc_k3, 95.01), -1e9)  # never drops to empty cash if E0 had a pick!
    eval_scheme("K3_KeepGate_SoftRerank", px, df, feat, sc_k3, hd0, br0, rc0, tr0)

    # K4: Soft rerank ONLY on non-POL branches (POL untouched, zero cash veto)
    non_pol = br0 != "POL"
    sc_k4 = np.where(elig & non_pol, np.maximum(sc0 + 3.0 * d2_z + 1.5 * q2 - 4.0 * q3 - 3.0 * ovh, 95.01), np.where(elig, sc0, -1e9))
    r4 = eval_scheme("K4_KeepGate_NonPOL_Rrk", px, df, feat, sc_k4, hd0, br0, rc0, tr0)

    # K5: Strict D2 top-tier priority inside E0>=95 (tier=1 if D2>=55 and not bad_all, else tier=0 fallback to E0)
    tier_k5 = np.where(elig & (d2 >= 55.0) & (~bad_all), 1, 0).astype(np.int8)
    eval_scheme("K5_KeepGate_D2Tier1", px, df, feat, sc0, hd0, br0, rc0, tier_k5)

    # Print VAULT trade diffs for K3 and K4 vs K0
    t0 = r0["trades"]; t0v = t0[t0["entry_date"] >= VLT_LO]
    t4 = r4["trades"]; t4v = t4[t4["entry_date"] >= VLT_LO]
    k0 = {(x.entry_date, x.code): (x.name, x.strat, round(x.ret_pct, 2)) for x in t0v.itertuples()}
    k4 = {(x.entry_date, x.code): (x.name, x.strat, round(x.ret_pct, 2)) for x in t4v.itertuples()}
    print("\n--- K4 vs E0 VAULT trade diffs ---")
    print("  Only in E0:", {k: k0[k] for k in sorted(set(k0) - set(k4))})
    print("  Only in K4:", {k: k4[k] for k in sorted(set(k4) - set(k0))})

if __name__ == "__main__":
    main()
