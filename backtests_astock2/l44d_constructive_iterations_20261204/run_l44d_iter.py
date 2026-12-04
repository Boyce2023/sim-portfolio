#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_l44d_iter.py — Constructive iterations on Vol filter, Close-Tie Reflexivity, and Weak-Bar Graduated Exits."""
from __future__ import annotations

import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
L44C = THIS.parent / "l44c_vol_anomaly_tiered_exit_20261204"
L44B = THIS.parent / "l44b_reflexivity_decomposition_20261204"
L44A = THIS.parent / "l44_mainline_0925_fusion_20261204"
L43 = THIS.parent / "l43_resonance_climax_and_clock_switches_20261204"
L41 = THIS.parent / "l41_spiral_resonance_sorting_exits_20261203"
W10 = THIS.parent / "v40_a1_plus_nested_rotation_20261203"
for p in (THIS, L44C, L44B, L44A, L43, L41, W10):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from l43_common import (
    B1_SPEC, IS_LO, VLT_HI, build_l43_ctx, load_l41_pool, load_px_hub,
    prepare_l41_extras, prepare_w10_features, score_l41_scheme,
)
from l44_common import build_l44_ctx, compute_best_comp_rk, extract_row_0925_feats
from l44_schemes import apply_l44_scheme
from l41_sim_engine import build_l41_queue
from l44b_common import build_t2_theme_mats
from l44b_project import project_t2_atoms_to_df
from l44c_vol_features import build_vol_anomaly_mats
from l44d_sim import run_exact_sim

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def build_close_tie_queue(base_qd: dict, d1_m: dict, d2_m: dict, q3_m: dict, ovh_m: dict, max_gap: float = 3.0, mode: str = "d1d2") -> dict:
    """Only swap #1 with #2/#3 when score gap <= max_gap and runner-up has cleaner reflexivity."""
    out = {}
    for ent_t, cands in base_qd.items():
        if len(cands) < 2:
            out[ent_t] = cands
            continue
        lst = list(cands)
        c0 = lst[0]
        k0 = (int(c0["sig_t"]), int(c0["m"]))
        if mode == "d1d2":
            ok0 = (d1_m.get(k0, 0) >= 35) and (d2_m.get(k0, 0) >= 48) and (q3_m.get(k0, 0) < 0.5)
            if not ok0 and c0["branch"] != "POL":
                for j in range(1, min(4, len(lst))):
                    cj = lst[j]
                    if c0["score"] - cj["score"] <= max_gap:
                        kj = (int(cj["sig_t"]), int(cj["m"]))
                        if (d1_m.get(kj, 0) >= 35) and (d2_m.get(kj, 0) >= 48) and (q3_m.get(kj, 0) < 0.5):
                            lst[0], lst[j] = lst[j], lst[0]
                            break
        elif mode == "no_q3ovh":
            bad0 = (q3_m.get(k0, 0) > 0.5) or (ovh_m.get(k0, 0) > 0.5)
            if bad0:
                for j in range(1, min(4, len(lst))):
                    cj = lst[j]
                    if c0["score"] - cj["score"] <= max_gap:
                        kj = (int(cj["sig_t"]), int(cj["m"]))
                        if (q3_m.get(kj, 0) < 0.5) and (ovh_m.get(kj, 0) < 0.5):
                            lst[0], lst[j] = lst[j], lst[0]
                            break
        out[ent_t] = lst
    return out


def show(tag: str, r: dict) -> dict:
    print(f"  {tag:30s} | FULL={r['full']:6.2f}x | IS={r['is']:5.2f}x VAL={r['val']:4.2f}x VLT={r['vlt']:4.2f}x | MDD={r['mdd']:6.2f}% Cal={r['cal']:4.2f} | n={r['n']:2d} wr={r['wr']:4.1f}% vlt_wr={r['vlt_wr']:4.1f}%")
    return {"tag": tag, **{k: v for k, v in r.items() if k != "trades"}}


def main() -> None:
    px = load_px_hub(VLT_HI)
    vm = build_vol_anomaly_mats(px)
    df = load_l41_pool("full")
    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc0, hd0, br0, rc0, tr0 = score_l41_scheme(feat, extras, B1_SPEC)
    ctx43 = build_l43_ctx(px, VLT_HI)
    ctx44 = build_l44_ctx(px, ctx43, VLT_HI)
    rf = extract_row_0925_feats(df, ctx44)
    def_rk = compute_best_comp_rk(ctx44, rf)
    fspecs = json.loads((L44A / "_cache/l44_frozen_specs.json").read_text())["specs"]

    # Map causal amp20 & cv to pool rows (strictly at sig_t!)
    d2i, c2m = px["d2i"], px["c2m"]
    ti = df["date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    mi = df["code6"].astype(str).str.zfill(6).map(c2m).fillna(-1).to_numpy(np.int32)
    ok = (ti >= 0) & (mi >= 0)
    row_amp20 = np.full(len(df), 0.05, dtype=np.float32)
    row_cv = np.full(len(df), 0.40, dtype=np.float32)
    a_v = vm["amp20"][ti[ok], mi[ok]]
    s_v = vm["amp20_std"][ti[ok], mi[ok]]
    row_amp20[ok] = np.where(np.isfinite(a_v), a_v, 0.05)
    row_cv[ok] = np.where(np.isfinite(s_v) & (row_amp20[ok] > 0.01), s_v / np.maximum(row_amp20[ok], 0.01), 0.40)

    # Reflexivity lookup maps for close-tie breaker
    tctx = build_t2_theme_mats(px, VLT_HI)
    proj = project_t2_atoms_to_df(df, tctx)
    d1_m, d2_m, q3_m, ovh_m = {}, {}, {}, {}
    elig_idx = np.flatnonzero(sc0 >= 95.0)
    for i in elig_idx:
        if ok[i]:
            k = (int(ti[i]), int(mi[i]))
            d1_m[k] = float(proj["d1_inst_dual"][i])
            d2_m[k] = float(proj["d2_breadth_dual"][i])
            q3_m[k] = float(proj["is_q3_pri"][i])
            ovh_m[k] = float(proj["ovh_f_max"][i])

    rows = []
    # Build queues for E0, A1c, C2
    qd_e0 = build_l41_queue(df, px, sc0, 95.0, hd0, br0, feat["tie_ortho"], rc0, tier_arr=tr0, end_cutoff=VLT_HI, top_k=8)
    sc_a1c, tr_a1c, tk_a1c = apply_l44_scheme(feat, rf, ctx43, ctx44, sc0, br0, rc0, tr0, fspecs["A1c"], def_rk)
    qd_a1c = build_l41_queue(df, px, sc_a1c, 95.0, hd0, br0, feat["tie_ortho"], rc0, tier_arr=tr_a1c, end_cutoff=VLT_HI, top_k=tk_a1c)
    sc_c2, tr_c2, tk_c2 = apply_l44_scheme(feat, rf, ctx43, ctx44, sc0, br0, rc0, tr0, fspecs["C2"], def_rk)
    qd_c2 = build_l41_queue(df, px, sc_c2, 95.0, hd0, br0, feat["tie_ortho"], rc0, tier_arr=tr_c2, end_cutoff=VLT_HI, top_k=tk_c2)

    print("=== PARITY CHECK (EXACT E0=115.49x, A1c=141.63x, C2=171.15x) ===")
    rows.append(show("BASE_E0", run_exact_sim(px, vm, qd_e0, IS_LO, VLT_HI, "E0")))
    rows.append(show("BASE_A1c", run_exact_sim(px, vm, qd_a1c, IS_LO, VLT_HI, "E0")))
    rows.append(show("BASE_C2", run_exact_sim(px, vm, qd_c2, IS_LO, VLT_HI, "E0")))

    print("\n=== TRACK 1: BUY-SIDE VOLATILITY FLOOR (FILTER DEAD LOW-VOL STOCKS) ===")
    for nm, sc_in, tr_in, tk_in in [("E0", sc0, tr0, 8), ("C2", sc_c2, tr_c2, tk_c2)]:
        for th, lbl in [(0.028, "Amp28"), (0.032, "Amp32"), (0.035, "Amp35_NonPOL")]:
            if "NonPOL" in lbl:
                keep = (row_amp20 >= th) | (br0 == "POL")
            else:
                keep = row_amp20 >= th
            sc_f = np.where(keep, sc_in, -1e9)
            qd_f = build_l41_queue(df, px, sc_f, 95.0, hd0, br0, feat["tie_ortho"], rc0, tier_arr=tr_in, end_cutoff=VLT_HI, top_k=tk_in)
            rows.append(show(f"{nm}_{lbl}", run_exact_sim(px, vm, qd_f, IS_LO, VLT_HI, "E0")))
        # Soft deprioritize low-vol (tier -1 if amp20 < 3.0%, fallback if no high-vol cand)
        tr_soft = np.where(row_amp20 >= 0.030, tr_in + 1, tr_in).astype(np.int8)
        qd_s = build_l41_queue(df, px, sc_in, 95.0, hd0, br0, feat["tie_ortho"], rc0, tier_arr=tr_soft, end_cutoff=VLT_HI, top_k=tk_in)
        rows.append(show(f"{nm}_SoftPrior_Amp30", run_exact_sim(px, vm, qd_s, IS_LO, VLT_HI, "E0")))

    print("\n=== TRACK 2: CLOSE-TIE REFLEXIVITY BREAKER (NEVER OVERRIDE BIG SCORE LEAD) ===")
    for nm, qd_in in [("E0", qd_e0), ("C2", qd_c2)]:
        qd_r1 = build_close_tie_queue(qd_in, d1_m, d2_m, q3_m, ovh_m, 3.0, "d1d2")
        qd_r2 = build_close_tie_queue(qd_in, d1_m, d2_m, q3_m, ovh_m, 4.0, "no_q3ovh")
        rows.append(show(f"{nm}_CloseTie_D1D2(<=3)", run_exact_sim(px, vm, qd_r1, IS_LO, VLT_HI, "E0")))
        rows.append(show(f"{nm}_CloseTie_NoQ3Ov(<=4)", run_exact_sim(px, vm, qd_r2, IS_LO, VLT_HI, "E0")))

    print("\n=== TRACK 3: CONSTRUCTIVE EXITS (WEAK-BAR SPLIT & VOL-ADAPTIVE STOP) ===")
    for nm, qd_in in [("E0", qd_e0), ("C2", qd_c2)]:
        for em in ("X1_WeakSplit", "X2_VolStop", "X3_WeakSplit_VolStop"):
            rows.append(show(f"{nm}_{em}", run_exact_sim(px, vm, qd_in, IS_LO, VLT_HI, em)))

    pd.DataFrame(rows).to_csv(THIS / "l44d_iterations.csv", index=False)

if __name__ == "__main__":
    main()
