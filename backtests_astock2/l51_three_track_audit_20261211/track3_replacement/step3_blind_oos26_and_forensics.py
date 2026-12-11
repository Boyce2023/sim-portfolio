#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_blind_oos26_and_forensics.py — ONE-SHOT Blind 2026 OOS Evaluation & Forensics."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from track3_common import ref, rext, s4a, st2_ref
from step0_verify_baseline_and_nf_gate0 import CACHE_DIR, OUT_DIR, build_and_cache_step0
from l51_layer_builder import build_l51_modular
from layer_c_atoms import compute_layer_c_atoms
from track3_forensics_lib import run_50x_joint_perturb_watch, verify_trunc_2024_and_raw_spot


def _extract_d15(name: str, r: dict, e80: dict) -> dict:
    ew, s2, mc = r["EW_Top1"], r["TwoSlot"], r["MC50_Perturb5"]
    return {
        "name": name,
        "nD_FU": ew["FULL_30"]["n"], "nD_26": ew["OOS26_30"]["n"],
        "EW_TR": ew["TRAIN_30"]["mult"], "EW_VL": ew["VAL_30"]["mult"], "EW_26": ew["OOS26_30"]["mult"], "EW_FU": ew["FULL_30"]["mult"],
        "EW_MDD_FU": ew["FULL_30"]["mdd_pct"], "EW_Cal_FU": ew["FULL_30"]["calmar"], "EW_Ex300_26": ew["OOS26_30"]["ex300_pct"],
        "EW80_FU": e80["EW80_FU"], "EW80_26": e80["EW80_26"], "EW120_FU": ew["FULL_120"]["mult"], "EW_Ex3_FU": ew["FULL_30"]["ex3_mult"], "EW_Ex5_30": e80["EW_Ex5_30"],
        "2S_TR": s2["30bps"]["TRAIN"]["mult"], "2S_VL": s2["30bps"]["VAL"]["mult"], "2S_26": s2["30bps"]["OOS26"]["mult"], "2S_FU": s2["30bps"]["FULL"]["mult"],
        "2S_MDD_FU": s2["30bps"]["FULL"]["mdd_pct"], "2S_Cal_FU": s2["30bps"]["FULL"]["calmar"], "2S_Ex3_FU": s2["30bps"]["FULL"]["ex3_mult"], "2S_Ex300_26": s2["30bps"]["OOS26"]["ex300_pct"],
        "2S80_FU": e80["2S80_FU"], "2S80_26": e80["2S80_26"], "2S120_FU": s2["120bps"]["FULL"]["mult"],
        "Act1S_FU": mc["FULL"]["Actual_Start0"], "Act1S_VL": mc["VAL_OOS"]["Actual_Start0"], "Act1S_26": mc["OOS26"]["Actual_Start0"],
        "Act1S_Ex3_FU": mc["FULL"]["Actual_Start0_Ex3"], "Act1S_MDD_FU": mc["FULL"]["Actual_Start0_MDD"], "Act1S_Cal_FU": mc["FULL"]["Actual_Start0_Calmar"],
        "Act1S_Ex300_26": mc["OOS26"]["Actual_Start0_Ex300"], "Act1S80_FU": e80["Act1S80_FU"], "Act1S120_FU": e80["Act1S120_FU"],
        "P5Med_FU": mc["FULL"]["Perturb5_Med"], "P5P10_FU": mc["FULL"]["Perturb5_P10"], "P5Med_26": mc["OOS26"]["Perturb5_Med"], "P5P10_26": mc["OOS26"]["Perturb5_P10"],
    }


def main() -> None:
    df, feat = build_and_cache_step0(force=False)
    px_all = ref._get_px("2026-12-02")
    bun_all = s4a.build_pit_bundle(df, px_all, "2026-12-02", s4a.build_m2_seesaw_pit(px_all, "2026-12-02"), s4a.build_m3_resid_pit(px_all, "2026-12-02"))
    lc = compute_layer_c_atoms(df, feat)
    is_pb = feat["br0_f5a"].fillna(df["br_l48"]).to_numpy() == "PB"
    nf06 = feat["NF06_NEAR_MA20_BAND"].to_numpy(np.float64)

    cands = [
        ("L51_BASELINE", build_l51_modular(df, feat, bun_all)),
        ("WATCH_S6c2_PBDMA20_NF06_w15", build_l51_modular(df, feat, bun_all, sc0_delta=-lc["C_PB_DMA20_PWL"] + np.where(is_pb, 15.0 * nf06, 0.0))),
        ("PRUNE_S7a_DEAD_M1", build_l51_modular(df, feat, bun_all, off_mods={"M1a_POL_STRICT_KICK", "M1_GT180_PEN3"})),
    ]

    i1 = int(np.searchsorted(px_all["dates"], "2026-12-02", side="right")) - 1
    out_rows, top1_map, tr30_map = [], {}, {}
    for nm, sp in cands:
        r = rext.evaluate_strategy_ext(df, sp["sc"], sp["hd"], tier_vec=sp["tr"], tie_vec=sp["tie"], px=px_all, end_date="2026-12-02")
        e80 = st2_ref.eval_80bps_extras(df, sp["sc"], sp["hd"], sp["tr"], sp["tie"], None, px_all, "2026-12-02")
        out_rows.append(_extract_d15(nm, r, e80))
        top1, pool, sig_ti, _, _, hd_v, jj = ref._pick_and_sort_pool(df, sp["sc"], sp["hd"], None, None, -2.0, 4.5, 95.0, sp["tr"], sp["tie"], None, i1)
        _, _, tr30, _, _, _ = rext._build_ew_and_traces(px_all, df, top1, pool, sig_ti, jj, hd_v, None, None, i1)
        top1_map[nm], tr30_map[nm] = top1, tr30

    res_df = pd.DataFrame(out_rows)
    res_df.to_csv(OUT_DIR / "track3_oos26_winners.csv", index=False)
    print("=== FULL & BLIND 2026 OOS D15 SCORECARD ===")
    print(res_df[["name", "nD_FU", "nD_26", "EW_TR", "EW_VL", "EW_26", "EW_FU", "EW80_FU", "EW120_FU", "2S_FU", "2S_26", "Act1S_FU", "Act1S_26", "Ex3_FU" if "Ex3_FU" in res_df else "Act1S_Ex3_FU", "P5Med_FU", "P5P10_FU"]].to_string(index=False))

    # Full 2021-2026 diff_days autopsy (WATCH vs BASE, PRUNE_S7a vs BASE)
    diff_rows = []
    for nm in ("WATCH_S6c2_PBDMA20_NF06_w15", "PRUNE_S7a_DEAD_M1"):
        t0, t1 = top1_map["L51_BASELINE"], top1_map[nm]
        sc_w = dict(cands)[nm]["sc"]
        sc_b = dict(cands)[0][1]["sc"] if False else cands[0][1]["sc"]
        for et in sorted(set(t0) | set(t1)):
            if ref.CUTOFF_924_LO <= str(px_all["dates"][et]) <= ref.CUTOFF_924_HI:
                continue
            if t0.get(et) != t1.get(et):
                r0, r1 = t0.get(et), t1.get(et)
                v0 = tr30_map["L51_BASELINE"][et][2] * 100.0 if r0 is not None else 0.0
                v1 = tr30_map[nm][et][2] * 100.0 if r1 is not None else 0.0
                diff_rows.append({"cand": nm, "entry_date": str(px_all["dates"][et]), "base_code": str(df.loc[r0, "code6"]) if r0 is not None else "CASH", "base_ret": round(v0, 2), "new_code": str(df.loc[r1, "code6"]) if r1 is not None else "CASH", "new_ret": round(v1, 2), "delta_pct": round(v1 - v0, 2)})
    pd.DataFrame(diff_rows).to_csv(CACHE_DIR / "oos26_diff_days.csv", index=False)
    print("\n=== FULL DIFF DAYS AUTOPSY ===")
    print(pd.DataFrame(diff_rows).to_string(index=False) if diff_rows else "NONE (0 diff days)")

    mc50 = run_50x_joint_perturb_watch(df, feat, bun_all, px_all, lc["C_PB_DMA20_PWL"], nf06, n_seeds=50)
    tr_chk, spot_df = verify_trunc_2024_and_raw_spot(df, feat, cands[1][1]["sc"], cands[1][1]["hd"], cands[1][1]["tr"], cands[1][1]["tie"], px_all, top1_map["WATCH_S6c2_PBDMA20_NF06_w15"], tr30_map["WATCH_S6c2_PBDMA20_NF06_w15"])
    spot_df.to_csv(CACHE_DIR / "raw_adaily_5trade_spot.csv", index=False)
    forensics = {"mc50_joint_perturb_10pct": mc50, "trunc_and_spot": tr_chk}
    (CACHE_DIR / "part3_forensics.json").write_text(json.dumps(forensics, indent=2))
    print("\n=== FORENSICS ===")
    print(json.dumps(forensics, indent=2))
    print(spot_df.to_string(index=False))


if __name__ == "__main__":
    main()
