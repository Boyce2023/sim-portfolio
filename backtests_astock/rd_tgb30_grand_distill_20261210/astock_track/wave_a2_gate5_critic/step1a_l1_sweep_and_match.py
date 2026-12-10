#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1a_l1_sweep_and_match.py — Step 1: 20cm:L1 threshold sweep & matched counterfactual vs all L1 PASS factors."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _common_critic as cc  # noqa: E402


def main() -> None:
    cc.OUT_DIR.mkdir(parents=True, exist_ok=True)
    pack = pickle.load(open(cc.W2B_DIR / "_cache_w2b.pkl", "rb"))
    l1 = pack["l1"].copy().reset_index(drop=True)
    sc0 = l1["old_score_uni"].to_numpy(float)
    km1 = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool) & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False))).to_numpy(bool)

    # 1. Uniform threshold sweep (coarse + fine grid 60..72)
    coarse_thrs = [72.0, 70.0, 68.0, 67.0, 66.0, 65.0, 64.0, 62.0, 60.0]
    fine_thrs = sorted(set(coarse_thrs) | {round(60.0 + 0.25 * i, 2) for i in range(49)})
    sweep_rows, pk_by_thr = [], {}
    for thr in fine_thrs:
        row, pk = cc.eval_l1_with_thr(f"UNI_THR_{thr:.2f}", l1, sc0, km1, pack, thr=thr)
        sweep_rows.append(row)
        pk_by_thr[thr] = pk
    df_fine = pd.DataFrame(sweep_rows)
    df_coarse = df_fine[df_fine["thr"].isin(coarse_thrs)].sort_values("thr", ascending=False)
    df_coarse.to_csv(cc.OUT_DIR / "l1_uniform_threshold_sweep.csv", index=False)
    df_fine.to_csv(cc.OUT_DIR / "l1_uniform_threshold_fine.csv", index=False)

    print("=== 1. 20cm:L1 UNIFORM THRESHOLD SWEEP (ZERO NEW FACTORS) ===")
    cols = ["tag", "n_raw", "n_trades", "y21_24_nav80", "y25_nav80", "oos26_nav80", "nav80_5y", "ex3_5y", "mdd80", "wr80", "bl7%"]
    print(df_coarse[cols].to_string(index=False))

    # 2. Evaluate all 7 L1 PASS factors vs matched-N uniform & same-step uniform
    l1_fids = ["F009", "F011", "F013", "F014", "F015", "F016", "F019"]
    tpairs = set(zip(l1["dt"].astype(str).str[:10], l1["c6"].astype(str).str.zfill(6)))
    _, lus = cc.build_lu_all(l1_fids, target_pairs=tpairs)
    pk_base = pk_by_thr[70.0]
    base_keys = set(zip(pk_base["dt"], pk_base["c6"]))

    targets = [
        ("F009", ["POS_+3", "POS_+5", "POS_+8"], 70.0 - 5.0),
        ("F011", ["REV_-3", "REV_-5", "REV_-8"], 70.0 - 5.0),
        ("F013", ["POS_+3", "POS_+5"], 70.0 - 5.0),
        ("F014", ["POS_+3", "POS_+5"], 70.0 - 3.0),
        ("F015", ["POS_+3", "POS_+5", "POS_+5_VETO_OV6"], 70.0 - 5.0),
        ("F016", ["POS_+3", "POS_+6", "POS_+9"], 70.0 - 6.0),
        ("F019", ["POS_+3", "POS_+6", "POS_+9"], 70.0 - 6.0),
    ]
    comp_rows = []
    for fid, want_vars, _ in targets:
        mod = cc.load_plugin(fid)
        dmap = dict(mod.make_deltas_20cm("L1", l1, lus[fid]))
        for vnm in want_vars:
            dlt = dmap[vnm]
            row, pk = cc.eval_l1_with_thr(f"{fid}:{vnm}", l1, sc0 + dlt, km1, pack, thr=70.0)
            vk = set(zip(pk["dt"], pk["c6"]))
            row["drop_n"] = len(base_keys - vk)
            row["add_n"] = len(vk - base_keys)
            # Closest uniform threshold by n_trades
            idx_m = (df_fine["n_trades"] - row["n_trades"]).abs().idxmin()
            mr = df_fine.loc[idx_m]
            row["uni_match_thr"] = mr["thr"]
            row["uni_match_n"] = int(mr["n_trades"])
            row["uni_21_24"] = mr["y21_24_nav80"]
            row["uni_25"] = mr["y25_nav80"]
            row["uni_26_oos"] = mr["oos26_nav80"]
            row["uni_5y"] = mr["nav80_5y"]
            row["uni_mdd"] = mr["mdd80"]
            row["uni_wr"] = mr["wr80"]
            row["uni_bl7%"] = mr["bl7%"]
            row["ratio_vs_uni5y"] = round(row["nav80_5y"] / max(mr["nav80_5y"], 1e-6), 2)
            row["ratio_vs_uni26"] = round(row["oos26_nav80"] / max(mr["oos26_nav80"], 1e-6), 2)
            comp_rows.append(row)

    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(cc.OUT_DIR / "l1_candidates_vs_uniform_matchN.csv", index=False)
    print("\n=== 2. ALL L1 PASS CANDIDATES VS MATCHED-N UNIFORM THRESHOLD ===")
    scols = ["tag", "n_trades", "drop_n", "add_n", "y21_24_nav80", "y25_nav80", "oos26_nav80", "nav80_5y", "mdd80", "bl7%",
             "uni_match_thr", "uni_match_n", "uni_21_24", "uni_25", "uni_26_oos", "uni_5y", "uni_mdd", "ratio_vs_uni5y", "ratio_vs_uni26"]
    print(df_comp[scols].to_string(index=False))


if __name__ == "__main__":
    main()
