#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_summary_json.py — Aggregate all Track 1/2/Gate 5/120bps metrics into w1_cb_metrics.json."""
from __future__ import annotations

import json, pickle, sys
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import pandas as pd

from _cb_common import CACHE_DIR, OUT_DIR, load_csi300
from _cb_metrics import eval_d15_split
from run_track1_laiwuying import _spec_masks as _c_masks, _prep_df as _c_prep
from run_track2_paofu import _spec_masks as _b_masks, _prep_df as _b_prep


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records"))


def main() -> None:
    g1 = pd.read_csv(OUT_DIR / "track1_laiwuying_grid.csv")
    p1 = pd.read_csv(OUT_DIR / "track1_laiwuying_paired_exits.csv")
    g2 = pd.read_csv(OUT_DIR / "track2_paofu_grid.csv")
    p2 = pd.read_csv(OUT_DIR / "track2_paofu_paired_exits.csv")
    g5 = pd.read_csv(OUT_DIR / "gate5_s45_complement.csv")
    ortho = json.loads((OUT_DIR / "track2_ortho_l2.json").read_text(encoding="utf-8"))

    # Also check 2026-01-01..2026-12-10 full right edge on C00 & B00 (E1/E3 80bps & 120bps)
    pkg = pickle.load(open(CACHE_DIR / "_enriched_pools.pkl", "rb"))
    cal = pkg["cal"]
    c300, prev_m, _ = load_csi300()
    c0_df = pkg["sup_c"].loc[_c_masks(pkg["sup_c"])[0][1]]
    b0_df = pkg["sup_b1"].loc[_b_masks(pkg["sup_b1"])[0][1]]
    re_chk = {}
    for lbl, df_x, fn, rk in [("W1_C_C00", c0_df, _c_prep, "t1_ret20_pct_rk"), ("W1_B1_B00", b0_df, _b_prep, "t1_mr_s4_nb")]:
        for ex in ("E1", "E3"):
            for fk in ("80", "120"):
                re_chk[f"{lbl}_{ex}_{fk}_thru_1210"] = eval_d15_split(fn(df_x, ex, fk), cal, c300, prev_m, "2026-01-01", "2026-12-10", rk)

    # Print key 120bps stress numbers for verification
    print("=== 120bps STRESS (C00 & B00, E1 & E3) ===")
    for nm, p_df in [("C00", p1[p1["variant"]=="C00_BASE_P99_ar18_12_amt8_op315"]), ("B00", p2[p2["variant"]=="B00_BASE_f5_top10nb_rk80_amt8_op1025"])]:
        sub = p_df[(p_df["fee_bps"]==120) & (p_df["exit"].isin(["E1", "E2", "E3"])) & (p_df["split"].isin(["IS_21_23", "VAL_24_25", "OOS_26", "ALL_5Y"]))]
        print(f"--- {nm} 120bps ---")
        print(sub[["exit", "split", "n_raw", "dew%", "slot_wr%", "nav_x", "mdd%", "ex300_x", "d_mean_bps"]].to_string(index=False))

    print("\n=== 2026-12-10 RIGHT EDGE CHECK ===")
    for k, v in re_chk.items():
        print(k, f"n={v['n_raw']} dew={v['dew%']}% nav={v['nav_x']}x wr={v['slot_wr%']}%")

    payload = {
        "verdict": {"W1_C_LAIWUYING": "FAIL", "W1_B1_PAOFU_0925": "FAIL"},
        "track1_c00_80_120": _df_to_records(p1[p1["variant"] == "C00_BASE_P99_ar18_12_amt8_op315"]),
        "track1_grid_summary": _df_to_records(g1[g1["fee_bps"] == 80]),
        "track2_b00_80_120": _df_to_records(p2[p2["variant"] == "B00_BASE_f5_top10nb_rk80_amt8_op1025"]),
        "track2_grid_summary": _df_to_records(g2[g2["fee_bps"] == 80]),
        "track2_ortho_vs_l2": ortho,
        "gate5_s45_complement": _df_to_records(g5),
        "right_edge_20261210": re_chk,
    }
    (OUT_DIR / "w1_cb_metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Saved w1_cb_metrics.json]")


if __name__ == "__main__":
    main()
