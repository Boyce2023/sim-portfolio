#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_stage1_per_branch.py — Isolated single-branch L4.7 ablation across 5 attention factors."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_attention_split_and_merged_20261209"
SEESAW_DIR = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"
for p in (str(OUT_DIR), str(SEESAW_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import attention_modifiers as amod  # noqa: E402
import eval_l47_helpers as evh  # noqa: E402
import run_block1_l47_joint as rb1  # noqa: E402
import l47_common as c2  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"

VARIANTS = [
    "V0_BASE",
    "A1_SIL_YIELD", "A2_SIL_PEN3_U", "A3_SIL_PEN5_U", "A4_SIL_PEN8_U", "A5_SIL_VETO",
    "A6_HOT_ADD3_C", "A7_HOT_ADD3_U", "A8_HOT_ADD5_U", "A9_HOT3_SIL5_C", "A10_HOT3_SIL5_U",
    "B1_LHB60_ADD2_C", "B2_LHB60_ADD3_C", "B3_LHB60_ADD3_U", "B4_LHB60_ADD5_U",
    "B5_LHB_INST_ADD3_C", "B6_LHB_INST_ADD3_U", "B7_LHB0_PEN3_U",
    "C1_ZT60_ADD2_C", "C2_ZT60_ADD3_C", "C3_ZT60_ADD3_U", "C4_ZT60_ADD5_U",
    "C5_ZT60_SWEET_C", "C6_ZT60_SWEET_U", "C7_ZT0_PEN3_U",
    "D1_BROK30_ADD3_C", "D2_BROK30_ADD3_U", "D3_BROK_ORG2_ADD3_C", "D4_BROK_ORG2_ADD3_U",
    "D5_BROK0_PEN3_U", "D6_BROK0_PEN5_U", "D7_BROK_COMBO_C",
    "E1_CROWD350_C", "E2_CROWD350_U", "E3_PM_NH_ADD_C", "E4_PM_NH_ADD_U", "E5_CROWD_PMNH_C",
]


def _load_bun(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    z = np.load(npz_path, allow_pickle=False)
    sc0, tr0, br0, hd0 = z["sc0"], z["tr0"], z["br0"], z["hd0"]
    bun = {k: z[k] for k in z.files if k not in ("sc0", "tr0", "br0", "hd0")}
    return sc0, tr0, br0, hd0, bun


def main() -> None:
    t0 = time.time()
    full_cut = c2.VLT_HI
    tm = pd.read_parquet(ROOT / "sim-portfolio/data/local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    (_, _, _), (f5a_ctx, _, _) = rb1.build_f5a_pair(full_cut, "full")
    qs_f = c2.build_fast_queue_static(f5a_ctx, full_cut)
    rc0 = f5a_ctx["b"]["rc0"]
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    top_k = int(sp["cfg"].get("top_k", 999))
    sc0, tr0, br0, hd0, bun = _load_bun(OUT_DIR / "_cache/attn_full.npz")

    rows = []
    for br in ["POL", "US", "SG", "PB", "ROT"]:
        print(f"\n=== STAGE 1 ISOLATED BRANCH: {br} ===")
        b_row, base_tr, base_t1 = evh.eval_single_branch(
            f5a_ctx, qs_f, sw1_map, full_cut, br, sc0, tr0, br0, hd0, rc0, top_k, None, None,
        )
        b_row.update({"branch": br, "id": "V0_BASE", "n_diff_all": 0, "n_diff_z25": 0,
                      "p_dev_chg": 0, "p_dev_bw": "0/0", "p_dev_pp": 0.0,
                      "p_z25_chg": 0, "p_z25_bw": "0/0", "p_z25_pp": 0.0,
                      "p_26_chg": 0, "p_26_bw": "0/0", "p_26_pp": 0.0})
        rows.append(b_row)
        print(f"  V0_BASE            | DEV={b_row['DEV_30x']:5.2f}x(n={b_row['DEV_n']:2d},wr={b_row['DEV_wr']:4.1f}%) EW_DEV={b_row['EW_DEV_30x']:4.2f}x | Z25={b_row['Z25_30x']:4.2f}x(solo={b_row['Z25_solo_30x']:4.2f}x,n={b_row['Z25_n']:2d}) EW_Z25={b_row['EW_Z25_30x']:4.2f}x | O26={b_row['O26_30x']:4.2f}x(n={b_row['O26_n']:2d})")

        for vid in VARIANTS[1:]:
            sc_m = amod.apply_stage1_variant(vid, sc0, bun)
            r, _, _ = evh.eval_single_branch(
                f5a_ctx, qs_f, sw1_map, full_cut, br, sc_m, tr0, br0, hd0, rc0, top_k, base_tr, base_t1,
            )
            r.update({"branch": br, "id": vid})
            rows.append(r)
            changed = (r["n_diff_all"] > 0) or (r["p_dev_chg"] > 0) or (r["p_z25_chg"] > 0) or (r["p_26_chg"] > 0)
            if changed:
                print(
                    f"  {vid:18s} | DEV={r['DEV_30x']:5.2f}x(wr={r['DEV_wr']:4.1f}%,n={r['DEV_n']:2d}) EW_DEV={r['EW_DEV_30x']:4.2f}x | "
                    f"Z25={r['Z25_30x']:4.2f}x(solo={r['Z25_solo_30x']:4.2f}x,n={r['Z25_n']:2d}) EW_Z25={r['EW_Z25_30x']:4.2f}x | "
                    f"O26={r['O26_30x']:4.2f}x | pDEV={r['p_dev_bw']}({r['p_dev_pp']:+.1f}) pZ25={r['p_z25_bw']}({r['p_z25_pp']:+.1f})"
                )

    out_csv = OUT_DIR / "stage1_per_branch_results.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv} ({len(rows)} rows) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
