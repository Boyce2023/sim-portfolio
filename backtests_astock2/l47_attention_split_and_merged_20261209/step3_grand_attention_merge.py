#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_grand_attention_merge.py — Combine Batch-1 S5_CLEAN_ABCDE + Batch-2 POL_BT30 & PB_HN10 with strict PIT & trunc check."""
from __future__ import annotations
import os, sys
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
D1 = ROOT / "sim-portfolio/backtests_astock2/l47_attention_split_and_merged_20261209"
D2 = ROOT / "sim-portfolio/backtests_astock2/l47_new_attention_3src_20261209"
SEESAW = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"
for p in (str(D1), str(D2), str(SEESAW)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_l47_helpers as evh
import stage2_schemes as s2s
import step2_stage2_merged_l47 as s2m
import run_block1_l47_joint as rb1
import block1_eval_lib as b1e
import l47_common as c2
import rolling_pit_bt_lib as rpit
import step3_branch_solo_and_joint_ablation as s3b

def _apply_grand(mode, sc0, br0, bun, ab):
    sc = s2s.apply_stage2_scheme("S5_BRANCH_ABCDE_C", sc0, br0, bun, p_hot=0.0) if mode != "BASE" else sc0.astype(np.float64, copy=True)
    if mode in ("BASE", "S5_ONLY"):
        return sc
    elig = sc >= 95.0
    is_pol = (br0 == "POL") & elig
    is_pb = (br0 == "PB") & elig
    bt30 = ab["bt_inst_buy_30d"] == 1
    hn10 = np.isfinite(ab["hn_clean"]) & (ab["hn_clean"] >= 10.0)
    if "BT5U" in mode:
        sc[is_pol & bt30] -= 5.0
    elif "BT5C" in mode:
        sc[is_pol & bt30] = np.maximum(sc[is_pol & bt30] - 5.0, 95.01)
    if "HN8U" in mode:
        sc[is_pb & hn10] -= 8.0
    elif "HNVETO" in mode:
        sc[is_pb & hn10] = -1e9
    return sc

def main():
    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    tm = pd.read_parquet(ROOT / "sim-portfolio/data/local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    (_, _, _), (f5a_ctx, _, _) = rb1.build_f5a_pair(full_cut, "full")
    qs_f = c2.build_fast_queue_static(f5a_ctx, full_cut)
    rc_f = f5a_ctx["b"]["rc0"]
    top_k = int(c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]["cfg"].get("top_k", 999))
    sc0_f, tr0_f, br0_f, hd0_f, bun_f = s2m._load_bun(D1 / "_cache/attn_full.npz")
    ab_f = s3b.build_att_bundle(f5a_ctx, full_cut)

    (_, _, _), (f5a_tr, _, _) = rb1.build_f5a_pair(trunc_cut, "trunc")
    qs_t = c2.build_fast_queue_static(f5a_tr, trunc_cut)
    rc_t = f5a_tr["b"]["rc0"]
    sc0_t, tr0_t, br0_t, hd0_t, bun_t = s2m._load_bun(D1 / "_cache/attn_trunc.npz")
    ab_t = s3b.build_att_bundle(f5a_tr, trunc_cut)

    modes = ["BASE", "S5_ONLY", "S5_BT5C_HN8U", "S5_BT5U_HN8U", "S5_BT5U_HNVETO"]
    base_tr = base_t1 = None
    out_rows = []
    for m in modes:
        sc_m = _apply_grand(m, sc0_f, br0_f, bun_f, ab_f)
        r, tr_df, t1 = evh.eval_full_l47(f5a_ctx, qs_f, sw1_map, full_cut, sc_m, tr0_f, br0_f, hd0_f, rc_f, top_k)
        sc_mt = _apply_grand(m, sc0_t, br0_t, bun_t, ab_t)
        _, tr_tr, _ = evh.eval_full_l47(f5a_tr, qs_t, sw1_map, trunc_cut, sc_mt, tr0_t, br0_t, hd0_t, rc_t, top_k)
        pre_f = tr_df[tr_df["entry_date"] <= trunc_cut].reset_index(drop=True)
        tr_ok = (len(pre_f) == len(tr_tr)) and (pre_f["code"].tolist() == tr_tr["code"].tolist()) and (pre_f["entry_date"].tolist() == tr_tr["entry_date"].tolist())
        if m == "BASE":
            base_tr, base_t1 = tr_df, t1
        diffs = rpit.diff_trades_full(m, base_tr, tr_df) if m != "BASE" else []
        print(f"{m:<15} | DEV={r['DEV5Y_30x']:6.2f}x | Z25={r['Z25_30x']:5.2f}x(EW {r['EW_Z25_30x']:4.2f}x) | 26={r['OOS26_30x']:4.2f}x(VLT {r['VLT_30x']:4.2f}x) | FULL={r['FULL_30x']:7.2f}x(120={r['FULL_120x']:6.2f}x,ex3={r['FULL_ex3x']:6.2f}x,MDD={r['FULL_mdd']:6.2f}%,Cal={r['FULL_cal']:4.2f}) | EW_FULL={r['EW_FULL_30x']:5.2f}x(VLT_EW={r['EW_VLT_30x']:4.2f}x) | diff={len(diffs)} | trunc={tr_ok}")
        out_rows.append({"mode": m, "trunc_ok": tr_ok, "n_diff": len(diffs), **r})
        if m in ("S5_BT5U_HN8U", "S5_BT5U_HNVETO"):
            for d in diffs:
                print("   DIFF:", d["entry_date"], d["diff_type"], d.get("base_code"), d.get("base_name"), d.get("base_ret_pct"), "->", d.get("new_code"), d.get("new_name"), d.get("new_ret_pct"))
    pd.DataFrame(out_rows).to_csv(D1 / "stage3_grand_merge_batch1_batch2.csv", index=False)

if __name__ == "__main__":
    main()
