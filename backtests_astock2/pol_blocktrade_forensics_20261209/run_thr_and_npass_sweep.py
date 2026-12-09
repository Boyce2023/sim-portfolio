#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Exact L4.8 (S5_HNVETO_NOBT) single-slot & EW backtest sweep: threshold (85..115) + n_pass filters."""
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
OUT = ROOT / "sim-portfolio/backtests_astock2/pol_blocktrade_forensics_20261209"
for p in (str(D1), str(D2), str(SEESAW)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_l47_helpers as evh
import stage2_schemes as s2s
import step2_stage2_merged_l47 as s2m
import run_block1_l47_joint as rb1
import l47_common as c2
import step3_branch_solo_and_joint_ablation as s3b


def main() -> None:
    full_cut = c2.VLT_HI
    tm = pd.read_parquet(ROOT / "sim-portfolio/data/local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    (_, _, _), (f5a_ctx, _, _) = rb1.build_f5a_pair(full_cut, "full")
    qs_f = c2.build_fast_queue_static(f5a_ctx, full_cut)
    rc_f = f5a_ctx["b"]["rc0"]
    top_k = int(c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]["cfg"].get("top_k", 999))
    sc0_f, tr0_f, br0_f, hd0_f, bun_f = s2m._load_bun(D1 / "_cache/attn_full.npz")
    ab_f = s3b.build_att_bundle(f5a_ctx, full_cut)

    sc_base = s2s.apply_stage2_scheme("S5_BRANCH_ABCDE_C", sc0_f, br0_f, bun_f, p_hot=0.0)
    sc_base[(br0_f == "PB") & (sc_base >= 95.0) & np.isfinite(ab_f["hn_clean"]) & (ab_f["hn_clean"] >= 10.0)] = -1e9

    # Precompute daily EOD pass count at thr=95
    ds_arr = f5a_ctx["b"]["df"]["date"].astype(str).str[:10].to_numpy()
    p95_m = sc_base >= 95.0
    cnt_by_d = pd.Series(p95_m.astype(np.int32)).groupby(ds_arr).transform("sum").to_numpy()
    pol_p95_cnt = pd.Series((p95_m & (br0_f == "POL")).astype(np.int32)).groupby(ds_arr).transform("sum").to_numpy()

    specs = [
        ("THR_90", sc_base.copy(), 90.0),
        ("THR_95_L48", sc_base.copy(), 95.0),
        ("THR_100", sc_base.copy(), 100.0),
        ("THR_105", sc_base.copy(), 105.0),
        ("THR_110", sc_base.copy(), 110.0),
        ("THR_115", sc_base.copy(), 115.0),
        ("POL_100_OTH_95", np.where((br0_f == "POL") & (sc_base < 100.0), -1e9, sc_base), 95.0),
        ("POL_105_OTH_95", np.where((br0_f == "POL") & (sc_base < 105.0), -1e9, sc_base), 95.0),
        ("POL_110_OTH_95", np.where((br0_f == "POL") & (sc_base < 110.0), -1e9, sc_base), 95.0),
        ("NPASS_GE2_ALL", np.where(cnt_by_d < 2, -1e9, sc_base), 95.0),
        ("NPASS_GE3_ALL", np.where(cnt_by_d < 3, -1e9, sc_base), 95.0),
        ("POL_NPASS_GE2", np.where((br0_f == "POL") & (pol_p95_cnt < 2), -1e9, sc_base), 95.0),
    ]
    rows = []
    for nm, sc_m, thr in specs:
        # eval_full_l47 hardcodes thr=95.0, so shift score by (95.0 - thr) when thr != 95.0
        sc_in = np.where(sc_m >= thr, sc_m + (95.0 - thr), -1e9) if abs(thr - 95.0) > 1e-9 else sc_m
        r, tr_df, _ = evh.eval_full_l47(f5a_ctx, qs_f, sw1_map, full_cut, sc_in, tr0_f, br0_f, hd0_f, rc_f, top_k)
        n_tr = len(tr_df)
        print(f"{nm:<16} | nTr={n_tr:3d} | DEV={r['DEV5Y_30x']:6.2f}x | Z25={r['Z25_30x']:5.2f}x | 26={r['OOS26_30x']:4.2f}x(VLT {r['VLT_30x']:4.2f}x) | FULL={r['FULL_30x']:7.2f}x(120={r['FULL_120x']:6.2f}x,MDD={r['FULL_mdd']:6.2f}%,Cal={r['FULL_cal']:4.2f}) | EW_FULL={r['EW_FULL_30x']:5.2f}x(DEV={r['EW_DEV5Y_30x']:5.2f}x,26={r['EW_OOS26_30x']:4.2f}x,VLT={r['EW_VLT_30x']:4.2f}x)")
        rows.append({"spec": nm, "n_trades": n_tr, **r})
    pd.DataFrame(rows).to_csv(OUT / "l48_thr_and_npass_sweep.csv", index=False)


if __name__ == "__main__":
    main()
