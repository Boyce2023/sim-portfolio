#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Full L4.8 single-slot & EW backtest for POL_GE2 trade diff, NONPOL_LE3, ROT_LE3, and combo."""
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

    ds_arr = f5a_ctx["b"]["df"]["date"].astype(str).str[:10].to_numpy()
    p95 = sc_base >= 95.0
    cnt_all = pd.Series(p95.astype(np.int32)).groupby(ds_arr).transform("sum").to_numpy()
    cnt_pol = pd.Series((p95 & (br0_f == "POL")).astype(np.int32)).groupby(ds_arr).transform("sum").to_numpy()

    specs = [
        ("L48_BASE", sc_base.copy()),
        ("POL_GE2", np.where((br0_f == "POL") & (cnt_pol < 2), -1e9, sc_base)),
        ("NONPOL_LE3", np.where((br0_f != "POL") & (cnt_all >= 4), -1e9, sc_base)),
        ("NONPOL_LE5", np.where((br0_f != "POL") & (cnt_all >= 6), -1e9, sc_base)),
        ("ROT_LE3", np.where((br0_f == "ROT") & (cnt_all >= 4), -1e9, sc_base)),
        ("ROT_LE5", np.where((br0_f == "ROT") & (cnt_all >= 6), -1e9, sc_base)),
        ("POL_GE2+NONPOL_LE3", np.where(((br0_f == "POL") & (cnt_pol < 2)) | ((br0_f != "POL") & (cnt_all >= 4)), -1e9, sc_base)),
        ("POL_GE2+ROT_LE3", np.where(((br0_f == "POL") & (cnt_pol < 2)) | ((br0_f == "ROT") & (cnt_all >= 4)), -1e9, sc_base)),
    ]
    rows, tr_map = [], {}
    for nm, sc_m in specs:
        r, tr_df, _ = evh.eval_full_l47(f5a_ctx, qs_f, sw1_map, full_cut, sc_m, tr0_f, br0_f, hd0_f, rc_f, top_k)
        tr_map[nm] = tr_df
        print(f"{nm:<20} | nTr={len(tr_df):3d} | DEV={r['DEV5Y_30x']:6.2f}x | Z25={r['Z25_30x']:5.2f}x | 26={r['OOS26_30x']:4.2f}x(VLT {r['VLT_30x']:4.2f}x) | FULL={r['FULL_30x']:7.2f}x(120={r['FULL_120x']:6.2f}x,MDD={r['FULL_mdd']:6.2f}%,Cal={r['FULL_cal']:4.2f}) | EW={r['EW_FULL_30x']:5.2f}x(DEV={r['EW_DEV5Y_30x']:5.2f}x,26={r['EW_OOS26_30x']:4.2f}x,VLT={r['EW_VLT_30x']:4.2f}x)")
        rows.append({"spec": nm, "n_trades": len(tr_df), **r})
    pd.DataFrame(rows).to_csv(OUT / "l48_branch_npass_backtest.csv", index=False)

    # Exact trade diff for POL_GE2 and ROT_LE3 and NONPOL_LE3
    base = tr_map["L48_BASE"]
    for nm in ("POL_GE2", "NONPOL_LE3", "ROT_LE3"):
        alt = tr_map[nm]
        bk = set(zip(base["entry_date"].astype(str), base["code"].astype(str)))
        ak = set(zip(alt["entry_date"].astype(str), alt["code"].astype(str)))
        rem = base[[((str(d), str(c)) not in ak) for d, c in zip(base["entry_date"], base["code"])]]
        add = alt[[((str(d), str(c)) not in bk) for d, c in zip(alt["entry_date"], alt["code"])]]
        cols = [c for c in ("signal_date", "entry_date", "exit_date", "code", "name", "branch", "ret") if c in base.columns]
        print(f"\n=== TRADE DIFF: L48_BASE vs {nm} (rem={len(rem)}, add={len(add)}) ===")
        if len(rem): print("  REMOVED:\n" + rem[cols].to_string(index=False))
        if len(add): print("  ADDED:\n" + add[cols].to_string(index=False))


if __name__ == "__main__":
    main()
