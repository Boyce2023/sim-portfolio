#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_plateau_and_ew_diffs.py — Adversarial EW swap dump & parameter plateau audit for POL_BT & PB_HN."""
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
OUT_DIR = Path(__file__).resolve().parent
FUND_DIR = ROOT / "sim-portfolio/backtests_astock2/fund_all_signals_l47_20261209"
SEESAW_DIR = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"
for _p in (str(OUT_DIR), str(FUND_DIR), str(SEESAW_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_block1_l47_joint as rb1  # noqa: E402
import block1_eval_lib as b1e  # noqa: E402
import l47_common as c2  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import rolling_pit_bt_lib as rpit  # noqa: E402
import us_chain_split_lib as ulib  # noqa: E402
from step2_strict_pit_fund_audit import check_trunc, eval_ctx_full  # noqa: E402
from step3_branch_solo_and_joint_ablation import build_att_bundle  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def dump_ew_swaps(name: str, base_m: dict, new_m: dict) -> None:
    print(f"\n--- EW Top1 Swaps: {name} ---")
    for sd in sorted(set(base_m) | set(new_m)):
        rb, rn = base_m.get(sd), new_m.get(sd)
        cb = rb["code"] if rb else "CASH"
        cp = rn["code"] if rn else "CASH"
        if cb != cp:
            br_s = rn["strat"] if rn else rb["strat"]
            retb = rb["ret_pct"] if rb else 0.0
            retn = rn["ret_pct"] if rn else 0.0
            nb = rb["name"] if rb else "CASH"
            nn = rn["name"] if rn else "CASH"
            print(f"  {sd} ({br_s}): {cb} {nb} ({retb:+.2f}%) -> {cp} {nn} ({retn:+.2f}%) | diff={retn-retb:+.2f}pp")


def main() -> None:
    t0 = time.time()
    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    _, (f5a_ctx, f5a_pctx, f5a_zf) = rb1.build_f5a_pair(full_cut, "full")
    _, (tr_ctx, tr_pctx, tr_zf) = rb1.build_f5a_pair(trunc_cut, "trunc")

    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc0_f, tr0_f, _, br0_f, hd0_f = c2.apply_l47_scheme(f5a_ctx, f5a_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_f = s2.apply_zsxq_overlay(sc0_f, br0_f, f5a_zf, rpit.ZCFG)
    sc0_t, tr0_t, _, br0_t, hd0_t = c2.apply_l47_scheme(tr_ctx, tr_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_t = s2.apply_zsxq_overlay(sc0_t, br0_t, tr_zf, rpit.ZCFG)

    ab_f = build_att_bundle(f5a_ctx, full_cut)
    ab_t = build_att_bundle(tr_ctx, trunc_cut)

    _, base_tr, base_t1, _ = eval_ctx_full(f5a_ctx, f5a_pctx, f5a_zf, sw1_map, full_cut)

    def _run_spec(vid: str, mod_fn):
        scf = mod_fn(sc0_f, br0_f, ab_f)
        sct = mod_fn(sc0_t, br0_t, ab_t)
        row, tr_df, t1, _ = eval_ctx_full(f5a_ctx, f5a_pctx, f5a_zf, sw1_map, full_cut, sc_ovr=scf)
        tok = check_trunc(tr_ctx, tr_pctx, tr_zf, sw1_map, tr_df, trunc_cut, sc_t=sct)
        p_dev = b1e.paired_top1_summary(base_t1, t1, c2.IS_LO, "2025-12-31")
        p_26 = b1e.paired_top1_summary(base_t1, t1, "2026-01-01", full_cut)
        diffs = rpit.diff_trades_full(vid, base_tr, tr_df)
        row.update({
            "id": vid, "trunc_ok": tok, "n_diff_all": len(diffs),
            "p_dev_bw": f"{p_dev['better']}/{p_dev['worse']}", "p_dev_pp": p_dev["d_mean_pp"],
            "p_26_bw": f"{p_26['better']}/{p_26['worse']}", "p_26_pp": p_26["d_mean_pp"],
        })
        print(
            f"  {vid:26s} | DEV={row['DEV5Y_30x']:6.2f}x 26={row['OOS26_30x']:4.2f}x VLT={row['VLT_30x']:4.2f}x FULL={row['FULL_30x']:6.2f}x(120={row['FULL_120x']:6.2f}x cal={row['FULL_cal']:4.2f}) "
            f"| EW_DEV={row['EW_DEV5Y_30x']:5.2f}x EW_26={row['EW_OOS26_30x']:4.2f}x | pDEV={row['p_dev_bw']}({row['p_dev_pp']:+.2f}) p26={row['p_26_bw']}({row['p_26_pp']:+.2f}) | d={len(diffs)} tr={tok}"
        )
        return row, t1

    specs = [
        ("POL_BT30_M3U", lambda s, b, a: np.where((s >= 95) & (b == "POL") & (a["bt_inst_buy_30d"] == 1), s - 3.0, s)),
        ("POL_BT30_M5U", lambda s, b, a: np.where((s >= 95) & (b == "POL") & (a["bt_inst_buy_30d"] == 1), s - 5.0, s)),
        ("POL_BT30_M8U", lambda s, b, a: np.where((s >= 95) & (b == "POL") & (a["bt_inst_buy_30d"] == 1), s - 8.0, s)),
        ("POL_BT30_VETO", lambda s, b, a: np.where((s >= 95) & (b == "POL") & (a["bt_inst_buy_30d"] == 1), -1e9, s)),
        ("POL_BT60_M5U", lambda s, b, a: np.where((s >= 95) & (b == "POL") & (a["bt_inst_buy_60d"] == 1), s - 5.0, s)),
        ("POL_BT60_VETO", lambda s, b, a: np.where((s >= 95) & (b == "POL") & (a["bt_inst_buy_60d"] == 1), -1e9, s)),
        ("PB_HN_D5_VETO", lambda s, b, a: np.where((s >= 95) & (b == "PB") & (a["hn_clean"] >= 5.0), -1e9, s)),
        ("PB_HN_D8_VETO", lambda s, b, a: np.where((s >= 95) & (b == "PB") & (a["hn_clean"] >= 8.0), -1e9, s)),
        ("PB_HN_D10_VETO", lambda s, b, a: np.where((s >= 95) & (b == "PB") & (a["hn_clean"] >= 10.0), -1e9, s)),
        ("PB_HN_D12_VETO", lambda s, b, a: np.where((s >= 95) & (b == "PB") & (a["hn_clean"] >= 12.0), -1e9, s)),
        ("PB_HN_D15_VETO", lambda s, b, a: np.where((s >= 95) & (b == "PB") & (a["hn_clean"] >= 15.0), -1e9, s)),
        ("PB_HN_D10_M5U", lambda s, b, a: np.where((s >= 95) & (b == "PB") & (a["hn_clean"] >= 10.0), s - 5.0, s)),
        ("PB_HN_D10_M8U", lambda s, b, a: np.where((s >= 95) & (b == "PB") & (a["hn_clean"] >= 10.0), s - 8.0, s)),
        ("CLEAN2_POL5U_PB10V", lambda s, b, a: np.where((s >= 95) & (b == "PB") & (a["hn_clean"] >= 10.0), -1e9, np.where((s >= 95) & (b == "POL") & (a["bt_inst_buy_30d"] == 1), s - 5.0, s))),
        ("CLEAN2_POLV_PB10V", lambda s, b, a: np.where((s >= 95) & (((b == "PB") & (a["hn_clean"] >= 10.0)) | ((b == "POL") & (a["bt_inst_buy_30d"] == 1))), -1e9, s)),
    ]
    rows = []
    t1_keep = {}
    for vid, fn in specs:
        r, t1 = _run_spec(vid, fn)
        rows.append(r)
        if vid in ("POL_BT30_M5U", "POL_BT30_VETO", "PB_HN_D10_VETO", "PB_HN_D10_M5U", "CLEAN2_POL5U_PB10V"):
            t1_keep[vid] = t1

    pd.DataFrame(rows).to_csv(OUT_DIR / "step4_plateau_results.csv", index=False)
    for k, t1 in t1_keep.items():
        dump_ew_swaps(k, base_t1, t1)
    print(f"Done Step 4 in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
