#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3b_inspect_top_candidates.py — Deep audit of B4_W4B1_CROWD350, C2_PM_NH, B5_LOW_FC & plateau."""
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
sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"))

import run_block1_l47_joint as rb1  # noqa: E402
import block1_eval_lib as b1e  # noqa: E402
import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import rolling_pit_bt_lib as rpit  # noqa: E402
import us_chain_split_lib as ulib  # noqa: E402
from step3_layer2_ablation import build_row_fund_bundle, eval_on_ctx  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def main() -> None:
    t0 = time.time()
    full_cut = c2.VLT_HI
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    _, (f5a_ctx, f5a_pctx, f5a_zf) = rb1.build_f5a_pair(full_cut, "full")
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc0, tr0, _, br0, hd0 = c2.apply_l47_scheme(f5a_ctx, f5a_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0 = s2.apply_zsxq_overlay(sc0, br0, f5a_zf, rpit.ZCFG)
    fb = build_row_fund_bundle(f5a_ctx, full_cut)
    elig = sc0 >= 95.0

    # 1. Inspect Daily-EW diffs for key candidates
    def _ew_diffs(name: str, sc_m: np.ndarray, base_map: dict):
        qd = p2c.build_l45_queue(f5a_ctx["b"], sc_m, tr0, int(sp["cfg"].get("top_k", 999)), sp, f5a_ctx["rmaps"], full_cut, hd_arr=hd0, br_arr=br0)
        vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)
        rew = b1e.eval_daily_ew_top1(f5a_ctx, qd, c2.IS_LO, full_cut, 30.0, 95.0, vf)
        m = rew["top1_map"]
        print(f"\n=== Daily-EW Top1 Swaps for {name} ===")
        for sd in sorted(set(base_map) | set(m)):
            rb = base_map.get(sd)
            rn = m.get(sd)
            cb = rb["code"] if rb else "CASH"
            cn = rn["code"] if rn else "CASH"
            if cb != cn:
                retb = rb["ret_pct"] if rb else 0.0
                retn = rn["ret_pct"] if rn else 0.0
                nb = rb["name"] if rb else "CASH"
                nn = rn["name"] if rn else "CASH"
                print(f"  {sd} ({rn['strat'] if rn else rb['strat']}): {cb} {nb} ({retb:+.2f}%) -> {cn} {nn} ({retn:+.2f}%) | diff={retn-retb:+.2f}pp")

    _, _, base_t1 = eval_on_ctx(f5a_ctx, sw1_map, full_cut, sc0, tr0, br0, hd0)

    sc_b4 = sc0.astype(np.float64, copy=True)
    cr_pen = np.clip((fb["fc_full"] - 350.0) / 200.0, 0.0, 1.0) * (br0 != "PB") * (fb["pm_nh"] == 0)
    sc_b4[elig] = np.maximum(sc_b4[elig] - 3.5 * cr_pen[elig], 95.01)
    _ew_diffs("B4_W4B1_CROWD350_C35", sc_b4, base_t1)

    sc_c2 = sc0.astype(np.float64, copy=True)
    bon_c2 = np.where(fb["pm_nh"] >= 2.0, 4.0, np.where(fb["pm_nh"] >= 1.0, 2.5, 0.0))
    m_c2 = elig & np.isin(br0, ["SG", "PB", "US"])
    sc_c2[m_c2] = np.maximum(sc_c2[m_c2] + bon_c2[m_c2], 95.01)
    _ew_diffs("C2_PM_NH_OFFENSE_C4", sc_c2, base_t1)

    # 2. Parameter plateau around B4_W4B1_CROWD350 + C2 combo
    print("\n=== Parameter Plateau around Crowd350 + Offense PM_NH ===")
    specs = [("V0_BASE", 9999.0, 0.0, 0.0, 0.0)]
    for th in [250.0, 300.0, 350.0, 400.0, 450.0]:
        for w in [2.5, 3.5, 5.0, 6.0]:
            specs.append((f"CR_th{int(th)}_w{w}", th, w, 0.0, 0.0))
    specs.append(("CR_th350_w3.5_ALLBR", 350.0, 3.5, 0.0, 1.0))
    specs.append(("CR_th350_w3.5_Plus_C2_NH", 350.0, 3.5, 4.0, 0.0))
    specs.append(("CR_th350_w5.0_Plus_C2_NH", 350.0, 5.0, 4.0, 0.0))

    p_rows = []
    for lbl, th, w, c2w, allbr in specs:
        sc = sc0.astype(np.float64, copy=True)
        if w > 0:
            br_m = np.ones(len(sc), dtype=bool) if allbr > 0.5 else (br0 != "PB")
            pen = np.clip((fb["fc_full"] - th) / 200.0, 0.0, 1.0) * br_m * (fb["pm_nh"] == 0)
            sc[elig] = np.maximum(sc[elig] - w * pen[elig], 95.01)
        if c2w > 0:
            bon = np.where(fb["pm_nh"] >= 2.0, c2w, np.where(fb["pm_nh"] >= 1.0, c2w * 0.625, 0.0))
            m_off = elig & np.isin(br0, ["SG", "PB", "US"])
            sc[m_off] = np.maximum(sc[m_off] + bon[m_off], 95.01)
        row, tr_df, t1 = eval_on_ctx(f5a_ctx, sw1_map, full_cut, sc, tr0, br0, hd0)
        p_dev = b1e.paired_top1_summary(base_t1, t1, c2.IS_LO, "2025-12-31")
        p_vlt = b1e.paired_top1_summary(base_t1, t1, c2.VLT_LO, full_cut)
        p_26 = b1e.paired_top1_summary(base_t1, t1, "2026-01-01", full_cut)
        row.update({
            "id": lbl,
            "p_dev_bw": f"{p_dev['better']}/{p_dev['worse']}", "p_dev_pp": p_dev["d_mean_pp"],
            "p_vlt_bw": f"{p_vlt['better']}/{p_vlt['worse']}", "p_vlt_pp": p_vlt["d_mean_pp"],
            "p_26_bw": f"{p_26['better']}/{p_26['worse']}", "p_26_pp": p_26["d_mean_pp"],
        })
        p_rows.append(row)
        print(f"  {lbl:24s} | DEV={row['DEV5Y_30x']:6.2f}x 26={row['OOS26_30x']:4.2f}x VLT={row['VLT_30x']:4.2f}x FULL={row['FULL_30x']:6.2f}x | EW_DEV={row['EW_DEV5Y_30x']:5.2f}x EW_26={row['EW_OOS26_30x']:4.2f}x EW_VLT={row['EW_VLT_30x']:4.2f}x | pDEV={row['p_dev_bw']}({row['p_dev_pp']:+.2f}pp) pVLT={row['p_vlt_bw']}({row['p_vlt_pp']:+.2f}pp)")

    pd.DataFrame(p_rows).to_csv(OUT_DIR / "layer2_plateau_results.csv", index=False)
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
