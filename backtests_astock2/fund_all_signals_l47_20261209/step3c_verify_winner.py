#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3c_verify_winner.py — Verify Crowd350 (+ OffPM_NH) on trunc_2024-12-31 and B10 (868x) baseline."""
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


def apply_combo(sc0: np.ndarray, br: np.ndarray, fb: dict[str, np.ndarray], mode: str) -> np.ndarray:
    sc = sc0.astype(np.float64, copy=True)
    elig = sc >= 95.0
    if mode in ("B4_CROWD350", "COMBO_CR350_C2NH"):
        pen = np.clip((fb["fc_full"] - 350.0) / 200.0, 0.0, 1.0) * (br != "PB") * (fb["pm_nh"] == 0)
        sc[elig] = np.maximum(sc[elig] - 3.5 * pen[elig], 95.01)
    if mode == "COMBO_CR350_C2NH":
        bon = np.where(fb["pm_nh"] >= 2.0, 4.0, np.where(fb["pm_nh"] >= 1.0, 2.5, 0.0))
        m_off = elig & np.isin(br, ["SG", "PB", "US"])
        sc[m_off] = np.maximum(sc[m_off] + bon[m_off], 95.01)
    return sc


def main() -> None:
    t0 = time.time()
    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))
    vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)

    (b10_ctx, b10_pctx, b10_zf), (f5a_ctx, f5a_pctx, f5a_zf) = rb1.build_f5a_pair(full_cut, "full")
    _, (tr_ctx, tr_pctx, tr_zf) = rb1.build_f5a_pair(trunc_cut, "trunc")

    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]

    sc0_f, tr0_f, _, br_f, hd_f = c2.apply_l47_scheme(f5a_ctx, f5a_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_f = s2.apply_zsxq_overlay(sc0_f, br_f, f5a_zf, rpit.ZCFG)
    sc0_t, tr0_t, _, br_t, hd_t = c2.apply_l47_scheme(tr_ctx, tr_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_t = s2.apply_zsxq_overlay(sc0_t, br_t, tr_zf, rpit.ZCFG)
    sc0_b10, tr0_b10, _, br_b10, hd_b10 = c2.apply_l47_scheme(b10_ctx, b10_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_b10 = s2.apply_zsxq_overlay(sc0_b10, br_b10, b10_zf, rpit.ZCFG)

    fb_f = build_row_fund_bundle(f5a_ctx, full_cut)
    fb_t = build_row_fund_bundle(tr_ctx, trunc_cut)
    fb_b10 = build_row_fund_bundle(b10_ctx, full_cut)

    out_rows = []
    for pool_nm, ctx_u, sc0_u, tr0_u, br_u, hd_u, fb_u in [
        ("F5A_828", f5a_ctx, sc0_f, tr0_f, br_f, hd_f, fb_f),
        ("B10_868", b10_ctx, sc0_b10, tr0_b10, br_b10, hd_b10, fb_b10),
    ]:
        base_t1 = None
        for mode in ["BASE", "B4_CROWD350", "COMBO_CR350_C2NH"]:
            sc_u = apply_combo(sc0_u, br_u, fb_u, mode)
            row, tr_df, t1 = eval_on_ctx(ctx_u, sw1_map, full_cut, sc_u, tr0_u, br_u, hd_u)
            if base_t1 is None:
                base_t1 = t1
            trunc_ok = True
            if pool_nm == "F5A_828":
                sc_tx = apply_combo(sc0_t, br_t, fb_t, mode)
                qd_t = p2c.build_l45_queue(tr_ctx["b"], sc_tx, tr0_t, int(sp["cfg"].get("top_k", 999)), sp, tr_ctx["rmaps"], trunc_cut, hd_arr=hd_t, br_arr=br_t)
                rt = rpit.run_l47_sim_h4(tr_ctx, qd_t, c2.IS_LO, trunc_cut, 30.0, 95.0, vf, None)["trades"].reset_index(drop=True)
                tf24 = tr_df[tr_df["entry_date"] <= trunc_cut].reset_index(drop=True)
                trunc_ok = (len(tf24) == len(rt)) and all(
                    a.code == b.code and a.entry_date == b.entry_date and (
                        (str(a.exit_date) <= trunc_cut and a.exit_date == b.exit_date and abs(a.ret - b.ret) < 1e-12)
                        or (str(a.exit_date) > trunc_cut and str(b.exit_reason) == "HOLDING_OPEN_EOD")
                    ) for a, b in zip(tf24.itertuples(index=False), rt.itertuples(index=False))
                )
            p_dev = b1e.paired_top1_summary(base_t1, t1, c2.IS_LO, "2025-12-31")
            p_vlt = b1e.paired_top1_summary(base_t1, t1, c2.VLT_LO, full_cut)
            row.update({
                "pool": pool_nm, "mode": mode, "trunc_ok": trunc_ok,
                "p_dev_bw": f"{p_dev['better']}/{p_dev['worse']}", "p_dev_pp": p_dev["d_mean_pp"],
                "p_vlt_bw": f"{p_vlt['better']}/{p_vlt['worse']}", "p_vlt_pp": p_vlt["d_mean_pp"],
            })
            out_rows.append(row)
            print(f"{pool_nm:8s} | {mode:17s} | DEV={row['DEV5Y_30x']:6.2f}x 26={row['OOS26_30x']:4.2f}x VLT={row['VLT_30x']:4.2f}x FULL={row['FULL_30x']:6.2f}x(120={row['FULL_120x']:6.2f}x ex3={row['FULL_ex3x']:6.2f}x mdd={row['FULL_mdd']:5.1f}% cal={row['FULL_cal']:4.2f}) | EW_DEV={row['EW_DEV5Y_30x']:5.2f}x EW_26={row['EW_OOS26_30x']:4.2f}x EW_VLT={row['EW_VLT_30x']:4.2f}x | pDEV={row['p_dev_bw']}({row['p_dev_pp']:+.2f}) pVLT={row['p_vlt_bw']}({row['p_vlt_pp']:+.2f}) trunc={trunc_ok}")

    pd.DataFrame(out_rows).to_csv(OUT_DIR / "layer2_winner_crosscheck.csv", index=False)
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
