"""Layer 2 L4.7 F5A (828.79x / OOS 6.81x) Systematic Ablation + trunc_2024-12-31 Zero-Drift."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/flow_amtshare_turnover_l47_20261209"
SEESAW_DIR = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"
for p in (str(OUT_DIR), str(SEESAW_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_block1_l47_joint as rj  # noqa: E402
import block1_eval_lib as b1e  # noqa: E402
import l47_common as c2  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import rolling_pit_bt_lib as rpit  # noqa: E402
import flow_pit_loader as fpl  # noqa: E402
import layer2_eval_lib as l2e  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"

VARIANTS = [
    "V0_BASE",
    "D1_POL_ABPS_POS4", "D1_POL_ABPS_DEV4", "D1_POL_SW2_POS4",
    "D1_SW2_SWEET_U4", "D1_SW2_SWEET_C4", "D1_MKTSH_EXP_U3",
    "D2_MG5D_U4", "D2_MG5D_C4", "D2_MG1D_U3", "D2_MGSHARE_PEN4", "D2_LHB5D_U4",
    "D3_RT_HOT_DEAD_U4", "D3_RT_ALL_U4", "D3_RTRATIO_U3", "D3_2D_SW2_RT_U4", "D3_TIE_SORT",
    "COMBO_MG_RT_U5", "COMBO_MG_RT_C5", "COMBO_ALL3_U5",
]


def apply_modifier(
    sc0: np.ndarray, br: np.ndarray, flow: dict[str, np.ndarray],
    df: pd.DataFrame, orig_tie: np.ndarray, vid: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    if vid == "V0_BASE":
        return sc0, None
    elig = (sc0 > -1e8) & np.isfinite(sc0)
    abps = pd.to_numeric(df["stk_amt_mkt_bps"], errors="coerce").to_numpy(np.float32)
    sw2s, mktc = flow["amt_share_sw2"], flow["amt_share_mkt_chg20"]
    mg_ok = flow["margin_elig"]
    mg5, mg1, mgs = flow["rzjme_5d_to_rfmv"], flow["rzjme_to_amt"], flow["rz_amt_share_pct"]
    lhb5, ly5, lq5, ln5 = flow["lhb_listed_5d"], flow["lhb_youzi_5d_to_rfmv"], flow["lhb_quant_5d_to_rfmv"], flow["lhb_north_5d_to_rfmv"]
    rt, rtr = flow["real_turn_pit"], flow["real_turn_ratio20"]

    delta = np.zeros_like(sc0, dtype=np.float32)
    clamp = vid.endswith("_C4") or vid.endswith("_C5")
    d_sw2 = np.where(np.isfinite(sw2s) & (sw2s >= 0.5) & (sw2s < 3.5), 3.0, np.where(np.isfinite(sw2s) & (sw2s >= 8.0), -3.5, 0.0))
    d_mg5 = np.where(mg_ok & np.isfinite(mg5) & (mg5 <= -0.3), 4.0, np.where(mg_ok & np.isfinite(mg5) & (mg5 <= -0.1), 2.0, np.where(mg_ok & np.isfinite(mg5) & (mg5 >= 0.3), -4.0, 0.0)))
    d_rt = np.where(np.isfinite(rt) & (rt >= 18.0), -4.5, np.where(np.isfinite(rt) & (br != "POL") & (rt < 2.0), -3.0, np.where(np.isfinite(rt) & (rt >= 2.0) & (rt < 10.0), 2.5, 0.0)))
    d_rtr = np.where(np.isfinite(rtr) & (rtr >= 1.1) & (rtr < 2.8), 3.0, np.where(np.isfinite(rtr) & ((rtr >= 3.0) | (rtr < 0.75)), -3.5, 0.0))

    if vid == "D1_POL_ABPS_POS4":
        delta = np.where((br == "POL") & np.isfinite(abps) & (abps >= 10.0), 4.0, np.where((br == "POL") & np.isfinite(abps) & (abps >= 5.0), 2.0, np.where((br == "POL") & np.isfinite(abps) & (abps < 4.0), -3.0, 0.0)))
    elif vid == "D1_POL_ABPS_DEV4":
        delta = np.where((br == "POL") & np.isfinite(abps) & (abps < 5.0), 3.0, np.where((br == "POL") & np.isfinite(abps) & (abps >= 10.0), -4.0, 0.0))
    elif vid == "D1_POL_SW2_POS4":
        delta = np.where((br == "POL") & np.isfinite(sw2s) & (sw2s >= 3.5), 4.0, np.where((br == "POL") & np.isfinite(sw2s) & (sw2s < 1.0), -2.5, 0.0))
    elif vid in ("D1_SW2_SWEET_U4", "D1_SW2_SWEET_C4"):
        delta = d_sw2
    elif vid == "D1_MKTSH_EXP_U3":
        delta = np.where(np.isfinite(mktc) & (mktc >= 1.2) & (mktc < 2.2), 3.0, np.where(np.isfinite(mktc) & (mktc >= 3.5), -3.5, 0.0))
    elif vid in ("D2_MG5D_U4", "D2_MG5D_C4"):
        delta = d_mg5
    elif vid == "D2_MG1D_U3":
        delta = np.where(mg_ok & np.isfinite(mg1) & (mg1 <= -2.0), 3.0, np.where(mg_ok & np.isfinite(mg1) & (mg1 >= 2.0), -3.5, 0.0))
    elif vid == "D2_MGSHARE_PEN4":
        delta = np.where(mg_ok & np.isfinite(mgs) & (mgs >= 12.0), -4.0, np.where(mg_ok & np.isfinite(mgs) & (mgs < 5.0), 2.0, 0.0))
    elif vid == "D2_LHB5D_U4":
        bad_yq = lhb5 & (((np.isfinite(ly5)) & (ly5 > 0.0)) | ((np.isfinite(lq5)) & (lq5 > 0.0)))
        good_n = lhb5 & (~bad_yq) & np.isfinite(ln5) & (ln5 > 0.0)
        delta = np.where(bad_yq, -4.0, np.where(good_n, 3.0, 0.0))
    elif vid == "D3_RT_HOT_DEAD_U4":
        delta = d_rt
    elif vid == "D3_RT_ALL_U4":
        delta = np.where(np.isfinite(rt) & (rt >= 18.0), -4.5, np.where(np.isfinite(rt) & (rt < 2.0), -3.0, np.where(np.isfinite(rt) & (rt >= 2.0) & (rt < 10.0), 2.5, 0.0)))
    elif vid == "D3_RTRATIO_U3":
        delta = d_rtr
    elif vid == "D3_2D_SW2_RT_U4":
        ok2d = np.isfinite(rt) & np.isfinite(sw2s)
        delta = np.where(ok2d & (sw2s < 3.5) & (rt >= 2.0) & (rt < 12.0), 3.0, np.where(ok2d & (sw2s >= 3.5) & (rt >= 18.0), -4.5, 0.0))
    elif vid == "D3_TIE_SORT":
        tie_new = orig_tie.astype(np.float64) + 0.05 * np.sign(d_mg5) + 0.05 * np.sign(d_rtr)
        return sc0, tie_new.astype(orig_tie.dtype)
    elif vid in ("COMBO_MG_RT_U5", "COMBO_MG_RT_C5"):
        delta = np.clip(0.75 * d_mg5 + 0.75 * d_rt, -5.0, 5.0)
    elif vid == "COMBO_ALL3_U5":
        delta = np.clip(0.6 * d_sw2 + 0.65 * d_mg5 + 0.7 * d_rtr, -5.0, 5.0)

    delta_f = np.where(elig, delta.astype(np.float32), np.float32(0.0))
    sc_out = np.where(sc0 >= 95.0, np.maximum(sc0 + delta_f, np.float32(95.01)), sc0) if clamp else np.where(elig, sc0 + delta_f, sc0)
    return sc_out, None


def main() -> None:
    t0 = time.time()
    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    tm = pd.read_parquet(ROOT / "sim-portfolio/data/local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    print(f"[L2 1/4] Building F5A full context (cutoff={full_cut})...")
    (_, _, _), (ctx, pctx, zf) = rj.build_f5a_pair(full_cut, "full")
    b = ctx["b"]
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc0, tr0, _, br0, hd0 = c2.apply_l47_scheme(ctx, pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0 = s2.apply_zsxq_overlay(sc0, br0, zf, rpit.ZCFG)

    sf = fpl.load_pit_flow_table(full_cut, need_fwd=False)
    flow_f = fpl.attach_sw2_and_align_df(b["df"], b["px"], b["ctx43"], sf)
    del sf
    gc.collect()

    print(f"[L2 2/4] Evaluating {len(VARIANTS)} variants on FULL (2021-2026)...")
    rows, pre24_map, all_diffs = [], {}, []
    base_tr, base_t1 = None, None
    for vid in VARIANTS:
        sc_v, tie_v = apply_modifier(sc0, br0, flow_f, b["df"], b["feat"]["tie_ortho"], vid)
        row, tr_df, t1_map = l2e.eval_variant_full(ctx, pctx, sw1_map, full_cut, sc_v, tr0, br0, hd0, tie_v)
        if vid == "V0_BASE":
            assert row["DEV5Y_30x"] == 193.79 and row["OOS26_30x"] == 4.28 and row["VLT_30x"] == 6.81 and row["FULL_30x"] == 828.79, f"PARITY FAIL: {row}"
            base_tr, base_t1 = tr_df.copy(), t1_map
        diffs = [] if vid == "V0_BASE" else rpit.diff_trades_full(vid, base_tr, tr_df)
        p_dev = b1e.paired_top1_summary(base_t1, t1_map, c2.IS_LO, "2025-12-31")
        p_oos = b1e.paired_top1_summary(base_t1, t1_map, "2026-01-01", full_cut)
        row.update({
            "variant_id": vid, "n_diff_all": len(diffs),
            "n_diff_oos26": sum(1 for d in diffs if d["entry_date"] >= "2026-01-01"),
            "n_diff_vlt": sum(1 for d in diffs if d["entry_date"] >= c2.VLT_LO),
            "ew_dev_chg": p_dev["n_chg"], "ew_dev_pp": p_dev["d_mean_pp"],
            "ew_oos_chg": p_oos["n_chg"], "ew_oos_pp": p_oos["d_mean_pp"],
        })
        rows.append(row)
        pre24_map[vid] = tr_df[tr_df["entry_date"] <= trunc_cut].copy()
        all_diffs.extend(diffs)
        print(f"  {vid:20s} | DEV={row['DEV5Y_30x']:6.2f}x OOS26={row['OOS26_30x']:4.2f}x VLT={row['VLT_30x']:5.2f}x FULL={row['FULL_30x']:6.2f}x EW_DEV={row['EW_DEV5Y_30x']:5.2f}x EW_26={row['EW_OOS26_30x']:4.2f}x diff={len(diffs)}(vlt={row['n_diff_vlt']})")

    del ctx, pctx, zf, b, sc0, tr0, br0, hd0, flow_f, base_tr, base_t1
    gc.collect()

    print(f"[L2 3/4] Checking trunc_{trunc_cut} 100% zero-drift...")
    (_, _, _), (t_ctx, t_pctx, t_zf) = rj.build_f5a_pair(trunc_cut, "trunc")
    tb = t_ctx["b"]
    tsc0, ttr0, _, tbr0, thd0 = c2.apply_l47_scheme(t_ctx, t_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    tsc0 = s2.apply_zsxq_overlay(tsc0, tbr0, t_zf, rpit.ZCFG)
    sf_t = fpl.load_pit_flow_table(trunc_cut, need_fwd=False)
    flow_t = fpl.attach_sw2_and_align_df(tb["df"], tb["px"], tb["ctx43"], sf_t)
    del sf_t
    gc.collect()

    for r in rows:
        vid = r["variant_id"]
        sc_t, tie_t = apply_modifier(tsc0, tbr0, flow_t, tb["df"], tb["feat"]["tie_ortho"], vid)
        r["trunc24_ok"] = l2e.eval_trunc_zero_drift(pre24_map[vid], t_ctx, sw1_map, trunc_cut, sc_t, ttr0, tbr0, thd0, tie_t)

    res_df = pd.DataFrame(rows)
    diffs_df = pd.DataFrame(all_diffs)
    oos_diffs_df = diffs_df[diffs_df["entry_date"] >= c2.VLT_LO] if len(diffs_df) else pd.DataFrame()
    res_df.to_csv(OUT_DIR / "layer2_l47_results.csv", index=False)
    diffs_df.to_csv(OUT_DIR / "layer2_all_trade_diffs.csv", index=False)
    oos_diffs_df.to_csv(OUT_DIR / "layer2_oos_trade_diffs.csv", index=False)
    print(f"[L2 4/4] Done in {time.time()-t0:.1f}s. trunc24_ok all True: {bool(res_df['trunc24_ok'].all())}")


if __name__ == "__main__":
    main()
