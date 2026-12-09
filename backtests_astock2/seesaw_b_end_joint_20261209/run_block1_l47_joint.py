"""Run Block 1 Joint Audit: Strict & Relaxed Red Wipeout on L4.7 (5Y DEV / 2026 OOS / VLT / Daily-EW / Trunc)."""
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
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"
sys.path.insert(0, str(OUT_DIR))

import block1_lib as b1
import block1_eval_lib as b1e
import us_chain_split_lib as ulib
import l47_common as c2
import pol_t2_common as p2c
import step2_s2_zsxq as s2
import run_zsxq_theme_backtest as rzt
import dominant_concept_bt_lib as dlib
import dual_fusion_bt_lib as flib
import rolling_pit_bt_lib as rpit

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def build_f5a_pair(cutoff: str, pool_mode: str):
    raw_c = c2.build_final_context(cutoff, pool_mode)
    raw_p = p2c.build_policy_ctx(raw_c, cutoff)
    raw_z = s2.attach_zsxq_to_l461(raw_c, cutoff)
    w8 = ulib.load_w8_aux_for_pool(raw_c["b"]["df"], cutoff, pool_mode)
    b_ctx, b_pctx, b_zf = ulib.rebuild_ctx_for_us_variant(raw_c, raw_p, raw_z, w8, cutoff, ulib.V1_CHAINS, ulib.map_v1)
    del raw_c, raw_p, raw_z
    caches = rzt.build_static_caches(b_ctx, cutoff)
    caches["fam"] = dlib.build_family_t2_mats(caches["tctx"], caches["sub_raw"], cutoff)
    caches["clean_existing"] = dlib.build_has_clean_existing_matrix(b_ctx["b"]["px"]["dates"], b_ctx["b"]["px"]["codes"], caches["tctx"]["sub_mask"], cutoff)
    plan = flib.compute_zsxq_plan_with_lead(b_ctx["b"]["px"]["dates"], b_ctx["b"]["px"]["codes"], cutoff, "top1_cross", 0.60, 0.0, caches["clean_existing"])
    bun = flib.precompute_zsxq_feature_bundle(b_ctx, caches, plan)
    ctx, pctx, zf = flib.build_dual_fusion_ctx(b_ctx, b_pctx, b_zf, w8, caches, bun, 1.0, "dom", False)
    return (b_ctx, b_pctx, b_zf), (ctx, pctx, zf)


def eval_on_ctx(ctx, pctx, sw1_map, full_cut, sc, tr, br, hd, rt_base=None):
    b = ctx["b"]
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    qd = p2c.build_l45_queue(b, sc, tr, int(sp["cfg"].get("top_k", 999)), sp, ctx["rmaps"], full_cut, hd_arr=hd, br_arr=br)
    vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)
    r30 = rpit.run_l47_sim_h4(ctx, qd, c2.IS_LO, full_cut, 30.0, 95.0, vf, None)
    r120 = rpit.run_l47_sim_h4(ctx, qd, c2.IS_LO, full_cut, 120.0, 95.0, vf, None)
    r26 = rpit.run_l47_sim_h4(ctx, qd, "2026-01-01", full_cut, 30.0, 95.0, vf, None)
    rew30 = b1e.eval_daily_ew_top1(ctx, qd, c2.IS_LO, full_cut, 30.0, 95.0, vf)
    rew120 = b1e.eval_daily_ew_top1(ctx, qd, c2.IS_LO, full_cut, 120.0, 95.0, vf)
    m26s = p2c.slice_d15_metrics(r26, "2026-01-01", full_cut, True)
    row = {
        **b1e.extract_period_row(r30, r120, c2.IS_LO, "2025-12-31", "DEV5Y"),
        **b1e.extract_period_row(r30, r120, "2026-01-01", full_cut, "OOS26"),
        "OOS26_solo_30x": round(m26s["mult"], 2), "OOS26_solo_n": int(m26s["n"]),
        **b1e.extract_period_row(r30, r120, c2.VLT_LO, full_cut, "VLT"),
        **b1e.extract_period_row(r30, r120, c2.IS_LO, full_cut, "FULL"),
        **b1e.extract_period_row(rew30, rew120, c2.IS_LO, "2025-12-31", "EW_DEV5Y"),
        **b1e.extract_period_row(rew30, rew120, "2026-01-01", full_cut, "EW_OOS26"),
        **b1e.extract_period_row(rew30, rew120, c2.VLT_LO, full_cut, "EW_VLT"),
        **b1e.extract_period_row(rew30, rew120, c2.IS_LO, full_cut, "EW_FULL"),
    }
    return row, r30["trades"], rew30["top1_map"], qd


def main():
    t0 = time.time()
    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    (b10_ctx, b10_pctx, b10_zf), (f5a_ctx, f5a_pctx, f5a_zf) = build_f5a_pair(full_cut, "full")
    (tr10_ctx, tr10_pctx, _), (tr_ctx, tr_pctx, tr_zf) = build_f5a_pair(trunc_cut, "trunc")

    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc0_f, tr0_f, _, br_f, hd_f = c2.apply_l47_scheme(f5a_ctx, f5a_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_f = s2.apply_zsxq_overlay(sc0_f, br_f, f5a_zf, rpit.ZCFG)
    sc0_t, tr0_t, _, br_t, hd_t = c2.apply_l47_scheme(tr_ctx, tr_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_t = s2.apply_zsxq_overlay(sc0_t, br_t, tr_zf, rpit.ZCFG)

    flg_f = b1.align_flags_to_ctx(f5a_ctx, full_cut)
    flg_t = b1.align_flags_to_ctx(tr_ctx, trunc_cut)
    sig_ti_f = f5a_ctx["b"]["df"]["sig_ti"].to_numpy(np.int32)
    sig_ti_t = tr_ctx["b"]["df"]["sig_ti"].to_numpy(np.int32)
    Tf, Tt = int(f5a_ctx["b"]["px"]["T"]), int(tr_ctx["b"]["px"]["T"])

    rows, all_diffs = [], []
    base_tr = base_t1map = None
    for vid, fcol, delta, mode in b1.build_variant_specs():
        sc_f, tr_f = b1.apply_modifier(sc0_f, br_f, tr0_f, sig_ti_f, Tf, flg_f, fcol, delta, mode)
        sc_t, tr_t = b1.apply_modifier(sc0_t, br_t, tr0_t, sig_ti_t, Tt, flg_t, fcol, delta, mode)
        row, tr_df, t1map, _ = eval_on_ctx(f5a_ctx, f5a_pctx, sw1_map, full_cut, sc_f, tr_f, br_f, hd_f)

        qd_t = p2c.build_l45_queue(tr_ctx["b"], sc_t, tr_t, int(sp["cfg"].get("top_k", 999)), sp, tr_ctx["rmaps"], trunc_cut, hd_arr=hd_t, br_arr=br_t)
        vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)
        rt = rpit.run_l47_sim_h4(tr_ctx, qd_t, c2.IS_LO, trunc_cut, 30.0, 95.0, vf, None)["trades"].reset_index(drop=True)
        tf24 = tr_df[tr_df["entry_date"] <= trunc_cut].reset_index(drop=True)
        trunc_ok = (len(tf24) == len(rt)) and all(
            a.code == b.code and a.entry_date == b.entry_date and (
                (str(a.exit_date) <= trunc_cut and a.exit_date == b.exit_date and abs(a.ret - b.ret) < 1e-12)
                or (str(a.exit_date) > trunc_cut and str(b.exit_reason) == "HOLDING_OPEN_EOD")
            ) for a, b in zip(tf24.itertuples(index=False), rt.itertuples(index=False))
        )

        if vid == "V0_BASE":
            base_tr, base_t1map = tr_df, t1map
            assert abs(row["FULL_30x"] - 828.79) < 0.02 and abs(row["VLT_30x"] - 6.81) < 0.02, row
            diffs = []
        else:
            diffs = rpit.diff_trades_full(vid, base_tr, tr_df)
            all_diffs.extend(diffs)

        p_dev = b1e.paired_top1_summary(base_t1map, t1map, c2.IS_LO, "2025-12-31")
        p_26 = b1e.paired_top1_summary(base_t1map, t1map, "2026-01-01", full_cut)
        p_vlt = b1e.paired_top1_summary(base_t1map, t1map, c2.VLT_LO, full_cut)
        row.update({
            "id": vid, "base_pool": "F5A_828", "trunc_ok": bool(trunc_ok),
            "n_diff_all": len(diffs),
            "n_diff_vlt": sum(1 for d in diffs if d["entry_date"] >= c2.VLT_LO),
            "n_diff_2026": sum(1 for d in diffs if d["entry_date"] >= "2026-01-01"),
            "p_dev_chg": p_dev["n_chg"], "p_dev_bw": f"{p_dev['better']}/{p_dev['worse']}", "p_dev_pp": p_dev["d_mean_pp"],
            "p_vlt_chg": p_vlt["n_chg"], "p_vlt_bw": f"{p_vlt['better']}/{p_vlt['worse']}", "p_vlt_pp": p_vlt["d_mean_pp"],
            "p_26_chg": p_26["n_chg"], "p_26_bw": f"{p_26['better']}/{p_26['worse']}", "p_26_pp": p_26["d_mean_pp"],
        })
        rows.append(row)
        print(f"  {vid:28s} | DEV={row['DEV5Y_30x']:6.2f}x 26={row['OOS26_30x']:4.2f}x VLT={row['VLT_30x']:4.2f}x FULL={row['FULL_30x']:6.2f}x(120={row['FULL_120x']:6.2f}x)"
              f" | EW_DEV={row['EW_DEV5Y_30x']:5.2f}x EW_26={row['EW_OOS26_30x']:4.2f}x | dVLT={row['n_diff_vlt']} d26={row['n_diff_2026']} trunc={trunc_ok}")

    # Cross-check key variants on BASE_L47_10US (868.52x / OOS 7.14x)
    sc_b10, tr_b10, _, br_b10, hd_b10 = c2.apply_l47_scheme(b10_ctx, b10_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc_b10 = s2.apply_zsxq_overlay(sc_b10, br_b10, b10_zf, rpit.ZCFG)
    b10_base_tr = b10_base_t1 = None
    for vid, fcol, delta, mode in [
        ("B10_V0_BASE", "", 0.0, "base"),
        ("B10_S_RED_5D_B3", "s0_ro_5d", 3.0, "all_np"),
        ("B10_R6_LE1_REDONLY_5D_B3", "le1_ro_5d", 3.0, "all_np"),
        ("B10_R11_R25_REDVOL_5D_B3", "r25_rv_5d", 3.0, "all_np"),
        ("B10_R18_R25_REDONLY_5D_B3", "r25_ro_5d", 3.0, "all_np"),
    ]:
        sc_x, tr_x = b1.apply_modifier(sc_b10, br_b10, tr_b10, sig_ti_f, Tf, flg_f, fcol, delta, mode)
        row, tr_df, t1map, _ = eval_on_ctx(b10_ctx, b10_pctx, sw1_map, full_cut, sc_x, tr_x, br_b10, hd_b10)
        if vid == "B10_V0_BASE":
            b10_base_tr, b10_base_t1 = tr_df, t1map
            diffs = []
        else:
            diffs = rpit.diff_trades_full(vid, b10_base_tr, tr_df)
            all_diffs.extend(diffs)
        p_26 = b1e.paired_top1_summary(b10_base_t1, t1map, "2026-01-01", full_cut)
        row.update({"id": vid, "base_pool": "B10_868", "trunc_ok": True,
                    "n_diff_all": len(diffs), "n_diff_vlt": sum(1 for d in diffs if d["entry_date"] >= c2.VLT_LO),
                    "n_diff_2026": sum(1 for d in diffs if d["entry_date"] >= "2026-01-01"),
                    "p_dev_chg": 0, "p_dev_bw": "0/0", "p_dev_pp": 0.0,
                    "p_vlt_chg": 0, "p_vlt_bw": "0/0", "p_vlt_pp": 0.0,
                    "p_26_chg": p_26["n_chg"], "p_26_bw": f"{p_26['better']}/{p_26['worse']}", "p_26_pp": p_26["d_mean_pp"]})
        rows.append(row)
        print(f"  {vid:28s} | DEV={row['DEV5Y_30x']:6.2f}x 26={row['OOS26_30x']:4.2f}x VLT={row['VLT_30x']:4.2f}x FULL={row['FULL_30x']:6.2f}x | dVLT={row['n_diff_vlt']}")

    pd.DataFrame(rows).to_csv(OUT_DIR / "block1_l47_results.csv", index=False)
    diff_df = pd.DataFrame(all_diffs)
    diff_df.to_csv(OUT_DIR / "block1_all_trade_diffs.csv", index=False)
    if not diff_df.empty:
        diff_df[diff_df["entry_date"] >= c2.VLT_LO].to_csv(OUT_DIR / "block1_oos_trade_diffs.csv", index=False)
    base_tr.to_csv(OUT_DIR / "block1_f5a_base_trades.csv", index=False)
    print(f"Done Block 1 in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
