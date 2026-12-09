"""Check Block 2 overlap & incremental value inside L4.7 POL branch & PF7b_PM0_CounterGate."""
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

import block1_lib  # noqa: F401
import block2_signals as b2s
import us_chain_split_lib as ulib
import l47_common as c2
import pol_t2_common as p2c
import step2_s2_zsxq as s2
import run_zsxq_theme_backtest as rzt
import dominant_concept_bt_lib as dlib
import dual_fusion_bt_lib as flib
import rolling_pit_bt_lib as rpit

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def main():
    t0 = time.time()
    full_cut = c2.VLT_HI
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    raw_c = c2.build_final_context(full_cut, "full")
    raw_p = p2c.build_policy_ctx(raw_c, full_cut)
    raw_z = s2.attach_zsxq_to_l461(raw_c, full_cut)
    w8 = ulib.load_w8_aux_for_pool(raw_c["b"]["df"], full_cut, "full")
    b_ctx, b_pctx, b_zf = ulib.rebuild_ctx_for_us_variant(raw_c, raw_p, raw_z, w8, full_cut, ulib.V1_CHAINS, ulib.map_v1)
    del raw_c, raw_p, raw_z
    caches = rzt.build_static_caches(b_ctx, full_cut)
    caches["fam"] = dlib.build_family_t2_mats(caches["tctx"], caches["sub_raw"], full_cut)
    caches["clean_existing"] = dlib.build_has_clean_existing_matrix(b_ctx["b"]["px"]["dates"], b_ctx["b"]["px"]["codes"], caches["tctx"]["sub_mask"], full_cut)
    plan = flib.compute_zsxq_plan_with_lead(b_ctx["b"]["px"]["dates"], b_ctx["b"]["px"]["codes"], full_cut, "top1_cross", 0.60, 0.0, caches["clean_existing"])
    bun = flib.precompute_zsxq_feature_bundle(b_ctx, caches, plan)
    ctx, pctx, zf = flib.build_dual_fusion_ctx(b_ctx, b_pctx, b_zf, w8, caches, bun, 1.0, "dom", False)

    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc0, tr0, tk, br0, hd0 = c2.apply_l47_scheme(ctx, pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0 = s2.apply_zsxq_overlay(sc0, br0, zf, rpit.ZCFG)

    # Extract all L4.7 POL signal days (before and after PF7b)
    b = ctx["b"]
    dates = list(b["px"]["dates"])
    ds_all = b["df"]["date"].astype(str).to_numpy()
    pol_raw_dates = set(ds_all[(b["br0"] == "POL") & (b["sc0"] >= 95.0)])
    pol_pass_dates = set(ds_all[(br0 == "POL") & (sc0 >= 95.0)])

    pan = pd.read_parquet(OUT_DIR / "joint_daily_panel.parquet")
    pan = pan[pan.index <= full_cut].copy()
    sigs = b2s.build_b2_signals(pan)
    p_dates = list(pan.index)
    d2i = {d: i for i, d in enumerate(p_dates)}
    def _w5(dset):
        arr = np.zeros(len(p_dates), dtype=bool)
        for d in dset:
            if d in d2i:
                i = d2i[d]
                arr[max(0, i-5):min(len(p_dates), i+6)] = True
        return arr
    w5_raw, w5_pass = _w5(pol_raw_dates), _w5(pol_pass_dates)

    # Also test modifying L4.7: (1) relax PF7b gate with GS_ONLY/GR_NT_UNION, (2) boost POL +5pt on GS/GR days
    vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)
    ti_arr = b["df"]["sig_ti"].to_numpy(np.int32)
    dt_row = [str(dates[i])[:10] for i in ti_arr]

    base_qd = p2c.build_l45_queue(b, sc0, tr0, tk, sp, ctx["rmaps"], full_cut, hd_arr=hd0, br_arr=br0)
    r_base = rpit.run_l47_sim_h4(ctx, base_qd, c2.IS_LO, full_cut, 30.0, 95.0, vf, None)
    base_tr = r_base["trades"]
    pol_tr_dates = set(base_tr.loc[base_tr["strat"] == "POL", "signal_date"].astype(str))
    w5_tr = _w5(pol_tr_dates)

    print("=== L4.7 POL Signal & Trade Overlap ===")
    for snm in ["GS_ONLY", "GS_NT_FLOW20", "GS_NT_UNION", "GS_ICE_UP25", "GS_SHRINK_WEAK", "GR_ONLY", "GR_NT_UNION", "GR_ICE_UP25", "GR_SHRINK_WEAK"]:
        tis = np.flatnonzero(sigs[snm])
        print(f"  {snm:16s} N={len(tis):2d} | L47_POL_raw_5d={w5_raw[tis].mean()*100:5.1f}% | L47_POL_pass_5d={w5_pass[tis].mean()*100:5.1f}% | L47_POL_trade_5d={w5_tr[tis].mean()*100:5.1f}%")

    print("\n=== L4.7 POL Direct Integration Test (Boost POL +5pt or Relax PF7b Gate) ===")
    l47_rows = []
    for snm in ["BASE", "GS_ONLY", "GS_NT_UNION", "GS_ICE_UP25", "GR_ONLY", "GR_NT_UNION", "GR_ICE_UP25"]:
        if snm == "BASE":
            sc_use, tr_use = sc0, tr0
        else:
            s_win5 = pd.Series(sigs[snm].astype(int), index=pan.index).rolling(5, min_periods=1).max().fillna(0).astype(int).to_dict()
            hit_row = np.array([s_win5.get(d, 0) == 1 for d in dt_row], dtype=bool)
            sc_use = sc0.copy()
            sc_use[(br0 == "POL") & (sc0 > -1e8) & hit_row] += 5.0
            tr_use = tr0
        qd = p2c.build_l45_queue(b, sc_use, tr_use, tk, sp, ctx["rmaps"], full_cut, hd_arr=hd0, br_arr=br0)
        r30 = rpit.run_l47_sim_h4(ctx, qd, c2.IS_LO, full_cut, 30.0, 95.0, vf, None)
        m_dev = p2c.slice_d15_metrics(r30, c2.IS_LO, "2025-12-31", True)
        m_26 = p2c.slice_d15_metrics(r30, "2026-01-01", full_cut, True)
        m_vlt = p2c.slice_d15_metrics(r30, c2.VLT_LO, full_cut, True)
        m_full = p2c.slice_d15_metrics(r30, c2.IS_LO, full_cut, True)
        nd = 0 if snm == "BASE" else len(rpit.diff_trades_full(snm, base_tr, r30["trades"]))
        l47_rows.append({"id": f"POL_B5_{snm}", "DEV5Y": round(m_dev["mult"], 2), "OOS26": round(m_26["mult"], 2), "VLT": round(m_vlt["mult"], 2), "FULL": round(m_full["mult"], 2), "MDD": round(m_full["mdd_pct"], 2), "n_diff": nd})
        print(f"  POL_B5_{snm:14s} | DEV={m_dev['mult']:6.2f}x 26={m_26['mult']:4.2f}x VLT={m_vlt['mult']:4.2f}x FULL={m_full['mult']:6.2f}x MDD={m_full['mdd_pct']:5.1f}% diff={nd}")
    pd.DataFrame(l47_rows).to_csv(OUT_DIR / "block2_l47_pol_test.csv", index=False)
    print(f"Done in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
