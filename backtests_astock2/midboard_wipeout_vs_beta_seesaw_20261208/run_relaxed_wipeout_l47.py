"""Run Forward Beta + Full-Candidate-Pool L4.7 DEV/OOS Audit for Relaxed 3/4B Wipeout (promo<=1 & rate<=25%)."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
UPG_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207")
US_SPLIT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_us_chain_split_20261207")
CORR_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_concept_correlation_20261207")
for _p in (str(THIS_DIR), str(UPG_DIR), str(US_SPLIT_DIR), str(CORR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import us_chain_split_lib as ulib
import l47_common as c2
import pol_t2_common as p2c
import step2_s2_zsxq as s2
import run_zsxq_theme_backtest as rzt
import dominant_concept_bt_lib as dlib
import dual_fusion_bt_lib as flib
import rolling_pit_bt_lib as rpit
import relaxed_lib as rlib

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _fwd(ret_s: pd.Series, k: int) -> pd.Series:
    a = ret_s.fillna(0.0).to_numpy()
    out = np.full(len(a), np.nan)
    for i in range(len(a) - k):
        out[i] = (np.prod(1.0 + a[i + 1 : i + 1 + k]) - 1.0) * 100.0
    return pd.Series(out, index=ret_s.index)


def _dev_oos(trades: pd.DataFrame, dev_end: str = "2025-06-30") -> dict:
    def _c(sub):
        if len(sub) == 0:
            return 1.0, 0.0, 0, 0.0
        eq = np.cumprod(1.0 + sub["ret"].to_numpy(np.float64))
        pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
        return round(float(eq[-1]), 2), round(float(np.min(eq / pk - 1.0)) * 100.0, 2), len(sub), round(float((sub["ret"] > 0).mean()) * 100.0, 1)
    dx, dm, dn, dw = _c(trades[trades["entry_date"] <= dev_end])
    ox, om, on, ow = _c(trades[trades["entry_date"] > dev_end])
    return dict(DEV_x=dx, DEV_MDD=dm, DEV_n=dn, DEV_WR=dw, OOS_x=ox, OOS_MDD=om, OOS_n=on, OOS_WR=ow)


def main():
    # Part 1: Forward Beta / Trend returns on relaxed wipeout days (5Y / 3Y / OOS)
    pan = rlib.build_relaxed_daily_flags("2026-12-07")
    for k in (1, 5, 10, 20):
        pan[f"c3_f{k}"] = _fwd(pan["c3_ret"], k)
        pan[f"t50_f{k}"] = _fwd(pan["top50_ret"], k)
        pan[f"ew_f{k}"] = _fwd(pan["ew_ret"], k)
    print("=== PART 1: Forward Beta/Top50 After Relaxed 3/4B Wipeout (cand>=3 & promo<=1 / rate<=25%) ===")
    for pnm, d0 in [("5Y(2021+)", "2021-01-01"), ("3Y(2024+)", "2024-01-01"), ("OOS(2025.07+)", "2025-07-01")]:
        sp = pan[pan.index >= d0]
        print(f"\n--- {pnm} ---")
        for nm, m in [
            ("LE1_全部(cand>=3,promo<=1)", (sp["cand34_cnt"] >= 3) & (sp["promo34_cnt"] <= 1)),
            ("LE1_红盘或大票吸量(rv)", sp["le1_rv_1d"] == 1),
            ("LE1_纯红盘(c3>0)", sp["le1_ro_1d"] == 1),
            ("LE1_绿盘冰点(gf)", sp["le1_gf_1d"] == 1),
            ("R25_红盘或大票吸量", sp["r25_rv_1d"] == 1),
            ("R25_绿盘冰点", sp["r25_gf_1d"] == 1),
            ("Baseline_全市场基准", pd.Series(True, index=sp.index)),
        ]:
            s = sp[m]
            if len(s) < 5: continue
            print(
                f"  {nm:26s} N={len(s):4d} | T+1: T50={s['t50_f1'].mean():+.2f}%(超EW {(s['t50_f1']-s['ew_f1']).mean():+.2f}%)"
                f" | T+5: C3={s['c3_f5'].mean():+.2f}% T50={s['t50_f5'].mean():+.2f}%(超EW {(s['t50_f5']-s['ew_f5']).mean():+.2f}%)"
                f" | T+10: T50={s['t50_f10'].mean():+.2f}% | T+20: T50={s['t50_f20'].mean():+.2f}%"
            )

    # Part 2: Full-candidate-pool L4.7 (828.79x) strict DEV/OOS & truncation verification
    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    raw_fc = c2.build_final_context(full_cut, "full")
    raw_fp = p2c.build_policy_ctx(raw_fc, full_cut)
    raw_fz = s2.attach_zsxq_to_l461(raw_fc, full_cut)
    w8_f = ulib.load_w8_aux_for_pool(raw_fc["b"]["df"], full_cut, "full")
    base_ctx, base_pctx, base_zf = ulib.rebuild_ctx_for_us_variant(raw_fc, raw_fp, raw_fz, w8_f, full_cut, ulib.V1_CHAINS, ulib.map_v1)
    del raw_fc, raw_fp, raw_fz
    caches_f = rzt.build_static_caches(base_ctx, full_cut)
    caches_f["fam"] = dlib.build_family_t2_mats(caches_f["tctx"], caches_f["sub_raw"], full_cut)
    caches_f["clean_existing"] = dlib.build_has_clean_existing_matrix(base_ctx["b"]["px"]["dates"], base_ctx["b"]["px"]["codes"], caches_f["tctx"]["sub_mask"], full_cut)
    plan_f5a = flib.compute_zsxq_plan_with_lead(base_ctx["b"]["px"]["dates"], base_ctx["b"]["px"]["codes"], full_cut, "top1_cross", 0.60, 0.0, caches_f["clean_existing"])
    bun_f5a = flib.precompute_zsxq_feature_bundle(base_ctx, caches_f, plan_f5a)
    f5a_ctx, f5a_pctx, f5a_zf = flib.build_dual_fusion_ctx(base_ctx, base_pctx, base_zf, w8_f, caches_f, bun_f5a, 1.0, "dom", False)

    raw_tc = c2.build_final_context(trunc_cut, "trunc")
    raw_tp = p2c.build_policy_ctx(raw_tc, trunc_cut)
    raw_tz = s2.attach_zsxq_to_l461(raw_tc, trunc_cut)
    w8_t = ulib.load_w8_aux_for_pool(raw_tc["b"]["df"], trunc_cut, "trunc")
    tr_ctx, tr_pctx, tr_zf = ulib.rebuild_ctx_for_us_variant(raw_tc, raw_tp, raw_tz, w8_t, trunc_cut, ulib.V1_CHAINS, ulib.map_v1)
    del raw_tc, raw_tp, raw_tz

    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc0_f, tr_f, _, br_f, hd_f = c2.apply_l47_scheme(f5a_ctx, f5a_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_f = s2.apply_zsxq_overlay(sc0_f, br_f, f5a_zf, rpit.ZCFG)
    sc0_t, tr_t, _, br_t, hd_t = c2.apply_l47_scheme(tr_ctx, tr_pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc0_t = s2.apply_zsxq_overlay(sc0_t, br_t, tr_zf, rpit.ZCFG)

    flg_f = rlib.align_relaxed_to_ctx(f5a_ctx, full_cut)
    flg_t = rlib.align_relaxed_to_ctx(tr_ctx, trunc_cut)

    rows = []
    base_tr = None
    print("\n=== PART 2: FULL-CANDIDATE-POOL L4.7 (828.79x) DEV/OOS AUDIT: RELAXED 3/4B WIPEOUT ===")
    for vid in rlib.RELAX_VARIANTS:
        sc_f = rlib.apply_relaxed_variant(vid, sc0_f, br_f, flg_f)
        sc_t = rlib.apply_relaxed_variant(vid, sc0_t, br_t, flg_t)
        rf = rpit.eval_variant_d15(f5a_ctx, f5a_pctx, f5a_zf, sw1_map, full_cut, sc_f, br_f, hd_f, tr_f, None, False)
        rt = rpit.eval_variant_d15(tr_ctx, tr_pctx, tr_zf, sw1_map, trunc_cut, sc_t, br_t, hd_t, tr_t, None, True)
        tf24 = rf["trades"][rf["trades"]["entry_date"] <= trunc_cut].reset_index(drop=True)
        tt24 = rt["trades"].reset_index(drop=True)
        trunc_ok = (len(tf24) == len(tt24)) and all(
            a.code == b.code and a.entry_date == b.entry_date and (
                (str(a.exit_date) <= trunc_cut and a.exit_date == b.exit_date and abs(a.ret - b.ret) < 1e-12)
                or (str(a.exit_date) > trunc_cut and str(b.exit_reason) == "HOLDING_OPEN_EOD")
            ) for a, b in zip(tf24.itertuples(index=False), tt24.itertuples(index=False))
        )
        if vid == "V0_BASE":
            base_tr = rf["trades"]; n_diff = 0
        else:
            n_diff = len(rpit.diff_trades_full(vid, base_tr, rf["trades"]))
        m = rf["metrics"]; ds = _dev_oos(rf["trades"])
        rows.append({"id": vid, **m, **ds, "n_diff": n_diff, "trunc_ok": bool(trunc_ok)})
        print(
            f"  {vid:26s} | 5Y={m['5Y_30bps']:6.2f}x(120={m['5Y_120bps']:6.2f}x) DEV={ds['DEV_x']:6.2f}x(n={ds['DEV_n']:2d} WR={ds['DEV_WR']:4.1f}% MDD={ds['DEV_MDD']:5.1f}%)"
            f" | OOS={m['OOS_30bps']:4.2f}x(120={m['OOS_120bps']:4.2f}x n={ds['OOS_n']:2d} WR={ds['OOS_WR']:4.1f}%)"
            f" | MDD={m['MDD_pct']:6.2f}% Cal={m['Calmar']:4.2f} diff={n_diff:2d} trunc={trunc_ok}"
        )
    pd.DataFrame(rows).to_csv(THIS_DIR / "l47_relaxed_wipeout_results.csv", index=False)


if __name__ == "__main__":
    main()
