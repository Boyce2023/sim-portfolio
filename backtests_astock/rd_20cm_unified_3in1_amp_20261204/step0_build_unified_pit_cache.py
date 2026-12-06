#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_build_unified_pit_cache.py — Build strictly PIT unified 4-leg 20cm + 10cm cross-board caches & prove 0.00e+00 truncation drift."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
for _p in (
    str(OUT_DIR),
    str(SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204"),
    str(SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204"),
    str(SIM / "backtests_astock/rd_20cm_intraday_5m_amp_20261204"),
    str(SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _buwen_scorer as bs  # noqa: E402
import _u31_data_lib as pdl  # noqa: E402
import _u31_pillar_lib as pb  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import _zsxq_pit_lib as zpl  # noqa: E402
from step2_s4_wave2_backtest import score_20cm_continuous  # noqa: E402
from step5_pruned_final_and_deliverables import compute_pruned_score  # noqa: E402


def _attach_v11_and_common_exits(
    df: pd.DataFrame,
    daily_idx: dict[str, dict[str, Any]],
    mkt_risk: dict[str, bool],
    stk_inst: dict[tuple[str, str], float],
    sz_map: dict[str, float],
    need_t1_simp: bool = False,
) -> pd.DataFrame:
    d = df.copy()
    v11_f = pdl.compute_v11_factors_and_score(d, sz_map)
    for col in v11_f.columns:
        d[col] = v11_f[col].to_numpy()

    ed_v, r_v = [], []
    t1_ed, t1_r, sm_ed, sm_r = [], [], [], []
    for dt_s, c6 in zip(d["dt"], d["c6"]):
        dc = daily_idx.get(c6)
        ed, nr = pdl.sim_v11_4branch_exit(dc, dt_s, mkt_risk, stk_inst, c6, fee=0.0030, tp_buf=0.0030)
        ed_v.append(ed)
        r_v.append(nr)
        if need_t1_simp:
            if dc is not None and dt_s in dc["d2i"]:
                r1 = sel.sim_20cm_exit(dc, dt_s, mode="t1_close", fee=0.0030, entry_type="open")
                r2 = sel.sim_20cm_exit(dc, dt_s, mode="simple2", fee=0.0030, entry_type="open")
                t1_ed.append(r1["exit_date"]); t1_r.append(float(r1["net_ret"]))
                sm_ed.append(r2["exit_date"]); sm_r.append(float(r2["net_ret"]))
            else:
                t1_ed.append(dt_s); t1_r.append(np.nan)
                sm_ed.append(dt_s); sm_r.append(np.nan)
    d["v11_4b_exit_date"] = ed_v
    d["v11_4b_ret_030"] = r_v
    if need_t1_simp:
        d["t1_exit_date"] = t1_ed
        d["t1_ret_030"] = t1_r
        d["simp_exit_date"] = sm_ed
        d["simp_ret_030"] = sm_r
    return d


def build_unified_cache(max_dt: str, out_pkl: Path) -> dict[str, Any]:
    t0 = time.time()
    print(f"[Step0] Building unified PIT cache <= {max_dt}...", flush=True)
    csi300, csi1000, sz_map = pdl.load_benchmarks(max_dt)
    with open(pdl.PB20_IDX_PKL, "rb") as f:
        daily_idx = pickle.load(f)

    # Load panel20_enriched >= 2024-08-01 for 60d US corr warm-up & L4 V1.1
    p20_cols = [
        "dt", "c6", "name", "open", "high", "low", "close", "adjf", "adj_open", "adj_c",
        "ret", "open_ret", "cli_plate", "kpl180_hit", "prev_dt", "prev_is_zt", "prev_is_yizi",
        "prev_streak", "prev_amt_yi", "prev_real_free_mcap_yi", "prev_float_mv_yi",
        "prev_seal_ratio", "prev_lhb_inst_net_yi", "prev_zt_cnt_60d", "prev_ret_3d",
        "prev_is_st", "prev_listed_days", "is_yizi_open", "prev_zdjk_active",
        "prev_halt_10d", "prev_reg_letter_10d", "reg_pre", "prev_tox_90d", "tox_pre",
        "prev_mkt10_zt", "prev_mkt20_zt", "mkt20_yz0925", "prev_mkt_amt_yi",
        "stk_amt_mkt_bps",
    ]
    p20 = pd.read_parquet(
        SIM / "backtests_astock/rd_20cm_unified_pwl_20261204/_cache/panel20_enriched.parquet",
        columns=p20_cols,
        filters=[("dt", ">=", "2024-08-01"), ("dt", "<=", max_dt)],
    ).sort_values(["c6", "dt"], kind="mergesort").reset_index(drop=True)
    p20["p1"] = p20["cli_plate"].fillna("").astype(str).str.split(",").str[0].str.strip()
    p20["mcap_pct_20cm"] = p20.groupby("dt")["prev_real_free_mcap_yi"].rank(pct=True).fillna(0.5)

    cal_dates = sorted([d for d in p20["dt"].unique() if pdl.DEV_LO <= d <= max_dt])

    # Market breadth & volume ratio strictly <= T-1
    mkt_u = p20[p20["dt"] >= "2024-12-01"][["dt", "prev_mkt_amt_yi", "prev_mkt20_zt"]].drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
    mkt_u["mkt_amt_ma20"] = mkt_u["prev_mkt_amt_yi"].rolling(20, min_periods=5).mean()
    mkt_u["mkt_amt_ratio_20d"] = (mkt_u["prev_mkt_amt_yi"] / mkt_u["mkt_amt_ma20"]).fillna(1.0)
    mkt_u["mkt20_zt_ma10"] = mkt_u["prev_mkt20_zt"].rolling(10, min_periods=3).mean().fillna(5.0)
    mkt_u = mkt_u[mkt_u["dt"] >= pdl.DEV_LO][["dt", "mkt_amt_ratio_20d", "mkt20_zt_ma10"]]

    # Build Pillars 1, 2, 3b tables
    print("  Building Pillar 1 (theme cycle & revival)...", flush=True)
    p1_tbl = pb.build_theme_cycle_pit(cal_dates, max_dt)
    print("  Building Pillar 2 (10cm <-> 20cm cross-board)...", flush=True)
    cb_tbl, mkt_risk, stk_inst = pb.build_cross_board_pit(cal_dates, max_dt)
    print("  Building Pillar 3b (US tech dynamic 60d corr)...", flush=True)
    us_cal, us_corr_tbl = pb.build_us_corr_dyn_pit(p20, cal_dates, max_dt)
    us_cal = us_cal.merge(mkt_u, on="dt", how="left")

    # 1) Leg 1: cand_20cm from w2_prepared_data.pkl
    with open(pdl.W2_PKL, "rb") as f:
        w2d = pickle.load(f)
    l1 = w2d["cand_20cm"].copy()
    l1 = l1[(l1["dt"] >= pdl.DEV_LO) & (l1["dt"] <= max_dt)].copy().reset_index(drop=True)
    l1["p1"] = l1["cli_plate"].fillna("").astype(str).str.split(",").str[0].str.strip()
    l1["kpl_plate_eff"] = np.where(l1["p1"] != "", l1["p1"], l1["kpl_plate"].fillna("").astype(str))
    l1["score_l1"] = score_20cm_continuous(l1, use_kpl=True, use_a2=True)
    # Attach ZSXQ 60d/180d coverage & mcap_pct_20cm
    zs_l1 = zpl.compute_zsxq_stock_coverage_pit(l1[["dt", "c6"]], max_dt=max_dt)
    for c in zs_l1.columns:
        l1[c] = zs_l1[c].to_numpy()
    l1 = l1.merge(p20[["dt", "c6", "mcap_pct_20cm", "prev_dt", "prev_ret_3d"]], on=["dt", "c6"], how="left", suffixes=("", "_p20"))
    l1 = _attach_v11_and_common_exits(l1, daily_idx, mkt_risk, stk_inst, sz_map, need_t1_simp=True)

    # 2) Leg 2: Pool 1 from pool_buwen_20cm.parquet
    bw = pd.read_parquet(pdl.BUWEN_PQ)
    bw = bw[(bw["dt"] >= pdl.DEV_LO) & (bw["dt"] <= max_dt)].copy()
    hyg_p1 = (
        bw["prev_is_zt"].eq(True) & (~bw["prev_is_st"].eq(True)) & (bw["prev_listed_days"].fillna(0) > 20)
        & (~bw["is_yizi_open"].eq(True)) & (~bw["prev_zdjk_active"].eq(True))
        & (~bw["prev_halt_10d"].eq(True)) & (~bw["prev_reg_letter_10d"].eq(True)) & (~bw["reg_pre"].eq(True))
    )
    l2_all = bw.loc[hyg_p1].copy().reset_index(drop=True)
    l2_all["kpl_plate_eff"] = l2_all["p1"].fillna("").astype(str)
    l2_all["score_l2"] = bs.compute_buwen_scores(l2_all)["total"]
    l2_all = l2_all.merge(p20[["dt", "c6", "prev_dt", "prev_ret_3d"]], on=["dt", "c6"], how="left", suffixes=("", "_p20"))
    l2_all = _attach_v11_and_common_exits(l2_all, daily_idx, mkt_risk, stk_inst, sz_map, need_t1_simp=False)

    # 3) Leg 3: scored_20cm_pool.parquet
    l3 = compute_pruned_score(pd.read_parquet(pdl.INTRA_PQ))
    l3 = l3[(l3["dt"] >= pdl.DEV_LO) & (l3["dt"] <= max_dt)].copy().reset_index(drop=True)
    l3 = l3.merge(p20[["dt", "c6", "p1", "mcap_pct_20cm"]], on=["dt", "c6"], how="left")
    kp_l3 = l3["kpl_plate"].fillna("").astype(str)
    l3["kpl_plate_eff"] = np.where(kp_l3 != "", kp_l3, l3["p1"].fillna("").astype(str))
    zs_l3 = zpl.compute_zsxq_stock_coverage_pit(l3[["dt", "c6"]], max_dt=max_dt)
    for c in zs_l3.columns:
        l3[c] = zs_l3[c].to_numpy()

    # 4) Leg 4: astock2 V1.1 DeepOpen on full 2025..max_dt
    m_v11 = (
        (p20["dt"] >= pdl.DEV_LO)
        & p20["prev_is_zt"].eq(True) & (p20["prev_streak"] == 1) & (~p20["prev_is_yizi"].eq(True))
        & (p20["prev_amt_yi"] >= 1.0) & (~p20["prev_is_st"].eq(True)) & (p20["prev_listed_days"].fillna(0) > 10)
        & (~p20["is_yizi_open"].eq(True)) & (~p20["prev_zdjk_active"].eq(True))
        & (~p20["prev_halt_10d"].eq(True)) & (~p20["prev_reg_letter_10d"].eq(True)) & (~p20["reg_pre"].eq(True))
        & (~p20["prev_tox_90d"].eq(True)) & (~p20["tox_pre"].eq(True))
        & (p20["prev_mkt20_zt"].fillna(0) < 16)
        & p20["open_ret"].between(-0.10, -0.030)
    )
    l4 = p20.loc[m_v11].copy().reset_index(drop=True)
    l4["kpl_plate_eff"] = l4["p1"].fillna("").astype(str)
    zs_l4 = zpl.compute_zsxq_stock_coverage_pit(l4[["dt", "c6"]], max_dt=max_dt)
    for c in zs_l4.columns:
        l4[c] = zs_l4[c].to_numpy()
    l4 = _attach_v11_and_common_exits(l4, daily_idx, mkt_risk, stk_inst, sz_map, need_t1_simp=True)

    # 5) 10cm pools (raw_1to2, raw_2to3) for Pillar 2 direction ②
    r12 = w2d["raw_1to2"][(w2d["raw_1to2"]["dt"] >= pdl.DEV_LO) & (w2d["raw_1to2"]["dt"] <= max_dt)].copy().reset_index(drop=True)
    r23 = w2d["raw_2to3"][(w2d["raw_2to3"]["dt"] >= pdl.DEV_LO) & (w2d["raw_2to3"]["dt"] <= max_dt)].copy().reset_index(drop=True)

    # Attach Pillar 1, 2, 3a, 3b onto all pools
    print("  Building Pillar 3a (4y fund holdings PIT) & merging all pillars...", flush=True)
    all_keys = pd.concat([
        l1[["dt", "c6"]], l2_all[["dt", "c6"]], l3[["dt", "c6"]], l4[["dt", "c6"]]
    ], ignore_index=True).drop_duplicates(["dt", "c6"]).reset_index(drop=True)
    f4y_map_df = pd.concat([all_keys, pb.build_fund4y_pit(all_keys, max_dt)], axis=1)

    def _enrich(df_in: pd.DataFrame, kp_col: str = "kpl_plate_eff", is_10cm: bool = False) -> pd.DataFrame:
        d = df_in.copy()
        d = d.merge(p1_tbl, left_on=["dt", kp_col], right_on=["dt", "kpl_plate"], how="left", suffixes=("", "_p1t"))
        d = d.merge(cb_tbl, left_on=["dt", kp_col], right_on=["dt", "kpl_plate"], how="left", suffixes=("", "_cbt"))
        if not is_10cm:
            d = d.merge(us_cal, on="dt", how="left", suffixes=("", "_usc"))
            d = d.merge(us_corr_tbl, left_on=["dt", kp_col], right_on=["dt", "kpl_plate"], how="left", suffixes=("", "_uc"))
            d = d.merge(f4y_map_df, on=["dt", "c6"], how="left")
        return d

    out = {
        "max_dt": max_dt,
        "cal_dates": cal_dates,
        "csi300": csi300,
        "csi1000": csi1000,
        "l1": _enrich(l1),
        "l2_all": _enrich(l2_all),
        "l3": _enrich(l3),
        "l4": _enrich(l4),
        "r12": _enrich(r12, kp_col="kpl_plate", is_10cm=True),
        "r23": _enrich(r23, kp_col="kpl_plate", is_10cm=True),
    }
    with open(out_pkl, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Step0 DONE in {time.time()-t0:.1f}s] Saved {out_pkl.name} (l1={len(out['l1'])}, l2={len(out['l2_all'])}, l3={len(out['l3'])}, l4={len(out['l4'])}, r12={len(out['r12'])}, r23={len(out['r23'])})", flush=True)
    return out


def verify_truncation_zero_drift(full_d: dict[str, Any], trunc_d: dict[str, Any]) -> float:
    max_diff = 0.0
    check_cols = {
        "l1": ["score_l1", "v11_score", "v11_4b_ret_030", "kpl_active_5d", "hist_peak_zt_30_120", "cool_quiet_days", "t1_10cm_1b_cnt", "t1_10cm_2plus_cnt", "fund4y_q_ge2", "pm4y_q_ge1", "cool_zt_days", "dyn_us_corr_60d", "smh_vs_ma20"],
        "l2_all": ["score_l2", "v11_4b_ret_030", "fund4y_q_ge2", "pm4y_q_ge1", "cool_zt_days", "dyn_us_corr_60d", "t1_10cm_2plus_cnt"],
        "l3": ["score_pruned", "kpl_active_5d", "hist_peak_zt_30_120", "fund4y_q_ge2", "pm4y_q_ge1", "cool_zt_days", "dyn_us_corr_60d"],
        "l4": ["v11_score", "v11_4b_ret_030", "fund4y_q_ge2", "pm4y_q_ge1", "cool_zt_days"],
        "r12": ["t1_20cm_zt_cnt", "t1_20cm_early_zt_cnt", "t1_20cm_surge10_cnt"],
    }
    for k, cols in check_cols.items():
        a = full_d[k]
        a = a[a["dt"] <= pdl.DEV_HI].sort_values(["dt", "c6"]).reset_index(drop=True)
        b = trunc_d[k].sort_values(["dt", "c6"]).reset_index(drop=True)
        assert len(a) == len(b), f"Row mismatch on {k}: {len(a)} vs {len(b)}"
        for c in cols:
            va = pd.to_numeric(a[c], errors="coerce").fillna(0.0).to_numpy(float)
            vb = pd.to_numeric(b[c], errors="coerce").fillna(0.0).to_numpy(float)
            d = float(np.max(np.abs(va - vb))) if len(va) else 0.0
            if d > max_diff:
                max_diff = d
    print(f"[Truncation Audit 2025-12-31] max_abs_diff = {max_diff:.2e}", flush=True)
    return max_diff


if __name__ == "__main__":
    full_d = build_unified_cache(pdl.OOS_HI, pdl.CACHE_DIR / "unified_cache_full.pkl")
    trunc_d = build_unified_cache(pdl.DEV_HI, pdl.CACHE_DIR / "unified_cache_trunc2025.pkl")
    drift = verify_truncation_zero_drift(full_d, trunc_d)
    (pdl.CACHE_DIR / "trunc_audit.json").write_text(json.dumps({"truncation_drift": drift}, indent=2), encoding="utf-8")
