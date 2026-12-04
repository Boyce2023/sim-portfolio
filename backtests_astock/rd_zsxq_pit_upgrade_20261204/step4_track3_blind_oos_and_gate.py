#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_track3_blind_oos_and_gate.py — Single-shot 2026 BLIND OOS opening, ablation, 50x perturbation & truncation check for Track 3."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_zsxq_pit_upgrade_20261204")
sys.path.insert(0, str(OUT_DIR))
from _eval_lib import build_daily_index, load_csi300_series, batch_simulate, select_single_slot, eval_dual_epochs, pwl, audit_zero_code6_lottery


def score_track3(df: pd.DataFrame, mult: dict[str, float] | None = None) -> tuple[pd.Series, pd.Series]:
    m = mult or {}
    k_mcap_lo = 30.0 * m.get("mcap_lo", 1.0)
    k_mcap_hi = 300.0 * m.get("mcap_hi", 1.0)
    k_amt = 3.0 * m.get("amt", 1.0)
    k_amp = 0.035 * m.get("amp", 1.0)
    k_lasa = 16.0 * m.get("lasa", 1.0)
    k_burst = 1.5 * m.get("burst", 1.0)
    k_op_lo = -0.02 * m.get("op_lo", 1.0)
    k_op_hi = 0.05 * m.get("op_hi", 1.0)
    k_th = 28.0 * m.get("th", 1.0)

    hyg20 = (
        df["is_20cm"] & (~df["is_st"]) & (df["listed_days"] > 10)
        & (~df["is_yizi_open"]) & (df["open"] > 0)
        & (~df["prev_tox_90d"].eq(True)) & (df["prev_reg_risk_10d"].fillna(0) == 0)
        & (df["prev_halt_10d"].fillna(0) == 0) & (~df["prev_zdjk_active"].eq(True))
        & (df["cnt_risk"] == 0)
    )
    inst_base = (
        hyg20
        & df["prev_real_free_mcap_yi"].fillna(0).between(k_mcap_lo, k_mcap_hi)
        & (df["prev_amt_20d_mean"].fillna(0) >= k_amt)
        & (df["prev_amp_20d"].fillna(0) >= k_amp)
        & (df["prev_lhb_lasa_buy_pct"].fillna(0) <= k_lasa)
        & ((df["prev_fund_cnt"].fillna(0) >= 5) | (df["prev_lhb_inst_net_1d_yi"].fillna(0) > 0))
    )

    sc_sw2 = (
        pwl(df["sw2_prev_F_amt_share_2d_chg"].fillna(0.0), [-0.002, 0.0, 0.002, 0.006], [-6.0, 0.0, 6.0, 10.0])
        + pwl(df["sw2_prev_F_up_dn_spread_ratio_2d"].fillna(0.0), [-0.1, 0.0, 0.15, 0.40], [-6.0, 0.0, 6.0, 10.0])
    ) * m.get("w_sw2", 1.0)
    sc_order = pwl(df["burst60_order"], [0.0, 1.0, 2.0, 5.0], [-12.0, 0.0, 8.0, 14.0]) * m.get("w_order", 1.0)
    sc_wave = (
        pwl(df["waves_10d_prev"].fillna(0.0), [0.0, 1.0, 2.0, 4.0], [0.0, 4.0, 8.0, 10.0])
        + pwl(df["prev_amt_ratio_20d"].fillna(1.0), [0.7, 1.0, 1.4, 2.5], [-4.0, 0.0, 5.0, 8.0])
    ) * m.get("w_wave", 1.0)
    sc_pos = (
        pwl(df["prev_ret_5d"].fillna(0.0), [-0.10, 0.05, 0.15, 0.25], [4.0, 4.0, -4.0, -14.0])
        + pwl(df["open_ret"], [-0.04, -0.02, 0.00, 0.03, 0.06], [-10.0, 2.0, 4.0, 2.0, -12.0])
    ) * m.get("w_pos", 1.0)
    sc_inst = pwl(df["prev_fund_cnt"].fillna(0.0), [0.0, 5.0, 20.0, 60.0], [0.0, 2.0, 5.0, 8.0]) * m.get("w_inst", 1.0)

    sc = pd.Series(sc_sw2 + sc_order + sc_wave + sc_pos + sc_inst, index=df.index)
    elig = inst_base & (df["burst60_order"] >= k_burst) & df["open_ret"].between(k_op_lo, k_op_hi) & (sc >= k_th)
    return elig, sc


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "_cache/pit_panel_2025_2026.parquet")
    df = df[df["dt"] >= "2025-02-13"].copy()
    cal_dates = sorted(df["dt"].unique().tolist())
    c300_ret = load_csi300_series(cal_dates)
    idx_map = build_daily_index(df)

    base_m = (
        df["is_20cm"] & (~df["is_st"]) & (df["listed_days"] > 10)
        & (~df["is_yizi_open"]) & (df["open"] > 0)
        & (~df["prev_tox_90d"].eq(True)) & (df["prev_reg_risk_10d"].fillna(0) == 0)
        & (df["prev_halt_10d"].fillna(0) == 0) & (~df["prev_zdjk_active"].eq(True))
        & (df["prev_amt_20d_mean"].fillna(0) >= 3.0) & df["open_ret"].between(-0.02, 0.05)
    )
    base_cands = df.loc[base_m, ["dt", "c6"]].copy()
    bsim_t5 = batch_simulate(base_cands, idx_map, mode="t5_close", max_hold=10)
    bmean_t5 = bsim_t5.groupby("dt")["ret_030"].mean()

    elig, sc = score_track3(df)
    df["t3_score"] = sc
    cands = df.loc[elig, ["dt", "c6", "t3_score", "prev_stk_amt_mkt_bps", "open_ret", "burst60_order"]].copy()
    tie_rate = audit_zero_code6_lottery(cands, "t3_score", "prev_stk_amt_mkt_bps", max_rate=0.02)

    vsim = batch_simulate(cands, idx_map, mode="t5_close", max_hold=10)
    vslot = select_single_slot(vsim, "t3_score", "prev_stk_amt_mkt_bps")
    ev30 = eval_dual_epochs(vsim, vslot, bmean_t5, cal_dates, c300_ret, "ret_030", "mtm_030")
    ev80 = eval_dual_epochs(vsim, vslot, bmean_t5, cal_dates, c300_ret, "ret_080", "mtm_080")

    print("=== TRACK 3 FROZEN (t5_close) — SINGLE BLIND OOS OPENING ===")
    for ep in ("FULL", "DEV_2025", "OOS_2026"):
        d3, s3 = ev30["daily_ew"][ep], ev30["slot"][ep]
        d8, s8 = ev80["daily_ew"][ep], ev80["slot"][ep]
        print(f"  [{ep:8s}] ew30={d3['mean_pct']:+.2f}% (ex3={d3['ex3_pct']}, wr={d3['wr_pct']}%, sel={d3['sel_alpha_pp']:+.2f}pp, 80bps={d8['mean_pct']:+.2f}%, n={d3['n_signals']}) | slot n={s3['n']:3d} mean={s3['mean_pct']:+.2f}% (ex3={s3['ex3_pct']}, wr={s3['wr_pct']}%, 80bps={s8['mean_pct']:+.2f}%, nav={s3['nav']}, csi_ex={s3['excess_pp']:+.1f}pp, mdd={s3['mdd_pct']}%)")

    # Also check t1_close, t3_close, ma5_trail on OOS_2026 honestly
    for hm in ("t1_close", "t3_close", "ma5_trail"):
        bsim_h = batch_simulate(base_cands, idx_map, mode=hm, max_hold=10)
        bmean_h = bsim_h.groupby("dt")["ret_030"].mean()
        vsim_h = batch_simulate(cands, idx_map, mode=hm, max_hold=10)
        vslot_h = select_single_slot(vsim_h, "t3_score", "prev_stk_amt_mkt_bps")
        ev_h = eval_dual_epochs(vsim_h, vslot_h, bmean_h, cal_dates, c300_ret, "ret_030", "mtm_030")
        d25, d26 = ev_h["daily_ew"]["DEV_2025"], ev_h["daily_ew"]["OOS_2026"]
        s25, s26 = ev_h["slot"]["DEV_2025"], ev_h["slot"]["OOS_2026"]
        print(f"  [{hm:9s}] DEV25 ew={d25['mean_pct']:+.2f}% (sel={d25['sel_alpha_pp']:+.2f}pp) slot={s25['mean_pct']:+.2f}% | OOS26 ew={d26['mean_pct']:+.2f}% (sel={d26['sel_alpha_pp']:+.2f}pp) slot={s26['mean_pct']:+.2f}%")

    # Leave-one-out ablation (t5_close)
    abl = {}
    for drop_k in ("w_sw2", "w_order", "w_wave", "w_pos", "w_inst"):
        el_a, sc_a = score_track3(df, {drop_k: 0.0})
        ca = df.loc[el_a, ["dt", "c6", "prev_stk_amt_mkt_bps"]].copy()
        ca["t3_score"] = sc_a.loc[el_a]
        va = batch_simulate(ca, idx_map, mode="t5_close", max_hold=10)
        sa = select_single_slot(va, "t3_score", "prev_stk_amt_mkt_bps")
        eva = eval_dual_epochs(va, sa, bmean_t5, cal_dates, c300_ret, "ret_030", "mtm_030")
        abl[drop_k] = {
            "DEV_ew": eva["daily_ew"]["DEV_2025"]["mean_pct"], "OOS_ew": eva["daily_ew"]["OOS_2026"]["mean_pct"],
            "DEV_slot": eva["slot"]["DEV_2025"]["mean_pct"], "OOS_slot": eva["slot"]["OOS_2026"]["mean_pct"],
        }
        print(f"  [Ablation drop {drop_k:7s}] DEV ew={abl[drop_k]['DEV_ew']}% slot={abl[drop_k]['DEV_slot']}% | OOS ew={abl[drop_k]['OOS_ew']}% slot={abl[drop_k]['OOS_slot']}%")

    # 50x joint +-10% Monte Carlo perturbation
    rng = np.random.default_rng(20261204)
    p_keys = ["mcap_lo", "mcap_hi", "amt", "amp", "lasa", "burst", "op_lo", "op_hi", "th", "w_sw2", "w_order", "w_wave", "w_pos", "w_inst"]
    nom_oos_nav = ev30["slot"]["OOS_2026"]["nav"]
    nom_full_nav = ev30["slot"]["FULL"]["nav"]
    pert_oos_navs, pert_full_navs, pert_pass_oos = [], [], 0
    csi_oos_nav = ev30["slot"]["OOS_2026"]["csi_nav"]
    for _ in range(50):
        mult = {k: float(rng.uniform(0.90, 1.10)) for k in p_keys}
        el_p, sc_p = score_track3(df, mult)
        cp = df.loc[el_p, ["dt", "c6", "prev_stk_amt_mkt_bps"]].copy()
        cp["t3_score"] = sc_p.loc[el_p]
        if cp.empty:
            continue
        vp = batch_simulate(cp, idx_map, mode="t5_close", max_hold=10)
        sp = select_single_slot(vp, "t3_score", "prev_stk_amt_mkt_bps")
        evp = eval_dual_epochs(vp, sp, bmean_t5, cal_dates, c300_ret, "ret_030", "mtm_030")
        pert_oos_navs.append(evp["slot"]["OOS_2026"]["nav"])
        pert_full_navs.append(evp["slot"]["FULL"]["nav"])
        if evp["daily_ew"]["OOS_2026"]["sel_alpha_pp"] is not None and evp["daily_ew"]["OOS_2026"]["sel_alpha_pp"] > 0 and evp["slot"]["OOS_2026"]["nav"] > csi_oos_nav:
            pert_pass_oos += 1
    med_ret_oos = float(np.median(pert_oos_navs) / nom_oos_nav) if pert_oos_navs and nom_oos_nav > 0 else 0.0
    print(f"  [50x +-10% Perturb] OOS median NAV={np.median(pert_oos_navs):.4f} (nom={nom_oos_nav:.4f}, retention={med_ret_oos:.1%}), pass_rate={pert_pass_oos}/50 ({pert_pass_oos/50:.1%})")

    # Truncation drift check (2025-12-31)
    df_t = df[df["dt"] <= "2025-12-31"].copy()
    tot_t = df_t.groupby("dt")["cnt_order"].transform("sum")
    sh_t = np.where(tot_t > 0, df_t["cnt_order"] / tot_t * 10000.0, 0.0)
    df_t["_sh"] = sh_t
    b60_t = df_t.groupby("c6", sort=False)["_sh"].shift(1).rolling(60, min_periods=1).mean().reset_index(level=0, drop=True).fillna(0.0)
    df_t["burst60_order"] = df_t["_sh"] / np.maximum(b60_t, 1.0)
    el_t, sc_t = score_track3(df_t)
    drift = float(np.max(np.abs(sc_t.to_numpy() - sc.loc[df_t.index].to_numpy())))
    print(f"  [2025-12-31 Truncation Drift] max_abs_diff = {drift:.2e}")

    res = {
        "tie_rate": tie_rate,
        "truncation_drift": drift,
        "t5_close_30bps": ev30,
        "t5_close_80bps": ev80,
        "ablation": abl,
        "perturb_50x": {"oos_median_nav": round(float(np.median(pert_oos_navs)), 4), "nom_oos_nav": nom_oos_nav, "pass_rate": pert_pass_oos / 50.0},
    }
    (OUT_DIR / "_cache/track3_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
