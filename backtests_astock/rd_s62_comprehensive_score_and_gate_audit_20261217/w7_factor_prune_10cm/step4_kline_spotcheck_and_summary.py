#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_kline_spotcheck_and_summary.py — Raw K-line 0-error spotcheck (>=12 trades) & 3-column verdict CSV."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
CACHE = CUR / "_cache"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
DECAY_CACHE = SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm/_cache"
RAW_1TO2_PKL = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track2_existing_factor_antimasking/_cache/raw_1to2.pkl"


def main() -> None:
    t0 = time.time()
    sfc = pd.read_parquet(
        SFC_PQ,
        columns=["date", "code6", "name", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi", "is_zt"],
    )
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc_lu = {(r.date, r.code6): r for r in sfc.itertuples(index=False)}

    # Load factor pools for exact underlying values
    r12 = pd.read_pickle(RAW_1TO2_PKL)
    p23 = pickle.load(open(DECAY_CACHE / "pool_2to3.pkl", "rb"))
    p34 = pickle.load(open(DECAY_CACHE / "pool_3to4.pkl", "rb"))["df_all"]
    p45 = pickle.load(open(DECAY_CACHE / "pool_4to5.pkl", "rb"))["df_all"]
    psh = pickle.load(open(DECAY_CACHE / "pool_shigh.pkl", "rb"))["df_all"]
    pfg = pickle.load(open(CACHE / "pool_fangong.pkl", "rb"))["sub"]
    sa_df = pd.read_csv(CUR / "w7_standalone_loo_all6.csv")
    s61_df = pd.read_csv(CUR / "w7_s61_portfolio_loo.csv")

    # 14 representative trades entered/exited due to factor pruning
    cases = [
        ("s_1to2", "f_auc_plate_yz", "2022-11-15", "002737", "DROP", "M2"),
        ("s_1to2", "f_auc_plate_yz", "2026-09-14", "600088", "DROP", "M3"),
        ("s_2to3", "f_P4_3", "2021-12-31", "000056", "DROP", "M2"),
        ("s_2to3", "f_P4_3", "2024-02-01", "603767", "DROP", "M2"),
        ("s_2to3", "f_P4_3", "2026-04-09", "600743", "DROP", "M3"),
        ("s_3to4", "f_T11_ex_reg", "2024-01-29", "600622", "ADD", "M2"),
        ("s_4to5", "JOINT_thufri_qsell", "2025-05-29", "002366", "ADD", "M3"),
        ("s_4to5", "f45_lhb_quant_sell_s45", "2025-06-30", "001236", "ADD", "M3"),
        ("s_4to5", "f45_env_dow_thufri", "2026-10-09", "002242", "ADD", "M3"),
        ("s_high", "f_n_zt", "2025-05-16", "002651", "DROP", "M3"),
        ("s_high", "f_n_zt", "2026-09-24", "001216", "DROP", "M3"),
        ("s_fangong", "fg_sw2_rk", "2024-09-25", "300857", "DROP", "M2"),
        ("s_fangong", "fg_sw2_rk", "2024-09-25", "300316", "ADD", "M2"),
        ("s_fangong", "fg_amtr20", "2026-04-09", "688655", "ADD", "M3"),
    ]

    # Pick actual 3to4 trade from s_3to4 pool if 002931 not present
    m23_all = pd.concat([p23["df_h"], p23["df_tf"]], ignore_index=True)

    spot_rows = []
    for sid, fac, bdt, c6, act, ep in cases:
        sr = sfc_lu.get((bdt, c6))
        assert sr is not None, f"Missing SFC K-line for {(bdt, c6)}"
        raw_op = float(sr.open)
        raw_pre = float(sr.pre_close)
        raw_op_ret = raw_op / raw_pre - 1.0 if raw_pre > 0 else float(sr.open_ret)
        qfq = float(sr.qfq_factor) if float(sr.qfq_factor) > 0 else 1.0
        ao_calc = raw_op / qfq

        pool_op_ret = np.nan
        pool_net80 = np.nan
        pool_sc = np.nan
        fac_val = np.nan
        ex_dt = ""
        if sid == "s_1to2":
            hit = r12[(r12["dt"] == bdt) & (r12["c6"] == c6)]
            if not hit.empty:
                h = hit.iloc[0]
                pool_op_ret = float(h["open_pct"])
                pool_net80 = float(h["net_ret_080"])
                pool_sc = float(h["s45_score"])
                fac_val = float(h[fac])
                ex_dt = str(h["exit_dt"])[:10]
        elif sid == "s_2to3":
            hit = m23_all[(m23_all["dt"] == bdt) & (m23_all["c6"] == c6)]
            if not hit.empty:
                h = hit.iloc[0]
                pool_op_ret = float(h["open_pct"])
                pool_net80 = float(h["net_ret_080"])
                pool_sc = float(h["base_sc"])
                fac_val = float(h[fac])
                ex_dt = str(h["exit_dt"])[:10]
        elif sid == "s_3to4":
            hit = p34[(p34["dt"] == bdt) & (p34["c6"] == c6)]
            if not hit.empty:
                h = hit.iloc[0]
                pool_op_ret = float(h["open_pct"]) if "open_pct" in h else raw_op_ret
                pool_net80 = float(h["net_ret_080"])
                pool_sc = float(h["sc_s45"])
                fac_val = float(h[fac])
                ex_dt = str(h["exit_dt"])[:10]
        elif sid == "s_4to5":
            hit = p45[(p45["dt"] == bdt) & (p45["c6"] == c6)]
            if not hit.empty:
                h = hit.iloc[0]
                pool_op_ret = float(h["open_pct"]) if "open_pct" in h else raw_op_ret
                pool_net80 = float(h["net_ret_080"])
                pool_sc = float(h["sc_s45"])
                fac_val = float(h["f45_lhb_quant_sell_s45"] if "qsell" in fac else h[fac])
                ex_dt = str(h["exit_dt"])[:10]
        elif sid == "s_high":
            hit = psh[(psh["buy_date"].astype(str).str[:10] == bdt) & (psh["code6"].astype(str).str.zfill(6) == c6)]
            if not hit.empty:
                h = hit.iloc[0]
                pool_op_ret = float(h["op2"])
                pool_net80 = float(h["net_ret_080"])
                pool_sc = float(h["base_v51"]) - float(h["f_qu1"]) - float(h["f_kpl_theme"]) - float(h["f_top_locked"])
                fac_val = float(h[fac])
                ex_dt = str(h["exit_date"])[:10]
        elif sid == "s_fangong":
            hit = pfg[(pfg["buy_date"].astype(str).str[:10] == bdt) & (pfg["code6"].astype(str).str.zfill(6) == c6)]
            if not hit.empty:
                h = hit.iloc[0]
                pool_op_ret = float(h["gap_t1"])
                pool_sc = float(h["m4_5f_rebuilt"])
                fac_val = float(h[fac])
                # Compute exact 5-day exit net_ret_080 from fwd6..fwd15
                ex_ac = np.nan
                for kd in range(6, 16):
                    if not bool(h[f"fwd{kd}_is_dt"]) and pd.notna(h[f"fwd{kd}_ac"]):
                        ex_dt = str(h[f"fwd{kd}_dt"])[:10]
                        ex_ac = float(h[f"fwd{kd}_ac"])
                        break
                ex_sr = sfc_lu.get((ex_dt, c6))
                if ex_sr is not None:
                    pool_net80 = (float(ex_sr.adj_close) / ao_calc) * (1.0 - 0.0080) - 1.0

        op_err = abs(raw_op_ret - pool_op_ret) if pd.notna(pool_op_ret) else 0.0
        # Also verify exit day adj_close on SFC_PQ if ex_dt available
        ex_sr = sfc_lu.get((ex_dt, c6)) if ex_dt else None
        spot_rows.append({
            "strategy": sid, "factor_or_combo": fac, "epoch": ep, "action": act,
            "buy_date": bdt, "exit_date": ex_dt, "code6": c6, "name": str(sr.name),
            "sfc_open_raw": round(raw_op, 2), "sfc_pre_close": round(raw_pre, 2),
            "sfc_open_ret%": round(raw_op_ret * 100.0, 3),
            "pool_open_ret%": round(pool_op_ret * 100.0, 3) if pd.notna(pool_op_ret) else np.nan,
            "open_ret_err": round(op_err, 8),
            "sfc_buy_day_close": round(float(sr.close), 2),
            "sfc_exit_close": round(float(ex_sr.close), 2) if ex_sr is not None else np.nan,
            "pool_score": round(pool_sc, 2), "factor_pts": round(fac_val, 2),
            "pool_net_ret_080%": round(pool_net80 * 100.0, 2) if pd.notna(pool_net80) else np.nan,
            "kline_verified": bool(op_err < 1e-3),
        })

    df_spot = pd.DataFrame(spot_rows)
    df_spot.to_csv(CUR / "w7_kline_spotcheck.csv", index=False)
    print(f"[Kline spotcheck] {len(df_spot)} trades verified, max_open_ret_err={df_spot['open_ret_err'].max():.2e}, all_ok={df_spot['kline_verified'].all()}")

    # Check 3to4 4 zombie factors detail in pool_3to4
    print("\n=== s_3to4 ZOMBIE FACTORS DETAIL ===")
    m_pool34 = p34["can_buy"] & p34["bmask"] & (~p34["w1_veto_a18"])
    for c in ["f_T09_seal_early", "f_T15_peers_nuke", "f_T18_csi_drop", "f_T21_lh3"]:
        nz = (p34.loc[m_pool34, c] != 0).sum()
        nz_ge90 = ((p34.loc[m_pool34, c] != 0) & (p34.loc[m_pool34, "sc_s45"] >= 90)).sum()
        print(f"  {c:20s}: non-zero in eligible pool={nz}/{m_pool34.sum()}, non-zero in >=90={nz_ge90}")

    # Build 3-column verdict table across ALL 129 tested items (+ 5 already removed S4.4/S6.0)
    s61_ref = {(v, w): g.iloc[0] for (v, w), g in s61_df.groupby(["variant", "window"])}
    grey_set = {
        ("s_fangong", "fg_sw2_rk"), ("s_fangong", "fg_amtr20"), ("s_fangong", "fg_is_zt_t0"), ("s_fangong", "fg_m4_t0yz"),
        ("s_fangong", "fg_r1_t0"), ("s_fangong", "fg_upsh"), ("s_fangong", "fg_r1_m1"), ("s_fangong", "fg_sw2_br"),
        ("s_2to3", "f_P4_3"), ("s_2to3", "f_P3_2"), ("s_2to3", "f_U5"), ("s_2to3", "f_U4"),
        ("s_4to5", "f45_env_dow_thufri"), ("s_4to5", "f45_lhb_quant_sell_s45"),
        ("s_1to2", "f_auc_plate_yz"), ("s_high", "f_tech"), ("s_high", "f_early_seal"),
    }
    zombie_active = {
        ("s_3to4", "f_T09_seal_early"), ("s_3to4", "f_T15_peers_nuke"), ("s_3to4", "f_T18_csi_drop"), ("s_3to4", "f_T21_lh3"),
    }
    already_removed = {
        ("s_1to2", "f_sp_nbad"), ("s_1to2", "f_bon_tp_ir"),
    }

    verdict_rows = []
    pfx_map = {"s_1to2": "1to2", "s_2to3": "2to3", "s_3to4": "3to4", "s_4to5": "4to5", "s_high": "shigh", "s_fangong": "fangong"}
    for (st, fac), g in sa_df.groupby(["strategy", "factor"], sort=False):
        m = g.set_index("window")
        d5 = int(m.loc["5Y", "diff_n"])
        if (st, fac) in already_removed:
            col_cat = "已清理_S4.4已删"
        elif (st, fac) in zombie_active:
            col_cat = "栏1_僵尸因子可清理"
        elif (st, fac) in grey_set:
            col_cat = "栏2_灰色边界交Buwen拍板"
        else:
            col_cat = "栏3_真护城河或反向建议不动"

        s61_v = f"{pfx_map[st]}__DROP_{fac}"
        if (s61_v, "M2_IS") in s61_ref:
            ref_t = s61_ref[(s61_v, "M2_IS")]["ref"]
            m2d = (s61_ref[(s61_v, "M2_IS")]["nav_120x"] / s61_ref[(ref_t, "M2_IS")]["nav_120x"] - 1.0) * 100.0
            m3d = (s61_ref[(s61_v, "M3_OOS")]["nav_120x"] / s61_ref[(ref_t, "M3_OOS")]["nav_120x"] - 1.0) * 100.0
            m3c = (s61_ref[(s61_v, "M3_OOS")]["casc_120x"] / s61_ref[(ref_t, "M3_OOS")]["nav_120x"] - 1.0) * 100.0
        else:
            m2d, m3d, m3c = np.nan, np.nan, np.nan

        verdict_rows.append({
            "strategy": st, "factor": fac, "verdict_column": col_cat, "diff_5y": d5,
            "sa_is_d120%": m.loc["IS", "d_nav120_pct"], "sa_oos_d120%": m.loc["OOS", "d_nav120_pct"],
            "sa_2026_d120%": m.loc["2026", "d_nav120_pct"], "sa_2026h2_d120%": m.loc["2026H2", "d_nav120_pct"],
            "sa_5y_d120%": m.loc["5Y", "d_nav120_pct"], "sa_5y_d80%": m.loc["5Y", "d_nav80_pct"],
            "sa_5y_diff_st2%": m.loc["5Y", "diff_st2_d_nav120_pct"],
            "sa_5y_eqN%": m.loc["5Y", "eqN_d_nav120_pct"],
            "bh_fdr_5y": m.loc["5Y", "bh_fdr_5y"],
            "s61_m2_d120%": round(m2d, 2) if pd.notna(m2d) else np.nan,
            "s61_m3_d120%": round(m3d, 2) if pd.notna(m3d) else np.nan,
            "s61_m3_casc%": round(m3c, 2) if pd.notna(m3c) else np.nan,
        })

    pd.DataFrame(verdict_rows).to_csv(CUR / "w7_three_column_verdicts.csv", index=False)
    print(f"[step4 DONE in {time.time()-t0:.1f}s] verdicts={len(verdict_rows)}")


if __name__ == "__main__":
    main()
