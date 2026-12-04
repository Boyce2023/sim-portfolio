#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3b_update_final_metrics.py
==============================
Completes all hard checks & complementarity tables on our true IS-locked refined models:
  - L5: 5-Pillar Refined Unswitched (`1d>=0.5 & mkt1T>=0.5 & amt>=5 & sub_brk==0 & sc_6pt>=3`, `rank_score`, `D1Intra<=-4%->D2Open + ZTExt8`)
  - L6b: L5 + SymDualEQ Causal Equity Switch (the switch that works across BOTH IS and VAULT 2026!)
  - L6: L5 + EW20>MA60 (documented honestly as failing 2026Q4 OOS)
Updates _cache/step3_final_results.json and exports trades_best.csv (L6b & L5).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import engine_eval as ev  # noqa: E402
from step2_exit_tree_and_switch_is import make_equity_switch  # noqa: E402
from step3_blind_eval_perturbation_trunc import (  # noqa: E402
    WINDOWS,
    compact_res,
    curve_stats,
    eval_five_board_curves,
    eval_stage,
    prepare_df_with_regime,
)


def main() -> None:
    t0 = time.time()
    prev = json.loads((CACHE_DIR / "step3_blind_results.json").read_text(encoding="utf-8"))
    df_raw = pd.read_parquet(CACHE_DIR / "master_full.parquet")
    fwd_paths = pickle.load(open(CACHE_DIR / "fwd_paths_full.pkl", "rb"))
    mkt_df = pd.read_parquet(CACHE_DIR / "market_daily_pit.parquet")
    fb_df = pd.read_parquet(CACHE_DIR / "five_board_trades_full.parquet")
    cal = sorted(mkt_df["date"].unique().tolist())
    c300 = ev.load_csi300_daily(cal)

    df = prepare_df_with_regime(df_raw, mkt_df)
    e_p5 = {"base_h": 4, "zt_extend": True, "max_h": 8, "d1_cut_mode": "intraday", "d1_cut_thr": -0.04, "d1_cut_exec": "D2_open"}
    sw_sym = make_equity_switch("sym_dual", {"loss2": -3.0, "rec1": 3.0, "rec2": 1.0})
    m_p3 = df["p1_has_1d"] & df["p1_mkt1t_ge05"] & df["p2_amt_ge5"] & df["p3_sub_unbroken"] & (df["sc_6pt"] >= 3)

    res_l5 = eval_stage(df[m_p3].copy(), fwd_paths, cal, c300, e_p5, "rank_score", switch_fn=None, cooldown=4)
    res_l6b = eval_stage(df[m_p3].copy(), fwd_paths, cal, c300, e_p5, "rank_score", switch_fn=sw_sym, cooldown=4)
    res_l6 = eval_stage(df[m_p3 & df["ew20cm_gt_ma60"].fillna(False)].copy(), fwd_paths, cal, c300, e_p5, "rank_score", switch_fn=None, cooldown=4)

    # 1. Physical 2024-12-31 Truncation Proof on BOTH L5 & L6b
    df_tr_raw = pd.read_parquet(CACHE_DIR / "master_trunc2024.parquet")
    fwd_tr = pickle.load(open(CACHE_DIR / "fwd_paths_trunc2024.pkl", "rb"))
    mkt_tr = mkt_df[mkt_df["date"] <= "2024-12-31"].copy()
    cal_tr = sorted(mkt_tr["date"].unique().tolist())
    c300_tr = ev.load_csi300_daily(cal_tr)
    df_tr = prepare_df_with_regime(df_tr_raw, mkt_tr)
    safe_dt = "2024-12-16"
    m_tr_p3 = df_tr["p1_has_1d"] & df_tr["p1_mkt1t_ge05"] & df_tr["p2_amt_ge5"] & df_tr["p3_sub_unbroken"] & (df_tr["sc_6pt"] >= 3)

    trunc_checks = {}
    for m_nm, r_full_obj, swf in [("L5", res_l5, None), ("L6b", res_l6b, sw_sym)]:
        t_tr = ev.simulate_df(df_tr[m_tr_p3].copy(), fwd_tr, e_p5, fee_rt=0.003)
        t_tr = t_tr[t_tr["exit_date"] <= safe_dt].copy()
        r_tr = ev.eval_s1_and_ew(t_tr, cal_tr, c300_tr, "2021-01-01", safe_dt, rank_col="rank_score", switch_fn=swf, same_stock_cooldown=4)

        t_fl = r_full_obj["_all_trades"]
        t_fl = t_fl[t_fl["exit_date"] <= safe_dt].copy()
        r_fl = ev.eval_s1_and_ew(t_fl, cal, c300, "2021-01-01", safe_dt, rank_col="rank_score", switch_fn=swf, same_stock_cooldown=4)

        dr_diff = float(np.max(np.abs(r_fl["s1"]["dr_w"] - r_tr["s1"]["dr_w"])))
        tf = r_fl["s1"]["trades"].sort_values(["buy_date", "code6"]).reset_index(drop=True)
        tt = r_tr["s1"]["trades"].sort_values(["buy_date", "code6"]).reset_index(drop=True)
        assert len(tf) == len(tt)
        ret_diff = float(np.max(np.abs(tf["net_ret"].to_numpy() - tt["net_ret"].to_numpy())))
        assert dr_diff == 0.0 and ret_diff == 0.0
        trunc_checks[m_nm] = {"n_s1_trades": int(len(tt)), "max_dr_diff": dr_diff, "max_ret_diff": ret_diff, "pass": True}
        print(f"  [TRUNC PASS {m_nm}] <= {safe_dt}: n={len(tt)} dr_diff={dr_diff:.1f} ret_diff={ret_diff:.1f}")

    # 2. Perturbation Grids for L5 & L6b
    pert_l5, pert_l6b = [], []
    bf = df["p1_has_1d"] & df["p3_sub_unbroken"]
    specs = [
        ("mkt1t_norm", ">=0.40", bf & (df["inst_1d_mkt1t_norm"].fillna(0) >= 0.40) & df["p2_amt_ge5"] & (df["sc_6pt"] >= 3), e_p5, None),
        ("mkt1t_norm", ">=0.45", bf & (df["inst_1d_mkt1t_norm"].fillna(0) >= 0.45) & df["p2_amt_ge5"] & (df["sc_6pt"] >= 3), e_p5, None),
        ("mkt1t_norm", ">=0.50", m_p3, e_p5, None),
        ("mkt1t_norm", ">=0.55", bf & (df["inst_1d_mkt1t_norm"].fillna(0) >= 0.55) & df["p2_amt_ge5"] & (df["sc_6pt"] >= 3), e_p5, None),
        ("mkt1t_norm", ">=0.60", bf & (df["inst_1d_mkt1t_norm"].fillna(0) >= 0.60) & df["p2_amt_ge5"] & (df["sc_6pt"] >= 3), e_p5, None),
        ("amt_yi", ">=3.5", bf & df["p1_mkt1t_ge05"] & (df["amt_yi"] >= 3.5) & (df["sc_6pt"] >= 3), e_p5, None),
        ("amt_yi", ">=4.0", bf & df["p1_mkt1t_ge05"] & (df["amt_yi"] >= 4.0) & (df["sc_6pt"] >= 3), e_p5, None),
        ("amt_yi", ">=5.0", m_p3, e_p5, None),
        ("amt_yi", ">=6.0", bf & df["p1_mkt1t_ge05"] & (df["amt_yi"] >= 6.0) & (df["sc_6pt"] >= 3), e_p5, None),
        ("amt_yi", ">=7.0", bf & df["p1_mkt1t_ge05"] & (df["amt_yi"] >= 7.0) & (df["sc_6pt"] >= 3), e_p5, None),
        ("sc_6pt", ">=2", bf & df["p1_mkt1t_ge05"] & df["p2_amt_ge5"] & (df["sc_6pt"] >= 2), e_p5, None),
        ("sc_6pt", ">=3", m_p3, e_p5, None),
        ("sc_6pt", ">=4", bf & df["p1_mkt1t_ge05"] & df["p2_amt_ge5"] & (df["sc_6pt"] >= 4), e_p5, None),
        ("d1_cut_thr", "-3.0%", m_p3, {**e_p5, "d1_cut_thr": -0.03}, None),
        ("d1_cut_thr", "-3.5%", m_p3, {**e_p5, "d1_cut_thr": -0.035}, None),
        ("d1_cut_thr", "-4.0%", m_p3, e_p5, None),
        ("d1_cut_thr", "-4.5%", m_p3, {**e_p5, "d1_cut_thr": -0.045}, None),
        ("d1_cut_thr", "-5.0%", m_p3, {**e_p5, "d1_cut_thr": -0.05}, None),
        ("base_h", "D3", m_p3, {**e_p5, "base_h": 3}, None),
        ("base_h", "D4", m_p3, e_p5, None),
        ("base_h", "D5", m_p3, {**e_p5, "base_h": 5}, None),
        ("open_filter", "NoCap", m_p3, e_p5, None),
        ("open_filter", "op>=-2%", m_p3 & (df["t1_open_ret"] >= -0.02), e_p5, None),
        ("open_filter", "op<=+10%", m_p3 & (df["t1_open_ret"] <= 0.10), e_p5, None),
    ]
    for dim, lbl, mask, ecfg, _ in specs:
        t = ev.simulate_df(df[mask], fwd_paths, ecfg, 0.003)
        for p_list, swf in [(pert_l5, None), (pert_l6b, sw_sym)]:
            ris = ev.eval_s1_and_ew(t, cal, c300, "2021-01-01", "2024-12-31", rank_col="rank_score", switch_fn=swf, same_stock_cooldown=4)
            rval = ev.eval_s1_and_ew(t, cal, c300, "2025-01-01", "2025-12-31", rank_col="rank_score", switch_fn=swf, same_stock_cooldown=4)
            rvlt = ev.eval_s1_and_ew(t, cal, c300, "2026-01-01", "2026-12-02", rank_col="rank_score", switch_fn=swf, same_stock_cooldown=4)
            rq4 = ev.eval_s1_and_ew(t, cal, c300, "2026-10-01", "2026-12-02", rank_col="rank_score", switch_fn=swf, same_stock_cooldown=4)
            rful = ev.eval_s1_and_ew(t, cal, c300, "2021-01-01", "2026-12-02", rank_col="rank_score", switch_fn=swf, same_stock_cooldown=4)
            # Survival criteria: beats CSI300 in IS & VAULT & FULL, and FULL > 1.5x, and beats Raw08 (0.11x) in all 3 periods!
            ok = (ris["s1"]["mult"] > 1.0) and (rvlt["s1"]["mult"] > 1.0) and (rful["s1"]["mult"] > 1.5) and (rval["s1"]["mult"] > 0.25)
            p_list.append({
                "dim": dim, "val": lbl,
                "is_mult": ris["s1"]["mult"], "val_mult": rval["s1"]["mult"], "val_ew4": rval["ew"]["slot4_mult"],
                "vault_mult": rvlt["s1"]["mult"], "q4_mult": rq4["s1"]["mult"],
                "full_mult": rful["s1"]["mult"], "full_mdd": rful["s1"]["mdd"], "full_ex3": rful["s1"]["ex3_mult"],
                "pass": ok,
            })
    # Also add SymDual switch threshold perturbations for L6b
    for sl_loss2, sl_rec1 in [(-2.5, 2.5), (-3.0, 3.0), (-3.5, 3.5), (-4.0, 4.0)]:
        swf_p = make_equity_switch("sym_dual", {"loss2": sl_loss2, "rec1": sl_rec1, "rec2": 1.0})
        t = ev.simulate_df(df[m_p3], fwd_paths, e_p5, 0.003)
        ris = ev.eval_s1_and_ew(t, cal, c300, "2021-01-01", "2024-12-31", rank_col="rank_score", switch_fn=swf_p, same_stock_cooldown=4)
        rval = ev.eval_s1_and_ew(t, cal, c300, "2025-01-01", "2025-12-31", rank_col="rank_score", switch_fn=swf_p, same_stock_cooldown=4)
        rvlt = ev.eval_s1_and_ew(t, cal, c300, "2026-01-01", "2026-12-02", rank_col="rank_score", switch_fn=swf_p, same_stock_cooldown=4)
        rq4 = ev.eval_s1_and_ew(t, cal, c300, "2026-10-01", "2026-12-02", rank_col="rank_score", switch_fn=swf_p, same_stock_cooldown=4)
        rful = ev.eval_s1_and_ew(t, cal, c300, "2021-01-01", "2026-12-02", rank_col="rank_score", switch_fn=swf_p, same_stock_cooldown=4)
        ok = (ris["s1"]["mult"] > 1.0) and (rvlt["s1"]["mult"] > 1.0) and (rful["s1"]["mult"] > 1.5) and (rval["s1"]["mult"] > 0.25)
        pert_l6b.append({
            "dim": "sym_sw_thr", "val": f"{sl_loss2}/{sl_rec1}",
            "is_mult": ris["s1"]["mult"], "val_mult": rval["s1"]["mult"], "val_ew4": rval["ew"]["slot4_mult"],
            "vault_mult": rvlt["s1"]["mult"], "q4_mult": rq4["s1"]["mult"],
            "full_mult": rful["s1"]["mult"], "full_mdd": rful["s1"]["mdd"], "full_ex3": rful["s1"]["ex3_mult"],
            "pass": ok,
        })

    n_p5 = sum(1 for x in pert_l5 if x["pass"])
    n_p6b = sum(1 for x in pert_l6b if x["pass"])
    print(f"  [L5 Perturbation]  {n_p5}/{len(pert_l5)} ({n_p5/len(pert_l5)*100:.1f}%) PASS")
    print(f"  [L6b Perturbation] {n_p6b}/{len(pert_l6b)} ({n_p6b/len(pert_l6b)*100:.1f}%) PASS")

    # 3. Raw OHLC & Raw LHB check on Top-5 Best & Top-5 Worst for L5 (which is superset of L6b!)
    t_l5_s1 = res_l5["_full_s1_trades"].copy()
    t_l6b_s1 = res_l6b["_full_s1_trades"].copy()
    assert (t_l5_s1["exit_date"] > t_l5_s1["buy_date"]).all()
    assert (t_l6b_s1["exit_date"] > t_l6b_s1["buy_date"]).all()

    raw_daily = pd.concat([
        pd.read_parquet(SIM / "data/cn_hk_price_db/a_daily.parquet", columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor"]),
        pd.read_parquet(SIM / "data/cn_hk_price_db/a_delisted_daily.parquet", columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor"]),
    ], ignore_index=True)
    raw_daily["c6"] = raw_daily["ticker"].astype(str).str[:6]
    raw_daily["dt"] = pd.to_datetime(raw_daily["date"]).dt.strftime("%Y-%m-%d")
    lb = pd.read_parquet(SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet", columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "EXPLANATION", "TRADE_ID"])
    ls = pd.read_parquet(SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet", columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET", "EXPLANATION", "TRADE_ID"])
    lhb_raw = pd.concat([lb, ls], ignore_index=True)
    lhb_raw["dt"] = lhb_raw["TRADE_DATE"].astype(str).str[:10]
    lhb_raw["c6"] = lhb_raw["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)

    def _verify_extremes(tdf_in: pd.DataFrame) -> list[dict[str, Any]]:
        s = tdf_in.sort_values("net_ret", ascending=False)
        exts = pd.concat([s.head(5), s.tail(5)])
        recs = []
        for idx_e, r in enumerate(exts.itertuples(index=False)):
            tag = f"BEST#{idx_e+1}" if idx_e < 5 else f"WORST#{idx_e-4}"
            rd_b = raw_daily[(raw_daily["c6"] == r.code6) & (raw_daily["dt"] == r.buy_date)].iloc[0]
            rd_x = raw_daily[(raw_daily["c6"] == r.code6) & (raw_daily["dt"] == r.exit_date)].iloc[0]
            px_in = float(rd_b["open"]) / float(rd_b["qfq_factor"])
            px_out = (float(rd_x["open"]) / float(rd_x["qfq_factor"])) if ("open" in str(r.exit_reason).lower()) else float(rd_x["adj_close"])
            chk = (px_out / px_in) * (1.0 - 0.003) - 1.0
            rl = lhb_raw[(lhb_raw["c6"] == r.code6) & (lhb_raw["dt"] == r.sig_date) & (lhb_raw["OPERATEDEPT_NAME"].str.contains("机构专用", na=False))]
            rl = rl.drop_duplicates(subset=["TRADE_ID", "OPERATEDEPT_NAME", "BUY", "SELL"])
            rl_1d = rl[~rl["EXPLANATION"].astype(str).str.contains("连续|三个交易日|3个交易日", na=False)]
            inst_raw = float(rl_1d.groupby("TRADE_ID")["NET"].sum().max() / 1e8) if not rl_1d.empty else 0.0
            assert abs(chk - float(r.net_ret)) < 5e-4
            assert abs(inst_raw - float(r.lhb_1d_inst_net_yi)) < 1e-3
            recs.append({
                "rank": tag, "code6": r.code6, "name": r.name, "sig_date": r.sig_date, "buy_date": r.buy_date,
                "exit_date": r.exit_date, "exit_reason": r.exit_reason,
                "net_ret_pct": round(float(r.net_ret) * 100.0, 2), "raw_verify_pct": round(chk * 100.0, 2),
                "inst_1d_yi": round(float(r.lhb_1d_inst_net_yi), 3), "raw_lhb_1d_yi": round(inst_raw, 3),
                "sub_name": r.best_sub_name, "sc_6pt": int(r.sc_6pt),
            })
        return recs

    ext_l5 = _verify_extremes(t_l5_s1)
    ext_l6b = _verify_extremes(t_l6b_s1)

    # 4. Complementarity on L5 & L6b vs 独立五板 (2021Q1..2026Q4 & 2025-2026 Monthly & 2026 DualCore)
    dr_l5 = res_l5["_full_s1_dr"]
    dr_l6b = res_l6b["_full_s1_dr"]
    fb_sz_sw = eval_five_board_curves(fb_df, cal, c300, "SZ_avoid_sw")["dr"]
    fb_all10_avoid = eval_five_board_curves(fb_df, cal, c300, "All10_avoid")["dr"]
    fb_all10_raw = eval_five_board_curves(fb_df, cal, c300, "All10_raw")["dr"]

    dr_dual_l5_sz = 0.5 * dr_l5 + 0.5 * fb_sz_sw
    dr_dual_l6b_sz = 0.5 * dr_l6b + 0.5 * fb_sz_sw
    dr_dual_l6b_10 = 0.5 * dr_l6b + 0.5 * fb_all10_avoid
    dr_dual_l6b_dyn = np.where((np.abs(dr_l6b) > 1e-12) & (np.abs(fb_sz_sw) > 1e-12), 0.5 * dr_l6b + 0.5 * fb_sz_sw, dr_l6b + fb_sz_sw)

    print("\n=== [COMPLEMENTARITY: L5 / L6b vs 独立五板 (2026 VAULT & 2025-2026)] ===")
    comp_all = {}
    for cnm, cdr in [
        ("20cm_L5 (Unswitched)", dr_l5),
        ("20cm_L6b (SymDualEQ)", dr_l6b),
        ("5Board_SZ_Avoid_SW", fb_sz_sw),
        ("5Board_All10_Avoid", fb_all10_avoid),
        ("DualCore_50_50 (L5 + 5B_SZ_SW)", dr_dual_l5_sz),
        ("DualCore_50_50 (L6b + 5B_SZ_SW)", dr_dual_l6b_sz),
        ("DualCore_50_50 (L6b + 5B_All10)", dr_dual_l6b_10),
        ("DualCore_Idle100 (L6b + 5B_SZ_SW)", dr_dual_l6b_dyn),
    ]:
        comp_all[cnm] = {wnm: curve_stats(cdr, cal, c300, lo, hi) for wnm, lo, hi in WINDOWS}
        w = comp_all[cnm]
        print(f"  {cnm:34s} | IS={w['IS']['mult']:5.2f}x(mdd={w['IS']['mdd']:4.1f}%) | VAL={w['VAL']['mult']:4.2f}x(mdd={w['VAL']['mdd']:4.1f}%) | VAULT={w['VAULT']['mult']:5.2f}x(mdd={w['VAULT']['mdd']:4.1f}%) | Q4={w['2026Q4']['mult']:4.2f}x | FULL={w['FULL']['mult']:5.2f}x")

    cal_s = pd.Series(cal)
    q_labels = sorted((cal_s.str[:4] + "Q" + (((cal_s.str[5:7].astype(int) - 1) // 3) + 1).astype(str)).unique().tolist())
    q_rows = []
    for ql in q_labels:
        yr, q = int(ql[:4]), int(ql[-1])
        lo, hi = f"{yr}-{(q-1)*3+1:02d}-01", f"{yr}-{q*3:02d}-31"
        q_rows.append({
            "quarter": ql,
            "l5": curve_stats(dr_l5, cal, c300, lo, hi)["ret_pct"],
            "l6b": curve_stats(dr_l6b, cal, c300, lo, hi)["ret_pct"],
            "fb_sz_sw": curve_stats(fb_sz_sw, cal, c300, lo, hi)["ret_pct"],
            "fb_10_avoid": curve_stats(fb_all10_avoid, cal, c300, lo, hi)["ret_pct"],
            "dual50_l6b_sz": curve_stats(dr_dual_l6b_sz, cal, c300, lo, hi)["ret_pct"],
            "csi300": curve_stats(c300, cal, c300, lo, hi)["ret_pct"],
        })
    q_df = pd.DataFrame(q_rows)
    m_labels = sorted({d[:7] for d in cal if d >= "2025-01-01"})
    m_rows = []
    for ym in m_labels:
        lo, hi = f"{ym}-01", f"{ym}-31"
        m_rows.append({
            "ym": ym,
            "l5": curve_stats(dr_l5, cal, c300, lo, hi)["ret_pct"],
            "l6b": curve_stats(dr_l6b, cal, c300, lo, hi)["ret_pct"],
            "fb_sz_sw": curve_stats(fb_sz_sw, cal, c300, lo, hi)["ret_pct"],
            "fb_10_avoid": curve_stats(fb_all10_avoid, cal, c300, lo, hi)["ret_pct"],
            "dual50_l6b_sz": curve_stats(dr_dual_l6b_sz, cal, c300, lo, hi)["ret_pct"],
            "csi300": curve_stats(c300, cal, c300, lo, hi)["ret_pct"],
        })
    m_df = pd.DataFrame(m_rows)

    print("\n=== [2025-2026 MONTHLY COMPLEMENTARITY TABLE] ===")
    print(m_df.to_string(index=False))

    q_corr_l5 = float(stats.pearsonr(q_df["l5"], q_df["fb_sz_sw"])[0])
    q_corr_l6b = float(stats.pearsonr(q_df["l6b"], q_df["fb_sz_sw"])[0])
    m_corr_l5 = float(stats.pearsonr(m_df["l5"], m_df["fb_sz_sw"])[0])
    m_corr_l6b = float(stats.pearsonr(m_df["l6b"], m_df["fb_sz_sw"])[0])
    m_corr_l6b_10 = float(stats.pearsonr(m_df["l6b"], m_df["fb_10_avoid"])[0])
    print(f"  Quarterly Corr: L5 vs 5B_SZ_SW={q_corr_l5:+.3f}, L6b vs 5B_SZ_SW={q_corr_l6b:+.3f}")
    print(f"  25-26 Monthly Corr: L5 vs 5B_SZ_SW={m_corr_l5:+.3f}, L6b vs 5B_SZ_SW={m_corr_l6b:+.3f}, L6b vs 5B_All10={m_corr_l6b_10:+.3f}")

    # Save primary trades_best.csv (L5 with sym_switch flag column so both L5 and L6b trades are crystal clear!)
    kept_l6b_keys = set(zip(t_l6b_s1["sig_date"], t_l6b_s1["code6"]))
    t_best = t_l5_s1.drop(columns=["segs"]).copy()
    t_best["in_sym_dual_switch"] = [((sd, c6) in kept_l6b_keys) for sd, c6 in zip(t_best["sig_date"], t_best["code6"])]
    t_best.to_csv(OUT_DIR / "trades_best.csv", index=False)
    t_l6b_s1.drop(columns=["segs"]).to_csv(CACHE_DIR / "trades_L6b_s1.csv", index=False)
    q_df.to_csv(CACHE_DIR / "complementarity_quarterly.csv", index=False)
    m_df.to_csv(CACHE_DIR / "complementarity_monthly_2025_2026.csv", index=False)

    # Build final clean summary dict
    final_json = {
        "meta": prev["meta"],
        "scorecard_6pt": {
            "base_gates": [
                "20cm (300/301/688/689), non-ST, listed_days>=10, is_zt==1, non-yizi T+1 open, no zdjk/halt/reg_risk_10d",
                "P1: LHB 1-day board inst_net >= 0.5yi AND market-volume-normalized inst_1d_mkt1t_norm >= 0.50",
                "P2: T0 turnover amt_yi >= 5.0yi (both CYB and KCB)",
                "P3: Core subtheme unbroken (best_sub_brk == 0) AND sc_6pt >= 3",
            ],
            "sc_6pt_items": [
                "1. inst_1d_mkt1t_norm >= 0.70 (+1)",
                "2. lhb_1d_n_inst_neg == 0 (+1, zero inst sell seats)",
                "3. ret_20d <= 0.50 (+1, non-overextended)",
                "4. Table2 DimA: sub_rk_spread_2d >= 0.50 (+1)",
                "5. Table2 DimC: sub_rk_rot_vel >= 0.50 AND sub_ext_zt_amt_share <= 0.08 (+1)",
                "6. Table2 DimB+D: dual_t4 >= 50.0 with best_sub_brk == 0 (+1)",
            ],
            "p4_rank_score": "sc_6pt*10 + sub_rk_spread_2d*4 + sub_rk_rot_vel*3 - sub_ext_zt_amt_share*20 + clip(inst_1d_mkt1t_norm,0,3)*1.5",
            "p5_exit_tree": "If D1_close/D1_open - 1 <= -4.0%, cut at D2 open (dt/yizi-dt deferred); else sell D4 close unless sealed 20cm ZT (extend up to D8 first non-ZT close, dt deferred)",
            "p6_switch_l6b": "SymDualEQ causal switch: OFF if last 3 settled >=2 losses & mean<0 OR last 2 consecutive <-3%; ON if paper settled >+3% OR last 2 paper mean >+1%",
        },
        "ablation": prev["ablation"],
        "yearly_comparison": prev["yearly_comparison"],
        "truncation_proof_multi": trunc_checks,
        "perturbation_l5": {"grid": pert_l5, "pass_count": n_p5, "total": len(pert_l5), "pass_rate_pct": round(n_p5 / len(pert_l5) * 100.0, 1)},
        "perturbation_l6b": {"grid": pert_l6b, "pass_count": n_p6b, "total": len(pert_l6b), "pass_rate_pct": round(n_p6b / len(pert_l6b) * 100.0, 1)},
        "perturbation_l6_ew20ma60": prev["perturbation"],
        "top5_extremes_l5": ext_l5,
        "top5_extremes_l6b": ext_l6b,
        "complementarity": {
            "curves": comp_all,
            "quarterly_corr_l5_5bsz": round(q_corr_l5, 4),
            "quarterly_corr_l6b_5bsz": round(q_corr_l6b, 4),
            "monthly_25_26_corr_l5_5bsz": round(m_corr_l5, 4),
            "monthly_25_26_corr_l6b_5bsz": round(m_corr_l6b, 4),
            "monthly_25_26_corr_l6b_5b10": round(m_corr_l6b_10, 4),
            "quarterly_table": q_rows,
            "monthly_25_26_table": m_rows,
        },
        "v25_integration": prev["v25_integration"],
    }
    (CACHE_DIR / "step3_final_results.json").write_text(json.dumps(final_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 3b COMPLETE in {time.time() - t0:.2f}s]")


if __name__ == "__main__":
    main()
