#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1b_is_microstructure.py
Strictly IS-only (2021-11-16 .. 2024-12-31, T_is=760) microstructure & V23.0 trade anatomy:
  - Never touches OOS (2025-2026) during exploration/calibration!
  - Examines exogenous features (volume contraction, bench_vol_20d, limit-up ecosystem, non-bear MA60)
    on V23.0 winning trades vs losing/flat trades vs empty spells vs V3.2 Mode B returns.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_short_slump_regime_switch_20261202"
ADAPT_CACHE = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"
COMP_PARQ = SIM / "backtests_astock/v22_cross_v3_fusion_20261201/data/daily_v22_v3_complement.parquet"
NF_FULL = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
BD_FULL = Path("/tmp/v3_refine_bundle_full")

sys.path.insert(0, str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"))
import _v32_sim_engine as vs  # noqa: E402


def main() -> None:
    cb = pd.read_parquet(ADAPT_CACHE / "cal_benchmarks.parquet")
    cb["d"] = cb["date"].astype(str).str[:10]
    cal = cb["d"].tolist()
    T = len(cal)
    is_end_i = sum(1 for d in cal if d <= "2024-12-31")
    cal_is = cal[:is_end_i]

    dr_v23 = np.load(ADAPT_CACHE / "dr_v23.npy")[:is_end_i]
    tr_v23 = pd.read_parquet(ADAPT_CACHE / "v23_trades.parquet")
    tr_is = tr_v23[tr_v23["buy_date"] <= "2024-12-31"].copy()
    meta = json.loads((ADAPT_CACHE / "meta.json").read_text(encoding="utf-8"))
    dc = pd.read_parquet(COMP_PARQ)
    dc["d"] = dc["date"].astype(str).str[:10]
    dc_is = dc.iloc[:is_end_i].copy().reset_index(drop=True)

    # Load V3.2 Mode B daily returns on IS
    ctx = vs.load_v32_context(NF_FULL, BD_FULL, cutoff_str="2024-12-31") if False else vs.load_v32_context(NF_FULL, BD_FULL)
    v3_dates = [str(d) for d in ctx["env"].dates]
    v3_d2t = {d: i for i, d in enumerate(v3_dates)}
    idx_is = np.array([v3_d2t[d] for d in cal_is], dtype=np.int32)

    v3_streams = {}
    for nm, spec in [("V32_B", vs.V32_SPEC), ("S1_B", {"S1": vs.V32_SPEC["S1"]}),
                     ("S2_B", {"S2": vs.V32_SPEC["S2"]}), ("S3_B", {"S3": vs.V32_SPEC["S3"]}),
                     ("S4_B", {"S4": vs.V32_SPEC["S4"]})]:
        r_v3, _ = vs.sim_v32(ctx, strat_spec=spec, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", swap_fams=(), s5a_mode="skip")
        s = r_v3["daily_ret"][idx_is].copy()
        s[0] = 0.0
        v3_streams[nm] = s
    del ctx
    gc.collect()

    # Build strict T-1 feature DataFrame on IS
    feat = pd.DataFrame({"d": cal_is})
    for col in [
        "total_amount_yi", "amount_pct_250d", "amount_ratio_20d", "bench_vol_20d",
        "zt_cnt", "dt_cnt", "touched_zt_cnt", "broken_zt_cnt", "broken_rate",
        "max_zt_streak", "b3plus_cnt", "n_b4p", "up_ratio", "ew_cc_ret",
        "csi300_close", "csi300_ma60", "chinext_close", "cyb_ma60", "csi1000_close", "c1000_ma60",
        "bench_ret_20d", "bench_ret_60d", "bench_dd_60d",
        "large10_cc_ret", "micro30_cc_ret",
    ]:
        s = dc_is[col].astype(float)
        feat[f"{col}_prev"] = s.shift(1)
        feat[f"{col}_5m_prev"] = s.rolling(5, min_periods=1).mean().shift(1)
        feat[f"{col}_10m_prev"] = s.rolling(10, min_periods=1).mean().shift(1)
        feat[f"{col}_20m_prev"] = s.rolling(20, min_periods=1).mean().shift(1)

    feat["max_streak_5max_prev"] = dc_is["max_zt_streak"].rolling(5, min_periods=1).max().shift(1)
    feat["max_streak_10max_prev"] = dc_is["max_zt_streak"].rolling(10, min_periods=1).max().shift(1)
    feat["c3_above_ma60_prev"] = (dc_is["csi300_close"] >= dc_is["csi300_ma60"]).shift(1).fillna(False)
    feat["cyb_above_ma60_prev"] = (dc_is["chinext_close"] >= dc_is["cyb_ma60"]).shift(1).fillna(False)
    feat["c1k_above_ma60_prev"] = (dc_is["csi1000_close"] >= dc_is["c1000_ma60"]).shift(1).fillna(False)
    feat["any_above_ma60_prev"] = feat["c3_above_ma60_prev"] | feat["cyb_above_ma60_prev"] | feat["c1k_above_ma60_prev"]
    feat["c3_r20_prev"] = (dc_is["csi300_close"] / dc_is["csi300_close"].shift(20) - 1.0).shift(1)
    feat["c3_r60_prev"] = (dc_is["csi300_close"] / dc_is["csi300_close"].shift(60) - 1.0).shift(1)

    nav23 = np.cumprod(1.0 + dr_v23)
    feat["v23_r10_prev"] = (pd.Series(nav23) / pd.Series(nav23).shift(10) - 1.0).shift(1)
    feat["v23_r15_prev"] = (pd.Series(nav23) / pd.Series(nav23).shift(15) - 1.0).shift(1)
    feat["v23_r20_prev"] = (pd.Series(nav23) / pd.Series(nav23).shift(20) - 1.0).shift(1)
    feat["v23_r30_prev"] = (pd.Series(nav23) / pd.Series(nav23).shift(30) - 1.0).shift(1)
    feat["v23_dd20_prev"] = (pd.Series(nav23) / pd.Series(nav23).rolling(20, min_periods=1).max() - 1.0).shift(1)

    v23_busy = np.zeros(is_end_i, dtype=bool)
    for r in tr_is.itertuples(index=False):
        v23_busy[int(r.bi) : min(int(r.ei) + 1, is_end_i)] = True
    intra_set = set(meta["intra_pot_dates"])
    waits_set = set(meta["v23_waits_dates"])
    c_strict = (~v23_busy) & (~np.array([d in intra_set for d in cal_is])) & (~np.array([d in waits_set for d in cal_is]))

    feat["dr_v23"] = dr_v23
    feat["dr_v32b"] = v3_streams["V32_B"]
    feat["dr_s2b"] = v3_streams["S2_B"]
    feat["dr_s3b"] = v3_streams["S3_B"]
    feat["dr_s4b"] = v3_streams["S4_B"]
    feat["dr_s1b"] = v3_streams["S1_B"]
    feat["v23_busy"] = v23_busy
    feat["c_strict"] = c_strict

    # 1) Compare feature medians/means on:
    #    - V23 winning days vs V23 losing days vs V23 empty days vs V32_B > 0 days
    print("=== [Step 1b IS] Feature Profile (T-1 known) by V23 State (IS 2021-11..2024-12, N=760) ===", flush=True)
    cols_show = [
        "total_amount_yi_5m_prev", "amount_pct_250d_5m_prev", "amount_ratio_20d_5m_prev",
        "bench_vol_20d_prev", "zt_cnt_5m_prev", "dt_cnt_5m_prev",
        "max_zt_streak_5m_prev", "b3plus_cnt_5m_prev", "n_b4p_5m_prev", "broken_rate_5m_prev",
        "c3_above_ma60_prev", "c3_r20_prev", "v23_r20_prev",
    ]
    g_masks = {
        "ALL_IS": np.ones(is_end_i, dtype=bool),
        "V23_BUSY": v23_busy,
        "V23_C_STRICT_EMPTY": c_strict,
        "V23_R20_PREV_LE0": feat["v23_r20_prev"].fillna(99).to_numpy() <= 0.0,
        "V23_BIG_WIN_DAY(dr>5%)": dr_v23 > 0.05,
        "V23_LOSS_DAY(dr<-2%)": dr_v23 < -0.02,
        "V32B_BEAT_V23_IN_NONBEAR": (v3_streams["V32_B"] > dr_v23) & feat["any_above_ma60_prev"].to_numpy(),
    }
    prof_rows = []
    for gnm, gm in g_masks.items():
        row = {"group": gnm, "n_days": int(gm.sum()),
               "v23_ann_bp": round(float(dr_v23[gm].mean() * 1e4), 1),
               "v32b_ann_bp": round(float(v3_streams["V32_B"][gm].mean() * 1e4), 1)}
        for c in cols_show:
            row[c] = round(float(feat.loc[gm, c].mean()), 2)
        prof_rows.append(row)
    prof_df = pd.DataFrame(prof_rows)
    print(prof_df.to_string(index=False))

    # 2) Single-feature quintile/threshold scan on IS: where does V32_B > V23 (or V32_B > 0 in empty/slump)?
    print("\n=== [Step 1b IS] Single-Feature Regime Scan on IS (Daily Mean bps: V23 vs V32_B vs S2/S3/S4) ===", flush=True)
    valid = feat.iloc[60:].copy()  # after warmup
    scan_defs = [
        ("AMT_5m<9500", valid["total_amount_yi_5m_prev"] < 9500),
        ("AMT_5m<8500", valid["total_amount_yi_5m_prev"] < 8500),
        ("AMT_5m<7500", valid["total_amount_yi_5m_prev"] < 7500),
        ("AMT_PCT250_5m<0.30", valid["amount_pct_250d_5m_prev"] < 0.30),
        ("AMT_PCT250_5m<0.20", valid["amount_pct_250d_5m_prev"] < 0.20),
        ("VOL20<0.15", valid["bench_vol_20d_prev"] < 0.15),
        ("VOL20<0.13", valid["bench_vol_20d_prev"] < 0.13),
        ("VOL20<0.12", valid["bench_vol_20d_prev"] < 0.12),
        ("ZT5m<45", valid["zt_cnt_5m_prev"] < 45),
        ("ZT5m<35", valid["zt_cnt_5m_prev"] < 35),
        ("STRK_5max<=4", valid["max_streak_5max_prev"] <= 4),
        ("STRK_5m<=4.0", valid["max_zt_streak_5m_prev"] <= 4.0),
        ("B4P_5m<=1.5", valid["n_b4p_5m_prev"] <= 1.5),
        ("B3P_5m<=5.0", valid["b3plus_cnt_5m_prev"] <= 5.0),
        ("BRK_5m>=0.36", valid["broken_rate_5m_prev"] >= 0.36),
        ("DT_5m<=10", valid["dt_cnt_5m_prev"] <= 10.0),
        ("NONBEAR_C3_MA60", valid["c3_above_ma60_prev"]),
        ("NONBEAR_ANY_MA60", valid["any_above_ma60_prev"]),
        ("LOWVOL14+AMT<9000+NONBEAR", (valid["bench_vol_20d_prev"] < 0.14) & (valid["total_amount_yi_5m_prev"] < 9000) & valid["any_above_ma60_prev"]),
        ("LOWVOL14+STRK5m<=4.5+NONBEAR", (valid["bench_vol_20d_prev"] < 0.14) & (valid["max_zt_streak_5m_prev"] <= 4.5) & valid["any_above_ma60_prev"]),
        ("LOWVOL14+ZT5m<45+NONBEAR", (valid["bench_vol_20d_prev"] < 0.14) & (valid["zt_cnt_5m_prev"] < 45) & valid["any_above_ma60_prev"]),
        ("AMT<9000+B4P5m<=1.5+NONBEAR", (valid["total_amount_yi_5m_prev"] < 9000) & (valid["n_b4p_5m_prev"] <= 1.5) & valid["any_above_ma60_prev"]),
        ("V23_R20<=0+NONBEAR_ANY", (valid["v23_r20_prev"] <= 0.0) & valid["any_above_ma60_prev"]),
        ("V23_R20<=0+NONBEAR_C3", (valid["v23_r20_prev"] <= 0.0) & valid["c3_above_ma60_prev"]),
    ]
    scan_rows = []
    for snm, sm in scan_defs:
        m = sm.fillna(False).to_numpy(bool)
        nd = int(m.sum())
        if nd == 0:
            continue
        # Also check on C_STRICT empty days inside this regime!
        me = m & valid["c_strict"].to_numpy(bool)
        nde = int(me.sum())
        scan_rows.append({
            "cond": snm, "days": nd,
            "v23_mult": round(float(np.prod(1 + valid["dr_v23"].to_numpy()[m])), 3),
            "v32b_mult": round(float(np.prod(1 + valid["dr_v32b"].to_numpy()[m])), 3),
            "s2b_mult": round(float(np.prod(1 + valid["dr_s2b"].to_numpy()[m])), 3),
            "s3b_mult": round(float(np.prod(1 + valid["dr_s3b"].to_numpy()[m])), 3),
            "s4b_mult": round(float(np.prod(1 + valid["dr_s4b"].to_numpy()[m])), 3),
            "v23_bp_d": round(float(valid["dr_v23"].to_numpy()[m].mean() * 1e4), 1),
            "v32b_bp_d": round(float(valid["dr_v32b"].to_numpy()[m].mean() * 1e4), 1),
            "empty_days": nde,
            "empty_v32b_mult": round(float(np.prod(1 + valid["dr_v32b"].to_numpy()[me])), 3) if nde else 1.0,
            "empty_v32b_bp_d": round(float(valid["dr_v32b"].to_numpy()[me].mean() * 1e4), 1) if nde else 0.0,
        })
    sdf = pd.DataFrame(scan_rows)
    print(sdf.to_string(index=False))

    # 3) On V23 IS trades: check buy-day T-1 features vs trade net_ret!
    tr_feat_rows = []
    for r in tr_is.itertuples(index=False):
        bi = int(r.bi)
        if bi < 20:
            continue
        row = feat.iloc[bi]
        tr_feat_rows.append({
            "tid": int(r.tid), "strategy": str(r.strategy), "buy_date": str(r.buy_date),
            "net_ret_pct": round(float(r.net_ret) * 100.0, 2),
            "amt_5m": round(float(row["total_amount_yi_5m_prev"]), 0),
            "vol20": round(float(row["bench_vol_20d_prev"]), 3),
            "zt_5m": round(float(row["zt_cnt_5m_prev"]), 1),
            "b4p_5m": round(float(row["n_b4p_5m_prev"]), 2),
            "strk_5m": round(float(row["max_zt_streak_5m_prev"]), 2),
            "c3_ma60": bool(row["c3_above_ma60_prev"]),
            "any_ma60": bool(row["any_above_ma60_prev"]),
            "v23_r20": round(float(row["v23_r20_prev"]) * 100.0, 1) if pd.notna(row["v23_r20_prev"]) else np.nan,
        })
    tfd = pd.DataFrame(tr_feat_rows)
    print("\n=== [Step 1b IS] V23 Trades in Low-Vol/Low-Amt/Low-Streak vs Normal (IS) ===", flush=True)
    for label, q in [
        ("ALL_IS_TRADES(bi>=20)", tfd["tid"] >= 0),
        ("AMT_5m<9500", tfd["amt_5m"] < 9500),
        ("VOL20<0.14", tfd["vol20"] < 0.14),
        ("VOL20<0.14 & AMT<9500", (tfd["vol20"] < 0.14) & (tfd["amt_5m"] < 9500)),
        ("VOL20<0.14 & ANY_MA60", (tfd["vol20"] < 0.14) & tfd["any_ma60"]),
        ("STRK_5m<=4.5", tfd["strk_5m"] <= 4.5),
        ("ZT_5m<45 & ANY_MA60", (tfd["zt_5m"] < 45) & tfd["any_ma60"]),
        ("V23_R20<=0 & ANY_MA60", (tfd["v23_r20"] <= 0) & tfd["any_ma60"]),
        ("V23_R20<=0 & C3_MA60", (tfd["v23_r20"] <= 0) & tfd["c3_ma60"]),
    ]:
        sub = tfd[q]
        if len(sub) == 0:
            continue
        wr = (sub["net_ret_pct"] > 0).mean() * 100.0
        comp = (np.prod(1.0 + sub["net_ret_pct"].to_numpy() / 100.0) - 1.0) * 100.0
        print(f"  {label:28s}: n={len(sub):3d} | wr={wr:5.1f}% | mean={sub['net_ret_pct'].mean():+6.2f}% | med={sub['net_ret_pct'].median():+6.2f}% | comp={comp:+8.1f}%")


if __name__ == "__main__":
    main()
