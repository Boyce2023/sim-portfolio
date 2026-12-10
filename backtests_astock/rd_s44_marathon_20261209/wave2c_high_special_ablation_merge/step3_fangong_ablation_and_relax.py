#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_fangong_ablation_and_relax.py — s_fangong factor ablation, T0_TAPE/M4 relaxation & scored_signals_10y check."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w2c_lib as w2c  # noqa: E402
import _wave1c_lib as w1c  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402


def score_m4_components(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute M4_PureTape_Integer sub-pillars exactly matching fast_fangong_today.py."""
    d = df.copy()
    dd60 = d["dd60_pre"].to_numpy(float)
    r1 = d["r1_t0"].to_numpy(float)
    upsh = d["upper_shadow_t0"].to_numpy(float)
    gap = d["gap_t1"].to_numpy(float)
    bias5 = d["bias_ma5_pre"].to_numpy(float)
    r1m1 = d["r1_tminus1"].to_numpy(float)
    dd20 = d["dd20_pre"].to_numpy(float)
    amtr20 = d["amt_ratio20_t0"].to_numpy(float)
    in_rk = d["in_sw2_ret_rank_t0"].to_numpy(float)
    sw_br = d["sw2_breadth_t0"].to_numpy(float)
    lfmv = d["log_fmv"].to_numpy(float)
    is_zt = d["is_zt_t0"].fillna(0).to_numpy(float) > 0.5

    d["c_p1_washout"] = (
        np.where(bias5 <= -0.08, 4, np.where(bias5 <= -0.04, 2, np.where(bias5 > 0.01, -2, 0)))
        + np.where(r1m1 <= -0.03, 2, np.where(r1m1 > 0.03, -2, 0))
        + np.where(dd20 <= -0.25, 2, 0)
    )
    r1_pts = np.clip(np.floor(r1 * 100.0) - 5.0, 0.0, 15.0)
    d["c_p2_thrust"] = (
        r1_pts
        + np.where(is_zt, 3, 0)
        + np.where(upsh <= 0.05, 3, np.where(upsh <= 0.12, 1, np.where(upsh >= 0.18, -3, 0)))
        + np.where((amtr20 >= 1.2) & (amtr20 <= 4.5), 2, np.where(amtr20 < 0.8, -1, 0))
    )
    d["c_p3_sector"] = (
        np.where(in_rk >= 0.90, 3, np.where(in_rk >= 0.75, 1, np.where(in_rk < 0.40, -2, 0)))
        + np.where(sw_br >= 0.45, 2, 0)
    )
    d["c_p6_gap_fmv"] = (
        np.where((gap >= -0.025) & (gap <= 0.035), 3, np.where(gap >= 0.05, -2, 0))
        + np.where(lfmv <= 4.3, 2, np.where(lfmv >= 5.5, -2, 0))
    )
    d["c_gate_strict"] = (dd60 <= -0.20) & (r1 >= 0.05) & (upsh < 0.25) & (gap >= -0.03) & (gap < 0.06) & d["buyable_t1"].fillna(False).astype(bool)
    d["c_m4_base"] = 60.0 + d["c_p1_washout"] + d["c_p2_thrust"] + d["c_p3_sector"] + d["c_p6_gap_fmv"] + np.where(d["c_gate_strict"], 0.0, -30.0)
    d["c_tie"] = 0.001 * np.clip(amtr20, 0.0, 10.0)
    return d


def eval_top3_waves(df: pd.DataFrame, score_col: str, mask_col: str | None, tag: str, pool_nm: str, fee_extra: float = 0.0050) -> list[dict[str, Any]]:
    """Evaluate Top-3 equal-weight basket (deducting extra 50bps over 30bps ret_h5 -> 80bps total) across IS & OOS."""
    sub = df[df[mask_col]].copy() if mask_col else df.copy()
    sub = sub[sub["buyable_t1"].fillna(False).astype(bool) & sub["ret_h5"].notna()].copy()
    if sub.empty:
        return []
    sub = sub.sort_values(["t0_date", score_col, "c_tie", "ticker"], ascending=[True, False, False, True], kind="mergesort")
    top3 = sub.groupby("t0_date", sort=True).head(3).copy()
    # ret_h5 in fangong_master_pit already deducted 30bps round-trip; deduct 50bps extra for 80bps
    top3["r80"] = top3["ret_h5"] - fee_extra
    waves = top3.groupby("t0_date", as_index=False).agg(
        buy_date=("buy_date", "first"), r80=("r80", "mean"), r30=("ret_h5", "mean"),
        im4=("im_4x_h5", "first"), idx1=("idx_1x_h5", "first"), k=("code6", "count"),
    ).sort_values("t0_date")
    rows = []
    for wn, lo, hi in [("IS_21_24", "2021-01-01", "2024-12-31"), ("OOS_25_26", "2025-01-01", "2026-12-08"), ("ALL_5Y", "2021-01-01", "2026-12-08")]:
        w = waves[(waves["buy_date"] >= lo) & (waves["buy_date"] <= hi)]
        if w.empty:
            continue
        r = w["r80"].to_numpy(float)
        ex3 = float(np.prod(1.0 + np.sort(r)[:-3])) if len(r) > 3 else 1.0
        rows.append({
            "pool": pool_nm, "scheme": tag, "window": wn, "waves": int(len(w)),
            "wr80%": round(float((r > 0).mean() * 100), 1), "avg80%": round(float(r.mean() * 100), 2),
            "avg30%": round(float(w["r30"].mean() * 100), 2),
            "nav80_x": round(float(np.prod(1.0 + r)), 3),
            "nav30_x": round(float(np.prod(1.0 + w["r30"].to_numpy(float))), 3),
            "ex3_80x": round(ex3, 3),
            "ex_idx_pp": round(float((np.prod(1.0 + r) - np.prod(1.0 + w["idx1"].fillna(0).to_numpy(float))) * 100), 1),
        })
    return rows


def scan_t0_tape_relax_5y() -> pd.DataFrame:
    """Scan T0_TAPE trigger relaxations & M4 gate relaxations directly on 2021-2026 PIT daily bars."""
    idx_j = json.loads((w2c.SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json").read_text())
    def _idx_s(k: str) -> pd.Series:
        raw = idx_j.get(k, {})
        if isinstance(raw, dict):
            return pd.Series({str(d)[:10]: float(v["close"] if isinstance(v, dict) else v) for d, v in raw.items()}).sort_index()
        return pd.Series({str(r[0])[:10]: float(r[2] if len(r) > 2 else r[1]) for r in raw}).sort_index()

    s_c3, s_cy, s_ck = _idx_s("sh000300"), _idx_s("sz399006"), _idx_s("sh000852")
    cols = [
        "date", "code6", "name", "is_st", "listed_days", "open", "high", "low", "close",
        "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi", "amt_20d_mean", "float_mv_yi", "dd_from_20d_high", "is_zt", "is_yizi", "is_dt",
    ]
    sfc = pd.read_parquet(w2c.SFC_PQ, columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"]).reset_index(drop=True)

    # Daily market breadth & equal-weight return (exclude BJ)
    act = (~sfc["is_st"].astype(bool)) & (sfc["amt_yi"] > 0) & sfc["code6"].str[:2].isin(["60", "00", "30", "68"]) & sfc["ret"].between(-0.35, 0.35)
    mkt = sfc.loc[act].groupby("date", sort=True).agg(ew_ret=("ret", "mean"), up_ratio=("ret", lambda x: float((x > 0).mean()))).sort_index()
    mkt["ew_lvl"] = (1.0 + mkt["ew_ret"]).cumprod()
    mkt["ew_dd60"] = mkt["ew_lvl"] / mkt["ew_lvl"].rolling(60, min_periods=10).max() - 1.0
    mkt["pre_ew_dd60"] = mkt["ew_dd60"].shift(1).rolling(3, min_periods=1).min()
    for pfx, ser in [("c3", s_c3), ("cy", s_cy), ("ck", s_ck)]:
        c = mkt.index.map(ser).to_numpy(float)
        r = np.concatenate([[np.nan], c[1:] / c[:-1] - 1.0])
        mkt[f"{pfx}_ret"] = r
        s_ser = pd.Series(c, index=mkt.index)
        dd = s_ser / s_ser.rolling(60, min_periods=10).max() - 1.0
        mkt[f"pre_{pfx}_dd60"] = dd.shift(1).rolling(3, min_periods=1).min()

    # Precompute 20cm candidate features + D+5 deferred exit (80bps)
    c20 = sfc[sfc["code6"].str[:3].isin(["300", "301", "688", "689"])].copy()
    g = c20.groupby("code6", sort=False)
    c20["prev_ac"] = g["adj_close"].shift(1)
    c20["r1_m1"] = g["ret"].shift(1)
    c20["hi60_pre"] = g["high"].shift(1).groupby(c20["code6"], sort=False).rolling(60, min_periods=20).max().to_numpy(float) / np.clip(g["qfq_factor"].shift(1).to_numpy(float), 1e-6, None)
    c20["ac_pre"] = g["adj_close"].shift(1)
    c20["dd60_pre"] = c20["ac_pre"] / c20["hi60_pre"].clip(lower=1e-6) - 1.0
    c20["ma5_pre"] = g["adj_close"].shift(1).groupby(c20["code6"], sort=False).rolling(5, min_periods=3).mean().to_numpy(float)
    c20["bias5_pre"] = c20["ac_pre"] / c20["ma5_pre"].clip(lower=1e-6) - 1.0
    c20["amt20_pre"] = g["amt_yi"].shift(1).groupby(c20["code6"], sort=False).rolling(20, min_periods=10).mean().to_numpy(float)
    c20["amtr20"] = c20["amt_yi"] / c20["amt20_pre"].clip(lower=1e-6)
    c20["upsh"] = (c20["high"] - np.maximum(c20["open"], c20["close"])) / (c20["high"] - c20["low"]).clip(lower=1e-6)

    # T+1 entry & T+5 exit (defer limit-down)
    c20["buy_date"] = g["date"].shift(-1)
    c20["gap_t1"] = g["open_ret"].shift(-1)
    c20["t1_yizi"] = g["is_yizi"].shift(-1).fillna(False).astype(bool)
    c20["t1_st"] = g["is_st"].shift(-1).fillna(False).astype(bool)
    c20["t1_ao"] = g["open"].shift(-1) / g["qfq_factor"].shift(-1).replace(0, np.nan)
    c20["t5_ac"] = g["adj_close"].shift(-5)
    c20["t5_dt"] = g["is_dt"].shift(-5).fillna(False).astype(bool)
    c20["t6_ao"] = g["open"].shift(-6) / g["qfq_factor"].shift(-6).replace(0, np.nan)
    c20["t6_yzdt"] = g["is_yizi"].shift(-6).fillna(False).astype(bool) & g["is_dt"].shift(-6).fillna(False).astype(bool)
    exit_px = np.where(c20["t5_dt"] & (~c20["t6_yzdt"]) & c20["t6_ao"].notna(), c20["t6_ao"], c20["t5_ac"])
    c20["ret5_80"] = (exit_px / c20["t1_ao"]) * (1.0 - 0.0080) - 1.0
    c20["ret5_30"] = (exit_px / c20["t1_ao"]) * (1.0 - 0.0030) - 1.0

    # Base eligibility
    c20 = c20[
        (~c20["is_st"].astype(bool)) & (~c20["t1_st"]) & (~c20["t1_yizi"])
        & (c20["listed_days"] >= 30) & (c20["close"] >= 1.5) & (c20["amt_20d_mean"] >= 2.0)
        & c20["ret5_80"].notna()
    ].copy()
    c20["p1"] = (
        np.where(c20["bias5_pre"] <= -0.08, 4, np.where(c20["bias5_pre"] <= -0.04, 2, np.where(c20["bias5_pre"] > 0.01, -2, 0)))
        + np.where(c20["r1_m1"] <= -0.03, 2, np.where(c20["r1_m1"] > 0.03, -2, 0))
    )
    c20["p2"] = (
        np.clip(np.floor(c20["ret"] * 100.0) - 5.0, 0.0, 15.0)
        + np.where(c20["is_zt"].astype(bool), 3, 0)
        + np.where(c20["upsh"] <= 0.05, 3, np.where(c20["upsh"] <= 0.12, 1, np.where(c20["upsh"] >= 0.18, -3, 0)))
        + np.where(c20["amtr20"].between(1.2, 4.5), 2, np.where(c20["amtr20"] < 0.8, -1, 0))
    )
    c20["p6"] = (
        np.where(c20["gap_t1"].between(-0.025, 0.035), 3, np.where(c20["gap_t1"] >= 0.05, -2, 0))
        + np.where(np.log(c20["float_mv_yi"].clip(lower=0.1)) <= 4.3, 2, np.where(np.log(c20["float_mv_yi"].clip(lower=0.1)) >= 5.5, -2, 0))
    )
    c20["m4_pv"] = 60.0 + c20["p1"] + c20["p2"] + c20["p6"] + 0.001 * np.clip(c20["amtr20"], 0.0, 10.0)

    dts = list(mkt.index)
    t0_specs = [
        ("T0_Strict_82_dd6_cd8", 0.035, 0.025, 0.035, 0.82, -0.06, 8),
        ("T0_Relax_78_dd5_cd6", 0.035, 0.025, 0.035, 0.78, -0.05, 6),
        ("T0_Relax_30_78_dd4_cd5", 0.030, 0.020, 0.030, 0.78, -0.04, 5),
        ("T0_Relax_25_75_dd4_cd5", 0.025, 0.018, 0.025, 0.75, -0.04, 5),
    ]
    c_gates = [
        ("G_Strict(dd20_r5_up25_g3to6)", -0.20, 0.05, 0.25, -0.03, 0.06),
        ("G_RelaxDD15(dd15_r5_up25_g3to6)", -0.15, 0.05, 0.25, -0.03, 0.06),
        ("G_RelaxAll(dd10_r4_up35_g5to8)", -0.10, 0.04, 0.35, -0.05, 0.08),
    ]
    out_rows = []
    for tnm, cy_t, c3_t, ck_t, up_t, dd_t, cd in t0_specs:
        raw_t = ((mkt["cy_ret"] >= cy_t) | (mkt["c3_ret"] >= c3_t) | (mkt["ck_ret"] >= ck_t)) & (mkt["up_ratio"] >= up_t) & ((mkt["pre_ew_dd60"] <= dd_t) | (mkt["pre_c3_dd60"] <= dd_t))
        trigs, last_i = set(), -999
        for i, d in enumerate(dts):
            if bool(raw_t.iloc[i]) and (i - last_i > cd):
                trigs.add(d)
                last_i = i
        sub_t = c20[c20["date"].isin(trigs)]
        for gnm, dd_g, r1_g, up_g, gl, gh in c_gates:
            gm = (sub_t["dd60_pre"] <= dd_g) & (sub_t["ret"] >= r1_g) & (sub_t["upsh"] < up_g) & (sub_t["gap_t1"] >= gl) & (sub_t["gap_t1"] < gh)
            pool = sub_t[gm].sort_values(["date", "m4_pv"], ascending=[True, False]).groupby("date", sort=True).head(3)
            wv = pool.groupby("date", as_index=False).agg(buy_date=("buy_date", "first"), r80=("ret5_80", "mean"), r30=("ret5_30", "mean")).sort_values("date")
            for wn, lo, hi in [("IS_21_24", "2021-01-01", "2024-12-31"), ("OOS_25_26", "2025-01-01", "2026-12-08"), ("ALL_5Y", "2021-01-01", "2026-12-08")]:
                w = wv[(wv["date"] >= lo) & (wv["date"] <= hi)]
                r = w["r80"].to_numpy(float)
                out_rows.append({
                    "t0_rule": tnm, "cand_gate": gnm, "window": wn, "waves": int(len(w)),
                    "wr80%": round(float((r > 0).mean() * 100), 1) if len(r) else 0.0,
                    "avg80%": round(float(r.mean() * 100), 2) if len(r) else 0.0,
                    "nav80_x": round(float(np.prod(1.0 + r)), 3) if len(r) else 1.0,
                    "ex3_80x": round(float(np.prod(1.0 + np.sort(r)[:-3])), 3) if len(r) > 3 else 1.0,
                })
    return pd.DataFrame(out_rows)


def eval_fangong2_scored_10y() -> pd.DataFrame:
    """Audit scored_signals_10y.parquet (Fangong-2 divergence pool) with A3/A4-proxy & relaxed checks."""
    fg2 = pd.read_parquet(w2c.SIM / "backtests_astock/rd_fangong2_t1_lowopen_20261202/factor_scorecard/scored_signals_10y.parquet")
    fg2["buy_date"] = fg2["buy_date"].astype(str).str[:10]
    fg2["code6"] = fg2["code"].astype(str).str.zfill(6)
    abn = w1c.compute_pit_abn_for_pairs(list(zip(fg2["date"].astype(str).str[:10], fg2["code6"])))
    fg2 = fg2.merge(abn, left_on=["date", "code6"], right_on=["sig_date", "code6"], how="left")
    a34_ok = (fg2["space_10d100_t1"].fillna(100.0) > 0.0) & (fg2["space_30d200_t1"].fillna(200.0) > 15.0) & (fg2["reg_letter_10d"].fillna(0) == 0) & (~fg2["zdjk_active"].fillna(False).astype(bool))

    rows = []
    for cal_nm, cm in [("CalMid", fg2["in_cal_mid"].astype(bool)), ("CalWide", fg2["in_cal_wide"].astype(bool))]:
        for f_nm, fm in [("Raw", pd.Series(True, index=fg2.index)), ("NoVeto_A34", a34_ok)]:
            sub = fg2[cm & fm].copy()
            for sc_col in ("sc4_samesign_rank", "sc2_kpl_rank"):
                top3 = sub.sort_values(["date", sc_col, "ticker"], ascending=[True, False, True]).groupby("date", sort=True).head(3)
                for ex_nm, ec in [("T2C_80", "e2_t2c"), ("TP7ZTR_80", "e3_tp7_ztr")]:
                    top3["r80"] = top3[ec] - 0.0050  # raw col has 30bps -> subtract 50bps -> 80bps
                    wv = top3.groupby("date", as_index=False).agg(buy_date=("buy_date", "first"), r80=("r80", "mean")).sort_values("date")
                    for wn, lo, hi in [("PRE_16_20", "2016-01-01", "2020-12-31"), ("IS_21_24", "2021-01-01", "2024-12-31"), ("OOS_25_26", "2025-01-01", "2026-12-08")]:
                        w = wv[(wv["date"] >= lo) & (wv["date"] <= hi)]
                        r = w["r80"].to_numpy(float)
                        if len(r) == 0:
                            continue
                        ex3 = float(np.prod(1.0 + np.sort(r)[:-3])) if len(r) > 3 else 1.0
                        rows.append({
                            "cal": cal_nm, "filter": f_nm, "score": sc_col, "exit": ex_nm, "window": wn,
                            "waves": int(len(w)), "wr80%": round(float((r > 0).mean() * 100), 1),
                            "avg80%": round(float(r.mean() * 100), 2), "nav80_x": round(float(np.prod(1.0 + r)), 3),
                            "ex3_80x": round(ex3, 3),
                        })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    fm = pd.read_parquet(w2c.SIM / "backtests_astock/v22_fangong_scorecard_20261201/data/fangong_master_pit.parquet")
    pf = pickle.load(open(w2c.SIM / "backtests_astock/rd_v231_theme_upgrade_20261203/_cache/pit_features_full.pkl", "rb"))["fangong"]
    pf = pf[["t0_date", "code6", "delta_thm", "m1_zt_1d", "m1_big_yizi_1d", "m2_sw2_flash_avail", "m2_sw2_news_minus_px", "m3_best_ml_gap", "m4_t0_yizi_cnt"]].drop_duplicates(["t0_date", "code6"])
    fm = fm.merge(pf, on=["t0_date", "code6"], how="left")
    fm["delta_thm"] = fm["delta_thm"].fillna(0.0)
    fm = score_m4_components(fm)
    fm["m4_full"] = fm["c_m4_base"] + fm["delta_thm"]

    # Sub-factors of S_Fangong_Theme for LOO
    fm["t_m1_w"] = np.where(fm["m1_zt_1d"].fillna(0) >= 3, 2.0, np.where(fm["m1_zt_1d"].fillna(0).isin([1, 2]), -2.0, 0.0))
    fm["t_m1_byz"] = np.where(fm["m1_big_yizi_1d"].fillna(0) >= 1, -3.0, 0.0)
    fm["t_m2_spr"] = np.where((fm["m2_sw2_flash_avail"].fillna(0) == 1) & (fm["m2_sw2_news_minus_px"].fillna(-9) >= 0.30), 2.0, 0.0)
    fm["t_m3_old"] = np.where(fm["m3_best_ml_gap"].fillna(0) > 90, -2.0, 0.0)
    fm["t_m4_t0yz"] = np.where(fm["m4_t0_yizi_cnt"].fillna(0) >= 1, -2.0, 0.0)

    ab_rows = []
    for pnm, pmask in [("Tape17", fm["in_tape17"].astype(bool)), ("Union22", fm["in_union22"].astype(bool))]:
        sub = fm[pmask].copy()
        ab_rows.extend(eval_top3_waves(sub, "m4_full", "c_gate_strict", "00_BASE_M4_V231", pnm))
        ab_rows.extend(eval_top3_waves(sub, "c_m4_base", "c_gate_strict", "01_BASE_M4_PurePV_NoTheme", pnm))
        for drop_c in ["c_p1_washout", "c_p2_thrust", "c_p3_sector", "c_p6_gap_fmv", "t_m1_w", "t_m1_byz", "t_m2_spr", "t_m3_old", "t_m4_t0yz"]:
            sub["_sc"] = sub["m4_full"] - sub[drop_c]
            ab_rows.extend(eval_top3_waves(sub, "_sc", "c_gate_strict", f"LOO_drop_{drop_c}", pnm))
        # Boundary relaxations on Union22 / Tape17
        for rnm, gm in [
            ("RELAX_dd15", (sub["dd60_pre"] <= -0.15) & (sub["r1_t0"] >= 0.05) & (sub["upper_shadow_t0"] < 0.25) & sub["gap_t1"].between(-0.03, 0.05999)),
            ("RELAX_dd10_g7", (sub["dd60_pre"] <= -0.10) & (sub["r1_t0"] >= 0.04) & (sub["upper_shadow_t0"] < 0.35) & sub["gap_t1"].between(-0.04, 0.07)),
            ("RELAX_NoGate", pd.Series(True, index=sub.index)),
        ]:
            sub["_gm"] = gm
            ab_rows.extend(eval_top3_waves(sub, "m4_full", "_gm", rnm, pnm))

    pd.DataFrame(ab_rows).to_csv(w2c.OUT_DIR / "step3_fangong_ablation.csv", index=False)
    print(f"[Saved step3_fangong_ablation.csv] {time.time()-t0:.1f}s")

    t0_relax = scan_t0_tape_relax_5y()
    t0_relax.to_csv(w2c.OUT_DIR / "step3_t0_tape_relax_5y.csv", index=False)
    print(f"[Saved step3_t0_tape_relax_5y.csv] {time.time()-t0:.1f}s")

    fg2_res = eval_fangong2_scored_10y()
    fg2_res.to_csv(w2c.OUT_DIR / "step3_fangong2_scored10y.csv", index=False)
    print(f"[step3 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
