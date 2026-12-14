#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_liquidity_emotion_anatomy.py — 6-tier turnover & 6-dim emotion anatomy for S5.0 10 strategies."""
from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
S5_CACHE = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl"
T0_PQ = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/regime_prio/tier0_full_25_26_pit.parquet"
S5B_5Y_PQ = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge/_cache/s5ban_5y_enriched.parquet"

TIER6_ORDER = ["T1_lt1.0T", "T2_1.0_1.3T", "T3_1.3_1.7T", "T4_1.7_2.0T", "T5_2.0_2.2T", "T6_ge2.2T"]
TIER4_ORDER = ["B1_lt1.3T", "B2_1.3_1.7T", "B3_1.7_2.0T", "B4_ge2.0T"]
ALL_10_SIDS = [
    "s_5ban", "s_3to4", "s_high", "s_2to3", "s_4to5",
    "s_1to2", "s_fangong", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen",
]


def _matched_hs300_ret(bd: str, ed: str, cal_idx: dict[str, int], c3_arr: np.ndarray) -> float:
    i0, i1 = cal_idx.get(bd), cal_idx.get(ed)
    if i0 is None or i1 is None or i1 < i0:
        return 0.0
    return float(np.prod(1.0 + c3_arr[i0 : i1 + 1]) - 1.0)


def _summarize_trades(
    sub: pd.DataFrame, cal_idx: dict[str, int], c3_arr: np.ndarray,
    cal_days: int = 0, cal_dr_x: float = np.nan, cal_c3_x: float = np.nan,
) -> dict[str, Any]:
    if sub.empty:
        return {
            "n": 0, "cal_days": cal_days, "wr%": np.nan,
            "avg80%": np.nan, "dew80%": np.nan, "med80%": np.nan,
            "avg120%": np.nan, "dew120%": np.nan, "med120%": np.nan,
            "bl7%": np.nan, "bl5%": np.nan, "c300_avg%": np.nan,
            "ex300_avg80_pp": np.nan, "ex300_avg120_pp": np.nan,
            "nav80x": 1.0, "nav120x": 1.0, "geo_ex300_80x": 1.0, "geo_ex300_120x": 1.0,
            "cal_dr80x": round(cal_dr_x, 4) if np.isfinite(cal_dr_x) else np.nan,
            "cal_ex300_80x": round(cal_dr_x / max(cal_c3_x, 1e-9), 4) if np.isfinite(cal_dr_x) and np.isfinite(cal_c3_x) else np.nan,
        }
    r80 = sub["net_ret"].to_numpy(float)
    r120 = (1.0 + r80) / 0.992 * 0.988 - 1.0
    c3 = sub["c300_hold"].to_numpy(float)
    s_tmp = sub.assign(_r120=r120)
    dew80 = float(s_tmp.groupby("buy_date")["net_ret"].mean().mean() * 100.0)
    dew120 = float(s_tmp.groupby("buy_date")["_r120"].mean().mean() * 100.0)
    nav80 = float(np.prod(1.0 + r80))
    nav120 = float(np.prod(1.0 + r120))
    tr_c3 = float(np.prod(1.0 + c3))
    return {
        "n": int(len(r80)), "cal_days": int(cal_days),
        "wr%": round(float((r80 > 0).mean() * 100.0), 1),
        "avg80%": round(float(r80.mean() * 100.0), 2),
        "dew80%": round(dew80, 2),
        "med80%": round(float(np.median(r80) * 100.0), 2),
        "avg120%": round(float(r120.mean() * 100.0), 2),
        "dew120%": round(dew120, 2),
        "med120%": round(float(np.median(r120) * 100.0), 2),
        "bl7%": round(float((r80 < -0.07).mean() * 100.0), 1),
        "bl5%": round(float((r80 <= -0.05).mean() * 100.0), 1),
        "c300_avg%": round(float(c3.mean() * 100.0), 2),
        "ex300_avg80_pp": round(float((r80.mean() - c3.mean()) * 100.0), 2),
        "ex300_avg120_pp": round(float((r120.mean() - c3.mean()) * 100.0), 2),
        "nav80x": round(nav80, 3), "nav120x": round(nav120, 3),
        "geo_ex300_80x": round(nav80 / max(tr_c3, 1e-9), 3),
        "geo_ex300_120x": round(nav120 / max(tr_c3, 1e-9), 3),
        "cal_dr80x": round(cal_dr_x, 4) if np.isfinite(cal_dr_x) else np.nan,
        "cal_ex300_80x": round(cal_dr_x / max(cal_c3_x, 1e-9), 4) if np.isfinite(cal_dr_x) and np.isfinite(cal_c3_x) else np.nan,
    }


def _load_aligned_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int], np.ndarray, pd.DataFrame]:
    with open(S5_CACHE, "rb") as f:
        c = pickle.load(f)
    emo = pd.read_parquet(CACHE_DIR / "daily_regime_emotion_pit.parquet")

    cal = np.concatenate([np.asarray(c["cal_h"], dtype="<U10"), np.asarray(c["cal_l"], dtype="<U10")])
    dr = np.concatenate([np.asarray(c["r2_p13"]["dr"], float), np.asarray(c["r3_clean"]["dr"], float)])
    c3 = np.concatenate([np.asarray(c["r2_p13"]["c300"], float), np.asarray(c["r3_clean"]["c300"], float)])
    cal_idx = {str(d): i for i, d in enumerate(cal)}
    cal_set = set(cal_idx.keys())

    def _prep(df_in: pd.DataFrame, is_pool: bool) -> pd.DataFrame:
        d = df_in.copy()
        if is_pool and "is_untrig" in d.columns:
            d = d[~d["is_untrig"].fillna(False)].copy()
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        d["exit_date"] = d["exit_date"].astype(str).str[:10]
        d["code6"] = d["code6"].astype(str).str.zfill(6)
        d = d[d["buy_date"].isin(cal_set)].copy()
        d["c300_hold"] = [_matched_hs300_ret(bd, ed, cal_idx, c3) for bd, ed in zip(d["buy_date"], d["exit_date"])]
        d = d.merge(emo, on="buy_date", how="left", suffixes=("", "_emo"))
        return d

    pool_df = _prep(pd.concat([c["v2_p13"], c["v3_clean"]], ignore_index=True), is_pool=True)
    taken_df = _prep(pd.concat([c["r2_p13"]["tdf"], c["r3_clean"]["tdf"]], ignore_index=True), is_pool=False)

    # Unfiltered s_5ban across 21-24 (from s5ban_5y_enriched) + 25-26 (from tier0_full_25_26_pit)
    s5_25_26 = pd.read_parquet(T0_PQ)
    s5_25_26 = s5_25_26[s5_25_26["sid"] == "s_5ban"].copy()
    s5_21_24 = pd.read_parquet(S5B_5Y_PQ)
    s5_21_24 = s5_21_24[
        (s5_21_24["mkt"] == "SZ") & (s5_21_24["buy_date"] <= "2024-12-31")
        & (s5_21_24["reg_any_flag"] == 0) & (s5_21_24["yizi_max_run_5b"] <= 2)
        & (s5_21_24["space_10d100_t1"].fillna(100) > 0.0) & (s5_21_24["space_30d200_t1"].fillna(200) > 18.0)
        & (s5_21_24["reg_letter_10d"].fillna(0) <= 0) & (~s5_21_24["zdjk_active"].fillna(False))
    ].copy()
    s5_21_24["sid"] = "s_5ban_unfiltered"
    s5_21_24["net_ret"] = s5_21_24["net_ret_080"]
    s5_25_26["sid"] = "s_5ban_unfiltered"
    keep_c = ["buy_date", "exit_date", "code6", "name", "sid", "net_ret"]
    s5_unf = _prep(pd.concat([s5_21_24[keep_c], s5_25_26[keep_c]], ignore_index=True), is_pool=False)

    cal_df = pd.DataFrame({"buy_date": cal, "dr": dr, "c300": c3}).merge(emo, on="buy_date", how="left")
    return pool_df, taken_df, s5_unf, cal_idx, c3, cal_df


PERIODS = [
    ("ALL_5Y", "2021-11-16", "2026-12-03"),
    ("IS_21_24", "2021-11-16", "2024-12-31"),
    ("Y2025", "2025-02-13", "2025-12-31"),
    ("Y2026_OOS", "2026-01-01", "2026-12-03"),
    ("P25_26", "2025-02-13", "2026-12-03"),
]


def build_regime_6tier_matrix(
    pool_df: pd.DataFrame, taken_df: pd.DataFrame, s5_unf: pd.DataFrame,
    cal_idx: dict[str, int], c3_arr: np.ndarray, cal_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    buckets = [("ALL_AMT", None)] + [(t, ("tier6_t1", t)) for t in TIER6_ORDER] + [(t, ("tier4_t1", t)) for t in TIER4_ORDER]
    scopes = [
        ("pool", pool_df, ALL_10_SIDS),
        ("pool_unfiltered", s5_unf, ["s_5ban_unfiltered"]),
        ("taken", taken_df, ALL_10_SIDS),
        ("taken", taken_df, ["PORTFOLIO_S5"]),
    ]
    for pnm, lo, hi in PERIODS:
        cp = cal_df[(cal_df["buy_date"] >= lo) & (cal_df["buy_date"] <= hi)]
        for bnm, cond in buckets:
            cp_b = cp if cond is None else cp[cp[cond[0]] == cond[1]]
            cdays = int(len(cp_b))
            cdr_x = float(np.prod(1.0 + cp_b["dr"].to_numpy(float))) if cdays else 1.0
            cc3_x = float(np.prod(1.0 + cp_b["c300"].to_numpy(float))) if cdays else 1.0
            for scope_lbl, src_df, sids in scopes:
                sp = src_df[(src_df["buy_date"] >= lo) & (src_df["buy_date"] <= hi)]
                sp_b = sp if cond is None else sp[sp[cond[0]] == cond[1]]
                for sid in sids:
                    sub = sp_b if sid == "PORTFOLIO_S5" else sp_b[sp_b["sid"] == sid]
                    st = _summarize_trades(
                        sub, cal_idx, c3_arr, cal_days=cdays,
                        cal_dr_x=cdr_x if sid == "PORTFOLIO_S5" else np.nan,
                        cal_c3_x=cc3_x if sid == "PORTFOLIO_S5" else np.nan,
                    )
                    rows.append({"period": pnm, "bucket": bnm, "scope": scope_lbl, "sid": sid, **st})
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "regime_6tier_strategy_matrix.csv", index=False)
    return out


def _emotion_bins(df: pd.DataFrame) -> list[tuple[str, str, pd.Series]]:
    specs = [
        ("max_streak", "stk_le3", df["max_streak_10cm_t1"] <= 3),
        ("max_streak", "stk_4_5", df["max_streak_10cm_t1"].between(4, 5)),
        ("max_streak", "stk_6_7", df["max_streak_10cm_t1"].between(6, 7)),
        ("max_streak", "stk_ge8", df["max_streak_10cm_t1"] >= 8),
        ("zt_cnt", "zt_lt40", df["zt_cnt_t1"] < 40),
        ("zt_cnt", "zt_40_65", (df["zt_cnt_t1"] >= 40) & (df["zt_cnt_t1"] < 65)),
        ("zt_cnt", "zt_65_95", (df["zt_cnt_t1"] >= 65) & (df["zt_cnt_t1"] < 95)),
        ("zt_cnt", "zt_ge95", df["zt_cnt_t1"] >= 95),
        ("zt_cnt", "zt_ge100", df["zt_cnt_t1"] >= 100),
        ("dt_cnt", "dt_le5", df["dt_cnt_t1"] <= 5),
        ("dt_cnt", "dt_6_15", df["dt_cnt_t1"].between(6, 15)),
        ("dt_cnt", "dt_16_30", df["dt_cnt_t1"].between(16, 30)),
        ("dt_cnt", "dt_gt30", df["dt_cnt_t1"] > 30),
        ("dt_cnt", "dt_ge40", df["dt_cnt_t1"] >= 40),
        ("promo_rate", "promo_lt15", df["promo_rate_t1"] < 15.0),
        ("promo_rate", "promo_15_25", (df["promo_rate_t1"] >= 15.0) & (df["promo_rate_t1"] < 25.0)),
        ("promo_rate", "promo_25_35", (df["promo_rate_t1"] >= 25.0) & (df["promo_rate_t1"] < 35.0)),
        ("promo_rate", "promo_ge35", df["promo_rate_t1"] >= 35.0),
        ("adv_pct", "adv_lt25", df["adv_pct_t1"] < 25.0),
        ("adv_pct", "adv_25_45", (df["adv_pct_t1"] >= 25.0) & (df["adv_pct_t1"] < 45.0)),
        ("adv_pct", "adv_45_65", (df["adv_pct_t1"] >= 45.0) & (df["adv_pct_t1"] < 65.0)),
        ("adv_pct", "adv_ge65", df["adv_pct_t1"] >= 65.0),
        ("adv_pct", "adv_ge80", df["adv_pct_t1"] >= 80.0),
        ("ice_3d_max", "ice3d_0", df["ice_3d_max_t1"] == 0),
        ("ice_3d_max", "ice3d_1", df["ice_3d_max_t1"] == 1),
        ("ice_3d_max", "ice3d_2", df["ice_3d_max_t1"] == 2),
        ("ice_3d_max", "ice3d_ge3", df["ice_3d_max_t1"] >= 3),
        ("ice_streak", "ice_st_0", df["ice_streak_t1"] == 0),
        ("ice_streak", "ice_st_1", df["ice_streak_t1"] == 1),
        ("ice_streak", "ice_st_ge2", df["ice_streak_t1"] >= 2),
        ("ice_streak", "ice_st_ge3", df["ice_streak_t1"] >= 3),
        ("composite", "COLD_DT30_OR_ICE3", (df["dt_cnt_t1"] > 30) | (df["ice_3d_max_t1"] >= 3)),
        ("composite", "COLD_STK3_AND_DT15", (df["max_streak_10cm_t1"] <= 3) & (df["dt_cnt_t1"] >= 15)),
        ("composite", "HOT_ZT100_OR_ADV80", (df["zt_cnt_t1"] >= 100) | (df["adv_pct_t1"] >= 80.0)),
        ("composite", "HOT_ZT95_AND_ADV75", (df["zt_cnt_t1"] >= 95) & (df["adv_pct_t1"] >= 75.0)),
    ]
    return specs


def build_emotion_switch_matrix(
    pool_df: pd.DataFrame, taken_df: pd.DataFrame, s5_unf: pd.DataFrame,
    cal_idx: dict[str, int], c3_arr: np.ndarray, cal_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    scopes = [
        ("pool", pool_df, ALL_10_SIDS),
        ("pool_unfiltered", s5_unf, ["s_5ban_unfiltered"]),
        ("taken", taken_df, ALL_10_SIDS),
        ("taken", taken_df, ["PORTFOLIO_S5"]),
    ]
    cal_bins = _emotion_bins(cal_df)
    src_bins = {lbl: _emotion_bins(df) for lbl, df in [("pool", pool_df), ("pool_unfiltered", s5_unf), ("taken", taken_df)]}

    for pnm, lo, hi in PERIODS:
        cp = cal_df[(cal_df["buy_date"] >= lo) & (cal_df["buy_date"] <= hi)]
        for idx_b, (dim, bnm, c_mask) in enumerate(cal_bins):
            cp_b = cp[c_mask.loc[cp.index]]
            cdays = int(len(cp_b))
            cdr_x = float(np.prod(1.0 + cp_b["dr"].to_numpy(float))) if cdays else 1.0
            cc3_x = float(np.prod(1.0 + cp_b["c300"].to_numpy(float))) if cdays else 1.0
            for scope_lbl, src_df, sids in scopes:
                s_mask = src_bins[scope_lbl][idx_b][2]
                sp = src_df[(src_df["buy_date"] >= lo) & (src_df["buy_date"] <= hi)]
                sp_b = sp[s_mask.loc[sp.index]]
                for sid in sids:
                    sub = sp_b if sid == "PORTFOLIO_S5" else sp_b[sp_b["sid"] == sid]
                    st = _summarize_trades(
                        sub, cal_idx, c3_arr, cal_days=cdays,
                        cal_dr_x=cdr_x if sid == "PORTFOLIO_S5" else np.nan,
                        cal_c3_x=cc3_x if sid == "PORTFOLIO_S5" else np.nan,
                    )
                    rows.append({"period": pnm, "dim": dim, "bin": bnm, "scope": scope_lbl, "sid": sid, **st})
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "emotion_switch_matrix.csv", index=False)
    return out


if __name__ == "__main__":
    pool_df, taken_df, s5_unf, cal_idx, c3_arr, cal_df = _load_aligned_frames()
    m6 = build_regime_6tier_matrix(pool_df, taken_df, s5_unf, cal_idx, c3_arr, cal_df)
    me = build_emotion_switch_matrix(pool_df, taken_df, s5_unf, cal_idx, c3_arr, cal_df)
    print(f"[STEP2 DONE] regime_6tier rows={len(m6)}, emotion_switch rows={len(me)}")
    print("\n--- PORTFOLIO_S5 6-Tier Liquidity (ALL_5Y / IS_21_24 / Y2025 / Y2026_OOS) ---")
    p_sub = m6[(m6["sid"] == "PORTFOLIO_S5") & (m6["bucket"].isin(["ALL_AMT"] + TIER6_ORDER))]
    print(p_sub[["period", "bucket", "cal_days", "n", "wr%", "avg80%", "avg120%", "med80%", "bl7%", "ex300_avg80_pp", "cal_dr80x", "cal_ex300_80x"]].to_string(index=False))
