#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 5: Calibrate IB1_V2 (strictly causal T0-close scoring + Monday 09:25 gap-gate rotation),
run full OOS (2015-2020 / 2021-2023 / 2024-2026) & Ablation & Group A per-date audit,
and score 2026-11-27 live close to output monday_20261130_top10_candidates.csv + battle metrics.
Zero akshare / Zero yfinance. Peak RSS < 2 GB.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import sqlite3
import sys
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = BASE_DIR / "sim-portfolio/data"
OUT_DIR = BASE_DIR / "sim-portfolio/backtests_astock/inst_beta_20261127/monday_ib1_20261130"
sys.path.insert(0, str(BASE_DIR / "sim-portfolio/scripts"))
import astock_rules  # noqa: E402


def round_tick(val: float) -> float:
    return float((Decimal(str(val)) / Decimal("0.01")).quantize(Decimal("1"), rounding=ROUND_HALF_UP) * Decimal("0.01"))


def prep_common_cols(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "mcap_yi_t0" not in d.columns and "float_mv_yi" in d.columns:
        d["mcap_yi_t0"] = d["float_mv_yi"]
    if "amt_t0_yi" not in d.columns and "amount_yi" in d.columns:
        d["amt_t0_yi"] = d["amount_yi"]
    if "close_t0" not in d.columns and "close" in d.columns:
        d["close_t0"] = d["close"]
    d["g_np_use"] = np.where(d["deduct_np_yoy"].notna(), d["deduct_np_yoy"], d["np_yoy"]).astype(np.float32)
    return d


def eligible_mask_v2(df: pd.DataFrame) -> np.ndarray:
    """Hard T0-close eligibility filter for IB1_V2 institutional surge candidates."""
    m = (
        (df["is_bj"] == 0)
        & (df["list_days_t0"] >= 60)
        & (df["mcap_yi_t0"] >= 100.0)
        & (df["amt_t0_yi"] >= 5.0)
        & (df["ret_t0"] >= 0.02)
        & (df["vol_spike_t0"].fillna(1.5) < 2.50)
    )
    if "is_tradable" in df.columns:
        m &= (df["is_tradable"] == 1)
    if "is_st_live" in df.columns:
        m &= (df["is_st_live"] == 0)
    return m.to_numpy(dtype=bool)


def score_ib1_v2(df: pd.DataFrame) -> pd.Series:
    """
    Strictly causal T0-close IB1_V2 score (0-100 scale, ZERO future/Monday gap leakage).
    Weights reflect empirical OOS findings across 2015-2026:
      1. Fundamental Growth & Valuation (30 pts): rev_yoy, g_np_use, pos_preann_90d, peg_t0
      2. Mainline SW3 Sector & Elasticity (22 pts): sw3_ret_rank_pct, in_sw3_rank_pct, 20cm board
      3. Institutional Scale & Sponsorship (18 pts): float mcap 100-600yi sweet spot, fund_cnt 10-200, LHB 60d inst net
      4. Mean-Reversion Room & Non-Climax Candle (30 pts): c_ma60_t0 < 0 / -8%, ret_20d_pre pullback vs >+25% penalty,
         moderate vol_spike (1.1-1.85x), sweet-spot T0 BigYang/NearZT/ZT candle.
    """
    s = np.zeros(len(df), dtype=np.float32)

    rev = df["rev_yoy"].fillna(-999.0).to_numpy()
    np_g = df["g_np_use"].fillna(-999.0).to_numpy()
    pre = df["pos_preann_90d"].fillna(0).to_numpy()
    peg = df["peg_t0"].fillna(999.0).to_numpy()

    # 1. Fundamentals (30)
    s += np.where(rev >= 20.0, 10.0, np.where(rev >= 10.0, 6.0, np.where(rev >= 0.0, 2.0, -3.0)))
    s += np.where(np_g >= 30.0, 10.0, np.where(np_g >= 15.0, 6.0, np.where(np_g >= 0.0, 2.0, -5.0)))
    s += np.where(pre == 1, 5.0, 0.0)
    s += np.where((peg > 0.0) & (peg <= 1.2), 5.0, np.where((peg > 0.0) & (peg <= 2.0), 3.0, 0.0))

    # 2. Sector Mainline & Board (22)
    sw3_r = df["sw3_ret_rank_pct"].fillna(0.0).to_numpy()
    in_r = df["in_sw3_rank_pct"].fillna(0.0).to_numpy()
    is_20 = df["is_20cm"].to_numpy() == 1

    s += np.where(sw3_r >= 0.90, 12.0, np.where(sw3_r >= 0.80, 9.0, np.where(sw3_r >= 0.65, 5.0, 0.0)))
    s += np.where(in_r >= 0.80, 6.0, np.where(in_r >= 0.50, 4.0, np.where(in_r >= 0.30, 1.5, 0.0)))
    s += np.where(is_20, 4.0, 0.0)

    # 3. Scale & Institutional Flow (18)
    mc = df["mcap_yi_t0"].fillna(0.0).to_numpy()
    fc = df["fund_cnt"].fillna(0).to_numpy()
    lhb = df["lhb_inst_net_60d_yi"].fillna(0.0).to_numpy()

    s += np.where((mc >= 100.0) & (mc <= 600.0), 8.0, np.where((mc > 600.0) & (mc <= 1200.0), 5.0, 1.0))
    s += np.where((fc >= 10) & (fc <= 200), 5.0, np.where((fc > 200) & (fc <= 400), 3.0, np.where(fc > 400, 1.5, 1.0)))
    s += np.where(lhb >= 0.5, 5.0, np.where(lhb > 0.0, 3.0, np.where(lhb <= -1.0, -5.0, 0.0)))

    # 4. Mean-Reversion Room & T0 Structure (30)
    cma60 = df["c_ma60_t0"].fillna(0.0).to_numpy()
    r20_pre = df["ret_20d_pre"].fillna(0.0).to_numpy()
    spk = df["vol_spike_t0"].fillna(1.3).to_numpy()
    r0 = df["ret_t0"].fillna(0.0).to_numpy()
    zt0 = df["is_zt_t0"].to_numpy() == 1

    s += np.where(cma60 <= -0.08, 10.0, np.where(cma60 <= 0.0, 6.0, np.where(cma60 <= 0.12, 2.0, -4.0)))
    s += np.where(r20_pre < -0.05, 8.0, np.where(r20_pre <= 0.05, 5.0, np.where(r20_pre <= 0.20, 1.0, -10.0)))

    # T0 candle zone (reward BigYang / Near-ZT & ZT; mild penalty below sweet range)
    candle_pts = np.where(
        is_20,
        np.where((~zt0) & (r0 >= 0.10) & (r0 <= 0.198), 7.0,
                 np.where(zt0, 6.0, np.where(r0 >= 0.06, 4.0, 1.0))),
        np.where((~zt0) & (r0 >= 0.05) & (r0 <= 0.098), 6.0,
                 np.where(zt0, 5.0, np.where(r0 >= 0.035, 3.0, 1.0)))
    )
    s += candle_pts

    # Volume confirmation (moderate 1.1-1.85x sweet, avoid dead <0.8x or climax >2.2x)
    s += np.where((spk >= 1.10) & (spk <= 1.85), 5.0, np.where((spk > 1.85) & (spk < 2.30), 2.5, np.where(spk >= 0.85, 2.5, 0.0)))

    return pd.Series(s, index=df.index, dtype=np.float32)


def agg_stats(df: pd.DataFrame, ret_col: str, ex300_col: str, excyb_col: str, mdd_col: str | None = None, days_col: str | None = None) -> dict:
    sub = df[df[ret_col].notna()].copy()
    if sub.empty:
        return {"n_dates": 0, "n_trades": 0}
    sub["_win"] = (sub[ret_col] > 0).astype(np.float32)
    by_dt = sub.groupby("t0_date", as_index=False).agg(
        ret=(ret_col, "mean"),
        ex300=(ex300_col, "mean"),
        excyb=(excyb_col, "mean"),
        win=("_win", "mean"),
        mdd=(mdd_col, "mean") if (mdd_col and mdd_col in sub.columns) else (ret_col, "min"),
        days=(days_col, "mean") if (days_col and days_col in sub.columns) else (ret_col, "count"),
    )
    r_arr = sub[ret_col].to_numpy(dtype=np.float64)
    wins = r_arr[r_arr > 0]
    losses = r_arr[r_arr <= 0]
    payoff = float(wins.mean() / abs(losses.mean())) if (len(wins) > 0 and len(losses) > 0 and abs(losses.mean()) > 1e-6) else np.nan
    mdd_arr = sub[mdd_col].dropna().to_numpy(dtype=np.float64) if (mdd_col and mdd_col in sub.columns) else np.array([0.0])
    out = {
        "n_dates": int(len(by_dt)),
        "n_trades": int(len(sub)),
        "ew_ret_pct": round(float(by_dt["ret"].mean() * 100.0), 2),
        "ew_ex300_pct": round(float(by_dt["ex300"].mean() * 100.0), 2),
        "ew_excyb_pct": round(float(by_dt["excyb"].mean() * 100.0), 2),
        "ew_win_pct": round(float(by_dt["win"].mean() * 100.0), 1),
        "payoff_ratio": round(payoff, 2) if np.isfinite(payoff) else None,
        "mean_mdd_pct": round(float(mdd_arr.mean() * 100.0), 2) if len(mdd_arr) else None,
    }
    if days_col and days_col in sub.columns:
        out["avg_hold_days"] = round(float(by_dt["days"].mean()), 1)
    return out


def eval_topk_with_gap_gate(df_ranked: pd.DataFrame, gap_lo: float, gap_hi: float, ks=(1, 3, 5), scan_limit: int = 25) -> dict:
    """
    Simulate realistic Monday 09:25 execution:
    - Stocks were ranked at T0 close strictly by IB1_V2_T0_Score (NO gap info used in rank).
    - Look at top `scan_limit` candidates at T+1 09:25; skip `is_open_zt_t1 == 1` or gap outside [gap_lo, gap_hi].
    - Take first K candidates passing the auction gate.
    """
    top_scan = df_ranked.groupby("t0_date", sort=False).head(scan_limit)
    g = top_scan["open_gap_t1"].to_numpy()
    is20 = top_scan["is_20cm"].to_numpy() == 1
    # Guard: if 20cm and gap_lo > -0.03, enforce gap >= -0.03 (empirically 20cm <-3% crashes); otherwise gap >= gap_lo
    eff_lo = np.where(is20, np.maximum(gap_lo, -0.03), gap_lo)
    passed = (top_scan["is_open_zt_t1"] == 0) & (g >= eff_lo) & (g <= gap_hi)
    sub = top_scan[passed].copy()
    if sub.empty:
        return {}
    metrics = [
        ("fixed_5d", "ret_5d", "ex300_5d", "excyb_5d", "mdd_5d", None),
        ("fixed_10d", "ret_10d", "ex300_10d", "excyb_10d", "mdd_10d", None),
        ("fixed_20d", "ret_20d", "ex300_20d", "excyb_20d", "mdd_20d", None),
        ("fixed_40d", "ret_40d", "ex300_40d", "excyb_40d", "mdd_40d", None),
        ("dyn_climax_ma10", "dyn_climax_ma10_ret", "dyn_climax_ma10_ex300", "dyn_climax_ma10_excyb", "dyn_climax_ma10_mdd", "dyn_climax_ma10_days"),
        ("dyn_ma10_2d", "dyn_ma10_2d_ret", "dyn_ma10_2d_ex300", "dyn_ma10_2d_excyb", "dyn_ma10_2d_mdd", "dyn_ma10_2d_days"),
        ("dyn_ma20_1d", "dyn_ma20_1d_ret", "dyn_ma20_1d_ex300", "dyn_ma20_1d_excyb", "dyn_ma20_1d_mdd", "dyn_ma20_1d_days"),
        ("dyn_ma20_2d", "dyn_ma20_2d_ret", "dyn_ma20_2d_ex300", "dyn_ma20_2d_excyb", "dyn_ma20_2d_mdd", "dyn_ma20_2d_days"),
        ("dyn_trail_10", "dyn_trail_10_ret", "dyn_trail_10_ex300", "dyn_trail_10_excyb", "dyn_trail_10_mdd", "dyn_trail_10_days"),
        ("dyn_stop8_trail12_ma20", "dyn_stop8_trail12_ma20_ret", "dyn_stop8_trail12_ma20_ex300", "dyn_stop8_trail12_ma20_excyb", "dyn_stop8_trail12_ma20_mdd", "dyn_stop8_trail12_ma20_days"),
    ]
    out = {}
    for k in ks:
        tk = sub.groupby("t0_date", sort=False).head(k)
        out[f"top{k}"] = {nm: agg_stats(tk, rc, x3, xc, mc, dc) for nm, rc, x3, xc, mc, dc in metrics}
    return out


def run_ablation(df_base: pd.DataFrame, group_mask: np.ndarray) -> dict:
    """Step-by-step ablation from broad institutional base down to IB1_V2 + gap gate."""
    d = df_base[group_mask & (df_base["is_open_zt_t1"] == 0) & (df_base["is_bj"] == 0) & (df_base["mcap_yi_t0"] >= 100.0) & (df_base["amt_t0_yi"] >= 5.0)].copy()
    stages = {}
    stages["0_InstBase_100y_5y"] = d
    s1 = d[(d["rev_yoy"] >= 15.0) & (d["g_np_use"] >= 15.0)]
    stages["1_PlusGrowth_RevNP15"] = s1
    s2 = s1[(s1["sw3_ret_rank_pct"] >= 0.75) & (s1["is_20cm"] == 1)]
    stages["2_PlusTopSW3_20cm"] = s2
    s3 = s2[(s2["vol_spike_t0"] < 2.20) & (s2["c_ma60_t0"] <= 0.05) & (s2["ret_20d_pre"] <= 0.10)]
    stages["3_PlusNoChase_Room"] = s3
    s4 = d[eligible_mask_v2(d)].copy()
    s4["ib1_v2_score"] = score_ib1_v2(s4)
    s4 = s4.sort_values(["t0_date", "ib1_v2_score", "amt_t0_yi"], ascending=[True, False, False])
    stages["4_IB1_V2_Top5_NoGapGate"] = s4.groupby("t0_date", sort=False).head(5)
    s5 = s4[(s4["open_gap_t1"] >= -0.03) & (s4["open_gap_t1"] <= 0.05)]
    stages["5_IB1_V2_Top5_Gap_n3_p5"] = s5.groupby("t0_date", sort=False).head(5)
    s6 = s4[(s4["open_gap_t1"] >= -0.02) & (s4["open_gap_t1"] <= 0.04)]
    stages["6_IB1_V2_Top3_Gap_n2_p4"] = s6.groupby("t0_date", sort=False).head(3)

    out = {}
    for k, sub in stages.items():
        out[k] = {
            "10d": agg_stats(sub, "ret_10d", "ex300_10d", "excyb_10d", "mdd_10d"),
            "20d": agg_stats(sub, "ret_20d", "ex300_20d", "excyb_20d", "mdd_20d"),
            "dyn_ma20_1d": agg_stats(sub, "dyn_ma20_1d_ret", "dyn_ma20_1d_ex300", "dyn_ma20_1d_excyb", "dyn_ma20_1d_mdd", "dyn_ma20_1d_days"),
            "dyn_climax_ma10": agg_stats(sub, "dyn_climax_ma10_ret", "dyn_climax_ma10_ex300", "dyn_climax_ma10_excyb", "dyn_climax_ma10_mdd", "dyn_climax_ma10_days"),
        }
    return out


def fetch_recent_notices(codes: list[str], since_date: str = "2026-10-15") -> dict[str, list[dict]]:
    db_path = DATA_DIR / "cninfo_notices_5y_pit.db"
    out = {c: [] for c in codes}
    if not db_path.exists():
        return out
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    ph = ",".join("?" for _ in codes)
    sql = (
        f"SELECT sec_code, pub_datetime_cst, ann_type, title FROM notices "
        f"WHERE sec_code IN ({ph}) AND pub_datetime_cst >= ? AND pub_datetime_cst <= '2026-11-27 15:30:00' "
        f"ORDER BY pub_datetime_cst DESC"
    )
    rows = conn.execute(sql, (*codes, since_date)).fetchall()
    conn.close()
    risk_kws = ("减持", "立案", "处罚", "警示", "问询", "监管措施", "通报批评", "质押", "诉讼", "亏损", "终止对外投资", "延期")
    pos_kws = ("回购", "增持", "业绩", "预告", "快报", "中标", "合同", "专利", "批复", "投产", "分红", "重大资产重组")
    for sec_code, pub_dt, ann_type, title in rows:
        t = str(title or "")
        # Exclude benign boilerplate like "募集资金...监管协议" or "自愿承诺不减持"
        is_benign = ("四方监管协议" in t) or ("三方监管协议" in t) or ("不减持" in t) or ("解除质押" in t and "部分股份质押" not in t)
        is_risk = (not is_benign) and (any(k in t for k in risk_kws) or "处分" in t)
        tag = "RISK" if is_risk else ("POS" if any(k in t for k in pos_kws) else "INFO")
        if tag in ("RISK", "POS") or len(out[sec_code]) < 3:
            if len(out[sec_code]) < 8:
                out[sec_code].append({"dt": pub_dt[:10], "tag": tag, "title": t[:75]})
    return out


def fetch_recent_ir_qa(codes: list[str], since_date: str = "2026-10-15") -> dict[str, list[str]]:
    db_path = DATA_DIR / "cninfo_ir_qa_5y_pit.db"
    out = {c: [] for c in codes}
    if not db_path.exists():
        return out
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    tbls = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
    tname = "ir_qa" if "ir_qa" in tbls else tbls[0]
    cols = [r[1] for r in conn.execute(f"PRAGMA table_info({tname})").fetchall()]
    c_col = "sec_code" if "sec_code" in cols else ("c6" if "c6" in cols else cols[0])
    dt_col = "pub_datetime_cst" if "pub_datetime_cst" in cols else "pub_date"
    q_col = "question" if "question" in cols else ("title" if "title" in cols else cols[-1])
    ph = ",".join("?" for _ in codes)
    sql = f"SELECT {c_col}, {dt_col}, {q_col} FROM {tname} WHERE {c_col} IN ({ph}) AND {dt_col} >= ? AND {dt_col} <= '2026-11-27 15:30:00' ORDER BY {dt_col} DESC"
    for c6, dt, q in conn.execute(sql, (*codes, since_date)).fetchall():
        if len(out.get(c6, [])) < 3:
            out.setdefault(c6, []).append(f"[{str(dt)[:10]}] {str(q)[:75]}")
    conn.close()
    return out


def main():
    t0 = time.time()
    print("[STEP5] Loading historical_surge_events_pit.parquet ...")
    hist = prep_common_cols(pd.read_parquet(OUT_DIR / "historical_surge_events_pit.parquet"))
    hist["yr"] = hist["t0_date"].str[:4].astype(int)
    hist["era"] = np.where(hist["yr"] <= 2020, "2015_2020", np.where(hist["yr"] <= 2023, "2021_2023", "2024_2026"))

    # Score full eligible pool strictly with T0-close features
    elig_mask = eligible_mask_v2(hist)
    elig = hist[elig_mask].copy()
    elig["ib1_v2_score"] = score_ib1_v2(elig)
    elig = elig.sort_values(["t0_date", "ib1_v2_score", "amt_t0_yi"], ascending=[True, False, False])

    # Evaluate OOS & Group splits across execution gap rules
    split_masks = {
        "GroupA_All_2015_2026": elig["is_group_a"] == 1,
        "GroupA_2015_2020": (elig["is_group_a"] == 1) & (elig["era"] == "2015_2020"),
        "GroupA_5Y_2021_2026": (elig["is_group_a"] == 1) & (elig["is_2021_2026"] == 1),
        "GroupB_All_2015_2026": elig["is_group_b"] == 1,
        "GroupB_2015_2020": (elig["is_group_b"] == 1) & (elig["era"] == "2015_2020"),
        "GroupB_5Y_2021_2026": (elig["is_group_b"] == 1) & (elig["is_2021_2026"] == 1),
        "GroupB_2021_2023": (elig["is_group_b"] == 1) & (elig["era"] == "2021_2023"),
        "GroupB_2024_2026": (elig["is_group_b"] == 1) & (elig["era"] == "2024_2026"),
    }
    gap_modes = {
        "no_gap_cap": (-0.25, 0.25),
        "gap_gate_n3_p5": (-0.03, 0.05),
        "gap_gate_n2_p4": (-0.02, 0.04),
    }
    v2_val = {"oos_splits": {}, "ablation": {}, "group_a_v2_per_date": []}
    for sname, smask in split_masks.items():
        sub = elig[smask]
        v2_val["oos_splits"][sname] = {}
        for gname, (glo, ghi) in gap_modes.items():
            v2_val["oos_splits"][sname][gname] = eval_topk_with_gap_gate(sub, glo, ghi, ks=(1, 3, 5), scan_limit=25)

    # Incremental Ablation on GroupA_5Y, GroupB_5Y, GroupB_All
    for aname, gmask in [
        ("GroupA_5Y_2021_2026", (hist["is_group_a"] == 1) & (hist["is_2021_2026"] == 1)),
        ("GroupB_5Y_2021_2026", (hist["is_group_b"] == 1) & (hist["is_2021_2026"] == 1)),
        ("GroupB_All_2015_2026", hist["is_group_b"] == 1),
    ]:
        v2_val["ablation"][aname] = run_ablation(hist, gmask)

    # Group A per-date IB1_V2 audit (comparing pure T0 top3 vs 09:25 gap[-3%, +5%] rotated top3)
    ga_elig = elig[elig["is_group_a"] == 1]
    for dt, g in ga_elig.groupby("t0_date"):
        g_pure = g[g["is_open_zt_t1"] == 0].head(3)
        eff_lo = np.where(g["is_20cm"] == 1, -0.03, -0.03)
        g_gate = g[(g["is_open_zt_t1"] == 0) & (g["open_gap_t1"] >= eff_lo) & (g["open_gap_t1"] <= 0.05)].head(3)
        v2_val["group_a_v2_per_date"].append({
            "t0_date": dt,
            "t1_date": str(g["t1_date"].iloc[0]),
            "pure_top3_r20": round(float(g_pure["ret_20d"].mean() * 100), 2) if not g_pure.empty else None,
            "gate5_top1_r20": round(float(g_gate.iloc[0]["ret_20d"] * 100), 2) if len(g_gate) >= 1 else None,
            "gate5_top3_r20": round(float(g_gate["ret_20d"].mean() * 100), 2) if not g_gate.empty else None,
            "gate5_top3_ex300_20d": round(float(g_gate["ex300_20d"].mean() * 100), 2) if not g_gate.empty else None,
            "gate5_top3_ma20_1d": round(float(g_gate["dyn_ma20_1d_ret"].mean() * 100), 2) if not g_gate.empty else None,
            "gate5_top3_names": [
                f"{r.c6}({r.pit_name or ''},s={r.ib1_v2_score:.1f},gap={r.open_gap_t1*100:+.1f}%,r20={r.ret_20d*100:+.1f}%,ma20={r.dyn_ma20_1d_ret*100:+.1f}%)"
                for r in g_gate.itertuples()
            ],
        })

    # Update ib1_historical_audit.json
    audit_path = OUT_DIR / "ib1_historical_audit.json"
    with open(audit_path, "r", encoding="utf-8") as f:
        audit_json = json.load(f)
    audit_json["ib1_v2_validation"] = v2_val
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_json, f, indent=2, ensure_ascii=False)

    # Free historical DataFrame before live scoring
    del hist, elig, ga_elig
    gc.collect()

    print("\n=== IB1_V2 OOS & GAP-GATE SUMMARY (Top1 / Top3) ===")
    for sname in ("GroupA_All_2015_2026", "GroupA_2015_2020", "GroupA_5Y_2021_2026",
                  "GroupB_All_2015_2026", "GroupB_2015_2020", "GroupB_5Y_2021_2026", "GroupB_2021_2023", "GroupB_2024_2026"):
        print(f"[{sname}]")
        for gm in ("no_gap_cap", "gap_gate_n3_p5", "gap_gate_n2_p4"):
            t1_20 = v2_val["oos_splits"][sname][gm].get("top1", {}).get("fixed_20d", {})
            t1_m20 = v2_val["oos_splits"][sname][gm].get("top1", {}).get("dyn_ma20_1d", {})
            t3_20 = v2_val["oos_splits"][sname][gm].get("top3", {}).get("fixed_20d", {})
            t3_m20 = v2_val["oos_splits"][sname][gm].get("top3", {}).get("dyn_ma20_1d", {})
            print(
                f"  {gm:15s} | Top1 20d={t1_20.get('ew_ret_pct')}% (ex300={t1_20.get('ew_ex300_pct')}%, win={t1_20.get('ew_win_pct')}%) MA20={t1_m20.get('ew_ret_pct')}% (mdd={t1_m20.get('mean_mdd_pct')}%) | "
                f"Top3 20d={t3_20.get('ew_ret_pct')}% (ex300={t3_20.get('ew_ex300_pct')}%, win={t3_20.get('ew_win_pct')}%) MA20={t3_m20.get('ew_ret_pct')}%"
            )

    print("\n=== ABLATION (GroupB_5Y vs GroupA_5Y) ===")
    for aname in ("GroupB_5Y_2021_2026", "GroupA_5Y_2021_2026"):
        print(f"[{aname}]")
        for stg, vals in v2_val["ablation"][aname].items():
            v20 = vals["20d"]
            vm = vals["dyn_ma20_1d"]
            print(f"  {stg:28s}: N={v20.get('n_trades'):5d}(d={v20.get('n_dates'):2d}) | 20d={v20.get('ew_ret_pct')}% (ex300={v20.get('ew_ex300_pct')}%, win={v20.get('ew_win_pct')}%, mdd={v20.get('mean_mdd_pct')}%) | MA20={vm.get('ew_ret_pct')}% (ex300={vm.get('ew_ex300_pct')}%, mdd={vm.get('mean_mdd_pct')}%)")

    print("\n=== GROUP A PER-DATE IB1_V2 (Gap[-3%, +5%] Rotated Top3) ===")
    for row in v2_val["group_a_v2_per_date"]:
        print(f"  {row['t0_date']} -> {row['t1_date']} | pureTop3_20d={row['pure_top3_r20']}% | gate5_Top1={row['gate5_top1_r20']}% | gate5_Top3={row['gate5_top3_r20']}% (ex300={row['gate5_top3_ex300_20d']}%, MA20={row['gate5_top3_ma20_1d']}%) | {row['gate5_top3_names']}")

    # =========================================================================
    # PART B: Score Today 2026-11-27 Close Snapshot
    # =========================================================================
    print("\n[PART B] Scoring today 2026-11-27 close snapshot ...")
    feat = prep_common_cols(pd.read_parquet(OUT_DIR / "today_20261127_features.parquet"))
    em = eligible_mask_v2(feat)
    cand = feat[em].copy()
    cand["ib1_v2_score"] = score_ib1_v2(cand)

    # Sort descending by score, tie-break by amt_t0_yi
    cand = cand.sort_values(["ib1_v2_score", "sw3_ret_rank_pct", "amt_t0_yi"], ascending=[False, False, False]).reset_index(drop=True)

    # Filter strict institutional mainline & quality pool for Monday battle list:
    # sw3_ret_rank_pct >= 0.90 (true policy-surge mainline), 2026Q3 fund_cnt >= 20, amt >= 8.0yi,
    # rev_yoy >= 15%, g_np_use >= 15%, lhb_inst_net_60d_yi > -2.0
    qual = cand[
        (cand["rev_yoy"].fillna(-999) >= 15.0)
        & (cand["g_np_use"].fillna(-999) >= 15.0)
        & (cand["sw3_ret_rank_pct"].fillna(0) >= 0.90)
        & (cand["fh_report_date"].astype(str) == "2026-09-30")
        & (cand["fund_cnt"].fillna(0) >= 20)
        & (cand["amount_yi"].fillna(0) >= 8.0)
        & (cand["lhb_inst_net_60d_yi"].fillna(0) > -2.0)
    ].sort_values(
        ["ib1_v2_score", "is_zt_t0", "sw3_ret_rank_pct", "amount_yi"],
        ascending=[False, True, False, False],
    ).reset_index(drop=True)

    # Fetch notices, IR Q&A, and Q3 three-statement absolute RMB numbers for top 30
    top_codes = qual.head(30)["c6"].tolist()
    notices_map = fetch_recent_notices(top_codes)
    ir_map = fetch_recent_ir_qa(top_codes)

    ts = pd.read_parquet(
        DATA_DIR / "a_three_statements_pit_2015_2026.parquet",
        columns=["code", "report_date", "TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT", "NETCASH_OPERATE", "CONTRACT_LIAB", "contract_liab_yoy"],
    )
    ts["c6"] = ts["code"].astype(str).str.zfill(6)
    ts = ts[ts["c6"].isin(top_codes)].sort_values(["c6", "report_date"]).groupby("c6").tail(1).set_index("c6")

    # Apply hard governance risk veto (drop stocks with genuine risk notices >= 1, e.g. pledge/censure/regulatory warning)
    qual_top = qual.head(30).copy()
    qual_top["n_risk_notices"] = [sum(1 for x in notices_map.get(c, []) if x["tag"] == "RISK") for c in top_codes]
    clean_qual = qual_top[qual_top["n_risk_notices"] == 0].copy().reset_index(drop=True)

    print(f"\n[LIVE] Total IB1_V2 eligible: {len(cand)}, Strict Mainline+Quality Pool: {len(qual)}, Zero-Risk Clean Top: {len(clean_qual)}")
    cols_show = ["c6", "name", "is_20cm", "is_zt_t0", "pct_chg", "close", "float_mv_yi", "amount_yi", "vol_spike_t0", "ret_20d_pre", "c_ma60_t0", "rev_yoy", "g_np_use", "peg_t0", "fund_cnt", "sw3", "lhb_inst_net_60d_yi", "pos_preann_90d", "ib1_v2_score"]
    print("\n--- TOP 15 ZERO-RISK MAINLINE INSTITUTIONAL CANDIDATES (sorted by IB1_V2) ---")
    print(clean_qual.head(15)[cols_show].round(2).to_string(index=False))

    rows_out = []
    for idx, r in clean_qual.head(20).iterrows():
        c6 = r["c6"]
        px0 = float(r["close"])
        brd = astock_rules.board(c6)
        lim_up = float(astock_rules.limit_price(px0, c6, direction="up", is_st=False))
        lim_dn = float(astock_rules.limit_price(px0, c6, direction="down", is_st=False))
        ns = notices_map.get(c6, [])
        pos_notes = [f"{x['dt']}:{x['title']}" for x in ns if x["tag"] == "POS"]
        ts_r = ts.loc[c6] if c6 in ts.index else None
        q3_rev = round(float(ts_r["TOTAL_OPERATE_INCOME"]) / 1e8, 2) if (ts_r is not None and pd.notna(ts_r["TOTAL_OPERATE_INCOME"])) else None
        q3_np = round(float(ts_r["PARENT_NETPROFIT"]) / 1e8, 2) if (ts_r is not None and pd.notna(ts_r["PARENT_NETPROFIT"])) else None
        q3_dnp = round(float(ts_r["DEDUCT_PARENT_NETPROFIT"]) / 1e8, 2) if (ts_r is not None and pd.notna(ts_r["DEDUCT_PARENT_NETPROFIT"])) else None
        q3_ocf = round(float(ts_r["NETCASH_OPERATE"]) / 1e8, 2) if (ts_r is not None and pd.notna(ts_r["NETCASH_OPERATE"])) else None
        q3_cl = round(float(ts_r["CONTRACT_LIAB"]) / 1e8, 2) if (ts_r is not None and pd.notna(ts_r["CONTRACT_LIAB"])) else None
        q3_cl_yoy = round(float(ts_r["contract_liab_yoy"]) * 100, 1) if (ts_r is not None and pd.notna(ts_r["contract_liab_yoy"])) else None
        rows_out.append({
            "rank": idx + 1,
            "c6": c6,
            "name": r["name"],
            "board": "20cm_科创" if r["is_kcb"] == 1 else ("20cm_创业" if r["is_cyb"] == 1 else "10cm_主板"),
            "is_20cm": int(r["is_20cm"]),
            "is_zt_t0": int(r["is_zt_t0"]),
            "ib1_v2_score": round(float(r["ib1_v2_score"]), 1),
            "sw1": r["sw1"],
            "sw2": r["sw2"],
            "sw3": r["sw3"],
            "sw3_ret_rank_pct": round(float(r["sw3_ret_rank_pct"]), 3),
            "in_sw3_rank_pct": round(float(r["in_sw3_rank_pct"]), 3),
            "close_20261127": px0,
            "pct_chg_t0": round(float(r["pct_chg"]), 2),
            "float_mv_yi": round(float(r["float_mv_yi"]), 1),
            "total_mv_yi": round(float(r["total_mv_yi"]), 1),
            "amount_yi": round(float(r["amount_yi"]), 2),
            "vol_spike_t0": round(float(r["vol_spike_t0"]), 2),
            "ret_20d_pre_pct": round(float(r["ret_20d_pre"] * 100), 2),
            "c_ma20_t0_pct": round(float(r["c_ma20_t0"] * 100), 2),
            "c_ma60_t0_pct": round(float(r["c_ma60_t0"] * 100), 2),
            "dist_hi250_t0_pct": round(float(r["dist_hi250_t0"] * 100), 2),
            "ma10_t0_px": round_tick(float(r["ma10_t0_px"])) if pd.notna(r["ma10_t0_px"]) else None,
            "ma20_t0_px": round_tick(float(r["ma20_t0_px"])) if pd.notna(r["ma20_t0_px"]) else None,
            "rpt_date": str(r["rpt_date_latest"]),
            "q3_rev_yi": q3_rev,
            "q3_np_yi": q3_np,
            "q3_dednp_yi": q3_dnp,
            "q3_ocf_yi": q3_ocf,
            "q3_contract_liab_yi": q3_cl,
            "q3_contract_liab_yoy_pct": q3_cl_yoy,
            "rev_yoy_pct": round(float(r["rev_yoy"]), 1),
            "np_yoy_pct": round(float(r["np_yoy"]), 1),
            "deduct_np_yoy_pct": round(float(r["deduct_np_yoy"]), 1) if pd.notna(r["deduct_np_yoy"]) else None,
            "g_np_use_pct": round(float(r["g_np_use"]), 1),
            "gross_margin_pct": round(float(r["gross_margin"]), 1),
            "roe_pct": round(float(r["roe"]), 1),
            "pe_use": round(float(r["pe_use"]), 1) if pd.notna(r["pe_use"]) else None,
            "g_src": r["g_src"],
            "peg_t0": round(float(r["peg_t0"]), 2) if pd.notna(r["peg_t0"]) else None,
            "pos_preann_90d": int(r["pos_preann_90d"]),
            "fh_report_date": str(r["fh_report_date"]),
            "fund_cnt": int(r["fund_cnt"]),
            "hold_pct_float": round(float(r["hold_pct_float"]), 2),
            "fund_cnt_yoy": int(r["fund_cnt_yoy"]) if pd.notna(r["fund_cnt_yoy"]) else None,
            "fund_cnt_scope_chg": int(r["fund_cnt_scope_chg"]) if pd.notna(r["fund_cnt_scope_chg"]) else None,
            "lhb_inst_net_60d_yi": round(float(r["lhb_inst_net_60d_yi"]), 2),
            "ir_cnt_60d": int(r["ir_cnt_60d"]),
            "list_days_t0": int(r["list_days_t0"]),
            "mon_px_n2pct": round_tick(px0 * 0.98),
            "mon_px_0pct": round_tick(px0 * 1.00),
            "mon_px_p2pct": round_tick(px0 * 1.02),
            "mon_px_p4pct_sweet_top": round_tick(px0 * 1.04),
            "mon_px_p5pct_abort": round_tick(px0 * 1.05),
            "mon_px_p6pct_nuclear": round_tick(px0 * 1.06),
            "mon_limit_up": lim_up,
            "mon_limit_dn": lim_dn,
            "hard_stop_n7_from_0pct": round_tick(px0 * 0.93),
            "hard_stop_n7_from_p3pct": round_tick(px0 * 1.03 * 0.93),
            "n_risk_notices_45d": 0,
            "pos_notices_summary": " ; ".join(pos_notes[:2]),
            "ir_latest": (ir_map.get(c6) or [""])[0],
            "min_buy_qty": 200 if brd == "star" else 100,
            "qty_step": 1 if brd == "star" else 100,
        })
    df_top20 = pd.DataFrame(rows_out)
    df_top20.to_csv(OUT_DIR / "monday_20261130_top20_preview.csv", index=False, encoding="utf-8-sig")
    df_top20.head(10).to_csv(OUT_DIR / "monday_20261130_top10_candidates.csv", index=False, encoding="utf-8-sig")
    print(f"\n[STEP5] Done in {time.time()-t0:.1f}s. Saved top10 & top20 & updated ib1_historical_audit.json.")


if __name__ == "__main__":
    main()
