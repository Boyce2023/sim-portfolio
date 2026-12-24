#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""m4_run_audit.py — Comprehensive D15 audit of ALL 8 pending strategies + TGB/ZSXQ/s_20cm_l2_inst:
  - Baseline (ALL / 2021-2024 / 2025 / 2026 OOS / E25_26 / strategy effective window)
  - Test A: sector_v4 Snapshot Test (TAGGED: 事后截面诊断)
  - Test B: Strict-PIT Fundamental-Business, Flow & Attention Upgrade Test (ZERO look-ahead)
No yfinance, no valuation multiples, never exclude losing non-ST stocks!
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock/rd_sector_v4_and_infoblind_20261223/w3_pending8_and_nearmiss"


def _load_hs300() -> tuple[dict[str, float], list[str]]:
    with open(SIM / "data/backtest_ssot/s62_5y_portfolio_ssot.pkl", "rb") as f:
        ssot = pickle.load(f)
    hmap = {str(k)[:10]: float(v) for k, v in ssot["hs300_map"].items()}
    return hmap, sorted(hmap.keys())


def _hs300_ret(hmap: dict[str, float], hkeys: list[str], lo: str, hi: str) -> float:
    """Exact HS300 gross factor across [lo, hi] using closest trading day <= lo and <= hi."""
    ks = [k for k in hkeys if k <= hi]
    if not ks:
        return 1.0
    end_k = ks[-1]
    ks0 = [k for k in hkeys if k <= lo]
    start_k = ks0[-1] if ks0 else hkeys[0]
    p0, p1 = hmap.get(start_k, np.nan), hmap.get(end_k, np.nan)
    if not (np.isfinite(p0) and np.isfinite(p1) and p0 > 0):
        return 1.0
    return float(p1 / p0)


def _sim_slots(df: pd.DataFrame, ret_col: str, n_slots: int = 1) -> tuple[int, float, float, float]:
    """Conservative slot simulation (exit_date < buy_date to avoid same-day overlap).
    Returns: (exec_n, comp_x, mdd_pct, wr_pct)
    """
    if df.empty:
        return 0, 1.0, 0.0, np.nan
    s = df.sort_values(["buy_date", "score", "code6"], ascending=[True, False, True])
    slot_free = [""] * n_slots
    slot_eq = [1.0 / n_slots] * n_slots
    rets = []
    # Track total portfolio equity at each chronological exit event
    events: list[tuple[str, int, float]] = []
    for r in s.itertuples(index=False):
        bd = str(r.buy_date)
        ed = str(r.exit_date)
        rv = float(getattr(r, ret_col))
        if not np.isfinite(rv):
            continue
        # Find first free slot strictly after previous exit
        chosen = -1
        for i in range(n_slots):
            if slot_free[i] < bd:
                chosen = i
                break
        if chosen < 0:
            continue
        slot_free[chosen] = ed
        rets.append(rv)
        events.append((ed, chosen, rv))

    if not rets:
        return 0, 1.0, 0.0, np.nan
    events.sort(key=lambda x: x[0])
    peak = 1.0
    mdd = 0.0
    for _, ch, rv in events:
        slot_eq[ch] *= max(0.01, 1.0 + rv)
        tot = sum(slot_eq)
        if tot > peak:
            peak = tot
        dd = tot / peak - 1.0
        if dd < mdd:
            mdd = dd
    comp = sum(slot_eq)
    wr = float(np.mean([1.0 if x > 0 else 0.0 for x in rets]) * 100.0)
    return len(rets), float(comp), float(mdd * 100.0), wr


def eval_d15(
    df: pd.DataFrame,
    hmap: dict[str, float],
    hkeys: list[str],
    ret_col: str = "net_ret_080",
    win_lo: str | None = None,
    win_hi: str | None = None,
) -> dict[str, Any]:
    if df.empty:
        return {"n": 0, "wr%": np.nan, "mean%": np.nan, "med%": np.nan,
                "ew_d%": np.nan, "ew_x": 1.0, "s1_n": 0, "s1_x": 1.0, "s1_mdd%": 0.0, "s1_wr%": np.nan,
                "s2_n": 0, "s2_x": 1.0, "s2_mdd%": 0.0, "hs300_x": 1.0, "s1_ex300_pp": 0.0, "s2_ex300_pp": 0.0}
    r = df[ret_col].dropna()
    n = len(r)
    ew_d = df.groupby("buy_date")[ret_col].mean()
    ew_x = float((1.0 + ew_d.clip(lower=-0.99)).prod()) if len(ew_d) else 1.0
    s1_n, s1_x, s1_mdd, s1_wr = _sim_slots(df, ret_col, 1)
    s2_n, s2_x, s2_mdd, _ = _sim_slots(df, ret_col, 2)
    lo = win_lo or str(df["buy_date"].min())
    hi = win_hi or str(df["exit_date"].max())
    hs = _hs300_ret(hmap, hkeys, lo, hi)
    return {
        "n": int(n),
        "wr%": round(float((r > 0).mean() * 100.0), 1),
        "mean%": round(float(r.mean() * 100.0), 2),
        "med%": round(float(r.median() * 100.0), 2),
        "ew_d%": round(float(ew_d.mean() * 100.0), 2),
        "ew_x": round(ew_x, 3),
        "s1_n": s1_n,
        "s1_x": round(s1_x, 3),
        "s1_mdd%": round(s1_mdd, 1),
        "s1_wr%": round(s1_wr, 1) if np.isfinite(s1_wr) else np.nan,
        "s2_n": s2_n,
        "s2_x": round(s2_x, 3),
        "s2_mdd%": round(s2_mdd, 1),
        "hs300_x": round(hs, 3),
        "s1_ex300_pp": round((s1_x - hs) * 100.0, 1),
        "s2_ex300_pp": round((s2_x - hs) * 100.0, 1),
    }


def _apply_eff_mask(sid: str, df: pd.DataFrame) -> pd.DataFrame:
    """Return strategy's exact catalog effective window subset."""
    if sid == "s_duli_20cm_26_trans":
        return df[df["buy_date"] >= "2026-07-01"]
    if sid == "s_y5_washout":
        return df[(df["buy_date"] >= "2025-01-01") & (df["t1_mkt_t"].fillna(0) >= 1.1)]
    if sid == "s_c1_deepdip":
        m = (df["buy_date"] >= "2025-01-01") & (df["t1_mkt_t"].fillna(0) >= 1.3)
        if "ex_t1_dt_cnt" in df.columns:
            m = m & (pd.to_numeric(df["ex_t1_dt_cnt"], errors="coerce").fillna(0) >= 10)
        return df[m]
    if sid == "s_core30_ma5_watch":
        return df[df["buy_date"] >= "2026-11-01"]
    if sid == "s_proto_a_3to4_watch":
        return df[df["buy_date"] >= "2026-07-01"]
    return df


def _run_suite(df: pd.DataFrame, hmap, hkeys, sid: str, scope_lbl: str, fee_col: str,
               filters: list[tuple[str, str, Callable[[pd.DataFrame], pd.Series]]]) -> list[dict[str, Any]]:
    rows = []
    if df.empty:
        return rows
    lo, hi = str(df["buy_date"].min()), str(df["exit_date"].max())
    base_m = eval_d15(df, hmap, hkeys, fee_col, lo, hi)
    for tag, kind, fn in filters:
        try:
            mask = fn(df).fillna(False).astype(bool)
        except Exception:
            continue
        sub = df[mask]
        m = eval_d15(sub, hmap, hkeys, fee_col, lo, hi)
        rows.append({
            "strategy_id": sid,
            "scope": scope_lbl,
            "fee": fee_col,
            "test_kind": kind,
            "filter": tag,
            "kept_pct": round(len(sub) / max(1, len(df)) * 100.0, 1),
            "d_mean_pp": round((m["mean%"] - base_m["mean%"]) if (m["n"] > 0 and base_m["n"] > 0) else 0.0, 2),
            "d_wr_pp": round((m["wr%"] - base_m["wr%"]) if (m["n"] > 0 and base_m["n"] > 0) else 0.0, 1),
            "d_s1_x": round(m["s1_x"] - base_m["s1_x"], 3),
            "d_s2_x": round(m["s2_x"] - base_m["s2_x"], 3),
            **m,
        })
    return rows


def main() -> None:
    hmap, hkeys = _load_hs300()
    trades = pd.read_parquet(OUT_DIR / "all_pending_and_attn_trades.parquet")
    v4 = pd.read_parquet(OUT_DIR / "sector_v4_master_map.parquet")
    pit = pd.read_parquet(OUT_DIR / "pit_features_joined.parquet")

    df = trades.merge(v4, on="code6", how="left").merge(pit, on=["code6", "sig_date"], how="left")
    df["v4_bucket"] = df["v4_bucket"].fillna("NOT_IN_V4")
    df["v4_is_core"] = df["v4_is_core"].fillna(False)
    df["v4_capital_style"] = df["v4_capital_style"].fillna("NOT_IN_V4")
    # Save master joined table for inspection / downstream checks
    df.to_parquet(OUT_DIR / "master_joined_trades.parquet", index=False)

    # 1. Baseline multi-window table (ALL / 2021-2024 / 2025 / 2026 OOS / 25-26 / EFF_WIN)
    base_rows = []
    windows = [
        ("ALL", None, None),
        ("2021_2024", "2021-01-01", "2024-12-31"),
        ("2025", "2025-01-01", "2025-12-31"),
        ("2026_OOS", "2026-01-01", "2026-12-31"),
        ("2025_2026", "2025-01-01", "2026-12-31"),
    ]
    for sid, g in df.groupby("strategy_id", sort=False):
        for fee in ("net_ret_080", "net_ret_120"):
            for wnm, lo, hi in windows:
                sub = g if lo is None else g[(g["buy_date"] >= lo) & (g["buy_date"] <= hi)]
                if sub.empty:
                    continue
                m = eval_d15(sub, hmap, hkeys, fee, lo or str(sub["buy_date"].min()), hi or str(sub["exit_date"].max()))
                base_rows.append({"strategy_id": sid, "window": wnm, "fee": fee, **m})
            eff = _apply_eff_mask(sid, g)
            if not eff.empty:
                m = eval_d15(eff, hmap, hkeys, fee, str(eff["buy_date"].min()), str(eff["exit_date"].max()))
                base_rows.append({"strategy_id": sid, "window": "EFF_WIN", "fee": fee, **m})
        # Extra check for s_c1_deepdip: full 5Y dt>=10 vs 2025+ >=1.3T
        if sid == "s_c1_deepdip" and "ex_t1_dt_cnt" in g.columns:
            dt10 = g[pd.to_numeric(g["ex_t1_dt_cnt"], errors="coerce").fillna(0) >= 10]
            for fee in ("net_ret_080", "net_ret_120"):
                m = eval_d15(dt10, hmap, hkeys, fee)
                base_rows.append({"strategy_id": sid, "window": "ALL_DT10", "fee": fee, **m})
        # Extra check for s_y5_washout: full 5Y >=1.1T
        if sid == "s_y5_washout":
            t11 = g[g["t1_mkt_t"].fillna(0) >= 1.1]
            for fee in ("net_ret_080", "net_ret_120"):
                m = eval_d15(t11, hmap, hkeys, fee)
                base_rows.append({"strategy_id": sid, "window": "ALL_GE11T", "fee": fee, **m})

    base_df = pd.DataFrame(base_rows)
    base_df.to_csv(OUT_DIR / "baseline_multiwindow_d15.csv", index=False)

    # 2. Test A — sector_v4 Snapshot Filters (TAGGED: 事后截面诊断)
    v4_filters: list[tuple[str, str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("BASE", "V4_SNAPSHOT_POSTHOC", lambda d: pd.Series(True, index=d.index)),
        ("V4_EX_BAD(drop_EXCL_MICRO_ST)", "V4_SNAPSHOT_POSTHOC", lambda d: ~d["v4_bucket"].isin(["EXCLUDED_ONLY", "MICROCAP", "ST_DELIST"])),
        ("V4_CORE_ONLY(SINGLE+DUAL)", "V4_SNAPSHOT_POSTHOC", lambda d: d["v4_bucket"].isin(["CORE_SINGLE", "CORE_DUAL"])),
        ("V4_CORE_DUAL_ONLY", "V4_SNAPSHOT_POSTHOC", lambda d: d["v4_bucket"] == "CORE_DUAL"),
        ("V4_CORE_SINGLE_ONLY", "V4_SNAPSHOT_POSTHOC", lambda d: d["v4_bucket"] == "CORE_SINGLE"),
        ("V4_EXCLUDED_ONLY", "V4_SNAPSHOT_POSTHOC", lambda d: d["v4_bucket"] == "EXCLUDED_ONLY"),
        ("V4_MICROCAP", "V4_SNAPSHOT_POSTHOC", lambda d: d["v4_bucket"] == "MICROCAP"),
        ("V4_NOT_IN_V4", "V4_SNAPSHOT_POSTHOC", lambda d: d["v4_bucket"] == "NOT_IN_V4"),
        ("V4_STYLE_INST_WHITEHORSE", "V4_SNAPSHOT_POSTHOC", lambda d: d["v4_capital_style"] == "INST_WHITEHORSE"),
        ("V4_STYLE_YOUZI_ELASTIC", "V4_SNAPSHOT_POSTHOC", lambda d: d["v4_capital_style"] == "YOUZI_ELASTIC"),
        ("V4_STYLE_MIXED_CORE", "V4_SNAPSHOT_POSTHOC", lambda d: d["v4_capital_style"] == "MIXED_CORE"),
        ("V4_EX_CORR60_GE045", "V4_SNAPSHOT_POSTHOC", lambda d: d["v4_ex_corr60"] >= 0.45),
        ("V4_EX_CORR60_LT030", "V4_SNAPSHOT_POSTHOC", lambda d: d["v4_ex_corr60"] < 0.30),
        ("V4_REV_YOY26_GT0", "V4_SNAPSHOT_POSTHOC", lambda d: d["v4_rev_yoy26"] > 0),
        ("V4_REV_YOY26_GE20", "V4_SNAPSHOT_POSTHOC", lambda d: d["v4_rev_yoy26"] >= 20),
        ("V4_DIAG_LOSS26_TRUE", "V4_DIAG_ONLY_NO_BAN", lambda d: d["v4_is_loss26"] == True),
        ("V4_DIAG_LOSS26_FALSE", "V4_DIAG_ONLY_NO_BAN", lambda d: d["v4_is_loss26"] == False),
    ]

    # 3. Test B — Strict PIT Fundamental-Business, Flow & Attention Filters (ZERO look-ahead)
    pit_filters: list[tuple[str, str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("BASE", "STRICT_PIT", lambda d: pd.Series(True, index=d.index)),
        ("PIT_MAINOP_TOP1_GE60", "STRICT_PIT", lambda d: d["pit_mainop_top1_pct"] >= 0.60),
        ("PIT_MAINOP_TOP1_GE80", "STRICT_PIT", lambda d: d["pit_mainop_top1_pct"] >= 0.80),
        ("PIT_MAINOP_TOP1_LT40", "STRICT_PIT", lambda d: d["pit_mainop_top1_pct"] < 0.40),
        ("PIT_EMERGING_ADD_1Y", "STRICT_PIT", lambda d: d["pit_emerging_add_1y"] == True),
        ("PIT_IR_MENTION_90D_GE1", "STRICT_PIT", lambda d: d["pit_ir_mention_90d"] >= 1),
        ("PIT_IR_MENTION_90D_0", "STRICT_PIT", lambda d: d["pit_ir_mention_90d"] == 0),
        ("PIT_EX_CORR60_GE040", "STRICT_PIT", lambda d: d["pit_ind_ex_corr60"] >= 0.40),
        ("PIT_EX_CORR60_GE050", "STRICT_PIT", lambda d: d["pit_ind_ex_corr60"] >= 0.50),
        ("PIT_EX_CORR60_LT025", "STRICT_PIT", lambda d: d["pit_ind_ex_corr60"] < 0.25),
        ("PIT_FUND_CNT_GE5", "STRICT_PIT", lambda d: d["pit_fund_cnt_strict_pit"] >= 5),
        ("PIT_FUND_CNT_GE1", "STRICT_PIT", lambda d: d["pit_fund_cnt_strict_pit"] >= 1),
        ("PIT_FUND_CNT_0", "STRICT_PIT", lambda d: d["pit_fund_cnt_strict_pit"].fillna(0) == 0),
        ("PIT_REAL_MCAP_GE30Y", "STRICT_PIT", lambda d: d["pit_real_free_mcap_yi"] >= 30.0),
        ("PIT_REAL_MCAP_GE50Y", "STRICT_PIT", lambda d: d["pit_real_free_mcap_yi"] >= 50.0),
        ("PIT_REAL_MCAP_LT20Y", "STRICT_PIT", lambda d: d["pit_real_free_mcap_yi"] < 20.0),
        ("PIT_REV_YOY_GT0", "STRICT_PIT", lambda d: d["pit_rev_yoy"] > 0),
        ("PIT_REV_YOY_GE20", "STRICT_PIT", lambda d: d["pit_rev_yoy"] >= 20.0),
        ("PIT_REV_ACCEL_GT0", "STRICT_PIT", lambda d: d["pit_rev_accel"] > 0),
        ("PIT_GM_CHG_GT0", "STRICT_PIT", lambda d: d["pit_gm_chg"] > 0),
        ("PIT_NP_TURNAROUND", "STRICT_PIT", lambda d: d["pit_np_turnaround"] == True),
        ("PIT_DIAG_LOSS_TRUE", "PIT_DIAG_ONLY_NO_BAN", lambda d: d["pit_is_loss"] == True),
        ("PIT_DIAG_LOSS_FALSE", "PIT_DIAG_ONLY_NO_BAN", lambda d: d["pit_is_loss"] == False),
        ("PIT_SURVEY_90D_GE10", "STRICT_PIT_ATTN", lambda d: d["pit_survey_org_90d"] >= 10),
        ("PIT_HOLDER_CHG_LT0", "STRICT_PIT_ATTN", lambda d: d["pit_holder_chg_pct"] < 0),
        ("PIT_BT_INST_BUY_20D", "STRICT_PIT_ATTN", lambda d: d["pit_bt_inst_buy_20d"] >= 1),
    ]

    v4_rows, pit_rows = [], []
    for sid, g in df.groupby("strategy_id", sort=False):
        scopes = [("ALL", g)]
        if sid in ("s_y5_washout", "s_c1_deepdip", "s_core30_ma5_watch", "s_proto_a_3to4_watch", "s_duli_20cm_26_trans"):
            eff = _apply_eff_mask(sid, g)
            if len(eff) >= 10 and len(eff) != len(g):
                scopes.append(("EFF_WIN", eff))
        if (g["buy_date"] >= "2025-01-01").sum() >= 15 and (g["buy_date"] < "2025-01-01").sum() >= 15:
            scopes.append(("2025_2026", g[g["buy_date"] >= "2025-01-01"]))
        for sc_nm, sub in scopes:
            v4_rows.extend(_run_suite(sub, hmap, hkeys, sid, sc_nm, "net_ret_080", v4_filters))
            v4_rows.extend(_run_suite(sub, hmap, hkeys, sid, sc_nm, "net_ret_120", v4_filters))
            pit_rows.extend(_run_suite(sub, hmap, hkeys, sid, sc_nm, "net_ret_080", pit_filters))
            pit_rows.extend(_run_suite(sub, hmap, hkeys, sid, sc_nm, "net_ret_120", pit_filters))

    pd.DataFrame(v4_rows).to_csv(OUT_DIR / "test_a_sector_v4_snapshot.csv", index=False)
    pd.DataFrame(pit_rows).to_csv(OUT_DIR / "test_b_strict_pit_upgrades.csv", index=False)

    print(f"[m4] DONE. baseline={len(base_df)} rows, testA_v4={len(v4_rows)} rows, testB_pit={len(pit_rows)} rows")
    # Print concise baseline overview (120bps)
    b120 = base_df[base_df["fee"] == "net_ret_120"][["strategy_id", "window", "n", "wr%", "mean%", "med%", "ew_d%", "s1_x", "s1_mdd%", "s2_x", "s2_mdd%", "hs300_x", "s1_ex300_pp"]]
    print("\n=== BASELINE 120bps ===")
    print(b120.to_string(index=False))


if __name__ == "__main__":
    main()
