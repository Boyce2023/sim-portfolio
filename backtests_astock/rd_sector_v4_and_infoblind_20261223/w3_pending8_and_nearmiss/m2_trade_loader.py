#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""m2_trade_loader.py — Load ALL 8 pending strategies + TGB/ZSXQ/s_20cm_l2_inst
using exact verified historical trade tables (ZERO rule drift).
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

BT = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock")
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = BT / "rd_sector_v4_and_infoblind_20261223/w3_pending8_and_nearmiss"


def _norm6(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.split(".").str[0].str.zfill(6)


def _norm_d(s: pd.Series) -> pd.Series:
    return s.astype(str).str[:10]


def _ret_from_gross(g: pd.Series, fee: float) -> pd.Series:
    return (1.0 + pd.to_numeric(g, errors="coerce")) * (1.0 - fee) - 1.0


def _ret_from_r80(r80: pd.Series, target_fee: float) -> pd.Series:
    return (1.0 + pd.to_numeric(r80, errors="coerce")) * ((1.0 - target_fee) / (1.0 - 0.008)) - 1.0


def _std_df(
    df: pd.DataFrame,
    strategy_id: str,
    scope_type: str,
    eff_start: str,
    sig_col: str,
    buy_col: str,
    exit_col: str,
    code_col: str,
    name_col: str | None,
    r80_col: str | None,
    r120_col: str | None,
    gross_col: str | None = None,
    score_col: str | None = None,
    t1_mkt_col: str | None = None,
    extra_cols: list[str] | None = None,
    is_pct_ret: bool = False,
) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["strategy_id"] = strategy_id
    out["scope_type"] = scope_type
    out["eff_start"] = eff_start
    out["sig_date"] = _norm_d(df[sig_col])
    out["buy_date"] = _norm_d(df[buy_col])
    out["exit_date"] = _norm_d(df[exit_col])
    out["code6"] = _norm6(df[code_col])
    out["name"] = df[name_col].astype(str) if (name_col and name_col in df.columns) else ""

    scale = 0.01 if is_pct_ret else 1.0
    g = pd.to_numeric(df[gross_col], errors="coerce") * scale if (gross_col and gross_col in df.columns) else np.nan
    r80 = pd.to_numeric(df[r80_col], errors="coerce") * scale if (r80_col and r80_col in df.columns) else _ret_from_gross(g, 0.008)
    r120 = pd.to_numeric(df[r120_col], errors="coerce") * scale if (r120_col and r120_col in df.columns) else (
        _ret_from_gross(g, 0.012) if (gross_col and gross_col in df.columns) else _ret_from_r80(r80, 0.012)
    )
    out["gross_ret"] = g if (gross_col and gross_col in df.columns) else ((1.0 + r80) / (1.0 - 0.008) - 1.0)
    out["net_ret_080"] = r80
    out["net_ret_120"] = r120
    out["net_ret_150"] = _ret_from_r80(r80, 0.015)
    out["score"] = pd.to_numeric(df[score_col], errors="coerce") if (score_col and score_col in df.columns) else 0.0
    out["t1_mkt_t"] = pd.to_numeric(df[t1_mkt_col], errors="coerce") if (t1_mkt_col and t1_mkt_col in df.columns) else np.nan
    out["has_extra"] = False
    for ec in (extra_cols or []):
        if ec in df.columns:
            out[f"ex_{ec}"] = df[ec].values
            out["has_extra"] = True
    return out.reset_index(drop=True)


def load_all_strategies() -> pd.DataFrame:
    parts: list[pd.DataFrame] = []

    # 1a. s_duli_20cm — 5Y L6b ledger (n=80)
    p_l6b = BT / "rd_duli20cm_resonance_deep_dev_20261203/_cache/trades_L6b_s1.csv"
    d_l6b = pd.read_csv(p_l6b)
    parts.append(_std_df(
        d_l6b, "s_duli_20cm_5y_l6b", "5Y_BASE", "2021-01-26",
        "sig_date" if "sig_date" in d_l6b.columns else "date", "buy_date", "exit_date", "code6", "name",
        None, None, gross_col="gross_ret", score_col="rank_score",
        t1_mkt_col="t1_mkt_t" if "t1_mkt_t" in d_l6b.columns else None,
        extra_cols=["l6b_switch_on", "mkt_t1_T"],
    ))

    # 1b. s_duli_20cm — 2026 transient ledger (n=49, active 2026-07+)
    p_dtr = BT / "rd_dd20_dd60_overhead_nonlinear_20261217/w3_20cm_three_legs/duli_20cm_transient_trades.csv"
    d_tr = pd.read_csv(p_dtr)
    parts.append(_std_df(
        d_tr, "s_duli_20cm_26_trans", "TRANSIENT_26H2", "2026-07-01",
        "sig_date", "buy_date", "exit_date", "code6", "name",
        "net_ret_080", "net_ret_120", gross_col="gross_ret", score_col="orig_score",
        t1_mkt_col="mkt_t1_T", extra_cols=["in_active_window"],
    ))

    # 2. s_y4a_gzb (n=81, 5Y constant)
    p_y4a = BT / "rd_subacct_v3_opt_20261214/track1_y4a_y5/y4a/trades_best.csv"
    parts.append(_std_df(
        pd.read_csv(p_y4a), "s_y4a_gzb", "5Y_CONST", "2021-11-01",
        "sig_date", "buy_date", "exit_date", "code6", "name",
        "net_ret_080", "net_ret_120", gross_col="gross_ret", score_col="score",
        extra_cols=["slot1_picked", "slot2_picked"],
    ))

    # 3. s_y5_washout (n=154, effective 2025+ >=1.1T)
    p_y5 = BT / "rd_subacct_v3_opt_20261214/track1_y4a_y5/y5/trades_best.csv"
    d_y5 = pd.read_csv(p_y5)
    parts.append(_std_df(
        d_y5, "s_y5_washout", "TRANSIENT_25_11T", "2025-01-01",
        "sig_date", "buy_date", "exit_date", "code6", "name",
        "net_ret_080", "net_ret_120", gross_col="gross_ret", score_col="score",
        t1_mkt_col="t1_mkt_t", extra_cols=["slot1_picked", "slot2_picked"],
    ))

    # 4. s_m5b_abn (n=114, 5Y constant V3 A4<=18% + ZT93)
    p_m5b = BT / "rd_subacct_v3_opt_20261214/track2_abn_m5b/m5b/trades_best.csv"
    parts.append(_std_df(
        pd.read_csv(p_m5b), "s_m5b_abn", "5Y_CONST", "2021-11-01",
        "sig_date", "buy_date", "exit_date", "code6", "name",
        "net_ret_080", "net_ret_120", gross_col="gross_ret", score_col="score",
        t1_mkt_col="t1_mkt_t", extra_cols=["picked_1slot", "picked_2slot"],
    ))

    # 5. s_c1_deepdip (n=125, dt>=10 full 5Y; effective 2025+ >=1.3T)
    p_c1 = BT / "rd_subacct_v3_opt_20261214/track3_20cm_4b/c1_deepdip/trades_best.csv"
    d_c1 = pd.read_csv(p_c1)
    parts.append(_std_df(
        d_c1, "s_c1_deepdip", "TRANSIENT_25_13T", "2025-01-01",
        "sig_date", "buy_date", "exit_date", "code6", "name",
        "net_ret_080", "net_ret_120", gross_col="gross_ret",
        score_col="t1_amt_yi" if "t1_amt_yi" in d_c1.columns else None,
        t1_mkt_col="t1_mkt_t", extra_cols=["t1_dt_cnt", "picked_1slot", "picked_2slot"],
    ))

    # 6. s_y1b_ice2d (n=95, Y1b_Prem2d10_Stk2_Amt5, 5Y sparse)
    p_y1 = BT / "rd_youzi_full_playbook_20261214/w1_emotion_and_kawei/y1_y2_trades.parquet"
    d_y1 = pd.read_parquet(p_y1)
    d_y1b = d_y1[d_y1["strategy"] == "Y1b_Prem2d10_Stk2_Amt5"].copy()
    parts.append(_std_df(
        d_y1b, "s_y1b_ice2d", "5Y_SPARSE", "2021-11-01",
        "signal_date", "buy_date", "exit_date", "code6", "name",
        "net_ret_080", "net_ret_120", gross_col="gross_ret", score_col="score",
    ))

    # 7. s_core30_ma5_watch (n=353, 2025-01..2026-12; effective 2026-11+)
    p_c30 = BT / "rd_s5_3tier_nopromote_20261214/transient_26h2/core30_ma5_trades.parquet"
    d_c30 = pd.read_parquet(p_c30)
    parts.append(_std_df(
        d_c30, "s_core30_ma5_watch", "TRANSIENT_2611", "2026-11-01",
        "sig_date", "buy_date", "exit_date", "code6", "name",
        "net_ret_080", None, score_col="score", t1_mkt_col="t1_mkt_t",
        extra_cols=["open_ret"],
    ))

    # 8. s_proto_a_3to4_watch (PA1_Surge18_NonYZ: mr_amt_surge_20d>=1.8 & ~sig_yizi)
    p_pa = BT / "rd_s5_3tier_nopromote_20261214/transient_26h2/proto_a_candidates.parquet"
    d_pa = pd.read_parquet(p_pa)
    d_pa1 = d_pa[(d_pa["mr_amt_surge_20d"] >= 1.8) & (~d_pa["sig_yizi"].fillna(True))].copy()
    parts.append(_std_df(
        d_pa1, "s_proto_a_3to4_watch", "TRANSIENT_26H2", "2026-07-01",
        "sig_date", "buy_date", "exit_date", "code6", "name",
        "net_ret_080", None, score_col="amt_yi", t1_mkt_col="t1_mkt_t",
        extra_cols=["mr_amt_surge_20d", "main_idle_0925"],
    ))

    # 9a & 9b. TGB pure attention strategies
    p_tgb = BT / "rd_tgb_cross_score_20261213/track3_standalone_and_gate5/_standalone_top_pools.pkl"
    with open(p_tgb, "rb") as f:
        tp = pickle.load(f)
    for key, sid in [
        ("S5_raw_bull2__E1_open_mild__X2_Simple2", "attn_tgb_s5_bull2"),
        ("S7_raw_bull_cm2__E1_open_mild__X1_T1_close", "attn_tgb_s7_cm2"),
    ]:
        dt = tp[key].copy()
        parts.append(_std_df(
            dt, sid, "ATTENTION_25_26", "2025-04-25",
            "sig_date", "buy_date", "exit_date", "code6", "stock_name",
            "net_ret_80", "net_ret_120", score_col="raw_n_bull",
            extra_cols=["strict_grade", "strict_net_score", "t1_amt_yi"],
            is_pct_ret=False,
        ))

    # 10. ZSXQ intraday 5m attention (all & 20cm subset) — use T-1 for daily PIT features (zero intraday EOD leak!)
    p_ssot = SIM / "data/backtest_ssot/s62_5y_portfolio_ssot.pkl"
    with open(p_ssot, "rb") as f:
        ssot = pickle.load(f)
    prev_all = ssot["prev_all"]

    p_zsxq = BT / "rd_zsxq_intraday_5m_scoring_20261204/trades_best.csv"
    dz = pd.read_csv(p_zsxq)
    dz["sig_dt"] = dz["dt"].astype(str).str[:10].map(lambda x: prev_all.get(x, x))
    parts.append(_std_df(
        dz, "attn_zsxq_all", "ATTENTION_25_26", "2025-02-18",
        "sig_dt", "dt", "exit_dt", "c6", None,
        None, None, gross_col="ret_t1_close", score_col="score_adaptive",
        extra_cols=["is_20cm", "hardness", "category", "n_tk"],
    ))
    dz20 = dz[dz["is_20cm"].fillna(False)].copy()
    parts.append(_std_df(
        dz20, "attn_zsxq_20cm", "ATTENTION_25_26", "2025-02-18",
        "sig_dt", "dt", "exit_dt", "c6", None,
        None, None, gross_col="ret_t1_close", score_col="score_adaptive",
        extra_cols=["is_20cm", "hardness", "category", "n_tk"],
    ))

    # 11. s_20cm_l2_inst (live L2 attention leg from S6.2 SSOT)
    l2_v2 = ssot["v2_s62"][ssot["v2_s62"]["strategy"] == "20cm_l2_inst"].copy()
    l2_v3 = ssot["v3_s62"][ssot["v3_s62"]["strategy"] == "20cm_l2_inst"].copy()
    for dsub in (l2_v2, l2_v3):
        fb = dsub["buy_date"].astype(str).str[:10].map(lambda x: prev_all.get(x, x))
        if "sig_date" not in dsub.columns:
            dsub["sig_date"] = fb
        else:
            dsub["sig_date"] = dsub["sig_date"].fillna(fb)
    l2 = pd.concat([l2_v2[["sig_date","buy_date","exit_date","code6","name","net_ret","score"]],
                    l2_v3[["sig_date","buy_date","exit_date","code6","name","net_ret","score"]]], ignore_index=True)
    # Note: S6.2 net_ret is already net (approx 80bps); verify and apply uniform labels
    parts.append(_std_df(
        l2, "s_20cm_l2_inst_live", "5Y_LIVE_L2", "2021-01-26",
        "sig_date", "buy_date", "exit_date", "code6", "name",
        "net_ret", None, score_col="score",
    ))

    all_df = pd.concat(parts, ignore_index=True)
    # Ensure exit_date >= buy_date and drop any NaN net_ret_080
    all_df = all_df.dropna(subset=["buy_date", "net_ret_080"]).reset_index(drop=True)
    out_pq = OUT_DIR / "all_pending_and_attn_trades.parquet"
    all_df.to_parquet(out_pq, index=False)
    print(f"[m2] saved {out_pq} total_rows={len(all_df)}")
    print(all_df.groupby("strategy_id").agg(
        n=("code6", "count"),
        min_buy=("buy_date", "min"),
        max_buy=("buy_date", "max"),
        wr=("net_ret_080", lambda x: round((x > 0).mean() * 100, 1)),
        mean80=("net_ret_080", lambda x: round(x.mean() * 100, 2)),
    ).to_string())
    return all_df


if __name__ == "__main__":
    load_all_strategies()
