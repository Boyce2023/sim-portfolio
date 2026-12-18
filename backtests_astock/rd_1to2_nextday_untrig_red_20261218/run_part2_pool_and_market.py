#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Part 2: Layer 2 (pool_1to2.pkl 49k scored tiers) + Layer 3 (5Y full-market 10cm first-board w/ delisted & PIT ST)."""
from __future__ import annotations
import pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
QUAR_POOL = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches/backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm/_cache/pool_1to2.pkl")
sys.path.insert(0, str(HERE))
from _sim_core import build_daily_panel, round_px, sim_exit_returns
from _d15_metrics import summarize_trades, split_periods


def enrich_d2_d3(panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.sort_values(["c6", "dt"]).reset_index(drop=True)
    g = df.groupby("c6", sort=False)
    df["pre_c"] = g["close"].shift(1) * g["adjf"].shift(1) / df["adjf"]
    df["pre_zt"] = False
    df["zt_p"] = round_px(df["pre_c"] * 1.10)
    df["is_zt"] = (df["close"] >= df["zt_p"] - 0.01) & ((df["close"] / df["pre_c"] - 1.0) >= 0.095) & (df["pre_c"] > 0)
    df["prev_zt"] = g["is_zt"].shift(1).fillna(False)
    df["prev2_zt"] = g["is_zt"].shift(2).fillna(False)
    df["is_1to2_day"] = df["prev_zt"] & (~df["prev2_zt"])
    df["age"] = g.cumcount()

    df["d3_dt"] = g["dt"].shift(-1)
    df["d3_af"] = g["adjf"].shift(-1)
    df["d3_o"] = g["open"].shift(-1)
    df["d3_h"] = g["high"].shift(-1)
    df["d3_l"] = g["low"].shift(-1)
    df["d3_c"] = g["close"].shift(-1)

    df["d2_o_pct"] = df["open"] / df["pre_c"] - 1.0
    df["d2_c_pct"] = df["close"] / df["pre_c"] - 1.0
    df["d2_h_pct"] = df["high"] / df["pre_c"] - 1.0
    df["orig_trig_d2"] = np.minimum(df["zt_p"], np.maximum(round_px(df["open"] * 1.012), round_px(df["pre_c"] * 1.065)))
    df["d2_hit_allday"] = df["high"] >= df["orig_trig_d2"] - 1e-6
    df["d2_yizi"] = df["is_zt"] & (df["low"] >= df["zt_p"] - 0.01)

    af_r = df["adjf"] / df["d3_af"]
    df["orig_trig_d3"] = round_px(df["orig_trig_d2"] * af_r)
    df["d2_h_on_d3"] = round_px(df["high"] * af_r)
    df["d2_c_on_d3"] = df["close"] * af_r
    df["d3_zt"] = round_px(df["d2_c_on_d3"] * 1.10)
    df["d3_yizi"] = (df["d3_l"] >= df["d3_zt"] - 0.01) & ((df["d3_c"] / df["d2_c_on_d3"] - 1.0) >= 0.095)
    df["d3_o_pct"] = df["d3_o"] / df["d2_c_on_d3"] - 1.0
    df["new_trig_d3"] = np.minimum(df["d3_zt"], np.maximum(round_px(df["d3_o"] * 1.012), round_px(df["d2_c_on_d3"] * 1.065)))
    df["req_d3_pct"] = df["orig_trig_d3"] / df["d2_c_on_d3"] - 1.0
    return df


def eval_block(panel: pd.DataFrame, base: pd.DataFrame, title: str, hs300: dict, score_col: str | None = None) -> None:
    print(f"\n================ {title} (D2_untrig_allday n={len(base)}) ================")
    d2_red = base["d2_c_pct"] > 0.0
    d2_green = base["d2_c_pct"] <= 0.0
    d2_yang = base["close"] > base["open"]
    d2_red_yin = d2_red & (~d2_yang)

    buyable_d3 = (~base["d3_yizi"]) & (base["d3_o"] < base["d3_zt"] - 0.01) & base["d3_dt"].notna()
    a_intra = buyable_d3 & (base["d3_o"] < base["orig_trig_d3"]) & (base["d3_h"] >= base["orig_trig_d3"] - 1e-6)
    a_gap = buyable_d3 & (base["d3_o"] >= base["orig_trig_d3"] - 1e-6)
    b_hit = buyable_d3 & (base["d3_o"] < base["new_trig_d3"]) & (base["d3_h"] >= base["new_trig_d3"] - 1e-6)
    c_hi = buyable_d3 & (base["d3_o"] < base["d2_h_on_d3"]) & (base["d3_h"] >= base["d2_h_on_d3"] - 1e-6)
    b_win = b_hit & base["d3_o_pct"].between(-0.03, 0.078)
    b_hiopen = b_hit & base["d3_o_pct"].between(0.02, 0.078)

    cases = [
        ("A1_OrigIntra | D2_Red", a_intra & d2_red, "orig_trig_d3"),
        ("A2_OrigGap   | D2_Red", a_gap & d2_red, "d3_o"),
        ("A_OrigAll    | D2_Red", (a_intra | a_gap) & d2_red, "a_px"),
        ("A1_OrigIntra | D2_Yang(c>o)", a_intra & d2_yang, "orig_trig_d3"),
        ("A1_OrigIntra | D2_RedYin(c<o)", a_intra & d2_red_yin, "orig_trig_d3"),
        ("A1_OrigIntra | D2_Green(ctrl)", a_intra & d2_green, "orig_trig_d3"),
        ("B_New6.5%    | D2_Red", b_hit & d2_red, "new_trig_d3"),
        ("B_New6.5%+O2-7.8 | D2_Red", b_hiopen & d2_red, "new_trig_d3"),
        ("B_New6.5%    | D2_Green(ctrl)", b_hit & d2_green, "new_trig_d3"),
        ("C_BrkD2High  | D2_Red", c_hi & d2_red, "d2_h_on_d3"),
    ]
    base = base.copy()
    base["a_px"] = np.where(a_gap, base["d3_o"], base["orig_trig_d3"])

    for cname, mask, pxcol in cases:
        sub = base[mask].copy()
        if len(sub) == 0:
            print(f"  {cname:30s} | n=0")
            continue
        sim = sim_exit_returns(panel, sub, pxcol, "d3_dt")
        s_o80 = summarize_trades(sim, "gross_d4_open", "d3_dt", "exit_dt_std", hs300, 80.0, score_col)
        s_80 = summarize_trades(sim, "gross_std", "d3_dt", "exit_dt_std", hs300, 80.0, score_col)
        s_120 = summarize_trades(sim, "gross_std", "d3_dt", "exit_dt_std", hs300, 120.0, score_col)
        print(
            f"  {cname:30s} | n={s_80['n']:4d} zt={s_80['zt%']:4.1f}% | "
            f"D4O80: wr={s_o80['wr%']:4.1f}% avg={s_o80['avg%']:+5.2f}% | "
            f"Std80: wr={s_80['wr%']:4.1f}% avg={s_80['avg%']:+5.2f}% med={s_80['med%']:+5.2f}% p10={s_80['p10%']:+5.2f}% plr={s_80['plr']:.2f} "
            f"dew={s_80['dew_avg%']:+5.2f}%(nav={s_80['dew_nav']:.2f}x) ss={s_80['ss_nav']:.2f}x(ex300={s_80['ex300_pp']:+.0f}pp) | "
            f"Std120: avg={s_120['avg%']:+5.2f}% ss={s_120['ss_nav']:.2f}x"
        )
        # Print 5Y/3Y/1Y/M2/M3 split for key scenarios
        if cname in ("A1_OrigIntra | D2_Red", "A_OrigAll    | D2_Red", "B_New6.5%    | D2_Red", "B_New6.5%    | D2_Green(ctrl)"):
            parts = []
            for pname, pdf in split_periods(sim, "d3_dt"):
                sp = summarize_trades(pdf, "gross_std", "d3_dt", "exit_dt_std", hs300, 120.0, score_col)
                if sp["n"] > 0:
                    parts.append(f"{pname}:n={sp['n']},wr={sp['wr%']}%,avg={sp['avg%']:+.2f}%,plr={sp['plr']:.2f}")
            print("      -> [120bp periods] " + " | ".join(parts))


def main() -> None:
    ssot = pickle.load(open(SIM / "data/backtest_ssot/s62_5y_portfolio_ssot.pkl", "rb"))
    hs300 = ssot["hs300_map"]
    panel = build_daily_panel(str(SIM / "data/cn_hk_price_db/a_daily.parquet"), str(SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"), "2020-11-01")
    en = enrich_d2_d3(panel)

    # 1. Layer 2: pool_1to2.pkl (49k scored 5Y 1to2 candidates)
    obj = pickle.load(open(QUAR_POOL, "rb"))
    df_h = obj["df_h"].copy()
    df_h["c6"] = df_h["c6"].astype(str).str.zfill(6)
    df_h["d2_dt"] = df_h["d2_dt"].astype(str).str[:10]
    m_h = df_h[["c6", "d2_dt", "name", "score_active", "thr_vec", "common_ok", "open_in_win", "pass_l1", "pass_l2", "pass_l3", "pass_nd", "sp_v"]].merge(
        en, left_on=["c6", "d2_dt"], right_on=["c6", "dt"], how="inner"
    )
    gate_ok = m_h["common_ok"].astype(bool) & m_h["open_in_win"].astype(bool) & m_h["pass_l1"].astype(bool) & m_h["pass_l2"].astype(bool) & m_h["pass_l3"].astype(bool) & m_h["pass_nd"].astype(bool)
    untrig_h = (~m_h["d2_hit_allday"]) & (~m_h["d2_yizi"])

    # Baseline comparison: Normal D2 triggered (same-day 1to2 breakout) on gate_ok & score>=thr
    norm_trig = m_h[gate_ok & (m_h["score_active"] >= m_h["thr_vec"]) & m_h["d2_hit_allday"] & (~m_h["d2_yizi"]) & (m_h["open"] < m_h["zt_p"] - 0.01)].copy()
    norm_sim = sim_exit_returns(panel, norm_trig, "orig_trig_d2", "dt")
    sn80 = summarize_trades(norm_sim, "gross_std", "dt", "exit_dt_std", hs300, 80.0, "score_active")
    sn120 = summarize_trades(norm_sim, "gross_std", "dt", "exit_dt_std", hs300, 120.0, "score_active")
    print(f"=== [BASELINE: Same-Day D2 Triggered s_1to2 (gate_ok & score>=thr)] n={sn80['n']} zt={sn80['zt%']}% | Std80: wr={sn80['wr%']}% avg={sn80['avg%']:+.2f}% plr={sn80['plr']:.2f} ss={sn80['ss_nav']:.2f}x | Std120: avg={sn120['avg%']:+.2f}% ===")

    eval_block(panel, m_h[gate_ok & (m_h["score_active"] >= m_h["thr_vec"]) & untrig_h], "L2-A: pool_1to2 GateOK & Score>=Thr (All Passing)", hs300, "score_active")
    eval_block(panel, m_h[gate_ok & (m_h["score_active"] >= 275.0) & untrig_h], "L2-B: pool_1to2 GateOK & Score>=275 (High Score)", hs300, "score_active")
    eval_block(panel, m_h[gate_ok & untrig_h], "L2-C: pool_1to2 All GateOK (6k pool untrig)", hs300, "score_active")

    # 2. Layer 3: Full-market 10cm non-ST first board (2021-01 .. 2026-12, w/ delisted & PIT ST)
    st_df = pd.read_parquet(SIM / "data/a_valuation_isst_pit_2015_2026.parquet", columns=["date", "code", "isST"])
    st_df["dt"] = pd.to_datetime(st_df["date"]).dt.strftime("%Y-%m-%d")
    st_df = st_df[(st_df["dt"] >= "2021-01-01") & (st_df["isST"].fillna(0).astype(int) == 1)]
    st_pairs = set(zip(st_df["code"].astype(str).str[-6:].str.zfill(6), st_df["dt"]))

    is_10cm = en["c6"].str.startswith(("000", "001", "002", "003", "600", "601", "603", "605"))
    mkt = en[(en["dt"] >= "2021-01-01") & is_10cm & en["is_1to2_day"] & (en["age"] >= 20)].copy()
    mkt["is_st"] = [((c, d) in st_pairs) for c, d in zip(mkt["c6"], mkt["dt"])]
    mkt = mkt[~mkt["is_st"]].copy()

    # Baseline full-market same-day D2 triggered (open in +2.2%..+7.8%)
    m_owin = mkt["d2_o_pct"].between(0.022, 0.078)
    m_norm = mkt[m_owin & mkt["d2_hit_allday"] & (~mkt["d2_yizi"]) & (mkt["open"] < mkt["zt_p"] - 0.01)].copy()
    m_norm_sim = sim_exit_returns(panel, m_norm, "orig_trig_d2", "dt")
    mn80 = summarize_trades(m_norm_sim, "gross_std", "dt", "exit_dt_std", hs300, 80.0)
    mn120 = summarize_trades(m_norm_sim, "gross_std", "dt", "exit_dt_std", hs300, 120.0)
    print(f"\n=== [BASELINE: Full-Mkt 5Y 10cm Same-Day D2 Triggered (+2.2%~+7.8%)] n={mn80['n']} zt={mn80['zt%']}% | Std80: wr={mn80['wr%']}% avg={mn80['avg%']:+.2f}% plr={mn80['plr']:.2f} | Std120: avg={mn120['avg%']:+.2f}% ===")

    eval_block(panel, mkt[m_owin & (~mkt["d2_hit_allday"]) & (~mkt["d2_yizi"])], "L3-A: Full-Mkt 5Y 10cm FirstBoard (Open +2.2%~+7.8% Untrig)", hs300)
    eval_block(panel, mkt[mkt["d2_o_pct"].between(-0.05, 0.088) & (~mkt["d2_hit_allday"]) & (~mkt["d2_yizi"])], "L3-B: Full-Mkt 5Y 10cm FirstBoard (Wide Open -5%~+8.8% Untrig)", hs300)


if __name__ == "__main__":
    main()
