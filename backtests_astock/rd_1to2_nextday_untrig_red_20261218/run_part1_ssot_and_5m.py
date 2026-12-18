#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Part 1: Exact audit of S6.2 SSOT 56 untriggered 1to2 signals with 5m bars + portfolio integration."""
from __future__ import annotations
import os, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
sys.path.insert(0, str(HERE))
from _sim_core import build_daily_panel, round_px, sim_exit_returns
from _d15_metrics import summarize_trades

def load_5m_for_pairs(pairs: set[tuple[str, str]]) -> dict[tuple[str, str], pd.DataFrame]:
    out: dict[tuple[str, str], pd.DataFrame] = {}
    for fn in ("all_strategies_5m_complete_pit.parquet", "cand_5m_bars_v15_complete.parquet"):
        p = SIM / "data" / fn
        if not p.exists():
            continue
        df5 = pd.read_parquet(p, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close"])
        df5["c6"] = df5["c6"].astype(str).str.zfill(6)
        df5["date"] = df5["date"].astype(str).str[:10]
        need_c6 = {c for c, _ in pairs}
        df5 = df5[df5["c6"].isin(need_c6)]
        for (c6, dt), grp in df5.groupby(["c6", "date"], sort=False):
            if (c6, dt) in pairs and (c6, dt) not in out:
                out[(c6, dt)] = grp.sort_values("hhmm_int").reset_index(drop=True)
    return out


def check_5m_trigger(bars: pd.DataFrame | None, trig_px: float, max_hhmm: int) -> tuple[bool | None, float, int]:
    if bars is None or bars.empty:
        return None, np.nan, 0
    sub = bars[bars["hhmm_int"] <= max_hhmm]
    hit = sub[sub["high"] >= trig_px - 1e-6]
    if hit.empty:
        return False, np.nan, 0
    first = hit.iloc[0]
    fill_px = max(float(trig_px), float(first["open"]))
    return True, fill_px, int(first["hhmm_int"])


def main() -> None:
    ssot = pickle.load(open(SIM / "data/backtest_ssot/s62_5y_portfolio_ssot.pkl", "rb"))
    hs300 = ssot["hs300_map"]
    df_u = pd.concat([
        ssot["v2_s62"][(ssot["v2_s62"]["strategy"] == "1to2") & (ssot["v2_s62"]["is_untrig"] == True)].assign(era="M2"),
        ssot["v3_s62"][(ssot["v3_s62"]["strategy"] == "1to2") & (ssot["v3_s62"]["is_untrig"] == True)].assign(era="M3"),
    ], ignore_index=True)
    df_u["c6"] = df_u["code6"].astype(str).str.zfill(6)

    panel = build_daily_panel(str(SIM / "data/cn_hk_price_db/a_daily.parquet"), str(SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"))
    need = set(df_u["c6"])
    sub = panel[panel["c6"].isin(need)].sort_values(["c6", "dt"]).reset_index(drop=True)
    g = sub.groupby("c6")
    sub["pre_c"] = g["close"].shift(1) * g["adjf"].shift(1) / sub["adjf"]
    sub["d3_dt"] = g["dt"].shift(-1)
    sub["d3_af"] = g["adjf"].shift(-1)
    sub["d3_o"] = g["open"].shift(-1)
    sub["d3_h"] = g["high"].shift(-1)
    sub["d3_l"] = g["low"].shift(-1)
    sub["d3_c"] = g["close"].shift(-1)

    m = df_u.merge(sub, left_on=["c6", "buy_date"], right_on=["c6", "dt"], how="left")
    m["d2_o_pct"] = m["open"] / m["pre_c"] - 1.0
    m["d2_c_pct"] = m["close"] / m["pre_c"] - 1.0
    m["d2_zt"] = round_px(m["pre_c"] * 1.10)
    m["orig_trig_d2"] = np.minimum(m["d2_zt"], np.maximum(round_px(m["open"] * 1.012), round_px(m["pre_c"] * 1.065)))
    m["af_ratio"] = m["adjf"] / m["d3_af"]
    m["orig_trig_d3"] = round_px(m["orig_trig_d2"] * m["af_ratio"])
    m["d2_c_on_d3"] = m["close"] * m["af_ratio"]
    m["d3_zt"] = round_px(m["d2_c_on_d3"] * 1.10)
    m["d3_yizi"] = (m["d3_l"] >= m["d3_zt"] - 0.01) & ((m["d3_c"] / m["d2_c_on_d3"] - 1.0) >= 0.095)
    m["d3_o_pct"] = m["d3_o"] / m["d2_c_on_d3"] - 1.0
    m["d3_c_pct"] = m["d3_c"] / m["d2_c_on_d3"] - 1.0
    m["new_trig_d3"] = np.minimum(m["d3_zt"], np.maximum(round_px(m["d3_o"] * 1.012), round_px(m["d2_c_on_d3"] * 1.065)))
    m["d2_red"] = m["d2_c_pct"] > 0.0
    m["d2_hit_allday"] = m["high"] >= m["orig_trig_d2"] - 1e-6

    pairs_d3 = set(zip(m["c6"], m["d3_dt"].dropna()))
    m5 = load_5m_for_pairs(pairs_d3)

    # Evaluate Path A (orig_trig_d3) and Path B (new_trig_d3) on all 56 cases
    m["a_intraday"] = (~m["d3_yizi"]) & (m["d3_o"] < m["orig_trig_d3"]) & (m["d3_h"] >= m["orig_trig_d3"] - 1e-6)
    m["a_gap"] = (~m["d3_yizi"]) & (m["d3_o"] >= m["orig_trig_d3"] - 1e-6) & (m["d3_o"] < m["d3_zt"] - 0.01)
    m["a_buy_px"] = np.where(m["a_gap"], m["d3_o"], m["orig_trig_d3"])
    m["b_hit"] = (~m["d3_yizi"]) & (m["d3_o"] < m["d3_zt"] - 0.01) & (m["d3_o"] < m["new_trig_d3"]) & (m["d3_h"] >= m["new_trig_d3"] - 1e-6)
    m["b_buy_px"] = m["new_trig_d3"]

    # Overlay 5m verification where available
    a_5m_am, a_5m_px, a_5m_hm, b_5m_am, b_5m_hm = [], [], [], [], []
    for r in m.itertuples(index=False):
        bars = m5.get((r.c6, str(r.d3_dt)))
        ha, pxa, hma = check_5m_trigger(bars, r.orig_trig_d3, 1130)
        hb, _, hmb = check_5m_trigger(bars, r.new_trig_d3, 1130)
        a_5m_am.append(ha); a_5m_px.append(pxa); a_5m_hm.append(hma)
        b_5m_am.append(hb); b_5m_hm.append(hmb)
    m["a_5m_am"] = a_5m_am; m["a_5m_px"] = a_5m_px; m["a_5m_hm"] = a_5m_hm
    m["b_5m_am"] = b_5m_am; m["b_5m_hm"] = b_5m_hm

    m_a = sim_exit_returns(panel, m[m["a_intraday"] | m["a_gap"]].copy(), "a_buy_px", "d3_dt")
    m_b = sim_exit_returns(panel, m[m["b_hit"]].copy(), "b_buy_px", "d3_dt")

    print("=== [LAYER 1: S6.2 SSOT 56 UNTRIGGERED 1to2] ===")
    for label, sub_df in [
        ("PathA_All(orig_line) & D2_Red", m_a[m_a["d2_red"]]),
        ("PathA_IntradayOnly & D2_Red", m_a[m_a["d2_red"] & m_a["a_intraday"]]),
        ("PathA_All(orig_line) & D2_Green", m_a[~m_a["d2_red"]]),
        ("PathB_New6.5% & D2_Red", m_b[m_b["d2_red"]]),
        ("PathB_New6.5% & D2_Green", m_b[~m_b["d2_red"]]),
    ]:
        s_o80 = summarize_trades(sub_df, "gross_d4_open", "d3_dt", "exit_dt_std", hs300, 80.0, "score")
        s_s80 = summarize_trades(sub_df, "gross_std", "d3_dt", "exit_dt_std", hs300, 80.0, "score")
        s_s120 = summarize_trades(sub_df, "gross_std", "d3_dt", "exit_dt_std", hs300, 120.0, "score")
        print(f"  {label:34s} | n={s_s80['n']:2d} | D4Open(80bp): wr={s_o80.get('wr%')}% avg={s_o80.get('avg%')}% | Std(80bp): wr={s_s80.get('wr%')}% avg={s_s80.get('avg%')}% med={s_s80.get('med%')}% zt={s_s80.get('zt%')}% | Std(120bp): avg={s_s120.get('avg%')}%")

    print("\n=== DETAIL: PathA (D2_Red) Trade-by-Trade ===")
    cols = ["era", "buy_date", "d3_dt", "c6", "name", "score", "d2_o_pct", "d2_c_pct", "d2_hit_allday", "d3_o_pct", "a_gap", "a_5m_am", "a_5m_hm", "d3_is_zt", "gross_d4_open", "gross_std", "exit_reason_std"]
    d_show = m_a[m_a["d2_red"]][cols].copy()
    for c in ("d2_o_pct", "d2_c_pct", "d3_o_pct", "gross_d4_open", "gross_std"):
        d_show[c] = (d_show[c] * 100.0).round(2)
    print(d_show.to_string(index=False))

    print("\n=== DETAIL: PathB (D2_Red) Trade-by-Trade ===")
    cols_b = ["era", "buy_date", "d3_dt", "c6", "name", "score", "d2_o_pct", "d2_c_pct", "d3_o_pct", "b_5m_am", "b_5m_hm", "d3_is_zt", "gross_d4_open", "gross_std", "exit_reason_std"]
    db_show = m_b[m_b["d2_red"]][cols_b].copy()
    for c in ("d2_o_pct", "d2_c_pct", "d3_o_pct", "gross_d4_open", "gross_std"):
        db_show[c] = (db_show[c] * 100.0).round(2)
    print(db_show.to_string(index=False))
    m_a.to_csv(HERE / "layer1_ssot_pathA.csv", index=False)
    m_b.to_csv(HERE / "layer1_ssot_pathB.csv", index=False)


if __name__ == "__main__":
    main()
