#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_test_m7_and_regime_split.py — 5Y PIT test of M7 (old monster ebb ambush) & regime split."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W2_DIR = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor")
if str(W2_DIR) not in sys.path:
    sys.path.insert(0, str(W2_DIR))

from _lhb_1d import load_pure_1d_lhb  # noqa: E402
from _eval_d15 import WINDOWS_5P, load_cal_and_c300  # noqa: E402

SFC_PQ = "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
MB_PQ = "sim-portfolio/data/feature_store/mkt_breadth_daily_pit.parquet"
SW_PQ = "sim-portfolio/data/v3_deps/sw_2021_pit_clean.parquet"
DEFENSE_SW1 = {"食品饮料", "医药生物", "农林牧渔", "商贸零售", "社会服务", "轻工制造", "纺织服饰", "美容护理", "家用电器"}


def build_m7_panel() -> pd.DataFrame:
    cols = [
        "date", "code6", "name", "mkt", "board_type", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "ret_5d", "is_zt", "is_dt", "streak",
        "zdjk_active", "reg_letter_10d", "halt_10d", "tox_90d",
    ]
    df = pd.read_parquet(SFC_PQ, columns=cols, filters=[("date", ">=", "2021-07-01")])
    df = df[df["mkt"].isin(["SH10", "SZ10", "20cm"]) & (df["board_type"] != "30cm")].copy()
    lim = np.where(df["mkt"] == "20cm", 0.20, 0.10)
    df["zt_px"] = np.round(df["pre_close"] * (1.0 + lim), 2)
    df["dt_px"] = np.round(df["pre_close"] * (1.0 - lim), 2)
    df["open_at_zt"] = df["open"] >= (df["zt_px"] - 1e-4)
    df["open_at_dt"] = df["open"] <= (df["dt_px"] + 1e-4)
    df["close_at_dt"] = df["is_dt"] | (df["close"] <= df["dt_px"] + 1e-4)
    df["is_zhaban"] = (df["high"] >= df["zt_px"] - 1e-4) & (~df["is_zt"].fillna(False))

    # Daily zhaban rate (computed on full market before filtering!)
    zb = df.groupby("date", as_index=False).agg(zt_n=("is_zt", "sum"), zb_n=("is_zhaban", "sum"))
    zb["zhaban_rate"] = np.where((zb["zt_n"] + zb["zb_n"]) > 0, zb["zb_n"] / (zb["zt_n"] + zb["zb_n"]), 0.0)
    mb = pd.read_parquet(MB_PQ, columns=["date", "adv_pct", "zt_cnt", "dt_cnt", "mkt_amt_yi", "mkt_amt_ratio_20d"])
    mb = mb.merge(zb[["date", "zb_n", "zhaban_rate"]], on="date", how="left").sort_values("date")
    for c in ("adv_pct", "zt_cnt", "dt_cnt", "mkt_amt_yi", "mkt_amt_ratio_20d", "zb_n", "zhaban_rate"):
        mb[f"t1_{c}"] = mb[c].shift(1)
    mb = mb.rename(columns={"adv_pct": "t0_mkt_adv_pct", "mkt_amt_yi": "t0_mkt_amt_yi"})

    # Merge pure 1D LHB
    lhb_agg, _ = load_pure_1d_lhb("2021-07-01")
    df = df.merge(lhb_agg[["date", "code6", "lhb1d_yz_max_net_yi", "lhb1d_yz_pos_net_yi", "lhb1d_lasa_buy_yi", "lhb1d_total_buy_yi"]], on=["date", "code6"], how="left")
    for c in ("lhb1d_yz_max_net_yi", "lhb1d_yz_pos_net_yi", "lhb1d_lasa_buy_yi", "lhb1d_total_buy_yi"):
        df[c] = df[c].fillna(0.0)
    df["yz_ev_30m"] = ((df["lhb1d_yz_max_net_yi"] >= 0.30) | (df["lhb1d_yz_pos_net_yi"] >= 0.50)).astype(np.int16)
    df["yz_ev_50m"] = ((df["lhb1d_yz_max_net_yi"] >= 0.50) | (df["lhb1d_yz_pos_net_yi"] >= 1.00)).astype(np.int16)

    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    g = df.groupby("code6", sort=False)
    df["max_streak_90d"] = g["streak"].transform(lambda s: s.rolling(90, min_periods=1).max())
    df["max_streak_45d"] = g["streak"].transform(lambda s: s.rolling(45, min_periods=1).max())
    df["yz_30m_90d"] = g["yz_ev_30m"].transform(lambda s: s.rolling(90, min_periods=1).sum())
    df["yz_50m_90d"] = g["yz_ev_50m"].transform(lambda s: s.rolling(90, min_periods=1).sum())
    df["amt_20d_max"] = g["amt_yi"].transform(lambda s: s.rolling(20, min_periods=1).max())

    codes = df["code6"].to_numpy()
    izt = df["is_zt"].fillna(False).to_numpy(bool)
    dsz = np.full(len(df), 999, dtype=np.int32)
    cur_d, prev_c = 999, ""
    for i in range(len(df)):
        if codes[i] != prev_c:
            cur_d, prev_c = 999, codes[i]
        cur_d = 0 if izt[i] else (cur_d + 1 if cur_d < 999 else 999)
        dsz[i] = cur_d
    df["days_since_zt"] = dsz

    for c in ("ret_5d", "amt_20d_max", "max_streak_90d", "max_streak_45d", "yz_30m_90d", "yz_50m_90d", "days_since_zt", "zdjk_active", "reg_letter_10d", "halt_10d", "tox_90d", "amt_yi", "ret"):
        df[f"t1_{c}"] = g[c].shift(1)
    return df, mb


def attach_fwd_and_sw1(df: pd.DataFrame, mb: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("code6", sort=False)
    for k in range(1, 9):
        df[f"_f{k}_o"] = g["open"].shift(-k)
        df[f"_f{k}_c"] = g["close"].shift(-k)
        df[f"_f{k}_q"] = g["qfq_factor"].shift(-k)
        df[f"_f{k}_cdt"] = g["close_at_dt"].shift(-k).fillna(True).astype(bool)
        df[f"_f{k}_odt"] = g["open_at_dt"].shift(-k).fillna(True).astype(bool)
    e0_o = (df["open"] / df["qfq_factor"]).to_numpy(float)
    buyable = (~df["open_at_zt"].fillna(True)) & (df["open"] > 0) & (df["close"] > 0)
    for h in (1, 2, 3, 5):
        x_px = np.full(len(df), np.nan)
        for k in range(h, min(h + 4, 9)):
            need = np.isnan(x_px)
            if k == h:
                ok = need & (~df[f"_f{k}_cdt"].to_numpy()) & (df[f"_f{k}_c"].to_numpy() > 0)
                px_k = (df[f"_f{k}_c"] / df[f"_f{k}_q"]).to_numpy(float)
            else:
                ok = need & ((~df[f"_f{k}_odt"].to_numpy()) if k < min(h + 3, 8) else np.ones(len(df), bool)) & (df[f"_f{k}_o"].to_numpy() > 0)
                px_k = (df[f"_f{k}_o"] / df[f"_f{k}_q"]).to_numpy(float)
            x_px = np.where(ok & np.isfinite(px_k) & (px_k > 0), px_k, x_px)
        df[f"g_o2c_{h}"] = np.where(buyable, x_px / e0_o - 1.0, np.nan)
    df = df.drop(columns=[c for c in df.columns if c.startswith("_f")])

    # Filter to >= 2021-11-01, non-ST, listed > 60d, and old-monster pool
    is_old = (df["t1_days_since_zt"] >= 3) & ((df["t1_max_streak_90d"] >= 3) | (df["t1_yz_30m_90d"] >= 1))
    m7 = df[(df["date"] >= "2021-11-01") & (~df["is_st"].fillna(False)) & (df["listed_days"].fillna(0) > 60) & is_old & buyable].copy()
    m7["a13_pass"] = (~m7["t1_zdjk_active"].fillna(False)) & (m7["t1_reg_letter_10d"].fillna(0) == 0) & (m7["t1_halt_10d"].fillna(0) == 0) & (~m7["t1_tox_90d"].fillna(False))
    m7 = m7[m7["a13_pass"]].copy()

    # Merge SW1 PIT
    sw = pd.read_parquet(SW_PQ, columns=["code", "sw1", "start_date"]).sort_values(["start_date", "code"])
    sw["start_dt"] = pd.to_datetime(sw["start_date"].astype(str).str[:10])
    m7["dt"] = pd.to_datetime(m7["date"])
    m7 = pd.merge_asof(m7.sort_values("dt"), sw.rename(columns={"code": "code6"}), left_on="dt", right_on="start_dt", by="code6", direction="backward")
    m7["is_def_sw1"] = m7["sw1"].isin(DEFENSE_SW1)
    m7 = m7.merge(mb[["date", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt", "t1_mkt_amt_yi", "t1_mkt_amt_ratio_20d", "t1_zhaban_rate", "t0_mkt_adv_pct", "t0_mkt_amt_yi"]], on="date", how="left")
    return m7


def eval_m7() -> None:
    t0 = time.time()
    df, mb = build_m7_panel()
    m7 = attach_fwd_and_sw1(df, mb)
    print(f"M7 old-monster pool built: {len(m7)} rows, {m7['code6'].nunique()} stocks in {time.time()-t0:.1f}s")

    cal, c3 = load_cal_and_c300()
    m7["c3_ret1"] = m7["date"].map(c3).fillna(0.0)
    pools = {
        "M7_ALL_Streak3_90d": m7["t1_max_streak_90d"] >= 3,
        "M7_A_Oversold_5d_8to25": (m7["t1_max_streak_90d"] >= 3) & m7["t1_ret_5d"].between(-0.25, -0.08),
        "M7_B_NonOversold_All": ((m7["t1_max_streak_90d"] >= 3) | (m7["t1_yz_50m_90d"] >= 1)) & m7["t1_ret_5d"].between(-0.08, 0.08),
        "M7_B2_Defense_ConsMed": ((m7["t1_max_streak_90d"] >= 3) | (m7["t1_yz_50m_90d"] >= 1)) & m7["t1_ret_5d"].between(-0.08, 0.08) & m7["is_def_sw1"],
        "M7_C_BigCap_Amt15": (m7["t1_amt_20d_max"] >= 15.0) & ((m7["t1_max_streak_90d"] >= 3) | (m7["t1_yz_50m_90d"] >= 1)),
    }
    regimes = {
        "ALL_DAYS": pd.Series(True, index=m7.index),
        "EBB_ADV35": m7["t1_adv_pct"] < 35.0,
        "EBB_ADV25": m7["t1_adv_pct"] < 25.0,
        "EBB_ZHABAN35_OR_DT20": (m7["t1_zhaban_rate"] >= 0.35) | (m7["t1_dt_cnt"] >= 20.0),
        "EBB_SHRINK_13_18": m7["t1_mkt_amt_yi"].between(13000, 18000) & (m7["t1_adv_pct"] < 45.0),
        "CONTRA_ADV55": m7["t1_adv_pct"] >= 55.0,
    }
    open_gates = {
        "Open_All_m4_p2": m7["open_ret"].between(-0.04, 0.02),
        "Open_Low_m5_m1": m7["open_ret"].between(-0.05, -0.01),
        "Open_Flat_m15_p2": m7["open_ret"].between(-0.015, 0.02),
    }

    rows = []
    for p_name, pm in pools.items():
        for r_name, rm in regimes.items():
            for o_name, om in open_gates.items():
                sub = m7[pm & rm & om].copy()
                if len(sub) < 20:
                    continue
                for h in (1, 2, 3):
                    col = f"g_o2c_{h}"
                    valid = sub[sub[col].notna()].copy()
                    if valid.empty:
                        continue
                    valid["n80"] = (1.0 + valid[col]) * 0.992 - 1.0
                    valid["n120"] = (1.0 + valid[col]) * 0.988 - 1.0
                    valid["n150"] = (1.0 + valid[col]) * 0.985 - 1.0
                    rec = {"pool": p_name, "regime": r_name, "open": o_name, "hold": f"T+{h}"}
                    for wname, lo, hi in WINDOWS_5P:
                        w = valid[(valid["date"] >= lo) & (valid["date"] <= hi)]
                        if w.empty:
                            rec[f"{wname}_n"] = 0; rec[f"{wname}_dew80%"] = 0.0; rec[f"{wname}_dew120%"] = 0.0; rec[f"{wname}_wr%"] = 0.0
                        else:
                            dew80 = w.groupby("date")["n80"].mean()
                            dew120 = w.groupby("date")["n120"].mean()
                            rec[f"{wname}_n"] = len(w)
                            rec[f"{wname}_days"] = len(dew80)
                            rec[f"{wname}_wr%"] = round(float((w["n80"] > 0).mean() * 100.0), 1)
                            rec[f"{wname}_dew80%"] = round(float(dew80.mean() * 100.0), 2)
                            rec[f"{wname}_dew120%"] = round(float(dew120.mean() * 100.0), 2)
                            rec[f"{wname}_dew_nav80"] = round(float((1.0 + dew80).prod()), 3)
                    rows.append(rec)

    res = pd.DataFrame(rows)
    res.to_csv(W2_DIR / "_cache_m7_old_monster_ebb.csv", index=False)
    print("\n=== M7 Summary: Top 15 by E25_26_dew120% (E25_26_n >= 20) ===")
    cols = ["pool", "regime", "open", "hold", "ALL_5Y_n", "ALL_5Y_dew80%", "P1a_Pre924_dew80%", "P2_2025_dew80%", "P3_2026_dew80%", "P4_26H2_dew80%", "E25_26_n", "E25_26_wr%", "E25_26_dew80%", "E25_26_dew120%"]
    top = res[res["E25_26_n"] >= 20].sort_values("E25_26_dew120%", ascending=False).head(15)
    print(top[cols].to_string(index=False))
    print("\n=== M7 Ebb vs Advance Direct Comparison (Open_All_m4_p2, T+1 & T+3) ===")
    comp = res[(res["open"] == "Open_All_m4_p2") & (res["hold"].isin(["T+1", "T+3"])) & (res["regime"].isin(["ALL_DAYS", "EBB_ADV35", "EBB_ADV25", "EBB_ZHABAN35_OR_DT20", "CONTRA_ADV55"]))]
    print(comp[cols].sort_values(["pool", "hold", "regime"]).to_string(index=False))


if __name__ == "__main__":
    eval_m7()
