#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
5Y & OOS Empirical Audit: If 09:25 direct-buy is missed at 09:30 and price pulls back
to open within bar1 (09:30-09:35 5m) or post-bar1 (09:35-15:00), should we buy at open?
Covers all 8 V23 strategies + standalone 5-board (9 tracks total).
Strict D12 (zero yfinance), SQLite ?mode=ro, zero forward-looking bias.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import pickle
import sqlite3
import sys
import warnings
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

SIM = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{SIM}/backtests_astock/open_miss_pullback_audit_20261202"
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, f"{SIM}/backtests_astock/v22_fangong_scorecard_20261201")
import _small_sample_audit as ssa


def round2(x: float) -> float:
    return math.floor(x * 100.0 + 0.5 + 1e-9) / 100.0


def load_all_datasets() -> list[dict]:
    """Load canonical 5Y ledgers and passing pools in fixed V23 1-8 + 5ban order."""
    ds_list = []

    # 1. 一进二 V20 (92 trades: 14 @0925, 78 breakout)
    l12 = pd.read_csv(f"{SIM}/output/six_strategies_v20_upgrade_20261124/partA_10cm_upgrades/ledger_1to2_v20_cand.csv")
    l12["c6"] = l12["code"].astype(str).str.zfill(6)
    l12["buy_date"] = l12["buy_date"].astype(str).str[:10]
    l12["buy_hhmm"] = pd.to_numeric(l12["buy_hhmm"], errors="coerce").fillna(935).astype(int)
    l12["orig_buy_px"] = l12["buy_price"].astype(float)
    l12["ret"] = l12["net_ret"].astype(float)
    ds_list.append({
        "id": "1a_1to2_0925_v20", "order": "1", "name": "1. 一进二 (周一09:25直买子集 · V20单仓)",
        "is_0925_direct": True, "fee_bps": 20, "df": l12[l12["buy_hhmm"] == 925].copy(),
    })
    ds_list.append({
        "id": "1b_1to2_all_v20", "order": "1", "name": "1. 一进二 (V20单仓全量含盘中突破)",
        "is_0925_direct": False, "fee_bps": 20, "df": l12.copy(),
    })

    # Also 1to2 V22 passing pool 09:25 subset from v22_7strats_v3_wide
    v22w = pd.read_parquet(f"{SIM}/backtests_astock/v22_cross_v3_fusion_20261201/data/v22_7strats_v3_wide.parquet")
    v22p = v22w[v22w["v22_pass"] == True].copy()
    v22p["c6"] = v22p["code6"].astype(str).str.zfill(6)
    v22p["buy_date"] = v22p["buy_date"].astype(str).str[:10]
    v22p["buy_hhmm"] = pd.to_numeric(v22p["buy_hhmm"], errors="coerce").fillna(925).astype(int)
    v22p["orig_buy_px"] = np.nan
    v22p["ret"] = v22p["net_ret"].astype(float)
    ds_list.append({
        "id": "1c_1to2_0925_pool", "order": "1", "name": "1. 一进二 (09:25直买 · V22过线全池)",
        "is_0925_direct": True, "fee_bps": 30,
        "df": v22p[(v22p["strategy"] == "1to2") & (v22p["buy_hhmm"] == 925)].copy(),
    })

    # 2. 二进三 V21 (95 trades standalone, 138 passing >=90)
    l23 = pd.read_csv(f"{SIM}/backtests_astock/redteam_full_audit_20261123/partC_clean_ledgers_v191/ledger_2to3_v21_opt_std90_clean.csv")
    l23["c6"] = l23["code"].astype(str).str.zfill(6)
    l23["buy_date"] = l23["buy_date"].astype(str).str[:10]
    l23["buy_hhmm"] = 925
    l23["orig_buy_px"] = l23["buy_price"].astype(float)
    l23["ret"] = l23["net_ret"].astype(float)
    ds_list.append({
        "id": "2a_2to3_slot", "order": "2", "name": "2. 二进三 (09:25直买 · V21单仓)",
        "is_0925_direct": True, "fee_bps": 20, "df": l23.copy(),
    })
    p23 = pd.read_csv(f"{SIM}/backtests_astock/mkt_water_scoring_audit_20261123/part2_2to3_pry/pool_2to3_full_clean.csv")
    p23 = p23[p23["base_score"] >= 90].copy()
    p23["c6"] = p23["code"].astype(str).str.zfill(6)
    p23["buy_date"] = p23["buy_date"].astype(str).str[:10]
    p23["buy_hhmm"] = 925
    p23["orig_buy_px"] = p23["buy_price"].astype(float)
    p23["ret"] = p23["net_ret"].astype(float)
    ds_list.append({
        "id": "2b_2to3_pool", "order": "2", "name": "2. 二进三 (09:25直买 · >=90全过线池)",
        "is_0925_direct": True, "fee_bps": 20, "df": p23.copy(),
    })

    # 3. 三进四 V4.1 (95 trades: 37 @0925 open>=+6.5%, 58 breakout)
    l34 = pd.read_csv(f"{SIM}/backtests_astock/redteam_full_audit_20261123/partC_clean_ledgers_v191/ledger_3to4_v41_clean.csv")
    l34["c6"] = l34["code"].astype(str).str.zfill(6)
    l34["buy_date"] = l34["buy_date"].astype(str).str[:10]
    l34["buy_hhmm"] = pd.to_numeric(l34["buy_hhmm"], errors="coerce").fillna(935).astype(int)
    l34["orig_buy_px"] = l34["buy_price"].astype(float)
    l34["ret"] = l34["net_ret"].astype(float)
    ds_list.append({
        "id": "3a_3to4_0925_slot", "order": "3", "name": "3. 三进四 (open>=+6.5% 09:25直买子集 · V4.1单仓)",
        "is_0925_direct": True, "fee_bps": 20, "df": l34[l34["buy_hhmm"] == 925].copy(),
    })
    p34 = pd.read_csv(f"{SIM}/backtests_astock/mkt_water_scoring_audit_20261123/part1_3to4_high/pool_3to4_full_clean.csv")
    p34 = p34[p34["base_score"] >= 90].copy()
    p34["c6"] = p34["code"].astype(str).str.zfill(6)
    p34["buy_date"] = p34["buy_date"].astype(str).str[:10]
    p34["buy_hhmm"] = pd.to_numeric(p34["buy_hhmm"], errors="coerce").fillna(935).astype(int)
    p34["orig_buy_px"] = p34["buy_price"].astype(float)
    p34["ret"] = p34["net_ret"].astype(float)
    ds_list.append({
        "id": "3b_3to4_0925_pool", "order": "3", "name": "3. 三进四 (open>=+6.5% 09:25直买 · >=90全过线池)",
        "is_0925_direct": True, "fee_bps": 20, "df": p34[p34["buy_hhmm"] == 925].copy(),
    })
    ds_list.append({
        "id": "3c_3to4_all_slot", "order": "3", "name": "3. 三进四 (V4.1单仓全量含10:30突破)",
        "is_0925_direct": False, "fee_bps": 20, "df": l34.copy(),
    })

    # 4. 四进五 (Pos5 SJ114_E4_DtDefer: 33 slot / 37 raw)
    with open(f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly/_cache/v22_dirb_ledgers_full.pkl", "rb") as f:
        d45_all = pickle.load(f)["ledgers"]["SJ114_E4_DtDefer"]
    for tag, nm in [("slot", "4. 四进五 (09:25直买 · Pos5 SJ114_DtDefer单仓)"),
                    ("raw", "4. 四进五 (09:25直买 · SJ114_DtDefer全过线)")]:
        d45 = d45_all[tag].copy()
        d45["c6"] = d45["code"].astype(str).str.zfill(6)
        d45["buy_date"] = d45["buy_date"].astype(str).str[:10]
        d45["buy_hhmm"] = 925
        d45["orig_buy_px"] = d45["buy_price"].astype(float)
        d45["ret"] = d45["net_ret_030"].astype(float)
        ds_list.append({
            "id": f"4_{tag}_4to5", "order": "4", "name": nm,
            "is_0925_direct": True, "fee_bps": 30, "df": d45,
        })

    # 附·独立五板 (G3_Base_All slot=255, G3_Lock50 slot=176, aux_5board=94)
    g3 = pd.read_parquet(f"{SIM}/backtests_astock2/rd048_4small_gems_polish_integration_20261126/wave1a_gem1_gem3/rd048_gem3_trades.parquet")
    for var, lbl in [
        ("G3_Base_All", "附. 独立五板 (09:25直买 · 全市场<=+5.5%单仓)"),
        ("G3_Lock50", "附. 独立五板 (09:25直买 · 锁仓>=50%单仓)"),
        ("G3_SoleHighest_Lock50", "附. 独立五板 (09:25直买 · 唯一最高+锁仓>=50%单仓)"),
    ]:
        sub = g3[(g3["variant"] == var) & g3["is_single_slot"]].copy()
        sub["c6"] = sub["code"].astype(str).str.zfill(6)
        sub["buy_date"] = sub["buy_date"].astype(str).str[:10]
        sub["buy_hhmm"] = 925
        sub["orig_buy_px"] = sub["buy_price_val"].astype(float)
        sub["ret"] = sub["net_ret_030"].astype(float)
        ds_list.append({
            "id": f"5b_{var}", "order": "附", "name": lbl,
            "is_0925_direct": True, "fee_bps": 30, "df": sub,
        })
    aux = pd.read_csv(f"{SIM}/backtests_astock/clean_rebacktest_20261116/partC_aux/ledger_aux_5board.csv")
    aux["c6"] = aux["code"].astype(str).str.zfill(6)
    aux["buy_date"] = aux["buy_date"].astype(str).str[:10]
    aux["buy_hhmm"] = 925
    aux["orig_buy_px"] = np.nan
    aux["ret"] = aux["net_ret"].astype(float)
    ds_list.append({
        "id": "5b_aux94", "order": "附", "name": "附. 独立五板 (09:25直买 · 93%缓冲旧版94笔)",
        "is_0925_direct": True, "fee_bps": 20, "df": aux,
    })

    # 5. 超跌撬板 V2.1 (16 slot / 435 passing >=165)
    lpr = pd.read_csv(f"{SIM}/backtests_astock/redteam_full_audit_20261123/partC_clean_ledgers_v191/ledger_pry_v21_ss165_clean.csv")
    lpr["c6"] = lpr["code"].astype(str).str.zfill(6)
    lpr["buy_date"] = lpr["buy_date"].astype(str).str[:10]
    lpr["buy_hhmm"] = 925
    lpr["orig_buy_px"] = lpr["buy_price"].astype(float)
    lpr["ret"] = lpr["net_ret"].astype(float)
    ds_list.append({
        "id": "5a_pry_slot", "order": "5", "name": "5. 超跌撬板 (09:25直买 · V2.1单仓)",
        "is_0925_direct": True, "fee_bps": 20, "df": lpr.copy(),
    })
    ppr = pd.read_csv(f"{SIM}/backtests_astock/mkt_water_scoring_audit_20261123/part2_2to3_pry/pool_pry_full_clean.csv")
    ppr = ppr[ppr["base_score"] >= 165].copy()
    ppr["c6"] = ppr["code"].astype(str).str.zfill(6)
    ppr["buy_date"] = ppr["buy_date"].astype(str).str[:10]
    ppr["buy_hhmm"] = 925
    ppr["orig_buy_px"] = ppr["buy_price"].astype(float)
    ppr["ret"] = ppr["net_ret"].astype(float)
    ds_list.append({
        "id": "5b_pry_pool", "order": "5", "name": "5. 超跌撬板 (09:25直买 · >=165全过线信号池)",
        "is_0925_direct": True, "fee_bps": 20, "df": ppr.copy(),
    })

    # 6. 20cm 深水低开 V1.1 (S>=82 199 trades, A>=76 285 trades)
    for fn, lid, nm in [
        ("final_v11_ledger_S82.csv", "6a_20cm_S82", "6. 20cm 深水低开 (09:25直买 · S>=82单仓)"),
        ("final_v11_ledger.csv", "6b_20cm_A76", "6. 20cm 深水低开 (09:25直买 · A>=76单仓)"),
    ]:
        d20 = pd.read_csv(f"{SIM}/backtests_astock2/rd022_20cm_strategy_suite_20261124/v11_unified_redteam_attack/{fn}")
        d20["c6"] = d20["c6"].astype(str).str.zfill(6)
        d20["buy_date"] = d20["buy_date"].astype(str).str[:10]
        d20["buy_hhmm"] = 925
        d20["orig_buy_px"] = np.nan  # ledger buy_px is adjusted; use daily raw open
        d20["ret"] = d20["net_ret_eval"].astype(float) if "net_ret_eval" in d20.columns else d20["net_ret"].astype(float)
        ds_list.append({
            "id": lid, "order": "6", "name": nm,
            "is_0925_direct": True, "fee_bps": 30, "df": d20,
        })

    # 7. 高标首阴 V5.1 (42 trades: 22 @0925 平红开, 20 breakout)
    lhi = pd.read_csv(f"{SIM}/backtests_astock/redteam_full_audit_20261123/partC_clean_ledgers_v191/ledger_high_v51_clean.csv")
    lhi["c6"] = lhi["code"].astype(str).str.zfill(6)
    lhi["buy_date"] = lhi["buy_date"].astype(str).str[:10]
    lhi["buy_hhmm"] = pd.to_numeric(lhi["buy_hhmm"], errors="coerce").fillna(935).astype(int)
    lhi["orig_buy_px"] = lhi["buy_price"].astype(float)
    lhi["ret"] = lhi["net_ret"].astype(float)
    ds_list.append({
        "id": "7a_high_0925", "order": "7", "name": "7. 高标首阴 (平红开09:25直买子集 · V5.1单仓)",
        "is_0925_direct": True, "fee_bps": 20, "df": lhi[lhi["buy_hhmm"] == 925].copy(),
    })
    ds_list.append({
        "id": "7b_high_all", "order": "7", "name": "7. 高标首阴 (V5.1单仓全量含绿开11:30突破)",
        "is_0925_direct": False, "fee_bps": 20, "df": lhi.copy(),
    })

    # 8. 反攻 (M4_PureTape_Integer Top 3 equal-weight basket)
    fg_w = pd.read_parquet(f"{SIM}/backtests_astock/v22_fangong_scorecard_20261201/data/w2_winner_scores.parquet")
    for coh, lid, nm in [
        ("Base_Tape17", "8a_fangong_tape17", "8. 反攻 (09:25直买 · M4 Top3 Tape17篮子)"),
        ("Base_Union22", "8b_fangong_union22", "8. 反攻 (09:25直买 · M4 Top3 Union22篮子)"),
    ]:
        sub = fg_w[(fg_w["cohort"] == coh) & (fg_w["p_gate"] == 0)].copy()
        ev = ssa.eval_scorecard_waves(sub, "M4_PureTape_Integer", top_k=3, ret_col="ret_h5", idx4x_col="im_4x_h5")
        pk = ev["picks_df"].copy()
        pk["c6"] = pk["code6"].astype(str).str.zfill(6)
        pk["buy_date"] = pk["buy_date"].astype(str).str[:10]
        pk["buy_hhmm"] = 925
        pk["orig_buy_px"] = np.nan
        pk["ret"] = pk["ret_h5"].astype(float)
        ds_list.append({
            "id": lid, "order": "8", "name": nm,
            "is_0925_direct": True, "fee_bps": 30, "df": pk,
        })
    v23_fg_dts = {"2022-10-13", "2023-07-26", "2023-12-29", "2024-09-25", "2026-11-05"}
    pk17 = ds_list[-2]["df"]
    ds_list.append({
        "id": "8c_fangong_v23_5w", "order": "8", "name": "8. 反攻 (V23实盘空仓5轮 Top3篮子)",
        "is_0925_direct": True, "fee_bps": 30, "df": pk17[pk17["buy_date"].isin(v23_fg_dts)].copy(),
    })

    # V22 Champion 277 slot trades (09:25 direct subset)
    v22c = pd.read_csv(f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly/v22_trades_champion.csv")
    v22c["c6"] = v22c["code"].astype(str).str.zfill(6)
    v22c["buy_date"] = v22c["buy_date"].astype(str).str[:10]
    v22c["buy_hhmm"] = pd.to_numeric(v22c["buy_hhmm"], errors="coerce").fillna(925).astype(int)
    v22c["orig_buy_px"] = np.nan
    v22c["ret"] = v22c["net_ret"].astype(float)
    ds_list.append({
        "id": "9_v22_champ_0925", "order": "9", "name": "合体. V22.0实盘单仓槽位 (09:25直买全集)",
        "is_0925_direct": True, "fee_bps": 30, "df": v22c[v22c["buy_hhmm"] == 925].copy(),
    })

    return ds_list


def load_daily_lookup(needed_pairs: set[tuple[str, str]]) -> dict[tuple[str, str], dict]:
    codes = sorted({c for c, _ in needed_pairs})
    tks = sorted({f"{c}.SH" for c in codes if c.startswith("6")} | {f"{c}.SZ" for c in codes if c.startswith(("0", "3"))})
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    flt = (ds.field("date") >= pd.Timestamp("2020-12-01")) & ds.field("ticker").isin(tks)
    da = ds.dataset(f"{SIM}/data/cn_hk_price_db/a_daily.parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    dd = ds.dataset(f"{SIM}/data/cn_hk_price_db/a_delisted_daily.parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    da["dl"], dd["dl"] = 0, 1
    df = pd.concat([da, dd], ignore_index=True)
    df = df[df["volume"] > 0].copy()
    df["c6"] = df["ticker"].astype(str).str[:6]
    df["dt"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values(["c6", "dt", "dl"]).drop_duplicates(["c6", "dt"], keep="first").reset_index(drop=True)
    df["adjf"] = np.where((df["close"] > 0) & (df["adj_close"] > 0), df["adj_close"] / df["close"], 1.0)
    g = df.groupby("c6", sort=False)
    df["pre_c"] = g["close"].shift(1) * g["adjf"].shift(1) / df["adjf"]
    lim = np.where(df["c6"].str.startswith(("300", "301", "688", "689")), 0.20, 0.10)
    df["zt_px"] = np.floor(df["pre_c"] * (1.0 + lim) * 100.0 + 0.5 + 1e-9) / 100.0
    out = {}
    for r in df.itertuples(index=False):
        if (r.c6, r.dt) in needed_pairs:
            out[(r.c6, r.dt)] = {
                "open": float(r.open), "high": float(r.high), "low": float(r.low), "close": float(r.close),
                "pre_c": float(r.pre_c) if pd.notna(r.pre_c) else np.nan,
                "zt_px": float(r.zt_px) if pd.notna(r.zt_px) else np.nan,
            }
    return out


def load_5m_features(needed_pairs: set[tuple[str, str]]) -> dict[tuple[str, str], dict]:
    """Load bar1 (09:35), bar2 (09:40), and post-bar1 (09:40..15:00) metrics for needed pairs."""
    bars: dict[tuple[str, str], dict[int, tuple[float, float, float, float]]] = {}

    def ingest_df(df: pd.DataFrame, dt_col: str, hh_col: str):
        if df.empty:
            return
        df = df.copy()
        df["c6"] = df["c6"].astype(str).str[:6].str.zfill(6)
        df["dt_str"] = df[dt_col].astype(str).str[:10]
        # Pre-filter quickly by pair tuple
        m = [((c, d) in needed_pairs) for c, d in zip(df["c6"], df["dt_str"])]
        sub = df.loc[m]
        for r in sub.itertuples(index=False):
            key = (r.c6, r.dt_str)
            hh = int(getattr(r, hh_col))
            d = bars.setdefault(key, {})
            if hh not in d:
                d[hh] = (float(r.open), float(r.high), float(r.low), float(r.close))

    sources = [
        (f"{SIM}/data/all_strategies_5m_complete_pit.parquet", "date", "hhmm_int"),
        (f"{SIM}/backtests_astock2/data_5y/cand_3to4_5m_bars.parquet", "date", "hhmm_int"),
        (f"{SIM}/backtests_astock2/rd039_single_strat_sharpe_lift_20261126/front1_2to3_20cm_cond/_cache_5m_baostock_patch.parquet", "date", "hhmm_int"),
        (f"{SIM}/output/slippage_velocity_audit_20261125/part2_trigger_price_opt/_patch_5m_bars.parquet", "date", "hhmm_int"),
        (f"{SIM}/backtests_astock2/_archive/20261116/old_phase1_phase2_supersede/p2_4to5/cand_4to5_5m_bars.parquet", "date", "hhmm_int"),
        (f"{SIM}/backtests_astock2/rd052_leader_limitdown_exit_score_20261127/rd052_5m_bars_cache.parquet", "dt", "hhmm_int"),
        (f"{SIM}/backtests_astock2/rd053_yizi_youzi_leader_hold_20261127/rd053_5m_bars_cache.parquet", "dt", "hhmm_int"),
        (f"{OUT}/baostock_5m_backfill.parquet", "date", "hhmm_int"),
    ]
    for path, dc, hc in sources:
        if os.path.exists(path):
            df = pd.read_parquet(path, columns=["c6", dc, hc, "open", "high", "low", "close"])
            ingest_df(df, dc, hc)

    # Also read firstboard_5m_5y_pit.db for any remaining gaps (?mode=ro)
    rem = needed_pairs - set(bars.keys())
    if rem:
        con = sqlite3.connect(f"file:{SIM}/backtests_astock2/data_5y/firstboard_5m_5y_pit.db?mode=ro", uri=True)
        rem_codes = sorted({c for c, _ in rem})
        qmarks = ",".join("?" for _ in rem_codes)
        q = f"SELECT sec_code, trade_date, bar_time, open, high, low, close FROM firstboard_5m_kline WHERE sec_code IN ({qmarks})"
        for c6, dt, bt, op, hi, lo, cl in con.execute(q, rem_codes):
            key = (str(c6).zfill(6), str(dt)[:10])
            if key in rem:
                hh_s = str(bt).replace(":", "")[-6:-2] if len(str(bt)) >= 12 else str(bt).replace(":", "")[:4]
                hh = int(hh_s) if hh_s.isdigit() else 0
                if hh > 0:
                    bars.setdefault(key, {}).setdefault(hh, (float(op), float(hi), float(lo), float(cl)))
        con.close()

    feats = {}
    for key, hh_map in bars.items():
        if 935 not in hh_map:
            continue
        b1_o, b1_h, b1_l, b1_c = hh_map[935]
        b2_h, b2_l, b2_c = (hh_map[940][1], hh_map[940][2], hh_map[940][3]) if 940 in hh_map else (np.nan, np.nan, np.nan)
        post = [v for hh, v in hh_map.items() if hh > 935]
        post_low = min(v[2] for v in post) if post else np.nan
        post_high = max(v[1] for v in post) if post else np.nan
        day_low_5m = min(v[2] for v in hh_map.values())
        day_high_5m = max(v[1] for v in hh_map.values())
        feats[key] = {
            "n_bars": len(hh_map),
            "b1_o": b1_o, "b1_h": b1_h, "b1_l": b1_l, "b1_c": b1_c,
            "b2_h": b2_h, "b2_l": b2_l, "b2_c": b2_c,
            "post_low": post_low, "post_high": post_high,
            "day_low_5m": day_low_5m, "day_high_5m": day_high_5m,
        }
    return feats


def calc_stats(sub: pd.DataFrame, ret_col: str = "ret") -> dict:
    n = int(len(sub))
    if n == 0:
        return {"n": 0, "wr_pct": None, "mean_pct": None, "med_pct": None, "big_loss_pct": None, "zt_d0_pct": None}
    r = sub[ret_col].to_numpy(float)
    wr = float((r > 0).mean() * 100.0)
    mn = float(r.mean() * 100.0)
    md = float(np.median(r) * 100.0)
    bl = float((r <= -0.07).mean() * 100.0)
    zt_rate = float(sub["is_zt_d0"].mean() * 100.0) if "is_zt_d0" in sub.columns else None
    return {
        "n": n,
        "wr_pct": round(wr, 2),
        "mean_pct": round(mn, 2),
        "med_pct": round(md, 2),
        "big_loss_pct": round(bl, 2),
        "zt_d0_pct": round(zt_rate, 2) if zt_rate is not None else None,
    }


def enrich_trades(df: pd.DataFrame, dmap: dict, f5m: dict) -> pd.DataFrame:
    rows = []
    for r in df.itertuples(index=False):
        key = (r.c6, r.buy_date)
        db = dmap.get(key)
        fm = f5m.get(key)
        if db is None or fm is None:
            continue
        op = db["open"]
        zt = db["zt_px"]
        is_zt_d0 = bool(np.isfinite(zt) and db["close"] >= zt - 0.01)
        orig_px = float(r.orig_buy_px) if pd.notna(r.orig_buy_px) and r.orig_buy_px > 0 else op
        eps = 0.005
        rows.append({
            "c6": r.c6, "buy_date": r.buy_date, "buy_hhmm": int(r.buy_hhmm),
            "ret": float(r.ret), "orig_px": orig_px,
            "open_d": op, "high_d": db["high"], "low_d": db["low"], "close_d": db["close"],
            "pre_c": db["pre_c"], "zt_px": zt, "is_zt_d0": is_zt_d0,
            "b1_o": fm["b1_o"], "b1_h": fm["b1_h"], "b1_l": fm["b1_l"], "b1_c": fm["b1_c"],
            "b2_l": fm["b2_l"], "post_low": fm["post_low"], "day_low_5m": fm["day_low_5m"],
            "b1_open_match": abs(fm["b1_o"] - op) <= max(0.02, op * 0.002),
            "b1_no_dip": fm["b1_l"] >= op - eps,
            "b1_strict_dip": fm["b1_l"] < op - eps,
            "b1_lit_le": fm["b1_l"] <= op + eps,
            "b1_hit15": fm["b1_h"] >= op * 1.015 - 1e-9,
            "b1_hit35": fm["b1_h"] >= op * 1.035 - 1e-9,
            "b1_c_le_open": fm["b1_c"] <= op + eps,
            "b1_c_gt15": fm["b1_c"] >= op * 1.015 - 1e-9,
            "b1_c_gt35": fm["b1_c"] >= op * 1.035 - 1e-9,
            "post_hit_open": pd.notna(fm["post_low"]) and (fm["post_low"] <= op + eps),
            "post_never_open": pd.notna(fm["post_low"]) and (fm["post_low"] > op + eps),
            "day_strict_dip": fm["day_low_5m"] < op - eps,
            "day_hit_open": fm["day_low_5m"] <= op + eps,
            "b2_hit_open": pd.notna(fm["b2_l"]) and (fm["b2_l"] <= op + eps),
        })
    return pd.DataFrame(rows)


def analyze_slices(edf: pd.DataFrame) -> dict:
    if edf.empty:
        return {}
    slices = {
        "base": edf,
        "A_b1_no_dip": edf[edf["b1_no_dip"]],
        "A_never_open_day": edf[edf["b1_no_dip"] & edf["post_never_open"]],
        "B1_lit_15_le_open": edf[edf["b1_hit15"] & edf["b1_lit_le"]],
        "B1_strict_15_dip": edf[edf["b1_hit15"] & edf["b1_strict_dip"]],
        "B1_strict_b1_weak": edf[edf["b1_hit15"] & edf["b1_strict_dip"] & edf["b1_c_le_open"]],
        "B1_strict_b1_strong": edf[edf["b1_hit15"] & edf["b1_strict_dip"] & (~edf["b1_c_le_open"])],
        "B2_lit_35_le_open": edf[edf["b1_hit35"] & edf["b1_lit_le"]],
        "B2_strict_35_dip": edf[edf["b1_hit35"] & edf["b1_strict_dip"]],
        "B3_lit_le_open": edf[edf["b1_lit_le"]],
        "B3_strict_b1_dip": edf[edf["b1_strict_dip"]],
        "B_post_hit_open": edf[edf["post_hit_open"]],
        "B_day_strict_dip": edf[edf["day_strict_dip"]],
        "B_b2_hit_open": edf[edf["b2_hit_open"]],
        "C_causal15_post_pull": edf[edf["b1_no_dip"] & edf["b1_hit15"] & edf["post_hit_open"]],
        "C_causal15_never_back": edf[edf["b1_no_dip"] & edf["b1_hit15"] & edf["post_never_open"]],
        "C_causal35_post_pull": edf[edf["b1_no_dip"] & edf["b1_hit35"] & edf["post_hit_open"]],
        "C_causal35_never_back": edf[edf["b1_no_dip"] & edf["b1_hit35"] & edf["post_never_open"]],
    }
    return {k: calc_stats(v) for k, v in slices.items()}


def sim_exec_policies(edf: pd.DataFrame) -> dict:
    """Compare V23 +3.5% vs +1.5% vs 0%(open) vs Skip on spike & full 09:25 events."""
    if edf.empty:
        return {}
    out = {}

    def adj_ret_vec(sub: pd.DataFrame, target_mult: float, use_b1c_if_below: bool = False) -> np.ndarray:
        vals = []
        for r in sub.itertuples(index=False):
            cap = round2(r.open_d * target_mult)
            if np.isfinite(r.zt_px):
                cap = min(cap, r.zt_px)
            px = min(r.b1_c, cap) if (use_b1c_if_below and r.b1_c <= cap) else cap
            nr = (1.0 + r.ret) * (r.orig_px / px) - 1.0
            vals.append(nr)
        return np.array(vals, dtype=float)

    # Event 1: bar1 spiked >= +3.5% (V23 tolerance trigger!)
    # Note: zero tautology - only evaluate post-bar1 (09:35..15:00) fills (and strict dip < open for 0%)
    ev35 = edf[edf["b1_hit35"]].copy()
    out["event_spike35_n"] = int(len(ev35))
    if not ev35.empty:
        ev_res = {}
        for p_lbl, mult, cond_post in [
            ("v23_35", 1.035, ev35["post_low"] <= ev35["open_d"] * 1.035 + 0.005),
            ("cap_15", 1.015, ev35["post_low"] <= ev35["open_d"] * 1.015 + 0.005),
            ("hang_00_open", 1.000, ev35["post_hit_open"]),
        ]:
            s_post = ev35[cond_post].copy()
            s_post["adj_ret"] = adj_ret_vec(s_post, mult)
            ev_res[f"{p_lbl}_post_bar1"] = calc_stats(s_post, "adj_ret")
            ev_res[f"{p_lbl}_post_opp_mean_pct"] = round(float(s_post["adj_ret"].sum() / len(ev35) * 100.0), 2)
        # Also strict bar1_close > open*1.035 (at 09:35 still strictly above +3.5%, 100% causal!)
        ev35_c = ev35[ev35["b1_c"] > ev35["open_d"] * 1.035 + 0.005].copy()
        ev_res["still_above35_at_0935_n"] = int(len(ev35_c))
        if not ev35_c.empty:
            for p_lbl, mult, cond_c in [
                ("v23_35", 1.035, ev35_c["post_low"] <= ev35_c["open_d"] * 1.035 + 0.005),
                ("cap_15", 1.015, ev35_c["post_low"] <= ev35_c["open_d"] * 1.015 + 0.005),
                ("hang_00_open", 1.000, ev35_c["post_hit_open"]),
            ]:
                sc = ev35_c[cond_c].copy()
                sc["adj_ret"] = adj_ret_vec(sc, mult)
                ev_res[f"causal0935_{p_lbl}"] = calc_stats(sc, "adj_ret")
                ev_res[f"causal0935_{p_lbl}_opp_mean_pct"] = round(float(sc["adj_ret"].sum() / len(ev35_c) * 100.0), 2)
            # Runaways that never came back to +3.5% after 09:35
            sn = ev35_c[ev35_c["post_low"] > ev35_c["open_d"] * 1.035 + 0.005].copy()
            ev_res["causal0935_never_back_35"] = calc_stats(sn, "ret")
        out["event_spike35"] = ev_res

    # Event 2: bar1 spiked >= +1.5% (missed +1.5% pre-bury)
    ev15 = edf[edf["b1_hit15"]].copy()
    out["event_spike15_n"] = int(len(ev15))
    if not ev15.empty:
        ev15_res = {}
        for p_lbl, mult, cond_post in [
            ("v23_chase_35", 1.035, (ev15["b1_c"] <= ev15["open_d"] * 1.035 + 0.005) | (ev15["post_low"] <= ev15["open_d"] * 1.035 + 0.005)),
            ("hang_15", 1.015, (ev15["b1_c"] <= ev15["open_d"] * 1.015 + 0.005) | (ev15["post_low"] <= ev15["open_d"] * 1.015 + 0.005)),
            ("hang_00_open_post", 1.000, ev15["post_hit_open"]),
        ]:
            use_b1c = p_lbl in ("v23_chase_35", "hang_15")
            s_post = ev15[cond_post].copy()
            s_post["adj_ret"] = adj_ret_vec(s_post, mult, use_b1c_if_below=use_b1c)
            ev15_res[f"{p_lbl}_post_or_b1c"] = calc_stats(s_post, "adj_ret")
            ev15_res[f"{p_lbl}_post_opp_mean_pct"] = round(float(s_post["adj_ret"].sum() / len(ev15) * 100.0), 2)
        # Strict < open - 0.005 intraday (non-tautological!)
        s_day0 = ev15[ev15["day_strict_dip"]].copy()
        s_day0["adj_ret"] = adj_ret_vec(s_day0, 1.000)
        ev15_res["hang_00_open_strict_day"] = calc_stats(s_day0, "adj_ret")
        ev15_res["hang_00_open_strict_day_opp_mean_pct"] = round(float(s_day0["adj_ret"].sum() / len(ev15) * 100.0), 2)
        # Causal at 09:35: bar1_close > open*1.015 (missed +1.5% by 09:35)
        ev15_c = ev15[ev15["b1_c"] > ev15["open_d"] * 1.015 + 0.005].copy()
        ev15_res["still_above15_at_0935_n"] = int(len(ev15_c))
        if not ev15_c.empty:
            for p_lbl, mult, cond_c, ub in [
                ("v23_chase_35", 1.035, (ev15_c["b1_c"] <= ev15_c["open_d"] * 1.035 + 0.005) | (ev15_c["post_low"] <= ev15_c["open_d"] * 1.035 + 0.005), True),
                ("hang_15", 1.015, ev15_c["post_low"] <= ev15_c["open_d"] * 1.015 + 0.005, False),
                ("hang_00_open", 1.000, ev15_c["post_hit_open"], False),
            ]:
                sc = ev15_c[cond_c].copy()
                sc["adj_ret"] = adj_ret_vec(sc, mult, use_b1c_if_below=ub)
                ev15_res[f"causal0935_{p_lbl}"] = calc_stats(sc, "adj_ret")
                ev15_res[f"causal0935_{p_lbl}_opp_mean_pct"] = round(float(sc["adj_ret"].sum() / len(ev15_c) * 100.0), 2)
        out["event_spike15"] = ev15_res

    # Grid across full 09:25 strategy if entering after bar1 (at 09:35:00):
    # if b1_c <= open*(1+tol) buy at b1_c; else hang at open*(1+tol) and fill if post_low <= open*(1+tol)
    grid = {}
    for tol in (0.0, 0.005, 0.015, 0.025, 0.035, 0.050, 0.250):
        fills = []
        for r in edf.itertuples(index=False):
            cap = round2(r.open_d * (1.0 + tol))
            if np.isfinite(r.zt_px):
                cap = min(cap, r.zt_px)
            if r.b1_c <= cap + 0.005:
                px = r.b1_c
            elif pd.notna(r.post_low) and r.post_low <= cap + 0.005:
                px = cap
            else:
                continue
            nr = (1.0 + r.ret) * (r.orig_px / px) - 1.0
            fills.append((nr, r.is_zt_d0))
        arr_r = np.array([x[0] for x in fills], dtype=float)
        n_f = len(arr_r)
        grid[f"tol_{tol*100:.1f}pct"] = {
            "fill_n": n_f,
            "fill_rate_pct": round(n_f / len(edf) * 100.0, 1),
            "wr_pct": round(float((arr_r > 0).mean() * 100.0), 2) if n_f else None,
            "mean_pct": round(float(arr_r.mean() * 100.0), 2) if n_f else None,
            "med_pct": round(float(np.median(arr_r) * 100.0), 2) if n_f else None,
            "big_loss_pct": round(float((arr_r <= -0.07).mean() * 100.0), 2) if n_f else None,
            "opp_mean_pct": round(float(arr_r.sum() / len(edf) * 100.0), 2),
        }
    out["late_0935_tol_grid"] = grid
    return out


def main():
    ds_list = load_all_datasets()
    needed = set()
    for d in ds_list:
        needed |= set(zip(d["df"]["c6"], d["df"]["buy_date"]))
    print(f"Loaded {len(ds_list)} datasets, unique (c6, buy_date) pairs = {len(needed)}", flush=True)

    dmap = load_daily_lookup(needed)
    f5m = load_5m_features(needed)
    print(f"Matched daily={len(dmap)}/{len(needed)}, 5m={len(f5m)}/{len(needed)}", flush=True)

    summary = {"meta": {"granularity": "5m (bar1=09:35=09:30..09:35, post_bar1=09:40..15:00)", "total_pairs": len(needed), "matched_daily": len(dmap), "matched_5m": len(f5m)}, "strategies": {}}
    all_0925_frames = []

    for d in ds_list:
        edf = enrich_trades(d["df"], dmap, f5m)
        if d["is_0925_direct"] and not d["id"].startswith(("9_", "1c_", "2b_", "3b_", "4_raw", "5b_pry_pool", "5b_aux", "5b_", "6b_", "8b_", "8c_")):
            tmp = edf.copy()
            tmp["strat_id"] = d["id"]
            all_0925_frames.append(tmp)

        oos = edf[edf["buy_date"] >= "2024-01-01"].copy()
        is_df = edf[edf["buy_date"] < "2024-01-01"].copy()
        match_rate_b1o = float(edf["b1_open_match"].mean() * 100.0) if len(edf) else 0.0
        summary["strategies"][d["id"]] = {
            "order": d["order"],
            "name": d["name"],
            "is_0925_direct": d["is_0925_direct"],
            "fee_bps": d["fee_bps"],
            "raw_n": int(len(d["df"])),
            "matched_5m_n": int(len(edf)),
            "b1_open_eq_daily_open_pct": round(match_rate_b1o, 2),
            "full_5y": analyze_slices(edf),
            "oos_2024_2026": analyze_slices(oos),
            "is_2021_2023": analyze_slices(is_df),
            "exec_policies_full": sim_exec_policies(edf) if d["is_0925_direct"] else {},
            "exec_policies_oos": sim_exec_policies(oos) if d["is_0925_direct"] else {},
        }

    # Pooled standalone 09:25 direct-buy trades across canonical tracks
    if all_0925_frames:
        pooled = pd.concat(all_0925_frames, ignore_index=True)
        pooled_dedup = pooled.drop_duplicates(["c6", "buy_date"]).copy()
        summary["strategies"]["POOLED_0925_V23_8STRAT"] = {
            "order": "ALL", "name": "汇总. V23八策略09:25直买去重并集(不含独立五板)",
            "is_0925_direct": True, "fee_bps": 25,
            "raw_n": int(len(pooled_dedup)), "matched_5m_n": int(len(pooled_dedup)),
            "full_5y": analyze_slices(pooled_dedup),
            "oos_2024_2026": analyze_slices(pooled_dedup[pooled_dedup["buy_date"] >= "2024-01-01"]),
            "is_2021_2023": analyze_slices(pooled_dedup[pooled_dedup["buy_date"] < "2024-01-01"]),
            "exec_policies_full": sim_exec_policies(pooled_dedup),
            "exec_policies_oos": sim_exec_policies(pooled_dedup[pooled_dedup["buy_date"] >= "2024-01-01"]),
        }

    with open(f"{OUT}/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved {OUT}/summary.json successfully!", flush=True)


if __name__ == "__main__":
    main()
