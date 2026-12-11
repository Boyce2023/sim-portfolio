#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2b4_s45_factors.py — Line 2 (Filter/Weight S4.5) & Line 3 (n1_open<-1% Exit Replace) on _cache_joint."""
from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import _w2b4_data as wd  # noqa: E402
import _w2b4_exits_and_eval as we  # noqa: E402
import _w2b4_gate5 as wg  # noqa: E402

if str(wd.JW_DIR) not in sys.path:
    sys.path.insert(0, str(wd.JW_DIR))
import _jw_common as jwc  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_eval as jwe  # noqa: E402


def load_s45_pit_features(codes: set[str]) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Load strictly PIT T-1/T-2 features (full-market ret20 rank!) & STK arrays for S4.5 codes."""
    cols = [
        "date", "code6", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close",
        "ret", "open_ret", "amt_yi", "amt_20d_mean", "ret_20d",
        "is_zt", "is_dt", "is_yizi", "lhb_listed", "lhb_youzi_net_yi", "lhb_lasa_buy_pct",
    ]
    sfc = pd.read_parquet(wd.SFC_PQ, columns=cols)
    sfc["c6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc = sfc.sort_values(["c6", "date"], kind="mergesort").drop_duplicates(["c6", "date"], keep="last").reset_index(drop=True)
    clean_cs = (~sfc["is_st"].fillna(False)) & (sfc["listed_days"].fillna(0) > 20)
    sfc["ret20_pct_rk"] = sfc["ret_20d"].where(clean_cs).groupby(sfc["date"]).rank(pct=True)

    sfc = sfc[sfc["c6"].isin(codes)].copy().reset_index(drop=True)
    sfc["adj_mult"] = np.where(sfc["close"] > 0, sfc["adj_close"] / sfc["close"], 1.0)
    sfc["amt_ratio_20d"] = np.where(sfc["amt_20d_mean"] > 0, sfc["amt_yi"] / sfc["amt_20d_mean"], np.nan)
    g = sfc.groupby("c6", sort=False)
    sfc["ma5_adj"] = g["adj_close"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    for c in ["date", "ret20_pct_rk", "ret_20d", "amt_ratio_20d", "amt_yi", "lhb_listed", "lhb_youzi_net_yi", "lhb_lasa_buy_pct"]:
        sfc[f"t1_{c}"] = g[c].shift(1)
    sfc["t2_amt_ratio_20d"] = g["amt_ratio_20d"].shift(2)
    sfc["t1_cont_vol"] = (sfc["t1_amt_ratio_20d"] >= 1.5) & (sfc["t2_amt_ratio_20d"] >= 1.2)
    stk = wd._build_stk_dict(sfc)
    feat_cols = [
        "c6", "date", "is_zt", "adj_close", "adj_mult",
        "t1_date", "t1_ret20_pct_rk", "t1_ret_20d", "t1_amt_ratio_20d", "t2_amt_ratio_20d",
        "t1_cont_vol", "t1_lhb_listed", "t1_lhb_youzi_net_yi", "t1_lhb_lasa_buy_pct",
    ]
    return sfc[feat_cols].copy(), stk


def attach_pit_to_s45(df_s45: pd.DataFrame, feat_df: pd.DataFrame, stk: dict[str, dict[str, Any]]) -> pd.DataFrame:
    out = df_s45.copy()
    out["c6_key"] = out["code6"].astype(str).str.zfill(6)
    out["bd_key"] = out["buy_date"].astype(str).str[:10]
    m = out.merge(feat_df, left_on=["c6_key", "bd_key"], right_on=["c6", "date"], how="left", suffixes=("", "_sfc"))
    # Strict PIT guard: t1_date < bd_key wherever matched
    has_match = m["t1_date"].notna()
    assert (m.loc[has_match, "t1_date"] < m.loc[has_match, "bd_key"]).all(), "PIT VIOLATION on S4.5 t1_date"

    n1_open_ret = np.full(len(m), np.nan, dtype=float)
    cut_ret80 = np.full(len(m), np.nan, dtype=float)
    cut_ed = np.empty(len(m), dtype=object); cut_ed[:] = None
    cut_eh = np.full(len(m), -1, dtype=int)
    cut_mtm = np.empty(len(m), dtype=object); cut_mtm[:] = None
    dt_lock_n1 = np.zeros(len(m), dtype=bool)

    for idx, r in enumerate(m.itertuples(index=False)):
        if bool(getattr(r, "is_untrig", False)) or str(r.sid) == "s_fangong":
            continue
        sc_c = stk.get(str(r.c6_key))
        if sc_c is None:
            continue
        i0 = sc_c["d2i"].get(str(r.bd_key))
        if i0 is None or i0 + 1 >= len(sc_c["dates"]):
            continue
        c0_adj = float(sc_c["adj_close"][i0])
        t1_op_adj = float(sc_c["open"][i0 + 1]) * float(sc_c["adj_mult"][i0 + 1])
        if c0_adj > 0:
            n1_open_ret[idx] = t1_op_adj / c0_adj - 1.0
        mtm_raw = json.loads(r.mtm_pairs_json) if isinstance(r.mtm_pairs_json, str) else r.mtm_pairs_json
        if str(r.exit_date)[:10] > str(r.bd_key) and mtm_raw and float(mtm_raw[0][1]) > 0:
            buy_adj = c0_adj / float(mtm_raw[0][1])
        elif int(r.buy_hhmm) <= 925:
            buy_adj = float(sc_c["open"][i0]) * float(sc_c["adj_mult"][i0])
        else:
            continue
        ed_i, ex_hh, ex_px, dt_car = we._resolve_dt_carry(sc_c, i0 + 1, want_open=True)
        dt_lock_n1[idx] = bool(dt_car)
        ex_adj = ex_px * float(sc_c["adj_mult"][ed_i])
        r80 = (ex_adj / buy_adj) * (1.0 - 0.0080) - 1.0
        cut_ret80[idx] = float(r80)
        cut_ed[idx] = str(sc_c["dates"][ed_i])
        cut_eh[idx] = int(ex_hh)
        buy_px_raw = buy_adj / float(sc_c["adj_mult"][i0])
        mp = we.build_trade_mtm_map(sc_c, str(r.bd_key), buy_px_raw, str(sc_c["dates"][ed_i]), float(r80))
        cut_mtm[idx] = json.dumps([[d, float(v)] for d, v in mp.items()])

    m["n1_open_ret"] = n1_open_ret
    m["cut_ret80"] = cut_ret80
    m["cut_ed"] = cut_ed
    m["cut_eh"] = cut_eh
    m["cut_mtm"] = cut_mtm
    m["cut_dt_carry"] = dt_lock_n1
    return m
