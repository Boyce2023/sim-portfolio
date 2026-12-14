#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_build_transition_panel.py — Build strictly PIT 5Y unbiased board-transition panel."""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd

from _panel_sources import attach_5m_sig, attach_authenticity, attach_sw2_and_mainline, load_margin_extra
from _scanner_common import CACHE_PANEL, FEE_80, SFC_PQ, load_csi300

SFC_COLS = [
    "date", "code6", "mkt", "is_st", "listed_days", "open", "high", "low", "close",
    "pre_close", "adj_close", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
    "amt_20d_mean", "turn_20d_mean", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
    "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60", "is_zt", "is_yizi",
    "is_dt", "streak", "zt_cnt_20d", "zt_cnt_60d", "seal_ratio", "first_seal_hhmm",
    "reopen_cnt", "lhb_listed", "lhb_inst_net_yi", "lhb_inst_net_1d_yi",
    "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
    "margin_elig", "rzye_yi", "rzmre_yi", "rzjme_yi", "rz_amt_share",
    "fund_cnt_strict_pit", "top50_pm_curr_yr_cnt",
]

SIG_EOD_COLS = [
    "amt_yi", "turn_pct", "real_free_mcap_yi", "amt_20d_mean", "turn_20d_mean",
    "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high",
    "dist_ma5", "dist_ma20", "dist_ma60", "zt_cnt_20d", "zt_cnt_60d",
    "seal_ratio", "first_seal_hhmm", "reopen_cnt", "lhb_listed",
    "lhb_inst_net_yi", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi",
    "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
    "fund_cnt_strict_pit", "top50_pm_curr_yr_cnt",
]

BUY_PIT_COLS = ["margin_elig", "rzye_yi", "rzmre_yi", "rzjme_yi", "rz_amt_share"]


def build_panel(force: bool = False) -> pd.DataFrame:
    if CACHE_PANEL.exists() and not force:
        return pd.read_parquet(CACHE_PANEL)
    t0 = time.time()
    sfc = pd.read_parquet(SFC_PQ, columns=SFC_COLS)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"])].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    mkt_zt_map = sfc.groupby("date")["is_zt"].sum().to_dict()

    _, _, c3_ret = load_csi300()
    c3_dts = sorted(c3_ret.keys())
    prev_c3 = {c3_dts[i]: c3_dts[i - 1] for i in range(1, len(c3_dts))}

    recs: list[dict[str, Any]] = []
    for c6, g in sfc.groupby("code6", sort=False):
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        if not is_zt.any():
            continue
        dts = g["date"].tolist()
        is_20 = (g["mkt"].iloc[0] == "20cm")
        op_lim = 0.195 if is_20 else 0.095
        is_st = g["is_st"].fillna(False).to_numpy(bool)
        ldays = g["listed_days"].fillna(0).to_numpy(int)
        op, hi, lo, cl, pc = (g[c].to_numpy(float) for c in ("open", "high", "low", "close", "pre_close"))
        ac, op_r = g["adj_close"].to_numpy(float), g["open_ret"].fillna(0.0).to_numpy(float)
        amt = g["amt_yi"].fillna(0.0).to_numpy(float)
        is_yz, is_dt = g["is_yizi"].fillna(False).to_numpy(bool), g["is_dt"].fillna(False).to_numpy(bool)
        stk = g["streak"].fillna(0).to_numpy(int)
        sig_arrs = {c: g[c].to_numpy() for c in SIG_EOD_COLS}
        buy_arrs = {c: g[c].to_numpy() for c in BUY_PIT_COLS}
        n = len(dts)
        for i in range(1, n - 1):
            s = i - 1
            k = int(stk[s])
            if (not is_zt[s]) or k < 1:
                continue
            sd, bd = dts[s], dts[i]
            if bd < "2021-01-04" or bd > "2026-12-10" or is_st[s] or is_st[i] or ldays[s] <= 20:
                continue
            if op[i] <= 0 or cl[i] <= 0 or amt[i] <= 0 or (is_yz[i] and is_zt[i]) or op_r[i] >= op_lim:
                continue
            ao_i = ac[i] * (op[i] / cl[i])
            if not (ao_i > 0):
                continue
            ex_i = i + 1
            if is_zt[i]:
                while ex_i < n - 1 and is_zt[ex_i]:
                    ex_i += 1
            dt_def = False
            while ex_i < n - 1 and is_dt[ex_i]:
                dt_def = True
                ex_i += 1
                if not (is_yz[ex_i] and is_dt[ex_i]):
                    break
            sp = (ac[ex_i] * (op[ex_i] / cl[ex_i])) if (dt_def and op[ex_i] > 0 and cl[ex_i] > 0) else ac[ex_i]
            if not (sp > 0):
                continue
            r80 = (sp / ao_i) * (1.0 - FEE_80) - 1.0
            if not np.isfinite(r80):
                continue
            d0 = i - k - 1
            grp = ("20cm_1to2" if k == 1 else "20cm_2plus") if is_20 else (
                "10cm_1to2" if k == 1 else ("10cm_2to3" if k == 2 else ("10cm_3to4" if k == 3 else "10cm_4to5+"))
            )
            row = {
                "sig_date": sd, "buy_date": bd, "exit_date": dts[ex_i], "code6": c6, "grp": grp, "k": k,
                "is_20": is_20, "d0_prev_zt": bool(d0 > 0 and is_zt[d0 - 1]), "open_ret": float(op_r[i]),
                "sig_yizi": bool(is_yz[s]), "sig_amp": float((hi[s] - lo[s]) / pc[s]) if pc[s] > 0 else np.nan,
                "sig_intraday_ret": float(cl[s] / op[s] - 1.0) if op[s] > 0 else np.nan,
                "mkt_zt_total": int(mkt_zt_map.get(sd, 0)),
                "d0_c3_ret": float(c3_ret.get(prev_c3.get(bd, ""), 0.0)), "net_ret_080": float(r80),
            }
            for c in SIG_EOD_COLS:
                row[c] = sig_arrs[c][s]
            for c in BUY_PIT_COLS:
                row[c] = buy_arrs[c][i]
            recs.append(row)
    df = pd.DataFrame(recs)
    del sfc
    buy_keys = set(zip(df["buy_date"], df["code6"]))
    sig_keys = set(zip(df["sig_date"], df["code6"]))
    df = df.merge(load_margin_extra(buy_keys), on=["buy_date", "code6"], how="left")
    df = attach_sw2_and_mainline(df)
    df = attach_authenticity(df, buy_keys)
    df = attach_5m_sig(df, sig_keys)
    df["vol_surge_20d"] = np.where(df["amt_20d_mean"] > 0, df["amt_yi"] / df["amt_20d_mean"], np.nan)
    df["turn_surge_20d"] = np.where(df["turn_20d_mean"] > 0, df["turn_pct"] / df["turn_20d_mean"], np.nan)
    df["lhb_quant_share"] = np.where((df["amt_yi"] > 0) & df["lhb_quant_net_yi"].notna(), df["lhb_quant_net_yi"] / df["amt_yi"], np.nan)
    df["lhb_youzi_share"] = np.where((df["amt_yi"] > 0) & df["lhb_youzi_net_yi"].notna(), df["lhb_youzi_net_yi"] / df["amt_yi"], np.nan)
    df["lhb_inst_share"] = np.where((df["amt_yi"] > 0) & df["lhb_inst_net_yi"].notna(), df["lhb_inst_net_yi"] / df["amt_yi"], np.nan)
    df["youzi_minus_quant"] = df["lhb_youzi_net_yi"] - df["lhb_quant_net_yi"]
    df["rzjme_to_amt"] = np.where((df["amt_yi"] > 0) & df["rzjme_yi"].notna(), df["rzjme_yi"] / df["amt_yi"], np.nan)
    df.to_parquet(CACHE_PANEL, index=False)
    print(f"[build_panel] rows={len(df):,} cols={len(df.columns)} in {time.time()-t0:.1f}s", flush=True)
    return df


if __name__ == "__main__":
    build_panel(force=True)
