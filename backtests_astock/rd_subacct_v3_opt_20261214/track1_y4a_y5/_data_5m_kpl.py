#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_data_5m_kpl.py — Strict-PIT KPL sector heat, LHB 1d, market ecology, and 5m loader."""
from __future__ import annotations

import json, sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _data_pit import KPL_JSONL, M5_PIT_PQ, MB_PQ, ROOT, SFC_PQ

LHB_DIR = str(ROOT / "sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor")
if LHB_DIR not in sys.path:
    sys.path.insert(0, LHB_DIR)
from _lhb_1d import load_pure_1d_lhb  # noqa: E402


def load_lhb_1d_full(min_date: str = "2021-07-01") -> pd.DataFrame:
    agg, _ = load_pure_1d_lhb(min_date)
    agg["lhb1d_lasa_pct"] = np.where(
        agg["lhb1d_total_buy_yi"] > 0,
        agg["lhb1d_lasa_buy_yi"] / agg["lhb1d_total_buy_yi"] * 100.0,
        0.0,
    )
    keep = [
        "date", "code6", "lhb1d_listed", "lhb1d_yz_pos_net_yi", "lhb1d_yz_net_yi",
        "lhb1d_yz_max_net_yi", "lhb1d_inst_net_yi", "lhb1d_quant_net_yi",
        "lhb1d_lasa_pct", "lhb1d_famous_net_yi",
    ]
    return agg[keep].copy()


def load_kpl_plate_heat(df_base: pd.DataFrame) -> pd.DataFrame:
    """Strict PIT T-day KPL plate heat: max ZT count and avg ret across stock's plates."""
    zt_map = {(d, c): bool(z) for d, c, z in zip(df_base["date"], df_base["code6"], df_base["is_zt"].fillna(False))}
    ret_map = {(d, c): float(r) for d, c, r in zip(df_base["date"], df_base["code6"], df_base["ret"].fillna(0.0))}
    rows: list[tuple[str, str, int, float]] = []
    with open(KPL_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            dt = str(obj.get("date", ""))[:10]
            if dt < "2021-08-01":
                continue
            stk_best: dict[str, tuple[int, float]] = {}
            for pl in obj.get("plates", []):
                pname = str(pl.get("plate", ""))
                if not pname or pname == "其他":
                    continue
                c6s = [str(x[0]).strip().zfill(6) for x in pl.get("stocks", []) if x]
                if not c6s:
                    continue
                z_cnt = sum(1 for c in c6s if zt_map.get((dt, c), False))
                rets = [ret_map[(dt, c)] for c in c6s if (dt, c) in ret_map]
                avg_r = float(np.mean(rets)) if rets else 0.0
                for c in c6s:
                    prev = stk_best.get(c)
                    if prev is None or (z_cnt, avg_r) > prev:
                        stk_best[c] = (z_cnt, avg_r)
            for c, (zc, ar) in stk_best.items():
                rows.append((dt, c, zc, ar))
    return pd.DataFrame(rows, columns=["date", "code6", "plate_zt_cnt", "plate_avg_ret"])


def load_mkt_ecology(df_all: pd.DataFrame) -> pd.DataFrame:
    """Compute strict T-1 market ecology from daily panel + mkt_breadth_daily_pit."""
    d = df_all[~df_all["is_st"].fillna(True)].sort_values(["code6", "date"], kind="mergesort")
    g = d.groupby("code6", sort=False)
    prev_stk = g["streak"].shift(1).fillna(0)
    is_zt_b = d["is_zt"].fillna(False).astype(bool)
    d10 = d[d["mkt"] != "20cm"]
    max_lb = d10.groupby("date")["streak"].max().fillna(0).rename("mkt_max_lb")
    lb2 = d[prev_stk >= 2]
    lb_prem = lb2.groupby("date")["ret"].mean().mul(100.0).rename("lb_prem")
    lb_promo = lb2.assign(_z=is_zt_b).groupby("date")["_z"].mean().mul(100.0).rename("lb_promo")
    mkt_t = d.groupby("date")["amt_yi"].sum().div(10000.0).rename("mkt_t")
    eco = pd.DataFrame({"date": sorted(d["date"].unique())}).set_index("date")
    eco = eco.join([max_lb, lb_prem, lb_promo, mkt_t]).sort_index()
    eco_t1 = eco.shift(1).rename(columns={c: f"t1_{c}" for c in eco.columns}).reset_index()
    mb = pd.read_parquet(MB_PQ, columns=["date", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt", "t1_mkt_amt_ratio_20d"])
    mb["date"] = mb["date"].astype(str).str[:10]
    return eco_t1.merge(mb, on="date", how="left")


def load_5m_pit_only(
    need_pairs: set[tuple[str, str]],
    op_map: dict[tuple[str, str], float],
    cl_map: dict[tuple[str, str], float],
) -> dict[tuple[str, str], np.ndarray]:
    """Load verified 5m bars strictly from all_strategies_5m_complete_pit.parquet only."""
    need_codes = sorted({c for c, _ in need_pairs})
    if not need_codes:
        return {}
    p5 = pq.read_table(
        M5_PIT_PQ,
        columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"],
        filters=[("c6", "in", need_codes)],
    ).to_pandas()
    if p5.empty:
        return {}
    p5["c6"] = p5["c6"].astype(str).str.zfill(6)
    p5["date"] = p5["date"].astype(str).str[:10]
    p5 = p5.sort_values(["c6", "date", "hhmm_int"], kind="mergesort")
    c6v, dtv = p5["c6"].to_numpy(), p5["date"].to_numpy()
    mat = p5[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(float)
    chg = np.flatnonzero((c6v[1:] != c6v[:-1]) | (dtv[1:] != dtv[:-1])) + 1
    bars: dict[tuple[str, str], np.ndarray] = {}
    for s, e in zip(np.concatenate(([0], chg)), np.concatenate((chg, [len(c6v)]))):
        k = (str(c6v[s]), str(dtv[s]))
        if k in need_pairs and (e - s == 48):
            so, sc = op_map.get(k, 0.0), cl_map.get(k, 0.0)
            if so > 0 and abs(mat[s, 1] - so) / so <= 0.02 and sc > 0 and abs(mat[e - 1, 4] - sc) / sc <= 0.02:
                bars[k] = mat[s:e]
    return bars
