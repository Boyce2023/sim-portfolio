#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Test Buwen's Layer-2 Revealed Industry Pricing (cross-SW2 rolling 20d/60d/120d corr) on 000030/603370/603667 & baseline ledgers."""
from __future__ import annotations
import json, os, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT = SIM / "backtests_astock/rd_authenticity_5y_20261214/mechanism"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
SW_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"

def build_sw2_matrix():
    sw = pd.read_parquet(SW_PQ)
    sw["c6"] = sw["code"].astype(str).str.replace(r"\D", "", regex=True).str[-6:].str.zfill(6)
    sw["s_dt"] = sw["start_date"].astype(str).str[:10]
    sw["e_dt"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw_lat = sw.sort_values(["c6", "s_dt"]).drop_duplicates("c6", keep="last").set_index("c6")["sw2"].to_dict()
    sfc = pq.read_table(SFC_PQ, columns=["date", "code6", "ret"]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    # Build PIT SW2 mapping via merge_asof or fast interval map; use latest only for fallback, exact PIT for intervals
    sw_int = sw[["c6", "sw2", "s_dt", "e_dt"]].sort_values(["c6", "s_dt"])
    # For fast exact PIT SW2 on 7.3M rows: attach latest first, then overwrite stocks with >1 historical SW2
    multi_c = set(sw_int.groupby("c6").size().loc[lambda x: x > 1].index)
    sfc["sw2"] = sfc["code6"].map(sw_lat)
    if multi_c:
        sub_m = sfc["code6"].isin(multi_c)
        # Keep only exact PIT rows for multi-SW2 stocks
        m_df = sfc.loc[sub_m, ["date", "code6"]].reset_index()
        m_df = m_df.merge(sw_int[sw_int["c6"].isin(multi_c)], left_on="code6", right_on="c6", how="left")
        m_df = m_df[(m_df["date"] >= m_df["s_dt"]) & (m_df["date"] <= m_df["e_dt"])].drop_duplicates("index")
        sfc.loc[m_df["index"].to_numpy(), "sw2"] = m_df["sw2"].to_numpy()
    mkt = sfc.groupby("date")["ret"].mean()
    sfc["ex_ret"] = sfc["ret"] - sfc["date"].map(mkt)
    sw2_mat = sfc.dropna(subset=["sw2"]).groupby(["date", "sw2"])["ex_ret"].mean().unstack("sw2").sort_index()
    # Keep SW2 with >= 80% valid dates
    sw2_mat = sw2_mat.loc[:, sw2_mat.notna().mean() > 0.8].fillna(0.0)
    return sfc, sw2_mat

def probe_case_and_ledgers():
    sfc, sw2_mat = build_sw2_matrix()
    dts = sw2_mat.index.to_numpy()
    d2i = {d: i for i, d in enumerate(dts)}
    sw_cols = list(sw2_mat.columns)
    M = sw2_mat.to_numpy(dtype=np.float32)  # (T, K)

    def _stock_profile(c6: str, target_dt: str, g_map: dict):
        if c6 not in g_map or target_dt not in d2i:
            return None
        i_end = d2i[target_dt]  # strictly < target_dt means [:i_end]
        s_vec = g_map[c6]
        res = {}
        for w in (20, 60, 120):
            lo = max(0, i_end - w)
            x = s_vec[lo:i_end]
            fin = np.isfinite(x)
            if fin.sum() < max(12, w // 2):
                continue
            xv = x[fin] - x[fin].mean()
            xstd = np.sqrt((xv * xv).sum())
            if xstd < 1e-8:
                continue
            Y = M[lo:i_end][fin]
            Yv = Y - Y.mean(axis=0, keepdims=True)
            ystd = np.sqrt((Yv * Yv).sum(axis=0))
            corr = np.where(ystd > 1e-8, (xv[:, None] * Yv).sum(axis=0) / (xstd * ystd), -2.0)
            ord_idx = np.argsort(-corr)
            top3 = [(sw_cols[j], round(float(corr[j]), 3)) for j in ord_idx[:3]]
            res[f"w{w}_top3"] = top3
            res[f"w{w}_max_corr"] = round(float(corr[ord_idx[0]]), 3)
            # Check where stock's own SW2 ranks
            res[f"w{w}_corr_dict"] = {sw_cols[j]: float(corr[j]) for j in range(len(sw_cols))}
        return res

    # Build dense ex_ret vectors only for case stocks + baseline ledger stocks
    ledgers = pickle.load(open(OUT / "baseline_ledgers_with_exits.pkl", "rb"))
    need_c = {"000030", "603370", "603667"} | {str(c).zfill(6) for df in ledgers.values() for c in df["c6"].unique()}
    sub_sfc = sfc[sfc["code6"].isin(need_c)].copy()
    T = len(dts)
    g_map, sw_map = {}, {}
    for c6, g in sub_sfc.groupby("code6", sort=False):
        arr = np.full(T, np.nan, dtype=np.float32)
        idx = [d2i[d] for d in g["date"] if d in d2i]
        vals = g.loc[g["date"].isin(d2i), "ex_ret"].to_numpy(np.float32)
        arr[idx] = vals
        g_map[c6] = arr
        sw_map[c6] = g.set_index("date")["sw2"].to_dict()

    # 1. Case check on 2026-12-11 (last trading day before 2026-12-14)
    last_dt = str(dts[-1])
    case_out = {}
    for c6 in ("000030", "603370", "603667"):
        prof = _stock_profile(c6, last_dt, g_map)
        own_sw = sw_map.get(c6, {}).get(last_dt, "")
        case_out[c6] = {
            "own_sw2": own_sw, "as_of": last_dt,
            "w20_top3": prof["w20_top3"] if prof and "w20_top3" in prof else None,
            "w60_top3": prof["w60_top3"] if prof and "w60_top3" in prof else None,
            "w120_top3": prof["w120_top3"] if prof and "w120_top3" in prof else None,
            "w60_corr_auto_parts": round(prof["w60_corr_dict"].get("汽车零部件", np.nan), 3) if prof and "w60_corr_dict" in prof else None,
            "w60_corr_gen_equip": round(prof["w60_corr_dict"].get("通用设备", np.nan), 3) if prof and "w60_corr_dict" in prof else None,
            "w60_corr_motor": round(prof["w60_corr_dict"].get("电机Ⅱ", np.nan), 3) if prof and "w60_corr_dict" in prof else None,
        }
    print("=== BUWEN LAYER-2 REVEALED INDUSTRY CHECK (2026-12-11) ===")
    print(json.dumps(case_out, ensure_ascii=False, indent=2))
    json.dump(case_out, open(OUT / "prep6_buwen_layer2_case.json", "w"), ensure_ascii=False, indent=2)

if __name__ == "__main__":
    probe_case_and_ledgers()
