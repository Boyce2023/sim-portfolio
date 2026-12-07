#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""check_newly_unlocked.py — Find any ~in_w8 rows unlocked by V1/V2 US split & score via live engine."""
from __future__ import annotations

import glob
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
PROD_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
W10_DIR = ROOT / "sim-portfolio/backtests_astock2/v40_a1_plus_nested_rotation_20261203"
OUT_DIR = Path(__file__).resolve().parent
for p in (str(PROD_DIR), str(W10_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import l41_theme_taxonomy as tax
from w10_common import STOCK_PQ, W8_CACHE, RES_CACHE

US_V1 = {
    **tax.US_CHAINS,
    6: ["GC_F", "NEM", "AEM", "WPM", "FNV", "RGLD"],
    8: ["FCX", "SCCO", "TECK", "AA", "ALB", "SQM", "MP"],
    9: ["CL_F", "XOM", "CVX", "COP", "SLB", "EOG", "OXY"],
}
US_V2 = {
    **tax.US_CHAINS,
    6: ["GC_F", "NEM", "AEM", "WPM", "FNV", "RGLD"],
    8: ["FCX", "SCCO", "XOM", "CVX", "CL_F"],
}


def map_v1(sw2: str, sub_id: str = "", kpl_plate: str = "") -> int:
    s2 = str(sw2 or "")
    if s2 in ("通信设备", "元件", "计算机设备", "软件开发", "IT服务Ⅱ", "其他电源设备Ⅱ"): return 0
    if s2 in ("半导体", "电子化学品Ⅱ", "其他电子Ⅱ"): return 1
    if s2 in ("电网设备", "电机Ⅱ", "专用设备", "通用设备", "工程机械", "自动化设备", "电力"): return 2
    if s2 in ("电池", "光伏设备", "风电设备", "乘用车", "商用车", "汽车零部件"): return 3
    if s2 in ("消费电子", "光学光电子"): return 4
    if s2 in ("化学制药", "生物制品", "医疗服务", "医疗器械", "中药Ⅱ"): return 5
    if s2 == "贵金属": return 6
    if s2 in ("航空装备Ⅱ", "航天装备Ⅱ", "军工电子Ⅱ", "航海装备Ⅱ"): return 7
    if s2 in ("工业金属", "小金属", "能源金属"): return 8
    if s2 in ("油服工程", "炼化及贸易", "油气开采Ⅱ", "煤炭开采", "化学原料", "农化制品"): return 9
    txt = f"{sub_id} {kpl_plate}"
    if any(k in txt for k in ("算力", "光模块", "光通信", "CPO", "液冷", "AI", "人工智能", "大模型", "服务器")): return 0
    if any(k in txt for k in ("芯片", "半导体", "存储", "光刻", "PCB")): return 1
    if any(k in txt for k in ("机器人", "电网", "特高压", "自动化", "电力")): return 2
    if any(k in txt for k in ("锂电池", "固态电池", "储能", "光伏", "新能源车", "无人驾驶")): return 3
    if any(k in txt for k in ("消费电子", "苹果", "果链", "AR", "VR")): return 4
    if any(k in txt for k in ("医药", "创新药", "医疗", "CXO")): return 5
    if any(k in txt for k in ("SUB_GOLD_PRECIOUS", "黄金", "白银", "贵金属")): return 6
    if any(k in txt for k in ("商业航天", "低空", "军工", "卫星", "航空")): return 7
    if any(k in txt for k in ("SUB_COPPER_ALUMINUM", "SUB_RAREEARTH_MINOR_METAL", "有色", "稀土", "铜", "铝", "锂矿")): return 8
    if any(k in txt for k in ("SUB_OIL_GAS", "SUB_COAL_THERMAL", "SUB_CHEMICAL_CYCLICAL", "油气", "石油", "煤炭", "化工")): return 9
    return -1


def map_v2(sw2: str, sub_id: str = "", kpl_plate: str = "") -> int:
    c = map_v1(sw2, sub_id, kpl_plate)
    return 8 if c == 9 else c


def load_us_custom(cal: np.ndarray, cutoff: str, chains: dict[int, list[str]]) -> dict[str, np.ndarray]:
    DATA = ROOT / "sim-portfolio/data"
    aux_skip = {"SMH","SOXX","ROBO","LIT","TAN","XLV","IBB","COPX","XLE","ITA","PPA","GC_F","HG_F","CL_F"}
    eq_tks = sorted({t for lst in chains.values() for t in lst if t not in aux_skip})
    us = pd.read_parquet(DATA/"us_price_db/all_daily.parquet", columns=["date","ticker","adj_close"], filters=[("ticker","in",eq_tks),("date",">=",pd.Timestamp("2020-07-01")),("date","<=",pd.Timestamp(cutoff))])
    us["us_dt"] = pd.to_datetime(us["date"]).dt.strftime("%Y-%m-%d")
    frames = [us[us["us_dt"] <= cutoff][["us_dt","ticker","adj_close"]]]
    for folder, tlist in [("benchmarks",["SPY","QQQ"]),("commodities",["GC_F","HG_F","CL_F"]),("sectors",["SMH","SOXX","ROBO","LIT","TAN","XLV","IBB","COPX","XLE","ITA","PPA"])]:
        for tk in tlist:
            p = DATA/"us_price_db"/folder/f"{tk}.parquet"
            if not p.exists(): continue
            b = pd.read_parquet(p).reset_index()
            dc = "date" if "date" in b.columns else ("Date" if "Date" in b.columns else b.columns[0])
            sdt = pd.to_datetime(b[dc])
            if isinstance(sdt.dtype, pd.DatetimeTZDtype): sdt = sdt.dt.tz_localize(None)
            b["us_dt"] = sdt.dt.strftime("%Y-%m-%d")
            b = b[(b["us_dt"]>="2020-07-01")&(b["us_dt"]<=cutoff)].copy()
            pxc = "adj_close" if "adj_close" in b.columns else "close"
            b["ticker"] = tk
            frames.append(b[["us_dt","ticker",pxc]].rename(columns={pxc:"adj_close"}))
    dfu = pd.concat(frames, ignore_index=True).sort_values(["ticker","us_dt"]).drop_duplicates(["ticker","us_dt"])
    g = dfu.groupby("ticker", sort=False); ac = dfu["adj_close"].astype(np.float64)
    dfu["r1"] = ac / g["adj_close"].shift(1) - 1.0
    dfu["r20"] = ac / g["adj_close"].shift(20) - 1.0
    dfu["r60"] = ac / g["adj_close"].shift(60) - 1.0
    cal_df = pd.DataFrame({"us_max_ts": pd.to_datetime(cal) - pd.Timedelta(days=1)})
    aligned = {}
    for tk, sub in dfu.groupby("ticker", sort=False):
        sub = sub.sort_values("us_dt").copy(); sub["us_ts"] = pd.to_datetime(sub["us_dt"])
        m = pd.merge_asof(cal_df, sub[["us_ts","r1","r20","r60"]], left_on="us_max_ts", right_on="us_ts", direction="backward")
        aligned[tk] = {k: m[k].to_numpy(np.float32) for k in ("r1","r20","r60")}
    spy = aligned["SPY"]; n_c = max(chains.keys()) + 1
    T = len(cal)
    out = {k: np.full((T, n_c), np.nan, dtype=np.float32) for k in ("r1","r20","r60","ex20")}
    for cid, mbs in chains.items():
        with np.errstate(all="ignore"):
            for k in ("r1","r20","r60"): out[k][:, cid] = np.nanmean([aligned[t][k] for t in mbs if t in aligned], axis=0)
        out["ex20"][:, cid] = out["r20"][:, cid] - spy["r20"]
    return out


if __name__ == "__main__":
    import l46_rules as l46
    import l41_live_engine as l41
    cutoff = "2026-12-02"
    meta = np.load(W8_CACHE / "w8_px_meta_20261202.npz", allow_pickle=False)
    cal = meta["dates"].astype("<U10"); cal = cal[cal <= cutoff]
    T, N = len(cal), len(meta["codes"]); d2i = {str(d): i for i, d in enumerate(cal)}
    codes = meta["codes"].astype("<U6"); c2j = {str(c): i for i, c in enumerate(codes)}
    ht = meta["ht"][:T]; is_st = meta["is_st"][:T]; is_zt = meta["is_zt"][:T]; is_yz = meta["is_yizi"][:T]; buyable_open = meta["buyable_open"][:T]
    del meta
    amt_yi = np.load(W8_CACHE / "w8_px_amt_20261202.npz", allow_pickle=False)["amt_yi"][:T]
    mkt_amt = np.maximum(np.where(ht & (~is_st), amt_yi, 0.0).sum(axis=1, dtype=np.float64), 100.0).astype(np.float32)
    u_v1 = load_us_custom(cal, cutoff, US_V1)
    u_v2 = load_us_custom(cal, cutoff, US_V2)

    npz_t = np.load(RES_CACHE / "stock_theme_pit_20261202.npz", allow_pickle=True)
    stock_sw2 = npz_t["stock_sw2"][:T]; sw2_list = [str(x) for x in npz_t["sw2_list"]]; npz_t.close()
    arr_v1 = np.array([map_v1(s) for s in sw2_list], dtype=np.int8)
    arr_v2 = np.array([map_v2(s) for s in sw2_list], dtype=np.int8)

    W10C = ROOT / "sim-portfolio/backtests_astock2/v40_a1_plus_nested_rotation_20261203/_cache"
    pts = sorted(glob.glob(str(W10C / "w10_feat_full_part*.parquet")))
    w_df = pd.concat([pd.read_parquet(p, columns=["sig_ti","j","in_w8"]) for p in pts], ignore_index=True)
    in_w8_grid = np.zeros((T, N), dtype=bool)
    m_w8 = w_df["in_w8"].to_numpy() == 1
    in_w8_grid[w_df["sig_ti"].to_numpy()[m_w8], w_df["j"].to_numpy()[m_w8]] = True

    pf = pq.ParquetFile(STOCK_PQ)
    rows_check = []
    for rg_i in range(pf.num_row_groups):
        b = pf.read_row_group(rg_i, columns=["date","code6","name","mkt","is_st","listed_days","close","ret","ret_20d","ret_60d","dist_ma20","amt_20d_mean","turn_pct","lock_top10_pct","halt_10d","zdjk_active","reg_letter_10d","reg_risk_10d","lhb_lasa_buy_pct","fund_cnt"], use_threads=False).to_pandas()
        b = b[(b["date"] >= "2021-01-01") & (b["date"] <= cutoff) & b["mkt"].isin(["SH10","SZ10","20cm"])]
        if b.empty: continue
        ti = b["date"].map(d2i).fillna(-1).to_numpy(np.int32); jj = b["code6"].map(c2j).fillna(-1).to_numpy(np.int32)
        ok = (ti >= 0) & (jj >= 0)
        if not ok.any(): continue
        b = b.loc[ok]; ti, jj = ti[ok], jj[ok]
        s2 = stock_sw2[ti, jj]; c1 = np.where(s2 >= 0, arr_v1[np.maximum(s2, 0)], -1)
        m = (c1 >= 0) & (~in_w8_grid[ti, jj]) & (ti < T - 1)
        if not m.any(): continue
        b = b.loc[m]; ti, jj, c1 = ti[m], jj[m], c1[m]; s2 = s2[m]
        c2 = arr_v2[np.maximum(s2, 0)]
        abps = (amt_yi[ti, jj] / mkt_amt[ti]) * 1e4
        avm20 = amt_yi[ti, jj] / np.maximum(b["amt_20d_mean"].fillna(0).to_numpy(), 0.05)
        ret = b["ret"].fillna(0).to_numpy(); r20 = b["ret_20d"].fillna(0).to_numpy(); r60 = b["ret_60d"].fillna(0).to_numpy()
        dma20 = b["dist_ma20"].fillna(-1).to_numpy()
        lock = np.clip(b["lock_top10_pct"].fillna(0).to_numpy(), 0.0, 92.0)
        rturn = b["turn_pct"].fillna(0).to_numpy() / np.maximum(0.08, 1.0 - lock / 100.0)
        lasa = b["lhb_lasa_buy_pct"].fillna(0).to_numpy(); fc = b["fund_cnt"].fillna(0).to_numpy()
        safe = (lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0))
        clean = ht[ti, jj] & (~is_st[ti, jj]) & (~is_yz[ti, jj]) & (~is_zt[ti, jj]) & buyable_open[np.minimum(ti+1, T-1), jj] & (~b["is_st"].fillna(True).to_numpy(bool)) & (b["listed_days"].fillna(0).to_numpy() >= 20) & (b["close"].fillna(0).to_numpy() >= 1.5) & (b["halt_10d"].fillna(1).to_numpy() == 0) & (~b["zdjk_active"].fillna(True).to_numpy(bool)) & (b["reg_letter_10d"].fillna(1).to_numpy() == 0) & (b["reg_risk_10d"].fillna(1).to_numpy() == 0) & safe & (rturn <= 22.0)
        u1 = clean & (u_v1["r20"][ti, c1] >= 0.04) & ((u_v1["r20"][ti, c1] - r20) >= 0.04) & (dma20 >= -0.015) & (ret >= 0.03) & (abps >= 4.5) & (r20 <= 0.10) & (avm20 >= 1.15) & (u_v1["ex20"][ti, c1] >= 0.05) & (((u_v1["r20"][ti, c1] - r20) >= 0.06) | ((u_v1["r60"][ti, c1] - r60) >= 0.12))
        u2 = clean & (u_v2["r20"][ti, c2] >= 0.04) & ((u_v2["r20"][ti, c2] - r20) >= 0.04) & (dma20 >= -0.015) & (ret >= 0.03) & (abps >= 4.5) & (r20 <= 0.10) & (avm20 >= 1.15) & (u_v2["ex20"][ti, c2] >= 0.05) & (((u_v2["r20"][ti, c2] - r20) >= 0.06) | ((u_v2["r60"][ti, c2] - r60) >= 0.12))
        pot = u1 | u2
        if pot.any():
            sub = b.loc[pot, ["date","code6","name","ret","ret_20d","ret_60d"]].copy()
            sub["v1"] = u1[pot]; sub["v2"] = u2[pot]
            sub["c1"] = c1[pot]; sub["c2"] = c2[pot]
            sub["usc20_v1"] = (u_v1["r20"][ti, c1] - r20)[pot]
            sub["usc60_v1"] = (u_v1["r60"][ti, c1] - r60)[pot]
            sub["uex20_v1"] = u_v1["ex20"][ti, c1][pot]
            rows_check.append(sub)
    df_pot = pd.concat(rows_check, ignore_index=True) if rows_check else pd.DataFrame()
    print(f"Total clean/safe/rturn<=22 newly unlocked US candidates (V1|V2): {len(df_pot)}")
    if len(df_pot):
        print(df_pot.to_string())
