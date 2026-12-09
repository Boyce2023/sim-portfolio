#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Quick 5Y DEV + 2026 OOS PIT test of 6 local 'capital attention' proxies on L4.7 PASS95 pool."""
import bisect
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/zsxq_silence_l47_20261209"
CAND_PQ = ROOT / "sim-portfolio/backtests_astock2/fund_all_signals_l47_20261209/cand_pool_f5a.parquet"
BROK_PQ = ROOT / "sim-portfolio/data/a_broker_reports_5y_pit.parquet"
LHB_PQ = ROOT / "sim-portfolio/data/clean_lhb_5y.parquet"
SFC_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
HEAT_PQ = ROOT / "sim-portfolio/data/pit_flash_ir_industry_heat_2021_2026.parquet"

def main():
    cand = pd.read_parquet(CAND_PQ)
    p95 = cand[(cand["pass95"] == True) & (cand["gap_ok"] == True) & (cand["buy_ok"] == True)].copy()
    p95["code6"] = p95["code6"].astype(str).str.zfill(6)
    p95["d_ord"] = pd.to_datetime(p95["date"]).map(pd.Timestamp.toordinal)

    # 1. Broker reports PIT (publish_date <= sig_date)
    br = pd.read_parquet(BROK_PQ, columns=["publish_date", "code", "org_name"])
    br["c6"] = br["code"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
    br["d_ord"] = pd.to_datetime(br["publish_date"], errors="coerce").map(lambda x: x.toordinal() if pd.notna(x) else 0)
    br = br[br["d_ord"] > 0].sort_values("d_ord")
    print(f"BROKER_REPORTS range: {br['publish_date'].min()} to {br['publish_date'].max()} rows={len(br)}")
    br_map = defaultdict(list)
    for c6, d_ord in zip(br["c6"], br["d_ord"]):
        br_map[c6].append(d_ord)

    bgap, bcnt90 = [], []
    for c6, d_ord in zip(p95["code6"], p95["d_ord"]):
        arr = br_map.get(c6)
        if not arr:
            bgap.append(9999); bcnt90.append(0); continue
        idx = bisect.bisect_right(arr, d_ord)
        if idx == 0:
            bgap.append(9999); bcnt90.append(0)
        else:
            bgap.append(d_ord - arr[idx - 1])
            bcnt90.append(idx - bisect.bisect_left(arr, d_ord - 90, 0, idx))
    p95["brok_gap"] = bgap
    p95["brok_cnt90"] = bcnt90

    # 2. LHB 60d attention (listed on LHB in past 60d)
    lhb = pd.read_parquet(LHB_PQ, columns=["TRADE_DATE", "SECURITY_CODE"]).drop_duplicates()
    lhb["c6"] = lhb["SECURITY_CODE"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
    lhb["d_ord"] = pd.to_datetime(lhb["TRADE_DATE"], errors="coerce").map(lambda x: x.toordinal() if pd.notna(x) else 0)
    lhb = lhb[lhb["d_ord"] > 0].sort_values("d_ord")
    print(f"LHB range: {lhb['TRADE_DATE'].min()} to {lhb['TRADE_DATE'].max()} unique_days={len(lhb)}")
    lhb_map = defaultdict(list)
    for c6, d_ord in zip(lhb["c6"], lhb["d_ord"]):
        lhb_map[c6].append(d_ord)
    lgap, lcnt60 = [], []
    for c6, d_ord in zip(p95["code6"], p95["d_ord"]):
        arr = lhb_map.get(c6)
        if not arr:
            lgap.append(9999); lcnt60.append(0); continue
        idx = bisect.bisect_right(arr, d_ord)
        if idx == 0:
            lgap.append(9999); lcnt60.append(0)
        else:
            lgap.append(d_ord - arr[idx - 1])
            lcnt60.append(idx - bisect.bisect_left(arr, d_ord - 60, 0, idx))
    p95["lhb_gap"] = lgap
    p95["lhb_cnt60"] = lcnt60

    # 3. Stock flow/chip attention: zt_cnt_60d, amt_yi / amt_20d_mean, rzye 20d growth
    sfc = pd.read_parquet(SFC_PQ, columns=["date", "code6", "zt_cnt_60d", "amt_yi", "amt_20d_mean", "rzye_yi"])
    sfc["date"] = sfc["date"].astype(str).str.slice(0, 10)
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"])
    sfc["rzye_chg20"] = sfc.groupby("code6")["rzye_yi"].pct_change(20, fill_method=None)
    sfc["amt_ratio20"] = sfc["amt_yi"] / sfc["amt_20d_mean"].replace(0, np.nan)
    p95["date_s"] = p95["date"].astype(str).str.slice(0, 10)
    p95 = p95.merge(sfc[["date", "code6", "zt_cnt_60d", "amt_ratio20", "rzye_chg20"]],
                    left_on=["date_s", "code6"], right_on=["date", "code6"], how="left", suffixes=("", "_sfc"))

    # 4. Check industry heat columns
    h = pd.read_parquet(HEAT_PQ)
    print("HEAT COLS:", list(h.columns)[:16], "layers:", h["theme_layer"].unique().tolist()[:5], "max_dt:", h["trade_date"].max())

    def show_split(col, cond_fn, lbl_t, lbl_f):
        print(f"\n--- {col} ---")
        for sp_nm, sp_m in [("DEV(2021-25)", p95["date_s"] < "2026-01-01"), ("OOS(2026)", p95["date_s"] >= "2026-01-01")]:
            sub = p95[sp_m & p95[col].notna()]
            m = cond_fn(sub[col])
            for v, tag in [(True, lbl_t), (False, lbl_f)]:
                g = sub[m == v]
                if len(g) < 5: continue
                print(f"  {sp_nm:<12} {tag:<24} N={len(g):4d} | L47={g['ret_l47'].mean()*100:+6.2f}% | ex300={g['ex300_l47'].mean()*100:+6.2f}% | WR={(g['ret_l47']>0).mean()*100:5.1f}%")

    show_split("brok_cnt90", lambda s: s >= 1, "近90天有研报覆盖(>=1)", "超90天无卖方研报(0篇)")
    show_split("brok_gap", lambda s: s <= 30, "近30天有新研报(<=30d)", "超30天无研报(>30d)")
    show_split("lhb_cnt60", lambda s: s >= 1, "近60天上过龙虎榜(>=1)", "近60天从未上榜(0次)")
    show_split("zt_cnt_60d", lambda s: s >= 1, "近60天出过涨停(活跃基因)", "近60天0涨停(慢/闷票)")
    show_split("amt_ratio20", lambda s: s >= 1.5, "当日放量唤醒(>=1.5x均额)", "温和/缩量(<1.5x均额)")
    show_split("rzye_chg20", lambda s: s >= 0.10, "20日融资余额增>=10%", "融资未明显扩张(<10%)")

if __name__ == "__main__":
    main()
