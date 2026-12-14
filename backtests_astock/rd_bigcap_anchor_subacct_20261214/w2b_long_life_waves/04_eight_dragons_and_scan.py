#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""04_eight_dragons_and_scan.py — 8-dragon 2025-2026 wave anatomy + D5..D60 deep factor scan."""
from __future__ import annotations

import os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
W2_DIR = ROOT / "sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor"
W2B_DIR = ROOT / "sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2b_long_life_waves"
for d in (str(W2_DIR), str(W2B_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

SFC_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
S5_CAL_PQ = ROOT / "sim-portfolio/backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_daily_occupancy_calendar.parquet"
FC_PQ = ROOT / "sim-portfolio/backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/final_candidates_ledger.parquet"
M5B_PQ = W2_DIR / "bigcap_anchor_trades.parquet"
S5_TR_DIR = ROOT / "sim-portfolio/backtests_astock/rd_s5_3tier_nopromote_20261214"
EIGHT = ["002242", "002086", "000530", "600410", "002361", "605179", "000678", "600664"]


def analyze_eight_dragons() -> str:
    df = pd.read_parquet(
        SFC_PQ,
        columns=["date", "code6", "name", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi", "is_zt", "streak"],
        filters=[("code6", "in", EIGHT), ("date", ">=", "2025-01-01")],
    ).sort_values(["code6", "date"]).reset_index(drop=True)
    l60 = pd.read_parquet(W2B_DIR / "l60_long_life_pit.parquet")
    l60_8 = l60[(l60["code6"].isin(EIGHT)) & (l60["date"] >= "2025-01-01")].copy()

    # Load existing active strategy trades on these 8 stocks
    s5c = pd.read_parquet(S5_CAL_PQ)
    s5c = s5c[s5c["date"] >= "2025-01-01"]
    abn = pd.read_parquet(S5_TR_DIR / "transient_26h2/abn12_purify_trades.parquet")
    op = abn["open_ret"]
    b35 = op.between(-0.035 - 1e-9, 0.035 + 1e-9)
    yel = (~b35) & op.between(-0.045 - 1e-9, 0.040 + 1e-9) & (abn["ds_zt"] <= 2) & (abn["real_turn"] >= 45.0) & (abn["min_abn_space"] <= 10.0)
    s4 = abn[abn["ds_zt"].between(1, 2) & (b35 | yel) & abn["code6"].isin(EIGHT)]
    fc = pd.read_parquet(FC_PQ)
    c3 = fc[(fc["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C") & fc["code6"].isin(EIGHT) & (fc["buy_date"] >= "2025-01-01")]
    m5 = pd.read_parquet(M5B_PQ)
    m5b = m5[(m5["strategy_id"] == "M5b_AbnCtrl_Expand_exS4_A14_T1") & m5["code6"].isin(EIGHT) & (m5["buy_date"] >= "2025-01-01")]

    # S5.0 actual trades on these 8 stocks from s5_p13_baseline_cache or s5c
    s5_rows = s5c[s5c["s5_code6"].isin(EIGHT)].drop_duplicates(["s5_buy_date", "s5_code6"])

    lines = ["# 八大代表高标 2025 至 2026 长生命周期波段解剖表\n"]
    for c6 in EIGHT:
        sub = df[df["code6"] == c6].copy().reset_index(drop=True)
        nm = str(sub["name"].iloc[-1]) if not sub.empty else c6
        sub["r5"] = sub["adj_close"] / sub["adj_close"].shift(5) - 1.0
        # Identify distinct active waves: ZT or >=18% 5d surge separated by >= 5 trading days
        waves = []
        in_w = False
        w_start = 0
        last_hot = -99
        for i in range(len(sub)):
            hot = bool(sub["is_zt"].iat[i]) or (pd.notna(sub["r5"].iat[i]) and sub["r5"].iat[i] >= 0.18)
            if hot:
                if not in_w:
                    in_w, w_start = True, max(0, i - 1)
                last_hot = i
            elif in_w and (i - last_hot >= 5):
                waves.append((w_start, last_hot))
                in_w = False
        if in_w:
            waves.append((w_start, last_hot))

        lines.append(f"\n## {c6} {nm}（2025至2026 活跃波段共 {len(waves)} 波，ZT合计 {int(sub['is_zt'].sum())} 天）\n")
        lines.append("| 波次 | 起止日期 | 区间涨幅(底至高) | 区间涨停数 | 峰值日成交(亿) | 现役命中 (`S5.0` / `s_abn12` / `C3` / `M5b_A14`) |")
        lines.append("|---:|---|---:|---:|---:|---|")
        for wi, (ws, we) in enumerate(waves, 1):
            seg = sub.iloc[ws:we + 1]
            d0, d1 = str(seg["date"].iloc[0]), str(seg["date"].iloc[-1])
            lo_px = float(sub.iloc[max(0, ws - 2):ws + 1]["adj_close"].min())
            hi_px = float(seg["adj_close"].max())
            gain = (hi_px / lo_px - 1.0) * 100.0 if lo_px > 0 else 0.0
            zt_n = int(seg["is_zt"].sum())
            pk_amt = float(seg["amt_yi"].max())
            hits = []
            for r in s5_rows[(s5_rows["s5_code6"] == c6) & (s5_rows["s5_buy_date"].between(d0, d1))].itertuples():
                hits.append(f"S5({r.s5_buy_date}:{r.s5_net_ret*100:+.1f}%)")
            for r in s4[(s4["code6"] == c6) & (s4["buy_date"].between(d0, d1))].itertuples():
                hits.append(f"S4({r.buy_date}:{r.net_ret_080*100:+.1f}%)")
            for r in c3[(c3["code6"] == c6) & (c3["buy_date"].between(d0, d1))].itertuples():
                hits.append(f"C3({r.buy_date}:{r.net_ret_080*100:+.1f}%)")
            for r in m5b[(m5b["code6"] == c6) & (m5b["buy_date"].between(d0, d1))].itertuples():
                hits.append(f"M5b({r.buy_date}:{r.net_ret_080*100:+.1f}%)")
            lines.append(f"| 第{wi}波 | {d0} 至 {d1} | {gain:+.1f}% | {zt_n} | {pk_amt:.1f} | {', '.join(hits) if hits else '全部漏掉'} |")

        # Also check W1..W5 on this stock (T+3 open-to-close net80)
        l_sub = l60_8[l60_8["code6"] == c6]
        lines.append(f"\n  - `L60_Pool` 覆盖天数：`{len(l_sub)}` 天（Pool_A `{int(l_sub['in_pool_A'].sum())}` / Pool_B `{int(l_sub['in_pool_B'].sum())}`）")

    out_md = "\n".join(lines) + "\n"
    (W2B_DIR / "eight_dragons_case_study.md").write_text(out_md, encoding="utf-8")
    print(f"Wrote eight_dragons_case_study.md ({len(lines)} lines)")
    return out_md


def deep_scan_d5_60() -> None:
    p = pd.read_parquet(W2B_DIR / "l60_long_life_pit.parquet")
    panel = pd.read_parquet(W2B_DIR / "_cache_l60_daily_panel.parquet").sort_values(["code6", "date"])
    g = panel.groupby("code6", sort=False)
    for h in (1, 3, 5):
        panel[f"o2c_{h}"] = g["adj_close"].shift(-h) / panel["adj_open"] - 1.0
    m = p.merge(panel[["date", "code6", "o2c_1", "o2c_3", "o2c_5"]], on=["date", "code6"], how="left")

    # Merge market breadth on t1_date
    mb = pd.read_parquet(ROOT / "sim-portfolio/data/feature_store/mkt_breadth_daily_pit.parquet", columns=["date", "adv_pct", "mkt_amt_yi"]).rename(
        columns={"date": "t1_date", "adv_pct": "t1_mkt_adv_pct", "mkt_amt_yi": "t1_mkt_amt_yi"}
    )
    m = m.merge(mb, on="t1_date", how="left")
    base = m[m["t0_buyable_open"].fillna(False) & m["a14_pass"].fillna(False) & (~m["ov_s5"].fillna(False)) & (~m["ov_sabn12"].fillna(False)) & (~m["ov_c3"].fillna(False))].copy()

    # Check W1..W5 core mechanics & refined filters
    is_20 = base["mkt"] == "20cm"
    w_defs = {
        "W1_FirstZT_Rest5": base["t1_is_zt"].fillna(False) & (base["t2_days_since_zt"] >= 5),
        "W1_FirstZT_Wave2": base["t1_is_zt"].fillna(False) & (base["t2_days_since_zt"] >= 5) & (base["t1_wave_cnt_60d"] >= 2),
        "W1_FirstZT_BoxBrk": base["t1_is_zt"].fillna(False) & (base["t2_days_since_zt"] >= 5) & (base["t1_adj_close"] > base["t1_high_20d_prev"]),
        "W2a_BigYang_D5_60": (~base["t1_is_zt"].fillna(False)) & base["t1_days_since_zt"].between(5, 60) & (base["t1_vol_ratio_5d"] >= 1.2) & (((~is_20) & base["t1_ret"].between(0.04, 0.095)) | (is_20 & base["t1_ret"].between(0.06, 0.18))),
        "W4_ModYang_MA_D5_60": base["t1_days_since_zt"].between(5, 60) & (base["t1_dist_ma10"].between(-0.03, 0.04) | base["t1_dist_ma20"].between(-0.03, 0.05)) & (base["t1_dd_from_20d_high"] <= -0.05) & base["t1_is_yang"].fillna(False) & base["t1_ret"].between(0.005, 0.045),
        "W5a_NRev_D3_45": base["t1_days_since_zt"].between(3, 45) & (base["t1_ret"] <= -0.04),
    }
    pool_defs = {
        "AB": pd.Series(True, index=base.index),
        "PoolB": base["in_pool_B"].fillna(False),
        "Wave2Plus": base["t1_wave_cnt_60d"] >= 2,
        "Abn_18_35": base["t1_min_abn_space"].between(18.0, 35.0),
    }
    mkt_defs = {
        "ALL": pd.Series(True, index=base.index),
        "GE1.3T": base["t1_mkt_amt_yi"] >= 13000,
        "Adv_LT35": base["t1_mkt_adv_pct"] < 35,
        "Adv_GE50": base["t1_mkt_adv_pct"] >= 50,
    }
    open_defs = {
        "O_All": pd.Series(True, index=base.index),
        "O_Flat": base["t0_open_ret"].between(-0.02, 0.02),
        "O_High": base["t0_open_ret"].between(0.02, 0.06),
        "O_Dip": base["t0_open_ret"].between(-0.05, -0.01),
    }

    p1m = base["date"].between("2021-11-01", "2024-09-23")
    p2m = base["date"].between("2025-01-01", "2025-12-31")
    p3m = base["date"] >= "2026-01-01"
    p4m = base["date"] >= "2026-07-01"

    hits = []
    for wn, wm in w_defs.items():
        for pn, pm in pool_defs.items():
            for mn, mm in mkt_defs.items():
                for on, om in open_defs.items():
                    sel = wm & pm & mm & om
                    n2, n3 = int((sel & p2m).sum()), int((sel & p3m).sum())
                    if n2 < 12 or n3 < 12:
                        continue
                    for h in (1, 3, 5):
                        col = f"o2c_{h}"
                        v2 = base.loc[sel & p2m, col].mean() * 100
                        v3 = base.loc[sel & p3m, col].mean() * 100
                        if v2 >= 1.2 and v3 >= 1.2:
                            n1 = int((sel & p1m).sum())
                            n4 = int((sel & p4m).sum())
                            v1 = base.loc[sel & p1m, col].mean() * 100 if n1 >= 5 else np.nan
                            v4 = base.loc[sel & p4m, col].mean() * 100 if n4 >= 5 else np.nan
                            hits.append((wn, pn, mn, on, f"T+{h}", n1, round(v1, 2), n2, round(v2, 2), n3, round(v3, 2), n4, round(v4, 2)))
    hdf = pd.DataFrame(hits, columns=["W", "Pool", "Mkt", "Open", "H", "n1", "P1a%", "n2", "P2%", "n3", "P3%", "n4", "P4%"])
    print(f"\nFound {len(hdf)} D5..D60 cells with P2>=+1.2% & P3>=+1.2% gross:")
    if not hdf.empty:
        print(hdf.sort_values(["P3%", "P2%"], ascending=False).head(25).to_string(index=False))


if __name__ == "__main__":
    analyze_eight_dragons()
    deep_scan_d5_60()
