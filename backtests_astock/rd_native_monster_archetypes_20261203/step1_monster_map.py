#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_monster_map.py
Unbiased full-A 4-board scan of ALL genuine monsters (low-to-high >= +80% / >= +100% in 5..40 trading days)
across 2026-07..09 and 2026-10..12-02, plus structural anatomy clustering across the 6+ native archetypes.
"""
import json
import os
import sqlite3
import sys
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{BASE}/backtests_astock/rd_native_monster_archetypes_20261203"


def load_events():
    # Notices for restructuring / SOE / reg letters in 2026-06..12-02
    con_c = sqlite3.connect(f"file:{BASE}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    crows = con_c.execute(
        "SELECT sec_code, trade_date_avail, title FROM notices WHERE trade_date_avail >= '2026-06-01'"
    ).fetchall()
    con_c.close()
    ma_dates = {}
    cap_dates = {}
    reg_dates = {}
    for c6, dt, title in crows:
        c6 = str(c6).zfill(6)
        t = str(title)
        if any(k in t for k in ["重组", "并购", "重大资产", "控制权", "股份转让", "要约收购"]):
            ma_dates.setdefault(c6, []).append((dt, t))
        if "撤销" in t and ("风险警示" in t or "退市" in t):
            cap_dates.setdefault(c6, []).append((dt, t))
        if ("风险提示" in t and ("交易" in t or "波动" in t)) or "停牌核查" in t or "监管工作函" in t:
            reg_dates.setdefault(c6, []).append((dt, t))

    sev = json.load(open(f"{BASE}/data/kpl/severe_his.json")).get("rows", [])
    sev_map = {}
    for r in sev:
        if len(r) >= 19:
            c6 = str(r[0]).zfill(6)
            dt = str(r[18])[:10]
            sev_map.setdefault(c6, []).append((dt, str(r[2])))

    # Load kpl_plates for 2026-10..12-02 dominant plate per stock
    plate_map = {}
    with open(f"{BASE}/data/kpl_plates_2018_2026_merged.jsonl", "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            dt = obj.get("date", "")
            if dt < "2026-07-01":
                continue
            for p in obj.get("plates", []):
                pname = p.get("plate", "")
                for st in p.get("stocks", []):
                    c6 = str(st[0]).zfill(6)
                    plate_map.setdefault(c6, set()).add(pname)
    return ma_dates, cap_dates, reg_dates, sev_map, plate_map


def scan_monsters(df, start_d, end_d, min_gain=0.80, min_span=3, max_span=40):
    # Restrict to bars inside [start_d, end_d], non-ST, list_days > 20
    sub = df[(df["date_str"] >= start_d) & (df["date_str"] <= end_d) & (~df["is_st"]) & (df["list_days"] > 20)].copy()
    monsters = []
    for tk, g in sub.groupby("ticker", sort=False):
        g = g.reset_index(drop=True)
        n = len(g)
        if n < 5:
            continue
        los = g["adj_low"].values
        his = g["adj_high"].values
        best_gain = -1.0
        best_i, best_j = -1, -1
        for i in range(n - min_span):
            lo = los[i]
            if not (lo > 0):
                continue
            j_end = min(n, i + max_span + 1)
            for j in range(i + min_span, j_end):
                gain = his[j] / lo - 1.0
                if gain > best_gain:
                    best_gain = gain
                    best_i, best_j = i, j
        if best_gain < min_gain:
            continue

        run = g.iloc[best_i:best_j + 1]
        pre_row = g.iloc[max(0, best_i - 1)]
        # Find ignition bar inside run: first day ret_1d >= 0.09 (10cm/20cm) or amt_ratio20 >= 2.0
        ign_rows = run[(run["ret_1d"] >= 0.085) | (run["is_zt"])]
        ign = ign_rows.iloc[0] if len(ign_rows) else run.iloc[min(1, len(run) - 1)]

        # Breakouts & volume & LHB during run
        broke_250 = bool((run["adj_high"] >= run["prev_high_250d"]).fillna(False).any())
        broke_60 = bool((run["adj_high"] >= run["prev_high_60d"]).fillna(False).any())
        inst_net_sum = float(run["lhb_inst_net_yi"].fillna(0).sum())
        inst_buy_sum = float(run["lhb_inst_buy_yi"].fillna(0).sum())
        zt_days = int(run["is_zt"].sum())
        hit_zt_days = int(run["hit_zt"].sum())
        max_streak = int(run["streak"].max())
        close_above_ma20_ratio = float((run["adj_close"] >= run["ma20"]).mean()) if run["ma20"].notna().any() else np.nan
        max_10d = float(run["ret_10d"].max()) if run["ret_10d"].notna().any() else np.nan

        monsters.append({
            "ticker": tk,
            "code": g.loc[0, "code"],
            "name": g.loc[0, "name"],
            "board": g.loc[0, "board"],
            "low_date": g.loc[best_i, "date_str"],
            "peak_date": g.loc[best_j, "date_str"],
            "span_bars": int(best_j - best_i),
            "gain_pct": round(best_gain * 100.0, 2),
            "pre_close": round(float(pre_row["close"]), 2),
            "pre_mv_yi": round(float(pre_row["float_mv_yi"]), 1) if pd.notna(pre_row["float_mv_yi"]) else np.nan,
            "pre_amt20_yi": round(float(pre_row["amt20_yi"]), 2) if pd.notna(pre_row["amt20_yi"]) else np.nan,
            "run_med_amt_yi": round(float(run["amt_yi"].median()), 2),
            "run_max_amt_yi": round(float(run["amt_yi"].max()), 2),
            "run_med_turn_pct": round(float(run["turn_pct"].median()), 2),
            "zt_days": zt_days,
            "hit_zt_days": hit_zt_days,
            "max_streak": max_streak,
            "ign_date": ign["date_str"],
            "ign_ret_pct": round(float(ign["ret_1d"]) * 100.0, 2),
            "ign_amt_yi": round(float(ign["amt_yi"]), 2),
            "broke_250d": broke_250,
            "broke_60d": broke_60,
            "inst_net_yi": round(inst_net_sum, 2),
            "inst_buy_yi": round(inst_buy_sum, 2),
            "above_ma20_pct": round(close_above_ma20_ratio * 100.0, 1) if pd.notna(close_above_ma20_ratio) else np.nan,
            "max_10d_pct": round(max_10d * 100.0, 1) if pd.notna(max_10d) else np.nan,
        })
    mdf = pd.DataFrame(monsters)
    if len(mdf):
        mdf = mdf.sort_values("gain_pct", ascending=False).reset_index(drop=True)
    return mdf


def classify_archetype(r, ma_dates, sev_map):
    c6 = r["code"]
    bd = r["board"]
    ms = r["max_streak"]
    zt = r["zt_days"]
    has_ma = len(ma_dates.get(c6, [])) > 0
    has_sev = any(r["low_date"] <= d <= r["peak_date"] for d, _ in sev_map.get(c6, []))

    # Native structural archetype classification
    if bd == "30cm_BJ":
        return "A3_BSE_30cm_Surge"
    if ms >= 5:
        return "A1_Consec_5B_Plus"
    if ms in (3, 4):
        return "A1b_Consec_3to4B_Relayed"
    if bd == "20cm" and (ms >= 2 or zt >= 2):
        return "A2a_20cm_MultiBoard"
    if bd == "20cm" and zt == 1:
        return "A2b_20cm_1B_Trend"
    if bd == "20cm" and zt == 0:
        return "A2c_20cm_ZeroZT_Trend"
    # 10cm with max_streak <= 2
    if zt >= 4 and ms <= 2:
        return "A6_Avoid_Severe_BrokenBoard_N"
    if r["inst_buy_yi"] >= 0.5 and zt <= 2:
        return "A5_Inst_LHB_Trend"
    if r["pre_close"] <= 6.0 and has_ma:
        return "A4_LowPx_MA_Reversal"
    if zt <= 2 and ms <= 1:
        return "A5b_10cm_SlowTrend"
    return "A6b_10cm_2B_SecondWave"


def main():
    df = pd.read_parquet(f"{OUT}/full_a_enriched_202511_202612.parquet")
    print("Check 2026-12-02 board counts:", df[df["date_str"] == "2026-12-02"]["board"].value_counts().to_dict())
    ma_dates, cap_dates, reg_dates, sev_map, plate_map = load_events()

    for label, d0, d1, mg in [
        ("2026-10..12-02 (>=80%)", "2026-10-01", "2026-12-02", 0.80),
        ("2026-07..09-30 (>=100%)", "2026-07-01", "2026-09-30", 1.00),
    ]:
        m = scan_monsters(df, d0, d1, min_gain=mg, min_span=3, max_span=40)
        m["archetype"] = [classify_archetype(r, ma_dates, sev_map) for _, r in m.iterrows()]
        m["has_ma_notice"] = [len([x for x in ma_dates.get(c, []) if d0 <= x[0] <= d1]) > 0 for c in m["code"]]
        m["has_sev"] = [len([x for x in sev_map.get(c, []) if d0 <= x[0] <= d1]) > 0 for c in m["code"]]
        out_csv = f"{OUT}/monsters_{'oct_dec' if '10' in d0 else 'jul_sep'}.csv"
        m.to_csv(out_csv, index=False)
        print(f"\n=== {label}: total={len(m)} ===")
        print("By Board:", m["board"].value_counts().to_dict())
        print("By Archetype:\n", m["archetype"].value_counts().to_string())
        print("\nTop 40 Monsters:")
        cols = ["ticker", "name", "board", "archetype", "low_date", "peak_date", "span_bars", "gain_pct",
                "pre_close", "pre_mv_yi", "run_med_amt_yi", "zt_days", "max_streak", "broke_250d", "inst_net_yi", "has_ma_notice", "has_sev"]
        print(m[cols].head(45).to_string(index=False))


if __name__ == "__main__":
    main()
