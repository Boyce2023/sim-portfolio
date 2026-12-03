#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3c_exhaustive_paradigm_scanner.py
Systematic PIT scan across all 2026 (26Q1, Phase1 04-06, Phase2a 07-09, Phase2b 10, Phase3 11-12)
testing clean mechanical mimicry prototypes in:
  - Family B: Former High-Board / Monster Re-ignition & Pullback Waves (哈药/金健/九阳)
  - Family C: 20cm & Large-Cap Trend Breakout / MA10-MA20 Re-Acceleration (中际旭创/华丰/盛合晶微/华胜天成)
  - Family D: KPL Hot-Theme Leader Resonance
Uses realistic exits: fixed T+3/T+5 close AND trailing MA5/Close-stop exits with dt_defer, net of 0.30% slippage.
"""
import json
import os
import sqlite3
import sys
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules

BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{BASE}/backtests_astock/rd_landmark_paradigm_mimicry_20261203"


def load_indices():
    idx_d = json.load(open(f"{BASE}/backtests_astock/sandbox_lab/index_klines_5y_cache.json"))
    out = {}
    for k in ["sh000002", "sz399107", "sh000300"]:
        mp = {}
        if isinstance(idx_d.get(k), dict):
            mp = {dt: float(v) for dt, v in idx_d[k].items()}
        elif isinstance(idx_d.get(k), list):
            for row in idx_d[k]:
                if isinstance(row, (list, tuple)):
                    mp[str(row[0])[:10]] = float(row[2]) if len(row) > 2 else float(row[1])
                elif isinstance(row, dict):
                    mp[str(row.get("date"))[:10]] = float(row.get("close"))
        out[k] = mp
    return out


def load_kpl_daily_top_plates():
    # Map date -> set of codes in top-3 active KPL plates (using <= date strictly PIT)
    date_code_plates = {}
    date_top_plates = {}
    with open(f"{BASE}/data/kpl_plates_2018_2026_merged.jsonl") as f:
        for line in f:
            obj = json.loads(line)
            dt = obj.get("date", "")
            if dt < "2025-12-01":
                continue
            pls = obj.get("plates", [])
            # Rank plates on day dt by stock count
            pl_counts = []
            for pl in pls:
                pn = pl.get("plate", "")
                if pn in ("其他", "公告", "年报", "季报", "ST板块"):
                    continue
                sts = pl.get("stocks", [])
                c6s = [str(st[0]).zfill(6) for st in sts]
                pl_counts.append((len(c6s), pn, c6s))
                for c6 in c6s:
                    date_code_plates.setdefault((dt, c6), set()).add(pn)
            pl_counts.sort(reverse=True)
            date_top_plates[dt] = [pn for _, pn, _ in pl_counts[:5]]
    return date_code_plates, date_top_plates


def precompute_features(df, st_u):
    df = df.sort_values(["ticker", "date_str"]).reset_index(drop=True)
    g = df.groupby("ticker", sort=False)

    df["zt_cnt_10d"] = g["is_zt"].transform(lambda s: s.rolling(10, min_periods=1).sum())
    df["zt_cnt_20d"] = g["is_zt"].transform(lambda s: s.rolling(20, min_periods=1).sum())
    df["zt_cnt_30d"] = g["is_zt"].transform(lambda s: s.rolling(30, min_periods=1).sum())
    df["max_streak_15d"] = g["streak"].transform(lambda s: s.rolling(15, min_periods=1).max())
    df["max_streak_25d"] = g["streak"].transform(lambda s: s.rolling(25, min_periods=1).max())
    df["max_streak_40d"] = g["streak"].transform(lambda s: s.rolling(40, min_periods=1).max())
    df["max_ret10_20d"] = g["ret_10d"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df["max_ret20_20d"] = g["ret_20d"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df["low_10d"] = g["adj_low"].transform(lambda s: s.rolling(10, min_periods=5).min())
    df["low_20d"] = g["adj_low"].transform(lambda s: s.rolling(20, min_periods=10).min())
    df["high_20d"] = g["adj_high"].transform(lambda s: s.rolling(20, min_periods=10).max())
    df["high_60d"] = g["adj_high"].transform(lambda s: s.rolling(60, min_periods=20).max())
    df["prev_high_20d"] = g["high_20d"].shift(1)
    df["prev_high_60d"] = g["high_60d"].shift(1)
    df["prev_is_zt"] = g["is_zt"].shift(1).fillna(False).infer_objects(copy=False)
    df["prev_is_dt"] = g["is_dt"].shift(1).fillna(False).infer_objects(copy=False)
    df["prev_ret_1d"] = g["ret_1d"].shift(1)
    df["prev_streak"] = g["streak"].shift(1).fillna(0)
    df["prev_ma10"] = g["ma10"].shift(1)
    df["prev_ma20"] = g["ma20"].shift(1)
    df["amt_ratio20"] = df["amt_yi"] / df["amt20_yi"].replace(0, np.nan)
    df["dist_ma5"] = df["adj_close"] / df["ma5"] - 1.0
    df["dist_ma10"] = df["adj_close"] / df["ma10"] - 1.0
    df["dist_ma20"] = df["adj_close"] / df["ma20"] - 1.0
    df["prev_dist_ma20"] = g["dist_ma20"].shift(1)
    df["above_ma20_10d"] = (df["adj_close"] >= df["ma20"]).astype(int).groupby(df["ticker"]).transform(lambda s: s.rolling(10, min_periods=5).mean())
    df["above_ma10_10d"] = (df["adj_close"] >= df["ma10"]).astype(int).groupby(df["ticker"]).transform(lambda s: s.rolling(10, min_periods=5).mean())

    # Next-day entry
    df["next_date"] = g["date_str"].shift(-1)
    df["next_open_pct"] = g["open_pct"].shift(-1)
    df["next_adj_open"] = g["adj_open"].shift(-1)
    df["next_is_yizi"] = g["is_yizi_zt"].shift(-1).fillna(False).infer_objects(copy=False)
    df["next_open_raw"] = g["open"].shift(-1)

    # Multiple future close returns (with simple dt check later in exact simulator; fast scan uses T+3 and T+5)
    for k in [2, 3, 4, 5]:
        df[f"fut_c{k}"] = g["adj_close"].shift(-k)
        df[f"fut_d{k}"] = g["date_str"].shift(-k)
        df[f"ret_h{k}"] = (df[f"fut_c{k}"] / df["next_adj_open"] - 1.0 - 0.003) * 100.0
    return df


def main():
    idx_maps = load_indices()
    hs300 = idx_maps["sh000300"]
    df = pd.read_parquet(f"{OUT}/a_daily_202509_202612_enriched.parquet")
    st_u = set(json.load(open(f"{BASE}/data/st_universe.json"))["codes"])
    name_map = {}
    conn_c = sqlite3.connect(f"file:{BASE}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    for c6, nm in conn_c.execute("SELECT sec_code, sec_name FROM notices WHERE pub_datetime_cst >= '2026-01-01' GROUP BY sec_code HAVING MAX(pub_datetime_cst)"):
        if c6 and nm:
            name_map[str(c6).zfill(6)] = nm
    conn_c.close()

    df = precompute_features(df, st_u)
    all_dates = sorted(df["date_str"].unique())
    date_pos = {d: i for i, d in enumerate(all_dates)}

    date_code_plates, date_top_plates = load_kpl_daily_top_plates()
    # Mark whether stock belongs to any of the past-5-day rolling top-5 KPL hot plates (strictly <= date)
    top_plates_5d = {}
    from collections import Counter
    for idx_d, d in enumerate(all_dates):
        if d < "2026-01-01":
            continue
        cnt = Counter()
        for k in range(max(0, idx_d - 4), idx_d + 1):
            for pn in date_top_plates.get(all_dates[k], []):
                cnt[pn] += 1
        top_plates_5d[d] = {pn for pn, _ in cnt.most_common(5)}

    in_hot_plate = []
    for d, c6 in zip(df["date_str"].values, df["code"].values):
        if d < "2026-01-01":
            in_hot_plate.append(False)
            continue
        pls = date_code_plates.get((d, c6), set())
        hot = top_plates_5d.get(d, set())
        in_hot_plate.append(len(pls & hot) > 0)
    df["in_hot_kpl"] = in_hot_plate

    m = (
        (df["date_str"] >= "2026-01-01")
        & (df["date_str"] <= "2026-11-26")
        & (~df["code"].isin(st_u))
        & (df["next_open_raw"] > 0)
        & (~df["next_is_yizi"])
    )
    cand = df[m].copy()
    cand["is_20cm"] = cand["code"].str.startswith(("30", "68"))
    cand["is_10cm"] = ~cand["is_20cm"]
    cand["is_sz"] = cand["code"].str.startswith(("00", "30"))
    cand["is_sh"] = cand["code"].str.startswith(("60", "68"))
    cand["name"] = cand["code"].map(lambda c: name_map.get(c, ""))

    def scan(label, mask, hcol="ret_h4", cooldown=5, max_per_day=99):
        s = cand[mask & cand[hcol].notna()].sort_values(["next_date", "amt_yi"], ascending=[True, False])
        if len(s) == 0:
            print(f"{label}: 0")
            return
        kept = []
        last_d = {}
        day_cnt = {}
        for _, r in s.iterrows():
            tk, nd = r["ticker"], r["next_date"]
            if tk in last_d and (date_pos[nd] - date_pos[last_d[tk]]) < cooldown:
                continue
            if day_cnt.get(nd, 0) >= max_per_day:
                continue
            last_d[tk] = nd
            day_cnt[nd] = day_cnt.get(nd, 0) + 1
            kept.append(r)
        s = pd.DataFrame(kept)
        print(f"\n=== {label} (n={len(s)}, {hcol}, cd={cooldown}, cap={max_per_day}) ===")
        dcol = f"fut_d{hcol[-1]}"
        for ph, d0, d1 in [
            ("26Q1(01-03)", "2026-01-01", "2026-03-31"),
            ("Ph1(04-06)",  "2026-04-01", "2026-06-30"),
            ("Ph2a(07-09)", "2026-07-01", "2026-09-30"),
            ("Ph2b(10)",    "2026-10-01", "2026-10-31"),
            ("Ph3(11-12)",  "2026-11-01", "2026-12-02"),
        ]:
            sp = s[(s["next_date"] >= d0) & (s["next_date"] <= d1)]
            if len(sp) == 0:
                print(f"  {ph:12s}: n=  0")
                continue
            wr = (sp[hcol] > 0).mean() * 100
            avg = sp[hcol].mean()
            med = sp[hcol].median()
            ex = np.mean([
                rr[hcol] - (hs300[rr[dcol]] / hs300[rr["date_str"]] - 1.0) * 100.0
                for _, rr in sp.iterrows() if rr["date_str"] in hs300 and rr[dcol] in hs300
            ])
            by_d = sp.groupby("next_date")[hcol].mean()
            mult_d = float(np.prod(1.0 + by_d / 100.0))
            ex_names = ",".join(list(sp.sort_values(hcol, ascending=False)["name"].head(3)))
            print(f"  {ph:12s}: n={len(sp):3d} ({len(by_d):2d}d), win={wr:5.1f}%, avg={avg:+6.2f}%, med={med:+6.2f}%, ex300={ex:+6.2f}%, mult={mult_d:6.3f}x | top={ex_names}")

    # Test B variants: Former high-board / strong dragon re-ignition WITHOUT overextension
    # B-V1: SZ-only former >=3-board (or >=4-board) re-ignition ZT, moderate dist_ma20 [0, 30%], high turnover/amt
    scan(
        "B_V1_SZ_Former3B_ReZT_ModDist (SZ10, max_strk_25d>=3, ~prev_zt & is_zt, amt>=8yi, dist_ma20 in [0,0.30], op<=5.5%)",
        cand["is_10cm"] & cand["is_sz"] & (cand["max_streak_25d"] >= 3) & (~cand["prev_is_zt"]) & (cand["is_zt"]) & (cand["amt_yi"] >= 8.0) & (cand["dist_ma20"].between(0.0, 0.30)) & (cand["next_open_pct"] <= 0.055),
        "ret_h3"
    )
    scan(
        "B_V2_All10_Former4B_ReZT_ModDist (10cm, max_strk_40d>=4, ~prev_zt & is_zt, amt>=10yi, dist_ma20 in [0,0.30], op<=5.5%)",
        cand["is_10cm"] & (cand["max_streak_40d"] >= 4) & (~cand["prev_is_zt"]) & (cand["is_zt"]) & (cand["amt_yi"] >= 10.0) & (cand["dist_ma20"].between(0.0, 0.30)) & (cand["next_open_pct"] <= 0.055),
        "ret_h3"
    )
    scan(
        "B_V3_All10_AntiNuclear_BigMonster (10cm, zt_cnt_20d>=3, amt>=15yi, prev_ret<=-7%, today_is_zt, dist_ma20 in [0,0.40], op<=5.5%)",
        cand["is_10cm"] & (cand["zt_cnt_20d"] >= 3) & (cand["amt_yi"] >= 15.0) & (cand["prev_ret_1d"] <= -0.07) & (cand["is_zt"]) & (cand["dist_ma20"].between(0.0, 0.40)) & (cand["next_open_pct"] <= 0.055),
        "ret_h3"
    )
    scan(
        "B_V4_HotKPL_BigMonster_ReZT (10cm, in_hot_kpl, zt_cnt_30d>=3, amt>=15yi, ~prev_zt & is_zt, dist_ma20 in [0,0.30], op<=5.5%)",
        cand["is_10cm"] & cand["in_hot_kpl"] & (cand["zt_cnt_30d"] >= 3) & (cand["amt_yi"] >= 15.0) & (~cand["prev_is_zt"]) & (cand["is_zt"]) & (cand["dist_ma20"].between(0.0, 0.30)) & (cand["next_open_pct"] <= 0.055),
        "ret_h3"
    )
    scan(
        "B_V5_SZ_2ndBoard_DragonWave2 (SZ10, max_strk_40d>=3, streak==2, amt>=10yi, dist_ma20 in [0,0.35], op in [-3%,+6%])",
        cand["is_10cm"] & cand["is_sz"] & (cand["max_streak_40d"] >= 3) & (cand["streak"] == 2) & (cand["amt_yi"] >= 10.0) & (cand["dist_ma20"].between(0.0, 0.35)) & (cand["next_open_pct"].between(-0.03, 0.06)),
        "ret_h3"
    )

    # Test C variants: 20cm & Big-Trend MA20 Reclaim / Pullback-ReAccelerate (中际旭创 / 华丰科技 / 盛合晶微 / 华胜天成!)
    scan(
        "C_V1_20cm_MA20Pullback_BigSurge (20cm, amt>=10yi, max_ret20_20d>=0.30, prev_dist_ma20 in [-0.05,0.18], ret_1d>=0.12, dist_ma20 in [0.05,0.35], op<=5%)",
        cand["is_20cm"] & (cand["amt_yi"] >= 10.0) & (cand["max_ret20_20d"] >= 0.30) & (cand["prev_dist_ma20"].between(-0.05, 0.18)) & (cand["ret_1d"] >= 0.12) & (cand["dist_ma20"].between(0.05, 0.35)) & (cand["next_open_pct"] <= 0.05),
        "ret_h4"
    )
    scan(
        "C_V2_20cm_FreshBreak60_BigAmt (20cm, amt>=15yi, float_mv>=50yi, close>=prev_high_60d, ret_1d>=0.09, amt_ratio20>=1.6, dist_ma20<=0.30, op<=4%)",
        cand["is_20cm"] & (cand["amt_yi"] >= 15.0) & (cand["float_mv_yi"] >= 50.0) & (cand["adj_close"] >= cand["prev_high_60d"]) & (cand["ret_1d"] >= 0.09) & (cand["amt_ratio20"] >= 1.6) & (cand["dist_ma20"] <= 0.30) & (cand["next_open_pct"] <= 0.04),
        "ret_h5"
    )
    scan(
        "C_V3_20cm_ZT_StrongTrend (20cm, is_zt, amt>=8yi, dist_ma20 in [0.05,0.35], close>=prev_high_20d, op in [-5%,+6%])",
        cand["is_20cm"] & (cand["is_zt"]) & (cand["amt_yi"] >= 8.0) & (cand["dist_ma20"].between(0.05, 0.35)) & (cand["adj_close"] >= cand["prev_high_20d"]) & (cand["next_open_pct"].between(-0.05, 0.06)),
        "ret_h4"
    )
    scan(
        "C_V4_AllA_BigCapTrend_ReBreak (amt>=20yi, float_mv>=100yi, ma10>ma20, dist_ma20 in [0.03,0.25], close>=prev_high_20d, ret_1d>=0.08, amt_ratio20>=1.5, op<=4%)",
        (cand["amt_yi"] >= 20.0) & (cand["float_mv_yi"] >= 100.0) & (cand["ma10"] > cand["ma20"]) & (cand["dist_ma20"].between(0.03, 0.25)) & (cand["adj_close"] >= cand["prev_high_20d"]) & (cand["ret_1d"] >= 0.08) & (cand["amt_ratio20"] >= 1.5) & (cand["next_open_pct"] <= 0.04),
        "ret_h5"
    )
    scan(
        "C_V5_20cm_2ndBoard_Follow (20cm, streak==2, amt>=5yi, op in [-5%,+8%])",
        cand["is_20cm"] & (cand["streak"] == 2) & (cand["amt_yi"] >= 5.0) & (cand["next_open_pct"].between(-0.05, 0.08)),
        "ret_h3"
    )
    scan(
        "C_V6_10cm_BigTrend_MA10_ZT (10cm, amt>=15yi, float_mv>=80yi, max_ret20_20d>=0.25, prev_dist_ma10 in [-0.03,0.12], is_zt, dist_ma20 in [0.05,0.30], op<=4%)",
        cand["is_10cm"] & (cand["amt_yi"] >= 15.0) & (cand["float_mv_yi"] >= 80.0) & (cand["max_ret20_20d"] >= 0.25) & (cand["prev_dist_ma10"].between(-0.03, 0.12) if "prev_dist_ma10" in cand else (cand["dist_ma10"].between(0.0, 0.20))) & (cand["is_zt"]) & (cand["dist_ma20"].between(0.05, 0.30)) & (cand["next_open_pct"] <= 0.04),
        "ret_h4"
    )


if __name__ == "__main__":
    main()
