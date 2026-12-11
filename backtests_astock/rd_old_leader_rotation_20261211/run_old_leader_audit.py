#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""5-year PIT audit: Sector Old Leader vs Fresh Face across 6 macro sectors (2021-2026)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SFC_PATH = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
THEME_PATH = ROOT / "sim-portfolio/data/local_stock_theme_master.parquet"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock/rd_old_leader_rotation_20261211"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SW1_BUCKET = {
    "社会服务": "泛消费", "商贸零售": "泛消费", "食品饮料": "泛消费",
    "美容护理": "泛消费", "纺织服饰": "泛消费", "家用电器": "泛消费",
    "轻工制造": "泛消费", "农林牧渔": "泛消费",
    "电子": "科技TMT", "计算机": "科技TMT", "通信": "科技TMT", "传媒": "科技TMT",
    "机械设备": "高端制造", "电力设备": "高端制造", "汽车": "高端制造", "国防军工": "高端制造",
    "医药生物": "医药生物",
    "有色金属": "周期公用", "基础化工": "周期公用", "煤炭": "周期公用",
    "石油石化": "周期公用", "钢铁": "周期公用", "建筑装饰": "周期公用",
    "建筑材料": "周期公用", "公用事业": "周期公用", "交通运输": "周期公用", "环保": "周期公用",
    "房地产": "金融地产", "非银金融": "金融地产", "银行": "金融地产",
}


def load_pit_10cm() -> pd.DataFrame:
    cols = [
        "date", "code6", "name", "mkt", "is_st", "open", "high", "low",
        "close", "pre_close", "adj_close", "ret", "open_ret", "amt_yi",
        "is_zt", "is_yizi", "is_dt", "streak",
    ]
    df = pq.read_table(SFC_PATH, columns=cols, filters=[("date", ">=", "2020-06-01")]).to_pandas()
    df["date"] = df["date"].astype(str)
    df = df[df["mkt"].isin(["SH10", "SZ10"]) & (df["close"] > 0)].copy()
    df.sort_values(["code6", "date"], inplace=True)
    df.drop_duplicates(["date", "code6"], keep="first", inplace=True)
    th = pd.read_parquet(THEME_PATH)[["code6", "sw1", "sw2"]].drop_duplicates("code6")
    df = df.merge(th, on="code6", how="left")
    df["sw1"] = df["sw1"].fillna("未分类")
    df["sw2"] = df["sw2"].fillna("未分类")
    df["bucket"] = df["sw1"].map(SW1_BUCKET).fillna("其他")
    dates = sorted(df["date"].unique())
    d2i = {d: i for i, d in enumerate(dates)}
    df["di"] = df["date"].map(d2i).astype(np.int32)
    return df, dates


def compute_simple2_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Strict PIT Simple2 exit (buy t+1 open if buyable; DT deferred to next open; 80bps)."""
    df = df.sort_values(["code6", "di"]).reset_index(drop=True)
    adj_ratio = np.where(df["close"] > 0, df["adj_close"] / df["close"], 1.0)
    df["adj_open"] = df["open"] * adj_ratio
    g = df.groupby("code6", sort=False)
    df["b_di"] = g["di"].shift(-1)
    df["b_date"] = g["date"].shift(-1)
    df["b_open_ret"] = g["open_ret"].shift(-1)
    df["b_yizi"] = g["is_yizi"].shift(-1).fillna(True)
    df["b_zt"] = g["is_zt"].shift(-1).fillna(False)
    df["b_dt"] = g["is_dt"].shift(-1).fillna(False)
    df["b_adj_open"] = g["adj_open"].shift(-1)
    df["b_adj_close"] = g["adj_close"].shift(-1)
    df["b_ret_oc"] = np.where(df["b_adj_open"] > 0, df["b_adj_close"] / df["b_adj_open"] - 1.0, np.nan)
    return df


def attach_exact_simple2(df: pd.DataFrame) -> np.ndarray:
    """For every row i (signal day t), compute Simple2 net ret (80bps) buying t+1 open."""
    n = len(df)
    codes = df["code6"].to_numpy()
    dis = df["di"].to_numpy()
    is_zt = df["is_zt"].to_numpy()
    is_dt = df["is_dt"].to_numpy()
    is_yz = df["is_yizi"].to_numpy()
    aopen = df["adj_open"].to_numpy()
    aclose = df["adj_close"].to_numpy()
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n - 1):
        if codes[i + 1] != codes[i] or dis[i + 1] != dis[i] + 1:
            continue
        bp = aopen[i + 1]
        if not (bp > 0):
            continue
        j = i + 1
        if is_zt[j]:
            k = j + 1
            while k < n and codes[k] == codes[i] and is_zt[k]:
                k += 1
            if k >= n or codes[k] != codes[i]:
                continue
            while k < n and codes[k] == codes[i] and is_dt[k]:
                k += 1
            if k >= n or codes[k] != codes[i]:
                continue
            sp = aopen[k] if k > j + 1 and is_dt[k - 1] else aclose[k]
        else:
            k = j + 1
            while k < n and codes[k] == codes[i] and is_dt[k] and is_yz[k]:
                k += 1
            if k >= n or codes[k] != codes[i]:
                continue
            sp = aopen[k]
        if sp > 0:
            out[i] = sp / bp - 1.0 - 0.0080
    return out


def analyze_sw2_waves(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Identify SW2 waves (>=3B peak, separated by >=15 trading days with no >=2B) & repeat-leader rate."""
    sub = df[(~df["is_st"]) & (df["streak"] >= 2) & (df["sw2"] != "未分类")].copy()
    waves = []
    for (bucket, sw2), g in sub.groupby(["bucket", "sw2"], sort=False):
        g = g.sort_values("di")
        dis = g["di"].to_numpy()
        cuts = np.where(np.diff(dis) >= 15)[0] + 1
        parts = np.split(np.arange(len(g)), cuts)
        prev_leaders: set[str] = set()
        prev_end_di = -9999
        w_idx = 0
        for idxs in parts:
            wg = g.iloc[idxs]
            max_s = int(wg["streak"].max())
            if max_s < 3:
                continue
            s_di, e_di = int(wg["di"].min()), int(wg["di"].max())
            if str(wg["date"].min()) < "2021-01-04":
                prev_leaders = set(wg[wg["streak"] == max_s]["code6"])
                prev_end_di = e_di
                continue
            w_idx += 1
            cur_leaders = set(wg[wg["streak"] == max_s]["code6"])
            cur_codes_2b = set(wg["code6"])
            leader_names = list(wg[wg["streak"] == max_s].drop_duplicates("code6")["name"])
            prev_returned = bool(prev_leaders & cur_codes_2b)
            repeat_crown = bool(prev_leaders & cur_leaders)
            waves.append({
                "bucket": bucket, "sw2": sw2, "w_idx": w_idx,
                "start_dt": wg["date"].min(), "end_dt": wg["date"].max(),
                "gap_days": s_di - prev_end_di if prev_leaders else np.nan,
                "max_streak": max_s, "n_2b_stocks": len(cur_codes_2b),
                "leaders": ",".join(leader_names[:3]),
                "has_prev": bool(prev_leaders), "prev_returned_2b": prev_returned,
                "repeat_crown": repeat_crown,
            })
            prev_leaders = cur_leaders
            prev_end_di = e_di
    wdf = pd.DataFrame(waves)
    return wdf, wdf[wdf["has_prev"]].copy()


def tag_pit_old_leader(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly PIT tag for every buyable 10cm non-ST ZT row (date >= 2021-01-04)."""
    # Build causal lookup of every >=3B event by (code6, sw2, di)
    zt3 = df[(~df["is_st"]) & (df["streak"] >= 3) & (df["sw2"] != "未分类")][["code6", "sw2", "di", "streak"]].copy()
    # Daily SW2 ZT count (non-ST 10cm) for sector-resonance flag
    sw2_zt = df[(~df["is_st"]) & (df["is_zt"])].groupby(["di", "sw2"]).size().rename("sw2_zt_cnt")
    cands = df[
        (df["date"] >= "2021-01-04") & (~df["is_st"]) & (df["is_zt"]) & (df["sw2"] != "未分类")
        & (~df["b_yizi"]) & (df["b_open_ret"] < 0.095) & (df["s2_ret80"].notna())
    ].copy()
    cands = cands.merge(sw2_zt, on=["di", "sw2"], how="left")
    cands["sw2_zt_cnt"] = cands["sw2_zt_cnt"].fillna(1).astype(int)

    # Pre-index >=3B di arrays per code6 and per sw2 for fast causal bisect
    code_3b_di = {c: np.sort(g["di"].unique()) for c, g in zt3.groupby("code6")}
    sw2_3b_di = {s: np.sort(g["di"].unique()) for s, g in zt3.groupby("sw2")}
    # Also strict "SW2 #1 leader" (>=3B AND highest streak in its sw2 within +-5d)
    sw2_day_max = zt3.groupby(["sw2", "di"])["streak"].max().rename("sw2_max_s").reset_index()
    zt3m = zt3.merge(sw2_day_max, on=["sw2", "di"])
    zt3_top = zt3m[zt3m["streak"] == zt3m["sw2_max_s"]]
    code_top_di = {c: np.sort(g["di"].unique()) for c, g in zt3_top.groupby("code6")}

    def last_gap(arr_map, key, di_val, min_gap=15):
        arr = arr_map.get(key)
        if arr is None:
            return 99999
        idx = np.searchsorted(arr, di_val - min_gap, side="right") - 1
        return int(di_val - arr[idx]) if idx >= 0 else 99999

    dis = cands["di"].to_numpy()
    codes = cands["code6"].to_numpy()
    sw2s = cands["sw2"].to_numpy()
    cands["gap_self_3b"] = [last_gap(code_3b_di, c, d, 15) for c, d in zip(codes, dis)]
    cands["gap_self_top"] = [last_gap(code_top_di, c, d, 15) for c, d in zip(codes, dis)]
    cands["gap_sw2_3b"] = [last_gap(sw2_3b_di, s, d, 15) for s, d in zip(sw2s, dis)]
    return cands


def summarize_grp(sub: pd.DataFrame) -> dict:
    if len(sub) == 0:
        return {"n": 0, "zt": np.nan, "dew": np.nan, "wr": np.nan, "plr": np.nan, "bl5": np.nan}
    r = sub["s2_ret80"].to_numpy()
    dew = float(sub.groupby("date")["s2_ret80"].mean().mean() * 100.0)
    wins = r[r > 0]
    losses = r[r <= 0]
    plr = float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else np.nan
    return {
        "n": len(sub), "zt": float(sub["b_zt"].mean() * 100.0), "dew": dew,
        "wr": float((r > 0).mean() * 100.0), "plr": plr, "bl5": float((r <= -0.05).mean() * 100.0),
    }


def main():
    df, dates = load_pit_10cm()
    cov = (df["sw2"] != "未分类").mean() * 100.0
    print(f"PIT 10cm rows={len(df):,} | dates={dates[0]}..{dates[-1]} | SW2_cov={cov:.2f}%")
    df = compute_simple2_returns(df)
    df["s2_ret80"] = attach_exact_simple2(df)

    wdf, wprev = analyze_sw2_waves(df)
    print("\n=== [PART 1] SW2 WAVE LEADER ROTATION (peak >=3B, gap >=15d, 2021-2026) ===")
    for bk in ["全市场", "泛消费", "科技TMT", "高端制造", "医药生物", "周期公用", "金融地产"]:
        s = wprev if bk == "全市场" else wprev[wprev["bucket"] == bk]
        ret_p = s["prev_returned_2b"].mean() * 100 if len(s) else 0
        rep_all = s["repeat_crown"].mean() * 100 if len(s) else 0
        s_ret = s[s["prev_returned_2b"]]
        rep_cond = s_ret["repeat_crown"].mean() * 100 if len(s_ret) else 0
        print(f"  {bk:6s}: waves={len(s):3d} | 旧龙再起>=2B={ret_p:5.1f}%({len(s_ret):3d}) | 全波段蝉联老大={rep_all:4.1f}% | 仅看旧龙再起时蝉联={rep_cond:5.1f}%")

    print("\n=== [TOURISM & HOTEL WAVES 2021-2026] ===")
    tw = wdf[wdf["sw2"].isin(["旅游及景区", "酒店餐饮"])].sort_values(["sw2", "start_dt"])
    print(tw[["sw2", "start_dt", "end_dt", "max_streak", "n_2b_stocks", "leaders", "prev_returned_2b", "repeat_crown"]].to_string(index=False))

    cands = tag_pit_old_leader(df)
    cands.to_parquet(OUT_DIR / "cands_pit_old_leader.parquet", index=False)
    # Apples-to-apples pool: SW2 had a >=3B wave in past 15..180 trading days
    pool = cands[cands["gap_sw2_3b"] <= 180].copy()
    pool["is_old"] = pool["gap_self_top"] <= 180
    pool["period"] = np.where(pool["date"] <= "2024-12-31", "21-24", "25-26")

    print("\n=== [PART 2] OLD SW2 LEADER (15..180d) vs FRESH FACE (same active SW2, buyable 10cm, 80bps) ===")
    for label, flt in [
        ("ALL_1B_to_3B+", pool["streak"] >= 1),
        ("1B->2B only", pool["streak"] == 1),
        ("2B->3B only", pool["streak"] == 2),
        ("3B+ only", pool["streak"] >= 3),
        ("SW2_Resonance(>=2ZT)", pool["sw2_zt_cnt"] >= 2),
    ]:
        print(f"\n-- Slice: {label} --")
        sub0 = pool[flt]
        for bk in ["全市场", "泛消费", "科技TMT", "高端制造", "医药生物", "周期公用", "金融地产"]:
            sb = sub0 if bk == "全市场" else sub0[sub0["bucket"] == bk]
            o = summarize_grp(sb[sb["is_old"]])
            f = summarize_grp(sb[~sb["is_old"]])
            sp_dew = o["dew"] - f["dew"] if o["n"] and f["n"] else np.nan
            sp_zt = o["zt"] - f["zt"] if o["n"] and f["n"] else np.nan
            print(f"  {bk:6s} | OLD(n={o['n']:4d}): zt={o['zt']:5.1f}% DEW={o['dew']:+6.2f}% WR={o['wr']:5.1f}% BL5={o['bl5']:4.1f}% "
                  f"| FRESH(n={f['n']:5d}): zt={f['zt']:5.1f}% DEW={f['dew']:+6.2f}% WR={f['wr']:5.1f}% BL5={f['bl5']:4.1f}% "
                  f"| Diff(O-F): zt={sp_zt:+5.1f}pp DEW={sp_dew:+5.2f}pp")

    print("\n=== [PART 3] TWO-PERIOD CHECK (21-24 vs 25-26) & GAP HORIZON (15..60 vs 61..180 vs 181..500) ===")
    for bk in ["全市场", "泛消费", "科技TMT", "高端制造", "医药生物", "周期公用"]:
        sb = pool if bk == "全市场" else pool[pool["bucket"] == bk]
        parts = []
        for per in ("21-24", "25-26"):
            sp = sb[sb["period"] == per]
            o, f = summarize_grp(sp[sp["is_old"]]), summarize_grp(sp[~sp["is_old"]])
            parts.append(f"{per}: O({o['n']})={o['dew']:+.2f}%/zt{o['zt']:.1f}% vs F({f['n']})={f['dew']:+.2f}%/zt{f['zt']:.1f}% [diff={o['dew']-f['dew']:+.2f}pp]")
        print(f"  {bk:6s} | " + " || ".join(parts))

    print("\n-- Gap horizon on ALL_1B+ (compare self_top gap vs never-3B in 500d) --")
    for bk in ["全市场", "泛消费", "科技TMT", "高端制造"]:
        sb = cands if bk == "全市场" else cands[cands["bucket"] == bk]
        g1 = summarize_grp(sb[(sb["gap_self_top"] >= 15) & (sb["gap_self_top"] <= 60)])
        g2 = summarize_grp(sb[(sb["gap_self_top"] >= 61) & (sb["gap_self_top"] <= 180)])
        g3 = summarize_grp(sb[(sb["gap_self_top"] >= 181) & (sb["gap_self_top"] <= 500)])
        gf = summarize_grp(sb[sb["gap_self_3b"] > 500])
        print(f"  {bk:6s} | 15-60d(n={g1['n']:4d}) DEW={g1['dew']:+.2f}% zt={g1['zt']:.1f}% "
              f"| 61-180d(n={g2['n']:4d}) DEW={g2['dew']:+.2f}% zt={g2['zt']:.1f}% "
              f"| 181-500d(n={g3['n']:4d}) DEW={g3['dew']:+.2f}% zt={g3['zt']:.1f}% "
              f"| Fresh>500d(n={gf['n']:5d}) DEW={gf['dew']:+.2f}% zt={gf['zt']:.1f}%")


if __name__ == "__main__":
    main()
