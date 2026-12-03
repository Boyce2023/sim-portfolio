#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
landmark_paradigm_radar.py — A股标志赚钱效应实时探测器 & 暂态策略开关雷达 (PIT 原型)

每日盘后一键运行（严格只读 SQLite，禁用 yfinance，严格 PIT 点时点防未来函数）：
  1. 扫描全 A 市场四大范式总龙头与扩散度：
     - SZ_5B（深市避函独立五板）vs SH_5B（沪市连板监管压制对比）
     - Monster_AntiNuc（九阳/冰山冷热式：10cm 大成交人气妖王反核二波）
     - Trend_20cm（中际旭创/华丰科技式：20cm 中大市值趋势回踩加速）
  2. 计算各暂态策略因果生态开关状态（ON / OFF）及熔断原因；
  3. 严格区分「明日新开仓候选」与「已触发在持跟踪（第2至4天95%线）」，输出次日09:25可执行清单。

用法：
  /opt/homebrew/bin/python3.13 landmark_paradigm_radar.py [--asof YYYY-MM-DD] [--json]
"""
import argparse
import json
import math
import os
import sqlite3
import sys
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"

BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{BASE}/backtests_astock/rd_landmark_paradigm_mimicry_20261203"


def load_indices():
    idx_d = json.load(open(f"{BASE}/backtests_astock/sandbox_lab/index_klines_5y_cache.json"))
    return {
        k: {dt: float(v) for dt, v in idx_d[k].items()}
        for k in ["sh000002", "sz399107", "sh000300"]
        if isinstance(idx_d.get(k), dict)
    }


def load_zdjk(asof_date: str):
    zd_dir = f"{BASE}/data/kpl/zdjk"
    active = set()
    if not os.path.exists(zd_dir):
        return active
    for fn in sorted(os.listdir(zd_dir)):
        fdt = f"{fn[:4]}-{fn[4:6]}-{fn[6:8]}"
        if fdt > asof_date:
            continue
        d = json.load(open(f"{zd_dir}/{fn}"))
        for item in d.get("List", []):
            c6, s_dt, e_dt = str(item[0]).zfill(6), item[2], item[3]
            if s_dt <= asof_date <= e_dt:
                active.add(c6)
    return active


def calc_95_line(g_sub: pd.DataFrame, idx_m: dict, asof_date: str, resets: list):
    idx_prev = idx_m.get(asof_date)
    if not idx_prev or len(g_sub) < 1:
        return None
    floor_d = max([rd for rd in resets if rd <= asof_date], default="1900-01-01")
    cur_qf = float(g_sub.iloc[-1]["qfq_factor"] or 1.0)
    cands = []
    for _, row in g_sub.tail(10).iterrows():
        od = row["date_str"]
        if od < floor_d:
            continue
        ib = idx_m.get(od)
        if not ib:
            continue
        oqf = float(row["qfq_factor"] or 1.0)
        p95 = float(row["close"]) * oqf / cur_qf * (0.95 + idx_prev / ib)
        cands.append(p95)
    if not cands:
        return None
    return math.ceil(min(cands) * 100.0 - 1e-8) / 100.0


def check_already_triggered_in_streak(g_sub: pd.DataFrame) -> bool:
    """Return True if this >=5 board streak already had an eligible open <= +5.5% non-yizi day while streak >= 5."""
    g_sub = g_sub.sort_values("date_str").reset_index(drop=True)
    n = len(g_sub)
    if n < 2:
        return False
    cur_strk = int(g_sub.iloc[-1]["streak"])
    start_idx = n - cur_strk
    # First eligible trigger day is after reaching 5 boards (index start_idx + 4)
    five_idx = start_idx + 4
    for j in range(five_idx + 1, n):
        prev_c_eff = float(g_sub.loc[j - 1, "adj_close"]) * float(g_sub.loc[j, "qfq_factor"] or 1.0)
        op = float(g_sub.loc[j, "open"])
        gap = op / prev_c_eff - 1.0 if prev_c_eff > 0 else 9.9
        if (not bool(g_sub.loc[j, "is_yizi_zt"])) and gap <= 0.055 + 1e-8 and op > 0:
            return True
    return False


def run_radar(asof_date: str = None):
    df = pd.read_parquet(f"{OUT}/a_daily_202509_202612_enriched.parquet")
    if asof_date is None:
        asof_date = df["date_str"].max()
    df = df[df["date_str"] <= asof_date].sort_values(["ticker", "date_str"]).reset_index(drop=True)
    st_u = set(json.load(open(f"{BASE}/data/st_universe.json"))["codes"])
    idx_maps = load_indices()
    zdjk_set = load_zdjk(asof_date)

    sh_raw = json.load(open(f"{BASE}/data/kpl/severe_his.json")).get("rows", [])
    resets = {}
    for r in sh_raw:
        if len(r) >= 19 and ("10日100" in str(r[2]) or "30日200" in str(r[2]) or "同向异动" in str(r[2]) or "停牌核查" in str(r[2])):
            dt = str(r[18])[:10]
            if dt <= asof_date:
                resets.setdefault(str(r[0]).zfill(6), set()).add(dt)

    conn_c = sqlite3.connect(f"file:{BASE}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    conn_n = sqlite3.connect(f"file:{BASE}/data/astock_news_5y_pit.db?mode=ro", uri=True)
    name_map = {}
    for c6, nm in conn_c.execute("SELECT sec_code, sec_name FROM notices WHERE pub_datetime_cst>=? GROUP BY sec_code HAVING MAX(pub_datetime_cst)", ("2026-01-01",)):
        if c6 and nm:
            name_map[str(c6).zfill(6)] = nm

    g = df.groupby("ticker", sort=False)
    df["zt_cnt_20d"] = g["is_zt"].transform(lambda s: s.rolling(20, min_periods=1).sum())
    df["zt_cnt_25d"] = g["is_zt"].transform(lambda s: s.rolling(25, min_periods=1).sum())
    df["max_ret10_20d"] = g["ret_10d"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df["max_ret20_20d"] = g["ret_20d"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df["above_ma20_20d"] = (df["adj_close"] >= df["ma20"]).astype(int).groupby(df["ticker"]).transform(lambda s: s.rolling(20, min_periods=15).mean())
    df["prev_ret_1d"] = g["ret_1d"].shift(1)
    df["prev_is_zt"] = g["is_zt"].shift(1).eq(True)
    df["dist_ma20"] = df["adj_close"] / df["ma20"] - 1.0
    df["prev_dist_ma20"] = g["dist_ma20"].shift(1)
    df["amt_ratio20"] = df["amt_yi"] / df["amt20_yi"].replace(0, np.nan)

    d_now = df[(df["date_str"] == asof_date) & (~df["code"].isin(st_u))].copy()
    d_now["is_20cm"] = d_now["code"].str.startswith(("30", "68"))
    d_now["is_10cm"] = ~d_now["is_20cm"]

    lm_super_monster = d_now[
        d_now["is_10cm"]
        & (d_now["zt_cnt_25d"] >= 4)
        & (d_now["amt20_yi"] >= 15.0)
        & (d_now["ret_40d"] >= 1.00)
        & (d_now["adj_close"] >= d_now["ma20"])
    ].sort_values("ret_40d", ascending=False)

    lm_trend_20cm = d_now[
        ((d_now["is_20cm"]) | (d_now["float_mv_yi"] >= 150.0))
        & ((d_now["ret_40d"] >= 0.70) | (d_now["ret_60d"] >= 1.00))
        & (d_now["amt20_yi"] >= 15.0)
        & (d_now["above_ma20_20d"] >= 0.80)
        & (d_now["adj_close"] >= d_now["ma20"])
    ].sort_values("ret_40d", ascending=False)

    tr_a = pd.read_csv(f"{OUT}/strategy_a_5b_trades_2026.csv", dtype={"code": str})
    tr_a_settled = tr_a[(tr_a["exit_date"].notna()) & (tr_a["exit_date"] <= asof_date)].sort_values("entry_date")

    def mkt_switch_state(mkt: str):
        sub = tr_a_settled[tr_a_settled["mkt"] == mkt].tail(3)
        if len(sub) < 2:
            return False, "历史样本不足"
        reg_spike = (sub["reg_any_flag"].sum() >= 2)
        l2 = sub.tail(2)
        loss2 = (l2["net030_pct"] < 0).all()
        loss3 = (len(sub) == 3 and (sub["net030_pct"] > 0).sum() <= 1 and sub["net030_pct"].mean() < 0)
        if reg_spike or loss2 or loss3:
            reasons = []
            if reg_spike:
                reasons.append(f"近3笔{int(sub['reg_any_flag'].sum())}笔撞监管风险/函")
            if loss2:
                reasons.append("近2笔连亏")
            if loss3:
                reasons.append("近3笔均值转负")
            return False, "OFF (" + "+".join(reasons) + ")"
        return True, f"ON (近{len(sub)}笔胜率{(sub['net030_pct']>0).mean()*100:.0f}%, 均盈{sub['net030_pct'].mean():+.1f}%)"

    sz_on, sz_msg = mkt_switch_state("SZ")
    sh_on, sh_msg = mkt_switch_state("SH")

    tr_b = pd.read_csv(f"{OUT}/strategy_b15_trades_2026.csv", dtype={"code": str})
    tr_b_settled = tr_b[(tr_b["exit_date"].notna()) & (tr_b["exit_date"] <= asof_date)].sort_values("entry_date")
    b_l2 = tr_b_settled.tail(2)
    b_loss2 = len(b_l2) == 2 and (b_l2["net030_pct"] < 0).all()
    b_on = (len(lm_super_monster) >= 1) and (not b_loss2)
    b_msg = f"ON (超级妖王标杆{len(lm_super_monster)}只, 近3笔胜率{(tr_b_settled.tail(3)['net030_pct']>0).mean()*100:.0f}%)" if b_on else "OFF"

    a_new_cands, a_holding = [], []
    dt10 = (pd.Timestamp(asof_date) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    cutoff = f"{asof_date} 23:59:59"
    for _, r in d_now[d_now["is_10cm"] & (d_now["streak"] >= 5)].sort_values("streak", ascending=False).iterrows():
        c6 = r["code"]
        mkt = "SH" if c6.startswith("6") else "SZ"
        crows = conn_c.execute("SELECT title FROM notices WHERE sec_code=? AND pub_datetime_cst>=? AND pub_datetime_cst<=?", (c6, dt10, cutoff)).fetchall()
        risk10 = sum(1 for (t,) in crows if "风险提示" in t and ("交易" in t or "波动" in t))
        halt10 = sum(1 for (t,) in crows if "停牌核查" in t)
        nrows = conn_n.execute("SELECT title FROM news_pit WHERE pub_datetime_cst>=? AND pub_datetime_cst<=? AND (title LIKE ? OR title LIKE ?) AND (title LIKE '%监管%' OR title LIKE '%重点监控%' OR title LIKE '%停牌核查%')", (dt10, cutoff, f"%{name_map.get(c6,'')}%", f"%{c6}%")).fetchall()
        reg_flag = (risk10 >= 2) or (halt10 >= 1) or (len(nrows) >= 1) or (c6 in zdjk_set)
        idx_m = idx_maps["sh000002"] if mkt == "SH" else idx_maps["sz399107"]
        g_sub = df[df["code"] == c6]
        already_bought = check_already_triggered_in_streak(g_sub)
        p95 = calc_95_line(g_sub, idx_m, asof_date, sorted(resets.get(c6, set())))
        item = {
            "code": c6, "name": name_map.get(c6, ""), "mkt": mkt,
            "streak": int(r["streak"]), "close": round(float(r["close"]), 2),
            "cap_open_55": round(float(r["close"]) * 1.055, 2),
            "amt_yi": round(float(r["amt_yi"]), 2),
            "risk10": risk10, "zdjk": c6 in zdjk_set,
            "mkt_switch": sz_on if mkt == "SZ" else sh_on,
            "reg_veto": reg_flag,
            "already_triggered": already_bought,
            "actionable": (not already_bought) and (sz_on if mkt == "SZ" else sh_on) and (not reg_flag),
            "ref_95_line": p95,
        }
        if already_bought:
            a_holding.append(item)
        else:
            a_new_cands.append(item)

    b_cands = []
    m_b = (
        d_now["is_10cm"]
        & (d_now["zt_cnt_20d"] >= 3)
        & (d_now["amt_yi"] >= 15.0)
        & (d_now["prev_ret_1d"] <= -0.06)
        & (~d_now["prev_is_zt"])
        & (d_now["is_zt"])
        & (d_now["dist_ma20"].between(0.0, 0.40))
    )
    for _, r in d_now[m_b].iterrows():
        c6 = r["code"]
        b_cands.append({
            "code": c6, "name": name_map.get(c6, ""),
            "close": round(float(r["close"]), 2),
            "amt_yi": round(float(r["amt_yi"]), 2),
            "prev_ret_pct": round(float(r["prev_ret_1d"]) * 100.0, 2),
            "dist_ma20_pct": round(float(r["dist_ma20"]) * 100.0, 1),
            "open_window": f"{round(float(r['close'])*0.94, 2)}..{round(float(r['close'])*1.055, 2)} (-6%..+5.5%)",
            "zdjk": c6 in zdjk_set,
            "actionable": b_on and (c6 not in zdjk_set),
        })

    c_cands = []
    m_c = (
        d_now["is_20cm"]
        & (d_now["float_mv_yi"] >= 60.0)
        & (d_now["amt_yi"] >= 15.0)
        & ((d_now["max_ret20_20d"] >= 0.25) | (d_now["max_ret10_20d"] >= 0.22))
        & (d_now["prev_dist_ma20"].between(-0.05, 0.20))
        & (d_now["ret_1d"] >= 0.10)
        & (d_now["amt_ratio20"] >= 1.5)
        & (d_now["dist_ma20"].between(0.03, 0.35))
    )
    for _, r in d_now[m_c].iterrows():
        c6 = r["code"]
        c_cands.append({
            "code": c6, "name": name_map.get(c6, ""),
            "close": round(float(r["close"]), 2),
            "ret_1d_pct": round(float(r["ret_1d"]) * 100.0, 2),
            "amt_yi": round(float(r["amt_yi"]), 2),
            "float_mv_yi": round(float(r["float_mv_yi"]), 1),
            "dist_ma20_pct": round(float(r["dist_ma20"]) * 100.0, 1),
        })

    conn_c.close()
    conn_n.close()

    return {
        "asof_date": asof_date,
        "landmarks": {
            "super_monster_10cm": [
                {"code": r["code"], "name": name_map.get(r["code"], ""), "ret40_pct": round(float(r["ret_40d"]) * 100, 1), "amt20_yi": round(float(r["amt20_yi"]), 1), "zdjk": r["code"] in zdjk_set}
                for _, r in lm_super_monster.iterrows()
            ],
            "trend_20cm_bigcap": [
                {"code": r["code"], "name": name_map.get(r["code"], ""), "ret40_pct": round(float(r["ret_40d"]) * 100, 1), "amt20_yi": round(float(r["amt20_yi"]), 1)}
                for _, r in lm_trend_20cm.iterrows()
            ],
        },
        "switches": {
            "Strategy_A_SZ_5B": {"on": sz_on, "status": sz_msg},
            "Strategy_A_SH_5B": {"on": sh_on, "status": sh_msg},
            "Strategy_B_AntiNuc": {"on": b_on, "status": b_msg},
            "Strategy_C_20cmTrend": {"on": False, "status": "TIER2_WATCH (全月胜率51.9%未达单仓炸裂门槛，仅作算力/芯片风向共振观察)"},
        },
        "candidates": {
            "Strategy_A_5B_New": a_new_cands,
            "Strategy_A_5B_Holding": a_holding,
            "Strategy_B_AntiNuc": b_cands,
            "Strategy_C_Tier2_Watch": c_cands,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    res = run_radar(args.asof)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    print(f"=== 标志赚钱效应雷达 (PIT 截止收盘日 {res['asof_date']}) ===")
    print("\n[1] 开关状态:")
    for k, v in res["switches"].items():
        print(f"  • {k}: {v['status']}")
    print("\n[2] 活跃标杆:")
    print("  • 10cm 超级妖王:", [f"{x['code']} {x['name']}(40日+{x['ret40_pct']}%, 20日均额{x['amt20_yi']}亿{', 重点监控' if x['zdjk'] else ''})" for x in res["landmarks"]["super_monster_10cm"]])
    print("  • 20cm/大票趋势:", [f"{x['code']} {x['name']}(40日+{x['ret40_pct']}%, 20日均额{x['amt20_yi']}亿)" for x in res["landmarks"]["trend_20cm_bigcap"]])
    print("\n[3] 次日可执行候选与在持跟踪:")
    print("  • 策略 A 新开仓候选 (明日09:25):", res["candidates"]["Strategy_A_5B_New"])
    print("  • 策略 A 在持跟踪 (不重开):", res["candidates"]["Strategy_A_5B_Holding"])
    print("  • 策略 B 新开仓候选 (明日09:25):", res["candidates"]["Strategy_B_AntiNuc"])
    print("  • 策略 C Tier2 观察:", res["candidates"]["Strategy_C_Tier2_Watch"])


if __name__ == "__main__":
    main()
