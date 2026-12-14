#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Quantitative anatomy, strategy distillation, and S4.5/L5.1 overlap analysis for 26年官方年赛 Top 10."""
from __future__ import annotations

import json, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
TRADES_JSON = SIM / "data/tgb_annual_match_2026_top10_trades.json"
OUT_JSON = SIM / "data/tgb_annual_match_2026_top10_analysis.json"
T1_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
AD_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
S44_CSV = SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit/fm_trade_ledger_s44.csv"
S44_ALL_CSV = SIM / "backtests_astock/rd_pre_board_washout_20261210/s44_all_strategies_washout_trades.csv"
L47_CSV = SIM / "backtests_astock2/l47_us_chain_split_20261207/trades_BASE_L47_OLD_CID6.csv"
WL_JSON = SIM / "data/user_watchlist.json"
TGB_V1_PQ = SIM / "data/tgb_kol_v1_views.parquet"
TGB_SIG_PQ = SIM / "data/tgb_kol_live_signals.parquet"


def _fmt_d(dn) -> str:
    s = str(dn or "")
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}" if len(s) == 8 and s.isdigit() else s[:10]


def _board_of(full_code: str, c6: str) -> str:
    fc = (full_code or "").lower()
    if fc.startswith("bj") or c6.startswith(("8", "4", "92")):
        return "30cm_BJ"
    if c6.startswith(("11", "12", "15", "51", "56", "58")):
        return "ETF_CB"
    if c6.startswith("30"):
        return "20cm_CYB"
    if c6.startswith("68"):
        return "20cm_KCB"
    if c6.startswith(("00", "60")):
        return "10cm_MAIN"
    return "OTHER"


def _parse_money_wan(s: str) -> float:
    s = str(s or "").strip()
    m = re.search(r"([+-]?\d+(?:\.\d+)?)", s)
    if not m:
        return 0.0
    v = float(m.group(1))
    if "亿" in s:
        return v * 10000.0
    if "万" in s:
        return v
    return v / 10000.0


def main() -> None:
    raw = json.loads(TRADES_JSON.read_text(encoding="utf-8"))
    # Load Table 1 (2026-05-01+) and a_daily (2026-05-01+) for fast joins
    t1_cols = [c for c in pq.ParquetFile(T1_PQ).schema.names if c in (
        "date", "code6", "name", "board_type", "open", "high", "low", "close", "pre_close",
        "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct", "float_mv_yi",
        "real_free_mcap_yi", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high",
        "dist_ma5", "dist_ma20", "is_zt", "is_yizi", "is_dt", "consec_zt", "zt_streak",
        "board_cnt", "prev_is_zt", "prev_consec_zt", "sw2_name", "industry",
    )]
    t1 = pq.read_table(T1_PQ, columns=t1_cols, filters=[("date", ">=", "2026-05-01")]).to_pandas()
    t1["date"] = t1["date"].astype(str).str[:10]
    t1["code6"] = t1["code6"].astype(str).str.zfill(6)
    t1 = t1.sort_values(["code6", "date"]).reset_index(drop=True)
    # Build strict T-1 shifted features per code6
    g = t1.groupby("code6", sort=False)
    t1["t1_is_zt"] = g["is_zt"].shift(1)
    t1["t1_ret"] = g["ret"].shift(1)
    t1["t1_ret5"] = g["ret_5d"].shift(1)
    t1["t1_ret20"] = g["ret_20d"].shift(1)
    t1["t1_turn"] = g["turn_pct"].shift(1)
    t1["t1_amt_yi"] = g["amt_yi"].shift(1)
    t1["t1_dd20"] = g["dd_from_20d_high"].shift(1)
    t1["t1_mv_yi"] = g["float_mv_yi"].shift(1)
    t1["t1_dist_ma20"] = g["dist_ma20"].shift(1)
    # Compute exact prior streak (consecutive is_zt ending at T-1)
    t1["is_zt_i"] = t1["is_zt"].fillna(0).astype(int)
    # Simple fast rolling streak
    z = t1["is_zt_i"].to_numpy()
    codes_arr = t1["code6"].to_numpy()
    streak = np.zeros(len(z), dtype=np.int32)
    for i in range(len(z)):
        if z[i] == 1:
            streak[i] = (streak[i - 1] + 1) if (i > 0 and codes_arr[i] == codes_arr[i - 1]) else 1
    t1["zt_streak_calc"] = streak
    t1["t1_streak"] = g["zt_streak_calc"].shift(1).fillna(0).astype(int)
    t1_idx = t1.set_index(["code6", "date"])

    # Also load a_daily for close-to-close return & BJ 30cm coverage
    ad = pd.read_parquet(AD_PQ, columns=["date", "ticker", "open", "high", "low", "close", "amount", "turn"])
    ad["date"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ad = ad[ad["date"] >= "2026-05-01"].copy()
    ad["code6"] = ad["ticker"].astype(str).str[:6]
    ad = ad.sort_values(["code6", "date"]).reset_index(drop=True)
    ad["pre_close"] = ad.groupby("code6", sort=False)["close"].shift(1)
    ad["ret"] = ad["close"] / ad["pre_close"] - 1.0
    ad["open_ret"] = ad["open"] / ad["pre_close"] - 1.0
    ad["t1_ret"] = ad.groupby("code6", sort=False)["ret"].shift(1)
    ad["t1_amt_yi"] = ad.groupby("code6", sort=False)["amount"].shift(1) / 1e8
    ad_idx = ad.set_index(["code6", "date"])
    cal = sorted(ad["date"].unique().tolist())
    cal_pos = {d: i for i, d in enumerate(cal)}

    # Load OUR strategy universes for overlap check (2026-05-01+)
    s44_df = pd.read_csv(S44_CSV) if S44_CSV.exists() else pd.DataFrame()
    s44_all = pd.read_csv(S44_ALL_CSV) if S44_ALL_CSV.exists() else pd.DataFrame()
    l47_df = pd.read_csv(L47_CSV) if L47_CSV.exists() else pd.DataFrame()
    s44_pairs = set()
    s44_codes = set()
    for df_x in (s44_df, s44_all):
        if not df_x.empty and "code6" in df_x.columns and "buy_date" in df_x.columns:
            sub = df_x[df_x["buy_date"].astype(str) >= "2026-05-01"]
            for c, d in zip(sub["code6"].astype(str).str.zfill(6), sub["buy_date"].astype(str).str[:10]):
                s44_codes.add(c)
                s44_pairs.add((c, d))
    l47_pairs, l47_codes = set(), set()
    if not l47_df.empty:
        sub = l47_df[l47_df["entry_date"].astype(str) >= "2026-05-01"]
        for c, d in zip(sub["code"].astype(str).str.zfill(6), sub["entry_date"].astype(str).str[:10]):
            l47_codes.add(c)
            l47_pairs.add((c, d))
    wl_codes = set()
    if WL_JSON.exists():
        wlj = json.loads(WL_JSON.read_text(encoding="utf-8"))
        wl_codes = {str(x.get("code") or x.get("c6") or "")[:6].zfill(6) for x in (wlj.get("stocks") or wlj if isinstance(wlj, list) else []) if isinstance(x, dict) and str(x.get("code") or x.get("c6") or "")[:6].isdigit()}
    kol_codes, kol_pairs = set(), set()
    if TGB_SIG_PQ.exists():
        ks = pd.read_parquet(TGB_SIG_PQ)
        for c, d in zip(ks["c6"].astype(str).str.zfill(6), ks["buy_d"].astype(str).str[:10]):
            kol_codes.add(c); kol_pairs.add((c, d))

    def _near_hit(code6: str, d: str, pair_set: set[tuple[str, str]], win: int = 3) -> bool:
        if d not in cal_pos:
            return (code6, d) in pair_set
        idx = cal_pos[d]
        for k in range(max(0, idx - win), min(len(cal), idx + win + 1)):
            if (code6, cal[k]) in pair_set:
                return True
        return False

    all_buys = []
    all_roundtrips = []
    per_trader = []

    for uid, u in sorted(raw["users"].items(), key=lambda kv: kv[1]["rank"]):
        recs = [r for r in u["records"] if str(r.get("stockStatus")) != "****"]
        by_date = defaultdict(list)
        for r in recs:
            by_date[_fmt_d(r.get("dateNum"))].append(r)
        dates = sorted(by_date.keys())
        empty_days = 0
        held_counts = []
        daily_rets = []
        # Track open positions to reconstruct round-trips (B -> S)
        open_pos: dict[str, dict] = {}
        trader_buys = []
        trader_rts = []
        board_cnt = Counter()
        for d in dates:
            day_rows = by_date[d]
            # Daily account return (in %)
            tr_vals = [float(r["todayRate"]) / 100.0 for r in day_rows if r.get("todayRate") not in (None, "", "--")]
            if tr_vals:
                daily_rets.append(tr_vals[0])
            active_codes = set()
            is_k = all(r.get("stockStatus") == "K" for r in day_rows)
            if is_k:
                empty_days += 1
                continue
            for r in day_rows:
                st = str(r.get("stockStatus") or "")
                fc = str(r.get("fullCode") or "")
                nm = str(r.get("stockName") or "")
                c6 = re.sub(r"\D", "", fc)[-6:]
                if not c6 or len(c6) != 6:
                    continue
                if st in ("B", "A", "C", "J"):
                    active_codes.add(c6)
                if st == "B":
                    bd = _board_of(fc, c6)
                    board_cnt[bd] += 1
                    row_b = {
                        "rank": u["rank"], "trader": u["name"], "date": d, "code6": c6, "name": nm,
                        "board": bd, "money_wan": _parse_money_wan(r.get("money")),
                        "acct_ret_d": tr_vals[0] if tr_vals else np.nan,
                        "hit_s44_code": c6 in s44_codes, "hit_s44_3d": _near_hit(c6, d, s44_pairs, 3),
                        "hit_l47_code": c6 in l47_codes, "hit_l47_3d": _near_hit(c6, d, l47_pairs, 5),
                        "hit_wl": c6 in wl_codes, "hit_kol_3d": _near_hit(c6, d, kol_pairs, 3),
                    }
                    # Join T1 / a_daily features
                    if (c6, d) in t1_idx.index:
                        trow = t1_idx.loc[(c6, d)]
                        if isinstance(trow, pd.DataFrame): trow = trow.iloc[-1]
                        row_b.update({
                            "t0_ret": float(trow["ret"]) if pd.notna(trow["ret"]) else np.nan,
                            "t0_open_ret": float(trow["open_ret"]) if pd.notna(trow["open_ret"]) else np.nan,
                            "t0_is_zt": int(trow["is_zt"]) if pd.notna(trow["is_zt"]) else 0,
                            "t1_is_zt": int(trow["t1_is_zt"]) if pd.notna(trow["t1_is_zt"]) else 0,
                            "t1_streak": int(trow["t1_streak"]),
                            "t1_ret": float(trow["t1_ret"]) if pd.notna(trow["t1_ret"]) else np.nan,
                            "t1_ret5": float(trow["t1_ret5"]) if pd.notna(trow["t1_ret5"]) else np.nan,
                            "t1_ret20": float(trow["t1_ret20"]) if pd.notna(trow["t1_ret20"]) else np.nan,
                            "t1_turn": float(trow["t1_turn"]) if pd.notna(trow["t1_turn"]) else np.nan,
                            "t1_amt_yi": float(trow["t1_amt_yi"]) if pd.notna(trow["t1_amt_yi"]) else np.nan,
                            "t1_mv_yi": float(trow["t1_mv_yi"]) if pd.notna(trow["t1_mv_yi"]) else np.nan,
                            "t1_dd20": float(trow["t1_dd20"]) if pd.notna(trow["t1_dd20"]) else np.nan,
                            "t1_dist_ma20": float(trow["t1_dist_ma20"]) if pd.notna(trow["t1_dist_ma20"]) else np.nan,
                        })
                    elif (c6, d) in ad_idx.index:
                        arow = ad_idx.loc[(c6, d)]
                        if isinstance(arow, pd.DataFrame): arow = arow.iloc[-1]
                        lim = 0.295 if bd == "30cm_BJ" else (0.195 if "20cm" in bd else 0.095)
                        row_b.update({
                            "t0_ret": float(arow["ret"]) if pd.notna(arow["ret"]) else np.nan,
                            "t0_open_ret": float(arow["open_ret"]) if pd.notna(arow["open_ret"]) else np.nan,
                            "t0_is_zt": int(pd.notna(arow["ret"]) and arow["ret"] >= lim),
                            "t1_is_zt": int(pd.notna(arow["t1_ret"]) and arow["t1_ret"] >= lim),
                            "t1_streak": 1 if (pd.notna(arow["t1_ret"]) and arow["t1_ret"] >= lim) else 0,
                            "t1_ret": float(arow["t1_ret"]) if pd.notna(arow["t1_ret"]) else np.nan,
                            "t1_amt_yi": float(arow["t1_amt_yi"]) if pd.notna(arow["t1_amt_yi"]) else np.nan,
                        })
                    trader_buys.append(row_b)
                    all_buys.append(row_b)
                    if c6 not in open_pos:
                        open_pos[c6] = {"buy_d": d, "name": nm, "board": bd, "code6": c6, "trader": u["name"], "rank": u["rank"]}
                elif st == "S" and c6 in open_pos:
                    op = open_pos.pop(c6)
                    bd_idx = cal_pos.get(op["buy_d"], -1)
                    sd_idx = cal_pos.get(d, -1)
                    hold_d = max(1, sd_idx - bd_idx) if (bd_idx >= 0 and sd_idx >= 0) else 1
                    # Approximate stock close-to-close return from buy_d close to sell_d close (and buy_d open to sell_d close)
                    c_ret = np.nan
                    if (c6, op["buy_d"]) in ad_idx.index and (c6, d) in ad_idx.index:
                        p0 = ad_idx.loc[(c6, op["buy_d"])]
                        p1 = ad_idx.loc[(c6, d)]
                        if isinstance(p0, pd.DataFrame): p0 = p0.iloc[-1]
                        if isinstance(p1, pd.DataFrame): p1 = p1.iloc[-1]
                        # Approx entry at avg(open, close) on buy_d, exit at avg(open, close) on sell_d
                        ep = 0.5 * (float(p0["open"]) + float(p0["close"]))
                        xp = 0.5 * (float(p1["open"]) + float(p1["close"]))
                        if ep > 0:
                            c_ret = (xp / ep - 1.0) * 100.0
                    rt = {**op, "sell_d": d, "hold_d": hold_d, "est_ret_pct": c_ret}
                    trader_rts.append(rt)
                    all_roundtrips.append(rt)
            if active_codes:
                held_counts.append(len(active_codes))

        bdf = pd.DataFrame(trader_buys)
        rdf = pd.DataFrame(trader_rts)
        n_b = len(bdf)
        per_trader.append({
            "rank": u["rank"], "name": u["name"], "ytd_pct": u["ytd_pct"], "asset_wan": u["asset_wan"],
            "span": f"{dates[0]}..{dates[-1]}" if dates else "",
            "days": len(dates), "empty_pct": round(100.0 * empty_days / max(1, len(dates)), 1),
            "n_buys": n_b, "n_uniq": int(bdf["code6"].nunique()) if n_b else 0,
            "avg_held": round(float(np.mean(held_counts)), 2) if held_counts else 0.0,
            "single_stk_pct": round(100.0 * sum(1 for x in held_counts if x == 1) / max(1, len(held_counts)), 1),
            "med_hold_d": round(float(rdf["hold_d"].median()), 1) if len(rdf) else 0.0,
            "b_10cm": board_cnt["10cm_MAIN"], "b_20cm": board_cnt["20cm_CYB"] + board_cnt["20cm_KCB"],
            "b_30cm": board_cnt["30cm_BJ"],
            "t1_zt_pct": round(100.0 * bdf["t1_is_zt"].mean(), 1) if n_b and "t1_is_zt" in bdf else 0.0,
            "t0_zt_pct": round(100.0 * bdf["t0_is_zt"].mean(), 1) if n_b and "t0_is_zt" in bdf else 0.0,
            "t0_red_buy_pct": round(100.0 * (bdf["t0_ret"] < 0).mean(), 1) if n_b and "t0_ret" in bdf else 0.0,
            "med_t0_ret": round(100.0 * float(bdf["t0_ret"].median()), 2) if n_b and "t0_ret" in bdf and bdf["t0_ret"].notna().any() else 0.0,
            "med_mv_yi": round(float(bdf["t1_mv_yi"].median()), 1) if n_b and "t1_mv_yi" in bdf and bdf["t1_mv_yi"].notna().any() else 0.0,
            "med_ret20": round(100.0 * float(bdf["t1_ret20"].median()), 1) if n_b and "t1_ret20" in bdf and bdf["t1_ret20"].notna().any() else 0.0,
            "s44_3d_hits": int(bdf["hit_s44_3d"].sum()) if n_b else 0,
            "l47_5d_hits": int(bdf["hit_l47_3d"].sum()) if n_b else 0,
            "wl_hits": int(bdf["hit_wl"].sum()) if n_b else 0,
            "daily_win_pct": round(100.0 * sum(1 for x in daily_rets if x > 0) / max(1, sum(1 for x in daily_rets if x != 0)), 1),
            "avg_pos_day": round(float(np.mean([x for x in daily_rets if x > 0])), 2) if any(x > 0 for x in daily_rets) else 0.0,
            "avg_neg_day": round(float(np.mean([x for x in daily_rets if x < 0])), 2) if any(x < 0 for x in daily_rets) else 0.0,
        })

    ab = pd.DataFrame(all_buys)
    art = pd.DataFrame(all_roundtrips)
    # Pooled summary + overlap + missed top winners
    pooled = {
        "total_buys": len(ab),
        "uniq_stocks": int(ab["code6"].nunique()),
        "board_mix_pct": (ab["board"].value_counts(normalize=True) * 100).round(1).to_dict(),
        "t1_streak_dist": ab["t1_streak"].value_counts().sort_index().to_dict() if "t1_streak" in ab else {},
        "t0_zt_pct": round(100.0 * ab["t0_is_zt"].mean(), 1),
        "t1_zt_pct": round(100.0 * ab["t1_is_zt"].mean(), 1),
        "t0_red_pct": round(100.0 * (ab["t0_ret"] < 0).mean(), 1),
        "t0_big_up_no_zt_pct": round(100.0 * ((ab["t0_ret"] >= 0.05) & (ab["t0_is_zt"] == 0)).mean(), 1),
        "med_mv_yi": round(float(ab["t1_mv_yi"].median()), 1),
        "p25_p75_mv_yi": [round(float(ab["t1_mv_yi"].quantile(0.25)), 1), round(float(ab["t1_mv_yi"].quantile(0.75)), 1)],
        "med_amt_yi": round(float(ab["t1_amt_yi"].median()), 2),
        "med_turn_pct": round(float(ab["t1_turn"].median()), 2),
        "med_ret20_pct": round(100.0 * float(ab["t1_ret20"].median()), 1),
        "med_dd20": round(float(ab["t1_dd20"].median()), 3),
        "overlap_s44_code_pct": round(100.0 * ab["hit_s44_code"].mean(), 1),
        "overlap_s44_3d_cnt": int(ab["hit_s44_3d"].sum()),
        "overlap_l47_code_pct": round(100.0 * ab["hit_l47_code"].mean(), 1),
        "overlap_l47_5d_cnt": int(ab["hit_l47_3d"].sum()),
        "overlap_wl_pct": round(100.0 * ab["hit_wl"].mean(), 1),
        "overlap_kol_3d_cnt": int(ab["hit_kol_3d"].sum()),
        "hold_d_win_vs_loss": {
            "win_med_d": round(float(art[art["est_ret_pct"] > 0]["hold_d"].median()), 1) if len(art) else 0,
            "loss_med_d": round(float(art[art["est_ret_pct"] <= 0]["hold_d"].median()), 1) if len(art) else 0,
            "rt_win_pct": round(100.0 * (art["est_ret_pct"] > 0).mean(), 1) if len(art) else 0,
            "rt_avg_win": round(float(art[art["est_ret_pct"] > 0]["est_ret_pct"].mean()), 2) if len(art) else 0,
            "rt_avg_loss": round(float(art[art["est_ret_pct"] <= 0]["est_ret_pct"].mean()), 2) if len(art) else 0,
        },
    }
    # Multi-trader resonance stocks (bought by >=2 of the Top 10!)
    stk_tr = ab.groupby(["code6", "name", "board"]).agg(
        n_traders=("trader", "nunique"), n_buys=("date", "count"),
        traders=("trader", lambda s: sorted(set(s))),
        s44_hit=("hit_s44_code", "max"), l47_hit=("hit_l47_code", "max"), wl_hit=("hit_wl", "max"),
    ).reset_index().sort_values(["n_traders", "n_buys"], ascending=False)
    top_shared = stk_tr[stk_tr["n_traders"] >= 2].head(20).to_dict("records")
    # Biggest winning round-trips across Top 10
    top_wins = art.dropna(subset=["est_ret_pct"]).sort_values("est_ret_pct", ascending=False).head(20).to_dict("records")
    # Exact date-matched overlaps with S4.4 / L4.7
    s44_exact = ab[ab["hit_s44_3d"]][["rank", "trader", "date", "code6", "name", "board"]].to_dict("records")
    l47_exact = ab[ab["hit_l47_3d"]][["rank", "trader", "date", "code6", "name", "board"]].to_dict("records")

    out = {"per_trader": per_trader, "pooled": pooled, "top_shared": top_shared, "top_wins": top_wins, "s44_exact": s44_exact, "l47_exact": l47_exact}
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print concise <3KB summary
    print("=== POOLED TOP 10 (N_BUYS=", pooled["total_buys"], "UNIQ=", pooled["uniq_stocks"], ") ===")
    print("BOARD_MIX%:", pooled["board_mix_pct"])
    print("T1_STREAK:", pooled["t1_streak_dist"])
    print(f"T1_ZT={pooled['t1_zt_pct']}% | T0_ZT(打板)={pooled['t0_zt_pct']}% | T0_BIG_UP_NO_ZT={pooled['t0_big_up_no_zt_pct']}% | T0_RED(低吸)={pooled['t0_red_pct']}%")
    print(f"MV_MED={pooled['med_mv_yi']}亿 (P25-P75={pooled['p25_p75_mv_yi']}) | AMT_MED={pooled['med_amt_yi']}亿 | TURN_MED={pooled['med_turn_pct']}% | RET20_MED={pooled['med_ret20_pct']}% | DD20_MED={pooled['med_dd20']}")
    print("HOLD/WIN:", pooled["hold_d_win_vs_loss"])
    print(f"OVERLAP: S44(code={pooled['overlap_s44_code_pct']}%, 3d={pooled['overlap_s44_3d_cnt']}) | L47(code={pooled['overlap_l47_code_pct']}%, 5d={pooled['overlap_l47_5d_cnt']}) | WL={pooled['overlap_wl_pct']}% | KOL30_3d={pooled['overlap_kol_3d_cnt']}")
    print("=== PER TRADER ===")
    for t in per_trader:
        print(f"#{t['rank']:2d} {t['name']:10s} YTD={t['ytd_pct']:6.1f}% | N={t['n_buys']:2d} 空仓={t['empty_pct']:4.1f}% 持仓数={t['avg_held']:.1f}(单吊{t['single_stk_pct']:.0f}%) 持={t['med_hold_d']:.0f}d | 10/20/30={t['b_10cm']}/{t['b_20cm']}/{t['b_30cm']} | T1板={t['t1_zt_pct']:.0f}% 打板={t['t0_zt_pct']:.0f}% 绿买={t['t0_red_buy_pct']:.0f}% | MV={t['med_mv_yi']:.0f}亿 | 日胜={t['daily_win_pct']:.0f}%({t['avg_pos_day']:+.2f}/{t['avg_neg_day']:+.2f}) | S44={t['s44_3d_hits']} L47={t['l47_5d_hits']} WL={t['wl_hits']}")
    print("=== TOP SHARED STOCKS (>=2 TRADERS) ===")
    for s in top_shared[:12]:
        print(f"  {s['code6']} {s['name']} ({s['board']}): {s['n_traders']}人/{s['n_buys']}买 {s['traders']} | S44={s['s44_hit']} L47={s['l47_hit']} WL={s['wl_hit']}")
    print("=== TOP 10 WINNING ROUNDTRIPS ===")
    for w in top_wins[:10]:
        print(f"  #{w['rank']} {w['trader']} {w['code6']} {w['name']} ({w['board']}) {w['buy_d']}->{w['sell_d']} ({w['hold_d']}d) est={w['est_ret_pct']:+.1f}%")


if __name__ == "__main__":
    main()
