#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4a_strategies_backtest.py
Complete PIT backtest & Eco-Break Switch evaluation for:
  - Strategy A: Reg-Shielded / SZ-Focused 5-Board Evolution (with severe_his resets & dt_defer)
  - Strategy B: Monster Anti-Nuclear Re-ignition (九阳股份 / 冰山冷热 / 北纬科技 paradigm)
  - Strategy C: 20cm Mid/Large-Cap Trend MA20-Pullback Re-Acceleration (中际旭创 / 华丰科技 / 盛合晶微 paradigm)
Outputs full metrics: single-slot compounding, daily equal-weight, win rate, profit factor, MDD,
net030 & net060, HS300 excess, ON vs OFF counterfactuals, and top 5 extreme trade verification.
"""
import json
import math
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


def load_severe_resets():
    sh = json.load(open(f"{BASE}/data/kpl/severe_his.json")).get("rows", [])
    resets = {}
    for r in sh:
        if len(r) >= 19:
            tag = str(r[2])
            if "10日100" in tag or "30日200" in tag or "同向异动" in tag or "停牌核查" in tag:
                c6 = str(r[0]).zfill(6)
                dt = str(r[18])[:10]
                if dt >= "2025-12-01":
                    resets.setdefault(c6, set()).add(dt)
    return {k: sorted(v) for k, v in resets.items()}


def load_zdjk_intervals():
    zd_intervals = {}
    zd_dir = f"{BASE}/data/kpl/zdjk"
    for fn in sorted(os.listdir(zd_dir)):
        d = json.load(open(f"{zd_dir}/{fn}"))
        fdt = f"{fn[:4]}-{fn[4:6]}-{fn[6:8]}"
        for item in d.get("List", []):
            c6, s_dt, e_dt = str(item[0]).zfill(6), item[2], item[3]
            zd_intervals.setdefault(c6, []).append((fdt, s_dt, e_dt))
    return zd_intervals


def calc_95_line_with_reset(g, k, idx_m, all_dates, date_pos, reset_dates):
    cur_d = g.loc[k, "date_str"]
    frz_d = g.loc[k - 1, "date_str"]
    idx_prev = idx_m.get(frz_d)
    if not idx_prev:
        return None
    floor_d = max([rd for rd in reset_dates if rd < cur_d], default="1900-01-01")
    cur_qf = float(g.loc[k, "qfq_factor"] or 1.0)
    cands = []
    for j in range(max(0, k - 10), k):
        old_d = g.loc[j, "date_str"]
        if old_d < floor_d:
            continue
        ib = idx_m.get(old_d)
        if not ib:
            continue
        old_qf = float(g.loc[j, "qfq_factor"] or 1.0)
        p95 = float(g.loc[j, "close"]) * old_qf / cur_qf * (0.95 + idx_prev / ib)
        cands.append(p95)
    if not cands:
        return None
    return math.ceil(min(cands) * 100.0 - 1e-8) / 100.0


def sell_dt_defer(g, idx_target, exit_px_adj, exit_date, reason):
    n = len(g)
    r = g.loc[idx_target]
    if bool(r["is_dt"]):
        for k in range(idx_target + 1, n):
            rk = g.loc[k]
            is_yizi_dt = bool(rk["is_dt"]) and (float(rk["open"]) <= float(rk["dt_price_eff"]) + 0.005) and (float(rk["high"]) <= float(rk["dt_price_eff"]) + 0.005)
            if not is_yizi_dt and float(rk["open"]) > 0:
                return float(rk["adj_open"]), rk["date_str"], "dt_defer_open"
        return None, None, "pending_dt_defer"
    return exit_px_adj, exit_date, reason


def simulate_single_slot_and_ew(trades_df, hs300):
    """
    Compute BOTH:
      - All-trade stats (win%, mean, median, profit_factor, ex_hs300, net030, net060)
      - Daily Equal-Weight compounding & MDD
      - Pure Single-Slot compounding (one position at a time: if entry_date > prev_exit_date or == prev_exit_date? Strict: entry_date >= prev_exit_date if prev exited intraday/open or > prev_exit_date if prev exited at close; we check exact exit_reason!) & MDD
    """
    if len(trades_df) == 0:
        return {"n": 0}
    t = trades_df.sort_values(["entry_date", "amt_yi" if "amt_yi" in trades_df.columns else "code"], ascending=[True, False]).copy()
    t = t[t["net030_pct"].notna()].copy()
    if len(t) == 0:
        return {"n": 0}

    # All-trade stats
    rets = t["net030_pct"].values
    rets060 = rets - 0.30
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) > 0 and abs(losses.sum()) > 1e-9 else (99.0 if len(wins) > 0 else 0.0)
    ex_arr = []
    for _, r in t.iterrows():
        d0 = r["signal_date"]
        d1 = r["exit_date"]
        if d0 in hs300 and d1 in hs300:
            ex_arr.append(r["net030_pct"] - (hs300[d1] / hs300[d0] - 1.0) * 100.0)
    ex_mean = float(np.mean(ex_arr)) if ex_arr else np.nan

    # Daily equal-weight
    by_d = t.groupby("entry_date")["net030_pct"].mean().sort_index()
    eq_ew = np.cumprod(1.0 + by_d.values / 100.0)
    pk_ew = np.maximum.accumulate(np.insert(eq_ew, 0, 1.0))[1:]
    mdd_ew = float(np.max((pk_ew - eq_ew) / pk_ew) * 100.0) if len(eq_ew) else 0.0

    # Pure Single-Slot compounding (strictly non-overlapping: entry_date > prev_exit_date, or if prev exited at open/DEV95 then >=? Keep ultra-conservative: entry_date > prev_exit_date when prev exited at close, >= when prev exited at open!)
    slot_trades = []
    free_date = ""
    can_same_day = True
    for _, r in t.iterrows():
        ed = r["entry_date"]
        if (ed > free_date) or (can_same_day and ed == free_date):
            slot_trades.append(r)
            free_date = r["exit_date"]
            can_same_day = ("open" in str(r["exit_reason"]).lower())
    st_df = pd.DataFrame(slot_trades)
    eq_ss = np.cumprod(1.0 + st_df["net030_pct"].values / 100.0)
    pk_ss = np.maximum.accumulate(np.insert(eq_ss, 0, 1.0))[1:]
    mdd_ss = float(np.max((pk_ss - eq_ss) / pk_ss) * 100.0) if len(eq_ss) else 0.0

    # HS300 period return across first signal_date .. last exit_date
    d_min = t["signal_date"].min()
    d_max = t["exit_date"].max()
    hs_period = (hs300[d_max] / hs300[d_min] - 1.0) * 100.0 if (d_min in hs300 and d_max in hs300) else np.nan
    ew_tot_pct = (float(eq_ew[-1]) - 1.0) * 100.0
    ss_tot_pct = (float(eq_ss[-1]) - 1.0) * 100.0

    return {
        "n": int(len(t)),
        "days": int(len(by_d)),
        "win_pct": round(float((rets > 0).mean() * 100.0), 1),
        "avg_030": round(float(rets.mean()), 2),
        "med_030": round(float(np.median(rets)), 2),
        "avg_060": round(float(rets060.mean()), 2),
        "pf": round(pf, 2),
        "ex300_trade": round(ex_mean, 2) if not np.isnan(ex_mean) else None,
        "ew_mult": round(float(eq_ew[-1]), 3),
        "ew_mdd": round(mdd_ew, 2),
        "ss_n": int(len(st_df)),
        "ss_win": round(float((st_df["net030_pct"] > 0).mean() * 100.0), 1),
        "ss_mult": round(float(eq_ss[-1]), 3),
        "ss_mdd": round(mdd_ss, 2),
        "hs300_period_pct": round(hs_period, 2) if not np.isnan(hs_period) else None,
        "ew_net_ex_hs300_pp": round(ew_tot_pct - hs_period, 1) if not np.isnan(hs_period) else None,
        "ss_net_ex_hs300_pp": round(ss_tot_pct - hs_period, 1) if not np.isnan(hs_period) else None,
    }


def build_strategy_a_trades(df, g_map, idx_maps, all_dates, date_pos, severe_resets, zd_intervals, name_map, st_u):
    conn_c = sqlite3.connect(f"file:{BASE}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    conn_n = sqlite3.connect(f"file:{BASE}/data/astock_news_5y_pit.db?mode=ro", uri=True)

    # Load all 2026 >=5-board episodes using exact fast_five_board logic + severe_his DEV95 + dt_defer
    ep_base = pd.read_csv(f"{OUT}/all_2026_five_board_episodes.csv", dtype={"code": str})
    ep_base["code"] = ep_base["code"].str.zfill(6)

    trades = []
    for _, r in ep_base.iterrows():
        c6 = r["code"]
        tk = r["ticker"]
        mkt = r["mkt"]
        g = g_map[tk]
        ed = r["entry_date"]
        if pd.isna(ed):
            continue
        idxs = g.index[g["date_str"] == ed].tolist()
        if not idxs:
            continue
        ei = idxs[0]
        e_adj_open = float(g.loc[ei, "adj_open"])
        sig_d = r["selected_signal_date"]
        idx_m = idx_maps["sh000002"] if mkt == "SH" else idx_maps["sz399107"]
        r_dates = severe_resets.get(c6, [])

        # Recompute exact DEV95 with severe_resets & dt_defer
        hit = None
        for k in range(ei + 1, min(len(g), ei + 4)):
            p95 = calc_95_line_with_reset(g, k, idx_m, all_dates, date_pos, r_dates)
            rk = g.loc[k]
            # Official rule: trade through by 0.01 (or open >= p95 -> open, high >= p95+0.01 -> p95+0.01? Use conservative p95 if high >= p95+0.01)
            if p95 is not None and float(rk["high"]) >= p95 + 0.01 - 1e-6:
                fill_raw = max(float(rk["open"]), p95 + 0.01) if float(rk["open"]) < p95 + 0.01 else float(rk["open"])
                fill_adj = fill_raw / float(rk["qfq_factor"] or 1.0)
                hit = (fill_adj, rk["date_str"], f"Day{k-ei+1}_DEV95")
                break
        if hit is None and ei + 3 < len(g):
            r4 = g.loc[ei + 3]
            px, dt, rs = sell_dt_defer(g, ei + 3, float(r4["adj_close"]), r4["date_str"], "Day4_Close")
            if px is not None:
                hit = (px, dt, rs)

        # PIT regulatory checks <= entry_date 09:25
        cutoff = f"{ed} 09:25:00"
        dt10 = (pd.Timestamp(ed) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        crows = conn_c.execute(
            "SELECT title FROM notices WHERE sec_code=? AND pub_datetime_cst>=? AND pub_datetime_cst<=?",
            (c6, dt10, cutoff),
        ).fetchall()
        risk10d = sum(1 for (t,) in crows if "风险提示" in t and ("交易" in t or "波动" in t))
        halt10d = sum(1 for (t,) in crows if "停牌核查" in t)
        nrows = conn_n.execute(
            "SELECT title FROM news_pit WHERE pub_datetime_cst>=? AND pub_datetime_cst<=? AND (title LIKE ? OR title LIKE ?) AND (title LIKE '%监管%' OR title LIKE '%重点监控%' OR title LIKE '%停牌核查%')",
            (dt10, cutoff, f"%{r['name']}%", f"%{c6}%"),
        ).fetchall()
        zd_hit = 0
        for fdt, sdt, edt in zd_intervals.get(c6, []):
            if fdt <= ed and sdt <= ed <= edt:
                zd_hit = 1
                break

        net030 = round((hit[0] / e_adj_open - 1.0 - 0.003) * 100.0, 2) if hit else np.nan
        trades.append({
            "code": c6,
            "ticker": tk,
            "name": r["name"],
            "mkt": mkt,
            "five_date": r["five_date"],
            "signal_date": sig_d,
            "entry_date": ed,
            "entry_open": round(float(g.loc[ei, "open"]), 2),
            "entry_gap_pct": r["entry_gap_pct"],
            "exit_date": hit[1] if hit else None,
            "exit_reason": hit[2] if hit else "Pending",
            "net030_pct": net030,
            "risk10d": risk10d,
            "halt10d": halt10d,
            "news_reg10d": len(nrows),
            "zdjk_active": zd_hit,
            "reg_any_flag": int((risk10d >= 2) or (halt10d >= 1) or (len(nrows) >= 1) or (zd_hit >= 1)),
            "amt_yi": round(float(g.loc[ei - 1, "amt_yi"]), 2) if ei > 0 else 0.0,
        })
    conn_c.close()
    conn_n.close()
    return pd.DataFrame(trades)


def simulate_exit_ma5_or_fixed(g, ei, max_hold=5, stop_pct=-0.08, dev95_idx=None, all_dates=None, date_pos=None, reset_dates=None):
    """
    Realistic trade exit from entry index ei (buy at adj_open):
    Variant 1: Fixed hold `max_hold` days (close of Day max_hold = ei + max_hold - 1) with dt_defer.
    Variant 2: MA5 trailing stop (starting Day 2 = ei+1, if close < ma5 -> exit at close with dt_defer; or hard stop at stop_pct intraday? Keep clean EOD MA5 break so zero intraday-order hallucination!).
    """
    n = len(g)
    e_adj_open = float(g.loc[ei, "adj_open"])
    # 1) Fixed hold max_hold (Day 1 = ei, so Day max_hold = ei + max_hold - 1)
    tgt = ei + max_hold - 1
    fixed_res = (None, None, "Pending")
    if tgt < n:
        px, dt, rs = sell_dt_defer(g, tgt, float(g.loc[tgt, "adj_close"]), g.loc[tgt, "date_str"], f"Day{max_hold}_Close")
        if px is not None:
            fixed_res = (round((px / e_adj_open - 1.0 - 0.003) * 100.0, 2), dt, rs)

    # 2) MA5 trail (starting Day 2 = ei+1 up to Day max_hold)
    ma5_res = (None, None, "Pending")
    for k in range(ei + 1, min(n, ei + max_hold)):
        rk = g.loc[k]
        # Hard EOD break below MA5 (or below -8% close from entry)
        ret_so_far = float(rk["adj_close"]) / e_adj_open - 1.0
        if (float(rk["adj_close"]) < float(rk["ma5"])) or (ret_so_far <= stop_pct) or (k == ei + max_hold - 1):
            reason = "MA5_Break" if float(rk["adj_close"]) < float(rk["ma5"]) else ("Stop8_Close" if ret_so_far <= stop_pct else f"Day{max_hold}_MaxClose")
            px, dt, rs = sell_dt_defer(g, k, float(rk["adj_close"]), rk["date_str"], reason)
            if px is not None:
                ma5_res = (round((px / e_adj_open - 1.0 - 0.003) * 100.0, 2), dt, rs)
            break
    return fixed_res, ma5_res


def build_strategy_b_and_c(df, g_map, hs300, all_dates, date_pos, zd_intervals, name_map, st_u):
    conn_c = sqlite3.connect(f"file:{BASE}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    df = df.sort_values(["ticker", "date_str"]).reset_index(drop=True)
    g = df.groupby("ticker", sort=False)

    df["zt_cnt_20d"] = g["is_zt"].transform(lambda s: s.rolling(20, min_periods=1).sum())
    df["zt_cnt_25d"] = g["is_zt"].transform(lambda s: s.rolling(25, min_periods=1).sum())
    df["max_ret10_20d"] = g["ret_10d"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df["max_ret20_20d"] = g["ret_20d"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df["prev_is_zt"] = g["is_zt"].shift(1).fillna(False).infer_objects(copy=False)
    df["prev_ret_1d"] = g["ret_1d"].shift(1)
    df["min_ret_3d"] = g["ret_1d"].transform(lambda s: s.rolling(3, min_periods=1).min())
    df["prev_min_ret_3d"] = g["min_ret_3d"].shift(1)
    df["dist_ma20"] = df["adj_close"] / df["ma20"] - 1.0
    df["prev_dist_ma20"] = g["dist_ma20"].shift(1)
    df["amt_ratio20"] = df["amt_yi"] / df["amt20_yi"].replace(0, np.nan)
    df["next_date"] = g["date_str"].shift(-1)
    df["next_open_pct"] = g["open_pct"].shift(-1)
    df["next_is_yizi"] = g["is_yizi_zt"].shift(-1).fillna(False).infer_objects(copy=False)
    df["next_open_raw"] = g["open"].shift(-1)

    m_base = (
        (df["date_str"] >= "2026-01-01")
        & (df["date_str"] <= "2026-12-01")
        & (~df["code"].isin(st_u))
        & (df["next_open_raw"] > 0)
        & (~df["next_is_yizi"])
    )
    cand = df[m_base].copy()
    cand["is_20cm"] = cand["code"].str.startswith(("30", "68"))
    cand["is_10cm"] = ~cand["is_20cm"]
    cand["is_sz"] = cand["code"].str.startswith(("00", "30"))

    def materialize(sub, max_hold=4, cooldown=5):
        sub = sub.sort_values(["next_date", "amt_yi"], ascending=[True, False])
        rows = []
        last_d = {}
        for _, r in sub.iterrows():
            tk, ed = r["ticker"], r["next_date"]
            c6 = r["code"]
            if tk in last_d and (date_pos[ed] - date_pos[last_d[tk]]) < cooldown:
                continue
            # Check zdjk/halt PIT <= ed 09:25
            zd_hit = any(fdt <= ed and sdt <= ed <= edt for fdt, sdt, edt in zd_intervals.get(c6, []))
            dt10 = (pd.Timestamp(ed) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
            halt_cnt = conn_c.execute(
                "SELECT COUNT(*) FROM notices WHERE sec_code=? AND pub_datetime_cst>=? AND pub_datetime_cst<=? AND title LIKE '%停牌核查%'",
                (c6, dt10, f"{ed} 09:25:00"),
            ).fetchone()[0]
            if zd_hit or halt_cnt > 0:
                continue
            gt = g_map[tk]
            idxs = gt.index[gt["date_str"] == ed].tolist()
            if not idxs:
                continue
            ei = idxs[0]
            fx, ma5r = simulate_exit_ma5_or_fixed(gt, ei, max_hold=max_hold)
            last_d[tk] = ed
            rows.append({
                "code": c6,
                "ticker": tk,
                "name": name_map.get(c6, ""),
                "mkt": "SH" if c6.startswith("6") else "SZ",
                "signal_date": r["date_str"],
                "entry_date": ed,
                "entry_open": round(float(gt.loc[ei, "open"]), 2),
                "entry_gap_pct": round(float(r["next_open_pct"]) * 100.0, 2),
                "amt_yi": round(float(r["amt_yi"]), 2),
                "float_mv_yi": round(float(r["float_mv_yi"]), 1),
                "ret_1d_sig": round(float(r["ret_1d"]) * 100.0, 2),
                "prev_ret_sig": round(float(r["prev_ret_1d"]) * 100.0, 2) if pd.notna(r["prev_ret_1d"]) else None,
                "dist_ma20": round(float(r["dist_ma20"]) * 100.0, 1),
                "fixed_ret": fx[0], "fixed_exit_date": fx[1], "fixed_reason": fx[2],
                "ma5_ret": ma5r[0], "ma5_exit_date": ma5r[1], "ma5_reason": ma5r[2],
                "exit_date": fx[1], "exit_reason": fx[2], "net030_pct": fx[0],
            })
        return pd.DataFrame(rows)

    # Strategy B: 10cm Monster Anti-Nuclear Re-ignition
    # Clean non-overfit rule: zt_cnt_20d >= 3, amt_yi >= 12.0, prev_min_ret_3d <= -0.06, ~prev_is_zt & is_zt, dist_ma20 in [0, 0.40], next_open_pct in [-0.06, +0.055]
    # Also test without -0.06 floor ([-0.10, +0.055]) and amt>=15yi to show clean robustness!
    b_mask_12 = cand["is_10cm"] & (cand["zt_cnt_20d"] >= 3) & (cand["amt_yi"] >= 12.0) & (cand["prev_min_ret_3d"] <= -0.06) & (~cand["prev_is_zt"]) & (cand["is_zt"]) & (cand["dist_ma20"].between(0.0, 0.40)) & (cand["next_open_pct"].between(-0.06, 0.055))
    b_mask_15_fullgap = cand["is_10cm"] & (cand["zt_cnt_20d"] >= 3) & (cand["amt_yi"] >= 15.0) & (cand["prev_ret_1d"] <= -0.06) & (~cand["prev_is_zt"]) & (cand["is_zt"]) & (cand["dist_ma20"].between(0.0, 0.40)) & (cand["next_open_pct"] <= 0.055)
    b_mask_15_guard = cand["is_10cm"] & (cand["zt_cnt_20d"] >= 3) & (cand["amt_yi"] >= 15.0) & (cand["prev_ret_1d"] <= -0.06) & (~cand["prev_is_zt"]) & (cand["is_zt"]) & (cand["dist_ma20"].between(0.0, 0.40)) & (cand["next_open_pct"].between(-0.06, 0.055))

    # Strategy C: 20cm Mid/Large Trend MA20-Pullback Re-Acceleration
    # Note: max_ret20_20d >= 0.25 OR max_ret10_20d >= 0.22 (captures both 华丰科技/盛合晶微 and 中际旭创 followers!)
    c_mask = (
        cand["is_20cm"]
        & (cand["float_mv_yi"] >= 60.0)
        & (cand["amt_yi"] >= 15.0)
        & ((cand["max_ret20_20d"] >= 0.25) | (cand["max_ret10_20d"] >= 0.22))
        & (cand["prev_dist_ma20"].between(-0.05, 0.20))
        & (cand["ret_1d"] >= 0.10)
        & (cand["amt_ratio20"] >= 1.5)
        & (cand["dist_ma20"].between(0.03, 0.35))
        & (cand["next_open_pct"].between(-0.06, 0.05))
    )

    df_b12 = materialize(cand[b_mask_12], max_hold=4)
    df_b15_full = materialize(cand[b_mask_15_fullgap], max_hold=4)
    df_b15_guard = materialize(cand[b_mask_15_guard], max_hold=4)
    df_c = materialize(cand[c_mask], max_hold=5)
    conn_c.close()
    return df_b12, df_b15_full, df_b15_guard, df_c


def main():
    idx_maps = load_indices()
    hs300 = idx_maps["sh000300"]
    severe_resets = load_severe_resets()
    zd_intervals = load_zdjk_intervals()
    df = pd.read_parquet(f"{OUT}/a_daily_202509_202612_enriched.parquet")
    st_u = set(json.load(open(f"{BASE}/data/st_universe.json"))["codes"])
    name_map = {}
    conn_c = sqlite3.connect(f"file:{BASE}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    for c6, nm in conn_c.execute("SELECT sec_code, sec_name FROM notices WHERE pub_datetime_cst >= '2026-01-01' GROUP BY sec_code HAVING MAX(pub_datetime_cst)"):
        if c6 and nm:
            name_map[str(c6).zfill(6)] = nm
    conn_c.close()
    conn_z = sqlite3.connect(f"file:{BASE}/data/zt_micro_tape_5y_pit.db?mode=ro", uri=True)
    for c6, nm in conn_z.execute("SELECT sec_code, sec_name FROM zt_micro_tape WHERE trade_date >= '2025-10-01' GROUP BY sec_code HAVING MAX(trade_date)"):
        if c6 and nm:
            name_map[str(c6).zfill(6)] = nm
    conn_z.close()

    all_dates = sorted(df["date_str"].unique())
    date_pos = {d: i for i, d in enumerate(all_dates)}
    g_map = {tk: g.sort_values("date_str").reset_index(drop=True) for tk, g in df.groupby("ticker")}

    # === 1. STRATEGY A (5-BOARD) ===
    tr_a = build_strategy_a_trades(df, g_map, idx_maps, all_dates, date_pos, severe_resets, zd_intervals, name_map, st_u)
    tr_a.to_csv(f"{OUT}/strategy_a_5b_trades_2026.csv", index=False)

    print("=== STRATEGY A: 5-BOARD FULL BREAKDOWN (with severe_his resets + dt_defer) ===")
    for label, sub in [
        ("2026-01..06 All", tr_a[tr_a["entry_date"] < "2026-07-01"]),
        ("2026-07..12 All", tr_a[tr_a["entry_date"] >= "2026-07-01"]),
        ("2026-07..12 SH",  tr_a[(tr_a["entry_date"] >= "2026-07-01") & (tr_a["mkt"] == "SH")]),
        ("2026-07..12 SZ",  tr_a[(tr_a["entry_date"] >= "2026-07-01") & (tr_a["mkt"] == "SZ")]),
        ("2026-07..12 RegShield_All (reg_any==0)", tr_a[(tr_a["entry_date"] >= "2026-07-01") & (tr_a["reg_any_flag"] == 0)]),
        ("2026-10..12 All", tr_a[tr_a["entry_date"] >= "2026-10-01"]),
        ("2026-10..12 SH",  tr_a[(tr_a["entry_date"] >= "2026-10-01") & (tr_a["mkt"] == "SH")]),
        ("2026-10..12 SZ",  tr_a[(tr_a["entry_date"] >= "2026-10-01") & (tr_a["mkt"] == "SZ")]),
        ("2026-10..12 RegShield_All (reg_any==0)", tr_a[(tr_a["entry_date"] >= "2026-10-01") & (tr_a["reg_any_flag"] == 0)]),
    ]:
        print(f"  {label:38s}:", simulate_single_slot_and_ew(sub, hs300))

    # Dynamic PIT SH/SZ Eco-Switch for Strategy A across ALL 2026 (01..12) and 07..12!
    # Rule (100% causal PIT <= entry_date 09:25):
    #   1. Market 5-board temperature ON: at least 2 completed/started >=5B episodes in past 20 trading days (prevents trading isolated 5B in dead Jan-Jun? Wait: Jan had 11 episodes! Better: rolling 6-trade ALL-5B win rate >= 50% OR after any 2 wins? Wait: let's test BOTH!)
    #   2. Individual Reg Shield: reg_any_flag == 0 (no >=2 risk notices in 10d, no halt, no exchange reg letter, no zdjk)
    #   3. Exchange-specific SH/SZ Eco-Switch: for mkt in (SH, SZ), look at completed trades of that mkt with exit_date < entry_date:
    #      If last 3 completed trades in that mkt had >=2 losses OR rolling 3-trade mean < 0%, OR past 15d that mkt's >=5B episodes had >=50% hitting exchange letter/halt/2+risk, switch that mkt OFF (cool down until 15 trading days pass with reg_rate < 30% OR a paper-trade win >= +5% proves recovery)!
    def run_a_switch(sub_a):
        sub_a = sub_a.sort_values("entry_date").reset_index(drop=True)
        # Track per-market state causally
        hist = {"SH": [], "SZ": []}  # list of (exit_date, net030, reg_any_flag)
        sh_off_until_idx = -1
        sz_off_until_idx = -1
        kept = []
        skipped = []
        for _, r in sub_a.iterrows():
            ed = r["entry_date"]
            ed_i = date_pos[ed]
            mkt = r["mkt"]
            # Check settled trades strictly before ed
            settled_mkt = [x for x in hist[mkt] if x[0] < ed]
            settled_all = [x for x in (hist["SH"] + hist["SZ"]) if x[0] < ed]

            # Market-wide 5B eco check (rolling last 5 settled trades across both markets)
            all_off = False
            if len(settled_all) >= 5:
                last5 = settled_all[-5:]
                if sum(1 for x in last5 if x[1] > 0) < 3 and np.mean([x[1] for x in last5]) < 0:
                    all_off = True

            # Exchange-specific check (SH vs SZ):
            # Trigger OFF if (last 2 settled in mkt both < 0) OR (last 3 in mkt have >=2 losses and mean < 0) OR (last 3 episodes in mkt had >=2 with reg_any_flag==1)
            mkt_off = False
            if len(settled_mkt) >= 2 and settled_mkt[-1][1] < 0 and settled_mkt[-2][1] < 0:
                mkt_off = True
            if len(settled_mkt) >= 3:
                l3 = settled_mkt[-3:]
                if sum(1 for x in l3 if x[1] > 0) <= 1 and np.mean([x[1] for x in l3]) < 0:
                    mkt_off = True
                if sum(x[2] for x in l3) >= 2:
                    mkt_off = True

            # Also stock-level reg shield
            stock_blocked = (r["reg_any_flag"] == 1)

            if r["exit_date"] is not None and pd.notna(r["net030_pct"]):
                hist[mkt].append((r["exit_date"], float(r["net030_pct"]), int(r["reg_any_flag"])))

            if all_off or mkt_off or stock_blocked:
                skipped.append((ed, r["code"], r["name"], mkt, r["net030_pct"], all_off, mkt_off, stock_blocked))
            else:
                kept.append(r)
        return pd.DataFrame(kept), skipped

    a_on_full, a_off_full = run_a_switch(tr_a)
    print("\n=== STRATEGY A: FULL 2026 (01..12) NO-SWITCH vs CAUSAL ECO-SWITCH ===")
    print("  2026 Full NO-SWITCH:", simulate_single_slot_and_ew(tr_a, hs300))
    print("  2026 Full WITH-SWITCH:", simulate_single_slot_and_ew(a_on_full, hs300))
    print("  2026-07..12 WITH-SWITCH:", simulate_single_slot_and_ew(a_on_full[a_on_full["entry_date"] >= "2026-07-01"], hs300))
    print("  2026-10..12 WITH-SWITCH:", simulate_single_slot_and_ew(a_on_full[a_on_full["entry_date"] >= "2026-10-01"], hs300))
    print("  Skipped trades in 2026-07..12:", [x for x in a_off_full if x[0] >= "2026-07-01"])

    # === 2. STRATEGY B & C ===
    df_b12, df_b15_full, df_b15_guard, df_c = build_strategy_b_and_c(df, g_map, hs300, all_dates, date_pos, zd_intervals, name_map, st_u)
    df_b12.to_csv(f"{OUT}/strategy_b12_trades_2026.csv", index=False)
    df_b15_guard.to_csv(f"{OUT}/strategy_b15_trades_2026.csv", index=False)
    df_c.to_csv(f"{OUT}/strategy_c_trades_2026.csv", index=False)

    print("\n=== STRATEGY B: MONSTER ANTI-NUCLEAR RE-IGNITION (FIXED Day4 vs MA5_TRAIL) ===")
    for nm, bdf in [("B_amt12_gap[-6,+5.5]", df_b12), ("B_amt15_fullgap[<=+5.5]", df_b15_full), ("B_amt15_gap[-6,+5.5]", df_b15_guard)]:
        print(f"\n-- {nm} (Fixed Day4 Close) --")
        for ph, d0, d1 in [("2026-01..10 (OFF era)", "2026-01-01", "2026-10-31"), ("2026-10..12", "2026-10-01", "2026-12-02"), ("2026-11..12 (ON era)", "2026-11-01", "2026-12-02")]:
            print(f"  {ph:22s}:", simulate_single_slot_and_ew(bdf[(bdf["entry_date"] >= d0) & (bdf["entry_date"] <= d1)], hs300))
        bdf_ma5 = bdf.copy()
        bdf_ma5["net030_pct"] = bdf_ma5["ma5_ret"]
        bdf_ma5["exit_date"] = bdf_ma5["ma5_exit_date"]
        bdf_ma5["exit_reason"] = bdf_ma5["ma5_reason"]
        print(f"-- {nm} (MA5 Trail Exit) --")
        for ph, d0, d1 in [("2026-01..10 (OFF era)", "2026-01-01", "2026-10-31"), ("2026-11..12 (ON era)", "2026-11-01", "2026-12-02")]:
            print(f"  {ph:22s}:", simulate_single_slot_and_ew(bdf_ma5[(bdf_ma5["entry_date"] >= d0) & (bdf_ma5["entry_date"] <= d1)], hs300))

    print("\n=== STRATEGY C: 20cm TREND PULLBACK RE-ACCELERATION (FIXED Day5 vs MA5_TRAIL) ===")
    for ph, d0, d1 in [
        ("2026-01..03 (Q1)", "2026-01-01", "2026-03-31"),
        ("2026-04..06 (Ph1 中际)", "2026-04-01", "2026-06-30"),
        ("2026-07..10 (Ph2 OFF)", "2026-07-01", "2026-10-31"),
        ("2026-11..12 (Ph3 ON)", "2026-11-01", "2026-12-02"),
        ("2026-01..12 Full", "2026-01-01", "2026-12-02"),
    ]:
        print(f"  Fixed_D5 {ph:22s}:", simulate_single_slot_and_ew(df_c[(df_c["entry_date"] >= d0) & (df_c["entry_date"] <= d1)], hs300))
    df_c_ma5 = df_c.copy()
    df_c_ma5["net030_pct"] = df_c_ma5["ma5_ret"]
    df_c_ma5["exit_date"] = df_c_ma5["ma5_exit_date"]
    df_c_ma5["exit_reason"] = df_c_ma5["ma5_reason"]
    for ph, d0, d1 in [
        ("2026-01..03 (Q1)", "2026-01-01", "2026-03-31"),
        ("2026-04..06 (Ph1 中际)", "2026-04-01", "2026-06-30"),
        ("2026-07..10 (Ph2 OFF)", "2026-07-01", "2026-10-31"),
        ("2026-11..12 (Ph3 ON)", "2026-11-01", "2026-12-02"),
        ("2026-01..12 Full", "2026-01-01", "2026-12-02"),
    ]:
        print(f"  MA5_Trail {ph:21s}:", simulate_single_slot_and_ew(df_c_ma5[(df_c_ma5["entry_date"] >= d0) & (df_c_ma5["entry_date"] <= d1)], hs300))


if __name__ == "__main__":
    main()
