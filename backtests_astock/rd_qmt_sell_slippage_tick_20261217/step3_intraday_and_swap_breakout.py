#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 3: Intraday sell points (10:30/14:30/14:55 on 3s 5-level book + 13:45 on 1m),
OPEN_DIRECT two-leg swap optimization, and BREAKOUT conditional swap analysis."""
from __future__ import annotations

import math
import time
from pathlib import Path
import numpy as np
import pandas as pd

import step2_orderbook_sell_backtest as s2

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT = SIM / "backtests_astock/rd_qmt_sell_slippage_tick_20261217"


def round2(x: float) -> float:
    return s2.round2(x)


def run_intraday_window_3s(
    df3: pd.DataFrame,
    clean_meta: pd.DataFrame,
    win_name: str,
    t_start_hhmmss: int,
    t_end_hhmmss: int,
    trigger_mode: str,
    capital_yuan: float = 250_000.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate intraday sell execution on 3s 5-level book relative to trigger-tick bid1 & last."""
    sub = df3[(df3["hh"] >= t_start_hhmmss) & (df3["hh"] <= t_end_hhmmss)].copy()
    sub["sec"] = (sub["hh"] // 10000) * 3600 + ((sub["hh"] // 100) % 100) * 60 + (sub["hh"] % 100)
    start_sec = (t_start_hhmmss // 10000) * 3600 + ((t_start_hhmmss // 100) % 100) * 60 + (t_start_hhmmss % 100)

    meta_map = {
        (r.c6, r.trade_date): r
        for r in clean_meta.itertuples(index=False)
    }

    sub = sub.sort_values("hhmmss_ms")
    grouped = {k: g for k, g in sub.groupby(["c6", "trade_date"], sort=False)}

    # Build lightweight books anchored at start_sec
    strat_defs = {
        "B_cage_12s": [("cage", 12)],
        "S_bid1_3s_b5_c": [("bid1", 3), ("bid5", 3), ("cage", 12)],
        "S_bid1_6s_b5_c": [("bid1", 6), ("bid5", 3), ("cage", 12)],
        "S_bid1_3s_b2_c": [("bid1", 3), ("bid2", 3), ("cage", 12)],
        "S_bid2_3s_c": [("bid2", 3), ("cage", 12)],
        "S_ask1_3s_b1_b5_c": [("ask1", 3), ("bid1", 3), ("bid5", 3), ("cage", 12)],
    }

    recs = []
    for key, grp in grouped.items():
        mr = meta_map.get(key)
        if mr is None or len(grp) < 3:
            continue
        first = grp.iloc[0]
        last0 = float(first["last"])
        bid1_0 = float(first["bid1"])
        askv1_0 = float(first["askv1"])
        high0 = float(first["high"])
        vol0 = float(first["volume"])
        amt0 = float(first["amount"])
        vwap0 = (amt0 / (vol0 * 100.0)) if (vol0 > 0 and amt0 > 0) else last0
        is_zt0 = (last0 >= mr.zt_px - 0.005) and (bid1_0 >= mr.zt_px - 0.005) and (askv1_0 <= 0.0)
        is_dt0 = s2._is_sealed_dt(bid1_0, float(first["bidv1"]), last0, float(mr.dt_px))
        if is_zt0 or is_dt0 or last0 <= 0.0:
            continue

        # Check trigger subset
        trig = False
        if trigger_mode == "all_non_zt":
            trig = True
        elif trigger_mode == "1030_vwap":
            trig = (last0 < vwap0 - 1e-6)
        elif trigger_mode == "1430_zhaban":
            trig = (high0 >= mr.zt_px - 0.005) and (not is_zt0)
        elif trigger_mode == "1455_weak":
            trig = (last0 <= mr.pre_close * 0.985) or (last0 < mr.open)

        # Build StockDayBook-compatible object using sec from start_sec
        grp2 = grp.copy()
        grp2["sec"] = grp2["sec"] - start_sec
        # Re-use open_px slot as last0 so slip_bps is vs trigger-time last0!
        # Also record slip vs bid1_0 separately.
        mr_proxy = type("MR", (), {
            "c6": mr.c6, "trade_date": mr.trade_date, "is_20cm": mr.is_20cm,
            "pre_close": mr.pre_close, "open": last0, "dt_px": mr.dt_px, "zt_px": mr.zt_px,
            "open_pct": mr.open_pct, "open_bucket": mr.open_bucket, "strat_group": mr.strat_group,
            "prev_amt_yi": mr.prev_amt_yi, "prev_streak": mr.prev_streak,
            "is_open_zt": False, "is_open_dt": False,
        })()
        last_row = grp.iloc[-1]
        tail_locked = s2._is_sealed_dt(float(last_row["bid1"]), float(last_row["bidv1"]), float(last_row["last"]), float(mr.dt_px))
        bk = s2.StockDayBook(mr_proxy, None, grp2, tail_locked, float(last_row["last"]))
        ref_b1 = bid1_0 if bid1_0 > 0.0 else last0

        min_sh = 200 if bk.is_star else 100
        shares = max(min_sh, int(capital_yuan / last0 / 100.0) * 100)
        tot_lots = shares / 100.0
        end_window_sec = int(bk.sec[-1])

        for s_name, steps in strat_defs.items():
            res = s2.simulate_slice(bk, tot_lots, start_sec=0, steps=steps, is_prebury=False, latency_ticks=0)
            avg_px = res["filled_amt"] / (res["filled_lots"] * 100.0)
            slip_vs_last_bps = (avg_px / last0 - 1.0) * 10000.0
            slip_vs_bid1_bps = (avg_px / ref_b1 - 1.0) * 10000.0
            fsec = float(res["fill_sec"]) if np.isfinite(res["fill_sec"]) else float(end_window_sec)
            spill_1457 = (win_name == "1455_tail" and fsec >= 110.0)  # >= 14:56:50
            recs.append({
                "window": win_name, "trigger_mode": trigger_mode, "trig": trig,
                "strategy": s_name, "c6": mr.c6, "trade_date": mr.trade_date,
                "slip_vs_last_bps": slip_vs_last_bps,
                "slip_vs_bid1_bps": slip_vs_bid1_bps,
                "fill_sec": fsec,
                "dt_locked": int(res["dt_locked"]),
                "cage57": int(res["cage57"] > 0),
                "spill_1457": int(spill_1457),
                "full_in_win": int((not res["dt_locked"]) and (fsec < end_window_sec - 3)),
            })

    df_out = pd.DataFrame(recs)

    def _agg_intra(sub_df: pd.DataFrame, subset_tag: str) -> pd.DataFrame:
        def fn(g):
            sl = g["slip_vs_last_bps"].to_numpy()
            sb = g["slip_vs_bid1_bps"].to_numpy()
            return pd.Series({
                "subset": subset_tag,
                "n": int(len(g)),
                "vs_last_mean_bps": round(float(np.mean(sl)), 1),
                "vs_last_med_bps": round(float(np.median(sl)), 1),
                "vs_last_p5_bps": round(float(np.percentile(sl, 5)), 1),
                "vs_bid1_mean_bps": round(float(np.mean(sb)), 1),
                "vs_bid1_med_bps": round(float(np.median(sb)), 1),
                "full_fill_pct": round(float(g["full_in_win"].mean() * 100.0), 2),
                "dt_lock_pct": round(float(g["dt_locked"].mean() * 100.0), 2),
                "spill_1457_pct": round(float(g["spill_1457"].mean() * 100.0), 2),
                "fill_med_s": round(float(np.median(g["fill_sec"])), 1),
                "fill_p90_s": round(float(np.percentile(g["fill_sec"], 90)), 1),
            })
        return sub_df.groupby(["window", "strategy"], sort=False).apply(fn, include_groups=False).reset_index()

    s1 = _agg_intra(df_out, "all_non_zt")
    s2_trig = _agg_intra(df_out[df_out["trig"]], f"triggered_{trigger_mode}")
    return pd.concat([s1, s2_trig], ignore_index=True), df_out


def run_1345_1m_check(clean_meta: pd.DataFrame) -> pd.DataFrame:
    """Measure 13:45 1-minute drift (13:45 close -> 13:46 -> 13:47) on qmt_daily_1m_archive.parquet."""
    m1 = pd.read_parquet(
        SIM / "data/qmt_daily_1m_archive.parquet",
        columns=["c6", "trade_date", "hhmm", "open", "high", "low", "close", "volume", "amount"],
    )
    sub = m1[m1["hhmm"].isin([1345, 1346, 1347, 1350])].copy()
    piv = sub.pivot(index=["c6", "trade_date"], columns="hhmm", values="close").reset_index()
    m = clean_meta.merge(piv, on=["c6", "trade_date"], how="inner")
    m = m[m[1345].notna() & m[1346].notna() & m[1347].notna()].copy()
    # Non-ZT and non-DT at 13:45
    m = m[(m[1345] < m["zt_px"] - 0.005) & (m[1345] > m["dt_px"] + 0.005)].copy()
    rows = []
    for tag, cond in [
        ("1345_all_non_zt", np.ones(len(m), dtype=bool)),
        ("1345_guard_high_>=+4%", m[1345] >= m["pre_close"] * 1.04),
        ("1345_weak_below_pre", m[1345] < m["pre_close"]),
    ]:
        g = m[cond]
        d1 = (g[1346] / g[1345] - 1.0) * 10000.0
        d2 = (g[1347] / g[1345] - 1.0) * 10000.0
        d5 = (g[1350] / g[1345] - 1.0) * 10000.0
        rows.append({
            "subset": tag, "n": int(len(g)),
            "m1_1346_mean_bps": round(float(d1.mean()), 1),
            "m1_1346_med_bps": round(float(d1.median()), 1),
            "m1_1346_p10_bps": round(float(d1.quantile(0.10)), 1),
            "m1_1347_mean_bps": round(float(d2.mean()), 1),
            "m1_1350_mean_bps": round(float(d5.mean()), 1),
        })
    return pd.DataFrame(rows)


def run_open_direct_two_leg_swap(books_nonlock: list[s2.StockDayBook]) -> pd.DataFrame:
    """Pair S6-profile buy targets (OPEN_DIRECT) with sell stocks on the same day,
    measuring Net Two-Leg Gain with BUY_SWAP_INCREMENTAL=True."""
    # Group books by trade_date
    by_dt: dict[str, list[s2.StockDayBook]] = {}
    for bk in books_nonlock:
        by_dt.setdefault(bk.trade_date, []).append(bk)

    # Buy candidates: prev_streak >= 1 (10cm ZT next-day or 20cm active)
    # Sell candidates: any non_locked book (and specifically prev_streak >= 1)
    buy_cands_by_dt = {
        dt: [b for b in lst if b.prev_streak >= 1]
        for dt, lst in by_dt.items()
    }

    # Pre-simulate sell release curve (cash_pct_by_tick, slip_bps) for key sell strategies
    sell_strats = [
        ("B0_pre988", {"is_prebury": True, "pre_mult": 0.988, "start_sec": 0, "steps": [("open_0.988", 12), ("cage", 12)]}),
        ("T0_093000_b1step", {"start_sec": 0, "steps": [("bid1", 3), ("bid2", 3), ("bid5", 3), ("cage", 12)]}),
        ("T1_093003_b1step", {"start_sec": 3, "steps": [("bid1", 3), ("bid2", 3), ("bid5", 3), ("cage", 12)]}),
        ("T2_093006_b1step", {"start_sec": 6, "steps": [("bid1", 3), ("bid2", 3), ("bid5", 3), ("cage", 12)]}),
        ("L_03_b1_6s_b2_c", {"start_sec": 3, "steps": [("bid1", 6), ("bid2", 3), ("cage", 12)]}),
        ("L_06_a1_6s_b1_b5_c", {"start_sec": 6, "steps": [("ask1", 6), ("bid1", 6), ("bid5", 3), ("cage", 12)]}),
        ("P_pre997_c3", {"is_prebury": True, "pre_mult": 0.997, "start_sec": 0, "steps": [("open_0.997", 3), ("bid1", 3), ("bid2", 3), ("cage", 12)]}),
    ]

    # Precompute buy price at sec t (cage buy ask1*1.018 capped at zt_px, checking max_chase +3.5%)
    def eval_buy_at_sec(b_bk: s2.StockDayBook, target_sec: int, cap_yuan: float) -> tuple[float, bool, bool]:
        pos = int(np.searchsorted(b_bk.sec, target_sec, side="left"))
        if pos >= len(b_bk.sec):
            pos = len(b_bk.sec) - 1
        a_row = b_bk.ask[pos]
        av_row = b_bk.askv[pos]
        b_row = b_bk.bid[pos]
        last = b_bk.last[pos]
        # Sealed ZT?
        if last >= b_bk.zt_px - 0.005 and b_row[0] >= b_bk.zt_px - 0.005 and av_row[0] <= 0.0:
            return np.nan, True, False
        max_ok = round2(b_bk.open_px * 1.035)
        a1 = a_row[0] if a_row[0] > 0 else last
        if a1 > max_ok + 0.005:
            return np.nan, False, True  # chased over +3.5% cap -> miss
        # Match marketable ask1..ask5 up to min(max_ok, ask1*1.018)
        lim = min(b_bk.zt_px, max_ok, round2(max(a1 * 1.018, a1 + 0.08)))
        rem_lots = max(1.0, math.floor(cap_yuan / max(a1, 0.01) / 100.0))
        got_lots = 0.0
        got_amt = 0.0
        for m in range(5):
            ap = a_row[m]
            av = av_row[m]
            if ap <= 0.0 or av <= 0.0 or ap > lim + 1e-9:
                break
            tk = min(rem_lots, av)
            got_lots += tk
            got_amt += tk * 100.0 * ap
            rem_lots -= tk
            if rem_lots <= 1e-9:
                break
        if got_lots > 0 and rem_lots <= 1e-9:
            avg_b = got_amt / (got_lots * 100.0)
            return (avg_b / b_bk.open_px - 1.0) * 10000.0, False, False
        # Otherwise check next tick for remaining
        if pos + 1 < len(b_bk.sec):
            a2 = b_bk.ask[pos + 1, 0] or b_bk.last[pos + 1]
            if a2 > 0 and a2 <= max_ok + 0.005 and not (b_bk.last[pos + 1] >= b_bk.zt_px - 0.005 and b_bk.askv[pos + 1, 0] <= 0.0):
                got_amt += rem_lots * 100.0 * a2
                got_lots += rem_lots
                avg_b = got_amt / (got_lots * 100.0)
                return (avg_b / b_bk.open_px - 1.0) * 10000.0, False, False
        return np.nan, False, True

    # Run paired swaps: sample up to 10 buy candidates per sell stock on the same day (deterministic stride)
    # Include 3s broker cash-settlement callback lag sensitivity (0s vs 3s lag after sell fill)
    rows = []
    for cb_lag in [0, 3]:
        for s_name, cfg in sell_strats:
            sell_slips = []
            buy_slips = []
            net_twos = []
            zt_misses = []
            cap_misses = []
            fill_secs = []
            for dt, sell_list in by_dt.items():
                buys = buy_cands_by_dt.get(dt, [])
                if not buys:
                    continue
                for idx_s, sbk in enumerate(sell_list):
                    sr = s2.simulate_strategy(sbk, 250_000.0, cfg, latency_ticks=0)
                    # Pair with 3 same-day buy candidates (distinct codes)
                    nb = len(buys)
                    for j in range(3):
                        bbk = buys[(idx_s * 7 + j * 13) % nb]
                        if bbk.c6 == sbk.c6:
                            continue
                        b_sec = int(sr["fill_sec"]) + cb_lag
                        bslip, is_zt_m, is_cap_m = eval_buy_at_sec(bbk, b_sec, 250_000.0)
                        sell_slips.append(sr["slip_bps"])
                        fill_secs.append(sr["fill_sec"])
                        zt_misses.append(int(is_zt_m))
                        cap_misses.append(int(is_cap_m))
                        if np.isfinite(bslip):
                            buy_slips.append(bslip)
                            net_twos.append(sr["slip_bps"] - bslip)
            rows.append({
                "cb_lag_s": cb_lag,
                "sell_strategy": s_name,
                "n_pairs": len(sell_slips),
                "sell_slip_mean_bps": round(float(np.mean(sell_slips)), 1),
                "buy_slip_mean_bps": round(float(np.mean(buy_slips)), 1),
                "net_two_leg_bps": round(float(np.mean(net_twos)), 1),
                "buy_zt_miss_pct": round(float(np.mean(zt_misses) * 100.0), 2),
                "buy_over35_miss_pct": round(float(np.mean(cap_misses) * 100.0), 2),
                "sell_fill_med_s": round(float(np.median(fill_secs)), 1),
                "sell_fill_p90_s": round(float(np.percentile(fill_secs, 90)), 1),
            })

    df_swap = pd.DataFrame(rows)
    # Compute delta vs B0_pre988 per cb_lag
    out_parts = []
    for lag, g in df_swap.groupby("cb_lag_s"):
        b0 = g[g["sell_strategy"] == "B0_pre988"].iloc[0]
        g = g.copy()
        g["net_gain_vs_B0_bps"] = (g["net_two_leg_bps"] - b0["net_two_leg_bps"]).round(1)
        out_parts.append(g)
    res = pd.concat(out_parts, ignore_index=True)
    res.to_csv(OUT / "step3_open_direct_two_leg_swap.csv", index=False)
    return res


def run_breakout_conditional_swap(clean_meta: pd.DataFrame, df3: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify BREAKOUT swap options using 1m archive (full morning 09:30-11:30) + 3s ticks:
    1) How often BREAKOUT buys (s_1to2 style: trig = min(zt, max(open*1.012, pre_c*1.065)), cancel=11:30) actually trigger;
    2) Lead time from alpha*trig (0.985, 0.990, 0.995) to >= trig (in 3s ticks and 1m bars);
    3) Intraday price drift of old held yield stocks (open -> t_trig / 11:30 / 15:00) vs open-sell strategies."""
    m1 = pd.read_parquet(
        SIM / "data/qmt_daily_1m_archive.parquet",
        columns=["c6", "trade_date", "hhmm", "open", "high", "low", "close", "volume"],
    )
    m1 = m1.sort_values(["c6", "trade_date", "hhmm"])

    # Clean non-locked stock-days
    valid = clean_meta[(~clean_meta["is_open_zt"]) & (~clean_meta["is_open_dt"])].copy()
    valid_map = {(r.c6, r.trade_date): r for r in valid.itertuples(index=False)}

    # 1. Identify BREAKOUT buy candidates: 10cm_shouban (prev_streak==1) where open < zt and open < trig
    #    (non-Monday 1to2 breakout rule: trig = min(zt, round2(max(open*1.012, pre_c*1.065))))
    cands = valid[(~valid["is_20cm"]) & (valid["prev_streak"] == 1)].copy()
    buy_events = []
    # Index 1m by (c6, trade_date) for morning <= 1130
    m1_am = m1[m1["hhmm"] <= 1130].copy()
    m1_am_grp = {k: g for k, g in m1_am.groupby(["c6", "trade_date"], sort=False)}

    # Also build 3s morning lookup for lead-time check (09:30..09:45, 10:25..10:35)
    df3_am = df3[df3["hh"] <= 103505].sort_values("hhmmss_ms")
    df3_am_grp = {k: g for k, g in df3_am.groupby(["c6", "trade_date"], sort=False)}

    for r in cands.itertuples(index=False):
        trig = min(float(r.zt_px), round2(max(float(r.open) * 1.012, float(r.pre_close) * 1.065)))
        if float(r.open) >= trig - 1e-6:
            continue
        g1m = m1_am_grp.get((r.c6, r.trade_date))
        if g1m is None or len(g1m) == 0:
            continue
        g1m_cont = g1m[g1m["hhmm"] >= 931]
        hi = g1m_cont["high"].to_numpy()
        cl = g1m_cont["close"].to_numpy()
        hh = g1m_cont["hhmm"].to_numpy()
        hit_idx = np.where(hi >= trig - 1e-6)[0]
        triggered = len(hit_idx) > 0
        trig_hhmm = int(hh[hit_idx[0]]) if triggered else 0
        trig_close = float(cl[hit_idx[0]]) if triggered else np.nan
        # Lead time in 3s ticks if triggered within 09:31-09:45 or 10:25-10:35
        lead_info = {}
        g3 = df3_am_grp.get((r.c6, r.trade_date))
        if g3 is not None and len(g3) > 0:
            g3c = g3[g3["hh"] >= 93000]
            l3 = g3c["last"].to_numpy()
            sec3 = ((g3c["hh"].to_numpy() // 10000) * 3600 + ((g3c["hh"].to_numpy() // 100) % 100) * 60 + (g3c["hh"].to_numpy() % 100))
            hit3 = np.where(l3 >= trig - 1e-6)[0]
            if len(hit3) > 0:
                t_trig3 = int(sec3[hit3[0]])
                for alpha in [0.985, 0.990, 0.995]:
                    ha = np.where(l3 >= trig * alpha - 1e-6)[0]
                    if len(ha) > 0:
                        lead_info[f"lead_{alpha:.3f}_s"] = int(t_trig3 - sec3[ha[0]])
        # Check false alarm at alpha*trig (hit alpha*trig before 11:30 but never hit trig!)
        fa_985 = bool(np.any(hi >= trig * 0.985 - 1e-6) and not triggered)
        fa_990 = bool(np.any(hi >= trig * 0.990 - 1e-6) and not triggered)
        fa_995 = bool(np.any(hi >= trig * 0.995 - 1e-6) and not triggered)
        buy_events.append({
            "c6": r.c6, "trade_date": r.trade_date, "open": float(r.open), "trig": trig,
            "triggered": triggered, "trig_hhmm": trig_hhmm,
            "trig_min_close_vs_trig_bps": ((trig_close / trig - 1.0) * 10000.0) if triggered else np.nan,
            "fa_985": fa_985, "fa_990": fa_990, "fa_995": fa_995,
            **lead_info,
        })
    bdf = pd.DataFrame(buy_events)

    # 2. Check intraday drift of OLD YIELD STOCKS from open -> 09:31 / 09:35 / 09:45 / 10:00 / 10:30 / 11:30 / 15:00
    m1_pts = m1[m1["hhmm"].isin([931, 935, 945, 1000, 1030, 1130])]
    piv_m1 = m1_pts.pivot(index=["c6", "trade_date"], columns="hhmm", values="close").reset_index()
    m1_1500 = pd.read_parquet(SIM / "data/qmt_daily_1m_archive.parquet", columns=["c6", "trade_date", "hhmm", "close"])
    m1_1500 = m1_1500[m1_1500["hhmm"] == 1500].rename(columns={"close": "c_1500"})
    old_df = valid.merge(piv_m1, on=["c6", "trade_date"], how="inner").merge(m1_1500[["c6", "trade_date", "c_1500"]], on=["c6", "trade_date"], how="left")

    # Group old stocks: All Clean, S6_ZT_NextDay (prev_streak>=1), 10cm_lianban, 20cm_prev_zt, Flat/Red Open, Weak Low Open
    drift_rows = []
    for grp_name, cond in [
        ("ALL_CLEAN", np.ones(len(old_df), dtype=bool)),
        ("S6_ZT_NEXTDAY", old_df["prev_streak"] >= 1),
        ("10cm_lianban", old_df["strat_group"] == "10cm_lianban"),
        ("10cm_shouban", old_df["strat_group"] == "10cm_shouban"),
        ("20cm_all", old_df["strat_group"] == "20cm_all"),
        ("ZT_nextday_flat_red_open>=-1%", (old_df["prev_streak"] >= 1) & (old_df["open_pct"] >= -1.0)),
        ("ZT_nextday_weak_low_open<-1%", (old_df["prev_streak"] >= 1) & (old_df["open_pct"] < -1.0)),
    ]:
        g = old_df[cond]
        row = {"group": grp_name, "n": int(len(g))}
        for col, tag in [(931, "0931"), (935, "0935"), (945, "0945"), (1000, "1000"), (1030, "1030"), (1130, "1130"), ("c_1500", "1500")]:
            vals = (g[col] / g["open"] - 1.0) * 10000.0
            vals = vals.dropna()
            row[f"{tag}_mean_bps"] = round(float(vals.mean()), 1)
            row[f"{tag}_med_bps"] = round(float(vals.median()), 1)
            row[f"{tag}_p10_bps"] = round(float(vals.quantile(0.10)), 1)
        drift_rows.append(row)
    drift_df = pd.DataFrame(drift_rows)

    # 3. Direct Strategy Comparison for BREAKOUT Swap on S6_ZT_NEXTDAY + ALL_CLEAN
    #    Load Step 2 trade-level 25w open backtest results for M1 (B0_pre988), M2 (L_06_a1_6s_b1_b5_c), M3 (TWAP_10_60_3x)
    s2_tr = pd.read_parquet(OUT / "step2_open_25w_trades.parquet")
    s2_sub = s2_tr[s2_tr["strategy"].isin(["B0_pre988", "T2_093006_b1step", "L_06_a1_6s_b1_b5_c", "TWAP_10_60_3x"])].copy()

    # Build M4 conditional linked sell using actual same-day BREAKOUT buy trigger rate & trigger time!
    # Also compute exact 3s lead-time summary
    trig_rate = float(bdf["triggered"].mean() * 100.0)
    fa985_rate = float(bdf[bdf["triggered"] | bdf["fa_985"]]["fa_985"].mean() * 100.0) if (bdf["triggered"] | bdf["fa_985"]).any() else 0.0
    fa990_rate = float(bdf[bdf["triggered"] | bdf["fa_990"]]["fa_990"].mean() * 100.0) if (bdf["triggered"] | bdf["fa_990"]).any() else 0.0
    fa995_rate = float(bdf[bdf["triggered"] | bdf["fa_995"]]["fa_995"].mean() * 100.0) if (bdf["triggered"] | bdf["fa_995"]).any() else 0.0

    # Summary of BREAKOUT buy triggers & lead times
    lead_summary = {
        "n_breakout_cands": int(len(bdf)),
        "trig_by_1130_pct": round(trig_rate, 2),
        "untrig_pct": round(100.0 - trig_rate, 2),
        "fa_given_hit_985_pct": round(fa985_rate, 2),
        "fa_given_hit_990_pct": round(fa990_rate, 2),
        "fa_given_hit_995_pct": round(fa995_rate, 2),
    }
    for col in ["lead_0.985_s", "lead_0.990_s", "lead_0.995_s"]:
        if col in bdf.columns:
            v = bdf[col].dropna()
            lead_summary[f"{col}_n"] = int(len(v))
            lead_summary[f"{col}_med"] = round(float(v.median()), 1) if len(v) else None
            lead_summary[f"{col}_p25"] = round(float(v.quantile(0.25)), 1) if len(v) else None
            lead_summary[f"{col}_ge6s_pct"] = round(float((v >= 6).mean() * 100.0), 1) if len(v) else None
            lead_summary[f"{col}_ge9s_pct"] = round(float((v >= 9).mean() * 100.0), 1) if len(v) else None

    # Pair old S6_ZT_NEXTDAY stocks with same-day BREAKOUT buy candidates to evaluate M4_wait_trig_or_hold
    bdf_by_dt = {dt: g for dt, g in bdf.groupby("trade_date")}
    m1_full_map = {
        (r.c6, r.trade_date): g
        for (r_k, g) in [ (k, grp.set_index("hhmm")["close"].to_dict()) for k, grp in m1.groupby(["c6", "trade_date"], sort=False) ]
        for r in [type("R", (), {"c6": r_k[0], "trade_date": r_k[1]})()]
    }

    # Evaluate M4 on old_df[prev_streak >= 1] paired with same-day bdf
    # When buy triggers at trig_hhmm -> old sells at m1_close(trig_hhmm) - 10 bps execution spread (conservative)
    # When buy NEVER triggers by 11:30 -> two counterfactual baselines:
    #   (a) keep until 15:00 close (not white-sold!) vs (b) sell at 11:30 cancel
    m4_records = []
    old_zt = old_df[old_df["prev_streak"] >= 1]
    for r in old_zt.itertuples(index=False):
        bg = bdf_by_dt.get(r.trade_date)
        px_map = m1_full_map.get((r.c6, r.trade_date), {})
        if bg is None or len(bg) == 0 or not px_map:
            continue
        # pair with up to 5 deterministic buy cands on same day
        nb = len(bg)
        for j in range(min(5, nb)):
            br = bg.iloc[(hash(r.c6) + j) % nb]
            if br["c6"] == r.c6:
                continue
            if br["triggered"]:
                th = int(br["trig_hhmm"])
                spx = px_map.get(th, r.open)
                slip_if_trig = (spx / float(r.open) - 1.0) * 10000.0 - 10.0  # -10bps market spread
                ret_vs_open_1500 = slip_if_trig
                ret_vs_open_1130 = slip_if_trig
            else:
                spx_1500 = float(r.c_1500) if np.isfinite(r.c_1500) else float(r.open)
                spx_1130 = float(px_map.get(1130, r.open))
                ret_vs_open_1500 = (spx_1500 / float(r.open) - 1.0) * 10000.0
                ret_vs_open_1130 = (spx_1130 / float(r.open) - 1.0) * 10000.0 - 10.0
            m4_records.append({
                "open_pct": r.open_pct,
                "triggered": bool(br["triggered"]),
                "ret_hold1500_bps": ret_vs_open_1500,
                "ret_sell1130_bps": ret_vs_open_1130,
            })
    m4_df = pd.DataFrame(m4_records)

    print("=== BREAKOUT TRIGGER & LEAD TIME SUMMARY ===")
    print(lead_summary)
    print("\n=== OLD HELD STOCK INTRADAY DRIFT (bps vs OPEN) ===")
    print(drift_df.to_string(index=False))
    if len(m4_df):
        print("\n=== M4 CONDITIONAL WAIT-FOR-TRIGGER ON S6_ZT_NEXTDAY (n_pairs=", len(m4_df), ") ===")
        for tag, sub in [
            ("ALL_ZT_NEXTDAY", m4_df),
            ("FLAT_RED_OPEN>=-1%", m4_df[m4_df["open_pct"] >= -1.0]),
            ("WEAK_LOW_OPEN<-1%", m4_df[m4_df["open_pct"] < -1.0]),
        ]:
            print(
                f"  {tag} (n={len(sub)}): trig_pct={sub['triggered'].mean()*100:.1f}% | "
                f"keep1500_mean={sub['ret_hold1500_bps'].mean():.1f}bps (med={sub['ret_hold1500_bps'].median():.1f}, p10={sub['ret_hold1500_bps'].quantile(0.1):.1f}) | "
                f"sell1130_mean={sub['ret_sell1130_bps'].mean():.1f}bps (med={sub['ret_sell1130_bps'].median():.1f}, p10={sub['ret_sell1130_bps'].quantile(0.1):.1f})"
            )

    drift_df.to_csv(OUT / "step3_breakout_old_stock_drift.csv", index=False)
    bdf.to_csv(OUT / "step3_breakout_buy_candidates.csv", index=False)
    return drift_df, pd.DataFrame([lead_summary])


def main() -> None:
    t0 = time.time()
    meta = pd.read_parquet(OUT / "stock_day_meta.parquet")
    clean_meta = meta[(meta["is_st"] == 0) & meta["pre_close"].notna()].copy()

    cols = [
        "c6", "trade_date", "last", "open", "high", "low", "volume", "amount",
        "ask1", "ask2", "ask3", "ask4", "ask5", "bid1", "bid2", "bid3", "bid4", "bid5",
        "askv1", "askv2", "askv3", "askv4", "askv5", "bidv1", "bidv2", "bidv3", "bidv4", "bidv5",
        "hhmmss_ms",
    ]
    df3 = pd.read_parquet(SIM / "data/qmt_daily_3s_ticks_archive.parquet", columns=cols)
    df3["hh"] = df3["hhmmss_ms"].str[:6].astype(int)
    clean_idx = pd.MultiIndex.from_frame(clean_meta[["c6", "trade_date"]])
    df3 = df3[pd.MultiIndex.from_frame(df3[["c6", "trade_date"]]).isin(clean_idx)].copy()

    # 1. Intraday windows on 3s 5-level book
    s1030, _ = run_intraday_window_3s(df3, clean_meta, "1030_vwap", 103000, 103500, "1030_vwap")
    s1430, _ = run_intraday_window_3s(df3, clean_meta, "1430_zhaban", 143000, 143500, "1430_zhaban")
    s1455, _ = run_intraday_window_3s(df3, clean_meta, "1455_tail", 145500, 145950, "1455_weak")
    intra_all = pd.concat([s1030, s1430, s1455], ignore_index=True)
    intra_all.to_csv(OUT / "step3_intraday_3s_summary.csv", index=False)

    print("=== INTRADAY 3s 5-LEVEL SELL SUMMARY (25W) ===")
    print(intra_all.to_string(index=False))

    # 2. 13:45 1m check
    d1345 = run_1345_1m_check(clean_meta)
    d1345.to_csv(OUT / "step3_intraday_1345_1m.csv", index=False)
    print("\n=== 13:45 1m DRIFT CHECK ===")
    print(d1345.to_string(index=False))

    # 3. OPEN_DIRECT Two-Leg Swap
    books_nonlock, _ = s2.load_books()
    swap_od = run_open_direct_two_leg_swap(books_nonlock)
    print("\n=== OPEN_DIRECT URGENT SWAP TWO-LEG (25W) ===")
    print(swap_od.to_string(index=False))

    # 4. BREAKOUT Conditional Swap
    run_breakout_conditional_swap(clean_meta, df3)
    print(f"\nDone Step 3 in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
