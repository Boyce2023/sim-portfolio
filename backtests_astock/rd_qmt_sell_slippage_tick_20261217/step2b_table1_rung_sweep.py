#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 2B: Table 1 exact sweep over open offsets (0.0% to -1.8%) and bid rungs (ask1/bid1/bid2/bid3/bid5)."""
from __future__ import annotations

import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd

import step2_orderbook_sell_backtest as s2

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT = SIM / "backtests_astock/rd_qmt_sell_slippage_tick_20261217"


def build_s6_overlap_keys() -> tuple[set[tuple[str, str]], set[tuple[str, str]], pd.DataFrame]:
    """Collect real S6 held/exit stock-days overlapping the 3s archive."""
    meta = pd.read_parquet(OUT / "stock_day_meta.parquet")
    pairs3 = set(zip(meta["c6"], meta["trade_date"]))

    with open(SIM / "backtests_astock/rd_duli_kayidong_transient_20261215/_cache/s6_ext_2026_1214.pkl", "rb") as f:
        s6 = pickle.load(f)
    cal_full = [str(d).replace("-", "") for d in s6["cal_full"]]
    d_idx = {d: i for i, d in enumerate(cal_full)}

    rows = []
    for nm in ["v3_ext", "v3_ext_yz2", "t2_abn", "t2_d4b"]:
        df = s6[nm]
        for _, r in df.iterrows():
            bd = str(r["buy_date"]).replace("-", "")
            ed = str(r["exit_date"]).replace("-", "")
            if ed < "20261130" and bd < "20261130":
                continue
            for c in str(r["code6"]).split("|"):
                if bd in d_idx and ed in d_idx:
                    for i in range(d_idx[bd] + 1, d_idx[ed] + 1):
                        dt = cal_full[i]
                        if (c, dt) in pairs3:
                            rows.append({
                                "c6": c, "trade_date": dt, "name": r["name"],
                                "strategy": r["strategy"], "is_exit_day": (dt == ed),
                                "exit_hhmm": str(r["exit_hhmm"]), "source": nm,
                            })
    # Add 603232 20261209 from step2_s6_collisions + live QMT 000030 20261214 & 002472 20261216
    extra = [
        {"c6": "603232", "trade_date": "20261209", "name": "格尔软件", "strategy": "s_duli_abn", "is_exit_day": True, "exit_hhmm": "925", "source": "s6_collisions"},
        {"c6": "000030", "trade_date": "20261214", "name": "富奥股份", "strategy": "live_1to2", "is_exit_day": True, "exit_hhmm": "1030", "source": "s4_live"},
        {"c6": "002472", "trade_date": "20261216", "name": "双环传动", "strategy": "live_manual", "is_exit_day": False, "exit_hhmm": "hold", "source": "s4_live"},
    ]
    for e in extra:
        if (e["c6"], e["trade_date"]) in pairs3:
            rows.append(e)

    df_s6 = pd.DataFrame(rows).drop_duplicates(subset=["c6", "trade_date"], keep="first")
    all_s6_keys = set(zip(df_s6["c6"], df_s6["trade_date"]))
    exit_s6_keys = set(zip(df_s6[df_s6["is_exit_day"]]["c6"], df_s6[df_s6["is_exit_day"]]["trade_date"]))
    df_s6.to_csv(OUT / "step2b_s6_overlap_stock_days.csv", index=False)
    return all_s6_keys, exit_s6_keys, df_s6


def eval_rung_single(
    book: s2.StockDayBook,
    capital_yuan: float,
    rung_type: str,
    param: float | str,
    start_sec: int,
    chase_wait_sec: int = 3,
    is_prebury: bool = False,
) -> dict:
    """
    Evaluate a single rung:
      - instant_full: 100% filled on the very first execution tick (t0 for prebury, start_sec tick for live)
      - no_chase_full: 100% filled before chase timeout (within chase_wait_sec)
      - forced_chase: did NOT finish before chase timeout -> had to chase
      - slip_bps, fill_sec, cage57, dt_locked
    """
    min_sh = 200 if book.is_star else 100
    shares = max(min_sh, int(capital_yuan / book.open_px / 100.0) * 100)
    tot_lots = shares / 100.0
    rem_lots = tot_lots
    tot_amt = 0.0
    tot_filled = 0.0
    cage57 = 0
    instant_full = False
    no_chase_full = False
    forced_chase = False
    last_fill_sec = np.nan

    n_ticks = len(book.sec)
    if is_prebury:
        ref_open = book.pre_open if book.pre_open > 0.0 else book.open_px
        lim_px = max(s2.round2(book.dt_px), s2.round2(ref_open * float(param)))
        if book.zt_px > 0.0:
            lim_px = min(s2.round2(book.zt_px), lim_px)
        bench0 = s2._bench_from_tick(book.bid[0, 0], book.ask[0, 0], book.last[0], book.open_px)
        cmin0 = s2.calc_cage_min(bench0, book.dt_px)
        sealed0 = s2._is_sealed_dt(book.bid[0, 0], book.bidv[0, 0], book.last[0], book.dt_px)
        if sealed0:
            cur_idx = 1
            active = False
            thaw_wait = False
            order_start_sec = book.sec[0]
            q_ahead = 0.0
            in_chase = True
            forced_chase = True
            step_idx = 0
        elif lim_px < cmin0 - 1e-9:
            cage57 += 1
            cur_idx = 1
            active = False
            thaw_wait = True
            order_start_sec = book.sec[0]
            q_ahead = 0.0
            in_chase = True
            forced_chase = True
            step_idx = 0
        else:
            fl, fa, rem_lots = s2._match_marketable(rem_lots, lim_px, book.bid[0], book.bidv[0])
            if fl > 0.0:
                tot_filled += fl
                tot_amt += fa
                last_fill_sec = float(book.sec[0])
            if rem_lots <= 0.0:
                instant_full = True
                no_chase_full = True
                avg_px = tot_amt / (tot_filled * 100.0)
                return {
                    "instant_full": 1, "no_chase_full": 1, "forced_chase": 0,
                    "cage57": cage57, "dt_locked": 0,
                    "slip_bps": (avg_px / book.open_px - 1.0) * 10000.0,
                    "fill_sec": float(last_fill_sec),
                }
            active = True
            thaw_wait = False
            in_chase = False
            step_idx = 0
            order_start_sec = int(book.sec[0])
            q_ahead = book.askv[0, 0] if abs(lim_px - book.ask[0, 0]) < 1e-9 else 0.0
            cur_idx = 1
    else:
        pos_arr = np.searchsorted(book.sec, start_sec, side="left")
        if pos_arr >= n_ticks:
            pos_arr = n_ticks - 1
        cur_idx = int(pos_arr)
        b_row = book.bid[cur_idx]
        bv_row = book.bidv[cur_idx]
        a_row = book.ask[cur_idx]
        av_row = book.askv[cur_idx]
        last = book.last[cur_idx]
        t_sec = int(book.sec[cur_idx])
        sealed = s2._is_sealed_dt(b_row[0], bv_row[0], last, book.dt_px)

        if rung_type == "open_mult":
            lim_px = max(s2.round2(book.dt_px), s2.round2(book.open_px * float(param)))
            if book.zt_px > 0.0:
                lim_px = min(s2.round2(book.zt_px), lim_px)
        else:
            lim_px = s2._price_for_mode(str(param), book, cur_idx)

        bench = s2._bench_from_tick(b_row[0], a_row[0], last, book.open_px)
        cmin = s2.calc_cage_min(bench, book.dt_px)
        if sealed:
            active = False
            thaw_wait = False
            in_chase = True
            forced_chase = True
            step_idx = 0
            order_start_sec = t_sec
            q_ahead = 0.0
            cur_idx += 1
        elif lim_px < cmin - 1e-9:
            cage57 += 1
            active = False
            thaw_wait = True
            in_chase = True
            forced_chase = True
            step_idx = 0
            order_start_sec = t_sec
            q_ahead = 0.0
            cur_idx += 1
        else:
            fl, fa, rem_lots = s2._match_marketable(rem_lots, lim_px, b_row, bv_row)
            if fl > 0.0:
                tot_filled += fl
                tot_amt += fa
                last_fill_sec = float(t_sec)
            if rem_lots <= 0.0:
                instant_full = True
                no_chase_full = True
                avg_px = tot_amt / (tot_filled * 100.0)
                return {
                    "instant_full": 1, "no_chase_full": 1, "forced_chase": 0,
                    "cage57": cage57, "dt_locked": 0,
                    "slip_bps": (avg_px / book.open_px - 1.0) * 10000.0,
                    "fill_sec": float(last_fill_sec),
                }
            active = True
            thaw_wait = False
            in_chase = False
            step_idx = 0
            order_start_sec = t_sec
            q_ahead = av_row[0] if abs(lim_px - a_row[0]) < 1e-9 else 0.0
            cur_idx += 1

    chase_steps = [("bid1", 3), ("bid2", 3), ("bid5", 3), ("cage", 12)]

    while cur_idx < n_ticks and rem_lots > 0.0:
        t_sec = int(book.sec[cur_idx])
        b_row = book.bid[cur_idx]
        bv_row = book.bidv[cur_idx]
        a_row = book.ask[cur_idx]
        av_row = book.askv[cur_idx]
        last = book.last[cur_idx]
        sealed_dt = s2._is_sealed_dt(b_row[0], bv_row[0], last, book.dt_px)

        if thaw_wait:
            thaw_wait = False
            active = False

        if not active:
            if sealed_dt:
                cur_idx += 1
                continue
            mode, _ = chase_steps[min(step_idx, len(chase_steps) - 1)]
            cand_px = s2._price_for_mode(mode, book, cur_idx)
            bench = s2._bench_from_tick(b_row[0], a_row[0], last, book.open_px)
            cmin = s2.calc_cage_min(bench, book.dt_px)
            if cand_px < cmin - 1e-9:
                cage57 += 1
                thaw_wait = True
                if step_idx < len(chase_steps) - 1:
                    step_idx += 1
                cur_idx += 1
                continue
            lim_px = cand_px
            fl, fa, rem_lots = s2._match_marketable(rem_lots, lim_px, b_row, bv_row)
            if fl > 0.0:
                tot_filled += fl
                tot_amt += fa
                last_fill_sec = float(t_sec)
            if rem_lots <= 0.0:
                break
            active = True
            order_start_sec = t_sec
            q_ahead = av_row[0] if abs(lim_px - a_row[0]) < 1e-9 else 0.0
            cur_idx += 1
            continue

        # Passive fill evaluation while resting at lim_px
        if not sealed_dt:
            dvol = max(0.0, book.vol[cur_idx] - book.vol[cur_idx - 1]) if cur_idx > 0 else 0.0
            new_high = (book.high[cur_idx] > book.high[cur_idx - 1]) if cur_idx > 0 else False
            if b_row[0] >= lim_px + 0.01 - 1e-9:
                tot_filled += rem_lots
                tot_amt += rem_lots * 100.0 * lim_px
                rem_lots = 0.0
                last_fill_sec = float(t_sec)
                if not in_chase:
                    no_chase_full = True
                break
            elif b_row[0] >= lim_px - 1e-9:
                fl, fa, rem_lots = s2._match_marketable(rem_lots, lim_px, b_row, bv_row)
                if fl > 0.0:
                    tot_filled += fl
                    tot_amt += fa
                    last_fill_sec = float(t_sec)
                if rem_lots <= 0.0:
                    if not in_chase:
                        no_chase_full = True
                    break
            elif (new_high and book.high[cur_idx] >= lim_px + 0.01 - 1e-9) or (last >= lim_px + 0.01 - 1e-9 and dvol > 0.0):
                tot_filled += rem_lots
                tot_amt += rem_lots * 100.0 * lim_px
                rem_lots = 0.0
                last_fill_sec = float(t_sec)
                if not in_chase:
                    no_chase_full = True
                break
            elif last >= lim_px - 1e-9 and dvol > 0.0:
                if dvol > q_ahead:
                    take = min(rem_lots, 0.5 * (dvol - q_ahead))
                    if take > 0.0:
                        tot_filled += take
                        tot_amt += take * 100.0 * lim_px
                        rem_lots -= take
                        last_fill_sec = float(t_sec)
                    q_ahead = 0.0
                    if rem_lots <= 1e-9:
                        rem_lots = 0.0
                        if not in_chase:
                            no_chase_full = True
                        break
                else:
                    q_ahead = max(0.0, q_ahead - 0.5 * dvol)

        # Timeout check
        if not in_chase:
            if (t_sec - order_start_sec) >= chase_wait_sec:
                in_chase = True
                forced_chase = True
                active = False
                thaw_wait = True
                step_idx = 0
        else:
            _, hold_sec = chase_steps[min(step_idx, len(chase_steps) - 1)]
            if (t_sec - order_start_sec) >= hold_sec:
                if step_idx < len(chase_steps) - 1:
                    step_idx += 1
                active = False
                thaw_wait = True

        cur_idx += 1

    dt_locked = 0
    if rem_lots > 1e-9:
        last_b1 = book.bid[-1, 0]
        last_bv1 = book.bidv[-1, 0]
        last_px = book.last[-1]
        if s2._is_sealed_dt(last_b1, last_bv1, last_px, book.dt_px) and book.tail_dt_locked:
            dt_locked = 1
            tot_amt += rem_lots * 100.0 * book.dt_px
            tot_filled += rem_lots
        else:
            fb_px = last_b1 if last_b1 > 0.0 else (last_px if last_px > 0.0 else book.dt_px)
            tot_amt += rem_lots * 100.0 * fb_px
            tot_filled += rem_lots
            last_fill_sec = float(book.sec[-1])

    avg_px = tot_amt / (tot_filled * 100.0)
    return {
        "instant_full": int(instant_full),
        "no_chase_full": int(no_chase_full),
        "forced_chase": int(forced_chase),
        "cage57": int(cage57 > 0),
        "dt_locked": dt_locked,
        "slip_bps": (avg_px / book.open_px - 1.0) * 10000.0,
        "fill_sec": float(last_fill_sec if np.isfinite(last_fill_sec) else 900.0),
    }


def main() -> None:
    t0 = time.time()
    all_s6_keys, exit_s6_keys, df_s6 = build_s6_overlap_keys()
    books_nonlock, books_all = s2.load_books()

    # Tag cohorts
    book_tags = []
    for bk in books_nonlock:
        key = (bk.c6, bk.trade_date)
        is_s6_all = key in all_s6_keys
        is_s6_exit = key in exit_s6_keys
        is_s6_cohort = (bk.prev_streak >= 1)  # 10cm首板/连板次日 + 20cm涨停次日
        book_tags.append((bk, is_s6_all, is_s6_exit, is_s6_cohort))

    print(
        f"Cohorts (non-ZT/DT): S6_all={sum(x[1] for x in book_tags)}, "
        f"S6_exit={sum(x[2] for x in book_tags)}, "
        f"S6_ZT_nextday={sum(x[3] for x in book_tags)}, "
        f"Full={len(book_tags)}"
    )

    # Define Ladder configs
    open_offsets = [0.0, -0.2, -0.4, -0.6, -0.8, -1.0, -1.2, -1.5, -1.8]
    configs = []
    for d in open_offsets:
        mult = round(1.0 + d / 100.0, 4)
        configs.append((f"PRE_{d:+.1f}%", "open_mult", mult, 0, 3, True))
    for d in open_offsets:
        mult = round(1.0 + d / 100.0, 4)
        configs.append((f"PRE6s_{d:+.1f}%", "open_mult", mult, 0, 6, True))
    for t_sec, t_tag in [(0, "093000"), (3, "093003"), (6, "093006")]:
        for r_mode, r_label in [("ask1", "卖一"), ("bid1", "买一0档"), ("bid2", "买二"), ("bid3", "买三"), ("bid5", "买五")]:
            configs.append((f"{t_tag}_{r_label}", "mode", r_mode, t_sec, 3, False))
        # Also test 6s wait for 093006
        if t_sec == 6:
            for r_mode, r_label in [("ask1", "卖一_6s"), ("bid1", "买一0档_6s")]:
                configs.append((f"{t_tag}_{r_label}", "mode", r_mode, t_sec, 6, False))

    recs = []
    for cap_w in [25, 50]:
        for rung_name, rtype, param, s_sec, c_wait, is_pre in configs:
            if cap_w == 50 and ("PRE6s_" in rung_name or "_6s" in rung_name):
                continue
            for bk, is_s6_all, is_s6_exit, is_s6_cohort in book_tags:
                res = eval_rung_single(bk, cap_w * 10_000.0, rtype, param, s_sec, c_wait, is_pre)
                recs.append({
                    "capital_w": cap_w,
                    "rung": rung_name,
                    "is_s6_all": is_s6_all,
                    "is_s6_exit": is_s6_exit,
                    "is_s6_cohort": is_s6_cohort,
                    "open_bucket": bk.open_bucket,
                    **res,
                })
    df_res = pd.DataFrame(recs)

    def _agg(sub: pd.DataFrame) -> pd.DataFrame:
        def fn(g):
            s = g["slip_bps"].to_numpy()
            return pd.Series({
                "n": int(len(g)),
                "inst_fill_pct": round(float(g["instant_full"].mean() * 100.0), 1),
                "no_chase_fill_pct": round(float(g["no_chase_full"].mean() * 100.0), 1),
                "forced_chase_pct": round(float(g["forced_chase"].mean() * 100.0), 1),
                "cage57_pct": round(float(g["cage57"].mean() * 100.0), 2),
                "dt_lock_pct": round(float(g["dt_locked"].mean() * 100.0), 2),
                "mean_bps": round(float(np.mean(s)), 1),
                "med_bps": round(float(np.median(s)), 1),
                "p10_bps": round(float(np.percentile(s, 10)), 1),
                "p5_bps": round(float(np.percentile(s, 5)), 1),
                "fill_med_s": round(float(np.median(g["fill_sec"])), 1),
                "fill_p90_s": round(float(np.percentile(g["fill_sec"], 90)), 1),
            })
        return sub.groupby(["capital_w", "rung"], sort=False).apply(fn, include_groups=False).reset_index()

    tables = []
    for cname, cond in [
        ("S6_REAL_HELD_EXIT", df_res["is_s6_all"]),
        ("S6_ZT_NEXTDAY_COHORT", df_res["is_s6_cohort"]),
        ("ALL_HIGHFREQ", np.ones(len(df_res), dtype=bool)),
    ]:
        t = _agg(df_res[cond])
        t.insert(0, "cohort", cname)
        tables.append(t)

    out_df = pd.concat(tables, ignore_index=True)
    out_df.to_csv(OUT / "step2b_table1_rung_sweep.csv", index=False)

    # Also print 25W Table 1 cleanly
    t25 = out_df[(out_df["capital_w"] == 25) & (~out_df["rung"].str.startswith("PRE6s_"))]
    for cname in ["S6_REAL_HELD_EXIT", "S6_ZT_NEXTDAY_COHORT", "ALL_HIGHFREQ"]:
        print(f"\n=== TABLE 1 (25W) — {cname} ===")
        print(t25[t25["cohort"] == cname].drop(columns=["cohort", "capital_w"]).to_string(index=False))

    # Print S6_REAL_HELD_EXIT individual stock-days list for verification
    print(f"\nDone Step 2B in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
