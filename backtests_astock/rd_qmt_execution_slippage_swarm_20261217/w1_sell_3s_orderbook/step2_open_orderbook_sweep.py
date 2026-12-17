#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 2: Table 1 — 3s 5-level orderbook sell slippage & one-shot fill rate sweep (Layer B & Layer A)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT = SIM / "backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w1_sell_3s_orderbook"


def round2(x: float) -> float:
    return math.floor(float(x) * 100.0 + 0.5 + 1e-9) / 100.0


def safe_cage_floor(bench: float, dt_px: float) -> float:
    if bench <= 0.0:
        return round2(dt_px)
    px = round2(min(bench * 0.982, bench - 0.08))
    return max(0.01, max(round2(dt_px), px))


def hard_cage_floor(bench: float, dt_px: float) -> float:
    if bench <= 0.0:
        return round2(dt_px)
    return max(0.01, max(round2(dt_px), round2(bench * 0.98)))


def build_tick_cache(df_ticks: pd.DataFrame, keys_df: pd.DataFrame, is_5lvl: bool = True) -> dict:
    keys = set(zip(keys_df["c6"], keys_df["trade_date"]))
    hh_int = df_ticks["hhmmss_ms"].str[:6].astype(int)
    sub = df_ticks[(hh_int >= 92500) & (hh_int <= 94505)].copy()
    sub["hh"] = hh_int.loc[sub.index]
    idx_mask = sub.set_index(["c6", "trade_date"]).index.isin(keys)
    sub = sub[idx_mask].sort_values(["c6", "trade_date", "hhmmss_ms"])

    meta_map = keys_df.set_index(["c6", "trade_date"]).to_dict("index")
    cache = {}
    for (c6, dt), g in sub.groupby(["c6", "trade_date"], sort=False):
        m = meta_map[(c6, dt)]
        hh = g["hh"].values
        sec = np.where(hh < 93000, -1, ((hh // 10000) * 3600 + ((hh // 100) % 100) * 60 + (hh % 100)) - 34200)
        cont = sec >= 0
        if not np.any(cont):
            continue
        gc = g[cont]
        sec_c = sec[cont]
        n = len(gc)
        if is_5lvl:
            bid_px = np.column_stack([gc[f"bid{k}"].values for k in range(1, 6)]).astype(np.float64)
            bid_vol = np.column_stack([gc[f"bidv{k}"].values for k in range(1, 6)]).astype(np.float64)
        else:
            bid_px = np.column_stack([gc["bid1"].values] + [np.zeros(n)] * 4).astype(np.float64)
            bid_vol = np.column_stack([gc["bidv1"].values] + [np.zeros(n)] * 4).astype(np.float64)

        open_px = float(m["open"]) if pd.notna(m["open"]) and m["open"] > 0 else float(gc["open"].iloc[0])
        cache[(c6, dt)] = {
            "c6": c6,
            "trade_date": dt,
            "is_star": c6.startswith(("688", "689")),
            "open": open_px,
            "pre_close": float(m["pre_close"]),
            "dt_px": float(m["dt_px"]),
            "zt_px": float(m["zt_px"]),
            "is_open_zt": bool(m["is_open_zt"]),
            "is_open_dt": bool(m["is_open_dt"]),
            "strat_group": str(m.get("strat_group", "")),
            "board_group": str(m.get("board_group", "")),
            "liq_bucket": str(m.get("liq_bucket", "")),
            "open_bucket": str(m.get("open_bucket", "")),
            "sec": sec_c.astype(np.int32),
            "last": gc["last"].values.astype(np.float64),
            "ask1": gc["ask1"].values.astype(np.float64),
            "vol": gc["volume"].values.astype(np.float64),
            "bid_px": bid_px,
            "bid_vol": bid_vol,
        }
    return cache


def is_sealed_dt(tk: dict, i: int) -> bool:
    df = tk["dt_px"]
    if df <= 0.0:
        return False
    lp = tk["last"][i]
    op = tk["open"]
    ref = lp if lp > 0.0 else op
    a1 = tk["ask1"][i]
    bv1 = tk["bid_vol"][i, 0]
    return (ref > 0.0) and (ref <= df + 0.005) and (a1 > 0.0) and (a1 <= df + 0.005) and (bv1 <= 0.0)


def pick_bench(tk: dict, i: int) -> float:
    b1 = tk["bid_px"][i, 0]
    if b1 > 0.0:
        return b1
    a1 = tk["ask1"][i]
    if a1 > 0.0:
        return a1
    lp = tk["last"][i]
    return lp if lp > 0.0 else tk["open"]


def pick_level_px(tk: dict, i: int, level: str) -> float:
    dt_px = tk["dt_px"]
    zt_px = tk["zt_px"]
    bench = pick_bench(tk, i)
    c_floor = hard_cage_floor(bench, dt_px)
    if level == "ask1":
        raw = tk["ask1"][i] if tk["ask1"][i] > 0 else bench
    elif level == "last":
        raw = tk["last"][i] if tk["last"][i] > 0 else bench
    elif level == "bid1":
        raw = tk["bid_px"][i, 0] if tk["bid_px"][i, 0] > 0 else bench
    elif level == "bid2":
        raw = tk["bid_px"][i, 1] if tk["bid_px"][i, 1] > 0 else (tk["bid_px"][i, 0] if tk["bid_px"][i, 0] > 0 else bench)
    elif level == "bid3":
        raw = tk["bid_px"][i, 2] if tk["bid_px"][i, 2] > 0 else (tk["bid_px"][i, 1] if tk["bid_px"][i, 1] > 0 else bench)
    elif level == "bid5":
        bvs = [tk["bid_px"][i, k] for k in range(4, -1, -1) if tk["bid_px"][i, k] > 0]
        raw = bvs[0] if bvs else bench
    elif level == "cage_floor":
        raw = safe_cage_floor(bench, dt_px)
    else:
        raw = bench
    px = round2(raw)
    if zt_px > 0.0:
        px = min(px, round2(zt_px))
    return max(c_floor, px)


def build_ladder(init_level: str) -> list[str]:
    ladders = {
        "ask1": ["ask1", "bid1", "bid2", "bid5", "cage_floor"],
        "last": ["last", "bid1", "bid2", "bid5", "cage_floor"],
        "bid1": ["bid1", "bid2", "bid5", "cage_floor"],
        "bid2": ["bid2", "bid5", "cage_floor"],
        "bid3": ["bid3", "cage_floor"],
        "bid5": ["bid5", "cage_floor"],
        "cage_floor": ["cage_floor"],
    }
    return ladders[init_level]


def simulate_one(
    tk: dict,
    notional: float,
    mode: str,
    pre_offset_pct: float = 0.0,
    delay_sec: int = 0,
    init_level: str = "bid1",
    chase_step_sec: int = 0,  # 0 = pure one-shot (no chase); >0 = chase after step_sec + 3s unfreeze
    cancel_delay_sec: int = 3,
) -> dict:
    open_px = tk["open"]
    dt_px = tk["dt_px"]
    zt_px = tk["zt_px"]
    raw_shares = int(notional / open_px)
    if tk["is_star"]:
        q_target = max(200, (raw_shares // 100) * 100)
    else:
        q_target = max(100, (raw_shares // 100) * 100)

    rem = q_target
    filled_shares = 0
    filled_amt = 0.0
    n_ticks = len(tk["sec"])
    sec_arr = tk["sec"]

    active = False
    is_resting = False
    lim_px = 0.0
    order_submit_sec = -1
    unfreeze_until_sec = -1
    rehang_count = 0
    cage_rejected = False
    dt_locked_any = False
    first_fill_sec = -1
    last_fill_sec = -1
    ladder = build_ladder(init_level) if mode == "post_open" else ["cage_floor"]
    rung_idx = 0

    for i in range(n_ticks):
        t = int(sec_arr[i])
        dt_locked_now = is_sealed_dt(tk, i)
        if dt_locked_now:
            dt_locked_any = True

        # Check cancel timeout / unfreeze first
        if active and rem > 0 and chase_step_sec > 0 and (t - order_submit_sec >= chase_step_sec):
            if not dt_locked_now:
                active = False
                is_resting = False
                unfreeze_until_sec = t + cancel_delay_sec
                rehang_count += 1
                if mode == "post_open":
                    rung_idx = min(rung_idx + 1, len(ladder) - 1)
                continue

        # Order activation / re-hang
        if not active and rem > 0:
            if mode == "pre_bury" and rehang_count == 0 and not cage_rejected:
                # Enters at first continuous auction tick (i == 0)
                cand_px = max(round2(dt_px), round2(open_px * (1.0 + pre_offset_pct / 100.0)))
                if zt_px > 0.0:
                    cand_px = min(cand_px, round2(zt_px))
                bench0 = pick_bench(tk, i)
                cfloor0 = hard_cage_floor(bench0, dt_px)
                if cand_px < cfloor0:
                    cage_rejected = True
                    if chase_step_sec > 0:
                        unfreeze_until_sec = t + cancel_delay_sec
                        rehang_count += 1
                    else:
                        # Pure pre-bury rejected by 57 cage
                        break
                    continue
                lim_px = cand_px
                active = True
                is_resting = False
                order_submit_sec = t
            elif mode == "pre_bury" and (rehang_count > 0 or cage_rejected):
                if t >= unfreeze_until_sec and not dt_locked_now:
                    lim_px = safe_cage_floor(pick_bench(tk, i), dt_px)
                    active = True
                    is_resting = False
                    order_submit_sec = t
            elif mode == "post_open":
                start_ok = (t >= delay_sec) if rehang_count == 0 else (t >= unfreeze_until_sec)
                if start_ok and not dt_locked_now:
                    lim_px = pick_level_px(tk, i, ladder[rung_idx])
                    active = True
                    is_resting = False
                    order_submit_sec = t

        if not active or rem <= 0 or dt_locked_now:
            continue

        # Match against orderbook
        bid1 = tk["bid_px"][i, 0]
        if bid1 >= lim_px and bid1 > 0.0:
            if not is_resting:
                # Aggressive / immediate sweep against visible 5-level bids >= lim_px
                for k in range(5):
                    bk = tk["bid_px"][i, k]
                    vk_shares = int(tk["bid_vol"][i, k]) * 100
                    if bk >= lim_px and bk > 0.0 and vk_shares > 0 and rem > 0:
                        take = min(rem, vk_shares)
                        filled_shares += take
                        filled_amt += take * bk
                        rem -= take
                        if first_fill_sec < 0:
                            first_fill_sec = t
                        last_fill_sec = t
                if rem > 0:
                    is_resting = True
            else:
                # Resting order crossed by rising bid1: sweep at min(lim_px, bk)? Conservative: lim_px
                avail_shares = sum(
                    int(tk["bid_vol"][i, k]) * 100
                    for k in range(5)
                    if tk["bid_px"][i, k] >= lim_px and tk["bid_px"][i, k] > 0.0
                )
                take = min(rem, avail_shares) if avail_shares > 0 else 0
                if take > 0:
                    filled_shares += take
                    filled_amt += take * lim_px
                    rem -= take
                    if first_fill_sec < 0:
                        first_fill_sec = t
                    last_fill_sec = t
        elif is_resting and i > 0:
            # Passive resting fill if market strictly traded above lim_px with positive delta volume
            dvol = tk["vol"][i] - tk["vol"][i - 1]
            lp = tk["last"][i]
            a1 = tk["ask1"][i]
            if dvol > 0 and ((lp > lim_px + 1e-6) or (abs(lp - lim_px) < 1e-6 and a1 > lim_px + 1e-6)):
                filled_shares += rem
                filled_amt += rem * lim_px
                rem = 0
                if first_fill_sec < 0:
                    first_fill_sec = t
                last_fill_sec = t
        else:
            # Submitted above bid1 -> becomes resting
            is_resting = True

        if rem <= 0:
            break

    # Mark-to-market end price for any unfilled remainder at 09:45:00
    end_bid1 = tk["bid_px"][-1, 0]
    end_ref = end_bid1 if end_bid1 > 0.0 else (tk["last"][-1] if tk["last"][-1] > 0.0 else dt_px)
    if is_sealed_dt(tk, n_ticks - 1):
        end_ref = dt_px

    one_shot_ok = (rem == 0) and (rehang_count == 0) and (not cage_rejected)
    final_ok = (rem == 0)
    fill_avg_px = (filled_amt / filled_shares) if filled_shares > 0 else np.nan
    mtm_avg_px = (filled_amt + rem * end_ref) / q_target
    exec_slip_bps = ((fill_avg_px / open_px) - 1.0) * 1e4 if np.isfinite(fill_avg_px) else np.nan
    mtm_slip_bps = ((mtm_avg_px / open_px) - 1.0) * 1e4

    return {
        "one_shot_ok": one_shot_ok,
        "final_ok": final_ok,
        "cage_rejected": cage_rejected,
        "dt_locked_end": is_sealed_dt(tk, n_ticks - 1) and (rem > 0),
        "dt_locked_any": dt_locked_any,
        "rehang_count": rehang_count,
        "fill_pct": filled_shares / q_target,
        "exec_slip_bps": exec_slip_bps,
        "mtm_slip_bps": mtm_slip_bps,
        "fill_sec_from_930": float(last_fill_sec) if final_ok else np.nan,
        "fill_sec_from_submit": float(last_fill_sec - delay_sec) if (final_ok and mode == "post_open") else (float(last_fill_sec) if final_ok else np.nan),
    }


def summarize_results(res_list: list[dict], meta_extra: dict) -> dict:
    n = len(res_list)
    if n == 0:
        return {}
    df = pd.DataFrame(res_list)
    ex = df["exec_slip_bps"].dropna()
    fin = df[df["final_ok"]]
    row = dict(meta_extra)
    row.update({
        "n_stocks": n,
        "one_shot_fill_pct": round(float(df["one_shot_ok"].mean() * 100.0), 2),
        "final_fill_pct": round(float(df["final_ok"].mean() * 100.0), 2),
        "cage_reject_pct": round(float(df["cage_rejected"].mean() * 100.0), 2),
        "dt_lock_pct": round(float(df["dt_locked_end"].mean() * 100.0), 2),
        "avg_rehangs": round(float(df["rehang_count"].mean()), 2),
        "avg_slip_bps": round(float(ex.mean()), 2) if len(ex) else np.nan,
        "med_slip_bps": round(float(ex.median()), 2) if len(ex) else np.nan,
        "p5_slip_bps": round(float(ex.quantile(0.05)), 2) if len(ex) else np.nan,
        "p1_slip_bps": round(float(ex.quantile(0.01)), 2) if len(ex) else np.nan,
        "mtm_avg_slip_bps": round(float(df["mtm_slip_bps"].mean()), 2),
        "mtm_p5_slip_bps": round(float(df["mtm_slip_bps"].quantile(0.05)), 2),
        "avg_fill_sec_930": round(float(fin["fill_sec_from_930"].mean()), 2) if len(fin) else np.nan,
        "avg_fill_sec_submit": round(float(fin["fill_sec_from_submit"].mean()), 2) if len(fin) else np.nan,
    })
    return row


def build_strategy_specs() -> list[dict]:
    specs = []
    # 1. 09:26 Pre-bury: pure (no chase) and +6s chase (plus 3s/9s for key offsets)
    for off in [0.0, -0.2, -0.4, -0.6, -0.8, -1.0, -1.2, -1.5, -1.8]:
        specs.append({
            "strat_name": f"prebury_{off:+.1f}%_pure",
            "mode": "pre_bury", "pre_offset_pct": off, "delay_sec": 0, "init_level": "pre", "chase_step_sec": 0,
        })
        specs.append({
            "strat_name": f"prebury_{off:+.1f}%_chase6s",
            "mode": "pre_bury", "pre_offset_pct": off, "delay_sec": 0, "init_level": "pre", "chase_step_sec": 6,
        })
    for off in [-0.4, -0.8, -1.2]:
        for ch in [3, 9]:
            specs.append({
                "strat_name": f"prebury_{off:+.1f}%_chase{ch}s",
                "mode": "pre_bury", "pre_offset_pct": off, "delay_sec": 0, "init_level": "pre", "chase_step_sec": ch,
            })

    # 2. Post-open delayed entry: 0, 3, 6, 9, 15, 30, 60s
    for dly in [0, 3, 6, 9, 15, 30, 60]:
        for lvl in ["ask1", "last", "bid1", "bid2", "bid3", "bid5", "cage_floor"]:
            if lvl == "cage_floor":
                specs.append({
                    "strat_name": f"t{dly:02d}s_cage_floor",
                    "mode": "post_open", "pre_offset_pct": 0.0, "delay_sec": dly, "init_level": lvl, "chase_step_sec": 6,
                })
            else:
                specs.append({
                    "strat_name": f"t{dly:02d}s_{lvl}_chase6s",
                    "mode": "post_open", "pre_offset_pct": 0.0, "delay_sec": dly, "init_level": lvl, "chase_step_sec": 6,
                })
    # Chase cadence sensitivity (3s / 9s) on key entry delays (3s, 6s, 9s)
    for dly in [3, 6, 9]:
        for lvl in ["ask1", "last", "bid1", "bid2", "bid3", "bid5"]:
            for ch in [3, 9]:
                specs.append({
                    "strat_name": f"t{dly:02d}s_{lvl}_chase{ch}s",
                    "mode": "post_open", "pre_offset_pct": 0.0, "delay_sec": dly, "init_level": lvl, "chase_step_sec": ch,
                })
    return specs


def main() -> None:
    cols3 = ["c6", "trade_date", "hhmmss_ms", "last", "open", "volume", "amount",
             "bid1", "bid2", "bid3", "bid4", "bid5", "ask1", "bidv1", "bidv2", "bidv3", "bidv4", "bidv5"]
    cols15 = ["c6", "trade_date", "hhmmss_ms", "last", "open", "volume", "amount", "bid1", "ask1", "bidv1"]
    df3 = pd.read_parquet(SIM / "data/qmt_daily_3s_ticks_archive.parquet", columns=cols3)
    df15 = pd.read_parquet(SIM / "data/qmt_1y_open15m_ticks_202611.parquet", columns=cols15)

    lb_meta = pd.read_parquet(OUT / "layer_b_candidate_meta.parquet")
    lb_eval = lb_meta[~lb_meta["is_open_zt"]].copy()
    cache_lb = build_tick_cache(df3, lb_eval, is_5lvl=True)

    la_meta = pd.read_csv(OUT / "layer_a_s6_sell_manifest.csv", dtype={"c6": str, "trade_date": str})
    la_dedup = la_meta.drop_duplicates(subset=["c6", "trade_date"]).copy()
    la_3s = la_dedup[la_dedup["has_3s"] & (~la_dedup["is_open_zt"])].copy()
    la_15 = la_dedup[la_dedup["has_15m"] & (~la_dedup["is_open_zt"])].copy()
    cache_la_3s = build_tick_cache(df3, la_3s, is_5lvl=True)
    cache_la_15 = build_tick_cache(df15, la_15, is_5lvl=False)

    specs = build_strategy_specs()
    tks_lb = list(cache_lb.values())

    # 1. Layer B main Table 1 (25w, 50w, 100w)
    main_rows = []
    for notional, n_tag in [(250_000.0, "25w"), (500_000.0, "50w"), (1_000_000.0, "100w")]:
        for sp in specs:
            res = [
                simulate_one(
                    tk, notional, sp["mode"], sp["pre_offset_pct"], sp["delay_sec"],
                    sp["init_level"], sp["chase_step_sec"]
                )
                for tk in tks_lb
            ]
            main_rows.append(summarize_results(res, {
                "layer": "LayerB_All_ExclOpenZT",
                "notional": n_tag,
                "strat_name": sp["strat_name"],
                "mode": sp["mode"],
                "pre_offset_pct": sp["pre_offset_pct"],
                "delay_sec": sp["delay_sec"],
                "init_level": sp["init_level"],
                "chase_step_sec": sp["chase_step_sec"],
            }))
    pd.DataFrame(main_rows).to_csv(OUT / "table1_main_slippage_ladder.csv", index=False)

    # 2. Layer B sub-segments at 25w (by strat_group, liq_bucket, open_bucket)
    key_names = {
        "prebury_+0.0%_chase6s", "prebury_-0.4%_chase6s", "prebury_-0.8%_chase6s",
        "prebury_-1.2%_pure", "prebury_-1.2%_chase6s", "prebury_-1.8%_chase6s",
        "t00s_cage_floor", "t03s_bid1_chase6s", "t03s_bid2_chase6s", "t03s_bid3_chase6s",
        "t06s_bid1_chase6s", "t06s_bid2_chase6s", "t09s_bid1_chase6s", "t15s_bid1_chase6s", "t60s_bid1_chase6s",
    }
    key_specs = [sp for sp in specs if sp["strat_name"] in key_names]
    seg_rows = []
    # Pre-run key specs once per tk at 25w
    tk_res_map = {}
    for sp in key_specs:
        tk_res_map[sp["strat_name"]] = [
            simulate_one(
                tk, 250_000.0, sp["mode"], sp["pre_offset_pct"], sp["delay_sec"],
                sp["init_level"], sp["chase_step_sec"]
            )
            for tk in tks_lb
        ]
    for dim_col in ["strat_group", "liq_bucket", "open_bucket"]:
        vals = sorted({tk[dim_col] for tk in tks_lb})
        for val in vals:
            idxs = [i for i, tk in enumerate(tks_lb) if tk[dim_col] == val]
            for sp in key_specs:
                sub_res = [tk_res_map[sp["strat_name"]][i] for i in idxs]
                seg_rows.append(summarize_results(sub_res, {
                    "dim": dim_col,
                    "segment": val,
                    "strat_name": sp["strat_name"],
                }))
    pd.DataFrame(seg_rows).to_csv(OUT / "table1_layer_b_segments_25w.csv", index=False)

    # 3. Layer A (S6.1 exact trades: 3s N=13, 3s open-sell N=4, and combined 3s+15m N=17)
    la_rows = []
    tks_a_3s = list(cache_la_3s.values())
    tks_a_all = list(cache_la_3s.values()) + list(cache_la_15.values())
    open_sell_keys = set(zip(la_dedup[la_dedup["exit_hhmm"] <= 935]["c6"], la_dedup[la_dedup["exit_hhmm"] <= 935]["trade_date"]))
    tks_a_open = [tk for tk in tks_a_all if (tk["c6"], tk["trade_date"]) in open_sell_keys]

    for pool_name, pool_tks in [
        ("LayerA_3s_All", tks_a_3s),
        ("LayerA_3s_Plus_15m", tks_a_all),
        ("LayerA_OpenSell_Only", tks_a_open),
    ]:
        for sp in key_specs:
            res = [
                simulate_one(
                    tk, 250_000.0, sp["mode"], sp["pre_offset_pct"], sp["delay_sec"],
                    sp["init_level"], sp["chase_step_sec"]
                )
                for tk in pool_tks
            ]
            la_rows.append(summarize_results(res, {
                "pool": pool_name,
                "strat_name": sp["strat_name"],
            }))
    pd.DataFrame(la_rows).to_csv(OUT / "table1_layer_a_s6_25w.csv", index=False)

    print("Step 2 done! LB_tks=", len(tks_lb), "LA_3s=", len(tks_a_3s), "LA_all=", len(tks_a_all), "LA_open=", len(tks_a_open))


if __name__ == "__main__":
    main()
