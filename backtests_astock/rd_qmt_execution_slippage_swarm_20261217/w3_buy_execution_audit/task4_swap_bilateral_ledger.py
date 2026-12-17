#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""task4_swap_bilateral_ledger.py — Urgent swap (OPEN_DIRECT sell+buy) bilateral delay ledger linking W1 sell 3s and W3 buy 3s/1m."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_s61_loader as cl  # noqa: E402
import task2_3_buy_ladder_and_strategies as t23  # noqa: E402


W1_DIR = cl.SIM / "backtests_astock/rd_qmt_execution_slippage_swarm_20261217/w1_sell_3s_orderbook"


def analyze_s61_swap_collisions(slot_df: pd.DataFrame) -> pd.DataFrame:
    """Identify historical S6.1 swap collision days where an old position exits at open and new OPEN_DIRECT enters."""
    s = slot_df.sort_values(["buy_date", "strategy_id"]).reset_index(drop=True)
    # Build exit_date -> exited trades map (morning/open exits exit_hhmm <= 935 or all exits on same day)
    ex_by_dt: dict[str, list[dict[str, Any]]] = {}
    for r in s.itertuples(index=False):
        ed = str(r.exit_date)[:10]
        ex_by_dt.setdefault(ed, []).append({
            "exit_sid": r.strategy_id, "exit_c6": r.c6, "exit_hhmm": int(r.exit_hhmm), "exit_ret": float(r.orig_ret),
        })
    rows = []
    for r in s.itertuples(index=False):
        if r.buy_mode != "OPEN_DIRECT":
            continue
        bd = str(r.buy_date)[:10]
        if bd in ex_by_dt:
            for ex in ex_by_dt[bd]:
                if ex["exit_c6"] == r.c6:
                    continue
                if ex["exit_hhmm"] <= 935:
                    rows.append({
                        "swap_date": bd,
                        "sell_sid": ex["exit_sid"], "sell_c6": ex["exit_c6"], "sell_hhmm": ex["exit_hhmm"],
                        "buy_sid": r.strategy_id, "buy_c6": r.c6, "buy_ret_pct": round(float(r.orig_ret) * 100.0, 2),
                    })
    return pd.DataFrame(rows).drop_duplicates()


def measure_3s_buy_delay_curve(pool_df: pd.DataFrame, dmap: dict, tk3_map: dict, tk22_map: dict) -> pd.DataFrame:
    """Measure OPEN_DIRECT buy slippage, ZT-lockout, and EV loss at 0s/3s/6s/9s/15s/30s/60s on S6.1 3s samples."""
    od = pool_df[pool_df["buy_mode"] == "OPEN_DIRECT"].drop_duplicates(["c6", "buy_date"]).copy()
    rows_meta = [r for r in t23._build_eval_rows(od, dmap) if (r["c6"], r["buy_date"]) in tk3_map or (r["c6"], r["buy_date"]) in tk22_map]

    delays = [
        (0, "pre_1.5_insB3.5_0s", "prebury", "093000"),
        (3, "delay_3s_093003", "live_ask", "093003"),
        (6, "delay_6s_093006", "live_ask", "093006"),
        (9, "delay_9s_093009", "live_ask", "093009"),
        (15, "delay_15s_093015", "live_ask", "093015"),
        (30, "delay_30s_093030", "live_ask", "093030"),
        (60, "delay_60s_093100", "live_ask", "093100"),
    ]
    out_rows = []
    base_opp = None
    base_slip = None

    for ds_lbl, rset in [("S61_3s_combined_N20", rows_meta),
                         ("S61_3s_5lvl_N11", [r for r in rows_meta if (r["c6"], r["buy_date"]) in tk3_map])]:
        base_opp = None
        base_slip = None
        for sec, cname, mode, hms in delays:
            f_mask, f_rets, slips = [], [], []
            zt_lock_n, gt35_n = 0, 0
            for rm in rset:
                k = (rm["c6"], rm["buy_date"])
                has5 = k in tk3_map
                gtk = tk3_map[k] if has5 else tk22_map[k]
                sub = gtk[gtk["hhmmss_ms"] >= hms]
                if not sub.empty:
                    r0 = sub.iloc[0]
                    a1, lp = float(r0["ask1"]), float(r0["last"])
                    if a1 <= 0 and np.isfinite(rm["zt_px"]) and lp >= rm["zt_px"] - 0.005:
                        zt_lock_n += 1
                    eff_a = a1 if a1 > 0 else lp
                    if eff_a > rm["open_d"] * 1.035 + 1e-6:
                        gt35_n += 1
                sim = t23.sim_3s_open_direct(gtk, rm["open_d"], rm["zt_px"], mode,
                                             1.5 if mode == "prebury" else None, 3.5, 5, hms, 234000.0, has5)
                f_mask.append(bool(sim["filled"]))
                if sim["filled"]:
                    px = float(sim["px"])
                    f_rets.append((1.0 + rm["orig_ret"]) * (rm["orig_px"] / px) - 1.0)
                    slips.append((px / rm["open_d"] - 1.0) * 1e4)
            st = cl.calc_adv_sel_stats(rset, f_mask, f_rets, slips)
            if base_opp is None:
                base_opp = st["opp_expected_ret_pct"]
                base_slip = st["slip_mean_bps"]
            st["dataset"] = ds_lbl
            st["delay_sec"] = sec
            st["config"] = cname
            st["zt_lock_at_entry_pct"] = round(zt_lock_n / len(rset) * 100.0, 2)
            st["gt35_at_entry_pct"] = round(gt35_n / len(rset) * 100.0, 2)
            st["delta_buy_slip_bps"] = round(st["slip_mean_bps"] - base_slip, 1) if st["slip_mean_bps"] is not None else None
            st["delta_opp_loss_bps"] = round((base_opp - st["opp_expected_ret_pct"]) * 100.0, 1)
            out_rows.append(st)

    # Also measure raw 3s ask1..ask5 curve on W1's clean T-1 ZT non-yizi pool (N=936) strictly labeled as ref_pool
    lb = pd.read_parquet(W1_DIR / "layer_b_candidate_meta.parquet",
                         columns=["c6", "dt_str", "open", "zt_px", "is_open_zt", "is_open_dt"])
    lb_ny = lb[(~lb["is_open_zt"]) & (~lb["is_open_dt"])].copy()
    lb_pairs = set(zip(lb_ny["c6"], lb_ny["dt_str"]))
    tk3_all = cl.load_3s_context(lb_pairs)[0]
    ref_rows = []
    base_a1 = None
    for sec, hms in [(0, "093000"), (3, "093003"), (6, "093006"), (9, "093009"), (15, "093015"), (30, "093030"), (60, "093100")]:
        vwaps_bps, zt_n, gt35_n, gt20_n = [], 0, 0, 0
        for r in lb_ny.itertuples(index=False):
            gtk = tk3_all.get((r.c6, r.dt_str))
            if gtk is None:
                continue
            sub = gtk[gtk["hhmmss_ms"] >= hms]
            if sub.empty:
                continue
            tk = sub.iloc[0]
            op, zt = float(r.open), float(r.zt_px)
            a1, lp = float(tk["ask1"]), float(tk["last"])
            is_zt = (a1 <= 0 and np.isfinite(zt) and lp >= zt - 0.005)
            if is_zt:
                zt_n += 1
                continue
            eff_a = a1 if a1 > 0 else lp
            if eff_a > op * 1.020 + 1e-6:
                gt20_n += 1
            if eff_a > op * 1.035 + 1e-6:
                gt35_n += 1
            sh, amt, vw = t23._sweep_ask_book(tk, cl.calc_cage_buy_px(eff_a, zt, False), 234000.0, True)
            if sh > 0 and np.isfinite(vw):
                vwaps_bps.append((vw / op - 1.0) * 1e4)
        n_tot = len(lb_ny)
        mean_vw = float(np.mean(vwaps_bps)) if vwaps_bps else np.nan
        if base_a1 is None:
            base_a1 = mean_vw
        ref_rows.append({
            "dataset": "ref_T1_zt_pool_N936",
            "delay_sec": sec,
            "n_total": n_tot,
            "zt_lock_pct": round(zt_n / n_tot * 100.0, 2),
            "gt20_pct": round(gt20_n / n_tot * 100.0, 2),
            "gt35_pct": round(gt35_n / n_tot * 100.0, 2),
            "ask_23w_vwap_bps": round(mean_vw, 1),
            "delta_vwap_bps": round(mean_vw - base_a1, 1),
        })
    return pd.DataFrame(out_rows), pd.DataFrame(ref_rows)


def measure_1m_buy_delay_curve(pool_df: pd.DataFrame, dmap: dict, m1_map: dict) -> pd.DataFrame:
    """Measure S6.1 OPEN_DIRECT delay from 09:30 prebury -> 09:30:00 o1 -> 09:31 -> 09:32 -> 09:35 on 1m (N=114)."""
    od = pool_df[pool_df["buy_mode"] == "OPEN_DIRECT"].drop_duplicates(["c6", "buy_date"]).copy()
    rows_meta = [r for r in t23._build_eval_rows(od, dmap) if (r["c6"], r["buy_date"]) in m1_map]

    # Pre-bury baseline
    f_mask0, f_rets0, slips0 = [], [], []
    for rm in rows_meta:
        sim = t23.sim_1m_open_direct(m1_map[(rm["c6"], rm["buy_date"])], rm["open_d"], rm["zt_px"], "prebury", 1.5, 3.5, 38.6)
        f_mask0.append(bool(sim["filled"]))
        if sim["filled"]:
            px = float(sim["px"])
            f_rets0.append((1.0 + rm["orig_ret"]) * (rm["orig_px"] / px) - 1.0)
            slips0.append((px / rm["open_d"] - 1.0) * 1e4)
    st0 = cl.calc_adv_sel_stats(rows_meta, f_mask0, f_rets0, slips0)
    st0["stage"] = "0s_prebury_1.5_insB3.5"
    st0["delay_sec"] = 0
    st0["zt_lock_pct"] = 0.0
    st0["gt35_pct"] = 0.0
    st0["delta_opp_loss_bps"] = 0.0
    base_opp = st0["opp_expected_ret_pct"]

    out = [st0]
    for sec, hhmm, lbl in [(1, 931, "1s_m1_open"), (60, 931, "60s_0931_close"), (120, 932, "120s_0932_close"), (300, 935, "300s_0935_close")]:
        fm, fr, sl, zt_n, gt35_n = [], [], [], 0, 0
        for rm in rows_meta:
            m = m1_map[(rm["c6"], rm["buy_date"])]
            b = m["by_hhmm"].get(hhmm)
            if b is None:
                fm.append(False)
                continue
            px = float(b.open) if lbl == "1s_m1_open" else float(b.close)
            px_ask = cl.round2(px * 1.00386)
            zt = rm["zt_px"]
            is_zt = bool(np.isfinite(zt) and px >= zt - 0.005)
            over35 = bool(px_ask > rm["open_d"] * 1.035 + 1e-6)
            if is_zt:
                zt_n += 1
            if over35:
                gt35_n += 1
            can_fill = (not is_zt) and (not over35)
            fm.append(can_fill)
            if can_fill:
                px_f = min(zt, px_ask) if np.isfinite(zt) else px_ask
                fr.append((1.0 + rm["orig_ret"]) * (rm["orig_px"] / px_f) - 1.0)
                sl.append((px_f / rm["open_d"] - 1.0) * 1e4)
        st = cl.calc_adv_sel_stats(rows_meta, fm, fr, sl)
        st["stage"] = lbl
        st["delay_sec"] = sec
        st["zt_lock_pct"] = round(zt_n / len(rows_meta) * 100.0, 2)
        st["gt35_pct"] = round(gt35_n / len(rows_meta) * 100.0, 2)
        st["delta_opp_loss_bps"] = round((base_opp - st["opp_expected_ret_pct"]) * 100.0, 1)
        out.append(st)
    return pd.DataFrame(out)


def build_bilateral_swap_ledger(df_3s_buy: pd.DataFrame, df_3s_ref: pd.DataFrame, df_1m_buy: pd.DataFrame) -> pd.DataFrame:
    """Link W1 sell-side delay gains against W3 buy-side delay costs under Incremental vs Non-Incremental swap."""
    w1_tbl = pd.read_csv(W1_DIR / "table1_main_slippage_ladder.csv")
    w1_25 = w1_tbl[(w1_tbl["layer"] == "LayerB_All_ExclOpenZT") & (w1_tbl["notional"] == "25w")].set_index("strat_name")
    w1_a = pd.read_csv(W1_DIR / "table1_layer_a_s6_25w.csv")
    w1_a_open = w1_a[w1_a["pool"] == "LayerA_OpenSell_Only"].set_index("strat_name")

    # Map buy delay curves (interpolate 1m and 3s empirically)
    buy_s61_3s = df_3s_buy[df_3s_buy["dataset"] == "S61_3s_combined_N20"].set_index("delay_sec")
    buy_ref = df_3s_ref.set_index("delay_sec")
    buy_1m = df_1m_buy.set_index("delay_sec")

    sell_base_b = float(w1_25.loc["t00s_cage_floor", "avg_slip_bps"])
    sell_base_a = float(w1_a_open.loc["t00s_cage_floor", "avg_slip_bps"])

    # Scenarios: sell strategy -> effective buy delay under (A) Incremental Swap vs (B) Full-Wait Swap
    scenarios = [
        ("S0_0925_call_clear_or_093000_cage", "t00s_cage_floor", 0, 2, "SELL_09:30:00砸笼子 -> 买侧09:30:02接入"),
        ("S1_093003_bid2_incremental", "t03s_bid2_chase6s", 3, 4, "SELL_09:30:03挂bid2(79.2%一笔成)+边卖边买(首笔09:30:04进场, 含+4bps佣金)"),
        ("S2_093003_bid2_wait100pct", "t03s_bid2_chase6s", 3, 9, "SELL_09:30:03挂bid2但关闭边卖边买(均耗时6s+解冻2s -> 买侧延至09:30:09)"),
        ("S3_093006_bid2_incremental", "t06s_bid2_chase6s", 6, 7, "SELL_09:30:06挂bid2(79.4%一笔成)+边卖边买(首笔09:30:07进场, 含+4bps佣金)"),
        ("S4_093006_bid2_wait100pct", "t06s_bid2_chase6s", 6, 12, "SELL_09:30:06挂bid2但关闭边卖边买(均耗时9s+解冻2s -> 买侧延至09:30:12)"),
        ("S5_093009_bid2_wait100pct", "t09s_bid2_chase6s", 9, 15, "SELL_09:30:09挂bid2(均耗时11.8s+解冻2s -> 买侧延至09:30:15)"),
        ("S6_093015_bid2_wait100pct", "t15s_bid2_chase6s", 15, 20, "SELL_09:30:15挂bid2(均耗时17.9s+解冻2s -> 买侧延至09:30:20)"),
        ("S7_093030_bid2_wait100pct", "t30s_bid2_chase6s", 30, 35, "SELL_09:30:30挂bid2(买侧延至09:30:35)"),
        ("S8_093100_bid2_wait100pct", "t60s_bid2_chase6s", 60, 65, "SELL_09:31:00挂bid2(买侧延至09:31:05)"),
    ]

    # Helper to interpolate buy-side EV loss (bps) at arbitrary delay t_buy from 3s ref & 1m S6.1 curves
    # Note: 1m S6.1 gives exact 0s -> 60s opp_loss = 49.0 bps? Let's use exact computed numbers!
    opp_60s_1m_loss = float(buy_1m.loc[60, "delta_opp_loss_bps"])
    def _interp_ref_cost(t_b: int) -> tuple[float, float, float]:
        # Interpolate ZT lockout & gt35 & ask_vwap delta on ref_T1_zt_pool_N936
        xs = np.array([0, 3, 6, 9, 15, 30, 60], dtype=float)
        vw = np.array([float(buy_ref.loc[int(x), "delta_vwap_bps"]) for x in xs])
        zt = np.array([float(buy_ref.loc[int(x), "zt_lock_pct"]) for x in xs])
        g35 = np.array([float(buy_ref.loc[int(x), "gt35_pct"]) for x in xs])
        t_c = min(60.0, float(t_b))
        return float(np.interp(t_c, xs, vw)), float(np.interp(t_c, xs, zt)), float(np.interp(t_c, xs, g35))

    rows = []
    for sc_id, w1_key, t_sell, t_buy, desc in scenarios:
        sell_slip_b = float(w1_25.loc[w1_key, "avg_slip_bps"])
        sell_p5_b = float(w1_25.loc[w1_key, "p5_slip_bps"])
        sell_gain_b = sell_slip_b - sell_base_b
        sell_gain_a = (float(w1_a_open.loc[w1_key, "avg_slip_bps"]) - sell_base_a) if w1_key in w1_a_open.index else np.nan

        vw_d, zt_p, g35_p = _interp_ref_cost(t_buy)
        comm_bps = 4.0 if "incremental" in sc_id else 0.0
        # On 1m S6.1 (N=114), 60s opp_loss includes both slippage & ZT lockout; scale linearly/sublinearly for 0..60s using ref curve + 1m anchor
        # Also compute conservative ZT-lockout miss penalty: missed rocket EV (~7.0% = 700 bps * delta_zt_pct)
        base_zt_0 = float(buy_ref.loc[0, "zt_lock_pct"])
        base_g35_0 = float(buy_ref.loc[0, "gt35_pct"])
        delta_miss_pct = max(0.0, (zt_p - base_zt_0)) + max(0.0, (g35_p - base_g35_0)) * 0.5
        est_miss_loss_bps = delta_miss_pct / 100.0 * 700.0
        # Linear 1m EV anchor at t_buy
        ev_loss_1m_scaled = opp_60s_1m_loss * min(1.0, t_buy / 60.0)
        tot_buy_cost_ref = max(0.0, vw_d) + est_miss_loss_bps + comm_bps
        tot_buy_cost_1m = ev_loss_1m_scaled + comm_bps

        rows.append({
            "scenario_id": sc_id,
            "sell_wait_s": t_sell,
            "eff_buy_delay_s": t_buy,
            "w1_sell_slip_bps": round(sell_slip_b, 2),
            "w1_sell_p5_bps": round(sell_p5_b, 2),
            "sell_gain_vs_t0_bps": round(sell_gain_b, 2),
            "w1_layerA_gain_bps": round(sell_gain_a, 2) if np.isfinite(sell_gain_a) else None,
            "ref_buy_vwap_delta_bps": round(vw_d, 1),
            "ref_buy_zt_lock_pct": round(zt_p, 2),
            "ref_buy_gt35_pct": round(g35_p, 2),
            "comm_extra_bps": comm_bps,
            "est_buy_cost_ref_bps": round(tot_buy_cost_ref, 1),
            "est_buy_cost_1m_scaled_bps": round(tot_buy_cost_1m, 1),
            "bilateral_net_ref_bps": round(sell_gain_b - tot_buy_cost_ref, 1),
            "bilateral_net_1m_bps": round(sell_gain_b - tot_buy_cost_1m, 1),
            "description": desc,
        })
    return pd.DataFrame(rows)


def main() -> None:
    slot_df, pool_df = cl.load_s61_universes()
    needed = set(zip(pool_df["c6"], pool_df["buy_date"])) | set(zip(slot_df["c6"], slot_df["buy_date"]))
    dmap = cl.load_daily_context(needed)
    m1_map = cl.load_1m_context(needed)
    tk3_map, tk22_map = cl.load_3s_context(needed)

    swaps = analyze_s61_swap_collisions(slot_df)
    swaps.to_csv(cl.OUT / "t4_s61_swap_collisions.csv", index=False)

    df_3s_buy, df_3s_ref = measure_3s_buy_delay_curve(pool_df, dmap, tk3_map, tk22_map)
    df_3s_buy.to_csv(cl.OUT / "t4_buy_delay_3s_s61.csv", index=False)
    df_3s_ref.to_csv(cl.OUT / "t4_buy_delay_3s_ref_zt936.csv", index=False)

    df_1m_buy = measure_1m_buy_delay_curve(pool_df, dmap, m1_map)
    df_1m_buy.to_csv(cl.OUT / "t4_buy_delay_1m_s61.csv", index=False)

    bilat = build_bilateral_swap_ledger(df_3s_buy, df_3s_ref, df_1m_buy)
    bilat.to_csv(cl.OUT / "t4_bilateral_swap_ledger.csv", index=False)

    print(f"=== S6.1 Historical Open-Swap Collisions: {len(swaps)} ===")
    if len(swaps):
        print(swaps.tail(10).to_string(index=False))

    print("\n=== T4 Buy Delay Curve (S6.1 3s N=20 & Ref T-1 ZT Pool N=936) ===")
    print(df_3s_buy[df_3s_buy["dataset"] == "S61_3s_combined_N20"][
        ["delay_sec", "config", "n_filled", "fill_pct", "zt_lock_at_entry_pct", "gt35_at_entry_pct",
         "slip_mean_bps", "delta_buy_slip_bps", "opp_expected_ret_pct", "delta_opp_loss_bps"]
    ].to_string(index=False))
    print("\n--- Ref T-1 ZT Pool (N=936, ask1..5 23.4w) ---")
    print(df_3s_ref.to_string(index=False))

    print("\n=== T4 Buy Delay Curve (S6.1 1m OPEN_DIRECT N=114) ===")
    print(df_1m_buy[["delay_sec", "stage", "n_filled", "fill_pct", "zt_lock_pct", "gt35_pct",
                     "slip_mean_bps", "filled_ret_mean_pct", "opp_expected_ret_pct", "delta_opp_loss_bps"]].to_string(index=False))

    print("\n=== T4 Bilateral Urgent Swap Ledger (W1 Sell + W3 Buy) ===")
    print(bilat[["scenario_id", "sell_wait_s", "eff_buy_delay_s", "sell_gain_vs_t0_bps",
                 "est_buy_cost_ref_bps", "est_buy_cost_1m_scaled_bps", "bilateral_net_ref_bps", "bilateral_net_1m_bps"]].to_string(index=False))


if __name__ == "__main__":
    main()
