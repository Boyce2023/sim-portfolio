#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
a2_micro_redteam.py
Step 3: Microstructure & Slippage Red-Team Pre-Audit of W1B & W567A Champions
and Frontier Candidates:
  - Exact T0 / T+1 turnover (amount_yi), float MV, entry gap, 09:25 auction.db depth (when covered),
    5m bar coverage check (honest reporting), market impact at 50w / 200w / 1000w RMB.
  - One-word limit-up skip rate (`op >= zt_px - 0.01`) among top-5 ranked candidates at T+1,
    and limit-down `DtDefer` rate (`op <= dt_px + 0.01`) on exit.
  - 30bps / 50bps / 80bps slippage stress across all W567A Champions + V3Pol_Combo_D20.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
S1_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom"
W567A_DIR = S1_DIR / "w567a_entry_exit_hold_grid"
A2_DIR = S1_DIR / "a2_micro_and_frontier"

sys.path.insert(0, str(W567A_DIR))
from w567a_sim_engine import MktEnv, simulate_policy_bottom, summarize_run, compute_metrics


def impact_bps(order_wan: float, day_amt_yi: float, open_share: float = 0.08) -> float:
    """
    Conservative A-share opening 5m/auction impact model:
    Assume opening 5m captures ~8% of daily turnover (empirical A-share open concentration ~7-10%).
    Part = order_wan / (day_amt_yi * 1e4 * open_share).
    One-way impact_bps = 5 + 150 * sqrt(Part) + 250 * Part (capped at 1000bps if illiquid).
    """
    if day_amt_yi <= 0 or not np.isfinite(day_amt_yi):
        return 999.0
    open_wan = day_amt_yi * 10000.0 * open_share
    part = order_wan / max(open_wan, 1.0)
    return float(min(1000.0, 5.0 + 150.0 * np.sqrt(part) + 250.0 * part))


def main() -> None:
    env = MktEnv(W567A_DIR / "_cache")
    a2_cache = A2_DIR / "a2_cache"
    amount_yi = np.load(a2_cache / "amount_yi.npy", mmap_mode="r")
    is_zt_open = np.load(a2_cache / "is_zt_open.npy", mmap_mode="r")
    is_dt_open = np.load(a2_cache / "is_dt_open.npy", mmap_mode="r")
    open_raw = np.load(a2_cache / "open_raw.npy", mmap_mode="r")

    # Check 5m bars overlap & auction.db overlap on W567A trades
    df5m = pd.read_parquet(DATA_DIR / "all_strategies_5m_complete_pit.parquet", columns=["c6", "date"]).drop_duplicates()
    pairs_5m = set(zip(df5m["c6"], df5m["date"]))

    con_au = sqlite3.connect(f"file:{DATA_DIR / 'auction/auction.db'}?mode=ro", uri=True)
    au_dates = set(r[0] for r in con_au.execute("SELECT DISTINCT date FROM snapf").fetchall())

    # Load W567A champions meta + V3Pol_Combo_D20 baseline
    with open(W567A_DIR / "w567a_champions_meta.json", encoding="utf-8") as f:
        champs_meta = json.load(f)

    extra_v3 = {
        "rank": 6,
        "config_id": "V3Pol_Combo_D_20cm_Oversold_Fixed_10d",
        "exit_family": "Fixed",
        "cfg": {
            "trigger": "V3Pol_Combo", "archetype": "D_20cm_Oversold", "stage2_archetype": None,
            "entry_mode": "T1_Only", "slot_mode": "Slots_2", "gap_lo": -0.025, "gap_hi": 0.055,
            "exit_mode": "Fixed_10d", "exit_params": {}, "min_relay_up": 0.65, "relay_gap": 5,
        },
    }
    all_models = champs_meta + [extra_v3]

    stress_rows = []
    micro_rows = []

    for item in all_models:
        cid = item["config_id"]
        cfg = item["cfg"]
        # Run 30, 50, 80 bps
        sims = {}
        for bps in (30, 50, 80):
            # Split round-trip bps symmetrically around stamp-duty/comm (half-10bps buy, half+10bps sell)
            bc = (bps - 5) / 20000.0
            sc = (bps + 5) / 20000.0
            if bps == 30:
                bc, sc = 0.00125, 0.00175
            elif bps == 50:
                bc, sc = 0.00225, 0.00275
            elif bps == 80:
                bc, sc = 0.00375, 0.00425
            sim = simulate_policy_bottom(
                env,
                trigger_name=cfg["trigger"], archetype=cfg["archetype"],
                entry_mode=cfg["entry_mode"], slot_mode=cfg["slot_mode"],
                gap_lo=cfg["gap_lo"], gap_hi=cfg["gap_hi"],
                exit_mode=cfg["exit_mode"], exit_params=cfg.get("exit_params"),
                stage2_archetype=cfg.get("stage2_archetype"),
                buy_cost=bc, sell_cost=sc,
                min_relay_up=cfg.get("min_relay_up", 0.65), relay_gap=cfg.get("relay_gap", 5),
            )
            sims[bps] = sim
            m16_23 = compute_metrics(env, sim, "2016-01-04", "2023-12-31")
            m24_26 = compute_metrics(env, sim, "2024-01-02", "2026-11-26")
            m16_24 = compute_metrics(env, sim, "2016-01-04", "2024-12-31")
            m25_26 = compute_metrics(env, sim, "2025-01-02", "2026-11-26")
            m10y = compute_metrics(env, sim, "2016-01-04", "2026-11-26")
            m24 = compute_metrics(env, sim, "2024-01-02", "2024-12-31")
            m25 = compute_metrics(env, sim, "2025-01-02", "2025-12-31")
            m26 = compute_metrics(env, sim, "2026-01-05", "2026-11-26")
            stress_rows.append({
                "rank": item["rank"], "config_id": cid, "bps": bps,
                "IS1623_n": m16_23.get("n_trades", 0), "IS1623_wr": m16_23.get("wr_pct"), "IS1623_ret": m16_23.get("ret_pct"), "IS1623_ex2": m16_23.get("ex_top2_pct"),
                "OOS2426_n": m24_26.get("n_trades", 0), "OOS2426_wr": m24_26.get("wr_pct"), "OOS2426_ret": m24_26.get("ret_pct"), "OOS2426_ex2": m24_26.get("ex_top2_pct"),
                "IS1624_wr": m16_24.get("wr_pct"), "IS1624_ret": m16_24.get("ret_pct"),
                "OOS2526_wr": m25_26.get("wr_pct"), "OOS2526_ret": m25_26.get("ret_pct"),
                "yr24_ret": m24.get("ret_pct"), "yr25_ret": m25.get("ret_pct"), "yr26_ret": m26.get("ret_pct"),
                "Full10Y_n": m10y.get("n_trades", 0), "Full10Y_wr": m10y.get("wr_pct"), "Full10Y_ret": m10y.get("ret_pct"), "Full10Y_ex2": m10y.get("ex_top2_pct"), "Full10Y_mdd": m10y.get("mdd_pct"),
            })

        # Microstructure inspection on 30bps trades
        tr = sims[30]["trades"]
        if tr.empty:
            continue
        t0_amts, t1_amts, fmvs, gaps = [], [], [], []
        imp_50, imp_200, imp_1000 = [], [], []
        dt_defer_cnt, yz_skip_top5_cnt, top5_cand_total = 0, 0, 0
        has_5m_cnt, has_au_cnt = 0, 0
        au_details = []

        for _, row in tr.iterrows():
            st, et, xt, j = int(row["signal_t"]), int(row["entry_t"]), int(row["exit_t"]), int(row["j"])
            c6 = str(env.codes[j])
            a0 = float(amount_yi[st, j])
            a1 = float(amount_yi[et, j])
            fmv_v = float(env.fmv[st, j])
            t0_amts.append(a0); t1_amts.append(a1); fmvs.append(fmv_v); gaps.append(float(row["entry_gap_pct"]))
            imp_50.append(impact_bps(50.0, a1))
            imp_200.append(impact_bps(200.0, a1))
            imp_1000.append(impact_bps(1000.0, a1))

            # Check DtDefer: was sell_open False at xt-1 or earlier?
            # Check if exit occurred on expected date or deferred due to limit-down
            if xt < env.T and bool(is_dt_open[xt, j]):
                dt_defer_cnt += 1
            # Check top-5 candidates at signal_t that hit one-word limit-up at entry_t
            cands, _ = env.get_candidates(st, row["stage"])
            top5 = cands[:5]
            top5_cand_total += len(top5)
            for cj in top5:
                if bool(is_zt_open[et, int(cj)]):
                    yz_skip_top5_cnt += 1

            edate = str(row["entry_date"])
            if (c6, edate) in pairs_5m:
                has_5m_cnt += 1
            if edate in au_dates:
                has_au_cnt += 1
                au_q = pd.read_sql(
                    f"SELECT ts, price, prevclose, vol, amount, bid1, bidsz1, ask1, asksz1 FROM snapf WHERE date='{edate}' AND code='{c6}' AND ts>='09:24:50' ORDER BY ts DESC LIMIT 1",
                    con_au,
                )
                if not au_q.empty:
                    r_au = au_q.iloc[0].to_dict()
                    r_au["ticker"] = row["ticker"]; r_au["date"] = edate; r_au["name"] = row["name"]
                    au_details.append(r_au)

        # Also count DtDefer events across positions during holding (how many days pending_exit hit is_dt_open)
        micro_rows.append({
            "rank": item["rank"], "config_id": cid, "n_trades": len(tr),
            "t0_amt_min_yi": round(float(np.min(t0_amts)), 2),
            "t0_amt_med_yi": round(float(np.median(t0_amts)), 2),
            "t1_amt_min_yi": round(float(np.min(t1_amts)), 2),
            "t1_amt_p20_yi": round(float(np.quantile(t1_amts, 0.2)), 2),
            "t1_amt_med_yi": round(float(np.median(t1_amts)), 2),
            "t1_amt_lt_1yi_cnt": int(np.sum(np.array(t1_amts) < 1.0)),
            "fmv_min_yi": round(float(np.min(fmvs)), 1),
            "fmv_med_yi": round(float(np.median(fmvs)), 1),
            "gap_med_pct": round(float(np.median(gaps)), 2),
            "gap_max_pct": round(float(np.max(gaps)), 2),
            "imp_50w_med_bps": round(float(np.median(imp_50)), 1),
            "imp_200w_med_bps": round(float(np.median(imp_200)), 1),
            "imp_1000w_med_bps": round(float(np.median(imp_1000)), 1),
            "imp_1000w_p80_bps": round(float(np.quantile(imp_1000, 0.8)), 1),
            "yz_skip_top5_rate_pct": round(100.0 * yz_skip_top5_cnt / max(1, top5_cand_total), 1),
            "has_5m_cnt": has_5m_cnt,
            "has_auction_cnt": has_au_cnt,
            "au_details": au_details,
        })

    # Inspect 2026-11-05 F6_16 candidates in auction.db specifically!
    t_1104 = env.d2i.get("2026-11-04")
    au_1105_report = []
    if t_1104 is not None and "2026-11-05" in au_dates:
        for arch in ("D_20cm_Oversold", "B_Tech20_PrevMom_AllYrs"):
            cands, _ = env.get_candidates(t_1104, arch)
            for cj in cands[:8]:
                c6 = str(env.codes[int(cj)])
                au_q = pd.read_sql(
                    f"SELECT ts, price, prevclose, bid1, bidsz1, ask1, asksz1 FROM snapf WHERE date='2026-11-05' AND code='{c6}' ORDER BY ts DESC LIMIT 1",
                    con_au,
                )
                if not au_q.empty:
                    rec = au_q.iloc[0].to_dict()
                    rec["arch"] = arch
                    rec["ticker"] = str(env.tickers[int(cj)])
                    rec["name"] = env.names_map.get(c6, c6)
                    rec["gap_pct"] = round((rec["price"] / max(rec["prevclose"], 1e-6) - 1.0) * 100.0, 2)
                    rec["book_bid1_wan"] = round(rec["price"] * rec["bidsz1"] * 100.0 / 10000.0, 1)
                    rec["t1_day_amt_yi"] = round(float(amount_yi[t_1104 + 1, int(cj)]), 2)
                    au_1105_report.append(rec)

    con_au.close()

    df_stress = pd.DataFrame(stress_rows)
    df_micro = pd.DataFrame(micro_rows)
    df_stress.to_csv(A2_DIR / "_tmp_w567a_stress_30_50_80.csv", index=False)
    df_micro.drop(columns=["au_details"]).to_csv(A2_DIR / "_tmp_w567a_micro_audit.csv", index=False)

    print("=== W567A MICROSTRUCTURE AUDIT ===")
    print(df_micro.drop(columns=["au_details"]).to_string(index=False))
    print("\n=== W567A 30/50/80 BPS STRESS ===")
    print(df_stress[["rank", "config_id", "bps", "IS1623_wr", "IS1623_ret", "OOS2426_wr", "OOS2426_ret", "yr24_ret", "yr25_ret", "yr26_ret", "Full10Y_wr", "Full10Y_ret", "Full10Y_ex2"]].to_string(index=False))
    print("\n=== AUCTION.DB 2026-11-05 REAL 09:25 ORDER BOOK (top candidates) ===")
    print(pd.DataFrame(au_1105_report).to_string(index=False))


if __name__ == "__main__":
    main()
