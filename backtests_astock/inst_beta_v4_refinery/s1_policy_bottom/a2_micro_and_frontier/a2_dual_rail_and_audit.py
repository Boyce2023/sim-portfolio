#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
a2_dual_rail_and_audit.py
Compute exact:
  1. Selection & Exit & Trigger ablation tables from s1_a2_pareto_grid.csv.
  2. Daily-NAV / Annual-Rebal / Static-Subacct Dual-Rail Blends (30/50/80 bps).
  3. W1B major_policy_bottoms_trades_ledger.csv liquidity & slippage micro-audit.
  4. W567A + A2 Champion trade-level DtDefer, auction.db (2026-10-12 / 2026-11-05 09:25)
     order-book depth, 5m overlap, and top winner/loser extraction.
  5. Enrich s1_a2_frontier_report.json and remove temporary _tmp_w567a_*.csv files.
Zero yfinance, zero akshare, SQLite mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import resource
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
W1B_DIR = S1_DIR / "w1b_policy_llm_and_pm_leaders"
A2_DIR = S1_DIR / "a2_micro_and_frontier"

sys.path.insert(0, str(W567A_DIR))
sys.path.insert(0, str(A2_DIR))
from w567a_sim_engine import compute_metrics, simulate_policy_bottom
from a2_frontier_engine import A2Env, simulate_a2


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def impact_bps(order_wan: float, day_amt_yi: float, open_share: float = 0.08) -> float:
    if day_amt_yi <= 0 or not np.isfinite(day_amt_yi):
        return 999.0
    open_wan = day_amt_yi * 10000.0 * open_share
    part = order_wan / max(open_wan, 1.0)
    return float(min(1000.0, 5.0 + 150.0 * np.sqrt(part) + 250.0 * part))


def _cost_pair(bps: int) -> tuple[float, float]:
    if bps == 30:
        return 0.00125, 0.00175
    if bps == 50:
        return 0.00225, 0.00275
    if bps == 80:
        return 0.00375, 0.00425
    return (bps - 5) / 20000.0, (bps + 5) / 20000.0


def blend_nav_annual(env: A2Env, nav_a: np.ndarray, nav_b: np.ndarray, w_a: float) -> np.ndarray:
    """Strict causal annual-rebalanced portfolio NAV (rebalances on first trading day of each year)."""
    T = len(nav_a)
    nav_out = np.empty(T, dtype=np.float64)
    years = np.array([d[:4] for d in env.dates])
    val_a = w_a
    val_b = 1.0 - w_a
    prev_a = 1.0
    prev_b = 1.0
    for t in range(T):
        if t > 0 and years[t] != years[t - 1]:
            tot = val_a + val_b
            val_a = tot * w_a
            val_b = tot * (1.0 - w_a)
        ra = nav_a[t] / max(prev_a, 1e-12) - 1.0
        rb = nav_b[t] / max(prev_b, 1e-12) - 1.0
        val_a *= (1.0 + ra)
        val_b *= (1.0 + rb)
        nav_out[t] = val_a + val_b
        prev_a = nav_a[t]
        prev_b = nav_b[t]
    return nav_out


def blend_nav_daily(nav_a: np.ndarray, nav_b: np.ndarray, w_a: float) -> np.ndarray:
    pa = np.concatenate(([1.0], nav_a[:-1]))
    pb = np.concatenate(([1.0], nav_b[:-1]))
    ra = nav_a / np.maximum(pa, 1e-12) - 1.0
    rb = nav_b / np.maximum(pb, 1e-12) - 1.0
    return np.cumprod(1.0 + w_a * ra + (1.0 - w_a) * rb)


def summarize_blend(env: A2Env, sim_a: dict, sim_b: dict, w_a: float, mode: str = "annual") -> dict:
    if mode == "annual":
        nav = blend_nav_annual(env, sim_a["nav"], sim_b["nav"], w_a)
    elif mode == "daily":
        nav = blend_nav_daily(sim_a["nav"], sim_b["nav"], w_a)
    else:
        nav = w_a * sim_a["nav"] + (1.0 - w_a) * sim_b["nav"]

    ta = sim_a["trades"].copy()
    tb = sim_b["trades"].copy()
    if not ta.empty:
        ta["alloc_frac"] = ta["alloc_frac"].astype(float) * w_a
        ta["leg"] = "A"
    if not tb.empty:
        tb["alloc_frac"] = tb["alloc_frac"].astype(float) * (1.0 - w_a)
        tb["leg"] = "B"
    tr = pd.concat([x for x in (ta, tb) if not x.empty], ignore_index=True)
    if not tr.empty:
        tr = tr.sort_values(["entry_t", "leg"]).reset_index(drop=True)
    ad = np.maximum(sim_a["active_days"], sim_b["active_days"])
    sim_bl = {"nav": nav, "active_days": ad, "trades": tr}
    out = {}
    for k, d0, d1 in [
        ("IS_16_23", "2016-01-04", "2023-12-31"),
        ("IS_21_23", "2021-01-04", "2023-12-31"),
        ("OOS_24_26", "2024-01-02", "2026-11-26"),
        ("yr24", "2024-01-02", "2024-12-31"),
        ("yr25", "2025-01-02", "2025-12-31"),
        ("yr26", "2026-01-05", "2026-11-26"),
        ("Full_10Y", "2016-01-04", "2026-11-26"),
    ]:
        out[k] = compute_metrics(env, sim_bl, d0, d1)
    return out


def main() -> None:
    env = A2Env(W567A_DIR / "_cache", A2_DIR / "a2_cache")
    df_grid = pd.read_csv(A2_DIR / "s1_a2_pareto_grid.csv")
    df_tr = pd.read_csv(A2_DIR / "s1_a2_champion_trades.csv")
    rep_path = A2_DIR / "s1_a2_frontier_report.json"
    report = json.loads(rep_path.read_text(encoding="utf-8"))

    # =========================================================================
    # 1. ABLATION TABLES (Selection, Exit, Trigger)
    # =========================================================================
    s1_30 = df_grid[(df_grid["stage"] == "S1_SelFrontier") & (df_grid["cost_bps"] == 30)].copy()
    sel_grp = s1_30.groupby("archetype", sort=False).agg(
        n_cfg=("config_id", "count"),
        IS1623_wr_mean=("IS1623_wr", "mean"),
        IS2123_wr_mean=("IS2123_wr", "mean"),
        IS2123_ret_mean=("IS2123_ret", "mean"),
        OOS2426_wr_mean=("OOS2426_wr", "mean"),
        OOS2426_ret_mean=("OOS2426_ret", "mean"),
        yr24_ret_mean=("yr24_ret", "mean"),
        yr25_ret_mean=("yr25_ret", "mean"),
        yr26_ret_mean=("yr26_ret", "mean"),
        Full10Y_wr_mean=("Full10Y_wr", "mean"),
        Full10Y_ret_mean=("Full10Y_ret", "mean"),
        Full10Y_ex2_mean=("Full10Y_ex2", "mean"),
        Full10Y_wr_max=("Full10Y_wr", "max"),
        Full10Y_ret_max=("Full10Y_ret", "max"),
        n_wr80=("Full10Y_wr", lambda s: int((s >= 80.0).sum())),
    ).reset_index().sort_values("Full10Y_ret_mean", ascending=False)
    for col in sel_grp.columns:
        if col not in ("archetype", "n_cfg", "n_wr80"):
            sel_grp[col] = sel_grp[col].round(1)

    s12_30 = df_grid[df_grid["stage"].isin(["S1_SelFrontier", "S2_HeatEntry"]) & (df_grid["cost_bps"] == 30)].copy()
    ex_grp = s12_30.groupby("exit_mode", sort=False).agg(
        n_cfg=("config_id", "count"),
        IS1623_wr_mean=("IS1623_wr", "mean"),
        OOS2426_wr_mean=("OOS2426_wr", "mean"),
        OOS2426_ret_mean=("OOS2426_ret", "mean"),
        Full10Y_wr_mean=("Full10Y_wr", "mean"),
        Full10Y_ret_mean=("Full10Y_ret", "mean"),
        Full10Y_pl_med=("Full10Y_pl", "median"),
        Full10Y_hold_mean=("Full10Y_hold", "mean"),
        Full10Y_ex2_mean=("Full10Y_ex2", "mean"),
        Full10Y_mdd_mean=("Full10Y_mdd", "mean"),
        n_wr80=("Full10Y_wr", lambda s: int((s >= 80.0).sum())),
    ).reset_index().sort_values("Full10Y_ret_mean", ascending=False)
    for col in ex_grp.columns:
        if col not in ("exit_mode", "n_cfg", "n_wr80"):
            ex_grp[col] = ex_grp[col].round(2 if "pl" in col else 1)

    trig_grp = s1_30.groupby("trigger", sort=False).agg(
        n_cfg=("config_id", "count"),
        IS1623_wr_mean=("IS1623_wr", "mean"),
        OOS2426_wr_mean=("OOS2426_wr", "mean"),
        yr24_ret_mean=("yr24_ret", "mean"),
        yr25_ret_mean=("yr25_ret", "mean"),
        yr26_ret_mean=("yr26_ret", "mean"),
        Full10Y_wr_mean=("Full10Y_wr", "mean"),
        Full10Y_ret_mean=("Full10Y_ret", "mean"),
        Full10Y_ex2_mean=("Full10Y_ex2", "mean"),
        n_wr80=("Full10Y_wr", lambda s: int((s >= 80.0).sum())),
    ).reset_index().sort_values("Full10Y_ret_mean", ascending=False)
    for col in trig_grp.columns:
        if col not in ("trigger", "n_cfg", "n_wr80"):
            trig_grp[col] = trig_grp[col].round(1)

    # =========================================================================
    # 2. DUAL-RAIL BLENDS (Exact Daily / Annual-Rebal / Static-Split)
    # =========================================================================
    cfg_by_id = {ch["config_id"]: ch["cfg"] for ch in report["champions"]}
    blend_specs = [
        ("BLEND_60_V3ASYM_40_UA2BURST", "S2_V3Pol_Combo__D_20cm_Oversold__T1_Only_Slots_2_u65_g5__AsymTail_D10_P15_F8_T15_Heat", "S2R_F6_16__D_20cm_Oversold_to_UA2_InstLead_PrevMom20__ClusterRelay_Win5_DynSlot_1_2__RegAd_B7_W15_M30", 0.60),
        ("BLEND_60_UA3_40_UA2BURST", "S1_F6_01__UA3_InstGold_PMNewFace20__ClusterRelay_Win5_DynSlot_1_2__Fixed_20d", "S2R_F6_16__D_20cm_Oversold_to_UA2_InstLead_PrevMom20__ClusterRelay_Win5_DynSlot_1_2__RegAd_B7_W15_M30", 0.60),
        ("BLEND_50_S1NOTOX_50_F616S1", "S1_S1_EOD_ge60__D20_NoTox__ClusterRelay_Win5_DynSlot_1_2__AsymTail_D10_P12_F8_T15", "S2_F6_16__D_20cm_Oversold__T1_Only_Slots_1_u65_g5__RegAd_B7_W15_M30", 0.50),
        ("BLEND_50_V3ASYM_50_F616S1", "S2_V3Pol_Combo__D_20cm_Oversold__T1_Only_Slots_2_u65_g5__AsymTail_D10_P15_F8_T15_Heat", "S2_F6_16__D_20cm_Oversold__T1_Only_Slots_1_u65_g5__RegAd_B7_W15_M30", 0.50),
        ("BLEND_50_NOTOXV3_50_UA2BURST", "S2_V3Pol_Combo__D20_NoTox__T1_Only_Slots_2_u65_g5__AsymTail_D10_P15_F8_T15_Heat", "S2R_F6_16__D_20cm_Oversold_to_UA2_InstLead_PrevMom20__ClusterRelay_Win5_DynSlot_1_2__RegAd_B7_W15_M30", 0.50),
    ]
    blend_results = []
    for name, cid_a, cid_b, wa in blend_specs:
        ca, cb = cfg_by_id[cid_a], cfg_by_id[cid_b]
        rec = {"blend_id": name, "leg_a": cid_a, "leg_b": cid_b, "weight_a": wa, "weight_b": round(1.0 - wa, 2)}
        for bps in (30, 80):
            bc, sc = _cost_pair(bps)
            sa = simulate_a2(
                env, trigger_name=ca["trigger"], archetype=ca["archetype"], entry_mode=ca["entry_mode"],
                slot_mode=ca["slot_mode"], gap_lo=ca["gap_lo"], gap_hi=ca["gap_hi"],
                exit_mode=ca["exit_mode"], exit_params=ca.get("exit_params"),
                stage2_archetype=ca.get("stage2_archetype"), buy_cost=bc, sell_cost=sc,
                min_relay_up=ca.get("min_relay_up", 0.65), relay_gap=ca.get("relay_gap", 5),
            )
            sb = simulate_a2(
                env, trigger_name=cb["trigger"], archetype=cb["archetype"], entry_mode=cb["entry_mode"],
                slot_mode=cb["slot_mode"], gap_lo=cb["gap_lo"], gap_hi=cb["gap_hi"],
                exit_mode=cb["exit_mode"], exit_params=cb.get("exit_params"),
                stage2_archetype=cb.get("stage2_archetype"), buy_cost=bc, sell_cost=sc,
                min_relay_up=cb.get("min_relay_up", 0.65), relay_gap=cb.get("relay_gap", 5),
            )
            rec[f"annual_bps_{bps}"] = summarize_blend(env, sa, sb, wa, mode="annual")
            if bps == 30:
                rec["daily_bps_30"] = summarize_blend(env, sa, sb, wa, mode="daily")
                rec["static_bps_30"] = summarize_blend(env, sa, sb, wa, mode="static")
        blend_results.append(rec)

    # =========================================================================
    # 3. W567A RED-TEAM + W1B MICRO AUDIT + DTDEFER + AUCTION.DB + 5M CHECK
    # =========================================================================
    p_wm = A2_DIR / "_tmp_w567a_micro_audit.csv"
    p_ws = A2_DIR / "_tmp_w567a_stress_30_50_80.csv"
    w567a_micro = pd.read_csv(p_wm) if p_wm.exists() else pd.DataFrame(report["w567a_redteam_micro"])
    w567a_stress = pd.read_csv(p_ws) if p_ws.exists() else pd.DataFrame(report["w567a_redteam_stress"])
    if "dt_defer_trades" in w567a_micro.columns:
        w567a_micro = w567a_micro.drop(columns=["dt_defer_trades", "dt_defer_days_total"])

    # Re-run W567A Champions quickly to capture exact dt_defer_days
    with open(W567A_DIR / "w567a_champions_meta.json", encoding="utf-8") as f:
        w567a_meta = json.load(f)
    w567a_extra = {
        "rank": 6,
        "config_id": "V3Pol_Combo_D_20cm_Oversold_Fixed_10d",
        "cfg": {
            "trigger": "V3Pol_Combo", "archetype": "D_20cm_Oversold", "stage2_archetype": None,
            "entry_mode": "T1_Only", "slot_mode": "Slots_2", "gap_lo": -0.025, "gap_hi": 0.055,
            "exit_mode": "Fixed_10d", "exit_params": {}, "min_relay_up": 0.65, "relay_gap": 5,
        },
    }
    w567a_dt = []
    for item in w567a_meta + [w567a_extra]:
        c = item["cfg"]
        sim_w = simulate_policy_bottom(
            env, trigger_name=c["trigger"], archetype=c["archetype"], entry_mode=c["entry_mode"],
            slot_mode=c["slot_mode"], gap_lo=c["gap_lo"], gap_hi=c["gap_hi"],
            exit_mode=c["exit_mode"], exit_params=c.get("exit_params"),
            stage2_archetype=c.get("stage2_archetype"),
            min_relay_up=c.get("min_relay_up", 0.65), relay_gap=c.get("relay_gap", 5),
        )
        wt = sim_w["trades"]
        dt_cnt = int((wt["dt_defer_days"] > 0).sum()) if ("dt_defer_days" in wt and not wt.empty) else 0
        dt_days = int(wt["dt_defer_days"].sum()) if ("dt_defer_days" in wt and not wt.empty) else 0
        w567a_dt.append({"rank": item["rank"], "config_id": item["config_id"], "dt_defer_trades": dt_cnt, "dt_defer_days_total": dt_days})
    df_w567a_dt = pd.DataFrame(w567a_dt)
    w567a_micro = w567a_micro.merge(df_w567a_dt[["config_id", "dt_defer_trades", "dt_defer_days_total"]], on="config_id", how="left")

    # W1B major_policy_bottoms_trades_ledger.csv micro liquidity check
    w1b_df = pd.read_csv(W1B_DIR / "major_policy_bottoms_trades_ledger.csv")
    df5m = pd.read_parquet(DATA_DIR / "all_strategies_5m_complete_pit.parquet", columns=["c6", "date"]).drop_duplicates()
    pairs_5m = set(zip(df5m["c6"], df5m["date"]))

    con_au = sqlite3.connect(f"file:{DATA_DIR / 'auction/auction.db'}?mode=ro", uri=True)
    au_dates = set(r[0] for r in con_au.execute("SELECT DISTINCT date FROM snapf").fetchall())

    date_to_idx = {str(d): idx for idx, d in enumerate(env.dates)}
    ticker_to_col = {str(t): idx for idx, t in enumerate(env.tickers)}
    w1b_t0_amt, w1b_t1_amt, w1b_imp50, w1b_imp200, w1b_imp1000, w1b_zt1, w1b_5m, w1b_au = [], [], [], [], [], [], [], []
    for _, r in w1b_df.iterrows():
        j = ticker_to_col.get(str(r["ticker"]), -1)
        t0 = date_to_idx.get(str(r["signal_date"]), -1)
        t1 = date_to_idx.get(str(r["entry_date"]), -1)
        if j >= 0 and t0 >= 0 and t1 >= 0:
            a0 = float(env.amount_yi[t0, j])
            a1 = float(env.amount_yi[t1, j])
            zt1 = int(bool(env.is_zt_open[t1, j]))
        else:
            a0, a1, zt1 = np.nan, np.nan, 0
        w1b_t0_amt.append(a0)
        w1b_t1_amt.append(a1)
        w1b_imp50.append(impact_bps(50.0, a1))
        w1b_imp200.append(impact_bps(200.0, a1))
        w1b_imp1000.append(impact_bps(1000.0, a1))
        w1b_zt1.append(zt1)
        c6 = str(r["ticker"])[:6]
        w1b_5m.append(int((c6, str(r["signal_date"])) in pairs_5m or (c6, str(r["entry_date"])) in pairs_5m))
        w1b_au.append(int(str(r["entry_date"]) in au_dates))
    w1b_df["t0_amt_yi"] = w1b_t0_amt
    w1b_df["t1_amt_yi"] = w1b_t1_amt
    w1b_df["imp_50w_bps"] = w1b_imp50
    w1b_df["imp_200w_bps"] = w1b_imp200
    w1b_df["imp_1000w_bps"] = w1b_imp1000
    w1b_df["is_zt_open_t1"] = w1b_zt1
    w1b_df["has_5m"] = w1b_5m
    w1b_df["has_auction"] = w1b_au

    w1b_by_arch = w1b_df.groupby("archetype", sort=False).agg(
        n_trades=("ticker", "count"),
        t1_amt_min_yi=("t1_amt_yi", "min"),
        t1_amt_p20_yi=("t1_amt_yi", lambda s: float(np.nanpercentile(s, 20))),
        t1_amt_med_yi=("t1_amt_yi", "median"),
        t1_lt_1yi_cnt=("t1_amt_yi", lambda s: int((s < 1.0).sum())),
        zt_open_t1_cnt=("is_zt_open_t1", "sum"),
        imp_50w_med_bps=("imp_50w_bps", "median"),
        imp_200w_med_bps=("imp_200w_bps", "median"),
        imp_1000w_med_bps=("imp_1000w_bps", "median"),
    ).reset_index()
    for col in w1b_by_arch.columns:
        if col not in ("archetype", "n_trades", "t1_lt_1yi_cnt", "zt_open_t1_cnt"):
            w1b_by_arch[col] = w1b_by_arch[col].round(2 if "yi" in col else 1)

    w1b_overall = {
        "n_trades": int(len(w1b_df)),
        "t1_amt_min_yi": round(float(w1b_df["t1_amt_yi"].min()), 2),
        "t1_amt_p20_yi": round(float(np.nanpercentile(w1b_df["t1_amt_yi"], 20)), 2),
        "t1_amt_med_yi": round(float(w1b_df["t1_amt_yi"].median()), 2),
        "t1_lt_1yi_cnt": int((w1b_df["t1_amt_yi"] < 1.0).sum()),
        "zt_open_t1_cnt": int(w1b_df["is_zt_open_t1"].sum()),
        "imp_50w_med_bps": round(float(w1b_df["imp_50w_bps"].median()), 1),
        "imp_200w_med_bps": round(float(w1b_df["imp_200w_bps"].median()), 1),
        "imp_1000w_med_bps": round(float(w1b_df["imp_1000w_bps"].median()), 1),
        "has_5m_cnt": int(w1b_df["has_5m"].sum()),
        "has_auction_cnt": int(w1b_df["has_auction"].sum()),
    }

    # Check A2 champion trades 5m & auction overlap + auction 09:25 snapshot on 2026-10-12 & 2026-11-05
    a2_au_rows = []
    target_trades = df_tr[df_tr["entry_date"].isin(["2026-10-12", "2026-11-05"])][["role", "config_id", "ticker", "name", "signal_date", "entry_date", "entry_gap_pct", "ret", "t1_amt_yi", "imp_200w_bps"]].drop_duplicates(subset=["ticker", "entry_date"])
    target_codes = sorted(set(t[:6] for t in target_trades["ticker"]))
    au_map = {}
    if target_codes:
        ph = ",".join("?" for _ in target_codes)
        q = f"""
            SELECT code, date, ts, price, prevclose, vol, amount, bid1, bidsz1, ask1, asksz1
            FROM snapf
            WHERE date IN ('2026-10-12', '2026-11-05') AND code IN ({ph}) AND ts >= '09:25:01' AND ts <= '09:29:59'
            ORDER BY date, code, ts
        """
        for row in con_au.execute(q, target_codes).fetchall():
            key = (row[0], row[1])
            if key not in au_map:
                au_map[key] = row
    con_au.close()

    for _, r in target_trades.iterrows():
        c6 = str(r["ticker"])[:6]
        ed = str(r["entry_date"])
        au = au_map.get((c6, ed))
        if au is not None:
            _, _, ts, px, pc, vol, amt, b1, bsz1, a1, asz1 = au
            # Note: In snapf, amount is uniformly in 万元 (10k RMB); vol is shares for 688xxx and lots (手) otherwise.
            match_wan = round(float(amt), 1)
            bid1_wan = round(b1 * bsz1 * 100.0 / 10000.0, 1)
            ask1_wan = round(a1 * asz1 * 100.0 / 10000.0, 1)
            a2_au_rows.append({
                "entry_date": ed, "ticker": r["ticker"], "name": r["name"],
                "ts": ts, "au_price": px, "prevclose": pc,
                "au_gap_pct": round((px / pc - 1.0) * 100.0, 2) if pc > 0 else None,
                "open_match_wan": match_wan, "t1_amt_yi": r["t1_amt_yi"],
                "match_share_pct": round(100.0 * match_wan / (r["t1_amt_yi"] * 10000.0), 2) if r["t1_amt_yi"] > 0 else None,
                "bid1_wan": bid1_wan, "ask1_wan": ask1_wan,
            })

    # Check 5m overlap across ALL df_tr trades
    df_tr["has_5m"] = [int((str(t)[:6], str(sd)) in pairs_5m or (str(t)[:6], str(ed)) in pairs_5m) for t, sd, ed in zip(df_tr["ticker"], df_tr["signal_date"], df_tr["entry_date"])]
    df_tr["has_auction"] = [int(str(ed) in au_dates) for ed in df_tr["entry_date"]]

    # Champion trade summaries (winners, losers, dt_defer_days, 5m, auction)
    champ_trade_digests = {}
    for ch in report["champions"]:
        cid = ch["config_id"]
        sub = df_tr[df_tr["config_id"] == cid].copy()
        wins = sub.sort_values("ret", ascending=False).head(3)
        losses = sub[sub["ret"] <= 0].sort_values("ret", ascending=True).head(3)
        champ_trade_digests[cid] = {
            "n_trades": int(len(sub)),
            "has_5m_cnt": int(sub["has_5m"].sum()),
            "has_auction_cnt": int(sub["has_auction"].sum()),
            "dt_defer_trades": int((sub["dt_defer_days"] > 0).sum()) if "dt_defer_days" in sub else 0,
            "dt_defer_days_total": int(sub["dt_defer_days"].sum()) if "dt_defer_days" in sub else 0,
            "top_wins": [
                {"entry_date": str(x["entry_date"]), "ticker": str(x["ticker"]), "name": str(x["name"]), "ret_pct": round(float(x["ret"]) * 100, 2), "hold_days": int(x["hold_days"]), "reason": str(x["reason"]), "t1_amt_yi": float(x["t1_amt_yi"])}
                for _, x in wins.iterrows()
            ],
            "losses": [
                {"entry_date": str(x["entry_date"]), "ticker": str(x["ticker"]), "name": str(x["name"]), "ret_pct": round(float(x["ret"]) * 100, 2), "hold_days": int(x["hold_days"]), "reason": str(x["reason"]), "t1_amt_yi": float(x["t1_amt_yi"])}
                for _, x in losses.iterrows()
            ],
        }

    # Update report JSON & clean temporary files
    report["selection_ablation"] = sel_grp.to_dict(orient="records")
    report["exit_ablation"] = ex_grp.to_dict(orient="records")
    report["trigger_ablation"] = trig_grp.to_dict(orient="records")
    report["dual_rail_blends"] = blend_results
    report["w567a_redteam_micro"] = w567a_micro.to_dict(orient="records")
    report["w567a_redteam_stress"] = w567a_stress.to_dict(orient="records")
    report["w1b_micro_overall"] = w1b_overall
    report["w1b_micro_by_archetype"] = w1b_by_arch.to_dict(orient="records")
    report["auction_db_coverage"] = {
        "dates_cnt": len(au_dates), "date_min": min(au_dates), "date_max": max(au_dates),
        "samples_2026_1012_1105": a2_au_rows,
    }
    report["five_m_coverage"] = {
        "parquet_rows": 2538624, "dates_cnt": 1404,
        "a2_champion_trades_total": int(len(df_tr)), "a2_champion_trades_5m_overlap": int(df_tr["has_5m"].sum()),
        "w1b_trades_5m_overlap": int(w1b_df["has_5m"].sum()),
    }
    report["champion_trade_digests"] = champ_trade_digests

    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Remove _tmp_w567a_*.csv cleanly
    for p in ("_tmp_w567a_micro_audit.csv", "_tmp_w567a_stress_30_50_80.csv"):
        fp = A2_DIR / p
        if fp.exists():
            fp.unlink()

    # Print concise digest (<5KB)
    print(f"[AUDIT MERGE DONE] RSS={rss_mb()} MB")
    print("\n--- SELECTION ABLATION (S1_SelFrontier 30bps) ---")
    print(sel_grp[["archetype", "n_cfg", "IS1623_wr_mean", "IS2123_wr_mean", "OOS2426_wr_mean", "yr24_ret_mean", "yr25_ret_mean", "yr26_ret_mean", "Full10Y_wr_mean", "Full10Y_ret_mean", "Full10Y_ex2_mean", "n_wr80"]].to_string(index=False))
    print("\n--- EXIT ABLATION (S1+S2 30bps) ---")
    print(ex_grp[["exit_mode", "n_cfg", "IS1623_wr_mean", "OOS2426_wr_mean", "Full10Y_wr_mean", "Full10Y_ret_mean", "Full10Y_pl_med", "Full10Y_hold_mean", "Full10Y_ex2_mean", "Full10Y_mdd_mean", "n_wr80"]].to_string(index=False))
    print("\n--- TRIGGER ABLATION (S1 30bps) ---")
    print(trig_grp[["trigger", "n_cfg", "IS1623_wr_mean", "OOS2426_wr_mean", "yr24_ret_mean", "yr25_ret_mean", "yr26_ret_mean", "Full10Y_wr_mean", "Full10Y_ret_mean", "Full10Y_ex2_mean", "n_wr80"]].to_string(index=False))
    print("\n--- DUAL-RAIL BLENDS ---")
    for b in blend_results:
        a30 = b["annual_bps_30"]
        a80 = b["annual_bps_80"]
        st30 = b["static_bps_30"]
        print(
            f"{b['blend_id']}: "
            f"[Annual30] IS1623 WR={a30['IS_16_23']['wr_pct']}% Ret={a30['IS_16_23']['ret_pct']}% | "
            f"OOS2426 WR={a30['OOS_24_26']['wr_pct']}% Ret={a30['OOS_24_26']['ret_pct']}% | "
            f"24={a30['yr24']['ret_pct']}% 25={a30['yr25']['ret_pct']}% 26={a30['yr26']['ret_pct']}% | "
            f"10Y WR={a30['Full_10Y']['wr_pct']}% Ret={a30['Full_10Y']['ret_pct']}% ex2={a30['Full_10Y']['ex_top2_pct']}% MDD={a30['Full_10Y']['mdd_pct']}% Sharpe={a30['Full_10Y']['sharpe']} | "
            f"[Annual80] 10Y WR={a80['Full_10Y']['wr_pct']}% Ret={a80['Full_10Y']['ret_pct']}% 24={a80['yr24']['ret_pct']}% | "
            f"[Static30] 10Y Ret={st30['Full_10Y']['ret_pct']}% 24={st30['yr24']['ret_pct']}%"
        )
    print("\n--- W1B OVERALL & BY ARCHETYPE ---")
    print("W1B overall:", w1b_overall)
    print(w1b_by_arch.to_string(index=False))
    print("\n--- W567A DTDEFER ---")
    print(w567a_micro[["rank", "config_id", "n_trades", "t1_amt_min_yi", "t1_amt_med_yi", "imp_200w_med_bps", "imp_1000w_med_bps", "yz_skip_top5_rate_pct", "dt_defer_trades", "dt_defer_days_total"]].to_string(index=False))
    print("\n--- AUCTION.DB SAMPLES (2026-10-12 / 2026-11-05) ---")
    print(pd.DataFrame(a2_au_rows).to_string(index=False) if a2_au_rows else "None")
    print("\n--- CHAMPIONS FULL AUDIT TABLE (30/50/80 + MICRO) ---")
    for ch in report["champions"]:
        cid = ch["config_id"]
        s30 = ch["stress"]["bps_30"]
        s50 = ch["stress"]["bps_50"]
        s80 = ch["stress"]["bps_80"]
        dig = champ_trade_digests[cid]
        print(
            f"{ch['role']} | {cid} | n={ch['n_trades']} prom={ch['promoted_cnt']} dt={dig['dt_defer_trades']}/{dig['dt_defer_days_total']}d yz={ch['yz_skip_top5_pct']}% 5m={dig['has_5m_cnt']} au={dig['has_auction_cnt']} plat={ch['plateau_all_pos']} "
            f"| minAmt={ch['t1_amt_min_yi']} medAmt={ch['t1_amt_med_yi']} imp50={ch['imp_50w_med_bps']} imp200={ch['imp_200w_med_bps']} imp1000={ch['imp_1000w_med_bps']} "
            f"| 30bps:IS({s30['IS1623_wr']}%/{s30['IS1623_ret']}%) OOS({s30['OOS2426_wr']}%/{s30['OOS2426_ret']}%) 24={s30['yr24_ret']}% 25={s30['yr25_ret']}% 26={s30['yr26_ret']}% 10Y({s30['Full10Y_wr']}%/{s30['Full10Y_ret']}% ex2={s30['Full10Y_ex2']}% mdd={s30['Full10Y_mdd']}% pl={s30['Full10Y_pl']}) "
            f"| 50bps:10Y({s50['Full10Y_wr']}%/{s50['Full10Y_ret']}%) "
            f"| 80bps:IS({s80['IS1623_wr']}%/{s80['IS1623_ret']}%) OOS({s80['OOS2426_wr']}%/{s80['OOS2426_ret']}%) 10Y({s80['Full10Y_wr']}%/{s80['Full10Y_ret']}% ex2={s80['Full10Y_ex2']}%)"
        )


if __name__ == "__main__":
    main()
