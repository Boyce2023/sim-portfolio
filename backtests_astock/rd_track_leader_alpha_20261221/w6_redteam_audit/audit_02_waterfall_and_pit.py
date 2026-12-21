#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_02_waterfall_and_pit.py — Complete W2 vs W4 waterfall, wave_elo PIT check, A1 PIT check."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
BASE = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"
sys.path.insert(0, str(BASE / "w2_astock_top1"))

from _w2_data_loader import load_market_ctx
from _w2_step2_helpers import build_signal_rows, run_selector
from _w2_eval_engine import apply_cost_pct, simulate_rotation

# 1. Inspect stock_wave_elo_pit_5y.parquet structure!
elo = pd.read_parquet(ROOT / "sim-portfolio/data/mainline_master/stock_wave_elo_pit_5y.parquet")
print("=== 1. stock_wave_elo_pit_5y.parquet STRUCTURE ===")
print("Shape:", elo.shape, "Cols:", elo.columns.tolist())
print("as_of_date min/max/nunique:", elo["as_of_date"].min(), elo["as_of_date"].max(), elo["as_of_date"].nunique())
dups = elo.duplicated(subset=["as_of_date", "code6"]).sum()
print("Duplicate (as_of_date, code6) rows:", dups, f"({dups/len(elo)*100:.2f}%)")
per_dt = elo.groupby("as_of_date")["code6"].nunique()
print("Stocks per as_of_date: min=", per_dt.min(), "med=", per_dt.median(), "max=", per_dt.max())
print("Sample last 5 as_of_dates & counts:", per_dt.tail(5).to_dict())

# 2. Exact waterfall from W2 C03 to W4 06a_W2_C03_Top1
ctx = load_market_ctx()
w4 = pd.read_parquet(BASE / "w4_cross_backtest/panel_track_stocks_2y.parquet")
a1 = ctx["df"][ctx["df"]["trade_date"] >= "2025-01-01"].copy()

# Check W4's exact 06a numbers first
w4_res = pd.read_csv(BASE / "w4_cross_backtest/w4_cross_matrix_results.csv")
w4_slots = pd.read_csv(BASE / "w4_cross_backtest/w4_slot_rotation_d15.csv")
print("\n=== 2. PUBLISHED W4 06a/06b NUMBERS ===")
print(w4_res[(w4_res["universe"].isin(["zsxq_full15_top1", "zsxq_c1_top1"])) & (w4_res["strategy"].isin(["01_Track_EW_Base", "06a_W2_C03_Top1", "06b_Research_CleanBase_x_C03Top1"]))][
    ["universe", "strategy", "n_days", "max15_0bps", "max15_ex_trk_pp", "d5_net", "d5_ex_trk", "d10_net", "d10_ex_trk", "live_net", "live_ex_trk"]
].to_string(index=False))
print(w4_slots[(w4_slots["universe"].isin(["zsxq_full15_top1", "zsxq_c1_top1"])) & (w4_slots["strategy"].isin(["01_Track_EW_Base", "06a_W2_C03_Top1", "06b_Research_CleanBase_x_C03Top1"]))][
    ["universe", "strategy", "s1_n_trades", "s1_ret_pct", "s1_mdd_pct", "s2_n_trades", "s2_ret_pct", "s2_mdd_pct"]
].to_string(index=False))

# Check W2 published C03 numbers
w2_res = pd.read_csv(BASE / "w2_astock_top1/w2_task3_youzi_rankers_summary.csv")
print("\n=== 3. PUBLISHED W2 C03 NUMBERS ===")
print(w2_res[(w2_res["scope"].isin(["ZSXQ_FULL15", "C1_ZSXQ_FULL15"])) & (w2_res["mode"]=="Top1") & (w2_res["year"]=="2Y") & (w2_res["bps"]==120) & (w2_res["strat"].isin(["00_TRACK_EW", "C03_ELO_RET_VR5"])) & (w2_res["horizon"].isin(["max15", "d5", "d10", "live"]))][
    ["scope", "strat", "horizon", "n_days", "mean", "ex_trk", "rot1_n", "rot1_nav", "rot2_n", "rot2_nav"]
].to_string(index=False))

# Step-by-step waterfall on W4's EXACT panel (zsxq_full15_top1 & zsxq_c1_top1)!
# Merge A1's wave_elo_score & ret into W4 panel to isolate every single factor!
u_all = w4[(w4["has_zsxq"]) & (w4["avail_days"] >= 15) & (w4["track_rank"] == 1)].copy()
u_all = u_all.merge(a1[["trade_date", "code6", "wave_elo_score", "ret"]], on=["trade_date", "code6"], how="left", suffixes=("", "_a1"))

# Check if ret_t0 vs ret*100 differs at all!
diff_ret = (u_all["ret_t0"] - u_all["ret"] * 100.0).abs().max()
print(f"\nMax abs diff between W4 ret_t0 and A1 ret*100: {diff_ret:.6f}")

def eval_w4_variant(df_in: pd.DataFrame, score_fn, pre_filter_buyable: bool, label: str, mask_col: str | None = None):
    d = df_in.copy()
    if pre_filter_buyable:
        d = d[d["buyable"]].copy()
    d["_sc"] = score_fn(d)
    if not pre_filter_buyable:
        d = d[d["buyable"]].copy()
    if mask_col is not None:
        d = d[d[mask_col]].copy()
    # Pick top 1 per (trade_date, tid)
    picks = d.sort_values(["trade_date", "tid", "_sc"], ascending=[True, True, False], kind="mergesort").groupby(["trade_date", "tid"], as_index=False).head(1)
    # Track EW live & d5 & d10 on same days
    buy_all = df_in[df_in["buyable"]]
    # Compute base live_ret from W4's basket curve logic
    c_cols = [f"c{h:02d}" for h in range(1, 16)]
    base_map = {}
    for dt, g in buy_all.groupby("trade_date"):
        curve = np.nanmean(g[c_cols].to_numpy(float), axis=0)
        nav = 1.0 + curve / 100.0
        eh = 14
        for h in range(5, 15):
            if (nav[h] < nav[h-4:h+1].mean()) and (nav[h-1] < nav[h-5:h].mean()):
                eh = h; break
        base_map[dt] = (float(np.nanmax(curve)), float(curve[4]), float(curve[9]), float(curve[eh]))
    picks["b_m15"] = picks["trade_date"].map(lambda x: base_map[x][0])
    picks["b_d5"] = picks["trade_date"].map(lambda x: base_map[x][1])
    picks["b_d10"] = picks["trade_date"].map(lambda x: base_map[x][2])
    picks["b_live"] = picks["trade_date"].map(lambda x: base_map[x][3])
    for tag, sub in [("437d", picks), ("C1  ", picks[picks["c1_buy"]])]:
        cost = 1.20
        m15, bm15 = sub["max15"].mean(), sub["b_m15"].mean()
        d5, bd5 = (sub["ret_d5"] - cost).mean(), (sub["b_d5"] - cost).mean()
        d10, bd10 = (sub["ret_d10"] - cost).mean(), (sub["b_d10"] - cost).mean()
        lv, blv = (sub["live_ret"] - cost).mean(), (sub["b_live"] - cost).mean()
        print(f"  {label:42s} [{tag} n={len(sub):3d}] m15={m15:+5.2f}({m15-bm15:+5.2f}) d5={d5:+5.2f}({d5-bd5:+5.2f}) d10={d10:+5.2f}({d10-bd10:+5.2f}) live={lv:+5.2f}({lv-blv:+5.2f})")

print("\n=== 4. COMPLETE WATERFALL: W4 06a -> W2 C03 (120 bps, W4 panel) ===")
# Step A: Exact W4 06a (broken 84.5%-NaN elo, fillna(0.5), rank BEFORE buyable)
def sc_w4_orig(d):
    g = d.groupby(["trade_date", "tid"])
    return 0.35*g["wave_elo_score"].rank(pct=True).fillna(0.5) + 0.35*g["ret_t0"].rank(pct=True).fillna(0.5) + 0.30*g["vr_5d"].rank(pct=True).fillna(0.5)

# Step B: Still broken elo, rank AFTER buyable
# Step C: Fixed A1 elo (26.7%-NaN), fillna(0.5), rank BEFORE buyable
def sc_a1_fill05(d):
    g = d.groupby(["trade_date", "tid"])
    return 0.35*g["wave_elo_score_a1"].rank(pct=True).fillna(0.5) + 0.35*g["ret_t0"].rank(pct=True).fillna(0.5) + 0.30*g["vr_5d"].rank(pct=True).fillna(0.5)

# Step D: Fixed A1 elo, na_option="top" (NaN = WORST, true high-elo!), rank AFTER buyable
def sc_a1_nan_worst(d):
    def _r(s): return s.rank(method="average", na_option="top") / len(s)
    g = d.groupby(["trade_date", "tid"])
    return 0.35*g["wave_elo_score_a1"].transform(_r) + 0.35*g["ret_t0"].transform(_r) + 0.30*g["vr_5d"].transform(_r)

# Step E: Fixed A1 elo, W2 BUGGY na_option="bottom" (NaN = BEST!), rank AFTER buyable
def sc_w2_buggy_nan_best(d):
    def _r(s): return s.rank(method="average", na_option="bottom") / len(s)
    g = d.groupby(["trade_date", "tid"])
    return 0.35*g["wave_elo_score_a1"].transform(_r) + 0.35*g["ret_t0"].transform(_r) + 0.30*g["vr_5d"].transform(_r)

# Step F: Pure RET + VR5 (drop wave_elo completely!)
def sc_ret_vr5_only(d):
    g = d.groupby(["trade_date", "tid"])
    return 0.50*g["ret_t0"].rank(pct=True).fillna(0.5) + 0.50*g["vr_5d"].rank(pct=True).fillna(0.5)

# Step G: Inverted wave_elo (LOW/NO elo = BEST) + RET + VR5
def sc_inv_elo_ret_vr5(d):
    def _r_inv(s): return (-s).rank(method="average", na_option="bottom") / len(s) # NaN=highest, lowest elo=next highest!
    def _r(s): return s.rank(method="average", na_option="top") / len(s)
    g = d.groupby(["trade_date", "tid"])
    return 0.35*g["wave_elo_score_a1"].transform(_r_inv) + 0.35*g["ret_t0"].transform(_r) + 0.30*g["vr_5d"].transform(_r)

eval_w4_variant(u_all, sc_w4_orig, False, "A: W4_06a_orig (84.5%NaN elo, pre-buy)")
eval_w4_variant(u_all, sc_w4_orig, True,  "B: W4_broken_elo, post-buyable")
eval_w4_variant(u_all, sc_a1_fill05, False, "C: A1_elo + fill0.5, pre-buyable")
eval_w4_variant(u_all, sc_a1_fill05, True,  "D: A1_elo + fill0.5, post-buyable")
eval_w4_variant(u_all, sc_a1_nan_worst, True, "E: A1_elo + NaN=WORST (true high-elo)")
eval_w4_variant(u_all, sc_w2_buggy_nan_best, True, "F: W2_BUG (A1_elo + NaN=BEST!)")
eval_w4_variant(u_all, sc_ret_vr5_only, True, "G: NO_ELO (0.5*ret + 0.5*vr5)")
eval_w4_variant(u_all, sc_inv_elo_ret_vr5, True, "H: INV_ELO (NaN/low elo + ret + vr5)")

# Also check CleanBase x each variant!
u_all["res_clean_base"] = (~u_all["bad_earn_90d"]) & (~u_all["is_microcap_pit"].fillna(False)) & (~u_all["is_megacap_pit"].fillna(False))
print("\n=== 5. CLEANBASE x C03 VARIANTS (120 bps) ===")
eval_w4_variant(u_all, sc_w4_orig, False, "W4_06b (CleanBase x W4 broken elo)", "res_clean_base")
eval_w4_variant(u_all, sc_a1_fill05, True, "CleanBase x A1_elo fill0.5", "res_clean_base")
eval_w4_variant(u_all, sc_a1_nan_worst, True, "CleanBase x A1_elo NaN=WORST", "res_clean_base")
eval_w4_variant(u_all, sc_w2_buggy_nan_best, True, "CleanBase x W2_BUG NaN=BEST", "res_clean_base")
eval_w4_variant(u_all, sc_ret_vr5_only, True, "CleanBase x NO_ELO (ret+vr5)", "res_clean_base")

# 6. Check W4 06a single-slot vs W2 single-slot/dual-slot rotation discrepancy!
print("\n=== 6. CHECK ROTATION EXIT_H / HOLD_DAYS DIFFERENCE ===")
print("W2 simulate_rotation: free_ti[s] = int(r[exit_ti_col]) where exit_ti = ti_sig + 1 + live_h; next buy elig: free_ti[s] < ti_buy -> ti_buy >= exit_ti + 1")
print("W4 simulate_slot_rotation: free_idx[s] = buy_i + hold_d = (ti_sig+1) + (exit_h+1) = exit_ti + 1; next buy elig: free_idx[s] <= buy_i -> buy_i >= exit_ti + 1 (SAME!)")
