#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_01_w2_vs_w4_c03.py — Forensic diff of W2 vs W4 C03_ELO_RET_VR5 contradiction."""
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
from _w2_step3_rankers import select_by_rule, _rk
from _w2_eval_engine import apply_cost_pct

# 1. Test pandas rank(na_option="bottom") behavior explicitly!
s_test = pd.Series([10.0, 20.0, np.nan, np.nan])
print("=== TEST _rk(na_option='bottom') ===")
print("Input:", s_test.tolist())
print("W2 _rk output:", _rk(s_test).tolist())
print("W4 rank(pct=True).fillna(0.5):", s_test.rank(pct=True).fillna(0.5).tolist())
print("Correct na_option='top' (NaN=worst):", (s_test.rank(method='average', na_option='top').to_numpy(float)/len(s_test)).tolist())

# 2. Load W2 context & run W2 C03_ELO_RET_VR5 on ZSXQ_FULL15 Top1 and C1_ZSXQ_FULL15 Top1
ctx = load_market_ctx()
df_tape = ctx["df"]
tape_2y = df_tape[df_tape["trade_date"] >= "2025-01-01"].copy()
d2i, c2j, bm = ctx["d2i"], ctx["c2j"], ctx["buyable_m"]
tape_by_dt = {}
for sd, g in tape_2y.groupby("trade_date"):
    if sd not in d2i or d2i[sd] + 1 >= bm.shape[0]:
        continue
    ti = d2i[sd]
    keep = [c in c2j and bm[ti + 1, c2j[c]] for c in g["code6"]]
    sub = g.loc[keep].copy()
    if not sub.empty:
        tape_by_dt[sd] = sub
l3_sets = {k: set(v) for k, v in ctx["l3_codes"].items()}

sigs_437 = build_signal_rows(ctx, "ZSXQ_FULL15", "Top1")
def pick_w2(sr):
    g = tape_by_dt.get(sr["trade_date"])
    if g is None: return None
    sub = g[g["code6"].isin(l3_sets[sr["l3_id"]])]
    return select_by_rule(sub, "C03_ELO_RET_VR5", top_k=1)

# Also test W2 with FIXED _rk (NaN -> bottom/worst, i.e. na_option="top" or fillna(-inf))
def pick_w2_fixed_nan(sr):
    g = tape_by_dt.get(sr["trade_date"])
    if g is None: return None
    sub = g[g["code6"].isin(l3_sets[sr["l3_id"]])]
    if sub.empty: return None
    def _rk_fix(s):
        return s.rank(method="average", na_option="top").to_numpy(float) / float(len(s))
    sc = 0.35 * _rk_fix(sub["wave_elo_score"]) + 0.35 * _rk_fix(sub["ret"]) + 0.30 * _rk_fix(sub["vr_5d"])
    idx = np.argsort(-sc, kind="mergesort")[:1]
    return sub["code6"].iloc[idx].tolist()

# Also test W2 with fillna(0.5) like W4
def pick_w2_fill05(sr):
    g = tape_by_dt.get(sr["trade_date"])
    if g is None: return None
    sub = g[g["code6"].isin(l3_sets[sr["l3_id"]])]
    if sub.empty: return None
    r1 = sub["wave_elo_score"].rank(pct=True).fillna(0.5).to_numpy(float)
    r2 = sub["ret"].rank(pct=True).fillna(0.5).to_numpy(float)
    r3 = sub["vr_5d"].rank(pct=True).fillna(0.5).to_numpy(float)
    sc = 0.35 * r1 + 0.35 * r2 + 0.30 * r3
    idx = np.argsort(-sc, kind="mergesort")[:1]
    return sub["code6"].iloc[idx].tolist()

recs_w2, _ = run_selector(ctx, sigs_437, pick_w2)
recs_w2_fix, _ = run_selector(ctx, sigs_437, pick_w2_fixed_nan)
recs_w2_f05, _ = run_selector(ctx, sigs_437, pick_w2_fill05)

# 3. Load W4 panel and replicate W4 06a_W2_C03_Top1
w4 = pd.read_parquet(BASE / "w4_cross_backtest/panel_track_stocks_2y.parquet")
g_rk_elo = w4.groupby(["trade_date", "tid"])["wave_elo_score"].rank(pct=True).fillna(0.5)
g_rk_ret = w4.groupby(["trade_date", "tid"])["ret_t0"].rank(pct=True).fillna(0.5)
g_rk_vr5 = w4.groupby(["trade_date", "tid"])["vr_5d"].rank(pct=True).fillna(0.5)
w4["c03_score"] = 0.35 * g_rk_elo + 0.35 * g_rk_ret + 0.30 * g_rk_vr5

u437 = w4[(w4["has_zsxq"]) & (w4["avail_days"] >= 15) & (w4["track_rank"] == 1) & (w4["buyable"])].copy()
w4_top1 = u437.sort_values(["trade_date", "tid", "c03_score"], ascending=[True, True, False]).groupby(["trade_date", "tid"], as_index=False).head(1)

# Compare day by day!
df_w2 = pd.DataFrame(recs_w2)[["trade_date", "l3_id", "picked_codes", "c1_buy", "max15_r0", "d5_r0", "d10_r0", "live_r0", "trk_live_r0", "live_h"]]
df_w4 = w4_top1[["trade_date", "tid", "code6", "c1_buy", "max15", "ret_d5", "ret_d10", "live_ret", "live_days", "wave_elo_score", "ret_t0", "vr_5d", "c03_score"]].rename(columns={"code6": "w4_code", "tid": "w4_tid"})

m = df_w2.merge(df_w4, on="trade_date", how="outer")
print(f"\n=== MERGE W2 vs W4 (437 days) ===")
print(f"Total merged rows: {len(m)}")
print(f"Same tid (l3_id == w4_tid): {(m['l3_id'] == m['w4_tid']).sum()} / {len(m)}")
print(f"Same picked stock: {(m['picked_codes'] == m['w4_code']).sum()} / {len(m)}")
print(f"Same tid & same stock: {((m['l3_id'] == m['w4_tid']) & (m['picked_codes'] == m['w4_code'])).sum()}")

# Check wave_elo_score NaN rate in W2 vs W4!
a1_2y = tape_2y[["trade_date", "code6", "wave_elo_score", "ret", "vr_5d"]].copy()
chk = u437.merge(a1_2y, on=["trade_date", "code6"], how="left", suffixes=("_w4", "_w2"))
print("\n=== FEATURE DIFF IN U437 (W4 panel vs A1 parquet) ===")
print("Rows in u437:", len(chk))
print("wave_elo_score NaN in W4:", chk["wave_elo_score_w4"].isna().mean()*100, "%")
print("wave_elo_score NaN in W2(a1):", chk["wave_elo_score_w2"].isna().mean()*100, "%")
both_we = chk.dropna(subset=["wave_elo_score_w4", "wave_elo_score_w2"])
print("wave_elo_score max abs diff (both non-null):", (both_we["wave_elo_score_w4"] - both_we["wave_elo_score_w2"]).abs().max())
print("wave_elo_score diff > 1e-4 count:", ((both_we["wave_elo_score_w4"] - both_we["wave_elo_score_w2"]).abs() > 1e-4).sum(), "/", len(both_we))
print("vr_5d NaN in W4:", chk["vr_5d_w4"].isna().mean()*100, "%, in W2:", chk["vr_5d_w2"].isna().mean()*100, "%")
both_vr = chk.dropna(subset=["vr_5d_w4", "vr_5d_w2"])
print("vr_5d max abs diff:", (both_vr["vr_5d_w4"] - both_vr["vr_5d_w2"]).abs().max())

# Check how many W2 C03 picks had NaN wave_elo_score!
w2_picks_feat = df_w2.merge(a1_2y, left_on=["trade_date", "picked_codes"], right_on=["trade_date", "code6"], how="left")
print("\n=== HOW MANY W2 C03 PICKS HAD NaN wave_elo_score?! ===")
print(f"W2 C03 picks with wave_elo_score NaN: {w2_picks_feat['wave_elo_score'].isna().sum()} / {len(w2_picks_feat)} ({w2_picks_feat['wave_elo_score'].isna().mean()*100:.1f}%)")
print(f"W2 C03 picks with vr_5d NaN: {w2_picks_feat['vr_5d'].isna().sum()} / {len(w2_picks_feat)}")
print("W2 C03 picks wave_elo_score NaN vs Non-NaN live_r0 mean:")
print(w2_picks_feat.groupby(w2_picks_feat["wave_elo_score"].isna())[["max15_r0", "d5_r0", "d10_r0", "live_r0", "trk_live_r0"]].agg(["count", "mean"]))

# Summarize 4 variants on 437d and C1 (243d) at 120 bps
def show_stats(label, recs):
    d = pd.DataFrame(recs)
    for tag, sub in [("437d", d), ("C1_243d", d[d["c1_buy"]])]:
        lv = sub["live_r0"].apply(lambda x: apply_cost_pct(x, 120.0))
        tlv = sub["trk_live_r0"].apply(lambda x: apply_cost_pct(x, 120.0))
        d5 = sub["d5_r0"].apply(lambda x: apply_cost_pct(x, 120.0))
        td5 = sub["trk_d5_r0"].apply(lambda x: apply_cost_pct(x, 120.0))
        d10 = sub["d10_r0"].apply(lambda x: apply_cost_pct(x, 120.0))
        td10 = sub["trk_d10_r0"].apply(lambda x: apply_cost_pct(x, 120.0))
        m15 = sub["max15_r0"]
        tm15 = sub["trk_max15_r0"]
        print(f"  {label:28s} [{tag:7s} n={len(sub):3d}] max15={m15.mean():+6.2f}({(m15-tm15).mean():+5.2f}) d5={d5.mean():+5.2f}({(d5-td5).mean():+5.2f}) d10={d10.mean():+5.2f}({(d10-td10).mean():+5.2f}) live={lv.mean():+5.2f}({(lv-tlv).mean():+5.2f})")

print("\n=== HEAD-TO-HEAD ABLATION OF W2 C03 RANKING BUG (120 bps) ===")
show_stats("W2_ORIG (na=bottom=BEST!)", recs_w2)
show_stats("W2_FIX_TOP (NaN=WORST)", recs_w2_fix)
show_stats("W2_FILL05 (NaN=0.5, like W4)", recs_w2_f05)

# Also check if W2 and W4 agree on live_r0 when they pick the SAME stock & SAME tid!
same = m[(m["l3_id"] == m["w4_tid"]) & (m["picked_codes"] == m["w4_code"])].copy()
print(f"\n=== SAME-STOCK RETURN & LIVE_EXIT CHECK (n={len(same)}) ===")
if len(same) > 0:
    print("max15 max diff:", (same["max15_r0"] - same["max15"]).abs().max())
    print("d5 max diff:", (same["d5_r0"] - same["ret_d5"]).abs().max())
    print("d10 max diff:", (same["d10_r0"] - same["ret_d10"]).abs().max())
    print("live max diff:", (same["live_r0"] - same["live_ret"]).abs().max())
    print("live_days max diff:", (same["live_h"] - same["live_days"]).abs().max())

# Check tid mismatch days!
diff_tid = m[m["l3_id"] != m["w4_tid"]]
print(f"\n=== TID MISMATCH DAYS (W2 ssot.l3_id_1 vs W4 rd_tids[0]): {len(diff_tid)} ===")
if len(diff_tid) > 0:
    print(diff_tid[["trade_date", "l3_id", "w4_tid", "picked_codes", "w4_code"]].head(15).to_string(index=False))
