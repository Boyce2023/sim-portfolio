#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
import json, pickle, sys
import numpy as np
import pandas as pd
sys.dont_write_bytecode = True
OUT = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_intraday_sell_deepening_20261203"
sys.path.insert(0, OUT)
import intraday_sell_engine as ise
import step2b_blind_oos_and_robustness as s2b

r2a = json.load(open(f"{OUT}/_cache/step2a_is_results.json"))
print("=== STEP 2A TOP IS BY STRATEGY ===")
for st in ("3to4", "20cm", "high", "1to2", "2to3", "4to5", "fangong"):
    print(f"-- {st} --")
    rows = sorted(r2a[st], key=lambda x: (x["nav"], x["calmar"]), reverse=True)
    # include baselines + top 10
    seen = set()
    show = []
    for r in r2a[st]:
        if r["spec_id"].startswith("0"):
            show.append(r); seen.add(r["spec_id"])
    for r in rows:
        if r["spec_id"] not in seen:
            show.append(r); seen.add(r["spec_id"])
        if len(show) >= 12:
            break
    for r in show:
        if st == "fangong":
            print(f"  {r['spec_id']:32s} wr={r['wr']:5.1f} nav={r['nav']:6.3f} ex9={r['ex924_nav']:6.3f} u22={r['u22_nav']:6.3f} sh={r['sharpe']:4.2f}")
        else:
            print(f"  {r['spec_id']:32s} n={r['n']:2d} wr={r['wr']:5.1f} nav={r['nav']:7.3f} ew={r['ew_nav']:7.3f} mdd={r['mdd']:5.1f} cal={r['calmar']:5.2f}")

c = pickle.load(open(f"{OUT}/_cache/research_assets_full.pkl", "rb"))

print("\n=== 1. CHECK 20CM skip_b4 AND AMFade PERTURBATION + TRAIL+AMFADE ===")
for sid, cfg in [
    ("00_Base", {}),
    ("Trail_1315_skipb4", {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}, "skip_b4": True}),
    ("Trail_1315_ALL", {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}),
    ("AMFade_pk5_d35_ALL", {"am_fade": {"t_start": 1000, "t_end": 1130, "pk_min": 0.05, "drop_pk": 0.035, "vwap_req": True, "raw_scale": True}}),
    ("Trail1315_plus_AMFade", {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}, "am_fade": {"t_start": 1000, "t_end": 1130, "pk_min": 0.05, "drop_pk": 0.035, "vwap_req": True, "raw_scale": True}}),
]:
    w, _, _ = s2b.eval_full_windows("20cm", sid, cfg, c, True, 0.0030)
    print(f"  {sid:24s} | IS={w['IS_21_24']['nav']:6.2f}x | OOS={w['OOS_25_26']['nav']:5.2f}x (25:{w['Y2025']['nav']:.2f} 26:{w['Y2026']['nav']:.2f}) | FULL={w['FULL_5Y']['nav']:7.2f}x mdd={w['FULL_5Y']['mdd_pct']:.2f}% cal={w['FULL_5Y']['calmar']:.2f}")

# AMFade perturbation grid
am_grid = [
    {"am_fade": {"t_start": 1000, "t_end": te, "pk_min": pk/100.0, "drop_pk": dd/100.0, "vwap_req": True, "raw_scale": True}}
    for te in (1115, 1130) for pk in (4, 5, 6, 7) for dd in (3.0, 3.5, 4.5)
]
b20, _, _ = s2b.eval_full_windows("20cm", "base", {}, c, True, 0.0030)
ok_is = ok_oos = ok_full = 0
for g in am_grid:
    wg, _, _ = s2b.eval_full_windows("20cm", "g", g, c, True, 0.0030)
    ok_is += wg["IS_21_24"]["nav"] > b20["IS_21_24"]["nav"]
    ok_oos += wg["OOS_25_26"]["nav"] > b20["OOS_25_26"]["nav"]
    ok_full += wg["FULL_5Y"]["nav"] > b20["FULL_5Y"]["nav"]
print(f"  AMFade Perturb (grid={len(am_grid)}): beat_IS={ok_is}/{len(am_grid)}, beat_OOS={ok_oos}/{len(am_grid)}, beat_FULL={ok_full}/{len(am_grid)}")

print("\n=== 2. 3TO4 DIFFS & PERTURBATION FOR ImmStrip_Risk1, Reopen_k2_vwap, G1345_tight ===")
b34_w, _, b34_raw = s2b.eval_full_windows("3to4", "base", {}, c, True, 0.0030)
for sid, cfg in [
    ("VwapBrk_1100_k4_neg", {"vwap_brk": {"t_start": 1100, "k_bars": 4, "max_cur_pct": 0.00}}),
    ("ImmStrip_Risk1", {"strip_imm": {"risk_thr": 1}}),
    ("Reopen_k2_vwap", {"reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}}),
    ("G1345_tight_065_080", {"guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}),
    ("Combo_Imm_Reopen", {"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}}),
    ("Combo_Imm_Reopen_G6580", {"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}),
]:
    w, _, n_raw = s2b.eval_full_windows("3to4", sid, cfg, c, True, 0.0030)
    m = b34_raw.merge(n_raw, on=["buy_date", "code6"], suffixes=("_b", "_n"))
    chg = m[(m["net_ret_n"] - m["net_ret_b"]).abs() > 1e-4]
    print(f"  {sid:24s} | n_chg={len(chg):2d} (IS={(chg['buy_date']<='2024-12-31').sum()} OOS={(chg['buy_date']>='2025-01-01').sum()}) | IS={w['IS_21_24']['nav']:6.2f}x OOS={w['OOS_25_26']['nav']:5.2f}x (25:{w['Y2025']['nav']:.2f} 26:{w['Y2026']['nav']:.2f}) FULL={w['FULL_5Y']['nav']:7.2f}x Cal={w['FULL_5Y']['calmar']:.2f}")
    if len(chg) <= 12:
        for r in chg.itertuples(index=False):
            print(f"    {r.buy_date} {r.code6} {r.name_b:6s}: {r.exit_reason_b}({r.exit_date_b} {r.exit_hhmm_b}) {r.net_ret_b*100:+6.2f}% -> {r.exit_reason_n}({r.exit_date_n} {r.exit_hhmm_n}) {r.net_ret_n*100:+6.2f}% (d={(r.net_ret_n-r.net_ret_b)*100:+.2f}pp)")
    elif sid == "VwapBrk_1100_k4_neg":
        oos_c = chg[chg["buy_date"] >= "2025-01-01"]
        print(f"    OOS mean diff={(oos_c['net_ret_n']-oos_c['net_ret_b']).mean()*100:+.2f}pp | neg={(oos_c['net_ret_n']<oos_c['net_ret_b']).sum()}/{len(oos_c)}")
        for r in oos_c.sort_values("buy_date").itertuples(index=False):
            print(f"    OOS {r.buy_date} {r.code6} {r.name_b:6s}: {r.net_ret_b*100:+6.2f}% -> {r.net_ret_n*100:+6.2f}% (d={(r.net_ret_n-r.net_ret_b)*100:+.2f}pp)")

print("\n=== 3. 3TO4 G1345 & Reopen & 2TO3 Z_G1345 PERTURBATION ===")
g34_grid = [
    {"guard": {"t_start": ts, "arm": arm/100.0, "floor_0": f0/100.0, "floor_risk": fr/100.0}, "override_base_guard": True}
    for ts in (1330, 1345, 1400) for arm in (8.0, 8.5, 9.0) for f0, fr in [(5.5, 7.5), (6.0, 7.5), (6.5, 8.0), (7.0, 8.5)]
]
ok_is=ok_oos=ok_full=0
for g in g34_grid:
    wg, _, _ = s2b.eval_full_windows("3to4", "g", g, c, True, 0.0030)
    ok_is += wg["IS_21_24"]["nav"] > b34_w["IS_21_24"]["nav"]
    ok_oos += wg["OOS_25_26"]["nav"] > b34_w["OOS_25_26"]["nav"]
    ok_full += wg["FULL_5Y"]["nav"] > b34_w["FULL_5Y"]["nav"]
print(f"  3to4 G_tight (grid={len(g34_grid)}): beat_IS={ok_is}/{len(g34_grid)}, beat_OOS={ok_oos}/{len(g34_grid)}, beat_FULL={ok_full}/{len(g34_grid)}")

re34_grid = [
    {"reopen": {"k_reopen": k_r, "t_start": ts, "vwap_req": vw}}
    for k_r in (2, 3) for ts in (945, 1000, 1030, 1300) for vw in (True, False)
]
ok_is=ok_oos=ok_full=0
for g in re34_grid:
    wg, _, _ = s2b.eval_full_windows("3to4", "g", g, c, True, 0.0030)
    ok_is += wg["IS_21_24"]["nav"] > b34_w["IS_21_24"]["nav"]
    ok_oos += wg["OOS_25_26"]["nav"] > b34_w["OOS_25_26"]["nav"]
    ok_full += wg["FULL_5Y"]["nav"] > b34_w["FULL_5Y"]["nav"]
print(f"  3to4 Reopen (grid={len(re34_grid)}): beat_IS={ok_is}/{len(re34_grid)}, beat_OOS={ok_oos}/{len(re34_grid)}, beat_FULL={ok_full}/{len(re34_grid)}")

b23_w, _, _ = s2b.eval_full_windows("2to3", "base", {}, c, True, 0.0030)
g23_grid = [
    {"zt_only": True, "guard": {"t_start": ts, "arm": arm/100.0, "floor_0": fl/100.0}, "override_base_guard": True}
    for ts in (1315, 1330, 1345, 1400) for arm in (8.0, 8.5, 9.0) for fl in (6.5, 7.0, 7.5, 8.0)
]
ok_is=ok_oos=ok_full=0
for g in g23_grid:
    wg, _, _ = s2b.eval_full_windows("2to3", "g", g, c, True, 0.0030)
    ok_is += wg["IS_21_24"]["nav"] > b23_w["IS_21_24"]["nav"]
    ok_oos += wg["OOS_25_26"]["nav"] > b23_w["OOS_25_26"]["nav"]
    ok_full += wg["FULL_5Y"]["nav"] > b23_w["FULL_5Y"]["nav"]
print(f"  2to3 Z_Guard (grid={len(g23_grid)}): beat_IS={ok_is}/{len(g23_grid)}, beat_OOS={ok_oos}/{len(g23_grid)}, beat_FULL={ok_full}/{len(g23_grid)}")

print("\n=== 4. FANGONG UNION22 OOS WAVES & 4TO5 DIFFS ===")
bfg_u, _, bfg_raw = s2b.eval_full_windows("fangong", "base", None, c, True, 0.0030, fg_universe="union22")
nfg_u, _, nfg_raw = s2b.eval_full_windows("fangong", "tr", {"trail": {"t_start": 1330, "day_min": 2, "use_cum": True, "arm": 0.25, "dd": 0.10, "vwap_req": True}}, c, True, 0.0030, fg_universe="union22")
for r0, r1 in zip(bfg_raw.itertuples(index=False), nfg_raw.itertuples(index=False)):
    if abs(r0.net_ret - r1.net_ret) > 1e-4:
        print(f"  fg U22 diff: {r0.buy_date} {r0.name}: {r0.net_ret*100:+.2f}% -> {r1.net_ret*100:+.2f}%")

b45_w, _, b45_raw = s2b.eval_full_windows("4to5", "base", {}, c, True, 0.0030)
n45_w, _, n45_raw = s2b.eval_full_windows("4to5", "g", {"guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}, c, True, 0.0030)
m45 = b45_raw.merge(n45_raw, on=["buy_date", "code6"], suffixes=("_b", "_n"))
for r in m45[(m45["net_ret_n"] - m45["net_ret_b"]).abs() > 1e-4].itertuples(index=False):
    print(f"  4to5 diff: {r.buy_date} {r.code6} {r.name_b}: {r.exit_reason_b} {r.net_ret_b*100:+.2f}% -> {r.exit_reason_n} {r.net_ret_n*100:+.2f}%")
