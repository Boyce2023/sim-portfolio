#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
import json, pickle, sys
import numpy as np
import pandas as pd
sys.dont_write_bytecode = True
OUT = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_intraday_sell_deepening_20261203"
V231_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_v231_theme_upgrade_20261203"
TEN_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"
sys.path.insert(0, OUT)
sys.path.insert(0, V231_DIR)
sys.path.insert(0, TEN_DIR)
import intraday_sell_engine as ise
import step2b_blind_oos_and_robustness as s2b

c = pickle.load(open(f"{OUT}/_cache/research_assets_full.pkl", "rb"))

print("=== 1. 3TO4: ImmStrip levels + Reopen(vwap=True) + G1345(t=1345) ===")
b34_w, _, _ = s2b.eval_full_windows("3to4", "base", {}, c, True, 0.0030)
for sid, cfg in [
    ("ImmStrip_Always", {"strip_imm": {"always": True}}),
    ("ImmStrip_Risk1", {"strip_imm": {"risk_thr": 1}}),
    ("ImmStrip_Risk2", {"strip_imm": {"risk_thr": 2}}),
    ("Reopen_k2_t1000_vw", {"reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}}),
    ("Reopen_k2_t1000_all", {"reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": False}}),
    ("G1345_65_80", {"guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}),
    ("Imm1_Reopen", {"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}}),
    ("Imm1_G6580", {"strip_imm": {"risk_thr": 1}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}),
    ("Imm1_Reopen_G6580", {"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}),
]:
    w, _, _ = s2b.eval_full_windows("3to4", sid, cfg, c, True, 0.0030)
    print(f"  {sid:20s}: IS={w['IS_21_24']['nav']:6.2f}x OOS={w['OOS_25_26']['nav']:5.2f}x (25:{w['Y2025']['nav']:.2f} 26:{w['Y2026']['nav']:.2f}) FULL={w['FULL_5Y']['nav']:7.2f}x MDD={w['FULL_5Y']['mdd_pct']:.2f}% Cal={w['FULL_5Y']['calmar']:.2f}")

# Perturb Reopen(k=2, vwap=True) & G1345(t=1345)
re_vw_grid = [{"reopen": {"k_reopen": 2, "t_start": ts, "vwap_req": True}} for ts in (940, 1000, 1015, 1030, 1100, 1300)]
ok_is = sum(s2b.eval_full_windows("3to4", "r", g, c, True, 0.0030)[0]["IS_21_24"]["nav"] > b34_w["IS_21_24"]["nav"] for g in re_vw_grid)
ok_oo = sum(s2b.eval_full_windows("3to4", "r", g, c, True, 0.0030)[0]["OOS_25_26"]["nav"] > b34_w["OOS_25_26"]["nav"] for g in re_vw_grid)
print(f"  Reopen_k2(vwap=True, t=940..1300) grid=6: beat_IS={ok_is}/6 beat_OOS={ok_oo}/6")

g1345_grid = [
    {"guard": {"t_start": ts, "arm": 0.085, "floor_0": f0, "floor_risk": fr}, "override_base_guard": True}
    for ts in (1330, 1345, 1400) for f0, fr in [(0.055, 0.075), (0.060, 0.075), (0.065, 0.080), (0.070, 0.085)]
]
ok_is = sum(s2b.eval_full_windows("3to4", "r", g, c, True, 0.0030)[0]["IS_21_24"]["nav"] > b34_w["IS_21_24"]["nav"] for g in g1345_grid)
ok_oo = sum(s2b.eval_full_windows("3to4", "r", g, c, True, 0.0030)[0]["OOS_25_26"]["nav"] > b34_w["OOS_25_26"]["nav"] for g in g1345_grid)
print(f"  G1345_tight(arm=8.5%, t=1330..1400) grid=12: beat_IS={ok_is}/12 beat_OOS={ok_oo}/12")

print("\n=== 2. 20CM: Trail_1315 (no skip_b4) & Combo(Trail+AMFade) Perturbation + 1m + OOS Diffs ===")
b20_w, _, b20_raw = s2b.eval_full_windows("20cm", "base", {}, c, True, 0.0030)
tr_no_sb4 = [{"trail": {"t_start": ts, "arm": a/100.0, "dd": dd/100.0, "vwap_req": True, "raw_scale": True}}
             for ts in (1100, 1300, 1315, 1345) for a, dd in [(6, 3), (8, 3.5), (8, 4.5), (10, 4.5)]]
ok_is = ok_oo = ok_fl = 0
for g in tr_no_sb4:
    w, _, _ = s2b.eval_full_windows("20cm", "g", g, c, True, 0.0030)
    ok_is += w["IS_21_24"]["nav"] > b20_w["IS_21_24"]["nav"]
    ok_oo += w["OOS_25_26"]["nav"] > b20_w["OOS_25_26"]["nav"]
    ok_fl += w["FULL_5Y"]["nav"] > b20_w["FULL_5Y"]["nav"]
print(f"  20cm Trail (NO skip_b4) grid=16: beat_IS={ok_is}/16 beat_OOS={ok_oo}/16 beat_FULL={ok_fl}/16")

cfg_20_tr = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
cfg_20_am = {"am_fade": {"t_start": 1000, "t_end": 1130, "pk_min": 0.05, "drop_pk": 0.035, "vwap_req": True, "raw_scale": True}}
cfg_20_cmb = {**cfg_20_tr, **cfg_20_am}
for nm, cfg in [("Trail1315_ALL", cfg_20_tr), ("AMFade_ALL", cfg_20_am), ("Combo_Tr_AM", cfg_20_cmb)]:
    _, _, r5 = s2b.eval_full_windows("20cm", nm, cfg, c, True, 0.0030, False)
    _, _, r1 = s2b.eval_full_windows("20cm", nm, cfg, c, True, 0.0030, True)
    m5 = b20_raw.merge(r5, on=["buy_date", "code6"], suffixes=("_b", "_n"))
    chg = m5[(m5["net_ret_n"] - m5["net_ret_b"]).abs() > 1e-4]
    oos_chg = chg[chg["buy_date"] >= "2025-01-01"]
    m1 = r5[r5["buy_date"] >= "2025-12-04"].merge(r1[r1["buy_date"] >= "2025-12-04"], on=["buy_date", "code6"], suffixes=("_5", "_1"))
    d1m = (m1["net_ret_1"].mean() - m1["net_ret_5"].mean()) * 10000.0 if not m1.empty else 0.0
    print(f"  {nm:14s}: tot_chg={len(chg):2d} (pos={(chg['net_ret_n']>chg['net_ret_b']).sum()}) OOS_chg={len(oos_chg):2d} (pos={(oos_chg['net_ret_n']>oos_chg['net_ret_b']).sum()}) 1m_diff={d1m:+.1f}bps")
    for r in oos_chg.itertuples(index=False):
        print(f"    OOS {r.buy_date} {r.code6} {r.name_b:6s}: {r.exit_reason_b} {r.net_ret_b*100:+6.2f}% -> {r.exit_reason_n}({r.exit_hhmm_n}) {r.net_ret_n*100:+6.2f}% (d={(r.net_ret_n-r.net_ret_b)*100:+.2f}pp)")

print("\n=== 3. 2TO3: U_Vwap_1030 vs Combo_UVwap1030_AllVwap1330m2 Perturbation & OOS Diffs ===")
b23_w, _, b23_raw = s2b.eval_full_windows("2to3", "base", {}, c, True, 0.0030)
c23_grid = [
    {"unseal_cfg": {"vwap_brk": {"t_start": tu, "k_bars": ku}}, "vwap_brk": {"t_start": ta, "k_bars": 3, "max_cur_pct": -mp/100.0}}
    for tu in (1015, 1030, 1100) for ku in (3, 4) for ta in (1315, 1330, 1400) for mp in (1, 2, 3)
]
ok_is = ok_oo = ok_fl = 0
for g in c23_grid:
    w, _, _ = s2b.eval_full_windows("2to3", "g", g, c, True, 0.0030)
    ok_is += w["IS_21_24"]["nav"] > b23_w["IS_21_24"]["nav"]
    ok_oo += w["OOS_25_26"]["nav"] > b23_w["OOS_25_26"]["nav"]
    ok_fl += w["FULL_5Y"]["nav"] > b23_w["FULL_5Y"]["nav"]
print(f"  2to3 Combo(UVwap+AllVwap) grid={len(c23_grid)}: beat_IS={ok_is}/{len(c23_grid)} beat_OOS={ok_oo}/{len(c23_grid)} beat_FULL={ok_fl}/{len(c23_grid)}")

_, _, r23_u = s2b.eval_full_windows("2to3", "u", {"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}}, c, True, 0.0030)
_, _, r23_c = s2b.eval_full_windows("2to3", "c", {"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}, "vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}, c, True, 0.0030)
for nm, rr in [("U_Vwap1030_k4", r23_u), ("Combo_U_All1330", r23_c)]:
    m = b23_raw.merge(rr, on=["buy_date", "code6"], suffixes=("_b", "_n"))
    chg = m[(m["net_ret_n"] - m["net_ret_b"]).abs() > 1e-4]
    oos_c = chg[chg["buy_date"] >= "2025-01-01"]
    print(f"  {nm:16s}: tot_chg={len(chg):2d} (pos={(chg['net_ret_n']>chg['net_ret_b']).sum()}) OOS_chg={len(oos_c):2d} (pos={(oos_c['net_ret_n']>oos_c['net_ret_b']).sum()}, sum_pp={(oos_c['net_ret_n']-oos_c['net_ret_b']).sum()*100:+.2f}pp)")
    for r in oos_c.itertuples(index=False):
        print(f"    OOS {r.buy_date} {r.code6} {r.name_b:6s}: {r.exit_reason_b} {r.net_ret_b*100:+6.2f}% -> {r.exit_reason_n} {r.net_ret_n*100:+6.2f}% (d={(r.net_ret_n-r.net_ret_b)*100:+.2f}pp)")
