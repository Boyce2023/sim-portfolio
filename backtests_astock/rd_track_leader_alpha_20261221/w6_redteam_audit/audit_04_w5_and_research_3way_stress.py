#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_04_w5_and_research_3way_stress.py — Stress-test W5 3WAY_D at 120/160bps, ablation, and Research 3-way after fixing W2 na_option bug!"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
BASE = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"

# Part 1: Re-evaluate W5 3WAY_D & P3 & A1_C03 at UNIFORM 120 bps & 160 bps (for 09:25 auction chase slippage!)
# on C1 263d AND C1 243d (has_zsxq & avail>=15), plus 1-slot, 2-slot, 5-slot!
print("=== PART 1: W5 3WAY_D / W5_P3 / A1_C03 AT UNIFORM 120 BPS & 160 BPS ===")
w5_c1 = pd.read_parquet(BASE / "w5_astock2_track_alpha/w5_3way_precision_c1_263d.parquet")
ssot = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet")
ssot_243 = set(ssot[(ssot["c1_buy"] == True) & (ssot["has_zsxq"] == True) & (ssot["avail_days"] >= 15)]["trade_date"].astype(str))
cal = sorted(pd.read_parquet(ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet", columns=["date"])["date"].astype(str).str[:10].unique().tolist())
dt2i = {d: i for i, d in enumerate(cal)}

def sim_slots(sub: pd.DataFrame, col: str, mode: str, n_slots: int, extra_bps_pct: float = 0.0):
    sf = [-1] * n_slots; sn = [1.0] * n_slots; eq = [1.0]; n_tr = 0
    for r in sub.dropna(subset=[col]).sort_values("bdt").itertuples(index=False):
        bi = dt2i.get(str(r.bdt)[:10])
        if bi is None: continue
        av = [s for s in range(n_slots) if bi > sf[s]]
        if not av: continue
        s = av[0]; hd = int(round(float(r.hd))) if mode == "ma5" else 5
        net_r = float(getattr(r, col)) - extra_bps_pct
        sn[s] *= max(0.05, 1.0 + net_r / 100.0)
        sf[s] = bi + hd - 1; n_tr += 1
        eq.append(float(np.mean(sn)))
    arr = np.array(eq)
    mdd = float(np.min((arr / np.maximum.accumulate(arr) - 1.0) * 100.0))
    return float(np.mean(sn)), mdd, n_tr

key_names = [
    "00_原赛道等权",
    "W5_P1_20cm当日领涨Top1",
    "W5_P3_20cm竞价领涨Top1",
    "A1_C03_ELO_RET_VR5_Top1",
    "3WAY_A_P3剔精准雷(去E3/E8b/轻预减/假报喜)Top1",
    "3WAY_B_P3+精准正事件优先(剔雷回退P3)Top1",
    "3WAY_D_三席精准秩(20cm+C03+竞价+正事件+盲区-雷)Top1",
    "3WAY_E_三席精准秩(20cm+C03+竞价+正事件+盲区-雷)Top2",
]
# Remember W5 ma5 and d5n already deducted 80 bps (0.80%). So extra +0.40% = 120 bps; extra +0.80% = 160 bps!
for univ_lbl, filt_set in [("C1_263d", None), ("C1_243d(zsxq+full15)", ssot_243)]:
    print(f"\n--- Universe: {univ_lbl} ---")
    for bps_lbl, add_c in [("120bps", 0.40), ("160bps", 0.80)]:
        print(f"  [Cost={bps_lbl}]")
        for nm in key_names:
            sub = w5_c1[w5_c1["name"] == nm].copy()
            if filt_set is not None:
                sub = sub[sub["tdt"].isin(filt_set)]
            ma_net = sub["ma5"] - add_c
            d5_net = sub["d5n"] - add_c
            # Excess vs EW does not change with uniform cost!
            ex_ma = sub["exma"].mean()
            ex_ma25 = sub[sub["yr"] == "2025"]["exma"].mean()
            ex_ma26 = sub[sub["yr"] == "2026"]["exma"].mean()
            m1, dd1, _ = sim_slots(sub, "ma5", "ma5", 1, add_c)
            m5, dd5, _ = sim_slots(sub, "ma5", "ma5", 5, add_c)
            d5_5, d5_dd5, _ = sim_slots(sub, "d5n", "d5", 5, add_c)
            d5_25, _, _ = sim_slots(sub[sub["yr"]=="2025"], "d5n", "d5", 5, add_c)
            d5_26, _, _ = sim_slots(sub[sub["yr"]=="2026"], "d5n", "d5", 5, add_c)
            print(f"    {nm[:36]:36s} n={len(sub):3d} | MA5={ma_net.mean():+5.2f}%(超{ex_ma:+5.2f}[{ex_ma25:+4.2f}/{ex_ma26:+4.2f}]) | MA5_1s={m1:5.2f}x MA5_5s={m5:5.2f}x(DD{dd5:5.1f}%) | D5_5s={d5_5:5.2f}x(25:{(d5_25-1)*100:+4.0f}%/26:{(d5_26-1)*100:+4.0f}%,DD{d5_dd5:5.1f}%)")

# Part 2: Check W5 6Y 4,348 wave starts at 120 bps too!
print("\n=== PART 2: W5 6Y 4,348 WAVES AT 120 BPS (vs 80 BPS) ===")
w5_6y = pd.read_parquet(BASE / "w5_astock2_track_alpha/w5_3way_precision_6y_4348ws.parquet")
for nm in w5_6y["name"].unique():
    s = w5_6y[w5_6y["name"] == nm]
    ma120 = (s["ma5"] - 0.40).mean()
    yr_ma = " ".join(f"{yr}:{g['exma'].mean():+4.2f}" for yr, g in s.groupby("yr"))
    yr_d20 = " ".join(f"{yr}:{g['ex_d20'].mean():+4.2f}" for yr, g in s.groupby("yr"))
    print(f"  {nm[:40]:40s} n={len(s):4d} | D20={s['d20'].mean():+5.2f}%(超{s['ex_d20'].mean():+5.2f}%) MA5_120bps={ma120:+5.2f}%(超{s['exma'].mean():+5.2f}%) | yr_MA5:[{yr_ma}]")

# Part 3: Re-test research_build_3way_ortho.py AFTER FIXING W2's na_option="bottom" BUG!
print("\n=== PART 3: RESEARCH 3-WAY ORTHO MATRIX — BEFORE vs AFTER FIXING na_option='bottom' BUG ===")
sys.path.insert(0, str(BASE))
import research_build_3way_ortho as r3

px = r3.load_prices()
ev_idx, br_idx = r3.build_event_index()
pools_raw = json.loads(r3.L3_POOLS.read_text(encoding="utf-8"))
l3_df = pd.DataFrame(
    [(s["seg"], str(c)[:6].zfill(6)) for segs in pools_raw["l1_segments"].values() for s in segs for c in s["codes"] if str(c)[:6].zfill(6) in px["cd2j"]],
    columns=["l3_name", "code6"],
).drop_duplicates()
tape_cols = ["trade_date", "code6", "is_st", "is_20cm", "is_microcap_pit", "is_megacap_pit", "wave_elo_score", "ret", "vr_5d"]
tape = pd.read_parquet(r3.A1_TAPE, columns=tape_cols)
tape["trade_date"] = pd.to_datetime(tape["trade_date"]).to_numpy(dtype="datetime64[D]")
tape["code6"] = tape["code6"].astype(str).str.slice(0, 6).str.zfill(6)

p_a = r3.build_panel(ev_idx, br_idx, px, tape, l3_df, is_win_a=True)
p_a_c1 = p_a[p_a["c1_buy"] == True].copy()
p_b = r3.build_panel(ev_idx, br_idx, px, tape, l3_df, is_win_a=False)

# Recompute sc_c03 with 3 NaN modes: BUGGY (na_option="bottom"), FIXED_TOP (NaN=worst), FILL05 (NaN=0.5 like W5)!
def add_3_c03_modes(df: pd.DataFrame):
    gkey = [df["trade_date"], df["l3_name"]]
    def rk_top(s): return s.rank(method="average", na_option="top") / float(len(s))
    def rk_f05(s): return s.rank(pct=True).fillna(0.5)
    df["sc_c03_fix"] = (
        0.35 * df.groupby(gkey)["wave_elo_score"].transform(rk_top)
        + 0.35 * df.groupby(gkey)["ret"].transform(rk_top)
        + 0.30 * df.groupby(gkey)["vr_5d"].transform(rk_top)
    )
    df["sc_c03_f05"] = (
        0.35 * df.groupby(gkey)["wave_elo_score"].transform(rk_f05)
        + 0.35 * df.groupby(gkey)["ret"].transform(rk_f05)
        + 0.30 * df.groupby(gkey)["vr_5d"].transform(rk_f05)
    )
    return df

p_a_c1 = add_3_c03_modes(p_a_c1)
p_b = add_3_c03_modes(p_b)

print("\n--- Window A (C1 263d, 120 bps): Research 3-Way BUGGY vs FIXED vs FILL05 ---")
for lbl, sc_col in [("ORIG_BUG(NaN=BEST)", "sc_c03"), ("FIXED(NaN=WORST)  ", "sc_c03_fix"), ("FILL05(NaN=0.5)   ", "sc_c03_f05")]:
    for sname, ff, fb in [
        ("Y1_C03_Top1", None, False),
        ("X1_CleanV2_x_C03", lambda g: g["f_clean_v2"], True),
        ("X4_R2PosHard_x_C03", lambda g: (g["f_r2pos"] == 1) | (g["f_zb180"] == 1), False),
    ]:
        out, _ = r3._pick_win_a(p_a_c1, sname, ff, sc_col, 1, fb)
        print(f"  {lbl} | {sname:18s} d={out['days']:3d} d5={out['d5_net']:+5.2f} d10={out['d10_net']:+5.2f} ma5={out['ma5_net']:+5.2f}(exEW={out['ex_ma5']:+5.2f}) ym={out['ym_beat']} s1={out['rot_d15']['slot1']['cum_pct']:+7.2f}% s2={out['rot_d15']['slot2']['cum_pct']:+7.2f}%")

print("\n--- Window B (5Y 4,344 waves, 20d/60d ex_l3): Research 3-Way BUGGY vs FIXED vs FILL05 ---")
for lbl, sc_col in [("ORIG_BUG(NaN=BEST)", "sc_c03"), ("FIXED(NaN=WORST)  ", "sc_c03_fix"), ("FILL05(NaN=0.5)   ", "sc_c03_f05")]:
    for sname, ff, fb in [
        ("Y1_C03_Top1", None, False),
        ("X1_CleanV2_x_C03", lambda g: g["f_clean_v2"], True),
        ("X4_R2PosHard_x_C03", lambda g: (g["f_r2pos"] == 1) | (g["f_zb180"] == 1), False),
    ]:
        out, _ = r3._pick_win_b(p_b, sname, ff, sc_col, fb)
        a, b1, b2, b3 = out["ALL"], out["21_23"], out["24_25"], out["26"]
        print(f"  {lbl} | {sname:18s} n={out['n']:4d} ALL={a['ex20']:+5.2f}/{a['ex60']:+5.2f} | 21-23={b1['ex20']:+5.2f}/{b1['ex60']:+5.2f} | 24-25={b2['ex20']:+5.2f}/{b2['ex60']:+5.2f} | 26={b3['ex20']:+5.2f}/{b3['ex60']:+5.2f}")
