#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 2: 50-run perturbation + S4.2 single-slot merger check on L1 V4_Bonus_K3, plus s_high/s_5ban/s_duli_20cm/s_fangong PIT slices."""
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR))
from _pit_zsxq_lib import ZsxqPitLookup  # noqa: E402
from step1a_20cm_audit import eval_daily_pick  # noqa: E402

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
B2_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s42_mainline_table2_20cm_audit_20261204/_cache/leg_audit_cache.pkl"
B1_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204/_cache/s42_pools_bundle.pkl"
S41_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s41_11strat_collision_matrix_20261204/_cache/s41_11strat_datasets.pkl"
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock/rd_s42_mainline_table2_20cm_audit_20261204"))
import step2_run_s42_slot_and_pert as s42m  # noqa: E402


def main():
    lut = ZsxqPitLookup()
    b2 = pickle.load(open(B2_PATH, "rb"))
    b1 = pickle.load(open(B1_PATH, "rb"))
    b41 = pickle.load(open(S41_PATH, "rb"))

    cal = [str(x)[:10] for x in b1["cal"]]
    p1k = pd.Series(np.cumprod(1.0 + np.nan_to_num(np.asarray(b1["c1k"], dtype=float))), index=cal)
    c1k_below_pit = (p1k < p1k.rolling(20).mean()).shift(1).fillna(False).to_dict()

    # 1) Deep audit on L1_LowOpen V4_Bonus_K3 (grid + 50-run perturbation + added trades)
    df1 = b2["leg_feat_dfs"]["L1_LowOpen"].copy()
    df1["dt_s"] = df1["dt"].astype(str).str[:10]
    df1["c6"] = df1["c6"].astype(str).str.zfill(6)
    df1 = df1[df1["dt_s"] >= "2025-02-14"].reset_index(drop=True)
    df1 = lut.attach(df1, "dt_s", "c6")
    df1["c1k_below"] = df1["dt_s"].map(c1k_below_pit).fillna(False).astype(bool)
    km = (~(df1["c1k_below"] & df1["c6"].isin(lut.old_overseas))).values
    sc0 = df1["score_uni"].astype(float).values
    k3_hit = (df1["pit_k3_cnt"] >= 1).values

    print("=== L1_LowOpen V4_Bonus_K3 Sensitivity Grid ===")
    for bonus in [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]:
        df1["__sc"] = sc0 + np.where(k3_hit, bonus, 0.0)
        st = eval_daily_pick(df1, "__sc", "s4_ret_030", km, thr=70.0)
        print(f"  bonus=+{bonus:.0f} | DEV:{st['dev_n']:2d}t WR{st['dev_wr']:5.1f}% avg{st['dev_avg']:+5.2f}% 30bp={st['dev_x30']:.2f}x 80bp={st['dev_x80']:.2f}x | OOS:{st['oos_n']:2d}t WR{st['oos_wr']:5.1f}% avg{st['oos_avg']:+5.2f}% 30bp={st['oos_x30']:.2f}x 80bp={st['oos_x80']:.2f}x")

    rng = np.random.default_rng(42)
    wins_dev = wins_oos = wins_both = 0
    for _ in range(50):
        thr_p = float(rng.uniform(68.5, 71.5))
        b_p = float(rng.uniform(2.5, 5.5))
        df1["__sc"] = sc0
        s0 = eval_daily_pick(df1, "__sc", "s4_ret_030", km, thr=thr_p)
        df1["__sc"] = sc0 + np.where(k3_hit, b_p, 0.0)
        s1 = eval_daily_pick(df1, "__sc", "s4_ret_030", km, thr=thr_p)
        d_ok = s1["dev_x80"] > s0["dev_x80"]
        o_ok = s1["oos_x80"] > s0["oos_x80"]
        wins_dev += int(d_ok); wins_oos += int(o_ok); wins_both += int(d_ok and o_ok)
    print(f"  50-run Perturbation (80bps beat M0): DEV={wins_dev}/50, OOS={wins_oos}/50, BOTH={wins_both}/50")

    # Check exact added trades & S4.2 real single-slot impact (empty-day only!)
    df1["__sc"] = sc0
    p0 = df1[km & (df1["__sc"] >= 70.0) & df1["s4_ret_030"].notna()].sort_values(["dt_s", "__sc"], ascending=[True, False]).drop_duplicates("dt_s", keep="first")
    df1["__sc"] = sc0 + np.where(k3_hit, 4.0, 0.0)
    p4 = df1[km & (df1["__sc"] >= 70.0) & df1["s4_ret_030"].notna()].sort_values(["dt_s", "__sc"], ascending=[True, False]).drop_duplicates("dt_s", keep="first")
    added = p4[~p4["dt_s"].isin(set(p0["dt_s"]))].copy()
    # Check how many of those added days are actually occupied by higher-priority S4.2 strategies!
    df30_9 = b41["df30_9"].copy()
    occ_dates = set(df30_9[df30_9["strategy"] != "s_20cm_l1_lowopen"]["buy_date"].astype(str).str[:10])
    added["occupied_by_higher"] = added["dt_s"].isin(occ_dates)
    print(f"  L1+4 added days: total={len(added)} (free={int((~added['occupied_by_higher']).sum())}, blocked_by_higher={int(added['occupied_by_higher'].sum())})")
    for r in added.itertuples():
        print(f"    {r.dt_s} {r.c6} {getattr(r,'name','')} sc0={r.score_uni:.1f} ret={r.s4_ret_030*100:+.2f}% sub={r.pit_primary_sub} blocked={r.occupied_by_higher}")

    # 2) Extra legs PIT slices: s_high, s_fangong, s_5ban, s_duli_20cm (all >= 2025-02-14)
    print("\n=== EXTRA LEGS STRICT PIT ZSXQ SLICES (>= 2025-02-14) ===")
    for strat_key, df_src, dc, cc, rc in [
        ("s_high", df30_9[df30_9["strategy"] == "s_high"], "buy_date", "code6", "net_ret"),
        ("s_fangong", df30_9[df30_9["strategy"] == "s_fangong"], "buy_date", "code6", "net_ret"),
        ("s_5ban", b41["df_5b"][(b41["df_5b"]["mkt"] == "SZ") & (b41["df_5b"]["yizi_cnt_5b"].fillna(0) < 3)], "buy_date", "code6", "net_ret_030" if "net_ret_030" in b41["df_5b"].columns else "net_ret"),
        ("s_duli_20cm", b41["df_d20"], "buy_date", "code6", "net_ret_030" if "net_ret_030" in b41["df_d20"].columns else "net_ret"),
    ]:
        sub = df_src.copy()
        if len(sub) == 0 or rc not in sub.columns:
            print(f"  {strat_key}: N=0 or missing {rc}")
            continue
        sub["dt_s"] = sub[dc].astype(str).str[:10]
        sub = sub[sub["dt_s"] >= "2025-02-14"].reset_index(drop=True)
        sub = lut.attach(sub, "dt_s", cc)
        for lbl, m in [
            ("ALL", np.ones(len(sub), bool)),
            ("K3>=1", sub["pit_k3_cnt"] >= 1),
            ("K3==0", sub["pit_k3_cnt"] == 0),
            ("OvK3Wide", sub["pit_ov_k3_wide"]),
            ("CrossUpg", sub["pit_cross_upgrade"]),
        ]:
            r = sub.loc[m, rc].dropna().astype(float).values
            if len(r):
                print(f"  {strat_key:11s}[{lbl:8s}]: N={len(r):2d} WR={(r>0).mean()*100:5.1f}% avg={r.mean()*100:+6.2f}% x30={np.prod(1+r):6.2f}")


if __name__ == "__main__":
    main()
