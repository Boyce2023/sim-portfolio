#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_stress_test_winners.py — 50-run perturbation, sensitivity grid, S4.2 single-slot free-day check, and 5Y KPL check."""
from __future__ import annotations

import json
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR))
from _pit_zsxq_lib import ZsxqPitLookup  # noqa: E402
from _three_way_theme_lib import ThreeWayThemeEngine, KPL_JL, _split_kpl_plate  # noqa: E402
from step1a_20cm_audit import eval_daily_pick  # noqa: E402

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
B2_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s42_mainline_table2_20cm_audit_20261204/_cache/leg_audit_cache.pkl"
B1_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204/_cache/s42_pools_bundle.pkl"
S41_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s41_11strat_collision_matrix_20261204/_cache/s41_11strat_datasets.pkl"


def stress_test_20cm(df: pd.DataFrame, rc: str, km: np.ndarray, sc0: np.ndarray, sig: np.ndarray, label: str, higher_occ: set[str], grid=(0, 2, 3, 4, 5, 6, 8)):
    print(f"\n=== STRESS TEST: {label} ===")
    for b in grid:
        df["__sc"] = sc0 + np.where(sig, float(b), 0.0)
        st = eval_daily_pick(df, "__sc", rc, km, thr=70.0)
        print(f"  bonus=+{b} | DEV:{st['dev_n']:2d}t WR{st['dev_wr']:5.1f}% avg{st['dev_avg']:+5.2f}% 80bp={st['dev_x80']:.2f}x | OOS:{st['oos_n']:2d}t WR{st['oos_wr']:5.1f}% avg{st['oos_avg']:+5.2f}% 80bp={st['oos_x80']:.2f}x")

    rng = np.random.default_rng(42)
    wd = wo = wb = 0
    for _ in range(50):
        tp = float(rng.uniform(68.5, 71.5))
        bp = float(rng.uniform(2.5, 5.5))
        df["__sc"] = sc0
        s0 = eval_daily_pick(df, "__sc", rc, km, thr=tp)
        df["__sc"] = sc0 + np.where(sig, bp, 0.0)
        s1 = eval_daily_pick(df, "__sc", rc, km, thr=tp)
        ok_d, ok_o = s1["dev_x80"] > s0["dev_x80"], s1["oos_x80"] > s0["oos_x80"]
        wd += int(ok_d); wo += int(ok_o); wb += int(ok_d and ok_o)
    print(f"  50-run Pert (80bp beat M0): DEV={wd}/50, OOS={wo}/50, BOTH={wb}/50")

    # Exact diff trades (added & swapped) + real S4.2 higher-priority occupancy check
    df["__sc"] = sc0
    p0 = df[km & (df["__sc"] >= 70.0) & df[rc].notna()].sort_values(["dt_s", "__sc"], ascending=[True, False]).drop_duplicates("dt_s").set_index("dt_s")
    df["__sc"] = sc0 + np.where(sig, 4.0, 0.0)
    p4 = df[km & (df["__sc"] >= 70.0) & df[rc].notna()].sort_values(["dt_s", "__sc"], ascending=[True, False]).drop_duplicates("dt_s").set_index("dt_s")
    add_dts = sorted(set(p4.index) - set(p0.index))
    swp_dts = sorted(d for d in (set(p4.index) & set(p0.index)) if p4.loc[d, "c6"] != p0.loc[d, "c6"])
    add_free = [d for d in add_dts if d not in higher_occ]
    swp_free = [d for d in swp_dts if d not in higher_occ]
    add_free_r = [float(p4.loc[d, rc]) for d in add_free]
    swp_delta_r = [float(p4.loc[d, rc]) - float(p0.loc[d, rc]) for d in swp_free]
    print(f"  Diff vs M0 (+4): added={len(add_dts)} (FREE={len(add_free)}, avg={(np.mean(add_free_r)*100 if add_free_r else 0):+.2f}%, x80={(np.prod([1+x-0.005 for x in add_free_r]) if add_free_r else 1):.2f}x) | swapped={len(swp_dts)} (FREE={len(swp_free)}, avg_delta={(np.mean(swp_delta_r)*100 if swp_delta_r else 0):+.2f}%)")
    return {"label": label, "pert_dev": wd, "pert_oos": wo, "pert_both": wb, "add_tot": len(add_dts), "add_free": len(add_free), "swp_tot": len(swp_dts), "swp_free": len(swp_free)}


def run_5y_kpl_l1(b2: dict, b1: dict, lut: ZsxqPitLookup):
    """Full 5-year (2021-01..2026-12) strict-PIT KPL yesterday top-3 check on L1_LowOpen."""
    cal = [str(x)[:10] for x in b1["cal"]]
    p1k = pd.Series(np.cumprod(1.0 + np.nan_to_num(np.asarray(b1["c1k"], dtype=float))), index=cal)
    c1k_below_pit = (p1k < p1k.rolling(20).mean()).shift(1).fillna(False).to_dict()

    kpl_dates, kpl_pcnt, kpl_sp = [], {}, {}
    with open(KPL_JL, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip(): continue
            d = json.loads(ln)
            dt = str(d.get("date", ""))[:10]
            if dt < "2020-12-01": continue
            pc, sp = defaultdict(int), defaultdict(list)
            for item in d.get("plates", []):
                toks = _split_kpl_plate(item.get("plate", ""))
                stks = [str(s[0]).strip()[:6].zfill(6) for s in item.get("stocks", []) if s]
                if not toks: continue
                for c6 in stks:
                    for tk in toks:
                        if tk not in sp[c6]: sp[c6].append(tk)
                for tk in toks: pc[tk] += len(stks)
            kpl_dates.append(dt); kpl_pcnt[dt] = dict(pc); kpl_sp[dt] = dict(sp)
    kpl_dates.sort()
    import bisect
    df1 = b2["leg_feat_dfs"]["L1_LowOpen"].copy()
    df1["dt_s"] = df1["dt"].astype(str).str[:10]
    df1["c6"] = df1["c6"].astype(str).str.zfill(6)
    df1 = df1[df1["dt_s"] >= "2021-01-01"].reset_index(drop=True)
    df1["c1k_below"] = df1["dt_s"].map(c1k_below_pit).fillna(False).astype(bool)
    km = (~(df1["c1k_below"] & df1["c6"].isin(lut.old_overseas))).values
    sc0 = df1["score_uni"].astype(float).values

    top3_cache = {}
    hits = []
    for dt, c6 in zip(df1["dt_s"], df1["c6"]):
        if dt not in top3_cache:
            pos = bisect.bisect_left(kpl_dates, dt) - 1
            if pos < 0:
                top3_cache[dt] = ("", set())
            else:
                pdt = kpl_dates[pos]
                pc = kpl_pcnt[pdt]
                top3_cache[dt] = (pdt, {k for k, _ in sorted(pc.items(), key=lambda x: -x[1])[:3] if pc[k] >= 2})
        pdt, t3 = top3_cache[dt]
        pls = kpl_sp.get(pdt, {}).get(c6, []) if pdt else []
        hits.append(any(p in t3 for p in pls))
    sig = np.asarray(hits, dtype=bool)
    print("\n=== FULL 5Y (2021..2026) KPL_YestTop3 ON L1_LowOpen (STRICT PIT) ===")
    for b in [0, 2, 4, 6]:
        sub = df1[km & ((sc0 + np.where(sig, float(b), 0.0)) >= 70.0) & df1["s4_ret_030"].notna()].copy()
        sub["__sc"] = sc0[sub.index] + np.where(sig[sub.index], float(b), 0.0)
        sub["tie"] = sub["prev_amt_yi"].fillna(0) if "prev_amt_yi" in sub.columns else 0.0
        p = sub.sort_values(["dt_s", "__sc", "tie"], ascending=[True, False, False]).drop_duplicates("dt_s")
        p["yr"] = p["dt_s"].str[:4]
        yr_str = " | ".join(f"{y}:{len(g)}t/{np.prod(1+g['s4_ret_030']-0.005):.2f}x" for y, g in p.groupby("yr"))
        r = p["s4_ret_030"].values
        print(f"  b=+{b}: ALL {len(r)}t WR={(r>0).mean()*100:.1f}% 30bp={np.prod(1+r):.2f}x 80bp={np.prod(1+r-0.005):.2f}x | {yr_str}")


def main():
    eng = ThreeWayThemeEngine()
    lut = ZsxqPitLookup()
    b2 = pickle.load(open(B2_PATH, "rb"))
    b1 = pickle.load(open(B1_PATH, "rb"))
    b41 = pickle.load(open(S41_PATH, "rb"))
    cal = [str(x)[:10] for x in b1["cal"]]
    p1k = pd.Series(np.cumprod(1.0 + np.nan_to_num(np.asarray(b1["c1k"], dtype=float))), index=cal)
    c1k_below_pit = (p1k < p1k.rolling(20).mean()).shift(1).fillna(False).to_dict()

    # Exact S4.2 higher-priority occupancy sets per leg (priority: 5ban/duli20/jiushi/high/4to5/3to4/2to3/1to2 > L4 > L2 > L1)
    df30_9 = b41["df30_9"].copy()
    df30_9["dt_s"] = df30_9["buy_date"].astype(str).str[:10]
    d_5b = set(b41["df_5b"][(b41["df_5b"]["mkt"]=="SZ") & (b41["df_5b"]["yizi_cnt_5b"].fillna(0)<3)]["buy_date"].astype(str).str[:10])
    d_d20 = set(b41["df_d20"]["buy_date"].astype(str).str[:10])
    non20 = set(df30_9[~df30_9["strategy"].str.startswith("20cm_")]["dt_s"]) | d_5b | d_d20
    occ_L4 = non20
    occ_L2 = non20 | set(df30_9[df30_9["strategy"] == "20cm_l4_v11"]["dt_s"])
    occ_L1 = occ_L2 | set(df30_9[df30_9["strategy"] == "20cm_l2_inst"]["dt_s"])

    re_trad = re.compile(r"建材|家居|装饰|食品|饮料|纺织|服装|农业|畜牧|养殖|零售|百货|商贸|地产|物业|煤炭|钢铁|水泥|水务|环保|燃气|旅游|酒店|餐饮|影视|传媒")
    re_bio = re.compile(r"生物|基因|医药|制药|医疗|药业|康泰|诊断|疫苗")

    # 1) L4 + ZSXQ RoleA
    df4 = b2["leg_feat_dfs"]["L4_V11_DeepOpen"].copy()
    df4["dt_s"] = df4["dt"].astype(str).str[:10]; df4["c6"] = df4["c6"].astype(str).str.zfill(6)
    df4 = df4[df4["dt_s"] >= "2025-02-14"].reset_index(drop=True)
    df4 = eng.attach(df4, "dt_s", "c6")
    df4["c1k_below"] = df4["dt_s"].map(c1k_below_pit).fillna(False).astype(bool)
    fc4 = df4["fund_cnt"].fillna(0).astype(float) if "fund_cnt" in df4.columns else pd.Series(0.0, index=df4.index)
    b2_ok = (~(df4["name"].astype(str).str.contains(re_trad, regex=True) | (df4["name"].astype(str).str.contains(re_bio, regex=True) & (fc4 < 15)))).values
    sc4 = df4["score_uni"].astype(float).values - np.minimum(8.0, 4.0 * df4["b1_250"].fillna(0.0).values)
    km4 = b2_ok & (~(df4["c1k_below"] & df4["c6"].isin(lut.old_overseas))).values
    stress_test_20cm(df4, "v11_4b_ret_030", km4, sc4, (df4["z_role"] == "A_MainResonance").values, "L4_DeepOpen + ZSXQ_RoleA", occ_L4)

    # 2) L2 + ZSXQ PureCore w1>=55 & L2 + ZSXQ WgtHot>=2 & L2 Drop ZeroZSXQ
    df2 = b2["leg_feat_dfs"]["L2_Inst"].copy()
    df2["dt_s"] = df2["dt"].astype(str).str[:10]; df2["c6"] = df2["c6"].astype(str).str.zfill(6)
    df2 = df2[df2["dt_s"] >= "2025-02-14"].reset_index(drop=True)
    df2 = eng.attach(df2, "dt_s", "c6")
    km2 = np.ones(len(df2), bool); sc2 = df2["score_uni"].astype(float).values
    stress_test_20cm(df2, "simp_ret_030", km2, sc2, (df2["z_w1"] >= 0.55).values, "L2_Inst + ZSXQ_PureCore_w1>=55", occ_L2)
    stress_test_20cm(df2, "simp_ret_030", km2, sc2, (df2["z_w_hot"] >= 2.0).values, "L2_Inst + ZSXQ_WgtHot>=2", occ_L2)
    # Also check L2 Drop E_ZeroZSXQ (strictly no ZSXQ)
    st_m0 = eval_daily_pick(df2.assign(__sc=sc2), "__sc", "simp_ret_030", km2, thr=70.0)
    st_nz = eval_daily_pick(df2.assign(__sc=sc2), "__sc", "simp_ret_030", km2 & (df2["z_tot_cnt"] > 0).values, thr=70.0)
    print(f"\n=== L2_Inst DROP E_ZeroZSXQ ===\n  M0: DEV {st_m0['dev_n']}t 80bp={st_m0['dev_x80']:.2f}x | OOS {st_m0['oos_n']}t 80bp={st_m0['oos_x80']:.2f}x\n  NoZero: DEV {st_nz['dev_n']}t 80bp={st_nz['dev_x80']:.2f}x | OOS {st_nz['oos_n']}t 80bp={st_nz['oos_x80']:.2f}x")

    # 3) L1 + KPL_YestTop3 & L1 + ZSXQ_RoleA
    df1 = b2["leg_feat_dfs"]["L1_LowOpen"].copy()
    df1["dt_s"] = df1["dt"].astype(str).str[:10]; df1["c6"] = df1["c6"].astype(str).str.zfill(6)
    df1 = df1[df1["dt_s"] >= "2025-02-14"].reset_index(drop=True)
    df1 = eng.attach(df1, "dt_s", "c6")
    df1["c1k_below"] = df1["dt_s"].map(c1k_below_pit).fillna(False).astype(bool)
    km1 = (~(df1["c1k_below"] & df1["c6"].isin(lut.old_overseas))).values
    sc1 = df1["score_uni"].astype(float).values
    stress_test_20cm(df1, "s4_ret_030", km1, sc1, df1["kpl_yest_top3"].values, "L1_LowOpen + KPL_YestTop3", occ_L1)
    stress_test_20cm(df1, "s4_ret_030", km1, sc1, (df1["z_role"] == "A_MainResonance").values, "L1_LowOpen + ZSXQ_RoleA", occ_L1)

    run_5y_kpl_l1(b2, b1, lut)


if __name__ == "__main__":
    main()
