#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_probe_pillars.py — Empirical diagnostic tables for Pillars 1, 2, 3a, 3b, 4 (DEV calibration + Cross-board matrix)."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
for _p in (str(OUT_DIR), str(SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _u31_data_lib as pdl  # noqa: E402
from step2_s4_wave2_backtest import score_1to2_continuous  # noqa: E402


def _grp_stats(df: pd.DataFrame, ret_col: str, fee_sub: float = 0.0) -> dict[str, Any]:
    s = pd.to_numeric(df[ret_col], errors="coerce").dropna() - fee_sub
    if len(s) == 0:
        return {"n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "bigloss5_pct": 0.0}
    return {
        "n": int(len(s)),
        "wr_pct": round(float((s > 0).mean() * 100.0), 2),
        "mean_pct": round(float(s.mean() * 100.0), 3),
        "bigloss5_pct": round(float((s <= -0.05).mean() * 100.0), 2),
    }


def probe_pillar1(d: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    pools = [
        ("20cm_Morning_L1", d["l1"], "simp_ret_030", 0.0),
        ("20cm_Morning_L2_Inst", d["l2_all"][d["l2_all"]["prev_lhb_inst_net_yi"].fillna(0) >= 0.8], "t1_ret_030", 0.0),
        ("20cm_Intraday5m_L3", d["l3"], "ret_t1_close", 0.003),
    ]
    for pname, df, rc, fsub in pools:
        for ep, lo, hi in [("DEV_2025", pdl.DEV_LO, pdl.DEV_HI), ("OOS_2026", pdl.OOS_LO, pdl.OOS_HI)]:
            sub = df[(df["dt"] >= lo) & (df["dt"] <= hi)].copy()
            hp = sub["hist_peak_zt_30_120"].fillna(0).to_numpy(float)
            cool = sub["cool_quiet_days"].fillna(0).to_numpy(float)
            act5 = sub["kpl_active_5d"].fillna(0).to_numpy(float)
            mon5 = sub["zsxq_mon_5d"].fillna(0).to_numpy(float)
            zt_t1 = sub["kpl_zt_t1"].fillna(0).to_numpy(float)
            z_t = sub["zsxq_sol_t"].fillna(0).to_numpy(float)
            reig = (zt_t1 >= 2) | (z_t > 0)

            buckets = [
                ("All_Pool", np.ones(len(sub), dtype=bool)),
                ("Short_Relay_2_3d_PosFlow", (act5 >= 2) & (act5 <= 3) & (mon5 > 0)),
                ("Short_Crowded_5d", act5 >= 5),
                ("Med_Revived_Old (peak>=4,cool>=15,reig)", (hp >= 4) & (cool >= 15) & reig),
                ("Med_Fresh_New (peak<=2,reig)", (hp <= 2) & reig),
                ("Med_Unwashed_Cold (peak>=4,cool<10,mon<=0)", (hp >= 4) & (cool < 10) & (mon5 <= 0)),
            ]
            for bname, mk in buckets:
                st = _grp_stats(sub.loc[mk], rc, fsub)
                rows.append({"pool": pname, "epoch": ep, "bucket": bname, **st})
    return rows


def probe_pillar2_crossboard(d: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    # Direction 1: 10cm -> 20cm
    for pname, df, rc, fsub in [
        ("Dir1_10to20_MorningL1_All", d["l1"], "simp_ret_030", 0.0),
        ("Dir1_10to20_MorningL2_Inst", d["l2_all"][d["l2_all"]["prev_lhb_inst_net_yi"].fillna(0) >= 0.8], "t1_ret_030", 0.0),
        ("Dir1_10to20_Intraday5m_L3", d["l3"][d["l3"]["score_pruned"] >= 58.83], "ret_t1_close", 0.003),
    ]:
        for ep, lo, hi in [("DEV_2025", pdl.DEV_LO, pdl.DEV_HI), ("OOS_2026", pdl.OOS_LO, pdl.OOS_HI)]:
            sub = df[(df["dt"] >= lo) & (df["dt"] <= hi)].copy()
            c1b = sub["t1_10cm_1b_cnt"].fillna(0).to_numpy(float)
            c2p = sub["t1_10cm_2plus_cnt"].fillna(0).to_numpy(float)
            seal = sub["t1_10cm_seal_mean"].fillna(0).to_numpy(float)
            yz09 = sub["t0_0925_10cm_yizi_cnt"].fillna(0).to_numpy(float)
            for bname, mk in [
                ("All", np.ones(len(sub), dtype=bool)),
                ("10cm_Has_2plus (2板+ >=1)", c2p >= 1),
                ("10cm_No_2plus", c2p == 0),
                ("10cm_1b>=2_and_2p>=1", (c1b >= 2) & (c2p >= 1)),
                ("10cm_HighSeal (>=0.30)", seal >= 0.30),
                ("10cm_0925_Yizi (>=1)", yz09 >= 1),
            ]:
                st = _grp_stats(sub.loc[mk], rc, fsub)
                rows.append({"direction": "10cm_to_20cm", "pool": pname, "epoch": ep, "bucket": bname, **st})

    # Direction 2: 20cm -> 10cm (1to2 & 2to3)
    r12 = d["r12"].copy()
    r12["sc_1to2_base"] = score_1to2_continuous(r12, use_kpl=True, use_a2=True)
    r23 = d["r23"].copy()
    for pname, df, rc in [
        ("Dir2_20to10_1to2_All", r12, "ret_t1_030"),
        ("Dir2_20to10_1to2_S4Tree", r12, "ret_030"),
        ("Dir2_20to10_1to2_TopScoreQ80", r12[r12["sc_1to2_base"] >= r12.loc[r12["dt"] <= pdl.DEV_HI, "sc_1to2_base"].quantile(0.80)], "ret_030"),
        ("Dir2_20to10_2to3_All", r23, "ret_t1_030"),
        ("Dir2_20to10_2to3_S4Tree", r23, "ret_030"),
    ]:
        for ep, lo, hi in [("DEV_2025", pdl.DEV_LO, pdl.DEV_HI), ("OOS_2026", pdl.OOS_LO, pdl.OOS_HI)]:
            sub = df[(df["dt"] >= lo) & (df["dt"] <= hi)].copy()
            z20 = sub["t1_20cm_zt_cnt"].fillna(0).to_numpy(float)
            e20 = sub["t1_20cm_early_zt_cnt"].fillna(0).to_numpy(float)
            s20 = sub["t1_20cm_surge10_cnt"].fillna(0).to_numpy(float)
            for bname, mk in [
                ("All", np.ones(len(sub), dtype=bool)),
                ("20cm_Lead_ZT (>=1)", z20 >= 1),
                ("20cm_No_ZT (==0)", z20 == 0),
                ("20cm_Early_ZT_<=1030 (>=1)", e20 >= 1),
                ("20cm_Surge10_>=2", s20 >= 2),
            ]:
                st = _grp_stats(sub.loc[mk], rc, 0.0)
                rows.append({"direction": "20cm_to_10cm", "pool": pname, "epoch": ep, "bucket": bname, **st})
    return rows


def probe_pillar3_and_4(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"p3a_fund4y": [], "p3b_us_divert": [], "p4_v11_exits": []}
    # Pillar 3a: 4Y >=2q * >=2 funds whitelist x ZSXQ60 x mcap
    for pname, df, rc, fsub in [
        ("L2_Inst08", d["l2_all"][d["l2_all"]["prev_lhb_inst_net_yi"].fillna(0) >= 0.8], "t1_ret_030", 0.0),
        ("L2_Pool1_All", d["l2_all"], "t1_ret_030", 0.0),
        ("L1_Morning", d["l1"], "simp_ret_030", 0.0),
        ("L3_Intraday5m", d["l3"][d["l3"]["score_pruned"] >= 58.83], "ret_t1_close", 0.003),
    ]:
        for ep, lo, hi in [("DEV_2025", pdl.DEV_LO, pdl.DEV_HI), ("OOS_2026", pdl.OOS_LO, pdl.OOS_HI)]:
            sub = df[(df["dt"] >= lo) & (df["dt"] <= hi)]
            wl = sub["fund4y_q_ge2"].fillna(0).to_numpy(float) >= 2
            zr = sub["zsxq_rep_solid_60d"].fillna(0).to_numpy(float) >= 4
            for bname, mk in [("All", np.ones(len(sub), bool)), ("Fund4Y_WL (>=2q*2f)", wl), ("Non_WL", ~wl), ("WL_plus_ZSXQ60>=4", wl & zr)]:
                out["p3a_fund4y"].append({"pool": pname, "epoch": ep, "bucket": bname, **_grp_stats(sub.loc[mk], rc, fsub)})

    # Pillar 3b: US tech bear days vs theme_us_corr_60d
    for pname, df, rc, fsub in [
        ("L1_Morning", d["l1"][d["l1"]["score_l1"] >= 12.0], "simp_ret_030", 0.0),
        ("L3_Intraday5m", d["l3"][d["l3"]["score_pruned"] >= 58.83], "ret_t1_close", 0.003),
    ]:
        for ep, lo, hi in [("DEV_2025", pdl.DEV_LO, pdl.DEV_HI), ("OOS_2026", pdl.OOS_LO, pdl.OOS_HI), ("OOS_2607_Bear", "2026-07-01", "2026-07-31"), ("OOS_2610_11_Indep", "2026-10-01", "2026-11-30")]:
            sub = df[(df["dt"] >= lo) & (df["dt"] <= hi)]
            uc = sub["dyn_us_corr_60d"].fillna(0).to_numpy(float)
            bear = (sub["smh_vs_ma20"].fillna(0) < -0.025) & (sub["smh_dd20"].fillna(0) < -0.04)
            for bname, mk in [("All", np.ones(len(sub), bool)), ("US_Bear_HighCorr(>=0.20)", bear & (uc >= 0.20)), ("US_Bear_LowCorr(<0.20)", bear & (uc < 0.20))]:
                out["p3b_us_divert"].append({"pool": pname, "epoch": ep, "bucket": bname, **_grp_stats(sub.loc[mk], rc, fsub)})

    # Pillar 4: Exit tree comparison (T1 vs Simple2/ZTRide vs V1.1 4-branch) on L1, L2, L4
    l1_hit = d["l1"][d["l1"]["score_l1"] >= 12.0]  # approx amp45 dev thr check
    l2_hit = d["l2_all"][(d["l2_all"]["prev_lhb_inst_net_yi"].fillna(0) >= 0.8) & (d["l2_all"]["score_l2"] >= 4.5)]
    l4_hit = d["l4"][d["l4"]["v11_score"] >= 76.0]
    for pname, df in [("L1_Top", l1_hit), ("L2_B0_45", l2_hit), ("L4_V11_76", l4_hit)]:
        for ep, lo, hi in [("DEV_2025", pdl.DEV_LO, pdl.DEV_HI), ("OOS_2026", pdl.OOS_LO, pdl.OOS_HI)]:
            sub = df[(df["dt"] >= lo) & (df["dt"] <= hi)]
            for ex_lbl, rc in [("T1_Close", "t1_ret_030"), ("Simple2_ZTRide", "simp_ret_030"), ("V11_4Branch_TP", "v11_4b_ret_030")]:
                if rc in sub.columns:
                    out["p4_v11_exits"].append({"pool": pname, "epoch": ep, "exit": ex_lbl, **_grp_stats(sub, rc, 0.0)})
    return out


def main() -> None:
    with open(pdl.CACHE_DIR / "unified_cache_full.pkl", "rb") as f:
        d = pickle.load(f)

    p1_rows = probe_pillar1(d)
    p2_rows = probe_pillar2_crossboard(d)
    p34 = probe_pillar3_and_4(d)

    pd.DataFrame(p1_rows).to_csv(pdl.CACHE_DIR / "probe_pillar1.csv", index=False)
    pd.DataFrame(p2_rows).to_csv(pdl.OUT_DIR / "cross_board_mutual_help.csv", index=False)
    (pdl.CACHE_DIR / "probe_p34.json").write_text(json.dumps(p34, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== PILLAR 1: Theme Short & Medium Revival Contrast ===")
    print(pd.DataFrame(p1_rows).to_string(index=False))
    print("\n=== PILLAR 2: Cross-Board Mutual Help (10cm <-> 20cm) ===")
    print(pd.DataFrame(p2_rows).to_string(index=False))
    print("\n=== PILLAR 3a: 4Y Fund Whitelist ===")
    print(pd.DataFrame(p34["p3a_fund4y"]).to_string(index=False))
    print("\n=== PILLAR 3b: US Bear Dynamic Corr Diversion ===")
    print(pd.DataFrame(p34["p3b_us_divert"]).to_string(index=False))
    print("\n=== PILLAR 4: Exit Tree (T1 vs Simple2 vs V11 4-Branch) ===")
    print(pd.DataFrame(p34["p4_v11_exits"]).to_string(index=False))


if __name__ == "__main__":
    main()
