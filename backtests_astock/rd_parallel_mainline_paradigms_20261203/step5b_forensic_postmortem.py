#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step5b_forensic_postmortem.py
=============================
Read-only post-mortem forensics on why frozen R9 models (P2_20cmB, P4_FB, P4_PB)
and Track P5 fusion decayed in VAULT (`2025-07-01 .. 2026-12-02`) despite strong IS + VAL.
Strictly diagnostic (ZERO tuning or re-optimization on VAULT).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _parallel_engine as pe  # noqa: E402
import step4_10round_evolution as s4  # noqa: E402
import step4d_r9_val_checkpoint as s4d  # noqa: E402


def pillar_decay_audit(df_sub: pd.DataFrame, ret_col: str, conds: list[tuple[str, pd.Series]], title: str) -> None:
    print(f"\n=== [{title}] Factor/Condition Sign Stability: IS+VAL (21-25H1) vs VAULT (25H2-26) ===")
    pre = df_sub["buy_date"] <= "2025-06-30"
    vlt = df_sub["buy_date"] >= "2025-07-01"
    y = df_sub[ret_col].to_numpy(float)
    print(f"  {'Condition':28s} | {'Pre_N':>5s} {'Pre_Diff%':>9s} {'Pre_WR':>6s} | {'Vlt_N':>5s} {'Vlt_Diff%':>9s} {'Vlt_WR':>6s} | {'Flip?':>5s}")
    for nm, m in conds:
        m_arr = np.asarray(m, dtype=bool)
        mp1, mp0 = pre.to_numpy() & m_arr, pre.to_numpy() & (~m_arr)
        mv1, mv0 = vlt.to_numpy() & m_arr, vlt.to_numpy() & (~m_arr)
        d_pre = (np.nanmean(y[mp1]) - np.nanmean(y[mp0])) * 100.0 if mp1.sum() >= 10 and mp0.sum() >= 10 else np.nan
        d_vlt = (np.nanmean(y[mv1]) - np.nanmean(y[mv0])) * 100.0 if mv1.sum() >= 10 and mv0.sum() >= 10 else np.nan
        wr_pre = np.nanmean(y[mp1] > 0) * 100.0 if mp1.sum() >= 10 else np.nan
        wr_vlt = np.nanmean(y[mv1] > 0) * 100.0 if mv1.sum() >= 10 else np.nan
        flip = "FLIP" if (np.isfinite(d_pre) and np.isfinite(d_vlt) and d_pre * d_vlt < 0 and abs(d_pre) > 0.3) else "ok"
        print(f"  {nm:28s} | {int(mp1.sum()):5d} {d_pre:+8.2f}% {wr_pre:5.1f}% | {int(mv1.sum()):5d} {d_vlt:+8.2f}% {wr_vlt:5.1f}% | {flip:>5s}")


def main() -> None:
    df_full = pd.read_parquet(CACHE_DIR / "mother_pool_full_200plus.parquet")
    p2 = df_full[df_full["in_p2_zt"] & df_full["buy_ok_0925"] & (df_full["buy_op_ret"] > -0.03)].copy().reset_index(drop=True)
    p2["_sc"] = s4.score_p2_20cm_nondeep(p2, "base")

    p2_conds = [
        ("any_q2==1 (+5)", p2["any_q2"] == 1),
        ("any_q1==1 (+3)", p2["any_q1"] == 1),
        ("best_sub_sp>=1.2 (+5)", p2["best_sub_sp"] >= 1.2),
        ("best_sub_sp==0 (-4)", p2["best_sub_sp"] == 0.0),
        ("any_bcn08==1 (+4)", p2["any_bcn08"] == 1),
        ("best_sub_rel10<=4% (+6)", p2["best_sub_rel10"] <= 0.04),
        ("best_sub_rel10>=14% (-7)", p2["best_sub_rel10"] >= 0.14),
        ("best_sub_diff<=0.25 (+4)", p2["best_sub_diff"] <= 0.25),
        ("lock_top10>=50 (+7)", p2["lock_top10_pct"].fillna(35) >= 50.0),
        ("reopen_cnt>=2 (+7)", p2["reopen_cnt"].fillna(0) >= 2),
        ("prev_is_yizi (+8)", p2["prev_is_yizi"]),
        ("ir_con_20d>=1 (+7)", p2["ir_con_20d"] >= 1),
        ("ir_qa_20d>=1 (+5)", p2["ir_qa_20d"] >= 1),
        ("kpl_add_tot>=1 (+4)", p2["kpl_add_tot"] >= 1),
        ("rzmre_yi>=0.5 (+5)", p2["rzmre_yi"].fillna(0) >= 0.5),
        ("fund_cnt>=20 (-6)", p2["fund_cnt"] >= 20),
        ("mkt_20cm_zt<=6 (+6)", p2["mkt_20cm_zt"] <= 6),
        ("mkt_20cm_zt>=14 (-10)", p2["mkt_20cm_zt"] >= 14),
        ("c300_ret_5d<=-1% (+5)", p2["c300_ret_5d"] <= -0.01),
        ("c300_ret_5d>=3% (-6)", p2["c300_ret_5d"] >= 0.03),
    ]
    pillar_decay_audit(p2, "r_open_ztext", p2_conds, "P2_Resonance_20cmB (r_open_ztext)")

    p4fb = df_full[df_full["in_p4_fb"] & df_full["buy_ok_0925"] & (df_full["prev_streak"].isin([2, 3]))].copy().reset_index(drop=True)
    fb_conds = [
        ("sw2_t2>=58 (+7)", p4fb["sw2_t2"] >= 58.0),
        ("any_q1==1 (+5)", p4fb["any_q1"] == 1),
        ("best_sub_el20>=2 (+6)", p4fb["best_sub_el20"] >= 2.0),
        ("any_bcn05==1 (+7)", p4fb["any_bcn05"] == 1),
        ("all_q3==1 (-12)", p4fb["all_q3"] == 1),
        ("buy_op in [-5%,0%) (+6)", (p4fb["buy_op_ret"] >= -0.05) & (p4fb["buy_op_ret"] < 0.0)),
        ("buy_op>=+2% (-8)", p4fb["buy_op_ret"] >= 0.02),
        ("mkt_zt_vs_ma5<=0.90 (+6)", p4fb["mkt_zt_vs_ma5"] <= 0.90),
        ("reg_total_10d>=1|zdjk (-10)", (p4fb["reg_total_10d"] >= 1) | p4fb["zdjk_active"]),
    ]
    pillar_decay_audit(p4fb, "r_open_d2c", fb_conds, "P4_Resonance_FB (r_open_d2c)")

    # Check Base Universe Mean Return by Half-Year across all 5 Mother Pools
    print("\n=== [REGIME BASELINE DRIFT: Unfiltered Mother Pool Mean Return by Period] ===")
    periods = [("2021", "2021-03-01", "2021-12-31"), ("2022", "2022-01-01", "2022-12-31"), ("2023", "2023-01-01", "2023-12-31"), ("2024_ex924", "2024-01-01", "2024-12-31"), ("2025H1", "2025-01-01", "2025-06-30"), ("VAULT_25H2", "2025-07-01", "2025-12-31"), ("VAULT_2026", "2026-01-01", "2026-12-02")]
    for pnm, sub_df, rc in [
        ("P2_20cmB_Pool", p2, "r_open_ztext"),
        ("P4_FB_Pool", p4fb, "r_open_d2c"),
        ("P4_PB_Pool", df_full[df_full["in_p4_pb"] & df_full["buy_ok_0925"]], "r_open_ztext"),
        ("P1_10cm1B_Pool", df_full[df_full["in_p1"] & df_full["buy_ok_0925"]], "r_open_ztext"),
        ("P3_Midcap_Pool", df_full[df_full["in_p3"] & df_full["buy_ok_0925"]], "r_open_d2c"),
    ]:
        parts = []
        for lbl, lo, hi in periods:
            m = (sub_df["buy_date"] >= lo) & (sub_df["buy_date"] <= hi)
            if lbl == "2024_ex924":
                m &= ~((sub_df["buy_date"] >= "2024-09-24") & (sub_df["buy_date"] <= "2024-10-10"))
            vals = sub_df.loc[m, rc].dropna()
            parts.append(f"{lbl}:{vals.mean()*100:+.2f}%({len(vals)})" if len(vals) else f"{lbl}:NA")
        print(f"  {pnm:16s} | " + " | ".join(parts))

    # Print P5 Fusion swap/new-trade stats from summary.json
    sj = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf-8"))
    print("\n=== [P5 FUSION DETAIL FROM summary.json] ===")
    for k, v in sj["p5_v232_empty_slot_fusion"].items():
        w = v["windows"]
        print(f"  {k:36s} | kept={v['v23_kept']}/273 new={v['new_added']} swaps={v['n_preempt_swaps']} blk={v['n_blocked']} | new_stats={v['new_stats']} | corr_v23={w['FULL_5Y']['corr_v23']}")


if __name__ == "__main__":
    main()