#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_is_anatomy.py
STRICTLY IN-SAMPLE (IS: 2021-01-04 .. 2024-12-30) physical anatomy of S2 (Rotation V3).
Reads ONLY s2_elig_trunc.parquet & BD_TRUNC / NF_TRUNC (zero OOS data access!).
Diagnoses:
  1. Within-day cross-sectional IC & Q5-Q1 spread of sector vs intra-sector vs stock features.
  2. Stratified fwd_10d / fwd_5d / mfe_60d on S2_ROT1 >= 85 near-pass pool & >= 91 pass pool.
  3. Sector-igniting vs Sector-extended (S3 overlap) vs Cold-isolated-stock breakdown.
  4. Actual IS standalone & V3.2 merged trade autopsy of current S2_ROT1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import resource
import sys
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert not any(m in sys.modules for m in ("yf" + "inance", "ak" + "share"))

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_s2_sector_first_leader_20261202"
NF_TRUNC = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_trunc_20241231"
BD_TRUNC = Path("/tmp/v3_refine_bundle_trunc")

for _p in (
    str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"),
    str(SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _v32_sim_engine as vs  # noqa: E402
import _s1_strat_lib as lib  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _daily_cs_ic(df: pd.DataFrame, factors: list[str], target: str = "fwd_10d_net") -> pd.DataFrame:
    sub = df[df[target].notna() & df["buyable_next"]].copy()
    rows = []
    for fac in factors:
        ics = []
        q5_q1 = []
        for _, g in sub.groupby("ts", sort=False):
            v = g[[fac, target]].dropna()
            if len(v) < 30 or v[fac].nunique() < 4:
                continue
            r, _ = spearmanr(v[fac], v[target])
            if np.isfinite(r):
                ics.append(float(r))
            qs = pd.qcut(v[fac].rank(method="first"), 5, labels=False)
            q5_q1.append(float(v.loc[qs == 4, target].mean() - v.loc[qs == 0, target].mean()))
        rows.append({
            "factor": fac,
            "n_days": len(ics),
            f"mean_ic_{target}": round(float(np.mean(ics)), 4) if ics else np.nan,
            f"ic_ir_{target}": round(float(np.mean(ics) / max(np.std(ics), 1e-9)), 3) if ics else np.nan,
            f"q5_q1_{target}_pp": round(float(np.mean(q5_q1)), 2) if q5_q1 else np.nan,
        })
    return pd.DataFrame(rows)


def _strat_table(sub: pd.DataFrame, group_name: str, bins: list[tuple[str, pd.Series]]) -> list[dict]:
    out = []
    for lbl, mask in bins:
        g = sub[mask & sub["fwd_10d_net"].notna()]
        if len(g) == 0:
            continue
        td = (g["mfe_60d"] >= 40.0) & (g["vx60"] >= 2.0)
        out.append({
            "group": group_name,
            "bucket": lbl,
            "n": int(len(g)),
            "n_days": int(g["ts"].nunique()),
            "wr_5d": round(float((g["fwd_5d_net"] > 0).mean() * 100.0), 1),
            "wr_10d": round(float((g["fwd_10d_net"] > 0).mean() * 100.0), 1),
            "mean_5d": round(float(g["fwd_5d_net"].mean()), 2),
            "mean_10d": round(float(g["fwd_10d_net"].mean()), 2),
            "med_10d": round(float(g["fwd_10d_net"].median()), 2),
            "mean_20d": round(float(g["fwd_20d_net"].mean()), 2),
            "mfe10_mean": round(float(g["mfe_10d"].mean()), 2),
            "td60_2x_pct": round(float(td.mean() * 100.0), 1),
        })
    return out


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "s2_elig_trunc.parquet")
    assert df["date"].max() <= "2024-12-31", "TRUNC leak!"
    print(f"Loaded IS trunc: {len(df)} rows across {df['date'].nunique()} active S2 days ({df['date'].min()}..{df['date'].max()}), RSS={rss_mb()} MB")

    # Clean pool: not s5a_strict, buyable_next, valid sw2
    clean = df[(~df["s5a_strict"]) & df["buyable_next"]].copy()
    valid_sec = clean[clean["sw2"] != "未知"].copy()
    near_pool = valid_sec[valid_sec["sc_orig"] >= 84].copy()
    pass_pool = valid_sec[valid_sec["sc_orig"] >= 91].copy()
    print(f"Clean buyable={len(clean)}, valid_sec={len(valid_sec)}, near(>=84)={len(near_pool)}, pass(>=91)={len(pass_pool)}")

    # 1. Cross-sectional IC on ALL clean buyable vs near(>=84)
    facs = [
        "sc_orig", "rk_wave", "rk_20cm", "brk180", "amt20v60", "r1", "r5", "r20", "pos180", "amtr20",
        "sw2_el", "sw2_d5", "sw2_d20", "sw2_zt5", "sw2_zt1_cnt", "sw2_inst_l3", "sw2_streak",
        "sw2_r1", "sw2_r3", "sw2_r5", "sw2_r20", "sw2_t5_r20", "sw2_dd40_min10", "sw2_sh_ratio", "sw2_sh1v5", "sw2_pab20",
        "intra_r1_rk", "intra_r5_rk", "intra_r20_rk", "intra_brk180_rk", "intra_amt_rk", "r1_ex_sw2", "r5_ex_sw2", "r20_ex_sw2",
    ]
    ic_all_10 = _daily_cs_ic(valid_sec, facs, "fwd_10d_net")
    ic_all_5 = _daily_cs_ic(valid_sec, facs, "fwd_5d_net")
    ic_near_10 = _daily_cs_ic(near_pool, facs, "fwd_10d_net")
    ic_near_mfe = _daily_cs_ic(near_pool, facs, "mfe_60d")
    ic_tbl = ic_all_10.merge(ic_all_5[["factor", "mean_ic_fwd_5d_net"]], on="factor")
    ic_tbl = ic_tbl.merge(ic_near_10[["factor", "mean_ic_fwd_10d_net", "q5_q1_fwd_10d_net_pp"]].rename(columns={"mean_ic_fwd_10d_net": "near_ic_10d", "q5_q1_fwd_10d_net_pp": "near_q5q1_10d"}), on="factor")
    ic_tbl = ic_tbl.merge(ic_near_mfe[["factor", "mean_ic_mfe_60d"]].rename(columns={"mean_ic_mfe_60d": "near_ic_mfe60"}), on="factor")
    ic_tbl = ic_tbl.sort_values("near_ic_10d", ascending=False)
    ic_tbl.to_csv(OUT_DIR / "is_anatomy_ic.csv", index=False)
    print("\n=== IS Cross-Sectional IC (All valid buyable & Near >= 84) ===")
    print(ic_tbl.to_string(index=False))

    # 2. Stratification on pass_pool (>= 91) and near_pool (>= 84)
    rows_strat = []
    for pname, sub_p in [("PASS_91", pass_pool), ("NEAR_84", near_pool)]:
        rows_strat.extend(_strat_table(sub_p, f"{pname}_sw2_rk_el", [
            ("Top5 sw2_el", sub_p["sw2_rk_el"] <= 5),
            ("6-15 sw2_el", (sub_p["sw2_rk_el"] > 5) & (sub_p["sw2_rk_el"] <= 15)),
            ("16-35 sw2_el", (sub_p["sw2_rk_el"] > 15) & (sub_p["sw2_rk_el"] <= 35)),
            (">35 cold sw2_el", sub_p["sw2_rk_el"] > 35),
        ]))
        rows_strat.extend(_strat_table(sub_p, f"{pname}_sw2_rk_r5", [
            ("Top5 sw2_r5", sub_p["sw2_rk_r5"] <= 5),
            ("6-15 sw2_r5", (sub_p["sw2_rk_r5"] > 5) & (sub_p["sw2_rk_r5"] <= 15)),
            ("16-35 sw2_r5", (sub_p["sw2_rk_r5"] > 15) & (sub_p["sw2_rk_r5"] <= 35)),
            (">35 weak sw2_r5", sub_p["sw2_rk_r5"] > 35),
        ]))
        rows_strat.extend(_strat_table(sub_p, f"{pname}_sw2_rk_r1", [
            ("Top5 sw2_r1", sub_p["sw2_rk_r1"] <= 5),
            ("6-15 sw2_r1", (sub_p["sw2_rk_r1"] > 5) & (sub_p["sw2_rk_r1"] <= 15)),
            ("16-35 sw2_r1", (sub_p["sw2_rk_r1"] > 15) & (sub_p["sw2_rk_r1"] <= 35)),
            (">35 weak sw2_r1", sub_p["sw2_rk_r1"] > 35),
        ]))
        rows_strat.extend(_strat_table(sub_p, f"{pname}_sw2_rk_r20", [
            ("Top5 sw2_r20 (S3 hot)", sub_p["sw2_rk_r20"] <= 5),
            ("6-15 sw2_r20", (sub_p["sw2_rk_r20"] > 5) & (sub_p["sw2_rk_r20"] <= 15)),
            ("16-40 sw2_r20 (mid)", (sub_p["sw2_rk_r20"] > 15) & (sub_p["sw2_rk_r20"] <= 40)),
            (">40 laggard sw2_r20", sub_p["sw2_rk_r20"] > 40),
        ]))
        rows_strat.extend(_strat_table(sub_p, f"{pname}_sw2_inst_l3", [
            ("inst >= 0.30", sub_p["sw2_inst_l3"] >= 0.30),
            ("0 <= inst < 0.30", (sub_p["sw2_inst_l3"] >= 0.0) & (sub_p["sw2_inst_l3"] < 0.30)),
            ("inst < 0.0", sub_p["sw2_inst_l3"] < 0.0),
            ("inst NaN", sub_p["sw2_inst_l3"].isna()),
        ]))
        rows_strat.extend(_strat_table(sub_p, f"{pname}_sw2_zt1_cnt", [
            ("zt1 >= 3", sub_p["sw2_zt1_cnt"] >= 3),
            ("zt1 == 1..2", (sub_p["sw2_zt1_cnt"] >= 1) & (sub_p["sw2_zt1_cnt"] <= 2)),
            ("zt1 == 0", sub_p["sw2_zt1_cnt"] == 0),
        ]))
        rows_strat.extend(_strat_table(sub_p, f"{pname}_sw2_sh_ratio", [
            ("sh_ratio >= 1.25", sub_p["sw2_sh_ratio"] >= 1.25),
            ("1.0 <= sh_ratio < 1.25", (sub_p["sw2_sh_ratio"] >= 1.0) & (sub_p["sw2_sh_ratio"] < 1.25)),
            ("sh_ratio < 1.0", sub_p["sw2_sh_ratio"] < 1.0),
        ]))
        rows_strat.extend(_strat_table(sub_p, f"{pname}_sw2_streak", [
            ("streak == 0", sub_p["sw2_streak"] == 0),
            ("streak 1..2", (sub_p["sw2_streak"] >= 1) & (sub_p["sw2_streak"] <= 2)),
            ("streak >= 3 (overhot)", sub_p["sw2_streak"] >= 3),
        ]))
        rows_strat.extend(_strat_table(sub_p, f"{pname}_intra_r1_rk", [
            ("intra_r1 >= 0.90 (true ldr)", sub_p["intra_r1_rk"] >= 0.90),
            ("0.70 <= intra_r1 < 0.90", (sub_p["intra_r1_rk"] >= 0.70) & (sub_p["intra_r1_rk"] < 0.90)),
            ("intra_r1 < 0.70", sub_p["intra_r1_rk"] < 0.70),
        ]))
        rows_strat.extend(_strat_table(sub_p, f"{pname}_intra_r20_rk", [
            ("intra_r20 >= 0.85", sub_p["intra_r20_rk"] >= 0.85),
            ("0.60 <= intra_r20 < 0.85", (sub_p["intra_r20_rk"] >= 0.60) & (sub_p["intra_r20_rk"] < 0.85)),
            ("intra_r20 < 0.60", sub_p["intra_r20_rk"] < 0.60),
        ]))

    # Day-level Top-1 pick of current S2_ROT1 vs Sector-filtered Top-1
    top1_orig = pass_pool.sort_values(["ts", "sc_orig", "tie_orig"], ascending=[True, False, False]).groupby("ts", sort=False).head(1)
    rows_strat.extend(_strat_table(top1_orig, "ORIG_TOP1_sw2_rk_el", [
        ("Top5 sw2_el", top1_orig["sw2_rk_el"] <= 5),
        ("6-15 sw2_el", (top1_orig["sw2_rk_el"] > 5) & (top1_orig["sw2_rk_el"] <= 15)),
        ("16-35 sw2_el", (top1_orig["sw2_rk_el"] > 15) & (top1_orig["sw2_rk_el"] <= 35)),
        (">35 cold sw2_el", top1_orig["sw2_rk_el"] > 35),
    ]))
    rows_strat.extend(_strat_table(top1_orig, "ORIG_TOP1_sw2_rk_r5", [
        ("Top5 sw2_r5", top1_orig["sw2_rk_r5"] <= 5),
        ("6-15 sw2_r5", (top1_orig["sw2_rk_r5"] > 5) & (top1_orig["sw2_rk_r5"] <= 15)),
        (">15 weak sw2_r5", top1_orig["sw2_rk_r5"] > 15),
    ]))
    rows_strat.extend(_strat_table(top1_orig, "ORIG_TOP1_sw2_rk_t5_r20", [
        ("t5_rk <= 12 (S3 zone)", top1_orig["sw2_rk_t5_r20"] <= 12),
        ("13..25", (top1_orig["sw2_rk_t5_r20"] > 12) & (top1_orig["sw2_rk_t5_r20"] <= 25)),
        (">25 non-S3 zone", top1_orig["sw2_rk_t5_r20"] > 25),
    ]))

    st_df = pd.DataFrame(rows_strat)
    st_df.to_csv(OUT_DIR / "is_anatomy_strat.csv", index=False)
    print("\n=== IS Stratified Outcomes (PASS_91 & ORIG_TOP1) ===")
    print(st_df[st_df["group"].str.startswith(("PASS_91", "ORIG_TOP1"))].to_string(index=False))

    # 3. IS Baseline Simulator Trade Autopsy (Standalone S2 + Merged V3.2)
    ctx_t = vs.load_v32_context(NF_TRUNC, BD_TRUNC, cutoff_str="2024-12-31")
    r_s2, _ = vs.sim_v32(ctx_t, strat_spec={"S2": vs.V32_SPEC["S2"]}, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R0", s5a_target_fams=("S2",), s5a_mode="skip")
    r_v32, _ = vs.sim_v32(ctx_t, strat_spec=vs.V32_SPEC, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip")

    tr_s2 = r_s2["trades"].merge(
        df[["date", "ticker", "sw2_rk_el", "sw2_rk_r1", "sw2_rk_r5", "sw2_rk_r20", "sw2_rk_t5_r20", "sw2_inst_l3", "sw2_zt1_cnt", "sw2_zt5", "sw2_sh_ratio", "sw2_streak", "intra_r1_rk", "intra_r20_rk", "r1", "r20"]],
        left_on=["signal_date", "ticker"], right_on=["date", "ticker"], how="left"
    )
    tr_s2.to_csv(OUT_DIR / "is_orig_s2_trades_autopsy.csv", index=False)

    print(f"\n=== IS Standalone S2_ORIG ({len(tr_s2)} trades) by sw2_rk_el ===")
    print("  Median sw2_rk_el:", tr_s2["sw2_rk_el"].median(), "Mean:", round(tr_s2["sw2_rk_el"].mean(), 1))
    print("  sw2_rk_el <= 15:", len(tr_s2[tr_s2["sw2_rk_el"] <= 15]), "mean ret:", round(tr_s2.loc[tr_s2["sw2_rk_el"] <= 15, "ret_pct"].mean(), 2), "wr:", round((tr_s2.loc[tr_s2["sw2_rk_el"] <= 15, "ret_pct"] > 0).mean() * 100, 1))
    print("  sw2_rk_el > 15:", len(tr_s2[tr_s2["sw2_rk_el"] > 15]), "mean ret:", round(tr_s2.loc[tr_s2["sw2_rk_el"] > 15, "ret_pct"].mean(), 2), "wr:", round((tr_s2.loc[tr_s2["sw2_rk_el"] > 15, "ret_pct"] > 0).mean() * 100, 1))
    print("  sw2_rk_el > 30:", len(tr_s2[tr_s2["sw2_rk_el"] > 30]), "mean ret:", round(tr_s2.loc[tr_s2["sw2_rk_el"] > 30, "ret_pct"].mean(), 2), "wr:", round((tr_s2.loc[tr_s2["sw2_rk_el"] > 30, "ret_pct"] > 0).mean() * 100, 1))

    print("\n--- Top 10 Worst IS S2_ORIG Trades ---")
    for r in tr_s2.sort_values("ret_pct").head(10).itertuples(index=False):
        print(f"  {r.signal_date} {r.ticker} {r.name:6s} [{r.sw2}] sc={r.score} ret={r.ret_pct:+6.2f}% rk_el={r.sw2_rk_el} rk_r5={r.sw2_rk_r5} rk_r1={r.sw2_rk_r1} rk_r20={r.sw2_rk_r20} inst={r.sw2_inst_l3:.2f} zt1={r.sw2_zt1_cnt}")

    print("\n--- Top 10 Best IS S2_ORIG Trades ---")
    for r in tr_s2.sort_values("ret_pct", ascending=False).head(10).itertuples(index=False):
        print(f"  {r.signal_date} {r.ticker} {r.name:6s} [{r.sw2}] sc={r.score} ret={r.ret_pct:+6.2f}% rk_el={r.sw2_rk_el} rk_r5={r.sw2_rk_r5} rk_r1={r.sw2_rk_r1} rk_r20={r.sw2_rk_r20} inst={r.sw2_inst_l3:.2f} zt1={r.sw2_zt1_cnt}")

    # Check S3 IS trades & sector overlap in BD_TRUNC
    s3_pq = pd.read_parquet(BD_TRUNC / "s3_c_sigs.parquet")
    s3_pass = s3_pq[s3_pq["score"] >= 118].copy()
    print(f"\nIS S3 active days={s3_pass['signal_date'].nunique()}, S2-S3 same-day same-sw2 rate (S2 orig top1 on S3 days):")
    m_ov = top1_orig.merge(s3_pass.groupby("signal_date").head(1)[["signal_date", "sw2", "ticker"]], left_on="date", right_on="signal_date", suffixes=("_s2", "_s3"))
    print(f"  n_overlap_days={len(m_ov)}, same_sw2={(m_ov['sw2_s2'] == m_ov['sw2_s3']).sum()} ({round((m_ov['sw2_s2'] == m_ov['sw2_s3']).mean()*100,1) if len(m_ov) else 0}%)")
    print(f"V3.2 IS trades by strat: {r_v32['trades']['orig_strat'].value_counts().to_dict()}, RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
