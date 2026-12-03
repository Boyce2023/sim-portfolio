#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r5e_surgical_stage2_is.py — Inspect conditional winners/traps INSIDE W2>=84 + G16 in IS (<=2023-12-31),
and test Two-Stage Cascade (Stage 1: W2 Shrink Core, Stage 2: 606-Vector Cross-Strategy Filter & Re-Rank)
for BOTH EOD 14:55 and T+1 09:25 Open across High-WR Exit Trees.
STRICT LOCK: IS ONLY (<= 2023-12-31). Zero VAL, Zero VAULT, Zero yfinance (D12).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_500vec import CACHE_DIR, WORK_DIR, load_price_hub
from _exits_500vec import IS_SUBPERIODS, build_sell_helpers, eval_d15_modern, simulate_exits_batch

OLD_SC_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_10round_20261202/e2_monster_wave2_10r")
if str(OLD_SC_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_SC_DIR))
from _scorecard_14f import compute_w2_14f_pro

EXCLUDE_EOD = {"alt_gb_read_cs_pct", "alt_gb_cmt_ratio", "d7_gb_3d", "d7_gb_pre15_t", "d7_xq_vs_gb_3d"}


def main() -> None:
    t0 = time.time()
    df_is = pd.read_parquet(CACHE_DIR / "is_600f_exits.parquet")
    assert df_is["date"].max() <= "2023-12-31"
    dim_map = json.loads((CACHE_DIR / "factor_meta_600.json").read_text(encoding="utf-8"))

    hub = load_price_hub(end_cutoff="2023-12-31")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df_is["ti_hub"] = df_is["date"].map(d["d2i"]).astype(np.int32)
    df_is["j_hub"] = df_is["code"].map(d["c2j"]).astype(np.int32)
    df_is["buy_ti_hub"] = df_is["ti_hub"]
    df_is["sc_w2"], _ = compute_w2_14f_pro(df_is)

    # Load Cond Ridge OOF spec fitted on W2>=75 in R5d
    cond_spec = json.loads((CACHE_DIR / "cond_ridge_spec_is.json").read_text(encoding="utf-8"))
    # Recompute strictly OOF within IS on W2>=82 / W2>=75
    m75 = (
        (df_is["is_20"] == 0) & (df_is["amt_t_yi"] >= 1.5) & (df_is["days_listed_hub"] >= 180)
        & (df_is["d8_mkt_ew_ret_5d"] > -0.03) & (df_is["d8_mkt_zhaban_rate_t"] < 0.36) & (df_is["sc_w2"] >= 75)
    )
    sub75 = df_is[m75].copy().reset_index(drop=True)
    Xc = sub75[cond_spec["features"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y12 = (1.0 + sub75["r4_TP12D5_ret"].to_numpy(float)) * 0.997 - 1.0
    y15 = (1.0 + sub75["r4_TP15D7_ret"].to_numpy(float)) * 0.997 - 1.0
    y_dual = 0.40 * np.clip(y12 * 10.0, -1.5, 2.0) + 0.35 * ((y12 > 0).astype(float) - 0.40) + 0.25 * np.clip(y15 * 10.0, -1.5, 2.0)
    yr_a = sub75["date"].str[:4].to_numpy()
    oof_c = np.zeros(len(sub75), dtype=np.float64)
    for vm in (yr_a <= "2021", yr_a == "2022", yr_a == "2023"):
        tm = ~vm
        mu = np.nanmean(Xc[tm], axis=0)
        sd = np.where(np.nanstd(Xc[tm], axis=0) > 1e-8, np.nanstd(Xc[tm], axis=0), 1.0)
        Xtr = np.clip(np.nan_to_num((Xc[tm] - mu) / sd, nan=0.0), -3.0, 3.0)
        Xva = np.clip(np.nan_to_num((Xc[vm] - mu) / sd, nan=0.0), -3.0, 3.0)
        yt = np.nan_to_num(y_dual[tm] - np.nanmean(y_dual[tm]), nan=0.0)
        beta = np.linalg.solve(Xtr.T @ Xtr + 250.0 * np.eye(Xtr.shape[1]), Xtr.T @ yt)
        oof_c[vm] = Xva @ beta
    sub75["ridge_oof_z"] = (oof_c - np.median(oof_c)) / max(np.std(oof_c), 1e-9)

    # Filter to W2 >= 83 and W2 >= 85 and scan top 20 conditional factors inside W2 >= 83!
    sub83 = sub75[sub75["sc_w2"] >= 83].copy().reset_index(drop=True)
    y12_83 = (1.0 + sub83["r4_TP12D5_ret"].to_numpy(float)) * 0.997 - 1.0
    y15_83 = (1.0 + sub83["r4_TP15D7_ret"].to_numpy(float)) * 0.997 - 1.0
    print(f"W2>=83+G16 IS pool: n={len(sub83)} | TP12D5 raw wr={(y12_83>0).mean()*100:.1f}%, mean={y12_83.mean()*100:+.2f}% | TP15D7 raw wr={(y15_83>0).mean()*100:.1f}%, mean={y15_83.mean()*100:+.2f}%")

    c83 = []
    for fn in list(dim_map.keys()) + ["ridge_oof_z"]:
        if fn not in sub83.columns or fn in EXCLUDE_EOD or fn.startswith("t1o_"):
            continue
        x = sub83[fn].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y12_83)
        if ok.sum() < 100 or np.std(x[ok]) < 1e-12:
            continue
        r12 = float(spearmanr(x[ok], y12_83[ok])[0])
        r15 = float(spearmanr(x[ok], y15_83[ok])[0])
        rwr = float(spearmanr(x[ok], (y12_83[ok] > 0).astype(float))[0])
        c83.append((fn, abs(r12) + abs(r15) + abs(rwr), r12, r15, rwr))
    c83.sort(key=lambda x: -x[1])
    print("\n=== Top 25 Factors INSIDE W2>=83+G16 in IS (n=370) ===")
    for fn, _, r12, r15, rwr in c83[:25]:
        print(f"  {fn:30s} | ic12={r12:+.4f} ic15={r15:+.4f} ic_wr12={rwr:+.4f}")

    # Test Surgical Stage-2 Filters + Re-ranking on EOD W2>=83/84/85!
    print("\n=== Surgical Stage-2 Cascade PK (EOD 14:55, IS, 30 bps) ===")
    # Construct Stage-2 Vector Quality Score `vec_q` using strictly 3/3 consistent orthogonal mines/boosters
    def col(df_, nm, dflt=0.0):
        return np.nan_to_num(df_[nm].to_numpy(dtype=np.float64), nan=dflt) if nm in df_.columns else np.full(len(df_), dflt)

    # Pure interpretable Stage-2 score (centered around 0)
    rz_zb = sub75["d6_rzyezb_pct"].to_numpy(float) if "d6_rzyezb_pct" in sub75.columns else np.full(len(sub75), np.nan)
    s2_score = (
        np.where(col(sub75, "v33_clx_mine") > 0.5, -20.0, 0.0)
        + np.where(col(sub75, "alt_xq_crowd_trap") > 0.5, -20.0, 0.0)
        + np.where(np.isfinite(rz_zb) & (rz_zb >= 6.0), -6.0, 0.0)
        + np.where(col(sub75, "d1_m_trend_monster") > 0.5, 3.0, 0.0)
        + np.where(col(sub75, "d1_pk_tot_open_cnt") >= 1.0, 3.0, -2.0)
        + np.where(col(sub75, "v33_etf22_amt_spike") >= 1.15, 3.0, 0.0)
        + np.where(col(sub75, "alt_fh_heat_20d_z") >= 1.3, -4.0, 0.0)
        + np.where(col(sub75, "d8_mkt_zb_3d_avg") >= 0.35, -4.0, 0.0)
        + np.where(col(sub75, "d2_amp_ratio") >= 0.50, 2.0, -3.0)
        + np.where(col(sub75, "vec_cs_alt_xq_surge_5v60") >= 0.65, 2.0, 0.0)
        + 3.0 * np.clip(sub75["ridge_oof_z"].to_numpy(float), -2.0, 2.0)
    )
    sub75["s2_vec_q"] = s2_score
    sub75["sc_stage2_rank"] = np.clip(sub75["sc_w2"] + s2_score * 0.6, 0.0, 100.0)

    # Test combinations of W2 >= 83/84/85 & Stage-2 >= cut & exits
    for w2_cut, s2_cut, rk_col in [
        (85.0, -999.0, "sc_w2"),
        (85.0, -3.0, "sc_stage2_rank"),
        (85.0, 0.0, "sc_stage2_rank"),
        (85.0, 2.0, "sc_stage2_rank"),
        (84.0, 0.0, "sc_stage2_rank"),
        (84.0, 2.0, "sc_stage2_rank"),
        (83.0, 2.0, "sc_stage2_rank"),
        (83.0, 4.0, "sc_stage2_rank"),
    ]:
        pt = sub75[(sub75["sc_w2"] >= w2_cut) & (sub75["s2_vec_q"] >= s2_cut)]
        for ex_l, rc, ec in [
            ("TP15D7", "r4_TP15D7_ret", "r4_TP15D7_ex"),
            ("TP12D5", "r4_TP12D5_ret", "r4_TP12D5_ex"),
            ("BE715D5", "r4_BE715D5_ret", "r4_BE715D5_ex"),
            ("SPL716D5", "r4_SPL716D5_ret", "r4_SPL716D5_ex"),
            ("SPL818D5", "r4_SPL818D5_ret", "r4_SPL818D5_ex"),
        ]:
            ev = eval_d15_modern(pt, rc, ec, rk_col, d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
            c30 = ev["IS_20_23"]["costs"].get("30bps", {})
            s1 = c30.get("s1", {})
            if s1.get("n", 0) >= 25:
                print(f"  W2>={int(w2_cut)}_S2>={s2_cut:+4.1f} | {ex_l:8s} | S1: n={s1['n']:2d} wr={s1['wr_pct']:5.1f}% mean={s1['mean_pct']:+5.2f}% med={s1['med_pct']:+5.2f}% plr={s1['plr']:4.2f} mult={s1['mult']:6.2f}x ex3={s1['ex3_mult']:5.2f}x mdd={s1['mdd_pct']:4.1f}% | ew_wr={c30['ew_wr_pct']:4.1f}%")

    # Also test T+1 Open (T1O) with the exact same Stage-2 filter!
    print("\n=== Surgical Stage-2 Cascade PK (T+1 09:25 Open, IS, 30 bps) ===")
    sub_t1 = sub75[(sub75["sc_w2"] >= 83) & (sub75["can_t1o"] == 1) & (sub75["true_veto_t1"] == 0)].copy().reset_index(drop=True)
    sub_t1["buy_ti_hub"] = sub_t1["ti_hub"] + 1
    sub_t1 = simulate_exits_batch(
        sh, sub_t1,
        [
            ("t1_TP15D7", "X_TP_STALL_15_7", None),
            ("t1_TP12D5", "X_TP_STALL_12_5", None),
            ("t1_BE715D5", "X_BE_WIN_RIDE", {"tp": 0.15, "arm_h": 0.07, "be_floor": 1.015, "stall_day": 5}),
            ("t1_SPL716D5", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.16, "w1": 0.50, "be_floor": 1.005, "stall_day": 5}),
        ],
        is_eod=False,
    )
    for w2_cut, s2_cut, etf_ok in [
        (85.0, -999.0, False),
        (85.0, -2.0, False),
        (85.0, 0.0, False),
        (85.0, 0.0, True),
        (84.0, 1.0, False),
        (84.0, 1.0, True),
        (83.0, 2.0, True),
    ]:
        m = (sub_t1["sc_w2"] >= w2_cut) & (sub_t1["s2_vec_q"] >= s2_cut)
        if etf_ok:
            m = m & (sub_t1["t1o_rd50_etf_ex1000"] >= -0.005)
        lbl = f"T1O_W2>={int(w2_cut)}_S2>={s2_cut:+3.0f}{'_etf' if etf_ok else ''}"
        for ex_l in ("t1_TP15D7", "t1_TP12D5", "t1_SPL716D5"):
            ev = eval_d15_modern(sub_t1[m], f"{ex_l}_ret", f"{ex_l}_ex", "sc_stage2_rank", d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
            s1 = ev["IS_20_23"]["costs"].get("30bps", {}).get("s1", {})
            if s1.get("n", 0) >= 25:
                print(f"  {lbl:28s} | {ex_l:11s} | S1: n={s1['n']:2d} wr={s1['wr_pct']:5.1f}% mean={s1['mean_pct']:+5.2f}% med={s1['med_pct']:+5.2f}% plr={s1['plr']:4.2f} mult={s1['mult']:6.2f}x ex3={s1['ex3_mult']:5.2f}x mdd={s1['mdd_pct']:4.1f}%")

    print(f"\n[R5e Done] Elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
