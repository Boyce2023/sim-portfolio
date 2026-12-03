#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r5d_cascade_and_cond_scorecard.py — Two-Stage Cascade Vector Engineering in IS (<= 2023-12-31):
  Stage 1: High-Elasticity Monster Shrink Core (W2 >= 75 + G16)
  Stage 2: Conditional Cross-Strategy Orthogonal Scorecard (W3_Cond_Pro) &
           3-Fold OOF Conditional Ridge Vector Projection (Cond_Ridge_OOF)
Tests BOTH EOD 14:55 and T+1 Open (with RD050 ETF Open Excess) across high-WR exit trees.
STRICT LOCK: IS ONLY (<= 2023-12-31). Zero VAL, Zero VAULT, Zero yfinance (D12).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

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


def compute_w3_cond_delta(df: pd.DataFrame, p: dict[str, float] | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """
    Surgical Cross-Strategy Vector Overlay (strictly orthogonal additions to W2_14F_Pro!).
    Every single item verified 3/3 years consistent INSIDE W2>=75+G16 in IS:
      A1. Wave-1 Quality & Real Divergence (`d1_m_trend_monster`, `d1_pk_tot_open_cnt >= 1`, `vec_cs_d1_wave_gain`)
      A2. Market Liquidity & Zhaban Momentum (`v33_etf22_amt_spike >= 1.15`, `d8_mkt_zb_3d_avg`)
      A3. Anti-Drift Alt-Data: Xueqiu Fresh Surge (`vec_cs_alt_xq_surge_5v60`), Industry Heat Non-Crowded (`alt_fh_heat_20d_z`), Xueqiu Crowd Trap (`alt_xq_crowd_trap`)
      A4. V3.3 Climax Mine (`v33_clx_mine`) & Leverage Overhang (`d6_rzyezb_pct >= 6%`)
      A5. Sector 10d Anti-Exhaustion (`d4_sw2_r10_t`) & Pullback Active Shakeout (`d2_amp_ratio >= 0.55`) & Friday (`cs_weekday_fri`)
    """
    def col(nm: str, dflt: float = 0.0) -> np.ndarray:
        return np.nan_to_num(df[nm].to_numpy(dtype=np.float64), nan=dflt) if nm in df.columns else np.full(len(df), dflt)

    w2_sc, _ = compute_w2_14f_pro(df, perturb=p)

    # A1: Wave-1 Trend Monster + Open-board divergence + Wave gain CS rank
    tm = col("d1_m_trend_monster", 0.0)
    ob = col("d1_pk_tot_open_cnt", 0.0)
    wg_cs = col("vec_cs_d1_wave_gain", 0.5)
    a1 = np.where(tm > 0.5, 3.0, 0.0) + np.where(ob >= 1.0, 2.5, -1.5) + np.where(wg_cs >= 0.70, 2.5, np.where(wg_cs <= 0.25, -2.5, 0.0))

    # A2: ETF22 liquidity pulse + 3d market zhaban rate
    etf_sp = col("v33_etf22_amt_spike", 1.0)
    zb3 = col("d8_mkt_zb_3d_avg", 0.28)
    a2 = np.where(etf_sp >= 1.15, 3.0, np.where(etf_sp <= 0.80, -2.0, 0.0)) + np.where(zb3 <= 0.25, 2.0, np.where(zb3 >= 0.35, -3.5, 0.0))

    # A3: Xueqiu fresh surge + Industry flash heat Z + Xueqiu crowd trap
    xq_sg = col("vec_cs_alt_xq_surge_5v60", 0.5)
    fh_z = col("alt_fh_heat_20d_z", 0.0)
    xq_tr = col("alt_xq_crowd_trap", 0.0)
    a3 = np.where(xq_tr > 0.5, -12.0, 0.0) + np.where(xq_sg >= 0.65, 2.5, np.where(xq_sg <= 0.25, -2.0, 0.0)) + np.where(fh_z >= 1.2, -3.5, np.where(fh_z <= 0.3, 1.5, 0.0))

    # A4: V3.3 Climax Mine + Margin Ratio Overhang (rzyezb_pct)
    clx = col("v33_clx_mine", 0.0)
    rz_zb = df["d6_rzyezb_pct"].to_numpy(float) if "d6_rzyezb_pct" in df.columns else np.full(len(df), np.nan)
    a4 = np.where(clx > 0.5, -12.0, 0.0) + np.where(np.isfinite(rz_zb) & (rz_zb >= 5.5), -4.5, np.where(np.isfinite(rz_zb) & (rz_zb < 2.0), 1.5, 0.0))

    # A5: Sector 10d non-exhaustion + Active pullback shakeout (amp_ratio) + Friday
    sw2_10 = col("d4_sw2_r10_t", 0.0)
    amp_r = col("d2_amp_ratio", 0.7)
    fri = col("cs_weekday_fri", 0.0)
    a5 = np.where(sw2_10 >= 0.12, -3.5, np.where(sw2_10 <= 0.04, 1.5, 0.0)) + np.where(amp_r >= 0.55, 2.0, -2.5) + np.where(fri > 0.5, 2.0, 0.0)

    # A6: RD051 habitual serial monster vs fresh face + 8-strat LHB mines (day_surf / quant_sell)
    zt_lb = col("rd51_hist_zt_lb_rate", 0.25)
    zt_n = col("rd51_hist_zt_n", 5.0)
    surf, qsell = col("cs_3to4_day_surf_yz", 0.0), col("cs_4to5_quant_sell", 0.0)
    a6 = np.where((zt_n >= 12) & (zt_lb >= 0.35), -4.0, np.where(zt_n <= 5, 1.5, 0.0)) + np.where((surf > 0.5) | (qsell > 0.5), -3.5, 0.0)

    delta_df = pd.DataFrame({"a1_w1": a1, "a2_mkt": a2, "a3_alt": a3, "a4_mine": a4, "a5_sec": a5, "a6_lhb": a6}, index=df.index)
    sc = pd.Series(np.clip(w2_sc.to_numpy(float) + delta_df.sum(axis=1).to_numpy(float) - 1.5, 0.0, 100.0), index=df.index, name="sc_w3_cond_pro")
    return sc, delta_df


def main() -> None:
    t0 = time.time()
    df_is = pd.read_parquet(CACHE_DIR / "is_600f_exits.parquet")
    assert df_is["date"].max() <= "2023-12-31"
    dim_map: dict[str, str] = json.loads((CACHE_DIR / "factor_meta_600.json").read_text(encoding="utf-8"))

    hub = load_price_hub(end_cutoff="2023-12-31")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df_is["ti_hub"] = df_is["date"].map(d["d2i"]).astype(np.int32)
    df_is["j_hub"] = df_is["code"].map(d["c2j"]).astype(np.int32)
    df_is["buy_ti_hub"] = df_is["ti_hub"]
    df_is["sc_w2"], _ = compute_w2_14f_pro(df_is)

    m_base = (
        (df_is["is_20"] == 0)
        & (df_is["amt_t_yi"] >= 1.5)
        & (df_is["days_listed_hub"] >= 180)
        & (df_is["d8_mkt_ew_ret_5d"] > -0.03)
        & (df_is["d8_mkt_zhaban_rate_t"] < 0.36)
        & (df_is["sc_w2"] >= 75)
    )
    sub = df_is[m_base].copy().reset_index(drop=True)

    # 1. Select strictly orthogonal conditional 3/3 winners INSIDE W2>=75 + G16
    y15 = (1.0 + sub["r4_TP15D7_ret"].to_numpy(float)) * 0.997 - 1.0
    y12 = (1.0 + sub["r4_TP12D5_ret"].to_numpy(float)) * 0.997 - 1.0
    ysp = (1.0 + sub["r4_SPL716D5_ret"].to_numpy(float)) * 0.997 - 1.0
    yr_a = sub["date"].str[:4].to_numpy()

    cond_cands = []
    for fn, dim in dim_map.items():
        if fn not in sub.columns or fn in EXCLUDE_EOD or fn.startswith("t1o_"):
            continue
        x = sub[fn].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y12) & np.isfinite(y15)
        if ok.sum() < 150 or np.std(x[ok]) < 1e-12:
            continue
        xv, v12, v15, vsp, yrv = x[ok], y12[ok], y15[ok], ysp[ok], yr_a[ok]
        ic12 = float(spearmanr(xv, v12)[0])
        ic15 = float(spearmanr(xv, v15)[0])
        icwr = float(spearmanr(xv, (v12 > 0).astype(float))[0])
        sgn = 1 if ic12 >= 0 else -1
        c3 = 0
        for yy in ("2021", "2022", "2023"):
            ym = yrv == yy
            if ym.sum() >= 25 and np.std(xv[ym]) > 1e-12:
                ry = float(spearmanr(xv[ym], v12[ym])[0])
                if np.isfinite(ry) and ry * sgn > 0:
                    c3 += 1
        if c3 == 3:
            cond_cands.append((fn, abs(ic12) * 0.4 + abs(ic15) * 0.3 + abs(icwr) * 0.3, ic12, ic15, icwr))

    cond_cands.sort(key=lambda x: -x[1])
    c_names = [x[0] for x in cond_cands[:100]]
    Xr = sub[c_names].apply(pd.to_numeric, errors="coerce").fillna(0.0).rank(pct=True).to_numpy(dtype=np.float32)
    Xrc = Xr - Xr.mean(axis=0, keepdims=True)
    norms = np.where(np.sqrt(np.sum(Xrc ** 2, axis=0)) > 1e-9, np.sqrt(np.sum(Xrc ** 2, axis=0)), 1.0)
    Xu = Xrc / norms[None, :]
    sel_cond, sel_idx = [], []
    for idx_c, nm in enumerate(c_names):
        if not sel_idx or float(np.max(np.abs(Xu[:, idx_c] @ Xu[:, sel_idx]))) <= 0.55:
            sel_cond.append(nm); sel_idx.append(idx_c)
        if len(sel_cond) >= 18:
            break
    print(f"Conditional Orthogonal Vectors (|r|<=0.55) inside W2>=75: {len(sel_cond)} -> {sel_cond}")

    # 3-Fold OOF Conditional Ridge inside W2>=75
    Xc = sub[sel_cond].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y_dual = 0.40 * np.clip(y12 * 10.0, -1.5, 2.0) + 0.35 * ((y12 > 0).astype(float) - 0.40) + 0.25 * np.clip(y15 * 10.0, -1.5, 2.0)
    fold_masks = [yr_a <= "2021", yr_a == "2022", yr_a == "2023"]
    oof_cond = np.zeros(len(sub), dtype=np.float64)
    alpha = 250.0  # tuned for n~800 training rows per fold
    for f_i in range(3):
        vm = fold_masks[f_i]; tm = ~vm
        mu = np.nanmean(Xc[tm], axis=0)
        sd = np.where(np.nanstd(Xc[tm], axis=0) > 1e-8, np.nanstd(Xc[tm], axis=0), 1.0)
        Xtr = np.clip(np.nan_to_num((Xc[tm] - mu) / sd, nan=0.0), -3.0, 3.0)
        Xva = np.clip(np.nan_to_num((Xc[vm] - mu) / sd, nan=0.0), -3.0, 3.0)
        yt = np.nan_to_num(y_dual[tm] - np.nanmean(y_dual[tm]), nan=0.0)
        beta = np.linalg.solve(Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1]), Xtr.T @ yt)
        oof_cond[vm] = Xva @ beta

    mu_all = np.nanmean(Xc, axis=0)
    sd_all = np.where(np.nanstd(Xc, axis=0) > 1e-8, np.nanstd(Xc, axis=0), 1.0)
    X_az = np.clip(np.nan_to_num((Xc - mu_all) / sd_all, nan=0.0), -3.0, 3.0)
    beta_all = np.linalg.solve(X_az.T @ X_az + alpha * np.eye(X_az.shape[1]), X_az.T @ np.nan_to_num(y_dual - np.nanmean(y_dual), nan=0.0))

    # Map Cond_Ridge_OOF to [-10, +10] overlay centered at 0, and also [70, 100] standalone score!
    p50 = np.median(oof_cond)
    p95 = np.percentile(oof_cond, 95.0)
    sd_oof = np.std(oof_cond)
    sub["sc_cond_ridge_delta"] = np.clip((oof_cond - p50) / max(sd_oof, 1e-9) * 5.0, -10.0, 10.0)
    sub["sc_w3_cond"], d_df = compute_w3_cond_delta(sub)
    sub["sc_cascade_oof"] = np.clip(0.75 * sub["sc_w3_cond"] + 0.25 * (80.0 + sub["sc_cond_ridge_delta"] * 1.5), 0.0, 100.0)
    sub["sc_w2_plus_ridge_oof"] = np.clip(sub["sc_w2"] + sub["sc_cond_ridge_delta"], 0.0, 100.0)

    print("\n=== IS Monotonicity inside W2>=75 + G16 (30 bps, TP12D5) ===")
    for nm_sc in ("sc_w2", "sc_w3_cond", "sc_w2_plus_ridge_oof", "sc_cascade_oof"):
        qs = np.nanpercentile(sub[nm_sc].to_numpy(float), [0, 25, 50, 75, 90, 100])
        print(f"  [{nm_sc}]")
        for k in range(len(qs) - 1):
            m = (sub[nm_sc] >= qs[k]) & (sub[nm_sc] <= qs[k + 1] + 1e-9 if k == len(qs) - 2 else sub[nm_sc] < qs[k + 1])
            nr = (1.0 + sub.loc[m, "r4_TP12D5_ret"].dropna().to_numpy(float)) * 0.997 - 1.0
            print(f"    Q{k+1}: n={len(nr):3d} mean={nr.mean()*100:+5.2f}% med={np.median(nr)*100:+5.2f}% wr={(nr>0).mean()*100:5.1f}%")

    print("\n=== IS S1 Portfolio PK: Cascade & W3_Cond_Pro vs Baseline W2>=85 (30 bps) ===")
    for sc_c, thr in [
        ("sc_w2", 85.0),
        ("sc_w3_cond", 83.0), ("sc_w3_cond", 85.0), ("sc_w3_cond", 87.0), ("sc_w3_cond", 89.0),
        ("sc_w2_plus_ridge_oof", 85.0), ("sc_w2_plus_ridge_oof", 87.0), ("sc_w2_plus_ridge_oof", 89.0),
        ("sc_cascade_oof", 84.0), ("sc_cascade_oof", 86.0), ("sc_cascade_oof", 88.0),
    ]:
        pt = sub[sub[sc_c] >= thr]
        for ex_l, rc, ec in [
            ("TP15D7", "r4_TP15D7_ret", "r4_TP15D7_ex"),
            ("TP12D5", "r4_TP12D5_ret", "r4_TP12D5_ex"),
            ("BE715D5", "r4_BE715D5_ret", "r4_BE715D5_ex"),
            ("SPL716D5", "r4_SPL716D5_ret", "r4_SPL716D5_ex"),
        ]:
            ev = eval_d15_modern(pt, rc, ec, sc_c, d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
            c30 = ev["IS_20_23"]["costs"].get("30bps", {})
            s1 = c30.get("s1", {})
            if s1.get("n", 0) >= 20:
                print(f"  {sc_c+'>='+str(int(thr)):26s} | {ex_l:8s} | cand={len(pt):3d} S1: n={s1['n']:2d} wr={s1['wr_pct']:5.1f}% mean={s1['mean_pct']:+5.2f}% med={s1['med_pct']:+5.2f}% plr={s1['plr']:4.2f} mult={s1['mult']:6.2f}x ex3={s1['ex3_mult']:5.2f}x mdd={s1['mdd_pct']:4.1f}%")

    # Also test T+1 Open (T1O) on sc_w3_cond & sc_cascade_oof!
    print("\n=== IS T+1 Open (T1O) on Cascade & W3_Cond_Pro (30 bps) ===")
    sub_t1 = sub[(sub["can_t1o"] == 1) & (sub["true_veto_t1"] == 0)].copy().reset_index(drop=True)
    sub_t1["buy_ti_hub"] = sub_t1["ti_hub"] + 1
    sub_t1 = simulate_exits_batch(
        sh, sub_t1,
        [
            ("t1_TP15D7", "X_TP_STALL_15_7", None),
            ("t1_TP12D5", "X_TP_STALL_12_5", None),
            ("t1_SPL716D5", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.16, "w1": 0.50, "be_floor": 1.005, "stall_day": 5}),
        ],
        is_eod=False,
    )
    for sc_c, thr, extra_etf in [
        ("sc_w2", 85.0, False),
        ("sc_w3_cond", 85.0, False), ("sc_w3_cond", 85.0, True), ("sc_w3_cond", 87.0, False),
        ("sc_w2_plus_ridge_oof", 87.0, False), ("sc_cascade_oof", 86.0, False), ("sc_cascade_oof", 86.0, True),
    ]:
        m = sub_t1[sc_c] >= thr
        if extra_etf:
            m = m & (sub_t1["t1o_rd50_etf_ex1000"] >= -0.005)
        lbl = f"T1O_{sc_c}>={int(thr)}{'_etf' if extra_etf else ''}"
        for ex_l in ("t1_TP15D7", "t1_TP12D5", "t1_SPL716D5"):
            ev = eval_d15_modern(sub_t1[m], f"{ex_l}_ret", f"{ex_l}_ex", sc_c, d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
            s1 = ev["IS_20_23"]["costs"].get("30bps", {}).get("s1", {})
            if s1.get("n", 0) >= 20:
                print(f"  {lbl:30s} | {ex_l:11s} | S1: n={s1['n']:2d} wr={s1['wr_pct']:5.1f}% mean={s1['mean_pct']:+5.2f}% med={s1['med_pct']:+5.2f}% plr={s1['plr']:4.2f} mult={s1['mult']:6.2f}x ex3={s1['ex3_mult']:5.2f}x mdd={s1['mdd_pct']:4.1f}%")

    # Save conditional ridge spec
    cond_spec = {
        "features": sel_cond,
        "mu": [round(float(x), 6) for x in mu_all],
        "sd": [round(float(x), 6) for x in sd_all],
        "beta": [round(float(x), 6) for x in beta_all],
        "p50": float(p50),
        "sd_oof": float(sd_oof),
        "alpha": alpha,
    }
    (CACHE_DIR / "cond_ridge_spec_is.json").write_text(json.dumps(cond_spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[R5d Done] Elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
