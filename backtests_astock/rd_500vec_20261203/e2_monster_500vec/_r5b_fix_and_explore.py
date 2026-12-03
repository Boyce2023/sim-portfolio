#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r5b_fix_and_explore.py — Fix r4_TP15D7 index parity in is_600f_exits.parquet,
inspect Ridge OOF at P90-P97, build W3_Ortho_Pro (W2 core + cross-strategy 3/3 vectors),
and test Dual-Objective Vector Projection & Ensemble strictly inside IS (<= 2023-12-31).
Zero VAL, Zero VAULT, Zero yfinance (D12).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_500vec import CACHE_DIR, WORK_DIR, load_price_hub
from _exits_500vec import IS_SUBPERIODS, build_sell_helpers, eval_d15_modern, simulate_exits_batch

OLD_SC_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_10round_20261202/e2_monster_wave2_10r")
if str(OLD_SC_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_SC_DIR))
from _scorecard_14f import compute_w2_14f_pro

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"
EXCLUDE_EOD = {"alt_gb_read_cs_pct", "alt_gb_cmt_ratio", "d7_gb_3d", "d7_gb_pre15_t", "d7_xq_vs_gb_3d"}


def compute_w3_ortho_pro(df: pd.DataFrame, p: dict[str, float] | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """
    W3_Ortho_Pro: Starts from proven W2_14F_Pro orthogonal core (Base=24, max |r|<=0.55),
    upgraded with 6 orthogonal 3/3-consistent cross-strategy & alt-data vectors:
      F15: vec_bell_turn_4p5 sweet-spot bonus (+3 in [2.5%,7.5%], avoids extreme illiquid dead-fish penalty)
      F16: V3.3 Climax Upper-Shadow Bearish Mine (`v33_clx_mine`: -12) & Top180 Exhaustion (`pos180>=0.90`: -5, <=0.70: +2)
      F17: Anti-Drift Xueqiu/News Crowding Trap (`alt_xq_crowd_trap`: -12, `alt_xq_vs_gb_cs_diff>=0.35`: -4, `alt_news_5d_cs_pct>=0.85`: -4)
           & CNINFO Hard Catalyst (`alt_cn_net_catalyst>=1`: +3)
      F18: RD051 Habitual Monster vs Fresh Face (`rd51_hist_zt_lb_rate>=0.35 & zt_n>=12`: -5, `zt_n<=4`: +3)
      F19: 8-Strat LHB Mines (`cs_3to4_day_surf_yz` or `cs_4to5_quant_sell`: -5)
      F20: RD035 Style Cycle (`rd35_l1_smb_20d>=0.02`: +3, <=-0.04: -3) & Top50 PM New-Face (`pm_nf>0`: +3)
    """
    _, comp_w2 = compute_w2_14f_pro(df, perturb=p)
    def col(nm: str, dflt: float = 0.0) -> np.ndarray:
        return np.nan_to_num(df[nm].to_numpy(dtype=np.float64), nan=dflt) if nm in df.columns else np.full(len(df), dflt)

    turn = col("d6_turn_pct_t", 6.0)
    f15_bell = np.where((turn >= 2.5) & (turn <= 7.5), 3.0, np.where(turn < 1.5, -3.0, 0.0))

    clx = col("v33_clx_mine", 0.0)
    pos180 = col("v33_pos180", 0.5)
    f16_v33 = np.where(clx > 0.5, -12.0, 0.0) + np.where(pos180 >= 0.90, -5.0, np.where(pos180 <= 0.70, 2.0, 0.0))

    xq_trap = col("alt_xq_crowd_trap", 0.0)
    xq_div = col("alt_xq_vs_gb_cs_diff", 0.0)
    news_cs = col("alt_news_5d_cs_pct", 0.5)
    cn_cat = col("alt_cn_net_catalyst", 0.0)
    f17_alt = np.where(xq_trap > 0.5, -12.0, 0.0) + np.where(xq_div >= 0.35, -4.0, 0.0) + np.where(news_cs >= 0.85, -4.0, 0.0) + np.where(cn_cat >= 1.0, 3.0, 0.0)

    zt_lb = col("rd51_hist_zt_lb_rate", 0.25)
    zt_n = col("rd51_hist_zt_n", 5.0)
    f18_rd51 = np.where((zt_n >= 12) & (zt_lb >= 0.35), -5.0, np.where(zt_n <= 4, 3.0, 0.0))

    surf, qsell = col("cs_3to4_day_surf_yz", 0.0), col("cs_4to5_quant_sell", 0.0)
    f19_lhb8 = np.where((surf > 0.5) | (qsell > 0.5), -5.0, 0.0)

    smb20 = col("rd35_l1_smb_20d", 0.0)
    pm_nf = col("cs_pm50_newface_anti_old", 0.0)
    f20_sty = np.where(smb20 >= 0.02, 3.0, np.where(smb20 <= -0.04, -3.0, 0.0)) + np.where(pm_nf > 0.5, 3.0, 0.0)

    all_c = comp_w2.copy()
    all_c["f15_bell"] = f15_bell
    all_c["f16_v33"] = f16_v33
    all_c["f17_alt"] = f17_alt
    all_c["f18_rd51"] = f18_rd51
    all_c["f19_lhb8"] = f19_lhb8
    all_c["f20_sty"] = f20_sty

    tot = 22.0 + all_c.sum(axis=1).to_numpy(float)
    sc = pd.Series(np.clip(tot, 0.0, 100.0), index=df.index, name="sc_w3_ortho_pro")
    return sc, all_c


def main() -> None:
    t0 = time.time()
    df_is = pd.read_parquet(CACHE_DIR / "is_600f_exits.parquet")
    assert df_is["date"].max() <= "2023-12-31", "IS LOCK VIOLATION"

    hub = load_price_hub(end_cutoff="2023-12-31")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df_is["ti_hub"] = df_is["date"].map(d["d2i"]).astype(np.int32)
    df_is["j_hub"] = df_is["code"].map(d["c2j"]).astype(np.int32)
    df_is["buy_ti_hub"] = df_is["ti_hub"]

    if "r4_TP15D7_ex" not in df_is.columns:
        print("[Fix] Simulating clean hub-indexed exits: TP15D7, TP14D6, BE6_14D5, SPL_8_18D5...")
        df_is = simulate_exits_batch(
            sh, df_is,
            [
                ("r4_TP15D7", "X_TP_STALL_15_7", None),
                ("r4_TP14D6", "X_TP_STALL_14_6", None),
                ("r4_BE614D5", "X_BE_WIN_RIDE", {"tp": 0.14, "arm_h": 0.06, "be_floor": 1.01, "stall_day": 5}),
                ("r4_SPL818D5", "X_SPLIT_LADDER", {"tp1": 0.08, "tp2": 0.18, "w1": 0.50, "be_floor": 1.01, "stall_day": 5}),
            ],
            is_eod=True,
        )
        df_is.to_parquet(CACHE_DIR / "is_600f_exits.parquet", index=False)

    liq_m = ((df_is["is_20"] == 0) & (df_is["amt_t_yi"] >= 1.5) & (df_is["days_listed_hub"] >= 180)).to_numpy()
    sub = df_is[liq_m].copy().reset_index(drop=True)

    # 1. Load orthogonal 24 vectors from Round 5 (or re-select excluding market binary quirks)
    fa = pd.read_csv(WORK_DIR / "factor_atlas_200plus.csv")
    cand_fa = fa[(fa["liq10_yr3"] == "3/3") & (~fa["factor"].isin(EXCLUDE_EOD)) & (~fa["factor"].str.startswith("t1o_"))].copy()
    cand_fa["dual_score"] = cand_fa["liq10_ic_tp12"].abs() * 0.5 + cand_fa["liq10_ic_spl"].abs() * 0.5 + cand_fa["liq10_wr_lift_pp"].abs() * 0.004
    cand_fa = cand_fa.sort_values("dual_score", ascending=False).reset_index(drop=True)
    top_names = cand_fa["factor"].head(160).tolist()
    Xr = sub[top_names].apply(pd.to_numeric, errors="coerce").fillna(0.0).rank(pct=True).to_numpy(dtype=np.float32)
    Xrc = Xr - Xr.mean(axis=0, keepdims=True)
    norms = np.where(np.sqrt(np.sum(Xrc ** 2, axis=0)) > 1e-9, np.sqrt(np.sum(Xrc ** 2, axis=0)), 1.0)
    Xu = Xrc / norms[None, :]
    sel_ortho, sel_idx = [], []
    for idx_c, nm in enumerate(top_names):
        if nm == "v33_llm_crackdown_1d":
            continue  # Skip rare 1-day binary macro flag from linear Ridge
        if not sel_idx or float(np.max(np.abs(Xu[:, idx_c] @ Xu[:, sel_idx]))) <= 0.55:
            sel_ortho.append(nm); sel_idx.append(idx_c)
        if len(sel_ortho) >= 24:
            break

    # 3-Fold OOF Ridge inside IS
    X_sel = sub[sel_ortho].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y12 = (1.0 + sub["r4_TP12D5_ret"].to_numpy(float)) * 0.997 - 1.0
    y15 = (1.0 + sub["r4_TP15D7_ret"].to_numpy(float)) * 0.997 - 1.0
    y_dual = 0.40 * np.clip(y12 * 10.0, -1.5, 2.0) + 0.40 * ((y12 > 0).astype(float) - 0.45) + 0.20 * np.clip(y15 * 10.0, -1.5, 2.0)

    yr_arr = sub["date"].str[:4].to_numpy()
    fold_masks = [yr_arr <= "2021", yr_arr == "2022", yr_arr == "2023"]
    oof_raw = np.zeros(len(sub), dtype=np.float64)
    alpha = 1500.0
    for f_i in range(3):
        vm = fold_masks[f_i]; tm = ~vm
        mu = np.nanmean(X_sel[tm], axis=0)
        sd = np.where(np.nanstd(X_sel[tm], axis=0) > 1e-8, np.nanstd(X_sel[tm], axis=0), 1.0)
        Xtr = np.clip(np.nan_to_num((X_sel[tm] - mu) / sd, nan=0.0), -3.0, 3.0)
        Xva = np.clip(np.nan_to_num((X_sel[vm] - mu) / sd, nan=0.0), -3.0, 3.0)
        yt = np.nan_to_num(y_dual[tm] - np.nanmean(y_dual[tm]), nan=0.0)
        beta = np.linalg.solve(Xtr.T @ Xtr + alpha * np.eye(Xtr.shape[1]), Xtr.T @ yt)
        oof_raw[vm] = Xva @ beta

    mu_all = np.nanmean(X_sel, axis=0)
    sd_all = np.where(np.nanstd(X_sel, axis=0) > 1e-8, np.nanstd(X_sel, axis=0), 1.0)
    X_az = np.clip(np.nan_to_num((X_sel - mu_all) / sd_all, nan=0.0), -3.0, 3.0)
    beta_is = np.linalg.solve(X_az.T @ X_az + alpha * np.eye(X_az.shape[1]), X_az.T @ np.nan_to_num(y_dual - np.nanmean(y_dual), nan=0.0))

    # Map OOF Ridge into [0, 100] via percentile/linear calibration in IS so >=90 matches ~P93-95!
    p10, p95 = np.percentile(oof_raw, [10.0, 95.0])
    sub["sc_ridge_oof"] = np.clip(40.0 + (oof_raw - p10) / max(p95 - p10, 1e-9) * 50.0, 0.0, 100.0)

    sub["sc_w2"], _ = compute_w2_14f_pro(sub)
    sub["sc_w3p"], c_w3p = compute_w3_ortho_pro(sub)
    cm = c_w3p.corr(method="spearman").to_numpy(); np.fill_diagonal(cm, 0.0)
    print(f"W3_Ortho_Pro 20-factor max |Spearman corr| in IS = {float(np.nanmax(np.abs(cm))):.4f}")

    # Blend 50% W3_Ortho_Pro + 50% Ridge_OOF
    sub["sc_ens_oof"] = 0.55 * sub["sc_w3p"] + 0.45 * sub["sc_ridge_oof"]

    g16 = (sub["d8_mkt_ew_ret_5d"] > -0.03) & (sub["d8_mkt_zhaban_rate_t"] < 0.36)
    print("\n=== IS Comparison: W2>=85 vs W3_Ortho_Pro vs Ridge_OOF vs Ensemble_OOF (30 bps, G16) ===")
    models_to_test = [
        ("sc_w2", 85.0),
        ("sc_w3p", 82.0), ("sc_w3p", 85.0), ("sc_w3p", 88.0),
        ("sc_ridge_oof", 88.0), ("sc_ridge_oof", 90.0), ("sc_ridge_oof", 93.0), ("sc_ridge_oof", 95.0),
        ("sc_ens_oof", 84.0), ("sc_ens_oof", 86.0), ("sc_ens_oof", 88.0), ("sc_ens_oof", 90.0),
    ]
    for sc_c, thr in models_to_test:
        pool_t = sub[g16 & (sub[sc_c] >= thr)]
        for ex_l, rc, ec in [
            ("TP15D7", "r4_TP15D7_ret", "r4_TP15D7_ex"),
            ("TP12D5", "r4_TP12D5_ret", "r4_TP12D5_ex"),
            ("BE715D5", "r4_BE715D5_ret", "r4_BE715D5_ex"),
            ("SPL716D5", "r4_SPL716D5_ret", "r4_SPL716D5_ex"),
            ("SPL818D5", "r4_SPL818D5_ret", "r4_SPL818D5_ex"),
        ]:
            ev = eval_d15_modern(pool_t, rc, ec, sc_c, d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
            c30 = ev["IS_20_23"]["costs"].get("30bps", {})
            s1 = c30.get("s1", {})
            if s1.get("n", 0) >= 15:
                print(f"  {sc_c+'>='+str(int(thr)):20s} | {ex_l:8s} | cand={len(pool_t):3d} S1: n={s1['n']:2d} wr={s1['wr_pct']:5.1f}% mean={s1['mean_pct']:+5.2f}% med={s1['med_pct']:+5.2f}% plr={s1['plr']:4.2f} mult={s1['mult']:6.2f}x ex3={s1['ex3_mult']:5.2f}x mdd={s1['mdd_pct']:4.1f}% | ew_wr={c30['ew_wr_pct']:4.1f}%")

    # Save updated clean ridge spec
    ridge_spec = {
        "features": sel_ortho,
        "mu": [round(float(x), 6) for x in mu_all],
        "sd": [round(float(x), 6) for x in sd_all],
        "beta": [round(float(x), 6) for x in beta_is],
        "p10": float(p10),
        "p95": float(p95),
        "alpha": alpha,
    }
    (CACHE_DIR / "ridge_ortho_spec_is.json").write_text(json.dumps(ridge_spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[R5b Done] Elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
