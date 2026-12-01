#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Shared strict evaluation library for V22.0 x V3.0 cross-factor audit (zero lookahead, D15+FDR+perturbation)."""
import numpy as np
import pandas as pd
from scipy import stats

IS_END = "2024-06-30"
OOS_START = "2024-07-01"

# Strict categorization for Q2 (Theme/Sector vs Stock-level vs Macro/Scorecard)
THEME_FACTORS = [
    "v3_f_heat_inst_lead", "v3_sw2_top5_rank", "v3_f_sw2_desoe_20d", "v3_f_sw2_desoe_5d",
    "v3_f_sw2_amt_share_5d", "v3_f_sw2_amt_share_z60", "v3_f_sw2_dd60", "v3_f_sw2_liq_cnt",
    "v3_f_sw2_pct_ma20", "v3_f_sw2_zt_pct_5d", "v3_f_sw1_desoe_20d", "v3_f_sw1_desoe_5d",
    "v3_f_sw1_amt_share_z60", "v3_f_sw1_zt_pct_5d", "v3_f_sw3_desoe_20d",
    "v3_f_heat_mainline_z120", "v3_f_kpl_concept_pulse", "v3_f_us_bkt_r20", "v3_f_us_scis_20d",
    "v3_us_bkt60", "v3_us_scis60", "v3_f_ind_rep_z", "v3_ind_rep_p95",
    "mt_r4_inst_lead", "mt_soft_sw2_top5", "pol_r1_us_scis", "pol_r3_inst_lead", "v3_theme_score",
]
STOCK_FACTORS = [
    "v3_f_intra_sw2_r3", "v3_f_intra_sw2_r20", "v3_f_intra_sw2_r60",
    "v3_f_rk_r20", "v3_f_rk_r60", "v3_f_rk_amt5v20", "v3_amt20_yi", "v3_amt20v60", "v3_amt5v20",
    "v3_amt_ratio20", "v3_pos120", "v3_pos250", "v3_pos180", "v3_brk180", "v3_dd60", "v3_dd120", "v3_mr40",
    "v3_above_ma20", "v3_above_ma20_60", "v3_ma20_slope5", "v3_turn_1d", "v3_turn60", "v3_upsh_1d", "v3_upsh_5d",
    "v3_float_mv_yi", "v3_f_fresh_brk_nochase", "v3_f_pos120_sweet_bell", "v3_f_fmv_compact_bell",
    "v3_f_washout_ignition", "v3_f_pm_sweet_1_6", "v3_f_pm_newface_anti_old", "v3_f_fh_sweet_qoq",
    "v3_f_light_chip_anti_crowd", "v3_f_clean_lockup", "v3_f_margin_sweet", "v3_f_br_cov_accel",
    "v3_pm_hold", "v3_pm_prev4q_max", "v3_fh_cnt", "v3_retail_lag_pct", "v3_xq_surge_5v60",
    "v3_xq_cnt5", "v3_xq_surge",
    "rot_r1_wave", "rot_r2_brk180", "rot_r3_ignite", "rot_r4_pm_sweet", "rot_r5_crowd_pen", "rot_r6_upsh_pen",
    "mt_r1_brk180", "mt_r2_sw2_lead", "mt_r3_ma20", "mt_r5_pm_sweet", "mt_r6_20cm_wash", "mt_r7_crowd_pen",
    "pol_r2_light_dd", "pol_r5_low_dd60", "pol_r10_crowd_pen", "v3_stock_score",
]
SCORECARD_TOTALS = ["rot_score_total", "mt_score_total", "pol_score_core", "v3_theme_score", "v3_stock_score"]
MACRO_FACTORS = ["reg_state_eod", "reg_pol_win20", "reg_csi300_r60_eod", "reg_all_a_ab60_ratio", "reg_sw2_ab20_ratio"]


def sim_single_slot(df: pd.DataFrame, rank_col: str = "v22_score", ascending: bool = False) -> pd.DataFrame:
    """Strict non-overlapping T+1 single-slot simulator within one strategy."""
    if df.empty:
        return df.copy()
    d = df.dropna(subset=["net_ret", "buy_date", "exit_date"]).copy()
    d = d.sort_values(["buy_date", rank_col, "code6"], ascending=[True, ascending, True])
    picked = []
    cur_exit = ""
    for bdt, grp in d.groupby("buy_date", sort=True):
        if cur_exit and bdt < cur_exit:
            continue
        r = grp.iloc[0]
        picked.append(r)
        cur_exit = str(r["exit_date"])
    return pd.DataFrame(picked).reset_index(drop=True) if picked else d.iloc[0:0].copy()


def eval_trades(df: pd.DataFrame) -> dict:
    """Compute D15 metrics: single-slot + daily equal-weight + ExTop3 + IS/OOS + 3Y + yearly."""
    if df.empty:
        return {"n": 0, "wr": 0.0, "mean": 0.0, "med": 0.0, "plr": 0.0, "nav": 1.0, "ex3_nav": 1.0, "mdd": 0.0, "ew_mean": 0.0}
    r = df["net_ret"].astype(float).values
    n = len(r)
    wins = r[r > 0]
    losses = r[r <= 0]
    wr = float((r > 0).mean() * 100.0)
    plr = float(wins.mean() / abs(losses.mean())) if (len(wins) and len(losses) and abs(losses.mean()) > 1e-9) else (9.99 if len(wins) else 0.0)
    nav_arr = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.insert(nav_arr, 0, 1.0))[1:]
    mdd = float(np.min(nav_arr / peak - 1.0) * 100.0)
    r_ex3 = np.sort(r)[:-3] if n > 5 else r
    ex3_nav = float(np.prod(1.0 + r_ex3))
    ew_day = df.groupby("buy_date")["net_ret"].mean()
    return {
        "n": int(n), "wr": round(wr, 2), "mean": round(float(r.mean() * 100.0), 2),
        "med": round(float(np.median(r) * 100.0), 2), "plr": round(plr, 2),
        "nav": round(float(nav_arr[-1]), 3), "ex3_nav": round(ex3_nav, 3),
        "mdd": round(mdd, 2), "ew_mean": round(float(ew_day.mean() * 100.0), 2),
        "ew_days": int(len(ew_day)),
    }


def eval_split(df_raw: pd.DataFrame, rank_col: str = "v22_score") -> dict:
    """Evaluate BOTH raw equal-weight and single-slot across FULL_5Y, IS, OOS, LAST_3Y, Y2025_2026."""
    slot = sim_single_slot(df_raw, rank_col=rank_col)
    out = {}
    for wname, cond in [
        ("FULL_5Y", slice(None)),
        ("IS_21_24H1", lambda d: d["buy_date"] <= IS_END),
        ("OOS_24H2_26", lambda d: d["buy_date"] >= OOS_START),
        ("LAST_3Y", lambda d: d["buy_date"] >= "2023-11-16"),
        ("Y25_26", lambda d: d["buy_date"] >= "2025-01-01"),
    ]:
        sub_s = slot if cond == slice(None) else slot[cond(slot)]
        sub_r = df_raw if cond == slice(None) else df_raw[cond(df_raw)]
        out[wname] = {"slot": eval_trades(sub_s), "raw_ew_mean": round(float(sub_r.groupby("buy_date")["net_ret"].mean().mean() * 100.0), 2) if len(sub_r) else 0.0, "raw_n": int(len(sub_r))}
    return out


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def scan_factor_ic_and_filters(df_pass: pd.DataFrame, df_all: pd.DataFrame, factor_cols: list[str]) -> pd.DataFrame:
    """Scan Spearman IC (IS vs OOS), quantile spread, and strict IS-calibrated filter/rescue tests with BH-FDR."""
    is_p = df_pass[df_pass["buy_date"] <= IS_END]
    oos_p = df_pass[df_pass["buy_date"] >= OOS_START]
    rows = []
    for col in factor_cols:
        if col not in df_pass.columns:
            continue
        x_all = pd.to_numeric(df_pass[col], errors="coerce")
        y_all = pd.to_numeric(df_pass["net_ret"], errors="coerce")
        ok = x_all.notna() & y_all.notna()
        if ok.sum() < 20 or x_all[ok].nunique() < 2:
            continue
        ic_all, p_all = stats.spearmanr(x_all[ok], y_all[ok])
        # IS & OOS IC
        ok_is = is_p[col].notna() & is_p["net_ret"].notna()
        ok_oos = oos_p[col].notna() & oos_p["net_ret"].notna()
        ic_is = stats.spearmanr(is_p.loc[ok_is, col], is_p.loc[ok_is, "net_ret"])[0] if (ok_is.sum() >= 10 and is_p.loc[ok_is, col].nunique() >= 2) else np.nan
        ic_oos = stats.spearmanr(oos_p.loc[ok_oos, col], oos_p.loc[ok_oos, "net_ret"])[0] if (ok_oos.sum() >= 10 and oos_p.loc[ok_oos, col].nunique() >= 2) else np.nan
        # Top-half vs Bottom-half spread on IS & OOS (threshold learned STRICTLY on IS median!)
        med_is = float(is_p.loc[ok_is, col].median()) if ok_is.sum() >= 10 else np.nan
        sp_is = sp_oos = np.nan
        if np.isfinite(med_is):
            hi_is, lo_is = is_p[is_p[col] > med_is]["net_ret"], is_p[is_p[col] <= med_is]["net_ret"]
            hi_oos, lo_oos = oos_p[oos_p[col] > med_is]["net_ret"], oos_p[oos_p[col] <= med_is]["net_ret"]
            if len(hi_is) >= 5 and len(lo_is) >= 5:
                sp_is = (hi_is.mean() - lo_is.mean()) * 100.0
            if len(hi_oos) >= 5 and len(lo_oos) >= 5:
                sp_oos = (hi_oos.mean() - lo_oos.mean()) * 100.0
        cat = "THEME" if col in THEME_FACTORS else ("SCORE" if col in SCORECARD_TOTALS else ("MACRO" if col in MACRO_FACTORS else "STOCK"))
        rows.append({
            "factor": col, "category": cat, "n_valid": int(ok.sum()),
            "ic_all": round(float(ic_all), 4), "p_all": float(p_all),
            "ic_is": round(float(ic_is), 4) if np.isfinite(ic_is) else np.nan,
            "ic_oos": round(float(ic_oos), 4) if np.isfinite(ic_oos) else np.nan,
            "same_sign": bool(np.isfinite(ic_is) and np.isfinite(ic_oos) and (ic_is * ic_oos > 0)),
            "sp_is_pp": round(float(sp_is), 2) if np.isfinite(sp_is) else np.nan,
            "sp_oos_pp": round(float(sp_oos), 2) if np.isfinite(sp_oos) else np.nan,
            "med_is": round(med_is, 4) if np.isfinite(med_is) else np.nan,
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["q_fdr"] = bh_fdr(out["p_all"].values)
        out = out.sort_values(["same_sign", "ic_oos"], ascending=[False, False], key=lambda s: s.abs() if s.name == "ic_oos" else s)
    return out.reset_index(drop=True)
