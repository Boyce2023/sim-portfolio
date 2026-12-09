#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_layer1_study.py — Layer 1 systematic cross-sectional audit of all 12 fund dimensions."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT_DIR = Path(__file__).resolve().parent
PQ_PATH = OUT_DIR / "cand_pool_f5a.parquet"

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _bin_stats(df: pd.DataFrame, grp_col: str, order: list[str] | None = None) -> list[dict[str, Any]]:
    rows = []
    keys = order if order is not None else sorted(df[grp_col].dropna().unique(), key=str)
    for k in keys:
        g = df[df[grp_col] == k]
        g10 = g[g["ret_t10"].notna()]
        g15 = g[g["ret_t15"].notna()]
        gl = g[g["ret_l47"].notna()]
        if len(g10) == 0:
            continue
        rows.append({
            "bin": str(k),
            "n10": int(len(g10)),
            "t10_mean": round(float(g10["ret_t10"].mean() * 100.0), 2),
            "t10_wr": round(float((g10["ret_t10"] > 0).mean() * 100.0), 1),
            "t10_ex300": round(float(g10["ex300_t10"].mean() * 100.0), 2),
            "n15": int(len(g15)),
            "t15_mean": round(float(g15["ret_t15"].mean() * 100.0), 2) if len(g15) else np.nan,
            "t15_wr": round(float((g15["ret_t15"] > 0).mean() * 100.0), 1) if len(g15) else np.nan,
            "t15_ex300": round(float(g15["ex300_t15"].mean() * 100.0), 2) if len(g15) else np.nan,
            "l47_mean": round(float(gl["ret_l47"].mean() * 100.0), 2) if len(gl) else np.nan,
            "l47_wr": round(float((gl["ret_l47"] > 0).mean() * 100.0), 1) if len(gl) else np.nan,
        })
    return rows


def eval_cont_quintiles(
    df: pd.DataFrame, col: str, dim_id: str, split: str, univ: str, q_bins: int = 5,
) -> list[dict[str, Any]]:
    sub = df[df[col].notna() & df["ret_t10"].notna()].copy()
    if len(sub) < 30 or sub[col].nunique() < 3:
        return []
    sp10 = float(spearmanr(sub[col], sub["ret_t10"]).statistic)
    s15 = sub[sub["ret_t15"].notna()]
    sp15 = float(spearmanr(s15[col], s15["ret_t15"]).statistic) if len(s15) >= 20 else np.nan
    rk = sub[col].rank(method="first")
    nb = min(q_bins, max(2, len(sub) // 20))
    sub["_q"] = pd.qcut(rk, nb, labels=[f"Q{i+1}" for i in range(nb)])
    res = []
    for r in _bin_stats(sub, "_q", [f"Q{i+1}" for i in range(nb)]):
        r.update({"dim": dim_id, "col": col, "univ": univ, "split": split, "sp10": round(sp10, 4), "sp15": round(sp15, 4) if np.isfinite(sp15) else np.nan})
        res.append(r)
    return res


def eval_custom_bins(
    df: pd.DataFrame, ser: pd.Series, order: list[str], dim_id: str, col_lbl: str, split: str, univ: str,
    num_col: str | None = None,
) -> list[dict[str, Any]]:
    sub = df.copy()
    sub["_g"] = ser
    sub = sub[sub["_g"].notna() & sub["ret_t10"].notna()]
    if len(sub) < 10:
        return []
    sp10 = sp15 = np.nan
    if num_col is not None:
        sn = sub[sub[num_col].notna()]
        if len(sn) >= 20 and sn[num_col].nunique() >= 2:
            sp10 = round(float(spearmanr(sn[num_col], sn["ret_t10"]).statistic), 4)
            sn15 = sn[sn["ret_t15"].notna()]
            if len(sn15) >= 20:
                sp15 = round(float(spearmanr(sn15[num_col], sn15["ret_t15"]).statistic), 4)
    res = []
    for r in _bin_stats(sub, "_g", order):
        r.update({"dim": dim_id, "col": col_lbl, "univ": univ, "split": split, "sp10": sp10, "sp15": sp15})
        res.append(r)
    return res


def run_all_12_dims(df: pd.DataFrame, univ: str, split: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # 1. fund_cnt cross-sectional percentile (regime-aligned + Q1/Q3 vs Q2/Q4 + full)
    out += eval_cont_quintiles(df, "fc_cur_pct_mkt", "D01_fc_pct_mkt", split, univ)
    out += eval_cont_quintiles(df[~df["is_full_regime"]], "fc_cur_pct_mkt", "D01_fc_pct_Q1Q3", split, univ, 4)
    out += eval_cont_quintiles(df[df["is_full_regime"]], "fc_cur_pct_mkt", "D01_fc_pct_Q2Q4", split, univ, 4)
    out += eval_cont_quintiles(df, "fc_full_pct_mkt", "D01_fc_full_pct", split, univ)

    # 2. fund_cnt_yoy & log1p YoY
    s_fcy = pd.cut(df["fc_yoy"], [-1e9, -0.5, 0.5, 10.0, 40.0, 1e9], labels=["<0", "0", "1_10", "11_40", ">40"])
    out += eval_custom_bins(df, s_fcy, ["<0", "0", "1_10", "11_40", ">40"], "D02_fc_yoy_bin", "fc_yoy", split, univ, "fc_yoy")
    out += eval_cont_quintiles(df, "fc_yoy_log", "D02_fc_yoy_log_q", split, univ)
    out += eval_cont_quintiles(df[df["listed_days"] >= 365], "fc_yoy_log", "D02_fc_yoy_log_noIPO", split, univ)

    # 3. hold_pct_float & hold_pct_float_yoy
    out += eval_cont_quintiles(df, "hp_cur_pct_mkt", "D03_hp_pct_mkt", split, univ)
    out += eval_cont_quintiles(df[~df["is_full_regime"]], "hp_cur", "D03_hp_Q1Q3", split, univ, 4)
    out += eval_cont_quintiles(df[df["is_full_regime"]], "hp_cur", "D03_hp_Q2Q4", split, univ, 4)
    s_hpy = pd.cut(df["hp_yoy"], [-1e9, -0.5, 0.0, 1.0, 3.0, 1e9], labels=["<-0.5pp", "[-0.5,0]", "(0,1pp]", "(1,3pp]", ">3pp"])
    out += eval_custom_bins(df, s_hpy, ["<-0.5pp", "[-0.5,0]", "(0,1pp]", "(1,3pp]", ">3pp"], "D03_hp_yoy_bin", "hp_yoy", split, univ, "hp_yoy")

    # 4. hold_mv / real_free_mcap_yi
    out += eval_cont_quintiles(df, "mv_rfm_cur_pct_mkt", "D04_mv_rfm_pct_mkt", split, univ)
    out += eval_cont_quintiles(df[~df["is_full_regime"]], "mv_rfm_cur", "D04_mv_rfm_Q1Q3", split, univ, 4)
    out += eval_cont_quintiles(df[df["is_full_regime"]], "mv_rfm_cur", "D04_mv_rfm_Q2Q4", split, univ, 4)
    out += eval_cont_quintiles(df, "mv_rfm_full", "D04_mv_rfm_full", split, univ)

    # 5. new_inst_entry (raw & Q-split & clean YoY new entry)
    s_nw = np.where(df["new_inst_cur"] > 0.5, "new=1", "new=0")
    out += eval_custom_bins(df, pd.Series(s_nw, index=df.index), ["new=0", "new=1"], "D05_new_inst_raw", "new_inst_cur", split, univ, "new_inst_cur")
    s_ynw = np.where(df["yoy_new_cur"] > 0.5, "yoy_new=1", "yoy_new=0")
    out += eval_custom_bins(df, pd.Series(s_ynw, index=df.index), ["yoy_new=0", "yoy_new=1"], "D05_yoy_new_all", "yoy_new_cur", split, univ, "yoy_new_cur")
    df_ni = df[df["listed_days"] >= 365]
    s_ynw2 = np.where(df_ni["yoy_new_cur"] > 0.5, "yoy_new=1", "yoy_new=0")
    out += eval_custom_bins(df_ni, pd.Series(s_ynw2, index=df_ni.index), ["yoy_new=0", "yoy_new=1"], "D05_yoy_new_noIPO", "yoy_new_cur", split, univ, "yoy_new_cur")

    # 6. n_top_pm_hold (pooled & Q1Q3 vs Q2Q4)
    s_pm = np.where(df["pm_hold"] >= 3, "3+", np.where(df["pm_hold"] == 2, "2", np.where(df["pm_hold"] == 1, "1", "0")))
    out += eval_custom_bins(df, pd.Series(s_pm, index=df.index), ["0", "1", "2", "3+"], "D06_pm_hold_all", "pm_hold", split, univ, "pm_hold")
    for tag, msub in [("Q1Q3", df["pm_q_is_13"]), ("Q2Q4", ~df["pm_q_is_13"])]:
        ds_m = df[msub]
        sp_m = np.where(ds_m["pm_hold"] >= 2, "2+", np.where(ds_m["pm_hold"] == 1, "1", "0"))
        out += eval_custom_bins(ds_m, pd.Series(sp_m, index=ds_m.index), ["0", "1", "2+"], f"D06_pm_hold_{tag}", "pm_hold", split, univ, "pm_hold")

    # 7. n_top_pm_new_entry
    s_pmn = np.where(df["pm_new"] >= 2, "2+", np.where(df["pm_new"] == 1, "1", "0"))
    out += eval_custom_bins(df, pd.Series(s_pmn, index=df.index), ["0", "1", "2+"], "D07_pm_new", "pm_new", split, univ, "pm_new")

    # 8. n_top_pm_heavy_add & new_or_heavy_add
    s_ha = np.where(df["pm_ha"] >= 1, "1+", "0")
    out += eval_custom_bins(df, pd.Series(s_ha, index=df.index), ["0", "1+"], "D08_pm_ha", "pm_ha", split, univ, "pm_ha")
    s_nh = np.where(df["pm_nh"] >= 2, "2+", np.where(df["pm_nh"] == 1, "1", "0"))
    out += eval_custom_bins(df, pd.Series(s_nh, index=df.index), ["0", "1", "2+"], "D08_pm_nh", "pm_nh", split, univ, "pm_nh")

    # 9. sum_nav_weight & max_nav_weight
    s_sw = pd.cut(df["pm_sum_w"], [-1e9, 0.0, 4.0, 10.0, 1e9], labels=["0", "(0,4%]", "(4,10%]", ">10%"])
    out += eval_custom_bins(df, s_sw, ["0", "(0,4%]", "(4,10%]", ">10%"], "D09_pm_sum_w", "pm_sum_w", split, univ, "pm_sum_w")
    s_mw = pd.cut(df["pm_max_w"], [-1e9, 0.0, 3.5, 6.0, 1e9], labels=["0", "(0,3.5%]", "(3.5,6%]", ">6%"])
    out += eval_custom_bins(df, s_mw, ["0", "(0,3.5%]", "(3.5,6%]", ">6%"], "D09_pm_max_w", "pm_max_w", split, univ, "pm_max_w")

    # 10. sum_weight_chg_pp & exit-aware net weight chg
    s_wc = pd.cut(df["pm_wchg_pp"], [-1e9, -0.01, 0.01, 4.0, 1e9], labels=["<0", "0(noPM)", "(0,4pp]", ">4pp"])
    out += eval_custom_bins(df, s_wc, ["<0", "0(noPM)", "(0,4pp]", ">4pp"], "D10_pm_wchg_pp", "pm_wchg_pp", split, univ, "pm_wchg_pp")
    s_wn = pd.cut(df["pm_wchg_net"], [-1e9, -0.5, -0.01, 0.01, 4.0, 1e9], labels=["<-0.5pp", "[-0.5,0)", "0", "(0,4pp]", ">4pp"])
    out += eval_custom_bins(df, s_wn, ["<-0.5pp", "[-0.5,0)", "0", "(0,4pp]", ">4pp"], "D10_pm_wchg_net", "pm_wchg_net", split, univ, "pm_wchg_net")

    # 11. em_hold_chg_pct (raw distorted vs Q-split vs clean YoY shares)
    s_em = pd.cut(df["em_chg_pct"], [-1e9, -30.0, 0.0, 80.0, 1e9], labels=["<-30%", "[-30,0]", "(0,80%]", ">80%"])
    out += eval_custom_bins(df, s_em, ["<-30%", "[-30,0]", "(0,80%]", ">80%"], "D11_em_chg_RAW", "em_chg_pct", split, univ, "em_chg_pct")
    out += eval_cont_quintiles(df[~df["is_full_regime"]], "em_chg_pct", "D11_em_chg_Q1Q3", split, univ, 4)
    out += eval_cont_quintiles(df[df["is_full_regime"]], "em_chg_pct", "D11_em_chg_Q2Q4", split, univ, 4)
    out += eval_cont_quintiles(df, "sh_yoy_log", "D11_sh_yoy_log", split, univ)

    # 12. 2x2 Cross: High/Low Fund x Low/High Turnover-Heat (e.g. 新锐股份 vs 摩尔线程)
    med_bps = 8.0
    for f_lbl, f_mask in [
        ("fcPct70", df["fc_cur_pct_mkt"] >= 0.70),
        ("mvRfmPct70", df["mv_rfm_cur_pct_mkt"] >= 0.70),
        ("pm1", df["pm_hold"] >= 1.0),
        ("fylPos", (df["fc_yoy_log"] >= 0.40) & (df["listed_days"] >= 365)),
    ]:
        hot = df["stk_amt_mkt_bps"] >= med_bps
        quad = np.where(
            f_mask & (~hot), "HiFund_Cold(<8bps)",
            np.where(f_mask & hot, "HiFund_Hot(>=8bps)",
                     np.where((~f_mask) & (~hot), "LoFund_Cold(<8bps)", "LoFund_Hot(>=8bps)"))
        )
        out += eval_custom_bins(
            df, pd.Series(quad, index=df.index),
            ["HiFund_Cold(<8bps)", "HiFund_Hot(>=8bps)", "LoFund_Cold(<8bps)", "LoFund_Hot(>=8bps)"],
            f"D12_cross_{f_lbl}_bps8", f"{f_lbl}xBPS8", split, univ, None,
        )
    return out


def main() -> None:
    df = pd.read_parquet(PQ_PATH)
    df = df[df["buy_ok"] & df["gap_ok"] & (~df["is_924"]) & (~df["rot_veto"])].copy()
    print(f"Layer 1 clean buyable pool: total={len(df)}, pass95={(df['pass95']).sum()}")

    # Audit distortion of em_hold_chg_pct & pm_wchg_pp across Q1/Q3 vs Q2/Q4
    print("\n=== Cross-Quarter Caliber Distortion Audit ===")
    for lbl, m in [("Q1Q3_TOP10", ~df["is_full_regime"]), ("Q2Q4_FULL", df["is_full_regime"])]:
        s = df.loc[m, "em_chg_pct"].dropna()
        print(f"em_chg_pct [{lbl}]: n={len(s)}, mean={s.mean():.1f}%, med={s.median():.1f}%, pos_rate={(s>0).mean()*100:.1f}%")
    for lbl, m in [("PM_Q1Q3", df["pm_q_is_13"]), ("PM_Q2Q4", ~df["pm_q_is_13"])]:
        s = df.loc[m & (df["pm_hold"] > 0), "pm_wchg_pp"]
        sn = df.loc[m & (df["pm_hold"] > 0), "pm_wchg_net"]
        print(f"pm_wchg [{lbl}, pm_hold>0]: n={len(s)}, wchg_pp_med={s.median():.2f}, net_med={sn.median():.2f}")

    all_rows = []
    splits = [
        ("DEV5Y", (df["date"] >= "2021-01-04") & (df["date"] <= "2025-12-31")),
        ("OOS26", (df["date"] >= "2026-01-01") & (df["date"] <= "2026-12-02")),
    ]
    for univ_nm, u_mask in [
        ("ALL_ELIG", pd.Series(True, index=df.index)),
        ("SC85", df["sc0"] >= 85.0),
        ("PASS95", df["pass95"]),
        ("PASS95_NP", df["pass95"] & (df["branch"] != "POL")),
    ]:
        for sp_nm, sp_mask in splits:
            sub = df[u_mask & sp_mask].copy()
            print(f"Running {univ_nm} | {sp_nm}: n={len(sub)}")
            all_rows.extend(run_all_12_dims(sub, univ_nm, sp_nm))

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(OUT_DIR / "layer1_12dims_results.csv", index=False)
    print(f"\nSaved layer1_12dims_results.csv ({len(res_df)} rows).")

    # Print concise summary of top monotonic & spread signals in ALL_ELIG & PASS95
    for univ_nm in ("PASS95", "ALL_ELIG"):
        print(f"\n================ {univ_nm} SUMMARY (DEV5Y vs OOS26) ================")
        sub = res_df[res_df["univ"] == univ_nm]
        for dim_id, g in sub.groupby("dim", sort=False):
            gd = g[g["split"] == "DEV5Y"]
            go = g[g["split"] == "OOS26"]
            if gd.empty:
                continue
            d_top, d_bot = gd.iloc[-1], gd.iloc[0]
            o_top = go.iloc[-1] if not go.empty else None
            o_bot = go.iloc[0] if not go.empty else None
            o_str = f"OOS({o_bot['bin']}->{o_top['bin']}): t10 {o_bot['t10_mean']:+.2f}%->{o_top['t10_mean']:+.2f}% (ex300 {o_bot['t10_ex300']:+.2f}%->{o_top['t10_ex300']:+.2f}%, n={o_bot['n10']}/{o_top['n10']})" if o_top is not None else "OOS:NA"
            print(f"{dim_id:24s} | DEV({d_bot['bin']}->{d_top['bin']}): t10 {d_bot['t10_mean']:+.2f}%->{d_top['t10_mean']:+.2f}% (wr {d_bot['t10_wr']:.1f}%->{d_top['t10_wr']:.1f}%, sp={d_top['sp10']}) | {o_str}")


if __name__ == "__main__":
    main()
