#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 1 Diagnostic (STRICTLY IS + VAL ONLY — ZERO VAULT PEEKING!):
1. Exit-tree ceiling diagnosis (why mean capped ~4-5%, TP15 vs TP20/25/30/Trailing/ZT-ride)
2. Same-day tie-breaker S1 vs EW diagnosis on multi-candidate days
3. Effective & semi-effective factor screening inside tradable IS & VAL pools
4. Hard-catalyst 20cm first-mover universe scan (inside & outside hot-theme pool)
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SRC_E3 = ROOT / "sim-portfolio/backtests_astock/rd_500vec_20261203/e3_20cm_500vec"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SRC_E3))
import e3v3_loader  # noqa: E402
e3v3_loader.CACHE_DIR = CACHE_DIR

from e3v3_eval import EX924_HI, EX924_LO, SPLIT_IS, SPLIT_VAL, eval_split_d15, select_s1_trades  # noqa: E402
from e3v3_exits import EXIT_CONFIGS, simulate_exit, simulate_exit_vec  # noqa: E402
from e3v3_scorecards import attach_eco_flags, compute_sc_v3_deinf600, compute_sc_v3_elite600  # noqa: E402

# Extra 20cm asymmetric high-upside exit rules to test strictly on IS & VAL
EXTRA_EXITS: dict[str, dict[str, Any]] = {
    "E11_TP15_EXT8_NBL": EXIT_CONFIGS["E11_TP15_EXT8_NBL"],
    "E14_TP15_H5": EXIT_CONFIGS["E14_TP15_H5"],
    "X1_TP20_EXT8_NBL": dict(
        base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13,
        tp_intra=0.20, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "X2_TP25_EXT8_NBL": dict(
        base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13,
        tp_intra=0.25, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "X3_TP30_EXT8_NBL": dict(
        base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13,
        tp_intra=0.30, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
    "X4_TP30_TRAIL65_EXT8_NBL": dict(
        base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13,
        tp_intra=0.30, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail="close_65", sell_zb=False, extend_zt=True,
    ),
    "X5_TPNONE_TRAIL65_EXT8_NBL": dict(
        base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13,
        tp_intra=None, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail="close_65", sell_zb=False, extend_zt=True,
    ),
    "X6_TP25_TRAIL65_H5_NBL": dict(
        base_h=5, ext_h=5, ext_min_cum=None, zt_cap_h=11,
        tp_intra=0.25, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail="close_65", sell_zb=False, extend_zt=True,
    ),
    "X7_TP22_EXT7_SL7_NBL": dict(
        base_h=5, ext_h=7, ext_min_cum=0.02, zt_cap_h=12,
        tp_intra=0.22, sl_close=-0.07, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail="close_65", sell_zb=False, extend_zt=True,
    ),
    "X8_TP25_T1SOFT_EXT8_NBL": dict(
        base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13,
        tp_intra=0.25, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=0.96, t1_mid=False, t2_cut=1.00, t3_cut=None, ma_win=None,
        trail="close_65", sell_zb=False, extend_zt=True,
    ),
    "X9_TP25_EXT8_MA5_NBL": dict(
        base_h=4, ext_h=8, ext_min_cum=0.03, zt_cap_h=13,
        tp_intra=0.25, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=5,
        trail="close_65", sell_zb=False, extend_zt=True,
    ),
    "X10_TP20_H5_NBL": dict(
        base_h=5, ext_h=5, ext_min_cum=None, zt_cap_h=11,
        tp_intra=0.20, sl_close=-0.08, sl_intra=None, brk_low=False,
        t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
        trail=None, sell_zb=False, extend_zt=True,
    ),
}
EXIT_CONFIGS.update(EXTRA_EXITS)


def base_entry_mask(df: pd.DataFrame, min_amt: float = 3000.0) -> pd.Series:
    return (
        (df["cand_amt_wan"] >= min_amt)
        & (df["float_mv_yi"] <= 90.0)
        & (df["ret1_sig"].between(0.03, 0.18))
        & (df["r5_prev"] <= 0.20)
        & ((df["vol_ma20_ratio"] >= 1.2) | (df["vol_prev_ratio"] >= 1.2))
        & (df["eco_r10_pass"])
    )


def main() -> None:
    t0 = time.time()
    print("=== Step 1 Diagnostics (STRICTLY IS + VAL ONLY) ===", flush=True)
    d = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)

    # Read wide parquet and IMMEDIATELY slice out VAULT (>= 2025-07-01) so ZERO VAULT peeking occurs!
    df_w = pd.read_parquet(SRC_E3 / "_cache/wide_20cm_600vec.parquet")
    df_iv = df_w[df_w["buy_date"] <= "2025-06-30"].copy()
    del df_w
    df_iv = attach_eco_flags(df_iv, d)
    trad = compute_sc_v3_elite600(compute_sc_v3_deinf600(df_iv[base_entry_mask(df_iv, 3000.0)].copy()))
    is_mask = trad["buy_date"] <= "2023-12-31"
    val_mask = (trad["buy_date"] >= "2024-01-01") & (~((trad["buy_date"] >= EX924_LO) & (trad["buy_date"] <= EX924_HI)))
    trad["split"] = np.where(is_mask, "IS", np.where(val_mask, "VAL", "VAL_924"))
    trad_iv = trad[trad["split"].isin(["IS", "VAL"])].copy()
    print(f"[Pool] IS={int((trad_iv['split']=='IS').sum())}, VAL={int((trad_iv['split']=='VAL').sum())} (total tradable IS+VAL={len(trad_iv)})", flush=True)

    # 1. Exit-Tree Tournament strictly on IS & VAL
    cand_deinf = trad_iv[(trad_iv["sc_int"] >= 78) & (trad_iv["eco_v3_pass"])].copy()
    cand_elite = trad_iv[(trad_iv["elite_sc_int"] >= 82) & (trad_iv["d12_zb20_rate"] > 0.001)].copy()
    print(f"\n--- 1. Exit-Tree Ceiling Test (IS+VAL only) | cand_deinf={len(cand_deinf)}, cand_elite={len(cand_elite)} ---")
    exit_rows = []
    for rl in EXTRA_EXITS:
        g_d, ex_d, rsn_d = simulate_exit_vec(cand_deinf, d, rl, "EOD")
        cand_deinf[f"g_{rl}"] = g_d
        cand_deinf[f"ex_{rl}"] = ex_d
        res_d = eval_split_d15(cand_deinf, d, f"g_{rl}", f"ex_{rl}", rk_col="score", bps_list=(50,), periods=[SPLIT_IS, SPLIT_VAL])["50bps"]

        g_e, ex_e, rsn_e = simulate_exit_vec(cand_elite, d, rl, "EOD")
        cand_elite[f"g_{rl}"] = g_e
        cand_elite[f"ex_{rl}"] = ex_e
        res_e = eval_split_d15(cand_elite, d, f"g_{rl}", f"ex_{rl}", rk_col="elite_score", bps_list=(50,), periods=[SPLIT_IS, SPLIT_VAL])["50bps"]
        exit_rows.append({
            "rule": rl,
            "deinf_is_m": res_d["IS_20_23"]["s1_mult"], "deinf_is_wr": res_d["IS_20_23"]["s1_wr_pct"], "deinf_is_mean": res_d["IS_20_23"]["s1_mean_pct"],
            "deinf_val_m": res_d["VAL_24_25H1"]["s1_mult"], "deinf_val_wr": res_d["VAL_24_25H1"]["s1_wr_pct"], "deinf_val_mean": res_d["VAL_24_25H1"]["s1_mean_pct"],
            "elite_is_m": res_e["IS_20_23"]["s1_mult"], "elite_is_wr": res_e["IS_20_23"]["s1_wr_pct"], "elite_is_mean": res_e["IS_20_23"]["s1_mean_pct"], "elite_is_med": res_e["IS_20_23"]["s1_med_pct"],
            "elite_val_m": res_e["VAL_24_25H1"]["s1_mult"], "elite_val_wr": res_e["VAL_24_25H1"]["s1_wr_pct"], "elite_val_mean": res_e["VAL_24_25H1"]["s1_mean_pct"], "elite_val_med": res_e["VAL_24_25H1"]["s1_med_pct"],
        })
    exit_df = pd.DataFrame(exit_rows)
    print(exit_df.to_string(index=False))

    # Breakdown exit reasons for E11 vs X2_TP25_EXT8_NBL on cand_elite
    _, _, rsn_e11 = simulate_exit_vec(cand_elite, d, "E11_TP15_EXT8_NBL", "EOD")
    _, _, rsn_x2 = simulate_exit_vec(cand_elite, d, "X2_TP25_EXT8_NBL", "EOD")
    cand_elite["rsn_e11"] = rsn_e11
    cand_elite["rsn_x2"] = rsn_x2
    print("\n[Exit Reason Breakdown on Elite IS+VAL]:")
    for col_r, gcol in [("rsn_e11", "g_E11_TP15_EXT8_NBL"), ("rsn_x2", "g_X2_TP25_EXT8_NBL")]:
        grp = cand_elite.groupby(col_r)[gcol].agg(["count", "mean", "median", lambda x: (x > 0.005).mean() * 100])
        grp.columns = ["cnt", "mean", "med", "wr_pct"]
        print(f"  {col_r}:\n{grp.round(4).to_string()}")

    # 2. Tie-breaker test strictly on IS + VAL multi-candidate days
    print("\n--- 2. Same-Day Tie-Breaker Audit on cand_deinf (IS & VAL) ---")
    tie_cands = [
        ("orig_tie_fmv_orth", "score"),
        ("high_elite_score", "elite_score"),
        ("small_fmv", "neg_fmv"),
        ("small_rfm", "neg_rfm"),
        ("high_th_rk_r1", "d1_th_rk_r1"),
        ("high_th_ew_r1", "d1_th_ew_r1"),
        ("high_ret1", "ret1_sig"),
        ("high_clv", "clv"),
        ("high_eff", "d9_ret_per_turn_x_clv"),
        ("low_amt", "neg_amt"),
        ("high_amt", "cand_amt_wan"),
        ("low_pos180", "neg_pos180"),
        ("high_lock", "d10_lock_pct"),
        ("low_real_turn", "neg_real_turn"),
        ("high_ir_fn", "ir_fn_combo"),
    ]
    cand_deinf["neg_fmv"] = cand_deinf["sc_int"].astype(float) - cand_deinf["float_mv_yi"] * 1e-4
    cand_deinf["neg_rfm"] = cand_deinf["sc_int"].astype(float) - cand_deinf["d10_real_fmv_yi"] * 1e-4
    cand_deinf["neg_amt"] = cand_deinf["sc_int"].astype(float) - cand_deinf["cand_amt_wan"] * 1e-7
    cand_deinf["neg_pos180"] = cand_deinf["sc_int"].astype(float) - cand_deinf["d11_pos180"] * 1e-3
    cand_deinf["neg_real_turn"] = cand_deinf["sc_int"].astype(float) - cand_deinf["d10_real_turn_pct"] * 1e-5
    cand_deinf["ir_fn_combo"] = cand_deinf["sc_int"].astype(float) + (cand_deinf["d13_ir_net_pos_20d"] + cand_deinf["d13_fn_net_cat_10d"]) * 1e-4
    for col in ("d1_th_rk_r1", "d1_th_ew_r1", "ret1_sig", "clv", "d9_ret_per_turn_x_clv", "cand_amt_wan", "d10_lock_pct"):
        cand_deinf[f"tie_{col}"] = cand_deinf["sc_int"].astype(float) + cand_deinf[col].rank(pct=True) * 0.01
    cand_deinf["tie_elite"] = cand_deinf["sc_int"].astype(float) + cand_deinf["elite_sc_int"] * 0.001

    tie_rows = []
    for lbl, rkc in [
        ("orig_tie", "score"), ("tie_elite", "tie_elite"), ("small_fmv", "neg_fmv"),
        ("small_rfm", "neg_rfm"), ("high_th_rk_r1", "tie_d1_th_rk_r1"), ("high_th_ew_r1", "tie_d1_th_ew_r1"),
        ("high_ret1", "tie_ret1_sig"), ("high_clv", "tie_clv"), ("high_eff", "tie_d9_ret_per_turn_x_clv"),
        ("low_amt", "neg_amt"), ("high_amt", "tie_cand_amt_wan"), ("low_pos180", "neg_pos180"),
        ("high_lock", "tie_d10_lock_pct"), ("low_real_turn", "neg_real_turn"),
    ]:
        r_t = eval_split_d15(cand_deinf, d, "g_E11_TP15_EXT8_NBL", "ex_E11_TP15_EXT8_NBL", rk_col=rkc, bps_list=(50,), periods=[SPLIT_IS, SPLIT_VAL])["50bps"]
        tie_rows.append({
            "tie": lbl,
            "is_m": r_t["IS_20_23"]["s1_mult"], "is_wr": r_t["IS_20_23"]["s1_wr_pct"], "is_mean": r_t["IS_20_23"]["s1_mean_pct"],
            "val_m": r_t["VAL_24_25H1"]["s1_mult"], "val_wr": r_t["VAL_24_25H1"]["s1_wr_pct"], "val_mean": r_t["VAL_24_25H1"]["s1_mean_pct"],
        })
    print(pd.DataFrame(tie_rows).to_string(index=False))

    # 3. Single-factor screening inside TRADABLE IS + VAL (on E11 & X2_TP25)
    g_tr_e11, _, _ = simulate_exit_vec(trad_iv, d, "E11_TP15_EXT8_NBL", "EOD")
    g_tr_x2, _, _ = simulate_exit_vec(trad_iv, d, "X2_TP25_EXT8_NBL", "EOD")
    trad_iv["net_e11"] = (1.0 + g_tr_e11) * 0.995 - 1.0
    trad_iv["net_x2"] = (1.0 + g_tr_x2) * 0.995 - 1.0

    dims = json.loads((SRC_E3 / "_cache/dims_600.json").read_text(encoding="utf-8"))
    f_cols = [c for lst in dims.values() for c in lst if c in trad_iv.columns and not ("guba" in c or "kpl_elo_5d" in c)]
    is_sub = trad_iv[trad_iv["split"] == "IS"]
    val_sub = trad_iv[trad_iv["split"] == "VAL"]
    y_is, y_val = is_sub["net_x2"].to_numpy(float), val_sub["net_x2"].to_numpy(float)
    f_recs = []
    for c in f_cols:
        xi, xv = is_sub[c].to_numpy(float), val_sub[c].to_numpy(float)
        if np.std(xi) < 1e-9 or np.std(xv) < 1e-9:
            continue
        rho_is, _ = stats.spearmanr(xi, y_is)
        rho_val, _ = stats.spearmanr(xv, y_val)
        if not (np.isfinite(rho_is) and np.isfinite(rho_val)):
            continue
        # Compare top20% vs rest (or ==1 vs ==0 for binary)
        ui = np.unique(xi[np.isfinite(xi)])
        if len(ui) == 2:
            m_i = xi > np.mean(ui)
            m_v = xv > np.mean(ui)
            dir_s = "BIN1"
        else:
            q80 = np.nanpercentile(xi, 80)
            q20 = np.nanpercentile(xi, 20)
            if rho_is >= 0:
                m_i, m_v, dir_s = xi >= q80, xv >= q80, "TOP20"
            else:
                m_i, m_v, dir_s = xi <= q20, xv <= q20, "BOT20"
        if m_i.sum() < 20 or (~m_i).sum() < 20 or m_v.sum() < 10 or (~m_v).sum() < 10:
            continue
        sp_is = (y_is[m_i].mean() - y_is[~m_i].mean()) * 100.0
        sp_val = (y_val[m_v].mean() - y_val[~m_v].mean()) * 100.0
        wr_is = ((y_is[m_i] > 0).mean() - (y_is[~m_i] > 0).mean()) * 100.0
        wr_val = ((y_val[m_v] > 0).mean() - (y_val[~m_v] > 0).mean()) * 100.0
        t_is, _ = stats.ttest_ind(y_is[m_i], y_is[~m_i], equal_var=False)
        t_val, _ = stats.ttest_ind(y_val[m_v], y_val[~m_v], equal_var=False)
        f_recs.append({
            "factor": c, "dir": dir_s, "cov_is": round(m_i.mean() * 100, 1), "cov_val": round(m_v.mean() * 100, 1),
            "rho_is": round(rho_is, 4), "rho_val": round(rho_val, 4),
            "sp_is": round(sp_is, 2), "sp_val": round(sp_val, 2),
            "wr_is": round(wr_is, 2), "wr_val": round(wr_val, 2),
            "t_is": round(t_is, 2), "t_val": round(t_val, 2),
        })
    fdf = pd.DataFrame(f_recs)
    fdf["both_pos"] = (fdf["sp_is"] > 0) & (fdf["sp_val"] > 0)
    fdf.to_csv(OUT_DIR / "_cache/trad_iv_factor_diag.csv", index=False)
    print(f"\n--- 3. Tradable Pool Factors Consistent in BOTH IS & VAL ({int(fdf['both_pos'].sum())}/{len(fdf)}) ---")
    consistent = fdf[fdf["both_pos"]].sort_values("t_val", ascending=False)
    print(consistent.head(45).to_string(index=False))

    # 4. Check Hard-Catalyst signals across ALL 20cm first-movers (even outside hot themes) in IS & VAL!
    print("\n--- 4. Scanning Hard-Catalyst 20cm First-Movers (IS & VAL only) ---")
    # Build PIT hard notices from cninfo_notices_5y_pit.db (strictly <= 14:45 or trade_date_avail <= buy_date, lookback 5d)
    con_cn = sqlite3.connect(f"file:{ROOT / 'sim-portfolio/data/cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    hc_re = re.compile(r"(?:重组|收购|股权转让|控制权变更|实控人变更|资产注入|借壳|重大合同|中标|中选|框架协议|战略合作|定点|业绩预告|业绩快报|预增|扭亏)")
    neg_hc_re = re.compile(r"(?:不存在|不涉及|未筹划|澄清|减持|预亏|亏损|问询|监管|风险提示|终止|取消|放弃)")
    q_hc = """
        SELECT sec_code, pub_datetime_cst, trade_date_avail, title
        FROM notices
        WHERE substr(sec_code,1,2) IN ('30','68') AND substr(pub_datetime_cst,1,10) <= '2025-06-30'
    """
    dates = d["dates"]
    c2j = d["c2j"]
    T, N = d["T"], d["N"]
    hc_ma = np.zeros((T, N), dtype=np.int8)
    hc_contract = np.zeros((T, N), dtype=np.int8)
    hc_earn = np.zeros((T, N), dtype=np.int8)
    ma_re = re.compile(r"(?:重组|收购|股权转让|控制权变更|实控人变更|资产注入|借壳|并购)")
    ct_re = re.compile(r"(?:重大合同|中标|中选|框架协议|战略合作|定点|签署.*?合同|签署.*?协议|大额订单)")
    ea_re = re.compile(r"(?:业绩预告|业绩快报|预增|扭亏)")
    for sc, pdt, avdt, ttl in con_cn.execute(q_hc):
        t_s = str(ttl or "")
        if not hc_re.search(t_s) or neg_hc_re.search(t_s):
            continue
        jj = c2j.get(str(sc).zfill(6))
        if jj is None:
            continue
        pub_s = str(pdt or "")[:19]
        d_p = pub_s[:10]
        hh = pub_s[11:19] if len(pub_s) >= 19 else "00:00:00"
        if hh >= "14:45:00":
            ti_s = int(np.searchsorted(dates, d_p, side="right"))
        else:
            ti_s = int(np.searchsorted(dates, d_p, side="left"))
        if ti_s >= T:
            continue
        if ma_re.search(t_s):
            hc_ma[ti_s, jj] = 1
        if ct_re.search(t_s):
            hc_contract[ti_s, jj] = 1
        if ea_re.search(t_s):
            hc_earn[ti_s, jj] = 1
    con_cn.close()

    # Rolling 5d window (event within past 5 trading days up to 14:45 today)
    hc_ma_5d = pd.DataFrame(hc_ma).rolling(5, min_periods=1).max().to_numpy(dtype=np.int8)
    hc_ct_5d = pd.DataFrame(hc_contract).rolling(5, min_periods=1).max().to_numpy(dtype=np.int8)
    hc_ea_5d = pd.DataFrame(hc_earn).rolling(5, min_periods=1).max().to_numpy(dtype=np.int8)
    hc_any_5d = (hc_ma_5d | hc_ct_5d | hc_ea_5d).astype(np.int8)

    # Check inside trad_iv first, and also scan ALL 20cm first-movers in IS+VAL with hc_any_5d == 1
    ti_arr = trad_iv["sig_ti"].to_numpy(int)
    j_arr = trad_iv["j"].to_numpy(int)
    trad_iv["hc_ma_5d"] = hc_ma_5d[ti_arr, j_arr]
    trad_iv["hc_ct_5d"] = hc_ct_5d[ti_arr, j_arr]
    trad_iv["hc_ea_5d"] = hc_ea_5d[ti_arr, j_arr]
    trad_iv["hc_any_5d"] = hc_any_5d[ti_arr, j_arr]
    for col in ("hc_ma_5d", "hc_ct_5d", "hc_ea_5d", "hc_any_5d", "d12_pos_preann_30d", "d5_kpl_add_5d", "d5_ir_in_10d", "d13_ir_pos_10d", "d13_fn_pos_cat_3d"):
        for sp in ("IS", "VAL"):
            sub_s = trad_iv[trad_iv["split"] == sp]
            m1 = sub_s[col] > 0.5
            if m1.sum() >= 5:
                print(f"  [Inside Tradable {sp}] {col:18s}: n={int(m1.sum()):4d} | net_x2={sub_s.loc[m1,'net_x2'].mean()*100:+.2f}% (wr {(sub_s.loc[m1,'net_x2']>0).mean()*100:.1f}%) vs rest={sub_s.loc[~m1,'net_x2'].mean()*100:+.2f}% (wr {(sub_s.loc[~m1,'net_x2']>0).mean()*100:.1f}%)")

    # Outside hot-theme check: ALL 20cm first movers (300/301/688/689, ret1 in [0.03,0.18], r5_prev<=0.20, zt_p5==0, fmv<=90, amt>=3000w, vol>=1.2)
    i_lo = int(np.searchsorted(dates, "2020-08-24", side="left"))
    i_hi = int(np.searchsorted(dates, "2025-06-30", side="right"))
    c20_js = np.flatnonzero((d["board_id"] == 2) | (d["board_id"] == 3))
    hc_out_rows = []
    wide_keys = set(zip(trad_iv["sig_ti"].astype(int), trad_iv["j"].astype(int)))
    for ti in range(i_lo, i_hi):
        dt_s = str(dates[ti])
        if EX924_LO <= dt_s <= EX924_HI:
            continue
        for jj_c in c20_js:
            if not hc_any_5d[ti, jj_c]:
                continue
            if not d["is_20_mat"][ti, jj_c] or not d["has_trade"][ti, jj_c] or d["is_st"][ti, jj_c] or d["days_listed"][ti, jj_c] < 20:
                continue
            if d["close_raw"][ti, jj_c] < 2.0 or d["is_zt"][ti, jj_c] or d["is_locked_dt"][ti, jj_c]:
                continue
            fmv = float(d["float_mv"][ti, jj_c])
            amtw = float(d["amt"][ti, jj_c]) / 1e4
            r1 = float(d["ret1"][ti, jj_c])
            if not (5.0 <= fmv <= 90.0 and amtw >= 3000.0 and 0.03 <= r1 <= 0.18):
                continue
            vm20 = float(d["vol_ma20_ratio"][ti, jj_c]) if np.isfinite(d["vol_ma20_ratio"][ti, jj_c]) else 1.0
            vp = float(d["vol_prev_ratio"][ti, jj_c]) if np.isfinite(d["vol_prev_ratio"][ti, jj_c]) else 1.0
            if max(vm20, vp) < 1.2:
                continue
            r5p = float(d["adj_close_ff"][ti - 1, jj_c] / d["adj_close_ff"][ti - 6, jj_c] - 1.0)
            if r5p > 0.20 or int(np.sum(d["is_zt"][max(0, ti - 5) : ti, jj_c])) > 0:
                continue
            g_e, _, _ = simulate_exit(d, ti, int(jj_c), "E11_TP15_EXT8_NBL", "EOD")
            g_x, _, _ = simulate_exit(d, ti, int(jj_c), "X2_TP25_EXT8_NBL", "EOD")
            hc_out_rows.append({
                "split": "IS" if dt_s <= "2023-12-31" else "VAL",
                "in_hot_pool": int((ti, int(jj_c)) in wide_keys),
                "ma": int(hc_ma_5d[ti, jj_c]), "ct": int(hc_ct_5d[ti, jj_c]), "ea": int(hc_ea_5d[ti, jj_c]),
                "net_e11": (1.0 + g_e) * 0.995 - 1.0 if np.isfinite(g_e) else np.nan,
                "net_x2": (1.0 + g_x) * 0.995 - 1.0 if np.isfinite(g_x) else np.nan,
            })
    hc_df = pd.DataFrame(hc_out_rows).dropna()
    print(f"  [All 20cm HC_5D First-Movers] total={len(hc_df)}, outside_hot_pool={int((hc_df['in_hot_pool']==0).sum())}")
    for sp in ("IS", "VAL"):
        for ih in (1, 0):
            s = hc_df[(hc_df["split"] == sp) & (hc_df["in_hot_pool"] == ih)]
            if len(s):
                print(f"    {sp} in_hot={ih}: n={len(s):4d} | E11 mean={s['net_e11'].mean()*100:+.2f}% wr={(s['net_e11']>0).mean()*100:.1f}% | X2 mean={s['net_x2'].mean()*100:+.2f}% wr={(s['net_x2']>0).mean()*100:.1f}%")

    print(f"\n[Diag Step 1 Done in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
