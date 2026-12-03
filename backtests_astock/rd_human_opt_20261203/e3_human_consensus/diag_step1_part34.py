#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 1 Parts 3 & 4 (STRICTLY IS + VAL ONLY — ZERO VAULT PEEKING!):
- Factor audit across tradable IS & VAL pools (and high-score >=74 subpool!)
- Hard-catalyst 20cm first-mover universe scan (inside & outside hot-theme pool)
- Same-day multi-candidate tie-breaker analysis (why EW beats S1 and how human logic ranks candidates)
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

sys.path.insert(0, str(SRC_E3))
import e3v3_loader  # noqa: E402
e3v3_loader.CACHE_DIR = CACHE_DIR

from e3v3_eval import EX924_HI, EX924_LO  # noqa: E402
from e3v3_exits import EXIT_CONFIGS, simulate_exit, simulate_exit_vec  # noqa: E402
from e3v3_scorecards import attach_eco_flags, compute_sc_v3_deinf600, compute_sc_v3_elite600  # noqa: E402

EXIT_CONFIGS["X2_TP25_EXT8_NBL"] = dict(
    base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13,
    tp_intra=0.25, sl_close=-0.08, sl_intra=None, brk_low=False,
    t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
    trail=None, sell_zb=False, extend_zt=True,
)
EXIT_CONFIGS["X4_TP30_TRAIL65_EXT8_NBL"] = dict(
    base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13,
    tp_intra=0.30, sl_close=-0.08, sl_intra=None, brk_low=False,
    t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
    trail="close_65", sell_zb=False, extend_zt=True,
)


def base_entry_mask(df: pd.DataFrame, min_amt: float = 3000.0) -> pd.Series:
    return (
        (df["cand_amt_wan"] >= min_amt)
        & (df["float_mv_yi"] <= 90.0)
        & (df["ret1_sig"].between(0.03, 0.18))
        & (df["r5_prev"] <= 0.20)
        & ((df["vol_ma20_ratio"] >= 1.2) | (df["vol_prev_ratio"] >= 1.2))
        & (df["eco_r10_pass"])
    )


def audit_pool_factors(sub_df: pd.DataFrame, f_cols: list[str], ret_col: str) -> pd.DataFrame:
    w = sub_df[np.isfinite(sub_df[ret_col])].copy()
    is_sub = w[w["split"] == "IS"]
    val_sub = w[w["split"] == "VAL"]
    y_is, y_val = is_sub[ret_col].to_numpy(float), val_sub[ret_col].to_numpy(float)
    f_recs = []
    for c in f_cols:
        xi = np.nan_to_num(is_sub[c].to_numpy(float), nan=0.0)
        xv = np.nan_to_num(val_sub[c].to_numpy(float), nan=0.0)
        if np.std(xi) < 1e-9 or np.std(xv) < 1e-9:
            continue
        rho_is, _ = stats.spearmanr(xi, y_is)
        rho_val, _ = stats.spearmanr(xv, y_val)
        if not (np.isfinite(rho_is) and np.isfinite(rho_val)):
            continue
        ui = np.unique(xi)
        if len(ui) == 2:
            thr = float(np.mean(ui))
            m_i_p, m_v_p = xi > thr, xv > thr
            if m_i_p.sum() >= 15 and (~m_i_p).sum() >= 15 and m_v_p.sum() >= 5 and (~m_v_p).sum() >= 5:
                if float(y_is[m_i_p].mean()) >= float(y_is[~m_i_p].mean()):
                    m_i, m_v, dir_s = m_i_p, m_v_p, "BIN1"
                else:
                    m_i, m_v, dir_s = ~m_i_p, ~m_v_p, "BIN0"
            else:
                continue
        else:
            q80, q20 = float(np.percentile(xi, 80)), float(np.percentile(xi, 20))
            m_i_top, m_i_bot = xi >= q80, xi <= q20
            m_i_mid = (~m_i_top) & (~m_i_bot)
            sp_top = y_is[m_i_top].mean() - y_is[~m_i_top].mean() if m_i_top.sum() >= 20 and (~m_i_top).sum() >= 20 else -999.0
            sp_bot = y_is[m_i_bot].mean() - y_is[~m_i_bot].mean() if m_i_bot.sum() >= 20 and (~m_i_bot).sum() >= 20 else -999.0
            sp_mid = y_is[m_i_mid].mean() - y_is[~m_i_mid].mean() if m_i_mid.sum() >= 30 and (~m_i_mid).sum() >= 30 else -999.0
            if sp_mid > max(sp_top, sp_bot) + 0.002:
                m_i = m_i_mid
                m_v = (xv > q20) & (xv < q80)
                dir_s = "BELL"
            elif sp_top >= sp_bot:
                m_i, m_v, dir_s = m_i_top, xv >= q80, "TOP20"
            else:
                m_i, m_v, dir_s = m_i_bot, xv <= q20, "BOT20"
        if m_i.sum() < 15 or (~m_i).sum() < 15 or m_v.sum() < 5 or (~m_v).sum() < 5:
            continue
        sp_is = (y_is[m_i].mean() - y_is[~m_i].mean()) * 100.0
        sp_val = (y_val[m_v].mean() - y_val[~m_v].mean()) * 100.0
        wr_is = ((y_is[m_i] > 0).mean() - (y_is[~m_i] > 0).mean()) * 100.0
        wr_val = ((y_val[m_v] > 0).mean() - (y_val[~m_v] > 0).mean()) * 100.0
        t_is, _ = stats.ttest_ind(y_is[m_i], y_is[~m_i], equal_var=False)
        t_val, _ = stats.ttest_ind(y_val[m_v], y_val[~m_v], equal_var=False)
        f_recs.append({
            "factor": c, "dir": dir_s, "cov_is": round(m_i.mean() * 100, 1), "cov_val": round(m_v.mean() * 100, 1),
            "pick_m_is": round(y_is[m_i].mean() * 100, 2), "pick_wr_is": round((y_is[m_i] > 0).mean() * 100, 1),
            "pick_m_val": round(y_val[m_v].mean() * 100, 2), "pick_wr_val": round((y_val[m_v] > 0).mean() * 100, 1),
            "sp_is": round(sp_is, 2), "sp_val": round(sp_val, 2),
            "wr_is": round(wr_is, 2), "wr_val": round(wr_val, 2),
            "t_is": round(float(t_is), 2), "t_val": round(float(t_val), 2),
        })
    return pd.DataFrame(f_recs)


def main() -> None:
    t0 = time.time()
    d = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    df_w = pd.read_parquet(SRC_E3 / "_cache/wide_20cm_600vec.parquet")
    df_iv = df_w[df_w["buy_date"] <= "2025-06-30"].copy()
    del df_w
    df_iv = attach_eco_flags(df_iv, d)
    trad = compute_sc_v3_elite600(compute_sc_v3_deinf600(df_iv[base_entry_mask(df_iv, 3000.0)].copy()))
    is_mask = trad["buy_date"] <= "2023-12-31"
    val_mask = (trad["buy_date"] >= "2024-01-01") & (~((trad["buy_date"] >= EX924_LO) & (trad["buy_date"] <= EX924_HI)))
    trad["split"] = np.where(is_mask, "IS", np.where(val_mask, "VAL", "VAL_924"))
    trad_iv = trad[trad["split"].isin(["IS", "VAL"])].copy()

    g_e11, _, _ = simulate_exit_vec(trad_iv, d, "E11_TP15_EXT8_NBL", "EOD")
    g_x2, _, _ = simulate_exit_vec(trad_iv, d, "X2_TP25_EXT8_NBL", "EOD")
    g_x4, _, _ = simulate_exit_vec(trad_iv, d, "X4_TP30_TRAIL65_EXT8_NBL", "EOD")
    trad_iv["net_e11"] = (1.0 + g_e11) * 0.995 - 1.0
    trad_iv["net_x2"] = (1.0 + g_x2) * 0.995 - 1.0
    trad_iv["net_x4"] = (1.0 + g_x4) * 0.995 - 1.0

    dims = json.loads((SRC_E3 / "_cache/dims_600.json").read_text(encoding="utf-8"))
    f_cols = [c for lst in dims.values() for c in lst if c in trad_iv.columns and not ("guba" in c or "kpl_elo_5d" in c)]

    print("=== A. Tradable Pool Factors Consistent Across IS & VAL (net_x2) ===")
    fdf_all = audit_pool_factors(trad_iv, f_cols, "net_x2")
    fdf_all["both_pos"] = (fdf_all["sp_is"] > 0) & (fdf_all["sp_val"] > 0)
    fdf_all.to_csv(CACHE_DIR / "trad_iv_factor_diag.csv", index=False)
    cons_all = fdf_all[fdf_all["both_pos"] & (~fdf_all["factor"].str.startswith("d14_"))].copy()
    cons_all["min_t"] = np.minimum(cons_all["t_is"], cons_all["t_val"])
    print(f"Non-D14 consistent factors in Tradable IS+VAL: {len(cons_all)} / {len(fdf_all[~fdf_all['factor'].str.startswith('d14_')])}")
    print(cons_all.sort_values("min_t", ascending=False).head(50).to_string(index=False))

    print("\n=== B. High-Score Conditional Subpool (sc_int>=74 & eco_v3_pass) Factors Consistent IS & VAL ===")
    hi_iv = trad_iv[(trad_iv["sc_int"] >= 74) & (trad_iv["eco_v3_pass"])].copy()
    fdf_hi = audit_pool_factors(hi_iv, f_cols, "net_x2")
    fdf_hi["both_pos"] = (fdf_hi["sp_is"] > 0) & (fdf_hi["sp_val"] > 0)
    fdf_hi.to_csv(CACHE_DIR / "hiscore_iv_factor_diag.csv", index=False)
    cons_hi = fdf_hi[fdf_hi["both_pos"]].copy()
    cons_hi["min_t"] = np.minimum(cons_hi["t_is"], cons_hi["t_val"])
    print(f"High-score consistent factors IS+VAL: {len(cons_hi)} / {len(fdf_hi)}")
    print(cons_hi.sort_values("min_t", ascending=False).head(50).to_string(index=False))

    # Specific check on questionable / semi-effective human factors mentioned earlier:
    print("\n=== C. Specific Human-Logic Shape Check (zt_cnt_60d, d1_th_20cm_share, board_id, kpl_add, ir, preann, lhb) ===")
    for col, bins_fn in [
        ("zt_cnt_60d", lambda s: pd.cut(s, [-1, 0, 1, 2, 99], labels=["0", "1", "2", "3+"])),
        ("d1_th_20cm_share", lambda s: pd.cut(s, [-0.1, 0.01, 0.18, 0.35, 1.1], labels=["0", "1-18%", "18-35%", ">35%"])),
        ("board_id", lambda s: s.map({2: "300_301_ChiNext", 3: "688_689_STAR"})),
        ("d4_fmv_yi", lambda s: pd.cut(s, [0, 20, 35, 55, 95], labels=["<=20", "20-35", "35-55", ">55"])),
        ("d10_lock_pct", lambda s: pd.cut(s, [-1, 25, 45, 65, 100], labels=["<25%", "25-45%", "45-65%", ">65%"])),
        ("d10_dist_3d30", lambda s: pd.cut(s, [-9, 0.10, 0.18, 0.25, 9], labels=["<10%", "10-18%", "18-25%", ">=25%"])),
        ("d5_kpl_add_20d", lambda s: s.astype(int)),
        ("d5_ir_in_20d", lambda s: s.astype(int)),
    ]:
        print(f"  -- {col} (on tradable IS vs VAL) --")
        for sp in ("IS", "VAL"):
            sub_s = trad_iv[trad_iv["split"] == sp].copy()
            sub_s["grp"] = bins_fn(sub_s[col])
            g = sub_s.groupby("grp", observed=False)["net_x2"].agg(["count", lambda x: x.mean() * 100, lambda x: (x > 0).mean() * 100])
            g.columns = ["n", "mean%", "wr%"]
            print(f"    {sp}: " + " | ".join(f"{idx}:n={int(r.n)},m={r['mean%']:+.2f}%,wr={r['wr%']:.1f}%" for idx, r in g.iterrows()))

    # D. Hard-Catalyst 20cm First-Movers scan (strictly IS & VAL)
    print("\n=== D. Hard-Catalyst 20cm First-Movers (IS & VAL only) ===")
    con_cn = sqlite3.connect(f"file:{ROOT / 'sim-portfolio/data/cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    hc_re = re.compile(r"(?:重组|收购|股权转让|控制权变更|实控人变更|资产注入|借壳|重大合同|中标|中选|框架协议|战略合作|定点|业绩预告|业绩快报|预增|扭亏)")
    neg_hc_re = re.compile(r"(?:不存在|不涉及|未筹划|澄清|减持|预亏|亏损|问询|监管|风险提示|终止|取消|放弃)")
    ma_re = re.compile(r"(?:重组|收购|股权转让|控制权变更|实控人变更|资产注入|借壳|并购)")
    ct_re = re.compile(r"(?:重大合同|中标|中选|框架协议|战略合作|定点|签署.*?合同|签署.*?协议|大额订单)")
    ea_re = re.compile(r"(?:业绩预告|业绩快报|预增|扭亏)")
    dates = d["dates"]
    c2j = d["c2j"]
    T, N = d["T"], d["N"]
    hc_ma = np.zeros((T, N), dtype=np.int8)
    hc_ct = np.zeros((T, N), dtype=np.int8)
    hc_ea = np.zeros((T, N), dtype=np.int8)
    for sc, pdt, avdt, ttl in con_cn.execute("SELECT sec_code, pub_datetime_cst, trade_date_avail, title FROM notices WHERE substr(sec_code,1,2) IN ('30','68') AND substr(pub_datetime_cst,1,10) <= '2025-06-30'"):
        t_s = str(ttl or "")
        if not hc_re.search(t_s) or neg_hc_re.search(t_s):
            continue
        jj = c2j.get(str(sc).zfill(6))
        if jj is None:
            continue
        pub_s = str(pdt or "")[:19]
        d_p = pub_s[:10]
        hh = pub_s[11:19] if len(pub_s) >= 19 else "00:00:00"
        ti_s = int(np.searchsorted(dates, d_p, side="right" if hh >= "14:45:00" else "left"))
        if ti_s >= T:
            continue
        if ma_re.search(t_s): hc_ma[ti_s, jj] = 1
        if ct_re.search(t_s): hc_ct[ti_s, jj] = 1
        if ea_re.search(t_s): hc_ea[ti_s, jj] = 1
    con_cn.close()

    hc_ma_5d = pd.DataFrame(hc_ma).rolling(5, min_periods=1).max().to_numpy(dtype=np.int8)
    hc_ct_5d = pd.DataFrame(hc_ct).rolling(5, min_periods=1).max().to_numpy(dtype=np.int8)
    hc_ea_5d = pd.DataFrame(hc_ea).rolling(5, min_periods=1).max().to_numpy(dtype=np.int8)
    hc_any_5d = (hc_ma_5d | hc_ct_5d | hc_ea_5d).astype(np.int8)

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
                print(f"  [In-Pool {sp:3s}] {col:18s}: n={int(m1.sum()):4d} | net_x2={sub_s.loc[m1,'net_x2'].mean()*100:+.2f}% (wr {(sub_s.loc[m1,'net_x2']>0).mean()*100:.1f}%) vs rest={sub_s.loc[~m1,'net_x2'].mean()*100:+.2f}% (wr {(sub_s.loc[~m1,'net_x2']>0).mean()*100:.1f}%)")

    # Outside hot pool check
    i_lo = int(np.searchsorted(dates, "2020-08-24", side="left"))
    i_hi = int(np.searchsorted(dates, "2025-06-30", side="right"))
    c20_js = np.flatnonzero((d["board_id"] == 2) | (d["board_id"] == 3))
    wide_keys = set(zip(trad_iv["sig_ti"].astype(int), trad_iv["j"].astype(int)))
    hc_out_rows = []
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
    print(f"\n[Part 3 & 4 Done in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
