#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 2 Test (STRICTLY IS + VAL ONLY — ZERO VAULT PEEKING!):
Tests all 70 strictly PIT stock-name / board-identity / monster-memory / pre-strategy consensus factors
across Wide IS, Tradable IS+VAL, and High-Score IS+VAL, and exports name_consensus_atlas.csv!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SRC_E3 = ROOT / "sim-portfolio/backtests_astock/rd_500vec_20261203/e3_20cm_500vec"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

sys.path.insert(0, str(SRC_E3))
sys.path.insert(0, str(OUT_DIR))
import e3v3_loader  # noqa: E402
e3v3_loader.CACHE_DIR = CACHE_DIR

from e3v3_eval import EX924_HI, EX924_LO  # noqa: E402
from e3v3_exits import EXIT_CONFIGS, simulate_exit_vec  # noqa: E402
from e3v3_scorecards import attach_eco_flags, compute_sc_v3_deinf600, compute_sc_v3_elite600  # noqa: E402
from e3h_name_consensus import build_name_consensus_ctx, enrich_name_consensus  # noqa: E402

EXIT_CONFIGS["X2_TP25_EXT8_NBL"] = dict(
    base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13,
    tp_intra=0.25, sl_close=-0.08, sl_intra=None, brk_low=False,
    t1_cut=None, t1_mid=False, t2_cut=None, t3_cut=None, ma_win=None,
    trail=None, sell_zb=False, extend_zt=True,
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


def eval_factor_iv(df_iv: pd.DataFrame, cols: list[str], ret_col: str) -> pd.DataFrame:
    w = df_iv[np.isfinite(df_iv[ret_col])].copy()
    is_s = w[w["split"] == "IS"]
    val_s = w[w["split"] == "VAL"]
    yi, yv = is_s[ret_col].to_numpy(float), val_s[ret_col].to_numpy(float)
    rows = []
    for c in cols:
        xi = np.nan_to_num(is_s[c].to_numpy(float), nan=0.0)
        xv = np.nan_to_num(val_s[c].to_numpy(float), nan=0.0)
        if np.std(xi) < 1e-9:
            rows.append({"factor": c, "status": "CONST_DROP", "cov_is": 0.0, "cov_val": 0.0})
            continue
        ui = np.unique(xi)
        if len(ui) == 2:
            thr = float(np.mean(ui))
            mi, mv = xi > thr, xv > thr
            dir_s = "POS" if yi[mi].mean() >= yi[~mi].mean() else "NEG"
        else:
            q80 = float(np.percentile(xi, 80))
            if q80 == float(np.min(xi)):
                thr = float(np.min(xi))
                mi, mv = xi > thr, xv > thr
                dir_s = "POS" if (mi.sum() >= 5 and yi[mi].mean() >= yi[~mi].mean()) else "NEG"
            else:
                mi, mv = xi >= q80, xv >= q80
                dir_s = "TOP20" if yi[mi].mean() >= yi[~mi].mean() else "BOT20"
                if dir_s == "BOT20":
                    q20 = float(np.percentile(xi, 20))
                    mi, mv = xi <= q20, xv <= q20
        if mi.sum() < 10 or (~mi).sum() < 10 or mv.sum() < 5 or (~mv).sum() < 5:
            rows.append({"factor": c, "status": "SPARSE", "cov_is": round(mi.mean()*100,1), "cov_val": round(mv.mean()*100,1)})
            continue
        sp_is = (yi[mi].mean() - yi[~mi].mean()) * 100.0
        sp_val = (yv[mv].mean() - yv[~mv].mean()) * 100.0
        # Always report effect of ==1 vs ==0 (for binary) so user sees true polarity directly!
        if len(ui) == 2:
            m1_i, m1_v = xi > 0.5, xv > 0.5
            sp1_is = (yi[m1_i].mean() - yi[~m1_i].mean()) * 100.0
            sp1_val = (yv[m1_v].mean() - yv[~m1_v].mean()) * 100.0
            wr1_is = ((yi[m1_i] > 0).mean() - (yi[~m1_i] > 0).mean()) * 100.0
            wr1_val = ((yv[m1_v] > 0).mean() - (yv[~m1_v] > 0).mean()) * 100.0
            t1_is, _ = stats.ttest_ind(yi[m1_i], yi[~m1_i], equal_var=False)
            t1_val, _ = stats.ttest_ind(yv[m1_v], yv[~m1_v], equal_var=False)
            rows.append({
                "factor": c, "dir": "POS" if sp1_is >= 0 else "NEG",
                "cov_is": round(m1_i.mean() * 100, 1), "cov_val": round(m1_v.mean() * 100, 1),
                "m_1_is": round(yi[m1_i].mean() * 100, 2), "wr_1_is": round((yi[m1_i] > 0).mean() * 100, 1),
                "m_1_val": round(yv[m1_v].mean() * 100, 2), "wr_1_val": round((yv[m1_v] > 0).mean() * 100, 1),
                "sp_1_is": round(sp1_is, 2), "sp_1_val": round(sp1_val, 2),
                "wr_diff_is": round(wr1_is, 2), "wr_diff_val": round(wr1_val, 2),
                "t_is": round(float(t1_is), 2), "t_val": round(float(t1_val), 2),
                "same_sign": (sp1_is * sp1_val > 0),
                "status": "CONSISTENT" if (sp1_is * sp1_val > 0 and min(abs(t1_is), abs(t1_val)) >= 1.5) else ("WEAK_SAME" if sp1_is * sp1_val > 0 else "CONFLICT_NOISE"),
            })
        else:
            t_is, _ = stats.ttest_ind(yi[mi], yi[~mi], equal_var=False)
            t_val, _ = stats.ttest_ind(yv[mv], yv[~mv], equal_var=False)
            rows.append({
                "factor": c, "dir": dir_s,
                "cov_is": round(mi.mean() * 100, 1), "cov_val": round(mv.mean() * 100, 1),
                "m_1_is": round(yi[mi].mean() * 100, 2), "wr_1_is": round((yi[mi] > 0).mean() * 100, 1),
                "m_1_val": round(yv[mv].mean() * 100, 2), "wr_1_val": round((yv[mv] > 0).mean() * 100, 1),
                "sp_1_is": round(sp_is, 2), "sp_1_val": round(sp_val, 2),
                "wr_diff_is": round(((yi[mi] > 0).mean() - (yi[~mi] > 0).mean()) * 100, 2),
                "wr_diff_val": round(((yv[mv] > 0).mean() - (yv[~mv] > 0).mean()) * 100, 2),
                "t_is": round(float(t_is), 2), "t_val": round(float(t_val), 2),
                "same_sign": (sp_is * sp_val > 0),
                "status": "CONSISTENT" if (sp_is * sp_val > 0 and min(abs(t_is), abs(t_val)) >= 1.5) else ("WEAK_SAME" if sp_is * sp_val > 0 else "CONFLICT_NOISE"),
            })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    d = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    nc_ctx = build_name_consensus_ctx(d, end_cutoff="2026-12-01")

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
    trad_iv["net_e11"] = (1.0 + g_e11) * 0.995 - 1.0
    trad_iv["net_x2"] = (1.0 + g_x2) * 0.995 - 1.0

    trad_nc, new_cols = enrich_name_consensus(trad_iv, d, nc_ctx)
    print(f"[Enriched] {len(new_cols)} new PIT name/board/consensus factors attached in {time.time()-t0:.1f}s.", flush=True)

    res_trad = eval_factor_iv(trad_nc, new_cols, "net_x2")
    res_trad.to_csv(CACHE_DIR / "name_consensus_trad_iv.csv", index=False)

    hi_nc = trad_nc[(trad_nc["sc_int"] >= 74) & (trad_nc["eco_v3_pass"])].copy()
    res_hi = eval_factor_iv(hi_nc, new_cols, "net_x2")
    res_hi.to_csv(CACHE_DIR / "name_consensus_hiscore_iv.csv", index=False)

    print("\n=== ALL 70 Name/Board/Consensus Factors in TRADABLE IS+VAL (net_x2) ===")
    print(res_trad.sort_values(["same_sign", "t_is"], ascending=[False, False]).to_string(index=False))

    print("\n=== TOP Name/Board/Consensus Factors in HIGH-SCORE (sc>=74) IS+VAL (net_x2) ===")
    print(res_hi[res_hi["same_sign"] == True].sort_values("t_is", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
