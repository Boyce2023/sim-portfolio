#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4b_ledger_autopsy_and_salvage.py
====================================
Strictly IS_21_23 (`<= 2023-12-31`) Real-Ledger Autopsy + 253-Factor Salvage:
  1. Inspects Top-15 Worst Losers & Top-15 Best Winners in IS_21_23.
  2. Scans ALL 253 PIT factors for:
     - Tail-Poison Killers (extreme 10-15% decile eating huge losses, linear IC ~0)
     - Non-Linear Sweet Spots (middle [p25..p75] beats both tails across 21/22/23)
     - Mainline x Micro Conditional Interactions
ZERO VAL or VAULT data accessed.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _parallel_engine as pe  # noqa: E402
import step3_factor_atlas_200plus as s3  # noqa: E402
import step4_10round_evolution as s4  # noqa: E402


def scan_nonlinear_and_tail_factors(sub: pd.DataFrame, ret_col: str, factor_cols: list[str], title: str) -> None:
    g = sub[sub[ret_col].notna()].copy()
    y = g[ret_col].to_numpy(np.float64)
    yr = g["buy_date"].str[:4].to_numpy()
    base_m = float(np.mean(y))

    tail_rows = []
    sweet_rows = []
    for col in factor_cols:
        x_raw = g[col]
        x = x_raw.to_numpy(np.float64) if x_raw.dtype == bool else pd.to_numeric(x_raw, errors="coerce").to_numpy(np.float64)
        ok = np.isfinite(x)
        if ok.sum() < 150 or np.std(x[ok]) < 1e-12:
            continue
        xv = x[ok]
        yv = y[ok]
        yrv = yr[ok]
        nunq = len(np.unique(xv))

        # 1. Tail Poison check: bottom 12% or top 12% (or ==max for sparse flags)
        if nunq >= 10:
            q12, q25, q75, q88 = np.quantile(xv, [0.12, 0.25, 0.75, 0.88])
            for side, m_tail, thr_v in [("LOW_12%", xv <= q12, q12), ("HIGH_12%", xv >= q88, q88)]:
                if 20 <= m_tail.sum() <= len(xv) * 0.35:
                    diff_bps = (np.mean(yv[m_tail]) - np.mean(yv[~m_tail])) * 1e4
                    wr_t = (yv[m_tail] > 0).mean() * 100
                    # Check consistency across 2021, 2022, 2023
                    yr_bad = sum(
                        1 for yk in ("2021", "2022", "2023")
                        if (m_tail & (yrv == yk)).sum() >= 5 and np.mean(yv[m_tail & (yrv == yk)]) < np.mean(yv[(~m_tail) & (yrv == yk)])
                    )
                    if diff_bps <= -120 and yr_bad >= 2:
                        tail_rows.append({"factor": col, "side": side, "thr": round(float(thr_v), 3), "n_tail": int(m_tail.sum()), "tail_wr": round(wr_t, 1), "tail_mean": round(float(np.mean(yv[m_tail])*100), 2), "diff_bps": round(float(diff_bps), 0), "yr_bad": yr_bad})

            # 2. Sweet-Spot check: middle [q25, q75] vs tails (<q20 or >q80)
            q20, q80 = np.quantile(xv, [0.20, 0.80])
            m_mid = (xv >= q20) & (xv <= q80)
            m_lo = xv < q20
            m_hi = xv > q80
            if m_mid.sum() >= 50 and m_lo.sum() >= 25 and m_hi.sum() >= 25:
                mid_m, lo_m, hi_m = np.mean(yv[m_mid]), np.mean(yv[m_lo]), np.mean(yv[m_hi])
                adv_bps = (mid_m - max(lo_m, hi_m)) * 1e4
                yr_mid_ok = sum(
                    1 for yk in ("2021", "2022", "2023")
                    if (m_mid & (yrv == yk)).sum() >= 15 and (~m_mid & (yrv == yk)).sum() >= 10
                    and np.mean(yv[m_mid & (yrv == yk)]) > np.mean(yv[(~m_mid) & (yrv == yk)])
                )
                if adv_bps >= 80 and yr_mid_ok >= 2:
                    sweet_rows.append({"factor": col, "mid_lo": round(float(q20), 3), "mid_hi": round(float(q80), 3), "lo_mean": round(float(lo_m*100), 2), "mid_mean": round(float(mid_m*100), 2), "hi_mean": round(float(hi_m*100), 2), "adv_bps": round(float(adv_bps), 0), "yr_ok": yr_mid_ok})
        else:
            # Sparse/binary flag check
            for val in np.unique(xv):
                m_f = xv == val
                if 20 <= m_f.sum() <= len(xv) * 0.35:
                    diff_bps = (np.mean(yv[m_f]) - np.mean(yv[~m_f])) * 1e4
                    yr_bad = sum(
                        1 for yk in ("2021", "2022", "2023")
                        if (m_f & (yrv == yk)).sum() >= 5 and np.mean(yv[m_f & (yrv == yk)]) < np.mean(yv[(~m_f) & (yrv == yk)])
                    )
                    if diff_bps <= -120 and yr_bad >= 2:
                        tail_rows.append({"factor": col, "side": f"=={val:.1f}", "thr": round(float(val), 2), "n_tail": int(m_f.sum()), "tail_wr": round(float((yv[m_f]>0).mean()*100), 1), "tail_mean": round(float(np.mean(yv[m_f])*100), 2), "diff_bps": round(float(diff_bps), 0), "yr_bad": yr_bad})

    print(f"\n=== [{title}] Tail-Poison Killers (IS_21_23, diff <= -120bps, yr_bad >= 2/3) ===")
    if tail_rows:
        print(pd.DataFrame(tail_rows).sort_values("diff_bps").head(20).to_string(index=False))
    print(f"=== [{title}] Non-Linear Sweet Spots (IS_21_23, mid beats BOTH tails by >= +80bps, yr_ok >= 2/3) ===")
    if sweet_rows:
        print(pd.DataFrame(sweet_rows).sort_values("adv_bps", ascending=False).head(15).to_string(index=False))


def autopsy_ledger(ctx: dict[str, Any], sub: pd.DataFrame, scores: np.ndarray, thr: float, exit_cfg: dict[str, Any], title: str) -> None:
    s = sub.copy()
    s["_sc"] = scores
    sub_t = s[s["_sc"] >= thr].copy()
    res = pe.run_standalone_sim(ctx, sub_t, rank_col="_sc", buy_mode="OPEN", exit_cfg=exit_cfg, lo_cal="2021-03-01", hi_cal="2023-12-31")
    tdf = res["trades_df"]
    if tdf.empty:
        return
    m = tdf.merge(sub_t[["buy_date", "code6", "name", "best_sub_id_nb", "dual_t4_nb", "best_sub_sp", "best_sub_rel10", "any_brk", "all_q3", "any_q1", "any_bcn08", "lock_top10_pct", "real_free_mcap_yi", "reopen_cnt", "seal_ratio", "first_seal_hhmm", "lhb_inst_net_yi", "lhb_lasa_buy_pct", "mkt_20cm_zt", "mkt_zt_cnt", "c300_ret_5d", "reg_total_10d"]], on=["buy_date", "code6"], how="left")
    print(f"\n=== [{title}] IS_21_23 LEDGER AUTOPSY: Top-12 Worst Losers vs Top-12 Best Winners ===")
    cols = ["buy_date", "code6", "name", "op_ret", "net_ret", "hold_days", "exit_rsn", "score", "dual_t4_nb", "best_sub_sp", "best_sub_rel10", "any_brk", "lock_top10_pct", "reopen_cnt", "lhb_lasa_buy_pct", "mkt_20cm_zt"]
    print("-- WORST 12 LOSERS --")
    print(m.sort_values("net_ret").head(12)[cols].to_string(index=False))
    print("-- BEST 12 WINNERS --")
    print(m.sort_values("net_ret", ascending=False).head(12)[cols].to_string(index=False))


def main() -> None:
    t0 = time.time()
    df_raw = pd.read_parquet(CACHE_DIR / "mother_pool_full_200plus.parquet")
    is_df = df_raw[df_raw["buy_date"] <= "2023-12-31"].copy().reset_index(drop=True)
    del df_raw
    ctx_is = pe.build_pit_context(cutoff="2023-12-31")
    factor_cols = [c for c in is_df.columns if c not in s3.NON_FACTORS and (pd.api.types.is_numeric_dtype(is_df[c]) or is_df[c].dtype == bool)]

    # Autopsy & Non-linear / Tail Salvage on Key Tracks in IS_21_23 ONLY
    p2 = is_df[is_df["in_p2_zt"] & is_df["buy_ok_0925"] & (is_df["buy_op_ret"] > -0.03)].copy().reset_index(drop=True)
    scan_nonlinear_and_tail_factors(p2, "r_open_ztext", factor_cols, "P2_20cm_NonDeep")
    autopsy_ledger(ctx_is, p2, s4.score_p2_20cm_nondeep(p2, "base"), 74.0, {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 4}, "P2_R2_IS")

    p4fb = is_df[is_df["in_p4_fb"] & is_df["buy_ok_0925"] & (is_df["prev_streak"].isin([2, 3]))].copy().reset_index(drop=True)
    scan_nonlinear_and_tail_factors(p4fb, "r_open_d2c", factor_cols, "P4_FB_Core")
    autopsy_ledger(ctx_is, p4fb, s4.score_p4_firstbreak(p4fb, "r9"), 69.0, {"mode": "ZT_EXTEND", "hold_days": 1, "max_hold": 5}, "P4_FB_R9_IS")

    p4pb = is_df[is_df["in_p4_pb"] & is_df["buy_ok_0925"]].copy().reset_index(drop=True)
    scan_nonlinear_and_tail_factors(p4pb, "r_open_ztext", factor_cols, "P4_PB_Wave2")

    p1 = is_df[is_df["in_p1"] & is_df["buy_ok_0925"]].copy().reset_index(drop=True)
    scan_nonlinear_and_tail_factors(p1, "r_open_ztext", factor_cols, "P1_10cm_1B")

    p3 = is_df[is_df["in_p3"] & is_df["buy_ok_0925"]].copy().reset_index(drop=True)
    scan_nonlinear_and_tail_factors(p3, "r_open_d2c", factor_cols, "P3_Midcap")

    print(f"\n[Step 4b Autopsy & Salvage COMPLETE in {time.time()-t0:.2f}s]")


if __name__ == "__main__":
    main()
