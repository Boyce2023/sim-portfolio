#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1a_isval_scan.py — Strictly IS+VAL (<= 2025-12-31) feature & exit anatomy for Tracks A, B, C."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage2_fullmarket_backtest")
sys.path.insert(0, str(OUT_DIR))

from m_px_hub import calc_fee_rates, load_px_hub  # noqa: E402
from m_pit_hub import load_name_and_sw2_maps, load_pit_mats, query_tox_t1_0925  # noqa: E402
from m_exec_eval import CUTOFF_924_HI, CUTOFF_924_LO, trace_trade  # noqa: E402


def _extract_and_eval(px: dict, pit: dict, mask: np.ndarray, i_end: int, exits: list[str]) -> pd.DataFrame:
    ti, jj = np.nonzero(mask[: i_end - 1])
    dates = px["dates"]
    ent_t = ti + 1
    ds_sig = dates[ti]
    ds_buy = dates[ent_t]
    c6 = px["codes"][jj]
    keep_924 = ~((ds_buy >= CUTOFF_924_LO) & (ds_buy <= CUTOFF_924_HI))
    ti, jj, ent_t, ds_sig, ds_buy, c6 = ti[keep_924], jj[keep_924], ent_t[keep_924], ds_sig[keep_924], ds_buy[keep_924], c6[keep_924]
    tox = query_tox_t1_0925(ds_buy, c6, "2025-12-31")
    ok = (tox == 0)
    ti, jj, ent_t, ds_sig, ds_buy, c6 = ti[ok], jj[ok], ent_t[ok], ds_sig[ok], ds_buy[ok], c6[ok]

    tech = px["tech"]
    df = pd.DataFrame({
        "date": ds_sig, "buy_date": ds_buy, "sig_ti": ti, "ent_t": ent_t, "j": jj, "code6": c6,
        "is_20cm": (px["board_id"][jj] >= 2).astype(np.int8),
        "gap": px["op_ret"][ent_t, jj] * 100.0,
        "ret1": tech["ret1"][ti, jj], "ret20": tech["ret20"][ti, jj], "ret30": tech["ret30"][ti, jj],
        "streak": pit["streak_sfc"][ti, jj], "rfm": pit["rfm_yi"][ti, jj],
        "rfm_rk": pit["rfm_rk"][ti, jj], "fc_rk": pit["fc_rk"][ti, jj],
        "abps": pit["abps"][ti, jj], "avm20": tech["amt_vs_ma20"][ti, jj],
        "prev_avm20": tech["prev_avm20"][ti, jj], "amt_vs_pk20": tech["amt_vs_pk20"][ti, jj],
        "days_since_hi20": tech["days_since_hi20"][ti, jj], "dd20": tech["dd_20"][ti, jj],
        "dist_ma20": tech["dist_ma20"][ti, jj], "dist_ma60": tech["dist_ma60"][ti, jj],
        "pos60": tech["pos60"][ti, jj], "brk_120d": tech["brk_120d"][ti, jj],
        "brk_180d": tech["brk_180d"][ti, jj], "real_turn": pit["real_turn"][ti, jj],
        "sw2_t4_pct": pit["sw2_t4_pct"][ti, jj], "sw2_r20_pct": pit["sw2_r20_pct"][ti, jj],
        "sw2_zt1d": pit["sw2_zt1d"][ti, jj], "clv": tech["clv"][ti, jj],
        "lhb_lasa": pit["lhb_lasa"][ti, jj], "mkt_adv": pit["mkt_adv_pct"][ti],
    })
    cb, cs = calc_fee_rates(80.0)
    for em in exits:
        rs = np.empty(len(df), dtype=np.float64)
        for k, (et, m_j) in enumerate(zip(ent_t, jj)):
            _, _, nr, _ = trace_trade(px, int(m_j), int(et), i_end - 1, em, cb, cs)
            rs[k] = nr * 100.0
        df[f"r80_{em}"] = rs
    df["win"] = np.where(df["buy_date"] <= "2023-12-31", "IS", "VAL")
    return df


def _summarize_buckets(df: pd.DataFrame, label: str, col: str, bins: list[tuple[str, np.ndarray]], r_col: str) -> None:
    print(f"\n--- {label} ({col}, {r_col} @80bps) ---")
    for bnm, m in bins:
        for w in ("IS", "VAL"):
            sub = df[m & (df["win"] == w)]
            if len(sub) < 5:
                print(f"  {bnm:22s} {w}: n={len(sub)}")
                continue
            d_m = sub.groupby("buy_date")[r_col].mean()
            print(f"  {bnm:22s} {w}: n={len(sub):5d} d={len(d_m):4d} | day_mean={d_m.mean():+.2f}% row_mean={sub[r_col].mean():+.2f}% wr={(sub[r_col]>0).mean()*100:.1f}% med={sub[r_col].median():+.2f}%")


def main() -> None:
    t0 = time.time()
    px = load_px_hub("2026-12-10", with_tech=True)
    pit = load_pit_mats("2026-12-10")
    dates = px["dates"]
    i_end = int(np.searchsorted(dates, "2025-12-31", side="right"))  # strictly <= 2025-12-31!
    tech = px["tech"]
    safe = pit["safe_hyg"][:i_end]
    ld = pit["listed_days"][:i_end]
    rfm = pit["rfm_yi"][:i_end]
    fc_rk = pit["fc_rk"][:i_end]
    st_px = pit["streak_sfc"][:i_end]
    is20 = (px["board_id"] >= 2)[None, :]
    buy_t1 = np.zeros_like(safe)
    buy_t1[:-1] = px["buyable_open"][1:i_end]

    # TRACK A SCAN
    m_a = safe & (ld >= 6) & buy_t1 & (rfm <= 45.0) & (fc_rk <= 0.70) & ((st_px >= 2) | (is20 & (tech["ret1"][:i_end] >= 0.14)))
    ex_a = ["FIX_5D", "FIX_10D", "NON_ZT", "MA5_BRK", "MA10_BRK", "ZT_MA5", "THICK_20_10_H20"]
    df_a = _extract_and_eval(px, pit, m_a, i_end, ex_a)
    print(f"=== TRACK A BROAD POOL (N={len(df_a):,}, IS={(df_a['win']=='IS').sum():,}, VAL={(df_a['win']=='VAL').sum():,}) ===")
    for em in ex_a:
        for w in ("IS", "VAL"):
            s = df_a[df_a["win"] == w]
            dm = s.groupby("buy_date")[f"r80_{em}"].mean()
            print(f"  Exit {em:16s} {w}: day_mean={dm.mean():+.2f}% row_mean={s[f'r80_{em}'].mean():+.2f}% wr={(s[f'r80_{em}']>0).mean()*100:.1f}%")
    _summarize_buckets(df_a, "Track A rfm", "rfm", [("<=15", df_a["rfm"]<=15), ("15-25", (df_a["rfm"]>15)&(df_a["rfm"]<=25)), ("25-45", df_a["rfm"]>25)], "r80_MA5_BRK")
    _summarize_buckets(df_a, "Track A streak/20cm", "streak", [("20cm", df_a["is_20cm"]==1), ("10cm st=2", (df_a["is_20cm"]==0)&(df_a["streak"]==2)), ("10cm st=3", (df_a["is_20cm"]==0)&(df_a["streak"]==3)), ("10cm st>=4", (df_a["is_20cm"]==0)&(df_a["streak"]>=4))], "r80_MA5_BRK")
    _summarize_buckets(df_a, "Track A gap", "gap", [("<-2%", df_a["gap"]<-2), ("-2..3%", (df_a["gap"]>=-2)&(df_a["gap"]<=3)), ("3..7%", (df_a["gap"]>3)&(df_a["gap"]<=7)), (">7%", df_a["gap"]>7)], "r80_MA5_BRK")
    _summarize_buckets(df_a, "Track A fc_rk", "fc_rk", [("<=0.35", df_a["fc_rk"]<=0.35), ("0.35-0.55", (df_a["fc_rk"]>0.35)&(df_a["fc_rk"]<=0.55)), (">0.55", df_a["fc_rk"]>0.55)], "r80_MA5_BRK")

    # TRACK B SCAN (Wave-2 Re-ignite: prioritize rfm<=45, fc_rk<=0.70, avm or ret1 filter to keep scan clean)
    m_b = safe & (ld >= 20) & buy_t1 & (rfm <= 45.0) & (fc_rk <= 0.70) & ((tech["max_ret20_in_25d"][:i_end] >= 0.40) | (tech["max_zt20_in_25d"][:i_end] >= 3)) & (tech["days_since_hi20"][:i_end] >= 2) & (tech["days_since_hi20"][:i_end] <= 12) & (tech["dd_20"][:i_end] <= -0.06) & (tech["dd_20"][:i_end] >= -0.28) & (tech["dist_ma20"][:i_end] >= -0.03) & ((tech["ret1"][:i_end] >= 0.03) | (tech["amt_vs_pk20"][:i_end] <= 0.45))
    ex_b = ["FIX_5D", "FIX_10D", "FIX_15D", "MA5_BRK", "MA10_BRK", "THICK_20_10_H20", "WAVE_MA10_H25"]
    df_b = _extract_and_eval(px, pit, m_b, i_end, ex_b)
    print(f"\n=== TRACK B BROAD POOL (N={len(df_b):,}, IS={(df_b['win']=='IS').sum():,}, VAL={(df_b['win']=='VAL').sum():,}) ===")
    for em in ex_b:
        for w in ("IS", "VAL"):
            s = df_b[df_b["win"] == w]
            dm = s.groupby("buy_date")[f"r80_{em}"].mean()
            print(f"  Exit {em:16s} {w}: day_mean={dm.mean():+.2f}% row_mean={s[f'r80_{em}'].mean():+.2f}% wr={(s[f'r80_{em}']>0).mean()*100:.1f}%")
    _summarize_buckets(df_b, "Track B ret1 mode", "ret1", [("dip <=0%", df_b["ret1"]<=0.0), ("mild 0..3%", (df_b["ret1"]>0)&(df_b["ret1"]<0.03)), ("rebound 3..8%", (df_b["ret1"]>=0.03)&(df_b["ret1"]<0.08)), ("zt >=8%", df_b["ret1"]>=0.08)], "r80_MA10_BRK")
    _summarize_buckets(df_b, "Track B amt_vs_pk20", "avpk", [("<=0.30", df_b["amt_vs_pk20"]<=0.30), ("0.30-0.55", (df_b["amt_vs_pk20"]>0.30)&(df_b["amt_vs_pk20"]<=0.55)), (">0.55", df_b["amt_vs_pk20"]>0.55)], "r80_MA10_BRK")
    _summarize_buckets(df_b, "Track B gap", "gap", [("<-2%", df_b["gap"]<-2), ("-2..3%", (df_b["gap"]>=-2)&(df_b["gap"]<=3)), (">3%", df_b["gap"]>3)], "r80_MA10_BRK")

    # TRACK C SCAN (Small-cap vacuum trend breakout)
    m_c = safe & (ld >= 60) & buy_t1 & (rfm <= 35.0) & (fc_rk <= 0.70) & (tech["brk_120d"][:i_end] >= 0.94) & (tech["ma20_gt_ma60"][:i_end] == 1) & (tech["amt_vs_ma20"][:i_end] >= 1.4) & (tech["ret1"][:i_end] >= 0.04)
    ex_c = ["FIX_10D", "FIX_15D", "MA5_BRK", "MA10_BRK", "THICK_20_10_H20", "L41_E0_15D"]
    df_c = _extract_and_eval(px, pit, m_c, i_end, ex_c)
    print(f"\n=== TRACK C BROAD POOL (N={len(df_c):,}, IS={(df_c['win']=='IS').sum():,}, VAL={(df_c['win']=='VAL').sum():,}) ===")
    for em in ex_c:
        for w in ("IS", "VAL"):
            s = df_c[df_c["win"] == w]
            dm = s.groupby("buy_date")[f"r80_{em}"].mean()
            print(f"  Exit {em:16s} {w}: day_mean={dm.mean():+.2f}% row_mean={s[f'r80_{em}'].mean():+.2f}% wr={(s[f'r80_{em}']>0).mean()*100:.1f}%")
    _summarize_buckets(df_c, "Track C board", "is_20cm", [("10cm", df_c["is_20cm"]==0), ("20cm", df_c["is_20cm"]==1)], "r80_THICK_20_10_H20")
    _summarize_buckets(df_c, "Track C vol spike", "prev_avm20", [("1stDay(prev<1.5)", df_c["prev_avm20"]<1.5), ("Sust(prev>=1.5)", df_c["prev_avm20"]>=1.5)], "r80_THICK_20_10_H20")
    _summarize_buckets(df_c, "Track C sw2_t4_pct", "sw2_t4_pct", [("<0.5", df_c["sw2_t4_pct"]<0.5), ("0.5-0.8", (df_c["sw2_t4_pct"]>=0.5)&(df_c["sw2_t4_pct"]<0.8)), (">=0.8", df_c["sw2_t4_pct"]>=0.8)], "r80_THICK_20_10_H20")
    _summarize_buckets(df_c, "Track C gap", "gap", [("<-2%", df_c["gap"]<-2), ("-2..4.5%", (df_c["gap"]>=-2)&(df_c["gap"]<=4.5)), (">4.5%", df_c["gap"]>4.5)], "r80_THICK_20_10_H20")
    print(f"\nElapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
