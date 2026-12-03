#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_stage3_deep_is_probe.py — STRICTLY IS (2021-2023) Deep Probe:
1. Check fixed-horizon 1d/3d/5d/10d/15d returns + Grace Swing Exits (fixing Day-1 MA5/MA10 premature exit!).
2. Check 10cm vs 20cm, B1..B5, Monster Tiers, and Deciles/Sweet-spots of top structural, LHB, and Heat factors.
3. Check whether V1's `股票交易风险提示` veto blocked good monsters vs bad ones in IS.
4. Inspect top Wave-2 +30%+ winners vs -20% losers in IS to find the true physical mechanism!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _data_hub import CACHE_DIR, load_hub
from _wave2_exits import _defer_close, build_sell_helpers, eval_d15_v2

IS_PERIOD = {"IS_21_23": ("2021-01-01", "2023-12-31", None)}


def sim_extra_exits(sh: dict[str, Any], df_sub: pd.DataFrame, is_eod: bool = True) -> pd.DataFrame:
    T = sh["T"]
    ht, ac, ah, al, ma5, ma10, ma20, is_zt, sc = (
        sh["ht"], sh["ac"], sh["ah"], sh["al"], sh["ma5"], sh["ma10"], sh["ma20"], sh["is_zt"], sh["sellable_close"]
    )
    out = df_sub.copy()
    ex_names = ["X_T3", "X_T5", "X_T10", "X_T15", "X_MA10_G3", "X_MA20_TR", "X_ASYM_V2"]
    res_ret = {k: np.full(len(out), np.nan, dtype=np.float64) for k in ex_names}
    res_ex = {k: np.full(len(out), -1, dtype=np.int32) for k in ex_names}

    for idx, r in enumerate(out.itertuples(index=False)):
        sig_ti = int(r.ti)
        buy_ti = sig_ti if is_eod else int(r.t1)
        j = int(r.j)
        p_in = float(ac[sig_ti, j]) if is_eod else float(sh["ao"][buy_ti, j])
        if not (np.isfinite(p_in) and p_in > 0) or buy_ti + 1 >= T:
            continue

        # Fixed horizons 3, 5, 10, 15 (defer if locked DT or suspended)
        for h_n, h_k in ((3, "X_T3"), (5, "X_T5"), (10, "X_T10"), (15, "X_T15")):
            ex_i, ex_p = _defer_close(sh, min(buy_ti + h_n, T - 1), j, T)
            res_ex[h_k][idx] = ex_i
            res_ret[h_k][idx] = ex_p / p_in - 1.0

        # X_MA10_G3: first 3 days only hard stop (-8%), then close < MA10 (or tight MA5 / -10% peak DD after +25%), ride ZT
        max_tr = min(buy_ti + 20, T - 1)
        pk_c = p_in
        tight = False
        ex_i, ex_p = -1, np.nan
        for tr in range(buy_ti + 1, max_tr + 1):
            if not ht[tr, j]:
                continue
            cv = float(ac[tr, j])
            hv = float(ah[tr, j]) if np.isfinite(ah[tr, j]) else cv
            pk_c = max(pk_c, cv)
            if (hv / p_in - 1.0 >= 0.25) or (pk_c / p_in - 1.0 >= 0.25):
                tight = True
            if is_zt[tr, j] and tr < T - 1:
                continue
            d_h = tr - buy_ti
            trig = False
            if cv <= p_in * 0.91:
                trig = True
            elif d_h >= 3:
                m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
                m10v = float(ma10[tr, j]) if np.isfinite(ma10[tr, j]) else cv
                if tight and ((cv < m5v) or (cv <= pk_c * 0.90)):
                    trig = True
                elif (not tight) and (cv < m10v):
                    trig = True
            if trig or tr == max_tr:
                if sc[tr, j]:
                    ex_i, ex_p = tr, cv
                else:
                    ex_i, ex_p = _defer_close(sh, tr + 1, j, T)
                break
        if ex_i >= 0:
            res_ex["X_MA10_G3"][idx] = ex_i
            res_ret["X_MA10_G3"][idx] = ex_p / p_in - 1.0

        # X_MA20_TR: hard stop -10%, after day 3 trail MA20 (or tight MA5 / -10% peak DD after +25%), ride ZT
        pk_c = p_in
        tight = False
        ex_i, ex_p = -1, np.nan
        for tr in range(buy_ti + 1, max_tr + 1):
            if not ht[tr, j]:
                continue
            cv = float(ac[tr, j])
            hv = float(ah[tr, j]) if np.isfinite(ah[tr, j]) else cv
            pk_c = max(pk_c, cv)
            if (hv / p_in - 1.0 >= 0.25) or (pk_c / p_in - 1.0 >= 0.25):
                tight = True
            if is_zt[tr, j] and tr < T - 1:
                continue
            d_h = tr - buy_ti
            trig = False
            if cv <= p_in * 0.88:
                trig = True
            elif d_h >= 3:
                m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
                m20v = float(ma20[tr, j]) if np.isfinite(ma20[tr, j]) else cv
                if tight and ((cv < m5v) or (cv <= pk_c * 0.90)):
                    trig = True
                elif (not tight) and (cv < m20v):
                    trig = True
            if trig or tr == max_tr:
                if sc[tr, j]:
                    ex_i, ex_p = tr, cv
                else:
                    ex_i, ex_p = _defer_close(sh, tr + 1, j, T)
                break
        if ex_i >= 0:
            res_ex["X_MA20_TR"][idx] = ex_i
            res_ret["X_MA20_TR"][idx] = ex_p / p_in - 1.0

        # X_ASYM_V2: fast cut if -7% or (day 4 not profitable & < MA10); if > MA5 or > +5%, ride MA5 / -10% DD
        pk_c = p_in
        entered_ma5_ride = False
        ex_i, ex_p = -1, np.nan
        for tr in range(buy_ti + 1, max_tr + 1):
            if not ht[tr, j]:
                continue
            cv = float(ac[tr, j])
            pk_c = max(pk_c, cv)
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            m10v = float(ma10[tr, j]) if np.isfinite(ma10[tr, j]) else cv
            if cv >= m5v and cv >= p_in * 1.02:
                entered_ma5_ride = True
            if is_zt[tr, j] and tr < T - 1:
                continue
            d_h = tr - buy_ti
            trig = False
            if cv <= p_in * 0.93:
                trig = True
            elif entered_ma5_ride and ((cv < m5v) or (pk_c / p_in - 1.0 >= 0.20 and cv <= pk_c * 0.90)):
                trig = True
            elif (not entered_ma5_ride) and d_h >= 4 and (cv < p_in or cv < m10v):
                trig = True
            if trig or tr == max_tr:
                if sc[tr, j]:
                    ex_i, ex_p = tr, cv
                else:
                    ex_i, ex_p = _defer_close(sh, tr + 1, j, T)
                break
        if ex_i >= 0:
            res_ex["X_ASYM_V2"][idx] = ex_i
            res_ret["X_ASYM_V2"][idx] = ex_p / p_in - 1.0

    for k in ex_names:
        out[f"ext_{k}_ret"] = res_ret[k]
        out[f"ext_{k}_ex"] = res_ex[k]
    return out


def main() -> None:
    hub = load_hub(use_cache=True)
    d = hub["d"]
    sh = build_sell_helpers(d)
    dates, csi = d["dates"], d["csi300_c"]
    df = pd.read_parquet(CACHE_DIR / "v2_candidates_10y.parquet")
    df_is = df[(df["date"] >= "2021-01-01") & (df["date"] <= "2023-12-31")].copy()
    print(f"=== STRICT IS (2021-2023) DEEP PROBE: n={len(df_is)} ===")

    # 1. Fixed horizons & Grace Exits on ALL EOD & T1O buy points (and split 10cm vs 20cm!)
    bp_defs = [
        ("B1_EOD_all", (df_is["b1_eod"] == 1) & (df_is["veto_eod"] == 0), True, 30),
        ("B1_EOD_10cm", (df_is["b1_eod"] == 1) & (df_is["veto_eod"] == 0) & (df_is["is_20"] == 0), True, 30),
        ("B1_EOD_20cm", (df_is["b1_eod"] == 1) & (df_is["veto_eod"] == 0) & (df_is["is_20"] == 1), True, 30),
        ("B2_EOD_all", (df_is["b2_eod"] == 1) & (df_is["veto_eod"] == 0), True, 30),
        ("B2_EOD_10cm", (df_is["b2_eod"] == 1) & (df_is["veto_eod"] == 0) & (df_is["is_20"] == 0), True, 30),
        ("B4_EOD_all", (df_is["b4_eod"] == 1) & (df_is["veto_eod"] == 0), True, 30),
        ("B5_EOD_all", (df_is["b5_eod"] == 1) & (df_is["veto_eod"] == 0), True, 30),
        ("B3_T1O_div", (df_is["b3_zt_t1"] == 1) & (df_is["veto_t1"] == 0) & (df_is["gap_t1"].between(-0.05, 0.03)), False, 80),
        ("B5_T1O_all", (df_is["b5_t1"] == 1) & (df_is["veto_t1"] == 0), False, 80),
    ]

    # Compute extra exits once for all EOD rows and T1O rows
    eod_mask = (df_is["b1_eod"] == 1) | (df_is["b2_eod"] == 1) | (df_is["b4_eod"] == 1) | (df_is["b5_eod"] == 1)
    df_eod = sim_extra_exits(sh, df_is[eod_mask].copy(), is_eod=True)
    df_eod["buy_ti"] = df_eod["ti"]
    df_eod["rk"] = df_eod["wave_gain"]

    t1o_mask = (df_is["b3_zt_t1"] == 1) | (df_is["b5_t1"] == 1)
    df_t1o = sim_extra_exits(sh, df_is[t1o_mask].copy(), is_eod=False)
    df_t1o["buy_ti"] = df_t1o["t1"]
    df_t1o["rk"] = df_t1o["wave_gain"]

    print("\n--- 1. Fixed Horizon (1d/3d/5d/10d/15d) & Grace Swing Exits in IS (gross mean & net S1) ---")
    for bp_nm, _, is_eod, bps in bp_defs:
        src = df_eod if is_eod else df_t1o
        if bp_nm == "B1_EOD_all": m = (src["b1_eod"] == 1) & (src["veto_eod"] == 0)
        elif bp_nm == "B1_EOD_10cm": m = (src["b1_eod"] == 1) & (src["veto_eod"] == 0) & (src["is_20"] == 0)
        elif bp_nm == "B1_EOD_20cm": m = (src["b1_eod"] == 1) & (src["veto_eod"] == 0) & (src["is_20"] == 1)
        elif bp_nm == "B2_EOD_all": m = (src["b2_eod"] == 1) & (src["veto_eod"] == 0)
        elif bp_nm == "B2_EOD_10cm": m = (src["b2_eod"] == 1) & (src["veto_eod"] == 0) & (src["is_20"] == 0)
        elif bp_nm == "B4_EOD_all": m = (src["b4_eod"] == 1) & (src["veto_eod"] == 0)
        elif bp_nm == "B5_EOD_all": m = (src["b5_eod"] == 1) & (src["veto_eod"] == 0)
        elif bp_nm == "B3_T1O_div": m = (src["b3_zt_t1"] == 1) & (src["veto_t1"] == 0) & (src["gap_t1"].between(-0.05, 0.03))
        else: m = (src["b5_t1"] == 1) & (src["veto_t1"] == 0)
        sub = src[m].copy()
        pfx = "eod" if is_eod else "t1o"
        cols = [(f"{pfx}_X_T1_CLOSE_ret", f"{pfx}_X_T1_CLOSE_ex", "T1"),
                ("ext_X_T3_ret", "ext_X_T3_ex", "T3"),
                ("ext_X_T5_ret", "ext_X_T5_ex", "T5"),
                ("ext_X_T10_ret", "ext_X_T10_ex", "T10"),
                ("ext_X_T15_ret", "ext_X_T15_ex", "T15"),
                ("ext_X_MA10_G3_ret", "ext_X_MA10_G3_ex", "MA10_G3"),
                ("ext_X_MA20_TR_ret", "ext_X_MA20_TR_ex", "MA20_TR"),
                ("ext_X_ASYM_V2_ret", "ext_X_ASYM_V2_ex", "ASYM_V2")]
        parts = []
        for rc, ec, lbl in cols:
            gm = float(sub[rc].mean() * 100)
            wr = float((sub[rc] > 0).mean() * 100)
            ev = eval_d15_v2(sub, rc, ec, "rk", dates, csi, sh, costs_bps=(bps,), periods=IS_PERIOD)["IS_21_23"]
            s1m = ev["costs"][f"{bps}bps"]["s1"]["mult"]
            parts.append(f"{lbl}:g={gm:+.2f}%(wr={wr:.0f}%,s1={s1m:.2f}x)")
        print(f"  {bp_nm:14s} (n={len(sub):5d}): " + " | ".join(parts))

    # 2. Check Deciles / Subsets on B1_EOD_all & B2_EOD_all & B5_EOD_all using X_T5 and X_MA10_G3 and X_ASYM_V2!
    print("\n--- 2. Decile / Bucket Scan in IS (2021-2023) on B1_EOD & B2_EOD (Gross T+5 / MA10_G3 / ASYM_V2) ---")
    for bp_name, sub_bp in [
        ("B1_EOD", df_eod[(df_eod["b1_eod"] == 1) & (df_eod["veto_eod"] == 0)].copy()),
        ("B2_EOD", df_eod[(df_eod["b2_eod"] == 1) & (df_eod["veto_eod"] == 0)].copy()),
        ("B4_EOD", df_eod[(df_eod["b4_eod"] == 1) & (df_eod["veto_eod"] == 0)].copy()),
        ("B5_EOD", df_eod[(df_eod["b5_eod"] == 1) & (df_eod["veto_eod"] == 0)].copy()),
    ]:
        print(f"\n  [{bp_name}, n={len(sub_bp)}]")
        # Test key buckets:
        buckets = [
            ("dist_ma10 <= -0.02", sub_bp["dist_ma10_t"] <= -0.02),
            ("dist_ma10 in [-0.03,0.02]", sub_bp["dist_ma10_t"].between(-0.03, 0.02)),
            ("dist_ma20 <= 0.02", sub_bp["dist_ma20_t"] <= 0.02),
            ("vol_ratio_pk < 0.25", sub_bp["vol_ratio_pk"] < 0.25),
            ("vol_ratio_pk < 0.20", sub_bp["vol_ratio_pk"] < 0.20),
            ("turn_pct < 5%", sub_bp["turn_pct_t"] < 5.0),
            ("turn_pct < 8%", sub_bp["turn_pct_t"] < 8.0),
            ("w_days 2..4", sub_bp["w_days"].between(2, 4)),
            ("w_days 5..9", sub_bp["w_days"].between(5, 9)),
            ("w_days 10..15", sub_bp["w_days"].between(10, 15)),
            ("hr10_t >= 0.40", sub_bp["hr10_t"] >= 0.40),
            ("hr10_t >= 0.60", sub_bp["hr10_t"] >= 0.60),
            ("hr10_t < 0.15", sub_bp["hr10_t"] < 0.15),
            ("retrace_fib 0.35..0.65", sub_bp["retrace_fib"].between(0.35, 0.65)),
            ("retrace_fib > 0.65", sub_bp["retrace_fib"] > 0.65),
            ("amt_t >= 10yi", sub_bp["amt_t_yi"] >= 10.0),
            ("amt_rank_t <= 50", sub_bp["amt_rank_t"] <= 50),
            ("mkt_ew_ret >= 0.5%", sub_bp["mkt_ew_ret_t"] >= 0.005),
            ("mkt_ew_ret <= -1.0%", sub_bp["mkt_ew_ret_t"] <= -0.01),
            ("sw2_ex5 >= 3%", sub_bp["sw2_ex5_t"] >= 0.03),
            ("sw2_zt_3d >= 5", sub_bp["sw2_zt_3d"] >= 5),
            ("fh_inst_lead >= 1.0", sub_bp["fh_inst_lead"] >= 1.0),
            ("fh_lead_minus_ret >= 1.0", sub_bp["fh_lead_minus_ret"] >= 1.0),
            ("lhb_cap_pre > 0", sub_bp["lhb_cap_pre_eod"] > 0),
            ("lhb_org_pre > 0", sub_bp["lhb_org_pre_eod"] > 0),
            ("lhb_fam_cnt > 0", sub_bp["lhb_fam_cnt_eod"] > 0),
            ("lhb_lhasa_max == 0 (when lhb)", (sub_bp["lhb_days_eod"] > 0) & (sub_bp["lhb_lhasa_max_eod"] <= 0.05)),
            ("lhb_lhasa_max >= 0.25", sub_bp["lhb_lhasa_max_eod"] >= 0.25),
            ("m_high_board == 1", sub_bp["m_high_board"] == 1),
            ("m_leader_plate == 1", sub_bp["m_leader_plate"] == 1),
            ("is_20 == 0", sub_bp["is_20"] == 0),
            ("is_20 == 1", sub_bp["is_20"] == 1),
        ]
        for bname, bm in buckets:
            ss = sub_bp[bm]
            if len(ss) < 20:
                continue
            g5 = ss["ext_X_T5_ret"].mean() * 100
            g10 = ss["ext_X_T10_ret"].mean() * 100
            gm10 = ss["ext_X_MA10_G3_ret"].mean() * 100
            ga2 = ss["ext_X_ASYM_V2_ret"].mean() * 100
            wra2 = (ss["ext_X_ASYM_V2_ret"] > 0).mean() * 100
            print(f"    {bname:28s}: n={len(ss):5d} | T5={g5:+.2f}% | T10={g10:+.2f}% | MA10_G3={gm10:+.2f}% | ASYM_V2={ga2:+.2f}% (wr={wra2:.1f}%)")

    # 3. Check veto_eod == 1 vs veto_eod == 0 in IS!
    print("\n--- 3. Veto check in IS ---")
    for bp_c in ["b1_eod", "b2_eod", "b4_eod"]:
        for v in [0, 1]:
            ss = df_eod[(df_eod[bp_c] == 1) & (df_eod["veto_eod"] == v)]
            print(f"  {bp_c} veto={v}: n={len(ss):5d}, T5={ss['ext_X_T5_ret'].mean()*100:+.2f}%, MA10_G3={ss['ext_X_MA10_G3_ret'].mean()*100:+.2f}%")

    # 4. Inspect what multi-factor intersections look like in IS!
    print("\n--- 4. Inspect Big Wave-2 Winners (+25% in 10d) vs Big Losers (-15% in 10d) in IS (B1/B2/B4 union) ---")
    u_eod = df_eod[((df_eod["b1_eod"]==1) | (df_eod["b2_eod"]==1) | (df_eod["b4_eod"]==1)) & (df_eod["veto_eod"]==0)].copy()
    win = u_eod[u_eod["ext_X_T10_ret"] >= 0.25]
    los = u_eod[u_eod["ext_X_T10_ret"] <= -0.15]
    print(f"  Winners (+25% in 10d): n={len(win)} | Losers (-15% in 10d): n={len(los)}")
    for col in ["w_days", "wave_gain", "dist_ma5_t", "dist_ma10_t", "dist_ma20_t", "vol_ratio_pk", "turn_pct_t", "hr10_t", "retrace_fib", "amt_t_yi", "pos60_t", "mkt_ew_ret_t", "sw2_ex5_t", "fh_heat_z60"]:
        print(f"    {col:16s}: win_med={win[col].median():+8.3f} vs los_med={los[col].median():+8.3f}")


if __name__ == "__main__":
    main()
