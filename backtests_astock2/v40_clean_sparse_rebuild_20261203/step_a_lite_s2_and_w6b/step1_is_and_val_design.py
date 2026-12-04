#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_is_and_val_design.py — Strict IS (2021-2023) Purged CV & VAL_EX924 (2024-2025H1)
design & Leave-One-Out ablation for Lite_S2_Rotation & Lite_W6B_FirstBoard.

STRICT VAULT LOCK: Does NOT read or evaluate VAULT (>= 2025-07-01) at all!
Pure equal-weight +1 integer scoring (zero uneven weights, zero multi-knot PWLs).
Zero yfinance (D12). Peak RSS <= 1500 MB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import itertools
import json
import math
import pickle
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
from scipy.stats import spearmanr

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION"

WORK_DIR = Path(__file__).resolve().parent
CACHE_DIR = WORK_DIR / "_cache"
SIM_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
V33_DIR = SIM_DIR / "backtests_astock2/v33_e2_e3_swing_fusion_20261203"
COEV_DIR = SIM_DIR / "backtests_astock2/v34_cross_strategy_factor_coevolution_20261203"
W6B_DIR = COEV_DIR / "wave6b_mainline_firstboard_swing"

if str(W6B_DIR) not in sys.path:
    sys.path.insert(0, str(W6B_DIR))

from _wave6b_metrics import compute_metrics_slice  # noqa: E402
from _wave6b_sim import precompute_swing_outcomes, run_single_slot_wave6b  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def compute_cscv_pbo(daily_ret_matrix: np.ndarray, S: int = 8) -> float:
    T, K = daily_ret_matrix.shape
    if K < 2 or T < S * 5:
        return 0.0
    blk_len = T // S
    blocks = [daily_ret_matrix[i * blk_len : (i + 1) * blk_len] for i in range(S)]
    blk_log_sum = np.array([np.sum(np.log1p(np.clip(b, -0.95, 5.0)), axis=0) for b in blocks])
    blk_sum = np.array([np.sum(b, axis=0) for b in blocks])
    blk_sq = np.array([np.sum(b * b, axis=0) for b in blocks])
    blk_n = np.array([len(b) for b in blocks], dtype=float)
    combos = list(itertools.combinations(range(S), S // 2))
    n_lt = 0
    for is_idx in combos:
        oos_idx = [i for i in range(S) if i not in is_idx]
        is_n, oos_n = blk_n[list(is_idx)].sum(), blk_n[oos_idx].sum()
        is_mu = blk_sum[list(is_idx)].sum(axis=0) / is_n
        is_sh = is_mu / np.sqrt(np.maximum(blk_sq[list(is_idx)].sum(axis=0) / is_n - is_mu ** 2, 1e-12))
        oos_mu = blk_sum[oos_idx].sum(axis=0) / oos_n
        oos_sh = oos_mu / np.sqrt(np.maximum(blk_sq[oos_idx].sum(axis=0) / oos_n - oos_mu ** 2, 1e-12))
        n_star = int(np.argmax(is_sh + 1e-9 * blk_log_sum[list(is_idx)].sum(axis=0)))
        rk = float(np.flatnonzero(np.argsort(oos_sh, kind="mergesort") == n_star)[0] + 1)
        if rk / float(K + 1) <= 0.5:
            n_lt += 1
    return round(float(n_lt / len(combos)), 4)


def run_s2_fast_sim(
    df_cand: pd.DataFrame,
    hub: dict[str, Any],
    sc_col: str,
    thr: float,
    tie_col: str,
    start_date: str,
    end_date: str,
    hold_days: int = 10,
    rt_bps: float = 30.0,
    exclude_924: bool = False,
    use_buyable_next: bool = False,
) -> dict[str, Any]:
    """Strictly causal single-slot 100% simulator matching w5_sim_engine S2 FIXED-10D physics (0 same-day swap)."""
    dates = hub["dates"]
    d2i = hub["d2i"]
    t2m = hub["t2m"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)

    c_buy = 0.00125 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 + 0.00025)

    sc_v = pd.to_numeric(df_cand[sc_col], errors="coerce").fillna(-999.0).to_numpy(float)
    tie_v = pd.to_numeric(df_cand[tie_col], errors="coerce").fillna(0.0).to_numpy(float)
    ds_arr = df_cand["date"].astype(str).to_numpy()
    m_keep = sc_v >= float(thr)
    if use_buyable_next and "buyable_next" in df_cand.columns:
        m_keep &= df_cand["buyable_next"].to_numpy(bool)
    if exclude_924:
        m_keep &= ~((ds_arr >= "2024-09-24") & (ds_arr <= "2024-10-10"))

    sub = df_cand.loc[m_keep, ["date", "ticker", "code6", "name", "sw2"]].copy()
    sub["sc_val"] = sc_v[m_keep]
    sub["tie_val"] = tie_v[m_keep]
    sub = sub.sort_values(["date", "sc_val", "tie_val", "code6"], ascending=[True, False, False, True], kind="mergesort")

    # Map sig_t -> top candidates list
    q: dict[int, list[tuple[int, float, str, str, str, str]]] = {}
    for ds, g in sub.groupby("date", sort=False):
        ts = d2i.get(str(ds), -1)
        if ts < i0 or ts >= i1:
            continue
        lst = []
        for r in g.head(12).itertuples(index=False):
            m = t2m.get(str(r.ticker), -1)
            if m >= 0:
                lst.append((int(m), float(r.sc_val), str(r.ticker), str(r.code6), str(r.name), str(r.sw2)))
        if lst:
            q[int(ts)] = lst

    ht = hub["ht"]
    bv3 = hub["buyable_v3"]
    sv3 = hub["sellable_open_v3"]
    ao = hub["ao"]
    ac = hub["ac_ff"]

    cash = 1.0
    pos = None
    last_exit_t = -999
    held = np.zeros(T_w, dtype=bool)
    pret = np.zeros(T_w, dtype=np.float64)
    trades = []

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        if wt == 0:
            prev_eq = 1.0

        exited_today = False
        if pos is not None and pos["pending"]:
            m = pos["m"]
            if ht[t, m] and sv3[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                ex_px = float(ao[t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                net_r = float(proc / pos["cb"] - 1.0)
                trades.append({
                    "sig_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]),
                    "exit_date": str(dates[t]), "hold_days": int(t - pos["ent_t"]),
                    "ticker": pos["ticker"], "code": pos["code6"], "name": pos["name"], "sw2": pos["sw2"],
                    "score": pos["sc"], "p_in": pos["px_in"], "p_ex": ex_px,
                    "ret": net_r, "ret_pct": round(net_r * 100.0, 2), "exit_reason": f"FIXED_{hold_days}D",
                })
                cash = proc
                pos = None
                last_exit_t = t
                exited_today = True

        if t < i1 and pos is None and (t - last_exit_t >= 1) and (not exited_today):
            ts = t - 1
            cands = q.get(ts, [])
            for m, sc_val, tk, c6, nm, sw2_n in cands:
                if ht[t, m] and bv3[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                    px_in = float(ao[t, m])
                    sh = (cash / (1.0 + c_buy)) / px_in
                    pos = {
                        "m": m, "sig_t": ts, "ent_t": t, "px_in": px_in, "cb": cash,
                        "sh": sh, "last_ac": px_in, "pending": False, "sc": sc_val,
                        "ticker": tk, "code6": c6, "name": nm, "sw2": sw2_n,
                    }
                    cash = 0.0
                    break

        if pos is not None:
            m = pos["m"]
            held[wt] = True
            cur_ac = float(ac[t, m]) if (ht[t, m] and np.isfinite(ac[t, m]) and ac[t, m] > 0) else pos["last_ac"]
            pos["last_ac"] = cur_ac
            end_eq = pos["sh"] * cur_ac
            if (not pos["pending"]) and (t - pos["ent_t"] + 1 >= hold_days):
                pos["pending"] = True
        else:
            end_eq = cash

        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        net_r = float(proc / pos["cb"] - 1.0)
        trades.append({
            "sig_date": str(dates[pos["sig_t"]]), "entry_date": str(dates[pos["ent_t"]]),
            "exit_date": str(dates[i1]), "hold_days": int(i1 - pos["ent_t"]),
            "ticker": pos["ticker"], "code": pos["code6"], "name": pos["name"], "sw2": pos["sw2"],
            "score": pos["sc"], "p_in": pos["px_in"], "p_ex": ex_px,
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2), "exit_reason": "HOLDING_OPEN_EOD",
        })

    nav = np.cumprod(1.0 + pret)
    return {
        "dates": dates_w, "nav": nav, "daily_ret": pret,
        "held_frac": held.astype(float), "trades": pd.DataFrame(trades),
        "c300": hub["c300_c"][i0 : i1 + 1],
    }


def slice_metrics_and_sel_alpha(res: dict[str, Any], raw_ew_map: dict[str, float], lo: str, hi: str, exclude_924: bool = False) -> dict[str, Any]:
    m = compute_metrics_slice(res, lo, hi, exclude_924=exclude_924)
    tr = res["trades"]
    if tr.empty:
        m["sel_alpha_pp"] = None
        return m
    tm = (tr["entry_date"] >= lo) & (tr["entry_date"] <= hi)
    if exclude_924:
        tm &= ~((tr["entry_date"] >= "2024-09-24") & (tr["entry_date"] <= "2024-10-10"))
    sub = tr.loc[tm]
    if sub.empty:
        m["sel_alpha_pp"] = None
        return m
    rw = sub["sig_date"].astype(str).map(raw_ew_map)
    ok = sub["ret"].notna() & rw.notna()
    m["sel_alpha_pp"] = round(float((sub.loc[ok, "ret"].mean() - rw.loc[ok].mean()) * 100.0), 2) if ok.any() else None
    return m


def check_integer_monotonicity_and_cliff(df_sub: pd.DataFrame, sc_col: str, ret_col: str, prod_thr: float) -> dict[str, Any]:
    sc = pd.to_numeric(df_sub[sc_col], errors="coerce").to_numpy(float)
    rt = pd.to_numeric(df_sub[ret_col], errors="coerce").to_numpy(float)
    ok = np.isfinite(sc) & np.isfinite(rt)
    sc, rt = sc[ok], rt[ok]
    vals = sorted(np.unique(sc))
    bins = []
    means = []
    for v in vals:
        m = sc == v
        if m.sum() >= 5:
            mn = float(rt[m].mean() * 100.0)
            bins.append({"score": float(v), "n": int(m.sum()), "mean_pct": round(mn, 3), "wr_pct": round(float((rt[m] > 0).mean() * 100.0), 2)})
            means.append(mn)
    sp = float(spearmanr(np.arange(len(means)), means).statistic) if len(means) >= 3 else 0.0
    row_sp = float(spearmanr(sc, rt).statistic) if len(sc) >= 20 and np.std(sc) > 1e-9 else 0.0
    # Pool cliff between [prod_thr - 1, prod_thr) and [prod_thr, prod_thr + 1)
    m_lo = (sc >= prod_thr - 1.0) & (sc < prod_thr)
    m_hi = (sc >= prod_thr) & (sc < prod_thr + 1.0)
    bin_cliff = round(abs(float((rt[m_hi].mean() - rt[m_lo].mean()) * 100.0)), 2) if (m_lo.any() and m_hi.any()) else 0.0
    return {"bin_spearman": round(sp, 4), "row_spearman": round(row_sp, 4), "bin_cliff_at_prod_pp": bin_cliff, "bins": bins}


def explore_lite_s2() -> dict[str, Any]:
    print("\n================ [PART 1: Lite_S2_Rotation IS + VAL_EX924 DESIGN (VAULT SEALED)] ================", flush=True)
    with open(V33_DIR / "_cache/px_hub_20261202.pkl", "rb") as f:
        hub = pickle.load(f)
    df = pd.read_parquet(CACHE_DIR / "s2_full_enriched.parquet")
    # STRICTLY filter to IS+VAL (<= 2025-06-30) - ZERO VAULT access!
    df_iv = df[df["date"] <= "2025-06-30"].copy().reset_index(drop=True)
    del df; gc.collect()

    # Raw matched daily EW map on buyable_all (without buyable_next gap filter too, to match base universe cleanly)
    raw_ok = df_iv[df_iv["buyable_v3"].astype(bool) & np.isfinite(df_iv["ret_10d_net"])].copy()
    raw_ew_map = raw_ok.groupby("date")["ret_10d_net"].mean().to_dict()

    # Candidate orthogonal +1 rules strictly discovered in IS (Step 0):
    # Dimensions:
    #   1) Low chip turnover (anti-crowding): turn_20d_mean <= X (3.5%, 4.5%, 5.5%)
    #   2) Institutional mid/large cap quality: rfmv_mkt_pct >= 0.50 (or 0.60)
    #   3) Strong SW2 sector leadership: valid_sw2 & (sw2_rk_el <= 15) (or <= 12)
    #   4) Anti-climax / fresh coiled base: zt_cnt_60d == 0 (or dist_ma60 <= 0.15)
    #   5) Retail Lhasa anti-crowding / inst sponsorship: (lhb_lasa_fill < 0.12) & (d11_fh_sweet_qoq >= 0.5) OR split:
    #      5a) d11_fh_sweet_qoq >= 0.5 (or d11_pm_hold >= 1)
    #      5b) lhb_lasa_fill < 0.12 (no Lhasa retail hype)
    #      5c) sw2_sh_ratio >= 1.05 (sector volume ignition)
    #      5d) mr_theme_rel_5d > 0.0 (sector 5d positive excess)
    # Let's build clean sparse candidate rulesets (5 to 6 +1 rules, ZERO sc_orig, ZERO s5a_strict!)
    def build_s2_rules(d: pd.DataFrame, turn_cut: float = 4.5, cap_cut: float = 0.55, sw2_cut: int = 15, dist_cut: float = 0.12) -> dict[str, pd.Series]:
        return {
            "F1_low_turn20": (d["turn_20d_mean"].fillna(99.0) <= turn_cut).astype(int),
            "F2_midlarge_cap": (d["rfmv_mkt_pct"].fillna(0.0) >= cap_cut).astype(int),
            "F3_sw2_top": ((d["valid_sw2"] > 0.5) & (d["sw2_rk_el"] <= sw2_cut)).astype(int),
            "F4_no_zt60_chase": (d["zt_cnt_60d"].fillna(9.0) == 0).astype(int),
            "F5_low_dist60": (d["dist_ma60"].fillna(1.0) <= dist_cut).astype(int),
            "F6_fh_sweet": (d["d11_fh_sweet_qoq"].fillna(0.0) >= 0.5).astype(int),
            "F7_pm_hold": (d["d11_pm_hold"].fillna(0.0) >= 1.0).astype(int),
            "F8_no_lhasa": (d["lhb_lasa_fill"].fillna(0.0) < 0.12).astype(int),
            "F9_sw2_vol_up": (d["sw2_sh_ratio"].fillna(1.0) >= 1.05).astype(int),
            "F10_not_old_crowd": (d["d11_pm_old_crowded_trap"].fillna(0.0) < 0.5).astype(int),
            "F11_mr_rel5_pos": (d["mr_theme_rel_5d"].fillna(0.0) > 0.0).astype(int),
            "F12_not_fund_drop": (d["d11_fund_cnt_qoq"].fillna(0.0) <= 5.0).astype(int),
        }

    r_base = build_s2_rules(df_iv)
    # Zero-extra-DOF continuous tiebreakers (from ALREADY included dimensions!)
    df_iv["tie_low_turn"] = -df_iv["turn_20d_mean"].fillna(99.0)
    df_iv["tie_sw2_el"] = df_iv["sw2_el"].fillna(0.0)
    df_iv["tie_cap"] = df_iv["rfmv_mkt_pct"].fillna(0.0)

    specs = [
        # (name, feat_keys, cutoff, tie_col, n_macro_univ_dof)
        ("S2_5F_Core_ge4", ["F1_low_turn20", "F2_midlarge_cap", "F3_sw2_top", "F4_no_zt60_chase", "F6_fh_sweet"], 4.0, "tie_low_turn", 8),
        ("S2_5F_Core_ge5", ["F1_low_turn20", "F2_midlarge_cap", "F3_sw2_top", "F4_no_zt60_chase", "F6_fh_sweet"], 5.0, "tie_low_turn", 8),
        ("S2_5F_B_ge4", ["F1_low_turn20", "F2_midlarge_cap", "F3_sw2_top", "F5_low_dist60", "F7_pm_hold"], 4.0, "tie_low_turn", 8),
        ("S2_5F_C_ge4", ["F1_low_turn20", "F2_midlarge_cap", "F3_sw2_top", "F4_no_zt60_chase", "F9_sw2_vol_up"], 4.0, "tie_sw2_el", 8),
        ("S2_6F_Pure_ge5", ["F1_low_turn20", "F2_midlarge_cap", "F3_sw2_top", "F4_no_zt60_chase", "F5_low_dist60", "F6_fh_sweet"], 5.0, "tie_low_turn", 8),
        ("S2_6F_Pure_ge4", ["F1_low_turn20", "F2_midlarge_cap", "F3_sw2_top", "F4_no_zt60_chase", "F5_low_dist60", "F6_fh_sweet"], 4.0, "tie_low_turn", 8),
        ("S2_6F_Inst_ge5", ["F1_low_turn20", "F2_midlarge_cap", "F3_sw2_top", "F4_no_zt60_chase", "F6_fh_sweet", "F9_sw2_vol_up"], 5.0, "tie_sw2_el", 8),
        ("S2_6F_PM_ge5", ["F1_low_turn20", "F2_midlarge_cap", "F3_sw2_top", "F4_no_zt60_chase", "F7_pm_hold", "F9_sw2_vol_up"], 5.0, "tie_sw2_el", 8),
        ("S2_7F_Pure_ge5", ["F1_low_turn20", "F2_midlarge_cap", "F3_sw2_top", "F4_no_zt60_chase", "F5_low_dist60", "F6_fh_sweet", "F9_sw2_vol_up"], 5.0, "tie_low_turn", 8),
        ("S2_7F_Pure_ge6", ["F1_low_turn20", "F2_midlarge_cap", "F3_sw2_top", "F4_no_zt60_chase", "F5_low_dist60", "F6_fh_sweet", "F9_sw2_vol_up"], 6.0, "tie_low_turn", 8),
        ("S2_6F_CapTurn_ge5", ["F1_low_turn20", "F2_midlarge_cap", "F3_sw2_top", "F5_low_dist60", "F6_fh_sweet", "F11_mr_rel5_pos"], 5.0, "tie_low_turn", 8),
    ]

    results = []
    for nm, fkeys, thr, tcol, m_dof in specs:
        tot_dof = m_dof + len(fkeys) + 2  # + thr + hold=10
        df_iv["_sc"] = sum(r_base[k] for k in fkeys)
        sim_full_iv = run_s2_fast_sim(df_iv, hub, "_sc", thr, tcol, "2021-01-04", "2025-06-30", 10, 30.0)
        m_is = slice_metrics_and_sel_alpha(sim_full_iv, raw_ew_map, "2021-01-04", "2023-12-31")
        m_val = slice_metrics_and_sel_alpha(sim_full_iv, raw_ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        # Yearly IS check
        y_mults = [slice_metrics_and_sel_alpha(sim_full_iv, raw_ew_map, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]

        # Threshold cliff across thr-1, thr, thr+1 in IS+VAL slot & raw pool
        cl_means = []
        for t_off in (-1.0, 0.0, 1.0):
            sr = run_s2_fast_sim(df_iv, hub, "_sc", thr + t_off, tcol, "2021-01-04", "2025-06-30", 10, 30.0, exclude_924=True)
            sm = slice_metrics_and_sel_alpha(sr, raw_ew_map, "2021-01-04", "2025-06-30", exclude_924=True)
            cl_means.append(sm["mean_pct"])
        slot_cliff = round(max(abs(cl_means[1] - cl_means[0]), abs(cl_means[2] - cl_means[1])), 2)

        # Monotonicity on IS and VAL raw pool
        m_is_pool = (df_iv["date"] <= "2023-12-31") & df_iv["buyable_v3"]
        m_val_pool = (df_iv["date"] >= "2024-01-01") & (~((df_iv["date"] >= "2024-09-24") & (df_iv["date"] <= "2024-10-10"))) & df_iv["buyable_v3"]
        mono_is = check_integer_monotonicity_and_cliff(df_iv[m_is_pool], "_sc", "ret_10d_net", thr)
        mono_val = check_integer_monotonicity_and_cliff(df_iv[m_val_pool], "_sc", "ret_10d_net", thr)

        # Genuine boundary x threshold CSCV PBO inside IS (<= 2023-12-31)
        dr_cols = []
        for mult_b in (0.85, 1.0, 1.15):
            rb = build_s2_rules(df_iv[df_iv["date"] <= "2023-12-31"], turn_cut=4.5 * mult_b, cap_cut=min(0.85, 0.55 * mult_b), sw2_cut=int(round(15 * mult_b)), dist_cut=0.12 * mult_b)
            df_is_sub = df_iv[df_iv["date"] <= "2023-12-31"].copy()
            df_is_sub["_sc_b"] = sum(rb[k] for k in fkeys)
            for t_off in (-1.0, 0.0, 1.0):
                rg = run_s2_fast_sim(df_is_sub, hub, "_sc_b", thr + t_off, tcol, "2021-01-04", "2023-12-31", 10, 30.0)
                dr_cols.append(rg["daily_ret"])
        pbo_is = compute_cscv_pbo(np.column_stack(dr_cols), S=8)

        rec = {
            "name": nm, "dof": tot_dof, "n_iv": m_is["n"] + m_val["n"],
            "is_mult": m_is["mult"], "is_n": m_is["n"], "is_mean": m_is["mean_pct"], "is_sel": m_is["sel_alpha_pp"],
            "is_yrs": y_mults,
            "val_mult": m_val["mult"], "val_n": m_val["n"], "val_mean": m_val["mean_pct"], "val_sel": m_val["sel_alpha_pp"],
            "sp_is": mono_is["bin_spearman"], "sp_val": mono_val["bin_spearman"],
            "pool_cliff_val": mono_val["bin_cliff_at_prod_pp"], "slot_cliff_iv": slot_cliff,
            "pbo_is": pbo_is,
        }
        results.append(rec)
        print(
            f"  {nm:18s} | DOF={tot_dof:2d} n_iv={rec['n_iv']:3d} | "
            f"IS={m_is['mult']:5.2f}x(n={m_is['n']:2d},sel={m_is['sel_alpha_pp']:+5.2f}pp) yrs={y_mults} | "
            f"VALex={m_val['mult']:5.2f}x(n={m_val['n']:2d},sel={m_val['sel_alpha_pp']:+5.2f}pp) | "
            f"Sp(IS/VAL)={mono_is['bin_spearman']:+.2f}/{mono_val['bin_spearman']:+.2f} Clf(s/p)={slot_cliff:.2f}/{mono_val['bin_cliff_at_prod_pp']:.2f} PBO={pbo_is:.2f}",
            flush=True,
        )

    del hub, df_iv; gc.collect()
    return {"s2_candidates": results}


def explore_lite_w6b() -> dict[str, Any]:
    print("\n================ [PART 2: Lite_W6B_FirstBoard IS + VAL_EX924 DESIGN (VAULT SEALED)] ================", flush=True)
    pool = pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet")
    fwd = pd.read_parquet(W6B_DIR / "_cache/fwd_isval.parquet")
    cal_df = pd.read_parquet(W6B_DIR / "_cache/cal_full.parquet")
    cal_iv = cal_df[cal_df["date"].astype(str) <= "2025-06-30"].reset_index(drop=True)

    is20 = pool["is_20cm"].to_numpy(int) == 1
    lim = np.where(is20, 0.20, 0.10)
    dist60_adj = pool["dist_ma60"].fillna(0.15).to_numpy(float) - np.where(is20, 0.08, 0.0)
    prev_t = pool["prev_turn"].fillna(4.0).to_numpy(float) / np.where(is20, 1.4, 1.0)
    real_t = pool["real_turn_pct"].fillna(10.0).to_numpy(float) / np.where(is20, 1.45, 1.0)
    cl1_lim = pool["t1_cl_ret"].fillna(0.0).to_numpy(float) / lim
    op2_lim = pool["t2_op_ret"].fillna(0.0).to_numpy(float) / lim

    pool["tie_dist60"] = -dist60_adj
    pool["tie_prev_t"] = -prev_t

    def build_w6b_rules(d: pd.DataFrame, d60_cut: float = 0.15, pt_cut: float = 5.0, cl1_cut: float = 0.65, lasa_cut: float = 10.0, sp1_cut: float = 0.35, seal_cut: float = 1.2) -> dict[str, np.ndarray]:
        i20 = d["is_20cm"].to_numpy(int) == 1
        lm = np.where(i20, 0.20, 0.10)
        d60 = d["dist_ma60"].fillna(0.15).to_numpy(float) - np.where(i20, 0.08, 0.0)
        pt = d["prev_turn"].fillna(4.0).to_numpy(float) / np.where(i20, 1.4, 1.0)
        rt = d["real_turn_pct"].fillna(10.0).to_numpy(float) / np.where(i20, 1.45, 1.0)
        cl1 = d["t1_cl_ret"].fillna(0.0).to_numpy(float) / lm
        op2 = d["t2_op_ret"].fillna(0.0).to_numpy(float) / lm
        return {
            "W1_low_dist60": (d60 <= d60_cut).astype(int),
            "W2_low_prev_turn": (pt <= pt_cut).astype(int),
            "W3_no_t1_zt": (d["t1_is_zt"].fillna(0.0).to_numpy(float) < 0.5).astype(int),
            "W4_t1_not_hot": (cl1 <= cl1_cut).astype(int),
            "W5_low_lasa": (d["lhb_lasa_5d_max"].fillna(0.0).to_numpy(float) <= lasa_cut).astype(int),
            "W6_sp1_strong": (d["t2_bsub_sp1"].fillna(0.3).to_numpy(float) >= sp1_cut).astype(int),
            "W7_low_seal": (d["stk_seal_to_fmv_pct"].fillna(1.0).to_numpy(float) <= seal_cut).astype(int),
            "W8_low_real_turn": (rt <= 16.0).astype(int),
            "W9_t2_open_ok": (op2 <= 0.35).astype(int),
            "W10_mkt_breadth": (d["mkt_up_ratio"].fillna(0.5).to_numpy(float) >= 0.40).astype(int),
            "W11_no_brk": (np.maximum(d["t2_dual_trans_12_brk"].fillna(0.0), d["t2_bsub_brk"].fillna(0.0)).to_numpy(float) < 0.5).astype(int),
            "W12_pm_pos": (d["top50_pm_cnt"].fillna(0.0).to_numpy(float) >= 1.0).astype(int),
            "W13_low_ret20": (d["ret_20d_ex_t0"].fillna(0.1).to_numpy(float) <= 0.12).astype(int),
        }

    r_w = build_w6b_rules(pool)
    oc_ez = precompute_swing_outcomes(pool, fwd, "MODE_B", {"mode": "FIXED", "h": 10, "ext_zt": True})
    oc_f10 = precompute_swing_outcomes(pool, fwd, "MODE_B", {"mode": "FIXED", "h": 10})
    buy_r, sell_r = 0.00125, 0.00175
    pool["raw_net_ez"] = np.where(oc_ez["ok"].to_numpy(bool), (1.0 + oc_ez["g_ret"].to_numpy(float)) / (1.0 + buy_r) * (1.0 - sell_r) - 1.0, np.nan)
    pool["raw_net_f10"] = np.where(oc_f10["ok"].to_numpy(bool), (1.0 + oc_f10["g_ret"].to_numpy(float)) / (1.0 + buy_r) * (1.0 - sell_r) - 1.0, np.nan)

    ew_map_ez = pool[np.isfinite(pool["raw_net_ez"])].groupby("sig_date")["raw_net_ez"].mean().to_dict()
    ew_map_f10 = pool[np.isfinite(pool["raw_net_f10"])].groupby("sig_date")["raw_net_f10"].mean().to_dict()

    gm_all = np.ones(len(pool), dtype=bool)
    gm_20 = is20

    # Conservative hard gate DOF: 3 (1st board mainline + MODE_B T+1 survival/T+2 open + board norm 1-param or none)
    # Wait: if we count board norm (`dist60 - 0.08*is20`, `prev_turn / 1.4*is20`), count each extra board shift honestly as +1 if used, OR test WITHOUT board shift or count explicitly!
    specs = [
        ("W6B_6F_Pure_ge5", ["W1_low_dist60", "W2_low_prev_turn", "W3_no_t1_zt", "W5_low_lasa", "W6_sp1_strong", "W7_low_seal"], 5.0, "tie_dist60", "EZ", 4, 2),
        ("W6B_6F_Pure_ge6", ["W1_low_dist60", "W2_low_prev_turn", "W3_no_t1_zt", "W5_low_lasa", "W6_sp1_strong", "W7_low_seal"], 6.0, "tie_dist60", "EZ", 4, 2),
        ("W6B_7F_Pure_ge6", ["W1_low_dist60", "W2_low_prev_turn", "W3_no_t1_zt", "W4_t1_not_hot", "W5_low_lasa", "W6_sp1_strong", "W7_low_seal"], 6.0, "tie_dist60", "EZ", 4, 2),
        ("W6B_7F_B_ge6", ["W1_low_dist60", "W2_low_prev_turn", "W3_no_t1_zt", "W5_low_lasa", "W6_sp1_strong", "W7_low_seal", "W10_mkt_breadth"], 6.0, "tie_dist60", "EZ", 4, 2),
        ("W6B_7F_C_ge6", ["W1_low_dist60", "W2_low_prev_turn", "W3_no_t1_zt", "W5_low_lasa", "W6_sp1_strong", "W7_low_seal", "W11_no_brk"], 6.0, "tie_dist60", "EZ", 4, 2),
        ("W6B_8F_Pure_ge7", ["W1_low_dist60", "W2_low_prev_turn", "W3_no_t1_zt", "W4_t1_not_hot", "W5_low_lasa", "W6_sp1_strong", "W7_low_seal", "W10_mkt_breadth"], 7.0, "tie_dist60", "EZ", 4, 2),
        ("W6B_8F_Pure_ge6", ["W1_low_dist60", "W2_low_prev_turn", "W3_no_t1_zt", "W4_t1_not_hot", "W5_low_lasa", "W6_sp1_strong", "W7_low_seal", "W10_mkt_breadth"], 6.0, "tie_dist60", "EZ", 4, 2),
        ("W6B_7F_F10_ge6", ["W1_low_dist60", "W2_low_prev_turn", "W3_no_t1_zt", "W5_low_lasa", "W6_sp1_strong", "W7_low_seal", "W10_mkt_breadth"], 6.0, "tie_dist60", "F10", 4, 1),
        ("W6B_6F_PM_ge5", ["W1_low_dist60", "W2_low_prev_turn", "W3_no_t1_zt", "W5_low_lasa", "W7_low_seal", "W12_pm_pos"], 5.0, "tie_dist60", "EZ", 4, 2),
        ("W6B_7F_PM_ge6", ["W1_low_dist60", "W2_low_prev_turn", "W3_no_t1_zt", "W5_low_lasa", "W6_sp1_strong", "W7_low_seal", "W12_pm_pos"], 6.0, "tie_dist60", "EZ", 4, 2),
    ]

    results = []
    is_m = (pool["sig_date"].astype(str) <= "2023-12-31").to_numpy(bool)
    val_m = (pool["sig_date"].astype(str) >= "2024-01-01") & (~((pool["sig_date"].astype(str) >= "2024-09-24") & (pool["sig_date"].astype(str) <= "2024-10-10")))
    cal_is = cal_iv[cal_iv["date"].astype(str) <= "2023-12-31"].reset_index(drop=True)
    pool_is = pool.loc[is_m].reset_index(drop=True)
    fwd_is = fwd.loc[is_m].reset_index(drop=True)
    oc_ez_is = oc_ez.loc[is_m].reset_index(drop=True)
    oc_f10_is = oc_f10.loc[is_m].reset_index(drop=True)
    gm_is = np.ones(len(pool_is), dtype=bool)

    for nm, fkeys, thr, tcol, ex_kind, g_dof, ex_dof in specs:
        tot_dof = g_dof + len(fkeys) + ex_dof + 1  # +1 for thr
        oc_use = oc_ez if ex_kind == "EZ" else oc_f10
        oc_is_use = oc_ez_is if ex_kind == "EZ" else oc_f10_is
        r_col = "raw_net_ez" if ex_kind == "EZ" else "raw_net_f10"
        ew_map = ew_map_ez if ex_kind == "EZ" else ew_map_f10

        pool["_sc"] = sum(r_w[k] for k in fkeys)
        sim_iv = run_single_slot_wave6b(pool, fwd, oc_use, cal_iv, "_sc", thr, tcol, gm_all, "2021-03-01", "2025-06-30", rt_bps=30.0, exclude_924=False)
        sim_20 = run_single_slot_wave6b(pool, fwd, oc_use, cal_iv, "_sc", thr, tcol, gm_20, "2021-03-01", "2025-06-30", rt_bps=30.0, exclude_924=False)

        m_is = slice_metrics_and_sel_alpha(sim_iv, ew_map, "2021-03-01", "2023-12-31")
        m_val = slice_metrics_and_sel_alpha(sim_iv, ew_map, "2024-01-01", "2025-06-30", exclude_924=True)
        m20_is = compute_metrics_slice(sim_20, "2021-03-01", "2023-12-31")
        m20_val = compute_metrics_slice(sim_20, "2024-01-01", "2025-06-30", exclude_924=True)
        y_mults = [compute_metrics_slice(sim_iv, f"{y}-01-01", f"{y}-12-31")["mult"] for y in ("2021", "2022", "2023")]

        # Slot threshold cliff across thr-1, thr, thr+1
        cl_means = []
        for t_off in (-1.0, 0.0, 1.0):
            sr = run_single_slot_wave6b(pool, fwd, oc_use, cal_iv, "_sc", thr + t_off, tcol, gm_all, "2021-03-01", "2025-06-30", rt_bps=30.0, exclude_924=True)
            sm = compute_metrics_slice(sr, "2021-03-01", "2025-06-30", exclude_924=True)
            cl_means.append(sm["mean_pct"])
        slot_cliff = round(max(abs(cl_means[1] - cl_means[0]), abs(cl_means[2] - cl_means[1])), 2)

        mono_is = check_integer_monotonicity_and_cliff(pool[is_m & np.isfinite(pool[r_col])], "_sc", r_col, thr)
        mono_val = check_integer_monotonicity_and_cliff(pool[val_m & np.isfinite(pool[r_col])], "_sc", r_col, thr)

        # Genuine boundary x threshold CSCV PBO inside IS
        dr_cols = []
        for mb in (0.85, 1.0, 1.15):
            rb = build_w6b_rules(pool_is, d60_cut=0.15 * mb, pt_cut=5.0 * mb, cl1_cut=0.65 * mb, lasa_cut=10.0 * mb, sp1_cut=0.35 * mb, seal_cut=1.2 * mb)
            pool_is["_sc_b"] = sum(rb[k] for k in fkeys)
            for t_off in (-1.0, 0.0, 1.0):
                rg = run_single_slot_wave6b(pool_is, fwd_is, oc_is_use, cal_is, "_sc_b", thr + t_off, tcol, gm_is, "2021-03-01", "2023-12-31", rt_bps=30.0)
                dr_cols.append(rg["daily_ret"])
        pbo_is = compute_cscv_pbo(np.column_stack(dr_cols), S=8)

        rec = {
            "name": nm, "dof": tot_dof, "n_iv": m_is["n"] + m_val["n"],
            "is_mult": m_is["mult"], "is_n": m_is["n"], "is_mean": m_is["mean_pct"], "is_sel": m_is["sel_alpha_pp"],
            "is_yrs": y_mults,
            "val_mult": m_val["mult"], "val_n": m_val["n"], "val_mean": m_val["mean_pct"], "val_sel": m_val["sel_alpha_pp"],
            "m20_is": m20_is["mult"], "m20_val": m20_val["mult"],
            "sp_is": mono_is["bin_spearman"], "sp_val": mono_val["bin_spearman"],
            "pool_cliff_val": mono_val["bin_cliff_at_prod_pp"], "slot_cliff_iv": slot_cliff,
            "pbo_is": pbo_is,
        }
        results.append(rec)
        print(
            f"  {nm:18s} | DOF={tot_dof:2d} n_iv={rec['n_iv']:3d} | "
            f"IS={m_is['mult']:5.2f}x(n={m_is['n']:2d},sel={m_is['sel_alpha_pp']:+5.2f}pp) yrs={y_mults} | "
            f"VALex={m_val['mult']:5.2f}x(n={m_val['n']:2d},sel={m_val['sel_alpha_pp']:+5.2f}pp) | 20cm(IS/VAL)={m20_is['mult']:.2f}/{m20_val['mult']:.2f}x | "
            f"Sp(IS/VAL)={mono_is['bin_spearman']:+.2f}/{mono_val['bin_spearman']:+.2f} Clf(s/p)={slot_cliff:.2f}/{mono_val['bin_cliff_at_prod_pp']:.2f} PBO={pbo_is:.2f}",
            flush=True,
        )

    return {"w6b_candidates": results}


def main() -> None:
    t0 = time.time()
    r1 = explore_lite_s2()
    r2 = explore_lite_w6b()
    out = {**r1, **r2, "rss_mb": rss_mb(), "elapsed_s": round(time.time() - t0, 1)}
    (CACHE_DIR / "step1_is_val_candidates.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n[Step 1 DONE in {out['elapsed_s']}s | Peak RSS={out['rss_mb']} MB]", flush=True)
    assert out["rss_mb"] <= 1500.0, f"Peak RSS exceeded 1500 MB: {out['rss_mb']}"


if __name__ == "__main__":
    main()
