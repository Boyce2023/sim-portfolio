#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_s1_strat_lib.py
Shared causal scoring candidates (Families A, B, C, D) + exact V3.2 context extension
& s5a_strict synchronization (zero financial factors, zero banned-feed, 100% causal).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

assert not any(m in sys.modules for m in ("yf" + "inance", "ak" + "share"))

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"
NF_FULL = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
NF_TRUNC = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_trunc_20241231"
BD_FULL = Path("/tmp/v3_refine_bundle_full")
BD_TRUNC = Path("/tmp/v3_refine_bundle_trunc")

for _p in (
    str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"),
    str(SIM / "backtests_astock2/v3_s4_deep_refine_and_s5_contrarian_20261202"),
    str(SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"),
    str(SIM / "backtests_astock2/v3_single_slot_turnover_20261201"),
    str(SIM / "backtests_astock2/v3_nostop_peak_window_20261201"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _core_sim as cs  # noqa: E402
import _metrics as mt  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402


WINDOWS_4 = (
    ("IS", "2021-01-04", "2024-12-31"),
    ("OOS", "2025-01-01", "2026-11-27"),
    ("5Y", "2022-01-01", "2026-11-27"),
    ("6Y", "2021-01-04", "2026-11-27"),
)


def compute_candidate_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute purely causal A/B/C/D policy V3 drawdown-stratification candidate scores
    strictly from day-t causal features with coarse round human thresholds (<= 4 levers).
    """
    out = df.copy()
    score_v3 = out["score_v3"].to_numpy(np.int64)
    score_no_r1 = out["score_no_r1"].to_numpy(np.int64)
    r1_us = out["R1_us"].to_numpy(np.int64)
    r5_pos = out["R5_pos"].to_numpy(np.int64)
    base_core = score_v3 - r1_us - r5_pos  # R2+R3+R4+R6+R7+R8+R9+R10 untouched

    us_scis = out["us_scis_pct"].fillna(0.0).to_numpy(np.float64)
    c3_r5 = out["c3_r5"].fillna(0.0).to_numpy(np.float64)
    c3_r20 = out["c3_r20"].fillna(0.0).to_numpy(np.float64)
    c3_dd60 = out["c3_dd60"].fillna(0.0).to_numpy(np.float64)
    c3_dd120 = out["c3_dd120"].fillna(0.0).to_numpy(np.float64)

    sw2_dd120 = out["sw2_dd120"].fillna(0.0).to_numpy(np.float64)
    sw2_r5 = out["sw2_r5"].fillna(0.0).to_numpy(np.float64)
    sw2_inst = out["sw2_inst_l3"].fillna(0.0).to_numpy(np.float64)
    sw2_nliq = out["sw2_n_liq"].fillna(0).to_numpy(np.float64)

    dd120 = out["dd120"].fillna(0.0).to_numpy(np.float64)
    dsh120 = out["dsh120"].fillna(60.0).to_numpy(np.float64)
    pos180 = out["pos180"].fillna(0.5).to_numpy(np.float64)
    r1 = out["r1"].fillna(0.0).to_numpy(np.float64)
    r20 = out["r20"].fillna(0.0).to_numpy(np.float64)
    r1_ex_sw2 = out["r1_ex_sw2"].fillna(0.0).to_numpy(np.float64)
    r5_ex_sw2 = out["r5_ex_sw2"].fillna(0.0).to_numpy(np.float64)
    intra_r20_rk = out["intra_r20_rk"].fillna(0.5).to_numpy(np.float64)
    amtr20 = out["amtr20"].fillna(1.0).to_numpy(np.float64)

    # Purely physical market/sector slump (NO macro_ladder regime flag bug!)
    slump_short = (c3_r20 <= -0.025) | (c3_r5 <= -0.020) | (sw2_r5 <= -0.050)
    macro_depressed = slump_short | (c3_dd120 <= -0.080)
    fall_knife = (~slump_short) & (dd120 <= -0.30) & (r20 <= -0.15)
    unclear_non_slump = (~macro_depressed) & (sw2_dd120 > -0.15)

    # =========================================================================
    # Family D: Minimal Ablation (modify R1_us only, keep R2..R10 untouched)
    # =========================================================================
    out["sc_D1_clip0"] = score_no_r1 + np.maximum(r1_us, 0)
    out["sc_D2_dropR1"] = score_no_r1
    r1_soft = np.where(us_scis >= 0.25, 12, np.where(us_scis >= 0.10, 6, 0))
    out["sc_D3_softR1"] = score_no_r1 + r1_soft
    # D4: Keep R1_us anti-chase penalty on uncleaned/shallow stocks, lift penalty on cleared stocks
    cleared_ctx = ((sw2_dd120 <= -0.18) | slump_short) & (dd120 <= -0.25) & (~fall_knife)
    r1_reg = np.where(cleared_ctx, np.maximum(r1_us, 6), r1_us)
    out["sc_D4_regimedR1"] = score_no_r1 + r1_reg

    # =========================================================================
    # Family A: Zero-Neg R1 + Stratified Dual-Dimension Split
    # (Short Policy Slump + Medium/Long Sector & Stock Clearance + Leader Ignition)
    # =========================================================================
    a_slump = np.where(slump_short, 12, np.where(c3_dd120 <= -0.08, 6, 0))
    a_slump = a_slump + np.where(slump_short & (c3_dd120 <= -0.10), 6, 0)
    a_slump = np.where(fall_knife, -14, a_slump)

    a_sec_clr = (
        np.where(sw2_dd120 <= -0.22, 12, np.where(sw2_dd120 <= -0.14, 6, np.where(unclear_non_slump, -12, 0)))
        + np.where(sw2_inst >= 0.30, 8, np.where(sw2_inst >= 0.0, 2, -6))
    )
    a_stk_clr = np.where(
        (dd120 <= -0.30) & (pos180 <= 0.35),
        14,
        np.where((dd120 <= -0.30) & (pos180 <= 0.50), 10, np.where(dd120 <= -0.18, 4, -4)),
    )
    a_clear = a_sec_clr + a_stk_clr

    lead_elig = ((dd120 <= -0.22) & (sw2_dd120 <= -0.15)) | slump_short
    a_lead_raw = (
        np.where((r1 >= 0.065) & (amtr20 >= 1.20), 6, np.where(r1 >= 0.055, 2, -4))
        + np.where((r5_ex_sw2 > 0.0) | (intra_r20_rk >= 0.65), 4, 0)
    )
    a_lead = np.where(lead_elig, a_lead_raw, -6)

    out["A_slump_pts"] = a_slump
    out["A_clear_pts"] = a_clear
    out["A_lead_pts"] = a_lead
    out["sc_A_dual"] = base_core + a_slump + a_clear + a_lead

    # Variant A2: Preserve R5 deep panic washout bonus & anti-knife on prolonged >=75d weak bounce
    a2_stale_pen = np.where((dsh120 >= 75) & (r1 < 0.06) & (~slump_short), -8, 0)
    out["sc_A2_tight"] = out["sc_A_dual"] + a2_stale_pen

    # =========================================================================
    # Family B: Coarse 2D Duration (dsh120) x Depth (dd120) Matrix
    # =========================================================================
    dur_cat = np.where(dsh120 < 25, 0, np.where(dsh120 < 75, 1, 2))
    dep_cat = np.where(dd120 > -0.15, 0, np.where(dd120 > -0.30, 1, 2))
    mat_vals = np.array([
        [-4, 4, 14],   # <25d: acute shock
        [0, 10, 20],   # 25-75d: quarter washout sweet spot
        [-4, 4, 8],    # >=75d: structural prolonged bear (capped unless sector turns!)
    ], dtype=np.int64)
    b_mat = mat_vals[dur_cat, dep_cat]
    b_mat = b_mat + np.where((dur_cat == 2) & (dep_cat == 2) & (sw2_dd120 <= -0.20) & (r20 > -0.15), 8, 0)

    b_reg = np.where(slump_short, 12, np.where(c3_dd120 <= -0.08, 6, 0))
    b_reg = b_reg + np.where(sw2_inst >= 0.30, 6, np.where(sw2_inst < 0.0, -6, 0))
    b_reg = np.where(fall_knife, -14, b_reg) + np.where(unclear_non_slump, -12, 0)

    b_lead = np.where(
        (dd120 <= -0.20) | slump_short,
        np.where((r1 >= 0.065) & (amtr20 >= 1.20), 6, np.where(r1 < 0.055, -4, 0)) + np.where(r5_ex_sw2 > 0.0, 4, 0),
        -4,
    )
    out["B_mat_pts"] = b_mat
    out["B_reg_pts"] = b_reg
    out["B_lead_pts"] = b_lead
    out["sc_B_matrix"] = base_core + b_mat + b_reg + b_lead

    # =========================================================================
    # Family C: Two-Stage Sector-First -> Intra-Sector True Leader
    # =========================================================================
    valid_sec = (out["sw2"].astype(str) != "未知") & (sw2_nliq >= 3)
    sec_df = out[valid_sec].groupby(["tc", "sw2"], as_index=False).agg(
        sw2_dd120=("sw2_dd120", "first"),
        sw2_r5=("sw2_r5", "first"),
        sw2_inst=("sw2_inst_l3", "first"),
        c3_r20=("c3_r20", "first"),
        c3_r5=("c3_r5", "first"),
        c3_dd120=("c3_dd120", "first"),
        sw2_max_pol=("pol_sc", "max"),
        sw2_n_cands=("ticker", "count"),
    )
    sec_mac_dep = (sec_df["c3_r20"] <= -0.025) | (sec_df["c3_r5"] <= -0.020) | (sec_df["c3_dd120"] <= -0.080)
    sec_clr_pts = np.where(
        sec_df["sw2_dd120"] <= -0.22,
        14,
        np.where(sec_df["sw2_dd120"] <= -0.15, 7, np.where((~sec_mac_dep) & (sec_df["sw2_dd120"] > -0.15), -10, 0)),
    )
    sec_slump_pts = np.where(sec_df["sw2_r5"] <= -0.05, 10, np.where(sec_mac_dep, 8, -4))
    sec_inst_pts = np.where(sec_df["sw2_inst"] >= 0.30, 8, np.where(sec_df["sw2_inst"] >= 0.0, 2, -6))
    sec_pol_pts = np.where((sec_df["sw2_max_pol"] >= 2) & (sec_df["sw2_n_cands"] >= 2), 6, np.where(sec_df["sw2_max_pol"] >= 2, 2, 0))
    sec_df["C_sec_score"] = sec_clr_pts + sec_slump_pts + sec_inst_pts + sec_pol_pts
    sec_df["sec_tie"] = -sec_df["sw2_dd120"].fillna(0.0)
    sec_df = sec_df.sort_values(["tc", "C_sec_score", "sec_tie", "sw2_inst"], ascending=[True, False, False, False])
    sec_df["C_sec_rank"] = sec_df.groupby("tc").cumcount() + 1

    out = out.merge(sec_df[["tc", "sw2", "C_sec_score", "C_sec_rank"]], on=["tc", "sw2"], how="left")
    out["C_sec_score"] = out["C_sec_score"].fillna(-20).astype(np.int64)
    out["C_sec_rank"] = out["C_sec_rank"].fillna(99).astype(np.int64)

    c_sec_gate = np.where((out["C_sec_rank"] <= 2) & (out["C_sec_score"] >= 14), 10, -40)
    c_stk_clr = np.where(dd120 <= -0.30, 12, np.where(dd120 <= -0.18, 6, 0))
    c_macro = np.where(fall_knife, -14, np.where(slump_short, 10, np.where(c3_dd120 <= -0.08, 4, -6)))
    c_intra_lead = (
        np.where(intra_r20_rk >= 0.65, 6, np.where(r5_ex_sw2 > 0.0, 3, 0))
        + np.where((r1 >= 0.065) & (amtr20 >= 1.20), 8, np.where(r1 < 0.055, -6, 2))
        + np.where((dsh120 >= 75) & (r1 < 0.065), -8, 0)
    )
    out["C_intra_lead_pts"] = c_intra_lead
    out["sc_C_sector_leader"] = base_core + c_sec_gate + c_stk_clr + c_macro + c_intra_lead

    c2_sec_gate = np.where((out["C_sec_rank"] <= 3) & (out["C_sec_score"] >= 12), 10, -40)
    out["sc_C2_top3_sec"] = base_core + c2_sec_gate + c_stk_clr + c_macro + c_intra_lead

    return out


def extend_ctx_with_candidates(ctx: dict, nf_dir: Path, cand_df: pd.DataFrame, cutoff_str: str | None = None) -> dict:
    """
    Extend ctx['env'] with any tickers present in cand_df (so sim_v32 executes real K-line prices),
    and populate exact s5a_strict tags in ctx['v3_tags'] using nf_dir arrays matching _core_sim.py.
    """
    env = ctx["env"]
    dates_all = np.load(nf_dir / "dates.npy", allow_pickle=True).astype(str)
    i0 = int(np.searchsorted(dates_all, "2021-01-04", side="left"))
    i1 = (int(np.searchsorted(dates_all, cutoff_str, side="right")) - 1) if cutoff_str else (len(dates_all) - 1)
    sl = slice(i0, i1 + 1)
    dates = dates_all[sl]
    assert len(dates) == env.T and dates[0] == env.dates[0] and dates[-1] == env.dates[-1]

    tickers_all = np.load(nf_dir / "tickers.npy", allow_pickle=True)
    codes_all = np.load(nf_dir / "codes.npy", allow_pickle=True)
    bt_all = np.load(nf_dir / "board_type.npy")
    t2j_all = {str(tk): j for j, tk in enumerate(tickers_all)}
    tk2m = {str(tk): m for m, tk in enumerate(env.tickers)}
    d2ts = {str(d): i for i, d in enumerate(env.dates)}

    extra = sorted({str(tk) for tk in cand_df["ticker"].unique() if str(tk) in t2j_all and str(tk) not in tk2m})
    if extra:
        cs._extend_env_tickers(env, nf_dir, sl, dates, tickers_all, codes_all, bt_all, t2j_all, tk2m, extra)

    needed_ts = sorted({d2ts[str(ds)] for ds in cand_df["date"].unique() if str(ds) in d2ts})
    _mm = lambda nm: np.load(nf_dir / f"{nm}.npy", mmap_mode="r")
    zt_mm = _mm("zt_flag")
    ht_mm = _mm("has_trade")
    amt_mm = _mm("amount_yuan")
    ah_mm = _mm("adj_high")
    r20_mm = _mm("r20")

    ht = _mm("has_trade")[sl]
    trad = _mm("tradable_T")[sl]
    is_st = _mm("is_st")[sl]
    gov = _mm("gov_block")[sl]
    dl = _mm("days_listed")[sl]
    cr = _mm("close_raw")[sl]
    a20 = _mm("amt20_yi")[sl]
    amt_y = _mm("amount_yuan")[sl]
    ac = _mm("adj_close")[sl]
    ao = _mm("adj_open")[sl]
    m20 = _mm("ma20")[sl]
    m60 = _mm("ma60")[sl]
    m20s = _mm("ma20_slope5")[sl]
    dd60 = _mm("dd60")[sl]
    r1 = _mm("r1")[sl]
    s2d20 = _mm("f_sw2_desoe_20d")[sl]
    non_bj_all = bt_all != 3

    v3_tags = ctx["v3_tags"]
    parity_mm = 0
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for ts in needed_ts:
            if ts < 75 or ts >= env.T - 1:
                continue
            g_t = i0 + ts
            zt_5d = np.sum(zt_mm[g_t - 4 : g_t + 1], axis=0, dtype=np.float32)
            elig = (
                np.asarray(ht[ts], bool)
                & np.asarray(trad[ts], bool)
                & (~np.asarray(is_st[ts], bool))
                & (~np.asarray(gov[ts], bool))
                & non_bj_all
                & (dl[ts] >= 120)
                & (cr[ts] >= 1.2)
                & (a20[ts] >= 2.5)
                & (zt_5d <= 2)
            )
            a3_raw = np.where(
                np.asarray(ht_mm[g_t - 3 : g_t], bool) & (np.asarray(amt_mm[g_t - 3 : g_t], np.float32) > 0),
                np.asarray(amt_mm[g_t - 3 : g_t], np.float32),
                np.nan,
            )
            amt_3d_lag1 = np.where(np.sum(np.isfinite(a3_raw), axis=0) >= 2, np.nanmean(a3_raw, axis=0), np.nan).astype(np.float32)
            prev_ah = np.asarray(ah_mm[g_t - 1], dtype=np.float32)
            reig = np.asarray(amt_y[ts], np.float32) / np.maximum(amt_3d_lag1, 1.0)
            m20_up = np.isfinite(m20[ts]) & np.isfinite(m60[ts]) & (m20[ts] > m60[ts]) & (m20s[ts] > 0)
            e5w_pre = (
                elig
                & np.isfinite(dd60[ts]) & (dd60[ts] <= -0.03) & (dd60[ts] >= -0.16)
                & m20_up & (ac[ts] >= m20[ts])
                & np.isfinite(prev_ah) & (ac[ts] > prev_ah) & (ac[ts] > ao[ts])
                & (r1[ts] >= 0.03) & (reig >= 1.40) & (s2d20[ts] >= 0.65)
            )
            js_sub = cand_df.loc[cand_df["date"] == str(env.dates[ts]), "ticker"].tolist()
            for tk in js_sub:
                j = t2j_all.get(str(tk), -1)
                m = tk2m.get(str(tk), -1)
                if j < 0 or m < 0:
                    continue
                s5_hit = False
                if e5w_pre[j]:
                    r20_sub = np.asarray(r20_mm[g_t - 75 : g_t - 7, j], dtype=np.float32)
                    if np.sum(np.isfinite(r20_sub)) >= 15 and float(np.nanmax(r20_sub)) >= 0.20:
                        s5_hit = True
                key = (ts, m)
                if key in v3_tags:
                    if bool(v3_tags[key].get("s5a_strict", False)) != s5_hit:
                        parity_mm += 1
                else:
                    v3_tags[key] = {"s5a_strict": s5_hit}
    assert parity_mm == 0, f"s5a_strict parity mismatches={parity_mm}"
    ctx["_tk2m"] = tk2m
    ctx["_d2ts"] = d2ts
    return ctx


def build_s1_sigs_from_df(ctx: dict, df_sub: pd.DataFrame, score_col: str, thr: int, top_k: int = 5) -> dict[int, list[dict]]:
    """Build ctx['sigs']['S1'] dict sorted deterministically by (score, pol_sc, r1, amt20_yi, -j)."""
    env = ctx["env"]
    d2ts = ctx["_d2ts"]
    tk2m = ctx["_tk2m"]
    sub = df_sub[df_sub[score_col] >= thr].copy()
    if sub.empty:
        return {}
    sub = sub.sort_values(
        by=["date", score_col, "pol_sc", "r1", "amt20_yi", "j"],
        ascending=[True, False, False, False, False, True],
    )
    sigs: dict[int, list[dict]] = {}
    for ds, g in sub.groupby("date", sort=False):
        ts = d2ts.get(str(ds))
        if ts is None or ts >= env.T - 1:
            continue
        lst = []
        for rk, row in enumerate(g.head(top_k).itertuples(index=False), 1):
            m = tk2m.get(str(row.ticker))
            if m is None:
                continue
            sc_val = int(getattr(row, score_col))
            lst.append({
                "m": int(m),
                "score": sc_val,
                "rank": rk,
                "buyable_next": bool(row.buyable_next),
                "gap_pct": float(row.gap_pct) if np.isfinite(row.gap_pct) else 0.0,
                "name": str(row.name),
                "sw2": str(row.sw2),
            })
        if lst:
            sigs[int(ts)] = lst
    return sigs


def eval_windows(env, res: dict, windows: tuple[tuple[str, str, str], ...] = WINDOWS_4) -> dict:
    """Standard 7+ metric window evaluator matching step0_verify_baseline."""
    out = {}
    dates = env.dates
    tr = res["trades"]
    for wname, lo, hi in windows:
        if lo > str(dates[-1]):
            continue
        hi_c = min(hi, str(dates[-1]))
        d = mt.compute_window_metrics(dates, env.c3c, res["daily_ret"], res["held_frac"], tr, lo, hi_c, is_dual=False)
        sub = tr[(tr["signal_date"] >= lo) & (tr["signal_date"] <= hi_c)] if not tr.empty else tr
        if not sub.empty:
            ra = sub["ret"].to_numpy(dtype=np.float64)
            wins = ra[ra > 0]
            losses = ra[ra <= 0]
            payoff = (
                float(np.mean(wins)) / abs(float(np.mean(losses)))
                if (len(wins) > 0 and len(losses) > 0 and abs(float(np.mean(losses))) > 1e-9)
                else (99.0 if len(losses) == 0 and len(wins) > 0 else 0.0)
            )
            pf = (
                float(np.sum(wins)) / abs(float(np.sum(losses)))
                if (len(losses) > 0 and abs(float(np.sum(losses))) > 1e-9)
                else (99.0 if len(wins) > 0 else 0.0)
            )
            sr = np.sort(ra)
            ex3_mult = float(d["mult"])
            ex1_mult = float(d["mult"])
            for k_ex, r_top in enumerate(sr[-min(3, len(sr)):]):
                if r_top > 0:
                    ex3_mult /= max(0.05, 1.0 + float(r_top))
                    if k_ex == min(3, len(sr)) - 1:
                        ex1_mult /= max(0.05, 1.0 + float(r_top))
            d["payoff_ratio"] = round(payoff, 2)
            d["profit_factor"] = round(pf, 2)
            d["ex_top1_mult"] = round(ex1_mult, 3)
            d["ex_top3_mult"] = round(ex3_mult, 3)
            for st in ("S1", "S2", "S3", "S4"):
                d[f"n_{st}"] = int((sub["orig_strat"] == st).sum())
        else:
            d["payoff_ratio"] = None
            d["profit_factor"] = None
            d["ex_top1_mult"] = 1.0
            d["ex_top3_mult"] = 1.0
            for st in ("S1", "S2", "S3", "S4"):
                d[f"n_{st}"] = 0
        out[wname] = d
    return out
