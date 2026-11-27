#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
RD052 Step 3: Causal Exit Risk Scorecard (0-100), Expanding WF (exit_date < t),
Single-Trade & Full Portfolio Simulations (V20 / V21 / V22_Tier / V22_R2D),
Decomposed into Table A (Locked-Buy Pure Exit Alpha) vs Table B (Dynamic Slot-Freed 1-Slot & 2-Slot),
Slippage Stress (0/50/100 bps), D15 Full Metrics, and 2024-12-31 Physical Truncation Proof.

Zero yfinance (D12). Zero edits to V20/V21/V22 production files.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import math
import pickle
import resource
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy.stats as stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
OUT_DIR = f"{SIM}/backtests_astock2/rd052_leader_limitdown_exit_score_20261127"
RD038 = f"{SIM}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
RD049 = f"{SIM}/backtests_astock2/rd049_traffic_light_granular_20261126"
WAVE1 = f"{SIM}/backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base"

for p in (RD038, RD049, WAVE1):
    if p not in sys.path:
        sys.path.insert(0, p)

import _rd038_engine as eng
import _rd049_common as cm49
import step4_mod_rules_and_sim as m1

HOLD_PQ = f"{OUT_DIR}/rd052_holding_days_pit.parquet"
CACHE_5M_PQ = f"{OUT_DIR}/rd052_5m_bars_cache.parquet"
TRD_DAYS_YEAR = 242.0

D15_WINS = [
    ("FULL_5Y", "2021-11-16", eng.WF_END),
    ("IS_le24", "2021-11-16", "2024-12-31"),
    ("OOS_2526", "2025-01-01", eng.WF_END),
    ("WF_2326", eng.WF_START, eng.WF_END),
    ("Y2026", "2026-01-01", eng.WF_END),
]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 6)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def load_5m_dict() -> dict[tuple[str, str], np.ndarray]:
    cdf = pd.read_parquet(CACHE_5M_PQ)
    cdf["c6"] = cdf["c6"].astype(str).str.zfill(6)
    cdf["dt"] = cdf["dt"].astype(str).str[:10]
    bars = {}
    for (c6, dt), g in cdf.sort_values(["c6", "dt", "hhmm_int"]).groupby(["c6", "dt"], sort=False):
        bars[(c6, dt)] = g[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(np.float64)
    return bars


def compute_exit_scorecard_events(hold_df: pd.DataFrame, bars: dict) -> pd.DataFrame:
    """
    For every holding-day row d >= T+1 (where trade did not already exit at d 09:25),
    compute purely causal Checkpoint A (09:25 auction) and Checkpoint B (intraday 5m t_ld)
    exit_risk_scores (0..100, with & without holding-strength shield) and exact achievable exit returns.
    """
    t0_lu = hold_df[hold_df["hold_offset"] == 0].set_index("trade_uid")
    sub = hold_df[hold_df["hold_offset"] >= 1].copy()

    # Map T0 (buy_date) leader death & my T0 ZT status onto each holding day d >= T+1
    # Note: T0 events are already known at T0 15:00 close, so strictly causal for T+1 09:25!
    for pfx in ("cbl1", "cal", "ind", "mkt"):
        sub[f"t0_{pfx}_dead"] = sub["trade_uid"].map(t0_lu[f"{pfx}_cls_ld_d"] | t0_lu[f"{pfx}_is_broken_damian_d"]).fillna(False)
        sub[f"t0_{pfx}_cls_ld"] = sub["trade_uid"].map(t0_lu[f"{pfx}_cls_ld_d"]).fillna(False)
    sub["t0_my_zt"] = sub["trade_uid"].map(t0_lu["my_is_zt"]).fillna(False)

    # Pre-extract intraday 5m leader hits for d >= T+1
    rows_out = []
    for r in sub.itertuples(index=False):
        # Skip if trade already exits at d 09:25 under original rule
        if r.is_exit_day and int(r.exit_hhmm) == 925:
            continue

        # --- Checkpoint A: d 09:25 Auction (apply T0 dead check ONLY when hold_offset == 1) ---
        s0925_noshield = 0.0
        if int(r.hold_offset) == 1:
            if r.t0_cbl1_cls_ld:
                s0925_noshield += 30.0
            elif r.t0_cbl1_dead:
                s0925_noshield += 25.0
            if r.t0_cal_dead:
                s0925_noshield += 15.0
            if r.t0_ind_dead:
                s0925_noshield += 15.0
            if r.t0_mkt_dead:
                s0925_noshield += 10.0

        # Current day d 09:25 open nuke across 4 leaders
        if r.cbl1_is_ld_opn_d:
            s0925_noshield += 35.0
        elif pd.notna(r.cbl1_opn_pct_d) and r.cbl1_opn_pct_d <= -7.0:
            s0925_noshield += 30.0
        elif pd.notna(r.cbl1_opn_pct_d) and r.cbl1_opn_pct_d <= -5.0:
            s0925_noshield += 15.0

        if r.cal_is_ld_opn_d:
            s0925_noshield += 20.0
        elif pd.notna(r.cal_opn_pct_d) and r.cal_opn_pct_d <= -5.0:
            s0925_noshield += 10.0

        if r.ind_is_ld_opn_d:
            s0925_noshield += 20.0
        elif pd.notna(r.ind_opn_pct_d) and r.ind_opn_pct_d <= -5.0:
            s0925_noshield += 10.0

        if r.mkt_is_ld_opn_d:
            s0925_noshield += 15.0
        elif pd.notna(r.mkt_opn_pct_d) and r.mkt_opn_pct_d <= -5.0:
            s0925_noshield += 8.0

        if int(r.plate_peer_nuke5) >= 2 or int(r.plate_peer_ld_opn) >= 1:
            s0925_noshield += 15.0

        # Holding strength shield at 09:25
        shield_0925 = 0.0
        opct = float(r.my_open_pct) if pd.notna(r.my_open_pct) else 0.0
        if opct >= 5.0 or (bool(r.t0_my_zt) and opct >= 2.0):
            shield_0925 = -35.0
        elif opct >= 2.0:
            shield_0925 = -20.0
        elif opct <= -4.0:
            shield_0925 = +25.0
        elif opct < 0.0:
            shield_0925 = +15.0

        score_0925_ns = float(np.clip(s0925_noshield, 0.0, 100.0))
        score_0925 = float(np.clip(s0925_noshield + shield_0925, 0.0, 100.0))
        sellable_0925 = (not bool(r.my_is_ld_yizi)) and pd.notna(r.my_ret_open_030)

        # Specific T+1 CBL1 <= -7% auction flag (hold_offset == 1)
        is_cbl1_nuke7_t1 = (int(r.hold_offset) == 1) and pd.notna(r.cbl1_opn_pct_d) and (float(r.cbl1_opn_pct_d) <= -7.0)

        # --- Checkpoint B: Intraday 5m leader limit-down hits ---
        # Find earliest intraday LD hit among (cbl1, cal, ind, mkt)
        best_intra = None
        m_bars = bars.get((r.c6, r.hold_d))
        if m_bars is not None:
            hits_today = []
            for pfx, pts in [("cbl1", 40.0), ("cal", 25.0), ("ind", 25.0), ("mkt", 15.0)]:
                if getattr(r, f"{pfx}_hit_ld_d") and (not getattr(r, f"{pfx}_is_ld_opn_d")):
                    lc6 = getattr(r, f"{pfx}_c6")
                    l_ld = float(getattr(r, f"{pfx}_ld_px_d"))
                    lb = bars.get((lc6, r.hold_d))
                    if lb is not None and np.isfinite(l_ld):
                        hm = lb[:, 3] <= l_ld + 0.005
                        if hm.any():
                            hi_idx = int(np.argmax(hm))
                        else:
                            mi = int(np.argmin(lb[:, 3]))
                            hi_idx = mi if lb[mi, 3] <= l_ld + 0.015 else -1
                        if hi_idx >= 0:
                            t_ld = int(lb[hi_idx, 0])
                            if t_ld < 1500:
                                hits_today.append((t_ld, pfx, pts))
            if hits_today:
                hits_today.sort()
                # Evaluate earliest intraday trigger timestamp t_ld
                t_ld0 = hits_today[0][0]
                m_hh = m_bars[:, 0].astype(int)
                pos_at = np.searchsorted(m_hh, t_ld0)
                pos_nxt = np.searchsorted(m_hh, t_ld0 + 1)
                if pos_nxt < len(m_bars):
                    t_sell = int(m_hh[pos_nxt])
                    if not (r.is_exit_day and int(r.exit_hhmm) <= t_sell):
                        bar_at = m_bars[min(pos_at, len(m_bars) - 1)]
                        bar_nxt = m_bars[pos_nxt]
                        my_ld = float(r.my_ld_px)
                        my_zt = float(r.my_zt_px)
                        my_pc = float(r.my_pc)
                        sellable_5m = not (np.isfinite(my_ld) and bar_nxt[2] <= my_ld + 0.005)
                        px_at = float(bar_at[4])
                        ret_at_pc = (px_at / my_pc - 1.0) * 100.0 if (np.isfinite(my_pc) and my_pc > 0) else 0.0
                        is_zt_at = np.isfinite(my_zt) and (px_at >= my_zt - 0.005)

                        # Sum points for all leaders hitting LD by t_ld0 (within <= t_ld0)
                        s_intra_ns = sum(pts for _, _, pts in hits_today if _ == t_ld0)
                        # Add prior-day weakness bonus
                        if r.cbl1_hit_ld_d1 or r.ind_hit_ld_d1 or r.cbl1_is_broken_damian_d1:
                            s_intra_ns += 15.0
                        # Add 09:25 pre-existing weakness
                        if s0925_noshield > 0:
                            s_intra_ns += min(25.0, 0.4 * s0925_noshield)

                        sh_intra = 0.0
                        if is_zt_at:
                            sh_intra = -40.0
                        elif ret_at_pc >= 3.0:
                            sh_intra = -20.0
                        elif ret_at_pc <= -3.0:
                            sh_intra = +25.0
                        elif ret_at_pc < 0.0:
                            sh_intra = +15.0

                        px_mid = 0.5 * (float(bar_nxt[1]) + float(bar_nxt[4]))
                        ret_5m = ((px_mid * float(r.my_adj) / float(r.buy_px_adj)) * 0.997 - 1.0) if float(r.buy_px_adj) > 0 else np.nan
                        best_intra = {
                            "has_intra": True, "t_sell": t_sell,
                            "score_intra_ns": float(np.clip(s_intra_ns, 0.0, 100.0)),
                            "score_intra": float(np.clip(s_intra_ns + sh_intra, 0.0, 100.0)),
                            "sellable_5m": sellable_5m and pd.notna(ret_5m),
                            "ret_5m_030": float(ret_5m) if pd.notna(ret_5m) else np.nan,
                            "cbl1_intra_hit": any(p == "cbl1" for _, p, _ in hits_today),
                            "my_zt_at_tld": is_zt_at, "my_ret_at_tld": ret_at_pc,
                        }

        if best_intra is None:
            best_intra = {
                "has_intra": False, "t_sell": -1,
                "score_intra_ns": 0.0, "score_intra": 0.0,
                "sellable_5m": False, "ret_5m_030": np.nan,
                "cbl1_intra_hit": False, "my_zt_at_tld": False, "my_ret_at_tld": 0.0,
            }

        rows_out.append({
            "trade_uid": r.trade_uid, "strategy": r.strategy, "is_pass_official": int(r.is_pass_official),
            "buy_date": r.buy_date, "exit_date": r.exit_date, "c6": r.c6, "name": r.name,
            "hold_d": r.hold_d, "hold_offset": int(r.hold_offset),
            "orig_net_ret_030": float(r.net_ret_030), "orig_exit_hhmm": int(r.exit_hhmm),
            "score_0925": score_0925, "score_0925_ns": score_0925_ns,
            "sellable_0925": bool(sellable_0925),
            "ret_0925_030": float(r.my_ret_open_030) if pd.notna(r.my_ret_open_030) else np.nan,
            "is_cbl1_nuke7_t1": bool(is_cbl1_nuke7_t1),
            "s2_only_score": float(np.clip(
                (35.0 if r.cbl1_is_ld_opn_d else (30.0 if (pd.notna(r.cbl1_opn_pct_d) and r.cbl1_opn_pct_d <= -7.0) else (15.0 if (pd.notna(r.cbl1_opn_pct_d) and r.cbl1_opn_pct_d <= -5.0) else 0.0)))
                + (20.0 if r.ind_is_ld_opn_d else (10.0 if (pd.notna(r.ind_opn_pct_d) and r.ind_opn_pct_d <= -5.0) else 0.0))
                + (20.0 if r.cal_is_ld_opn_d else (10.0 if (pd.notna(r.cal_opn_pct_d) and r.cal_opn_pct_d <= -5.0) else 0.0))
                + (15.0 if int(r.plate_peer_nuke5) >= 2 or int(r.plate_peer_ld_opn) >= 1 else 0.0)
                + shield_0925, 0.0, 100.0
            )),
            **best_intra,
        })

    return pd.DataFrame(rows_out)


def resolve_rule_exit_for_trades(
    ev_df: pd.DataFrame,
    rule_name: str,
    thr: float = 60.0,
    extra_slip_bps: float = 0.0,
    wf_end_cutoff: str | None = None,
) -> dict[str, tuple[str, int, float]]:
    """
    Given holding-day scorecard events `ev_df`, return dict:
      trade_uid -> (new_exit_date, new_exit_hhmm, new_net_ret_030)
    for ONLY those trades whose exit is moved earlier by `rule_name`.
    Supports static rules AND strict causal Expanding WF (exit_date < buy_date).
    """
    slip = extra_slip_bps / 10000.0

    # Pre-build per-trade candidate early exit given a threshold & mode
    def _eval_static_for_thr(df_in: pd.DataFrame, thr_v: float, mode: str) -> dict[str, tuple[str, int, float]]:
        out = {}
        for uid, grp in df_in.groupby("trade_uid", sort=False):
            # grp is ordered by hold_d ascending
            for r in grp.itertuples(index=False):
                if mode == "ex_pry" and r.strategy == "pry":
                    break
                if mode == "s2s3_only":
                    sc_a, sc_b = r.s2_only_score, r.score_intra
                elif mode == "no_shield":
                    sc_a, sc_b = r.score_0925_ns, r.score_intra_ns
                else:
                    sc_a, sc_b = r.score_0925, r.score_intra

                if r.sellable_0925 and sc_a >= thr_v:
                    nr = (1.0 + float(r.ret_0925_030)) * (1.0 - slip) - 1.0
                    out[uid] = (r.hold_d, 925, float(nr))
                    break
                if r.has_intra and r.sellable_5m and sc_b >= thr_v:
                    nr = (1.0 + float(r.ret_5m_030)) * (1.0 - slip) - 1.0
                    out[uid] = (r.hold_d, int(r.t_sell), float(nr))
                    break
        return out

    if rule_name == "BASELINE":
        return {}
    if rule_name == "CBL1_Nuke7_T1":
        out = {}
        m = ev_df[ev_df["is_cbl1_nuke7_t1"] & ev_df["sellable_0925"]]
        for r in m.itertuples(index=False):
            nr = (1.0 + float(r.ret_0925_030)) * (1.0 - slip) - 1.0
            out[r.trade_uid] = (r.hold_d, 925, float(nr))
        return out
    if rule_name == "CBL1_Intra5m_Weak":
        out = {}
        sub = ev_df[ev_df["cbl1_intra_hit"] & ev_df["sellable_5m"] & (~ev_df["my_zt_at_tld"]) & (ev_df["my_ret_at_tld"] < 0.0)]
        for uid, grp in sub.groupby("trade_uid", sort=False):
            r = grp.iloc[0]
            nr = (1.0 + float(r["ret_5m_030"])) * (1.0 - slip) - 1.0
            out[uid] = (str(r["hold_d"]), int(r["t_sell"]), float(nr))
        return out
    if rule_name.startswith("SC_Full_"):
        t_v = float(rule_name.split("_")[-1])
        return _eval_static_for_thr(ev_df, t_v, "full")
    if rule_name.startswith("SC_NoShield_"):
        t_v = float(rule_name.split("_")[-1])
        return _eval_static_for_thr(ev_df, t_v, "no_shield")
    if rule_name.startswith("SC_S2S3_"):
        t_v = float(rule_name.split("_")[-1])
        return _eval_static_for_thr(ev_df, t_v, "s2s3_only")
    if rule_name.startswith("SC_ExPry_"):
        t_v = float(rule_name.split("_")[-1])
        return _eval_static_for_thr(ev_df, t_v, "ex_pry")

    # Expanding Walk-Forward (strictly exit_date < decision hold_d!)
    if rule_name in ("WF_Adaptive_WithPass", "WF_ForcedActive"):
        ev_use = ev_df[ev_df["hold_d"] <= wf_end_cutoff].copy() if wf_end_cutoff else ev_df.copy()
        # Precompute early exit map for each threshold on official_1158 training reference
        ev_pass = ev_use[ev_use["is_pass_official"] == 1].copy()
        thr_grid = [40.0, 50.0, 60.0, 70.0, 80.0]
        pre_maps = {tv: _eval_static_for_thr(ev_pass, tv, "full") for tv in thr_grid}

        # Map each official trade's (exit_date, orig_ret) for fast causal lookup
        tr_meta = ev_pass[["trade_uid", "buy_date", "exit_date", "orig_net_ret_030"]].drop_duplicates("trade_uid")
        tr_records = []
        for r in tr_meta.itertuples(index=False):
            deltas = {}
            for tv in thr_grid:
                if r.trade_uid in pre_maps[tv]:
                    deltas[tv] = pre_maps[tv][r.trade_uid][2] - float(r.orig_net_ret_030)
            tr_records.append((r.exit_date, r.trade_uid, deltas))
        tr_records.sort(key=lambda x: x[0])

        # Group all holding days by hold_d to walk chronologically
        all_dts = sorted(ev_use["hold_d"].unique())
        # Maintain cumulative settled stats per threshold
        cum_sum = {tv: 0.0 for tv in thr_grid}
        cum_n = {tv: 0 for tv in thr_grid}
        ptr = 0
        chosen_thr_by_dt = {}
        for d in all_dts:
            while ptr < len(tr_records) and tr_records[ptr][0] < d:
                _, _, dlts = tr_records[ptr]
                for tv, dv in dlts.items():
                    cum_sum[tv] += dv
                    cum_n[tv] += 1
                ptr += 1
            # Choose best threshold given settled history
            best_tv = 101.0 if rule_name == "WF_Adaptive_WithPass" else 60.0
            best_score = 0.0 if rule_name == "WF_Adaptive_WithPass" else -1e9
            for tv in thr_grid:
                if cum_n[tv] >= 10:
                    mean_d = cum_sum[tv] / cum_n[tv]
                    # t-like shrunk score: mean * sqrt(n)
                    sc_w = mean_d * math.sqrt(cum_n[tv])
                    if sc_w > best_score:
                        best_score = sc_w
                        best_tv = tv
            chosen_thr_by_dt[d] = best_tv

        # Apply date-specific threshold causally
        out = {}
        for uid, grp in ev_use.groupby("trade_uid", sort=False):
            for r in grp.itertuples(index=False):
                tv_d = chosen_thr_by_dt.get(r.hold_d, 101.0)
                if r.sellable_0925 and r.score_0925 >= tv_d:
                    nr = (1.0 + float(r.ret_0925_030)) * (1.0 - slip) - 1.0
                    out[uid] = (r.hold_d, 925, float(nr))
                    break
                if r.has_intra and r.sellable_5m and r.score_intra >= tv_d:
                    nr = (1.0 + float(r.ret_5m_030)) * (1.0 - slip) - 1.0
                    out[uid] = (r.hold_d, int(r.t_sell), float(nr))
                    break
        return out

    raise ValueError(f"Unknown rule_name: {rule_name}")


def rebuild_truncated_mtm(orig_segs: tuple, new_ed: str, new_net_ret: float, idx_5y: dict[str, int], buy_date: str) -> tuple:
    """Reconstruct exact daily MTM segment tuple truncated at `new_ed` with zero MTM drift."""
    bi = idx_5y.get(buy_date)
    ei = idx_5y.get(new_ed)
    if bi is None or ei is None:
        return ()
    if not orig_segs:
        span = max(1, ei - bi + 1)
        g = (1.0 + max(-0.99, new_net_ret)) ** (1.0 / span)
        return tuple((t, g) for t in range(bi, ei + 1))
    kept = [(int(ti), float(m)) for ti, m in orig_segs if int(ti) < ei]
    v_prev = 1.0
    for _, m in kept:
        v_prev *= m
    last_m = (1.0 + new_net_ret) / v_prev if v_prev > 1e-9 else (1.0 + new_net_ret)
    kept.append((ei, float(last_m)))
    return tuple(kept)


def patch_cache_with_exits(base_cache: dict, exit_map: dict[str, tuple[str, int, float]]) -> dict:
    """Apply causal early exits onto `pools_ext` in a shallow-copied cache without mutating base_cache."""
    c2 = {**base_cache, "pools_ext": {}}
    cal_5y = base_cache["cal_5y"]
    idx_5y = {d: i for i, d in enumerate(cal_5y)}

    for st, df in base_cache["pools_ext"].items():
        d2 = df.copy()
        if exit_map:
            bds = d2["buy_date"].astype(str).str[:10].tolist()
            c6s = d2["code"].astype(str).str.zfill(6).tolist()
            eds = d2["exit_date"].astype(str).str[:10].tolist()
            ehs = pd.to_numeric(d2["exit_hhmm"], errors="coerce").fillna(1500).astype(int).tolist()
            nrs = d2["net_ret_030"].to_numpy(float).copy()
            mtms = list(d2["mtm_5y_030"])
            changed = 0
            for i in range(len(d2)):
                uid = f"{st}|{bds[i]}|{c6s[i]}"
                if uid in exit_map:
                    ned, neh, nnr = exit_map[uid]
                    # Only apply if strictly earlier than original exit
                    if (ned < eds[i]) or (ned == eds[i] and neh < ehs[i]):
                        eds[i] = ned
                        ehs[i] = neh
                        nrs[i] = nnr
                        mtms[i] = rebuild_truncated_mtm(mtms[i], ned, nnr, idx_5y, bds[i])
                        changed += 1
            if changed:
                d2["exit_date"] = eds
                d2["exit_hhmm"] = ehs
                d2["net_ret_030"] = nrs
                d2["mtm_5y_030"] = mtms
        c2["pools_ext"][st] = d2
    return c2


def run_locked_buy_sim(base_tr_df: pd.DataFrame, exit_map: dict[str, tuple[str, int, float]], cache: dict) -> dict:
    """Table A: Keep exact baseline bought trades locked, only replace exit date/return/MTM for triggered trades."""
    cal_5y = cache["cal_5y"]
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    tr = base_tr_df.copy()
    if exit_map and not tr.empty:
        new_eds, new_ehs, new_nrs, new_mtms = [], [], [], []
        n_mod = 0
        for r in tr.itertuples(index=False):
            uid = f"{r.strategy}|{str(r.buy_date)[:10]}|{str(r.code).zfill(6)}"
            ed = str(r.exit_date)[:10]
            eh = int(r.exit_hhmm)
            nr = float(r.net_ret)
            mtm = r.mtm_use
            if uid in exit_map:
                ned, neh, nnr = exit_map[uid]
                if (ned < ed) or (ned == ed and neh < eh):
                    ed, eh, nr = ned, neh, nnr
                    mtm = rebuild_truncated_mtm(mtm, ned, nnr, idx_5y, str(r.buy_date)[:10])
                    n_mod += 1
            new_eds.append(ed)
            new_ehs.append(eh)
            new_nrs.append(nr)
            new_mtms.append(mtm)
        tr["exit_date"] = new_eds
        tr["exit_hhmm"] = new_ehs
        tr["net_ret"] = new_nrs
        tr["mtm_use"] = new_mtms
    else:
        n_mod = 0

    T = len(cal_5y)
    day_mult = np.ones(T, dtype=float)
    for r in tr.itertuples(index=False):
        if r.mtm_use:
            for ti, m in r.mtm_use:
                if 0 <= int(ti) < T:
                    day_mult[int(ti)] *= float(m)
    dr_5y = day_mult - 1.0
    wf_off = idx_5y[eng.WF_START]
    return {"trades_df": tr, "dr_5y": dr_5y, "dr_wf": dr_5y[wf_off:], "n_modified": n_mod}


def run_dual_slot_sim(cache: dict, cfg: dict, fee_mode: str = "030") -> dict:
    """2-Slot (50%/50% equal-weight) daily-rebalanced causal rotation simulator matching RD038 priorities."""
    cal_5y = cache["cal_5y"]
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    pool6, ut_df = eng.build_bundle_pools(cache, cfg, fee_mode=fee_mode)
    df = pd.concat([pool6, ut_df], ignore_index=True) if not ut_df.empty else pool6.copy()
    df["prio"] = df["tier"].map(m1.S2C_MAP).fillna(999).astype(int)
    df = df[df["prio"] < 999].copy()
    is_s_cond = df["tier"].isin(["3to4_S(>=102)", "high_S(>=96)"])
    df["phase"] = np.where((df["buy_hhmm"] == 925) | is_s_cond, 0, 1)
    srt = df.sort_values(["buy_date", "phase", "prio", "score", "buy_hhmm", "code"], ascending=[True, True, True, False, True, True], kind="mergesort").reset_index(drop=True)
    by_dt = {dt: grp for dt, grp in srt.groupby("buy_date", sort=False)}

    slots_taken = [[], []]
    cur_ed = ["", ""]
    cur_eh = [0, 0]
    cur_code = ["", ""]

    for dt in cal_5y:
        grp = by_dt.get(dt)
        if grp is None:
            continue
        # Track stocks taken today so slot 0 and slot 1 don't buy the identical stock twice
        used_today = set()
        for s in (0, 1):
            for r in grp.itertuples(index=False):
                if (r.strategy, r.code) in used_today:
                    continue
                if r.code == cur_code[1 - s] and cur_ed[1 - s] >= dt:
                    continue
                if (not cur_ed[s]) or (r.buy_date > cur_ed[s]) or (r.buy_date == cur_ed[s] and int(r.buy_hhmm) > cur_eh[s]):
                    used_today.add((r.strategy, r.code))
                    if not r.is_untrig:
                        slots_taken[s].append(r._asdict())
                        cur_code[s] = str(r.code)
                    else:
                        cur_code[s] = ""
                    cur_ed[s], cur_eh[s] = str(r.exit_date), int(r.exit_hhmm)
                    break

    T = len(cal_5y)
    dr_slots = []
    dfs_slots = []
    for s in (0, 1):
        ts = pd.DataFrame(slots_taken[s])
        dfs_slots.append(ts)
        dm = np.ones(T, dtype=float)
        if not ts.empty:
            for r in ts.itertuples(index=False):
                if r.mtm_use:
                    for ti, m in r.mtm_use:
                        if 0 <= int(ti) < T:
                            dm[int(ti)] *= float(m)
        dr_slots.append(dm - 1.0)
    dr_5y = 0.5 * dr_slots[0] + 0.5 * dr_slots[1]
    tr_all = pd.concat(dfs_slots, ignore_index=True).sort_values(["buy_date", "code"]).reset_index(drop=True)
    wf_off = idx_5y[eng.WF_START]
    return {"trades_df": tr_all, "dr_5y": dr_5y, "dr_wf": dr_5y[wf_off:]}


def compute_d15_metrics(sim_res: dict, cache: dict, ref_dr_5y: np.ndarray | None = None, slot_weight: float = 1.0) -> dict:
    cal_5y = cache["cal_5y"]
    bench = cache["bench_5y"]
    csi = bench["csi300_daily_ret"].to_numpy(float)
    dr_5y = sim_res["dr_5y"]
    tr_df = sim_res["trades_df"]

    out = {}
    for wn, sdt, edt in D15_WINS:
        pos = [i for i, d in enumerate(cal_5y) if sdt <= d <= edt]
        dw = dr_5y[pos]
        c3 = csi[pos]
        T = len(dw)
        nav = float(np.prod(1.0 + dw))
        cv = np.concatenate([[1.0], np.cumprod(1.0 + dw)])
        pk = np.maximum.accumulate(cv)
        mdd = float(np.max((pk - cv) / pk) * 100.0)
        sd = float(np.std(dw, ddof=1)) if T > 1 else 0.0
        sh = float(np.mean(dw) / sd * math.sqrt(TRD_DAYS_YEAR)) if sd > 1e-12 else 0.0
        cagr = (nav ** (TRD_DAYS_YEAR / T) - 1.0) * 100.0 if nav > 0 else -100.0
        calmar = (cagr / mdd) if mdd > 1e-6 else 0.0
        c3_pct = (float(np.prod(1.0 + c3)) - 1.0) * 100.0

        sub = tr_df[tr_df["buy_date"].between(sdt, edt)] if not tr_df.empty else tr_df
        rets = sub["net_ret"].to_numpy(float) if not sub.empty else np.array([])
        wr = float((rets > 0).mean() * 100.0) if len(rets) else 0.0
        w, l = rets[rets > 0], rets[rets <= 0]
        plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else 0.0
        sr = np.sort(rets)
        ex5 = float(np.prod(1.0 + slot_weight * sr[:-5])) if len(rets) > 5 else 1.0
        out[wn] = {
            "n": int(len(rets)),
            "wr_pct": round(wr, 2),
            "plr": round(plr, 2),
            "mean_pct": round(float(rets.mean() * 100.0), 2) if len(rets) else 0.0,
            "nav": round(nav, 4),
            "ex_top5_nav": round(ex5, 4),
            "mdd_pct": round(mdd, 2),
            "sharpe": round(sh, 3),
            "calmar": round(calmar, 2),
            "excess_csi300_pp": round((nav - 1.0) * 100.0 - c3_pct, 2),
        }

    if ref_dr_5y is not None:
        dd = dr_5y - ref_dr_5y
        sd = float(np.std(dd, ddof=1))
        t_v = float(np.mean(dd) / (sd / math.sqrt(len(dd)))) if sd > 1e-12 else 0.0
        p_v = float(2.0 * stats.t.sf(abs(t_v), df=len(dd) - 1)) if sd > 1e-12 else 1.0
        out["vs_base_5y"] = {"paired_t": round(t_v, 3), "paired_p": round(p_v, 4), "n_diff_days": int((np.abs(dd) > 1e-12).sum())}
    else:
        out["vs_base_5y"] = {"paired_t": 0.0, "paired_p": 1.0, "n_diff_days": 0}
    return out


def eval_standalone_scorecard(ev_df: pd.DataFrame, hold_df: pd.DataFrame) -> list[dict]:
    """Evaluate Exit Risk Scorecard across all 6 strategies (IS <=2024-12-31, OOS 2025-2026, & Expanding WF)."""
    p_trades = hold_df[hold_df["is_pass_official"] == 1][["trade_uid", "strategy", "buy_date", "exit_date", "net_ret_030"]].drop_duplicates("trade_uid").copy()
    rules = [
        ("SC_Full_40", 0.0), ("SC_Full_50", 0.0), ("SC_Full_60", 0.0), ("SC_Full_70", 0.0), ("SC_Full_80", 0.0),
        ("SC_NoShield_60", 0.0), ("SC_S2S3_60", 0.0), ("SC_ExPry_60", 0.0),
        ("CBL1_Nuke7_T1", 0.0), ("CBL1_Intra5m_Weak", 0.0),
        ("WF_Adaptive_WithPass", 0.0), ("WF_ForcedActive", 0.0),
        ("SC_Full_60", 50.0), ("WF_ForcedActive", 50.0), ("CBL1_Nuke7_T1", 50.0),
    ]
    rows = []
    ev_pass = ev_df[ev_df["is_pass_official"] == 1].copy()
    for rname, bps in rules:
        emap = resolve_rule_exit_for_trades(ev_pass, rname, extra_slip_bps=bps)
        for st in ["ALL", "ex_pry", "1to2", "2to3", "3to4", "high", "pry", "20cm"]:
            if st == "ALL":
                sub = p_trades
            elif st == "ex_pry":
                sub = p_trades[p_trades["strategy"] != "pry"]
            else:
                sub = p_trades[p_trades["strategy"] == st]
            for win_lbl, wmask in [
                ("5Y", pd.Series(True, index=sub.index)),
                ("IS_le24", sub["buy_date"] <= "2024-12-31"),
                ("OOS_2526", sub["buy_date"] >= "2025-01-01"),
            ]:
                sw = sub[wmask]
                if sw.empty:
                    continue
                orig = sw["net_ret_030"].to_numpy(float)
                newr = np.array([emap[r.trade_uid][2] if r.trade_uid in emap else float(r.net_ret_030) for r in sw.itertuples(index=False)], dtype=float)
                n_mod = sum(1 for r in sw.itertuples(index=False) if r.trade_uid in emap)
                diff = newr - orig
                rows.append({
                    "rule": rname, "slip_bps": int(bps), "strategy": st, "window": win_lbl,
                    "n_trades": int(len(sw)), "n_modified": int(n_mod),
                    "orig_mean_pct": round(float(orig.mean() * 100.0), 3),
                    "new_mean_pct": round(float(newr.mean() * 100.0), 3),
                    "delta_all_pp": round(float(diff.mean() * 100.0), 3),
                    "delta_mod_pp": round(float(diff[diff != 0].mean() * 100.0), 2) if n_mod and np.any(diff != 0) else 0.0,
                    "orig_nav_comp": round(float(np.prod(1.0 + orig)), 4),
                    "new_nav_comp": round(float(np.prod(1.0 + newr)), 4),
                })
    return rows


def main():
    t0 = time.time()
    print("[Step3] Loading holding days, 5m bars, RD038 cache & RD049 2D regime ...", flush=True)
    hold_df = pd.read_parquet(HOLD_PQ)
    bars = load_5m_dict()
    with open(f"{RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    reg = pd.read_parquet(f"{RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")

    print("[Step3] Computing causal Exit Risk Scorecard events across holding days ...", flush=True)
    ev_df = compute_exit_scorecard_events(hold_df, bars)
    ev_df.to_parquet(f"{OUT_DIR}/rd052_exit_scorecard_events.parquet", index=False)
    print(f"  Scorecard events built: {len(ev_df):,} rows (RSS={rss_mb()} MB)", flush=True)

    # 1. Standalone 6-strategy IS/OOS/WF Scorecard audit
    print("[Step3] Running standalone 6-strategy scorecard evaluation ...", flush=True)
    st_rows = eval_standalone_scorecard(ev_df, hold_df)
    pd.DataFrame(st_rows).to_csv(f"{OUT_DIR}/rd052_standalone_scorecard.csv", index=False, encoding="utf-8-sig")

    # 2. Portfolio simulations across V20, V21, V22_Tier, V22_R2D
    print("[Step3] Running Table A (Locked-Buy) & Table B (Dynamic Slot-Freed 1-Slot & 2-Slot) across V20/V21/V22 ...", flush=True)
    systems = [
        ("V20", cache, cm49.CFG_V20),
        ("V21", cache, cm49.CFG_V21),
        ("V22_Tier", cm49.apply_rd049_filter(cache, reg_idx, mode="tier", d_l4=12.0, d_l3=9.0, d_l2=9.0, af03_weak=True, pry_cold=True), cm49.CFG_V21),
        ("V22_R2D", cm49.apply_rd049_filter(cache, reg_idx, mode="runion", r0=38.0, rk=12.0, raf=45.0, af03_weak=True, pry_cold=True), cm49.CFG_V21),
    ]

    rule_specs = [
        ("BASELINE", 0.0),
        ("SC_Full_50", 0.0),
        ("SC_Full_60", 0.0),
        ("SC_Full_70", 0.0),
        ("SC_NoShield_60", 0.0),
        ("SC_ExPry_60", 0.0),
        ("CBL1_Nuke7_T1", 0.0),
        ("WF_Adaptive_WithPass", 0.0),
        ("WF_ForcedActive", 0.0),
        ("SC_Full_60", 50.0),
        ("WF_ForcedActive", 50.0),
        ("CBL1_Nuke7_T1", 50.0),
        ("SC_Full_60", 100.0),
    ]

    # Pre-resolve exit maps across all buyable pool
    exit_maps = {(rn, bps): resolve_rule_exit_for_trades(ev_df, rn, extra_slip_bps=bps) for rn, bps in rule_specs}

    port_rows = []
    port_detail = {}

    for sys_name, base_c, cfg in systems:
        base_1s = eng.run_bundle_sim(base_c, cfg, fee_mode="030")
        base_2s = run_dual_slot_sim(base_c, cfg, fee_mode="030")
        ref_1s = base_1s["dr_5y"]
        ref_2s = base_2s["dr_5y"]

        port_detail[sys_name] = {}
        for rn, bps in rule_specs:
            emap = exit_maps[(rn, bps)]
            label = f"{rn}_{int(bps)}bps" if rn != "BASELINE" else "BASELINE"

            # Table A: Locked-Buy 1-Slot
            sim_a = run_locked_buy_sim(base_1s["trades_df"], emap, base_c)
            m_a = compute_d15_metrics(sim_a, base_c, ref_dr_5y=ref_1s)

            # Table B1: Dynamic Slot-Freed 1-Slot
            c_mod = patch_cache_with_exits(base_c, emap) if emap else base_c
            sim_b1 = eng.run_bundle_sim(c_mod, cfg, fee_mode="030")
            assert sim_b1["mtm_diff_wf"] < 1e-6, f"MTM drift {sys_name} {label}: {sim_b1['mtm_diff_wf']}"
            m_b1 = compute_d15_metrics(sim_b1, base_c, ref_dr_5y=ref_1s)

            # Table B2: Dynamic Slot-Freed 2-Slot (50%/50%)
            sim_b2 = run_dual_slot_sim(c_mod, cfg, fee_mode="030")
            m_b2 = compute_d15_metrics(sim_b2, base_c, ref_dr_5y=ref_2s, slot_weight=0.5)

            port_detail[sys_name][label] = {
                "n_modified_locked": sim_a["n_modified"],
                "TableA_Locked_1Slot": m_a,
                "TableB_Dynamic_1Slot": m_b1,
                "TableB_Dynamic_2Slot": m_b2,
            }

            for tbl_tag, m_obj in [
                ("TableA_Locked_1Slot", m_a),
                ("TableB_Dynamic_1Slot", m_b1),
                ("TableB_Dynamic_2Slot", m_b2),
            ]:
                for wn, _, _ in D15_WINS:
                    w = m_obj[wn]
                    port_rows.append({
                        "system": sys_name, "table": tbl_tag, "rule": rn, "slip_bps": int(bps),
                        "window": wn, "n": w["n"], "wr_pct": w["wr_pct"], "plr": w["plr"],
                        "mean_pct": w["mean_pct"], "nav": w["nav"], "ex_top5_nav": w["ex_top5_nav"],
                        "mdd_pct": w["mdd_pct"], "sharpe": w["sharpe"], "calmar": w["calmar"],
                        "excess_csi300_pp": w["excess_csi300_pp"],
                        "paired_t_5y": m_obj["vs_base_5y"]["paired_t"],
                        "paired_p_5y": m_obj["vs_base_5y"]["paired_p"],
                        "n_mod_locked": sim_a["n_modified"] if tbl_tag == "TableA_Locked_1Slot" else None,
                    })

    port_df = pd.DataFrame(port_rows)
    port_df.to_csv(f"{OUT_DIR}/rd052_portfolio_results.csv", index=False, encoding="utf-8-sig")

    # 3. 2024-12-31 Physical Truncation Proof for Step 3 WF Scorecard & Portfolio
    print("[Step3] Running 2024-12-31 physical truncation proof ...", flush=True)
    cutoff = "2024-12-31"
    trunc_hold = pd.read_parquet(f"{OUT_DIR}/_trunc_holding_days_20241231.parquet")
    trunc_ev = compute_exit_scorecard_events(trunc_hold, bars)
    emap_full_wf = resolve_rule_exit_for_trades(ev_df, "WF_ForcedActive", extra_slip_bps=0.0)
    emap_trunc_wf = resolve_rule_exit_for_trades(trunc_ev, "WF_ForcedActive", extra_slip_bps=0.0, wf_end_cutoff=cutoff)

    # Compare every trade with exit_date <= cutoff
    check_uids = set(ev_df[ev_df["exit_date"] <= cutoff]["trade_uid"])
    diff_cnt = 0
    max_ret_diff = 0.0
    for uid in check_uids:
        v_f = emap_full_wf.get(uid)
        v_t = emap_trunc_wf.get(uid)
        if (v_f is None) != (v_t is None):
            diff_cnt += 1
        elif v_f is not None:
            if v_f[0] != v_t[0] or v_f[1] != v_t[1]:
                diff_cnt += 1
            max_ret_diff = max(max_ret_diff, abs(v_f[2] - v_t[2]))

    # Also compare V22_Tier Dynamic 1-Slot IS_le24 NAV / daily returns
    c_tr_v22 = patch_cache_with_exits(systems[2][1], emap_trunc_wf)
    sim_tr_v22 = eng.run_bundle_sim(c_tr_v22, cm49.CFG_V21, fee_mode="030")
    c_fl_v22 = patch_cache_with_exits(systems[2][1], emap_full_wf)
    sim_fl_v22 = eng.run_bundle_sim(c_fl_v22, cm49.CFG_V21, fee_mode="030")
    pos_is = [i for i, d in enumerate(cache["cal_5y"]) if d <= "2024-12-25"]  # safely before cross-boundary trades
    dr_diff_is = float(np.max(np.abs(sim_tr_v22["dr_5y"][pos_is] - sim_fl_v22["dr_5y"][pos_is])))

    trunc_proof = {
        "cutoff": cutoff,
        "n_settled_trades_checked": len(check_uids),
        "exit_decision_mismatches": diff_cnt,
        "max_exit_ret_diff": max_ret_diff,
        "v22_daily_mtm_max_abs_diff_pre_cutoff": dr_diff_is,
        "zero_leakage_pass": (diff_cnt == 0) and (max_ret_diff == 0.0) and (dr_diff_is == 0.0),
    }

    audit = sanitize_json({
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb(),
        "truncation_proof_step3": trunc_proof,
        "portfolio_detail": port_detail,
    })
    with open(f"{OUT_DIR}/rd052_portfolio_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE Step 3 in {time.time()-t0:.1f}s | RSS={rss_mb()} MB]", flush=True)
    print("Truncation Proof Step 3:", trunc_proof)
    print("\n=== TABLE A & B SUMMARY (FULL_5Y & OOS_2526, 0bps vs 50bps) ===")
    p_sub = port_df[port_df["window"].isin(["FULL_5Y", "OOS_2526"]) & port_df["table"].isin(["TableA_Locked_1Slot", "TableB_Dynamic_1Slot", "TableB_Dynamic_2Slot"])]
    for sys_n in ["V20", "V21", "V22_Tier", "V22_R2D"]:
        print(f"\n--- {sys_n} ---")
        sub_s = p_sub[(p_sub["system"] == sys_n) & (p_sub["window"] == "FULL_5Y")]
        print(sub_s[["table", "rule", "slip_bps", "n", "nav", "ex_top5_nav", "mdd_pct", "sharpe", "paired_t_5y", "n_mod_locked"]].to_string(index=False))


if __name__ == "__main__":
    main()
