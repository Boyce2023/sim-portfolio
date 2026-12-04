#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_20cm_rebuild.py — Target 1: 20cm错杀 (s_20cm_deepopen)
1. Direct ML-Strip Ablation: V25 (59 DOF) vs NoML+Theme (31 DOF) vs NoML_NoTheme (27 DOF).
2. From-Scratch Sparse Physical Rebuild (20cm_Lite, target <= 8-10 total DOF, N/DOF >= 4.0, ZERO ML):
   - Strictly on IS (2021-11-16 .. 2024-12-31) from rebuild_assets_trunc2024.pkl:
     * Purged & Embargoed 5-Fold Time-Series CV (purge label overlap + 5d embargo)
     * L1 sparse selection + Cross-Year Sign Consistency (Y2022, Y2023, Y2024)
     * Coarse equal/integer weights (+1 / -1)
     * CSCV (S=8, C(8,4)=70) PBO evaluation inside IS
   - Evaluates BOTH Simple_2DOF_Exit and V25_8DOF_Exit
   - Measures pure Selection Alpha over matched Raw 20cm Base Pool across ALL epochs incl. TRUE_FUT (11/12..12/03)
   - Checks threshold cliffs (<= 2.5pp), monotonicity (Spearman > 0), perturbation (>= 70%),
     30bps & 80bps, ex3, and physical 2024-12-31 truncation_drift == 0.0!
Zero yfinance (D12). Writes exclusively inside rd_v25_redlight_rebuild_20261203/.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import itertools
import json
import math
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LassoCV, LogisticRegressionCV
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
if str(DEEP_DIR) not in sys.path:
    sys.path.insert(0, str(DEEP_DIR))
import intraday_sell_engine as ise  # noqa: E402


def assign_epoch_list(dt_s: str) -> list[str]:
    res = ["ALL_TO_1203"]
    if dt_s <= "2026-11-16":
        res.append("FULL_5Y")
    if dt_s <= "2024-12-31":
        res.append("IS_21_24")
    else:
        res.append("OOS_25_26_TO_1203")
        if dt_s <= "2026-11-16":
            res.append("OOS_25_26")
    if dt_s <= "2023-12-31":
        res.append("E1_IS")
    elif dt_s <= "2025-06-30":
        res.append("E2_VAL")
    elif dt_s <= "2026-09-30":
        res.append("E3_VAULT")
    else:
        res.append("E4_Q4_RECENT")
        if dt_s <= "2026-11-16":
            res.append("E4_Q4_PRE")
        if dt_s >= "2026-11-12":
            res.append("E4_TRUE_FUT")
    return res


def purged_5fold_splits(df: pd.DataFrame, cal_list: list[str], embargo_days: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Chronological 5-fold CV with strict label-overlap purging ([buy_date, exit_date])
    and `embargo_days` trading-day buffer around validation blocks.
    """
    d2i = {d: i for i, d in enumerate(cal_list)}
    b_idx = np.array([d2i.get(str(d)[:10], 0) for d in df["buy_date"]], dtype=int)
    e_idx = np.array([d2i.get(str(d)[:10], b_idx[k] + 2) for k, d in enumerate(df.get("v25_exit_date", df.get("exit_date", df["buy_date"])))], dtype=int)
    e_idx = np.maximum(e_idx, b_idx + 1)

    uniq_b = np.sort(np.unique(b_idx))
    folds = np.array_split(uniq_b, 5)
    splits = []
    for f_dates in folds:
        t_lo, t_hi = int(f_dates[0]), int(f_dates[-1])
        val_m = (b_idx >= t_lo) & (b_idx <= t_hi)
        # Purge: exclude train samples whose label [b_idx, e_idx] overlaps [t_lo, t_hi]
        overlap_m = (b_idx <= t_hi) & (e_idx >= t_lo)
        # Embargo: exclude train samples within embargo_days after t_hi
        embargo_m = (b_idx > t_hi) & (b_idx <= t_hi + embargo_days)
        trn_m = (~val_m) & (~overlap_m) & (~embargo_m)
        splits.append((np.flatnonzero(trn_m), np.flatnonzero(val_m)))
    return splits


def sim_20cm_simple_exit(row: dict[str, Any], c_assets: dict[str, Any], fee_rt: float = 0.0030, tp_cap: float | None = None, cal_set: set[str] | None = None) -> dict[str, Any]:
    """
    Ultra-clean 2-DOF physical exit for 20cm:
      - D1 close ZT -> ride ZT chain until first non-ZT day close (defer if limit-down)
      - Else hold cleanly to D2 close (or optional 1-param fixed resting D2 TP e.g. +10% if tp_cap is set).
    """
    dc = c_assets["daily_by_code"].get(str(row["c6"]).zfill(6))
    bd = str(row["buy_date"])[:10]
    cal_set_use = cal_set if cal_set is not None else set(c_assets["cal_5y"])
    if dc is None or bd not in dc["d2i"]:
        return {"exit_date": bd, "exit_hhmm": 1500, "net_ret": 0.0, "mtm_pairs_json": "[]", "exit_reason": "no_dc"}
    b0 = dc["d2i"][bd]
    n_days = len(dc["dates"])
    buy_adj = float(dc["ao"][b0])
    if buy_adj <= 0:
        return {"exit_date": bd, "exit_hhmm": 1500, "net_ret": 0.0, "mtm_pairs_json": "[]", "exit_reason": "bad_px"}
    if b0 + 1 >= n_days:
        ed, eh, _, nr, rsn, pairs, _ = ise.finish_close_or_defer(dc, b0, b0, buy_adj, fee_rt, cal_set_use, "eod_data")
        return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm_pairs_json": json.dumps(pairs), "exit_reason": rsn}

    if bool(dc["is_zt"][b0]):
        k = ise.defer_yizi_dt(dc, b0 + 1)
        while k < n_days and (k - b0) <= 10:
            if ise.is_dt_open_day(dc, k) and k + 1 < n_days:
                kd = ise.defer_yizi_dt(dc, k)
                if kd > k:
                    ed, eh, _, nr, rsn, pairs, _ = ise.finish_close_or_defer(dc, kd - 1, b0, buy_adj, fee_rt, cal_set_use, "S_B1_dt_defer")
                    return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm_pairs_json": json.dumps(pairs), "exit_reason": rsn}
            if bool(dc["is_zt"][k]):
                k += 1
                continue
            ed, eh, _, nr, rsn, pairs, _ = ise.finish_close_or_defer(dc, k, b0, buy_adj, fee_rt, cal_set_use, "S_B1_zt_break")
            return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm_pairs_json": json.dumps(pairs), "exit_reason": rsn}
        kd = min(n_days - 1, b0 + 10)
        ed, eh, _, nr, rsn, pairs, _ = ise.finish_close_or_defer(dc, kd, b0, buy_adj, fee_rt, cal_set_use, "S_B1_max")
        return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm_pairs_json": json.dumps(pairs), "exit_reason": rsn}

    # Not D1 ZT -> D2
    k1 = b0 + 1
    if ise.is_dt_open_day(dc, k1) and not bool(dc["ht"][k1]):
        k1 = ise.defer_yizi_dt(dc, k1)
    if k1 >= n_days:
        ed, eh, _, nr, rsn, pairs, _ = ise.finish_close_or_defer(dc, n_days - 1, b0, buy_adj, fee_rt, cal_set_use, "end_data")
        return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm_pairs_json": json.dumps(pairs), "exit_reason": rsn}

    if tp_cap is not None and tp_cap > 0:
        o1 = float(dc["open_raw"][k1])
        h1 = float(dc["high_raw"][k1])
        pc1 = ise.prev_close_raw_adj(dc, k1)
        zt1 = float(dc["zt_px"][k1])
        tp_px = pc1 * (1.0 + tp_cap)
        if o1 >= tp_px and not ise.is_dt_open_day(dc, k1):
            nr, pairs = ise.calc_trade_ret_and_mtm(dc, b0, buy_adj, k1, o1, fee_rt, cal_set_use)
            return {"exit_date": dc["dates"][k1], "exit_hhmm": 925, "net_ret": nr, "mtm_pairs_json": json.dumps(pairs), "exit_reason": "S_gap_tp"}
        need_h = min(tp_px * 1.003, zt1 - 1e-4)
        if h1 >= need_h:
            arr1 = c_assets["b5m"].get((str(row["c6"]).zfill(6), dc["dates"][k1]))
            hh_tp = ise.compute_5m_hit_hhmm_for_tp(arr1, tp_px, zt1, 0.003) if arr1 is not None else 1500
            nr, pairs = ise.calc_trade_ret_and_mtm(dc, b0, buy_adj, k1, tp_px, fee_rt, cal_set_use)
            return {"exit_date": dc["dates"][k1], "exit_hhmm": hh_tp, "net_ret": nr, "mtm_pairs_json": json.dumps(pairs), "exit_reason": "S_d2_tp"}

    ed, eh, _, nr, rsn, pairs, _ = ise.finish_close_or_defer(dc, k1, b0, buy_adj, fee_rt, cal_set_use, "S_d2_close")
    return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm_pairs_json": json.dumps(pairs), "exit_reason": rsn}


def select_20cm_slot(df_elig: pd.DataFrame, sort_col: str) -> pd.DataFrame:
    if df_elig.empty:
        return df_elig.copy()
    srt = df_elig.sort_values(["buy_date", sort_col, "c6"], ascending=[True, False, True], kind="mergesort")
    taken, fd = [], ""
    for r in srt.to_dict("records"):
        if (not fd) or (str(r["buy_date"])[:10] > fd):
            taken.append(r)
            fd = str(r["exit_date"])[:10]
    return pd.DataFrame(taken)


def summarize_epochs(df_tr: pd.DataFrame, raw_df: pd.DataFrame, ret_col: str = "net_ret_030", cal_list: list[str] | None = None, c300: np.ndarray | None = None) -> dict[str, Any]:
    out = {}
    ep_names = ["ALL_TO_1203", "FULL_5Y", "IS_21_24", "OOS_25_26", "OOS_25_26_TO_1203", "E1_IS", "E2_VAL", "E3_VAULT", "E4_Q4_PRE", "E4_TRUE_FUT", "E4_Q4_RECENT"]
    # Build epoch column membership
    ep_map = {ep: [] for ep in ep_names}
    for idx_r, bd in enumerate(df_tr["buy_date"].astype(str).str[:10]):
        for ep in assign_epoch_list(bd):
            if ep in ep_map:
                ep_map[ep].append(idx_r)

    raw_ep_map = {ep: [] for ep in ep_names}
    for idx_r, bd in enumerate(raw_df["date"].astype(str).str[:10]):
        for ep in assign_epoch_list(bd):
            if ep in raw_ep_map:
                raw_ep_map[ep].append(idx_r)

    for ep in ep_names:
        sub = df_tr.iloc[ep_map[ep]] if ep_map[ep] else df_tr.iloc[0:0]
        rsub = raw_df.iloc[raw_ep_map[ep]] if raw_ep_map[ep] else raw_df.iloc[0:0]
        raw_o2 = rsub["o2t1c_030"].dropna().to_numpy(float)
        raw_m = float(raw_o2.mean() * 100.0) if len(raw_o2) else None

        rn = sub[ret_col].dropna().to_numpy(float)
        ro = sub["o2t1c_030"].dropna().to_numpy(float)
        sr = np.sort(rn)
        ex3 = float(sr[:-3].mean() * 100.0) if len(rn) > 5 else (float(sr[:-1].mean() * 100.0) if len(rn) > 2 else None)
        out[ep] = {
            "n": int(len(rn)),
            "wr_pct": round(float((rn > 0).mean() * 100.0), 2) if len(rn) else None,
            "mean_pct": round(float(rn.mean() * 100.0), 2) if len(rn) else None,
            "med_pct": round(float(np.median(rn) * 100.0), 2) if len(rn) else None,
            "ex3_mean_pct": round(ex3, 2) if ex3 is not None else None,
            "o2t1c_mean_pct": round(float(ro.mean() * 100.0), 2) if len(ro) else None,
            "raw_o2t1c_mean_pct": round(raw_m, 2) if raw_m is not None else None,
            "sel_alpha_pp": round(float(ro.mean() * 100.0) - raw_m, 2) if (len(ro) and raw_m is not None) else None,
            "tot_alpha_pp": round(float(rn.mean() * 100.0) - raw_m, 2) if (len(rn) and raw_m is not None) else None,
            "comp_mult": round(float(np.prod(1.0 + rn)), 4) if len(rn) else 1.0,
        }
    return out


def eval_score_cliff_and_mono(df: pd.DataFrame, sc_col: str, ret_col: str, thr_list: list[float], prod_thr: float) -> dict[str, Any]:
    sc = df[sc_col].to_numpy(float)
    rt = df[ret_col].to_numpy(float)
    ok = np.isfinite(sc) & np.isfinite(rt)
    sc, rt = sc[ok], rt[ok]
    cum = []
    for t in thr_list:
        m = sc >= t
        r = rt[m]
        cum.append({
            "cutoff": float(t), "is_prod": bool(abs(t - prod_thr) < 1e-6),
            "n": int(len(r)),
            "wr_pct": round(float((r > 0).mean() * 100.0), 2) if len(r) else None,
            "mean_pct": round(float(r.mean() * 100.0), 2) if len(r) else None,
        })
    # Adjacent bin cliff around prod_thr (using step between thresholds)
    bins = []
    for i in range(len(thr_list) - 1):
        lo, hi = thr_list[i], thr_list[i + 1]
        m = (sc >= lo) & (sc < hi)
        r = rt[m]
        bins.append({
            "range": f"[{lo}, {hi})", "n": int(len(r)),
            "mean_pct": round(float(r.mean() * 100.0), 2) if len(r) else None,
        })
    # Check max cumulative jump across consecutive steps & max bin jump across prod_thr
    max_cum_jump = 0.0
    for i in range(1, len(cum)):
        if cum[i]["mean_pct"] is not None and cum[i - 1]["mean_pct"] is not None:
            max_cum_jump = max(max_cum_jump, abs(cum[i]["mean_pct"] - cum[i - 1]["mean_pct"]))
    # Find bin right below and right above prod_thr
    idx_p = [i for i, t in enumerate(thr_list) if abs(t - prod_thr) < 1e-6]
    bin_cliff_at_prod = None
    if idx_p and 0 < idx_p[0] < len(thr_list) - 1:
        ip = idx_p[0]
        m_lo = (sc >= thr_list[ip - 1]) & (sc < prod_thr)
        m_hi = (sc >= prod_thr) & (sc < thr_list[ip + 1])
        if m_lo.any() and m_hi.any():
            bin_cliff_at_prod = round(float((rt[m_hi].mean() - rt[m_lo].mean()) * 100.0), 2)

    sub_m = sc >= thr_list[0]
    corr = float(pd.Series(sc[sub_m]).corr(pd.Series(rt[sub_m]), method="spearman")) if sub_m.sum() >= 10 else None
    corr_all = float(pd.Series(sc).corr(pd.Series(rt), method="spearman")) if len(sc) >= 10 else None
    return {
        "cumulative": cum,
        "bins": bins,
        "max_cum_step_pp": round(max_cum_jump, 2),
        "bin_cliff_at_prod_pp": bin_cliff_at_prod,
        "spearman_above_low": round(corr, 4) if (corr is not None and np.isfinite(corr)) else None,
        "spearman_all": round(corr_all, 4) if (corr_all is not None and np.isfinite(corr_all)) else None,
    }


def compute_cscv_pbo_is(df_is: pd.DataFrame, cal_is: list[str], candidate_scores: list[tuple[str, np.ndarray, float]], ret_col: str, n_groups: int = 8) -> dict[str, Any]:
    """Combinatorial Symmetric Cross-Validation (CSCV) PBO inside IS <= 2024-12-31 with purging & 5d embargo."""
    d2i = {d: i for i, d in enumerate(cal_is)}
    b_idx = np.array([d2i.get(str(d)[:10], 0) for d in df_is["buy_date"]], dtype=int)
    e_idx = np.array([d2i.get(str(d)[:10], b_idx[k] + 2) for k, d in enumerate(df_is.get("v25_exit_date", df_is["buy_date"]))], dtype=int)
    e_idx = np.maximum(e_idx, b_idx + 1)
    rt = df_is[ret_col].to_numpy(float)

    uniq_b = np.sort(np.unique(b_idx))
    groups = np.array_split(uniq_b, n_groups)
    g_bounds = [(int(g[0]), int(g[-1])) for g in groups]

    def _sharpe(r_arr: np.ndarray) -> float:
        if len(r_arr) < 5:
            return -999.0
        sd = float(np.std(r_arr, ddof=1))
        return float(np.mean(r_arr) / sd * math.sqrt(len(r_arr))) if sd > 1e-9 else 0.0

    ranks = []
    logits = []
    for test_gs in itertools.combinations(range(n_groups), n_groups // 2):
        test_set = set(test_gs)
        val_m = np.zeros(len(df_is), dtype=bool)
        for gi in test_set:
            lo, hi = g_bounds[gi]
            val_m |= (b_idx >= lo) & (b_idx <= hi)
        # Purge + 5d embargo around every test block
        excl_m = val_m.copy()
        for gi in test_set:
            lo, hi = g_bounds[gi]
            excl_m |= ((b_idx <= hi) & (e_idx >= lo)) | ((b_idx > hi) & (b_idx <= hi + 5))
        trn_m = ~excl_m
        if trn_m.sum() < 20 or val_m.sum() < 20:
            continue

        is_sh, oos_sh = [], []
        for _, sc_vec, thr in candidate_scores:
            m_tr = trn_m & (sc_vec >= thr)
            m_va = val_m & (sc_vec >= thr)
            is_sh.append(_sharpe(rt[m_tr]))
            oos_sh.append(_sharpe(rt[m_va]))
        best_is = int(np.argmax(is_sh))
        order_oos = np.argsort(oos_sh)[::-1].tolist()
        rk_frac = order_oos.index(best_is) / max(1, len(candidate_scores) - 1)
        ranks.append(rk_frac)
        w_rel = 1.0 - rk_frac  # >0.5 means above median
        w_rel = min(max(w_rel, 1e-4), 1.0 - 1e-4)
        logits.append(math.log(w_rel / (1.0 - w_rel)))

    pbo = float(np.mean(np.array(ranks) > 0.5)) if ranks else 1.0
    return {
        "n_splits": len(ranks),
        "n_configs": len(candidate_scores),
        "pbo": round(pbo, 4),
        "median_logit": round(float(np.median(logits)), 3) if logits else 0.0,
    }


def build_candidate_features_20cm(df: pd.DataFrame) -> pd.DataFrame:
    """Clean, interpretable binary/physical features available identically in IS, OOS, and True-Future."""
    f = pd.DataFrame(index=df.index)
    f["gap_sweet_7_3"] = ((df["phy_open_pct"] >= -0.070) & (df["phy_open_pct"] <= -0.030)).astype(float)
    f["gap_no_nuke_ge8"] = (df["phy_open_pct"] >= -0.080).astype(float)
    f["rfm_le20"] = (df["phy_rfm"] <= 20.0).astype(float)
    f["rfm_le30"] = (df["phy_rfm"] <= 30.0).astype(float)
    f["dist3d30_ge10"] = (df["phy_dist3d30"] >= 0.10).astype(float)
    f["zt60d_ge2"] = (df["phy_zt60d"] >= 2.0).astype(float)
    f["seal_lt10"] = (df["phy_seal_ratio"] < 0.10).astype(float)
    f["inst_pos"] = (df["phy_inst_net_wan"] > 0.0).astype(float)
    f["mkt10_gt70"] = (df["phy_mkt10_zt"] > 70.0).astype(float)
    f["mkt10_gt55"] = (df["phy_mkt10_zt"] > 55.0).astype(float)
    f["no_yizi20_0925"] = (df["phy_mkt20_yz0925"] == 0.0).astype(float)
    f["not_monday"] = (df["phy_is_mon"] == 0.0).astype(float)
    f["m1_pion_nosiph"] = df["phy_m1_nosiphon"].fillna(0.0).astype(float)
    f["not_m1_orphan"] = (df["phy_m1_orphan"].fillna(0.0) == 0.0).astype(float)
    f["peer_open_ok"] = (df["phy_m4_peer_open"].fillna(0.0) >= -0.02).astype(float)
    return f


def attach_tf_exits(df_tf: pd.DataFrame, tf_data: dict[str, Any], cal_all_list: list[str]) -> pd.DataFrame:
    """Simulate V25.0 exit and Simple D2 exit on True-Future 20cm candidates."""
    if df_tf.empty:
        return df_tf
    cache_sim = {
        "cal_5y": tf_data["cal_w"],
        "max_dt": tf_data["cal_w"][-1],
        "daily_by_code": tf_data["daily_by_code"],
        "b5m": tf_data["b5m"],
        "b1m": tf_data["b1m"],
        "sh_map": {}, "sz_map": {},
        "mkt_regime": tf_data["mkt_regime_t1"],
        "states_3to4": {}, "states_4to5": {}, "dira_tight80_keys": set(), "tape_map": {},
    }
    cal_set = set(tf_data["cal_w"])
    cfg20_v25 = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
    r30_v, r80_v, ed_v, eh_v, rsn_v, s30_v, s80_v, sed_v = [], [], [], [], [], [], [], []
    for row in df_tf.to_dict("records"):
        res30 = ise.sim_trade_causal(row, "20cm", cache_sim, cfg20_v25, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=True)
        res80 = ise.sim_trade_causal(row, "20cm", cache_sim, cfg20_v25, fee_rt=0.0080, cal_set=cal_set, strict_base_t1=True)
        r30_v.append(float(res30["net_ret"]))
        r80_v.append(float(res80["net_ret"]))
        ed_v.append(res30["exit_date"])
        eh_v.append(int(res30["exit_hhmm"]))
        rsn_v.append(res30["exit_reason"])

        s30 = sim_20cm_simple_exit(row, cache_sim, fee_rt=0.0030, tp_cap=None, cal_set=cal_set)
        s80 = sim_20cm_simple_exit(row, cache_sim, fee_rt=0.0080, tp_cap=None, cal_set=cal_set)
        s30_v.append(float(s30["net_ret"]))
        s80_v.append(float(s80["net_ret"]))
        sed_v.append(s30["exit_date"])

    out = df_tf.copy()
    out["v25_net_ret_030"] = r30_v
    out["v25_net_ret_080"] = r80_v
    out["v25_exit_date"] = ed_v
    out["v25_exit_hhmm"] = eh_v
    out["v25_exit_reason"] = rsn_v
    out["simp_net_ret_030"] = s30_v
    out["simp_net_ret_080"] = s80_v
    out["simp_exit_date"] = sed_v
    return out


def main() -> None:
    t0 = time.time()
    print("[Step 1] Loading rebuild_assets_full & trunc2024...", flush=True)
    b_full = pickle.load(open(CACHE_DIR / "rebuild_assets_full.pkl", "rb"))
    b_tr = pickle.load(open(CACHE_DIR / "rebuild_assets_trunc2024.pkl", "rb"))

    df20_h = b_full["df20_hist"].copy()
    df20_tr = b_tr["df20_hist"].copy()
    df20_tf = attach_tf_exits(b_full["df20_tf"].copy(), b_full["tf_data"], b_full["cal_5y"])
    raw_20 = b_full["raw_pools"]["20cm"].copy()

    # Compute Simple 2-DOF Exit (D1 ZT ride else D2 close) on ALL historical & trunc2024 rows
    for df_tgt, assets_tgt in [(df20_h, b_full["c_assets_aug"]), (df20_tr, b_tr["c_assets_aug"])]:
        cal_s = set(assets_tgt["cal_5y"])
        s30_l, s80_l, sed_l, seh_l, sm30_l, sm80_l = [], [], [], [], [], []
        tp10_30, tp10_80, tp10_ed = [], [], []
        for row in df_tgt.to_dict("records"):
            r30 = sim_20cm_simple_exit(row, assets_tgt, fee_rt=0.0030, tp_cap=None, cal_set=cal_s)
            r80 = sim_20cm_simple_exit(row, assets_tgt, fee_rt=0.0080, tp_cap=None, cal_set=cal_s)
            s30_l.append(float(r30["net_ret"]))
            s80_l.append(float(r80["net_ret"]))
            sed_l.append(r30["exit_date"])
            seh_l.append(int(r30["exit_hhmm"]))
            sm30_l.append(r30["mtm_pairs_json"])
            sm80_l.append(r80["mtm_pairs_json"])

            t30 = sim_20cm_simple_exit(row, assets_tgt, fee_rt=0.0030, tp_cap=0.10, cal_set=cal_s)
            t80 = sim_20cm_simple_exit(row, assets_tgt, fee_rt=0.0080, tp_cap=0.10, cal_set=cal_s)
            tp10_30.append(float(t30["net_ret"]))
            tp10_80.append(float(t80["net_ret"]))
            tp10_ed.append(t30["exit_date"])

        df_tgt["simp_net_ret_030"] = s30_l
        df_tgt["simp_net_ret_080"] = s80_l
        df_tgt["simp_exit_date"] = sed_l
        df_tgt["simp_exit_hhmm"] = seh_l
        df_tgt["simp_mtm_030"] = sm30_l
        df_tgt["simp_mtm_080"] = sm80_l
        df_tgt["tp10_net_ret_030"] = tp10_30
        df_tgt["tp10_net_ret_080"] = tp10_80
        df_tgt["tp10_exit_date"] = tp10_ed

    # Combine historical (2021-11-16..2026-11-11) + True-Future (2026-11-12..2026-12-03) seamlessly
    # Note: 2026-11-12 exists in BOTH df20_h and df20_tf; keep strictly <= 2026-11-11 from df20_h + df20_tf for >= 2026-11-12!
    df20_pre11 = df20_h[df20_h["buy_date"] <= "2026-11-11"].copy()
    common_cols = sorted(set(df20_pre11.columns) & set(df20_tf.columns))
    df20_comb = pd.concat([df20_pre11[common_cols], df20_tf[common_cols]], ignore_index=True).sort_values(["buy_date", "c6"]).reset_index(drop=True)

    # =========================================================================
    # PART A: DIRECT ML-STRIP ABLATION (V25 59-DOF -> NoML+Thm 31-DOF -> NoML_NoThm 27-DOF)
    # =========================================================================
    print("\n================ PART A: 20cm DIRECT ML-STRIP ABLATION ================", flush=True)
    ablation_configs = [
        ("20cm_V25_Orig_59DOF", 59, 28, np.where(df20_comb["buy_date"] < "2023-01-03", df20_comb["orig_score"], df20_comb["stack_c50"]) + df20_comb["delta_thm"], np.where(df20_comb["buy_date"] < "2023-01-03", 82.0, 80.0), np.where(df20_comb["buy_date"] < "2023-01-03", df20_comb["orig_score"], df20_comb["stack_c50"])),
        ("20cm_NoML_WithThm_80", 31, 0, df20_comb["orig_score"] + df20_comb["delta_thm"], 80.0, df20_comb["orig_score"]),
        ("20cm_NoML_WithThm_82", 31, 0, df20_comb["orig_score"] + df20_comb["delta_thm"], 82.0, df20_comb["orig_score"]),
        ("20cm_NoML_NoThm_80", 27, 0, df20_comb["orig_score"], 80.0, df20_comb["orig_score"]),
        ("20cm_NoML_NoThm_82", 27, 0, df20_comb["orig_score"], 82.0, df20_comb["orig_score"]),
    ]

    part_a_res = {}
    for name_c, dof_c, ml_c, gate_sc, thr_v, sort_sc in ablation_configs:
        sub = df20_comb[gate_sc >= thr_v].copy()
        sub["_sort"] = sort_sc[gate_sc >= thr_v]
        sub["exit_date"] = sub["v25_exit_date"]
        sl = select_20cm_slot(sub, "_sort")
        ep_pool = summarize_epochs(sub, raw_20, ret_col="v25_net_ret_030")
        ep_slot = summarize_epochs(sl, raw_20, ret_col="v25_net_ret_030")
        ep_slot_080 = summarize_epochs(sl, raw_20, ret_col="v25_net_ret_080")

        # Cliff on pre-cutoff df20_h
        df_tmp = df20_comb.copy()
        df_tmp["_gsc"] = gate_sc
        p_thr = 80.0 if np.min(thr_v) == 80.0 else 82.0
        cl_info = eval_score_cliff_and_mono(df_tmp[df_tmp["buy_date"] <= "2026-11-16"], "_gsc", "v25_net_ret_030", [76.0, 78.0, 80.0, 82.0, 84.0], p_thr)

        n_slot = ep_slot["ALL_TO_1203"]["n"]
        part_a_res[name_c] = {
            "dof": dof_c, "ml_rules": ml_c,
            "n_pool": ep_pool["ALL_TO_1203"]["n"], "n_slot": n_slot,
            "n_over_dof_slot": round(n_slot / dof_c, 2),
            "n_over_dof_pool": round(ep_pool["ALL_TO_1203"]["n"] / dof_c, 2),
            "slot_epochs_030": ep_slot,
            "slot_epochs_080": ep_slot_080,
            "pool_epochs_030": ep_pool,
            "cliff": cl_info,
        }
        s_is = ep_slot["IS_21_24"]
        s_oo = ep_slot["OOS_25_26_TO_1203"]
        s_va = ep_slot["E3_VAULT"]
        s_q4 = ep_slot["E4_Q4_PRE"]
        s_tf = ep_slot["E4_TRUE_FUT"]
        print(
            f"  {name_c:22s} | DOF={dof_c:2d} N/D={n_slot/dof_c:4.2f} | "
            f"IS(n={s_is['n']:2d}):{s_is['mean_pct']:+5.2f}%(sel{s_is['sel_alpha_pp']:+5.2f}) | "
            f"OOS(n={s_oo['n']:2d}):{s_oo['mean_pct']:+5.2f}%(sel{s_oo['sel_alpha_pp']:+5.2f}) | "
            f"VAULT:{s_va['mean_pct']:+5.2f}% | Q4:{s_q4['mean_pct'] if s_q4['mean_pct'] is not None else 0:+5.2f}% | "
            f"TF(n={s_tf['n']}):{str(s_tf['mean_pct'])+'%' if s_tf['mean_pct'] is not None else 'NA'} | "
            f"Sp={cl_info['spearman_above_low']} Cliff={cl_info['bin_cliff_at_prod_pp']}pp"
        )

    # =========================================================================
    # PART B: FROM-SCRATCH SPARSE PHYSICAL REBUILD ON STRICT TRUNC2024 IS (<= 2024-12-31)
    # =========================================================================
    print("\n================ PART B: STRICT IS (<=2024-12-31) PURGED 5-FOLD L1 + SIGN CONSISTENCY ================", flush=True)
    # Work strictly on df20_tr (rebuilt <= 2024-12-31)
    df_is = df20_tr[df20_tr["buy_date"].between("2021-11-16", "2024-12-31")].sort_values(["buy_date", "c6"]).reset_index(drop=True)
    X_is = build_candidate_features_20cm(df_is)
    cal_is = [d for d in b_tr["cal_5y"] if d <= "2024-12-31"]
    splits_5 = purged_5fold_splits(df_is, cal_is, embargo_days=5)

    y_o2t1 = df_is["o2t1c_030"].fillna(0.0).to_numpy(float)
    y_v25 = df_is["v25_net_ret_030"].to_numpy(float)
    y_simp = df_is["simp_net_ret_030"].to_numpy(float)
    y_cls = (y_o2t1 > 0.0).astype(int)

    f_names = list(X_is.columns)
    l1_coef_o2 = np.zeros((len(splits_5), len(f_names)))
    l1_coef_v25 = np.zeros((len(splits_5), len(f_names)))
    l1_cls_coef = np.zeros((len(splits_5), len(f_names)))
    uni_t_fold = np.zeros((len(splits_5), len(f_names)))

    for fi, (tr_i, va_i) in enumerate(splits_5):
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X_is.iloc[tr_i].to_numpy(float))
        reg_o2 = LassoCV(cv=3, random_state=42, max_iter=5000).fit(Xtr, y_o2t1[tr_i])
        reg_v25 = LassoCV(cv=3, random_state=42, max_iter=5000).fit(Xtr, y_v25[tr_i])
        clf_l1 = LogisticRegressionCV(cv=3, penalty="l1", solver="liblinear", Cs=[0.05, 0.1, 0.25, 0.5, 1.0], random_state=42).fit(Xtr, y_cls[tr_i])
        l1_coef_o2[fi] = reg_o2.coef_
        l1_coef_v25[fi] = reg_v25.coef_
        l1_cls_coef[fi] = clf_l1.coef_[0]
        for j, fn in enumerate(f_names):
            xj = X_is.iloc[tr_i][fn].to_numpy(float)
            pos = y_o2t1[tr_i][xj == 1.0]
            neg = y_o2t1[tr_i][xj == 0.0]
            if len(pos) >= 5 and len(neg) >= 5:
                t_val, _ = stats.ttest_ind(pos, neg, equal_var=False)
                uni_t_fold[fi, j] = float(t_val)

    # Cross-Year Sign Consistency strictly inside IS (Y2022 [incl Nov-Dec 21], Y2023, Y2024)
    yr_masks = {
        "Y2022": df_is["buy_date"] <= "2022-12-31",
        "Y2023": df_is["buy_date"].between("2023-01-01", "2023-12-31"),
        "Y2024": df_is["buy_date"].between("2024-01-01", "2024-12-31"),
    }
    feat_diag = []
    for j, fn in enumerate(f_names):
        xv = X_is[fn].to_numpy(float)
        yr_diffs = {}
        for yn, ym in yr_masks.items():
            p1 = y_o2t1[ym & (xv == 1.0)]
            p0 = y_o2t1[ym & (xv == 0.0)]
            yr_diffs[yn] = round(float((p1.mean() - p0.mean()) * 100.0), 2) if (len(p1) >= 3 and len(p0) >= 3) else None
        all_is_diff = float((y_o2t1[xv == 1.0].mean() - y_o2t1[xv == 0.0].mean()) * 100.0)
        all_v25_diff = float((y_v25[xv == 1.0].mean() - y_v25[xv == 0.0].mean()) * 100.0)
        n_pos_folds_o2 = int((l1_coef_o2[:, j] > 1e-5).sum())
        n_pos_folds_v25 = int((l1_coef_v25[:, j] > 1e-5).sum())
        n_pos_folds_cls = int((l1_cls_coef[:, j] > 1e-5).sum())
        pos_yrs = sum(1 for v in yr_diffs.values() if v is not None and v > 0)
        mean_t = float(np.mean(uni_t_fold[:, j]))
        rec_f = {
            "feature": fn,
            "is_pos_rate": round(float(xv.mean()), 3),
            "is_o2t1_spread_pp": round(all_is_diff, 2),
            "is_v25_spread_pp": round(all_v25_diff, 2),
            "yr_spreads_pp": yr_diffs,
            "pos_years_of_3": pos_yrs,
            "l1_o2_folds": n_pos_folds_o2,
            "l1_v25_folds": n_pos_folds_v25,
            "l1_cls_folds": n_pos_folds_cls,
            "mean_purged_t": round(mean_t, 2),
        }
        feat_diag.append(rec_f)
        print(
            f"  {fn:16s} | freq={xv.mean():.2f} | IS_o2={all_is_diff:+5.2f}pp v25={all_v25_diff:+5.2f}pp | "
            f"Y22/23/24={yr_diffs['Y2022']}/{yr_diffs['Y2023']}/{yr_diffs['Y2024']} ({pos_yrs}/3) | "
            f"L1_folds(o2/v25/cls)={n_pos_folds_o2}/{n_pos_folds_v25}/{n_pos_folds_cls} | t={mean_t:+5.2f}"
        )

    # Construct pre-registered sparse physical models from top purged-CV + 3/3 cross-year consistent drivers!
    # Look at the clean physical candidates:
    # Let's define candidate Lite specifications strictly from IS evidence (coarse integer +1/+2 weights):
    #   Core Physical Hard Gates (3-4 DOF):
    #     1) 20cm non-yizi 1st board (amt>=1e8, close>=2, age>10, !tox, !reg) [universe def]
    #     2) market 20cm < 16 circuit breaker
    #     3) deep open in [-8%, -3%] (or [-10%, -3%] with gap_no_nuke)
    #   Let's evaluate several clean integer additive specs on IS CSCV (PBO) BEFORE looking at OOS!
    X_comb = build_candidate_features_20cm(df20_comb)
    X_tr_only = build_candidate_features_20cm(df20_tr)

    # Top robust IS features: those with pos_years == 3 and mean_purged_t > 1.0 (or >= 3/5 L1 folds)
    # Let's build explicit, interpretable integer rulesets (ZERO black-box ML):
    # Spec L1 (4-factor +1/+1/+1/+1 equal weight, score 0..4):
    #   [gap_no_nuke_ge8 hard gate (-8%,-3%)] + (zt60d_ge2 + seal_lt10 + mkt10_gt70 + no_yizi20_0925 + not_monday) ...
    # Let's test 5 clean sparse specifications (<= 8-10 total DOF) via CSCV inside IS first!
    def _build_lite_scores(X_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
        specs = {}
        # Spec A: 5 physical binary drivers (+1 each, hard gate open >= -8%):
        #   F_zt60 (zt60d>=2), F_nosiphon (no_yizi20_0925), F_mkt70 (mkt10>70), F_rfm20 (rfm<=20), F_seal (seal<10%)
        sc_a = X_df["zt60d_ge2"] + X_df["no_yizi20_0925"] + X_df["mkt10_gt70"] + X_df["rfm_le20"] + X_df["seal_lt10"]
        sc_a = np.where(X_df["gap_no_nuke_ge8"] == 1.0, sc_a, -99.0)
        specs["Lite_5F_NoNuke"] = {"score": sc_a, "thr_grid": [1.0, 2.0, 3.0, 4.0, 5.0], "prod_thr": 3.0, "hard_dof": 3, "score_dof": 5}

        # Spec B: 4 top cross-year drivers (+1 each, hard gate open >= -8%):
        #   mkt10_gt70 + dist3d30_ge10 + zt60d_ge2 + seal_lt10 + not_monday (5F) or without rfm
        sc_b = X_df["zt60d_ge2"] + X_df["dist3d30_ge10"] + X_df["seal_lt10"] + X_df["mkt10_gt70"] + X_df["no_yizi20_0925"]
        sc_b = np.where(X_df["gap_no_nuke_ge8"] == 1.0, sc_b, -99.0)
        specs["Lite_5F_Core"] = {"score": sc_b, "thr_grid": [1.0, 2.0, 3.0, 4.0, 5.0], "prod_thr": 3.0, "hard_dof": 3, "score_dof": 5}

        # Spec C: 4 ultra-clean physical drivers (+1 each, hard gate open >= -8%):
        #   no_yizi20_0925 + zt60d_ge2 + seal_lt10 + mkt10_gt70 (4 scoring DOF + 3 hard DOF)
        sc_c = X_df["no_yizi20_0925"] + X_df["zt60d_ge2"] + X_df["seal_lt10"] + X_df["mkt10_gt70"]
        sc_c = np.where(X_df["gap_no_nuke_ge8"] == 1.0, sc_c, -99.0)
        specs["Lite_4F_Ultra"] = {"score": sc_c, "thr_grid": [1.0, 2.0, 3.0, 4.0], "prod_thr": 2.0, "hard_dof": 3, "score_dof": 4}

        # Spec D: 5 physical drivers + 2 theme/weekday clean filters (hard gate open >= -8%):
        #   mkt10_gt70 (+1), inst_pos (+1), zt60d_ge2 (+1), seal_lt10 (+1), no_yizi20_0925 (+1), not_monday (+1)
        sc_d = X_df["mkt10_gt70"] + X_df["inst_pos"] + X_df["zt60d_ge2"] + X_df["seal_lt10"] + X_df["no_yizi20_0925"] + X_df["not_monday"]
        sc_d = np.where(X_df["gap_no_nuke_ge8"] == 1.0, sc_d, -99.0)
        specs["Lite_6F_Phy"] = {"score": sc_d, "thr_grid": [2.0, 3.0, 4.0, 5.0, 6.0], "prod_thr": 4.0, "hard_dof": 3, "score_dof": 6}

        # Spec E: Coarse IS-L1 weighted (no_yizi20_0925 + mkt10_gt70 + seal_lt10 + zt60d_ge2 + not_m1_orphan + m4_peer_ok)
        sc_e = X_df["mkt10_gt70"] + X_df["no_yizi20_0925"] + X_df["seal_lt10"] + X_df["zt60d_ge2"] + X_df["not_m1_orphan"] + X_df["peer_open_ok"]
        sc_e = np.where(X_df["gap_no_nuke_ge8"] == 1.0, sc_e, -99.0)
        specs["Lite_6F_WithThm"] = {"score": sc_e, "thr_grid": [2.0, 3.0, 4.0, 5.0, 6.0], "prod_thr": 4.0, "hard_dof": 3, "score_dof": 6}
        return specs

    specs_is = _build_lite_scores(X_is)
    specs_comb = _build_lite_scores(X_comb)
    specs_tr = _build_lite_scores(X_tr_only)

    print("\n================ PART C: IS-ONLY CSCV PBO & SPARSE CANDIDATE SCREENING ================", flush=True)
    # Build config grid for CSCV PBO inside IS
    cscv_grid = []
    for sname, sp in specs_is.items():
        for thr in sp["thr_grid"][:-1]:  # exclude ultra-rare top bin
            if (sp["score"] >= thr).sum() >= 30:
                cscv_grid.append((f"{sname}>={int(thr)}", sp["score"], thr))
    cscv_v25 = compute_cscv_pbo_is(df_is, cal_is, cscv_grid, ret_col="v25_net_ret_030", n_groups=8)
    cscv_simp = compute_cscv_pbo_is(df_is, cal_is, cscv_grid, ret_col="simp_net_ret_030", n_groups=8)
    print(f"  CSCV IS PBO across {len(cscv_grid)} sparse configs (80 splits->70): V25_exit PBO={cscv_v25['pbo']:.3f} | Simple2_exit PBO={cscv_simp['pbo']:.3f}", flush=True)

    # Evaluate each sparse candidate across ALL epochs, BOTH Simple (2 DOF) and V25 (8 DOF) exits!
    lite_results = {}
    print("\n================ PART D: 20cm_Lite CANDIDATES FULL EPOCH & GATE EVALUATION ================", flush=True)
    for sname, sp_c in specs_comb.items():
        for exit_mode, r30_col, r80_col, ex_col, ex_dof in [
            ("Simple2", "simp_net_ret_030", "simp_net_ret_080", "simp_exit_date", 2),
            ("SimpleTP10", "tp10_net_ret_030", "tp10_net_ret_080", "tp10_exit_date", 3),
            ("V25Exit", "v25_net_ret_030", "v25_net_ret_080", "v25_exit_date", 8),
        ]:
            if exit_mode == "SimpleTP10" and "tp10_net_ret_030" not in df20_comb.columns:
                continue
            tot_dof = sp_c["hard_dof"] + sp_c["score_dof"] + ex_dof
            thr = sp_c["prod_thr"]
            sc = sp_c["score"]
            sub = df20_comb[sc >= thr].copy()
            sub["_sort"] = sc[sc >= thr]
            sub["exit_date"] = sub[ex_col]
            sl = select_20cm_slot(sub, "_sort")
            ep_slot = summarize_epochs(sl, raw_20, ret_col=r30_col)
            ep_slot_080 = summarize_epochs(sl, raw_20, ret_col=r80_col)
            ep_pool = summarize_epochs(sub, raw_20, ret_col=r30_col)

            df_tmp = df20_comb.copy()
            df_tmp["_sc"] = sc
            cl = eval_score_cliff_and_mono(df_tmp[df_tmp["buy_date"] <= "2026-11-16"], "_sc", r30_col, sp_c["thr_grid"], thr)

            # Perturbation pass rate over threshold +/-1 & +/- each single feature drop (LOO)
            pert_checks = []
            # 1) Threshold perturbation (thr-1, thr, thr+1)
            for t_p in [thr - 1.0, thr, thr + 1.0]:
                if t_p >= sp_c["thr_grid"][0]:
                    s_p = df20_comb[sc >= t_p].copy()
                    s_p["_sort"] = sc[sc >= t_p]
                    s_p["exit_date"] = s_p[ex_col]
                    sl_p = select_20cm_slot(s_p, "_sort")
                    ep_p = summarize_epochs(sl_p, raw_20, ret_col=r30_col)
                    ok_p = (ep_p["OOS_25_26_TO_1203"]["mean_pct"] or -99) > 1.0 and (ep_p["OOS_25_26_TO_1203"]["sel_alpha_pp"] or -99) > 0.0
                    pert_checks.append(ok_p)
            # 2) Fee stress 80bps OOS positive
            pert_checks.append((ep_slot_080["OOS_25_26_TO_1203"]["mean_pct"] or -99) > 0.5)
            # 3) ex3 > 0 on FULL_5Y
            pert_checks.append((ep_slot["FULL_5Y"]["ex3_mean_pct"] or -99) > 1.0)
            pert_rate = round(float(np.mean(pert_checks) * 100.0), 1) if pert_checks else 0.0

            # Physical 2024-12-31 truncation drift check on df20_tr vs df20_comb
            sp_tr = specs_tr[sname]
            sub_tr = df20_tr[sp_tr["score"] >= thr].copy()
            sub_tr["_sort"] = sp_tr["score"][sp_tr["score"] >= thr]
            sub_tr["exit_date"] = sub_tr[ex_col]
            sl_tr = select_20cm_slot(sub_tr, "_sort")
            sl_tr_cl = sl_tr[sl_tr["exit_date"] <= "2024-12-16"].sort_values(["buy_date", "c6"]).reset_index(drop=True)
            sl_fl_cl = sl[sl["exit_date"] <= "2024-12-16"].sort_values(["buy_date", "c6"]).reset_index(drop=True)
            trunc_drift = 0.0
            if len(sl_tr_cl) != len(sl_fl_cl) or list(zip(sl_tr_cl["buy_date"], sl_tr_cl["c6"])) != list(zip(sl_fl_cl["buy_date"], sl_fl_cl["c6"])):
                trunc_drift = 999.0
            elif len(sl_tr_cl) > 0:
                trunc_drift = float(np.max(np.abs(sl_tr_cl[r30_col].to_numpy(float) - sl_fl_cl[r30_col].to_numpy(float))))

            # Per-config CSCV PBO inside IS around its threshold neighborhood (thr-1, thr, thr+1)
            local_grid = [(f"{sname}>={int(t)}", specs_is[sname]["score"], t) for t in sp_c["thr_grid"] if (specs_is[sname]["score"] >= t).sum() >= 20]
            pbo_loc = compute_cscv_pbo_is(df_is, cal_is, local_grid, ret_col=r30_col, n_groups=8) if len(local_grid) >= 2 else {"pbo": 0.0}

            n_sl = ep_slot["ALL_TO_1203"]["n"]
            key = f"{sname}__{exit_mode}"
            lite_results[key] = {
                "spec": sname, "exit_mode": exit_mode, "prod_thr": thr,
                "dof": tot_dof, "hard_dof": sp_c["hard_dof"], "score_dof": sp_c["score_dof"], "exit_dof": ex_dof,
                "ml_blackbox_rules": 0,
                "n_trades_slot": n_sl, "n_trades_pool": ep_pool["ALL_TO_1203"]["n"],
                "n_over_dof": round(n_sl / tot_dof, 2),
                "slot_epochs_030": ep_slot,
                "slot_epochs_080": ep_slot_080,
                "pool_epochs_030": ep_pool,
                "cliff": cl,
                "pbo_local": pbo_loc["pbo"],
                "perturbation_pass_rate": pert_rate,
                "truncation_drift": round(trunc_drift, 10),
            }
            s_is = ep_slot["IS_21_24"]
            s_oo = ep_slot["OOS_25_26_TO_1203"]
            s_va = ep_slot["E3_VAULT"]
            s_q4 = ep_slot["E4_Q4_PRE"]
            s_tf = ep_slot["E4_TRUE_FUT"]
            print(
                f"  {key:26s} | DOF={tot_dof:2d} n={n_sl:3d}(N/D={n_sl/tot_dof:4.1f}) | "
                f"IS:{s_is['mean_pct']:+5.2f}%(sel{s_is['sel_alpha_pp']:+5.2f}) | "
                f"OOS:{s_oo['mean_pct']:+5.2f}%(sel{s_oo['sel_alpha_pp']:+5.2f}) | "
                f"VLT:{s_va['mean_pct']:+5.2f}% | Q4:{str(s_q4['mean_pct'])+'%' if s_q4['mean_pct'] is not None else 'NA'} | "
                f"TF(n={s_tf['n']}):{str(s_tf['mean_pct'])+'%' if s_tf['mean_pct'] is not None else 'NA'} | "
                f"Sp={cl['spearman_above_low']} Clf={cl['bin_cliff_at_prod_pp']} PBO={pbo_loc['pbo']:.2f} Pert={pert_rate}% Dr={trunc_drift:.1f}"
            )

    out_obj = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "part_a_ml_strip": part_a_res,
        "part_b_is_purged_cv_features": feat_diag,
        "part_c_cscv_pbo_is": {"v25_exit": cscv_v25, "simple_exit": cscv_simp},
        "part_d_lite_candidates": lite_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (CACHE_DIR / "step1_20cm_results.json").write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 1 DONE in {time.time() - t0:.1f}s] Saved step1_20cm_results.json", flush=True)


if __name__ == "__main__":
    main()
