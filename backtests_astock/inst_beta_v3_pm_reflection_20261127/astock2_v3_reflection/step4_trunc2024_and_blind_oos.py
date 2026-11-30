#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_trunc2024_and_blind_oos.py
1) Scores locked V3.0 Reflection spec for BOTH `trunc2024` (<= 2024-12-31) AND `full` (<= 2026-11-26)
   in 4 low-RSS (<1.3 GB) chunks each.
2) Verifies strict 2024-12-31 physical truncation zero-leakage (`max_abs_diff == 0.0`, `top10_mm == 0`)
   across PM-PIT matrices, W0-3 matrices, Macro/Beta Gates, and all 4 scorecards S1..S4.
3) Runs ONE-SHOT ZERO-TUNING BLIND OOS TEST on `2024-01-02 .. 2026-11-26` (plus 30bps & 50bps stress),
   contrasting V2.1 Baseline, P3 Baseline, and V3.0 Reflection (Relay4S, Core2Sat1, Relay_S1S3, S1..S4, 85/15 BJ30cm).
4) Inspects all 5 mandatory 2024-2026 scenarios & outputs `blind_oos_2024_2026_trades.csv`.
"""
from __future__ import annotations
import os, sys, gc, json, time, argparse, subprocess
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"

REF_DIR = os.path.dirname(os.path.abspath(__file__))
if REF_DIR not in sys.path:
    sys.path.insert(0, REF_DIR)

from v3_reflection_engine import (
    INST_ROOT, A2_V2_DIR, P1_DIR, P3_DIR, W3_CACHE, W2B_MMAP, OUT_DIR, REF_CACHE,
    STRAT_IDS_REF, ReflectionMarketArrays, build_reflection_gates, get_wide_rail_exit_cfgs,
    prep_pm_w03_cache, open_feature_handles_ref, score_day_reflection,
    score_variant_chunk_to_npz, merge_variant_chunks, get_grid_meta, check_mem, rss_mb,
)
from exit_engine_v2 import simulate_portfolio_v2, E7_CHAMPION_DEFAULTS
from exit_engine_v3 import simulate_pure_strategy_v3, simulate_priority_relay_v3

V21_SCORE_DIR = f"{INST_ROOT}/v2_upgrade/p4_v21_final/_cache/scores_v21"
P3_SCORE_DIR = f"{P3_DIR}/_cache/scores_v3"
MON_DIR = f"{INST_ROOT}/monday_ib1_20261130"
P1_VALVE_PARQ = f"{INST_ROOT}/v2_upgrade/p1_beta_valve/beta_valve_v2_pit.parquet"

SCORE_FULL_DIR = f"{REF_CACHE}/scores_full"
SCORE_TR24_DIR = f"{REF_CACHE}/scores_tr24"
PM_FULL_DIR = f"{REF_CACHE}/pm_w03_full"
PM_TR24_DIR = f"{REF_CACHE}/pm_w03_tr24"


def run_trunc_2024_check() -> dict:
    meta = get_grid_meta()
    dates = meta["dates_ev"]
    t_cut = int(np.searchsorted(dates, "2024-12-31", side="right")) - 1
    assert str(dates[t_cut]) == "2024-12-31"
    T_tr = t_cut + 1

    # 1) Check PM-PIT & W0-3 matrices exact 0.0 parity
    mat_diffs = {}
    for k in ("pm_hold", "pm_add", "pm_wchg", "pm_sw2_rk", "sw2_lmr", "sw2_rl", "sw2_il", "sw2_gold", "sw2_mz", "flash_avail", "retail_avail", "unipolar_day"):
        a_f = np.load(f"{PM_FULL_DIR}/full__{k}.npy", mmap_mode="r")[:T_tr].astype(np.float64)
        a_t = np.load(f"{PM_TR24_DIR}/tr24__{k}.npy", mmap_mode="r")[:T_tr].astype(np.float64)
        nm = int(np.sum(np.isnan(a_f) != np.isnan(a_t)))
        assert nm == 0, f"NaN mismatch in {k}: {nm}"
        both = np.isfinite(a_f) & np.isfinite(a_t)
        d = float(np.max(np.abs(a_f[both] - a_t[both]))) if np.any(both) else 0.0
        mat_diffs[k] = d

    # 2) Check reflection gates exact 0.0 parity
    mkt_f = ReflectionMarketArrays(meta, cutoff_date=None)
    mkt_t = ReflectionMarketArrays(meta, cutoff_date="2024-12-31")
    uni_f = np.load(f"{PM_FULL_DIR}/full__unipolar_day.npy")
    uni_t = np.load(f"{PM_TR24_DIR}/tr24__unipolar_day.npy")
    g_f = build_reflection_gates(mkt_f.dates, mkt_f.gates_df, uni_f, True)
    g_t = build_reflection_gates(mkt_t.dates, mkt_t.gates_df, uni_t, True)
    for sid in STRAT_IDS_REF:
        d_g = int(np.sum(g_f[sid][:T_tr] != g_t[sid][:T_tr]))
        mat_diffs[f"gate_{sid}"] = float(d_g)
    del mkt_f, mkt_t
    gc.collect()

    # 3) Check score_day_reflection across 29 sample dates (last 20 days of 2024 + historic dates)
    tickers = meta["tickers_2b"]
    is_kcb = np.array([tk.startswith(("688", "689")) for tk in tickers], dtype=bool)
    is_cyb = np.array([tk.startswith(("300", "301")) for tk in tickers], dtype=bool)
    i20_idx = int(np.searchsorted(dates, "2020-08-24"))

    h_f = open_feature_handles_ref(meta, cutoff_date=None, pm_w03_dir=PM_FULL_DIR, pm_w03_tag="full")
    h_t = open_feature_handles_ref(meta, cutoff_date="2024-12-31", pm_w03_dir=PM_TR24_DIR, pm_w03_tag="tr24")

    sample_ts = sorted(set(
        list(range(max(0, t_cut - 19), t_cut + 1))
        + [int(np.searchsorted(dates, d)) for d in (
            "2016-06-15", "2018-10-19", "2019-03-04", "2020-07-06",
            "2021-07-15", "2022-04-27", "2023-05-12", "2024-02-06", "2024-09-24"
        )]
    ))
    cfg = {"use_r1_pm_fresh": True, "use_r2_w03_lmr": True, "use_cninfo_gates": False}
    sc_diffs = {sid: 0.0 for sid in STRAT_IDS_REF}
    top10_mm = 0

    saved_full = {}
    for sid in STRAT_IDS_REF:
        z = np.load(f"{SCORE_FULL_DIR}/v3ref__{sid}.npz")
        c_a, s_a, ptr = z["cols"], z["scores"], z["ptr"]
        saved_full[sid] = [(c_a[ptr[t]:ptr[t + 1]], s_a[ptr[t]:ptr[t + 1]]) for t in range(len(dates))]

    for t in sample_ts:
        _, ff = score_day_reflection(h_f, meta, is_kcb, is_cyb, i20_idx, t, cfg, top_k=30)
        ct, ft = score_day_reflection(h_t, meta, is_kcb, is_cyb, i20_idx, t, cfg, top_k=30)
        for sid in STRAT_IDS_REF:
            sc_diffs[sid] = max(sc_diffs[sid], float(np.max(np.abs(ff[sid] - ft[sid]))))
            sv_c, sv_s = saved_full[sid][t]
            tr_c, tr_s = ct[sid]
            if not (np.array_equal(sv_c[:10], tr_c[:10]) and np.allclose(sv_s[:10], tr_s[:10], atol=0.0)):
                top10_mm += 1

    max_all = max(max(mat_diffs.values()), max(sc_diffs.values()))
    assert max_all == 0.0 and top10_mm == 0, f"TRUNCATION FAIL! mat={mat_diffs}, sc={sc_diffs}, mm={top10_mm}"
    proof = {
        "cutoff_date": "2024-12-31",
        "checked_days": len(sample_ts),
        "max_abs_diff_all": max_all,
        "per_strategy_score_diff": sc_diffs,
        "matrix_and_gate_diffs": mat_diffs,
        "top10_order_mismatches": top10_mm,
        "status": "PASS",
    }
    with open(f"{REF_CACHE}/trunc_20241231_reflection_proof.json", "w", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)
    check_mem("trunc_20241231_check", limit_mb=1750.0)
    print(f"[TRUNC 2024-12-31 PASS] checked={len(sample_ts)} days | max_abs_diff={max_all:.6f} | top10_mm={top10_mm}", flush=True)
    return proof


def calc_era_metrics_full(sim_res: dict, mkt: ReflectionMarketArrays, csi500_c: np.ndarray, start: str, end: str, n_slots: int) -> dict:
    dates = mkt.dates
    idx = np.flatnonzero((dates >= start) & (dates <= end))
    if len(idx) < 5:
        return {}
    i0, i1 = int(idx[0]), int(idx[-1])
    nav = sim_res["nav"]
    base_nav = nav[i0 - 1] if i0 > 0 else 1.0
    sub_nav = nav[i0:i1 + 1] / max(base_nav, 1e-12)
    tot = float(sub_nav[-1] - 1.0)
    n_days = len(sub_nav)
    yrs = n_days / 242.0
    cagr = float((max(sub_nav[-1], 1e-6)) ** (1.0 / yrs) - 1.0)
    d_rets = np.empty(n_days, dtype=np.float64)
    d_rets[0] = nav[i0] / max(base_nav, 1e-12) - 1.0
    d_rets[1:] = nav[i0 + 1:i1 + 1] / np.maximum(nav[i0:i1], 1e-12) - 1.0
    sd = float(np.std(d_rets, ddof=1))
    sharpe = float(np.mean(d_rets) / sd * np.sqrt(242.0)) if sd > 1e-9 else 0.0
    pk = np.maximum.accumulate(np.concatenate(([1.0], sub_nav)))
    mdd = float(np.min(np.concatenate(([1.0], sub_nav)) / pk - 1.0))
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-6 else 0.0
    exp = float((sim_res["active_days"][i0:i1 + 1] > 0).mean() * 100.0)

    tr = sim_res["trades"]
    tr_e = tr[(tr["entry_t"] >= i0) & (tr["entry_t"] <= i1)].copy() if (tr is not None and not tr.empty) else pd.DataFrame()
    if len(tr_e) > 0:
        r_arr = tr_e["ret"].to_numpy(dtype=np.float64)
        wins, losses = r_arr[r_arr > 0], r_arr[r_arr <= 0]
        win_p = float((r_arr > 0).mean() * 100.0)
        pay = float(wins.mean() / abs(losses.mean())) if len(wins) > 0 and len(losses) > 0 and abs(losses.mean()) > 1e-9 else np.nan
        rs = np.sort(r_arr)
        ex1 = float(np.prod(1.0 + rs[:-1] / float(n_slots)) - 1.0) if len(rs) > 1 else 0.0
        ex2 = float(np.prod(1.0 + rs[:-2] / float(n_slots)) - 1.0) if len(rs) > 2 else ex1
        avg_hold = float(tr_e["hold_days"].mean())
    else:
        win_p, pay, ex1, ex2, avg_hold = 0.0, np.nan, 0.0, 0.0, 0.0

    c300 = mkt.bm["csi300_close"]
    b300 = float(c300[i1] / max(c300[i0 - 1] if i0 > 0 else mkt.bm["csi300_open"][i0], 1e-9) - 1.0)
    b500 = float(csi500_c[i1] / max(csi500_c[i0 - 1] if i0 > 0 else csi500_c[i0], 1e-9) - 1.0)
    return {
        "tot_ret_pct": round(tot * 100.0, 2),
        "ex_csi300_pct": round((tot - b300) * 100.0, 2),
        "ex_csi500_pct": round((tot - b500) * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "mdd_pct": round(mdd * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
        "exposure_pct": round(exp, 1),
        "n_trades": int(len(tr_e)),
        "win_pct": round(win_p, 1),
        "payoff": round(pay, 2) if np.isfinite(pay) else None,
        "avg_hold_d": round(avg_hold, 1),
        "ex_top1_pct": round(ex1 * 100.0, 2),
        "ex_top2_pct": round(ex2 * 100.0, 2),
    }


def _comb_85_15(sim_main: dict, dates_main: np.ndarray, d_bj: pd.DataFrame) -> dict:
    nm = np.zeros_like(sim_main["nav"])
    nm[1:] = sim_main["nav"][1:] / sim_main["nav"][:-1] - 1.0
    bj_r, bj_on = {}, {}
    if not d_bj.empty:
        nc = d_bj["nav_close"].to_numpy(float)
        dts = d_bj["date"].to_numpy(str)
        npos = d_bj["n_pos"].to_numpy(int)
        sws = d_bj["sw"].to_numpy(int)
        br = np.zeros_like(nc)
        br[1:] = nc[1:] / np.maximum(nc[:-1], 1e-12) - 1.0
        for d, rv, npv, swv in zip(dts, br, npos, sws):
            bj_r[str(d)] = float(rv)
            bj_on[str(d)] = int(npv > 0 or swv > 0)
    cr = np.zeros_like(nm)
    act = np.array(sim_main["active_days"], copy=True)
    for t, ds in enumerate(dates_main):
        if bj_on.get(str(ds), 0) > 0:
            cr[t] = 0.85 * nm[t] + 0.15 * bj_r.get(str(ds), 0.0)
            act[t] = max(int(act[t]), 1)
        else:
            cr[t] = nm[t]
    return {"nav": np.cumprod(1.0 + cr), "active_days": act, "trades": sim_main["trades"]}


ERAS_OOS = [
    ("Train_16_23", "2016-01-04", "2023-12-29"),
    ("BlindOOS_24_26", "2024-01-02", "2026-11-26"),
    ("OOS_2024", "2024-01-02", "2024-12-31"),
    ("OOS_25_26", "2025-01-02", "2026-11-26"),
    ("YTD_2026", "2026-01-05", "2026-11-26"),
    ("Full_10Y_16_26", "2016-01-04", "2026-11-26"),
]


def _load_names_and_sw(meta: dict) -> tuple[dict[str, str], dict[int, tuple[str, str]]]:
    names: dict[str, str] = {}
    sm_path = f"{W3_CACHE}/stock_names_map.json"
    if os.path.exists(sm_path):
        with open(sm_path, encoding="utf-8") as f:
            for k, v in json.load(f).items():
                names[str(k).zfill(6)] = str(v)
    tf_path = f"{MON_DIR}/today_20261127_features.parquet"
    if os.path.exists(tf_path):
        tf = pd.read_parquet(tf_path, columns=["c6", "name"])
        for r in tf.itertuples(index=False):
            names[str(r.c6).zfill(6)] = str(r.name)

    with open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
    sw_l2 = np.load(f"{W2B_MMAP}/raw/sw_l2.npy", mmap_mode="r")[meta["i0_2b"]:]
    sw_l3 = np.load(f"{W2B_MMAP}/raw/sw_l3.npy", mmap_mode="r")[meta["i0_2b"]:]
    last_l2 = np.asarray(sw_l2[-1], dtype=np.int32)
    last_l3 = np.asarray(sw_l3[-1], dtype=np.int32)
    sw_by_j = {
        j: (
            vocab["sw2"][int(last_l2[j])] if 0 <= int(last_l2[j]) < len(vocab["sw2"]) else "未知",
            vocab["sw3"][int(last_l3[j])] if 0 <= int(last_l3[j]) < len(vocab["sw3"]) else "未知",
        )
        for j in range(meta["N"])
    }
    return names, sw_by_j


def _load_csi500(dates: np.ndarray, extra_cols: list[str] | None = None) -> tuple[np.ndarray, pd.DataFrame]:
    cols = ["date", "csi500_close"] + (extra_cols or [])
    a2_vp = pd.read_parquet(f"{A2_V2_DIR}/macro_trend_beta_valve_v2_pit.parquet", columns=cols)
    a2_m = pd.DataFrame({"date": dates}).merge(a2_vp, on="date", how="left")
    csi500_c = a2_m["csi500_close"].ffill().to_numpy(np.float64)
    return csi500_c, a2_m


def _record_sim(
    summary_rows: list[dict],
    oos_trades_list: list[pd.DataFrame],
    model_lbl: str,
    sl: int,
    cbps: int,
    sim_o: dict,
    mkt,
    csi500_c: np.ndarray,
    meta: dict,
    names: dict[str, str],
    sw_by_j: dict[int, tuple[str, str]],
    collect_oos: bool = True,
) -> None:
    dates = mkt.dates
    for ek, es, ee in ERAS_OOS:
        m = calc_era_metrics_full(sim_o, mkt, csi500_c, es, ee, sl)
        if m:
            summary_rows.append({"model": model_lbl, "slots": sl, "cost_bps": cbps, "era": ek, **m})
    if collect_oos and cbps == 30:
        tr = sim_o["trades"]
        if tr is not None and not tr.empty:
            tr_o = tr[tr["entry_t"].map(lambda x: dates[int(x)] >= "2024-01-02")].copy()
            if not tr_o.empty:
                tr_o["model"] = model_lbl
                tr_o["sub_strategy"] = tr_o["sub_strategy"] if "sub_strategy" in tr_o.columns else model_lbl
                tr_o["c6"] = tr_o["j"].map(lambda j: str(meta["codes_2b"][int(j)]))
                tr_o["name"] = tr_o["c6"].map(lambda c: names.get(c, ""))
                tr_o["sw2"] = tr_o["j"].map(lambda j: sw_by_j[int(j)][0])
                tr_o["sw3"] = tr_o["j"].map(lambda j: sw_by_j[int(j)][1])
                tr_o["buy_date"] = tr_o["entry_t"].map(lambda x: str(dates[int(x)]))
                tr_o["sell_date"] = tr_o["exit_t"].map(lambda x: str(dates[int(x)]))
                tr_o["ret_pct"] = (tr_o["ret"] * 100.0).round(2)
                tr_o["peak_ret_pct"] = (tr_o["peak_ret"] * 100.0).round(2) if "peak_ret" in tr_o.columns else np.nan
                tr_o["entry_score"] = tr_o["entry_score"].round(2)
                tr_o["entry_gap_pct"] = (tr_o["entry_gap"] * 100.0).round(2)
                oos_trades_list.append(tr_o[[
                    "model", "sub_strategy", "c6", "name", "sw2", "sw3",
                    "buy_date", "sell_date", "hold_days", "ret_pct", "peak_ret_pct",
                    "reason", "entry_score", "entry_gap_pct",
                ]])


def _load_npz_cands(path: str, T_e: int) -> list[tuple[np.ndarray, np.ndarray]]:
    with np.load(path) as z:
        cols = z["cols"]
        scores = z["scores"]
        ptr = z["ptr"]
    return [(cols[ptr[t]:ptr[t + 1]], scores[ptr[t]:ptr[t + 1]]) for t in range(T_e)]


def _load_v3r_specs() -> tuple[dict, dict, ReflectionMarketArrays, dict]:
    spec = json.load(open(f"{OUT_DIR}/v3_locked_spec_20231231.json", encoding="utf-8"))
    meta = get_grid_meta()
    mkt = ReflectionMarketArrays(meta, cutoff_date=None)
    T_e = mkt.T_e
    top_v3r = {sid: _load_npz_cands(f"{SCORE_FULL_DIR}/v3ref__{sid}.npz", T_e) for sid in STRAT_IDS_REF}
    uni_day = np.load(f"{PM_FULL_DIR}/full__unipolar_day.npy")
    gates_v3r = build_reflection_gates(mkt.dates, mkt.gates_df, uni_day, use_r3_gates=True)
    ex_v3r = get_wide_rail_exit_cfgs(use_r4_wide_rail=True)
    specs_v3r = {
        sid: {
            "cands": top_v3r[sid], "gate": gates_v3r[sid],
            "min_score": float(spec["entry_floors"][sid]),
            "gap_lo": float(spec["gap_gates"][sid][0]), "gap_hi": float(spec["gap_gates"][sid][1]),
            "exit_cfg": ex_v3r[sid],
        }
        for sid in STRAT_IDS_REF
    }
    return spec, meta, mkt, specs_v3r


def run_blind_oos_v21() -> None:
    """Subprocess V21: Base_V21_Router (<1.75 GB RSS)."""
    t0 = time.time()
    from exit_engine_v2 import MarketArraysV2
    meta = get_grid_meta()
    mkt = MarketArraysV2(meta)
    T_e = mkt.T_e
    csi500_c, a2_m = _load_csi500(mkt.dates, ["v2_fusion_p1_a2"])
    v2_fus = (a2_m["v2_fusion_p1_a2"].fillna(0).to_numpy() > 0.5)
    names, sw_by_j = _load_names_and_sw(meta)

    top_v21 = _load_npz_cands(f"{V21_SCORE_DIR}/Regime_Router_top30.npz", T_e)
    mat_v21 = np.load(f"{V21_SCORE_DIR}/Regime_Router_mat.npy", mmap_mode="r")

    summary_rows, oos_trades_list = [], []
    for cbps, bc, sc in [(30, 0.00125, 0.00175), (50, 0.00225, 0.00275)]:
        sim_v21 = simulate_portfolio_v2(
            mkt, top_v21, mat_v21, v2_fus, n_slots=3,
            exit_mode="E7_Hybrid_Champion", gap_lo=-0.03, gap_hi=0.04, min_score_entry=65.0,
            buy_cost=bc, sell_cost=sc, exit_params=dict(E7_CHAMPION_DEFAULTS),
            valve_cash_exit=True, valve_off_confirm_days=1,
        )
        _record_sim(summary_rows, oos_trades_list, "Base_V21_Router", 3, cbps, sim_v21, mkt, csi500_c, meta, names, sw_by_j)

    pd.DataFrame(summary_rows).to_csv(f"{REF_CACHE}/part_v21_summary.csv", index=False)
    pd.concat(oos_trades_list, ignore_index=True).to_csv(f"{REF_CACHE}/part_v21_trades.csv", index=False)
    check_mem("blind_oos_v21", limit_mb=1750.0)
    print(f"[OOS PART V21 PASS] elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)


def run_blind_oos_p3() -> None:
    """Subprocess P3: Base_P3_Relay (<1.75 GB RSS)."""
    t0 = time.time()
    meta = get_grid_meta()
    mkt = ReflectionMarketArrays(meta, cutoff_date=None)
    T_e = mkt.T_e
    csi500_c, _ = _load_csi500(mkt.dates)
    names, sw_by_j = _load_names_and_sw(meta)

    top_p3 = {sid: _load_npz_cands(f"{P3_SCORE_DIR}/{sid}_top30.npz", T_e) for sid in STRAT_IDS_REF}
    gates_p3 = build_reflection_gates(mkt.dates, mkt.gates_df, np.zeros(T_e, dtype=bool), use_r3_gates=False)
    ex_p3 = get_wide_rail_exit_cfgs(use_r4_wide_rail=False)
    p3_spec = json.load(open(f"{P3_DIR}/v3_pure_scorecards_spec.json", encoding="utf-8"))
    specs_p3 = {
        sid: {
            "cands": top_p3[sid], "gate": gates_p3[sid],
            "min_score": float(p3_spec["winning_independent_configs"][sid]["min_score_entry"]),
            "gap_lo": -0.03, "gap_hi": 0.04 if sid == "S3_PolicyEvent" else 0.045, "exit_cfg": ex_p3[sid],
        }
        for sid in STRAT_IDS_REF
    }

    summary_rows, oos_trades_list = [], []
    for cbps, bc, sc in [(30, 0.00125, 0.00175), (50, 0.00225, 0.00275)]:
        sim_p3 = simulate_priority_relay_v3(
            mkt, p3_spec["priority_order"], specs_p3, n_slots=3,
            buy_cost=bc, sell_cost=sc, relay_name="Base_P3_Relay",
        )
        _record_sim(summary_rows, oos_trades_list, "Base_P3_Relay", 3, cbps, sim_p3, mkt, csi500_c, meta, names, sw_by_j)

    pd.DataFrame(summary_rows).to_csv(f"{REF_CACHE}/part_p3_summary.csv", index=False)
    pd.concat(oos_trades_list, ignore_index=True).to_csv(f"{REF_CACHE}/part_p3_trades.csv", index=False)
    check_mem("blind_oos_p3", limit_mb=1750.0)
    print(f"[OOS PART P3 PASS] elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)


def run_blind_oos_bj() -> None:
    """Subprocess BJ: S6_BJ30cm satellite without MarketArrays (<1.75 GB RSS)."""
    t0 = time.time()
    meta = get_grid_meta()
    names, _ = _load_names_and_sw(meta)
    a2_vp = pd.read_parquet(f"{A2_V2_DIR}/macro_trend_beta_valve_v2_pit.parquet")

    sys.path.insert(0, f"{INST_ROOT}/v2_upgrade/astock2_v2_track")
    from ib6_v2_engine import compute_bj30_scores, compute_bj30_switches, simulate_bj30_portfolio
    from step3_backtest_ib6_v2 import build_cand_dict, build_exec_map
    feat_bj = pd.read_parquet(f"{A2_V2_DIR}/_cache/bj30_features_full.parquet")
    ex_bj = pd.read_parquet(f"{A2_V2_DIR}/_cache/bj30_exec_full.parquet")
    p1_s = pd.read_parquet(P1_VALVE_PARQ, columns=["date", "valve_e", "valve_e_30cm"])
    valve_bj = a2_vp.merge(p1_s, on="date", how="left")
    sc_bj = compute_bj30_scores(feat_bj, min_amt20=0.5)
    sw_bj = compute_bj30_switches(valve_bj)
    d_bj, tr_bj = simulate_bj30_portfolio(
        sw_bj["date"].tolist(), dict(zip(sw_bj["date"], sw_bj["sw_a2_ma10_esc"].astype(int))),
        dict(zip(sw_bj["date"], sw_bj["bj_escape_lock"].astype(int))),
        build_cand_dict(sc_bj, "ib6_v2_score"), build_exec_map(ex_bj),
        2, "Trail_15pct", 0.0040, 0.0, True, True,
    )
    d_bj.to_parquet(f"{REF_CACHE}/bj30_nav_tmp.parquet", index=False)

    bj_trades = pd.DataFrame()
    if not tr_bj.empty:
        tr_bj_oos = tr_bj[tr_bj["entry_dt"] >= "2024-01-02"].copy()
        if not tr_bj_oos.empty:
            tr_bj_oos["model"] = "S6_BJ30cm"
            tr_bj_oos["sub_strategy"] = "S6_BJ30cm"
            tr_bj_oos["c6"] = tr_bj_oos["c6"].astype(str).str.zfill(6)
            tr_bj_oos["name"] = tr_bj_oos["c6"].map(lambda c: names.get(c, ""))
            tr_bj_oos["sw2"] = "北交所30cm"
            tr_bj_oos["sw3"] = "北交所30cm"
            tr_bj_oos["buy_date"] = tr_bj_oos["entry_dt"]
            tr_bj_oos["sell_date"] = tr_bj_oos["exit_dt"]
            tr_bj_oos["ret_pct"] = (tr_bj_oos["net_ret"] * 100.0).round(2)
            tr_bj_oos["peak_ret_pct"] = np.nan
            tr_bj_oos["reason"] = tr_bj_oos["exit_reason"]
            tr_bj_oos["entry_score"] = tr_bj_oos["score_at_entry"].round(2)
            tr_bj_oos["entry_gap_pct"] = np.nan
            bj_trades = tr_bj_oos[[
                "model", "sub_strategy", "c6", "name", "sw2", "sw3",
                "buy_date", "sell_date", "hold_days", "ret_pct", "peak_ret_pct",
                "reason", "entry_score", "entry_gap_pct",
            ]]
    bj_trades.to_csv(f"{REF_CACHE}/part_bj_trades.csv", index=False)
    check_mem("blind_oos_bj", limit_mb=1750.0)
    print(f"[OOS PART BJ PASS] elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)


def run_blind_oos_v3ref_port() -> None:
    """Subprocess V3REF_PORT: V3Ref_Relay_4S, Relay_S1S3, Core2Sat1 + 85/15 BJ blends (<1.75 GB RSS)."""
    t0 = time.time()
    spec, meta, mkt, specs_v3r = _load_v3r_specs()
    csi500_c, _ = _load_csi500(mkt.dates)
    names, sw_by_j = _load_names_and_sw(meta)

    summary_rows, oos_trades_list = [], []
    relay4_30 = relays13_30 = core2sat1_30 = None
    for cbps, bc, sc in [(30, 0.00125, 0.00175), (50, 0.00225, 0.00275)]:
        sim_r4 = simulate_priority_relay_v3(
            mkt, spec["priority_order_4s"], specs_v3r, n_slots=3,
            buy_cost=bc, sell_cost=sc, relay_name="V3Ref_Relay_4S",
        )
        if cbps == 30:
            relay4_30 = sim_r4
        _record_sim(summary_rows, oos_trades_list, "V3Ref_Relay_4S", 3, cbps, sim_r4, mkt, csi500_c, meta, names, sw_by_j)

        sim_s13 = simulate_priority_relay_v3(
            mkt, spec["priority_order_s1s3"], specs_v3r, n_slots=3,
            buy_cost=bc, sell_cost=sc, relay_name="V3Ref_Relay_S1S3",
        )
        if cbps == 30:
            relays13_30 = sim_s13
        _record_sim(summary_rows, oos_trades_list, "V3Ref_Relay_S1S3", 3, cbps, sim_s13, mkt, csi500_c, meta, names, sw_by_j)

        sp1 = specs_v3r["S1_GrowthMainline"]
        sim_c2 = simulate_pure_strategy_v3(
            mkt, sp1["cands"], sp1["gate"], sp1["exit_cfg"], n_slots=2,
            min_score_entry=sp1["min_score"], gap_lo=sp1["gap_lo"], gap_hi=sp1["gap_hi"],
            buy_cost=bc, sell_cost=sc, strat_name="Core2_S1",
        )
        sim_st1 = simulate_priority_relay_v3(
            mkt, ["S3_PolicyEvent", "S4_FreshFaceRotation", "S2_CycleEnergyAero"], specs_v3r,
            n_slots=1, buy_cost=bc, sell_cost=sc, relay_name="Sat1",
        )
        r_c2 = np.zeros_like(sim_c2["nav"]); r_c2[1:] = sim_c2["nav"][1:] / sim_c2["nav"][:-1] - 1.0
        r_s1 = np.zeros_like(sim_st1["nav"]); r_s1[1:] = sim_st1["nav"][1:] / sim_st1["nav"][:-1] - 1.0
        tr_cs = pd.concat([sim_c2["trades"], sim_st1["trades"]], ignore_index=True)
        sim_cs = {"nav": np.cumprod(1.0 + (2.0 / 3.0) * r_c2 + (1.0 / 3.0) * r_s1), "active_days": sim_c2["active_days"] + sim_st1["active_days"], "trades": tr_cs}
        if cbps == 30:
            core2sat1_30 = sim_cs
        _record_sim(summary_rows, oos_trades_list, "V3Ref_Core2Sat1", 3, cbps, sim_cs, mkt, csi500_c, meta, names, sw_by_j)

    d_bj = pd.read_parquet(f"{REF_CACHE}/bj30_nav_tmp.parquet")
    _record_sim(summary_rows, oos_trades_list, "V3Ref_Relay4S_85_S6BJ15", 3, 30, _comb_85_15(relay4_30, mkt.dates, d_bj), mkt, csi500_c, meta, names, sw_by_j, collect_oos=False)
    _record_sim(summary_rows, oos_trades_list, "V3Ref_RelayS1S3_85_S6BJ15", 3, 30, _comb_85_15(relays13_30, mkt.dates, d_bj), mkt, csi500_c, meta, names, sw_by_j, collect_oos=False)
    _record_sim(summary_rows, oos_trades_list, "V3Ref_Core2Sat1_85_S6BJ15", 3, 30, _comb_85_15(core2sat1_30, mkt.dates, d_bj), mkt, csi500_c, meta, names, sw_by_j, collect_oos=False)

    pd.DataFrame(summary_rows).to_csv(f"{REF_CACHE}/part_v3port_summary.csv", index=False)
    pd.concat(oos_trades_list, ignore_index=True).to_csv(f"{REF_CACHE}/part_v3port_trades.csv", index=False)
    check_mem("blind_oos_v3ref_port", limit_mb=1750.0)
    print(f"[OOS PART V3REF_PORT PASS] elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)


def run_blind_oos_v3ref_solo() -> None:
    """Subprocess V3REF_SOLO: Standalone V3Ref S1..S4 (<1.75 GB RSS)."""
    t0 = time.time()
    spec, meta, mkt, specs_v3r = _load_v3r_specs()
    csi500_c, _ = _load_csi500(mkt.dates)
    names, sw_by_j = _load_names_and_sw(meta)

    summary_rows, oos_trades_list = [], []
    for cbps, bc, sc in [(30, 0.00125, 0.00175), (50, 0.00225, 0.00275)]:
        for sid in STRAT_IDS_REF:
            sp = specs_v3r[sid]
            sim_s = simulate_pure_strategy_v3(
                mkt, sp["cands"], sp["gate"], sp["exit_cfg"], n_slots=3,
                min_score_entry=sp["min_score"], gap_lo=sp["gap_lo"], gap_hi=sp["gap_hi"],
                buy_cost=bc, sell_cost=sc, strat_name=sid,
            )
            _record_sim(summary_rows, oos_trades_list, f"V3Ref_{sid}", 3, cbps, sim_s, mkt, csi500_c, meta, names, sw_by_j)

    pd.DataFrame(summary_rows).to_csv(f"{REF_CACHE}/part_v3solo_summary.csv", index=False)
    pd.concat(oos_trades_list, ignore_index=True).to_csv(f"{REF_CACHE}/part_v3solo_trades.csv", index=False)
    check_mem("blind_oos_v3ref_solo", limit_mb=1750.0)
    print(f"[OOS PART V3REF_SOLO PASS] elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)


def merge_blind_oos_outputs() -> None:
    """Merge V21, P3, BJ, V3REF_PORT, V3REF_SOLO outputs & build 5-scenario audit (<200 MB RSS)."""
    t0 = time.time()
    sum_parts = [
        pd.read_csv(f"{REF_CACHE}/{fn}")
        for fn in ("part_v21_summary.csv", "part_p3_summary.csv", "part_v3port_summary.csv", "part_v3solo_summary.csv")
    ]
    df_sum = pd.concat(sum_parts, ignore_index=True)
    df_sum.to_csv(f"{REF_CACHE}/blind_oos_summary.csv", index=False, encoding="utf-8-sig")

    tr_parts = []
    for fn in ("part_v21_trades.csv", "part_p3_trades.csv", "part_bj_trades.csv", "part_v3port_trades.csv", "part_v3solo_trades.csv"):
        p = f"{REF_CACHE}/{fn}"
        if os.path.exists(p) and os.path.getsize(p) > 5:
            df_t = pd.read_csv(p)
            if not df_t.empty:
                tr_parts.append(df_t)
    df_oos_tr = pd.concat(tr_parts, ignore_index=True)
    df_oos_tr["c6"] = df_oos_tr["c6"].astype(str).str.zfill(6)
    df_oos_tr = df_oos_tr.sort_values(["model", "buy_date", "c6"]).reset_index(drop=True)
    df_oos_tr.to_csv(f"{OUT_DIR}/blind_oos_2024_2026_trades.csv", index=False, encoding="utf-8-sig")

    SCENARIOS = [
        ("W0_924_PolicyBottom", "2024-09-20", "2024-10-31"),
        ("W1_2511_12_Aero", "2025-11-10", "2025-12-31"),
        ("W2_2602_03_Energy", "2026-02-01", "2026-03-31"),
        ("W3_2604_06_OpticsPCB", "2026-04-01", "2026-06-30"),
        ("W4_2608_09_FakeBeta", "2026-08-01", "2026-09-30"),
    ]
    scen_audit = {}
    for wlbl, ws, we in SCENARIOS:
        scen_audit[wlbl] = {}
        for mlbl in ("Base_V21_Router", "Base_P3_Relay", "V3Ref_Relay_4S", "V3Ref_Relay_S1S3", "V3Ref_Core2Sat1", "V3Ref_S2_CycleEnergyAero", "V3Ref_S4_FreshFaceRotation"):
            sub = df_oos_tr[(df_oos_tr["model"] == mlbl) & (df_oos_tr["buy_date"] >= ws) & (df_oos_tr["buy_date"] <= we)]
            scen_audit[wlbl][mlbl] = {
                "n_trades": int(len(sub)),
                "win_pct": round(float((sub["ret_pct"] > 0).mean() * 100.0), 1) if len(sub) else 0.0,
                "mean_ret_pct": round(float(sub["ret_pct"].mean()), 2) if len(sub) else 0.0,
                "avg_hold_d": round(float(sub["hold_days"].mean()), 1) if len(sub) else 0.0,
                "trades": [
                    f"{r.c6}{r.name}({r.sw2},{r.buy_date}->{r.sell_date},{r.hold_days}d,{r.ret_pct:+.1f}%,{r.reason})"
                    for r in sub.itertuples(index=False)
                ],
            }

    with open(f"{REF_CACHE}/blind_oos_scenarios_audit.json", "w", encoding="utf-8") as f:
        json.dump(scen_audit, f, ensure_ascii=False, indent=2)

    check_mem("blind_oos_merge", limit_mb=1750.0)
    print(f"[BLIND OOS MERGE PASS] elapsed={time.time()-t0:.1f}s | RSS={rss_mb()} MB | trades={len(df_oos_tr)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", type=str, default=None)
    ap.add_argument("--score", type=str, default=None)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--trunc-check", action="store_true")
    ap.add_argument("--eval-oos-part", type=str, default=None)
    args = ap.parse_args()

    cfg = {"use_r1_pm_fresh": True, "use_r2_w03_lmr": True, "use_cninfo_gates": False}
    if args.prep == "full":
        prep_pm_w03_cache("full", None, PM_FULL_DIR)
        return
    if args.prep == "tr24":
        prep_pm_w03_cache("tr24", "2024-12-31", PM_TR24_DIR)
        return
    if args.score == "full":
        score_variant_chunk_to_npz("v3ref", None, cfg, SCORE_FULL_DIR, PM_FULL_DIR, "full", args.chunk, 4)
        return
    if args.score == "tr24":
        score_variant_chunk_to_npz("v3ref", "2024-12-31", cfg, SCORE_TR24_DIR, PM_TR24_DIR, "tr24", args.chunk, 4)
        return
    if args.trunc_check:
        run_trunc_2024_check()
        return
    part_map = {
        "V21": run_blind_oos_v21,
        "P3": run_blind_oos_p3,
        "BJ": run_blind_oos_bj,
        "V3REF_PORT": run_blind_oos_v3ref_port,
        "V3REF_SOLO": run_blind_oos_v3ref_solo,
        "MERGE": merge_blind_oos_outputs,
    }
    if args.eval_oos_part:
        if args.eval_oos_part not in part_map:
            raise ValueError(f"Unknown --eval-oos-part: {args.eval_oos_part}")
        part_map[args.eval_oos_part]()
        return

    subprocess.run([sys.executable, os.path.abspath(__file__), "--prep", "full"], check=True)
    subprocess.run([sys.executable, os.path.abspath(__file__), "--prep", "tr24"], check=True)
    for tag in ("full", "tr24"):
        sdir = SCORE_FULL_DIR if tag == "full" else SCORE_TR24_DIR
        for ck in range(4):
            subprocess.run([sys.executable, os.path.abspath(__file__), "--score", tag, "--chunk", str(ck)], check=True)
        merge_variant_chunks("v3ref", sdir, 4)
    subprocess.run([sys.executable, os.path.abspath(__file__), "--trunc-check"], check=True)
    for part in ("V21", "P3", "BJ", "V3REF_PORT", "V3REF_SOLO", "MERGE"):
        subprocess.run([sys.executable, os.path.abspath(__file__), "--eval-oos-part", part], check=True)


if __name__ == "__main__":
    main()
