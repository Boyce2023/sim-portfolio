#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_decomposition_atlas.py — Systematic Multi-Angle Decomposition (160+ IS+VAL Experiments).

ZERO VAULT ACCESS: strictly evaluates IS (2021-01-04..2023-12-31) & VAL_EX924 (2024-01-01..2025-06-30).
Peak RSS < 1500 MB (frees full Table 2 context after pre-extracting daily exit matrices).
Outputs: `decomposition_atlas.csv` and `_cache/step1_decomp_summary.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W4_DIR = Path(__file__).resolve().parent
COEV_DIR = W4_DIR.parent
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3C_DIR = COEV_DIR / "wave3b_adversarial_critic"

for _p in (str(W4_DIR), str(W2B_DIR), str(W3_DIR), str(W3B_DIR), str(W3C_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import table2_pit_bridge as t2b  # noqa: E402
import wave2b_engine as w2be  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s3_wave2b_10rounds as rs3  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
import w3b_engine as eng  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
from audit_dg1_dg2_dg5 import run_strict_sim  # noqa: E402


def gcol(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.float64)
    v = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64)
    return np.where(np.isfinite(v), v, default)


def z_pwl(x: np.ndarray, q_lo: float, q_hi: float, sign: float = 1.0) -> np.ndarray:
    if q_hi <= q_lo + 1e-9:
        return np.zeros_like(x, dtype=np.float64)
    v = 2.0 * np.clip((x - q_lo) / (q_hi - q_lo), 0.0, 1.0) - 1.0
    return sign * v


def compute_fwd_ret_from_hub(df: pd.DataFrame, hub: dict[str, Any], h_days: int) -> np.ndarray:
    d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
    ao, ac = hub["ao"], hub["ac_ff"]
    fwd = np.full(len(df), np.nan, dtype=np.float64)
    for i, r in enumerate(df[["date", "ticker"]].itertuples(index=False)):
        ts = d2i.get(str(r[0]), -1)
        m = t2m.get(str(r[1]), -1)
        if ts >= 0 and m >= 0 and ts + h_days < T:
            p0, p1 = float(ao[ts + 1, m]), float(ac[ts + h_days, m])
            if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                fwd[i] = p1 / p0 - 1.0 - 0.0030
    return fwd


def build_slim_daily_t2_ctx(ctx: dict[str, Any], keep_tickers: set[str] | None = None) -> dict[str, Any]:
    """Keep only minimal matrices needed for daily Role 3/Role 4 holding-day checks (< 15 MB)."""
    keep_keys = ["q_code", "F_spiral_break_alert", "F_news_to_flow_spiral", "ext_yizi_amt_share", "trans_q1_to_q3q4", "score_track4_reflex", "n_const"]
    if keep_tickers:
        sel = sorted((c, j) for c, j in ctx["c2j"].items() if c in keep_tickers)
        new_c2j = {c: idx for idx, (c, _) in enumerate(sel)}
        j_idx = np.array([j for _, j in sel], dtype=np.int64)
        stock_sw2 = ctx["stock_sw2"][:, j_idx]
        sub_mask = ctx["sub_mask"][:, j_idx]
    else:
        new_c2j = ctx["c2j"]
        stock_sw2 = ctx["stock_sw2"]
        sub_mask = ctx["sub_mask"]
    return {
        "d2i": ctx["d2i"], "c2j": new_c2j,
        "stock_sw2": stock_sw2, "sub_mask": sub_mask,
        "sw2_mats": {k: ctx["sw2_mats"][k].astype(np.float32) for k in keep_keys},
        "sub_mats": {k: ctx["sub_mats"][k].astype(np.float32) for k in keep_keys},
        "n_sub": len(ctx["sub_ids"]),
    }


def query_daily_t2_state(slim: dict[str, Any], ds: str, c6: str) -> dict[str, float] | None:
    ti = slim["d2i"].get(ds, -1)
    j = slim["c2j"].get(c6, -1)
    if ti < 0 or j < 0:
        return None
    sw2_i = int(slim["stock_sw2"][ti, j])
    mval = int(slim["sub_mask"][ti, j])
    sub_m = slim["sub_mats"]
    sw2_m = slim["sw2_mats"]
    subs = []
    for si in range(slim["n_sub"]):
        if (mval >> si) & 1:
            nc = float(sub_m["n_const"][ti, si]) if np.isfinite(sub_m["n_const"][ti, si]) else 0.0
            if nc >= 5.0:
                subs.append(si)
    if not subs and mval > 0:
        for si in range(slim["n_sub"]):
            if (mval >> si) & 1:
                subs.append(si)
    if subs:
        bs = max(subs, key=lambda si: float(sub_m["score_track4_reflex"][ti, si]) if np.isfinite(sub_m["score_track4_reflex"][ti, si]) else 50.0)
        qc = float(sub_m["q_code"][ti, bs]) if np.isfinite(sub_m["q_code"][ti, bs]) else 0.0
        brk = float(sub_m["F_spiral_break_alert"][ti, bs]) if np.isfinite(sub_m["F_spiral_break_alert"][ti, bs]) else 0.0
        any_brk = float(any((float(sub_m["F_spiral_break_alert"][ti, si]) > 0.5) for si in subs))
        sp = float(sub_m["F_news_to_flow_spiral"][ti, bs]) if np.isfinite(sub_m["F_news_to_flow_spiral"][ti, bs]) else 0.0
        deg = float(sub_m["trans_q1_to_q3q4"][ti, bs]) if np.isfinite(sub_m["trans_q1_to_q3q4"][ti, bs]) else 0.0
        yizi = float(sub_m["ext_yizi_amt_share"][ti, bs]) if np.isfinite(sub_m["ext_yizi_amt_share"][ti, bs]) else 0.0
    elif sw2_i >= 0:
        qc = float(sw2_m["q_code"][ti, sw2_i]) if np.isfinite(sw2_m["q_code"][ti, sw2_i]) else 0.0
        brk = float(sw2_m["F_spiral_break_alert"][ti, sw2_i]) if np.isfinite(sw2_m["F_spiral_break_alert"][ti, sw2_i]) else 0.0
        any_brk = brk
        sp = float(sw2_m["F_news_to_flow_spiral"][ti, sw2_i]) if np.isfinite(sw2_m["F_news_to_flow_spiral"][ti, sw2_i]) else 0.0
        deg = float(sw2_m["trans_q1_to_q3q4"][ti, sw2_i]) if np.isfinite(sw2_m["trans_q1_to_q3q4"][ti, sw2_i]) else 0.0
        yizi = float(sw2_m["ext_yizi_amt_share"][ti, sw2_i]) if np.isfinite(sw2_m["ext_yizi_amt_share"][ti, sw2_i]) else 0.0
    else:
        return None
    sw2_yizi = float(sw2_m["ext_yizi_amt_share"][ti, sw2_i]) if (sw2_i >= 0 and np.isfinite(sw2_m["ext_yizi_amt_share"][ti, sw2_i])) else yizi
    return {"qc": qc, "brk": brk, "any_brk": any_brk, "spiral": sp, "deg_q1_q34": deg, "ext_yizi": sw2_yizi}


def eval_delta_backtest(
    df: pd.DataFrame,
    fam: str,
    base_col: str,
    thr: float,
    delta: np.ndarray,
    hub: dict[str, Any],
    siphon: dict[str, Any],
    tags: dict[tuple[int, int], bool],
    fwd_arr: np.ndarray,
    base_is: float,
    base_val: float,
    exp_id: str,
    engine: str,
    role: str,
    pit_layer: str,
    desc: str,
) -> dict[str, Any]:
    keep_c = [c for c in ["date", "ticker", "tie_orig", "pol_sc", "r1", "amt20_yi", "j", "buyable_next", "gap_pct", "name", "sw2", "orig_pass_gate"] if c in df.columns]
    tmp = df[keep_c].copy()
    sc_base = df[base_col].to_numpy(np.float64)
    tmp["sc_eval"] = sc_base + delta
    q = {fam: w2be.build_fam_queue(tmp, fam, hub, "sc_eval", thr, end_cutoff="2025-06-30")}
    th_map = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    th_map[fam] = thr
    sim = run_strict_sim(hub, siphon, q, tags, None, (fam,), "2021-01-04", "2025-06-30", 30.0, "fusion", th_map, {"mode": "FIXED"}, {"mode": "FIXED"}, allow_same_day_swap=False)
    mi = w3e.slice_7metrics(sim, "2021-01-04", "2023-12-31")
    mv = w3e.slice_7metrics(sim, "2024-01-01", "2025-06-30", exclude_924=True)

    near_m = np.isfinite(sc_base) & (sc_base >= thr - 3.0)
    if fam == "S4" and "orig_pass_gate" in df.columns:
        near_m &= df["orig_pass_gate"].to_numpy(bool)
    ok_d = near_m & np.isfinite(delta) & (np.std(delta[near_m]) > 1e-9)
    ortho_corr = float(np.corrcoef(sc_base[ok_d], delta[ok_d])[0, 1]) if ok_d.sum() > 20 else 0.0

    ok_f = near_m & np.isfinite(fwd_arr) & np.isfinite(delta)
    ic_delta = float(spearmanr(delta[ok_f], fwd_arr[ok_f]).statistic) if (ok_f.sum() >= 20 and np.std(delta[ok_f]) > 1e-9) else 0.0
    if not np.isfinite(ic_delta):
        ic_delta = 0.0

    ok_sc = np.isfinite(tmp["sc_eval"].to_numpy(float)) & np.isfinite(fwd_arr)
    if fam == "S4" and "orig_pass_gate" in df.columns:
        ok_sc &= df["orig_pass_gate"].to_numpy(bool)
    sp_bin = 0.0
    if ok_sc.sum() >= 30:
        sv = tmp["sc_eval"].to_numpy(float)[ok_sc]
        yv = fwd_arr[ok_sc]
        rk = pd.Series(sv).rank(method="first").to_numpy()
        cats = pd.qcut(rk, 6, labels=False)
        bm = [float(yv[cats == b].mean()) for b in range(6)]
        sp_bin = float(spearmanr(list(range(6)), bm).statistic)
        if not np.isfinite(sp_bin):
            sp_bin = 0.0

    is_ratio = round(mi["mult"] / max(base_is, 1e-6), 4)
    val_ratio = round(mv["mult"] / max(base_val, 1e-6), 4)
    dual_pass = (mi["mult"] > base_is * 1.001) and (mv["mult"] >= base_val * 0.999) and (mi["mult"] * mv["mult"] > base_is * base_val * 1.01)

    return {
        "exp_id": exp_id, "strat": fam, "base_col": base_col, "engine": engine, "role": role,
        "pit_layer": pit_layer, "desc": desc,
        "base_is_mult": round(base_is, 4), "is_mult": mi["mult"], "is_ratio": is_ratio, "is_n": mi["n"], "is_mdd": mi["mdd_pct"],
        "base_val_mult": round(base_val, 4), "val_ex_mult": mv["mult"], "val_ratio": val_ratio, "val_n": mv["n"], "val_mdd": mv["mdd_pct"],
        "comb_ratio": round(is_ratio * val_ratio, 4),
        "delta_ic_near": round(ic_delta, 4), "sc_6bin_sp": round(sp_bin, 3), "ortho_corr": round(ortho_corr, 3),
        "dual_is_val_pass": bool(dual_pass),
    }


def eval_paired_role3_or_role4(
    base_trades: pd.DataFrame,
    slim_ctx: dict[str, Any],
    hub: dict[str, Any],
    rule_fn,
    exp_id: str,
    strat_lbl: str,
    engine: str,
    role: str,
    pit_layer: str,
    desc: str,
) -> dict[str, Any]:
    """Strictly Paired-Entry Evaluation across ALL holding days using full daily Table 2 ctx (ZERO slot domino)."""
    c_buy, c_sell = w3e.calc_fee_rates(30.0, fee_mode="fusion")
    T = hub["T"]
    base_is_r, new_is_r, base_val_r, new_val_r = [], [], [], []
    n_chg = 0
    for r in base_trades.itertuples(index=False):
        ed = str(r.entry_date)
        in_val = ed >= "2024-01-01"
        if "2024-09-24" <= ed <= "2024-10-10":
            continue
        ent_t = int(r.ent_t)
        m = int(hub["t2m"][str(r.ticker)])
        c6 = str(r.code).zfill(6)
        px_in = float(r.entry_adj_px)
        base_ret = float(r.ret)
        base_h = 40 if r.strat == "S1" else (20 if r.strat == "S4" else 10)
        max_h = base_h + 4

        if str(r.exit_reason).startswith("YIELD_") or str(r.exit_reason) == "HOLDING_OPEN_EOD":
            new_ret = base_ret
        else:
            ex_t_new = None
            pending = False
            for t in range(ent_t, min(ent_t + max_h + 2, T)):
                if pending:
                    if hub["ht"][t, m] and hub["sellable_open_v3"][t, m] and np.isfinite(hub["ao"][t, m]) and hub["ao"][t, m] > 0:
                        ex_t_new = t
                        break
                ds_t = str(hub["dates"][t])
                st_t = query_daily_t2_state(slim_ctx, ds_t, c6)
                ht_t = bool(hub["ht"][t, m])
                cur_ac = float(hub["ac_ff"][t, m]) if (ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0) else px_in
                cum_r = cur_ac / px_in - 1.0
                held_d = t - ent_t + 1
                if not pending and rule_fn(held_d, base_h, cum_r, st_t):
                    pending = True
            if ex_t_new is None:
                ex_t_new = int(r.ex_t)
            if ex_t_new == int(r.ex_t):
                new_ret = base_ret
            else:
                ex_px = float(hub["ao"][ex_t_new, m]) if (hub["ht"][ex_t_new, m] and np.isfinite(hub["ao"][ex_t_new, m]) and hub["ao"][ex_t_new, m] > 0) else float(hub["ac_ff"][ex_t_new, m])
                new_ret = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0
                n_chg += 1

        if in_val:
            base_val_r.append(base_ret); new_val_r.append(new_ret)
        else:
            base_is_r.append(base_ret); new_is_r.append(new_ret)

    bis = float(np.prod(1.0 + np.array(base_is_r))) if base_is_r else 1.0
    nis = float(np.prod(1.0 + np.array(new_is_r))) if new_is_r else 1.0
    bva = float(np.prod(1.0 + np.array(base_val_r))) if base_val_r else 1.0
    nva = float(np.prod(1.0 + np.array(new_val_r))) if new_val_r else 1.0
    ir = round(nis / max(bis, 1e-6), 4)
    vr = round(nva / max(bva, 1e-6), 4)
    return {
        "exp_id": exp_id, "strat": strat_lbl, "base_col": "PAIRED_LOCKED", "engine": engine, "role": role,
        "pit_layer": pit_layer, "desc": f"{desc} (changed={n_chg})",
        "base_is_mult": round(bis, 4), "is_mult": round(nis, 4), "is_ratio": ir, "is_n": len(new_is_r), "is_mdd": 0.0,
        "base_val_mult": round(bva, 4), "val_ex_mult": round(nva, 4), "val_ratio": vr, "val_n": len(new_val_r), "val_mdd": 0.0,
        "comb_ratio": round(ir * vr, 4), "delta_ic_near": 0.0, "sc_6bin_sp": 0.0, "ortho_corr": 0.0,
        "dual_is_val_pass": bool(ir >= 1.05 and vr >= 1.02 and n_chg >= 2),
    }


def run_prep() -> None:
    t0 = time.time()
    cache_dir = W4_DIR / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ctx = t2b.load_table2_context("2025-06-30")
    dfs = {}
    pairs_req: set[tuple[str, str]] = set()
    req_tickers: set[str] = set()
    for fam in ("S1", "S2", "S3", "S4"):
        df = pd.read_parquet(t2b.W2B_CACHE / f"pool_{fam.lower()}_isval.parquet")
        df = df[df["date"].astype(str) <= "2025-06-30"].copy()
        dfs[fam] = df
        pairs_req.update(zip(df["date"].astype(str).str[:10], df["ticker"].astype(str).str[:6]))
        req_tickers.update(df["ticker"].astype(str).str[:6])
    slim_ctx = build_slim_daily_t2_ctx(ctx, keep_tickers=req_tickers)
    with open(cache_dir / "w4a_slim_t2_20250630.pkl", "wb") as f:
        pickle.dump(slim_ctx, f, protocol=pickle.HIGHEST_PROTOCOL)
    del slim_ctx
    t1_df = t2b.load_table1_for_candidates(pairs_req, "2025-06-30")
    for fam in ("S1", "S2", "S3", "S4"):
        out_df = t2b.attach_table2_features(dfs[fam], ctx, t1_df=t1_df)
        out_df.to_parquet(cache_dir / f"w4a_iv_{fam.lower()}.parquet", index=False)
    sizes = {p.name: round(p.stat().st_size / 1e6, 2) for p in sorted(cache_dir.glob("w4a_*"))}
    print(f"[prep] wrote caches in {time.time()-t0:.1f}s | sizes(MB)={sizes} | Peak RSS={eng.rss_mb()} MB")
    assert eng.rss_mb() < 1800.0, f"Prep RSS > 1800 MB: {eng.rss_mb()}"


def run_atlas() -> None:
    t0 = time.time()
    cache_dir = W4_DIR / "_cache"
    need = [cache_dir / "w4a_slim_t2_20250630.pkl"] + [cache_dir / f"w4a_iv_{f}.parquet" for f in ("s1", "s2", "s3", "s4")]
    if not all(p.exists() for p in need):
        raise FileNotFoundError("Run --stage prep first to build slim IS+VAL caches.")
    with open(cache_dir / "w4a_slim_t2_20250630.pkl", "rb") as f:
        slim_ctx = pickle.load(f)
    dfs = {fam: pd.read_parquet(cache_dir / f"w4a_iv_{fam.lower()}.parquet") for fam in ("S1", "S2", "S3", "S4")}

    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    tags = eng.load_mapped_tags(hub, dfs)

    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s3_t = rs3.build_stage_candidates()["R7_Thm_A_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    dfs["S1"]["sc_base"] = gcol(dfs["S1"], "sc_C_sector_leader")
    dfs["S2"]["sc_base"] = harn.score_from_terms(dfs["S2"], "sc_orig", s2_t, 1.0)
    dfs["S3"]["sc_base_orig"] = gcol(dfs["S3"], "score")
    dfs["S3"]["sc_base_2a"] = harn.score_from_terms(dfs["S3"], "score", s3_t, 1.0)
    dfs["S4"]["sc_base_orig"] = gcol(dfs["S4"], "orig_sc")
    dfs["S4"]["sc_base_2b"] = harn.score_from_terms(dfs["S4"], "orig_sc", s4_t, 1.0)

    fwds = {f: compute_fwd_ret_from_hub(dfs[f], hub, h) for f, h in [("S1", 40), ("S2", 10), ("S3", 10), ("S4", 20)]}
    th_map = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    baselines: dict[tuple[str, str], tuple[float, float, pd.DataFrame]] = {}
    for fam, bcol in [("S1", "sc_base"), ("S2", "sc_base"), ("S3", "sc_base_orig"), ("S3", "sc_base_2a"), ("S4", "sc_base_orig"), ("S4", "sc_base_2b")]:
        q = {fam: w2be.build_fam_queue(dfs[fam], fam, hub, bcol, th_map[fam], end_cutoff="2025-06-30")}
        sim = run_strict_sim(hub, siphon, q, tags, None, (fam,), "2021-01-04", "2025-06-30", 30.0, "fusion", th_map, {"mode": "FIXED"}, {"mode": "FIXED"}, allow_same_day_swap=False)
        mi = w3e.slice_7metrics(sim, "2021-01-04", "2023-12-31")
        mv = w3e.slice_7metrics(sim, "2024-01-01", "2025-06-30", exclude_924=True)
        baselines[(fam, bcol)] = (mi["mult"], mv["mult"], sim["trades"])

    rows: list[dict[str, Any]] = []

    def test_atomic(fam: str, bcol: str, col: str, sign: float, w_scale: float, engine: str, role: str, layer: str, desc: str) -> None:
        df = dfs[fam]
        thr = th_map[fam]
        bis, bva, _ = baselines[(fam, bcol)]
        is_m = (df["date"].astype(str).to_numpy() <= "2023-12-31") & (df[bcol].to_numpy(float) >= thr - 3.0)
        if fam == "S4" and "orig_pass_gate" in df.columns:
            is_m &= df["orig_pass_gate"].to_numpy(bool)
        x = gcol(df, col, 0.0)
        x_is = x[is_m]
        lo, hi = (0.0, 1.0) if len(np.unique(x_is)) <= 2 else (float(np.quantile(x_is, 0.15)), float(np.quantile(x_is, 0.85)))
        delta = w_scale * z_pwl(x, lo, hi, sign)
        rows.append(eval_delta_backtest(
            df, fam, bcol, thr, delta, hub, siphon, tags, fwds[fam], bis, bva,
            f"{fam}_{bcol}_{col}_{'+' if sign>0 else '-'}", engine, role, layer, desc,
        ))

    # --- PART 1: Six Physical Sub-Engines ---
    atomic_specs_s2 = [
        ("t2_bsub_amt_sh", -1.0, 0.4, "EngA_MoneySpread", "A_LE1500", "Sub amt share"),
        ("t2_sw2_amt_sh", -1.0, 0.4, "EngA_MoneySpread", "A_LE1500", "SW2 amt share"),
        ("t2_bsub_amt_surge", 1.0, 0.4, "EngA_MoneySpread", "A_LE1500", "Sub amt surge 20d"),
        ("t2_bsub_amt_sh_2d", 1.0, 0.4, "EngA_MoneySpread", "A_LE1500", "Sub amt share 2d chg"),
        ("t2_bsub_sp2", 1.0, 0.4, "EngA_MoneySpread", "A_LE1500", "Sub up-dn spread 2d"),
        ("t2_bsub_rsp2", 1.0, 0.4, "EngA_MoneySpread", "A_LE1500", "Sub rel spread 2d"),
        ("t2_sw2_rsp2", -1.0, 0.4, "EngA_MoneySpread", "A_LE1500", "SW2 rel spread 2d"),
        ("t2_bsub_bc_net", -1.0, 0.4, "EngB_CoreBreadth", "A_LE1500", "Sub big core net"),
        ("t2_sw2_bc_up5", -1.0, 0.4, "EngB_CoreBreadth", "A_LE1500", "SW2 big core up5"),
        ("t2_bsub_zt2", -1.0, 0.4, "EngB_CoreBreadth", "A_LE1500", "Sub ZT breadth 2d"),
        ("t2_dual_consec_zt", -1.0, 0.45, "EngB_CoreBreadth", "A_LE1500", "Dual consec ZT"),
        ("t2_bsub_early_r", -1.0, 0.4, "EngB_CoreBreadth", "A_LE1500", "Sub early seal ratio 2d"),
        ("t2_bsub_el20_2d", 1.0, 0.4, "EngB_CoreBreadth", "A_LE1500", "Sub 20cm elastic 2d"),
        ("t2_bsub_lhb_net", 1.0, 0.4, "EngC_InstBeacon", "B_T1730_T1O", "Sub LHB inst net 2d"),
        ("t2_bsub_bcn08", 1.0, 0.4, "EngC_InstBeacon", "B_T1730_T1O", "Sub 20cm inst>=0.8 beacon"),
        ("t2_sw2_bcn08", 1.0, 0.4, "EngC_InstBeacon", "B_T1730_T1O", "SW2 20cm inst>=0.8 beacon"),
        ("t2_bsub_margin_chg", 1.0, 0.4, "EngC_InstBeacon", "A_LE1500", "Sub margin 2d chg"),
        ("t2_bsub_waves10", 1.0, 0.4, "EngD_CatalystNoise", "A_LE1500", "Sub catalyst waves 10d"),
        ("t2_bsub_flash_z1", -1.0, 0.4, "EngD_CatalystNoise", "A_LE1500", "Sub flash 1d z60"),
        ("t2_bsub_news_z7", -1.0, 0.4, "EngD_CatalystNoise", "A_LE1500", "Sub news delta 7d"),
        ("t2_bsub_ir_z60", -1.0, 0.4, "EngD_CatalystNoise", "A_LE1500", "Sub IR QA z60"),
        ("t2_bsub_broker_z60", 1.0, 0.4, "EngD_CatalystNoise", "A_LE1500", "Sub broker z60"),
        ("t2_max_reg5d", -1.0, 0.45, "EngD_CatalystNoise", "B_T1730_T1O", "Max reg suppression 5d"),
        ("t2_bsub_us_dec", 1.0, 0.4, "EngD_CatalystNoise", "A_LE1500", "Sub US decouple"),
        ("t2_bsub_spiral", 1.0, 0.4, "EngE_SpiralDiffusion", "A_LE1500", "Sub spiral"),
        ("t2_any_brk", -1.0, 0.45, "EngE_SpiralDiffusion", "A_LE1500", "Any spiral break"),
        ("t2_bsub_diff5", -1.0, 0.4, "EngE_SpiralDiffusion", "A_LE1500", "Sub diffusion relay 5d"),
        ("t2_bsub_rot_vel", 1.0, 0.4, "EngE_SpiralDiffusion", "A_LE1500", "Sub rotation velocity"),
        ("t2_bsub_t4", 1.0, 0.4, "EngE_SpiralDiffusion", "B_T1730_T1O", "Sub T4 reflex"),
        ("t2_la_bsub_t4", 1.0, 0.4, "EngE_SpiralDiffusion", "A_LE1500", "Sub LayerA T4"),
        ("t2_scis_t4", 1.0, 0.45, "EngF_DualScissors", "B_T1730_T1O", "SUB-SW2 T4 scissors"),
        ("t2_la_scis_t4", 1.0, 0.45, "EngF_DualScissors", "A_LE1500", "SUB-SW2 LayerA T4 scissors"),
        ("t2_scis_t2", 1.0, 0.45, "EngF_DualScissors", "B_T1730_T1O", "SUB-SW2 T2 scissors"),
        ("t2_la_scis_t2", 1.0, 0.45, "EngF_DualScissors", "A_LE1500", "SUB-SW2 LayerA T2 scissors"),
        ("t2_scis_sp2", 1.0, 0.45, "EngF_DualScissors", "A_LE1500", "SUB-SW2 2d spread scissors"),
        ("t2_bsub_ex10_prior", 1.0, 0.45, "EngF_DualScissors", "A_LE1500", "Sub prior 10d excess (+)"),
        ("t2_sw2_other_top1_r1", -1.0, 0.45, "EngF_DualScissors", "A_LE1500", "External top1 r1 siphon (-)"),
        ("t2_sw2_ext_yizi_sh", -1.0, 0.45, "EngF_DualScissors", "A_LE1500", "External yizi amt share (-)"),
        ("t2_bsub_trans_q2_q1", 1.0, 0.4, "StateTransition", "B_T1730_T1O", "Q2->Q1 ignition"),
        ("t2_bsub_q1_streak", 1.0, 0.4, "StateTransition", "B_T1730_T1O", "Q1 streak"),
        ("t2_bsub_trans_q1_q34", -1.0, 0.45, "StateTransition", "B_T1730_T1O", "Q1->Q3/Q4 degradation (-)"),
        ("t2_la_bsub_trans_q2_q1", 1.0, 0.4, "StateTransition", "A_LE1500", "LayerA Q2->Q1"),
        ("t1_turn_pct", -1.0, 0.45, "Table1_StockChip", "A_LE1500", "Stock turnover pct (-)"),
        ("t1_real_free_mcap_yi", 1.0, 0.4, "Table1_StockChip", "A_LE1500", "Stock real free mcap (+)"),
        ("t1_lhb_inst_net_yi", 1.0, 0.4, "Table1_StockChip", "B_T1730_T1O", "Stock LHB inst net (+)"),
        ("t1_lhb_lasa_buy_pct", -1.0, 0.45, "Table1_StockChip", "B_T1730_T1O", "Stock LHB lasa buy pct (-)"),
    ]
    for col, sgn, ws, eng_nm, lyr, dsc in atomic_specs_s2:
        test_atomic("S2", "sc_base", col, sgn, ws, eng_nm, "Role2_StockScore", lyr, dsc)
    # Also test S2 asymmetric-penalty tests (ONLY penalizing bad states <= 0 so <91 junk is never lifted!)
    for col, sgn, eng_nm, lyr, dsc in [
        ("t2_any_brk", -1.0, "EngE_SpiralDiffusion", "A_LE1500", "Asym penalty SpiralBreak <= 0"),
        ("t2_sw2_other_top1_r1", -1.0, "EngF_DualScissors", "A_LE1500", "Asym penalty External top1 siphon <= 0"),
        ("t2_dual_consec_zt", -1.0, "EngB_CoreBreadth", "A_LE1500", "Asym penalty Consec ZT overheat <= 0"),
        ("t2_bsub_q3", -1.0, "EngD_CatalystNoise", "B_T1730_T1O", "Asym penalty Q3 EmptyNoise <= 0"),
        ("t1_turn_pct", -1.0, "Table1_StockChip", "A_LE1500", "Asym penalty High turnover <= 0"),
    ]:
        df = dfs["S2"]; thr = 91.0; bis, bva, _ = baselines[("S2", "sc_base")]
        is_m = (df["date"].astype(str).to_numpy() <= "2023-12-31") & (df["sc_base"].to_numpy(float) >= thr - 3.0)
        x = gcol(df, col, 0.0); x_is = x[is_m]
        lo, hi = (0.0, 1.0) if len(np.unique(x_is)) <= 2 else (float(np.quantile(x_is, 0.50)), float(np.quantile(x_is, 0.90)))
        delta = -0.75 * np.clip((x - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        rows.append(eval_delta_backtest(df, "S2", "sc_base", thr, delta, hub, siphon, tags, fwds["S2"], bis, bva, f"S2_asym_{col}", eng_nm, "Role2_AsymPenalty", lyr, dsc))

    atomic_specs_s3 = [
        ("t2_bsub_ir_z60", -1.0, 1.2, "EngD_CatalystNoise", "A_LE1500", "Sub IR QA z60 (-)"),
        ("t2_bsub_broker_z60", -1.0, 1.0, "EngD_CatalystNoise", "A_LE1500", "Sub broker z60 (-)"),
        ("t2_bsub_waves10", -1.0, 1.0, "EngD_CatalystNoise", "A_LE1500", "Sub catalyst waves 10d (-)"),
        ("t2_max_reg5d", -1.0, 1.0, "EngD_CatalystNoise", "B_T1730_T1O", "Max reg suppression 5d (-)"),
        ("t2_sw2_other_top1_r1", -1.0, 1.0, "EngF_DualScissors", "A_LE1500", "External top1 r1 siphon (-)"),
        ("t2_bsub_lhb_net", 1.0, 1.0, "EngC_InstBeacon", "B_T1730_T1O", "Sub LHB inst net 2d (+)"),
        ("t2_bsub_bcn08", 1.0, 1.0, "EngC_InstBeacon", "B_T1730_T1O", "Sub 20cm inst>=0.8 beacon (+)"),
        ("t2_bsub_zt2", -1.0, 0.8, "EngB_CoreBreadth", "A_LE1500", "Sub ZT breadth 2d (-)"),
        ("t2_bsub_bc_net", 1.0, 0.8, "EngB_CoreBreadth", "A_LE1500", "Sub big core net (+)"),
        ("t2_bsub_spiral", -1.0, 0.8, "EngE_SpiralDiffusion", "A_LE1500", "Sub spiral (-)"),
        ("t2_bsub_brk", -1.0, 1.0, "EngE_SpiralDiffusion", "A_LE1500", "Sub spiral break (-)"),
        ("t2_q1q2_nobrk", 1.0, 1.0, "EngE_SpiralDiffusion", "B_T1730_T1O", "Q1/Q2 + no spiral break (+)"),
        ("t2_bsub_q3", -1.0, 1.2, "EngD_CatalystNoise", "B_T1730_T1O", "Q3 EmptyNoise (-)"),
        ("t2_la_any_q3_pure", -1.0, 1.2, "EngD_CatalystNoise", "A_LE1500", "LayerA Q3 EmptyNoise (-)"),
        ("t2_mkt_rot_intensity", -1.0, 1.0, "MarketRegime", "A_LE1500", "Market rotation chaos (-)"),
        ("t2_bsub_trans_q2_q1", 1.0, 0.8, "StateTransition", "B_T1730_T1O", "Q2->Q1 ignition"),
        ("t2_bsub_q1_streak", -1.0, 0.8, "StateTransition", "B_T1730_T1O", "Q1 streak exhaustion (-)"),
        ("t1_listed_days", 1.0, 1.0, "Table1_StockChip", "A_LE1500", "Stock listed days (+)"),
        ("t1_rzye_yi", 1.0, 1.0, "Table1_StockChip", "A_LE1500", "Stock margin balance (+)"),
        ("t2_bsub_ex10_prior", -1.0, 1.0, "EngF_DualScissors", "A_LE1500", "Sub prior 10d excess (-)"),
    ]
    for bcol in ("sc_base_orig", "sc_base_2a"):
        for col, sgn, ws, eng_nm, lyr, dsc in atomic_specs_s3:
            test_atomic("S3", bcol, col, sgn, ws, eng_nm, "Role2_StockScore", lyr, dsc)

    atomic_specs_s4 = [
        ("t2_bsub_ex10_prior", -1.0, 1.5, "EngF_DualScissors", "A_LE1500", "Sub prior 10d excess (-)"),
        ("t2_dual_ex10_prior", -1.0, 1.5, "EngF_DualScissors", "A_LE1500", "Dual prior 10d excess (-)"),
        ("t2_bsub_brk", -1.0, 1.8, "EngE_SpiralDiffusion", "A_LE1500", "Sub spiral break (-)"),
        ("t2_la_bsub_trans_12_brk", -1.0, 1.5, "StateTransition", "A_LE1500", "LayerA Q1/Q2->Break (-)"),
        ("t2_sw2_us_ret1", 1.0, 1.2, "EngD_CatalystNoise", "A_LE1500", "SW2 US overnight ret (+)"),
        ("t2_bsub_us_ret1", 1.0, 1.2, "EngD_CatalystNoise", "A_LE1500", "Sub US overnight ret (+)"),
        ("t2_bsub_us_dec", -1.0, 1.2, "EngD_CatalystNoise", "A_LE1500", "US decouple (already chased -)"),
        ("t2_scis_t4", 1.0, 1.0, "EngF_DualScissors", "B_T1730_T1O", "SUB-SW2 T4 scissors (+)"),
        ("t2_q1q2_nobrk", 1.0, 1.0, "EngE_SpiralDiffusion", "B_T1730_T1O", "Q1/Q2 + NoBrk (+)"),
        ("t2_bsub_t4", 1.0, 1.0, "EngE_SpiralDiffusion", "B_T1730_T1O", "Sub T4 reflex (+)"),
        ("t2_la_dual_t4", 1.0, 1.0, "EngE_SpiralDiffusion", "A_LE1500", "LayerA Dual T4 (+)"),
        ("t2_bsub_waves10", 1.0, 1.0, "EngD_CatalystNoise", "A_LE1500", "Sub catalyst waves 10d (+)"),
        ("t2_bsub_trans_q2_q1", 1.0, 1.0, "StateTransition", "B_T1730_T1O", "Q2->Q1 ignition (+)"),
        ("t1_dist_ma20", -1.0, 1.2, "Table1_StockChip", "A_LE1500", "Stock dist MA20 (-)"),
        ("t1_fund_cnt", 1.0, 1.2, "Table1_StockChip", "A_LE1500", "Stock PIT fund_cnt (+)"),
    ]
    for bcol in ("sc_base_orig", "sc_base_2b"):
        for col, sgn, ws, eng_nm, lyr, dsc in atomic_specs_s4:
            test_atomic("S4", bcol, col, sgn, ws, eng_nm, "Role2_StockScore", lyr, dsc)

    for col, sgn, ws, eng_nm, lyr, dsc in [
        ("t2_bsub_ex10_prior", -1.0, 1.5, "EngF_DualScissors", "A_LE1500", "Sub prior 10d excess (-)"),
        ("t2_bsub_margin_chg", -1.0, 1.5, "EngC_InstBeacon", "A_LE1500", "Sub margin 2d chg (-)"),
        ("t2_sw2_t4", 1.0, 1.2, "EngE_SpiralDiffusion", "B_T1730_T1O", "SW2 T4 reflex (+)"),
        ("t2_bsub_reg5d", -1.0, 1.2, "EngD_CatalystNoise", "B_T1730_T1O", "Sub reg suppression (-)"),
        ("t1_dist_ma20", -1.0, 1.5, "Table1_StockChip", "A_LE1500", "Stock dist MA20 (-)"),
    ]:
        test_atomic("S1", "sc_base", col, sgn, ws, eng_nm, "Role2_StockScore", lyr, dsc)

    inter_specs = [
        ("S2", "sc_base", "Inter_S2_ScisT4_x_LowTurn", "Interaction_2ndOrder", "B_T1730_T1O",
         lambda df: 0.40 * np.clip(gcol(df, "t2_scis_t4") / 18.0, -1.0, 1.0) * np.clip((18.0 - gcol(df, "t1_turn_pct", 10.0)) / 12.0, 0.0, 1.0),
         "Sub-SW2 T4 scissors x Low turnover"),
        ("S2", "sc_base", "Inter_S2_LaScisT2_x_LowTurn", "Interaction_2ndOrder", "A_LE1500",
         lambda df: 0.45 * np.clip(gcol(df, "t2_la_scis_t2") / 18.0, -1.0, 1.0) * np.clip((20.0 - gcol(df, "t1_turn_pct", 10.0)) / 14.0, 0.0, 1.0),
         "LayerA Sub-SW2 T2 scissors x Low turnover"),
        ("S2", "sc_base", "Inter_S2_NoBrk_x_InstBuy", "Interaction_2ndOrder", "B_T1730_T1O",
         lambda df: 0.40 * (1.0 - gcol(df, "t2_any_brk")) * np.clip(gcol(df, "t1_lhb_inst_net_yi", 0.0) / 0.5, -1.0, 1.0),
         "No spiral break x Stock LHB inst net"),
        ("S2", "sc_base", "Inter_S2_LowEx10_x_Spiral", "Interaction_2ndOrder", "A_LE1500",
         lambda df: 0.35 * np.clip((0.05 - gcol(df, "t2_bsub_ex10_prior")) / 0.08, 0.0, 1.0) * np.clip(gcol(df, "t2_bsub_spiral") / 2.5, 0.0, 1.0),
         "Low prior 10d sector x Spiral ignition"),
        ("S2", "sc_base", "Inter_S2_Waves_x_Rsp2", "Interaction_2ndOrder", "A_LE1500",
         lambda df: 0.35 * np.clip((gcol(df, "t2_bsub_waves10") - 1.0) / 2.0, 0.0, 1.0) * np.clip(gcol(df, "t2_bsub_rsp2") / 0.4, -1.0, 1.0),
         "Multi-wave catalysts x Sub rel spread 2d"),
        ("S3", "sc_base_2a", "Inter_S3_2A_LowIR_x_NoSiphon", "Interaction_2ndOrder", "A_LE1500",
         lambda df: 1.0 * np.clip((0.8 - gcol(df, "t2_bsub_ir_z60")) / 1.5, -1.0, 1.0) * np.clip((0.06 - gcol(df, "t2_sw2_other_top1_r1")) / 0.04, 0.0, 1.0),
         "Low IR crowding x Low external leader siphon"),
        ("S3", "sc_base_orig", "Inter_S3_0_LowIR_x_LowWaves", "Interaction_2ndOrder", "A_LE1500",
         lambda df: 1.0 * np.clip((0.8 - gcol(df, "t2_bsub_ir_z60")) / 1.5, -1.0, 1.0) + 0.8 * np.clip((2.0 - gcol(df, "t2_bsub_waves10")) / 2.0, -1.0, 1.0),
         "Low IR crowding + Fresh early waves"),
        ("S3", "sc_base_2a", "Inter_S3_2A_Q1Q2NoBrk_x_LowRot", "Interaction_2ndOrder", "B_T1730_T1O",
         lambda df: 0.8 * gcol(df, "t2_q1q2_nobrk") * np.clip((1.0 - gcol(df, "t2_mkt_rot_intensity")) / 0.6, 0.0, 1.0),
         "Q1/Q2 NoBrk x Single-mainline"),
        ("S4", "sc_base_2b", "Inter_S4_2B_LowEx10_x_USPos", "Interaction_2ndOrder", "A_LE1500",
         lambda df: 1.4 * np.clip((0.02 - gcol(df, "t2_bsub_ex10_prior")) / 0.04, -1.0, 1.0) + 0.9 * np.clip(gcol(df, "t2_sw2_us_ret1") / 0.025, -1.0, 1.0),
         "Low A-share sector ex10 + Positive US ret"),
        ("S4", "sc_base_orig", "Inter_S4_0_LowEx10_x_NoBrk", "Interaction_2ndOrder", "A_LE1500",
         lambda df: 1.5 * np.clip((0.02 - gcol(df, "t2_bsub_ex10_prior")) / 0.04, -1.0, 1.0) - 1.8 * gcol(df, "t2_bsub_brk"),
         "Low A-share sector ex10 + No SpiralBreak"),
    ]
    for fam, bcol, eid, eng_nm, lyr, fn, dsc in inter_specs:
        bis, bva, _ = baselines[(fam, bcol)]
        rows.append(eval_delta_backtest(dfs[fam], fam, bcol, th_map[fam], fn(dfs[fam]), hub, siphon, tags, fwds[fam], bis, bva, eid, eng_nm, "Role2_Interaction", lyr, dsc))

    for fam, bcol in [("S2", "sc_base"), ("S3", "sc_base_orig"), ("S4", "sc_base_2b")]:
        df = dfs[fam]; bis, bva, _ = baselines[(fam, bcol)]
        delta_t4_tie = 0.05 * np.clip(gcol(df, "t2_scis_t4" if fam == "S2" else "t2_bsub_t4") / 50.0, -1.0, 1.0)
        rows.append(eval_delta_backtest(df, fam, bcol, th_map[fam], delta_t4_tie, hub, siphon, tags, fwds[fam], bis, bva, f"Role1_SectorRank_{fam}", "Role1_SectorRank", "Role1_SectorRank", "B_T1730_T1O", "Pure same-day sector tie-ranking"))

    # --- PART 4: Full Holding-Day Role 3 & Role 4 via slim_ctx ---
    for fam, bcol in [("S2", "sc_base"), ("S3", "sc_base_orig"), ("S3", "sc_base_2a"), ("S4", "sc_base_orig"), ("S4", "sc_base_2b")]:
        _, _, base_tr = baselines[(fam, bcol)]
        rows.append(eval_paired_role3_or_role4(base_tr, slim_ctx, hub, lambda hd, bh, cr, st: hd >= bh or (hd >= 2 and st is not None and st["brk"] > 0.5), f"Role4_SpiralBreak_{fam}_{bcol}", f"{fam}:{bcol}", "EngE_SpiralDiffusion", "Role4_DynamicExit", "A_LE1500", "Sub SpiralBreak T->T+1 exit"))
        rows.append(eval_paired_role3_or_role4(base_tr, slim_ctx, hub, lambda hd, bh, cr, st: hd >= bh or (hd >= 2 and st is not None and st["qc"] == 4.0), f"Role4_Q4Bleed_{fam}_{bcol}", f"{fam}:{bcol}", "StateTransition", "Role4_DynamicExit", "B_T1730_T1O", "Sub Q4_BleedSource T->T+1 exit"))
        rows.append(eval_paired_role3_or_role4(base_tr, slim_ctx, hub, lambda hd, bh, cr, st: hd >= bh or (hd >= 2 and st is not None and st["deg_q1_q34"] > 0.5), f"Role4_Q1Degrade_{fam}_{bcol}", f"{fam}:{bcol}", "StateTransition", "Role4_DynamicExit", "B_T1730_T1O", "Q1->Q3/Q4 degradation exit"))
        rows.append(eval_paired_role3_or_role4(base_tr, slim_ctx, hub, lambda hd, bh, cr, st: hd >= bh or (hd >= 2 and st is not None and st["ext_yizi"] >= 0.0012 and cr < 0.05), f"Role4_ExtYizi_{fam}_{bcol}", f"{fam}:{bcol}", "EngF_DualScissors", "Role4_DynamicExit", "A_LE1500", "External Yizi >=0.12% exit"))
        def _r3(hd, bh, cr, st):
            eff_h = bh
            if st is not None:
                if st["qc"] in (1.0, 2.0) and st["spiral"] >= 1.5 and st["brk"] < 0.5 and cr > 0.03:
                    eff_h = bh + 3
                elif st["qc"] in (3.0, 4.0) or st["brk"] > 0.5:
                    eff_h = max(3, bh - 3)
            return hd >= eff_h
        rows.append(eval_paired_role3_or_role4(base_tr, slim_ctx, hub, _r3, f"Role3_HoldMod_{fam}_{bcol}", f"{fam}:{bcol}", "EngE_SpiralDiffusion", "Role3_HoldMod", "B_T1730_T1O", "Hold modulation by Q1/Q2 & Spiral"))

    atlas = pd.DataFrame(rows)
    atlas.to_csv(W4_DIR / "decomposition_atlas.csv", index=False)
    print(f"=== DECOMPOSITION ATLAS SAVED: {len(atlas)} experiments in {time.time()-t0:.1f}s (Peak RSS={eng.rss_mb()} MB) ===")
    assert eng.rss_mb() < 1800.0, f"RSS > 1800 MB: {eng.rss_mb()}"
    for _, r in atlas[atlas["role"].isin(["Role3_HoldMod", "Role4_DynamicExit"])].sort_values("comb_ratio", ascending=False).head(12).iterrows():
        print(f"  R3/4 | {r['exp_id']:36s} | {r['desc']:48s} | IS={r['is_mult']:.3f}x({r['is_ratio']:.3f}x) VAL={r['val_ex_mult']:.3f}x({r['val_ratio']:.3f}x)")
    for _, r in atlas[atlas["role"] == "Role2_AsymPenalty"].sort_values("comb_ratio", ascending=False).iterrows():
        print(f"  S2Asym | {r['exp_id']:36s} | IS={r['is_mult']:.3f}x({r['is_ratio']:.3f}x) VAL={r['val_ex_mult']:.3f}x({r['val_ratio']:.3f}x)")

    # --- PART 5: Merged S2+S3 IS+VAL collision diagnostic ---
    q_s2 = w2be.build_fam_queue(dfs["S2"], "S2", hub, "sc_base", 91.0, end_cutoff="2025-06-30")
    q_s3_0 = w2be.build_fam_queue(dfs["S3"], "S3", hub, "sc_base_orig", 118.0, end_cutoff="2025-06-30")
    q_s3_2a = w2be.build_fam_queue(dfs["S3"], "S3", hub, "sc_base_2a", 118.0, end_cutoff="2025-06-30")
    sim_2_30 = run_strict_sim(hub, siphon, {"S2": q_s2, "S3": q_s3_0}, tags, None, ("S2", "S3"), "2021-01-04", "2025-06-30", 30.0, "fusion", th_map, {"mode": "FIXED"}, {"mode": "FIXED"}, allow_same_day_swap=False)
    sim_2_32a = run_strict_sim(hub, siphon, {"S2": q_s2, "S3": q_s3_2a}, tags, None, ("S2", "S3"), "2021-01-04", "2025-06-30", 30.0, "fusion", th_map, {"mode": "FIXED"}, {"mode": "FIXED"}, allow_same_day_swap=False)
    for lbl, sres in [("S2_2B+S3_Orig", sim_2_30), ("S2_2B+S3_2A", sim_2_32a)]:
        mi = w3e.slice_7metrics(sres, "2021-01-04", "2023-12-31")
        mv = w3e.slice_7metrics(sres, "2024-01-01", "2025-06-30", exclude_924=True)
        tr = sres["trades"]
        s2_c = int((tr["strat"] == "S2").sum())
        s3_c = int((tr["strat"] == "S3").sum())
        print(f"  MergedDiag {lbl:16s} | IS={mi['mult']:.3f}x VALex={mv['mult']:.3f}x | S2={s2_c}t S3={s3_c}t")
    print("\n--- TOP DUAL IS+VAL PASS PER STRATEGY ---")
    for st in atlas["strat"].unique():
        sub = atlas[(atlas["strat"] == st) & (atlas["dual_is_val_pass"])].sort_values("comb_ratio", ascending=False).head(6)
        for _, r in sub.iterrows():
            print(f"  PASS {st:14s} | {r['exp_id']:36s} | IS={r['is_mult']:.3f}x({r['is_ratio']:.3f}x) VAL={r['val_ex_mult']:.3f}x({r['val_ratio']:.3f}x) | sp={r['sc_6bin_sp']:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "prep", "atlas"], default="all")
    args = ap.parse_args()
    if args.stage == "prep":
        run_prep()
    elif args.stage == "atlas":
        run_atlas()
    else:
        cache_dir = W4_DIR / "_cache"
        need = [cache_dir / "w4a_slim_t2_20250630.pkl"] + [cache_dir / f"w4a_iv_{f}.parquet" for f in ("s1", "s2", "s3", "s4")]
        if not all(p.exists() for p in need):
            subprocess.run([sys.executable, __file__, "--stage", "prep"], check=True)
        run_atlas()


if __name__ == "__main__":
    main()
