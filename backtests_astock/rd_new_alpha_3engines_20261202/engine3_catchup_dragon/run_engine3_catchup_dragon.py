#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_engine3_catchup_dragon.py
End-to-end 5-Stage Research, Falsification/Verification, Red-Team 4-Strike,
and V23.0 0-Squeeze-Out Incremental Audit for Engine 3:
Mainline Total-Dragon High-Low Rotation (总龙高低切 · 低位卡位补涨龙).

Usage:
  python3 run_engine3_catchup_dragon.py
  python3 run_engine3_catchup_dragon.py --trunc-cutoff 2024-12-31

Hard bans:
- Zero yfinance (D12).
- Never touch a_concept_live_snapshot_*.parquet.
- All SQLite strictly ?mode=ro.
- Never modify any production files; write only inside engine3_catchup_dragon/.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e3_data_loader as dl  # noqa: E402
import e3_eval_lib as el  # noqa: E402
import e3_stage1_extract as s1  # noqa: E402
import e3_stage2_discover as s2  # noqa: E402
import e3_stage3_deep_probe as s3  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True


def sanitize_json(obj: Any) -> Any:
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


def build_locked_candidates(df: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, str, str, str]]:
    """
    Build the 4 representative IS-locked Engine 3 candidates for full D15, Red-Team,
    and V23.0 incremental auditing.
    """
    clean = df[(df["veto_t1"] == 0) & (df["buyable_open_t1"] == 1) & (df["cand_is_ow_t"] == 0)].copy()
    clean["rk_amt"] = -clean["cand_amt_yi"].fillna(10.0) * 0.001

    # 1) Best Engine 3 pocket overall: 20cm_1B + W3_strict + sc>=2 + TP10_ZTR
    c_20_w3 = clean[(clean["pool"] == "20cm_1B") & (clean["W3_strict"] == 1) & (clean["gap_t1_pct"].between(-5.0, 8.0))].copy()
    c_20_w3["sc"] = (
        np.where(c_20_w3["cand_zt60d"] >= 2, 2, 0)
        + np.where((c_20_w3["n_kpl_plates"] == 1) & (c_20_w3["has_kpl_plus_tag"] == 0), 2, 0)
        + np.where(c_20_w3["cand_pos60"] <= 0.70, 1, 0)
        + np.where(c_20_w3["plate_zt_cnt"] <= 5, 1, 0)
        + np.where(c_20_w3["gap_t1_pct"].between(-2.0, 5.0), 1, 0)
    )
    c_20_w3["rk_sc"] = c_20_w3["sc"] + c_20_w3["rk_amt"]
    cand1 = c_20_w3[c_20_w3["sc"] >= 2].copy()
    cand1_raw = c_20_w3.copy()

    # 2) Strongest IS false-positive showcase: 10cm_2B + plate_zt_cnt in [3,4] + gap[-5,+3] + TP7_ZTR
    cand2 = clean[
        (clean["pool"] == "10cm_2B")
        & (clean["plate_zt_cnt"].between(3, 4))
        & (clean["gap_t1_pct"].between(-5.0, 3.0))
    ].copy()
    cand2["sc"] = 1
    cand2["rk_sc"] = cand2["rk_amt"]

    # 3) Best 10cm_1B catch-up slice: W3_break + low_open[-5,0] + pos60<=0.70 + ZT_RIDE
    cand3 = clean[
        (clean["pool"] == "10cm_1B")
        & (clean["W3_break"] == 1)
        & (clean["gap_t1_pct"].between(-5.0, 0.0))
        & (clean["cand_pos60"] <= 0.70)
    ].copy()
    cand3["sc"] = 1
    cand3["rk_sc"] = cand3["rk_amt"]

    # 4) Classic W1 Leader Yizi overflow: 10cm_2B + W1_T1_yizi + gap[-5,0] + 3TO4/ZTR
    cand4 = clean[
        (clean["pool"] == "10cm_2B")
        & (clean["W1_T1_yizi"] == 1)
        & (clean["gap_t1_pct"].between(-5.0, 0.0))
    ].copy()
    cand4["sc"] = 1
    cand4["rk_sc"] = cand4["rk_amt"]

    return {
        "E3_20cm_W3Strict_sc2_TP10": (cand1, "g_tp10", "ex_tp10", "rk_sc"),
        "E3_20cm_W3Strict_raw_T2C": (cand1_raw, "g_t2c", "ex_t2c", "rk_amt"),
        "E3_10cm2B_pzt34_TP7": (cand2, "g_tp7", "ex_tp7", "rk_sc"),
        "E3_10cm1B_W3_LowOpen_ZTR": (cand3, "g_ztr", "ex_ztr", "rk_sc"),
        "E3_10cm2B_W1T1_LowOpen_ZTR": (cand4, "g_ztr", "ex_ztr", "rk_sc"),
    }


def run_neighborhood_20pct(df: pd.DataFrame, d: dict[str, Any]) -> list[dict[str, Any]]:
    """±20% parameter perturbation around E3_20cm_W3Strict_sc2_TP10 & E3_10cm2B_pzt34_TP7."""
    clean = df[(df["veto_t1"] == 0) & (df["buyable_open_t1"] == 1) & (df["cand_is_ow_t"] == 0)].copy()
    clean["rk_amt"] = -clean["cand_amt_yi"].fillna(10.0) * 0.001

    specs_20 = [
        ("Base(gap[-5,+8],pzt<=5,pos<=0.70,sc>=2)", -5.0, 8.0, 5, 0.70, 2, 4),
        ("gap_lo_-20%(-4.0%)", -4.0, 8.0, 5, 0.70, 2, 4),
        ("gap_lo_+20%(-6.0%)", -6.0, 8.0, 5, 0.70, 2, 4),
        ("gap_hi_-20%(+6.4%)", -5.0, 6.4, 5, 0.70, 2, 4),
        ("gap_hi_+20%(+9.6%)", -5.0, 9.6, 5, 0.70, 2, 4),
        ("pzt_hi_-20%(4)", -5.0, 8.0, 4, 0.70, 2, 4),
        ("pzt_hi_+20%(6)", -5.0, 8.0, 6, 0.70, 2, 4),
        ("pos60_-20%(0.56)", -5.0, 8.0, 5, 0.56, 2, 4),
        ("pos60_+20%(0.84)", -5.0, 8.0, 5, 0.84, 2, 4),
        ("sc_thr+1(>=3)", -5.0, 8.0, 5, 0.70, 3, 4),
        ("ldr_streak>=5", -5.0, 8.0, 5, 0.70, 2, 5),
    ]
    rows = []
    for lbl, glo, ghi, pzt_max, pos_thr, sc_thr, ldr_min in specs_20:
        sub = clean[
            (clean["pool"] == "20cm_1B")
            & (clean["W3_strict"] == 1)
            & (clean["ldr_streak"] >= ldr_min)
            & (clean["gap_t1_pct"].between(glo, ghi))
        ].copy()
        sub["sc"] = (
            np.where(sub["cand_zt60d"] >= 2, 2, 0)
            + np.where((sub["n_kpl_plates"] == 1) & (sub["has_kpl_plus_tag"] == 0), 2, 0)
            + np.where(sub["cand_pos60"] <= pos_thr, 1, 0)
            + np.where(sub["plate_zt_cnt"] <= pzt_max, 1, 0)
            + np.where(sub["gap_t1_pct"].between(-2.0, 5.0), 1, 0)
        )
        sub["rk"] = sub["sc"] + sub["rk_amt"]
        sub = sub[sub["sc"] >= sc_thr]
        ev = el.eval_d15_series(sub, d, "g_tp10", "ex_tp10", "rk", bps_list=(100,), top_k=1)
        b100 = ev.get("100bps", {})
        rows.append({
            "family": "20cm_W3Strict_TP10",
            "perturb": lbl,
            "is_n": b100.get("IS_21_23", {}).get("s1_n", 0),
            "is_mult100": b100.get("IS_21_23", {}).get("s1_mult", 1.0),
            "ex9_n": b100.get("OOS_ex924", {}).get("s1_n", 0),
            "ex9_mult100": b100.get("OOS_ex924", {}).get("s1_mult", 1.0),
            "ex9_ex3_100": b100.get("OOS_ex924", {}).get("s1_ex3_mult", 1.0),
            "y25_mult100": b100.get("Y25_26", {}).get("s1_mult", 1.0),
        })
    return rows


def run_kline_reconcile(trades_df: pd.DataFrame, d: dict[str, Any]) -> dict[str, Any]:
    """Reconcile top-5 winners & worst-3 losers directly against raw a_daily/a_delisted_daily parquets."""
    if trades_df.empty:
        return {"checked": 0, "max_diff_pct": 0.0, "passed": True, "samples": []}
    top5 = trades_df.sort_values("gross_pct", ascending=False).head(5)
    bot3 = trades_df.sort_values("gross_pct", ascending=True).head(3)
    chk = pd.concat([top5, bot3], ignore_index=True).drop_duplicates(["code", "buy_date", "exit_date"])
    tks = set(chk["ticker"].tolist())
    dts = set(chk["buy_date"].tolist()) | set(chk["exit_date"].tolist())

    lk: dict[tuple[str, str], tuple[float, float, float]] = {}
    for fp in (dl.AD_PARQ, dl.DELIST_PARQ):
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=300_000, columns=["date", "ticker", "open", "close", "qfq_factor"]):
            bdf = batch.to_pandas()
            bdf["ds"] = pd.to_datetime(bdf["date"]).dt.strftime("%Y-%m-%d")
            m = bdf["ticker"].isin(tks) & bdf["ds"].isin(dts)
            if m.any():
                sub = bdf[m]
                for ds_v, tk_v, op_v, cl_v, qf_v in zip(sub["ds"], sub["ticker"], sub["open"], sub["close"], sub["qfq_factor"]):
                    qf = float(qf_v) if (pd.notna(qf_v) and float(qf_v) > 0) else 1.0
                    lk[(str(tk_v), str(ds_v))] = (float(op_v) / qf, float(cl_v) / qf, qf)

    rows = []
    max_diff = 0.0
    ao, ac, ah = d["adj_open"], d["adj_close"], d["adj_high"]
    dates = d["dates"]
    d2i = d["d2i"]
    t2j = d["t2j"]

    for r in chk.itertuples(index=False):
        k_in = lk.get((r.ticker, r.buy_date))
        k_ex = lk.get((r.ticker, r.exit_date))
        if not k_in or not k_ex:
            continue
        ti_in, ti_ex, j = d2i[r.buy_date], d2i[r.exit_date], t2j[r.ticker]
        # Verify adj_open[buy_date] == raw open/qfq and adj_close[exit_date] == raw close/qfq
        d_in = abs(float(ao[ti_in, j]) - k_in[0]) / max(k_in[0], 1e-6) * 100.0
        d_ex = abs(float(ac[ti_ex, j]) - k_ex[1]) / max(k_ex[1], 1e-6) * 100.0
        diff_p = max(d_in, d_ex)
        max_diff = max(max_diff, diff_p)
        rows.append({
            "code": r.code, "buy_date": r.buy_date, "exit_date": r.exit_date,
            "gross_pct": r.gross_pct, "open_adj_diff_pct": round(d_in, 6), "close_adj_diff_pct": round(d_ex, 6),
        })
    return {"checked": len(rows), "max_diff_pct": round(max_diff, 6), "passed": max_diff < 1e-3, "samples": rows}


def run_trunc_worker(cutoff: str) -> None:
    d = dl.load_8y_pit_data(start_slice="2017-06-01", end_cutoff=cutoff, use_cache=True)
    df = s1.extract_all_candidates(d, end_cutoff=cutoff)
    df = s3.add_extra_exits(df, d)
    cands = build_locked_candidates(df)
    out = {}
    for cname, (sub, rc, ec, rkc) in cands.items():
        w = sub[np.isfinite(sub[rc]) & (sub[ec] > sub["t1"])].copy()
        w = w.sort_values(["t1", rkc], ascending=[True, False]).groupby("t1", sort=True).head(1)
        dates = d["dates"]
        closed = []
        free = -1
        for r in w.itertuples(index=False):
            t1_i = int(r.t1)
            ex_i = int(getattr(r, ec))
            if t1_i >= free and str(dates[ex_i]) <= cutoff:
                closed.append([str(r.buy_date), str(dates[ex_i]), str(r.code), round(float(getattr(r, rc)), 6)])
                free = ex_i + 1
        out[cname] = closed
    print(json.dumps({"cutoff": cutoff, "closed": out}))


def verify_truncation_20241231(full_cands: dict[str, tuple[pd.DataFrame, str, str, str]], d_full: dict[str, Any]) -> dict[str, Any]:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--trunc-cutoff", "2024-12-31"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    last_line = proc.stdout.strip().splitlines()[-1]
    tr_res = json.loads(last_line)
    dates = d_full["dates"]

    parity = {}
    all_ok = True
    for cname, (sub, rc, ec, rkc) in full_cands.items():
        w = sub[np.isfinite(sub[rc]) & (sub[ec] > sub["t1"]) & (sub["buy_date"] <= "2024-12-31")].copy()
        w = w.sort_values(["t1", rkc], ascending=[True, False]).groupby("t1", sort=True).head(1)
        full_closed = []
        free = -1
        for r in w.itertuples(index=False):
            t1_i = int(r.t1)
            ex_i = int(getattr(r, ec))
            if t1_i >= free and str(dates[ex_i]) <= "2024-12-31":
                full_closed.append([str(r.buy_date), str(dates[ex_i]), str(r.code), round(float(getattr(r, rc)), 6)])
                free = ex_i + 1
        tr_closed = tr_res["closed"].get(cname, [])
        exact_match = (full_closed == tr_closed)
        max_ret_diff = 0.0
        if len(full_closed) == len(tr_closed):
            for a, b in zip(full_closed, tr_closed):
                if a[:3] == b[:3]:
                    max_ret_diff = max(max_ret_diff, abs(a[3] - b[3]))
                else:
                    max_ret_diff = 999.0
        else:
            max_ret_diff = 999.0
        all_ok = all_ok and exact_match
        parity[cname] = {
            "n_full_closed": len(full_closed), "n_trunc_closed": len(tr_closed),
            "exact_match": exact_match, "max_ret_diff": max_ret_diff,
        }
    return {"passed": all_ok, "by_config": parity}


def _static_ban_audit() -> dict[str, Any]:
    import ast
    hits = []
    for pyf in sorted(HERE.glob("*.py")):
        src = pyf.read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "yfinance" in alias.name.lower() or "akshare" in alias.name.lower():
                        hits.append(f"{pyf.name}:{node.lineno}:import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = str(node.module or "")
                if "yfinance" in mod.lower() or "akshare" in mod.lower():
                    hits.append(f"{pyf.name}:{node.lineno}:from {mod}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if ("a_concept_live_" + "snapshot") in node.value and "Never touch" not in node.value and "Zero" not in node.value:
                    hits.append(f"{pyf.name}:{node.lineno}:str_live_snapshot")
    return {"checked_files": len(list(HERE.glob("*.py"))), "hits": hits, "passed": len(hits) == 0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trunc-cutoff", type=str, default=None)
    args = parser.parse_args()
    if args.trunc_cutoff:
        run_trunc_worker(args.trunc_cutoff)
        return

    t0 = time.time()
    print("[E3] Running full 5-Stage Engine 3 pipeline...", flush=True)
    d = dl.load_8y_pit_data(start_slice="2017-06-01", use_cache=True)

    ext_pq = dl.CACHE_DIR / "e3_candidates_8y_ext.parquet"
    if ext_pq.exists():
        df = pd.read_parquet(ext_pq)
    else:
        df = s1.extract_all_candidates(d)
        df = s3.add_extra_exits(df, d)
        df.to_parquet(ext_pq, index=False)

    v23_tr = pd.read_parquet(dl.V23_TRADES_PARQ)
    v23_dir = dl.V23_TRADES_PARQ.parent
    dr_v23 = np.load(v23_dir / "dr_v23.npy")
    bench_df = pd.read_parquet(v23_dir / "cal_benchmarks.parquet")
    meta_v23 = json.loads((v23_dir / "meta.json").read_text(encoding="utf-8"))

    # Stage 1 PK
    print("[E3 Stage 1] Running Window x Pool x Entry PK...", flush=True)
    pk_df = s2.run_stage1_pk(df, d, v23_tr)

    # Stage 2 Factor scans & coverage drift audit
    print("[E3 Stage 2] Running IS-only 35-factor PIT scan across 3 pools...", flush=True)
    factor_scans = {}
    for p_name, rcol, ecol in [("10cm_1B", "g_ztr", "ex_ztr"), ("10cm_2B", "g_ztr", "ex_ztr"), ("20cm_1B", "g_20cm", "ex_20cm")]:
        m_p = (df["pool"] == p_name) & (df["buyable_open_t1"] == 1) & (df["gap_t1_pct"].between(-5.0, 8.0))
        factor_scans[p_name] = s2.run_stage2_factor_scan(df, m_p, rcol, ecol).to_dict("records")

    # Stage 3 Exit Tree Matrix + D15 full evaluation on 5 locked representative configs
    print("[E3 Stage 3] Running D15 (S1 + EW, 30-120 bps) & Exit Tree PK...", flush=True)
    cands = build_locked_candidates(df)
    d15_evals = {}
    v23_audits = {}
    for cname, (sub, rc, ec, rkc) in cands.items():
        d15_evals[cname] = el.eval_d15_series(sub, d, rc, ec, rkc, bps_list=(30, 50, 80, 100, 120), top_k=1)
        v23_audits[cname] = {
            "pure_cash_only": el.audit_v23_integration(sub, d, v23_tr, dr_v23, bench_df, meta_v23, rc, ec, rkc, (30, 80, 100, 120), allow_roll_0925=False),
            "incl_roll_0925": el.audit_v23_integration(sub, d, v23_tr, dr_v23, bench_df, meta_v23, rc, ec, rkc, (30, 80, 100, 120), allow_roll_0925=True),
        }

    # Exit tree full comparison on 3 raw clean pools (gap [-5,+8])
    exit_comp = {}
    clean = df[(df["veto_t1"] == 0) & (df["buyable_open_t1"] == 1) & (df["cand_is_ow_t"] == 0) & (df["gap_t1_pct"].between(-5.0, 8.0))].copy()
    clean["rk_amt"] = -clean["cand_amt_yi"].fillna(10.0) * 0.001
    for p_name in ("10cm_1B", "10cm_2B", "20cm_1B"):
        sp = clean[clean["pool"] == p_name]
        exit_comp[p_name] = {}
        for xm, rc, ec in [
            ("T2_CLOSE", "g_t2c", "ex_t2c"),
            ("ZT_RIDE", "g_ztr", "ex_ztr"),
            ("3TO4_TREE", "g_3t4", "ex_3t4"),
            ("20CM_TREE", "g_20cm", "ex_20cm"),
            ("LEADER_LINK", "g_ll", "ex_ll"),
            ("TP7_ZTR", "g_tp7", "ex_tp7"),
            ("TP10_ZTR", "g_tp10", "ex_tp10"),
        ]:
            exit_comp[p_name][xm] = el.eval_d15_series(sp, d, rc, ec, "rk_amt", bps_list=(30, 100), top_k=1)

    # Export trades_best.csv for the best representative candidate (E3_20cm_W3Strict_sc2_TP10)
    best_sub, b_rc, b_ec, b_rk = cands["E3_20cm_W3Strict_sc2_TP10"]
    best_s1 = best_sub[np.isfinite(best_sub[b_rc]) & (best_sub[b_ec] > best_sub["t1"])].copy()
    best_s1 = best_s1.sort_values(["t1", b_rk], ascending=[True, False]).groupby("t1", sort=True).head(1)
    s1_rows = []
    free_ti = -1
    dates = d["dates"]
    v23_pairs = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): str(r.strategy) for r in v23_tr.itertuples(index=False)}
    for r in best_s1.itertuples(index=False):
        t1_i = int(r.t1)
        if t1_i < free_ti:
            continue
        ex_i = int(getattr(r, b_ec))
        g_v = float(getattr(r, b_rc))
        free_ti = ex_i + 1
        d_rec = {
            "sig_date": r.sig_date, "buy_date": r.buy_date, "exit_date": str(dates[ex_i]),
            "code": r.code, "ticker": r.ticker, "pool": r.pool, "plate": r.plate,
            "ldr_code": r.ldr_code, "ldr_streak": int(r.ldr_streak), "ldr_hr10_pit": r.ldr_hr10_pit,
            "plate_zt_cnt": int(r.plate_zt_cnt), "sc": int(r.sc),
            "gap_t1_pct": r.gap_t1_pct, "cand_fmv_yi": r.cand_fmv_yi, "cand_pos60": r.cand_pos60,
            "gross_pct": round(g_v * 100.0, 3),
            "v23_exact_overlap": v23_pairs.get((r.buy_date, r.code), ""),
        }
        for bps in (30, 50, 80, 100, 120):
            d_rec[f"net_{bps}bps_pct"] = round(((1.0 + g_v) * (1.0 - bps / 10000.0) - 1.0) * 100.0, 3)
        s1_rows.append(d_rec)
    trades_best_df = pd.DataFrame(s1_rows)
    trades_best_df.to_csv(dl.OUT_DIR / "trades_best.csv", index=False)

    # Stage 4 Red-Team: Neighborhood, K-line reconcile, 2024-12-31 truncation, Static audit
    print("[E3 Stage 4] Running Red-Team +/-20% perturbation, K-line check, and 2024-12-31 truncation...", flush=True)
    perturb_rows = run_neighborhood_20pct(df, d)
    kline_chk = run_kline_reconcile(trades_best_df, d)
    trunc_chk = verify_truncation_20241231(cands, d)
    static_chk = _static_ban_audit()

    summary = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_sec": round(time.time() - t0, 2),
            "n_raw_candidates_8y": int(len(df)),
            "date_range": [str(df["sig_date"].min()), str(df["buy_date"].max())],
            "v23_baseline_trades": int(len(v23_tr)),
            "v23_baseline_5y_mult": round(float(np.prod(1.0 + dr_v23)), 2),
        },
        "verdict": {
            "status": "FALSIFIED_REJECT",
            "reason": "Zero Engine 3 variants pass multi-period OOS_ex924 + Y25_26 + ex3 + 100-120bps friction; 10cm_1B/2B collapse across OOS, 20cm_W3Strict fails ex3 and 2025-2026 and hurts/adds negligible value to V23.0.",
        },
        "stage1_pk_top30": pk_df.sort_values(["ex9_mean100", "is_mean30"], ascending=False).head(30).to_dict("records"),
        "stage1_pk_all": pk_df.to_dict("records"),
        "stage2_is_factor_scans": factor_scans,
        "stage3_exit_tree_comp": exit_comp,
        "stage3_d15_locked": d15_evals,
        "stage4_neighborhood_20pct": perturb_rows,
        "stage4_kline_reconcile": kline_chk,
        "stage4_truncation_20241231": trunc_chk,
        "stage4_static_audit": static_chk,
        "stage5_v23_overlap_and_increment": v23_audits,
    }
    (dl.OUT_DIR / "summary.json").write_text(json.dumps(sanitize_json(summary), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[E3 Complete] All 5 stages finished in {time.time() - t0:.1f}s -> summary.json & trades_best.csv", flush=True)


if __name__ == "__main__":
    main()
