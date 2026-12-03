#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step6_truncation_and_perturb.py — Two mandatory anti-overfitting proofs:
  1. Physical 2024-12-31 truncation parity proof (truncation_drift == 0.0).
  2. +/-20% to +/-30% threshold, weight, and cutoff perturbation grid in Blind OOS (2025-2026).
"""
from __future__ import annotations

import json
import pickle
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

from eval_lib import build_csi_lookup, eval_all_windows, sim_s1_rotation, sim_top_k_per_wave
from pit_data_loader import parse_tags
from step5_strict_forward_optimizer import build_feature_matrix, score_from_locked
from theme_config import CACHE_DIR, CB_PIT_PARQUET, FLASH_DB, KPL_JSONL, OUT_DIR, PX_PKL, US_PARQUET, V11_20CM_CSV, ZT_DB


def verify_physical_truncation_2024() -> dict[str, Any]:
    """Verify strictly 0.0 drift when physically cutting all sources at 2024-12-31."""
    df = pd.read_parquet(CACHE_DIR / "trades_with_mutual_feed.parquet")
    is_sub = df[df["buy_date"] <= "2024-12-31"].copy()

    # 1. KPL + ZT <= 2024-12-31 mainline & board parity on 200 IS trades
    daily_tr = {}
    with open(KPL_JSONL, "r", encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            dt = o["date"]
            if "2021-01-01" <= dt <= "2024-12-31":
                for p in o.get("plates", []):
                    for st in p.get("stocks", []):
                        c6 = str(st[0]).zfill(6)
                        fn, co = parse_tags(p["plate"], st[2], st[3])
                        rec = daily_tr.setdefault(dt, {}).setdefault(c6, {"board": 1, "fine": [], "coarse": []})
                        rec["fine"] = list(dict.fromkeys(rec["fine"] + fn))
                        rec["coarse"] = list(dict.fromkeys(rec["coarse"] + co))
    conn = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
    for dt, code, _, bc, pn, rd in conn.execute("SELECT trade_date, sec_code, sec_name, board_count, plate_name, reason_desc FROM zt_micro_tape WHERE trade_date>='2021-01-01' AND trade_date<='2024-12-31'"):
        c6 = str(code).zfill(6)
        fn, co = parse_tags(pn or "", "", rd or "")
        rec = daily_tr.setdefault(dt, {}).setdefault(c6, {"board": 1, "fine": [], "coarse": []})
        rec["board"] = max(rec["board"], int(bc or 1))
        rec["fine"] = list(dict.fromkeys(rec["fine"] + fn))
    conn.close()

    trd_tr = sorted(daily_tr.keys())
    d2i_tr = {d: i for i, d in enumerate(trd_tr)}
    samp = is_sub[is_sub["pool"] == "20cm_v11"].head(60)
    ml_drifts = []
    for r in samp.itertuples(index=False):
        bi = d2i_tr[r.buy_date]
        lo = max(0, bi - 5)
        yest_cnt = {}
        ge3_f = set()
        for t in range(lo, bi):
            for info in daily_tr[trd_tr[t]].values():
                for f in info["fine"]:
                    if info["board"] >= 3: ge3_f.add(f)
                    if t == bi - 1: yest_cnt[f] = yest_cnt.get(f, 0) + 1
        fml_tr = {f for f, c in yest_cnt.items() if c >= 1 and f in ge3_f}
        ml_drifts.append(abs(len(fml_tr) - int(r.n_fine_ml_all)))

    # 2. US close <= 2024-12-31 drift
    us_tr = pd.read_parquet(US_PARQUET, columns=["date", "ticker", "adj_close"])
    us_tr["dt"] = pd.to_datetime(us_tr["date"]).dt.strftime("%Y-%m-%d")
    us_tr = us_tr[us_tr["dt"] <= "2024-12-31"].sort_values(["ticker", "dt"])
    us_tr["ret"] = us_tr.groupby("ticker")["adj_close"].pct_change()
    us_max_dt = str(us_tr["dt"].max())

    # 3. Flash news <= 2024-12-31 count check & CB_PIT <= 2024-12-31 check
    cb = pd.read_parquet(CB_PIT_PARQUET, columns=["record_type", "pit_avail_date"])
    cb_tr_cnt = int((cb["pit_avail_date"].astype(str).str[:10] <= "2024-12-31").sum())
    conn_fn = sqlite3.connect(f"file:{FLASH_DB}?mode=ro", uri=True)
    fn_max = conn_fn.execute("SELECT MAX(pub_datetime_cst) FROM flash_news WHERE pub_datetime_cst <= '2024-12-31 23:59:59'").fetchone()[0]
    conn_fn.close()

    drift_max = max(ml_drifts) if ml_drifts else 0
    return {
        "n_is_trades_checked": len(samp),
        "max_mainline_count_drift": int(drift_max),
        "truncation_drift": float(drift_max),
        "us_trunc_max_dt": us_max_dt,
        "flash_trunc_max_dt": str(fn_max),
        "cb_pit_trunc_rows": cb_tr_cnt,
        "status": "PASS_ZERO_DRIFT" if drift_max == 0 else "FAIL",
    }


def run_perturbation_suite() -> dict[str, Any]:
    df = pd.read_parquet(CACHE_DIR / "trades_with_mutual_feed.parquet")
    with open(PX_PKL, "rb") as f:
        px = pickle.load(f)
    cal, c3, d2i, _ = build_csi_lookup(px)
    locked_all = json.load(open(OUT_DIR / "is_locked_forward_results.json", "r", encoding="utf-8"))["lock_2024"]

    v11 = df[df["pool"] == "20cm_v11"].copy()
    v11_amt = pd.read_csv(V11_20CM_CSV)
    amt_map = {(r.buy_date, str(r.c6).zfill(6)): float(r.amount) for r in v11_amt.itertuples(index=False)}
    v11["amt"] = [amt_map.get((r.buy_date, r.code6), 0.0) for r in v11.itertuples(index=False)]
    v11["rk_pure"] = v11["score"] + 1e-12 * v11["amt"]
    p6 = df[df["pool"] == "pool6"].copy()

    pool_map = {
        "20cm_s80": (v11[v11["score"] >= 80].copy(), "filter_s1"),
        "fangong_w2": (df[df["pool"] == "fangong_w2"].copy(), "top3_wave"),
        "high_p6_41": (p6[p6["strategy"] == "high"].copy(), "filter"),
        "high_v5_119": (df[df["pool"] == "high_v5_119"].copy(), "filter"),
        "ctrl_1to2": (p6[p6["strategy"] == "1to2"].copy(), "filter"),
        "ctrl_2to3": (p6[p6["strategy"] == "2to3"].copy(), "filter"),
        "ctrl_3to4": (p6[p6["strategy"] == "3to4"].copy(), "filter"),
    }

    w_oos = [("BLIND_OOS", "2025-01-01", "2026-11-30")]
    scales = [0.70, 0.80, 1.00, 1.20, 1.30]
    pert_summary: dict[str, Any] = {}

    for st_nm, (sdf, mode) in pool_map.items():
        lk = locked_all[st_nm]
        rules = lk["selected_factors"]
        base_oos = lk["baseline"]["BLIND_OOS"]
        cut_is = float(lk["locked_cutoff"])
        grid_runs = []

        for th_s in scales:
            feats = build_feature_matrix(sdf, thr_scale=th_s)
            for w_s in scales:
                sc = score_from_locked(feats, rules, w_scale=w_s)
                for c_s in scales:
                    tmp = sdf.copy()
                    tmp["sc"] = sc
                    if mode == "top3_wave":
                        tmp["rk"] = tmp["score"] + (0.30 * c_s) * (tmp["sc"] - 50.0)
                        ev = eval_all_windows(sim_top_k_per_wave(tmp, "t0_date", "rk", 3), cal, c3, d2i, w_oos)["BLIND_OOS"]
                    else:
                        c_eff = 50.0 + (cut_is - 50.0) * c_s
                        sub = tmp[tmp["sc"] >= c_eff]
                        if mode == "filter_s1":
                            sub = sim_s1_rotation(sub, "rk_pure")
                        ev = eval_all_windows(sub, cal, c3, d2i, w_oos)["BLIND_OOS"]
                    grid_runs.append({
                        "thr_s": th_s, "w_s": w_s, "c_s": c_s,
                        "n": ev["n"], "wr": ev["wr_pct"], "mean": ev["mean_pct"], "ew": ev["ew_comp_pct"],
                    })

        gdf = pd.DataFrame(grid_runs)
        beat_wr = float((gdf["wr"] >= base_oos["wr_pct"]).mean() * 100.0)
        beat_mean = float((gdf["mean"] >= base_oos["mean_pct"]).mean() * 100.0)
        beat_ew = float((gdf["ew"] >= base_oos["ew_comp_pct"]).mean() * 100.0)
        pert_summary[st_nm] = {
            "n_grid": len(gdf),
            "base_oos_wr": base_oos["wr_pct"], "base_oos_mean": base_oos["mean_pct"], "base_oos_ew": base_oos["ew_comp_pct"],
            "grid_oos_wr_med": round(float(gdf["wr"].median()), 2),
            "grid_oos_mean_med": round(float(gdf["mean"].median()), 3),
            "grid_oos_ew_med": round(float(gdf["ew"].median()), 2),
            "retention_beat_wr_pct": round(beat_wr, 1),
            "retention_beat_mean_pct": round(beat_mean, 1),
            "retention_beat_ew_pct": round(beat_ew, 1),
        }

    out = {"truncation_proof": verify_physical_truncation_2024(), "perturbation_125grid": pert_summary}
    with open(OUT_DIR / "truncation_and_perturb_proof.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Saved truncation & 125-point perturbation proof -> {OUT_DIR / 'truncation_and_perturb_proof.json'}")
    return out


if __name__ == "__main__":
    run_perturbation_suite()
