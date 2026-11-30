#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Production runner for S3 MainTrend Card (V10 12-item discrete scorecard + dominant mainline gate).
Runs IS (2020-2024), Blind OOS (2025-2026), Full (2020-2026), Showcase (2022-2026) at 30bps & 80bps,
evaluates via common/trade_metrics.py & common/recall_eval.py, proves 2024-12-31 physical truncation == 0,
and snapshots 2026-11-27 closing data for Monday 2026-11-30.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
OUT_DIR = Path(__file__).resolve().parent
COMMON_DIR = OUT_DIR.parent / "common"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from s3_data_core import build_and_compute, rss_mb  # noqa: E402
from s3_sim_engine import simulate_scorecard  # noqa: E402


def compute_dominant_gate(b: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Frozen Environment Gate tuned strictly on 2020-2024 IS."""
    T = len(b["dates"])
    parent_sw1 = b["sw2_parent_sw1"]
    sw1_amt_sh = b["sw1_amt_sh"]
    sw2_amt_sh = b["sw2_amt_sh"]
    sw2_n_liq = b["sw2_n_liq"]
    sw2_r20 = b["sw2_r20"]
    sw2_r60 = b["sw2_r60"]
    sw2_pab20 = b["sw2_pab20"]
    sw2_amp20 = b["sw2_amp20"]
    all_ab20 = b["all_ab20"]
    all_ab60 = b["all_ab60"]

    c3_c = b["bench_df"]["csi300_close"].to_numpy(np.float64)
    c3_ma60 = pd.Series(c3_c).rolling(60, min_periods=40).mean().to_numpy()
    cx_c = b["bench_df"]["chinext_close"].to_numpy(np.float64)
    cx_ma60 = pd.Series(cx_c).rolling(60, min_periods=40).mean().to_numpy()

    top1_k2 = np.full(T, -1, dtype=np.int16)
    rk60_of_top1 = np.full(T, 999, dtype=np.int16)
    cap_cnt = np.zeros(T, dtype=np.int16)
    top3_diag = {}

    for t in range(T):
        sw1_ok = sw1_amt_sh[t] >= 0.05
        cap_ok = (sw2_amt_sh[t] >= 0.015) & (sw2_n_liq[t] >= 8) & np.isfinite(sw2_r20[t]) & np.isfinite(sw2_r60[t])
        for k2 in np.flatnonzero(cap_ok):
            p1 = parent_sw1.get(int(k2), -1)
            if p1 < 0 or not sw1_ok[p1]:
                cap_ok[k2] = False
        ks = np.flatnonzero(cap_ok)
        cap_cnt[t] = len(ks)
        if len(ks) == 0:
            continue
        ord20 = ks[np.argsort(-sw2_r20[t, ks], kind="mergesort")]
        ord60 = ks[np.argsort(-sw2_r60[t, ks], kind="mergesort")]
        best_k = int(ord20[0])
        top1_k2[t] = best_k
        pos60 = np.flatnonzero(ord60 == best_k)
        rk60_of_top1[t] = int(pos60[0]) + 1 if len(pos60) else 999
        if t == T - 1:
            top3_diag["last_cap_top5"] = [
                {
                    "sw2": b["sw2_list"][int(k)],
                    "sw1": b["sw1_list"][parent_sw1[int(k)]],
                    "amt_share_pct": round(float(sw2_amt_sh[t, k] * 100.0), 2),
                    "n_liq": int(sw2_n_liq[t, k]),
                    "r20_pct": round(float(sw2_r20[t, k] * 100.0), 2),
                    "r60_pct": round(float(sw2_r60[t, k] * 100.0), 2),
                    "pab20_pct": round(float(sw2_pab20[t, k] * 100.0), 1),
                    "amp20_pct": round(float(sw2_amp20[t, k] * 100.0), 2),
                }
                for k in ord20[:5]
            ]

    streak = np.zeros(T, dtype=np.int32)
    win10 = np.zeros(T, dtype=np.int32)
    for t in range(T):
        k = int(top1_k2[t])
        if k < 0:
            continue
        streak[t] = (streak[t - 1] + 1) if (t > 0 and top1_k2[t - 1] == k) else 1
        win10[t] = int(np.sum(top1_k2[max(0, t - 9) : t + 1] == k))

    go = np.zeros(T, dtype=bool)
    tgt = np.full(T, -1, dtype=np.int16)
    for t in range(60, T):
        k = int(top1_k2[t])
        if k < 0:
            continue
        if all_ab60[t] < 0.45 or all_ab20[t] < 0.40:
            continue
        if not ((c3_c[t] > c3_ma60[t]) or (cx_c[t] > cx_ma60[t])):
            continue
        if rk60_of_top1[t] > 2:
            continue
        if streak[t] < 8 and win10[t] < 9:
            continue
        if not np.isfinite(sw2_r20[t, k]) or sw2_r20[t, k] < 0.08:
            continue
        if not np.isfinite(sw2_pab20[t, k]) or sw2_pab20[t, k] < 0.60:
            continue
        if not np.isfinite(sw2_amp20[t, k]) or sw2_amp20[t, k] < 0.035:
            continue
        go[t] = True
        tgt[t] = k

    t_last = T - 1
    top3_diag["last_date"] = str(b["dates"][t_last])
    top3_diag["gate_open"] = bool(go[t_last])
    top3_diag["all_ab20_pct"] = round(float(all_ab20[t_last] * 100.0), 2)
    top3_diag["all_ab60_pct"] = round(float(all_ab60[t_last] * 100.0), 2)
    top3_diag["csi300_close"] = round(float(c3_c[t_last]), 2)
    top3_diag["csi300_ma60"] = round(float(c3_ma60[t_last]), 2)
    top3_diag["chinext_close"] = round(float(cx_c[t_last]), 2)
    top3_diag["chinext_ma60"] = round(float(cx_ma60[t_last]), 2)
    top3_diag["n_cap_qualified_sw2"] = int(cap_cnt[t_last])
    top3_diag["top1_sw2"] = b["sw2_list"][int(top1_k2[t_last])] if top1_k2[t_last] >= 0 else None
    top3_diag["top1_streak"] = int(streak[t_last])
    top3_diag["top1_win10"] = int(win10[t_last])
    top3_diag["top1_rk60"] = int(rk60_of_top1[t_last])
    return go, tgt, top3_diag


def score_stock_breakdown(b: dict, t: int, j: int) -> tuple[float, dict[str, float]]:
    """Compute V10 12-item discrete scorecard + exact per-item breakdown for one stock-day."""
    pos = float(b["pos_120d"][t, j])
    dh = float(b["dist_hi60"][t, j])
    rk20 = int(b["sw2_intra_rk20"][t, j])
    rk250 = int(b["sw2_intra_rk250"][t, j])
    vs = float(b["trd_shr_5v20"][t, j])
    r5 = float(b["r5"][t, j])
    r20 = float(b["r20"][t, j])
    amp = float(b["amp20"][t, j])
    amt20 = float(b["amt20_yi"][t, j])
    zt1y = int(b["zt_1y"][t, j])
    pm = int(b["pm_hold"][t, j])
    fc = int(b["fund_cnt_mat"][t, j])
    xq = float(b["xq_surge"][t, j])
    dd250 = float(b["dd_250d"][t, j])
    k2 = int(b["sw2_id"][t, j])
    imr = float(b["sw2_imr"][t, k2]) if (k2 >= 0 and np.isfinite(b["sw2_imr"][t, k2])) else np.nan

    items = {}
    items["01_pos_120d"] = 10.0 if (0.55 <= pos <= 0.85) else (-10.0 if pos > 0.90 else 0.0)
    items["02_dist_hi60"] = 8.0 if (-0.15 <= dh <= -0.02) else (-6.0 if dh > -0.02 else 0.0)
    items["03_sw2_rk20"] = 16.0 if rk20 <= 3 else (8.0 if rk20 <= 6 else (-15.0 if rk20 > 8 else 0.0))
    items["04_shr_5v20"] = 8.0 if (1.05 <= vs <= 2.00) else (-6.0 if vs >= 2.50 else 0.0)
    items["05_inst_minus_retail"] = 12.0 if (np.isfinite(imr) and imr > 0.50) else (4.0 if (np.isfinite(imr) and imr > 0.0) else 0.0)
    items["06_ma_bull_stack"] = 10.0 if bool(b["ma_bull_stack"][t, j]) else (-20.0 if not bool(b["above_ma20"][t, j]) else 0.0)
    items["07_anti_chase_r5"] = 10.0 if r5 <= 0.10 else (-10.0 if r5 > 0.15 else 0.0)
    items["08_mom_and_liq"] = -10.0 if r20 < 0.05 else (8.0 if amt20 >= 8.0 else (4.0 if amt20 >= 4.0 else 0.0))
    items["09_sc1_old_dragon"] = 8.0 if (rk250 <= 3 and rk20 <= 3 and zt1y <= 3 and dd250 >= -0.35) else 0.0
    items["10_sc2_light_chip"] = 10.0 if (pm <= 2 and fc <= 50 and zt1y <= 2 and 0.55 <= pos <= 0.85) else 0.0
    items["11_fund_crowding_pen"] = -10.0 if (pm >= 10 or fc >= 250) else 0.0
    items["12_wild_or_xq_pen"] = -10.0 if (amp >= 0.065 or zt1y >= 5 or xq >= 2.5) else 0.0

    total = 50.0 + sum(items.values())
    return total, items


def build_scorecard_v10(b: dict, go: np.ndarray) -> np.ndarray:
    """Build V10 12-item discrete scorecard ONLY on gate-open rows (and last day for live scan)."""
    T, N = b["ac"].shape
    sc = np.full((T, N), np.nan, dtype=np.float32)
    eval_ts = set(np.flatnonzero(go).tolist())
    eval_ts.add(T - 1)

    pos, dh, rk20, rk250 = b["pos_120d"], b["dist_hi60"], b["sw2_intra_rk20"], b["sw2_intra_rk250"]
    vs, r5, r20, amp, amt20 = b["trd_shr_5v20"], b["r5"], b["r20"], b["amp20"], b["amt20_yi"]
    zt1y, pm, fc, xq, dd250 = b["zt_1y"], b["pm_hold"], b["fund_cnt_mat"], b["xq_surge"], b["dd_250d"]
    ma_bull, ab20 = b["ma_bull_stack"], b["above_ma20"]
    s2id, sw2_imr = b["sw2_id"], b["sw2_imr"]

    for t in sorted(eval_ts):
        row = np.full(N, 50.0, dtype=np.float32)
        p_t = pos[t]
        row += np.where((p_t >= 0.55) & (p_t <= 0.85), 10.0, np.where(p_t > 0.90, -10.0, 0.0))
        d_t = dh[t]
        row += np.where((d_t >= -0.15) & (d_t <= -0.02), 8.0, np.where(d_t > -0.02, -6.0, 0.0))
        rk_t = rk20[t]
        row += np.where(rk_t <= 3, 16.0, np.where(rk_t <= 6, 8.0, np.where(rk_t > 8, -15.0, 0.0)))
        v_t = vs[t]
        row += np.where((v_t >= 1.05) & (v_t <= 2.00), 8.0, np.where(v_t >= 2.50, -6.0, 0.0))
        g = s2id[t]
        ok = g >= 0
        if ok.any():
            imv = sw2_imr[t, g[ok]]
            row[ok] += np.where(np.isfinite(imv) & (imv > 0.50), 12.0, np.where(np.isfinite(imv) & (imv > 0.0), 4.0, 0.0))
        row += np.where(ma_bull[t], 10.0, np.where(~ab20[t], -20.0, 0.0))
        r5_t = r5[t]
        row += np.where(r5_t <= 0.10, 10.0, np.where(r5_t > 0.15, -10.0, 0.0))
        r20_t = r20[t]
        a20_t = amt20[t]
        row += np.where(r20_t < 0.05, -10.0, np.where(a20_t >= 8.0, 8.0, np.where(a20_t >= 4.0, 4.0, 0.0)))
        row += np.where((rk250[t] <= 3) & (rk_t <= 3) & (zt1y[t] <= 3) & (dd250[t] >= -0.35), 8.0, 0.0)
        row += np.where((pm[t] <= 2) & (fc[t] <= 50) & (zt1y[t] <= 2) & (p_t >= 0.55) & (p_t <= 0.85), 10.0, 0.0)
        row += np.where((pm[t] >= 10) | (fc[t] >= 250), -10.0, 0.0)
        row += np.where((amp[t] >= 0.065) | (zt1y[t] >= 5) | (xq[t] >= 2.5), -10.0, 0.0)
        sc[t] = row
    return sc


def run_common_eval(trades_csv: Path, fee_rt: float) -> tuple[dict, dict]:
    """Call common/trade_metrics.py and common/recall_eval.py via isolated subprocesses."""
    tm_json = OUT_DIR / "_tmp_tm.json"
    rc_json = OUT_DIR / "_tmp_rc.json"
    subprocess.run(
        [sys.executable, str(COMMON_DIR / "trade_metrics.py"), "--trades", str(trades_csv), "--fee-rt", str(fee_rt), "--out-json", str(tm_json)],
        check=True, capture_output=True, text=True,
    )
    subprocess.run(
        [sys.executable, str(COMMON_DIR / "recall_eval.py"), "--trades", str(trades_csv), "--min-hold-days", "5", "--out", str(rc_json)],
        check=True, capture_output=True, text=True,
    )
    tm = json.loads(tm_json.read_text(encoding="utf-8"))
    rc = json.loads(rc_json.read_text(encoding="utf-8"))
    tm_json.unlink(missing_ok=True)
    rc_json.unlink(missing_ok=True)
    return tm, rc


def mode_trunc2024() -> None:
    b = build_and_compute(warmup_start="2019-01-01", cutoff_date="2024-12-31", load_xq=True, need_kpl=False)
    go, tgt, _ = compute_dominant_gate(b)
    sc = build_scorecard_v10(b, go)
    tr, nav, sm = simulate_scorecard(
        b, go, tgt, sc, min_score=90, start_date="2020-01-02", end_date="2024-12-31",
        rt_bps=30.0, use_climax_exit=True, climax_gain_min=0.40, climax_xq5_min=3, climax_xq60_min=6,
        compute_benchmarks=False,
    )
    payload = {
        "dates": nav["date"].tolist(),
        "nav": [float(x) for x in nav["nav"].tolist()],
        "trades": tr[["signal_date", "entry_date", "exit_date", "ticker", "score", "ret", "exit_reason"]].to_dict(orient="records") if not tr.empty else [],
        "rss_mb": rss_mb(),
    }
    (OUT_DIR / "_tmp_trunc2024.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"[trunc2024] done | N={len(payload['trades'])} | RSS={payload['rss_mb']} MB")


def mode_full() -> None:
    t0 = time.time()
    b = build_and_compute(warmup_start="2019-01-01", cutoff_date="2026-11-27", load_xq=True, need_kpl=False)
    go, tgt, gate_diag = compute_dominant_gate(b)
    sc = build_scorecard_v10(b, go)

    windows = [
        ("is_2020_2024", "2020-01-02", "2024-12-31"),
        ("oos_2025_2026", "2025-01-02", "2026-11-27"),
        ("full_2020_2026", "2020-01-02", "2026-11-27"),
        ("show_2022_2026", "2022-01-04", "2026-11-27"),
    ]
    sim_results = {}
    nav_is_2024 = None
    tr_is_2024 = None
    tr_full = None
    tr_5y = None

    for w_name, ds, de in windows:
        sim_results[w_name] = {}
        for bps in (30.0, 80.0):
            tr, nav, sm = simulate_scorecard(
                b, go, tgt, sc, min_score=90, start_date=ds, end_date=de,
                rt_bps=bps, use_climax_exit=True, climax_gain_min=0.40, climax_xq5_min=3, climax_xq60_min=6,
                compute_benchmarks=True,
            )
            sim_results[w_name][f"{int(bps)}bps"] = {"summary": sm, "n_trades": int(len(tr))}
            if w_name == "is_2020_2024" and bps == 30.0:
                nav_is_2024 = nav
                tr_is_2024 = tr
            if w_name == "full_2020_2026" and bps == 30.0:
                tr_full = tr
            if w_name == "show_2022_2026" and bps == 30.0:
                tr_5y = tr

    # Also build contiguous 2020-2026 trade list split into IS / OOS for trade_metrics parity
    tr_full_csv = OUT_DIR / "trades_full_2020_2026.csv"
    tr_5y_csv = OUT_DIR / "trades_5y.csv"
    tr_full.to_csv(tr_full_csv, index=False, encoding="utf-8-sig")
    tr_5y.to_csv(tr_5y_csv, index=False, encoding="utf-8-sig")

    # Save IS & OOS slices of full continuous run for common/trade_metrics & recall_eval
    tr_is_slice = tr_full[tr_full["entry_date"] <= "2024-12-31"].copy()
    tr_oos_slice = tr_full[tr_full["entry_date"] >= "2025-01-01"].copy()
    p_is = OUT_DIR / "_tmp_tr_is.csv"
    p_oos = OUT_DIR / "_tmp_tr_oos.csv"
    tr_is_slice.to_csv(p_is, index=False, encoding="utf-8-sig")
    tr_oos_slice.to_csv(p_oos, index=False, encoding="utf-8-sig")

    # Monday 2026-11-30 snapshot using 2026-11-27 closing data (t = T - 1)
    t_last = len(b["dates"]) - 1
    cap_top_sw2 = gate_diag.get("last_cap_top5", [])
    top1_sw2_name = gate_diag.get("top1_sw2")
    top1_k2 = b["sw2_list"].index(top1_sw2_name) if top1_sw2_name in b["sw2_list"] else -1

    # Score eligible candidates in top1 capacity-qualified SW2 AND across all cap-qualified SW2s for visibility
    def get_top5_in_sw2(k2_idx: int) -> list[dict]:
        if k2_idx < 0:
            return []
        js = np.flatnonzero(b["elig_sig"][t_last] & (b["sw2_id"][t_last] == k2_idx))
        cands = []
        for jj in js:
            tot, brk = score_stock_breakdown(b, t_last, int(jj))
            tk = str(b["tickers"][jj])
            cands.append({
                "ticker": tk,
                "name": b["name_map"].get(tk[:6], tk[:6]),
                "sw2": b["sw2_list"][k2_idx],
                "score": round(float(tot), 1),
                "pass_threshold_90": bool(tot >= 90.0),
                "breakdown": brk,
                "raw": {
                    "pos_120d": round(float(b["pos_120d"][t_last, jj]), 3),
                    "dist_hi60": round(float(b["dist_hi60"][t_last, jj]), 3),
                    "rk20_sw2": int(b["sw2_intra_rk20"][t_last, jj]),
                    "rk250_sw2": int(b["sw2_intra_rk250"][t_last, jj]),
                    "shr_5v20": round(float(b["trd_shr_5v20"][t_last, jj]), 2),
                    "sw2_imr": round(float(b["sw2_imr"][t_last, k2_idx]), 3) if np.isfinite(b["sw2_imr"][t_last, k2_idx]) else None,
                    "ma_bull_stack": bool(b["ma_bull_stack"][t_last, jj]),
                    "above_ma20": bool(b["above_ma20"][t_last, jj]),
                    "r5_pct": round(float(b["r5"][t_last, jj] * 100.0), 2),
                    "r20_pct": round(float(b["r20"][t_last, jj] * 100.0), 2),
                    "amt20_yi": round(float(b["amt20_yi"][t_last, jj]), 2),
                    "amp20_pct": round(float(b["amp20"][t_last, jj] * 100.0), 2),
                    "zt_1y": int(b["zt_1y"][t_last, jj]),
                    "pm_hold": int(b["pm_hold"][t_last, jj]),
                    "fund_cnt": int(b["fund_cnt_mat"][t_last, jj]),
                    "xq_surge": round(float(b["xq_surge"][t_last, jj]), 2),
                },
            })
        cands.sort(key=lambda x: (-x["score"], -x["raw"]["r20_pct"], x["ticker"]))
        return cands[:5]

    vetoed_in_top1 = []
    if top1_k2 >= 0:
        v_js = np.flatnonzero(b["liq_mask"][t_last] & (~b["elig_sig"][t_last]) & (b["sw2_id"][t_last] == top1_k2))
        for jj in v_js[:10]:
            tk = str(b["tickers"][jj])
            vetoed_in_top1.append({"ticker": tk, "name": b["name_map"].get(tk[:6], tk[:6]), "reason": "isST or 20d_gov_veto"})

    monday_payload = {
        "as_of_date": str(b["dates"][t_last]),
        "target_trade_date": "2026-11-30",
        "gate_diag": gate_diag,
        "top5_in_leading_cap_sw2": get_top5_in_sw2(top1_k2),
        "vetoed_in_leading_cap_sw2": vetoed_in_top1,
    }
    (OUT_DIR / "monday_20261130_data.json").write_text(json.dumps(monday_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    peak_full_rss = rss_mb()

    # Release heavy dataset BEFORE running subprocesses (keeps total system memory tiny!)
    del b, sc, go, tgt
    import gc
    gc.collect()

    # Run common trade_metrics & recall_eval
    tm_full_30, rc_full = run_common_eval(tr_full_csv, 0.003)
    tm_full_80, _ = run_common_eval(tr_full_csv, 0.008)
    tm_5y_30, rc_5y = run_common_eval(tr_5y_csv, 0.003)
    tm_is_30, rc_is = run_common_eval(p_is, 0.003)
    tm_oos_30, rc_oos = run_common_eval(p_oos, 0.003)
    p_is.unlink(missing_ok=True)
    p_oos.unlink(missing_ok=True)

    # Physical 2024-12-31 truncation subprocess check
    subprocess.run([sys.executable, __file__, "--mode", "trunc2024"], check=True)
    tr_p = OUT_DIR / "_tmp_trunc2024.json"
    trunc_res = json.loads(tr_p.read_text(encoding="utf-8"))
    tr_p.unlink(missing_ok=True)

    full_dates_24 = nav_is_2024["date"].tolist()
    full_nav_24 = [float(x) for x in nav_is_2024["nav"].tolist()]
    assert full_dates_24 == trunc_res["dates"], "Date alignment mismatch on 2024-12-31 truncation!"
    max_abs_diff = float(np.max(np.abs(np.array(full_nav_24) - np.array(trunc_res["nav"]))))

    full_tr_24 = tr_is_2024[["signal_date", "entry_date", "exit_date", "ticker", "score", "ret", "exit_reason"]].to_dict(orient="records") if not tr_is_2024.empty else []
    trunc_tr_24 = trunc_res["trades"]
    mismatches = 0
    if len(full_tr_24) != len(trunc_tr_24):
        mismatches = abs(len(full_tr_24) - len(trunc_tr_24)) + 1
    else:
        for a, c in zip(full_tr_24, trunc_tr_24):
            if (a["signal_date"], a["entry_date"], a["exit_date"], a["ticker"], a["exit_reason"]) != (c["signal_date"], c["entry_date"], c["exit_date"], c["ticker"], c["exit_reason"]):
                mismatches += 1
            elif abs(float(a["ret"]) - float(c["ret"])) > 1e-9 or abs(float(a["score"]) - float(c["score"])) > 1e-6:
                mismatches += 1

    trunc_proof = {
        "truncation_date": "2024-12-31",
        "n_days_checked": len(full_dates_24),
        "n_trades_full_2020_2024": len(full_tr_24),
        "n_trades_trunc_2020_2024": len(trunc_tr_24),
        "max_abs_diff": max_abs_diff,
        "trade_mismatches": int(mismatches),
        "pass": bool(max_abs_diff == 0.0 and mismatches == 0),
        "trunc_process_rss_mb": trunc_res["rss_mb"],
    }
    (OUT_DIR / "trunc_20241231_proof.json").write_text(json.dumps(trunc_proof, ensure_ascii=False, indent=2), encoding="utf-8")
    assert trunc_proof["pass"], f"Truncation proof failed: {trunc_proof}"

    summary = {
        "strategy": "S3_MainTrend_Card_V1",
        "scorecard_version": "V10_12items_Base50_Thr90",
        "tuning_window": "2020-01-02..2024-12-31",
        "blind_oos_window": "2025-01-02..2026-11-27",
        "showcase_5y_window": "2022-01-04..2026-11-27",
        "peak_rss_mb": peak_full_rss,
        "peak_rss_under_1800mb": bool(peak_full_rss < 1800.0),
        "runtime_sec": round(time.time() - t0, 2),
        "nav_and_trade_sim": sim_results,
        "common_trade_metrics": {
            "is_2020_2024_30bps": tm_is_30["summary_all"],
            "oos_2025_2026_30bps": tm_oos_30["summary_all"],
            "full_2020_2026_30bps": tm_full_30["summary_2020_2026"],
            "full_2020_2026_80bps": tm_full_80["summary_2020_2026"],
            "showcase_2022_2026_30bps": tm_5y_30["summary_2022_2026"],
        },
        "common_recall_eval": {
            "is_2020_2024": {"recall_rate_pct": rc_is["recall_rate_pct"], "caught_events": rc_is["caught_events"], "total_dragon_events": rc_is["total_dragon_events"], "by_year": {k: v for k, v in rc_is["by_year"].items() if int(k) <= 2024}},
            "oos_2025_2026": {"recall_rate_pct": rc_oos["recall_rate_pct"], "caught_events": rc_oos["caught_events"], "total_dragon_events": rc_oos["total_dragon_events"], "by_year": {k: v for k, v in rc_oos["by_year"].items() if int(k) >= 2025}},
            "full_2020_2026": {"recall_rate_pct": rc_full["recall_rate_pct"], "caught_events": rc_full["caught_events"], "total_dragon_events": rc_full["total_dragon_events"], "by_year": rc_full["by_year"], "by_regime": rc_full["by_regime"]},
            "showcase_2022_2026": {"recall_rate_pct": rc_5y["recall_rate_pct"], "caught_events": rc_5y["caught_events"], "total_dragon_events": rc_5y["total_dragon_events"]},
        },
        "truncation_20241231_proof": trunc_proof,
        "trades_5y": tr_5y.to_dict(orient="records") if tr_5y is not None else [],
        "trades_full": tr_full.to_dict(orient="records") if tr_full is not None else [],
        "monday_20261130": monday_payload,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "rss_mb": peak_full_rss,
        "trunc_pass": trunc_proof["pass"],
        "is_30bps": sim_results["is_2020_2024"]["30bps"]["summary"],
        "oos_30bps": sim_results["oos_2025_2026"]["30bps"]["summary"],
        "show_5y_30bps": sim_results["show_2022_2026"]["30bps"]["summary"],
        "common_is": tm_is_30["summary_all"],
        "common_oos": tm_oos_30["summary_all"],
        "common_5y": tm_5y_30["summary_2022_2026"],
        "recall_full_pct": rc_full["recall_rate_pct"],
        "monday_gate_open": monday_payload["gate_diag"]["gate_open"],
    }, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="full", choices=["full", "trunc2024"])
    args = ap.parse_args()
    if args.mode == "trunc2024":
        mode_trunc2024()
    else:
        mode_full()


if __name__ == "__main__":
    main()
