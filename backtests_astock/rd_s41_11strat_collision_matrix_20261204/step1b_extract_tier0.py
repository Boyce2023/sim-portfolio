#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1b_extract_tier0.py — Extract Tier-0 Dual Core trades & causal switch states (2026-07-01..2026-12-04)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
if str(SIM / "scripts") not in sys.path:
    sys.path.insert(0, str(SIM / "scripts"))

import dual_core_temp_radar as dctr  # noqa: E402


def _build_5b_mtm(
    dates: np.ndarray,
    adj_c: np.ndarray,
    e_idx: int,
    x_idx: int,
    e_adj_open: float,
    exit_adj_px: float,
    fee_rt: float,
) -> list[list[Any]]:
    pairs: list[list[Any]] = []
    prev_adj = e_adj_open
    for tk in range(e_idx, x_idx + 1):
        dt_s = str(dates[tk])[:10]
        if tk < x_idx:
            ac_t = float(adj_c[tk]) if (np.isfinite(adj_c[tk]) and adj_c[tk] > 0) else prev_adj
            pairs.append([dt_s, float(ac_t / prev_adj)])
            prev_adj = ac_t
        else:
            pairs.append([dt_s, float((exit_adj_px * (1.0 - fee_rt)) / prev_adj)])
    return pairs


def extract_5ban_2026(
    df_t1: pd.DataFrame,
    asof_date: str,
    idx_maps: dict[str, dict[str, float]],
    resets_map: dict[str, list[str]],
) -> pd.DataFrame:
    """Extract all 2026 独立五板 trades with causal SZ/SH switch & 1st-5th board yizi forensics."""
    sub = df_t1[df_t1["mkt"].isin(["SH10", "SZ10"])].copy()
    c5_codes = sub.loc[(sub["date"] >= "2026-01-01") & (sub["streak"] >= 5) & (~sub["is_st"]), "code6"].unique()
    sub = sub[sub["code6"].isin(c5_codes)]
    rows: list[dict[str, Any]] = []

    for c6, g in sub.groupby("code6", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        dates = g["date"].to_numpy()
        names = g["name"].to_numpy()
        mkts = g["mkt"].to_numpy()
        opens = g["open"].to_numpy(dtype=np.float64)
        highs = g["high"].to_numpy(dtype=np.float64)
        closes = g["close"].to_numpy(dtype=np.float64)
        adj_c = g["adj_close"].to_numpy(dtype=np.float64)
        qfs = g["qfq_factor"].to_numpy(dtype=np.float64)
        open_rets = g["open_ret"].to_numpy(dtype=np.float64)
        amts = g["amt_yi"].to_numpy(dtype=np.float64)
        is_st_arr = g["is_st"].to_numpy(dtype=bool)
        is_zt = g["is_zt"].to_numpy(dtype=bool)
        is_yizi = g["is_yizi"].to_numpy(dtype=bool)
        is_dt = g["is_dt"].to_numpy(dtype=bool)
        streaks = g["streak"].to_numpy(dtype=np.int32)
        risk10 = g["reg_risk_10d"].to_numpy(dtype=np.int32)
        let10 = g["reg_letter_10d"].to_numpy(dtype=np.int32)
        halt10 = g["halt_10d"].to_numpy(dtype=np.int32)
        zdjk = g["zdjk_active"].to_numpy(dtype=bool)
        ex_short = "SH" if mkts[0] == "SH10" else "SZ"
        idx_m = idx_maps.get("sh000002" if ex_short == "SH" else "sz399107", {})
        r_dates = resets_map.get(c6, [])

        i = 0
        while i < n:
            if str(dates[i]) < "2026-01-01":
                i += 1
                continue
            if streaks[i] == 5 and (not is_st_arr[i]):
                j = i + 1
                entry_idx = sig_idx = None
                while j < n:
                    if is_st_arr[j]:
                        break
                    if (not is_yizi[j]) and np.isfinite(open_rets[j]) and (open_rets[j] <= 0.055 + 1e-8) and opens[j] > 0:
                        entry_idx, sig_idx = j, j - 1
                        break
                    if is_zt[j]:
                        j += 1
                    else:
                        break
                end_walk = entry_idx if entry_idx is not None else j
                while end_walk < n and streaks[end_walk] >= 5:
                    end_walk += 1

                if entry_idx is not None and sig_idx is not None:
                    e_adj_open = float(opens[entry_idx] / dctr._safe_qfq(qfs[entry_idx]))
                    hit = None
                    for k in range(entry_idx + 1, min(n, entry_idx + 4)):
                        p95 = dctr._calc_95_line(dates, closes, qfs, k, idx_m, r_dates, frozen_idx=k - 1)
                        if p95 is not None and highs[k] >= p95 + 0.01 - 1e-6:
                            fill_raw = max(opens[k], p95 + 0.01)
                            hit = (fill_raw / dctr._safe_qfq(qfs[k]), k, str(dates[k]), f"Day{k - entry_idx + 1}_DEV95")
                            break
                    if hit is None and entry_idx + 3 < n:
                        r4_i = entry_idx + 3
                        if not is_dt[r4_i]:
                            hit = (float(adj_c[r4_i]), r4_i, str(dates[r4_i]), "Day4_Close")
                        else:
                            for k_def in range(r4_i + 1, n):
                                if not (np.isfinite(adj_c[k_def - 1]) and np.isfinite(opens[k_def]) and opens[k_def] > 0):
                                    continue
                                dt_px = np.floor(adj_c[k_def - 1] * dctr._safe_qfq(qfs[k_def]) * 0.90 * 100.0 + 0.5) / 100.0
                                is_yz_dt = is_dt[k_def] and (opens[k_def] <= dt_px + 0.011) and (not np.isfinite(highs[k_def]) or highs[k_def] <= dt_px + 0.011)
                                if not is_yz_dt:
                                    hit = (float(opens[k_def] / dctr._safe_qfq(qfs[k_def])), k_def, str(dates[k_def]), "dt_defer_open")
                                    break
                    x_idx = hit[1] if hit else (n - 1)
                    ex_px = hit[0] if hit else float(adj_c[-1])
                    net_030 = (ex_px / e_adj_open) * (1.0 - 0.0030) - 1.0 if e_adj_open > 0 else np.nan
                    net_080 = (ex_px / e_adj_open) * (1.0 - 0.0080) - 1.0 if e_adj_open > 0 else np.nan
                    segs30 = _build_5b_mtm(dates, adj_c, entry_idx, x_idx, e_adj_open, ex_px, 0.0030)
                    segs80 = _build_5b_mtm(dates, adj_c, entry_idx, x_idx, e_adj_open, ex_px, 0.0080)

                    # First 5 boards yizi forensics (indices max(0, i-4) .. i)
                    lo5 = max(0, i - 4)
                    yz5 = is_yizi[lo5 : i + 1]
                    yizi_cnt_5b = int(yz5.sum())
                    max_run = cur_run = 0
                    for b in yz5:
                        cur_run = (cur_run + 1) if b else 0
                        max_run = max(max_run, cur_run)
                    reg_flag = int(dctr._reg_veto_row(int(risk10[sig_idx]), int(let10[sig_idx]), int(halt10[sig_idx]), bool(zdjk[sig_idx])))
                    rows.append({
                        "code6": c6, "name": str(names[sig_idx]), "mkt": ex_short,
                        "signal_date": str(dates[sig_idx])[:10], "buy_date": str(dates[entry_idx])[:10],
                        "exit_date": str(dates[x_idx])[:10], "exit_hhmm": 925 if (hit and ("DEV95" in hit[3] or "defer" in hit[3])) else 1500,
                        "exit_reason": hit[3] if hit else "Pending_MTM", "is_settled": hit is not None,
                        "sig_streak": int(streaks[sig_idx]), "is_deferred_6plus": int(streaks[sig_idx]) >= 6,
                        "yizi_cnt_5b": yizi_cnt_5b, "yizi_max_run_5b": max_run,
                        "entry_gap_pct": round(float(open_rets[entry_idx] * 100.0), 2),
                        "amt_yi_sig": round(float(amts[sig_idx]), 2), "reg_any_flag": reg_flag,
                        "net_ret": float(net_030), "net_ret_080": float(net_080),
                        "mtm_pairs_json": json.dumps(segs30), "mtm_pairs_080_json": json.dumps(segs80),
                    })
                i = max(i + 1, end_walk)
            else:
                i += 1

    tdf = pd.DataFrame(rows).sort_values(["buy_date", "amt_yi_sig", "code6"], ascending=[True, False, True], kind="mergesort").reset_index(drop=True)
    # Causal SZ/SH switch state exactly matching dual_core_temp_radar._mkt_switch
    hist_by_mkt: dict[str, list[tuple[str, float, int]]] = {"SZ": [], "SH": []}
    sw_on_list = []
    for r in tdf.itertuples(index=False):
        bdt = r.buy_date
        mk = r.mkt
        settled = [x for x in sorted(hist_by_mkt[mk], key=lambda x: x[0]) if x[0] < bdt]
        sub_m = settled[-3:]
        if len(sub_m) < 2:
            on = False
        else:
            reg_cnt = sum(x[2] for x in sub_m)
            l2 = sub_m[-2:]
            loss2 = all(x[1] < 0 for x in l2)
            loss3 = (len(sub_m) == 3 and sum(1 for x in sub_m if x[1] > 0) <= 1 and float(np.mean([x[1] for x in sub_m])) < 0)
            on = not (reg_cnt >= 2 or loss2 or loss3)
        sw_on_list.append(bool(on))
        if r.is_settled:
            hist_by_mkt[mk].append((r.exit_date, float(r.net_ret), int(r.reg_any_flag)))
    tdf["mkt_switch_on"] = sw_on_list
    tdf["actionable_sz_avoid_sw"] = (tdf["mkt"] == "SZ") & (tdf["reg_any_flag"] == 0) & tdf["mkt_switch_on"]
    tdf["actionable_all10_avoid_sw"] = (tdf["reg_any_flag"] == 0) & tdf["mkt_switch_on"]
    return tdf
