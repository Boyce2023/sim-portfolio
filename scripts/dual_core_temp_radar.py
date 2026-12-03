#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
dual_core_temp_radar.py — A股双核暂态红利只读雷达 CLI（直接消费 Table 1: stock_flow_chip_pit.parquet）

面向每日 15:01 盘后与 09:25 竞价并列播报（严格只读、零 yfinance、零未来函数、<3秒极速运行）：
  - 核 1：独立五板（深市避函）（游资连板生态）
      沪深分开开关状态（深市 ON/OFF、沪市 ON/OFF，近 3 笔监管风险与胜率因果规则）、
      当日最新 >=5 板候选与次日 <= +5.5% 开盘上限、在持跟踪与 95% 严重异动止盈线。
  - 核 2：独立20cm（20cm 涨停叠加龙虎榜机构净买入 >= 0.8 亿 + 无重点监控，机构硬科技生态）
      机械因果开关状态（近 3 笔亏 2 笔且均亏或连亏 2 笔超 -3% 转 OFF）、
      当日最新合规 20cm 机构涨停买点（含机构净买额与重点监控核验）、近 3 日在途持仓跟踪清单。

用法：
  /opt/homebrew/bin/python3.13 sim-portfolio/scripts/dual_core_temp_radar.py [--asof YYYY-MM-DD] [--json]
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
FEATURE_PARQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
IDX_CACHE = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
SEVERE_HIS = SIM / "data/kpl/severe_his.json"

NEEDED_COLS = [
    "date", "code6", "name", "mkt", "is_st", "listed_days",
    "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
    "ret", "open_ret", "amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi",
    "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d",
    "lhb_inst_net_yi", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active",
]


def _load_indices() -> dict[str, dict[str, float]]:
    if not IDX_CACHE.exists():
        return {}
    raw = json.load(open(IDX_CACHE, "r", encoding="utf-8"))
    out: dict[str, dict[str, float]] = {}
    for k in ("sh000002", "sz399107", "sh000300"):
        v = raw.get(k)
        if isinstance(v, dict):
            out[k] = {str(dt)[:10]: float(px) for dt, px in v.items()}
        elif isinstance(v, list):
            mp: dict[str, float] = {}
            for row in v:
                if isinstance(row, (list, tuple)) and len(row) >= 2:
                    mp[str(row[0])[:10]] = float(row[2] if len(row) > 2 else row[1])
                elif isinstance(row, dict) and row.get("date"):
                    mp[str(row["date"])[:10]] = float(row["close"])
            out[k] = mp
    return out


def _load_severe_resets(asof_date: str) -> dict[str, list[str]]:
    if not SEVERE_HIS.exists():
        return {}
    rows = json.load(open(SEVERE_HIS, "r", encoding="utf-8")).get("rows", [])
    resets: dict[str, set[str]] = {}
    for r in rows:
        if len(r) >= 19:
            tag = str(r[2])
            if any(k in tag for k in ("10日100", "30日200", "同向异动", "停牌核查")):
                dt = str(r[18])[:10]
                if "2025-12-01" <= dt <= asof_date:
                    resets.setdefault(str(r[0]).zfill(6), set()).add(dt)
    return {k: sorted(v) for k, v in resets.items()}


def _calc_95_line(
    dates: np.ndarray,
    closes: np.ndarray,
    qfs: np.ndarray,
    end_idx: int,
    idx_m: dict[str, float],
    resets: list[str],
    frozen_idx: int | None = None,
) -> float | None:
    """Calculate 10-day 100% severe-abnormal 95% profit-lock price as of frozen_idx (default end_idx)."""
    f_i = end_idx if frozen_idx is None else frozen_idx
    if f_i < 0 or not idx_m:
        return None
    frz_d = str(dates[f_i])
    cur_d = str(dates[end_idx])
    idx_prev = idx_m.get(frz_d)
    if not idx_prev:
        return None
    floor_d = max(
        [rd for rd in resets if (rd <= cur_d if (frozen_idx is None or frozen_idx == end_idx) else rd < cur_d)],
        default="1900-01-01",
    )
    cur_qf = float(qfs[end_idx] or 1.0)
    hi = f_i + 1
    cands = []
    for j in range(max(0, hi - 10), hi):
        od = str(dates[j])
        if od < floor_d:
            continue
        ib = idx_m.get(od)
        if not ib:
            continue
        oqf = float(qfs[j] or 1.0)
        p95 = float(closes[j]) * oqf / cur_qf * (0.95 + idx_prev / ib)
        cands.append(p95)
    if not cands:
        return None
    return math.ceil(min(cands) * 100.0 - 1e-8) / 100.0


def _reg_veto_row(risk10: int, let10: int, halt10: int, zdjk: bool) -> bool:
    return (risk10 >= 2) or (let10 >= 1) or (halt10 >= 1) or bool(zdjk)


def _eval_core1_5board(
    df: pd.DataFrame,
    asof_date: str,
    idx_maps: dict[str, dict[str, float]],
    resets_map: dict[str, list[str]],
) -> dict[str, Any]:
    """
    Core 1: 独立五板（深市避函）（游资连板生态）
    """
    sub = df[df["mkt"].isin(["SH10", "SZ10"])].copy()
    trades: list[dict[str, Any]] = []
    live_new: list[dict[str, Any]] = []
    live_hold: list[dict[str, Any]] = []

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
        rfms = g["real_free_mcap_yi"].to_numpy(dtype=np.float64)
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
                # Walk forward j = i + 1 .. while streak >= 5 & non-ST
                j = i + 1
                entry_idx = None
                sig_idx = None
                while j < n:
                    if is_st_arr[j]:
                        break
                    if (not is_yizi[j]) and np.isfinite(open_rets[j]) and (open_rets[j] <= 0.055 + 1e-8) and opens[j] > 0:
                        entry_idx = j
                        sig_idx = j - 1
                        break
                    if is_zt[j]:
                        j += 1
                    else:
                        break
                end_walk = entry_idx if entry_idx is not None else j
                while end_walk < n and streaks[end_walk] >= 5:
                    end_walk += 1

                if entry_idx is not None and sig_idx is not None:
                    e_adj_open = opens[entry_idx] / (qfs[entry_idx] or 1.0)
                    hit = None
                    for k in range(entry_idx + 1, min(n, entry_idx + 4)):
                        p95 = _calc_95_line(dates, closes, qfs, k, idx_m, r_dates, frozen_idx=k - 1)
                        if p95 is not None and highs[k] >= p95 + 0.01 - 1e-6:
                            fill_raw = max(opens[k], p95 + 0.01)
                            fill_adj = fill_raw / (qfs[k] or 1.0)
                            hit = (fill_adj, str(dates[k]), f"Day{k - entry_idx + 1}_DEV95")
                            break
                    if hit is None and entry_idx + 3 < n:
                        r4_i = entry_idx + 3
                        if not is_dt[r4_i]:
                            hit = (adj_c[r4_i], str(dates[r4_i]), "Day4_Close")
                        else:
                            for k_def in range(r4_i + 1, n):
                                dt_px = np.floor(adj_c[k_def - 1] * (qfs[k_def] or 1.0) * 0.90 * 100.0 + 0.5) / 100.0
                                is_yz_dt = is_dt[k_def] and (opens[k_def] <= dt_px + 0.011) and (highs[k_def] <= dt_px + 0.011)
                                if (not is_yz_dt) and opens[k_def] > 0:
                                    hit = (opens[k_def] / (qfs[k_def] or 1.0), str(dates[k_def]), "dt_defer_open")
                                    break

                    reg_sig = _reg_veto_row(int(risk10[sig_idx]), int(let10[sig_idx]), int(halt10[sig_idx]), bool(zdjk[sig_idx]))
                    reg_flag = int(reg_sig)

                    net030 = round((hit[0] / e_adj_open - 1.0 - 0.003) * 100.0, 2) if hit else None
                    mtm = round((adj_c[-1] / e_adj_open - 1.0 - 0.003) * 100.0, 2) if hit is None else None
                    tr_rec = {
                        "code": c6,
                        "name": str(names[sig_idx]),
                        "mkt": ex_short,
                        "signal_date": str(dates[sig_idx]),
                        "entry_date": str(dates[entry_idx]),
                        "entry_open": round(float(opens[entry_idx]), 2),
                        "entry_gap_pct": round(float(open_rets[entry_idx] * 100.0), 2),
                        "exit_date": hit[1] if hit else None,
                        "exit_reason": hit[2] if hit else "Pending",
                        "net030_pct": net030,
                        "mtm_pct": mtm,
                        "reg_any_flag": reg_flag,
                        "hold_day": (n - entry_idx) if hit is None else None,
                    }
                    trades.append(tr_rec)

                    # Check if currently in-flight holding on asof_date (even if streak broke on D2/D3)
                    if hit is None and str(dates[-1]) == asof_date:
                        p95_next = _calc_95_line(dates, closes, qfs, n - 1, idx_m, r_dates, frozen_idx=n - 1)
                        live_hold.append({
                            "code": c6,
                            "name": str(names[-1]),
                            "mkt": ex_short,
                            "streak": int(streaks[-1]),
                            "close": round(float(closes[-1]), 2),
                            "amt_yi": round(float(amts[-1]), 2),
                            "entry_date": str(dates[entry_idx]),
                            "hold_day": int(n - entry_idx),
                            "mtm_pct": mtm,
                            "ref_95_line": p95_next,
                            "reg_veto": bool(reg_flag),
                        })

                i = max(i + 1, end_walk)
            else:
                i += 1

        # Also check asof_date live >=5B un-triggered candidates
        if str(dates[-1]) == asof_date and streaks[-1] >= 5 and (not is_st_arr[-1]):
            cur_strk = int(streaks[-1])
            already_held_codes = {x["code"] for x in live_hold}
            if c6 not in already_held_codes:
                # Verify if already triggered earlier in this streak
                five_idx = max(0, n - cur_strk + 4)
                already_trig = False
                for jj in range(five_idx + 1, n):
                    if (not is_yizi[jj]) and np.isfinite(open_rets[jj]) and (open_rets[jj] <= 0.055 + 1e-8) and opens[jj] > 0:
                        already_trig = True
                        break
                p95_next = _calc_95_line(dates, closes, qfs, n - 1, idx_m, r_dates, frozen_idx=n - 1)
                reg_v = _reg_veto_row(int(risk10[-1]), int(let10[-1]), int(halt10[-1]), bool(zdjk[-1]))
                if already_trig:
                    live_hold.append({
                        "code": c6,
                        "name": str(names[-1]),
                        "mkt": ex_short,
                        "streak": cur_strk,
                        "close": round(float(closes[-1]), 2),
                        "amt_yi": round(float(amts[-1]), 2),
                        "entry_date": None,
                        "hold_day": None,
                        "mtm_pct": None,
                        "ref_95_line": p95_next,
                        "reg_veto": reg_v,
                    })
                else:
                    live_new.append({
                        "code": c6,
                        "name": str(names[-1]),
                        "mkt": ex_short,
                        "streak": cur_strk,
                        "close": round(float(closes[-1]), 2),
                        "cap_open_55": round(float(closes[-1] * 1.055), 2),
                        "amt_yi": round(float(amts[-1]), 2),
                        "real_free_mcap_yi": round(float(rfms[-1]), 2) if np.isfinite(rfms[-1]) else None,
                        "risk10": int(risk10[-1]),
                        "letter10": int(let10[-1]),
                        "halt10": int(halt10[-1]),
                        "zdjk": bool(zdjk[-1]),
                        "reg_veto": reg_v,
                        "ref_95_line": p95_next,
                    })

    tdf = pd.DataFrame(trades)
    settled = (
        tdf[tdf["exit_date"].notna() & (tdf["exit_date"] <= asof_date)]
        .sort_values(["entry_date", "code"], kind="mergesort")
        if not tdf.empty
        else pd.DataFrame()
    )

    def _mkt_switch(mkt_key: str) -> dict[str, Any]:
        if settled.empty:
            return {"on": False, "status": "OFF (历史样本不足)", "recent_3": []}
        sub_m = settled[settled["mkt"] == mkt_key].tail(3)
        if len(sub_m) < 2:
            return {"on": False, "status": "OFF (历史样本不足)", "recent_3": sub_m.to_dict("records")}
        reg_cnt = int(sub_m["reg_any_flag"].sum())
        reg_spike = reg_cnt >= 2
        l2 = sub_m.tail(2)
        loss2 = bool((l2["net030_pct"] < 0).all())
        loss3 = bool(len(sub_m) == 3 and (sub_m["net030_pct"] > 0).sum() <= 1 and sub_m["net030_pct"].mean() < 0)
        if reg_spike or loss2 or loss3:
            reasons = []
            if reg_spike:
                reasons.append(f"近3笔{reg_cnt}笔撞监管风险/函")
            if loss2:
                reasons.append("近2笔连亏")
            if loss3:
                reasons.append("近3笔均值转负")
            msg = f"OFF ({'+'.join(reasons)})"
            is_on = False
        else:
            wr = float((sub_m["net030_pct"] > 0).mean() * 100.0)
            avg_r = float(sub_m["net030_pct"].mean())
            msg = f"ON (近{len(sub_m)}笔胜率{wr:.0f}%, 均盈{avg_r:+.1f}%)"
            is_on = True
        rec_cols = ["code", "name", "entry_date", "exit_date", "net030_pct", "reg_any_flag"]
        return {"on": is_on, "status": msg, "recent_3": sub_m[rec_cols].to_dict("records")}

    sz_sw = _mkt_switch("SZ")
    sh_sw = _mkt_switch("SH")
    for item in live_new:
        sw_on = sz_sw["on"] if item["mkt"] == "SZ" else sh_sw["on"]
        item["mkt_switch"] = sw_on
        item["actionable"] = bool(sw_on and (not item["reg_veto"]))
    live_new.sort(key=lambda x: (-x["streak"], -x["amt_yi"]))
    live_hold.sort(key=lambda x: (-x["streak"], x["code"]))

    return {
        "switches": {"SZ": sz_sw, "SH": sh_sw},
        "candidates": live_new,
        "holdings": live_hold,
        "settled_count_2026": int(len(settled)),
    }


def _eval_core2_20cm_inst(df: pd.DataFrame, asof_date: str) -> dict[str, Any]:
    """
    Core 2: 独立20cm（20cm 涨停叠加龙虎榜机构净买入 >= 0.8 亿 + 无重点监控，机构硬科技生态）
    Causal switch (run_sym_switch):
      ON -> OFF: last 3 settled >=2 losses AND mean < 0, OR last 2 consecutive settled both < -3.0%
      OFF -> ON: last 1 settled > +3.0%, OR last 2 settled mean > +1.0%
    """
    sub = df[(df["mkt"] == "20cm") & (~df["is_st"])].copy()
    all_dates = sorted(df["date"].unique())
    date_pos = {d: i for i, d in enumerate(all_dates)}

    # Collect raw signals (signal_date < asof_date so entry_date <= asof_date)
    raw_trades: list[dict[str, Any]] = []
    for c6, g in sub.groupby("code6", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        dates = g["date"].to_numpy()
        names = g["name"].to_numpy()
        opens = g["open"].to_numpy(dtype=np.float64)
        highs = g["high"].to_numpy(dtype=np.float64)
        adj_c = g["adj_close"].to_numpy(dtype=np.float64)
        qfs = g["qfq_factor"].to_numpy(dtype=np.float64)
        open_rets = g["open_ret"].to_numpy(dtype=np.float64)
        amts = g["amt_yi"].to_numpy(dtype=np.float64)
        ldays = g["listed_days"].to_numpy(dtype=np.int32)
        is_zt = g["is_zt"].to_numpy(dtype=bool)
        is_yizi = g["is_yizi"].to_numpy(dtype=bool)
        is_dt = g["is_dt"].to_numpy(dtype=bool)
        inst_net = pd.Series(g["lhb_inst_net_yi"]).fillna(0.0).to_numpy(dtype=np.float64)
        risk10 = g["reg_risk_10d"].to_numpy(dtype=np.int32)
        let10 = g["reg_letter_10d"].to_numpy(dtype=np.int32)
        halt10 = g["halt_10d"].to_numpy(dtype=np.int32)
        zdjk = g["zdjk_active"].to_numpy(dtype=bool)

        last_entry_pos = -9999
        for i in range(n - 1):
            sd = str(dates[i])
            if sd < "2026-01-01" or sd >= asof_date:
                continue
            if ldays[i] <= 20:
                continue
            if not (is_zt[i] and inst_net[i] >= 0.8):
                continue
            ei = i + 1
            ed = str(dates[ei])
            if opens[ei] <= 0 or is_yizi[ei]:
                continue
            if _reg_veto_row(int(risk10[i]), int(let10[i]), int(halt10[i]), bool(zdjk[i])):
                continue
            ed_pos = date_pos[ed]
            if ed_pos - last_entry_pos < 4:
                continue
            last_entry_pos = ed_pos

            e_adj_open = opens[ei] / (qfs[ei] or 1.0)
            hit = None
            tgt = ei + 3
            if tgt < n:
                if not is_dt[tgt]:
                    hit = (adj_c[tgt], str(dates[tgt]), "D4_Close")
                else:
                    for k_def in range(tgt + 1, n):
                        dt_px = np.floor(adj_c[k_def - 1] * (qfs[k_def] or 1.0) * 0.80 * 100.0 + 0.5) / 100.0
                        is_yz_dt = is_dt[k_def] and (opens[k_def] <= dt_px + 0.011) and (highs[k_def] <= dt_px + 0.011)
                        if (not is_yz_dt) and opens[k_def] > 0:
                            hit = (opens[k_def] / (qfs[k_def] or 1.0), str(dates[k_def]), "dt_defer_open")
                            break

            net030 = round((hit[0] / e_adj_open - 1.0 - 0.003) * 100.0, 2) if hit else None
            mtm = round((adj_c[-1] / e_adj_open - 1.0 - 0.003) * 100.0, 2) if hit is None else None
            raw_trades.append({
                "code": c6,
                "name": str(names[i]),
                "signal_date": sd,
                "entry_date": ed,
                "entry_open_pct": round(float(open_rets[ei] * 100.0), 2),
                "amt_yi": round(float(amts[i]), 2),
                "lhb_inst_net_yi": round(float(inst_net[i]), 2),
                "exit_date": hit[1] if hit else None,
                "exit_reason": hit[2] if hit else "Pending",
                "net030": net030,
                "mtm": mtm,
                "hold_day": int(date_pos[asof_date] - ed_pos + 1) if hit is None else None,
            })

    # Run causal switch state machine across all settled trades up to asof_date
    tdf = pd.DataFrame(raw_trades)
    is_off = False
    hist: list[tuple[str, float, str, str]] = []
    if not tdf.empty:
        tdf = tdf.sort_values(["entry_date", "amt_yi", "code"], ascending=[True, False, True], kind="mergesort").reset_index(drop=True)
        for _, r in tdf.iterrows():
            ed = r["entry_date"]
            settled = [x for x in hist if x[0] < ed]
            if not is_off:
                if len(settled) >= 3:
                    l3 = settled[-3:]
                    if sum(1 for x in l3 if x[1] > 0) <= 1 and float(np.mean([x[1] for x in l3])) < 0:
                        is_off = True
                if len(settled) >= 2 and settled[-1][1] < -3.0 and settled[-2][1] < -3.0:
                    is_off = True
            else:
                if len(settled) >= 1 and settled[-1][1] > 3.0:
                    is_off = False
                elif len(settled) >= 2 and float(np.mean([settled[-1][1], settled[-2][1]])) > 1.0:
                    is_off = False
            if pd.notna(r["net030"]) and r["exit_date"] is not None:
                hist.append((str(r["exit_date"]), float(r["net030"]), r["code"], r["name"]))

        # Final causal state as of asof_date close (including trades settled ON asof_date)
        settled_asof = sorted([x for x in hist if x[0] <= asof_date], key=lambda x: (x[0], x[2]))
        if not is_off:
            if len(settled_asof) >= 3:
                l3 = settled_asof[-3:]
                if sum(1 for x in l3 if x[1] > 0) <= 1 and float(np.mean([x[1] for x in l3])) < 0:
                    is_off = True
            if len(settled_asof) >= 2 and settled_asof[-1][1] < -3.0 and settled_asof[-2][1] < -3.0:
                is_off = True
        else:
            if len(settled_asof) >= 1 and settled_asof[-1][1] > 3.0:
                is_off = False
            elif len(settled_asof) >= 2 and float(np.mean([settled_asof[-1][1], settled_asof[-2][1]])) > 1.0:
                is_off = False
    else:
        settled_asof = []

    sw_on = not is_off
    last3 = settled_asof[-3:]
    wr3 = (sum(1 for x in last3 if x[1] > 0) / len(last3) * 100.0) if last3 else 0.0
    avg3 = float(np.mean([x[1] for x in last3])) if last3 else 0.0
    sw_status = (
        f"ON (近{len(last3)}笔胜率{wr3:.0f}%, 均盈{avg3:+.1f}%)"
        if sw_on
        else f"OFF (近3笔触发因果熔断, 均盈{avg3:+.1f}%)"
    )

    # Today's live 20cm ZT + Inst LHB candidates as of asof_date
    dnow = sub[(sub["date"] == asof_date) & (sub["listed_days"] > 20) & sub["is_zt"]].copy()
    dnow["inst_net"] = dnow["lhb_inst_net_yi"].fillna(0.0)
    cands_08, watch_pos = [], []
    for _, r in dnow[dnow["inst_net"] > 0.0].sort_values("inst_net", ascending=False).iterrows():
        reg_v = _reg_veto_row(int(r["reg_risk_10d"]), int(r["reg_letter_10d"]), int(r["halt_10d"]), bool(r["zdjk_active"]))
        item = {
            "code": str(r["code6"]),
            "name": str(r["name"]),
            "close": round(float(r["close"]), 2),
            "ret_pct": round(float(r["ret"] * 100.0), 2),
            "amt_yi": round(float(r["amt_yi"]), 2),
            "real_free_mcap_yi": round(float(r["real_free_mcap_yi"]), 2) if pd.notna(r["real_free_mcap_yi"]) else None,
            "lhb_inst_net_yi": round(float(r["inst_net"]), 4),
            "zdjk": bool(r["zdjk_active"]),
            "reg_veto": reg_v,
            "actionable": bool(sw_on and (not reg_v) and float(r["inst_net"]) >= 0.8),
        }
        if float(r["inst_net"]) >= 0.8:
            cands_08.append(item)
        else:
            watch_pos.append(item)

    # In-flight pending holdings (last 3 trading days)
    pending = []
    if not tdf.empty:
        pend_df = tdf[tdf["exit_reason"] == "Pending"].sort_values(["entry_date", "amt_yi", "code"], ascending=[True, False, True], kind="mergesort")
        for _, r in pend_df.iterrows():
            pending.append({
                "code": r["code"],
                "name": r["name"],
                "signal_date": r["signal_date"],
                "entry_date": r["entry_date"],
                "hold_day": int(r["hold_day"]),
                "entry_open_pct": float(r["entry_open_pct"]),
                "lhb_inst_net_yi": float(r["lhb_inst_net_yi"]),
                "mtm_pct": float(r["mtm"]),
            })

    return {
        "switch": {
            "on": sw_on,
            "status": sw_status,
            "recent_settled": [{"exit_date": x[0], "net030": x[1], "code": x[2], "name": x[3]} for x in last3],
        },
        "candidates_ge_08": cands_08,
        "watch_inst_positive": watch_pos,
        "pending_holdings": pending,
        "settled_count_2026": int(len(settled_asof)),
    }


def run_radar(asof_date: str | None = None) -> dict[str, Any]:
    t0 = time.time()
    if not FEATURE_PARQ.exists():
        raise FileNotFoundError(f"Missing Table 1: {FEATURE_PARQ}")

    if asof_date is None:
        dt_tbl = pq.read_table(FEATURE_PARQ, columns=["date"], filters=[("date", ">=", "2026-11-01")])
        asof_date = max(dt_tbl.column("date").to_pylist())

    tbl = pq.read_table(
        FEATURE_PARQ,
        columns=NEEDED_COLS,
        filters=[("date", ">=", "2025-12-01"), ("date", "<=", asof_date)],
    )
    df = tbl.to_pandas()
    if df.empty:
        raise RuntimeError(f"No data found in {FEATURE_PARQ} up to {asof_date}")
    actual_asof = str(df["date"].max())

    idx_maps = _load_indices()
    resets_map = _load_severe_resets(actual_asof)

    core1 = _eval_core1_5board(df, actual_asof, idx_maps, resets_map)
    core2 = _eval_core2_20cm_inst(df, actual_asof)

    return {
        "asof_date": actual_asof,
        "source_table": str(FEATURE_PARQ),
        "elapsed_sec": round(time.time() - t0, 3),
        "core1_5board": core1,
        "core2_20cm_inst08": core2,
    }


def _print_report(res: dict[str, Any]) -> None:
    c1 = res["core1_5board"]
    c2 = res["core2_20cm_inst08"]
    print(f"=== 双核暂态红利雷达 (PIT 截至 {res['asof_date']} | 耗时 {res['elapsed_sec']:.2f}s) ===")
    print("\n[核 1] 独立五板（深市避函） (游资连板生态)")
    print(f"  • 深市开关: {c1['switches']['SZ']['status']}")
    print(f"  • 沪市开关: {c1['switches']['SH']['status']}")
    print(f"  • 当日>=5板新候选 ({len(c1['candidates'])}只):")
    if not c1["candidates"]:
        print("    (无)")
    for x in c1["candidates"]:
        act = "可执行" if x["actionable"] else ("开关关" if not x["mkt_switch"] else "监管否决")
        print(
            f"    - {x['code']} {x['name']} [{x['mkt']} {x['streak']}板] 收{x['close']:.2f} | "
            f"次日<=+5.5%上限{x['cap_open_55']:.2f} | 额{x['amt_yi']:.2f}亿 | 95%线{x['ref_95_line']} | {act}"
        )
    print(f"  • 在持跟踪 ({len(c1['holdings'])}只):")
    if not c1["holdings"]:
        print("    (无)")
    for x in c1["holdings"]:
        mtm_s = f" | 浮盈{x['mtm_pct']:+.2f}% (D{x['hold_day']})" if x["mtm_pct"] is not None else ""
        print(
            f"    - {x['code']} {x['name']} [{x['mkt']} {x['streak']}板] 收{x['close']:.2f} | "
            f"95%异动止盈线={x['ref_95_line']}{mtm_s}"
        )

    print("\n[核 2] 独立20cm (20cm封死涨停 + 龙虎榜机构净买>=0.8亿 + 无重点监控)")
    print(f"  • 机械开关: {c2['switch']['status']}")
    print(f"  • 当日>=0.8亿买点 ({len(c2['candidates_ge_08'])}只):")
    if not c2["candidates_ge_08"]:
        print("    (无)")
    for x in c2["candidates_ge_08"]:
        tag = "重点监控否决" if x["zdjk"] else ("监管否决" if x["reg_veto"] else ("可执行" if x["actionable"] else "开关关"))
        print(
            f"    - {x['code']} {x['name']} 收{x['close']:.2f} ({x['ret_pct']:+.2f}%) | "
            f"机构净买{x['lhb_inst_net_yi']:+.2f}亿 | 额{x['amt_yi']:.2f}亿 | {tag}"
        )
    if c2["watch_inst_positive"]:
        print(f"  • 机构净买>0但<0.8亿观察 ({len(c2['watch_inst_positive'])}只):")
        for x in c2["watch_inst_positive"]:
            print(f"    - {x['code']} {x['name']} 收{x['close']:.2f} | 机构净买{x['lhb_inst_net_yi']:+.4f}亿 | 额{x['amt_yi']:.2f}亿 | 监控={x['zdjk']}")
    print(f"  • 近3日在途持仓跟踪 ({len(c2['pending_holdings'])}只):")
    if not c2["pending_holdings"]:
        print("    (无)")
    for x in c2["pending_holdings"]:
        print(
            f"    - {x['code']} {x['name']} | 买日{x['entry_date']}(D{x['hold_day']}/4) | "
            f"开{x['entry_open_pct']:+.2f}% | 机构+{x['lhb_inst_net_yi']:.2f}亿 | MTM={x['mtm_pct']:+.2f}%"
        )




def format_dual_core_summary(res: dict[str, Any]) -> str:
    """格式化双核暂态雷达（独立五板 + 独立20cm）紧凑摘要，供早盘/盘后日报挂接。"""
    c1 = res.get("core1_5board") or {}
    c2 = res.get("core2_20cm_inst08") or {}
    sz_s = (c1.get("switches") or {}).get("SZ", {}).get("status", "未知")
    sh_s = (c1.get("switches") or {}).get("SH", {}).get("status", "未知")
    c1_cands = c1.get("candidates") or []
    c1_hold = c1.get("holdings") or []
    c2_sw = (c2.get("switch") or {}).get("status", "未知")
    c2_cands = c2.get("candidates_ge_08") or []
    c2_watch = c2.get("watch_inst_positive") or []
    c2_pend = c2.get("pending_holdings") or []

    c1_c_str = (
        "、".join(
            f"{x['code']} {x['name']}({x['mkt']}{x['streak']}板,上限{x['cap_open_55']:.2f},95%={x['ref_95_line']},{'可做' if x['actionable'] else '禁做'})"
            for x in c1_cands
        )
        if c1_cands else "无"
    )
    c1_h_str = (
        "、".join(
            f"{x['code']} {x['name']}(95%={x['ref_95_line']}" + (f",MTM{x['mtm_pct']:+.1f}%" if x.get("mtm_pct") is not None else "") + ")"
            for x in c1_hold
        )
        if c1_hold else "无"
    )
    c2_c_str = (
        "、".join(
            f"{x['code']} {x['name']}(机构{x['lhb_inst_net_yi']:+.2f}亿,{'可做' if x['actionable'] else ('监控否决' if x.get('zdjk') else '关/否决')})"
            for x in c2_cands
        )
        if c2_cands else "无"
    )
    c2_w_str = (
        "、".join(f"{x['code']} {x['name']}({x['lhb_inst_net_yi']:+.2f}亿)" for x in c2_watch[:4])
        if c2_watch else "无"
    )
    lines = [
        f"=== [10] 双核暂态雷达（独立五板 + 独立20cm）(PIT截至 {res.get('asof_date', '?')} | 耗时 {res.get('elapsed_sec', 0):.2f}s) ===",
        f"  · [核 1] 独立五板（深市避函）: 深={sz_s} | 沪={sh_s}",
        f"      新候选({len(c1_cands)}): {c1_c_str} | 在持({len(c1_hold)}): {c1_h_str}",
        f"  · [核 2] 独立20cm (20cm涨停+机构净买>=0.8亿+无重点监控): 开关={c2_sw}",
        f"      >=0.8亿买点({len(c2_cands)}): {c2_c_str} | 0~0.8亿观察({len(c2_watch)}): {c2_w_str} | 在途持仓({len(c2_pend)}只)",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Dual-core temporary dividend radar reading strictly from Table 1")
    ap.add_argument("--asof", default=None, help="As-of date YYYY-MM-DD (default latest in Table 1)")
    ap.add_argument("--json", action="store_true", help="Output JSON")
    args = ap.parse_args()

    res = run_radar(args.asof)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        _print_report(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
