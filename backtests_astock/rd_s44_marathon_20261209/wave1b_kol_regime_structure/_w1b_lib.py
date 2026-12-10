#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w1b_lib.py — Shared strictly-PIT loader and D15 evaluator for Wave 1B (H4-H6)."""
from __future__ import annotations
import json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
SW_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"
KPL_JSONL = SIM / "data/kpl_plates_2018_2026_merged.jsonl"
IDX_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
EPOCHS = [
    ("2021-2024", "2021-01-01", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("2026.01-09", "2026-01-01", "2026-09-30"),
    ("2026.10.15-12.08", "2026-10-15", "2026-12-08"),
]


def load_cal_and_c300() -> tuple[list[str], dict[str, int], np.ndarray]:
    cal = sorted(pq.read_table(SFC_PQ, columns=["date"]).to_pandas()["date"].unique().tolist())
    d2i = {d: i for i, d in enumerate(cal)}
    idx = json.load(open(IDX_JSON, encoding="utf-8"))["sh000300"]
    all_idx_dt = sorted(idx.keys())
    c3 = np.zeros(len(cal), dtype=np.float64)
    for i, d in enumerate(cal):
        if i == 0:
            p_pos = all_idx_dt.index(d) - 1
            prev_px = float(idx[all_idx_dt[p_pos]]) if p_pos >= 0 else float(idx[d])
        else:
            prev_px = float(idx[cal[i - 1]])
        c3[i] = float(idx[d]) / prev_px - 1.0 if prev_px > 0 else 0.0
    return cal, d2i, c3


def vec_stats(r: np.ndarray) -> dict:
    if len(r) == 0:
        return {"n": 0, "wr": 0.0, "mean": 0.0, "med": 0.0, "plr": 0.0, "ex3_mean": 0.0, "big_loss_pct": 0.0}
    sr = np.sort(r)
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and abs(l.mean()) > 1e-9 else (99.0 if len(w) else 0.0)
    return {
        "n": int(len(r)), "wr": round(float((r > 0).mean() * 100.0), 1),
        "mean": round(float(r.mean() * 100.0), 2), "med": round(float(np.median(r) * 100.0), 2),
        "plr": round(plr, 2),
        "ex3_mean": round(float(sr[:-3].mean() * 100.0), 2) if len(sr) > 3 else round(float(r.mean() * 100.0), 2),
        "big_loss_pct": round(float((r <= -0.07).mean() * 100.0), 1),
    }


def eval_trades_d15(df_t: pd.DataFrame, cal: list[str], c300: np.ndarray, lo: str, hi: str, ret_col: str = "ret_80") -> dict:
    m_cal = np.array([(lo <= d <= hi) for d in cal], dtype=bool)
    c3_win = c300[m_cal]
    c3_nav = float(np.prod(1.0 + c3_win)) if len(c3_win) else 1.0
    if df_t.empty:
        return {"n_all": 0, "ew_nav": 1.0, "ew_ex300_pp": round((1.0 - c3_nav) * 100, 2),
                "top1_n": 0, "top1_nav": 1.0, "top1_ex3_nav": 1.0, "top1_wr": 0.0, "top1_mean": 0.0,
                "slot_n": 0, "slot_nav": 1.0, "slot_ex3_nav": 1.0, "slot_mdd": 0.0, "slot_cal": 0.0,
                "slot_wr": 0.0, "slot_mean": 0.0, "slot_ex300_pp": round((1.0 - c3_nav) * 100, 2), "c3_nav": round(c3_nav, 3)}
    sub = df_t[(df_t["buy_date"] >= lo) & (df_t["buy_date"] <= hi)].copy()
    if sub.empty:
        return eval_trades_d15(sub.iloc[0:0], cal, c300, lo, hi, ret_col)
    d2i = {d: i for i, d in enumerate(cal)}
    ew_d = sub.groupby("buy_date", sort=True)[ret_col].mean()
    ew_nav = float(np.prod(1.0 + ew_d.to_numpy(float)))
    top1 = sub.sort_values(["buy_date", "rank_val"], ascending=[True, False]).drop_duplicates("buy_date", keep="first")
    r1 = top1[ret_col].to_numpy(float)
    s1 = vec_stats(r1)
    top1_nav = float(np.prod(1.0 + r1))
    top1_ex3_nav = float(np.prod(1.0 + np.sort(r1)[:-3])) if len(r1) > 3 else top1_nav
    # Non-overlapping single-slot compounding (exit at 15:00 -> next buy_date > prev exit_date; or >= if 09:25)
    taken, last_ed, last_eh = [], "", 0
    for row in top1.itertuples(index=False):
        eh = int(getattr(row, "exit_hhmm", 1500))
        if last_ed and (row.buy_date < last_ed or (row.buy_date == last_ed and last_eh > 925)):
            continue
        taken.append(row)
        last_ed, last_eh = str(row.exit_date), eh
    sl_df = pd.DataFrame(taken)
    rs = sl_df[ret_col].to_numpy(float) if not sl_df.empty else np.array([])
    ss = vec_stats(rs)
    dr_sl = np.zeros(len(cal), dtype=np.float64)
    mtm_col = "mtm_80" if ret_col == "ret_80" else "mtm_30"
    for row in taken:
        segs = getattr(row, mtm_col, None)
        if isinstance(segs, list) and segs:
            for dt_s, mult in segs:
                ti = d2i.get(str(dt_s), -1)
                if 0 <= ti < len(cal):
                    dr_sl[ti] = (1.0 + dr_sl[ti]) * float(mult) - 1.0
        else:
            ei = d2i.get(str(row.exit_date), d2i.get(str(row.buy_date), -1))
            if 0 <= ei < len(cal):
                dr_sl[ei] = (1.0 + dr_sl[ei]) * (1.0 + float(getattr(row, ret_col))) - 1.0
    dr_w = dr_sl[m_cal]
    nav_sl = np.cumprod(1.0 + dr_w) if len(dr_w) else np.array([1.0])
    pk_sl = np.maximum.accumulate(np.concatenate([[1.0], nav_sl]))[1:]
    mdd_sl = float(np.min(nav_sl / pk_sl - 1.0) * 100.0) if len(nav_sl) else 0.0
    yrs = max(len(dr_w) / 242.0, 0.15)
    cagr = (float(nav_sl[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if len(nav_sl) else 0.0
    sl_ex3_nav = float(np.prod(1.0 + np.sort(rs)[:-3])) if len(rs) > 3 else float(nav_sl[-1])
    return {
        "n_all": int(len(sub)), "ew_nav": round(ew_nav, 3), "ew_mean": round(float(ew_d.mean() * 100), 2),
        "ew_wr": round(float((ew_d > 0).mean() * 100), 1), "ew_ex300_pp": round((ew_nav - c3_nav) * 100, 1),
        "top1_n": s1["n"], "top1_nav": round(top1_nav, 3), "top1_ex3_nav": round(top1_ex3_nav, 3),
        "top1_wr": s1["wr"], "top1_mean": s1["mean"], "top1_plr": s1["plr"], "top1_ex300_pp": round((top1_nav - c3_nav) * 100, 1),
        "slot_n": ss["n"], "slot_nav": round(float(nav_sl[-1]), 3), "slot_ex3_nav": round(sl_ex3_nav, 3),
        "slot_mdd": round(mdd_sl, 1), "slot_cal": round(cagr / max(abs(mdd_sl), 1.0), 2),
        "slot_wr": ss["wr"], "slot_mean": ss["mean"], "slot_plr": ss["plr"],
        "slot_ex300_pp": round((float(nav_sl[-1]) - c3_nav) * 100, 1), "c3_nav": round(c3_nav, 3),
    }
