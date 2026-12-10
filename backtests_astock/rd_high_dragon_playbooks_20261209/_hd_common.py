#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_hd_common.py — Shared strict-PIT evaluator, ZT-ride exit engine & S4.3 integration helpers."""
from __future__ import annotations
import json, sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_high_dragon_playbooks_20261209"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
IDX5_FP = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"

PERIODS_4 = [
    ("P1_21_24", "2021-01-01", "2024-12-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_26_01_09", "2026-01-01", "2026-09-30"),
    ("P4_26_1015", "2026-10-15", "2026-12-08"),
    ("P5_ALL", "2021-01-01", "2026-12-08"),
]

IS_OOS_2 = [
    ("IS_21_25", "2021-01-01", "2025-12-31"),
    ("OOS_2026", "2026-01-01", "2026-12-08"),
    ("ALL_21_26", "2021-01-01", "2026-12-08"),
]


def load_hs300_nav() -> tuple[dict[str, float], dict[str, int], list[str]]:
    with open(IDX5_FP, encoding="utf-8") as f:
        d = json.load(f)["sh000300"]
    items = sorted((k, float(v["close"] if isinstance(v, dict) else v)) for k, v in d.items())
    dts = [k for k, _ in items]
    mp = dict(items)
    d2i = {dt: i for i, dt in enumerate(dts)}
    return mp, d2i, dts


def calc_hs300_ret(sig_dates: pd.Series, exit_dates: pd.Series, hs_map: dict[str, float]) -> np.ndarray:
    s = sig_dates.map(hs_map).to_numpy(float)
    e = exit_dates.map(hs_map).to_numpy(float)
    out = np.where((s > 0) & np.isfinite(s) & np.isfinite(e), e / s - 1.0, 0.0)
    return out


def eval_slice(
    df: pd.DataFrame,
    ret_col: str,
    hs_col: str,
    name: str,
    period: str,
    rank_col: str = "t1_amt_yi",
) -> dict[str, Any]:
    s = df[df[ret_col].notna()].copy()
    if s.empty:
        return {"factor": name, "period": period, "days": 0, "n": 0}
    n80 = s[ret_col].to_numpy(float) - 0.0080
    n30 = s[ret_col].to_numpy(float) - 0.0030
    hs = s[hs_col].to_numpy(float)
    tmp = pd.DataFrame({"buy_d": s["buy_d"].values, "n80": n80, "n30": n30, "hs": hs})
    day = tmp.groupby("buy_d", as_index=False).agg(ew80=("n80", "mean"), ew30=("n30", "mean"), hs=("hs", "first"))
    w, l = n80[n80 > 0], n80[n80 <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else np.nan
    ex3 = float(np.sort(n80)[:-3].mean() * 100.0) if len(n80) > 5 else np.nan
    # Strict PIT daily top1
    top1 = s.sort_values(["buy_d", rank_col, "code6"], ascending=[True, False, True], kind="mergesort").drop_duplicates("buy_d")
    t1_80 = top1[ret_col].to_numpy(float) - 0.0080
    t1_30 = top1[ret_col].to_numpy(float) - 0.0030
    t1_hs = top1[hs_col].to_numpy(float)
    t1_ex3 = float(np.sort(t1_80)[:-3].mean() * 100.0) if len(t1_80) > 5 else np.nan
    return {
        "factor": name, "period": period, "days": int(day["buy_d"].nunique()), "n": int(len(s)),
        "avg_80%": round(float(n80.mean() * 100), 2), "avg_30%": round(float(n30.mean() * 100), 2),
        "ew_80%": round(float(day["ew80"].mean() * 100), 2),
        "ex300_80%": round(float((day["ew80"] - day["hs"]).mean() * 100), 2),
        "win_80%": round(float((n80 > 0).mean() * 100), 1),
        "plr_80": round(plr, 2) if pd.notna(plr) else np.nan,
        "bl7%": round(float((n80 < -0.07).mean() * 100), 1),
        "exTop3_80%": round(ex3, 2) if pd.notna(ex3) else np.nan,
        "top1_n": int(len(top1)),
        "top1_80%": round(float(t1_80.mean() * 100), 2),
        "top1_30%": round(float(t1_30.mean() * 100), 2),
        "top1_ex300_80%": round(float((t1_80 - t1_hs).mean() * 100), 2),
        "top1_win_80%": round(float((t1_80 > 0).mean() * 100), 1),
        "top1_bl7%": round(float((t1_80 < -0.07).mean() * 100), 1),
        "top1_exTop3_80%": round(t1_ex3, 2) if pd.notna(t1_ex3) else np.nan,
    }


def double_dev_px_93(c6: str, dc: dict[str, Any], k: int, sh_map: dict[str, float], sz_map: dict[str, float]) -> float:
    if k < 1:
        return 99999.0
    imap = sh_map if str(c6).startswith("60") else sz_map
    ir = imap.get(dc["dates"][k - 1])
    if not ir:
        return 99999.0
    adj_k = float(dc["adjf"][k])
    if adj_k <= 0:
        return 99999.0
    bp = 99999.0
    for win, dev in ((10, 0.93), (30, 1.93)):
        for m in range(1, min(win + 1, k + 1)):
            p = k - m
            bi = imap.get(dc["dates"][p])
            bc = float(dc["ac"][p]) / adj_k
            if bi and bc > 0:
                bp = min(bp, bc * (1.0 + dev + (ir / bi - 1.0)))
    return float(bp)


def sim_causal_exit(
    dc: dict[str, Any],
    b0: int,
    mode: str,
    fee_rt: float = 0.0,
    sh_map: dict[str, float] | None = None,
    sz_map: dict[str, float] | None = None,
    cal_set: set[str] | None = None,
) -> dict[str, Any]:
    """Causal exit on daily bars: mode in ('d2_defer', 'zt_ride', 'zt_ride_93', 'd3_defer', 'd5_defer')."""
    n = len(dc["dates"])
    if b0 + 1 >= n:
        return {"ok": False}
    buy_adj = float(dc["ao"][b0])
    if not np.isfinite(buy_adj) or buy_adj <= 0:
        return {"ok": False}

    def _is_dt_close(k: int) -> bool:
        return bool(dc["is_dt"][k])

    def _defer_dt(start_k: int) -> tuple[int, float, int]:
        k = min(start_k, n - 1)
        if not _is_dt_close(k) or k >= n - 1:
            return k, float(dc["close"][k]), 1500
        kd = k + 1
        while kd < n - 1 and bool(dc["is_yizi_dt"][kd]):
            kd += 1
        return kd, float(dc["open"][kd]), 925

    ex_k, ex_px, ex_hh = b0 + 1, float(dc["close"][b0 + 1]), 1500
    if mode == "d2_defer":
        ex_k, ex_px, ex_hh = _defer_dt(b0 + 1)
    elif mode in ("d3_defer", "d5_defer"):
        tgt = min(n - 1, b0 + (2 if mode == "d3_defer" else 4))
        ex_k, ex_px, ex_hh = _defer_dt(tgt)
    elif mode in ("zt_ride", "zt_ride_93"):
        if not bool(dc["is_zt"][b0]):
            ex_k, ex_px, ex_hh = _defer_dt(b0 + 1)
        else:
            k = b0 + 1
            while k < n - 1 and (k - b0) <= 8:
                if mode == "zt_ride_93" and sh_map is not None and sz_map is not None:
                    pl = double_dev_px_93(dc["code6"], dc, k, sh_map, sz_map)
                    ok_p, hk_p, dtk = float(dc["open"][k]), float(dc["high"][k]), float(dc["dt_px"][k])
                    if ok_p >= pl and ok_p > dtk + 0.005:
                        ex_k, ex_px, ex_hh = k, ok_p, 925
                        break
                    if hk_p >= pl and hk_p > dtk + 0.005:
                        ex_k, ex_px, ex_hh = k, max(ok_p, pl), 1400
                        break
                if bool(dc["is_zt"][k]):
                    k += 1
                    continue
                ex_k, ex_px, ex_hh = _defer_dt(k)
                break
            else:
                ex_k, ex_px, ex_hh = _defer_dt(min(n - 1, k))

    ex_adj = ex_px * float(dc["adjf"][ex_k])
    net_ret = (ex_adj / buy_adj) * (1.0 - fee_rt) - 1.0
    pairs: list[list[Any]] = []
    prev_adj = buy_adj
    for tk in range(b0, ex_k + 1):
        ds = dc["dates"][tk]
        if tk < ex_k:
            ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
            m = ac_t / prev_adj
            prev_adj = ac_t
        else:
            m = (ex_adj * (1.0 - fee_rt)) / prev_adj
        if cal_set is None or ds in cal_set:
            pairs.append([ds, float(m)])
    return {"ok": True, "exit_date": dc["dates"][ex_k], "exit_hhmm": ex_hh, "net_ret": float(net_ret), "mtm": pairs}
