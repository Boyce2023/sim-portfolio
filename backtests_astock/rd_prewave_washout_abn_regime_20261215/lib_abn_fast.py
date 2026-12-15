#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""lib_abn_fast.py — Exact O(N) causal abnormal-space engine, Simple2 exit & D15 evaluator."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT_DIR = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT_DIR / "sim-portfolio"
SFC_PQ = SIM_DIR / "data/feature_store/stock_flow_chip_pit.parquet"
IDX_JSON = SIM_DIR / "scripts/s44_index_klines_cache.json"
OUT_DIR = SIM_DIR / "backtests_astock/rd_prewave_washout_abn_regime_20261215"
FEE_80 = 0.0080
FEE_30 = 0.0030
BENCH_MAP = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}


def load_indices() -> tuple[dict[str, dict[str, float]], dict[str, float], dict[str, str]]:
    """Load 4 benchmark indices and sh000300 strictly from s44_index_klines_cache.json."""
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))
    bms = {p2: {str(d)[:10]: float(v) for d, v in raw[sym].items()} for p2, sym in BENCH_MAP.items()}
    c3 = {str(d)[:10]: float(v["close"] if isinstance(v, dict) else v) for d, v in raw["sh000300"].items()}
    dts = sorted(c3.keys())
    d2prev = {dts[i]: dts[i - 1] for i in range(1, len(dts))}
    return bms, c3, d2prev


def compute_abn_series_for_stock(
    dts: list[str],
    ac: np.ndarray,
    closes: np.ndarray,
    qfs: np.ndarray,
    ld: np.ndarray,
    mi: np.ndarray,
    imap_arr: np.ndarray,
    imap_dict: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal daily (sp10, sp30, trig10, trig30, f10_idx, px93) matching s44_rules_engine."""
    n = len(dts)
    sp10 = np.full(n, 100.0, dtype=np.float64)
    sp30 = np.full(n, 200.0, dtype=np.float64)
    t10_arr = np.zeros(n, dtype=bool)
    t30_arr = np.zeros(n, dtype=bool)
    f10_arr = np.zeros(n, dtype=np.int32)
    px93_arr = np.full(n, 99999.0, dtype=np.float64)
    if n < 2:
        return sp10, sp30, t10_arr, t30_arr, f10_arr, px93_arr

    chain = np.ones(n, dtype=np.float64)
    for t in range(1, n):
        vc, vp = float(imap_arr[mi[t]]), float(imap_arr[mi[t] - 1])
        chain[t] = chain[t - 1] * (vc / vp) if (vc > 0.0 and vp > 0.0) else chain[t - 1]

    f10 = f30 = 0
    for t in range(1, n):
        at = float(ac[t])
        if ld[t] <= 5.0 or at <= 0.0 or ac[t - 1] <= 0.0:
            f10 = f30 = t
            f10_arr[t] = f10
            continue
        if mi[t] - mi[t - 1] > 1:
            if t - 1 > f10: f10 = t - 1
            if t - 1 > f30: f30 = t - 1
        ct = float(chain[t])

        lo10 = f10 if f10 > t - 10 else t - 10
        trig10_t = False
        if lo10 <= t - 1:
            v10 = max((at / float(ac[b]) - ct / float(chain[b])) * 100.0 for b in range(lo10, t))
            if v10 >= 100.0:
                trig10_t = True
                sp10[t] = 100.0 - v10
            else:
                ln10 = f10 if f10 > t - 9 else t - 9
                sp10[t] = min((float(ac[b]) / at * (1.0 + ct / float(chain[b])) - 1.0) * 100.0 for b in range(ln10, t + 1))
        if trig10_t:
            f10 = t
            t10_arr[t] = True
        f10_arr[t] = f10

        lo30 = f30 if f30 > t - 30 else t - 30
        trig30_t = False
        if lo30 <= t - 1:
            v30 = max((at / float(ac[b]) - ct / float(chain[b])) * 100.0 for b in range(lo30, t))
            if v30 >= 200.0:
                trig30_t = True
                sp30[t] = 200.0 - v30
            else:
                ln30 = f30 if f30 > t - 29 else t - 29
                sp30[t] = min((float(ac[b]) / at * (2.0 + ct / float(chain[b])) - 1.0) * 100.0 for b in range(ln30, t + 1))
        if trig30_t:
            f30 = t
            t30_arr[t] = True

        ir = imap_dict.get(dts[t], 0.0)
        qf_t = float(qfs[t]) if qfs[t] > 0 else 1.0
        if ir > 0.0:
            bp = 99999.0
            for win, dev, fl in ((10, 0.93, f10), (30, 1.93, f30)):
                for p in range(max(fl, t + 1 - win), t + 1):
                    bi = imap_dict.get(dts[p], 0.0)
                    bc = float(ac[p]) * qf_t
                    if bi > 0.0 and bc > 0.0:
                        cand = bc * (1.0 + dev + (ir / bi - 1.0))
                        if cand < bp:
                            bp = cand
            px93_arr[t] = bp
    return sp10, sp30, t10_arr, t30_arr, f10_arr, px93_arr


def simple2_exit(
    is_zt: np.ndarray,
    is_yz: np.ndarray,
    is_dt: np.ndarray,
    ac: np.ndarray,
    ao: np.ndarray,
    dates: list[str],
    b0: int,
    max_hold: int = 30,
) -> dict[str, Any]:
    """Exact Simple2 exit: ZT-ride if D1 ZT else D2 close; defer locked DT to next non-yizi-dt open."""
    n = len(dates)
    if b0 + 1 >= n:
        return {"resolved": False}
    buy_adj = float(ao[b0])
    if buy_adj <= 0.0 or not np.isfinite(buy_adj):
        return {"resolved": False}

    k = b0 + 1
    if bool(is_zt[b0]):
        while k < n and (k - b0) <= max_hold:
            if bool(is_yz[k]) and bool(is_dt[k]):
                break
            if bool(is_zt[k]):
                if k == n - 1:
                    return {"resolved": False}
                k += 1
                continue
            break
        if k >= n:
            return {"resolved": False}

    # Exit at close of k unless locked limit-down at close (or all-day yizi limit-down)
    if bool(is_yz[k]) and bool(is_dt[k]):
        kd = k + 1
        while kd < n and bool(is_yz[kd]) and bool(is_dt[kd]):
            kd += 1
        if kd >= n:
            return {"resolved": False}
        ex_i, sell_adj, exit_open = kd, float(ao[kd]), True
    elif bool(is_dt[k]):
        kd = k + 1
        while kd < n and bool(is_yz[kd]) and bool(is_dt[kd]):
            kd += 1
        if kd >= n:
            return {"resolved": False}
        ex_i, sell_adj, exit_open = kd, float(ao[kd]), True
    else:
        ex_i, sell_adj, exit_open = k, float(ac[k]), False

    if sell_adj <= 0.0 or not np.isfinite(sell_adj):
        return {"resolved": False}
    gross = sell_adj / buy_adj - 1.0
    net80 = (sell_adj / buy_adj) * (1.0 - FEE_80) - 1.0
    net30 = (sell_adj / buy_adj) * (1.0 - FEE_30) - 1.0
    return {
        "resolved": True,
        "ex_i": ex_i,
        "exit_date": dates[ex_i],
        "exit_open": exit_open,
        "gross_ret": float(gross),
        "net_ret_80": float(net80),
        "net_ret_30": float(net30),
        "hold_days": int(ex_i - b0),
    }


def d15_eval_full(
    df: pd.DataFrame,
    c300: dict[str, float],
    d2prev: dict[str, str],
    label: str,
    rank_col: str = "t1_amt_yi",
) -> dict[str, Any]:
    """D15 4-must-check evaluator: DEW, single-slot compounding, WR/PLR, CSI300 excess."""
    if df.empty:
        return {"label": label, "n_raw": 0, "days": 0, "n_slot": 0}
    r80 = df["net_ret_80"].to_numpy(float) * 100.0
    r30 = df["net_ret_30"].to_numpy(float) * 100.0
    g_day = df.groupby("buy_date")["net_ret_80"].mean() * 100.0
    top_days = set(df["buy_date"].value_counts().head(5).index)
    df_x5 = df[~df["buy_date"].isin(top_days)]
    x5_dew = float(df_x5.groupby("buy_date")["net_ret_80"].mean().mean() * 100.0) if not df_x5.empty else np.nan
    # CSI300 matched holding-window return per trade & daily equal-weight
    s_base = df["sig_date"].map(c300).to_numpy(float)
    e_base = df["exit_date"].map(c300).to_numpy(float)
    c3_tr = np.where((s_base > 0) & np.isfinite(s_base) & np.isfinite(e_base), (e_base / s_base - 1.0) * 100.0, 0.0)
    tmp = pd.DataFrame({"buy_date": df["buy_date"].to_numpy(), "r80": r80, "c3": c3_tr})
    g_c3 = tmp.groupby("buy_date")["c3"].mean()
    dew_ex300_pp = float((g_day - g_c3).mean())

    w, l = r80[r80 > 0], r80[r80 <= 0]
    plr_raw = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else (99.0 if len(w) else 0.0)
    top1 = df.sort_values(["buy_date", rank_col, "code6"], ascending=[True, False, True], kind="mergesort").drop_duplicates("buy_date")
    taken, cur_ed, cur_open = [], "", False
    for r in top1.itertuples(index=False):
        if not cur_ed or r.buy_date > cur_ed or (r.buy_date == cur_ed and cur_open):
            taken.append(r)
            cur_ed, cur_open = str(r.exit_date)[:10], bool(getattr(r, "exit_open", False))
    tdf = pd.DataFrame(taken)
    rs = tdf["net_ret_80"].to_numpy(float) * 100.0
    nav80 = float(np.prod(1.0 + rs / 100.0))
    nav30 = float(np.prod(1.0 + tdf["net_ret_30"].to_numpy(float)))
    lo_d, hi_d = str(tdf["buy_date"].min()), str(tdf["exit_date"].max())
    dts = sorted(d for d in c300 if lo_d <= d <= hi_d)
    p0 = d2prev.get(dts[0], dts[0]) if dts else ""
    c3 = (c300[dts[-1]] / c300[p0]) if (len(dts) >= 2 and p0 in c300 and c300[p0] > 0) else 1.0
    eq = np.cumprod(1.0 + rs / 100.0)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(np.min(eq / pk - 1.0) * 100.0) if len(eq) else 0.0
    sw, sl = rs[rs > 0], rs[rs <= 0]
    slot_plr = float(sw.mean() / abs(sl.mean())) if len(sw) and len(sl) and sl.mean() != 0 else (99.0 if len(sw) else 0.0)
    return {
        "label": label, "n_raw": int(len(df)), "days": int(len(g_day)),
        "raw_wr%": round(float((r80 > 0).mean() * 100.0), 1),
        "raw_avg80%": round(float(r80.mean()), 2), "raw_avg30%": round(float(r30.mean()), 2),
        "dew_avg80%": round(float(g_day.mean()), 2), "dew_wr%": round(float((g_day > 0).mean() * 100.0), 1),
        "dew_ex300_pp": round(dew_ex300_pp, 2), "ex5d_dew%": round(x5_dew, 2) if np.isfinite(x5_dew) else np.nan,
        "raw_plr": round(plr_raw, 2), "bl7%": round(float((r80 <= -7.0).mean() * 100.0), 1),
        "n_slot": int(len(tdf)), "slot_wr%": round(float((rs > 0).mean() * 100.0), 1),
        "slot_avg80%": round(float(rs.mean()), 2), "slot_plr": round(slot_plr, 2),
        "nav80x": round(nav80, 3), "nav30x": round(nav30, 3), "mdd80%": round(mdd, 2),
        "c300x": round(c3, 3), "ex300_ratio": round(nav80 / max(c3, 1e-6), 3),
        "ex300_pp": round((nav80 - c3) * 100.0, 1),
    }


def compute_abn_series_fast(
    dts: list[str],
    ac: np.ndarray,
    closes: np.ndarray,
    qfs: np.ndarray,
    ld: np.ndarray,
    mi: np.ndarray,
    imap_arr: np.ndarray,
    need_detail_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast O(N) causal abnormal spaces matching s44_rules_engine; also returns bind_idx10 & sp10_flat3d."""
    n = len(dts)
    sp10 = np.full(n, 100.0, dtype=np.float64)
    sp30 = np.full(n, 200.0, dtype=np.float64)
    t10_arr = np.zeros(n, dtype=bool)
    t30_arr = np.zeros(n, dtype=bool)
    f10_arr = np.zeros(n, dtype=np.int32)
    bind10_arr = np.arange(n, dtype=np.int32)
    sp10_flat3d = np.full(n, 100.0, dtype=np.float64)
    if n < 2:
        return sp10, sp30, t10_arr, t30_arr, f10_arr, bind10_arr, sp10_flat3d

    ac_l = ac.tolist()
    ld_l = ld.tolist()
    mi_l = mi.tolist()
    im_l = imap_arr.tolist()
    chain = [1.0] * n
    for t in range(1, n):
        vc, vp = im_l[mi_l[t]], im_l[mi_l[t] - 1]
        chain[t] = chain[t - 1] * (vc / vp) if (vc > 0.0 and vp > 0.0) else chain[t - 1]

    f10 = f30 = 0
    for t in range(1, n):
        at = ac_l[t]
        if ld_l[t] <= 5.0 or at <= 0.0 or ac_l[t - 1] <= 0.0:
            f10 = f30 = t
            f10_arr[t] = f10
            continue
        if mi_l[t] - mi_l[t - 1] > 1:
            if t - 1 > f10: f10 = t - 1
            if t - 1 > f30: f30 = t - 1
        ct = chain[t]

        lo10 = f10 if f10 > t - 10 else t - 10
        trig10_t = False
        need_t = bool(need_detail_mask[t])
        v10 = -999.0
        if lo10 <= t - 1:
            min10 = min(ac_l[lo10:t])
            if at >= 1.45 * min10:
                v10 = max((at / ac_l[b] - ct / chain[b]) * 100.0 for b in range(lo10, t))
                if v10 >= 100.0:
                    trig10_t = True
                    sp10[t] = 100.0 - v10
        if (not trig10_t) and (need_t or at >= 1.25 * min(ac_l[max(f10, t - 9):t + 1])):
            ln10 = f10 if f10 > t - 9 else t - 9
            best_v, best_b = 1e9, t
            best_f3 = 1e9
            f3_lo = f10 if f10 > t - 6 else t - 6
            for b in range(ln10, t + 1):
                cand = (ac_l[b] / at * (1.0 + ct / chain[b]) - 1.0) * 100.0
                if cand < best_v:
                    best_v, best_b = cand, b
                if b >= f3_lo and cand < best_f3:
                    best_f3 = cand
            sp10[t] = best_v
            bind10_arr[t] = best_b
            sp10_flat3d[t] = best_f3 if best_f3 < 1e8 else best_v

        if trig10_t:
            f10 = t
            t10_arr[t] = True
            bind10_arr[t] = t
            sp10_flat3d[t] = 100.0
        f10_arr[t] = f10

        lo30 = f30 if f30 > t - 30 else t - 30
        trig30_t = False
        if lo30 <= t - 1:
            min30 = min(ac_l[lo30:t])
            if at >= 2.25 * min30:
                v30 = max((at / ac_l[b] - ct / chain[b]) * 100.0 for b in range(lo30, t))
                if v30 >= 200.0:
                    trig30_t = True
                    sp30[t] = 200.0 - v30
        if (not trig30_t) and (need_t or sp10[t] <= 30.0):
            ln30 = f30 if f30 > t - 29 else t - 29
            sp30[t] = min((ac_l[b] / at * (2.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln30, t + 1))
        if trig30_t:
            f30 = t
            t30_arr[t] = True
    return sp10, sp30, t10_arr, t30_arr, f10_arr, bind10_arr, sp10_flat3d


def exit_after_entry(
    is_zt: np.ndarray,
    is_yz: np.ndarray,
    is_dt: np.ndarray,
    ac: np.ndarray,
    ao: np.ndarray,
    dates: list[str],
    b0: int,
    entry_close: bool,
    mode: str,
    max_hold: int = 25,
) -> dict[str, Any]:
    """Causal exit from b0 (open or close). mode in ('simple2', 'hold2', 'hold3', 'hold5')."""
    n = len(dates)
    if b0 + 1 >= n:
        return {"resolved": False}
    buy_adj = float(ac[b0] if entry_close else ao[b0])
    if buy_adj <= 0.0 or not np.isfinite(buy_adj):
        return {"resolved": False}

    if mode == "simple2":
        k = b0 + 1
        ride = bool(is_zt[b0]) if (not entry_close) else bool(is_zt[b0 + 1])
        if entry_close:
            if bool(is_zt[b0 + 1]):
                k = b0 + 2
                while k < n and (k - b0) <= max_hold:
                    if bool(is_yz[k]) and bool(is_dt[k]):
                        break
                    if bool(is_zt[k]):
                        if k == n - 1:
                            return {"resolved": False}
                        k += 1
                        continue
                    break
            else:
                k = b0 + 1
        elif ride:
            while k < n and (k - b0) <= max_hold:
                if bool(is_yz[k]) and bool(is_dt[k]):
                    break
                if bool(is_zt[k]):
                    if k == n - 1:
                        return {"resolved": False}
                    k += 1
                    continue
                break
        if k >= n:
            return {"resolved": False}
    else:
        off = {"hold1": 1, "hold2": 2, "hold3": 3, "hold5": 5}[mode]
        k = b0 + off
        if k >= n:
            return {"resolved": False}

    if (bool(is_yz[k]) and bool(is_dt[k])) or bool(is_dt[k]):
        kd = k + 1
        while kd < n and bool(is_yz[kd]) and bool(is_dt[kd]):
            kd += 1
        if kd >= n:
            return {"resolved": False}
        ex_i, sell_adj, exit_open = kd, float(ao[kd]), True
    else:
        ex_i, sell_adj, exit_open = k, float(ac[k]), False

    if sell_adj <= 0.0 or not np.isfinite(sell_adj):
        return {"resolved": False}
    return {
        "resolved": True,
        "ex_i": ex_i,
        "exit_date": dates[ex_i],
        "exit_open": exit_open,
        "net_ret_80": float((sell_adj / buy_adj) * (1.0 - FEE_80) - 1.0),
        "net_ret_30": float((sell_adj / buy_adj) * (1.0 - FEE_30) - 1.0),
    }
