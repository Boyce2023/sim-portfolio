#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t3_lib.py — Shared causal simulation, 5m execution & D15 metrics for Track 3 TGB audit."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
TGB_DIR = SIM / "backtests_astock/rd_tgb_cross_score_20261213"
OUT_DIR = TGB_DIR / "track3_standalone_and_gate5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ST_PQ = TGB_DIR / "rolling_pit_stock_scores.parquet"
TH_PQ = TGB_DIR / "rolling_pit_theme_scores.parquet"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
M5_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"


def load_tgb_and_market() -> dict[str, Any]:
    """Load Gate-0 PIT TGB scores, CSI300 cache, SFC prices (no yfinance), and 5m bars."""
    st = pd.read_parquet(ST_PQ)
    st["buy_date"] = st["buy_date"].astype(str).str[:10]
    st["sig_date"] = st["sig_date"].astype(str).str[:10]
    st["code6"] = st["code6"].astype(str).str.zfill(6)

    idx_raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    c300_px = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in idx_raw.items()}

    codes = sorted(st["code6"].unique().tolist())
    sfc_cols = [
        "date", "code6", "mkt", "is_st", "open", "high", "low", "close",
        "pre_close", "adj_close", "ret", "open_ret", "amt_yi", "is_zt", "is_yizi", "is_dt", "streak",
    ]
    sfc_all = pd.read_parquet(SFC_PQ, columns=["date"], filters=[("date", ">=", "2025-02-10")])
    cal = sorted(sfc_all["date"].astype(str).str[:10].unique().tolist())

    sfc = pd.read_parquet(SFC_PQ, columns=sfc_cols, filters=[("date", ">=", "2025-02-10"), ("code6", "in", codes)])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort")

    px_by_c: dict[str, dict[str, Any]] = {}
    for c6, g in sfc.groupby("code6", sort=False):
        dts = g["date"].tolist()
        px_by_c[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "mkt": g["mkt"].astype(str).tolist(),
            "is_st": g["is_st"].fillna(False).to_numpy(bool),
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "low": g["low"].to_numpy(float), "close": g["close"].to_numpy(float),
            "pre_close": g["pre_close"].to_numpy(float), "ac": g["adj_close"].to_numpy(float),
            "ret": g["ret"].fillna(0.0).to_numpy(float), "open_ret": g["open_ret"].fillna(0.0).to_numpy(float),
            "amt": g["amt_yi"].fillna(0.0).to_numpy(float),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_yizi": g["is_yizi"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool),
            "streak": g["streak"].fillna(0).to_numpy(int),
            "is_20": str(c6).startswith(("30", "68")),
        }

    m5 = pd.read_parquet(M5_PQ, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"], filters=[("date", ">=", "2025-02-14"), ("c6", "in", codes)])
    m5["date"] = m5["date"].astype(str).str[:10]
    m5["c6"] = m5["c6"].astype(str).str.zfill(6)
    m5 = m5.sort_values(["date", "c6", "hhmm_int"], kind="mergesort")
    m5_map = {k: g for k, g in m5.groupby(["date", "c6"], sort=False)}
    return {"st": st, "cal": cal, "c300_px": c300_px, "px_by_c": px_by_c, "m5_map": m5_map}


def attach_tgb_exec_cols(st: pd.DataFrame, px_by_c: dict, m5_map: dict) -> pd.DataFrame:
    """Attach strictly causal T-1 stock features and causal 5m intraday triggers."""
    n_rows = len(st)
    t1_zt = np.zeros(n_rows, dtype=bool)
    t1_amt = np.zeros(n_rows, dtype=float)
    is_10 = np.zeros(n_rows, dtype=bool)
    is_20 = np.zeros(n_rows, dtype=bool)
    is_st_arr = np.zeros(n_rows, dtype=bool)
    has_5m = np.zeros(n_rows, dtype=bool)
    e7_ok = np.zeros(n_rows, dtype=bool)
    e7_px = np.full(n_rows, np.nan)
    e8_ok = np.zeros(n_rows, dtype=bool)
    e8_px = np.full(n_rows, np.nan)
    e8_hh = np.zeros(n_rows, dtype=int)
    k_idx = np.full(n_rows, -1, dtype=int)
    open_d0 = np.full(n_rows, np.nan)
    unbuy_dt = np.zeros(n_rows, dtype=bool)

    for i, r in enumerate(st.itertuples(index=False)):
        c6, bd = r.code6, r.buy_date
        dc = px_by_c.get(c6)
        if dc is None or bd not in dc["d2i"]:
            continue
        k = dc["d2i"][bd]
        if k < 1 or k + 1 >= len(dc["dates"]) or dc["amt"][k] <= 0 or dc["open"][k] <= 0 or dc["close"][k] <= 0:
            continue
        k_idx[i] = k
        open_d0[i] = float(dc["open"][k])
        t1_zt[i] = bool(dc["is_zt"][k - 1])
        t1_amt[i] = float(dc["amt"][k - 1])
        is_20[i] = bool(dc["is_20"])
        is_10[i] = (not dc["is_20"]) and (dc["mkt"][k] in ("SH10", "SZ10"))
        is_st_arr[i] = bool(dc["is_st"][k])
        dt_lim = -0.195 if dc["is_20"] else -0.096
        zt_lim = 0.195 if dc["is_20"] else 0.096
        unbuy_dt[i] = bool(dc["is_yizi"][k] and dc["is_dt"][k]) or (float(dc["open_ret"][k]) <= dt_lim)

        m5_df = m5_map.get((bd, c6))
        if m5_df is None or len(m5_df) < 12:
            continue
        has_5m[i] = True
        pc = float(dc["pre_close"][k])
        op0 = float(dc["open"][k])
        if pc <= 0:
            continue
        zt_px = pc * (1.0 + zt_lim)
        dt_px = pc * (1.0 + dt_lim)
        hh = m5_df["hhmm_int"].to_numpy(int)
        mo = m5_df["open"].to_numpy(float)
        mh = m5_df["high"].to_numpy(float)
        ml = m5_df["low"].to_numpy(float)
        mc = m5_df["close"].to_numpy(float)
        mv = m5_df["volume"].to_numpy(float)
        ma = m5_df["amount"].to_numpy(float)

        # E7_5m_vwap_hold: decide at 1000 close, fill at 1005 open
        if r.buyable and len(hh) >= 7 and hh[5] == 1000 and hh[6] == 1005:
            vol_sum = float(mv[:6].sum())
            vwap_1000 = float(ma[:6].sum()) / vol_sum if vol_sum > 0 else np.nan
            if np.isfinite(vwap_1000) and mc[5] >= vwap_1000 and mc[5] >= pc and dt_px < mo[6] < zt_px:
                e7_ok[i] = True
                e7_px[i] = float(mo[6])

        # E8_5m_dip_buy: dip below -1.5% pre_close (or -2.5% open) + green bounce bar in 0940..1030 -> fill next bar open
        min_low = float(ml[0])
        for b in range(1, min(12, len(hh) - 1)):
            min_low = min(min_low, float(ml[b]))
            if hh[b] > 1030:
                break
            dipped = (min_low <= pc * 0.985) or (min_low <= op0 * 0.975)
            rebound = (mc[b] > mo[b]) and (mc[b] >= ml[b] * 1.003)
            if dipped and rebound and dt_px < mo[b + 1] < zt_px:
                e8_ok[i] = True
                e8_px[i] = float(mo[b + 1])
                e8_hh[i] = int(hh[b + 1])
                break

    out = st.copy()
    out["k_idx"] = k_idx
    out["open_d0"] = open_d0
    out["t1_is_zt"] = t1_zt
    out["t1_amt_yi"] = t1_amt
    out["is_10cm"] = is_10
    out["is_20cm"] = is_20
    out["is_st"] = is_st_arr
    out["unbuy_dt"] = unbuy_dt
    out["has_5m"] = has_5m
    out["e7_ok"] = e7_ok
    out["e7_px"] = e7_px
    out["e8_ok"] = e8_ok
    out["e8_px"] = e8_px
    out["e8_hh"] = e8_hh
    return out


def simulate_exit_mtm(
    dc: dict[str, Any], k: int, entry_px: float, exit_rule: str,
) -> tuple[str, int, float, float, list[list[Any]], list[list[Any]]]:
    """Simulate exact causal exit (X1_T1_close / X2_Simple2 / X3_T2_or_ZT) with yizi-DT defer."""
    n = len(dc["dates"])
    ac, cl = dc["ac"], dc["close"]
    izt, idt, iyz, ret = dc["is_zt"], dc["is_dt"], dc["is_yizi"], dc["ret"]
    entry_adj = float(ac[k]) * (float(entry_px) / float(cl[k]))

    ex_i = k + 1
    if exit_rule == "X1_T1_close":
        while ex_i < n - 1 and bool(iyz[ex_i] and idt[ex_i]):
            ex_i += 1
    elif exit_rule == "X2_Simple2":
        if bool(izt[k]):
            while ex_i < n - 1 and bool(izt[ex_i]) and not bool(iyz[ex_i] and idt[ex_i]):
                ex_i += 1
        while ex_i < n - 1 and bool(iyz[ex_i] and idt[ex_i]):
            ex_i += 1
    elif exit_rule == "X3_T2_or_ZT":
        if bool(iyz[ex_i] and idt[ex_i]):
            while ex_i < n - 1 and bool(iyz[ex_i] and idt[ex_i]):
                ex_i += 1
        elif (float(ret[ex_i]) > 0.0 or bool(izt[ex_i])) and (ex_i + 1 < n):
            ex_i += 1
            while ex_i < n - 1 and bool(iyz[ex_i] and idt[ex_i]):
                ex_i += 1
    else:
        raise ValueError(f"Unknown exit_rule: {exit_rule}")

    mtm_raw = [[dc["dates"][k], float(ac[k]) / entry_adj]]
    for j in range(k + 1, ex_i + 1):
        mtm_raw.append([dc["dates"][j], float(ac[j]) / float(ac[j - 1])])
    mtm80 = [[d, m * (1.0 - 0.0080) if idx == len(mtm_raw) - 1 else m] for idx, (d, m) in enumerate(mtm_raw)]
    mtm120 = [[d, m * (1.0 - 0.0120) if idx == len(mtm_raw) - 1 else m] for idx, (d, m) in enumerate(mtm_raw)]
    r80 = float(np.prod([x[1] for x in mtm80]) - 1.0)
    r120 = float(np.prod([x[1] for x in mtm120]) - 1.0)
    return str(dc["dates"][ex_i]), 1500, r80, r120, mtm80, mtm120


def build_candidate_pool(
    df_sub: pd.DataFrame, px_by_c: dict, entry_mode: str, exit_rule: str,
    rank_cols: list[str], rank_asc: list[bool],
) -> pd.DataFrame:
    """Build causally ranked candidate pool for a given Signal x Entry x Exit combination."""
    if df_sub.empty:
        return pd.DataFrame()
    d = df_sub[df_sub["k_idx"] >= 0].copy()
    if entry_mode == "E7_5m_vwap_hold":
        d = d[d["e7_ok"]].copy()
        d["entry_px"] = d["e7_px"]
        d["buy_hhmm"] = 1005
    elif entry_mode == "E8_5m_dip_buy":
        d = d[d["e8_ok"]].copy()
        d["entry_px"] = d["e8_px"]
        d["buy_hhmm"] = d["e8_hh"].astype(int)
    else:
        d["entry_px"] = d["open_d0"]
        d["buy_hhmm"] = 925

    if d.empty:
        return pd.DataFrame()
    rows = []
    for r in d.itertuples(index=False):
        dc = px_by_c[r.code6]
        ed, ehh, r80, r120, m80, m120 = simulate_exit_mtm(dc, int(r.k_idx), float(r.entry_px), exit_rule)
        rows.append({
            "buy_date": r.buy_date, "sig_date": r.sig_date, "exit_date": ed,
            "buy_hhmm": int(r.buy_hhmm), "exit_hhmm": ehh,
            "code6": r.code6, "stock_name": r.stock_name, "strict_grade": r.strict_grade,
            "strict_net_score": float(r.strict_net_score), "rel_net_score": float(r.rel_net_score),
            "raw_n_bull": int(r.raw_n_bull), "raw_n_bull_cm": int(r.raw_n_bull_cm),
            "raw_net_bull": int(r.raw_net_bull), "strict_avoid_d": int(r.strict_avoid_d),
            "raw_n_bear": int(r.raw_n_bear), "t1_amt_yi": float(r.t1_amt_yi),
            "net_ret_80": r80, "net_ret_120": r120, "mtm80": m80, "mtm120": m120,
        })
    out = pd.DataFrame(rows)
    out["op_ret%"] = d["op_ret%"].to_numpy(float)
    out = out.sort_values(["buy_date"] + rank_cols + ["code6"], ascending=[True] + rank_asc + [True], kind="mergesort").reset_index(drop=True)
    return out


def eval_standalone_window(
    pool_sorted: pd.DataFrame, cal: list[str], c300_px: dict[str, float], lo: str, hi: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run single-slot compounding over [lo, hi] with stTop1/stTop2, 80/120bps, MDD & CSI300 excess."""
    d2i = {d: i for i, d in enumerate(cal)}
    i0 = int(np.searchsorted(cal, lo, side="left"))
    i1 = int(np.searchsorted(cal, hi, side="right")) - 1
    T = max(0, i1 - i0 + 1)
    c3 = np.ones(T, dtype=np.float64)
    for t_i in range(i0, i1 + 1):
        d_c, d_p = cal[t_i], cal[t_i - 1] if t_i > 0 else ""
        if d_c in c300_px and d_p in c300_px and c300_px[d_p] > 0:
            c3[t_i - i0] = c300_px[d_c] / c300_px[d_p]
    c3x = float(np.prod(c3)) if T > 0 else 1.0

    sub = pool_sorted[(pool_sorted["buy_date"] >= lo) & (pool_sorted["buy_date"] <= hi)].copy() if not pool_sorted.empty else pd.DataFrame()
    if sub.empty or T == 0:
        return {
            "n_trades": 0, "wr%": 0.0, "pl_ratio": 0.0, "dew%": 0.0, "exec_mean%": 0.0,
            "nav_80x": 1.0, "nav_120x": 1.0, "stTop1_80x": 1.0, "stTop2_80x": 1.0,
            "mdd%": 0.0, "csi300_x": round(c3x, 4), "excess_vs_300_pp": round((1.0 - c3x) * 100.0, 2),
        }, []

    pool_dew = float(sub.groupby("buy_date")["net_ret_80"].mean().mean() * 100.0)
    rows_l = sub.to_dict("records")

    def _run_pass(blk_keys: set[tuple[str, str]]) -> tuple[float, float, float, list[dict[str, Any]]]:
        dm80 = np.ones(T, dtype=np.float64)
        dm120 = np.ones(T, dtype=np.float64)
        cur_ed, cur_eh = "", 0
        taken = []
        for r in rows_l:
            k_dc = (r["buy_date"], r["code6"])
            if k_dc in blk_keys:
                continue
            bd, bh = r["buy_date"], int(r["buy_hhmm"])
            if (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and bh > cur_eh):
                for ds, mv in r["mtm80"]:
                    gi = d2i.get(ds)
                    if gi is not None and i0 <= gi <= i1:
                        dm80[gi - i0] *= float(mv)
                for ds, mv in r["mtm120"]:
                    gi = d2i.get(ds)
                    if gi is not None and i0 <= gi <= i1:
                        dm120[gi - i0] *= float(mv)
                taken.append(r)
                cur_ed, cur_eh = r["exit_date"], int(r["exit_hhmm"])
        nav80 = np.cumprod(dm80)
        pk = np.maximum.accumulate(np.concatenate(([1.0], nav80)))[1:]
        mdd = float(np.min(nav80 / pk - 1.0) * 100.0)
        return float(nav80[-1]), float(np.prod(dm120)), mdd, taken

    n80, n120, mdd, taken = _run_pass(set())
    ra = np.array([float(r["net_ret_80"]) for r in taken], dtype=float)
    w, l = ra[ra > 0], ra[ra <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and abs(l.mean()) > 1e-12 else (99.9 if len(w) else 0.0)
    pos_sorted = sorted([r for r in taken if r["net_ret_80"] > 0], key=lambda x: x["net_ret_80"], reverse=True)
    st1 = _run_pass({(pos_sorted[0]["buy_date"], pos_sorted[0]["code6"])})[0] if len(pos_sorted) >= 1 else n80
    st2 = _run_pass({(x["buy_date"], x["code6"]) for x in pos_sorted[:2]})[0] if len(pos_sorted) >= 2 else st1

    return {
        "n_trades": len(taken),
        "wr%": round(float((ra > 0).mean() * 100.0), 1) if len(ra) else 0.0,
        "pl_ratio": round(plr, 2),
        "dew%": round(pool_dew, 2),
        "exec_mean%": round(float(ra.mean() * 100.0), 2) if len(ra) else 0.0,
        "nav_80x": round(n80, 4),
        "nav_120x": round(n120, 4),
        "stTop1_80x": round(st1, 4),
        "stTop2_80x": round(st2, 4),
        "mdd%": round(mdd, 2),
        "csi300_x": round(c3x, 4),
        "excess_vs_300_pp": round((n80 - c3x) * 100.0, 2),
    }, taken
