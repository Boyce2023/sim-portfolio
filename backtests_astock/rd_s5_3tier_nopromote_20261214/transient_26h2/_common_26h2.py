#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_common_26h2.py — Shared strict-PIT data loaders, turnover/breadth regimes, and D15 evaluator."""
from __future__ import annotations

import datetime
import json
import math
import os
import pickle
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
SCRIPTS_DIR = SIM / "scripts"
OUT_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for _p in (
    SCRIPTS_DIR,
    SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit",
    SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm",
    SIM / "backtests_astock/rd_high_dragon_playbooks_20261209",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import s44_rules_engine as eng  # noqa: E402

SFC_PQ = eng.SFC_PQ
MR_PQ = SIM / "data/feature_store/mainline_reflexivity_pit.parquet"
BREADTH_PQ = SIM / "data/feature_store/mkt_breadth_daily_pit.parquet"
AUTH_PQ = SIM / "backtests_astock/rd_authenticity_5y_20261214/authenticity_pit_5y.parquet"
MARGIN_PQ = SIM / "data/a_margin_pit_2015_2026.parquet"
PB_PQ = SIM / "data/v3_deps/policy_bottom_daily_pit_2016_2026.parquet"
M5_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"

FEE_80 = 0.0080
FEE_120 = 0.0120

PERIODS = [
    ("Y21_24", "2021-01-04", "2024-12-31"),
    ("Y2025", "2025-01-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
    ("2026H2", "2026-07-01", "2026-12-11"),
    ("26H2_1015", "2026-10-15", "2026-12-11"),
    ("ALL_21_26", "2021-01-04", "2026-12-11"),
]

VOL_BUCKETS = [
    ("V_LT13T", lambda v: v < 1.3),
    ("V_13_17T", lambda v: (v >= 1.3) & (v < 1.7)),
    ("V_17_20T", lambda v: (v >= 1.7) & (v < 2.0)),
    ("V_GE20T", lambda v: v >= 2.0),
    ("V_GE17T", lambda v: v >= 1.7),
]


def load_market_context() -> dict[str, Any]:
    """Load strict-PIT daily market turnover (T-1), breadth (T-1), and CSI300/4-index maps."""
    sfc_m = pq.read_table(SFC_PQ, columns=["date", "mkt", "amt_yi", "close", "pre_close"]).to_pandas()
    sfc_m["date"] = sfc_m["date"].astype(str).str[:10]
    shsz = sfc_m[sfc_m["mkt"].isin(["SH10", "SZ10", "20cm"])]
    dm = shsz.groupby("date", sort=True)["amt_yi"].sum().reset_index()
    dm["mkt_t"] = dm["amt_yi"].astype(float) / 10000.0
    valid = shsz[(shsz["close"] > 0) & (shsz["pre_close"] > 0)]
    adv = valid.assign(up=valid["close"] > valid["pre_close"]).groupby("date")["up"].mean().mul(100.0)
    dm["adv_pct"] = dm["date"].map(adv)
    dm = dm.sort_values("date").reset_index(drop=True)
    dm["t1_mkt_t"] = dm["mkt_t"].shift(1)
    dm["t1_adv_pct"] = dm["adv_pct"].shift(1)

    cal = dm["date"].tolist()
    prev_map = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
    next_map = {cal[i - 1]: cal[i] for i in range(1, len(cal))}
    t1_mkt_map = dict(zip(dm["date"], dm["t1_mkt_t"]))
    mkt_t_map = dict(zip(dm["date"], dm["mkt_t"]))
    t1_adv_map = dict(zip(dm["date"], dm["t1_adv_pct"]))
    adv_map = dict(zip(dm["date"], dm["adv_pct"]))

    idx_raw = json.loads((SCRIPTS_DIR / "s44_index_klines_cache.json").read_text(encoding="utf-8"))
    idx_maps: dict[str, dict[str, float]] = {}
    for sym in ("sh000002", "sz399107", "sz399102", "sh000688", "sh000300"):
        mp = idx_raw.get(sym) or {}
        idx_maps[sym] = {str(d)[:10]: float(v["close"] if isinstance(v, dict) else v) for d, v in mp.items()}
    c3_px = idx_maps["sh000300"]
    c3_dts = sorted(c3_px.keys())
    c3_ret = {
        c3_dts[i]: (c3_px[c3_dts[i]] / c3_px[c3_dts[i - 1]] - 1.0)
        for i in range(1, len(c3_dts)) if c3_px[c3_dts[i - 1]] > 0
    }
    return {
        "cal": cal, "prev_map": prev_map, "next_map": next_map,
        "t1_mkt_map": t1_mkt_map, "mkt_t_map": mkt_t_map,
        "t1_adv_map": t1_adv_map, "adv_map": adv_map,
        "idx_maps": idx_maps, "c3_ret": c3_ret, "dm": dm,
    }


def load_main_portfolio_busy_info() -> dict[str, Any]:
    """Load S4.5+F061 joint simulation trades (2025-02-13..2026-12-03) and busy dates."""
    import _wide_k1_lib as wkl  # noqa: E402
    import _jw_assembler as jwa  # noqa: E402
    rules = json.loads((SIM / "data/s45_wide_band_rules.json").read_text(encoding="utf-8"))
    main_flags = {x["id"] for x in rules["list1_direct_main_upgrades"]}
    raw_base = jwa.load_joint_base()
    m_map = wkl.load_margin_map()
    b2 = dict(raw_base)
    for k in ("d21_80", "d25_80"):
        b2[k] = wkl.apply_f061_l4(raw_base[k], raw_base["prev_all"], m_map)
    v2_n, v3_n = jwa.assemble_joint_dfs(b2, main_flags, set(), sh_cb_mode="CB_thresh5_preW1", use_pack_fg=True)
    sim_n = wkl.run_joint_sim(b2, v2_n, v3_n)
    t3 = sim_n["r3"]["tdf"].copy()
    cal_l = list(b2["cal_l"])
    busy_0925: set[str] = set()
    busy_eod: set[str] = set()
    for r in t3.itertuples(index=False):
        bd, ed, eh = str(r.buy_date)[:10], str(r.exit_date)[:10], int(r.exit_hhmm)
        for dt in cal_l:
            if bd <= dt < ed or (dt == ed and eh > 925):
                busy_0925.add(dt)
            if bd <= dt < ed or (dt == ed and eh >= 1500):
                busy_eod.add(dt)
    return {
        "t3": t3, "v3_n": v3_n, "cal_l": cal_l,
        "busy_0925": busy_0925, "busy_eod": busy_eod,
    }


def max_consec_losses(rets: np.ndarray) -> int:
    cur = mx = 0
    for r in rets:
        if r <= 0.0:
            cur += 1
            if cur > mx:
                mx = cur
        else:
            cur = 0
    return int(mx)


def pick_1slot_fifo(df: pd.DataFrame, sort_cols: list[str] | None = None, asc: list[bool] | None = None) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    sc = sort_cols or ["buy_date", "buy_hhmm", "score", "code6"]
    ac = asc or [True, True, False, True]
    sub = df.sort_values(sc, ascending=ac, kind="mergesort")
    picked = []
    cur_ed, cur_eh = "", 0
    for r in sub.to_dict("records"):
        bd = str(r["buy_date"])[:10]
        bh = int(r.get("buy_hhmm", 925))
        if (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and bh > cur_eh):
            picked.append(r)
            cur_ed = str(r["exit_date"])[:10]
            cur_eh = int(r.get("exit_hhmm", 1500))
    return pd.DataFrame(picked)


def summarize_bucket(
    df: pd.DataFrame,
    cal_dates: list[str],
    c3_ret: dict[str, float],
    ret_col: str = "net_ret_080",
    sort_cols: list[str] | None = None,
    asc: list[bool] | None = None,
) -> dict[str, Any]:
    """Compute D15 metrics (DEW + 1-slot FIFO + CSI300 excess + stripTop1/3) on given df and calendar."""
    c300_x = float(np.prod([1.0 + c3_ret.get(d, 0.0) for d in cal_dates])) if cal_dates else 1.0
    if df.empty:
        return {
            "n": 0, "days": 0, "wr%": None, "dew_avg80%": None, "avg80%": None, "med80%": None,
            "plr": None, "bl7%": None, "max_loss%": None, "max_consec_loss": 0,
            "hold_ex300_pp": None,
            "s1_n": 0, "s1_wr%": None, "s1_avg80%": None, "s1_med80%": None, "s1_plr": None,
            "s1_bl7%": None, "s1_max_loss%": None, "s1_max_consec_loss": 0,
            "s1_nav80x": 1.0, "s1_st1_nav80x": 1.0, "s1_st3_nav80x": 1.0, "s1_mdd80%": 0.0,
            "c300_x": round(c300_x, 4), "geo_ex300_x": round(1.0 / max(c300_x, 1e-9), 4),
            "ex300_pp": round((1.0 - c300_x) * 100.0, 2),
        }
    sub = df[df[ret_col].notna() & np.isfinite(df[ret_col].astype(float))].copy()
    r = sub[ret_col].to_numpy(float)
    n = int(len(r))
    if n == 0:
        return summarize_bucket(sub.iloc[0:0], cal_dates, c3_ret, ret_col, sort_cols, asc)

    sub["bd10"] = sub["buy_date"].astype(str).str[:10]
    g_day = sub.groupby("bd10")[ret_col].mean()
    w, l = r[r > 0], r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else (99.0 if len(w) else 0.0)
    hold_ex = float((r - sub["hs_hold_ret"].fillna(0.0).to_numpy(float)).mean() * 100.0) if "hs_hold_ret" in sub.columns else None

    p1 = pick_1slot_fifo(sub, sort_cols, asc)
    r1 = p1[ret_col].to_numpy(float) if not p1.empty else np.zeros(0)
    w1, l1 = r1[r1 > 0], r1[r1 <= 0]
    plr1 = float(w1.mean() / abs(l1.mean())) if len(w1) and len(l1) and l1.mean() < 0 else (99.0 if len(w1) else 0.0)
    nav1 = float(np.prod(1.0 + r1)) if len(r1) else 1.0
    sr1 = np.sort(r1)
    st1 = float(np.prod(1.0 + sr1[:-1])) if len(sr1) > 1 else 1.0
    st3 = float(np.prod(1.0 + sr1[:-3])) if len(sr1) > 3 else 1.0

    # Daily MTM curve for 1-slot FIFO
    d2i = {d: i for i, d in enumerate(cal_dates)}
    dm = np.ones(len(cal_dates), dtype=np.float64)
    if not p1.empty and "mtm_pairs_json" in p1.columns:
        for row in p1.itertuples(index=False):
            segs = json.loads(row.mtm_pairs_json) if isinstance(row.mtm_pairs_json, str) else row.mtm_pairs_json
            for ds, mult in (segs or []):
                i_d = d2i.get(str(ds)[:10])
                if i_d is not None:
                    dm[i_d] *= float(mult)
    elif not p1.empty:
        for row in p1.itertuples(index=False):
            i_d = d2i.get(str(row.buy_date)[:10])
            if i_d is not None:
                dm[i_d] *= (1.0 + float(getattr(row, ret_col)))
    eq = np.cumprod(dm)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:] if len(eq) else np.ones(0)
    mdd = float(np.min(eq / pk - 1.0) * 100.0) if len(eq) else 0.0

    return {
        "n": n, "days": int(len(g_day)),
        "wr%": round(float((r > 0).mean() * 100.0), 1),
        "dew_avg80%": round(float(g_day.mean() * 100.0), 2),
        "avg80%": round(float(r.mean() * 100.0), 2),
        "med80%": round(float(np.median(r) * 100.0), 2),
        "plr": round(plr, 2),
        "bl7%": round(float((r <= -0.07).mean() * 100.0), 1),
        "max_loss%": round(float(r.min() * 100.0), 2),
        "max_consec_loss": max_consec_losses(r),
        "hold_ex300_pp": round(hold_ex, 2) if hold_ex is not None else None,
        "s1_n": int(len(r1)),
        "s1_wr%": round(float((r1 > 0).mean() * 100.0), 1) if len(r1) else None,
        "s1_avg80%": round(float(r1.mean() * 100.0), 2) if len(r1) else None,
        "s1_med80%": round(float(np.median(r1) * 100.0), 2) if len(r1) else None,
        "s1_plr": round(plr1, 2) if len(r1) else None,
        "s1_bl7%": round(float((r1 <= -0.07).mean() * 100.0), 1) if len(r1) else None,
        "s1_max_loss%": round(float(r1.min() * 100.0), 2) if len(r1) else None,
        "s1_max_consec_loss": max_consec_losses(r1),
        "s1_nav80x": round(nav1, 4),
        "s1_st1_nav80x": round(st1, 4),
        "s1_st3_nav80x": round(st3, 4),
        "s1_mdd80%": round(mdd, 2),
        "c300_x": round(c300_x, 4),
        "geo_ex300_x": round(nav1 / max(c300_x, 1e-9), 4),
        "ex300_pp": round((nav1 - c300_x) * 100.0, 2),
    }


def compute_abn_series_for_codes(
    sfc_sub: pd.DataFrame, cal: list[str], idx_maps: dict[str, dict[str, float]],
) -> tuple[dict[tuple[str, str], tuple[float, float]], dict[str, tuple[list[str], list[str]]]]:
    """Compute causal (space_10d100, space_30d200) per (date, code6) and reset dates per code6."""
    d2i = {d: i for i, d in enumerate(cal)}
    bms = {"60": idx_maps["sh000002"], "00": idx_maps["sz399107"], "30": idx_maps["sz399102"], "68": idx_maps["sh000688"]}
    imaps = {k: [float(bms[k].get(d, 0.0)) for d in cal] for k in bms}

    sp_map: dict[tuple[str, str], tuple[float, float]] = {}
    rst_map: dict[str, tuple[list[str], list[str]]] = {}
    for c6, grp in sfc_sub.sort_values(["code6", "date"], kind="mergesort").groupby("code6", sort=False):
        c6s = str(c6).zfill(6)
        p2 = c6s[:2]
        if p2 not in imaps:
            continue
        dts = grp["date"].tolist()
        ac = grp["adj_close"].fillna(0.0).to_numpy(float)
        ld = grp["listed_days"].fillna(0.0).to_numpy(float)
        mi = [d2i.get(d, -1) for d in dts]
        imap_arr = imaps[p2]
        n = len(dts)
        chain = [1.0] * n
        for t in range(1, n):
            if mi[t] > 0 and mi[t - 1] >= 0:
                vc, vp = imap_arr[mi[t]], imap_arr[mi[t] - 1]
                chain[t] = chain[t - 1] * (vc / vp) if (vc > 0.0 and vp > 0.0) else chain[t - 1]
            else:
                chain[t] = chain[t - 1]
        f10 = f30 = 0
        t10_dts, t30_dts = [], []
        sp10, sp30 = 100.0, 200.0
        for t in range(1, n):
            at = ac[t]
            if ld[t] <= 5.0 or at <= 0.0 or ac[t - 1] <= 0.0:
                f10 = f30 = t
                sp_map[(dts[t], c6s)] = (100.0, 200.0)
                continue
            if mi[t] - mi[t - 1] > 1:
                if t - 1 > f10: f10 = t - 1
                if t - 1 > f30: f30 = t - 1
            ct = chain[t]
            # 10d100
            lo10 = max(f10, t - 10)
            trig10 = False
            if lo10 <= t - 1 and at >= 1.45 * min(ac[lo10:t]):
                v10 = max((at / ac[b] - ct / chain[b]) * 100.0 for b in range(lo10, t))
                if v10 >= 100.0:
                    trig10 = True
                    sp10 = 100.0 - v10
                else:
                    ln10 = max(f10, t - 9)
                    sp10 = min((ac[b] / at * (1.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln10, t + 1))
            elif lo10 <= t - 1:
                ln10 = max(f10, t - 9)
                sp10 = min((ac[b] / at * (1.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln10, t + 1))
            if trig10:
                f10 = t
                t10_dts.append(dts[t])
            # 30d200
            lo30 = max(f30, t - 30)
            trig30 = False
            if lo30 <= t - 1 and at >= 2.25 * min(ac[lo30:t]):
                v30 = max((at / ac[b] - ct / chain[b]) * 100.0 for b in range(lo30, t))
                if v30 >= 200.0:
                    trig30 = True
                    sp30 = 200.0 - v30
                else:
                    ln30 = max(f30, t - 29)
                    sp30 = min((ac[b] / at * (2.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln30, t + 1))
            elif lo30 <= t - 1:
                ln30 = max(f30, t - 29)
                sp30 = min((ac[b] / at * (2.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln30, t + 1))
            if trig30:
                f30 = t
                t30_dts.append(dts[t])
            sp_map[(dts[t], c6s)] = (round(float(sp10), 2), round(float(sp30), 2))
        rst_map[c6s] = (t10_dts, t30_dts)
    return sp_map, rst_map


def calc_hs_hold_ret(sig_date: str, exit_date: str, idx_c300: dict[str, float]) -> float:
    p0 = idx_c300.get(str(sig_date)[:10], 0.0)
    p1 = idx_c300.get(str(exit_date)[:10], 0.0)
    if p0 > 0.0 and p1 > 0.0:
        return float(p1 / p0 - 1.0)
    return 0.0


def build_daily_mtm_segs(
    dates: list[str], adj_c: np.ndarray, b0: int, ex_k: int,
    buy_adj: float, ex_adj: float, fee_rt: float,
) -> list[list[Any]]:
    segs: list[list[Any]] = []
    prev_adj = buy_adj
    for tk in range(b0, ex_k + 1):
        ds = str(dates[tk])[:10]
        if tk < ex_k:
            ac_t = float(adj_c[tk]) if float(adj_c[tk]) > 0 else prev_adj
            m = ac_t / prev_adj if prev_adj > 0 else 1.0
            prev_adj = ac_t
        else:
            m = (ex_adj * (1.0 - fee_rt)) / prev_adj if prev_adj > 0 else 1.0
        segs.append([ds, float(m)])
    return segs


def _double_dev_px_93_causal(
    c6: str, dates: list[str], adj_c: np.ndarray, qfs: np.ndarray, k: int,
    idx_m: dict[str, float], t10: list[str], t30: list[str],
) -> float:
    if k < 1:
        return 99999.0
    dt_prev = str(dates[k - 1])[:10]
    ir = idx_m.get(dt_prev, 0.0)
    qf_k = float(qfs[k]) if float(qfs[k]) > 0 else 1.0
    if ir <= 0.0:
        return 99999.0
    f10 = max([d for d in t10 if d <= dt_prev], default="1900-01-01")
    f30 = max([d for d in t30 if d <= dt_prev], default="1900-01-01")
    bp = 99999.0
    for win, dev, fl in ((10, 0.93, f10), (30, 1.93, f30)):
        for m in range(1, min(win + 1, k + 1)):
            p = k - m
            dp = str(dates[p])[:10]
            if dp < fl:
                break
            bi = idx_m.get(dp, 0.0)
            bc = float(adj_c[p]) * qf_k
            if bi > 0.0 and bc > 0.0:
                bp = min(bp, bc * (1.0 + dev + (ir / bi - 1.0)))
    return float(bp)


def sim_zt_ride_93(
    dates: list[str], opens: np.ndarray, highs: np.ndarray, closes: np.ndarray,
    adj_c: np.ndarray, qfs: np.ndarray, is_zt: np.ndarray, is_dt: np.ndarray, is_yz: np.ndarray,
    b0: int, c6: str, idx_m: dict[str, float], t10: list[str], t30: list[str],
    fee_rt: float = FEE_80, max_hold: int = 8, live_override_next: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n = len(dates)
    qf0 = float(qfs[b0]) if float(qfs[b0]) > 0 else 1.0
    buy_adj = float(opens[b0]) / qf0
    if buy_adj <= 0.0 or not np.isfinite(buy_adj):
        return {"ok": False}

    def _defer_dt(sk: int) -> tuple[int, float, int]:
        k = min(sk, n - 1)
        if not bool(is_dt[k]) or k >= n - 1:
            return k, float(closes[k]), 1500
        kd = k + 1
        while kd < n - 1 and bool(is_yz[kd] and is_dt[kd]):
            kd += 1
        return kd, float(opens[kd]), 925

    if b0 + 1 >= n:
        if live_override_next is not None:
            ex_px = float(live_override_next["px"])
            ex_dt = str(live_override_next["date"])
            ex_adj = ex_px / qf0
            nr = (ex_adj / buy_adj) * (1.0 - fee_rt) - 1.0
            segs = build_daily_mtm_segs(dates, adj_c, b0, b0, buy_adj, float(adj_c[b0]), 0.0)
            segs.append([ex_dt, float((ex_adj * (1.0 - fee_rt)) / float(adj_c[b0]))])
            return {"ok": True, "exit_date": ex_dt, "exit_hhmm": int(live_override_next.get("hhmm", 1500)),
                    "net_ret": float(nr), "mtm": segs, "reason": str(live_override_next.get("reason", "live_mtm"))}
        return {"ok": False}

    ex_k, ex_px, ex_hh, rsn = b0 + 1, float(closes[b0 + 1]), 1500, "D2_Close"
    if not bool(is_zt[b0]):
        ex_k, ex_px, ex_hh = _defer_dt(b0 + 1)
        rsn = "dt_defer" if ex_k > b0 + 1 else "D2_Close"
    else:
        k = b0 + 1
        while k < n and (k - b0) <= max_hold:
            pl = _double_dev_px_93_causal(c6, dates, adj_c, qfs, k, idx_m, t10, t30)
            op_k, hi_k = float(opens[k]), float(highs[k])
            pc_k = float(adj_c[k - 1] * (float(qfs[k]) if float(qfs[k]) > 0 else 1.0))
            dt_px = math.floor(pc_k * 0.90 * 100.0 + 0.5) / 100.0
            if op_k >= pl and op_k > dt_px + 0.005:
                ex_k, ex_px, ex_hh, rsn = k, op_k, 925, "DEV93_Open"
                break
            if hi_k >= pl and hi_k > dt_px + 0.005:
                ex_k, ex_px, ex_hh, rsn = k, max(op_k, pl), 1400, "DEV93_Intra"
                break
            if bool(is_zt[k]) and k < n - 1 and (k - b0) < max_hold:
                k += 1
                continue
            ex_k, ex_px, ex_hh = _defer_dt(k)
            rsn = "dt_defer" if ex_k > k else ("MaxHold" if (k - b0) >= max_hold else "Break_Close")
            break

    qfe = float(qfs[ex_k]) if float(qfs[ex_k]) > 0 else 1.0
    ex_adj = ex_px / qfe
    nr = (ex_adj / buy_adj) * (1.0 - fee_rt) - 1.0
    segs = build_daily_mtm_segs(dates, adj_c, b0, ex_k, buy_adj, ex_adj, fee_rt)
    return {"ok": True, "exit_date": str(dates[ex_k])[:10], "exit_hhmm": ex_hh,
            "net_ret": float(nr), "mtm": segs, "reason": rsn}


def sim_simple2_dt(
    dates: list[str], opens: np.ndarray, highs: np.ndarray, closes: np.ndarray,
    adj_c: np.ndarray, qfs: np.ndarray, is_zt: np.ndarray, is_dt: np.ndarray, is_yz: np.ndarray,
    b0: int, fee_rt: float = FEE_80, max_hold: int = 8, entry_close: bool = False,
) -> dict[str, Any]:
    """D1 non-ZT -> D2 close; D1 ZT -> ride ZT chain up to max_hold; limit-down defers to next open."""
    n = len(dates)
    qf0 = float(qfs[b0]) if float(qfs[b0]) > 0 else 1.0
    buy_adj = float(adj_c[b0]) if entry_close else float(opens[b0]) / qf0
    if buy_adj <= 0.0 or not np.isfinite(buy_adj) or b0 + 1 >= n:
        return {"ok": False}

    def _finish(sk: int) -> tuple[int, float, int, str]:
        k = min(sk, n - 1)
        if not bool(is_dt[k]) or k >= n - 1:
            return k, float(closes[k]), 1500, "Close"
        kd = k + 1
        while kd < n - 1 and bool(is_yz[kd] and is_dt[kd]):
            kd += 1
        return kd, float(opens[kd]), 925, "dt_defer"

    if entry_close:
        ex_k, ex_px, ex_hh, rsn = _finish(b0 + 1)
    elif not bool(is_zt[b0]):
        ex_k, ex_px, ex_hh, rsn = _finish(b0 + 1)
    else:
        k = b0 + 1
        while k < n - 1 and (k - b0) < max_hold and bool(is_zt[k]) and (not bool(is_dt[k])):
            k += 1
        ex_k, ex_px, ex_hh, rsn = _finish(k)

    qfe = float(qfs[ex_k]) if float(qfs[ex_k]) > 0 else 1.0
    ex_adj = ex_px / qfe
    nr = (ex_adj / buy_adj) * (1.0 - fee_rt) - 1.0
    segs = build_daily_mtm_segs(dates, adj_c, b0 + (1 if entry_close else 0), ex_k, buy_adj, ex_adj, fee_rt)
    return {"ok": True, "exit_date": str(dates[ex_k])[:10], "exit_hhmm": ex_hh,
            "net_ret": float(nr), "mtm": segs, "reason": rsn}
