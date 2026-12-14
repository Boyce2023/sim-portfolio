#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l41_live_engine.py — Self-contained Production Scoring & Exit Engine for L4.1 (B1 / L41_5Core_NoIGN).

100% strictly aligned to frozen B1 backtest spec:
  - 5 core branches: POL (-22, 15d), US (-10, 20d), SG (0, 10d), PB (-12, 10d), ROT (-3, 8d, fund_yoy_log)
  - Zero IGN (20cm first-board) & zero IGN10 (10cm first-board)
  - 4D equal-weight resonance bonus (+3 for rcnt==2, +6 for rcnt>=3 when sc_base>=92.0)
  - Pass threshold >= 95.0; sort (score desc, brk_180d - 0.05 * real_turn_20d desc); zero code6 lottery
  - Next-day 09:25 open sweet spot [-2.0%, +4.5%]; ThickTrail 20%/9% + ZT-Ride 3d + base hold exits
  - Zero yfinance (D12). Zero Table-2 fwd_* columns. Zero backtest _cache dependencies.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import bisect
import gc
import json
import re
import resource
import sqlite3
import sys
import urllib.request
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from l41_theme_taxonomy import (  # noqa: E402
    KPL_TO_SUB, MAINOP_STRICT_TERMS, POL_SW2_MAP, POLICY_DOMAINS,
    SUB_THEME_IDS, SW3_TO_SUB, TOP_AUTH, TOX_STRICT_RE, US_CHAINS,
    classify_stock_domains, map_sw2_to_us_cid, parse_policy_domains, wrap_term,
)
from l45_rules import (  # noqa: E402
    FROZEN_L45_SPEC, apply_m1_gate, build_a1c_eod_ctx, compute_a1c_0925_ranks,
    compute_non_dead, compute_stock_amp_beta, score_a1c_candidates,
)

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
DATA_DIR = SIM_DIR / "data"
FS_DIR = DATA_DIR / "feature_store"

A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELIST_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
STOCK_PQ = FS_DIR / "stock_flow_chip_pit.parquet"
MAINLINE_PQ = FS_DIR / "mainline_reflexivity_pit.parquet"
FUND_HOLD_PQ = DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet"
SW_PIT_PQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
CB_PIT_PQ = DATA_DIR / "a_concept_business_pit.parquet"
KPL_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
MASTER_EVENTS_PQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_latest.parquet"
LIVE_EVENTS_JSON = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/live_events_store.json"
US_DB = DATA_DIR / "us_price_db"
CSI300_PQ = SIM_DIR / "backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet"
IDX_CACHE_JSON = SIM_DIR / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"

FORBIDDEN_FWD_COLS = frozenset({
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
})

FROZEN_B1_SPEC: dict[str, Any] = {
    "strategy_version": "L4.1",
    "model_id": "B1: L41_5Core_NoIGN",
    "pol_off": -22.0, "us_off": -10.0, "sg_off": 0.0, "pb_off": -12.0, "rot_off": -3.0,
    "branch_holds": {"POL": 15, "US": 20, "SG": 10, "PB": 10, "ROT": 8},
    "branch_cn": {
        "POL": "政策底部反转 (POL)", "US": "美股映射补涨 (US)",
        "SG": "主升突破龙头 (SG)", "PB": "缩量回踩二波 (PB)", "ROT": "平滑温和轮动 (ROT)",
    },
    "res_gate": 92.0, "res_b2": 3.0, "res_b3": 6.0, "thr": 95.0,
    "min_gap_pct": -2.0, "max_gap_pct": 4.5,
    "exit_cfg": {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09},
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def pwl(x: np.ndarray | float, xp: list[float], fp: list[float]) -> np.ndarray | float:
    res = np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 2)
    return float(res) if np.ndim(x) == 0 else res


def _round2(x: np.ndarray) -> np.ndarray:
    return np.floor(x.astype(np.float64) * 100.0 + 0.5 + 1e-9) / 100.0


def _roll_mean_1d(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0), dtype=np.float64)])
    hi = np.arange(1, len(x) + 1)
    lo = np.maximum(0, hi - w)
    return ((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)).astype(np.float32)


def _roll_sum_1d(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0), dtype=np.float64)])
    hi = np.arange(1, len(x) + 1)
    lo = np.maximum(0, hi - w)
    return (cs[hi] - cs[lo]).astype(np.float32)


def _roll_ext_1d(x: np.ndarray, w: int, is_max: bool = True) -> np.ndarray:
    s = pd.Series(x).rolling(w, min_periods=1)
    return (s.max() if is_max else s.min()).to_numpy(np.float32)


def _gt_ma(arr: np.ndarray, w: int) -> np.ndarray:
    ma = pd.Series(arr).rolling(w, min_periods=max(5, w // 2)).mean().to_numpy()
    return arr > ma


def _hyst(cond: np.ndarray, n_on: int = 3, n_off: int = 3) -> np.ndarray:
    out = np.zeros(len(cond), dtype=bool)
    st, c1, c0 = False, 0, 0
    for i, x in enumerate(cond):
        if x:
            c1 += 1; c0 = 0
            if not st and c1 >= n_on:
                st = True
        else:
            c0 += 1; c1 = 0
            if st and c0 >= n_off:
                st = False
        out[i] = st
    return out


def _parse_seal_sec(time_str: str | None, hhmm_f: float) -> float:
    s = str(time_str or "").strip()
    if len(s) >= 8 and s[2] == ":" and s[5] == ":":
        try:
            tot = int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
            if tot <= 9 * 3600 + 30 * 60:
                return 0.0
            if tot <= 11 * 3600 + 30 * 60:
                return float(tot - (9 * 3600 + 30 * 60))
            if tot < 13 * 3600:
                return 7200.0
            return float(min(14400, 7200 + tot - 13 * 3600))
        except Exception:
            pass
    v = float(hhmm_f) if np.isfinite(hhmm_f) else 1500.0
    m_tr = np.floor(v / 100.0) * 60.0 + (v % 100.0) - 570.0 - (90.0 if v >= 1300.0 else 0.0)
    return float(np.clip(m_tr * 60.0, 0.0, 14400.0))


def _load_c300_series(cal: np.ndarray, allow_live_fetch: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
    s_comb = pd.Series(dtype=np.float64)
    if CSI300_PQ.exists():
        c3_df = pd.read_parquet(CSI300_PQ)
        c3_df["d"] = c3_df["date"].astype(str).str[:10]
        s_comb = c3_df.sort_values("d").drop_duplicates("d").set_index("d")["csi300_close"].astype(float)
    if IDX_CACHE_JSON.exists():
        j = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8")).get("sh000300", {})
        if j:
            s_js = pd.Series({str(k)[:10]: float(v) for k, v in j.items()})
            s_comb = s_comb.combine_first(s_js) if not s_comb.empty else s_js
    fetch_err = ""
    if allow_live_fetch and (s_comb.empty or str(s_comb.index.max()) < str(cal[-1])):
        try:
            url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh000300,day,,,320,qfq"
            raw = urllib.request.urlopen(url, timeout=8).read().decode("utf-8", errors="ignore")
            obj = json.loads(raw)["data"]["sh000300"]["day"]
            s_live = pd.Series({str(r[0])[:10]: float(r[2]) for r in obj})
            s_comb = s_live.combine_first(s_comb) if not s_comb.empty else s_live
        except Exception as exc:
            fetch_err = f"ERR_C300_LIVE_FETCH:{str(exc)[:120]}"
    max_d = str(s_comb.index.max()) if not s_comb.empty else ""
    stale = (not max_d) or (max_d < str(cal[-1]))
    crit = bool((allow_live_fetch and (fetch_err or stale)) or s_comb.empty or stale)
    meta = {"max_date": max_d, "err": fetch_err, "critical": crit}
    if s_comb.empty:
        return np.full(len(cal), np.nan, dtype=np.float64), meta
    return s_comb.reindex(cal).ffill().bfill().to_numpy(np.float64), meta


def _load_strict_policy_ctx(cal: np.ndarray, cutoff: str) -> dict[str, Any]:
    cal_l = [str(d) for d in cal if str(d) <= cutoff]
    T = len(cal_l)
    rescue_1d = np.zeros(T, dtype=np.float32)
    liq_1d = np.zeros(T, dtype=np.float32)
    tech_1d = np.zeros(T, dtype=np.float32)
    crack_1d = np.zeros(T, dtype=np.float32)
    top_auth_1d = np.zeros(T, dtype=np.float32)
    dom_1d = {d: np.zeros(T, dtype=np.float32) for d in POLICY_DOMAINS}
    if not MASTER_EVENTS_PQ.exists():
        return {
            "dates": np.array(cal_l, dtype="<U10"), "max_event_date": "", "n_events": 0,
            "err": f"MISSING_MASTER_EVENTS_PQ:{MASTER_EVENTS_PQ}",
            "rescue_1d": rescue_1d, "rescue_5d": rescue_1d, "rescue_10d": rescue_1d,
            "liq_5d": liq_1d, "crack_5d": crack_1d, "top_auth_5d": top_auth_1d,
            "dom_5d": dom_1d, "dom_10d": dom_1d, "dom_15d": dom_1d,
        }
    me = pd.read_parquet(MASTER_EVENTS_PQ)
    causal_cols = [c for c in me.columns if not any(k in c for k in ("ret_", "fwd", "subseq", "min_policy", "has_policy_within", "pos_cluster", "entry_"))]
    me = me[causal_cols].copy()
    live_ev_err = ""
    if LIVE_EVENTS_JSON.exists():
        try:
            raw_st = json.loads(LIVE_EVENTS_JSON.read_text(encoding="utf-8"))
            evs = raw_st.get("events", []) if isinstance(raw_st, dict) else raw_st
            seen_ids = set(me["master_id"].astype(str)) if "master_id" in me.columns else set()
            extra = [x for x in evs if str(x.get("master_id", "")) not in seen_ids]
            if extra:
                df_ex = pd.DataFrame(extra)
                for col in me.columns:
                    if col not in df_ex.columns:
                        df_ex[col] = np.nan if me[col].dtype.kind in "fc" else (0 if me[col].dtype.kind in "iu" else "")
                me = pd.concat([me, df_ex[me.columns]], ignore_index=True)
        except Exception as exc:
            live_ev_err = f"ERR_LIVE_EVENTS_JSON:{str(exc)[:140]}"
    me["ev_d"] = me["event_date"].astype(str).str[:10]
    me_win = me[(me["ev_d"] >= "2021-01-01") & (me["ev_d"] <= cutoff)].copy()
    max_ev = str(me_win["ev_d"].max()) if not me_win.empty else ""
    n_ev = int(len(me_win))
    for r in me_win.itertuples(index=False):
        ed = str(r.ev_d)
        slot = str(getattr(r, "release_slot", "AMC"))
        td = str(getattr(r, "tradable_date", ""))[:10]
        if slot in ("BMO", "INTRADAY"):
            pub_d = ed
        elif td and td != "PENDING_NEXT_OPEN":
            pub_d = td
        else:
            # AMC / WEEKEND event with PENDING_NEXT_OPEN aligns to NEXT trading day after ed (matches 2021-2025 history)
            nxt_i = bisect.bisect_right(cal_l, ed)
            if nxt_i >= T:
                continue
            pub_d = cal_l[nxt_i]
        if pub_d < cal_l[0] or pub_d > cutoff:
            continue
        ti = bisect.bisect_left(cal_l, pub_d)
        if not (0 <= ti < T):
            continue
        auth_wt = 1.5 if str(getattr(r, "authority_level", "")) in TOP_AUTH else 1.0
        jm_wt = 1.3 if bool(getattr(r, "is_joint_ministry", False)) else 1.0
        wt = auth_wt * jm_wt
        r_sig = float(getattr(r, "market_rescue_signal", 0) or 0)
        l_sig = float(getattr(r, "liquidity_long_term_capital", 0) or 0)
        t_sig = float(getattr(r, "tech_innovation_support", 0) or 0)
        m_sig = float(getattr(r, "ma_restructuring_support", 0) or 0)
        b_sig = float(getattr(r, "brokerage_investment_bank", 0) or 0)
        c_sig = float(getattr(r, "speculation_fraud_crackdown", 0) or 0)
        rescue_1d[ti] += max(0.0, r_sig) * wt
        liq_1d[ti] += max(0.0, l_sig) * wt
        tech_1d[ti] += max(0.0, t_sig) * wt
        crack_1d[ti] += max(0.0, c_sig) * wt
        if auth_wt > 1.2 and (r_sig > 0 or l_sig > 0 or t_sig > 0):
            top_auth_1d[ti] += wt
        doms = parse_policy_domains(getattr(r, "named_sectors_joined", ""), getattr(r, "title_or_occasion", ""), t_sig, m_sig, b_sig)
        pos_mag = max(0.0, r_sig) * 0.6 + max(0.0, l_sig) * 0.4 + max(0.0, t_sig) * 0.8 + max(0.0, m_sig) * 0.7 + max(0.0, b_sig) * 0.8
        if pos_mag <= 0.0 and c_sig == 0:
            pos_mag = 0.8
        elif r_sig < 0 and c_sig >= 1:
            pos_mag = 0.0
        for d in doms:
            if d in dom_1d and pos_mag > 0:
                dom_1d[d][ti] += float(wt * min(pos_mag, 2.5))

    return {
        "dates": np.array(cal_l, dtype="<U10"), "max_event_date": max_ev, "n_events": n_ev, "err": live_ev_err,
        "rescue_1d": rescue_1d, "rescue_5d": _roll_sum_1d(rescue_1d, 5), "rescue_10d": _roll_sum_1d(rescue_1d, 10),
        "liq_5d": _roll_sum_1d(liq_1d, 5), "crack_5d": _roll_sum_1d(crack_1d, 5),
        "top_auth_5d": _roll_sum_1d(top_auth_1d, 5),
        "dom_5d": {d: _roll_sum_1d(v, 5) for d, v in dom_1d.items()},
        "dom_10d": {d: _roll_sum_1d(v, 10) for d, v in dom_1d.items()},
        "dom_15d": {d: _roll_sum_1d(v, 15) for d, v in dom_1d.items()},
    }


def _load_us_chain_ctx(cal: np.ndarray, cutoff: str) -> dict[str, Any]:
    cal_l = [str(d) for d in cal if str(d) <= cutoff]
    T = len(cal_l)
    us_lo = (pd.Timestamp(cal_l[0]) - pd.Timedelta(days=180)).strftime("%Y-%m-%d")
    aux_skip = {"SMH", "SOXX", "ROBO", "LIT", "TAN", "XLV", "IBB", "COPX", "XLE", "ITA", "PPA", "GC_F", "HG_F", "CL_F"}
    eq_tks = sorted({t for lst in US_CHAINS.values() for t in lst if t not in aux_skip})
    us = pd.read_parquet(
        US_DB / "all_daily.parquet",
        columns=["date", "ticker", "adj_close"],
        filters=[("ticker", "in", eq_tks), ("date", ">=", pd.Timestamp(us_lo)), ("date", "<=", pd.Timestamp(cutoff))],
    )
    us["us_dt"] = pd.to_datetime(us["date"]).dt.strftime("%Y-%m-%d")
    frames = [us[us["us_dt"] <= cutoff][["us_dt", "ticker", "adj_close"]]]
    del us

    aux_files = [
        ("benchmarks", ["SPY", "QQQ"]),
        ("commodities", ["GC_F", "HG_F", "CL_F"]),
        ("sectors", ["SMH", "SOXX", "ROBO", "LIT", "TAN", "XLV", "IBB", "COPX", "XLE", "ITA", "PPA"]),
    ]
    for folder, tlist in aux_files:
        for tk in tlist:
            p = US_DB / folder / f"{tk}.parquet"
            if not p.exists():
                continue
            b = pd.read_parquet(p).reset_index()
            dc = "date" if "date" in b.columns else ("Date" if "Date" in b.columns else b.columns[0])
            sdt = pd.to_datetime(b[dc])
            if isinstance(sdt.dtype, pd.DatetimeTZDtype):
                sdt = sdt.dt.tz_localize(None)
            b["us_dt"] = sdt.dt.strftime("%Y-%m-%d")
            b = b[(b["us_dt"] >= us_lo) & (b["us_dt"] <= cutoff)].copy()
            pxc = "adj_close" if "adj_close" in b.columns else "close"
            b["ticker"] = tk
            frames.append(b[["us_dt", "ticker", pxc]].rename(columns={pxc: "adj_close"}))

    df = pd.concat(frames, ignore_index=True).sort_values(["ticker", "us_dt"]).drop_duplicates(["ticker", "us_dt"])
    max_us_dt = str(df["us_dt"].max()) if not df.empty else ""
    g = df.groupby("ticker", sort=False)
    ac = df["adj_close"].astype(np.float64)
    df["r1"] = ac / g["adj_close"].shift(1) - 1.0
    df["r5"] = ac / g["adj_close"].shift(5) - 1.0
    df["r20"] = ac / g["adj_close"].shift(20) - 1.0
    df["r60"] = ac / g["adj_close"].shift(60) - 1.0

    cal_df = pd.DataFrame({"us_max_ts": pd.to_datetime(cal_l) - pd.Timedelta(days=1)})
    aligned = {}
    for tk, sub in df.groupby("ticker", sort=False):
        sub = sub.sort_values("us_dt").copy()
        sub["us_ts"] = pd.to_datetime(sub["us_dt"])
        m = pd.merge_asof(cal_df, sub[["us_ts", "r1", "r5", "r20", "r60"]], left_on="us_max_ts", right_on="us_ts", direction="backward")
        aligned[tk] = {k: m[k].to_numpy(np.float32) for k in ("r1", "r5", "r20", "r60")}

    spy = aligned["SPY"]
    out: dict[str, Any] = {"max_us_date": max_us_dt}
    n_cid = max(US_CHAINS.keys()) + 1 if US_CHAINS else 8
    for k in ("r1", "r5", "r20", "r60", "ex20", "ex60"):
        out[k] = np.full((T, n_cid), np.nan, dtype=np.float32)
    for cid, mbs in US_CHAINS.items():
        with np.errstate(all="ignore"):
            for k in ("r1", "r5", "r20", "r60"):
                out[k][:, cid] = np.nanmean([aligned[t][k] for t in mbs if t in aligned], axis=0)
        out["ex20"][:, cid] = out["r20"][:, cid] - spy["r20"]
        out["ex60"][:, cid] = out["r60"][:, cid] - spy["r60"]
    return out


def _load_fund_yoy_pit(cal: np.ndarray, c2j: dict[str, int], cutoff: str) -> tuple[np.ndarray, np.ndarray, str]:
    T, N = len(cal), len(c2j)
    fc_pit = np.zeros((T, N), dtype=np.float32)
    prev_yoy_fc = np.zeros((T, N), dtype=np.float32)
    if not FUND_HOLD_PQ.exists():
        return fc_pit, np.zeros((T, N), dtype=np.float32), ""
    fh = pd.read_parquet(
        FUND_HOLD_PQ,
        columns=["code", "report_date", "pit_avail_date", "fund_cnt", "prev_yoy_fund_cnt"],
    )
    fh["avail"] = fh["pit_avail_date"].astype(str).str[:10]
    fh["rdate"] = fh["report_date"].astype(str).str[:10]
    fh = fh[fh["avail"] <= cutoff].copy()
    max_av = str(fh["avail"].max()) if not fh.empty else ""
    fh["j"] = fh["code"].astype(str).str[:6].str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    fh = fh[fh["j"] >= 0].sort_values(["j", "avail", "rdate"]).reset_index(drop=True)
    for jv, grp in fh.groupby("j", sort=False):
        j_i = int(jv)
        avs = grp["avail"].to_numpy("<U10")
        idxs = np.searchsorted(cal, avs, side="left")
        v_fc = np.nan_to_num(grp["fund_cnt"].to_numpy(np.float32), nan=0.0)
        v_py = np.nan_to_num(grp["prev_yoy_fund_cnt"].to_numpy(np.float32), nan=0.0)
        for k_i in range(len(idxs)):
            s_i = int(idxs[k_i])
            e_i = int(idxs[k_i + 1]) if k_i + 1 < len(idxs) else T
            if s_i < T and e_i > s_i:
                fc_pit[s_i:e_i, j_i] = v_fc[k_i]
                prev_yoy_fc[s_i:e_i, j_i] = v_py[k_i]
        pre_m = avs <= str(cal[0])
        if pre_m.any() and not (len(idxs) > 0 and idxs[0] == 0):
            lp = int(np.flatnonzero(pre_m)[-1])
            end0 = int(idxs[0]) if len(idxs) else T
            if end0 > 0:
                fc_pit[:end0, j_i] = v_fc[lp]
                prev_yoy_fc[:end0, j_i] = v_py[lp]
    fc_yoy_log = (np.log1p(np.maximum(fc_pit, 0.0)) - np.log1p(np.maximum(prev_yoy_fc, 0.0))).astype(np.float32)
    return fc_pit, fc_yoy_log, max_av


def _eval_tox_90d_t1(
    cand_ti: np.ndarray, cand_c6: np.ndarray, cal: np.ndarray, cutoff: str, notice_cutoff_ts: str | None = None,
) -> tuple[np.ndarray, str]:
    M = len(cand_ti)
    out = np.zeros(M, dtype=np.int8)
    if not M or not CNINFO_DB.exists():
        return out, ""
    req_c6 = set(cand_c6.tolist())
    con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    max_dt_row = con.execute("SELECT MAX(pub_datetime_cst) FROM notices").fetchone()
    max_cn_ts = str(max_dt_row[0] or "") if max_dt_row else ""
    if notice_cutoff_ts:
        df = pd.read_sql_query(
            "SELECT sec_code, title, pub_datetime_cst FROM notices WHERE pub_datetime_cst <= ? AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%退市风险%' OR title LIKE '%违法违规%' OR title LIKE '%风险提示%')",
            con, params=(notice_cutoff_ts,),
        )
    else:
        df = pd.read_sql_query(
            "SELECT sec_code, title, pub_datetime_cst FROM notices WHERE trade_date_avail <= ? AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%退市风险%' OR title LIKE '%违法违规%' OR title LIKE '%风险提示%')",
            con, params=(cutoff,),
        )
    con.close()
    df["code6"] = df["sec_code"].astype(str).str[:6].str.zfill(6)
    df = df[df["code6"].isin(req_c6) & df["title"].astype(str).str.contains(TOX_STRICT_RE)].copy()
    if df.empty:
        return out, max_cn_ts
    df["pub_dt"] = df["pub_datetime_cst"].astype(str).str[:10]
    df["pub_hm"] = df["pub_datetime_cst"].astype(str).str[11:16]
    df["eff_avail_dt"] = np.where(
        df["pub_hm"] <= "09:25", df["pub_dt"],
        pd.to_datetime(df["pub_dt"]).add(pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"),
    )
    T = len(cal)
    ev_ti: dict[str, np.ndarray] = {}
    for c6, grp in df.groupby("code6", sort=False):
        dts = grp["eff_avail_dt"].to_numpy()
        idx = np.searchsorted(cal, dts, side="left")
        # Keep events up to T (live tomorrow morning after cal[-1])
        idx = idx[idx <= T]
        if len(idx):
            ev_ti[c6] = np.sort(idx.astype(np.int32))
    by_c: dict[str, list[int]] = defaultdict(list)
    for ri, c6 in enumerate(cand_c6):
        if c6 in ev_ti:
            by_c[c6].append(ri)
    for c6, r_idxs in by_c.items():
        ev = ev_ti[c6]
        tq = np.minimum(cand_ti[r_idxs] + 1, T)
        hi = np.searchsorted(ev, tq, side="right")
        lo = np.searchsorted(ev, tq - 89, side="left")
        out[r_idxs] = (hi > lo).astype(np.int8)
    return out, max_cn_ts


def _build_sw2014_crosswalk(sw_df: pd.DataFrame) -> dict[str, str]:
    sw21 = sw_df[sw_df["is_sw2021"]]
    sw14 = sw_df[~sw_df["is_sw2021"]]
    if sw21.empty or sw14.empty:
        return {}
    sw21_top = sw21.sort_values(["code", "start_date"]).drop_duplicates("code", keep="first")[["code", "sw2"]].rename(columns={"sw2": "sw2_21"})
    sw14_top = sw14.sort_values(["code", "start_date"]).drop_duplicates("code", keep="last")[["code", "industry_code"]]
    m = sw14_top.merge(sw21_top, on="code", how="inner")
    if m.empty:
        return {}
    cw = m.groupby(["industry_code", "sw2_21"]).size().reset_index(name="cnt").sort_values(
        ["industry_code", "cnt", "sw2_21"], ascending=[True, False, True], kind="mergesort"
    ).drop_duplicates("industry_code", keep="first")
    return dict(zip(cw["industry_code"].astype(str), cw["sw2_21"].astype(str)))


def _build_pit_themes_and_kpl(
    full_cal: list[str], win_start_idx: int, cal: np.ndarray, codes: np.ndarray, c2j: dict[str, int],
    sw2_list: list[str], zt_lk: dict[tuple[str, str], tuple], target_keys: set[tuple[str, str]],
    zt_db_rows: pd.DataFrame, cutoff: str,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[str, str], str], dict[tuple[str, str], str], str]:
    T, N = len(cal), len(codes)
    T_full = len(full_cal)
    full_d2i = {d: i for i, d in enumerate(full_cal)}
    sw2_to_idx = {s: i for i, s in enumerate(sw2_list)}

    sw = pd.read_parquet(SW_PIT_PQ)
    sw_cut = sw[sw["start_date"].astype(str).str[:10] <= cutoff].copy()
    xwalk = _build_sw2014_crosswalk(sw_cut)
    sw_cut["sw2_res"] = sw_cut["sw2"].fillna(sw_cut["industry_code"].map(xwalk))
    sw_cut = sw_cut[sw_cut["sw2_res"].notna()].sort_values(["code", "start_date", "sw2_res"], kind="mergesort")

    stock_sw2 = np.full((T, N), -1, dtype=np.int16)
    sw3_events: dict[int, list[tuple[str, str]]] = defaultdict(list)
    tmp_sw: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for r in sw_cut.itertuples(index=False):
        j = c2j.get(str(r.code).zfill(6))
        if j is None:
            continue
        sd_s = str(r.start_date)[:10]
        si = sw2_to_idx.get(str(r.sw2_res))
        if si is not None:
            tmp_sw[j].append((bisect.bisect_left(full_cal, sd_s), si))
        if pd.notna(r.sw3) and str(r.sw3) in SW3_TO_SUB:
            sw3_events[j].append((sd_s, str(r.sw3)))

    for j, lst in tmp_sw.items():
        lst.sort(key=lambda x: x[0])
        for k_i, (ti_s_f, si) in enumerate(lst):
            ti_e_f = lst[k_i + 1][0] if k_i + 1 < len(lst) else T_full
            s, e = max(0, ti_s_f - win_start_idx), min(T, ti_e_f - win_start_idx)
            if e > s:
                stock_sw2[s:e, j] = si

    sub_to_idx = {tid: i for i, tid in enumerate(SUB_THEME_IDS)}
    mainop_rx = {sub_to_idx[tid]: re.compile("|".join(wrap_term(t) for t in terms)) for tid, terms in MAINOP_STRICT_TERMS.items()}
    sub_mask = np.zeros((T, N), dtype=np.uint64)

    cb = pd.read_parquet(CB_PIT_PQ, columns=["record_type", "pit_avail_date", "report_date", "code", "item_name", "revenue_pct"])
    cb = cb[cb["pit_avail_date"].astype(str).str[:10] <= cutoff].copy()
    cb["c6"] = cb["code"].astype(str).str.zfill(6)
    cb = cb[cb["c6"].isin(c2j)]
    cb_mp = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].sort_values(["c6", "pit_avail_date", "report_date"], kind="mergesort")
    item_strs = cb_mp["item_name"].astype(str).tolist()
    item_cache = {s_it: sum((1 << si) for si, rx in mainop_rx.items() if rx.search(s_it)) for s_it in set(item_strs)}
    ok_arr = (cb_mp["revenue_pct"].isna() | (cb_mp["revenue_pct"] >= 0.12)).to_numpy()
    c6_arr = cb_mp["c6"].to_numpy()
    pav_arr = cb_mp["pit_avail_date"].astype(str).str[:10].to_numpy()
    rdt_arr = cb_mp["report_date"].astype(str).to_numpy()
    mv_arr = [item_cache[s] for s in item_strs]
    pav_ti_cache = {p: bisect.bisect_left(full_cal, p) for p in set(pav_arr)}


    def _flush_c6(c6_val: str | None, evs: list[tuple[int, int]]) -> None:
        if c6_val is None or not evs:
            return
        j = c2j[c6_val]
        for k_i, (ti_p_f, m_val) in enumerate(evs):
            ti_e_f = evs[k_i + 1][0] if k_i + 1 < len(evs) else T_full
            s, e = max(0, ti_p_f - win_start_idx), min(T, ti_e_f - win_start_idx)
            if m_val and e > s:
                sub_mask[s:e, j] |= np.uint64(m_val)

    cur_c6 = cur_key = None
    events_m: list[tuple[int, int]] = []
    any_ok, ok_mv, h2_cnt, h2_mv, cur_ti = False, 0, 0, 0, T_full
    for c6_v, pav_v, rdt_v, is_ok, mv_v in zip(c6_arr, pav_arr, rdt_arr, ok_arr, mv_arr):
        key = (c6_v, pav_v, rdt_v)
        if key != cur_key:
            if cur_key is not None and cur_ti < T_full:
                events_m.append((cur_ti, ok_mv if any_ok else h2_mv))
            if c6_v != cur_c6:
                _flush_c6(cur_c6, events_m)
                cur_c6 = c6_v
                events_m = []
            cur_key = key
            cur_ti = pav_ti_cache[pav_v]
            any_ok, ok_mv, h2_cnt, h2_mv = False, 0, 0, 0
        if is_ok:
            any_ok = True
            ok_mv |= mv_v
        if h2_cnt < 2:
            h2_mv |= mv_v
            h2_cnt += 1
    if cur_key is not None and cur_ti < T_full:
        events_m.append((cur_ti, ok_mv if any_ok else h2_mv))
    _flush_c6(cur_c6, events_m)

    for j, evs in sw3_events.items():
        evs.sort(key=lambda x: x[0])
        for k_i, (sd_s, sw3_nm) in enumerate(evs):
            ti_s_f = bisect.bisect_left(full_cal, sd_s)
            ti_e_f = bisect.bisect_left(full_cal, evs[k_i + 1][0]) if k_i + 1 < len(evs) else T_full
            m_val = 0
            for tid in SW3_TO_SUB.get(sw3_nm, []):
                m_val |= (1 << sub_to_idx[tid])
            s, e = max(0, ti_s_f - win_start_idx), min(T, ti_e_f - win_start_idx)
            if m_val and e > s:
                sub_mask[s:e, j] |= np.uint64(m_val)

    for r in cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"].itertuples(index=False):
        j = c2j[r.c6]
        ti_s_f = bisect.bisect_left(full_cal, str(r.pit_avail_date)[:10])
        if ti_s_f >= T_full:
            continue
        s, e = max(0, ti_s_f - win_start_idx), min(T, ti_s_f + 500 - win_start_idx)
        if e <= s:
            continue
        m_val = 0
        for part in re.split(r"[+、,，()（）]", str(r.item_name or "")):
            for tid in KPL_TO_SUB.get(part.strip(), []):
                m_val |= (1 << sub_to_idx[tid])
        if m_val:
            sub_mask[s:e, j] |= np.uint64(m_val)
    del cb, cb_mp

    zt_plates_map: dict[tuple[str, str], str] = {}
    for r in zt_db_rows.itertuples(index=False):
        c6 = str(r.sec_code).zfill(6)
        j = c2j.get(c6)
        if j is None:
            continue
        dt_s = str(r.trade_date)[:10]
        if (dt_s, c6) in target_keys:
            zt_plates_map[(dt_s, c6)] = str(r.plate_name or "")
        ti_f = full_d2i.get(dt_s)
        if ti_f is None:
            continue
        raw_txt = f"{r.plate_name or ''}+{str(r.reason_desc or '').split('；')[0]}"
        m_val = 0
        for part in re.split(r"[+、,，；;()（）]", raw_txt):
            for tid in KPL_TO_SUB.get(part.strip(), []):
                m_val |= (1 << sub_to_idx[tid])
        if m_val:
            s, e = max(0, ti_f - win_start_idx), min(T, ti_f + 120 - win_start_idx)
            if e > s:
                sub_mask[s:e, j] |= np.uint64(m_val)


    kpl_best_plate: dict[tuple[str, str], str] = {}
    kpl_max_dt = ""
    if KPL_JSONL.exists():
        kpl_by_d: dict[str, list[tuple[str, list[str], list[list[Any]]]]] = {}
        kpl_min_mask_dt = full_cal[max(0, win_start_idx - 185)] if win_start_idx > 0 else "2020-04-01"
        with open(KPL_JSONL, encoding="utf-8") as fk:
            for line in fk:
                if not line.strip():
                    continue
                obj = json.loads(line)
                ds = str(obj.get("date", ""))[:10]
                if not ds or ds > cutoff:
                    continue
                if ds > kpl_max_dt:
                    kpl_max_dt = ds
                plist = []
                for p in obj.get("plates", []):
                    pn = str(p.get("plate", "")).strip()
                    raw_sts = p.get("stocks", [])
                    c6s = [str(s[0]).zfill(6) for s in raw_sts if s]
                    if pn and c6s:
                        plist.append((pn, c6s, raw_sts))
                if plist:
                    kpl_by_d[ds] = plist
                    if ds >= kpl_min_mask_dt:
                        ti_k_f = bisect.bisect_left(full_cal, ds)
                        if ti_k_f < T_full:
                            s_m, e_m = max(0, ti_k_f - win_start_idx), min(T, ti_k_f + 180 - win_start_idx)
                            if e_m > s_m:
                                for pn, _, raw_sts in plist:
                                    tids = KPL_TO_SUB.get(pn, [])
                                    for st in raw_sts:
                                        jv = c2j.get(str(st[0]).zfill(6))
                                        if jv is None:
                                            continue
                                        sub_s = set(tids)
                                        if len(st) > 2 and st[2]:
                                            sub_s.update(KPL_TO_SUB.get(str(st[2]).strip(), []))
                                        mv = 0
                                        for tid in sub_s:
                                            mv |= (1 << sub_to_idx[tid])
                                        if mv:
                                            sub_mask[s_m:e_m, jv] |= np.uint64(mv)

        plate_hist: dict[str, deque[int]] = defaultdict(deque)
        plate_last_ti: dict[str, int] = {}
        cal_l = cal.tolist()
        pre_dates = sorted(d for d in kpl_by_d if d < cal_l[0])
        for pi, ds in enumerate(pre_dates):
            tn = pi - len(pre_dates)
            for pn, _, _ in kpl_by_d[ds]:
                plate_last_ti[pn] = tn
                plate_hist[pn].append(tn)
                while plate_hist[pn] and plate_hist[pn][0] <= tn - 60:
                    plate_hist[pn].popleft()
        for ti, ds in enumerate(cal_l):
            plist = kpl_by_d.get(ds, [])
            stk_p: dict[str, list[tuple[int, float, int, str]]] = defaultdict(list)
            for pn, c6s, _ in plist:
                lt = plate_last_ti.get(pn, -999)
                dorm = min(120, ti - lt) if lt > -900 else 120
                dq = plate_hist[pn]
                while dq and dq[0] <= ti - 60:
                    dq.popleft()
                f20 = sum(1 for x in dq if x >= ti - 20)
                plate_last_ti[pn] = ti
                dq.append(ti)
                mem = [(c6, *zt_lk[(ds, c6)]) for c6 in c6s if (ds, c6) in zt_lk]
                zt_c = len(mem)
                if zt_c == 0:
                    continue
                cold_ign = float(min(zt_c, 6) * np.log1p(dorm) / (1.0 + f20 / 2.0))
                s_by_t = sorted(mem, key=lambda x: (x[1], -x[2], -x[3], x[0]))
                for pt, mr in enumerate(s_by_t, 1):
                    c6 = mr[0]
                    if (ds, c6) in target_keys:
                        stk_p[c6].append((zt_c, cold_ign, -pt, pn))
            for c6, pinfos in stk_p.items():
                kpl_best_plate[(ds, c6)] = max(pinfos)[3]

    return stock_sw2, sub_mask, kpl_best_plate, zt_plates_map, kpl_max_dt


def _score_b1_arrays(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    def _a(k: str, default: float = 0.0) -> np.ndarray:
        v = np.asarray(d[k], dtype=np.float32)
        return np.where(np.isfinite(v), v, np.float32(default))

    in_w8 = _a("in_w8") == 1
    buy_ok = (_a("buyable_t1o") == 1) & (_a("tox_90d_t1_0925") == 0) & (_a("reg_risk_10d") == 0) & (_a("is_yizi") == 0)
    ret = _a("ret"); r20 = _a("ret_20d"); r60 = _a("ret_60d")
    dma20 = _a("dist_ma20"); dma60 = _a("dist_ma60")
    pos60 = _a("prev_pos_60d_box", 0.5); dd20 = _a("dd_from_20d_high")
    hr30 = _a("hr30_t", 1.0); b180 = _a("brk_180d")
    is_zt = _a("is_zt"); is20 = _a("is_20cm")
    abps = _a("stk_amt_mkt_bps"); avm20 = _a("stk_amt_vs_ma20", 1.0)
    rturn = _a("real_turn"); rt20 = _a("real_turn_20d", 99.0)
    ma_bull = _a("ma_bull_align"); ma20_60 = _a("ma20_gt_ma60")
    sw2_r20 = _a("sw2_r20"); sw2_dd120 = _a("sw2_dd120"); sw_r20 = _a("sw2_pct_r20", 0.5)
    rk1 = _a("intra_sw2_rk_r1", 0.5); rk20 = _a("intra_sw2_rk_r20", 0.5)
    inst1 = _a("stk_lhb_inst_to_amt"); inst10 = _a("stk_lhb_inst_10d_to_amt20")
    fc = _a("fund_cnt"); fyl = _a("fund_yoy_log")
    ew_r5 = _a("ew_r5"); ew_dd20 = _a("ew_dd20"); c3_dd120 = _a("csi300_dd120")
    mkt_dd = np.minimum(ew_dd20, c3_dd120 * 0.6); mkt_zt20 = _a("mkt_zt20_cnt")
    lasa = _a("lhb_lasa_buy_pct"); lasa5 = _a("lhb_lasa_5d_max"); climax = _a("climax_mine")
    pol_dom = _a("pol_dom_5d"); mshk = _a("pol_macro_shock"); pol_crk = _a("pol_crack_5d")
    pol_res10 = _a("pol_rescue_10d"); pol_liq5 = _a("pol_liq_5d")
    ucid = _a("us_cid", -1.0); usc20 = _a("us_scissor_20d"); usc60 = _a("us_scissor_60d")
    uex20 = _a("us_chain_ex20"); ur1 = _a("us_chain_r1")
    t4 = _a("t2_dual_t4", 40.0); sp2 = _a("t2_bsub_sp2"); ext_zt = _a("t2_bsub_ext_zt_sh")
    brk = _a("t2_any_brk"); reg_d = _a("reg_dual") == 1; ldays = _a("listed_days")

    safe = buy_ok & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    demine = (
        pwl(lasa, [0.0, 7.0, 14.0, 24.0, 40.0], [0.0, 0.0, -5.0, -15.0, -26.0])
        + pwl(lasa5, [0.0, 12.0, 22.0, 35.0], [0.0, 0.0, -3.0, -8.0])
        + climax * -9.0 + brk * -3.5 + pwl(pol_crk, [0.0, 1.0, 3.0], [0.0, -3.0, -7.0])
    )
    inst_bonus = (
        pwl(inst1, [0.0, 0.02, 0.06, 0.12], [0.0, 4.0, 9.0, 14.0])
        + pwl(inst10, [0.0, 0.05, 0.15, 0.30], [0.0, 3.0, 6.0, 9.0])
    )

    pol_elig = safe & (abps >= 2.0) & ((mshk >= 0.25) | (pol_liq5 >= 1.0) | (pol_res10 >= 1.0)) & (mkt_dd <= -0.025) & (pos60 <= 0.58) & (ret >= 0.035) & (is_zt == 0) & (rk1 >= 0.88) & (fc >= 8.0) & (rturn <= 18.0)
    sc_pol_raw = np.where(
        pol_elig,
        (pwl(mshk, [0.2, 0.5, 1.0, 1.8], [10.0, 22.0, 34.0, 42.0]) + pwl(pol_liq5, [0.0, 1.0, 2.0], [0.0, 10.0, 16.0])
         + pwl(pol_res10, [0.0, 1.0, 3.0], [0.0, 8.0, 15.0]) + pwl(pol_dom, [0.0, 1.0, 3.0], [0.0, 3.0, 6.0])
         + pwl(-c3_dd120, [0.03, 0.08, 0.16], [5.0, 16.0, 24.0]) + pwl(-sw2_dd120, [0.04, 0.12, 0.25], [2.0, 8.0, 14.0]))
        + pwl(pos60, [0.05, 0.30, 0.58], [16.0, 9.0, 0.0]) + pwl(fc, [8.0, 30.0, 90.0], [5.0, 11.0, 17.0])
        + is20 * 10.0 + pwl(rturn, [3.0, 10.0, 18.0], [4.0, 0.0, -6.0]) + inst_bonus * 0.5 + demine,
        -1e9,
    ).astype(np.float32)

    us_elig = (
        safe & (abps >= 4.5) & (ucid >= 0) & ((usc20 >= 0.06) | (usc60 >= 0.12)) & (uex20 >= 0.05)
        & (r20 <= 0.10) & (ret >= 0.03) & (is_zt == 0) & (rk1 >= 0.85) & (avm20 >= 1.15) & (rturn <= 22.0)
        & ((ew_r5 >= -0.002) | (ur1 >= 0.04))
    )
    sc_us_raw = np.where(
        us_elig,
        (pwl(usc60, [0.05, 0.18, 0.35], [4.0, 18.0, 30.0]) + pwl(usc20, [0.05, 0.14, 0.25], [4.0, 14.0, 22.0])
         + pwl(uex20, [0.05, 0.11, 0.20], [6.0, 15.0, 22.0]) + pwl(sp2, [0.05, 0.25, 0.50], [0.0, 8.0, 14.0])
         + pwl(-c3_dd120, [0.0, 0.08, 0.16], [0.0, 10.0, 18.0]))
        + pwl(pos60, [0.10, 0.40, 0.70], [14.0, 7.0, 0.0]) + pwl(rturn, [3.0, 10.0, 22.0], [6.0, 0.0, -8.0])
        + is20 * 10.0 + inst_bonus * 0.5 + demine,
        -1e9,
    ).astype(np.float32)


    sg_elig = (
        safe & (abps >= 4.5) & (ma_bull == 1) & (rk20 >= 0.90) & (rk1 >= 0.84) & (b180 >= 0.88)
        & (r20 >= 0.18) & (r20 <= 0.85) & (r60 >= 0.25) & (sw2_r20 >= 0.02) & (ret >= 0.04) & (ret <= 0.165)
        & (is_zt == 0) & (avm20 >= 1.10) & (avm20 <= 2.80) & (rturn <= 25.0) & (dma60 <= 0.65) & (fc >= 4.0)
    )
    sc_sg_raw = np.where(
        sg_elig,
        (pwl(b180, [0.88, 0.95, 1.00], [4.0, 14.0, 22.0]) + pwl(sw2_r20, [0.02, 0.08, 0.18], [6.0, 15.0, 22.0])
         + pwl(r20, [0.18, 0.35, 0.60, 0.85], [10.0, 16.0, 12.0, 2.0]) + pwl(dma60, [0.10, 0.28, 0.45, 0.65], [12.0, 12.0, 4.0, -8.0])
         + pwl(rturn, [4.0, 10.0, 17.0, 25.0], [10.0, 10.0, 0.0, -10.0]) + pwl(ext_zt, [0.0, 0.04, 0.10], [0.0, 8.0, 15.0])
         + pwl(t4, [20.0, 40.0, 60.0, 80.0], [-8.0, 2.0, 10.0, 16.0]) + pwl(mkt_zt20, [4.0, 12.0, 24.0], [0.0, 4.0, 8.0]))
        + is20 * 15.0 + inst_bonus * 0.6 + demine,
        -1e9,
    ).astype(np.float32)

    pb_elig = (
        safe & (abps >= 4.2) & (ma20_60 == 1) & (rk20 >= 0.88) & (hr30 >= 1.50) & (r60 >= 0.45) & (r20 >= 0.08)
        & (sw2_r20 >= 0.025) & (ret <= 0.045) & (ret >= -0.05) & (is_zt == 0) & (dma20 >= -0.015) & (dma20 <= 0.20)
        & (avm20 >= 0.45) & (avm20 <= 1.15) & (rturn <= 24.0) & (fc >= 5.0)
    )
    sc_pb_raw = np.where(
        pb_elig,
        (pwl(abps, [4.2, 9.0, 18.0, 30.0], [8.0, 16.0, 14.0, 6.0]) + pwl(avm20, [0.45, 0.72, 1.00, 1.15], [18.0, 14.0, 6.0, 0.0])
         + pwl(sw2_r20, [0.025, 0.10, 0.22], [6.0, 15.0, 20.0]) + pwl(rturn, [3.0, 10.0, 18.0, 24.0], [8.0, 4.0, -4.0, -10.0])
         + pwl(dma20, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0]) + pwl(-dd20, [0.05, 0.14, 0.24], [8.0, 15.0, 18.0])
         + pwl(ext_zt, [0.0, 0.04, 0.10], [0.0, 8.0, 14.0]) + pwl(t4, [15.0, 40.0, 60.0, 80.0], [-10.0, 2.0, 10.0, 16.0]))
        + is20 * 16.0 + inst_bonus * 0.5 + demine,
        -1e9,
    ).astype(np.float32)

    rot_elig = (
        safe & reg_d & (is_zt == 0) & (ldays >= 60.0)
        & (abps >= 2.0) & (abps <= 40.0) & (dma20 >= -0.01) & (dma60 <= 0.22)
        & (b180 >= 0.84) & (rt20 <= 7.5) & (ret >= -0.025) & (ret <= 0.085)
    )
    sc_rot_v10 = np.where(
        rot_elig,
        pwl(sw_r20, [0.20, 0.60, 0.88, 1.00], [0.0, 8.0, 11.0, 8.0])
        + pwl(-sw2_dd120, [0.0, 0.05, 0.14, 0.24], [0.0, 6.0, 12.0, 15.0])
        + pwl(b180, [0.84, 0.90, 0.96, 1.00], [0.0, 8.0, 16.0, 22.0])
        + pwl(rt20, [1.0, 3.0, 5.2, 7.5], [22.0, 18.0, 7.0, -4.0])
        + pwl(dma60, [-0.04, 0.06, 0.14, 0.22], [16.0, 14.0, 6.0, -2.0])
        + pwl(r60, [-0.05, 0.08, 0.22, 0.45], [14.0, 10.0, 2.0, -8.0])
        + pwl(fyl, [-0.3, 0.0, 0.4, 1.2], [-2.0, 2.0, 6.0, 8.0])
        + pwl(-c3_dd120, [0.0, 0.06, 0.14], [0.0, 8.0, 14.0])
        + pwl(ew_dd20, [-0.06, -0.025, 0.0], [-4.0, 6.0, 2.0]) + inst_bonus * 0.7 + demine,
        -1e9,
    )

    sc_pol = np.where(in_w8, sc_pol_raw + FROZEN_B1_SPEC["pol_off"], -1e9)
    sc_us = np.where(in_w8, sc_us_raw + FROZEN_B1_SPEC["us_off"], -1e9)
    sc_sg = np.where(in_w8, sc_sg_raw + FROZEN_B1_SPEC["sg_off"], -1e9)
    sc_pb = np.where(in_w8, sc_pb_raw + FROZEN_B1_SPEC["pb_off"], -1e9)
    sc_rot = np.where(sc_rot_v10 > -1e8, sc_rot_v10 + FROZEN_B1_SPEC["rot_off"], -1e9)

    stk = np.vstack([sc_pol, sc_us, sc_sg, sc_pb, sc_rot])
    names = ["POL", "US", "SG", "PB", "ROT"]
    holds = [15, 20, 10, 10, 8]
    idx = np.argmax(stk, axis=0)
    sc_base = stk[idx, np.arange(len(ret))]
    br_arr = np.array([names[k] for k in idx], dtype=object)
    h_arr = np.array([holds[k] for k in idx], dtype=np.int16)

    dim1 = ((stk >= 86.0).sum(axis=0) >= 2).astype(np.int16)
    dim2 = ((t4 >= 58.0) | (sw_r20 >= 0.80)).astype(np.int16)
    dim3 = ((b180 >= 0.92) | (sc_sg >= 86.0) | (sc_pb >= 86.0)).astype(np.int16)
    dim4 = ((lasa <= 12.0) & ((inst1 >= 0.02) | (inst10 >= 0.05) | (fyl >= 0.30))).astype(np.int16)
    rcnt = (dim1 + dim2 + dim3 + dim4).astype(np.int16)
    bonus = np.where(
        (sc_base >= FROZEN_B1_SPEC["res_gate"]) & (rcnt >= 3), FROZEN_B1_SPEC["res_b3"],
        np.where((sc_base >= FROZEN_B1_SPEC["res_gate"]) & (rcnt == 2), FROZEN_B1_SPEC["res_b2"], 0.0),
    )
    sc_out = np.where(sc_base > -1e8, sc_base + bonus, -1e9)
    tie_ortho = b180 - 0.05 * rt20
    return {
        "sc_out": sc_out, "sc_base": sc_base, "bonus": bonus, "rcnt": rcnt,
        "dim1": dim1, "dim2": dim2, "dim3": dim3, "dim4": dim4,
        "branch": br_arr, "hold_days": h_arr, "tie_ortho": tie_ortho,
        "sc_pol": sc_pol, "sc_us": sc_us, "sc_sg": sc_sg, "sc_pb": sc_pb, "sc_rot": sc_rot,
        "in_w8": in_w8, "rot_elig": rot_elig, "reg_dual": reg_d,
    }


def _load_full_cal(max_cutoff: str) -> list[str]:
    dts_s: set[str] = set()
    pf = pq.ParquetFile(A_DAILY_PQ)
    t_lo = pd.Timestamp("2020-07-01")
    t_hi = pd.Timestamp(max_cutoff)
    for b in pf.iter_batches(batch_size=300_000, columns=["date"]):
        d = b.to_pandas()["date"]
        d = d[(d >= t_lo) & (d <= t_hi)]
        if not d.empty:
            dts_s.update(pd.to_datetime(d).dt.strftime("%Y-%m-%d").unique().tolist())
    return sorted(dts_s)


def build_l41_env(
    as_of_date: str | None = None,
    eval_dates: list[str] | None = None,
    warmup_cal_days: int = 580,
    allow_live_fetch: bool = False,
) -> dict[str, Any]:
    feed_status: dict[str, Any] = {}
    pf_t1 = pq.ParquetFile(STOCK_PQ)
    t1_dts = pd.read_parquet(STOCK_PQ, columns=["date"])["date"].astype(str)
    t1_max = str(t1_dts.max())
    del t1_dts

    mr_schema = pq.ParquetFile(MAINLINE_PQ).schema.names
    mr_cols = [
        "trade_date", "theme_layer", "theme_id", "theme_name", "n_const",
        "score_track2_money", "score_track4_reflex",
        "F_up_dn_spread_ratio_2d", "ext_zt_amt_share", "F_spiral_break_alert",
    ]
    assert FORBIDDEN_FWD_COLS.isdisjoint(set(mr_cols)), "FORBIDDEN fwd_* in mr_cols!"
    t2_dts = pd.read_parquet(MAINLINE_PQ, columns=["trade_date"])["trade_date"].astype(str)
    t2_max = str(t2_dts.max())
    del t2_dts

    ad_dates_all = _load_full_cal("2099-12-31")
    ad_max = ad_dates_all[-1]
    if as_of_date is not None:
        max_cutoff = str(as_of_date)
    elif eval_dates:
        max_cutoff = max(str(d) for d in eval_dates)
    else:
        max_cutoff = min(ad_max, t1_max, t2_max)

    full_cal = [d for d in ad_dates_all if d <= max_cutoff]
    target_list = sorted(set(str(d) for d in (eval_dates or [max_cutoff])))
    earliest_t = min(target_list)
    win_start = (pd.Timestamp(earliest_t) - pd.Timedelta(days=warmup_cal_days)).strftime("%Y-%m-%d")
    win_start_idx = bisect.bisect_left(full_cal, win_start)
    cal = np.array(full_cal[win_start_idx:], dtype="<U10")
    T = len(cal)
    d2i = {str(d): i for i, d in enumerate(cal)}

    ad_crit = bool((not ad_max) or (ad_max < max_cutoff))
    feed_status["a_daily"] = {"status": "LAG" if ad_crit else "OK", "max_date": ad_max, "win_days": T, "critical": ad_crit}
    t1_lag = t1_max < max_cutoff
    t2_lag = t2_max < max_cutoff
    feed_status["table1_flow_chip"] = {"status": ("LAG" if t1_lag else "OK"), "max_date": t1_max, "critical": t1_lag}
    feed_status["table2_reflexivity"] = {"status": ("LAG" if t2_lag else "OK"), "max_date": t2_max, "critical": t2_lag}

    # Universe codes from Table 1 in window (SH10/SZ10/20cm) using minimal 3-column scan
    sf_meta_tbl = pq.read_table(
        STOCK_PQ, columns=["date", "code6", "mkt"],
        filters=[("date", ">=", str(cal[0])), ("date", "<=", max_cutoff)],
    )
    sf_meta_df = sf_meta_tbl.to_pandas()
    del sf_meta_tbl
    sf_meta_df = sf_meta_df[sf_meta_df["mkt"].isin(["SH10", "SZ10", "20cm"])]
    codes = np.array(sorted(sf_meta_df["code6"].astype(str).str.zfill(6).unique().tolist()), dtype="<U6")
    del sf_meta_df
    gc.collect()
    sf_cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "close", "ret", "intraday_ret",
        "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high", "dist_ma20", "dist_ma60",
        "amt_yi", "turn_pct", "turn_20d_mean", "amt_20d_mean", "lock_top10_pct",
        "real_free_mcap_yi", "float_mv_yi", "is_zt", "is_yizi", "streak", "zt_cnt_20d",
        "seal_ratio", "first_seal_hhmm", "reopen_cnt", "lhb_inst_net_yi", "lhb_lasa_buy_pct",
        "reg_risk_10d", "halt_10d", "zdjk_active", "reg_letter_10d", "fund_cnt",
    ]
    N = len(codes)
    c2j = {str(c): j for j, c in enumerate(codes)}
    tickers = np.array([f"{c}.{'SH' if c.startswith(('6', '9')) else 'SZ'}" for c in codes], dtype="<U9")
    t2j = {str(tk): j for j, tk in enumerate(tickers)}
    board_id = np.array([3 if c.startswith(("688", "689")) else (2 if c.startswith(("300", "301")) else 1) for c in codes], dtype=np.int8)

    pre_ac = np.full(N, np.nan, dtype=np.float32)
    pre_dt = np.full(N, "", dtype=object)
    ht = np.zeros((T, N), dtype=bool)
    ao = np.full((T, N), np.nan, dtype=np.float32)
    ah = np.full((T, N), np.nan, dtype=np.float32)
    al = np.full((T, N), np.nan, dtype=np.float32)
    ac_ff = np.full((T, N), np.nan, dtype=np.float32)
    amt_yi = np.zeros((T, N), dtype=np.float32)
    qfq = np.ones((T, N), dtype=np.float32)
    eq_hl = np.zeros((T, N), dtype=bool)
    cl_raw = np.full((T, N), np.nan, dtype=np.float32)

    pre_lo = pd.Timestamp(str(cal[0])) - pd.Timedelta(days=45)
    t_hi = pd.Timestamp(max_cutoff)
    ad_cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "qfq_factor"]
    for pq_p, is_dl in ((A_DAILY_PQ, False), (A_DELIST_PQ, True)):
        if not pq_p.exists():
            continue
        pf_pq = pq.ParquetFile(pq_p)
        for batch in pf_pq.iter_batches(batch_size=300_000, columns=ad_cols):
            b = batch.to_pandas()
            b = b[(b["date"] >= pre_lo) & (b["date"] <= t_hi)]
            if b.empty:
                continue
            jj = b["ticker"].astype(str).map(t2j).fillna(-1).to_numpy(np.int32)
            m_tk = jj >= 0
            if not m_tk.any():
                continue
            b = b.loc[m_tk]; jj = jj[m_tk]
            ds = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d").to_numpy()
            m_pre = ds < str(cal[0])
            if m_pre.any():
                ac_p = b["adj_close"].to_numpy(np.float32)[m_pre]
                cl_p = b["close"].to_numpy(np.float32)[m_pre]
                ac_u_p = np.where(np.isfinite(ac_p) & (ac_p > 0), ac_p, cl_p)
                for d_v, j_v, a_v in zip(ds[m_pre], jj[m_pre], ac_u_p):
                    if np.isfinite(a_v) and a_v > 0 and d_v > pre_dt[j_v]:
                        pre_dt[j_v] = d_v
                        pre_ac[j_v] = a_v
            ti = pd.Series(ds).map(d2i).fillna(-1).to_numpy(np.int32)
            ok = ti >= 0
            if not ok.any():
                continue
            ti, jj = ti[ok], jj[ok]
            b = b.loc[ok]
            if is_dl:
                unseen = np.isnan(cl_raw[ti, jj])
                if not unseen.any():
                    continue
                ti, jj = ti[unseen], jj[unseen]
                b = b.loc[unseen]
            cl_v = b["close"].to_numpy(np.float32); op_v = b["open"].to_numpy(np.float32)
            hi_v = b["high"].to_numpy(np.float32); lo_v = b["low"].to_numpy(np.float32)
            vl_v = b["volume"].to_numpy(np.float32); ac_v = b["adj_close"].to_numpy(np.float32)
            qf_v = b["qfq_factor"].to_numpy(np.float32); am_v = b["amount"].to_numpy(np.float32)
            ok_p = np.isfinite(cl_v) & (cl_v > 0) & np.isfinite(op_v) & (op_v > 0) & np.isfinite(vl_v) & (vl_v > 0)
            ac_u = np.where(np.isfinite(ac_v) & (ac_v > 0), ac_v, cl_v).astype(np.float32)
            qr = np.where(ok_p & (cl_v > 0), ac_u / cl_v, np.nan).astype(np.float32)
            ht[ti[ok_p], jj[ok_p]] = True
            cl_raw[ti, jj] = cl_v
            eq_hl[ti[ok_p], jj[ok_p]] = np.abs(hi_v[ok_p] - lo_v[ok_p]) <= np.maximum(hi_v[ok_p] * 1e-4, 1e-4)
            qfq[ti, jj] = np.where(np.isfinite(qf_v) & (qf_v > 0), qf_v, np.where(qr > 0, 1.0 / qr, 1.0))
            ao[ti[ok_p], jj[ok_p]] = (op_v[ok_p] * qr[ok_p]).astype(np.float32)
            ah[ti[ok_p], jj[ok_p]] = (hi_v[ok_p] * qr[ok_p]).astype(np.float32)
            al[ti[ok_p], jj[ok_p]] = (lo_v[ok_p] * qr[ok_p]).astype(np.float32)
            ac_ff[ti[ok_p], jj[ok_p]] = ac_u[ok_p]
            amt_yi[ti[ok_p], jj[ok_p]] = np.nan_to_num(am_v[ok_p], 0.0) / 1e8
            del b
        del pf_pq
        gc.collect()

    for t in range(T):
        prev_row = pre_ac if t == 0 else ac_ff[t - 1]
        m_na = np.isnan(ac_ff[t]) & np.isfinite(prev_row)
        if m_na.any():
            ac_ff[t, m_na] = prev_row[m_na]
    pac = np.vstack([pre_ac[None, :], ac_ff[:-1]]).astype(np.float32)
    c300_c, c300_meta = _load_c300_series(cal, allow_live_fetch=allow_live_fetch)

    # Populate Table 1 matrices on (T, N)
    ret = np.zeros((T, N), dtype=np.float32)
    intra_ret = np.zeros((T, N), dtype=np.float32)
    r20 = np.zeros((T, N), dtype=np.float32)
    r60 = np.zeros((T, N), dtype=np.float32)
    dd20 = np.zeros((T, N), dtype=np.float32)
    dma20 = np.full((T, N), -1.0, dtype=np.float32)
    dma60 = np.full((T, N), -1.0, dtype=np.float32)
    turn_pct = np.zeros((T, N), dtype=np.float32)
    turn_20m = np.zeros((T, N), dtype=np.float32)
    amt20_yi = np.full((T, N), 0.05, dtype=np.float32)
    lock_pct = np.zeros((T, N), dtype=np.float32)
    rfmv_yi = np.full((T, N), 10.0, dtype=np.float32)
    rfm_l50_yi = np.full((T, N), 50.0, dtype=np.float32)
    lhb_inst = np.zeros((T, N), dtype=np.float32)
    lhb_lasa = np.zeros((T, N), dtype=np.float32)
    listed_d = np.zeros((T, N), dtype=np.int32)
    zt_cnt_20d = np.zeros((T, N), dtype=np.int16)
    reg_risk = np.zeros((T, N), dtype=np.int16)
    is_st = np.zeros((T, N), dtype=bool)
    is_zt_t1 = np.zeros((T, N), dtype=bool)
    is_yz_t1 = np.zeros((T, N), dtype=bool)
    streak = np.zeros((T, N), dtype=np.float32)
    seal_ratio = np.zeros((T, N), dtype=np.float32)
    first_seal_hhmm = np.full((T, N), 1500.0, dtype=np.float32)
    reopen_cnt = np.zeros((T, N), dtype=np.float32)
    clean_base = np.zeros((T, N), dtype=bool)
    names_last = np.full(N, "", dtype=object)

    _T1_DENSE_COLS = ("ret", "ret_20d", "dd_from_20d_high", "dist_ma20", "turn_pct", "amt_20d_mean")
    _T1_LHB_COLS = ("lhb_inst_net_yi", "lhb_lasa_buy_pct")
    t1_row_cnt = np.zeros(T, dtype=np.int32)
    t1_row60_cnt = np.zeros(T, dtype=np.int32)
    t1_null_cnt = {c: np.zeros(T, dtype=np.int32) for c in (*_T1_DENSE_COLS, "dist_ma60")}
    t1_lhb_nonnull = {c: np.zeros(T, dtype=np.int32) for c in _T1_LHB_COLS}

    col_d_idx = pf_t1.schema_arrow.get_field_index("date")
    rg_keep = []
    for rgi in range(pf_t1.num_row_groups):
        st_rg = pf_t1.metadata.row_group(rgi).column(col_d_idx).statistics
        if st_rg is not None and st_rg.has_min_max:
            if str(st_rg.max) < str(cal[0]) or str(st_rg.min) > max_cutoff:
                continue
        rg_keep.append(rgi)

    for rgi in rg_keep:
        sf_df = pf_t1.read_row_group(rgi, columns=sf_cols).to_pandas()
        sf_df = sf_df[sf_df["mkt"].isin(["SH10", "SZ10", "20cm"])]
        if sf_df.empty:
            continue
        ti_sf = sf_df["date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
        jj_sf = sf_df["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
        ok_sf = (ti_sf >= 0) & (jj_sf >= 0)
        if not ok_sf.any():
            continue
        sf_df = sf_df.loc[ok_sf]; ti_sf = ti_sf[ok_sf]; jj_sf = jj_sf[ok_sf]

        ld_v = sf_df["listed_days"].fillna(0).to_numpy(np.int32)
        is_st_v = sf_df["is_st"].fillna(True).to_numpy(bool)
        halt_v = sf_df["halt_10d"].fillna(1).to_numpy(np.int32)
        m_el20 = (~is_st_v) & (ld_v >= 20) & (halt_v == 0)
        m_el60 = (~is_st_v) & (ld_v >= 60) & (halt_v == 0)
        if m_el20.any():
            ti_20 = ti_sf[m_el20]
            np.add.at(t1_row_cnt, ti_20, 1)
            for _ck in _T1_DENSE_COLS:
                _cv = sf_df[_ck].to_numpy(np.float32)[m_el20]
                _na = ~np.isfinite(_cv)
                if _na.any():
                    np.add.at(t1_null_cnt[_ck], ti_20[_na], 1)
            for _lk in _T1_LHB_COLS:
                _lv = sf_df[_lk].to_numpy(np.float32)[m_el20]
                _ok_l = np.isfinite(_lv)
                if _ok_l.any():
                    np.add.at(t1_lhb_nonnull[_lk], ti_20[_ok_l], 1)
        if m_el60.any():
            ti_60 = ti_sf[m_el60]
            np.add.at(t1_row60_cnt, ti_60, 1)
            _d60v = sf_df["dist_ma60"].to_numpy(np.float32)[m_el60]
            _na60 = ~np.isfinite(_d60v)
            if _na60.any():
                np.add.at(t1_null_cnt["dist_ma60"], ti_60[_na60], 1)

        ret[ti_sf, jj_sf] = np.nan_to_num(sf_df["ret"].to_numpy(np.float32), nan=0.0)
        intra_ret[ti_sf, jj_sf] = np.nan_to_num(sf_df["intraday_ret"].to_numpy(np.float32), nan=0.0)
        r20[ti_sf, jj_sf] = np.nan_to_num(sf_df["ret_20d"].to_numpy(np.float32), nan=0.0)
        r60[ti_sf, jj_sf] = np.nan_to_num(sf_df["ret_60d"].to_numpy(np.float32), nan=0.0)
        dd20[ti_sf, jj_sf] = np.nan_to_num(sf_df["dd_from_20d_high"].to_numpy(np.float32), nan=0.0)
        dma20[ti_sf, jj_sf] = np.nan_to_num(sf_df["dist_ma20"].to_numpy(np.float32), nan=-1.0)
        dma60[ti_sf, jj_sf] = np.nan_to_num(sf_df["dist_ma60"].to_numpy(np.float32), nan=-1.0)
        turn_pct[ti_sf, jj_sf] = np.nan_to_num(sf_df["turn_pct"].to_numpy(np.float32), nan=0.0)
        turn_20m[ti_sf, jj_sf] = np.nan_to_num(sf_df["turn_20d_mean"].to_numpy(np.float32), nan=0.0)
        amt20_yi[ti_sf, jj_sf] = np.maximum(np.nan_to_num(sf_df["amt_20d_mean"].to_numpy(np.float32), nan=0.05), 0.05)
        lock_pct[ti_sf, jj_sf] = np.clip(np.nan_to_num(sf_df["lock_top10_pct"].to_numpy(np.float32), nan=0.0), 0.0, 92.0)
        rf = sf_df["real_free_mcap_yi"].to_numpy(np.float32); fm = sf_df["float_mv_yi"].to_numpy(np.float32)
        rfmv_yi[ti_sf, jj_sf] = np.maximum(np.nan_to_num(np.where(np.isfinite(rf) & (rf > 0), rf, fm), nan=10.0), 5.0)
        rfm_l50_yi[ti_sf, jj_sf] = np.where(np.isfinite(rf) & (rf >= 1.0), rf, np.where(np.isfinite(fm) & (fm >= 1.0), fm, 50.0)).astype(np.float32)
        lhb_inst[ti_sf, jj_sf] = np.nan_to_num(sf_df["lhb_inst_net_yi"].to_numpy(np.float32), nan=0.0)
        lhb_lasa[ti_sf, jj_sf] = np.nan_to_num(sf_df["lhb_lasa_buy_pct"].to_numpy(np.float32), nan=0.0)
        listed_d[ti_sf, jj_sf] = ld_v
        zt_cnt_20d[ti_sf, jj_sf] = np.nan_to_num(sf_df["zt_cnt_20d"].to_numpy(np.float32), nan=0.0).astype(np.int16)
        reg_risk[ti_sf, jj_sf] = sf_df["reg_risk_10d"].fillna(1).to_numpy(np.int16)
        is_st[ti_sf, jj_sf] = is_st_v
        is_zt_t1[ti_sf, jj_sf] = sf_df["is_zt"].fillna(False).to_numpy(bool)
        is_yz_t1[ti_sf, jj_sf] = sf_df["is_yizi"].fillna(False).to_numpy(bool)
        streak[ti_sf, jj_sf] = sf_df["streak"].fillna(0).to_numpy(np.float32)
        seal_ratio[ti_sf, jj_sf] = np.nan_to_num(sf_df["seal_ratio"].to_numpy(np.float32), nan=0.0)
        first_seal_hhmm[ti_sf, jj_sf] = np.nan_to_num(sf_df["first_seal_hhmm"].to_numpy(np.float32), nan=1500.0)
        reopen_cnt[ti_sf, jj_sf] = np.nan_to_num(sf_df["reopen_cnt"].to_numpy(np.float32), nan=0.0)
        clean_base[ti_sf, jj_sf] = (
            (~is_st_v) & (ld_v >= 20) & (sf_df["close"].fillna(0.0).to_numpy(np.float32) >= 1.5)
            & (sf_df["halt_10d"].fillna(1).to_numpy(np.int32) == 0)
            & (~sf_df["zdjk_active"].fillna(True).to_numpy(bool))
            & (sf_df["reg_letter_10d"].fillna(1).to_numpy(np.int32) == 0)
        )
        for j_v, nm_v in zip(jj_sf, sf_df["name"].fillna("").astype(str).to_numpy()):
            if nm_v:
                names_last[j_v] = nm_v
        del sf_df, ti_sf, jj_sf, ok_sf
    del pf_t1
    gc.collect()

    is_20_mat = (board_id[None, :] == 3) | (board_id[None, :] == 2)
    st_lim_e = np.where((~is_20_mat) & (cal[:, None] < "2026-07-06"), 0.05, np.where(is_20_mat, 0.20, 0.10))
    lim_e = np.where(is_st, st_lim_e, np.where(is_20_mat, 0.20, 0.10)).astype(np.float32)
    ref_pc = (pac * qfq).astype(np.float32)
    zt_px_c = _round2(ref_pc * (1.0 + lim_e)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(ht & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float32)
    is_zt_px = ht & np.isfinite(zt_px_c) & (cl_raw >= zt_px_c - 0.005)
    one_zt_px = ht & eq_hl & is_zt_px
    is_zt_open = ht & np.isfinite(zt_px_c) & (op_ret >= lim_e - 0.0025)
    buyable_open = ht & (~is_st) & (~one_zt_px) & (~is_zt_open) & np.isfinite(ao) & (ao > 0)
    is_zt = np.where(np.isfinite(zt_px_c), is_zt_px, is_zt_t1)
    is_yizi = np.where(np.isfinite(zt_px_c), one_zt_px, is_yz_t1)
    del is_20_mat, st_lim_e, lim_e, ref_pc, zt_px_c, op_ret, is_zt_px, one_zt_px, is_zt_open, eq_hl, qfq, is_zt_t1, is_yz_t1

    # Causal RegDual (step1b_probe_rot_clean.build_causal_indices + w10_common_scorers)
    b20 = board_id >= 2
    c20_r1 = np.zeros(T, dtype=np.float64)
    for t in range(T):
        ok_m = ht[t] & (~is_st[t]) & (pac[t] > 0) & np.isfinite(pac[t]) & np.isfinite(ac_ff[t]) & b20
        if ok_m.any():
            c20_r1[t] = float(np.mean(np.clip(ac_ff[t, ok_m] / pac[t, ok_m] - 1.0, -0.22, 0.22)))
    idx20 = np.cumprod(1.0 + c20_r1)
    reg_dual = _hyst(_gt_ma(c300_c, 60) | _gt_ma(idx20, 60), 3, 3) & (
        _gt_ma(c300_c, 10) | _gt_ma(idx20, 10)
        | (pd.Series(c300_c).pct_change(5).fillna(0).to_numpy() > 0)
        | (pd.Series(idx20).pct_change(5).fillna(0).to_numpy() > 0)
    )

    # Load Table 2 strictly <= max_cutoff (ZERO fwd_*)
    mr = pd.read_parquet(MAINLINE_PQ, columns=mr_cols, filters=[("trade_date", "<=", max_cutoff)])
    assert FORBIDDEN_FWD_COLS.isdisjoint(set(mr.columns))
    sw2_list = sorted(mr[mr["theme_layer"] == "SW2"]["theme_name"].astype(str).unique().tolist())

    # ZT Micro Tape lookup for KPL & domain tags
    zt_db_rows = pd.DataFrame()
    zt_max_dt = ""
    if ZT_DB.exists():
        zt_scan_start = full_cal[max(0, win_start_idx - 125)] if win_start_idx > 0 else "2020-07-01"
        con_zt = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
        z_mx = con_zt.execute("SELECT MAX(trade_date) FROM zt_micro_tape WHERE trade_date <= ?", (max_cutoff,)).fetchone()
        zt_max_dt = str(z_mx[0] or "")[:10] if z_mx else ""
        zt_db_rows = pd.read_sql_query(
            "SELECT trade_date, sec_code, first_seal_time, seal_amount, plate_name, reason_desc FROM zt_micro_tape WHERE trade_date >= ? AND trade_date <= ?",
            con_zt, params=(zt_scan_start, max_cutoff),
        )
        con_zt.close()
        zt_db_rows["code6"] = zt_db_rows["sec_code"].astype(str).str[:6].str.zfill(6)
        zt_db_rows = zt_db_rows.drop_duplicates(["trade_date", "code6"], keep="last")
    zt_map = {(str(r.trade_date)[:10], r.code6): r for r in zt_db_rows.itertuples(index=False)} if not zt_db_rows.empty else {}

    mkt_amt = np.maximum(np.where(ht & (~is_st), amt_yi, 0.0).sum(axis=1, dtype=np.float64), 100.0).astype(np.float32)
    zt_ti_a, zt_jj_a = np.nonzero(ht & (~is_st) & is_zt)
    zt_lk: dict[tuple[str, str], tuple] = {}
    for t_v, j_v in zip(zt_ti_a, zt_jj_a):
        ds, c6 = str(cal[t_v]), str(codes[j_v])
        zr = zt_map.get((ds, c6))
        yz_v = int(is_yizi[t_v, j_v])
        s_sec = 0.0 if yz_v else _parse_seal_sec(zr.first_seal_time if zr else None, float(first_seal_hhmm[t_v, j_v]))
        am_v = float(amt_yi[t_v, j_v])
        rf_v = float(rfmv_yi[t_v, j_v])
        s_amt_yi = (float(zr.seal_amount) / 1e8) if (zr and pd.notna(zr.seal_amount) and zr.seal_amount > 0) else (float(seal_ratio[t_v, j_v]) * am_v)
        s_fmv_pct = float(s_amt_yi / max(rf_v, 1.0) * 100.0)
        abps_v = float(am_v / mkt_amt[t_v] * 1e4)
        zt_lk[(ds, c6)] = (s_sec, int(max(1, streak[t_v, j_v])), yz_v, int(board_id[j_v] >= 2), s_fmv_pct, abps_v)
    del zt_map, zt_ti_a, zt_jj_a, seal_ratio, first_seal_hhmm, reopen_cnt, rfmv_yi

    target_keys = {(ds, str(c)) for ds in target_list for c in codes}
    stock_sw2, sub_mask, kpl_best_plate, zt_plates_map, kpl_max_dt = _build_pit_themes_and_kpl(
        full_cal, win_start_idx, cal, codes, c2j, sw2_list, zt_lk, target_keys, zt_db_rows, max_cutoff,
    )
    del zt_db_rows, zt_lk, target_keys

    K2 = len(sw2_list)
    ew_r1 = np.zeros(T, dtype=np.float32)
    mkt_zt20_cnt = np.zeros(T, dtype=np.float32)
    sw2_r1 = np.zeros((T, K2), dtype=np.float32)
    sw2_n = np.zeros((T, K2), dtype=np.int16)
    for t in range(T):
        js = np.flatnonzero(ht[t] & (~is_st[t]))
        if not len(js):
            continue
        rt = ret[t, js]
        ew_r1[t] = float(np.mean(rt))
        mkt_zt20_cnt[t] = float((is_zt[t, js] & b20[js]).sum())
        s2 = stock_sw2[t, js]; vs = (s2 >= 0) & (s2 < K2)
        if vs.any():
            sv = s2[vs]; cnt = np.bincount(sv, minlength=K2)
            sw2_n[t] = cnt
            sw2_r1[t] = np.where(cnt > 0, np.bincount(sv, weights=rt[vs], minlength=K2) / np.maximum(cnt, 1), 0.0)

    ew_idx = np.cumprod(1.0 + ew_r1.astype(np.float64))
    ew_r5 = pd.Series(ew_idx).pct_change(5).fillna(0.0).to_numpy(np.float32)
    ew_dd20 = (ew_idx / pd.Series(ew_idx).rolling(20, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)
    c3_dd60 = (c300_c / pd.Series(c300_c).rolling(60, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)
    c3_dd120 = (c300_c / pd.Series(c300_c).rolling(120, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)

    sw2_r5 = pd.DataFrame(1.0 + sw2_r1).rolling(5, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    sw2_r20 = pd.DataFrame(1.0 + sw2_r1).rolling(20, min_periods=1).apply(np.prod, raw=True).to_numpy(np.float32) - 1.0
    sw2_idx = np.cumprod(1.0 + sw2_r1.astype(np.float64), axis=0)
    sw2_dd120 = (sw2_idx / pd.DataFrame(sw2_idx).rolling(120, min_periods=1).max().to_numpy() - 1.0).astype(np.float32)
    sw2_to_k = {str(s): i for i, s in enumerate(sw2_list)}
    unk_id = sw2_to_k.get("未知", -1)
    sw2_pct_r20 = np.full((T, K2), 0.5, dtype=np.float32)
    for t in range(T):
        ok_k = np.flatnonzero((sw2_n[t] >= 5) & (np.arange(K2) != unk_id))
        if len(ok_k) >= 5:
            sw2_pct_r20[t, ok_k] = pd.Series(sw2_r20[t, ok_k]).rank(pct=True).to_numpy(np.float32)

    # Table 2 SW2 & SUB_THEME mats on window cal
    sub_to_k = {s: i for i, s in enumerate(SUB_THEME_IDS)}
    K_sub = len(SUB_THEME_IDS)
    sw2_t4 = np.full((T, K2), 50.0, dtype=np.float32)
    sw2_t4_zero = np.zeros((T, K2), dtype=np.float32)
    sw2_t2_zero = np.zeros((T, K2), dtype=np.float32)
    sw2_sp2 = np.zeros((T, K2), dtype=np.float32)
    sw2_ext = np.zeros((T, K2), dtype=np.float32)
    sw2_brk = np.zeros((T, K2), dtype=np.float32)
    mr_sw2 = mr[mr["theme_layer"] == "SW2"]
    ti_m = mr_sw2["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    ki_m = mr_sw2["theme_name"].astype(str).map(sw2_to_k).fillna(-1).to_numpy(np.int32)
    ok_m = (ti_m >= 0) & (ki_m >= 0)
    t2_row_cnt = np.zeros(T, dtype=np.int32)
    t2_null_cnt = {c: np.zeros(T, dtype=np.int32) for c in ("score_track4_reflex", "F_up_dn_spread_ratio_2d", "ext_zt_amt_share", "F_spiral_break_alert")}
    if ok_m.any():
        np.add.at(t2_row_cnt, ti_m[ok_m], 1)
        for _t2c in t2_null_cnt:
            _t2v = mr_sw2[_t2c].to_numpy(np.float32)[ok_m]
            _t2na = ~np.isfinite(_t2v)
            if _t2na.any():
                np.add.at(t2_null_cnt[_t2c], ti_m[ok_m][_t2na], 1)
    for src, dst, dv in [
        ("score_track4_reflex", sw2_t4, 50.0), ("score_track4_reflex", sw2_t4_zero, 0.0),
        ("score_track2_money", sw2_t2_zero, 0.0), ("F_up_dn_spread_ratio_2d", sw2_sp2, 0.0),
        ("ext_zt_amt_share", sw2_ext, 0.0), ("F_spiral_break_alert", sw2_brk, 0.0),
    ]:
        dst[ti_m[ok_m], ki_m[ok_m]] = np.nan_to_num(mr_sw2[src].to_numpy(np.float32), nan=dv)[ok_m]

    sub_t2 = np.full((T, K_sub), 50.0, dtype=np.float32)
    sub_t4 = np.full((T, K_sub), 50.0, dtype=np.float32)
    sub_t4_zero = np.zeros((T, K_sub), dtype=np.float32)
    sub_nc = np.zeros((T, K_sub), dtype=np.float32)
    sub_sp2 = np.zeros((T, K_sub), dtype=np.float32)
    sub_ext = np.zeros((T, K_sub), dtype=np.float32)
    sub_brk = np.zeros((T, K_sub), dtype=bool)
    mr_sub = mr[mr["theme_layer"] == "SUB_THEME"]
    ti_s = mr_sub["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    ki_s = mr_sub["theme_id"].astype(str).map(sub_to_k).fillna(-1).to_numpy(np.int32)
    ok_s = (ti_s >= 0) & (ki_s >= 0)
    sub_t2[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_sub["score_track2_money"].to_numpy(np.float32), nan=50.0)[ok_s]
    sub_t4[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_sub["score_track4_reflex"].to_numpy(np.float32), nan=50.0)[ok_s]
    sub_t4_zero[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_sub["score_track4_reflex"].to_numpy(np.float32), nan=0.0)[ok_s]
    sub_nc[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_sub["n_const"].to_numpy(np.float32), nan=0.0)[ok_s]
    sub_sp2[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_sub["F_up_dn_spread_ratio_2d"].to_numpy(np.float32), nan=0.0)[ok_s]
    sub_ext[ti_s[ok_s], ki_s[ok_s]] = np.nan_to_num(mr_sub["ext_zt_amt_share"].to_numpy(np.float32), nan=0.0)[ok_s]
    sub_brk[ti_s[ok_s], ki_s[ok_s]] = (np.nan_to_num(mr_sub["F_spiral_break_alert"].to_numpy(np.float32), nan=0.0)[ok_s] > 0.5)
    del mr, mr_sw2, mr_sub

    pol_ctx = _load_strict_policy_ctx(cal, max_cutoff)
    us_ctx = _load_us_chain_ctx(cal, max_cutoff)
    fc_pit, fc_yoy_log, fund_av = _load_fund_yoy_pit(cal, c2j, max_cutoff)

    pol_err = str(pol_ctx.get("err") or "")
    pol_crit = bool(pol_err) or (int(pol_ctx.get("n_events", 0)) == 0)
    us_max_dt = str(us_ctx.get("max_us_date") or "")
    us_lag_d = int((pd.Timestamp(max_cutoff) - pd.Timestamp(us_max_dt)).days) if us_max_dt else 9999
    us_crit = bool((not us_max_dt) or (us_lag_d > 5))
    c3_last = round(float(c300_c[-1]), 2) if (len(c300_c) and np.isfinite(c300_c[-1])) else None
    feed_status["fund_holdings"] = {"status": "OK_PIT" if fund_av else "ERR_EMPTY", "max_avail_date": fund_av, "critical": bool(not fund_av)}
    feed_status["policy_events"] = {
        "status": "ERR_LIVE_EVENTS" if pol_err else ("OK" if pol_ctx["n_events"] > 0 else "WARN_EMPTY"),
        "max_event_date": pol_ctx["max_event_date"], "n_events": pol_ctx["n_events"],
        "err": pol_err, "critical": pol_crit,
    }
    feed_status["us_chains"] = {
        "status": "ERR_EMPTY" if not us_max_dt else ("WARN_STALE" if us_lag_d > 5 else "OK"),
        "max_us_date": us_max_dt, "lag_days": us_lag_d, "critical": us_crit,
    }
    kpl_lag_d = int((pd.Timestamp(max_cutoff) - pd.Timestamp(kpl_max_dt)).days) if kpl_max_dt else 9999
    zt_lag_d = int((pd.Timestamp(max_cutoff) - pd.Timestamp(zt_max_dt)).days) if zt_max_dt else 9999
    kpl_missing = (not KPL_JSONL.exists()) or (not kpl_max_dt) or (not ZT_DB.exists()) or (not zt_max_dt)
    kpl_stale = (kpl_lag_d > 5) or (zt_lag_d > 5)
    kpl_crit = bool(kpl_missing or kpl_stale)
    feed_status["kpl_zt_theme"] = {
        "status": ("ERR_MISSING" if kpl_missing else ("ERR_STALE" if kpl_stale else "OK")),
        "kpl_max": kpl_max_dt, "zt_max": zt_max_dt,
        "kpl_lag_days": kpl_lag_d, "zt_lag_days": zt_lag_d, "critical": kpl_crit,
    }
    feed_status["broad_indices"] = {
        "status": "ERR_STALE_C300" if c300_meta["critical"] else "OK",
        "max_date": c300_meta["max_date"] or str(cal[-1]),
        "csi300_last": c3_last,
        "err": c300_meta["err"],
        "critical": bool(c300_meta["critical"]),
    }

    t1_raw_null_by_t = {
        c: np.where(t1_row_cnt > 0, t1_null_cnt[c] / np.maximum(t1_row_cnt, 1), 1.0).astype(np.float32)
        for c in _T1_DENSE_COLS
    }
    t1_raw_null_by_t["dist_ma60"] = np.where(t1_row60_cnt > 0, t1_null_cnt["dist_ma60"] / np.maximum(t1_row60_cnt, 1), 1.0).astype(np.float32)
    t2_raw_null_by_t = {
        c: np.where(t2_row_cnt > 0, t2_null_cnt[c] / np.maximum(t2_row_cnt, 1), 1.0).astype(np.float32)
        for c in t2_null_cnt
    }
    gc.collect()
    return {
        "as_of": max_cutoff, "allow_live_fetch": bool(allow_live_fetch), "cal": cal, "T": T, "N": N, "d2i": d2i, "c2j": c2j, "t2j": t2j,
        "codes": codes, "tickers": tickers, "board_id": board_id, "names_last": names_last,
        "ao": ao, "ah": ah, "al": al, "ac_ff": ac_ff, "pac": pac, "cl_raw": cl_raw,
        "amt_yi": amt_yi, "ht": ht, "is_st": is_st, "is_zt": is_zt, "is_yizi": is_yizi,
        "buyable_open": buyable_open, "c300_c": c300_c, "reg_dual": reg_dual,
        "ret": ret, "intra_ret": intra_ret, "r20": r20, "r60": r60, "dd20": dd20,
        "dma20": dma20, "dma60": dma60, "turn_pct": turn_pct, "turn_20m": turn_20m,
        "amt20_yi": amt20_yi, "lock_pct": lock_pct, "rfm_l50_yi": rfm_l50_yi, "lhb_inst": lhb_inst, "lhb_lasa": lhb_lasa,
        "listed_d": listed_d, "zt_cnt_20d": zt_cnt_20d, "reg_risk": reg_risk, "clean_base": clean_base,
        "mkt_amt": mkt_amt, "ew_r5": ew_r5, "ew_dd20": ew_dd20, "c3_dd60": c3_dd60, "c3_dd120": c3_dd120,
        "mkt_zt20_cnt": mkt_zt20_cnt, "fc_pit": fc_pit, "fc_yoy_log": fc_yoy_log,
        "stock_sw2": stock_sw2, "sw2_list": np.array(sw2_list, dtype=object), "unk_id": unk_id,
        "sw2_r5": sw2_r5, "sw2_r20": sw2_r20, "sw2_dd120": sw2_dd120, "sw2_pct_r20": sw2_pct_r20,
        "sw2_t4": sw2_t4, "sw2_t4_zero": sw2_t4_zero, "sw2_t2_zero": sw2_t2_zero,
        "sw2_sp2": sw2_sp2, "sw2_ext": sw2_ext, "sw2_brk": sw2_brk,
        "sub_mask": sub_mask, "sub_t2": sub_t2, "sub_t4": sub_t4, "sub_t4_zero": sub_t4_zero, "sub_nc": sub_nc,
        "sub_sp2": sub_sp2, "sub_ext": sub_ext, "sub_brk": sub_brk,
        "pol_ctx": pol_ctx, "us_ctx": us_ctx,
        "kpl_best_plate": kpl_best_plate, "zt_plates_map": zt_plates_map,
        "t1_raw_null_by_t": t1_raw_null_by_t, "t1_row_cnt_by_t": t1_row_cnt,
        "t1_lhb_nonnull_by_t": t1_lhb_nonnull, "t2_raw_null_by_t": t2_raw_null_by_t,
        "feed_status": feed_status,
    }


def score_l41_date(
    env: dict[str, Any],
    target_date: str,
    apply_t1_open_filter: bool = False,
    notice_cutoff_ts: str | None = None,
) -> dict[str, Any]:
    d2i = env["d2i"]
    if target_date not in d2i:
        raise KeyError(f"target_date={target_date} not in calendar [{env['cal'][0]}..{env['cal'][-1]}]")
    t = int(d2i[target_date])
    cal, codes, tickers, board_id = env["cal"], env["codes"], env["tickers"], env["board_id"]
    T, N = int(env["T"]), int(env["N"])
    ht, is_st = env["ht"], env["is_st"]

    amt_t_vec = env["amt_yi"][t]
    mkt_a = float(env["mkt_amt"][t])
    abps_t = (amt_t_vec / max(mkt_a, 100.0)) * 1e4
    amt_ratio_t = amt_t_vec / np.maximum(env["amt20_yi"][t], 0.05)

    # Candidate universe on t (POL/US/SG/PB/ROT all require abps >= 2.0 and clean_base & ht & ~is_st)
    base_mask = env["clean_base"][t] & ht[t] & (~is_st[t]) & (abps_t >= 1.5)
    cand_jj = np.flatnonzero(base_mask).astype(np.int32)
    M = len(cand_jj)
    if M == 0:
        return {"as_of": target_date, "n_eligible": 0, "n_passed": 0, "n_code6_ties": 0, "candidates": [], "passed": [], "reg_dual": bool(env["reg_dual"][t])}

    cand_c6 = codes[cand_jj]
    cand_ti = np.full(M, t, dtype=np.int32)
    cand_sw2_i = env["stock_sw2"][t, cand_jj]
    sw2_list = env["sw2_list"]
    K2 = len(sw2_list)
    has_sw2 = (cand_sw2_i >= 0) & (cand_sw2_i < K2)
    sw2_safe = np.maximum(cand_sw2_i, 0)
    cand_sw2_str = np.where(has_sw2, sw2_list[sw2_safe], "未知")

    # in_w8 channel masks
    pol_ctx = env["pol_ctx"]; us_ctx = env["us_ctx"]
    sw2_has_dom_pol = np.zeros(K2, dtype=bool)
    for dom, sw_tup in POL_SW2_MAP.items():
        if float(pol_ctx["dom_5d"][dom][t]) > 0.0:
            for ki, s in enumerate(sw2_list):
                if str(s) in sw_tup:
                    sw2_has_dom_pol[ki] = True
    pol_macro_day = (float(pol_ctx["rescue_5d"][t]) >= 1.5) or (float(pol_ctx["top_auth_5d"][t]) >= 1.5)
    sw2_us_cid = np.array([map_sw2_to_us_cid(str(s)) for s in sw2_list], dtype=np.int8)

    ret_t = env["ret"][t, cand_jj]; intra_t = env["intra_ret"][t, cand_jj]
    r20_t = env["r20"][t, cand_jj]; r60_t = env["r60"][t, cand_jj]
    dma20_t = env["dma20"][t, cand_jj]; dma60_t = env["dma60"][t, cand_jj]
    zt20_t = env["zt_cnt_20d"][t, cand_jj]; is_zt_t = env["is_zt"][t, cand_jj]
    ar_t = amt_ratio_t[cand_jj]

    ch1 = is_zt_t | (ret_t >= 0.05) | (intra_t >= 0.05) | ((ret_t >= 0.03) & (ar_t >= 1.60))
    ch2 = ((r20_t >= 0.22) | (r60_t >= 0.32) | (zt20_t >= 2)) & (dma20_t >= -0.012) & (ar_t >= 0.52) & (ret_t >= -0.05)
    pol_hit_c = np.where(has_sw2, sw2_has_dom_pol[sw2_safe], False) | pol_macro_day
    ucid_init = np.where(has_sw2, sw2_us_cid[sw2_safe], -1)
    us_r20_init = np.where(ucid_init >= 0, us_ctx["r20"][t, np.maximum(ucid_init, 0)], np.nan)
    us_hit_c = (us_r20_init >= 0.04) & ((us_r20_init - r20_t) >= 0.04) & (dma20_t >= -0.015)
    ch3 = (pol_hit_c & (ret_t >= 0.015)) | (us_hit_c & (ret_t >= 0.015))
    in_w8 = (ch1 | ch2 | ch3).astype(np.int8)

    # Intra-SW2 ranks (exact match to _w8_sub1a_mkt_tech.py searchsorted/len)
    ok_t = ht[t] & (~is_st[t])
    s1_m: dict[int, np.ndarray] = {}; s20_m: dict[int, np.ndarray] = {}
    rk1 = np.full(M, 0.5, dtype=np.float32); rk20 = np.full(M, 0.5, dtype=np.float32)
    for ri in range(M):
        sid = int(cand_sw2_i[ri])
        if sid < 0:
            continue
        if sid not in s1_m:
            ms = ok_t & (env["stock_sw2"][t] == sid)
            s1_m[sid] = np.sort(env["ret"][t, ms])
            s20_m[sid] = np.sort(env["r20"][t, ms])
        a1, a20 = s1_m[sid], s20_m[sid]
        jv = int(cand_jj[ri])
        if len(a1) >= 2:
            rk1[ri] = float(np.searchsorted(a1, env["ret"][t, jv], side="right")) / len(a1)
            rk20[ri] = float(np.searchsorted(a20, env["r20"][t, jv], side="right")) / len(a20)

    # Per-stock strictly causal rolling <= t along traded bars
    hr30_v = np.ones(M, dtype=np.float32)
    b180_v = np.full(M, 0.5, dtype=np.float32)
    ppos60_v = np.full(M, 0.5, dtype=np.float32)
    ma20_60_v = np.zeros(M, dtype=np.int8)
    ma_bull_v = np.zeros(M, dtype=np.int8)
    climax_v = np.zeros(M, dtype=np.int8)
    inst10_v = np.zeros(M, dtype=np.float32)
    lasa5_v = np.zeros(M, dtype=np.float32)

    ac_m, ah_m, al_m, ao_m = env["ac_ff"], env["ah"], env["al"], env["ao"]
    amt_m, inst_m, lasa_m, a20_m = env["amt_yi"], env["lhb_inst"], env["lhb_lasa"], env["amt20_yi"]
    for ri, jv in enumerate(cand_jj):
        tr_pos = np.flatnonzero(ht[: t + 1, jv])
        if not len(tr_pos):
            continue
        k = len(tr_pos) - 1
        km1 = max(0, k - 1)
        ac_s = ac_m[tr_pos, jv]; ah_s = ah_m[tr_pos, jv]; al_s = al_m[tr_pos, jv]; ao_s = ao_m[tr_pos, jv]
        am_s = amt_m[tr_pos, jv]
        hi30 = float(np.nanmax(ah_s[max(0, k - 29) : k + 1]))
        lo30 = float(np.nanmin(al_s[max(0, k - 29) : k + 1]))
        hr30_v[ri] = hi30 / max(lo30, 1e-6)
        hi180 = float(np.nanmax(ah_s[max(0, k - 179) : k + 1]))
        b180_v[ri] = float(ac_s[k]) / max(hi180, 1e-6)
        hi60_p = float(np.nanmax(ah_s[max(0, km1 - 59) : km1 + 1]))
        lo60_p = float(np.nanmin(al_s[max(0, km1 - 59) : km1 + 1]))
        ppos60_v[ri] = (float(ac_s[km1]) - lo60_p) / max(hi60_p - lo60_p, 1e-6)
        ma5 = float(np.mean(ac_s[max(0, k - 4) : k + 1]))
        ma10 = float(np.mean(ac_s[max(0, k - 9) : k + 1]))
        ma20 = float(np.mean(ac_s[max(0, k - 19) : k + 1]))
        ma60 = float(np.mean(ac_s[max(0, k - 59) : k + 1]))
        ma20_60_v[ri] = 1 if ma20 > ma60 else 0
        ma_bull_v[ri] = 1 if (ma5 > ma10 > ma20 > ma60) else 0
        amt20_b = float(np.mean(am_s[max(0, k - 19) : k + 1]))
        clv = (float(ac_s[k]) - float(al_s[k])) / max(float(ah_s[k] - al_s[k]), 1e-6) if ah_s[k] > al_s[k] + 1e-6 else 0.5
        climax_v[ri] = 1 if (am_s[k] >= 2.8 * max(amt20_b, 0.05) and clv < 0.35 and ac_s[k] < ao_s[k]) else 0
        inst10_v[ri] = float(np.sum(inst_m[tr_pos[max(0, k - 9) : k + 1], jv])) / max(float(a20_m[tr_pos[k], jv]), 0.05)
        lasa5_v[ri] = float(np.max(lasa_m[tr_pos[max(0, k - 4) : k + 1], jv]))

    # Table 2 SUB_THEME & SW2 overlay
    bits = np.uint64(1) << np.arange(len(SUB_THEME_IDS), dtype=np.uint64)
    mem = (env["sub_mask"][t, cand_jj, None] & bits[None, :]) != 0
    m_big = mem & (env["sub_nc"][t][None, :] >= 5.0)
    mem_eff = np.where(m_big.any(axis=1)[:, None], m_big, mem)
    hs = mem_eff.any(axis=1)
    sc_sub = np.where(mem_eff, env["sub_t4"][t][None, :] + 1e-4 * env["sub_t2"][t][None, :], -1e9)
    bi = np.argmax(sc_sub, axis=1)
    bs_t4 = np.where(hs, env["sub_t4"][t, bi], env["sw2_t4"][t, sw2_safe])
    w_t4 = np.where(has_sw2, env["sw2_t4"][t, sw2_safe], 50.0)
    t2_dual_t4 = np.maximum(bs_t4, w_t4)
    t2_sp2 = np.where(hs, env["sub_sp2"][t, bi], np.where(has_sw2, env["sw2_sp2"][t, sw2_safe], 0.0))
    t2_ext = np.where(hs, env["sub_ext"][t, bi], np.where(has_sw2, env["sw2_ext"][t, sw2_safe], 0.0))
    abk_sub = (mem_eff & env["sub_brk"][t][None, :]).any(axis=1)
    t2_any_brk = np.where(hs, abk_sub, np.where(has_sw2, env["sw2_brk"][t, sw2_safe] > 0.5, False)).astype(np.int8)
    best_sub_arr = np.where(hs, np.array(SUB_THEME_IDS, dtype=object)[bi], cand_sw2_str)

    # Policy & US chain domain alignment
    pol_dom5 = np.zeros(M, dtype=np.float32)
    us_cids = np.full(M, -1, dtype=np.int8)
    kpl_m = env["kpl_best_plate"]; zt_pm = env["zt_plates_map"]
    for ri in range(M):
        c6 = str(cand_c6[ri])
        s2_s = str(cand_sw2_str[ri]); bs_s = str(best_sub_arr[ri])
        extra_txt = f"{kpl_m.get((target_date, c6), '')} {zt_pm.get((target_date, c6), '')}"
        doms = classify_stock_domains(s2_s, bs_s, extra_txt)
        spec_doms = [d for d in doms if d != "BROAD_TECH"]
        if spec_doms:
            pol_dom5[ri] = max(float(pol_ctx["dom_5d"][d][t]) for d in spec_doms)
        us_cids[ri] = map_sw2_to_us_cid(s2_s, bs_s, extra_txt)

    valid_us = us_cids >= 0
    us_cs = np.maximum(us_cids, 0)
    us_r1 = np.where(valid_us, np.nan_to_num(us_ctx["r1"][t, us_cs], nan=0.0), 0.0).astype(np.float32)
    us_r20 = np.where(valid_us, np.nan_to_num(us_ctx["r20"][t, us_cs], nan=0.0), 0.0).astype(np.float32)
    us_r60 = np.where(valid_us, np.nan_to_num(us_ctx["r60"][t, us_cs], nan=0.0), 0.0).astype(np.float32)
    us_ex20 = np.where(valid_us, np.nan_to_num(us_ctx["ex20"][t, us_cs], nan=0.0), 0.0).astype(np.float32)
    us_sc20 = np.where(valid_us, us_r20 - r20_t, 0.0).astype(np.float32)
    us_sc60 = np.where(valid_us, us_r60 - r60_t, 0.0).astype(np.float32)

    pol_res5 = float(pol_ctx["rescue_5d"][t])
    pol_liq5 = float(pol_ctx["liq_5d"][t])
    pol_res10 = float(pol_ctx["rescue_10d"][t])
    pol_top5 = float(pol_ctx["top_auth_5d"][t])
    pol_crk5 = float(pol_ctx["crack_5d"][t])
    pol_mshk = (pol_res5 + 0.5 * pol_liq5 + 0.8 * pol_top5) * max(0.0, -float(env["c3_dd60"][t]))

    if apply_t1_open_filter and (t + 1 < T):
        buyable_t1o = env["buyable_open"][t + 1, cand_jj].astype(np.int8)
    else:
        buyable_t1o = np.ones(M, dtype=np.int8)
    tox_t1, cninfo_max_ts = _eval_tox_90d_t1(cand_ti, cand_c6, cal, target_date, notice_cutoff_ts=notice_cutoff_ts)
    env["feed_status"]["cninfo_notices"] = {"status": "OK", "max_datetime": cninfo_max_ts, "critical": False}

    lock_c = env["lock_pct"][t, cand_jj]
    real_turn_c = env["turn_pct"][t, cand_jj] / np.maximum(0.08, 1.0 - lock_c / 100.0)
    real_turn20_c = env["turn_20m"][t, cand_jj] / np.maximum(0.08, 1.0 - lock_c / 100.0)
    feat_d = {
        "in_w8": in_w8, "buyable_t1o": buyable_t1o, "tox_90d_t1_0925": tox_t1,
        "reg_risk_10d": env["reg_risk"][t, cand_jj], "is_yizi": env["is_yizi"][t, cand_jj],
        "is_zt": is_zt_t, "is_20cm": (board_id[cand_jj] >= 2).astype(np.int8),
        "ret": ret_t, "ret_20d": r20_t, "ret_60d": r60_t,
        "dist_ma20": dma20_t, "dist_ma60": dma60_t, "dd_from_20d_high": env["dd20"][t, cand_jj],
        "ma_bull_align": ma_bull_v, "ma20_gt_ma60": ma20_60_v, "prev_pos_60d_box": ppos60_v,
        "hr30_t": hr30_v, "brk_180d": b180_v,
        "sw2_r20": np.where(has_sw2, env["sw2_r20"][t, sw2_safe], 0.0),
        "sw2_dd120": np.where(has_sw2, env["sw2_dd120"][t, sw2_safe], 0.0),
        "sw2_pct_r20": np.where(has_sw2, env["sw2_pct_r20"][t, sw2_safe], 0.5),
        "intra_sw2_rk_r1": rk1, "intra_sw2_rk_r20": rk20,
        "stk_amt_mkt_bps": abps_t[cand_jj], "stk_amt_vs_ma20": ar_t,
        "real_turn": real_turn_c, "real_turn_20d": real_turn20_c,
        "stk_lhb_inst_to_amt": env["lhb_inst"][t, cand_jj] / np.maximum(amt_t_vec[cand_jj], 0.05),
        "stk_lhb_inst_10d_to_amt20": inst10_v,
        "fund_cnt": env["fc_pit"][t, cand_jj], "fund_yoy_log": env["fc_yoy_log"][t, cand_jj],
        "ew_r5": np.full(M, env["ew_r5"][t], dtype=np.float32),
        "ew_dd20": np.full(M, env["ew_dd20"][t], dtype=np.float32),
        "csi300_dd120": np.full(M, env["c3_dd120"][t], dtype=np.float32),
        "mkt_zt20_cnt": np.full(M, env["mkt_zt20_cnt"][t], dtype=np.float32),
        "lhb_lasa_buy_pct": env["lhb_lasa"][t, cand_jj], "lhb_lasa_5d_max": lasa5_v, "climax_mine": climax_v,
        "pol_dom_5d": pol_dom5, "pol_macro_shock": np.full(M, pol_mshk, dtype=np.float32),
        "pol_crack_5d": np.full(M, pol_crk5, dtype=np.float32),
        "pol_rescue_10d": np.full(M, pol_res10, dtype=np.float32),
        "pol_liq_5d": np.full(M, pol_liq5, dtype=np.float32),
        "us_cid": us_cids.astype(np.float32), "us_chain_r1": us_r1,
        "us_scissor_20d": us_sc20, "us_scissor_60d": us_sc60, "us_chain_ex20": us_ex20,
        "t2_dual_t4": t2_dual_t4, "t2_bsub_sp2": t2_sp2, "t2_bsub_ext_zt_sh": t2_ext, "t2_any_brk": t2_any_brk,
        "reg_dual": np.full(M, int(env["reg_dual"][t]), dtype=np.int8),
        "listed_days": env["listed_d"][t, cand_jj].astype(np.float32),
    }
    res = _score_b1_arrays(feat_d)

    sc_out = res["sc_out"]
    tie_arr = np.nan_to_num(res["tie_ortho"], nan=0.0)
    thr = float(FROZEN_B1_SPEC["thr"])
    rows: list[dict[str, Any]] = []
    for ri in np.flatnonzero(sc_out > -1e8):
        jv = int(cand_jj[ri])
        c6 = str(cand_c6[ri]); tk = str(tickers[jv])
        nm = str(env["names_last"][jv] or c6)
        sw2 = str(cand_sw2_str[ri])
        br = str(res["branch"][ri])
        sc_v = float(sc_out[ri])
        tie_v = float(tie_arr[ri])
        cl_raw = float(env["cl_raw"][t, jv]) if np.isfinite(env["cl_raw"][t, jv]) else float(env["ac_ff"][t, jv])
        rows.append({
            "ticker": tk, "code": c6, "name": nm, "sw2": sw2,
            "strat": br, "branch": br, "strategy_cn": FROZEN_B1_SPEC["branch_cn"][br],
            "score": round(sc_v, 6), "sc_base": round(float(res["sc_base"][ri]), 6),
            "bonus": round(float(res["bonus"][ri]), 2), "res_cnt": int(res["rcnt"][ri]),
            "thr": thr, "excess": round(sc_v - thr, 4), "passed": bool(sc_v >= thr),
            "hold_days": int(res["hold_days"][ri]), "tie_ortho": round(tie_v, 6),
            "close_raw": round(cl_raw, 2), "r20_pct": round(float(r20_t[ri]) * 100.0, 2),
            "amt_yi": round(float(amt_t_vec[jv]), 2),
            "sweet_lo_pct": -2.0, "sweet_hi_pct": 4.5,
            "sweet_lo": round(cl_raw * 0.98, 2), "sweet_hi": round(cl_raw * 1.045, 2),
            "ban_cap_pct": 4.5, "ban_px": round(cl_raw * 1.045, 2),
            "breakdown": {
                "sc_pol": round(float(res["sc_pol"][ri]), 4) if res["sc_pol"][ri] > -1e8 else None,
                "sc_us": round(float(res["sc_us"][ri]), 4) if res["sc_us"][ri] > -1e8 else None,
                "sc_sg": round(float(res["sc_sg"][ri]), 4) if res["sc_sg"][ri] > -1e8 else None,
                "sc_pb": round(float(res["sc_pb"][ri]), 4) if res["sc_pb"][ri] > -1e8 else None,
                "sc_rot": round(float(res["sc_rot"][ri]), 4) if res["sc_rot"][ri] > -1e8 else None,
                "dims": [int(res["dim1"][ri]), int(res["dim2"][ri]), int(res["dim3"][ri]), int(res["dim4"][ri])],
                "in_w8": int(in_w8[ri]), "rot_elig": bool(res["rot_elig"][ri]),
                "brk_180d": round(float(b180_v[ri]), 4), "real_turn_20d": round(float(real_turn20_c[ri]), 4),
                "fund_yoy_log": round(float(feat_d["fund_yoy_log"][ri]), 4),
                "t2_dual_t4": round(float(t2_dual_t4[ri]), 2),
                "sw2_pct_r20": round(float(feat_d["sw2_pct_r20"][ri]), 4),
                "amt20_yi": round(float(env["amt20_yi"][t, jv]), 4),
            },
        })

    rows.sort(key=lambda x: (-float(x["score"]), -float(x["tie_ortho"]), str(x["code"])))
    n_code6_ties = 0
    for rk, r in enumerate(rows, 1):
        r["rank"] = rk
        if r["passed"] and rk < len(rows) and rows[rk]["passed"]:
            nxt = rows[rk]
            if abs(r["score"] - nxt["score"]) <= 1e-6 and abs(r["tie_ortho"] - nxt["tie_ortho"]) <= 1e-6:
                n_code6_ties += 1
    passed = [r for r in rows if r["passed"]]
    by_br = {b: [r for r in rows if r["branch"] == b] for b in ("POL", "US", "SG", "PB", "ROT")}
    return {
        "as_of": target_date, "n_eligible": len(rows), "n_passed": len(passed),
        "n_code6_ties": n_code6_ties, "reg_dual": bool(env["reg_dual"][t]),
        "candidates": rows, "passed": passed, "by_branch": by_br,
    }


def evaluate_held_position_l41(env: dict[str, Any], target_date: str, pos: dict[str, Any]) -> dict[str, Any]:
    dates = env["cal"]
    t = int(env["d2i"][target_date])
    tk = str(pos["ticker"])
    j = int(env["t2j"].get(tk, -1))
    ent_dt = str(pos["entry_date"])
    ent_ti = int(np.searchsorted(dates, ent_dt, side="left"))
    px_in_raw = float(pos["entry_px"])
    if j < 0 or ent_ti > t:
        return {"ok": False, "reason": "ticker_or_date_out_of_window"}

    q_ent = float(env["cl_raw"][ent_ti, j] / env["ac_ff"][ent_ti, j]) if (
        np.isfinite(env["cl_raw"][ent_ti, j]) and np.isfinite(env["ac_ff"][ent_ti, j]) and env["ac_ff"][ent_ti, j] > 0
    ) else 1.0
    px_in_adj = px_in_raw / max(q_ent, 1e-6)
    ac_seg = env["ac_ff"][ent_ti : t + 1, j]
    ah_seg = env["ah"][ent_ti : t + 1, j]
    al_seg = env["al"][ent_ti : t + 1, j]
    ht_seg = env["ht"][ent_ti : t + 1, j]

    cur_ac = float(ac_seg[ht_seg][-1]) if np.any(ht_seg & np.isfinite(ac_seg)) else px_in_adj
    peak_c_adj = max(px_in_adj, float(np.nanmax(ac_seg[ht_seg]))) if np.any(ht_seg & np.isfinite(ac_seg)) else px_in_adj
    peak_h_adj = max(px_in_adj, float(np.nanmax(np.where(ht_seg & np.isfinite(ah_seg), ah_seg, ac_seg)))) if np.any(ht_seg) else px_in_adj
    trough_c_adj = min(px_in_adj, float(np.nanmin(ac_seg[ht_seg]))) if np.any(ht_seg & np.isfinite(ac_seg)) else px_in_adj
    trough_l_adj = min(px_in_adj, float(np.nanmin(np.where(ht_seg & np.isfinite(al_seg), al_seg, ac_seg)))) if np.any(ht_seg) else px_in_adj

    cur_ret = cur_ac / px_in_adj - 1.0
    peak_close = peak_c_adj / px_in_adj - 1.0
    cur_ret_pct = round(cur_ret * 100.0, 2)
    peak_close_pct = round(peak_close * 100.0, 2)
    peak_h_pct = round((peak_h_adj / px_in_adj - 1.0) * 100.0, 2)
    max_loss_pct = round((trough_l_adj / px_in_adj - 1.0) * 100.0, 2)
    max_loss_c_pct = round((trough_c_adj / px_in_adj - 1.0) * 100.0, 2)
    hold_days = int(t - ent_ti + 1)
    close_raw = round(float(env["cl_raw"][t, j]), 2) if np.isfinite(env["cl_raw"][t, j]) else round(cur_ac * q_ent, 2)

    q_cur = float(env["cl_raw"][t, j] / env["ac_ff"][t, j]) if (
        np.isfinite(env["cl_raw"][t, j]) and np.isfinite(env["ac_ff"][t, j]) and env["ac_ff"][t, j] > 0
    ) else q_ent
    ac5 = env["ac_ff"][max(0, t - 4) : t + 1, j]
    ma5_adj = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
    ma5_raw = round(ma5_adj * q_cur, 2)

    strat = str(pos.get("strat") or "POL")
    base_hold_map = {**FROZEN_B1_SPEC["branch_holds"], "L6_POL_PURE": 15, "S1": 15, "S2": 8, "S3": 10, "S4": 20}
    hb = int(base_hold_map.get(strat, 15))
    ecfg = FROZEN_B1_SPEC["exit_cfg"]
    is_zt_today = bool(env["is_zt"][t, j])
    zt_ride_active = bool(ecfg["zt_ext_max"] > 0 and is_zt_today and hold_days < hb + int(ecfg["zt_ext_max"]))
    thick_armed = bool(peak_close >= float(ecfg["harv_pk"]))
    thick_trig = bool(
        (not zt_ride_active) and (not is_zt_today) and hold_days >= int(ecfg["harv_min_age"])
        and thick_armed and (cur_ret < peak_close - float(ecfg["harv_dd"])) and (cur_ac < ma5_adj * 0.998)
    )
    time_exit_due = bool((not zt_ride_active) and (hold_days >= hb))

    exit_signal_reason = None
    if thick_trig:
        exit_signal_reason = f"MA5_HARVEST(ThickTrail pk={peak_close_pct:+.2f}%,cur={cur_ret_pct:+.2f}%,close={close_raw:.2f}<MA5*0.998)"
    elif time_exit_due:
        exit_signal_reason = f"TIME_EXIT_{hb}D"

    return {
        "ok": True, "j": j, "hold_days": hold_days, "h_base": hb, "close_raw": close_raw,
        "peak_c_raw": round(peak_c_adj * q_ent, 4), "peak_close_pct": peak_close_pct,
        "peak_h_pct": peak_h_pct, "cur_ret_pct": cur_ret_pct,
        "max_loss_pct": max_loss_pct, "max_loss_c_pct": max_loss_c_pct,
        "ma5_raw": ma5_raw, "is_zt_today": is_zt_today, "zt_ride_active": zt_ride_active,
        "thick_trail_armed": thick_armed, "thick_trail_triggered": thick_trig,
        "time_exit_due": time_exit_due, "exit_signal_reason": exit_signal_reason,
    }


def score_l45_date(
    env: dict[str, Any],
    target_date: str,
    apply_t1_open_filter: bool = False,
    notice_cutoff_ts: str | None = None,
) -> dict[str, Any]:
    """Score target_date with L4.5 (L4.1 B1 + M1 + ROT_AvoidDead + optional T+1 09:25 A1c)."""
    res = score_l41_date(env, target_date, apply_t1_open_filter=apply_t1_open_filter, notice_cutoff_ts=notice_cutoff_ts)
    t = int(env["d2i"][target_date])
    K2 = len(env["sw2_list"])
    unk_id = int(env.get("unk_id", -1))
    mkt_has_strong_t4 = bool(((env["sw2_t4_zero"][t] >= float(FROZEN_L45_SPEC["m1_mk_t4"])) & (env["sw2_t2_zero"][t] >= float(FROZEN_L45_SPEC["m1_mk_t2"]))).any())
    a1c_ctx = build_a1c_eod_ctx(env, t, SUB_THEME_IDS)

    c3 = env["c300_c"].astype(np.float64)
    c3_r = np.zeros(len(c3), dtype=np.float64)
    c3_r[1:] = c3[1:] / np.maximum(c3[:-1], 1e-6) - 1.0

    l41_passed_top5 = [
        {"rank": r["rank"], "code": r["code"], "ticker": r["ticker"], "name": r["name"], "branch": r["branch"], "score": r["score"], "sw2": r["sw2"]}
        for r in (res.get("passed") or [])[:5]
    ]
    active_cands: list[dict[str, Any]] = []
    m1_blocked_rows: list[dict[str, Any]] = []
    for raw_r in res.get("candidates") or []:
        r = dict(raw_r)
        bd = dict(r.get("breakdown") or {})
        jv = int(env["c2j"][r["code"]])
        sw2_i = int(env["stock_sw2"][t, jv])
        row_sw2_t4 = float(env["sw2_t4_zero"][t, sw2_i]) if (0 <= sw2_i < K2 and sw2_i != unk_id) else 0.0
        sw_r20 = float(bd.get("sw2_pct_r20", 0.5))
        m1_blk = apply_m1_gate(str(r["branch"]), mkt_has_strong_t4, row_sw2_t4, sw_r20, int(r["res_cnt"]))
        amp20, beta_20d = compute_stock_amp_beta(env["ac_ff"], env["ah"], env["al"], env["pac"], env["ht"], c3_r, t, jv)
        non_dead = compute_non_dead(str(r["branch"]), amp20, beta_20d) if r["passed"] else 1
        r["l41_rank"] = int(r["rank"])
        r["m1_blocked"] = m1_blk
        r["amp20"] = round(amp20, 6)
        r["beta_20d"] = round(beta_20d, 6)
        r["non_dead"] = non_dead
        r["a1c_flag"] = 1 if str(r["branch"]) == "POL" else None
        r["best_comp_rk"] = None
        r["tier"] = (2 * 1 + non_dead) if str(r["branch"]) == "POL" else non_dead
        r["breakdown"] = {
            **bd, "row_sw2_t4": round(row_sw2_t4, 2), "mkt_has_strong_t4": mkt_has_strong_t4,
            "m1_blocked": m1_blk, "amp20": r["amp20"], "beta_20d": r["beta_20d"], "non_dead": non_dead,
        }
        if m1_blk:
            m1_blocked_rows.append(r)
        else:
            active_cands.append(r)

    if apply_t1_open_filter and (t + 1 < int(env["T"])) and active_cands:
        valid_t1 = env["ht"][t + 1] & (~env["is_st"][t + 1]) & np.isfinite(env["ao"][t + 1]) & (env["ao"][t + 1] > 0) & np.isfinite(env["pac"][t + 1]) & (env["pac"][t + 1] > 0)
        a1c_ranks = compute_a1c_0925_ranks(a1c_ctx, env["ao"][t + 1].astype(np.float64), env["pac"][t + 1].astype(np.float64), valid_t1)
        active_cands, n_code6_ties = score_a1c_candidates(active_cands, a1c_ctx, a1c_ranks)
    else:
        active_cands.sort(key=lambda x: (-int(x["non_dead"]), -float(x["score"]), -float(x["tie_ortho"]), str(x["code"])))
        n_code6_ties = 0
        for rk, r in enumerate(active_cands, 1):
            r["rank"] = rk
            if r["passed"] and rk < len(active_cands) and active_cands[rk]["passed"]:
                nxt = active_cands[rk]
                if int(r["non_dead"]) == int(nxt["non_dead"]) and abs(r["score"] - nxt["score"]) <= 1e-6 and abs(r["tie_ortho"] - nxt["tie_ortho"]) <= 1e-6:
                    n_code6_ties += 1

    passed = [r for r in active_cands if r["passed"]]
    by_br = {b: [r for r in active_cands if r["branch"] == b] for b in ("POL", "US", "SG", "PB", "ROT")}
    m1_blk_passed = [r for r in m1_blocked_rows if r["passed"]]
    rot_dead_cnt = sum(1 for r in passed if int(r["non_dead"]) == 0)
    return {
        "as_of": target_date, "strategy_version": "L4.5", "model_id": FROZEN_L45_SPEC["model_id"],
        "n_eligible": len(active_cands), "n_passed": len(passed), "n_code6_ties": n_code6_ties,
        "reg_dual": res["reg_dual"], "mkt_has_strong_t4": mkt_has_strong_t4,
        "n_m1_blocked": len(m1_blk_passed), "n_rot_dead": rot_dead_cnt,
        "m1_blocked": m1_blk_passed, "l41_passed_top5": l41_passed_top5,
        "candidates": active_cands, "passed": passed, "by_branch": by_br, "a1c_ctx": a1c_ctx,
    }


def score_day(
    env: dict[str, Any],
    target_date: str,
    apply_t1_open_filter: bool = False,
    notice_cutoff_ts: str | None = None,
    aux: dict[str, Any] | None = None,
    overlay_pq: Path | None = None,
    apply_l48: bool = True,
    l48_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """L4.8 production scoring entry point (L4.7 base + L4.8 5-branch capital attention)."""
    import l46_rules as l46

    return l46.score_l46_date(
        env,
        target_date,
        apply_t1_open_filter=apply_t1_open_filter,
        notice_cutoff_ts=notice_cutoff_ts,
        aux=aux,
        overlay_pq=overlay_pq,
        apply_l48=apply_l48,
        l48_ctx=l48_ctx,
    )
