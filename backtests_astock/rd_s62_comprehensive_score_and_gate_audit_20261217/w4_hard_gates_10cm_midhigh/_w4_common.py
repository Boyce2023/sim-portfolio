#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w4_common.py — Shared strict-PIT metrics, BH-FDR, tox-90d sub-classifier & D15 evaluators for W4."""
from __future__ import annotations

import math
import os
import re
import sqlite3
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
from scipy import stats

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w4_hard_gates_10cm_midhigh"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
CNINFO_DB = SIM / "data/cninfo_notices_5y_pit.db"
REG_TOX_PQ = SIM / "data/pit_reg_tox_notices_5y_complete.parquet"
A_DAILY_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
A_DELIST_PQ = SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"

W2A_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
W2C_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge"
T1_LAD_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track1_10cm_ladder"
T2_HFG_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track2_high_fg_tier0"
RD_V3 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214"
RD_PREV = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"
RD_OH3 = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w4_portfolio_ablation_and_qa"

WINDOWS_5Y = [
    ("IS_21_24", "2021-11-16", "2024-12-31"),
    ("OOS_25_26", "2025-01-01", "2026-12-16"),
    ("2026", "2026-01-01", "2026-12-16"),
    ("2026H2", "2026-07-01", "2026-12-16"),
    ("5Y", "2021-11-16", "2026-12-16"),
]

WINDOWS_ABN = [
    ("IS_21_24", "2021-11-01", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("OOS_25_26", "2025-01-01", "2026-12-16"),
    ("2026", "2026-01-01", "2026-12-16"),
    ("2026H2", "2026-07-01", "2026-12-16"),
    ("5Y", "2021-11-01", "2026-12-16"),
]

RE_TOX_JIANCHI = re.compile(r"(?:减持计划|股东减持|减持股份|减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持)")
RE_TOX_JIANCHI_EXC = re.compile(r"(?:实施完毕|实施完成|提前终止|期限届满|减持结果|不减持|实施进展)")
RE_TOX_LIAN = re.compile(r"(?:立案调查|收到立案|立案告知书|违法违规|行政处罚)")
RE_TOX_TUISHI = re.compile(r"(?:退市风险|终止上市)")
RE_TOX_WENXUN = re.compile(r"(?:监管工作函|监管函|关注函|问询函)")
RE_TOX_WENXUN_EXC = re.compile(r"(?:回复|回函|撤销|取消|解除|核查意见)")
RE_TOX_FXTS = re.compile(r"(?:股票交易风险提示|交易异常波动.*风险提示)")
RE_TOX_JIANZHI = re.compile(r"(?:资产减值|商誉减值|信用减值|计提减值)")
RE_TOX_YUGAO = re.compile(r"(?:业绩预告|业绩预亏|业绩预减|预计.*亏损)")


def ret80_to_120(r80: np.ndarray | float) -> np.ndarray | float:
    return (1.0 + r80) / 0.992 * 0.988 - 1.0


def ret30_to_80(r30: np.ndarray | float) -> np.ndarray | float:
    return (1.0 + r30) / 0.997 * 0.992 - 1.0


def summarize_trades(r80_arr: np.ndarray) -> dict[str, Any]:
    r80 = np.asarray(r80_arr, dtype=float)
    r80 = r80[np.isfinite(r80)]
    n = int(len(r80))
    if n == 0:
        return {
            "n": 0, "wr80%": 0.0, "wr120%": 0.0, "avg80%": 0.0, "avg120%": 0.0,
            "med80%": 0.0, "l8_80%": 0.0, "l8_120%": 0.0,
            "exTop2_avg80%": 0.0, "exTop2_avg120%": 0.0, "nav80x": 1.0, "nav120x": 1.0, "pval": 1.0,
        }
    r120 = ret80_to_120(r80)
    sr80 = np.sort(r80)
    sr120 = np.sort(r120)
    t2_80 = sr80[:-2] if n > 2 else sr80
    t2_120 = sr120[:-2] if n > 2 else sr120
    pval = float(stats.ttest_1samp(r80, 0.0).pvalue) if n >= 3 and np.std(r80) > 1e-12 else 1.0
    return {
        "n": n,
        "wr80%": round(float((r80 > 0).mean() * 100.0), 1),
        "wr120%": round(float((r120 > 0).mean() * 100.0), 1),
        "avg80%": round(float(r80.mean() * 100.0), 2),
        "avg120%": round(float(r120.mean() * 100.0), 2),
        "med80%": round(float(np.median(r80) * 100.0), 2),
        "l8_80%": round(float((r80 <= -0.08).mean() * 100.0), 1),
        "l8_120%": round(float((r120 <= -0.08).mean() * 100.0), 1),
        "exTop2_avg80%": round(float(t2_80.mean() * 100.0), 2),
        "exTop2_avg120%": round(float(t2_120.mean() * 100.0), 2),
        "nav80x": round(float(np.prod(1.0 + r80)), 3),
        "nav120x": round(float(np.prod(1.0 + r120)), 3),
        "pval": round(pval, 4),
    }


def eval_blocked_windows(df: pd.DataFrame, mask: pd.Series, dt_col: str = "dt", ret80_col: str = "net_ret_080",
                         windows: list[tuple[str, str, str]] = WINDOWS_5Y) -> dict[str, dict[str, Any]]:
    sub = df.loc[mask].copy()
    out: dict[str, dict[str, Any]] = {}
    for wn, lo, hi in windows:
        w = sub[(sub[dt_col] >= lo) & (sub[dt_col] <= hi)]
        out[wn] = summarize_trades(w[ret80_col].to_numpy(float) if not w.empty else np.array([]))
    return out


def eval_single_slot_periods(tdf: pd.DataFrame, dr30: np.ndarray, dr80: np.ndarray, cal: list[str], c300: np.ndarray,
                             dt_col: str = "dt", windows: list[tuple[str, str, str]] = WINDOWS_5Y) -> dict[str, dict[str, Any]]:
    cal_arr = np.asarray(cal, dtype="<U10")
    dr120 = np.where(dr80 != 0.0, (1.0 + dr80) / 0.992 * 0.988 - 1.0, 0.0)
    # Exact 120bps daily return curve from tdf mtm_pairs_030 if available
    if tdf is not None and not tdf.empty and "mtm_pairs_030" in tdf.columns:
        d2i = {d: i for i, d in enumerate(cal)}
        m120 = np.ones(len(cal), dtype=np.float64)
        for r in tdf.itertuples(index=False):
            pairs = r.mtm_pairs_030
            if not pairs:
                continue
            r30 = float(r.net_ret_030)
            r120 = (1.0 + r30) / 0.997 * 0.988 - 1.0
            rat = (1.0 + r120) / max(1e-8, 1.0 + r30)
            vp = [(d2i[str(ds)[:10]], float(mv)) for ds, mv in pairs if str(ds)[:10] in d2i]
            for ki, (ti, mv) in enumerate(vp):
                m120[ti] *= (mv * rat if ki == len(vp) - 1 else mv)
        dr120 = m120 - 1.0

    out: dict[str, dict[str, Any]] = {}
    for wn, lo, hi in windows:
        m = (cal_arr >= lo) & (cal_arr <= hi)
        s80, s120, c3 = dr80[m], dr120[m], c300[m]
        nav80 = float(np.prod(1.0 + s80)) if len(s80) else 1.0
        nav120 = float(np.prod(1.0 + s120)) if len(s120) else 1.0
        c3x = float(np.prod(1.0 + c3)) if len(c3) else 1.0
        cv120 = np.cumprod(1.0 + s120) if len(s120) else np.array([1.0])
        pk120 = np.maximum.accumulate(np.concatenate([[1.0], cv120]))[1:]
        mdd120 = float(np.min(cv120 / pk120 - 1.0) * 100.0) if len(cv120) else 0.0
        cv80 = np.cumprod(1.0 + s80) if len(s80) else np.array([1.0])
        pk80 = np.maximum.accumulate(np.concatenate([[1.0], cv80]))[1:]
        mdd80 = float(np.min(cv80 / pk80 - 1.0) * 100.0) if len(cv80) else 0.0
        yrs = max(len(s120) / 242.0, 0.1)
        calmar120 = ((nav120 ** (1.0 / yrs) - 1.0) * 100.0) / abs(mdd120) if (mdd120 < -1e-6 and nav120 > 0) else 0.0

        st = tdf[(tdf[dt_col] >= lo) & (tdf[dt_col] <= hi)] if (tdf is not None and not tdf.empty) else pd.DataFrame()
        r80 = st["net_ret_080"].to_numpy(float) if not st.empty else np.array([])
        ts = summarize_trades(r80)
        sr80 = np.sort(r80)
        sr120 = np.sort(ret80_to_120(r80)) if len(r80) else np.array([])
        ex2_80x = float(np.prod(1.0 + sr80[:-2])) if len(sr80) > 2 else 1.0
        ex2_120x = float(np.prod(1.0 + sr120[:-2])) if len(sr120) > 2 else 1.0
        out[wn] = {
            **ts,
            "slot_nav80x": round(nav80, 4),
            "slot_nav120x": round(nav120, 4),
            "exTop2_80x": round(ex2_80x, 3),
            "exTop2_120x": round(ex2_120x, 3),
            "mdd80%": round(mdd80, 2),
            "mdd120%": round(mdd120, 2),
            "calmar120": round(calmar120, 2),
            "c300x": round(c3x, 4),
            "ex300_120pp": round((nav120 - c3x) * 100.0, 2),
        }
    return out


def classify_tox_notices_pit(pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Strictly PIT [sig_date-90d, sig_date 23:59:59] tox notice sub-classification from CNINFO_DB + REG_TOX_PQ."""
    uniq = sorted({(str(sd)[:10], str(c6).zfill(6)) for sd, c6 in pairs if sd and c6})
    if not uniq:
        return pd.DataFrame()
    codes = sorted({c6 for _, c6 in uniq})
    min_d = (pd.Timestamp(min(sd for sd, _ in uniq)) - pd.Timedelta(days=95)).strftime("%Y-%m-%d")
    max_ts = f"{max(sd for sd, _ in uniq)} 23:59:59"

    notices: dict[str, list[tuple[str, str]]] = {}
    seen: set[tuple[str, str, str]] = set()
    if CNINFO_DB.exists():
        con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
        try:
            for i in range(0, len(codes), 400):
                ch = codes[i : i + 400]
                ph = ",".join("?" * len(ch))
                q = (
                    f"SELECT sec_code, pub_datetime_cst, title FROM notices "
                    f"WHERE sec_code IN ({ph}) AND pub_datetime_cst >= ? AND pub_datetime_cst <= ? "
                    f"AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%退市%' OR title LIKE '%终止上市%' "
                    f"OR title LIKE '%违规%' OR title LIKE '%处罚%' OR title LIKE '%函%' OR title LIKE '%风险%' "
                    f"OR title LIKE '%减值%' OR title LIKE '%预告%' OR title LIKE '%预亏%' OR title LIKE '%预减%')"
                )
                for sc, pub, ttl in con.execute(q, (*ch, min_d, max_ts)):
                    c6, p, t = str(sc).zfill(6), str(pub)[:19], str(ttl or "")
                    k = (c6, p[:10], t[:40])
                    if k not in seen:
                        seen.add(k)
                        notices.setdefault(c6, []).append((p, t))
        finally:
            con.close()

    if REG_TOX_PQ.exists():
        rt = pq.read_table(
            REG_TOX_PQ, columns=["sec_code", "pub_datetime_cst", "title"],
            filters=[("sec_code", "in", codes), ("pub_datetime_cst", ">=", min_d), ("pub_datetime_cst", "<=", max_ts)],
        ).to_pandas()
        for r in rt.itertuples(index=False):
            c6, p, t = str(r.sec_code).zfill(6), str(r.pub_datetime_cst)[:19], str(r.title or "")
            k = (c6, p[:10], t[:40])
            if k not in seen:
                seen.add(k)
                notices.setdefault(c6, []).append((p, t))

    rows = []
    for sd, c6 in uniq:
        lo90 = (pd.Timestamp(sd) - pd.Timedelta(days=90)).strftime("%Y-%m-%d 00:00:00")
        hi = f"{sd} 23:59:59"
        hits = [t for p, t in notices.get(c6, ()) if lo90 <= p <= hi]
        c_jc = any(RE_TOX_JIANCHI.search(t) and (not RE_TOX_JIANCHI_EXC.search(t)) for t in hits)
        c_la = any(RE_TOX_LIAN.search(t) for t in hits)
        c_ts = any(RE_TOX_TUISHI.search(t) for t in hits)
        c_wx = any(RE_TOX_WENXUN.search(t) and (not RE_TOX_WENXUN_EXC.search(t)) for t in hits)
        c_fx = any(RE_TOX_FXTS.search(t) for t in hits)
        c_jz = any(RE_TOX_JIANZHI.search(t) for t in hits)
        c_yg = any(RE_TOX_YUGAO.search(t) for t in hits)
        rows.append({
            "sig_date": sd, "code6": c6,
            "tox_cat_jianchi": c_jc, "tox_cat_lian": c_la, "tox_cat_tuishi": c_ts,
            "tox_cat_wenxun": c_wx, "tox_cat_fxts": c_fx, "tox_cat_jianzhi": c_jz, "tox_cat_yugao": c_yg,
            "tox_true_evil": bool(c_jc or c_la or c_ts or c_wx),
            "tox_impair_forecast": bool(c_jz or c_yg),
            "tox_sample_title": "; ".join(hits[:2])[:120],
        })
    return pd.DataFrame(rows)


def bh_fdr(pvals: list[float] | np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m, dtype=float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out
