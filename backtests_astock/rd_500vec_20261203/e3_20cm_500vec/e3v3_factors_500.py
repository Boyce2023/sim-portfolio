#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3v3_factors_500.py — Full 500+ Cross-Strategy PIT Factor Vector Library (D10..D14).
Integrates:
  - D10: All 8 Active V23.0 Strategies (20cm lockup/headroom, 1to2/2to3/3to4/4to5/HighDragon/Pry/Fangong LHB seats, KPL Elo & dying pulse, CSRC pure outsider)
  - D11: V3.3 S1/S2/S3 Sector Leader, sw2_rk 16-60 dark horse vs double-hot crowd, dsh120/pos180/vwap, Fund & Top50 PM new face, RD050 ETF
  - D12: RD034/049 continuous 2D ecology, Policy Bottom & W1B LLM rescue, RD051 causal self-pattern memory (<= sig_ti-2), PIT Fundamentals/Preannounce/Broker
  - D13: Drift-proof Alt-Text (Merged normalized Xueqiu+Guba CS ranks & surge, denial-stripped CNINFO IR QA, Flash News stock catalyst, Industry Heat CS ranks)
  - D14: Vector Transformations (Negative polarity, Bell-curve sweet spots, Within-day CS candidate ranks, 2nd/3rd-order orthogonal interactions)
Zero deleted paths. Zero yfinance (D12). All SQLite strictly ?mode=ro.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import bisect
import json
import pickle
import re
import sqlite3
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

from e3v3_eval import EX924_HI, EX924_LO
from e3v3_themes import META_EXCLUDE_TAGS, compile_theme_matchers

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
V3_DEPS = DATA_DIR / "v3_deps"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

TOP10_20CM_JSON = SIM / "backtests_astock2/rd022_20cm_strategy_suite_20261124/part2_native_strategies/pit_top10_20cm_summary.json"
CSRC_PIT_CSV = DATA_DIR / "csrc_industry_pit_clean.csv"
FUND_HOLD_PARQ = DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet"
TOP50_PM_PARQ = V3_DEPS / "top50_pm_quarterly_consensus_2016_2026.parquet"
PREANN_PARQ = DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet"
FUND_PIT_PARQ = DATA_DIR / "a_fundamentals_pit_2015_2026.parquet"
BROKER_PARQ = DATA_DIR / "a_broker_reports_5y_pit.parquet"
POLICY_BTM_PARQ = V3_DEPS / "policy_bottom_daily_pit_2016_2026.parquet"
W1B_PARQ = V3_DEPS / "w1b_daily_pit_panel_2016_2026.parquet"
ETF_PARQ = SIM / "backtests_astock2/rd050_etf_auction_6strat_20261127/etf_pit_daily.parquet"
XQ_GUBA_DB = DATA_DIR / "xueqiu_guba_5y_pit.db"
COMM_DB = DATA_DIR / "astock_community_5y_pit.db"
FLASH_DB = DATA_DIR / "flash_news_5y_pit.db"

CSRC_PURE_OUTSIDER = {
    "C13农副食品加工业", "C14食品制造业", "C15酒、饮料和精制茶制造业", "C17纺织业", "C18纺织服装、服饰业",
    "C19皮革、毛皮、羽毛及其制品和制鞋业", "C20木材加工和木、竹、藤、棕、草制品业", "C21家具制造业",
    "C22造纸和纸制品业", "C23印刷和记录媒介复制业", "C24文教、工美、体育和娱乐用品制造业",
    "C26化学原料和化学制品制造业", "C28化学纤维制造业", "C29橡胶和塑料制品业", "C30非金属矿物制品业",
    "C31黑色金属冶炼和压延加工业", "C32有色金属冶炼和压延加工业", "C33金属制品业", "C34通用设备制造业",
    "C35专用设备制造业", "D44电力、热力生产和供应业", "D45燃气生产和供应业", "D46水的生产和供应业",
    "E47房屋建筑业", "E48土木工程建筑业", "E49建筑安装业", "E50建筑装饰、装修和其他建筑业",
    "F51批发业", "F52零售业", "G54道路运输业", "G55水上运输业", "G58多式联运和运输代理业", "K70房地产业",
}

THEME_TO_ETF_GRP = {
    "芯片半导体": "tech", "算力CPO": "ai_sw", "人工智能": "ai_sw", "AI应用": "ai_sw",
    "数字经济软件": "ai_sw", "机器人": "robot", "低空经济": "auto", "商业航天": "tech",
    "华为鸿蒙": "tech", "锂电固态": "mfg_ne", "储能电网": "mfg_ne", "新能源汽车": "auto",
    "汽车零部件": "auto", "智能驾驶": "auto", "消费电子": "tech", "PCB元器件": "tech",
    "通信": "ai_sw", "光伏": "mfg_ne", "风电": "mfg_ne", "核电聚变": "mfg_ne", "氢能": "mfg_ne",
    "工业母机自动化": "robot", "军工": "tech", "医药创新药": "med", "医疗器械": "med",
    "化工新材料": "cyc", "有色稀土": "cyc", "电网电力公用": "cyc", "传媒游戏短剧": "media",
    "金融科技券商": "fin", "并购国改": "broad", "基建轨交工程": "cyc", "地产链家居": "cons",
    "大消费零售": "cons",
}

FLASH_POS_CAT_RE = re.compile(r"(?:中标|订单|大单|量产|供货|定点|回购|增持|突破|涨价|缺货|签约|获批|首台|投产)")
FLASH_NEG_RISK_RE = re.compile(r"(?:减持|问询|立案|亏损|预亏|风险|警示|处罚|违约|诉讼|被查|停产)")


def _compute_kpl_8y_elo_and_in20d(d: dict[str, Any]) -> dict[str, Any]:
    """
    Replays 8-year dynamic KPL Plate Elo, dying pulse, and stock 5d/20d filtered KPL membership
    strictly up to each trading day ti (access via lag_ti for EOD zero-leak!).
    Excludes META_EXCLUDE_TAGS and <5 or >250 mega/tiny plates (already filtered in d['kpl_filtered_plates_by_dt']).
    """
    dates = d["dates"]
    T, N = d["T"], d["N"]
    c2j = d["c2j"]
    kpl_by_dt = d["kpl_filtered_plates_by_dt"]

    elo = defaultdict(lambda: 100.0)
    plate_hist: dict[str, deque[tuple[int, int]]] = defaultdict(deque)  # plate -> deque[(ti, cnt)]
    stk_kpl_days: dict[int, list[int]] = defaultdict(list)

    stk_elo = np.full((T, N), 100.0, dtype=np.float32)
    stk_kpl_rk = np.full((T, N), 999, dtype=np.int16)
    stk_dying_pulse = np.zeros((T, N), dtype=np.int8)

    for ti_d, dt_s in enumerate(dates):
        dt_str = str(dt_s)
        pls = kpl_by_dt.get(dt_str, [])
        # Update Elo daily using active ZT/touch stats inside filtered plates
        if pls:
            for pn, c6s in pls:
                js_p = [c2j[c] for c in c6s if c in c2j]
                if not js_p:
                    continue
                seals = int(np.sum(d["is_zt"][ti_d, js_p]))
                touches = int(np.sum(d["touched_zt"][ti_d, js_p]))
                n_2b = int(np.sum(d["streak"][ti_d, js_p] >= 2))
                if touches > 0:
                    if seals == 0:
                        elo[pn] -= 10.0
                    else:
                        elo[pn] += min(10.0, 5.0 + seals * 1.2)
                        if touches > seals:
                            elo[pn] -= 6.0 * ((touches - seals) / touches)
                else:
                    elo[pn] += 3.0 if n_2b >= 1 else 0.0
                plate_hist[pn].append((ti_d, len(js_p)))
                for jj in js_p:
                    stk_kpl_days[jj].append(ti_d)

        # Mean-revert Elo smoothly
        for pk in list(elo.keys()):
            elo[pk] = 100.0 + (elo[pk] - 100.0) * 0.85

        if ti_d % 20 == 0:
            for pn, dq in list(plate_hist.items()):
                while dq and dq[0][0] <= ti_d - 20:
                    dq.popleft()
                if not dq:
                    del plate_hist[pn]

        if not pls:
            continue

        # Rank today's filtered plates by 5d momentum + Elo
        pl_scores = []
        for pn, c6s in pls:
            dq = plate_hist[pn]
            c5 = sum(v for t0, v in dq if t0 >= ti_d - 4)
            # Dying pulse: had peak >= 6 stocks in [ti-8..ti-3] and today 0 >=2B leaders
            js_p = [c2j[c] for c in c6s if c in c2j]
            n_2b_now = int(np.sum(d["streak"][ti_d, js_p] >= 2)) if js_p else 0
            past_peak = any((ti_d - 8 <= t0 <= ti_d - 3) and v >= 6 for t0, v in dq)
            dying = 1 if (past_peak and n_2b_now == 0) else 0
            sc_p = float(elo[pn]) + min(len(c6s), 15) * 1.8 + min(c5, 30) * 0.35
            pl_scores.append((sc_p, pn, c6s, dying))
        pl_scores.sort(key=lambda x: -x[0])

        for rk_idx, (_, pn, c6s, dying) in enumerate(pl_scores, start=1):
            p_elo = float(elo[pn])
            for c6 in c6s:
                jj = c2j.get(c6)
                if jj is not None:
                    if p_elo > stk_elo[ti_d, jj]:
                        stk_elo[ti_d, jj] = p_elo
                    if rk_idx < stk_kpl_rk[ti_d, jj]:
                        stk_kpl_rk[ti_d, jj] = rk_idx
                    if dying:
                        stk_dying_pulse[ti_d, jj] = 1

    # Also compute dense stock 5d / 20d KPL membership counts (strictly ending at ti_d)
    kpl_in_5d = np.zeros((T, N), dtype=np.int8)
    kpl_in_20d = np.zeros((T, N), dtype=np.int16)
    for jj, lst in stk_kpl_days.items():
        arr = np.zeros(T, dtype=np.int8)
        arr[np.unique(lst)] = 1
        s_ser = pd.Series(arr)
        kpl_in_5d[:, jj] = s_ser.rolling(5, min_periods=1).sum().to_numpy(dtype=np.int8)
        kpl_in_20d[:, jj] = s_ser.rolling(20, min_periods=1).sum().to_numpy(dtype=np.int16)

    stk_kpl_rk_5d = pd.DataFrame(stk_kpl_rk).rolling(5, min_periods=1).min().to_numpy(dtype=np.int16)
    stk_elo_5d = pd.DataFrame(stk_elo).rolling(5, min_periods=1).max().to_numpy(dtype=np.float32)

    return {
        "stk_elo": stk_elo, "stk_elo_5d": stk_elo_5d,
        "stk_kpl_rk": stk_kpl_rk, "stk_kpl_rk_5d": stk_kpl_rk_5d,
        "stk_dying_pulse": stk_dying_pulse,
        "kpl_in_5d": kpl_in_5d, "kpl_in_20d": kpl_in_20d,
    }


def _cs_pct_matrix(mat: np.ndarray, mask_active: np.ndarray) -> np.ndarray:
    """Compute within-day cross-sectional percentile rank [0..1] across active A-share stocks."""
    T, N = mat.shape
    out = np.full((T, N), 0.5, dtype=np.float32)
    for ti_d in range(T):
        ok = mask_active[ti_d] & np.isfinite(mat[ti_d])
        if ok.sum() >= 20:
            out[ti_d, ok] = pd.Series(mat[ti_d, ok]).rank(pct=True).to_numpy(dtype=np.float32)
    return out


def _build_alt_text_matrices(d: dict[str, Any], end_cutoff: str | None = "2026-12-01") -> dict[str, Any]:
    """
    Build strictly PIT & drift-proof Alt-Text matrices:
    1) Merged Xueqiu+Guba community counts (xueqiu_guba_5y_pit.db <= 2026-11-12 + astock_community_5y_pit.db)
       converted strictly to same-day cross-sectional percentile rank (cs_pct) + stock 5d/60d surge!
    2) Denial-stripped CNINFO IR QA positive confirmation vs denial counters.
    3) Stock-level Flash News mentions + positive catalyst vs negative risk counters (<= 14:45 CST).
    """
    dates, d2i, c2j = d["dates"], d["d2i"], d["c2j"]
    T, N = d["T"], d["N"]
    a_ok = d["has_trade"] & (~d["is_st"]) & (d["board_id"][None, :] != 4)

    # 1. Merged Guba + Xueqiu community (use full-day counts -> indexed via lag_ti for EOD!)
    gb_raw = np.zeros((T, N), dtype=np.float32)
    xq_raw = np.zeros((T, N), dtype=np.float32)

    con_xg = sqlite3.connect(f"file:{XQ_GUBA_DB}?mode=ro", uri=True)
    # Use pub_time on guba_posts (d1_date is sparse in 2025!); filter <= 2026-11-12
    hi_guba = min(end_cutoff, "2026-11-12") if end_cutoff else "2026-11-12"
    q_gp = (
        f"SELECT sec_code, substr(pub_time,1,10) as dt, count(*) as cnt FROM guba_posts "
        f"WHERE pub_time >= '2020-05-01' AND substr(pub_time,1,10) <= '{hi_guba}' GROUP BY sec_code, dt"
    )
    for c6, dt_s, cnt in con_xg.execute(q_gp):
        ti_c, jj_c = d2i.get(str(dt_s)), c2j.get(str(c6)[-6:].zfill(6))
        if ti_c is not None and jj_c is not None:
            gb_raw[ti_c, jj_c] += float(cnt)
    con_xg.close()

    con_cm = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
    q_cm = "SELECT source, symbol, substr(pub_datetime_cst,1,10) as dt, count(*) as cnt FROM community_posts WHERE substr(pub_datetime_cst,1,10) >= '2020-05-01'"
    if end_cutoff:
        q_cm += f" AND substr(pub_datetime_cst,1,10) <= '{end_cutoff}'"
    q_cm += " GROUP BY source, symbol, dt"
    for src, sym, dt_s, cnt in con_cm.execute(q_cm):
        ti_c, jj_c = d2i.get(str(dt_s)), c2j.get(str(sym)[-6:].zfill(6))
        if ti_c is not None and jj_c is not None:
            if src == "xueqiu":
                xq_raw[ti_c, jj_c] += float(cnt)
            elif src in ("eastmoney_guba", "guba") and str(dt_s) > "2026-11-12":
                gb_raw[ti_c, jj_c] += float(cnt)
            elif src in ("eastmoney_guba", "guba") and gb_raw[ti_c, jj_c] == 0:
                gb_raw[ti_c, jj_c] += float(cnt)
    con_cm.close()

    gb_5d = pd.DataFrame(gb_raw).rolling(5, min_periods=1).sum().to_numpy(dtype=np.float32)
    gb_20d = pd.DataFrame(gb_raw).rolling(20, min_periods=1).sum().to_numpy(dtype=np.float32)
    gb_60d = pd.DataFrame(gb_raw).rolling(60, min_periods=1).sum().to_numpy(dtype=np.float32)
    xq_5d = pd.DataFrame(xq_raw).rolling(5, min_periods=1).sum().to_numpy(dtype=np.float32)
    gb_surge_5v60 = ((gb_5d / 5.0) + 0.05) / ((gb_60d / 60.0) + 0.05)

    gb_1d_cs = _cs_pct_matrix(gb_raw, a_ok)
    gb_5d_cs = _cs_pct_matrix(gb_5d, a_ok)
    gb_20d_cs = _cs_pct_matrix(gb_20d, a_ok)
    gb_surge_cs = _cs_pct_matrix(gb_surge_5v60, a_ok)
    xq_5d_cs = _cs_pct_matrix(xq_5d, a_ok)
    comm_tot_5d_cs = _cs_pct_matrix(gb_5d + xq_5d * 5.0, a_ok)

    # 2. Denial-stripped CNINFO IR Q&A matrices (indexed directly by safe_eod_date -> safe at EOD sig_ti!)
    ir_pos = np.zeros((T, N), dtype=np.float32)
    ir_den = np.zeros((T, N), dtype=np.float32)
    ir_tot = np.zeros((T, N), dtype=np.float32)
    for c6, safe_dt, is_den, is_pos in d["ir_qa_records"]:
        ti_r, jj_r = d2i.get(safe_dt), c2j.get(c6)
        if ti_r is not None and jj_r is not None:
            ir_tot[ti_r, jj_r] += 1.0
            if is_den:
                ir_den[ti_r, jj_r] += 1.0
            else:
                ir_pos[ti_r, jj_r] += (1.5 if is_pos else 1.0)
    ir_pos_10d = pd.DataFrame(ir_pos).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float32)
    ir_pos_20d = pd.DataFrame(ir_pos).rolling(20, min_periods=1).sum().to_numpy(dtype=np.float32)
    ir_pos_60d = pd.DataFrame(ir_pos).rolling(60, min_periods=1).sum().to_numpy(dtype=np.float32)
    ir_den_20d = pd.DataFrame(ir_den).rolling(20, min_periods=1).sum().to_numpy(dtype=np.float32)
    ir_den_60d = pd.DataFrame(ir_den).rolling(60, min_periods=1).sum().to_numpy(dtype=np.float32)
    ir_qa_10d = pd.DataFrame(ir_tot).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float32)
    ir_qa_60d = pd.DataFrame(ir_tot).rolling(60, min_periods=1).sum().to_numpy(dtype=np.float32)

    return {
        "gb_1d_cs": gb_1d_cs, "gb_5d_cs": gb_5d_cs, "gb_20d_cs": gb_20d_cs,
        "gb_surge_5v60": gb_surge_5v60.astype(np.float32), "gb_surge_cs": gb_surge_cs,
        "xq_5d_cs": xq_5d_cs, "comm_tot_5d_cs": comm_tot_5d_cs,
        "ir_pos_10d": ir_pos_10d, "ir_pos_20d": ir_pos_20d, "ir_pos_60d": ir_pos_60d,
        "ir_den_20d": ir_den_20d, "ir_den_60d": ir_den_60d,
        "ir_qa_10d": ir_qa_10d, "ir_qa_60d": ir_qa_60d,
    }


def _build_flash_news_matrices(d: dict[str, Any], end_cutoff: str | None = "2026-12-01") -> dict[str, np.ndarray]:
    """
    O(1) hash-trie sliding scan over flash_news_5y_pit.db (<= 2026-11-11, strictly <= sig_date 14:45:00).
    Produces cross-sectional normalized mention ranks + catalyst / negative risk counters for 20cm stocks.
    """
    dates, d2i, c2j = d["dates"], d["d2i"], d["c2j"]
    T, N = d["T"], d["N"]
    c20_js = set(np.flatnonzero((d["board_id"] == 2) | (d["board_id"] == 3)).tolist())
    a_ok = d["has_trade"] & (~d["is_st"]) & ((d["board_id"][None, :] == 2) | (d["board_id"][None, :] == 3))

    nm_to_j: dict[str, int] = {}
    ambig_2 = {"中国", "东方", "南方", "北方", "西部", "长城", "建设", "发展", "科技", "信息", "电子", "能源", "医药", "智能", "数字", "数据", "网络", "软件", "材料", "新材", "股份", "集团", "环保", "生物", "医疗", "装备", "光电", "通信", "精密", "航天"}
    for c6, snm in d.get("code_name_map", {}).items():
        jj = c2j.get(c6)
        if jj is None or jj not in c20_js:
            continue
        clean_nm = re.sub(r"^(\*ST|ST|N|C)+", "", str(snm).strip())
        if len(clean_nm) >= 2 and (len(clean_nm) >= 3 or clean_nm not in ambig_2):
            nm_to_j[clean_nm] = jj
    code_to_j = {str(d["codes"][j]): j for j in c20_js}
    len_set = sorted({len(k) for k in nm_to_j}, reverse=True)

    def _safe_eod_ti(pub_s: str) -> int | None:
        dt_s = pub_s[:10]
        hhmm = pub_s[11:19] if len(pub_s) >= 19 else "00:00:00"
        if dt_s not in d2i:
            idx = int(np.searchsorted(dates, dt_s, side="left"))
            return idx if idx < T else None
        if hhmm >= "14:45:00":
            idx = int(np.searchsorted(dates, dt_s, side="right"))
            return idx if idx < T else None
        return d2i[dt_s]

    fn_cnt = np.zeros((T, N), dtype=np.float32)
    fn_pos = np.zeros((T, N), dtype=np.float32)
    fn_neg = np.zeros((T, N), dtype=np.float32)

    con_fn = sqlite3.connect(f"file:{FLASH_DB}?mode=ro", uri=True)
    hi_fn = min(end_cutoff, "2026-12-01") if end_cutoff else "2026-12-01"
    q_fn = f"SELECT substr(pub_datetime_cst,1,19), title FROM flash_news WHERE pub_datetime_cst >= '2020-07-01' AND substr(pub_datetime_cst,1,10) <= '{hi_fn}'"
    for pub_s, ttl in con_fn.execute(q_fn):
        if not ttl or not pub_s:
            continue
        matched: set[int] = set()
        L = len(ttl)
        for i in range(L - 1):
            for ln in len_set:
                if i + ln <= L:
                    sub = ttl[i : i + ln]
                    jj_h = nm_to_j.get(sub)
                    if jj_h is not None:
                        matched.add(jj_h)
                        break
        if "30" in ttl or "688" in ttl or "689" in ttl:
            for cm in re.findall(r"(?:30[01]\d{3}|68[89]\d{3})", ttl):
                jj_c = code_to_j.get(cm)
                if jj_c is not None:
                    matched.add(jj_c)
        if not matched:
            continue
        ti_r = _safe_eod_ti(str(pub_s))
        if ti_r is None:
            continue
        is_p = 1.0 if FLASH_POS_CAT_RE.search(ttl) else 0.0
        is_n = 1.0 if FLASH_NEG_RISK_RE.search(ttl) else 0.0
        for jj_m in matched:
            fn_cnt[ti_r, jj_m] += 1.0
            if is_p: fn_pos[ti_r, jj_m] += 1.0
            if is_n: fn_neg[ti_r, jj_m] += 1.0
    con_fn.close()

    fn_3d = pd.DataFrame(fn_cnt).rolling(3, min_periods=1).sum().to_numpy(dtype=np.float32)
    fn_10d = pd.DataFrame(fn_cnt).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float32)
    fn_20d = pd.DataFrame(fn_cnt).rolling(20, min_periods=1).sum().to_numpy(dtype=np.float32)
    fn_30d = pd.DataFrame(fn_cnt).rolling(30, min_periods=1).sum().to_numpy(dtype=np.float32)
    fn_pos_3d = pd.DataFrame(fn_pos).rolling(3, min_periods=1).sum().to_numpy(dtype=np.float32)
    fn_pos_10d = pd.DataFrame(fn_pos).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float32)
    fn_neg_10d = pd.DataFrame(fn_neg).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float32)

    return {
        "fn_1d_cs": _cs_pct_matrix(fn_cnt, a_ok),
        "fn_3d_cs": _cs_pct_matrix(fn_3d, a_ok),
        "fn_10d_cs": _cs_pct_matrix(fn_10d, a_ok),
        "fn_surge_3v30": (((fn_3d / 3.0) + 0.02) / ((fn_30d / 30.0) + 0.02)).astype(np.float32),
        "fn_pos_3d": fn_pos_3d, "fn_pos_10d": fn_pos_10d, "fn_neg_10d": fn_neg_10d,
        "fn_first_20d": ((fn_3d >= 1.0) & ((fn_20d - fn_3d) == 0.0)).astype(np.float32),
    }


def build_500vec_context(d: dict[str, Any], base_ctx: dict[str, Any], end_cutoff: str | None = "2026-12-01") -> dict[str, Any]:
    """Build all extra PIT context lookups for D10..D13 (cached in _cache/)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"trunc_{end_cutoff}" if end_cutoff else "full"
    cpath = CACHE_DIR / f"e3v3_500ctx_{tag}.pkl"
    if cpath.exists():
        with open(cpath, "rb") as f:
            return pickle.load(f)

    t0 = time.time()
    dates, d2i, c2j = d["dates"], d["d2i"], d["c2j"]
    T, N = d["T"], d["N"]
    print("[500Vec Ctx 1/4] Top10 20cm lockup, CSRC outsider, KPL 8Y Elo & in20d...", flush=True)

    # 1. Top10 20cm lockup & QoQ change (strictly NOTICE_DATE < sig_date, END_DATE sorted)
    t10_raw = json.load(open(TOP10_20CM_JSON, encoding="utf-8"))
    top10_events: dict[int, list[tuple[int, float, float, float]]] = {}  # j -> [(notice_ti, lock_pct, ge5_pct, qoq_chg)]
    for c6, rows_r in t10_raw.items():
        jj = c2j.get(str(c6).zfill(6))
        if jj is None:
            continue
        valid = [r for r in rows_r if str(r[0])[:10] <= (end_cutoff or "2099-12-31")]
        if not valid:
            continue
        valid.sort(key=lambda r: (str(r[0])[:10], str(r[1])[:10]))
        evs = []
        best_ed, prev_lock, cur_lock = "", np.nan, np.nan
        for nd, ed, l10, g5 in valid:
            nd_s, ed_s = str(nd)[:10], str(ed)[:10]
            if end_cutoff and nd_s > end_cutoff:
                continue
            l10_v = float(np.clip(float(l10), 0.0, 95.0)) if l10 is not None else np.nan
            g5_v = float(np.clip(float(g5), 0.0, 95.0)) if g5 is not None else 0.0
            if ed_s >= best_ed and np.isfinite(l10_v):
                if ed_s > best_ed and np.isfinite(cur_lock):
                    prev_lock = cur_lock
                best_ed, cur_lock = ed_s, l10_v
            if np.isfinite(cur_lock):
                qoq = (cur_lock - prev_lock) if np.isfinite(prev_lock) else 0.0
                # Tradeable / known when NOTICE_DATE < sig_date -> shift notice_date + 1 trading day so <= sig_ti means strictly NOTICE_DATE < sig_date!
                ti_avail = int(np.searchsorted(dates, nd_s, side="right"))
                if ti_avail < T:
                    evs.append((ti_avail, cur_lock, g5_v, qoq))
        if evs:
            top10_events[jj] = evs

    # 2. CSRC Pure Outsider timeline
    csrc_outsider = np.zeros((T, N), dtype=np.int8)
    if CSRC_PIT_CSV.exists():
        cs_df = pd.read_csv(CSRC_PIT_CSV, usecols=["sec_code", "industry", "start_date"], dtype=str).fillna("")
        cs_df["sd"] = cs_df["start_date"].str[:10]
        if end_cutoff:
            cs_df = cs_df[cs_df["sd"] <= end_cutoff]
        by_j: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for r in cs_df.itertuples(index=False):
            jj = c2j.get(str(r.sec_code).strip().zfill(6))
            if jj is None:
                continue
            ti_s = int(np.searchsorted(dates, r.sd, side="left"))
            if ti_s < T:
                by_j[jj].append((ti_s, 1 if str(r.industry).strip() in CSRC_PURE_OUTSIDER else 0))
        for jj, lst in by_j.items():
            lst.sort(key=lambda x: x[0])
            for idx_k, (ts, val) in enumerate(lst):
                hi_ti = lst[idx_k + 1][0] if idx_k + 1 < len(lst) else T
                csrc_outsider[ts:hi_ti, jj] = val

    # 3. KPL 8Y Elo & in20d
    kpl_8y = _compute_kpl_8y_elo_and_in20d(d)
    # Historical 1Y & 3Y max streak matrix (strictly lagged <= sig_ti - 2!)
    st_f = d["streak"].astype(np.float32)
    max_streak_1y = pd.DataFrame(st_f).rolling(250, min_periods=1).max().to_numpy(dtype=np.int16)
    max_streak_3y = pd.DataFrame(st_f).rolling(750, min_periods=1).max().to_numpy(dtype=np.int16)
    # 5d regulatory notice count across A-shares (4to5 / HighDragon ex_reg5!)
    mkt_reg_1d = np.zeros(T, dtype=np.int32)
    for r_arr in d["reg_dt_by_code"].values():
        for ts_s in r_arr:
            dt_s = str(ts_s)[:10]
            hh = str(ts_s)[11:19] if len(str(ts_s)) >= 19 else "00:00:00"
            ti_r = d2i.get(dt_s)
            if ti_r is not None:
                if hh >= "14:45:00" and ti_r + 1 < T:
                    mkt_reg_1d[ti_r + 1] += 1
                else:
                    mkt_reg_1d[ti_r] += 1
    mkt_reg_5d = pd.Series(mkt_reg_1d).rolling(5, min_periods=1).sum().to_numpy(dtype=np.int32)

    print("[500Vec Ctx 2/4] Fund holdings, Top50 PM consensus, Fundamentals/Preannounce/Broker...", flush=True)
    # 4. Public Fund Holdings PIT (by j sorted by pit_avail_ti)
    fh_df = pd.read_parquet(
        FUND_HOLD_PARQ,
        columns=["code", "pit_avail_date", "fund_cnt", "hold_pct_float", "fund_cnt_qoq", "hold_pct_float_qoq"],
    )
    fh_df["dt"] = fh_df["pit_avail_date"].astype(str).str[:10]
    if end_cutoff:
        fh_df = fh_df[fh_df["dt"] <= end_cutoff]
    fh_df = fh_df.sort_values(["code", "dt"])
    fund_events: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6_g, grp in fh_df.groupby("code"):
        jj = c2j.get(str(c6_g).zfill(6))
        if jj is None: continue
        tis = np.searchsorted(dates, grp["dt"].to_numpy(), side="left")
        m_v = tis < T
        if m_v.any():
            fund_events[jj] = (
                tis[m_v].astype(np.int32),
                grp["fund_cnt"].fillna(0).to_numpy(dtype=np.float32)[m_v],
                grp["hold_pct_float"].fillna(0).to_numpy(dtype=np.float32)[m_v],
                grp["fund_cnt_qoq"].fillna(0).to_numpy(dtype=np.float32)[m_v],
                grp["hold_pct_float_qoq"].fillna(0).to_numpy(dtype=np.float32)[m_v],
            )
    del fh_df

    # 5. Top50 Star PM Consensus (strictly pool_type=='prev_year_top50_pit', pit_avail_date <= sig_date)
    pm_df = pd.read_parquet(
        TOP50_PM_PARQ,
        columns=["pool_type", "pit_avail_date", "stock_code", "n_top_pm_hold", "n_top_pm_new_entry", "n_top_pm_heavy_add"],
    )
    pm_df = pm_df[pm_df["pool_type"] == "prev_year_top50_pit"].copy()
    pm_df["dt"] = pm_df["pit_avail_date"].astype(str).str[:10]
    if end_cutoff:
        pm_df = pm_df[pm_df["dt"] <= end_cutoff]
    pm_df = pm_df.sort_values(["stock_code", "dt"])
    pm_events: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6_g, grp in pm_df.groupby("stock_code"):
        jj = c2j.get(str(c6_g).zfill(6))
        if jj is None: continue
        tis = np.searchsorted(dates, grp["dt"].to_numpy(), side="left")
        m_v = tis < T
        if m_v.any():
            holds = grp["n_top_pm_hold"].fillna(0).to_numpy(dtype=np.float32)[m_v]
            prev4 = pd.Series(holds).shift(1).rolling(4, min_periods=1).max().fillna(0.0).to_numpy(dtype=np.float32)
            pm_events[jj] = (
                tis[m_v].astype(np.int32), holds,
                grp["n_top_pm_new_entry"].fillna(0).to_numpy(dtype=np.float32)[m_v],
                grp["n_top_pm_heavy_add"].fillna(0).to_numpy(dtype=np.float32)[m_v],
                prev4,
            )
    del pm_df

    # 6. Fundamentals PIT (WEIGHTAVG_ROE, YSTZ, SJLTZ, XSMLL)
    fd_df = pd.read_parquet(
        FUND_PIT_PARQ,
        columns=["SECURITY_CODE", "NOTICE_DATE", "WEIGHTAVG_ROE", "YSTZ", "SJLTZ", "XSMLL"],
    )
    fd_df["dt"] = fd_df["NOTICE_DATE"].astype(str).str[:10]
    if end_cutoff:
        fd_df = fd_df[fd_df["dt"] <= end_cutoff]
    fd_df = fd_df.sort_values(["SECURITY_CODE", "dt"])
    fund_pit_events: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for c6_g, grp in fd_df.groupby("SECURITY_CODE"):
        jj = c2j.get(str(c6_g).zfill(6))
        if jj is None: continue
        tis = np.searchsorted(dates, grp["dt"].to_numpy(), side="left")
        m_v = tis < T
        if m_v.any():
            fund_pit_events[jj] = (
                tis[m_v].astype(np.int32),
                grp["WEIGHTAVG_ROE"].fillna(0).to_numpy(dtype=np.float32)[m_v],
                grp["YSTZ"].fillna(0).to_numpy(dtype=np.float32)[m_v],
                grp["SJLTZ"].fillna(0).to_numpy(dtype=np.float32)[m_v],
                grp["XSMLL"].fillna(0).to_numpy(dtype=np.float32)[m_v],
            )
    del fd_df

    # 7. Earnings Preannouncement (pos vs neg trailing 30d strictly NOTICE_DATE <= sig_date)
    pre_pos = np.zeros((T, N), dtype=np.float32)
    pre_neg = np.zeros((T, N), dtype=np.float32)
    pa_df = pd.read_parquet(PREANN_PARQ, columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_TYPE"])
    pa_df["dt"] = pa_df["NOTICE_DATE"].astype(str).str[:10]
    pa_df = pa_df[pa_df["dt"] >= "2020-06-01"]
    if end_cutoff:
        pa_df = pa_df[pa_df["dt"] <= end_cutoff]
    for r in pa_df.itertuples(index=False):
        jj = c2j.get(str(r.SECURITY_CODE).zfill(6))
        if jj is None: continue
        ti_p = int(np.searchsorted(dates, r.dt, side="left"))
        if ti_p >= T: continue
        pt = str(r.PREDICT_TYPE or "")
        if any(w in pt for w in ("预增", "略增", "扭亏", "续盈")): pre_pos[ti_p, jj] += 1.0
        elif any(w in pt for w in ("预减", "略减", "首亏", "续亏", "增亏", "减盈")): pre_neg[ti_p, jj] += 1.0
    pre_pos_30d = pd.DataFrame(pre_pos).rolling(30, min_periods=1).sum().to_numpy(dtype=np.float32)
    pre_neg_30d = pd.DataFrame(pre_neg).rolling(30, min_periods=1).sum().to_numpy(dtype=np.float32)
    del pa_df

    # 8. Broker Reports 5Y PIT (strictly publish_date < sig_date -> shift right!)
    brk_cnt = np.zeros((T, N), dtype=np.float32)
    brk_first = np.zeros((T, N), dtype=np.float32)
    brk_up = np.zeros((T, N), dtype=np.float32)
    brk_df = pd.read_parquet(BROKER_PARQ, columns=["publish_date", "code", "rating_change_label", "is_first_coverage"])
    brk_df["dt"] = brk_df["publish_date"].astype(str).str[:10]
    brk_df = brk_df[brk_df["dt"] >= "2020-06-01"]
    if end_cutoff:
        brk_df = brk_df[brk_df["dt"] <= end_cutoff]
    for r in brk_df.itertuples(index=False):
        jj = c2j.get(str(r.code).zfill(6))
        if jj is None: continue
        ti_b = int(np.searchsorted(dates, r.dt, side="right"))  # strictly publish_date < sig_date
        if ti_b < T:
            brk_cnt[ti_b, jj] += 1.0
            if pd.notna(r.is_first_coverage) and int(r.is_first_coverage) == 1: brk_first[ti_b, jj] += 1.0
            if "调高" in str(r.rating_change_label or "") or "首次" in str(r.rating_change_label or ""): brk_up[ti_b, jj] += 1.0
    brk_cov_30d = pd.DataFrame(brk_cnt).rolling(30, min_periods=1).sum().to_numpy(dtype=np.float32)
    brk_cov_60d = pd.DataFrame(brk_cnt).rolling(60, min_periods=1).sum().to_numpy(dtype=np.float32)
    brk_first_30d = pd.DataFrame(brk_first).rolling(30, min_periods=1).sum().to_numpy(dtype=np.float32)
    brk_up_30d = pd.DataFrame(brk_up).rolling(30, min_periods=1).sum().to_numpy(dtype=np.float32)
    del brk_df

    print("[500Vec Ctx 3/4] Loading RD050 ETF + Policy Bottom & W1B LLM Rescue Panels...", flush=True)
    # 9. Sector ETF daily panel (T x K canonical themes, forward-filled <=5d at end)
    etf_df = pd.read_parquet(ETF_PARQ, columns=["dt", "grp", "pit_eligible", "close_qfq", "prev_close_qfq", "etf_ret_5d", "etf_open_ex_1000"])
    etf_df = etf_df[(etf_df["dt"] >= "2020-01-01") & (etf_df["pit_eligible"] == True)].copy()
    if end_cutoff:
        etf_df = etf_df[etf_df["dt"] <= end_cutoff]
    etf_df["r1"] = np.where(etf_df["prev_close_qfq"] > 0, etf_df["close_qfq"] / etf_df["prev_close_qfq"] - 1.0, 0.0)
    etf_g = etf_df.groupby(["dt", "grp"], as_index=False).agg(r1=("r1", "mean"), r5=("etf_ret_5d", "mean"), ex1k=("etf_open_ex_1000", "mean"))
    grp_names = sorted(etf_g["grp"].unique())
    g2idx = {g: i for i, g in enumerate(grp_names)}
    etf_r1_m = np.full((T, len(grp_names)), np.nan, dtype=np.float32)
    etf_r5_m = np.full((T, len(grp_names)), np.nan, dtype=np.float32)
    for r in etf_g.itertuples(index=False):
        ti_e, gi = d2i.get(str(r.dt)), g2idx.get(str(r.grp))
        if ti_e is not None and gi is not None:
            etf_r1_m[ti_e, gi] = float(r.r1)
            etf_r5_m[ti_e, gi] = float(r.r5)
    etf_r1_m = pd.DataFrame(etf_r1_m).ffill(limit=5).fillna(0.0).to_numpy(dtype=np.float32)
    etf_r5_m = pd.DataFrame(etf_r5_m).ffill(limit=5).fillna(0.0).to_numpy(dtype=np.float32)
    th_etf_gi = np.array([g2idx.get(THEME_TO_ETF_GRP.get(th, "broad"), g2idx.get("broad", 0)) for th in d["themes"]], dtype=np.int32)
    del etf_df, etf_g

    # 10. Policy Bottom & W1B Market Panel (aligned to dates, ffill limit=5 for tail <= 2026-12-01)
    pb_cols = ["date", "pct_above_ma20", "me_eod_is_rescue_5d", "me_eod_is_hard_rescue_20d", "days_since_hard_rescue", "fn_eod_rescue_pz_z20"]
    pb_df = pd.read_parquet(POLICY_BTM_PARQ, columns=pb_cols)
    pb_df["date"] = pb_df["date"].astype(str).str[:10]
    if end_cutoff: pb_df = pb_df[pb_df["date"] <= end_cutoff]
    pb_df = pb_df.set_index("date").reindex(dates).ffill(limit=5).fillna(0.0)

    w1_cols = ["date", "S2_4Gate_H60_w", "llm_is_rescue_1d", "llm_is_rescue_5d", "llm_is_rescue_10d", "llm_is_strong_rescue_5d", "llm_sc_tech_innovation_support_1d", "w1b_amt_ratio20", "w1b_dt_converge_ratio"]
    w1_df = pd.read_parquet(W1B_PARQ, columns=w1_cols)
    w1_df["date"] = w1_df["date"].astype(str).str[:10]
    if end_cutoff: w1_df = w1_df[w1_df["date"] <= end_cutoff]
    w1_df = w1_df.set_index("date").reindex(dates).ffill(limit=5).fillna(0.0)

    print("[500Vec Ctx 4/4] Building normalized Alt-Text & O(1) Flash News matrices...", flush=True)
    alt = _build_alt_text_matrices(d, end_cutoff=end_cutoff)
    fn_m = _build_flash_news_matrices(d, end_cutoff=end_cutoff)

    ctx500 = {
        "top10_events": top10_events, "csrc_outsider": csrc_outsider,
        "max_streak_1y": max_streak_1y, "max_streak_3y": max_streak_3y, "mkt_reg_5d": mkt_reg_5d,
        **kpl_8y,
        "fund_events": fund_events, "pm_events": pm_events, "fund_pit_events": fund_pit_events,
        "pre_pos_30d": pre_pos_30d, "pre_neg_30d": pre_neg_30d,
        "brk_cov_30d": brk_cov_30d, "brk_cov_60d": brk_cov_60d, "brk_first_30d": brk_first_30d, "brk_up_30d": brk_up_30d,
        "etf_r1_m": etf_r1_m, "etf_r5_m": etf_r5_m, "th_etf_gi": th_etf_gi,
        "pb_panel": {c: pb_df[c].to_numpy(dtype=np.float32) for c in pb_cols[1:]},
        "w1_panel": {c: w1_df[c].to_numpy(dtype=np.float32) for c in w1_cols[1:]},
        **alt, **fn_m,
    }
    with open(cpath, "wb") as f:
        pickle.dump(ctx500, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[500Vec Ctx Done] Built in {time.time() - t0:.1f}s.", flush=True)
    return ctx500


def _compute_rd051_for_candidates(df: pd.DataFrame, d: dict[str, Any]) -> dict[str, np.ndarray]:
    """
    Strictly causal RD051 self-pattern memory per candidate row (ti, j),
    looking ONLY at stock j's historical 20cm >=10% / ZT bars at t_h <= ti - 4 (so t_h + 3 < ti!).
    """
    n = len(df)
    sig_ti = df["sig_ti"].to_numpy(dtype=np.int32)
    jj = df["j"].to_numpy(dtype=np.int32)
    ret1, ac_ff, is_zt, vol_r = d["ret1"], d["adj_close_ff"], d["is_zt"], d["vol_ma20_ratio"]
    pos60, ht = d["pos60"], d["has_trade"]
    T, N = d["T"], d["N"]

    # Precompute past >=10% bars per j that appear in candidate pool
    uniq_js = np.unique(jj)
    big_bars_by_j: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    zt_tis_by_j: dict[int, np.ndarray] = {}
    for j_col in uniq_js:
        zt_tis = np.flatnonzero(is_zt[:, j_col] & ht[:, j_col])
        zt_tis_by_j[int(j_col)] = zt_tis
        big_tis = np.flatnonzero((ret1[:, j_col] >= 0.098) & ht[:, j_col] & (d["days_listed"][:, j_col] >= 20))
        big_tis = big_tis[big_tis < T - 3]
        if len(big_tis) == 0:
            continue
        r_next1 = ac_ff[big_tis + 1, j_col] / np.maximum(ac_ff[big_tis, j_col], 1e-6) - 1.0
        r_next3 = ac_ff[big_tis + 3, j_col] / np.maximum(ac_ff[big_tis, j_col], 1e-6) - 1.0
        feats = np.column_stack([
            np.nan_to_num(ret1[big_tis, j_col], nan=0.10),
            np.clip(np.nan_to_num(vol_r[big_tis, j_col], nan=1.5), 0.2, 8.0) / 4.0,
            np.nan_to_num(pos60[big_tis, j_col], nan=0.5),
        ]).astype(np.float32)
        big_bars_by_j[int(j_col)] = (big_tis.astype(np.int32), r_next1.astype(np.float32), r_next3.astype(np.float32), feats, (r_next1 <= -0.05).astype(np.float32))

    cnt_3y = np.zeros(n, dtype=np.float32)
    cool_zt = np.full(n, 250.0, dtype=np.float32)
    eb_n1 = np.zeros(n, dtype=np.float32)
    eb_n3 = np.zeros(n, dtype=np.float32)
    eb_wr = np.full(n, 0.5, dtype=np.float32)
    eb_dam = np.full(n, 0.2, dtype=np.float32)
    knn5_n3 = np.zeros(n, dtype=np.float32)

    q_r1 = np.nan_to_num(ret1[sig_ti, jj], nan=0.05)
    q_vr = np.clip(np.nan_to_num(vol_r[sig_ti, jj], nan=1.5), 0.2, 8.0) / 4.0
    q_p60 = np.nan_to_num(pos60[sig_ti, jj], nan=0.5)

    for idx_i in range(n):
        j_i, t_i = int(jj[idx_i]), int(sig_ti[idx_i])
        zts = zt_tis_by_j.get(j_i)
        if zts is not None and len(zts):
            p_z = int(np.searchsorted(zts, t_i, side="left")) - 1
            if p_z >= 0:
                cool_zt[idx_i] = float(min(250, t_i - int(zts[p_z])))
        bb = big_bars_by_j.get(j_i)
        if bb is None:
            continue
        b_tis, rn1, rn3, fmat, dam = bb
        hi_cut = t_i - 4  # strictly t_h + 3 <= t_i - 1 (no lookahead!)
        hi_pos = int(np.searchsorted(b_tis, hi_cut, side="right"))
        if hi_pos <= 0:
            continue
        lo_3y = int(np.searchsorted(b_tis[:hi_pos], max(0, t_i - 750), side="left"))
        sub_n = hi_pos - lo_3y
        cnt_3y[idx_i] = float(sub_n)
        if sub_n > 0:
            m_prior = 5.0
            eb_n1[idx_i] = float(np.sum(rn1[lo_3y:hi_pos]) / (sub_n + m_prior))
            eb_n3[idx_i] = float(np.sum(rn3[lo_3y:hi_pos]) / (sub_n + m_prior))
            eb_wr[idx_i] = float((np.sum(rn1[lo_3y:hi_pos] > 0) + 0.5 * m_prior) / (sub_n + m_prior))
            eb_dam[idx_i] = float((np.sum(dam[lo_3y:hi_pos]) + 0.2 * m_prior) / (sub_n + m_prior))
            qv = np.array([q_r1[idx_i], q_vr[idx_i], q_p60[idx_i]], dtype=np.float32)
            diff = fmat[lo_3y:hi_pos] - qv[None, :]
            d2 = np.sum(diff * diff, axis=1)
            k_pick = np.argsort(d2)[:5]
            knn5_n3[idx_i] = float(np.mean(rn3[lo_3y:hi_pos][k_pick]))

    return {
        "d12_self_big10_cnt_3y": cnt_3y,
        "d12_self_cool_days_zt": cool_zt,
        "d12_self_eb_next1d_ret": eb_n1,
        "d12_self_eb_next3d_ret": eb_n3,
        "d12_self_eb_next1d_wr": eb_wr,
        "d12_self_eb_damian_rate": eb_dam,
        "d12_self_knn5_next3d_ret": knn5_n3,
        "d12_self_is_first_big10": (cnt_3y == 0).astype(np.float32),
    }


def enrich_500plus(
    df_base: pd.DataFrame, dims_base: dict[str, list[str]],
    d: dict[str, Any], base_ctx: dict[str, Any], ctx500: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Enrich base 287 factors with D10..D14 to reach 550+ strictly PIT unique factor vectors."""
    t0 = time.time()
    n = len(df_base)
    sig_ti = df_base["sig_ti"].to_numpy(dtype=np.int32)
    buy_ti = df_base["buy_ti"].to_numpy(dtype=np.int32)
    jj = df_base["j"].to_numpy(dtype=np.int32)
    kk = df_base["theme_k"].to_numpy(dtype=np.int32)
    is_eod = (df_base["buy_mode"].to_numpy() == "EOD")
    lag_ti = np.where(is_eod, np.maximum(0, sig_ti - 1), sig_ti)
    pre_ti = np.maximum(0, sig_ti - 1)

    dims: dict[str, list[str]] = {k: list(v) for k, v in dims_base.items()}
    for dk in (
        "D10_EightStrat_ChipSeat",
        "D11_V33_SectorLeader_Fund_ETF",
        "D12_RD034_049_051_Policy_Fund",
        "D13_AltText_AntiDrift",
        "D14_VecTransforms_Interact",
    ):
        dims[dk] = []

    f: dict[str, np.ndarray] = {}

    def get_col(cname: str) -> np.ndarray:
        return f[cname] if cname in f else df_base[cname].to_numpy(dtype=np.float32)

    def add(dim_k: str, name: str, arr: Any) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float32)
        a = np.where(np.isfinite(a), a, 0.0).astype(np.float32)
        f[name] = a
        if name not in dims[dim_k]:
            dims[dim_k].append(name)
        return a

    # --- D10: 8 Active V23 Strategies (Chip Lockup, Headroom, LHB Seats, KPL Elo, CSRC Outsider) ---
    lock_pct = np.full(n, 40.0, dtype=np.float32)
    lock_known = np.zeros(n, dtype=np.float32)
    ge5_ratio = np.zeros(n, dtype=np.float32)
    lock_qoq = np.zeros(n, dtype=np.float32)
    t10_evs = ctx500["top10_events"]
    t10_tis = {j_k: [e[0] for e in evs] for j_k, evs in t10_evs.items()}
    for idx_i in range(n):
        j_int = int(jj[idx_i])
        evs = t10_evs.get(j_int)
        if evs:
            pos = bisect.bisect_right(t10_tis[j_int], int(sig_ti[idx_i])) - 1
            if pos >= 0:
                _, lp, g5, qoq = evs[pos]
                lock_pct[idx_i] = lp; lock_known[idx_i] = 1.0; ge5_ratio[idx_i] = g5; lock_qoq[idx_i] = qoq
    fmv = get_col("d4_fmv_yi")
    amt_w = get_col("d4_amt_wan")
    rfm = fmv * np.clip(1.0 - lock_pct / 100.0, 0.05, 1.0)
    rturn = np.where(rfm > 0.1, amt_w / (rfm * 1e4) * 100.0, 0.0)
    add("D10_EightStrat_ChipSeat", "d10_lock_pct", lock_pct)
    add("D10_EightStrat_ChipSeat", "d10_lock_known", lock_known)
    add("D10_EightStrat_ChipSeat", "d10_ge5_ratio", ge5_ratio)
    add("D10_EightStrat_ChipSeat", "d10_lock_qoq_chg", lock_qoq)
    add("D10_EightStrat_ChipSeat", "d10_real_fmv_yi", rfm)
    add("D10_EightStrat_ChipSeat", "d10_real_turn_pct", rturn)
    add("D10_EightStrat_ChipSeat", "d10_lock_ge45", lock_pct >= 45.0)
    add("D10_EightStrat_ChipSeat", "d10_lock_ge50", lock_pct >= 50.0)
    add("D10_EightStrat_ChipSeat", "d10_real_fmv_le20", rfm <= 20.0)
    add("D10_EightStrat_ChipSeat", "d10_real_fmv_12_35", (rfm >= 12.0) & (rfm <= 35.0))
    add("D10_EightStrat_ChipSeat", "d10_lock_or_rfm_ge45", (lock_pct >= 45.0) | (rfm >= 45.0))

    # 3d 30% & 10d 100% & 30d 200% headroom vs sz399107
    sz_a = d["sz_a_idx"]
    ti_m3 = np.maximum(0, sig_ti - 3)
    ti_m10 = np.maximum(0, sig_ti - 10)
    ti_m30 = np.maximum(0, sig_ti - 30)
    sz_r3 = sz_a[sig_ti] / np.maximum(sz_a[ti_m3], 1e-6) - 1.0
    sz_r10 = sz_a[sig_ti] / np.maximum(sz_a[ti_m10], 1e-6) - 1.0
    sz_r30 = sz_a[sig_ti] / np.maximum(sz_a[ti_m30], 1e-6) - 1.0
    stk_r30 = d["adj_close_ff"][sig_ti, jj] / np.maximum(d["adj_close_ff"][ti_m30, jj], 1e-6) - 1.0
    dist_3d30 = 0.30 - (get_col("d3_r3_sig") - sz_r3)
    dist_10d100 = 1.00 - (d["r10"][sig_ti, jj] - sz_r10)
    dist_30d200 = 2.00 - (stk_r30 - sz_r30)
    add("D10_EightStrat_ChipSeat", "d10_dist_3d30", dist_3d30)
    add("D10_EightStrat_ChipSeat", "d10_dist_3d30_ge10", dist_3d30 >= 0.10)
    add("D10_EightStrat_ChipSeat", "d10_dist_10d100", dist_10d100)
    add("D10_EightStrat_ChipSeat", "d10_dist_30d200", dist_30d200)
    add("D10_EightStrat_ChipSeat", "d10_zt60d_ge2", get_col("d3_zt_cnt_60d") >= 2.0)
    add("D10_EightStrat_ChipSeat", "d10_price_le20", get_col("d4_close_raw") <= 20.0)
    add("D10_EightStrat_ChipSeat", "d10_price_gt35", get_col("d4_close_raw") > 35.0)
    add("D10_EightStrat_ChipSeat", "d10_turn_25_65", (get_col("d4_turn_pct") >= 2.5) & (get_col("d4_turn_pct") <= 15.0))

    # Separated LHB seats (strictly lagged!)
    add("D10_EightStrat_ChipSeat", "d10_lhb_top_yz_5d", base_ctx["lhb_top_yz_5d"][lag_ti, jj])
    add("D10_EightStrat_ChipSeat", "d10_lhb_top_yz_net5", base_ctx["lhb_top_yz_net5"][lag_ti, jj])
    add("D10_EightStrat_ChipSeat", "d10_lhb_surf_5d", base_ctx["lhb_surf_5d"][lag_ti, jj])
    add("D10_EightStrat_ChipSeat", "d10_lhb_qb_5d", base_ctx["lhb_qb_5d"][lag_ti, jj])
    add("D10_EightStrat_ChipSeat", "d10_lhb_qs_5d", base_ctx["lhb_qs_5d"][lag_ti, jj])
    add("D10_EightStrat_ChipSeat", "d10_lhb_inst_net5", base_ctx["lhb_inst_net5"][lag_ti, jj])
    add("D10_EightStrat_ChipSeat", "d10_lhb_inst_sell5", base_ctx["lhb_inst_sell5"][lag_ti, jj])
    add("D10_EightStrat_ChipSeat", "d10_lhb_lhasa_ratio", base_ctx["lhb_lhasa_ratio"][lag_ti, jj])
    add("D10_EightStrat_ChipSeat", "d10_lhb_tot_net", base_ctx["lhb_tot_net"][lag_ti, jj])
    add("D10_EightStrat_ChipSeat", "d10_qu_no_lhasa", (f["d10_lhb_qb_5d"] >= 1.0) & (get_col("d7_lhb_lh_5d") <= 1.0))
    add("D10_EightStrat_ChipSeat", "d10_smart_minus_lhasa", f["d10_lhb_top_yz_net5"] + f["d10_lhb_inst_net5"] - f["d10_lhb_lhasa_ratio"] * 5000.0)

    # KPL 8Y Elo, dying pulse, filtered in20d, CSRC outsider, calendar & monster memory
    add("D10_EightStrat_ChipSeat", "d10_kpl_elo_5d", ctx500["stk_elo_5d"][lag_ti, jj])
    add("D10_EightStrat_ChipSeat", "d10_kpl_elo_ge105", f["d10_kpl_elo_5d"] >= 105.0)
    add("D10_EightStrat_ChipSeat", "d10_kpl_elo_le95", f["d10_kpl_elo_5d"] <= 95.0)
    add("D10_EightStrat_ChipSeat", "d10_kpl_elo_ge135", f["d10_kpl_elo_5d"] >= 135.0)
    add("D10_EightStrat_ChipSeat", "d10_kpl_best_rk5", ctx500["stk_kpl_rk_5d"][lag_ti, jj])
    add("D10_EightStrat_ChipSeat", "d10_kpl_dying_pulse", ctx500["stk_dying_pulse"][lag_ti, jj])
    add("D10_EightStrat_ChipSeat", "d10_kpl_in_5d_lag", ctx500["kpl_in_5d"][lag_ti, jj])
    add("D10_EightStrat_ChipSeat", "d10_kpl_in_20d_lag", ctx500["kpl_in_20d"][lag_ti, jj])
    add("D10_EightStrat_ChipSeat", "d10_csrc_pure_outsider", ctx500["csrc_outsider"][sig_ti, jj])
    add("D10_EightStrat_ChipSeat", "d10_mkt_reg_5d", ctx500["mkt_reg_5d"][sig_ti])
    ti_m2 = np.maximum(0, sig_ti - 2)
    add("D10_EightStrat_ChipSeat", "d10_hist_max_streak_1y", ctx500["max_streak_1y"][ti_m2, jj])
    add("D10_EightStrat_ChipSeat", "d10_hist_max_streak_3y", ctx500["max_streak_3y"][ti_m2, jj])
    add("D10_EightStrat_ChipSeat", "d10_hist_monster_ge5b_1y", f["d10_hist_max_streak_1y"] >= 5.0)
    add("D10_EightStrat_ChipSeat", "d10_hist_monster_ge3b_1y", f["d10_hist_max_streak_1y"] >= 3.0)
    o_raw, l_raw, c_raw = d["open_raw"][sig_ti, jj], d["low_raw"][sig_ti, jj], d["close_raw"][sig_ti, jj]
    add("D10_EightStrat_ChipSeat", "d10_ret_minus_gap", get_col("d3_ret1_sig") - get_col("d3_open_gap_sig"))
    add("D10_EightStrat_ChipSeat", "d10_intraday_dd_pct", np.where(o_raw > 0, l_raw / o_raw - 1.0, 0.0))
    wd = pd.to_datetime(df_base["buy_date"]).dt.weekday.to_numpy(dtype=np.int8)
    add("D10_EightStrat_ChipSeat", "d10_is_monday", wd == 0)
    add("D10_EightStrat_ChipSeat", "d10_is_friday", wd == 4)

    # --- D11: V3.3 S1/S2/S3 Sector Leader, Dark-Horse Sweet Spots, Funds, PM NewFace, ETF ---
    rk20_i = base_ctx["sw2_rk20_int"][sig_ti, jj].astype(np.float32)
    rkel_i = base_ctx["sw2_rk_el_int"][sig_ti, jj].astype(np.float32)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_sw2_rk20_int", rk20_i)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_sw2_rk_el_int", rkel_i)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_sw2_is_top15", rkel_i <= 15.0)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_sw2_darkhorse_16_60", (rk20_i >= 16.0) & (rk20_i <= 60.0))
    add("D11_V33_SectorLeader_Fund_ETF", "d11_sw2_darkhorse_el_16_45", (rkel_i >= 16.0) & (rkel_i <= 45.0))
    add("D11_V33_SectorLeader_Fund_ETF", "d11_double_hot_crowd", (rkel_i <= 15.0) & (f["d10_kpl_best_rk5"] <= 8.0))
    add("D11_V33_SectorLeader_Fund_ETF", "d11_sw2_dd40", base_ctx["sw2_dd40"][sig_ti, jj])
    add("D11_V33_SectorLeader_Fund_ETF", "d11_sw2_dd120", base_ctx["sw2_dd120"][sig_ti, jj])
    add("D11_V33_SectorLeader_Fund_ETF", "d11_sw2_dd120_le22", base_ctx["sw2_dd120"][sig_ti, jj] <= -0.22)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_sw2_r5_s1", get_col("d1_sw2_r5"))
    add("D11_V33_SectorLeader_Fund_ETF", "d11_sw2_d5_breadth", base_ctx["sw2_d5"][sig_ti, jj])
    add("D11_V33_SectorLeader_Fund_ETF", "d11_sw2_sh_ratio", base_ctx["sw2_sh_ratio"][sig_ti, jj])
    add("D11_V33_SectorLeader_Fund_ETF", "d11_sw2_zt5", base_ctx["sw2_zt5"][sig_ti, jj])
    add("D11_V33_SectorLeader_Fund_ETF", "d11_sw2_pab20", base_ctx["sw2_pab20"][sig_ti, jj])
    sw2_inst_v = base_ctx["sw2_inst_l3"][lag_ti, jj]
    add("D11_V33_SectorLeader_Fund_ETF", "d11_sw2_inst_l3_lag", sw2_inst_v)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_sw2_inst_pos", sw2_inst_v > 0.0)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_sw2_inst_neg", sw2_inst_v <= 0.0)

    add("D11_V33_SectorLeader_Fund_ETF", "d11_intra_sw2_r5", base_ctx["intra_sw2_r5"][sig_ti, jj])
    add("D11_V33_SectorLeader_Fund_ETF", "d11_intra_sw2_r20", base_ctx["intra_sw2_r20"][sig_ti, jj])
    add("D11_V33_SectorLeader_Fund_ETF", "d11_intra_sw2_r60", base_ctx["intra_sw2_r60"][sig_ti, jj])
    add("D11_V33_SectorLeader_Fund_ETF", "d11_intra_sw2_brk180", base_ctx["intra_sw2_brk180"][sig_ti, jj])
    outp_v = get_col("d3_ret1_sig") - get_col("d1_sw2_r1")
    add("D11_V33_SectorLeader_Fund_ETF", "d11_r5_ex_sw2", get_col("d3_r5_prev") - get_col("d1_sw2_r5"))
    add("D11_V33_SectorLeader_Fund_ETF", "d11_outp_r1_ex_sw2", outp_v)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_outp_ge150bp", outp_v >= 0.015)

    dsh120_v = base_ctx["dsh120"][sig_ti, jj]
    pos180_v = base_ctx["pos180"][sig_ti, jj]
    brk180_v = base_ctx["brk180"][sig_ti, jj]
    add("D11_V33_SectorLeader_Fund_ETF", "d11_dsh120", dsh120_v)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_dsh120_sweet_25_60", (dsh120_v >= 25.0) & (dsh120_v <= 60.0))
    add("D11_V33_SectorLeader_Fund_ETF", "d11_pos180", pos180_v)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_brk180", brk180_v)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_pos180_sweet_55_88", (pos180_v >= 0.55) & (pos180_v <= 0.88))
    add("D11_V33_SectorLeader_Fund_ETF", "d11_pos180_over92", pos180_v > 0.92)
    wash_bell = np.exp(-((dsh120_v - 42.0) / 25.0) ** 2 - ((pos180_v - 0.65) / 0.25) ** 2)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_d_wash_bell", wash_bell)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_f_vwap_s20", base_ctx["f_vwap_s20"][sig_ti, jj])
    add("D11_V33_SectorLeader_Fund_ETF", "d11_amt20v60", base_ctx["amt20v60"][sig_ti, jj])
    add("D11_V33_SectorLeader_Fund_ETF", "d11_clx_trap", (pos180_v >= 0.70) & (get_col("d3_vol_ma20_ratio") >= 2.2) & (get_col("d3_upper_shadow") >= 0.35))

    # Fund Holdings & Top50 PM
    f_cnt, f_pct, f_qoq, f_pqoq = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    f_evs = ctx500["fund_events"]
    for idx_i in range(n):
        tup = f_evs.get(int(jj[idx_i]))
        if tup is not None:
            pos = int(np.searchsorted(tup[0], sig_ti[idx_i], side="right")) - 1
            if pos >= 0:
                f_cnt[idx_i], f_pct[idx_i], f_qoq[idx_i], f_pqoq[idx_i] = tup[1][pos], tup[2][pos], tup[3][pos], tup[4][pos]
    add("D11_V33_SectorLeader_Fund_ETF", "d11_fund_cnt", f_cnt)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_fund_hold_pct", f_pct)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_fund_cnt_qoq", f_qoq)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_fund_hold_qoq", f_pqoq)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_fh_sweet_qoq", (f_cnt >= 3.0) & (f_cnt <= 80.0) & (f_qoq >= 2.0))
    add("D11_V33_SectorLeader_Fund_ETF", "d11_fh_crowded_ge120", f_cnt >= 120.0)

    pm_hold, pm_new, pm_hadd, pm_p4 = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    p_evs = ctx500["pm_events"]
    for idx_i in range(n):
        tup = p_evs.get(int(jj[idx_i]))
        if tup is not None:
            pos = int(np.searchsorted(tup[0], sig_ti[idx_i], side="right")) - 1
            if pos >= 0:
                pm_hold[idx_i], pm_new[idx_i], pm_hadd[idx_i], pm_p4[idx_i] = tup[1][pos], tup[2][pos], tup[3][pos], tup[4][pos]
    add("D11_V33_SectorLeader_Fund_ETF", "d11_pm_hold_cnt", pm_hold)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_pm_new_entry", pm_new)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_pm_heavy_add", pm_hadd)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_pm_newface_anti_old", (pm_new >= 1.0) & (pm_p4 <= 1.0))
    add("D11_V33_SectorLeader_Fund_ETF", "d11_pm_crowded_ge3", pm_hold >= 3.0)

    etf_gi = ctx500["th_etf_gi"][kk]
    etf_r1 = ctx500["etf_r1_m"][sig_ti, etf_gi]
    etf_r5 = ctx500["etf_r5_m"][sig_ti, etf_gi]
    add("D11_V33_SectorLeader_Fund_ETF", "d11_etf_r1", etf_r1)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_etf_r5", etf_r5)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_stk_ex_etf_1d", get_col("d3_ret1_sig") - etf_r1)
    add("D11_V33_SectorLeader_Fund_ETF", "d11_stk_ex_etf_5d", df_base["r5_sig"].to_numpy(dtype=np.float32) - etf_r5)

    # --- D12: RD034/049 2D Ecology, Policy Bottom & W1B, RD051 Self-Memory, PIT Fundamentals/Preannounce/Broker ---
    zb_ma3 = pd.Series(d["mkt_zb_rate"]).rolling(3, min_periods=1).mean().to_numpy(dtype=np.float32)
    c1k_s = pd.Series(d["csi1000_c"])
    c1k_dd20 = (c1k_s / c1k_s.rolling(20, min_periods=5).max() - 1.0).fillna(0.0).to_numpy(dtype=np.float32)
    zt_pct60 = pd.Series(d["mkt_zt_tot"]).rolling(60, min_periods=10).rank(pct=True).fillna(0.5).to_numpy(dtype=np.float32)
    add("D12_RD034_049_051_Policy_Fund", "d12_hb2_promo", d["hb2_promo"][sig_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_duanban_damian", d["duanban_damian"][sig_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_zb_rate_ma3", zb_ma3[sig_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_zb20_rate", d["zb20_rate"][sig_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_zt_pct60", zt_pct60[sig_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_mkt_b2plus_cnt", d["mkt_b2plus_cnt"][sig_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_mkt_b3plus_cnt", d["mkt_b3plus_cnt"][sig_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_mkt_max_streak", d["max_streak_mkt"][sig_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_mkt_yizi_cnt", d["mkt_yizi_cnt"][sig_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_mkt20_yizi_cnt", d["mkt20_yizi_cnt"][sig_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_mkt_pct_above_ma20", d["mkt_pct_above_ma20"][sig_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_mkt_pct_above_ma5", d["mkt_pct_above_ma5"][sig_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_mkt_dn5_pct", d["mkt_dn5_pct"][sig_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_rd049_x_trend", get_col("d8_csi1000_vs_ma20") + d["mkt_pct_above_ma20"][sig_ti] - 0.5)
    add("D12_RD034_049_051_Policy_Fund", "d12_rd049_y_eco", f["d12_hb2_promo"] - f["d12_duanban_damian"] - f["d12_zb_rate_ma3"])
    add("D12_RD034_049_051_Policy_Fund", "d12_is_red_floor", c1k_dd20[sig_ti] <= -0.11)
    add("D12_RD034_049_051_Policy_Fund", "d12_smb_5d", get_col("d8_csi1000_r5") - get_col("d8_csi300_r5"))
    add("D12_RD034_049_051_Policy_Fund", "d12_smb_20d", get_col("d8_csi1000_r20") - get_col("d8_csi300_r20"))

    # Strictly lag pb_panel & w1_panel by lag_ti (zero 14:55 -> post-close/evening LLM leak!)
    pb_p, w1_p = ctx500["pb_panel"], ctx500["w1_panel"]
    add("D12_RD034_049_051_Policy_Fund", "d12_s2_4gate_on", w1_p["S2_4Gate_H60_w"][lag_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_llm_rescue_1d", w1_p["llm_is_rescue_1d"][lag_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_llm_rescue_5d", w1_p["llm_is_rescue_5d"][lag_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_llm_rescue_10d", w1_p["llm_is_rescue_10d"][lag_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_llm_strong_rescue_5d", w1_p["llm_is_strong_rescue_5d"][lag_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_llm_tech_support", w1_p["llm_sc_tech_innovation_support_1d"][lag_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_fn_rescue_z20", pb_p["fn_eod_rescue_pz_z20"][lag_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_days_since_hard_rescue", pb_p["days_since_hard_rescue"][lag_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_w1b_amt_ratio20", w1_p["w1b_amt_ratio20"][lag_ti])
    add("D12_RD034_049_051_Policy_Fund", "d12_w1b_dt_converge", w1_p["w1b_dt_converge_ratio"][lag_ti])
    mo = pd.to_datetime(df_base["buy_date"]).dt.month.to_numpy(dtype=np.int8)
    add("D12_RD034_049_051_Policy_Fund", "d12_earn_apr_win", (mo == 4) | (mo == 1))

    # RD051 self-pattern memory
    rd51_d = _compute_rd051_for_candidates(df_base, d)
    for k51, v51 in rd51_d.items():
        add("D12_RD034_049_051_Policy_Fund", k51, v51)

    # Fundamentals PIT, Earnings Preannounce, Broker Coverage
    roe_a, rev_a, np_a, gm_a = np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    fd_evs = ctx500["fund_pit_events"]
    for idx_i in range(n):
        tup = fd_evs.get(int(jj[idx_i]))
        if tup is not None:
            pos = int(np.searchsorted(tup[0], sig_ti[idx_i], side="right")) - 1
            if pos >= 0:
                roe_a[idx_i], rev_a[idx_i], np_a[idx_i], gm_a[idx_i] = tup[1][pos], tup[2][pos], tup[3][pos], tup[4][pos]
    add("D12_RD034_049_051_Policy_Fund", "d12_roe_pit", np.clip(roe_a, -50.0, 80.0))
    add("D12_RD034_049_051_Policy_Fund", "d12_rev_yoy_pit", np.clip(rev_a, -80.0, 300.0))
    add("D12_RD034_049_051_Policy_Fund", "d12_np_yoy_pit", np.clip(np_a, -100.0, 500.0))
    add("D12_RD034_049_051_Policy_Fund", "d12_gross_margin_pit", np.clip(gm_a, -20.0, 95.0))
    add("D12_RD034_049_051_Policy_Fund", "d12_pos_preann_30d", ctx500["pre_pos_30d"][sig_ti, jj])
    add("D12_RD034_049_051_Policy_Fund", "d12_neg_preann_30d", ctx500["pre_neg_30d"][sig_ti, jj])
    add("D12_RD034_049_051_Policy_Fund", "d12_brk_cov_30d", ctx500["brk_cov_30d"][sig_ti, jj])
    add("D12_RD034_049_051_Policy_Fund", "d12_brk_cov_60d", ctx500["brk_cov_60d"][sig_ti, jj])
    add("D12_RD034_049_051_Policy_Fund", "d12_brk_first_30d", ctx500["brk_first_30d"][sig_ti, jj])
    add("D12_RD034_049_051_Policy_Fund", "d12_brk_up_30d", ctx500["brk_up_30d"][sig_ti, jj])

    # --- D13: Drift-Proof Alt-Text (Community CS Ranks, Denial-Stripped IR QA, Flash News, Heat CS Ranks) ---
    add("D13_AltText_AntiDrift", "d13_guba_1d_cs", ctx500["gb_1d_cs"][lag_ti, jj])
    add("D13_AltText_AntiDrift", "d13_guba_5d_cs", ctx500["gb_5d_cs"][lag_ti, jj])
    add("D13_AltText_AntiDrift", "d13_guba_20d_cs", ctx500["gb_20d_cs"][lag_ti, jj])
    add("D13_AltText_AntiDrift", "d13_guba_surge_5v60", ctx500["gb_surge_5v60"][lag_ti, jj])
    add("D13_AltText_AntiDrift", "d13_guba_surge_cs", ctx500["gb_surge_cs"][lag_ti, jj])
    add("D13_AltText_AntiDrift", "d13_guba_lurk_awake", (f["d13_guba_20d_cs"] <= 0.45) & (f["d13_guba_surge_5v60"] >= 1.8))
    add("D13_AltText_AntiDrift", "d13_guba_overheat_crowd", f["d13_guba_5d_cs"] >= 0.90)
    add("D13_AltText_AntiDrift", "d13_guba_price_lag_div", (f["d13_guba_surge_5v60"] >= 1.5) & (get_col("d3_r5_prev") <= 0.03))
    add("D13_AltText_AntiDrift", "d13_xq_5d_cs", ctx500["xq_5d_cs"][lag_ti, jj])
    add("D13_AltText_AntiDrift", "d13_comm_tot_5d_cs", ctx500["comm_tot_5d_cs"][lag_ti, jj])

    add("D13_AltText_AntiDrift", "d13_ir_pos_10d", ctx500["ir_pos_10d"][sig_ti, jj])
    add("D13_AltText_AntiDrift", "d13_ir_pos_20d", ctx500["ir_pos_20d"][sig_ti, jj])
    add("D13_AltText_AntiDrift", "d13_ir_pos_60d", ctx500["ir_pos_60d"][sig_ti, jj])
    add("D13_AltText_AntiDrift", "d13_ir_den_20d", ctx500["ir_den_20d"][sig_ti, jj])
    add("D13_AltText_AntiDrift", "d13_ir_den_60d", ctx500["ir_den_60d"][sig_ti, jj])
    add("D13_AltText_AntiDrift", "d13_ir_qa_10d", ctx500["ir_qa_10d"][sig_ti, jj])
    add("D13_AltText_AntiDrift", "d13_ir_qa_60d", ctx500["ir_qa_60d"][sig_ti, jj])
    add("D13_AltText_AntiDrift", "d13_ir_qa_surge_10v60", (f["d13_ir_qa_10d"] / 10.0 + 0.01) / (f["d13_ir_qa_60d"] / 60.0 + 0.01))
    add("D13_AltText_AntiDrift", "d13_ir_net_pos_20d", f["d13_ir_pos_20d"] - 2.0 * f["d13_ir_den_20d"])

    add("D13_AltText_AntiDrift", "d13_fn_1d_cs", ctx500["fn_1d_cs"][sig_ti, jj])
    add("D13_AltText_AntiDrift", "d13_fn_3d_cs", ctx500["fn_3d_cs"][sig_ti, jj])
    add("D13_AltText_AntiDrift", "d13_fn_10d_cs", ctx500["fn_10d_cs"][sig_ti, jj])
    add("D13_AltText_AntiDrift", "d13_fn_surge_3v30", ctx500["fn_surge_3v30"][sig_ti, jj])
    add("D13_AltText_AntiDrift", "d13_fn_pos_cat_3d", ctx500["fn_pos_3d"][sig_ti, jj])
    add("D13_AltText_AntiDrift", "d13_fn_pos_cat_10d", ctx500["fn_pos_10d"][sig_ti, jj])
    add("D13_AltText_AntiDrift", "d13_fn_neg_risk_10d", ctx500["fn_neg_10d"][sig_ti, jj])
    add("D13_AltText_AntiDrift", "d13_fn_first_20d", ctx500["fn_first_20d"][sig_ti, jj])
    add("D13_AltText_AntiDrift", "d13_fn_net_cat_10d", f["d13_fn_pos_cat_10d"] - 2.0 * f["d13_fn_neg_risk_10d"])

    hcs = base_ctx["heat_cs_tensor"][lag_ti, kk, :]
    add("D13_AltText_AntiDrift", "d13_heat_z20_cs", hcs[:, 0])
    add("D13_AltText_AntiDrift", "d13_heat_ir_surge_cs", hcs[:, 1])
    add("D13_AltText_AntiDrift", "d13_heat_inst_lead_cs", hcs[:, 2])
    add("D13_AltText_AntiDrift", "d13_heat_inst_minus_ret_cs", hcs[:, 3])
    add("D13_AltText_AntiDrift", "d13_heat_5v60_ratio", get_col("d6_surge_ratio_5d_vs_60d"))

    # --- D14: Vector Transformations (Polarity, Bell Sweet Spots, Within-Day CS Ranks, 2nd/3rd-Order Interactions) ---
    # 1. Negative / Reverse Polarity Vectors (36)
    neg_targets = [
        "d1_sw2_rk5", "d1_sw2_rk20", "d2_drag_min_hr10", "d3_r5_prev", "d3_r10_prev",
        "d3_r20_sig", "d3_pos20", "d3_pos60", "d3_pos120", "d3_dd120", "d3_bias_ma20",
        "d3_bias_ma60", "d3_upper_shadow", "d3_amp_5d", "d4_fmv_yi", "d4_log_fmv",
        "d4_turn_pct", "d4_pb_mrq", "d4_amt_wan", "d5_days_since_ir", "d5_days_since_kpl",
        "d5_n_linked_themes", "d7_lhb_lh_5d", "d8_bj_ew_r20", "d8_mkt_zb_rate",
        "d10_real_fmv_yi", "d10_lhb_lhasa_ratio", "d11_sw2_rk20_int", "d11_pos180",
        "d11_fund_cnt", "d12_duanban_damian", "d12_self_eb_damian_rate",
        "d13_guba_5d_cs", "d13_ir_den_20d", "d13_fn_neg_risk_10d", "d10_kpl_best_rk5",
    ]
    for cname in neg_targets:
        add("D14_VecTransforms_Interact", f"d14_neg_{cname}", -get_col(cname))

    # 2. Bell-Curve Sweet-Spot Proximity Vectors: exp(-((x - c)/s)^2) across core physical domains (44)
    bell_specs = [
        ("fmv_22", "d4_fmv_yi", 22.0, 12.0), ("fmv_32", "d4_fmv_yi", 32.0, 15.0),
        ("rfm_16", "d10_real_fmv_yi", 16.0, 10.0), ("rfm_28", "d10_real_fmv_yi", 28.0, 14.0),
        ("lock_55", "d10_lock_pct", 55.0, 15.0), ("ret1_07", "d3_ret1_sig", 0.07, 0.035),
        ("ret1_10", "d3_ret1_sig", 0.10, 0.045), ("ret1_05", "d3_ret1_sig", 0.05, 0.025),
        ("gap_01", "d3_open_gap_sig", 0.01, 0.025), ("gap_n01", "d3_open_gap_sig", -0.01, 0.025),
        ("turn_05", "d4_turn_pct", 5.0, 3.0), ("turn_08", "d4_turn_pct", 8.0, 4.0),
        ("rturn_12", "d10_real_turn_pct", 12.0, 7.0), ("vol20_22", "d3_vol_ma20_ratio", 2.2, 1.0),
        ("vol20_32", "d3_vol_ma20_ratio", 3.2, 1.4), ("pos20_40", "d3_pos20", 0.40, 0.25),
        ("pos60_35", "d3_pos60", 0.35, 0.22), ("pos60_50", "d3_pos60", 0.50, 0.22),
        ("pos180_65", "d11_pos180", 0.65, 0.20), ("pos180_75", "d11_pos180", 0.75, 0.18),
        ("dsh120_40", "d11_dsh120", 40.0, 20.0), ("dsh120_55", "d11_dsh120", 55.0, 25.0),
        ("bias20_05", "d3_bias_ma20", 0.05, 0.05), ("bias60_02", "d3_bias_ma60", 0.02, 0.08),
        ("r5p_00", "d3_r5_prev", 0.00, 0.06), ("r10p_n04", "d3_r10_prev", -0.04, 0.08),
        ("sw2rk_32", "d11_sw2_rk20_int", 32.0, 18.0), ("sw2rk_24", "d11_sw2_rk_el_int", 24.0, 14.0),
        ("thrk5_88", "d1_th_rk_r5", 0.88, 0.12), ("streak_3", "d1_th_hot_streak", 3.0, 2.0),
        ("drag_4", "d2_drag_streak", 4.0, 2.0), ("hr10_22", "d2_drag_min_hr10", 22.0, 12.0),
        ("elo_115", "d10_kpl_elo_5d", 115.0, 15.0), ("kplrk_10", "d10_kpl_best_rk5", 10.0, 6.0),
        ("zt60_2", "d3_zt_cnt_60d", 2.0, 1.5), ("amt_6500", "d4_amt_wan", 6500.0, 3500.0),
        ("pb_28", "d4_pb_mrq", 2.8, 1.5), ("fund_20", "d11_fund_cnt", 20.0, 15.0),
        ("mktzt_55", "d8_mkt_zt_tot", 55.0, 25.0), ("zb_25", "d8_mkt_zb_rate", 0.25, 0.10),
        ("guba_55", "d13_guba_5d_cs", 0.55, 0.22), ("vwap_03", "d11_f_vwap_s20", 0.03, 0.04),
        ("amt20_13", "d11_amt20v60", 1.3, 0.5), ("dist30_18", "d10_dist_3d30", 0.18, 0.08),
    ]
    for bnm, src_c, ctr, scl in bell_specs:
        v = get_col(src_c)
        add("D14_VecTransforms_Interact", f"d14_bell_{bnm}", np.exp(-((v - ctr) / scl) ** 2))

    # 3. Within-Day Candidate Cross-Sectional Percentile Ranks strictly per sig_ti (zero lookahead!) (36)
    cs_rank_cols = [
        "d1_th_ew_r1", "d1_th_r1_accel", "d1_th_rk_r5", "d1_sw2_r1", "d2_drag_min_hr10",
        "d2_drag_streak", "d3_ret1_sig", "d3_r10_prev", "d3_pos60", "d3_dd120", "d3_clv",
        "d3_vol_ma20_ratio", "d4_fmv_yi", "d4_amt_wan", "d4_turn_pct", "d4_pb_mrq",
        "d7_th_yz_org_3d", "d9_ret_per_turn_x_clv", "d10_lock_pct", "d10_real_fmv_yi",
        "d10_dist_3d30", "d10_smart_minus_lhasa", "d10_kpl_elo_5d", "d11_sw2_rk20_int",
        "d11_sw2_inst_l3_lag", "d11_intra_sw2_r20", "d11_d_wash_bell", "d11_f_vwap_s20",
        "d11_stk_ex_etf_1d", "d12_self_eb_next3d_ret", "d12_np_yoy_pit", "d13_guba_5d_cs",
        "d13_guba_surge_5v60", "d13_ir_net_pos_20d", "d13_fn_net_cat_10d", "d13_heat_inst_lead_cs",
    ]
    sig_s = pd.Series(sig_ti)
    for cname in cs_rank_cols:
        arr_s = pd.Series(get_col(cname))
        add("D14_VecTransforms_Interact", f"d14_csrk_{cname}", arr_s.groupby(sig_s).rank(pct=True).fillna(0.5).to_numpy(dtype=np.float32))

    # 4. 2nd & 3rd-Order Cross-Strategy Orthogonal Interactions (48)
    clv = get_col("d3_clv")
    th_acc = get_col("d1_th_r1_accel")
    th_ew1 = get_col("d1_th_ew_r1")
    w2 = get_col("d2_drag_wave2")
    l_pct = get_col("d10_lock_pct") / 100.0
    dh_bell = f["d14_bell_sw2rk_32"]
    anti_crowd_sw = 1.0 - get_col("d11_double_hot_crowd")
    wash_b = get_col("d11_d_wash_bell")
    ir_clean = np.maximum(0.0, get_col("d13_ir_net_pos_20d"))
    fn_clean = np.maximum(0.0, get_col("d13_fn_net_cat_10d"))
    y20_wr = get_col("d8_yest_zt20_wr")
    eco_ratio = 1.0 - np.clip(get_col("d8_mkt_zb_rate"), 0.0, 0.8)
    r_turn_eff = get_col("d9_ret_per_turn_x_clv")

    inter_list = [
        ("dragon_acc_x_lock_x_clv", th_acc * l_pct * clv),
        ("dragon_w2_x_darkhorse_x_wash", w2 * dh_bell * wash_b),
        ("anti_crowd_x_acc_x_smallrfm", anti_crowd_sw * th_acc / np.maximum(rfm, 5.0)),
        ("darkhorse_sw_x_outp_x_clv", dh_bell * np.maximum(outp_v, 0.0) * clv),
        ("lock50_x_dist3d_x_clv", (l_pct >= 0.45) * np.clip(dist_3d30, 0.0, 0.30) * clv),
        ("sw2inst_x_th_acc_x_wash", np.tanh(sw2_inst_v) * th_acc * wash_b),
        ("sw2dd120_x_ignite_x_lock", (-get_col("d11_sw2_dd120")) * get_col("d3_ret1_sig") * l_pct),
        ("pm_newface_x_th_hot_x_lowpos", get_col("d11_pm_newface_anti_old") * get_col("d1_th_rk_r5") * (1.0 - pos180_v)),
        ("fh_sweet_x_th_acc", get_col("d11_fh_sweet_qoq") * th_acc),
        ("kpl20d_x_darkhorse_x_clv", np.minimum(get_col("d10_kpl_in_20d_lag"), 5.0) * dh_bell * clv),
        ("csrc_outsider_x_th_hot", get_col("d10_csrc_pure_outsider") * get_col("d1_th_rk_r5")),
        ("elo_bell_x_drag_x_lag", f["d14_bell_elo_115"] * get_col("d2_drag_streak") * (-get_col("d3_lag_vs_th5"))),
        ("dying_pulse_x_chase_pen", -get_col("d10_kpl_dying_pulse") * np.maximum(get_col("d3_pos60"), 0.5)),
        ("smart_lhb_x_smallrfm", np.tanh(f["d10_smart_minus_lhasa"] / 5000.0) / np.maximum(rfm, 5.0)),
        ("qu_nolhasa_x_clv", get_col("d10_qu_no_lhasa") * clv),
        ("monster3b_x_wash_x_thacc", get_col("d10_hist_monster_ge3b_1y") * wash_b * th_acc),
        ("rd51_eb3_x_th_hot_x_clv", np.clip(get_col("d12_self_eb_next3d_ret"), -0.1, 0.2) * get_col("d1_th_rk_r5") * clv),
        ("rd51_wr_x_lock", get_col("d12_self_eb_next1d_wr") * l_pct),
        ("ir_clean_x_th_acc_x_small", np.log1p(ir_clean) * th_acc / np.maximum(rfm, 5.0)),
        ("ir_denial_x_pos60_pen", -get_col("d13_ir_den_20d") * get_col("d3_pos60")),
        ("fn_cat_x_wash_x_clv", np.log1p(fn_clean) * wash_b * clv),
        ("guba_lurk_x_th_acc", get_col("d13_guba_lurk_awake") * th_acc),
        ("guba_lag_x_outp", get_col("d13_guba_price_lag_div") * np.maximum(outp_v, 0.0)),
        ("guba_crowd_x_highpos_pen", -get_col("d13_guba_overheat_crowd") * pos180_v),
        ("heat_inst_cs_x_darkhorse", get_col("d13_heat_inst_lead_cs") * dh_bell),
        ("eco_y20wr_x_th_acc", y20_wr * th_acc * eco_ratio),
        ("rd049_y_eco_x_clv", get_col("d12_rd049_y_eco") * clv * th_ew1),
        ("smb5_x_smallrfm_x_acc", get_col("d12_smb_5d") * (20.0 / np.maximum(rfm, 5.0)) * th_acc),
        ("llm_rescue10_x_wash_x_th", np.minimum(get_col("d12_llm_rescue_10d"), 3.0) * wash_b * get_col("d1_th_rk_r5")),
        ("pb_4gate_x_sw2dd", get_col("d12_s2_4gate_on") * (-get_col("d11_sw2_dd120"))),
        ("etf_ex_1d_x_th_acc", np.clip(get_col("d11_stk_ex_etf_1d"), -0.1, 0.2) * th_acc),
        ("etf_r5_x_lag5", get_col("d11_etf_r5") * (-get_col("d3_lag_vs_th5"))),
        ("vwap20_x_amt20v60_x_clv", np.clip(get_col("d11_f_vwap_s20"), -0.2, 0.2) * get_col("d11_amt20v60") * clv),
        ("rturn_eff_x_lock_x_dh", r_turn_eff * l_pct * dh_bell),
        ("csrk_acc_x_csrk_clv_x_csrk_lock", f["d14_csrk_d1_th_r1_accel"] * f["d14_csrk_d3_clv"] * f["d14_csrk_d10_lock_pct"]),
        ("csrk_wash_x_csrk_swinst", f["d14_csrk_d11_d_wash_bell"] * f["d14_csrk_d11_sw2_inst_l3_lag"]),
        ("csrk_rfm_inv_x_csrk_eff", (1.0 - f["d14_csrk_d10_real_fmv_yi"]) * f["d14_csrk_d9_ret_per_turn_x_clv"]),
        ("csrk_ir_x_csrk_fn_x_th", f["d14_csrk_d13_ir_net_pos_20d"] * f["d14_csrk_d13_fn_net_cat_10d"] * f["d14_csrk_d1_th_rk_r5"]),
        ("preann_pos_x_th_acc", get_col("d12_pos_preann_30d") * th_acc),
        ("brk_first_x_wash", get_col("d12_brk_first_30d") * wash_b),
        ("roe_x_smallpb_x_acc", np.clip(get_col("d12_roe_pit"), 0.0, 40.0) / np.maximum(get_col("d4_pb_mrq"), 0.5) * th_acc),
        ("clx_trap_pen", -get_col("d11_clx_trap")),
        ("double_hot_x_highpos_pen", -get_col("d11_double_hot_crowd") * pos180_v),
        ("bell_ret07_x_bell_rfm16_x_clv", f["d14_bell_ret1_07"] * f["d14_bell_rfm_16"] * clv),
        ("bell_dsh40_x_bell_pos65_x_th", f["d14_bell_dsh120_40"] * f["d14_bell_pos180_65"] * get_col("d1_th_rk_r5")),
        ("bell_turn05_x_bell_vol22_x_clv", f["d14_bell_turn_05"] * f["d14_bell_vol20_22"] * clv),
        ("csrk_comp_core", f["d14_csrk_d1_th_r1_accel"] + f["d14_csrk_d3_clv"] + f["d14_csrk_d11_d_wash_bell"] + (1.0 - f["d14_csrk_d10_real_fmv_yi"])),
        ("csrk_comp_anti", (1.0 - f["d14_csrk_d4_pb_mrq"]) + f["d14_csrk_d11_sw2_inst_l3_lag"] + f["d14_csrk_d10_lock_pct"]),
    ]
    for inm, iarr in inter_list:
        add("D14_VecTransforms_Interact", f"d14_int_{inm}", iarr)

    out_df = pd.concat([df_base.reset_index(drop=True), pd.DataFrame(f)], axis=1)
    tot_f = sum(len(v) for v in dims.values())
    print(f"[500+ Enrich Done] {n} rows x {tot_f} total PIT factor vectors across {len(dims)} dims in {time.time() - t0:.1f}s.", flush=True)
    return out_df, dims


def run_500plus_factor_atlas_is(
    df: pd.DataFrame,
    dims: dict[str, list[str]],
    ret_col: str,
    pool_name: str,
    is_lo: str = "2020-08-24",
    is_hi: str = "2023-12-31",
) -> pd.DataFrame:
    """
    Strictly IS (2020-08-24..2023-12-31) vector exploration across ALL 550+ PIT factors:
    - Evaluates Top-20% vs Bottom-80% & Bottom-20% vs Top-80% (plus Bell mid-60% vs tails!)
    - Determines optimal polarity direction: POS / NEG / BELL_U / CONST_DROP
    - Records WR lift, Mean lift, Median lift, Spearman IC, Welch t-stat, and IS year stability (2020-2023).
    Zero OOS/VAL/VAULT leakage!
    """
    work = df[np.isfinite(df[ret_col]) & (df["buy_date"] >= is_lo) & (df["buy_date"] <= is_hi)].copy()
    if work.empty:
        return pd.DataFrame()
    y = work[ret_col].to_numpy(dtype=np.float64)
    yr = work["buy_date"].str[:4].to_numpy()
    base_wr = float((y > 0).mean() * 100.0)
    base_mean = float(y.mean() * 100.0)

    records = []
    for dim_name, fnames in dims.items():
        for fn in fnames:
            x = work[fn].to_numpy(dtype=np.float64)
            uniq = np.unique(x[np.isfinite(x)])
            if len(uniq) < 2 or np.std(x) < 1e-9:
                continue
            is_bin = len(uniq) == 2

            if is_bin:
                m_top = x > float(np.mean(uniq))
                m_bot = ~m_top
                if m_top.sum() < 15 or m_bot.sum() < 15:
                    continue
                t_pos, _ = stats.ttest_ind(y[m_top], y[m_bot], equal_var=False)
                ic_val, _ = stats.spearmanr(x, y)
                best_dir = "POS" if float(y[m_top].mean()) >= float(y[m_bot].mean()) else "NEG"
                m_pick = m_top if best_dir == "POS" else m_bot
                m_rest = ~m_pick
                bell_sp = 0.0
                rule_str = "==1" if best_dir == "POS" else "==0"
            else:
                q80, q20 = float(np.nanpercentile(x, 80)), float(np.nanpercentile(x, 20))
                m_top = x >= q80
                if m_top.sum() < 15 or (~m_top).sum() < 15:
                    m_top = x > float(np.nanmedian(x))
                m_bot = x <= q20
                if m_bot.sum() < 15 or (~m_bot).sum() < 15:
                    m_bot = x < float(np.nanmedian(x))
                if m_top.sum() < 15 or m_bot.sum() < 15:
                    continue
                sp_pos = float(y[m_top].mean() - y[~m_top].mean())
                sp_neg = float(y[m_bot].mean() - y[~m_bot].mean())
                m_mid = (~m_top) & (~m_bot)
                sp_bell = float(y[m_mid].mean() - y[~m_mid].mean()) if m_mid.sum() >= 30 and (~m_mid).sum() >= 30 else -999.0
                ic_val, _ = stats.spearmanr(x, y)

                # Pick dominant effective direction
                t_pos_v, _ = stats.ttest_ind(y[m_top], y[~m_top], equal_var=False)
                t_neg_v, _ = stats.ttest_ind(y[m_bot], y[~m_bot], equal_var=False)
                t_bel_v, _ = stats.ttest_ind(y[m_mid], y[~m_mid], equal_var=False) if sp_bell > -900 else (0.0, 1.0)
                if sp_bell > max(sp_pos, sp_neg) and float(t_bel_v) > max(float(t_pos_v), float(t_neg_v)) + 0.5:
                    best_dir, m_pick, m_rest, rule_str = "BELL_U", m_mid, ~m_mid, f"[{q20:.3f},{q80:.3f}]"
                elif float(t_pos_v) >= float(t_neg_v):
                    best_dir, m_pick, m_rest, rule_str = "POS", m_top, ~m_top, f">={q80:.3f}"
                else:
                    best_dir, m_pick, m_rest, rule_str = "NEG", m_bot, ~m_bot, f"<={q20:.3f}"
                bell_sp = round(sp_bell * 100.0, 2) if sp_bell > -900 else 0.0

            yp, yr_rest = y[m_pick], y[m_rest]
            t_best, p_best = stats.ttest_ind(yp, yr_rest, equal_var=False)
            sp_pp = float((yp.mean() - yr_rest.mean()) * 100.0)
            wr_pick = float((yp > 0).mean() * 100.0)
            wr_rest = float((yr_rest > 0).mean() * 100.0)

            same_yr, n_yr = 0, 0
            for y_s in ("2020", "2021", "2022", "2023"):
                ym = yr == y_s
                mp_y, mr_y = m_pick & ym, m_rest & ym
                if mp_y.sum() >= 5 and mr_y.sum() >= 5:
                    n_yr += 1
                    if y[mp_y].mean() > y[mr_y].mean():
                        same_yr += 1

            records.append({
                "pool": pool_name, "dim": dim_name, "factor": fn, "best_dir": best_dir, "rule_is": rule_str,
                "cov_is_pct": round(float(m_pick.mean() * 100.0), 1),
                "is_pick_mean_pct": round(float(yp.mean() * 100.0), 2),
                "is_pick_med_pct": round(float(np.median(yp) * 100.0), 2),
                "is_pick_wr_pct": round(wr_pick, 1),
                "wr_lift_pp": round(wr_pick - wr_rest, 2),
                "is_spread_pp": round(sp_pp, 2),
                "bell_spread_pp": bell_sp,
                "t_stat": round(float(t_best), 2),
                "p_val": round(float(p_best), 5),
                "is_ic": round(float(ic_val), 4) if np.isfinite(ic_val) else 0.0,
                "is_yr_same_sign": f"{same_yr}/{n_yr}",
                "base_is_mean_pct": round(base_mean, 2),
                "base_is_wr_pct": round(base_wr, 1),
            })

    res = pd.DataFrame(records)
    if not res.empty:
        res = res.sort_values("t_stat", ascending=False).reset_index(drop=True)
    return res






