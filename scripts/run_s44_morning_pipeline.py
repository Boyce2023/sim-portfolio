#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_s44_morning_pipeline.py — One-shot S4.5 09:25 orchestrator, s_high preW1 CB & Arch-C k=1 fallback reporter."""
from __future__ import annotations

import argparse
import contextlib
import datetime
from decimal import Decimal, ROUND_HALF_UP
import importlib
import inspect
import io
import json
import os
import re
import sqlite3
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import cn_trading_calendar as cn_cal  # noqa: E402
import core30_ma5_subaccount_scanner as core30  # noqa: E402
import fast_duli_kayidong_today as kd_mod  # noqa: E402
import fast_s44_abn12_today as abn12  # noqa: E402
import independent_regime_guard as irg  # noqa: E402
import s44_rules_engine as eng  # noqa: E402
import s45_morning_watchlist_helper as wl_helper  # noqa: E402
import s5_regime_engine as s5_eng  # noqa: E402

SIM_DIR = eng.SIM_DIR
ROOT_DIR = eng.ROOT_DIR
OUT_LATEST = SIM_DIR / "data/s44_morning_latest.json"

S45_PRIO_SPEC: dict[str, tuple[float, str]] = {
    "s_5ban": (0.1, "独立五板[2026年7月后有效]"),
    "s_duli_kayidong": (0.2, "独立卡异动[2026年10月后有效]"),
    "s_3to4": (1.0, "三进四[5年常驻]"),
    "s_high": (2.0, "高标首阴[5年常驻]"),
    "s_2to3": (4.0, "二进三[5年常驻]"),
    "s_4to5": (4.5, "四进五[5年常驻]"),
    "s_1to2": (5.0, "一进二[5年常驻]"),
    "s_fangong": (12.0, "反攻[5年常驻]"),
    "s_20cm_l4_v11": (13.1, "20cm深水V1.1[5年常驻]"),
    "s_20cm_l2_inst": (13.2, "20cm真公募[5年常驻·S6 L2_M30]"),
    "s_20cm_l1_lowopen": (13.3, "20cm低开[5年常驻]"),
    "s_abn12": (14.0, "控异动双引擎V3[第2层让路·2025年起·>=1.3T]"),
    "s_duli_20cm": (14.2, "独立20cm[2号副仓·2026年7月后有效]"),
}
_WIDE_LINE_RE = re.compile(
    r"(?:★?宽口径兜底|🟡【?S4\.5\s*宽口径|\[宽兜底k=1|WIDE_K1)"
    r".*?(\b\d{6}\b)\s*([^\s\|\[\(]+)?",
)
_WIDE_RULE_RE = re.compile(r"\b((?:L1|L2|L4|SH|FG|S12|S23|S34|S45)_[A-Za-z0-9_]+)\b")
_WIDE_SCORE_RE = re.compile(r"(?:宽分|score)[=：:\s]*(-?\d+(?:\.\d+)?)")
_SH_CB_CACHE: dict[str, dict[str, Any]] = {}

DATA_SPECS = [
    ("SFC_PQ", SIM_DIR / "data/feature_store/stock_flow_chip_pit.parquet", "pq", "date", "core"),
    ("TABLE2_PQ", SIM_DIR / "data/feature_store/mainline_reflexivity_pit.parquet", "pq", "trade_date", "core"),
    ("CNINFO_DB", SIM_DIR / "data/cninfo_notices_5y_pit.db", "sqlite_notices", "", "core"),
    ("ZDJK_DIR", SIM_DIR / "data/kpl/zdjk", "zdjk", "", "core"),
    ("S44_IDX_CACHE", eng.S44_IDX_CACHE, "idx4", "", "core"),
    ("SEVERE_HIS", eng.SEVERE_HIS, "json_upd", "updated", "core"),
    ("KPL_V2", ROOT_DIR / "news-dashboard/output/kpl_plates_v2.jsonl", "jsonl", "date", "core"),
    ("KPL_JSONL", SIM_DIR / "data/kpl_plates_2018_2026_merged.jsonl", "jsonl", "date", "core"),
    ("TGB_CARD", eng.TGB_CARD_JSON, "json_dt", "target_buy_d", "core"),
    ("TGB_KOL", SIM_DIR / "data/tgb_kol_today_latest.json", "mtime", "", "core"),
    ("NEWS_JSON", SIM_DIR / "backtests_astock2/daily_theme_top5_journal/latest_news_catalyst.json", "json_dt", "date", "core"),
    ("HOLDER_PQ", SIM_DIR / "data/attention_pit/holder_num_pit_2021_2026.parquet", "pq", "pit_avail_date", "core"),
    ("SURVEY_PQ", SIM_DIR / "data/attention_pit/inst_survey_pit_2021_2026.parquet", "pq", "pit_avail_date", "core"),
    ("BROK_PQ", SIM_DIR / "data/a_broker_reports_5y_pit.parquet", "pq", "publish_date", "core"),
    ("ZSXQ_STK_PQ", SIM_DIR / "data/feature_store/zsxq_stock_pit_features.parquet", "pq", "trade_date", "core"),
    ("ZSXQ_THM_PQ", SIM_DIR / "data/feature_store/zsxq_theme_pit_features.parquet", "pq", "trade_date", "core"),
    ("SW_PIT_PQ", eng.SW_PIT_PQ, "pq", "start_date", "slow_fallback"),
    ("FUND_HOLD_PQ", SIM_DIR / "data/a_fund_holdings_pit_2015_2026.parquet", "pq", "pit_avail_date", "slow_fallback"),
    ("IDX5_CACHE_ORIG", eng.IDX5_CACHE, "idx_orig", "", "core"),
    ("ZSXQ_IND_PQ", SIM_DIR / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/zsxq_industry_ts_pit.parquet", "pq", "dt", "slow_fallback"),
    ("EV_L47", SIM_DIR / "backtests_astock2/l47_zsxq_theme_upgrade_20261207/zsxq_pit_theme_events.parquet", "pq", "activation_date", "core"),
    ("EV_DATA", SIM_DIR / "data/zsxq_pit_theme_events.parquet", "pq", "activation_date", "core"),
    ("REG_TOX_PQ", SIM_DIR / "data/pit_reg_tox_notices_5y_complete.parquet", "pq", "pub_datetime_cst", "slow_fallback"),
    ("FLASH_DELTA_PQ", SIM_DIR / "backtests_astock/v3_long_term_strategy/_live_cache/flash_news_delta.parquet", "pq", "pub_datetime_cst", "core"),
    ("HEAT_PIT_PQ", SIM_DIR / "data/pit_flash_ir_industry_heat_2021_2026.parquet", "pq", "trade_date", "slow_fallback"),
    ("FLASH_DB", SIM_DIR / "data/flash_news_5y_pit.db", "sqlite_flash", "", "slow_fallback"),
    ("KPL_5Y", SIM_DIR / "data/kpl_plates_5y_2021_2026_complete.jsonl", "jsonl", "date", "slow_fallback"),
    ("PB_PQ", SIM_DIR / "data/v3_deps/policy_bottom_daily_pit_2016_2026.parquet", "pq", "date", "slow_fallback"),
]


def _last_jsonl_date(fp: Path, key: str) -> str:
    last = ""
    with open(fp, "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                last = ln
    return str(json.loads(last).get(key, ""))[:10] if last else ""


def check_upstream_health(cal: list[str]) -> list[dict[str, Any]]:
    latest_dt = cal[-1]
    cut_2d = cal[max(0, len(cal) - 3)]
    out: list[dict[str, Any]] = []
    for name, path, kind, col, cat in DATA_SPECS:
        rec: dict[str, Any] = {"name": name, "category": cat, "path": str(path), "max_date": "", "status": "RED", "note": ""}
        try:
            if not path.exists():
                rec["note"] = "文件缺失"
                out.append(rec)
                continue
            if kind == "pq":
                mx = pd.read_parquet(path, columns=[col])[col].max()
                rec["max_date"] = str(mx)[:10] if pd.notna(mx) else ""
            elif kind == "sqlite_notices":
                con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
                try:
                    mx = con.execute("SELECT MAX(pub_datetime_cst) FROM notices").fetchone()[0]
                finally:
                    con.close()
                rec["max_date"] = str(mx or "")[:10]
            elif kind == "sqlite_flash":
                con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
                try:
                    mx = con.execute("SELECT MAX(pub_datetime_cst) FROM flash_news").fetchone()[0]
                finally:
                    con.close()
                rec["max_date"] = str(mx or "")[:10]
            elif kind == "zdjk":
                fs = sorted(p.stem for p in path.glob("*.json") if len(p.stem) == 8 and p.stem.isdigit())
                rec["max_date"] = f"{fs[-1][:4]}-{fs[-1][4:6]}-{fs[-1][6:8]}" if fs else ""
                rec["note"] = f"{len(fs)} files"
            elif kind == "idx4":
                raw = json.loads(path.read_text(encoding="utf-8"))
                mins = [max(raw.get(s, {"": 0}).keys()) for s in ("sh000002", "sz399107", "sz399102", "sh000688")]
                rec["max_date"] = min(mins) if mins else ""
                rec["note"] = "4指数齐备(含399102/000688)" if all(s in raw for s in ("sz399102", "sh000688")) else "缺双创指数"
            elif kind == "idx_orig":
                raw = json.loads(path.read_text(encoding="utf-8"))
                miss = [s for s in ("sz399102", "sh000688") if s not in raw]
                rec["max_date"] = max(raw.get("sh000002", {"": 0}).keys())
                if miss:
                    rec["status"] = "RED"
                    rec["note"] = f"缺官方指数 {','.join(miss)} (Wave4B已拦截)"
                    out.append(rec)
                    continue
            elif kind == "json_upd":
                d = json.loads(path.read_text(encoding="utf-8"))
                rec["max_date"] = str(d.get(col, ""))[:10]
                rec["note"] = f"rows={len(d.get('rows', []))}"
            elif kind == "json_dt":
                d = json.loads(path.read_text(encoding="utf-8"))
                rec["max_date"] = str(d.get(col, ""))[:10]
            elif kind == "jsonl":
                rec["max_date"] = _last_jsonl_date(path, col)
            elif kind == "mtime":
                rec["max_date"] = datetime.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")

            md = rec["max_date"]
            if cat == "slow_fallback":
                rec["status"] = "AMBER"
                rec["note"] = rec["note"] or "低频/季报源，已配增量兜底"
            elif not md:
                rec["status"] = "RED"
                rec["note"] = "空日期"
            elif md >= latest_dt:
                rec["status"] = "GREEN"
            elif md >= cut_2d and cat == "core":
                rec["status"] = "AMBER"
                rec["note"] = rec["note"] or f"滞后于最新收盘 {latest_dt}"
            else:
                rec["status"] = "RED"
                rec["note"] = rec["note"] or f"停更/滞后(max={md} vs {latest_dt})"
        except Exception as exc:
            rec["status"] = "RED"
            rec["note"] = f"异常: {exc}"
        out.append(rec)
    return out


def _check_premarket_caches(cal: list[str]) -> list[dict[str, Any]]:
    latest_dt = cal[-1]
    specs = [
        ("cache_1to2", SIM_DIR / "data/1to2_premarket_cache.json", "d1_date", "active"),
        ("cache_2to3", SIM_DIR / "data/2to3_premarket_cache.json", "sig_date", "active"),
        ("cache_3to4", SIM_DIR / "data/3to4_premarket_cache.json", "d3_date", "active"),
        ("cache_4to5", SIM_DIR / "data/4to5_premarket_cache.json", "sig_date", "active"),
        ("cache_high_dragon", SIM_DIR / "data/high_dragon_premarket_cache.json", "as_of_d1", "active"),
        ("cache_pry_retired", SIM_DIR / "data/pry_premarket_cache.json", "sig_date", "retired"),
    ]
    res = []
    for nm, fp, key, role in specs:
        if not fp.exists():
            res.append({"name": nm, "max_date": "", "status": "AMBER" if role == "retired" else "RED", "note": "缺失"})
            continue
        obj = json.loads(fp.read_text(encoding="utf-8"))
        dt = str(obj.get(key) or obj.get("data_as_of_date") or "")[:10]
        if role == "retired":
            res.append({"name": nm, "max_date": dt, "status": "AMBER", "note": "已退役(fast_26q4已摘除)"})
        else:
            st = "GREEN" if dt >= latest_dt else "RED"
            res.append({"name": nm, "max_date": dt, "status": st, "note": "" if st == "GREEN" else f"过期(<{latest_dt})"})
    return res


def _import_script_safe(mod_name: str) -> Any | None:
    try:
        return importlib.import_module(mod_name)
    except Exception:
        return None


class _ThreadLocalStdout:
    def __init__(self, real: Any) -> None:
        self._real = real
        self._tl = threading.local()

    def set_buf(self, buf: io.StringIO | None) -> None:
        self._tl.buf = buf

    def write(self, s: str) -> int:
        b = getattr(self._tl, "buf", None)
        return b.write(s) if b is not None else self._real.write(s)

    def flush(self) -> None:
        b = getattr(self._tl, "buf", None)
        (b if b is not None else self._real).flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


@contextlib.contextmanager
def _capture_stdout_safe():
    buf = io.StringIO()
    cur = sys.stdout
    if isinstance(cur, _ThreadLocalStdout):
        prev = getattr(cur._tl, "buf", None)
        cur.set_buf(buf)
        try:
            yield buf
        finally:
            cur.set_buf(prev)
    else:
        yield buf


def _safe_getattr_call(mod: Any, fn_names: tuple[str, ...], *args: Any, **kwargs: Any) -> Any:
    if mod is None:
        return None
    for name in fn_names:
        fn = getattr(mod, name, None)
        if not callable(fn):
            continue
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            pos_names = [
                p.name for p in params.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            used_pos = args[:len(pos_names)]
            bound_names = set(pos_names[:len(used_pos)])
            f_kw = {k: v for k, v in kwargs.items() if (has_varkw or k in params) and k not in bound_names}
            return fn(*used_pos, **f_kw)
        except Exception:
            continue
    return None


def _parse_wide_lines_regex(text: str, default_sid: str = "") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not text:
        return out
    for ln in text.splitlines():
        if not any(tok in ln for tok in ("宽口径", "宽兜底", "WIDE_K1")):
            continue
        m = _WIDE_LINE_RE.search(ln)
        if not m:
            continue
        c6 = m.group(1).zfill(6)
        nm = str(m.group(2) or c6).strip()
        rm = _WIDE_RULE_RE.findall(ln)
        if len(rm) >= 2:
            continue
        sm = _WIDE_SCORE_RE.search(ln)
        sid = default_sid
        for cand_sid in S45_PRIO_SPEC:
            if cand_sid in ln:
                sid = cand_sid
                break
        if sid not in S45_PRIO_SPEC:
            continue
        prio, sname = S45_PRIO_SPEC[sid]
        out.append({
            "sid": sid, "strategy_name": sname, "prio": prio,
            "code6": c6, "name": nm,
            "wide_tags": rm[0] if rm else "宽口径k=1",
            "wide_score": float(sm.group(1)) if sm else None,
            "open_pct": None, "edge_label": "宽口径兜底k=1(正则解析)",
            "source": "regex_stdout",
        })
    return out


def _normalize_wide_item(raw: Any, default_sid: str = "") -> dict[str, Any] | None:
    if raw is None:
        return None
    getv = (lambda k, d=None: raw.get(k, d)) if isinstance(raw, dict) else (lambda k, d=None: getattr(raw, k, d))
    sid_raw = str(getv("strategy_id") or getv("sid") or getv("strategy") or default_sid).strip()
    sid = eng._SID_ALIASES.get(sid_raw, sid_raw) if hasattr(eng, "_SID_ALIASES") else sid_raw
    if sid not in S45_PRIO_SPEC:
        return None
    is_w = bool(getv("wide_ok") or getv("wide_passed_k1") or getv("passed_wide_k1") or getv("wide_triggered"))
    edge = getv("edge")
    if isinstance(edge, dict) and edge.get("passed_wide_k1"):
        is_w = True
    if not is_w:
        return None
    hits_raw = getv("wide_hits") or getv("wide_tags") or []
    hits = [str(x).strip() for x in hits_raw if str(x).strip()] if isinstance(hits_raw, (list, tuple)) else [x.strip() for x in str(hits_raw).split("|") if x.strip()]
    k_w = int(getv("k_wide") or (len(hits) if hits else 1))
    if k_w > 1:
        return None
    c6 = str(getv("code6") or getv("code") or getv("ticker") or "").strip().split(".")[0].zfill(6)
    if not c6.isdigit():
        return None
    prio, sname = S45_PRIO_SPEC[sid]
    w_sc = getv("wide_score") if getv("wide_score") is not None else (getv("score_uni_wide") if getv("score_uni_wide") is not None else getv("score"))
    op = getv("open_pct") if getv("open_pct") is not None else (getv("open_ret") if getv("open_ret") is not None else getv("o_pct"))
    return {
        "sid": sid, "strategy_name": sname, "prio": prio, "code6": c6,
        "name": str(getv("name") or c6),
        "wide_tags": "|".join(hits) if hits else str(getv("wide_track") or "宽口径k=1"),
        "wide_score": round(float(w_sc), 2) if w_sc is not None else None,
        "open_pct": round(float(op) * 100.0, 2) if op is not None else None,
        "edge_label": str((edge.get("label") if isinstance(edge, dict) else None) or getv("edge_label") or getv("wide_track") or ""),
        "source": "structured",
    }


def _collect_shigh_prew1_cb(sd: str, bd: str, res_v22: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read s_high preW1 two-loss CB state from v22, cache, or fast_high_dragon_today (never crashes)."""
    if isinstance(res_v22, dict):
        vcb = res_v22.get("s_high_cb_state") or res_v22.get("cb_state")
        if isinstance(vcb, dict) and ("cb_paused" in vcb or "paused" in vcb):
            p = bool(vcb.get("cb_paused", vcb.get("paused")))
            st = int(vcb.get("cb_streak", vcb.get("consec_losses", 0)) or 0)
            rsn = str(vcb.get("cb_reason") or vcb.get("reason") or "")
            return {
                "rule": "preW1_2loss_cb", "loss_threshold_pct": -5.0,
                "cb_paused": p, "cb_streak": st, "cb_reason": rsn,
                "recent_signals": list(vcb.get("recent_signals") or []),
                "status_label": f"ON(熔断暂停,连亏{st}笔)" if p else f"OFF(正常放行,连亏={st}/2)",
                "source": "v22_shadow",
            }
    hd_cache_p = SIM_DIR / "data/high_dragon_premarket_cache.json"
    if hd_cache_p.exists():
        try:
            hc = json.loads(hd_cache_p.read_text(encoding="utf-8"))
            if str(hc.get("next_trade_date") or "")[:10] == bd and ("cb_paused" in hc):
                p = bool(hc.get("cb_paused"))
                st = int(hc.get("cb_streak", 0) or 0)
                return {
                    "rule": "preW1_2loss_cb", "loss_threshold_pct": -5.0,
                    "cb_paused": p, "cb_streak": st,
                    "cb_reason": str(hc.get("cb_reason") or ""),
                    "recent_signals": list(hc.get("cb_recent_signals") or []),
                    "status_label": f"ON(熔断暂停,连亏{st}笔)" if p else f"OFF(正常放行,连亏={st}/2)",
                    "source": "high_dragon_cache",
                }
        except Exception as exc_hc:
            print(f"[WARN_SHIGH_CB_CACHE] {hd_cache_p}: {type(exc_hc).__name__}:{exc_hc}", file=sys.stderr)
    if bd in _SH_CB_CACHE:
        return dict(_SH_CB_CACHE[bd])
    hd_mod = _import_script_safe("fast_high_dragon_today")
    with _capture_stdout_safe():
        cb_res = _safe_getattr_call(
            hd_mod,
            ("evaluate_shigh_prew1_cb", "get_prew1_cb_state", "get_shigh_cb_state", "compute_prew1_cb_state"),
            bd,
            as_of_buy_date=bd,
        )
    if isinstance(cb_res, dict) and ("cb_paused" in cb_res or "paused" in cb_res):
        p = bool(cb_res.get("cb_paused", cb_res.get("paused")))
        st = int(cb_res.get("cb_streak", cb_res.get("consec_losses", 0)) or 0)
        out = {
            "rule": "preW1_2loss_cb", "loss_threshold_pct": -5.0,
            "cb_paused": p, "cb_streak": st,
            "cb_reason": str(cb_res.get("cb_reason") or cb_res.get("reason") or ""),
            "recent_signals": list(cb_res.get("recent_signals") or []),
            "status_label": f"ON(熔断暂停,连亏{st}笔)" if p else f"OFF(正常放行,连亏={st}/2)",
            "source": "fast_high_dragon_today",
        }
        _SH_CB_CACHE[bd] = dict(out)
        return out
    return {
        "rule": "preW1_2loss_cb", "loss_threshold_pct": -5.0,
        "cb_paused": None, "cb_streak": None,
        "cb_reason": "待fast_high_dragon_today注入preW1状态(A3/A4前<=-5%连亏2笔暂停至>0%解冻)",
        "recent_signals": [],
        "status_label": "PENDING(规则已挂接,待缓存同步)",
        "source": "fallback_spec",
    }


def _check_cache_alignment(sd: str) -> tuple[bool, dict[str, str]]:
    specs = [
        ("s_1to2", SIM_DIR / "data/1to2_premarket_cache.json", "d1_date"),
        ("s_2to3", SIM_DIR / "data/2to3_premarket_cache.json", "sig_date"),
        ("s_3to4", SIM_DIR / "data/3to4_premarket_cache.json", "d3_date"),
        ("s_4to5", SIM_DIR / "data/4to5_premarket_cache.json", "sig_date"),
        ("s_high", SIM_DIR / "data/high_dragon_premarket_cache.json", "as_of_d1"),
    ]
    dts: dict[str, str] = {}
    for k, fp, col in specs:
        try:
            obj = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else {}
            dts[k] = str(obj.get(col) or obj.get("data_as_of_date") or "")[:10]
        except Exception:
            dts[k] = ""
    return bool(dts) and all(v == sd for v in dts.values()), dts


def _make_sig_item(sid: str, c6: str, name: Any, score: Any = None, open_pct: Any = None, note: str = "") -> dict[str, Any]:
    prio, sname = S45_PRIO_SPEC.get(sid, (99.0, sid))
    op_v = round(float(open_pct) * 100.0, 2) if (open_pct is not None and abs(float(open_pct)) <= 1.0) else (round(float(open_pct), 2) if open_pct is not None else None)
    return {
        "sid": sid, "strategy_name": sname, "prio": prio,
        "code6": str(c6).strip().split(".")[0].zfill(6),
        "name": str(name or c6),
        "score": round(float(score), 2) if score is not None else None,
        "open_pct": op_v, "note": note,
    }


def _round_zt_decimal(pc: float, is_20cm: bool) -> float:
    if pc <= 0.0:
        return 9999.0
    mult = Decimal("1.20") if is_20cm else Decimal("1.10")
    return float((Decimal(str(pc)) * mult).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _eval_tier0_narrow(sd: str, bd: str, live: bool, premarket: bool, cal: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    dctr = _import_script_safe("dual_core_temp_radar")
    if dctr is None:
        return [], [], "module_unavailable"
    with _capture_stdout_safe():
        rdc = _safe_getattr_call(dctr, ("run_radar",), asof_date=sd)
    if not isinstance(rdc, dict):
        return [], [], "error"
    picks = list(rdc.get("tier0_top_picks") or [])
    if not picks:
        return [], [], "ok_empty"
    if premarket:
        pend = [_make_sig_item("s_5ban" if x.get("strategy_id") == "duli_5b" else "s_duli_20cm", x.get("code", ""), x.get("name", ""), score=x.get("streak") or x.get("sc_6pt"), note="盘前待09:25") for x in picks]
        return [], pend, "premarket_pending"

    codes = [str(x.get("code") or "").zfill(6) for x in picks if x.get("code")]
    q_map: dict[str, dict[str, Any]] = {}
    if bd in cal:
        bdf = pq.read_table(eng.SFC_PQ, columns=["code6", "open", "pre_close", "is_yizi", "is_st", "open_ret"], filters=[("date", "==", bd), ("code6", "in", codes)]).to_pandas()
        for r in bdf.itertuples(index=False):
            q_map[str(r.code6).zfill(6)] = {"open": float(r.open or 0.0), "pre_close": float(r.pre_close or 0.0), "is_yizi": bool(r.is_yizi), "is_st": bool(r.is_st), "open_ret": r.open_ret}
    elif live:
        sh4 = _import_script_safe("fast_shadow_4piece_today")
        syms = [("sh" if c.startswith(("5", "6", "9")) else "sz") + c for c in codes]
        raw_q = _safe_getattr_call(sh4, ("fetch_qq",), syms) or {}
        for c6_k, rq in raw_q.items():
            c6 = str(c6_k).zfill(6)
            pc = float(rq.get("pre") or 0.0)
            op = float(rq.get("open") or rq.get("raw_open") or 0.0)
            is20 = c6.startswith(("30", "68"))
            zt_d = _round_zt_decimal(pc, is20)
            b1 = float(rq.get("b1") or 0.0)
            s1 = float(rq.get("s1") or 0.0)
            op_ret = (op / pc - 1.0) if (op > 0.0 and pc > 0.0) else None
            zt_thr = 0.195 if is20 else 0.098
            is_yz = bool(
                rq.get("is_yizi", False)
                or (op > 0.0 and pc > 0.0 and op >= zt_d - (0.011 if is20 else 0.005))
                or (b1 > 0.0 and s1 == 0.0 and op_ret is not None and op_ret >= zt_thr)
            )
            nm_s = str(rq.get("name") or "")
            q_map[c6] = {
                "open": op,
                "pre_close": pc,
                "is_yizi": is_yz,
                "is_st": ("ST" in nm_s.upper()) or ("退" in nm_s),
                "open_ret": op_ret,
            }
    else:
        pend = [_make_sig_item("s_5ban" if x.get("strategy_id") == "duli_5b" else "s_duli_20cm", x.get("code", ""), x.get("name", ""), score=x.get("streak") or x.get("sc_6pt"), note="待09:25开盘价") for x in picks]
        return [], pend, "awaiting_live_open"

    rank_in, meta_by_k = [], {}
    for x in picks:
        sid = "s_5ban" if x.get("strategy_id") == "duli_5b" else "s_duli_20cm"
        c6 = str(x.get("code") or "").zfill(6)
        qm = q_map.get(c6) or {}
        op, pc = float(qm.get("open") or 0.0), float(qm.get("pre_close") or 0.0)
        is20 = c6.startswith(("30", "68"))
        zt = _round_zt_decimal(pc, is20)
        if op <= 0 or pc <= 0 or qm.get("is_st") or qm.get("is_yizi") or op >= zt - (0.011 if is20 else 0.005):
            continue
        if sid == "s_5ban" and float(x.get("cap_open_55") or 9999.0) + 1e-6 < op:
            continue
        sc = float(x.get("streak") or x.get("sc_6pt") or 0.0)
        rank_in.append({"sid": sid, "code6": c6, "name": str(x.get("name") or c6), "score": sc})
        meta_by_k[(sid, c6)] = qm.get("open_ret")
    if not rank_in:
        return [], [], "ok_filtered"
    ranked = eng.filter_and_rank_s44(rank_in, sd, bd)
    confirmed = [_make_sig_item(r["sid"], r["code6"], r.get("name"), score=r.get("score"), open_pct=meta_by_k.get((r["sid"], r["code6"])), note="零梯队") for r in ranked.get("passed", [])]
    return confirmed, [], "ok"


def _extract_v22_s45(sd: str, premarket: bool, sh_cb: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None, str]:
    v22 = _import_script_safe("fast_v22_shadow_today")
    if v22 is None:
        return [], [], None, "module_unavailable"
    ns = argparse.Namespace(premarket=premarket, strict=False, refresh_cache=False, mock_open="", threshold=114)
    with _capture_stdout_safe() as buf:
        res_v22 = _safe_getattr_call(v22, ("run_v22_shadow",), ns, return_details=True)
    if not isinstance(res_v22, dict):
        return [], [], None, "error"
    det = res_v22.get("_details") or {}
    narrow, wide = [], []
    wide.extend(_parse_wide_lines_regex(buf.getvalue()))
    for rw in (res_v22.get("wide_fallback_k1") or []):
        nw = _normalize_wide_item(rw)
        if nw:
            wide.append(nw)

    for sid, rows, p_key in [
        ("s_3to4", det.get("t34_eval") or [], "passed_v22"),
        ("s_high", det.get("hd_eval") or [], "passed_base"),
        ("s_2to3", det.get("e23_eval") or [], "passed_std90"),
        ("s_4to5", (det.get("eval45") or {}).get("evaluated") or [], "passed"),
    ]:
        for r in rows:
            if r.get(p_key) and not (sid == "s_high" and sh_cb.get("cb_paused")):
                narrow.append(_make_sig_item(sid, r.get("code", ""), r.get("name"), score=r.get("sc_base") or r.get("score"), open_pct=r.get("open_pct")))
            if not (sid == "s_high" and sh_cb.get("cb_paused")):
                nw = _normalize_wide_item(r, sid)
                if nw:
                    wide.append(nw)

    t34_eval = det.get("t34_eval") or []
    if t34_eval and ("wide_ok" not in t34_eval[0]) and not premarket:
        l34 = _import_script_safe("live_3to4_v40_engine")
        c3_obj = det.get("c3") or {}
        if l34 is not None and c3_obj.get("candidates"):
            with _capture_stdout_safe() as buf34:
                r34_l = _safe_getattr_call(l34, ("run_live_mode",), c3_obj) or []
            for r34 in r34_l:
                nw = _normalize_wide_item(r34, "s_3to4")
                if nw:
                    wide.append(nw)
            wide.extend(_parse_wide_lines_regex(buf34.getvalue(), "s_3to4"))

    hd_eval = det.get("hd_eval") or []
    if hd_eval and ("wide_ok" not in hd_eval[0]) and not sh_cb.get("cb_paused") and not premarket:
        hd_mod = _import_script_safe("fast_high_dragon_today")
        fn_hd = getattr(hd_mod, "score_shigh_live_and_wide", None)
        q_map = det.get("q") or {}
        if callable(fn_hd):
            for c in (det.get("ch") or {}).get("candidates") or []:
                rq = q_map.get(str(c.get("code") or "").zfill(6), {})
                if rq.get("open", 0) > 0:
                    try:
                        sc_h = fn_hd(c, float(rq.get("opct", 0.0)), is_yizi_open=bool(rq.get("is_yizi")), cb_paused=False)
                        nw = _normalize_wide_item({**c, **sc_h}, "s_high")
                        if nw:
                            wide.append(nw)
                    except Exception as exc_hdw:
                        print(f"[WARN_SHIGH_WIDE_SCORE] {c.get('code')}: {type(exc_hdw).__name__}:{exc_hdw}", file=sys.stderr)

    df1 = det.get("df1")
    if df1 is not None and hasattr(df1, "empty") and not df1.empty:
        for r in df1.to_dict("records"):
            if r.get("ok"):
                narrow.append(_make_sig_item("s_1to2", r.get("c6", ""), r.get("name"), score=r.get("tot"), open_pct=r.get("o_pct"), note=str(r.get("track_label") or "")))
            nw = _normalize_wide_item(r, "s_1to2")
            if nw:
                wide.append(nw)
    return narrow, wide, res_v22, "ok"


def _collect_s45_signals(
    sd: str,
    bd: str,
    live: bool,
    premarket: bool,
    cal: list[str],
    rg_res: dict[str, Any] | None = None,
) -> dict[str, Any]:
    eng.load_four_indices_pit(sd)
    aligned, cache_dts = _check_cache_alignment(sd)
    narrow: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    wide_raw: list[dict[str, Any]] = []
    scan_status: dict[str, str] = {}
    res_v22: dict[str, Any] | None = None

    def _run_kayidong() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], str]:
        try:
            with _capture_stdout_safe():
                kd_res = kd_mod.scan_duli_kayidong(buy_date=bd, sig_date=sd, live=live, premarket=premarket)
        except Exception as exc:
            print(f"[ERROR_KAYIDONG_SCAN] {sd}->{bd}: {type(exc).__name__}: {exc}", file=sys.stderr)
            err_res = {
                "schema": "duli_kayidong_v1",
                "strategy": "s_duli_kayidong",
                "strategy_cn": "独立卡异动",
                "sig_date": sd,
                "buy_date": bd,
                "mode": "premarket" if premarket else ("live" if live else "replay"),
                "vol_gate_ok": False,
                "mkt_amt_yi": 0.0,
                "mkt_amt_t": 0.0,
                "veto_reason": f"扫描异常: {type(exc).__name__}: {exc}",
                "manually_paused": False,
                "pause_reason": "",
                "regime_status": "UNKNOWN",
                "regime_warning": "",
                "triggered": False,
                "pick": None,
                "premarket_candidates": [],
                "candidates": [],
                "open_passed": [],
                "triggered_candidates": [],
                "error": f"{type(exc).__name__}: {exc}",
            }
            return [], [], err_res, f"error:{type(exc).__name__}"
        if not isinstance(kd_res, dict):
            return [], [], {}, "error"
        vol_ok = bool(kd_res.get("vol_gate_ok"))
        paused = bool(kd_res.get("manually_paused"))
        if premarket:
            vol_note = "[1.3T,2.2T)放行" if vol_ok else f"量能门拦:{kd_res.get('veto_reason', '关闭')}"
            if paused:
                vol_note += f"|人工暂停:{kd_res.get('pause_reason', '')}"
            p_l = [
                _make_sig_item(
                    "s_duli_kayidong",
                    x["code6"],
                    x.get("name"),
                    score=x.get("t_amt_yi"),
                    note=f"{vol_note}|{x.get('streak')}B/{x.get('pw_sub')}|10d余{float(x.get('sp10_t') or 0):.1f}%",
                )
                for x in (kd_res.get("premarket_candidates") or [])
            ]
            return [], p_l, kd_res, "ok"
        n_l: list[dict[str, Any]] = []
        if kd_res.get("triggered") and kd_res.get("pick") and not paused:
            passed_rows = sorted(
                kd_res.get("open_passed") or [],
                key=lambda x: (-float(x.get("t_amt_yi") or 0.0), str(x.get("code6") or "")),
            )
            for x in passed_rows:
                n_l.append(
                    _make_sig_item(
                        "s_duli_kayidong",
                        x["code6"],
                        x.get("name"),
                        score=x.get("t_amt_yi"),
                        open_pct=x.get("open_ret"),
                        note=f"零梯队P0.2|10d余{float(x.get('sp10_t') or 0):.1f}%",
                    )
                )
        return n_l, [], kd_res, "ok"

    def _run_20cm() -> tuple[list, list, dict[str, Any] | None, str]:
        mod = _import_script_safe("fast_20cm_ranglu_today")
        if mod is None:
            return [], [], None, "module_unavailable"
        with _capture_stdout_safe() as buf:
            r20 = _safe_getattr_call(mod, ("evaluate_20cm_ranglu_today",), asof_date=sd, premarket=premarket)
        if not isinstance(r20, dict) or not r20.get("ok"):
            return [], _parse_wide_lines_regex(buf.getvalue()), None, "error"
        n_l = [_make_sig_item(x["strategy_id"], x["code"], x.get("name"), score=x.get("score_uni"), open_pct=x.get("open_ret")) for x in (r20.get("all_passed") or []) if not premarket]
        w_l = [nw for nw in (_normalize_wide_item(x) for x in (r20.get("wide_fallback_k1") or [])) if nw]
        w_l.extend(_parse_wide_lines_regex(buf.getvalue()))
        return n_l, w_l, r20, "ok"

    def _run_fg() -> tuple[list, list, dict[str, Any] | None, str]:
        mod = _import_script_safe("fast_fangong_today")
        if mod is None:
            return [], [], None, "module_unavailable"
        with _capture_stdout_safe() as buf:
            rfg = _safe_getattr_call(mod, ("evaluate_fangong_today",), asof=bd, premarket=premarket)
        if not isinstance(rfg, dict):
            return [], _parse_wide_lines_regex(buf.getvalue()), None, "error"
        n_l = [_make_sig_item("s_fangong", p["code"], p.get("name"), score=p.get("score"), open_pct=p.get("gap_t1"), note="Top3等权") for p in (rfg.get("top3") or [])] if (rfg.get("triggered") and not premarket) else []
        w_l: list[dict[str, Any]] = []
        if rfg.get("wide_ok") or rfg.get("wide_triggered"):
            wt = str(rfg.get("wide_tags") or "")
            kw = int(rfg.get("k_wide") or 1)
            for p in (rfg.get("wide_top3") or rfg.get("wide_candidates") or rfg.get("wide_fallback_k1") or []):
                nw = _normalize_wide_item({**p, "wide_ok": True, "k_wide": kw, "wide_tags": wt}, "s_fangong") if isinstance(p, dict) else None
                if nw:
                    w_l.append(nw)
        w_l.extend(_parse_wide_lines_regex(buf.getvalue(), "s_fangong"))
        return n_l, w_l, rfg, "ok"

    orig_out = sys.stdout
    sys.stdout = _ThreadLocalStdout(orig_out)
    try:
        with ThreadPoolExecutor(max_workers=5) as ex:
            f_t0 = ex.submit(_eval_tier0_narrow, sd, bd, live, premarket, cal)
            f_kd = ex.submit(_run_kayidong)
            f_20 = ex.submit(_run_20cm)
            f_fg = ex.submit(_run_fg)
            f_v22 = ex.submit(_extract_v22_s45, sd, premarket, {}) if aligned else None

            t0_n, t0_p, scan_status["tier0"] = f_t0.result()
            kd_n, kd_p, kd_res, scan_status["duli_kayidong"] = f_kd.result()
            n20, w20, r20_raw, scan_status["20cm_ranglu"] = f_20.result()
            nfg, wfg, rfg_raw, scan_status["fangong"] = f_fg.result()
            narrow.extend(t0_n + kd_n + n20 + nfg)
            pending.extend(t0_p + kd_p)
            wide_raw.extend(w20 + wfg)
            if f_v22 is not None:
                nv, wv, res_v22, scan_status["v22_5strats"] = f_v22.result()
            else:
                nv, wv = [], []
                scan_status["v22_5strats"] = f"skipped_cache_date_mismatch({cache_dts})"
            sh_cb = _collect_shigh_prew1_cb(sd, bd, res_v22=res_v22)
            if nv or wv:
                if sh_cb.get("cb_paused"):
                    nv = [x for x in nv if x["sid"] != "s_high"]
                    wv = [x for x in wv if x["sid"] != "s_high"]
                narrow.extend(nv)
                wide_raw.extend(wv)
    finally:
        sys.stdout = orig_out

    n_seen, n_list = set(), []
    for x in sorted(narrow, key=lambda r: (r["prio"], -(r["score"] or 0.0), r["code6"])):
        k = (x["sid"], x["code6"])
        if k not in n_seen:
            n_seen.add(k)
            n_list.append(x)
    w_seen, w_list = set(), []
    for w in sorted(wide_raw, key=lambda r: (r["prio"], -(r["wide_score"] or 0.0), r["code6"])):
        k = (w["sid"], w["code6"])
        if k not in n_seen and k not in w_seen:
            w_seen.add(k)
            w_list.append(w)
    wl = (
        wl_helper.extract_premarket_watchlist(
            res_v22, r20_raw, rfg_raw, pending, sh_cb, kd_res=kd_res, rg_res=rg_res,
        )
        if premarket
        else {}
    )
    if not premarket and w_list:
        wl_helper.enrich_wide_execution(w_list, res_v22, bd)
    wide_qmt = None
    return {
        "cache_aligned": aligned, "cache_dates": cache_dts, "scan_status": scan_status,
        "s_high_cb_state": sh_cb, "narrow_buys": n_list, "narrow_pending": pending,
        "wide_fallback_k1": w_list, "zero_narrow_market_wide": len(n_list) == 0,
        "premarket_watchlist": wl, "wide_qmt_preview": wide_qmt, "res_v22": res_v22,
        "s_duli_kayidong": kd_res,
    }




def scan_duli_4b_tail_watch(sig_date: str, buy_date: str) -> dict[str, Any]:
    """PIT premarket/morning watch list for 14:55 s_duli_4b (strictly ==4-board 10cm non-ST)."""
    cols = [
        "date", "code6", "name", "is_st", "close", "amt_yi",
        "real_free_mcap_yi", "is_zt", "streak", "zdjk_active", "halt_10d",
    ]
    try:
        df = pq.read_table(eng.SFC_PQ, columns=cols, filters=[("date", "==", sig_date)]).to_pandas()
    except Exception as e:
        return {"sig_date": sig_date, "buy_date": buy_date, "count": 0, "candidates": [], "error": str(e)}
    if df.empty:
        return {"sig_date": sig_date, "buy_date": buy_date, "count": 0, "candidates": []}
    is_10 = ~df["code6"].astype(str).str.startswith(("300", "301", "688", "689", "8", "4", "92"))
    pool = df[
        is_10
        & (~df["is_st"].eq(True))
        & (~df["name"].astype(str).str.contains("ST", na=False))
        & (df["is_zt"].eq(True))
        & (df["streak"] == 4)
        & (df["zdjk_active"].fillna(0) == 0)
        & (df["halt_10d"].fillna(0) == 0)
    ].sort_values("amt_yi", ascending=False)
    items = []
    for _, r in pool.iterrows():
        rfm = float(r.get("real_free_mcap_yi") or 0.0)
        items.append({
            "code6": str(r["code6"]),
            "name": str(r.get("name") or ""),
            "close": round(float(r.get("close") or 0.0), 2),
            "amt_yi": round(float(r.get("amt_yi") or 0.0), 2),
            "real_free_mcap_yi": round(rfm, 2),
            "need_amt_40_yi": round(rfm * 0.40, 2) if rfm > 0 else None,
        })
    return {"sig_date": sig_date, "buy_date": buy_date, "count": len(items), "candidates": items}


def format_duli_4b_tail_watch(d4: dict[str, Any] | None) -> str:
    if not d4:
        return ""
    cands = d4.get("candidates") or []
    hdr = f"=== 尾盘 14:55 独立四板预备名单 s_duli_4b [2026年10月起有效] (sig={d4.get('sig_date')} -> buy={d4.get('buy_date')} | 纯4板候选={len(cands)}只) ==="
    if not cands:
        return hdr + "\n  昨日无严格 4 连板主板非ST候选 -> 今日尾盘 14:55 无独立四板可买。"
    lines = [hdr, "  早盘若空仓留槽，14:55 盯以下纯4板（须收绿(-9.5%,0%) + 开<+5% + 最高<+9.5% + 真换>=40%）:"]
    for x in cands:
        need = f">={x['need_amt_40_yi']:.2f}亿" if x.get("need_amt_40_yi") is not None else "N/A"
        lines.append(f"  * {x['code6']} {x['name']:6s} | 昨收{x['close']:.2f} | 昨额{x['amt_yi']:.2f}亿 | 真流{x['real_free_mcap_yi']:.1f}亿 | 尾盘真换>=40%需额{need}")
    return "\n".join(lines)


def build_morning_report(
    buy_date: str | None = None,
    sig_date: str | None = None,
    live: bool = False,
    premarket: bool = False,
    out_path: Path = OUT_LATEST,
) -> dict[str, Any]:
    t0 = time.time()
    cal = eng.get_sfc_calendar()
    user_sig_date = sig_date is not None
    if premarket and buy_date is None and sig_date is None:
        now_cst = datetime.datetime.now(cn_cal.TZ_CST)
        today_s = now_cst.date().isoformat()
        if (now_cst.hour * 100 + now_cst.minute) >= 1515 and cal and cal[-1] == today_s:
            sig_date = cal[-1]
            buy_date = cn_cal.next_cn_trading_day(cal[-1])
    if buy_date is not None and sig_date is not None:
        sd = eng._norm_date(sig_date, "sig_date")
        bd = eng._norm_date(buy_date, "buy_date")
    else:
        sd, bd, _ = abn12._resolve_dates(buy_date, sig_date)

    health_sources = check_upstream_health(cal)
    health_caches = _check_premarket_caches(cal)
    ice = eng.compute_mkt_ice_3d_max(sd)
    amt = eng.compute_mkt_amt_t1(sd)
    sw2 = eng.compute_sw2_max_streak(sd)
    zdjk = eng.load_zdjk_pit(sd, bd)
    reg = eng.load_reg_pit(sd)
    reg_letters = sorted([c for c, v in reg.items() if v.get("reg_letter_10d", 0) > 0])
    try:
        rg_res = irg.evaluate_independent_regime_guard(asof_date=bd)
    except Exception as exc_rg:
        print(f"[ERROR_REGIME_GUARD] evaluate_independent_regime_guard({bd}): {type(exc_rg).__name__}: {exc_rg}", file=sys.stderr)
        rg_res = {
            "schema": "independent_regime_guard_v1",
            "asof_date": bd,
            "overall_status": "ERROR",
            "has_red_alert": True,
            "has_amber_alert": False,
            "red_strategies": [],
            "amber_strategies": [],
            "strategies": {},
            "warnings": [f"独立策略连亏红灯哨兵异常(fail-closed): {type(exc_rg).__name__}: {exc_rg}"],
            "error": f"{type(exc_rg).__name__}: {exc_rg}",
        }
    # Both _collect_s45_signals and abn12(live=True) use direct Tencent quotes (zero yfinance import)
    s45_sig = _collect_s45_signals(sd, bd, live, premarket, cal, rg_res=rg_res)
    if live and not premarket and s45_sig["zero_narrow_market_wide"] and s45_sig["wide_fallback_k1"]:
        s45_sig["wide_qmt_preview"] = wl_helper.render_wide_qmt_block(s45_sig["wide_fallback_k1"][0], bd)
    abn12_res = abn12.scan_abn12(buy_date=bd if not user_sig_date else None, sig_date=sd if user_sig_date else None, live=live, premarket=premarket)
    core30_res = core30.scan_core30_ma5(buy_date=bd, sig_date=sd, live=live, premarket=premarket)
    duli4b_watch = scan_duli_4b_tail_watch(sd, bd)
    try:
        proto_a_res = s5_eng.scan_proto_a_3to4_watch(sd, bd)
    except Exception as _pe:
        proto_a_res = {"sid": "s_proto_a_3to4_watch", "error": str(_pe), "count": 0, "candidates": []}
    s5_regime = s5_eng.get_s5_turnover_regime(sd)
    duli20_sub_cands: list[dict[str, Any]] = []
    try:
        _dctr = _import_script_safe("dual_core_temp_radar")
        if _dctr is not None:
            with _capture_stdout_safe():
                _rdc = _safe_getattr_call(_dctr, ("run_radar",), asof_date=sd)
            if isinstance(_rdc, dict):
                duli20_sub_cands = list(_rdc.get("sub_account_20cm_picks") or [])
    except Exception as exc_d20:
        print(f"[WARN_DULI20_SUB_SCAN] {sd}: {type(exc_d20).__name__}:{exc_d20}", file=sys.stderr)
    tgb = eng.load_tgb_mainline_card()
    sh_cb = s45_sig["s_high_cb_state"]
    a4_thr = float(getattr(eng, "A4_SPACE30_VETO_LE_PCT", 18.0))
    wide_cfg_fn = getattr(eng, "load_s45_wide_rules", None)
    try:
        wide_cfg = wide_cfg_fn() if callable(wide_cfg_fn) else {}
    except Exception:
        wide_cfg = {}

    tgb_ge2 = [x for x in tgb["by_code"].values() if int(x.get("n_kol", 0)) >= 2]
    tgb_ge2.sort(key=lambda x: (-int(x.get("n_kol", 0)), -float(x.get("amt_yi", 0.0))))
    tgb_risks = [x for x in tgb["by_code"].values() if x.get("risk_alert")]

    sell_guard = wl_helper.check_live_sell_plan_guard(bd)
    red_items = [x for x in health_sources + health_caches if x["status"] == "RED"]
    if sell_guard.get("status") == "RED":
        red_items.append({"name": "live_sell_plan_guard", "status": "RED", "max_date": sell_guard.get("plan_date", ""), "note": sell_guard["note"]})
    rg_level = str(rg_res.get("overall_status") or rg_res.get("alert_level") or "GREEN")
    if rg_level == "RED_REGIME_SHIFT" or rg_res.get("has_red_alert"):
        rg_note = str(
            rg_res.get("summary_line")
            or " | ".join(rg_res.get("warnings") or [])
            or irg.format_guard_short_line(rg_res)
            or "独立策略连续2笔大亏，市场可能异变"
        )
        red_items.append({"name": "independent_2loss_regime_guard", "status": "RED", "max_date": bd, "note": rg_note})
    payload = {
        "schema": "s44_morning_pipeline_v1",
        "rules_version": "S6.2",
        "effective_periods": dict(s5_eng.STRATEGY_EFFECTIVE_PERIODS),
        "mode": "premarket" if premarket else ("live" if live else "replay"),
        "a4_space30_veto_le_pct": a4_thr,
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "latest_sfc_date": cal[-1],
        "sig_date": sd,
        "buy_date": bd,
        "elapsed_sec": 0.0,
        "health": {
            "green_cnt": sum(1 for x in health_sources + health_caches if x["status"] == "GREEN"),
            "amber_cnt": sum(1 for x in health_sources + health_caches if x["status"] == "AMBER"),
            "red_cnt": len(red_items),
            "red_alerts": red_items,
            "sources": health_sources,
            "premarket_caches": health_caches,
        },
        "macro_switches": {
            "a4_space30_veto_le_pct": a4_thr,
            "mkt_ice_3d_max": ice["mkt_ice_3d_max"],
            "mkt_ice_streak": ice["mkt_ice_streak"],
            "veto_l4_ice3": ice["veto_l4_ice3"],
            "mkt_amt_yi": amt["mkt_amt_yi"],
            "mkt_amt_t": amt["mkt_amt_t"],
            "veto_5ban_amt_lt13t": amt.get("veto_5ban_amt_lt13t", False),
            "veto_5ban_amt_ge22t": amt["veto_5ban_amt_ge22t"],
            "veto_5ban_amt_oob": amt.get("veto_5ban_amt_oob", False),
            "veto_kayidong_amt_oob": amt.get("veto_kayidong_amt_oob", False),
            "kayidong_amt_ok": amt.get("kayidong_amt_ok", False),
            "duli20cm_amt_ok": amt.get("duli20cm_amt_ok", False),
            "duli4b_overheat_ge20t": amt.get("duli4b_overheat_ge20t", False),
            "duli4b_gate_ok": amt.get("duli4b_gate_ok", False),
            "mkt_amt_ratio_20d": amt.get("mkt_amt_ratio_20d"),
            "s5_regime": s5_regime,
            "blocked_sw2_ge4": sw2["blocked_sw2_ge4"],
            "blocked_sw2_leaders": sw2["blocked_sw2_leaders"],
            "zdjk_active": list(zdjk.values()),
            "reg_letter_10d_codes": reg_letters,
            "s_high_prew1_cb": sh_cb,
            "independent_regime_guard": rg_res,
        },
        "independent_regime_guard": rg_res,
        "s_duli_kayidong": s45_sig.get("s_duli_kayidong") or {},
        "s_high_cb_state": sh_cb,
        "s45_summary": {
            "rules_version": "S6.2",
            "arch": (wide_cfg.get("scheduling_architecture") or {}).get("chosen", "S6_A2_T9a5F_L2M30_Tier2Abn_PlanA"),
            "wide_pool_count": len(wide_cfg.get("list2_wide_fallback_pool_k1") or []),
            "cache_aligned": s45_sig["cache_aligned"],
            "cache_dates": s45_sig["cache_dates"],
            "scan_status": s45_sig["scan_status"],
            "narrow_buys": s45_sig["narrow_buys"],
            "narrow_pending": s45_sig["narrow_pending"],
            "zero_narrow_market_wide": s45_sig["zero_narrow_market_wide"],
            "wide_fallback_k1": [],
        },
        "premarket_watchlist": s45_sig.get("premarket_watchlist") or {},
        "wide_fallback_k1": [],
        "wide_qmt_preview": None,
        "live_sell_plan_guard": sell_guard,
        "s_duli_20cm_sub_account": {
            "effective_period": s5_eng.STRATEGY_EFFECTIVE_PERIODS.get("s_duli_20cm", "2026年7月后有效"),
            "amt_ok_ge17t": amt.get("duli20cm_amt_ok", False),
            "candidates": duli20_sub_cands,
        },
        "s_abn12_sub_account": abn12_res,
        "s_core30_ma5_sub_account": core30_res,
        "s_proto_a_3to4_watch": proto_a_res,
        "s_duli_4b_tail_watch": duli4b_watch,
        "s_abn12_summary": {
            "open_band_pct": abn12_res.get("open_band_pct", [-3.5, 3.5]),
            "c3_open_band_pct": abn12_res.get("c3_open_band_pct", [-4.0, 2.0]),
            "t1_mkt_amt_t": abn12_res.get("t1_mkt_amt_t"),
            "vol_gate_ge13t_ok": bool(abn12_res.get("vol_gate_ge13t_ok", False)),
            "s3_triggered_cnt": len(abn12_res.get("s3_triggered") or []),
            "s4_triggered_cnt": len(abn12_res.get("s4_triggered") or []),
            "c3_triggered_cnt": len(abn12_res.get("c3_a14_triggered") or []),
            "combo_triggered_cnt": len(abn12_res.get("combo_triggered") or []),
            "s3_yellow_wide_k1": abn12_res.get("s3_yellow_wide_k1") or [],
        },
        "tgb_mainline_summary": {
            "target_buy_d": tgb["target_buy_d"],
            "news_date": tgb["news_date"],
            "date_aligned_to_buy": (tgb["target_buy_d"] == bd),
            "top_themes": tgb["top_themes"],
            "news_summary": tgb.get("news_summary", ""),
            "core4_ge2_resonance": tgb_ge2,
            "risk_alerts": tgb_risks,
        },
    }
    payload["elapsed_sec"] = round(time.time() - t0, 3)
    tmp = out_path.with_name(
        f".{out_path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}"
    )
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, out_path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return payload


def format_pipeline_report(p: dict[str, Any]) -> str:
    h, m, ab, tg = p["health"], p["macro_switches"], p["s_abn12_sub_account"], p["tgb_mainline_summary"]
    rv = p.get("rules_version", "S4.5")
    a4_thr = float(p.get("a4_space30_veto_le_pct") or m.get("a4_space30_veto_le_pct") or 18.0)
    cb = p.get("s_high_cb_state") or m.get("s_high_prew1_cb") or {}
    s45 = p.get("s45_summary") or {}
    lines = [
        f"=== {rv} 早盘总调度与健康自检 (sig={p['sig_date']} -> buy={p['buy_date']} | SFC最新={p['latest_sfc_date']} | 耗时={p['elapsed_sec']}s) ===",
        f"\n[1] 上游数据源健康灯: GREEN={h['green_cnt']} | AMBER={h['amber_cnt']} | RED={h['red_cnt']}",
    ]
    for r in h["red_alerts"]:
        lines.append(f"  [RED] {r['name']} (max={r['max_date'] or 'N/A'}) -> {r['note']}")
    sg = p.get("live_sell_plan_guard") or {}
    if sg.get("held_codes"):
        tag = "[RED_SELL_PLAN_MISSING]" if sg.get("status") == "RED" else "[SELL_PLAN_OK]"
        lines.append(f"  {tag} {sg.get('note', '')}")
    for c in h["premarket_caches"]:
        if c["status"] != "GREEN" and c["name"] != "cache_pry_retired":
            lines.append(f"  [{c['status']}] {c['name']} (max={c['max_date']}) -> {c['note']}")

    sw2_str = ", ".join(f"{k}({v}B:{'/'.join(m['blocked_sw2_leaders'].get(k, []))})" for k, v in m["blocked_sw2_ge4"].items()) or "无"
    zd_str = ", ".join(f"{z['code6']}{z['name']}({z['start_date']}..{z['end_date']})" for z in m["zdjk_active"]) or "无"
    cb_line = f"{cb.get('status_label', '未知')} | {cb.get('cb_reason', '')}".strip(" |")
    s5r = m.get("s5_regime") or {}
    s5ban_st = "VETO(<1.3T停五板)" if m.get("veto_5ban_amt_lt13t") else ("VETO(>=2.2T停五板)" if m.get("veto_5ban_amt_ge22t") else "ON([1.3T,2.2T)放行)")
    kd_p = p.get("s_duli_kayidong") or {}
    kd_ok = bool(m.get("kayidong_amt_ok", not m.get("veto_kayidong_amt_oob", False) and not m.get("veto_5ban_amt_oob", False)))
    if kd_p.get("manually_paused"):
        kd_gate_st = f"PAUSED({kd_p.get('pause_reason', '人工暂停')})"
    elif kd_ok:
        kd_gate_st = "ON([1.3T,2.2T)放行)"
    elif float(m.get("mkt_amt_t") or 0.0) < 1.3 or m.get("veto_5ban_amt_lt13t"):
        kd_gate_st = "VETO(<1.3T停卡异动)"
    else:
        kd_gate_st = "VETO(>=2.2T停卡异动)"
    rg_res = p.get("independent_regime_guard") or m.get("independent_regime_guard") or {}
    if rg_res.get("error"):
        rg_short = f"[独立策略风控异常] {rg_res['error']}"
    elif rg_res:
        rg_short = irg.format_guard_short_line(rg_res)
    else:
        rg_short = "未评估"
    rg_warn_lines: list[str] = []
    rg_level = str(rg_res.get("overall_status") or rg_res.get("alert_level") or "GREEN")
    if rg_level in ("RED_REGIME_SHIFT", "AMBER_1_BIG_LOSS", "ERROR") or rg_res.get("has_red_alert") or rg_res.get("has_amber_alert"):
        strats_rg = rg_res.get("strategies") or {}
        for sid_rg in irg.STRATEGY_ORDER:
            st_rg = strats_rg.get(sid_rg) or {}
            if st_rg.get("status") in ("RED_REGIME_SHIFT", "AMBER_1_BIG_LOSS"):
                lt = st_rg.get("last_trade")
                lt_s = f" | 最近={lt['exit_date']} {lt['code6']}{lt.get('name', '')}({lt['ret_pct']:+.2f}%)" if lt else ""
                rg_warn_lines.append(
                    f"    ! [{st_rg.get('status')}] {st_rg.get('name_cn', sid_rg)}({sid_rg}): "
                    f"连大亏{st_rg.get('consec_big_losses', 0)}笔 -> {st_rg.get('warning', '')}{lt_s}"
                )
        if not rg_warn_lines:
            for w_msg in (rg_res.get("warnings") or []):
                rg_warn_lines.append(f"    ! {w_msg}")
    d20_sub = p.get("s_duli_20cm_sub_account") or {}
    d20_cands = d20_sub.get("candidates") or []
    d20_line = (
        f"=== S5.0 独立小副仓 独立20cm s_duli_20cm [{d20_sub.get('effective_period', '2026年7月后有效')}] (不抢主仓9策略 | >=1.7T={d20_sub.get('amt_ok_ge17t')} | 候选={len(d20_cands)}只) ==="
        + ("\n  " + " | ".join(f"{x.get('code')} {x.get('name')}(6分={x.get('sc_6pt')}/rank={x.get('rank_score')})" for x in d20_cands) if d20_cands else "\n  今日无可执行独立20cm副仓候选。")
    )
    lines.extend([
        f"\n[2] {rv} 全市场宏观开关与风控面板:",
        f"  * 全局 A4 30日200%异动空间硬线: > {a4_thr:.1f}% (<= {a4_thr:.1f}% 否决; A3 10日100% > 0%)",
        f"  * S5.0 三档T-1成交开关 (NO_PROMOTE不顶位): {m['mkt_amt_yi']:.1f}亿 ({m['mkt_amt_t']:.4f}T) 档位={s5r.get('tier_label', 'N/A')} | 实盘统一满仓(0.995) [回测参考权重: 2to3={s5r.get('w_05_10_10', 0):.1f}/L4={s5r.get('w_05_10_15', 0):.1f}] | 1to2_S1c={'ON' if s5r.get('s1c_active') else 'OFF'}",
        f"  * 独立五板[2026年7月后有效] [1.3T,2.2T)护栏: {s5ban_st} | 独立卡异动[P0.2, 2026年10月后有效, [1.3T,2.2T)]: {kd_gate_st} | 独立20cm[小副仓,>=1.7T]: {'ON' if m.get('duli20cm_amt_ok') else 'OFF'} | 独立四板[主仓p=15.0,1.30T..1.85T&量比<=1.15]: {'ON(甜区)' if m.get('duli4b_gate_ok') else ('过热警示(>=2.0T)' if m.get('duli4b_overheat_ge20t') else 'OFF(非甜区/量比>1.15)')}",
        f"  * 独立策略连亏红灯哨兵(任一策略连续2笔<=-5%提醒排查): {rg_short}",
        *rg_warn_lines,
        f"  * 高标 s_high preW1 两连亏熔断 (<=-5.0%): {cb_line}",
        f"  * 连冰3日最大: {m['mkt_ice_3d_max']} (连冰={m['mkt_ice_streak']}) | VetoL4_Ice>=3: {'ON(停L4)' if m['veto_l4_ice3'] else 'OFF(放行L4)'}",
        f"  * 申万二级>=4板虹吸受阻行业 (仅拦L1+L4): {sw2_str}",
        f"  * 重点监控红灯(A1, start<=buy<=end): {zd_str}",
        f"  * 近10日发函禁买(A2): {len(m['reg_letter_10d_codes'])}只 {m['reg_letter_10d_codes']}",
        "",
        *(([kd_mod.format_cli(kd_p), ""]) if kd_p else []),
        d20_line,
        "",
        abn12.format_cli(ab),
        "",
        format_duli_4b_tail_watch(p.get("s_duli_4b_tail_watch")),
        "",
        core30.format_cli(p["s_core30_ma5_sub_account"]) if p.get("s_core30_ma5_sub_account") else "",
        "",
        s5_eng.format_proto_a_cli(p["s_proto_a_3to4_watch"]) if p.get("s_proto_a_3to4_watch") else "",
        f"\n[4] 淘股吧核心4人 x astock2 主线融合摘要 (card_buy={tg['target_buy_d']} | news={tg['news_date']} | 日期对齐={tg['date_aligned_to_buy']}):",
        f"  * 主线前5: {' / '.join(tg['top_themes']) or '空'}",
        f"  * >=2人共振({len(tg['core4_ge2_resonance'])}只): " + (" | ".join(
            f"{x['c6']}{x['name']}({x['n_kol']}人:{','.join(x['kols'])})" for x in tg["core4_ge2_resonance"][:8]
        ) or "无"),
        f"  * 主线避雷({len(tg['risk_alerts'])}只): " + (" | ".join(
            f"{x['c6']}{x['name']}[{x['risk_alert'][:16]}]" for x in tg["risk_alerts"][:6]
        ) or "无"),
    ])

    n_buys = s45.get("narrow_buys") or []
    n_pend = s45.get("narrow_pending") or []
    w_list = s45.get("wide_fallback_k1") or p.get("wide_fallback_k1") or []
    cov_s = "全12策略对齐" if s45.get("cache_aligned") else "局部扫描(5缓存基准日!=sig_date)"
    scan_st = s45.get("scan_status") or {}
    bad_scans = {k: v for k, v in scan_st.items() if any(tok in str(v) for tok in ("unavailable", "error", "skipped"))}
    if p.get("mode") == "premarket":
        if bad_scans:
            lines.append(f"\n  [RED_SCAN_FAULT] 策略引擎扫描异常: {bad_scans}")
        lines.extend(wl_helper.format_premarket_section(p.get("premarket_watchlist") or {}, rg_res=rg_res))
    else:
        lines.append(f"\n[5] S6.2 主仓纯窄口径状态 (Tier 0 独立五板>独立卡异动 + 主仓9常驻 + 第2层控异动V3/独立四板/科技Top2让位, 100%纯净直通QMT | {cov_s}):")
        if bad_scans:
            lines.append(f"  [RED_SCAN_FAULT] 策略引擎扫描异常(绝非合法空仓): {bad_scans}")
        if n_buys:
            lines.append("  * 窄口径已过线: " + " | ".join(
                f"[{x['strategy_name']}] {x['code6']} {x['name']}(分={x['score']}" + (f", {x['note']}" if x.get("note") else "") + ")"
                for x in n_buys
            ))
        elif n_pend:
            lines.append("  * 窄口径盘前待定(待09:25): " + " | ".join(f"[{x['strategy_name']}] {x['code6']} {x['name']}" for x in n_pend))
        else:
            lines.append("  * 全市场窄口径买单: 0只（空仓）")
        lines.append("  * S6.0 主仓 20 项宽口径 k=1 已全部退役（Pure Narrow Only，零宽口径兜底；保留 T9a_SAFE_5F 精简与 L2_M30 弱开斩仓）。")

    y_list = ab.get("s3_yellow_wide_k1") or []
    lines.append(
        f"  * S6.0 第2层让路 s_abn12 (S4_Pure ±3.5% > C3_A14 [-4%,+2%] 含20cm | >=1.3T={'ON' if ab.get('vol_gate_ge13t_ok') else 'OFF'}): "
        f"有效触发={len(ab.get('combo_triggered') or [])}只(S4={len(ab.get('s4_triggered') or [])}/C3={len(ab.get('c3_a14_triggered') or [])})"
        f" | 黄灯宽口径 k=1={len(y_list)}只"
    )
    for y in y_list:
        lines.append(f"    ★ [副仓黄灯宽口径 k=1] {y['code6']} {y['name']} | 竞价={y['open_ret_pct']:+.2f}% | 断{y['ds_zt']}d 换{y['real_turn_pct']:.1f}% 余{y['min_abn_space']:.2f}%")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="S4.5 09:25 morning pipeline & health check")
    ap.add_argument("--date", type=str, default="", help="Target buy_date YYYY-MM-DD (default: today)")
    ap.add_argument("--sig-date", type=str, default="", help="Explicit T-1 close sig_date YYYY-MM-DD")
    ap.add_argument("--live", action="store_true", help="Fetch live open prices via Tencent fetch_qq (zero yfinance)")
    ap.add_argument("--premarket", action="store_true", help="Premarket mode (skip replay EOD open)")
    ap.add_argument("--json", action="store_true", help="Print full JSON")
    ap.add_argument("--out", type=str, default="", help="Custom output JSON path")
    args = ap.parse_args()
    out_p = Path(args.out) if args.out else OUT_LATEST
    payload = build_morning_report(
        buy_date=args.date or None,
        sig_date=args.sig_date or None,
        live=args.live,
        premarket=args.premarket,
        out_path=out_p,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json else format_pipeline_report(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
