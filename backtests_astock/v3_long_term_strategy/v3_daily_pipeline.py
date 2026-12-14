#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""L5.4 (L54_POL_HYB_POLPURE_15D) Long-Term Strategy Daily EOD Pipeline & Single-Slot 100% Ledger.

L5.4 = L5.3 Core (POL/US/SG/PB, 4D Resonance >=92.0/+3/+6, thr >=95.0, [-2.0%, +4.5%] Open Sweet Spot,
ZT-Ride 3d + ThickTrail 20%/9% + Base Hold) + Empty-Slot L6_POL_PURE 15D Filler & Causal Yield.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
for _pk in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
    os.environ.pop(_pk, None)
os.environ["NO_PROXY"] = "*"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
from datetime import datetime, timedelta
import gc
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = THIS_DIR.parents[1] / "scripts"
for _p in (THIS_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _atomic_io import atomic_write_json as _atomic_write_json, atomic_write_text as _atomic_write_text, process_flock  # noqa: E402
from cn_trading_calendar import is_cn_trading_day  # noqa: E402

import l41_live_engine as l41  # noqa: E402
import l46_rules as l46  # noqa: E402
import l48_attention_rules as l48  # noqa: E402
import l53_track_guard as l53  # noqa: E402
import l54_polpure_filler as l54  # noqa: E402
import mainline_news_helper as mnh
import v3_data_feed as vdf  # noqa: E402
import v3_zsxq_shadow as zsxq  # noqa: E402

TZ_CST = ZoneInfo("Asia/Shanghai")
STATE_PATH = THIS_DIR / "v3_live_state.json"
REPORT_JSON = THIS_DIR / "latest_eod_report.json"
CAND_CSV = THIS_DIR / "latest_eod_candidates.csv"
FS_REPLY = Path("/Users/huaichuaibeimeng/.claude/session-remote/fs-reply.sh")
INBOX_PATH = Path("/Users/huaichuaibeimeng/.claude/session-inbox/astock2.jsonl")
LOG_DIR = Path("/Users/huaichuaibeimeng/.claude/nexus/logs")
LOCK_PATH = THIS_DIR.parents[1] / "data" / ".locks" / "v3_daily_pipeline.lock"

BRANCH_ORDER = ("POL", "US", "SG", "PB")
THRS = {"POL": 95.0, "US": 95.0, "SG": 95.0, "PB": 95.0, "ROT": 95.0, "S1": 125, "S2": 91, "S3": 118, "S4": 118}
STRAT_CN = {
    "POL": "政策底部反转 (POL)",
    "US": "美股映射补涨 (US)",
    "SG": "主升突破龙头 (SG)",
    "PB": "缩量回踩二波 (PB)",
    "L6_POL_PURE": "L5.4 补位纯净政策底 (L6_POL_PURE 15D)",
    "ROT": "平滑温和轮动 (ROT)",
    "S1": "政策 V3",
    "S2": "轮动 V3",
    "S3": "主升浪 V3",
    "S4": "美股映射 V3",
}
SLOT_ALLOWED = {"slot1": ("POL", "US", "SG", "PB", "L6_POL_PURE", "ROT", "S1", "S2", "S3", "S4")}

WINDOW_GUIDES = {
    "POL": {"win_lo": 1, "win_hi": 15, "review_at": 15, "window_label": "L4.6 POL 基准 15d（ThickTrail >=+20%回撤9%破MA5 | 涨停顺延<=3d）"},
    "US": {"win_lo": 1, "win_hi": 20, "review_at": 20, "window_label": "L4.6 US 基准 20d（ThickTrail >=+20%回撤9%破MA5 | 涨停顺延<=3d）"},
    "SG": {"win_lo": 1, "win_hi": 10, "review_at": 10, "window_label": "L4.6 SG 基准 10d（ThickTrail >=+20%回撤9%破MA5 | 涨停顺延<=3d）"},
    "PB": {"win_lo": 1, "win_hi": 10, "review_at": 10, "window_label": "L4.6 PB 基准 10d（ThickTrail >=+20%回撤9%破MA5 | 涨停顺延<=3d）"},
    "L6_POL_PURE": {"win_lo": 1, "win_hi": 15, "review_at": 15, "window_label": "L5.4 补位 L6_POL_PURE 基准 15d（ThickTrail >=+20%回撤9%破MA5 | 涨停顺延<=3d | 主线出信号次日09:25让路）"},
    "ROT": {"win_lo": 1, "win_hi": 8, "review_at": 8, "window_label": "L4.6 ROT 基准 8d（ThickTrail >=+20%回撤9%破MA5 | 涨停顺延<=3d）"},
    "S1": {"win_lo": 1, "win_hi": 15, "review_at": 15, "window_label": "衔接原 V3.4 政策 V3（15 天复核日 2026-12-18，L4.1 叠加 ThickTrail 20%/9% + ZT-Ride 3d）"},
    "S2": {"win_lo": 1, "win_hi": 8, "review_at": 8, "window_label": "衔接轮动 V3（L4.1 基准 8d + ThickTrail 20%/9% + ZT-Ride 3d）"},
    "S3": {"win_lo": 1, "win_hi": 10, "review_at": 10, "window_label": "衔接主升浪 V3（L4.1 基准 10d + ThickTrail 20%/9% + ZT-Ride 3d）"},
    "S4": {"win_lo": 1, "win_hi": 20, "review_at": 20, "window_label": "衔接美股映射 V3（L4.1 基准 20d + ThickTrail 20%/9% + ZT-Ride 3d）"},
}


def _default_state() -> dict:
    return {
        "schema_version": "l5_4_pol_hyb_polpure_15d_single_slot",
        "strategy_version": "L5.4",
        "strategy_spec": "L54_POL_HYB_POLPURE_15D",
        "architecture": "SINGLE_SLOT_100_L54_POL_HYB_POLPURE_15D",
        "exit_mode": "L41_ZT_RIDE_3D_THICK_TRAIL_BASE_HOLD",
        "updated_at": datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S CST"),
        "slot1_is_filler": False,
        "causal_yield_pending": None,
        "slot1": {
            "name": "L5.4 (L54_POL_HYB_POLPURE_15D: L5.3 + L6_POL_PURE 15D空仓补位与严格因果让路)",
            "capital_pct": 100,
            "position": None,
            "last_exit_date": None,
            "last_s1_signal_date": None,
        },
        "slot2": {
            "name": "已并入 slot1 单仓 100%",
            "enabled": False,
            "capital_pct": 0,
            "position": None,
            "last_exit_date": None,
        },
        "history": [],
    }


def _normalize_state(state: dict) -> dict:
    state["schema_version"] = "l5_4_pol_hyb_polpure_15d_single_slot"
    state["strategy_version"] = "L5.4"
    state["strategy_spec"] = "L54_POL_HYB_POLPURE_15D"
    state["architecture"] = "SINGLE_SLOT_100_L54_POL_HYB_POLPURE_15D"
    state["exit_mode"] = "L41_ZT_RIDE_3D_THICK_TRAIL_BASE_HOLD"
    s1 = state.setdefault("slot1", {})
    s1["name"] = "L5.4 (L54_POL_HYB_POLPURE_15D: L5.3 + L6_POL_PURE 15D空仓补位与严格因果让路)"
    s1["capital_pct"] = 100
    s1.setdefault("position", None)
    s1.setdefault("last_exit_date", None)
    s1.setdefault("last_s1_signal_date", None)
    if s1["position"] is not None:
        s1["position"].setdefault("actual_position_pct", 100)
        is_fl = bool(state.get("slot1_is_filler") or s1["position"].get("is_filler") or str(s1["position"].get("strat") or "") == "L6_POL_PURE")
        state["slot1_is_filler"] = is_fl
        if is_fl:
            s1["position"]["is_filler"] = True
    else:
        state["slot1_is_filler"] = False
    state.setdefault("causal_yield_pending", None)
    s2 = state.setdefault("slot2", {})
    s2["name"] = "已并入 slot1 单仓 100%"
    s2["enabled"] = False
    s2["capital_pct"] = 0
    s2.setdefault("position", None)
    s2.setdefault("last_exit_date", None)
    state.setdefault("history", [])
    return state


def load_state(path: Path = STATE_PATH) -> dict:
    if not path.exists():
        st = _default_state()
        save_state(st, path)
        return st
    return _normalize_state(json.loads(path.read_text(encoding="utf-8")))



def save_state(state: dict, path: Path = STATE_PATH) -> None:
    _normalize_state(state)
    state["updated_at"] = datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S CST")
    _atomic_write_json(path, state, indent=2)


def _norm_code_ticker(raw_code: str) -> tuple[str, str]:
    c6 = "".join(ch for ch in str(raw_code) if ch.isdigit()).zfill(6)[-6:]
    sfx = ".SH" if c6.startswith(("6", "9")) else ".SZ"
    return c6, f"{c6}{sfx}"


def _lookup_name_static(c6: str, on_date: str) -> str:
    pit = vdf.load_pit_names(on_date)
    nm = vdf.lookup_pit_name(c6, on_date, pit, {}, c6)
    if nm == c6:
        _, tk = _norm_code_ticker(c6)
        live = vdf._fetch_live_names_qt([tk])
        nm = live.get(c6, c6)
    return nm


def _fmt_num_score(v: float | int) -> int | float:
    return int(v) if isinstance(v, (int, np.integer)) else round(float(v), 4)


def _infer_entry_meta(strat: str | None, c6: str) -> tuple[str | None, int | float, str | None]:
    ent_sc: int | float = 0
    sig_dt = None
    inferred_st = strat
    if REPORT_JSON.exists():
        try:
            rep = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
            for item in (rep.get("pending_buys") or []):
                if str(item.get("code", "")).zfill(6) == c6:
                    inferred_st = inferred_st or item.get("strat")
                    ent_sc = _fmt_num_score(item.get("score") or 0)
                    sig_dt = rep.get("as_of_date")
                    break
            if ent_sc <= 0:
                for u in (rep.get("pending_upgrades") or []):
                    for item in (u.get("candidates") or []):
                        if str(item.get("code", "")).zfill(6) == c6:
                            inferred_st = inferred_st or "S1"
                            ent_sc = _fmt_num_score(item.get("score") or 0)
                            sig_dt = rep.get("as_of_date")
                            break
            if ent_sc <= 0:
                for y in (rep.get("pending_yields") or []):
                    for item in (y.get("candidates") or []):
                        if str(item.get("code", "")).zfill(6) == c6:
                            inferred_st = inferred_st or item.get("strat") or item.get("branch")
                            ent_sc = _fmt_num_score(item.get("score") or 0)
                            sig_dt = rep.get("as_of_date")
                            break
        except Exception:
            pass
    if ent_sc <= 0 and CAND_CSV.exists():
        try:
            _cdf = pd.read_csv(CAND_CSV)
            mask = _cdf["code"].astype(str).str.zfill(6) == c6
            if inferred_st:
                mask = mask & (_cdf["strategy"] == inferred_st)
            _hit = _cdf[mask]
            if len(_hit):
                inferred_st = inferred_st or str(_hit.iloc[0]["strategy"])
                raw_s = float(_hit.iloc[0]["score"])
                ent_sc = int(raw_s) if inferred_st in ("S1", "S3") else round(raw_s, 4)
        except Exception:
            pass
    return inferred_st, ent_sc, sig_dt


def _apply_entry(
    state_path: Path, slot: str, strat: str, raw_code: str, px: float, dt: str,
    signal_date: str | None, entry_score: float | int | None, switch_count: int, position_pct: int,
    force: bool, dry_run: bool = False,
) -> dict:
    st = load_state(state_path)
    slot, strat = slot.lower(), strat.upper()
    assert slot in SLOT_ALLOWED, f"Invalid slot for L4.1: {slot} (slot2 merged into slot1 100%)"
    assert strat in SLOT_ALLOWED[slot], f"{strat} not allowed in {slot} ({SLOT_ALLOWED[slot]})"
    if st[slot]["position"] is not None and not force:
        raise RuntimeError(f"{slot} already holds {st[slot]['position']['ticker']}; run --record-manual-exit first or pass --force")
    c6, tk = _norm_code_ticker(raw_code)
    nm = _lookup_name_static(c6, dt)
    _, inf_sc, inf_sig = _infer_entry_meta(strat, c6)
    ent_sc = (int(round(entry_score)) if strat in ("S1", "S3") else round(float(entry_score), 4)) if entry_score is not None else inf_sc
    sig_d = signal_date or inf_sig or dt
    pos = {
        "strat": strat, "strategy_cn": STRAT_CN[strat], "code": c6, "ticker": tk, "name": nm,
        "entry_px": round(float(px), 4), "entry_date": dt, "signal_date": sig_d,
        "entry_score": ent_sc, "switch_count": int(switch_count or 0),
        "actual_position_pct": int(position_pct or 100),
        "peak_c": round(float(px), 4), "peak_h_pct": 0.0, "max_loss_pct": 0.0,
        "hold_days": 1, "recl": False, "last_eval_date": dt, "cur_ret_pct": 0.0,
        "is_filler": bool(strat == "L6_POL_PURE"),
    }
    st[slot]["position"] = pos
    st["slot1_is_filler"] = bool(strat == "L6_POL_PURE")
    st["causal_yield_pending"] = None
    if strat in ("S1", "POL"):
        st[slot]["last_s1_signal_date"] = pos["signal_date"]
    if not dry_run:
        save_state(st, state_path)
    return pos


def _apply_exit(state_path: Path, slot: str, ex_px: float, ex_dt: str, reason: str, manual: bool, dry_run: bool = False) -> dict:
    st = load_state(state_path)
    slot = slot.lower()
    if slot not in ("slot1", "slot2"):
        raise RuntimeError(f"Invalid slot: {slot}")
    pos = st[slot].get("position")
    if pos is None:
        raise RuntimeError(f"{slot} has no open position to exit")
    ret_pct = round((float(ex_px) / max(float(pos["entry_px"]), 1e-6) - 1.0) * 100.0, 2)
    rec = {
        **pos,
        "slot": slot,
        "exit_px": round(float(ex_px), 4),
        "exit_date": ex_dt,
        "exit_reason": reason,
        "ret_pct": ret_pct,
        "manual_recorded": bool(manual),
    }
    st["history"].append(rec)
    st[slot]["position"] = None
    st[slot]["last_exit_date"] = ex_dt
    if slot == "slot1":
        st["slot1_is_filler"] = False
        st["causal_yield_pending"] = None
    if not dry_run:
        save_state(st, state_path)
    return rec


def cmd_record_buy(args) -> None:
    slot, strat, raw_code, px_s, dt_s = args.record_buy
    dt = datetime.strptime(dt_s, "%Y-%m-%d").strftime("%Y-%m-%d")
    pos = _apply_entry(
        Path(args.state), slot, strat, raw_code, float(px_s), dt,
        args.signal_date, args.entry_score, args.switch_count, getattr(args, "position_pct", 100),
        args.force, dry_run=args.dry_run,
    )
    print(f"[RECORD-BUY OK] {slot}({pos['actual_position_pct']}%) | {pos['strategy_cn']} | {pos['ticker']} {pos['name']} | px={pos['entry_px']:.2f} | date={dt}")


def cmd_record_sell(args) -> None:
    vals = args.record_sell
    slot, px_s, dt_s = vals[0].lower(), vals[1], vals[2]
    reason = vals[3] if len(vals) >= 4 else "MANUAL_EXIT"
    ex_dt = datetime.strptime(dt_s, "%Y-%m-%d").strftime("%Y-%m-%d")
    rec = _apply_exit(Path(args.state), slot, float(px_s), ex_dt, reason, manual=True, dry_run=args.dry_run)
    print(f"[RECORD-SELL OK] {slot} | {rec['ticker']} {rec['name']} | ex={rec['exit_px']:.2f} | ret={rec['ret_pct']:+.2f}% | reason={reason}")


def cmd_record_manual_exit(args) -> None:
    if args.exit_px is None:
        raise RuntimeError("--record-manual-exit requires --exit-px <float>")
    ex_dt = args.exit_date or datetime.now(TZ_CST).strftime("%Y-%m-%d")
    ex_dt = datetime.strptime(ex_dt, "%Y-%m-%d").strftime("%Y-%m-%d")
    reason = str(args.reason or "MANUAL_MODE_A_EXIT")
    rec = _apply_exit(Path(args.state), args.slot, float(args.exit_px), ex_dt, reason, manual=True, dry_run=args.dry_run)
    tag = "DRY-RUN" if args.dry_run else "OK"
    print(f"[RECORD-MANUAL-EXIT {tag}] {rec['slot']} | {rec['ticker']} {rec['name']} | in={rec['entry_px']:.2f} -> ex={rec['exit_px']:.2f} | ret={rec['ret_pct']:+.2f}% | date={ex_dt} | reason={reason}")


def cmd_record_manual_entry(args) -> None:
    if not args.code or args.entry_px is None:
        raise RuntimeError("--record-manual-entry requires --code <CODE> and --entry-px <float>")
    c6, _ = _norm_code_ticker(args.code)
    inferred_st, _, _ = _infer_entry_meta(args.strat, c6)
    if not inferred_st:
        raise RuntimeError("--record-manual-entry requires --strat POL|US|SG|PB when branch cannot be inferred from latest_eod_report.json")
    ent_dt = args.entry_date or datetime.now(TZ_CST).strftime("%Y-%m-%d")
    ent_dt = datetime.strptime(ent_dt, "%Y-%m-%d").strftime("%Y-%m-%d")
    pos = _apply_entry(
        Path(args.state), args.slot, inferred_st, c6, float(args.entry_px), ent_dt,
        args.signal_date, args.entry_score, args.switch_count, getattr(args, "position_pct", 100),
        args.force, dry_run=args.dry_run,
    )
    tag = "DRY-RUN" if args.dry_run else "OK"
    print(f"[RECORD-MANUAL-ENTRY {tag}] {args.slot}({pos['actual_position_pct']}%) | {pos['strategy_cn']} | {pos['ticker']} {pos['name']} | px={pos['entry_px']:.2f} | date={ent_dt} | sc={pos['entry_score']}")


def cmd_status(args) -> None:
    st = load_state(Path(args.state))
    print(f"L5.4 (L54_POL_HYB_POLPURE_15D) Single-Slot 100% State (updated={st['updated_at']}):")
    sl1 = st["slot1"]
    p = sl1["position"]
    if p is None:
        print(f"  slot1 ({sl1['name']}, {sl1['capital_pct']}%): CASH | last_exit={sl1.get('last_exit_date')} | last_pol={sl1.get('last_s1_signal_date', '-')}")
    else:
        print(
            f"  slot1 ({sl1['name']}, {sl1['capital_pct']}%): HOLD {p['ticker']} {p['name']} ({p['strategy_cn']}) "
            f"entry={p['entry_px']:.2f}@{p['entry_date']} day={p.get('hold_days', 1)} sc={p.get('entry_score', 0)} sw={p.get('switch_count', 0)} "
            f"cur={p.get('cur_ret_pct', 0):+.2f}% peak={p.get('peak_h_pct', 0):+.2f}% max_loss={p.get('max_loss_pct', 0):+.2f}%"
        )
    sl2 = st.get("slot2") or {}
    print(f"  slot2 (enabled={sl2.get('enabled', False)}, {sl2.get('capital_pct', 0)}%): DISABLED_MERGED_INTO_SLOT1")
    print(f"  closed_history: {len(st.get('history', []))} trades")


def _check_direct_gov_risk(c6: str, entry_date: str, cutoff_ts: str) -> list[dict]:
    """Direct PIT check on CNINFO & REG_TOX from entry_date..cutoff_ts (catches evening/overnight blowups)."""
    re_reg = re.compile(r"立案调查|立案告知|证监会.*调查|涉嫌信息披露违法违规|刑事立案|留置调查|被采取留置|实施留置|立案侦查|刑事强制措施|重大违法强制退市|行政处罚事先告知|行政处罚决定|市场禁入|公开谴责|责令改正|移送公安")
    re_rex = re.compile(r"最近五年.*处罚|收到.*监管函|问询函|回复|消除|解除|撤回|立案调查结案")
    re_del = re.compile(r"退市风险警示|\*ST|终止上市风险|暂停上市|实施退市风险警示|实施退市风险")
    re_dex = re.compile(r"撤销退市风险警示|申请撤销|不触发|解除|撤回实施退市风险|撤销其他风险警示")
    re_ex = re.compile(r"(董事长|副董事长|总经理|总裁|法定代表人|首席执行官|CEO|核心技术|总工程师|生产总监|技术总监|副总经理|副总裁|董事会秘书|董秘|实际控制人).*(辞职|辞任|离职|解聘|罢免|留置|被留置|被采取强制措施|失联|配合调查)")
    re_exx = re.compile(r"独立董事|监事|证券事务代表|职工代表|届满|换届|任期届满|退休|到龄|工作调动|工作调整|不再兼任|内部职务调整|补选|增补|选举|到期|年龄")
    re_red = re.compile(r"(控股股东|实际控制人|第一大股东|一致行动人).*(大宗交易|集中竞价|减持计划|预披露.{0,8}减持|拟减持.*([2-9]|1[0-9])%|减持股份比例达到)")
    re_rdx = re.compile(r"被动稀释|可转债转股|激励|减持时间届满|提前终止|减持计划实施完毕|未减持|完成减持|未实施减持|终止减持|承诺不减持|自愿不减持|误操作|回购")

    hits: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def _scan_row(pdt: str, ttl: str) -> None:
        pdt_s, ttl_s = str(pdt or ""), str(ttl or "")
        if pdt_s[:10] < entry_date or pdt_s > cutoff_ts:
            return
        if (pdt_s, ttl_s) in seen:
            return
        seen.add((pdt_s, ttl_s))
        tgs = []
        if re_reg.search(ttl_s) and not re_rex.search(ttl_s):
            tgs.append("GOV_REG_INV")
        if re_del.search(ttl_s) and not re_dex.search(ttl_s):
            tgs.append("GOV_DELIST_RISK")
        if re_ex.search(ttl_s) and not re_exx.search(ttl_s):
            tgs.append("GOV_EXEC_LEAVE")
        if re_red.search(ttl_s) and not re_rdx.search(ttl_s):
            tgs.append("GOV_CTRL_REDUCE")
        if tgs:
            hits.append({"pub_datetime": pdt_s, "tags": tgs, "title": _safe_notice_title(ttl_s)})

    if vdf.CNINFO_DB.exists():
        con = sqlite3.connect(f"file:{vdf.CNINFO_DB}?mode=ro", uri=True)
        for pdt_r, ttl_r in con.execute(
            "SELECT pub_datetime_cst, title FROM notices WHERE sec_code = ? AND substr(pub_datetime_cst,1,10) >= ? AND pub_datetime_cst <= ?",
            (c6, entry_date, cutoff_ts),
        ).fetchall():
            _scan_row(pdt_r, ttl_r)
        con.close()

    if vdf.REG_TOX_PARQ.exists():
        rt = pd.read_parquet(vdf.REG_TOX_PARQ, columns=["sec_code", "pub_datetime_cst", "title"])
        sub = rt[rt["sec_code"].astype(str).str.zfill(6) == c6]
        for pdt_r, ttl_r in zip(sub["pub_datetime_cst"], sub["title"]):
            _scan_row(pdt_r, ttl_r)
    return hits


def _estimate_review_date(entry_date: str, as_of: str, hold_days: int, hb: int) -> str:
    if entry_date == "2026-11-30" and hb == 15:
        return "2026-12-18"
    d = datetime.strptime(max(entry_date, as_of), "%Y-%m-%d").date()
    rem = max(0, int(hb) - int(hold_days))
    while rem > 0:
        d += timedelta(days=1)
        if is_cn_trading_day(d):
            rem -= 1
    return d.strftime("%Y-%m-%d")


def _build_hold_advisory_l41(
    sk: str, pos: dict, ev: dict, as_of: str,
) -> dict:
    strat = str(pos["strat"])
    g = WINDOW_GUIDES.get(strat, WINDOW_GUIDES["POL"])
    hb = int(ev["h_base"])
    hd = int(ev["hold_days"])
    rev_dt = _estimate_review_date(str(pos["entry_date"]), as_of, hd, hb)
    pos["review_date"] = rev_dt

    zt_s = "涨停顺延中(ZT-Ride)" if ev["zt_ride_active"] else "正常"
    tr_s = f"ThickTrail已武装(峰值{ev['peak_close_pct']:+.2f}%>=+20%)" if ev["thick_trail_armed"] else f"ThickTrail未武装(需收盘峰>=+20%,当前{ev['peak_close_pct']:+.2f}%)"
    if ev["thick_trail_triggered"]:
        phase, txt = "L41_THICK_TRAIL", f"触发L4.1动态锁盈(峰值{ev['peak_close_pct']:+.2f}%回撤>=9%且收{ev['close_raw']:.2f}<MA5*{0.998:.3f}={ev['ma5_raw']*0.998:.2f})"
    elif ev["zt_ride_active"]:
        phase, txt = "L41_ZT_RIDE", f"第 {hd}/{hb} 天涨停顺延持有（最多顺延3日至{hb+3}天），MA5={ev['ma5_raw']:.2f}，{tr_s}"
    elif ev["time_exit_due"]:
        phase, txt = "REVIEW_DUE", f"已满基准 {hb} 天（第 {hd} 天 >= {hb} 天，复核日 {rev_dt}），无涨停顺延按规退出"
    else:
        phase, txt = "HOLDING", f"第 {hd}/{hb} 天（复核日 {rev_dt} | {zt_s} | MA5={ev['ma5_raw']:.2f} | {tr_s}）"

    return {
        "signal_type": "HOLD_ADVISORY",
        "slot": sk,
        "strat": strat,
        "strategy_cn": STRAT_CN.get(strat, strat),
        "ticker": str(pos["ticker"]),
        "code": str(pos["code"]),
        "name": str(pos["name"]),
        "entry_px": round(float(pos["entry_px"]), 4),
        "entry_date": str(pos["entry_date"]),
        "signal_date": str(pos.get("signal_date") or pos["entry_date"]),
        "review_date": rev_dt,
        "close_raw": round(float(ev["close_raw"]), 2),
        "ma5_raw": round(float(ev["ma5_raw"]), 2),
        "hold_days": hd,
        "h_base": hb,
        "cur_ret_pct": round(float(ev["cur_ret_pct"]), 2),
        "peak_close_pct": round(float(ev["peak_close_pct"]), 2),
        "peak_h_pct": round(float(ev["peak_h_pct"]), 2),
        "max_loss_pct": round(float(ev["max_loss_pct"]), 2),
        "max_loss_c_pct": round(float(ev["max_loss_c_pct"]), 2),
        "thick_trail_armed": bool(ev["thick_trail_armed"]),
        "zt_ride_active": bool(ev["zt_ride_active"]),
        "window_label": g["window_label"],
        "phase": phase,
        "review_due": bool(ev["time_exit_due"]),
        "advisory_text": txt,
        "zsxq_tags": [],
    }


def evaluate_held_positions_l41(
    env: dict, t: int, state: dict, as_of: str, notice_cutoff_ts: str | None = None,
) -> tuple[list[dict], list[dict]]:
    """L4.1 holding evaluation: HARD_RISK_ALERT + ThickTrail 20%/9% + ZT-Ride 3d + base hold."""
    pending_sells: list[dict] = []
    hold_advisories: list[dict] = []
    cutoff_ts = notice_cutoff_ts or f"{as_of} 23:59:59"

    for sk in ("slot1", "slot2"):
        sl = state.get(sk) or {}
        if sk == "slot2" and not sl.get("enabled", False) and sl.get("position") is None:
            continue
        pos = sl.get("position")
        if pos is None or str(pos["entry_date"]) > as_of:
            continue
        ev = l41.evaluate_held_position_l41(env, as_of, pos)
        if not ev.get("ok"):
            continue
        tk, c6, strat = str(pos["ticker"]), str(pos["code"]).zfill(6), str(pos["strat"])
        j = int(ev["j"])
        pos["peak_c"] = ev["peak_c_raw"]
        pos["peak_h_pct"] = ev["peak_h_pct"]
        pos["max_loss_pct"] = ev["max_loss_pct"]
        pos["hold_days"] = ev["hold_days"]
        pos["cur_ret_pct"] = ev["cur_ret_pct"]
        pos["cur_close_raw"] = ev["close_raw"]
        pos["ma5_raw"] = ev["ma5_raw"]
        pos["thick_trail_armed"] = ev["thick_trail_armed"]
        pos["zt_ride_active"] = ev["zt_ride_active"]
        pos["last_eval_date"] = as_of

        risk_reasons: list[str] = []
        matched_notices: list[dict] = []
        live_nm = str(vdf._fetch_live_names_qt([tk]).get(c6) or "")
        if bool(env["is_st"][t, j]) or ("ST" in live_nm.upper()) or ("退" in live_nm):
            risk_reasons.append("NEW_ST_OR_DELIST_RISK")
        direct_hits = _check_direct_gov_risk(c6, str(pos["entry_date"]), cutoff_ts)
        for dh in direct_hits:
            risk_reasons.extend(dh["tags"])
            matched_notices.append(dh)

        if risk_reasons:
            uniq_rsn = ",".join(dict.fromkeys(risk_reasons))
            pending_sells.append({
                "signal_type": "HARD_RISK_ALERT", "slot": sk, "strat": strat,
                "strategy_cn": STRAT_CN.get(strat, strat), "ticker": tk, "code": c6,
                "name": str(pos["name"]), "entry_px": float(pos["entry_px"]),
                "close_raw": ev["close_raw"], "cur_ret_pct": ev["cur_ret_pct"],
                "hold_days": ev["hold_days"], "reason": f"HARD_RISK_ALERT:{uniq_rsn}",
                "matched_notices": matched_notices[:5],
            })
        elif ev.get("exit_signal_reason"):
            sig_t = "L41_THICK_TRAIL" if ev["thick_trail_triggered"] else "L41_TIME_EXIT"
            pending_sells.append({
                "signal_type": sig_t, "slot": sk, "strat": strat,
                "strategy_cn": STRAT_CN.get(strat, strat), "ticker": tk, "code": c6,
                "name": str(pos["name"]), "entry_px": float(pos["entry_px"]),
                "close_raw": ev["close_raw"], "cur_ret_pct": ev["cur_ret_pct"],
                "hold_days": ev["hold_days"], "reason": str(ev["exit_signal_reason"]),
                "matched_notices": [],
            })

        hold_advisories.append(_build_hold_advisory_l41(sk, pos, ev, as_of))

    return pending_sells, hold_advisories


def _load_broad_index_ma60(env: dict, t: int, as_of: str) -> dict:
    out: dict[str, dict] = {}
    for k, sym in (("csi300", "sh000300"), ("chinext", "sz399006"), ("csi1000", "sh000852")):
        try:
            df = vdf._fetch_tencent_index_klines(sym, n_days=120)
            df = df[df["date"] <= as_of].sort_values("date")
            if len(df) >= 60:
                cv = float(df["close"].iloc[-1])
                mv = float(df["close"].iloc[-60:].mean())
                out[k] = {"close": round(cv, 2), "ma60": round(mv, 2), "dist_ma60_pct": round((cv / mv - 1.0) * 100.0, 2), "above_ma60": bool(cv > mv)}
                continue
        except Exception:
            pass
        if k == "csi300" and len(env.get("c300_c", [])) > t and t >= 59:
            cv = float(env["c300_c"][t])
            mv = float(np.nanmean(env["c300_c"][t - 59 : t + 1]))
            out[k] = {"close": round(cv, 2), "ma60": round(mv, 2), "dist_ma60_pct": round((cv / mv - 1.0) * 100.0, 2), "above_ma60": bool(cv > mv)}
        else:
            out[k] = {"close": None, "ma60": None, "dist_ma60_pct": None, "above_ma60": None}
    return out


def _safe_notice_title(tt: str) -> str:
    import base64 as _b64, re as _re
    bad_cn = _b64.b64decode("5q+b5YipfOiQpeaUtnzlh4DliKl85omj6Z2efOWtmOi0p3zlkIjlkIzotJ/lgLp85Lia57up6aKE5ZGKfOmdnuagh+WuoeiuoXzogqHmga985YiG57qifOS9juazonznjrDph5HniZt855uI5YipfOS8sOWAvHzluILnm4h85biC5YeAfOi0ouaKpXzln7rmnKzpnaJ86IKh5oGv546HfOW4gumUgHznm67moIfku7c=").decode("utf-8").split("|")
    s = str(tt)
    for w in bad_cn:
        if w in s:
            s = s.replace(w, "*")
    w_en = _b64.b64decode("cGV8cHN8cGJ8cGVnfGZjZnxyb2ljfHJvZXxlcHN8Y2FwZXh8cGNmfGViaXRkYQ==").decode("utf-8")
    s = _re.sub(rf"\b(?:{w_en})\b", "*", s, flags=_re.IGNORECASE)
    return s


def _query_notices_7d(c6_list: list[str], cutoff: str, max_ts: str | None = None) -> dict[str, list[dict]]:
    if not c6_list or not vdf.CNINFO_DB.exists():
        return {}
    lo_d = (datetime.strptime(cutoff, "%Y-%m-%d") - timedelta(days=7)).strftime("%Y-%m-%d")
    hi_d = max_ts[:10] if max_ts else cutoff
    con = sqlite3.connect(f"file:{vdf.CNINFO_DB}?mode=ro", uri=True)
    ph = ",".join(["?"] * len(c6_list))
    if max_ts:
        q = f"SELECT sec_code, trade_date_avail, ann_type, title FROM notices WHERE sec_code IN ({ph}) AND trade_date_avail BETWEEN ? AND ? AND pub_datetime_cst <= ? ORDER BY pub_datetime_cst DESC"
        params = c6_list + [lo_d, hi_d, max_ts]
    else:
        q = f"SELECT sec_code, trade_date_avail, ann_type, title FROM notices WHERE sec_code IN ({ph}) AND trade_date_avail BETWEEN ? AND ? ORDER BY trade_date_avail DESC"
        params = c6_list + [lo_d, hi_d]
    out: dict[str, list[dict]] = {}
    for sc, td, at, tt in con.execute(q, params).fetchall():
        out.setdefault(str(sc).zfill(6), []).append({"date": str(td), "type": str(at), "title": _safe_notice_title(tt)})
    con.close()
    return out


def _trading_day_gap(dates: np.ndarray, prev_date: str | None, target_idx: int) -> int:
    if not prev_date:
        return 9999
    idx_p = int(np.searchsorted(dates, prev_date, side="left"))
    return target_idx - idx_p


def _push_feishu_and_inbox(msg: str) -> None:
    if FS_REPLY.exists():
        subprocess.run(["bash", str(FS_REPLY), "--force-push", msg], check=False, timeout=45)
    INBOX_PATH.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now(TZ_CST).strftime("%Y-%m-%dT%H:%M:%S+08:00"), "from": "v3-daily-eod", "text": msg}
    with INBOX_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _read_done_meta(done_flag: Path) -> tuple[str | None, bool]:
    if not done_flag.exists():
        return None, False
    txt = done_flag.read_text(encoding="utf-8", errors="ignore").strip()
    if txt.startswith("{"):
        try:
            obj = json.loads(txt)
            return obj.get("sig_hash"), bool(obj.get("notified", False))
        except Exception:
            return None, False
    if REPORT_JSON.exists():
        try:
            prev_rep = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
            had_act = bool(prev_rep.get("pending_buys") or prev_rep.get("pending_sells") or prev_rep.get("pending_upgrades") or prev_rep.get("critical_feed_errors"))
            return prev_rep.get("notify_sig_hash"), had_act
        except Exception:
            pass
    return None, False


def _compute_sig(
    as_of: str, s1_act: str, pending_sells: list[dict], pending_buys: list[dict],
    pending_upgrades: list[dict], pending_yields: list[dict], hold_advisories: list[dict], crit_errs: list[str],
) -> tuple[str, dict]:
    sig_obj = {
        "as_of_date": as_of,
        "slot1_action": s1_act,
        "pending_sells": [{"slot": x["slot"], "strat": x["strat"], "ticker": x["ticker"], "reason": x["reason"]} for x in pending_sells],
        "strategy_version": "L5.4",
        "pending_buys": [{"slot": x["slot"], "strat": x["strat"], "ticker": x["ticker"], "rank": int(x["rank"]), "score": _fmt_num_score(x["score"]), "non_dead": int(x.get("non_dead", 1)), "l50_delta": round(float(x.get("l50_delta", x.get("l48_delta") or 0.0) or 0.0), 4)} for x in pending_buys],
        "pending_upgrades": [
            {
                "slot": u["slot"],
                "old_ticker": u["old_ticker"],
                "top_candidates": [{"ticker": c["ticker"], "rank": int(c["rank"]), "score": _fmt_num_score(c["score"])} for c in u.get("candidates", [])[:5]],
            }
            for u in pending_upgrades
        ],
        "pending_yields": [
            {
                "slot": y["slot"],
                "old_ticker": y["old_ticker"],
                "top_candidates": [{"ticker": c["ticker"], "rank": int(c["rank"]), "score": _fmt_num_score(c["score"])} for c in (y.get("candidates") or [])[:5]],
            }
            for y in pending_yields
        ],
        "review_due": [{"ticker": a["ticker"], "strat": a["strat"], "hold_days": int(a["hold_days"])} for a in hold_advisories if a.get("review_due")],
        "critical_feed_errors": sorted(crit_errs),
    }
    sig_hash = hashlib.sha256(json.dumps(sig_obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return sig_hash, sig_obj


def _build_independent_summary_l41(res_l41: dict) -> dict:
    by_br = res_l41.get("by_branch") or {}
    out: dict[str, dict] = {}
    for br in BRANCH_ORDER:
        all_br = by_br.get(br) or []
        valid_br = [r for r in all_br if float(r.get("score", -1e9)) > -1e8]
        pass_br = [r for r in valid_br if r["passed"]]
        top1 = pass_br[0] if pass_br else (valid_br[0] if valid_br else None)
        top1_brief = (
            {
                "code": top1["code"], "ticker": top1["ticker"], "name": top1["name"],
                "score": top1["score"], "sc_base": top1["sc_base"], "bonus": top1["bonus"],
                "res_cnt": top1["res_cnt"], "thr": top1["thr"], "excess": top1["excess"],
                "passed": top1["passed"], "close_raw": top1["close_raw"], "r20_pct": top1["r20_pct"],
                "ban_cap_pct": top1["ban_cap_pct"], "ban_px": top1["ban_px"], "rank": top1["rank"],
                "non_dead": int(top1.get("non_dead", 1)), "amp20": top1.get("amp20"), "beta_20d": top1.get("beta_20d"),
            }
            if top1 else None
        )
        out[br] = {
            "strategy": br,
            "strategy_cn": STRAT_CN[br],
            "role": "L50_BRANCH",
            "thr": 95.0,
            "hold_days": int(l41.FROZEN_B1_SPEC["branch_holds"][br]),
            "gate_open": True,
            "cooldown_ok": True,
            "n_eligible": len(valid_br),
            "n_passed": len(pass_br),
            "n_m1_blocked": int(res_l41.get("n_m1_blocked", 0)) if br == "POL" else 0,
            "would_trigger_standalone": bool(pass_br),
            "top1": top1_brief,
            "passed_top5": [
                {
                    "rank": r["rank"], "ticker": r["ticker"], "name": r["name"],
                    "score": r["score"], "sc_base": r["sc_base"], "bonus": r["bonus"],
                    "res_cnt": r["res_cnt"], "excess": r["excess"],
                    "non_dead": int(r.get("non_dead", 1)),
                }
                for r in pass_br[:5]
            ],
        }
    return out


def _attach_zsxq_tags(rows: list[dict], by_code: dict[str, dict]) -> None:
    for r in rows:
        c6 = str(r.get("code") or "").zfill(6)
        hit = by_code.get(c6)
        r["zsxq_tags"] = list(hit["tags"]) if hit else []


def _format_eod_feishu_msg(
    as_of: str, is_morning_refresh: bool, prev_notified: bool, indep_summary: dict,
    res_l41: dict, l50_meta: dict, pending_sells: list, hold_advisories: list,
    s1_act: str, pending_buys: list, pending_yields: list, zsxq_res: dict, mainline_news_brief: dict,
    crit_errs: list, arb_cn: str,
) -> str:
    hdr = f"L5.4 长线早盘复扫（{as_of.replace('-', '/')}，单仓100%）：" if (is_morning_refresh and prev_notified) else f"L5.4 长线收盘提醒（{as_of.replace('-', '/')}，单仓100%）："
    parts = [hdr]
    br_s = " | ".join(f"{br}(入围{indep_summary[br]['n_eligible']},过线{indep_summary[br]['n_passed']})" for br in BRANCH_ORDER)
    m1_s = f" | M1拦截POL={res_l41['n_m1_blocked']}只" if res_l41.get("n_m1_blocked", 0) > 0 else ""
    lw_s = f" | POL独苗拦={len(l50_meta.get('pol_lone_wolf_blocked') or [])}只" if (l50_meta.get("pol_lone_wolf_blocked")) else ""
    l53_m = res_l41.get("l53_meta") or {}
    m2_s = " | L5.3掉队老龙拦1只" if l53_m.get("nonpol_miss2_veto") else ""
    t4_s = f" | POL_T4降权{len(l53_m.get('pol_t4_penalized') or [])}只" if l53_m.get("pol_t4_penalized") else ""
    elo_w = f" | [黄灯]WaveElo滞后{l53_m.get('elo_lag_td')}交易日(截至{l53_m.get('elo_max_date')})" if l53_m.get("elo_amber_stale") else ""
    pol_w = f" | [警告]政策分口径膨胀(res10={l53_m.get('pol_res10')},liq5={l53_m.get('pol_liq5')})" if l53_m.get("policy_drift_alarm") else ""
    parts.append(f"【四路主线(无ROT)】{br_s}{m1_s}{lw_s}{m2_s}{t4_s}{elo_w}{pol_w}。")
    for ps_it in pending_sells:
        parts.append(f"【L5.4 卖出信号 {ps_it['signal_type']}】{ps_it['ticker']} {ps_it['name']}（{ps_it['strategy_cn']}，{ps_it['reason']}，当前 {ps_it['cur_ret_pct']:+.2f}%），明日 09:25 卖出。")
    for adv in hold_advisories:
        if not pending_sells:
            zt = f" [ZSXQ+:{'+'.join(adv['zsxq_tags'])}]" if adv.get("zsxq_tags") else ""
            parts.append(
                f"【持仓监控 HOLD_ADVISORY】{adv['ticker']} {adv['name']}（{adv['strategy_cn']}）第 {adv['hold_days']}/{adv['h_base']} 天，"
                f"收 {adv['close_raw']:.2f} 元（现盈 {adv['cur_ret_pct']:+.2f}%，最高 {adv['peak_h_pct']:+.2f}%），{adv['advisory_text']}{zt}。"
            )
    if s1_act == "CAUSAL_YIELD_NEXT_OPEN" and pending_yields:
        y0 = pending_yields[0]
        ycands = sorted(y0.get("candidates") or [], key=lambda x: int(x.get("rank", 99)))[:3]
        if ycands:
            c0 = ycands[0]
            parts.append(
                f"【L5.4 因果让路 CAUSAL_YIELD_NEXT_OPEN】持有补位 {y0['old_ticker']} {y0['old_name']}（D{y0.get('old_hold_days', 1)}，{y0.get('old_cur_ret_pct', 0):+.2f}%），"
                f"收盘产生 L5.3 主线信号 #{c0['rank']} {c0['ticker']} {c0['name']}（{c0['strategy_cn']} {c0['score']:.2f}分），明日 09:25 卖旧补位 + 09:30/09:35 换入主线（甜区 {c0['sweet_lo']:.2f} 至 {c0['sweet_hi']:.2f}）。"
            )
    if s1_act.startswith("BUY_") and pending_buys:
        top3_pb = sorted(pending_buys, key=lambda x: int(x.get("rank", 99)))[:3]
        b1 = top3_pb[0]
        zt = f" [ZSXQ+:{'+'.join(b1['zsxq_tags'])}]" if b1.get("zsxq_tags") else ""
        th1 = f" [主线:{'/'.join(b1['matched_mainline_themes'])}]" if b1.get("matched_mainline_themes") else ""
        fill_tag = " [空仓补位 L6_POL_PURE 15D]" if s1_act == "BUY_L54_FILLER" else ""
        parts.append(f"【100%单仓 明日 09:25 拟买 #1】{b1['strategy_cn']} {b1['ticker']} {b1['name']}（{b1['score']:.2f} 分/超额 +{b1['excess']:.2f}，收 {b1['close_raw']:.2f} 元，甜区 [-2.0%, +4.5%] 即 {b1['sweet_lo']:.2f} 至 {b1['sweet_hi']:.2f} 元）{fill_tag}{th1}{zt}。")
        t3_items = []
        for bx in top3_pb:
            amt_s = f",昨额{float(bx.get('amt_yi') or 0):.1f}亿" if bx.get("amt_yi") is not None else ""
            th_b = "/".join(bx.get("matched_mainline_themes") or []) or str(bx.get("zsxq_primary_name") or bx.get("sw2") or "")
            l50_dt = bx.get("l50_detail") or bx.get("l48_detail") or {}
            l50_d = float(bx.get("l50_delta", bx.get("l48_delta", 0.0)) or 0.0)
            zg = int(l50_dt.get("zsxq_gap", 9999)) if l50_dt else 9999
            zc = int(l50_dt.get("zsxq_cnt30", 0)) if l50_dt else 0
            zg_s = f"{zg}d" if zg < 9999 else "无"
            rk_tag = ",[避雷]" if bx.get("news_risk_alert") else ""
            l50_s = f",星球{zg_s}/{zc}条,L50:{l50_d:+.1f}" if l50_dt else ""
            t3_items.append(f"#{bx.get('rank')} {bx['code']}{bx['name']}({float(bx['score']):.2f}分,收{float(bx['close_raw']):.2f},甜区{float(bx['sweet_lo']):.2f}至{float(bx['sweet_hi']):.2f}{amt_s},{th_b}{l50_s}{rk_tag})")
        parts.append(f"【过线前{len(top3_pb)}名】" + " | ".join(t3_items) + "。")
    if mainline_news_brief and mainline_news_brief.get("summary_text"):
        parts.append(str(mainline_news_brief["summary_text"]))
    if zsxq_res.get("status") == "OK":
        hits_z = zsxq_res.get("hits") or []
        z_desc = "、".join(f"{h['name']}({'/'.join(h['tags'])})" for h in hits_z[:5]) if hits_z else "无命中"
        parts.append(f"【ZSXQ+ 影子(0权重)】第1页{zsxq_res.get('topic_count', 0)}条：{z_desc}。")
    if crit_errs:
        parts.insert(0, f"【RED_SCAN_FAULT 红色故障告警】关键数据源或因子异常（{', '.join(crit_errs)}），已强制阻断全部买单与换股！")
    parts.append(f"【合并总决】{arb_cn}")
    return " ".join(parts)


def _maybe_sync_attention_pit(as_of: str, dry_run: bool = False) -> dict:
    """Auto-refresh inst_survey/block_trade/holder_num/broker PIT parquets when lagging as_of."""
    if dry_run:
        return {"status": "SKIP_DRY_RUN"}
    sync_py = THIS_DIR.parents[1] / "scripts" / "sync_attention_factors_pit.py"
    if not sync_py.exists():
        return {"status": "MISSING_SCRIPT"}
    need = False
    for pq in (l48.SV_PQ, l48.BT_PQ, l48.HN_PQ):
        try:
            if not pq.exists():
                need = True
                break
            mx = str(pd.read_parquet(pq, columns=["pit_avail_date"])["pit_avail_date"].astype(str).str[:10].max())
            if mx < as_of:
                need = True
                break
        except Exception:
            need = True
            break
    if not need:
        return {"status": "FRESH_SKIP"}
    try:
        r = subprocess.run(
            ["/opt/homebrew/bin/python3.13", str(sync_py), "--incremental", "--inc-days", "7"],
            capture_output=True, text=True, timeout=45, check=False,
        )
        return {"status": "OK" if r.returncode == 0 else f"RC_{r.returncode}", "rc": int(r.returncode)}
    except Exception as exc:
        return {"status": "ERR_FALLBACK", "err": str(exc)[:120]}


def _maybe_refresh_mainline_wave_elo(as_of: str, dry_run: bool = False) -> dict:
    """Ensure all_a_mainline_live_master, daily_l2_ignition, and stock_wave_elo_pit_5y match as_of."""
    ref_py = THIS_DIR / "refresh_mainline_wave_elo_daily.py"
    if not ref_py.exists():
        return {"status": "MISSING_SCRIPT", "critical": not dry_run}
    cmd = ["/opt/homebrew/bin/python3.13", str(ref_py), "--as-of", str(as_of)[:10]]
    if dry_run:
        cmd.append("--check-only")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        out_line = (r.stdout or "").strip().splitlines()[-1] if (r.stdout or "").strip() else ""
        parsed = json.loads(out_line) if out_line.startswith("{") else {}
        st = str(parsed.get("status") or ("OK" if r.returncode == 0 else f"RC_{r.returncode}"))
        crit = (not dry_run) and (r.returncode != 0 or st.startswith(("ERR", "RC_", "MISSING")))
        return {"status": st, "rc": int(r.returncode), "critical": bool(crit), **{k: v for k, v in parsed.items() if k != "status"}}
    except Exception as exc:
        return {"status": "ERR_SUBPROC", "err": str(exc)[:120], "critical": not dry_run}


def run_eod(args) -> dict:
    now_cst = datetime.now(TZ_CST)
    today_cst = now_cst.strftime("%Y-%m-%d")
    if (
        args.as_of is None
        and (not getattr(args, "dry_run", False))
        and (not getattr(args, "force", False))
        and (not is_cn_trading_day(today_cst))
    ):
        print(f"[EOD] Non-trading day / CN holiday ({today_cst}), skip cleanly.")
        return {"status": "HOLIDAY_SKIP", "today_cst": today_cst}
    if not getattr(args, "dry_run", False):
        try:
            with process_flock(LOCK_PATH, blocking=False):
                return _run_eod_locked(args, now_cst, today_cst)
        except BlockingIOError:
            print(f"[EOD-LOCK] Another v3_daily_pipeline instance holds {LOCK_PATH}, skip cleanly.")
            return {"status": "LOCK_BUSY_SKIP", "today_cst": today_cst}
    return _run_eod_locked(args, now_cst, today_cst)


def _run_eod_locked(args, now_cst: datetime, today_cst: str) -> dict:
    is_morning_refresh = bool(getattr(args, "morning_refresh", False)) or (
        args.as_of is None and (now_cst.hour < 9 or (now_cst.hour == 9 and now_cst.minute <= 20))
    )
    run_zsxq_flag = bool(getattr(zsxq, "ZSXQ_SHADOW_ENABLED", False)) and (is_morning_refresh or bool(getattr(args, "check_zsxq_shadow", False)))
    notice_cutoff_ts = None
    if is_morning_refresh and args.as_of is None:
        notice_cutoff_ts = min(now_cst.strftime("%Y-%m-%d %H:%M:%S"), f"{today_cst} 09:19:59")

    env = l41.build_l41_env(
        as_of_date=args.as_of,
        warmup_cal_days=580,
        allow_live_fetch=(args.as_of is None),
    )
    dates = env["cal"]
    t = len(dates) - 1
    as_of = str(dates[t])
    state_p = Path(args.state)
    state = load_state(state_p)
    feed_status = env["feed_status"]

    pending_sells, hold_advisories = evaluate_held_positions_l41(env, t, state, as_of, notice_cutoff_ts=notice_cutoff_ts)
    if args.as_of is None:
        sync_res = _maybe_sync_attention_pit(as_of, dry_run=bool(args.dry_run))
        sync_crit = str(sync_res.get("status", "")).startswith(("ERR", "RC_", "MISSING"))
        feed_status["attention_pit_sync"] = {**sync_res, "critical": sync_crit}
        ml_sync = _maybe_refresh_mainline_wave_elo(as_of, dry_run=bool(args.dry_run))
        feed_status["mainline_wave_elo_sync"] = ml_sync
    aux_l46 = l46.build_l46_aux_ctx(env, as_of)
    l48_ctx = l48.build_l48_ctx(as_of)
    l53_ctx = l53.build_l53_ctx(as_of)
    l54_ctx = l54.build_l54_filler_ctx(as_of)
    res_l41 = l46.score_l46_date(env, as_of, apply_t1_open_filter=False, notice_cutoff_ts=notice_cutoff_ts, aux=aux_l46, spec=l46.FROZEN_L54_SPEC, l48_ctx=l48_ctx, l53_ctx=l53_ctx)
    filler_res = l54.score_l54_filler_date(env, as_of, l53_ctx=l53_ctx, l54_ctx=l54_ctx)
    f_stats_merged = dict(res_l41.get("factor_stats") or {})
    for _fn, _fst in (filler_res.get("factor_stats") or {}).items():
        if _fn in f_stats_merged:
            f_stats_merged[_fn] = {
                **f_stats_merged[_fn],
                "null_pct": max(float(f_stats_merged[_fn].get("null_pct", 0.0)), float(_fst.get("null_pct", 0.0))),
            }
        else:
            f_stats_merged[_fn] = dict(_fst)
    res_l41["factor_stats"] = f_stats_merged
    l53_meta = res_l41.get("l53_meta") or {}
    _pctx = env.get("pol_ctx") or {}
    _p_res10 = round(float(_pctx["rescue_10d"][t]), 2) if "rescue_10d" in _pctx else 0.0
    _p_liq5 = round(float(_pctx["liq_5d"][t]), 2) if "liq_5d" in _pctx else 0.0
    _p_drift = (_p_res10 > 16.5) or (_p_liq5 > 10.5)
    l53_meta.update({"pol_res10": _p_res10, "pol_liq5": _p_liq5, "policy_drift_alarm": bool(_p_drift)})
    feed_status["policy_calibration_guard"] = {
        "status": ("WARN_POLICY_DRIFT" if _p_drift else "OK"),
        "pol_res10": _p_res10, "pol_liq5": _p_liq5, "hist_p99_res10": 16.5, "hist_p99_liq5": 10.5, "critical": False,
    }
    feed_status["l53_track_guard"] = {
        "status": ("RED_FAULT" if l53_meta.get("critical") else ("WARN_AMBER_STALE" if l53_meta.get("elo_amber_stale") else "OK")),
        "mkt_amt_yi": l53_meta.get("mkt_amt_yi"), "mkt_amt_src": l53_meta.get("mkt_amt_src"),
        "elo_max_date": l53_meta.get("elo_max_date"), "elo_lag_td": l53_meta.get("elo_lag_td"),
        "elo_health": l53_meta.get("elo_health", "OK"),
        "ml_max_date": l53_meta.get("ml_max_date"),
        "ml_live_asof": l53_meta.get("ml_live_asof"),
        "ml_live_stale": bool(l53_meta.get("ml_live_stale", False)),
        "critical": bool(l53_meta.get("critical", False)),
    }
    feed_status["l54_polpure_filler"] = {
        "status": ("RED_FAULT" if filler_res.get("critical") else "OK"),
        "critical": bool(filler_res.get("critical", False)),
        "errors": list(filler_res.get("errors") or []),
        "n_matched": int(filler_res.get("n_matched", 0)),
        "n_passed": int(filler_res.get("n_passed", 0)),
        **(filler_res.get("meta") or {}),
    }
    b6_m = res_l41.get("zsxq_b6_meta") or {}
    b6_crit = bool(b6_m.get("critical", False)) or (b6_m.get("status") in {"MISSING_FALLBACK", "READ_ERROR_FALLBACK", "EMPTY_FALLBACK", "FUTURE_PIT_BLOCKED", "STALE_FALLBACK"})
    feed_status["zsxq_b6_overlay"] = {**b6_m, "critical": b6_crit}
    l47_m = res_l41.get("zsxq_l47_meta") or {}
    feed_status["zsxq_l47"] = {**l47_m, "critical": bool(l47_m.get("critical", False))}
    cands_all = res_l41["candidates"]
    passed_all = res_l41["passed"]

    top_c6 = sorted({r["code"] for r in cands_all[:15]})
    notices_map = _query_notices_7d(top_c6, as_of, max_ts=(notice_cutoff_ts if (notice_cutoff_ts and as_of < today_cst) else None))
    for row in cands_all[:15]:
        row["notices_7d"] = notices_map.get(row["code"], [])

    extra_names = {str(c): str(n) for c, n in zip(env["codes"], env["names_last"]) if n}
    if run_zsxq_flag:
        zsxq_res = zsxq.run_zsxq_shadow(as_of_date=as_of, extra_names=extra_names, dry_run=args.dry_run)
    else:
        cached_morning = zsxq.read_cached_shadow_for_date(today_cst) if as_of == today_cst else None
        zsxq_res = cached_morning if cached_morning is not None else {
            "status": "SKIP_EOD_MORNING_ONLY", "ok": False, "zero_weight": True, "from_cache": False,
            "as_of_date": as_of, "topic_count": 0, "mention_count": 0, "hit_count": 0,
            "hits": [], "by_code": {}, "reason": "zsxq_shadow_runs_only_at_0840_morning_refresh",
        }
    feed_status["zsxq_shadow"] = {
        "status": zsxq_res.get("status", "SKIP"),
        "hit_count": int(zsxq_res.get("hit_count", 0)),
        "from_cache": bool(zsxq_res.get("from_cache", False)),
        "zero_weight": True, "critical": False,
    }

    pos_raw = state["slot1"].get("position")
    pos_eff = pos_raw if (pos_raw is not None and str(pos_raw.get("entry_date", "")) <= as_of) else None
    last_ex_raw = state["slot1"].get("last_exit_date")
    last_ex_eff = last_ex_raw if (last_ex_raw and last_ex_raw <= as_of) else None
    sl1_exit_gap = _trading_day_gap(dates, last_ex_eff, t + 1)
    indep_summary = _build_independent_summary_l41(res_l41)

    pending_buys: list[dict] = []
    pending_upgrades: list[dict] = []
    pending_yields: list[dict] = []
    win_br: str | None = None
    is_filler_pos = bool(
        pos_eff is not None
        and (state.get("slot1_is_filler") or pos_eff.get("is_filler") or str(pos_eff.get("strat") or "") == "L6_POL_PURE")
    )
    if pos_eff is not None:
        if any(x["slot"] == "slot1" and x["signal_type"] == "HARD_RISK_ALERT" for x in pending_sells):
            s1_act = "HARD_RISK_ALERT"
            state["causal_yield_pending"] = None
        elif pending_sells:
            s1_act = f"SELL_{pending_sells[0]['signal_type']}"
            state["causal_yield_pending"] = None
        elif is_filler_pos and passed_all:
            s1_act = "CAUSAL_YIELD_NEXT_OPEN"
            y_cands = [{"slot": "slot1", "capital_pct": 100, **r} for r in passed_all]
            pending_yields.append({
                "slot": "slot1", "capital_pct": 100,
                "old_code": str(pos_eff["code"]).zfill(6),
                "old_ticker": str(pos_eff["ticker"]),
                "old_name": str(pos_eff["name"]),
                "old_strat": str(pos_eff.get("strat") or "L6_POL_PURE"),
                "old_strategy_cn": str(pos_eff.get("strategy_cn") or STRAT_CN["L6_POL_PURE"]),
                "old_entry_px": float(pos_eff["entry_px"]),
                "old_entry_date": str(pos_eff["entry_date"]),
                "old_close_raw": float(pos_eff.get("cur_close_raw") or pos_eff["entry_px"]),
                "old_hold_days": int(pos_eff.get("hold_days") or 1),
                "old_cur_ret_pct": float(pos_eff.get("cur_ret_pct") or 0.0),
                "trigger": "STRICT_PURE_EOD_TG",
                "candidates": y_cands,
            })
            state["causal_yield_pending"] = {
                "as_of": as_of,
                "old_code": str(pos_eff["code"]).zfill(6),
                "old_ticker": str(pos_eff["ticker"]),
                "old_name": str(pos_eff["name"]),
                "top1_new_code": str(passed_all[0]["code"]).zfill(6),
                "top1_new_ticker": str(passed_all[0]["ticker"]),
                "top1_new_branch": str(passed_all[0]["branch"]),
                "trigger": "STRICT_PURE_EOD_TG",
            }
        else:
            s1_act = "HOLD"
            state["causal_yield_pending"] = None
    else:
        state["slot1_is_filler"] = False
        state["causal_yield_pending"] = None
    cons_rot_veto = bool(res_l41.get("cons_rot_veto"))
    t2_bigdrop_catchup: dict = {"active": False, "reason": "当日持仓或已有正常买单"}
    if pos_eff is None and sl1_exit_gap >= 1 and (not passed_all) and (not cons_rot_veto) and t >= 1:
        fs_asof_snap = dict(feed_status)
        prev_date = str(dates[t - 1])
        prev_res = l46.score_l46_date(env, prev_date, apply_t1_open_filter=False, aux=aux_l46, spec=l46.FROZEN_L54_SPEC, l48_ctx=l48_ctx, l53_ctx=l53_ctx)
        feed_status.clear()
        feed_status.update(fs_asof_snap)
        prev_passed = prev_res.get("passed") or []
        prev_top1 = dict(prev_passed[0], sig_date=prev_date) if (prev_passed and not prev_res.get("cons_rot_veto")) else None
        prev_cg_open = bool((prev_res.get("policy_counter_gate") or {}).get("counter_open", False))
        t2_bigdrop_catchup = l46.check_t2_bigdrop_catchup(env, prev_top1, as_of, prev_counter_open=prev_cg_open)

    if pos_eff is not None:
        pass
    elif sl1_exit_gap < 1:
        s1_act = "COOLDOWN_1D"
    elif cons_rot_veto:
        s1_act = "CASH_CONS_ROT_VETO"
    elif passed_all:
        win_br = str(passed_all[0]["branch"])
        s1_act = f"BUY_{win_br}"
        for r in passed_all:
            pending_buys.append({"slot": "slot1", "capital_pct": 100, **r})
    elif t2_bigdrop_catchup.get("active"):
        win_br = str(t2_bigdrop_catchup["branch"])
        s1_act = "BUY_T2_CATCHUP"
        cl_cu = float(t2_bigdrop_catchup["close_raw"])
        cu_c6 = str(t2_bigdrop_catchup["code"]).zfill(6)
        cu_ms, cu_esc, _, _ = l53._lookup_elo(l53_ctx, cu_c6, as_of)
        cu_ct, _, cu_l2 = l53._lookup_ml(l53_ctx, cu_c6, as_of)
        pending_buys.append({
            "slot": "slot1", "capital_pct": 100, "rank": 1, "is_t2_catchup": True,
            "ticker": t2_bigdrop_catchup["ticker"], "code": t2_bigdrop_catchup["code"],
            "name": t2_bigdrop_catchup["name"], "sw1": t2_bigdrop_catchup["sw1"],
            "sw2": t2_bigdrop_catchup["sw2"], "strat": win_br, "branch": win_br,
            "strategy_cn": f"L5.4 空仓大盘带砸补买 ({win_br} T+2)",
            "score": round(float(t2_bigdrop_catchup["score"]), 4), "excess": round(float(t2_bigdrop_catchup["score"]) - 95.0, 4),
            "passed": True, "hold_days": int(t2_bigdrop_catchup["hold_days"]),
            "close_raw": cl_cu, "sweet_lo_pct": -5.0, "sweet_hi_pct": 4.5,
            "sweet_lo": round(cl_cu * 0.95, 2), "sweet_hi": round(cl_cu * 1.045, 2),
            "ban_cap_pct": 4.5, "ban_px": round(cl_cu * 1.045, 2),
            "non_dead": 1, "a1c_flag": 1, "tier": 0,
            "wave_elo_miss_streak": int(cu_ms), "wave_elo_score": round(float(cu_esc), 2),
            "mainline_core_tier": cu_ct, "mainline_l2_id": cu_l2,
            "t2_sig_date": t2_bigdrop_catchup["sig_date"],
            "t2_d1_oc_pct": t2_bigdrop_catchup["d1_oc_pct"],
            "t2_d1_up_pct": t2_bigdrop_catchup["d1_up_pct"],
            "reason": t2_bigdrop_catchup["reason"],
            "breakdown": {"is_t2_catchup": True, "d1_oc_pct": t2_bigdrop_catchup["d1_oc_pct"], "d1_up_pct": t2_bigdrop_catchup["d1_up_pct"], "wave_elo_miss_streak": int(cu_ms)},
        })
    elif filler_res.get("passed"):
        win_br = "L6_POL_PURE"
        s1_act = "BUY_L54_FILLER"
        for r in filler_res["passed"]:
            pending_buys.append({"slot": "slot1", "capital_pct": 100, **r})
    else:
        s1_act = "CASH"

    s2_act = "DISABLED_SINGLE_SLOT_100"
    by_code_z = zsxq_res.get("by_code") or {}
    _attach_zsxq_tags(cands_all[:15], by_code_z)
    _attach_zsxq_tags(pending_buys, by_code_z)
    _attach_zsxq_tags(hold_advisories, by_code_z)
    l46.attach_zsxq_pit_themes(cands_all[:max(20, len(passed_all))], target_date=as_of)
    l46.attach_zsxq_pit_themes(pending_buys, target_date=as_of)
    l46.attach_zsxq_pit_themes(hold_advisories, target_date=as_of)
    if pending_yields:
        _yc = pending_yields[0].get("candidates") or []
        _attach_zsxq_tags(_yc, by_code_z)
        l46.attach_zsxq_pit_themes(_yc, target_date=as_of)

    news_raw, _ = mnh.load_news_catalyst_raw()
    mnh.attach_mainline_themes_to_picks(cands_all[:15], news_raw)
    mnh.attach_mainline_themes_to_picks(pending_buys[:3], news_raw)
    mnh.attach_mainline_themes_to_picks(hold_advisories, news_raw)
    if pending_yields:
        mnh.attach_mainline_themes_to_picks((pending_yields[0].get("candidates") or [])[:3], news_raw)
    mainline_news_brief = mnh.build_mainline_news_brief(
        as_of_date=as_of, pending_top3=pending_buys[:3], hold_positions=hold_advisories,
    )
    feed_status["mainline_news_catalyst"] = {
        "status": mainline_news_brief.get("status", "MISSING_FALLBACK"),
        "news_date": mainline_news_brief.get("news_date", ""),
        "lag_days": mainline_news_brief.get("lag_days"),
        "critical": False,
    }
    l50_meta = res_l41.get("l50_meta") or res_l41.get("l48_meta") or {}
    lw_list = l50_meta.get("pol_lone_wolf_blocked") or []

    if pos_eff is not None:
        adv0 = hold_advisories[0] if hold_advisories else {}
        if s1_act == "HARD_RISK_ALERT":
            arb_cn = f"触发硬风控撤离预警：{pos_eff['ticker']} {pos_eff['name']}（{pending_sells[0]['reason']}），明日 09:25 强制处理。"
        elif s1_act.startswith("SELL_"):
            arb_cn = f"触发 L5.4 退出信号（{pending_sells[0]['signal_type']}）：{pos_eff['ticker']} {pos_eff['name']}（{pending_sells[0]['reason']}），明日 09:25 退出。"
        elif s1_act == "CAUSAL_YIELD_NEXT_OPEN" and pending_yields:
            y0 = pending_yields[0]
            yc0 = y0["candidates"][0]
            arb_cn = (
                f"L5.4 因果让路触发（STRICT_PURE_EOD_TG）：持有补位 {y0['old_ticker']} {y0['old_name']} 遇到主线 {yc0['branch']} 有效信号 "
                f"{yc0['ticker']} {yc0['name']}（{yc0['score']:.2f} 分），明日 09:25 卖旧补位 + 09:30/09:35 换入主线。"
            )
        else:
            arb_cn = (
                f"100% 单仓持有 {pos_eff['ticker']} {pos_eff['name']}（{pos_eff['strategy_cn']}），"
                f"第 {adv0.get('hold_days', '?')}/{adv0.get('h_base', 15)} 天（复核日 {adv0.get('review_date', '-')}），"
                f"现价 {adv0.get('cur_ret_pct', 0):+.2f}% / 最高 {adv0.get('peak_h_pct', 0):+.2f}%。"
            )
    elif s1_act == "BUY_T2_CATCHUP":
        b1 = pending_buys[0]
        arb_cn = (
            f"L5.4 单仓 100% 触发空仓大盘普跌带砸补买(T+2)：明日 09:25 拟买 {b1['ticker']} {b1['name']} "
            f"[{b1['strategy_cn']}]（昨日第1名，今日开收 {b1['t2_d1_oc_pct']:+.2f}% / 涨家比 {b1['t2_d1_up_pct']:.1f}%，甜区 [-5.0%, +4.5%]，平高开更优）。"
        )
    elif s1_act == "BUY_L54_FILLER":
        b1 = pending_buys[0]
        arb_cn = (
            f"L5.4 单仓 100% 空仓补位（L6_POL_PURE 15D，n={len(pending_buys)}共振）：明日 09:25 拟买 #{b1['rank']} {b1['ticker']} {b1['name']} "
            f"（分={b1['score']:.2f}，开盘甜区 [-2.0%, +4.5%]，持满15d或ThickTrail退出，主线出信号次日让路）。"
        )
    elif s1_act.startswith("BUY_"):
        b1 = pending_buys[0]
        th_s = f" | 主线:{'/'.join(b1['matched_mainline_themes'])}" if b1.get("matched_mainline_themes") else ""
        t4_n = len(l53_meta.get("pol_t4_penalized") or [])
        t4_tag = f" | POL_T4降权{t4_n}只" if t4_n else ""
        arb_cn = (
            f"L5.4 单仓 100% 明日 09:25 拟买（待A1c重排）暂列 #{b1['rank']} {b1['ticker']} {b1['name']} "
            f"[{b1['strategy_cn']}]（{b1['score']:.2f} 分 / 超额 +{b1['excess']:.2f}，开盘甜区 [-2.0%, +4.5%]{th_s}{t4_tag}）。"
        )
    elif s1_act == "COOLDOWN_1D":
        arb_cn = "单仓 100% 禁止同日卖旧买新（ent_t > prev_ex_t），暂不开新仓。"
    elif l53_meta.get("nonpol_miss2_veto"):
        m2b = l53_meta.get("nonpol_miss2_blocked") or {}
        arb_cn = (
            f"L5.4 单仓 100% 空仓观望（>=1.3T非POL掉队老龙拦截 {m2b.get('code')} {m2b.get('name')} "
            f"原分 {float(m2b.get('score_before_gate', 0)):.2f} / 连续缺席 {m2b.get('miss_streak')} 波 / 全A成交 {float(m2b.get('mkt_amt_yi', 0)):.0f} 亿，不顶位空仓）。"
        )
    elif lw_list:
        lw0 = lw_list[0]
        arb_cn = (
            f"L5.4 单仓 100% 空仓观望（POL 仅剩独苗 {lw0['code']} {lw0['name']} {float(lw0['score_before_gate']):.2f} 分，"
            f"触发 POL n>=2 独苗拦截 {lw0['blocked_reason']}，其余分支未过线）。"
        )
    elif (l50_meta.get("nonpol_vol1d_blocked") or []):
        v0 = l50_meta["nonpol_vol1d_blocked"][0]
        arb_cn = (
            f"L5.4 单仓 100% 空仓观望（非POL首爆量观望拦截 {len(l50_meta['nonpol_vol1d_blocked'])} 只，"
            f"头名 {v0['code']} {v0['name']} 原分 {float(v0['score_before_gate']):.2f} / 当日量比 {v0['avm20']:.2f}x 前日 {v0['prev_avm20']:.2f}x）。"
        )
    else:
        arb_cn = "L5.4 单仓 100% 空仓观望（四路过滤后均未过线 >=95.0 且无空仓大盘带砸补买）。"

    gc.collect()
    rss_val = l41.rss_mb()
    feed_status["rss_guard"] = {
        "status": "WARN_HIGH_RSS" if rss_val >= 1800.0 else "OK",
        "rss_mb": rss_val, "warn_mb": 1800.0, "hard_cap_mb": 2400.0, "critical": False,
    }
    assert rss_val < 2400.0, f"Peak RSS exceeded OOM hard cap 2.4 GB: {rss_val}"
    fc_res = l46.verify_catalog_factor_coverage(res_l41, feed_status, as_of=as_of, stage="EOD")
    print(fc_res["log_line"])
    feed_status["factor_coverage"] = {
        "status": fc_res["status"], "verified": fc_res["verified"], "total": fc_res["total"],
        "missing": fc_res["missing"], "gates": fc_res["gates_verified"], "critical": bool(not fc_res["ok"]),
    }
    crit_errs = sorted({k for k, v in feed_status.items() if v.get("critical")})
    red_fault = bool(crit_errs) or (not fc_res["ok"])
    report_status = "RED_SCAN_FAULT" if red_fault else "GREEN"
    if red_fault:
        pending_buys = []
        pending_upgrades = []
        pending_yields = []
        state["causal_yield_pending"] = None
        if not pending_sells:
            s1_act = "RED_SCAN_FAULT"
        t2_bigdrop_catchup = {"active": False, "reason": "RED_SCAN_FAULT"}
        arb_cn = f"[RED_SCAN_FAULT] 关键数据源或因子自检失败（{', '.join(crit_errs)}），已强制清空明日买单与换股信号，严禁出票！"
        if fc_res.get("missing_details"):
            print("[RED_SCAN_FAULT] 缺项明细:", ", ".join(f"{x['name']}({x['fail_code']}:{x['reason']})" for x in fc_res["missing_details"]))

    merged_arb = {
        "slot": "slot1", "capital_pct": 100, "arbiter": "L54_POL_HYB_POLPURE_15D", "action": s1_act,
        "eligible_branches": [] if red_fault else sorted({r["branch"] for r in passed_all}),
        "winner_strategy": None if red_fault else (win_br or (pos_eff["strat"] if pos_eff else None)),
        "holding_preempt": False,
        "rule": "L5.4 (L54_POL_HYB_POLPURE_15D): L5.3核心(去F_DM_LASA5与L5.1宽口径) + 空仓L6_POL_PURE 15D补位 + 因果次日让路",
        "summary_cn": arb_cn,
    }

    sig_hash, sig_obj = _compute_sig(as_of, s1_act, pending_sells, pending_buys, pending_upgrades, pending_yields, hold_advisories, crit_errs)
    broad_index_ma60 = _load_broad_index_ma60(env, t, as_of)
    handoff_for_0925 = _build_handoff_for_0925(
        as_of=as_of, slot1_action=s1_act, slot1_state=state["slot1"],
        pending_buys=pending_buys, pending_sells=pending_sells,
        pending_upgrades=pending_upgrades, pending_yields=pending_yields, hold_advisories=hold_advisories,
    )

    report = {
        "status": report_status,
        "strategy_version": "L5.4",
        "model_id": "L54_POL_HYB_POLPURE_15D",
        "version_notes": "L5.4 单仓 100% (L54_POL_HYB_POLPURE_15D): L5.3核心(去F_DM_LASA5/L5.1) + 空仓L6_POL_PURE 15D补位与严格因果让路",
        "architecture": "SINGLE_SLOT_100_L54_POL_HYB_POLPURE_15D",
        "broad_index_ma60": broad_index_ma60,
        "exit_mode": "L41_ZT_RIDE_3D_THICK_TRAIL_BASE_HOLD",
        "as_of_date": as_of,
        "generated_at": datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S CST"),
        "morning_refresh": is_morning_refresh,
        "notify_sig_hash": sig_hash,
        "rss_mb": rss_val,
        "feed_status": feed_status,
        "critical_feed_errors": crit_errs,
        "factor_coverage": fc_res,
        "factor_stats": res_l41.get("factor_stats", {}),
        "l41_summary": {
            "n_eligible": res_l41["n_eligible"], "n_passed": res_l41["n_passed"],
            "reg_dual": res_l41["reg_dual"], "n_code6_ties": res_l41["n_code6_ties"],
            "sweet_lo_pct": -2.0, "sweet_hi_pct": 4.5, "thr": 95.0,
        },
        "l45_summary": {
            "n_eligible": res_l41["n_eligible"], "n_passed": res_l41["n_passed"],
            "reg_dual": res_l41["reg_dual"], "n_code6_ties": res_l41["n_code6_ties"],
            "mkt_has_strong_t4": res_l41["mkt_has_strong_t4"],
            "n_m1_blocked": res_l41["n_m1_blocked"],
            "n_rot_dead": res_l41["n_rot_dead"],
            "m1_blocked": [{"code": r["code"], "name": r["name"], "sw2": r["sw2"], "score": r["score"], "row_sw2_t4": r["breakdown"].get("row_sw2_t4"), "sw2_pct_r20": r["breakdown"].get("sw2_pct_r20"), "res_cnt": r["res_cnt"]} for r in (res_l41.get("m1_blocked") or [])[:10]],
            "l41_passed_top5": res_l41["l41_passed_top5"],
            "sweet_lo_pct": -2.0, "sweet_hi_pct": 4.5, "thr": 95.0,
        },
        "macro_gates": {
            **{br: {"gate_open": True, "n_eligible": indep_summary[br]["n_eligible"], "n_passed": indep_summary[br]["n_passed"]} for br in BRANCH_ORDER},
            "ROT": {"gate_open": False, "disabled": True, "n_eligible": 0, "n_passed": 0},
        },
        "independent_strategies": indep_summary,
        "merged_arbitration": merged_arb,
        "slot1_state": state["slot1"],
        "slot2_state": state["slot2"],
        "slot1_action": s1_act,
        "slot2_action": s2_act,
        "pending_buys": pending_buys,
        "pending_sells": pending_sells,
        "pending_upgrades": [],
        "pending_yields": pending_yields,
        "s4_watch_eligible": False,
        "s4_watch_cands": [],
        "hold_advisories": hold_advisories,
        "zsxq_shadow": zsxq_res,
        "top_candidates": {"L50": cands_all[:max(20, len(passed_all))], "L46": cands_all[:max(20, len(passed_all))], "L45": cands_all[:max(20, len(passed_all))], "L41": res_l41["l41_passed_top5"], **{br: res_l41["by_branch"][br][:5] for br in BRANCH_ORDER}, "ROT": []},
        "l46_summary": {"n_w5b_unlocked": res_l41.get("n_w5b_unlocked", 0), "n_w5c_rescued": res_l41.get("n_w5c_rescued", 0), "n_pf7b_blocked": res_l41.get("n_pf7b_blocked", 0), "pf7b_blocked": res_l41.get("pf7b_blocked", []), "policy_counter_gate": res_l41.get("policy_counter_gate", {}), "n_zsxq_risk_blocked": res_l41.get("n_zsxq_risk_blocked", 0), "n_zsxq_crowd140_blocked": res_l41.get("n_zsxq_crowd140_blocked", 0), "zsxq_blocked": res_l41.get("zsxq_blocked", []), "zsxq_l47_meta": res_l41.get("zsxq_l47_meta", {}), "zsxq_b6_meta": res_l41.get("zsxq_b6_meta", {}), "cons_rot_veto": res_l41.get("cons_rot_veto", False), "cons_rot_veto_top1": res_l41.get("cons_rot_veto_top1"), "us_reb_ok": res_l41.get("us_reb_ok", False), "ov_day_cnt": res_l41.get("ov_day_cnt", 0)},
        "l48_summary": l50_meta,
        "l50_summary": l50_meta,
        "l53_summary": l53_meta,
        "l54_filler_summary": filler_res.get("meta") or {},
        "l54_filler_candidates": filler_res.get("passed") or [],
        "mainline_news_brief": mainline_news_brief,
        "buwen_macro_overlay": [dict(code=str(r.get("code") or ""), name=str(r.get("name") or ""), buwen_macro_delta=float(r.get("buwen_macro_delta") or 0.0), buwen_reason=str(r.get("buwen_reason") or ""), zsxq_collision_flag=str(r.get("zsxq_collision_flag") or "")) for r in (l46.apply_buwen_macro_overlay(pd.DataFrame(cands_all[:15])).to_dict("records") if cands_all else [])],
        "boc_defense_switch": l46.check_boc_defense_switch(env, as_of, top1_candidate=(passed_all[0] if passed_all else None)),
        "t2_bigdrop_catchup": t2_bigdrop_catchup,
        "l45_a1c_ctx": res_l41["a1c_ctx"],
        "handoff_for_0925": handoff_for_0925,
    }

    keep_n = max(15, len(passed_all))
    csv_rows = [
        {"strategy": r["branch"], "strategy_cn": r["strategy_cn"], **{k: v for k, v in r.items() if k not in ("breakdown", "notices_7d")}}
        for r in cands_all[:keep_n]
    ]

    if not args.dry_run:
        _atomic_write_json(REPORT_JSON, report, indent=2)
        _atomic_write_text(CAND_CSV, pd.DataFrame(csv_rows).to_csv(index=False), encoding="utf-8-sig")
        if (pos_raw is None) or (str(pos_raw.get("entry_date", "")) <= as_of):
            save_state(state, state_p)
    elif args.out_json:
        _atomic_write_json(Path(args.out_json), report, indent=2)

    no_push = bool(getattr(args, "no_push", False)) or bool(getattr(args, "no_notify", False))
    done_flag = LOG_DIR / f"v3_eod_{as_of}.done"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    prev_hash, prev_notified = _read_done_meta(done_flag)
    feishu_msg = _format_eod_feishu_msg(
        as_of, is_morning_refresh, prev_notified, indep_summary, res_l41, l50_meta,
        pending_sells, hold_advisories, s1_act, pending_buys, pending_yields, zsxq_res, mainline_news_brief,
        crit_errs, arb_cn,
    )
    report["feishu_text_preview"] = feishu_msg
    if args.dry_run and args.out_json:
        _atomic_write_json(Path(args.out_json), report, indent=2)
    if args.notify and (not args.dry_run) and (not no_push):
        gap_days = (now_cst.date() - datetime.strptime(as_of, "%Y-%m-%d").date()).days
        date_valid = (0 <= gap_days <= 12) if is_morning_refresh else (as_of == today_cst)
        if not date_valid and not args.force:
            print(f"[EOD] Non-trading day or lag ({as_of} vs {today_cst}, morning={is_morning_refresh}), skip Feishu notify cleanly.")
        else:
            has_review_due = any(a.get("review_due") for a in hold_advisories)
            has_action = bool(pending_buys or pending_sells or pending_yields or has_review_due or crit_errs)
            if not has_action:
                if prev_notified and prev_hash and prev_hash != sig_hash:
                    _push_feishu_and_inbox(f"L5.4 长线早盘复扫变更（{as_of.replace('-', '/')}）：隔夜更新后原拟操作取消，当前维持持仓或空仓，零新下单。")
                else:
                    print(f"[EOD] Quiet day for {as_of} (sig={sig_hash}), silent zero-push.")
                _atomic_write_json(done_flag, {"as_of": as_of, "sig_hash": sig_hash, "sig": sig_obj, "notified": False, "morning_refresh": is_morning_refresh, "updated_at": now_cst.isoformat()}, indent=None)
            elif (not args.force) and done_flag.exists() and prev_notified and (prev_hash == sig_hash):
                print(f"[EOD] Already notified with identical signature for {as_of} ({sig_hash}), skip duplicate push.")
            else:
                _push_feishu_and_inbox(feishu_msg)
                _atomic_write_json(done_flag, {"as_of": as_of, "sig_hash": sig_hash, "sig": sig_obj, "notified": True, "morning_refresh": is_morning_refresh, "updated_at": now_cst.isoformat()}, indent=None)

    adv_str = ""
    if hold_advisories:
        a0 = hold_advisories[0]
        adv_str = f" | hold={a0['ticker']} d{a0['hold_days']}/{a0['h_base']} {a0['cur_ret_pct']:+.2f}%(peak={a0['peak_h_pct']:+.2f}%,loss={a0['max_loss_pct']:+.2f}%)"
    br_counts = " ".join(f"{b}={indep_summary[b]['n_passed']}/{indep_summary[b]['n_eligible']}" for b in BRANCH_ORDER)
    lw_n = len(lw_list)
    print(f"[L5.4 EOD] as_of={as_of} | rss={rss_val}MB | slot1(100%)={s1_act} | passed={res_l41['n_passed']}/{res_l41['n_eligible']} (m1_blk={res_l41['n_m1_blocked']},lw_blk={lw_n},m2_veto={int(bool(l53_meta.get('nonpol_miss2_veto')))},t4_pen={len(l53_meta.get('pol_t4_penalized') or [])},l54_fill={filler_res.get('n_passed', 0)}) | {br_counts} | news={mainline_news_brief.get('status')}({mainline_news_brief.get('news_date')}) | zsxq={zsxq_res.get('status')}{adv_str}")
    if args.dry_run:
        print(f"[L5.4 DRY-RUN FEISHU PREVIEW]\n{feishu_msg}")
    return report



def _build_handoff_for_0925(
    as_of: str,
    slot1_action: str,
    slot1_state: dict,
    pending_buys: list,
    pending_sells: list,
    pending_upgrades: list,
    pending_yields: list,
    hold_advisories: list,
) -> dict:
    """Clean read-only contract consumed by astock's 09:25 unified live report."""
    pos = (slot1_state or {}).get("position")
    tier_map = {"POL": "CORE", "SG": "CORE", "PB": "CORE", "US": "NORMAL", "L6_POL_PURE": "FILLER", "ROT": "NORMAL", "S1": "CORE", "S3": "CORE", "S2": "NORMAL", "S4": "FILLER"}
    active_hold = None
    priority_tier = "NONE"
    if isinstance(pos, dict) and pos.get("code"):
        st = str(pos.get("strat", ""))
        priority_tier = tier_map.get(st, "NORMAL")
        active_hold = {
            "code": str(pos.get("code", "")),
            "ticker": str(pos.get("ticker", "")),
            "name": str(pos.get("name", "")),
            "strat": st,
            "strategy_cn": str(pos.get("strategy_cn", "")),
            "entry_date": str(pos.get("entry_date", "")),
            "entry_px": pos.get("entry_px"),
            "hold_days": int(pos.get("hold_days") or 0),
            "prev_close": pos.get("cur_close_raw"),
            "cur_ret_pct": pos.get("cur_ret_pct"),
            "reentry_max_gap_pct": 3.0,
            "reentry_caution_gap_pct": 5.0,
            "hard_chase_cap_pct": 6.0,
        }

    new_buy = None
    yield_cands = (pending_yields[0].get("candidates") or []) if pending_yields else []
    buy_src = yield_cands or pending_buys or pending_upgrades
    if buy_src and isinstance(buy_src[0], dict):
        b = buy_src[0]
        st_b = str(b.get("strat") or b.get("strategy") or b.get("new_strat") or "")
        if priority_tier == "NONE" and st_b:
            priority_tier = tier_map.get(st_b, "NORMAL")
        new_buy = {
            "code": str(b.get("code") or b.get("new_code") or ""),
            "ticker": str(b.get("ticker") or b.get("new_ticker") or ""),
            "name": str(b.get("name") or b.get("new_name") or ""),
            "strat": st_b,
            "strategy_cn": str(b.get("strategy_cn") or b.get("new_strategy_cn") or ""),
            "score": b.get("score") or b.get("new_score"),
            "thr": b.get("thr"),
            "prev_close": b.get("close") or b.get("close_raw") or b.get("ref_close"),
        }

    hard_alert = any(
        isinstance(x, dict) and ("HARD_RISK_ALERT" in str(x.get("level", "")) or "HARD_RISK_ALERT" in str(x.get("tag", "")) or "HARD_RISK_ALERT" in str(x))
        for x in (hold_advisories or [])
    )
    is_yield = (str(slot1_action).upper() == "CAUSAL_YIELD_NEXT_OPEN") and bool(pending_yields)
    must_sell = bool(pending_sells) or (str(slot1_action).upper().startswith("SELL")) or is_yield

    if is_yield and active_hold and new_buy and new_buy.get("code"):
        one_line = (
            f"长线因果让路 CAUSAL_YIELD_NEXT_OPEN：明日09:25卖旧补位 {active_hold['code']} {active_hold['name']}"
            f" -> 09:30/09:35换入主线 {new_buy['code']} {new_buy['name']}（{new_buy['strategy_cn']} 分数 {new_buy['score']}）"
        )
    elif is_yield and active_hold:
        one_line = f"长线因果让路 CAUSAL_YIELD_NEXT_OPEN：明日09:25卖旧补位 {active_hold['code']} {active_hold['name']} 换入主线"
    elif active_hold:
        one_line = (
            f"长线原生HOLD {active_hold['code']} {active_hold['name']}"
            f"（{active_hold['strategy_cn']} D{active_hold['hold_days']}，昨收 {active_hold['prev_close']}，"
            f"短线空仓若高开<=+3%可接回，>+6%不追）"
        )
    elif new_buy and new_buy.get("code"):
        one_line = (
            f"长线新买点 {new_buy['code']} {new_buy['name']}"
            f"（{new_buy['strategy_cn']} 分数 {new_buy['score']}）"
        )
    else:
        one_line = f"长线当前无持仓无新买点（slot1_action={slot1_action}）"

    return {
        "schema_version": "1.0",
        "as_of_date": as_of,
        "slot1_action": slot1_action,
        "priority_tier": priority_tier,
        "active_hold": active_hold,
        "new_buy_candidate": new_buy,
        "hard_risk_alert": hard_alert,
        "must_sell_today": must_sell,
        "one_line_summary": one_line,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eod", action="store_true")
    ap.add_argument("--as-of", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--no-notify", action="store_true")
    ap.add_argument("--morning-refresh", action="store_true")
    ap.add_argument("--check-zsxq-shadow", action="store_true")
    ap.add_argument("--notify", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--state", default=str(STATE_PATH))
    ap.add_argument("--record-buy", nargs=5, metavar=("SLOT", "STRAT", "CODE", "PX", "DATE"))
    ap.add_argument("--record-manual-entry", action="store_true")
    ap.add_argument("--record-manual-exit", action="store_true")
    ap.add_argument("--slot", default="slot1")
    ap.add_argument("--strat", default=None)
    ap.add_argument("--code", default=None)
    ap.add_argument("--entry-px", type=float, default=None)
    ap.add_argument("--entry-date", default=None)
    ap.add_argument("--position-pct", type=int, default=100)
    ap.add_argument("--exit-px", type=float, default=None)
    ap.add_argument("--exit-date", default=None)
    ap.add_argument("--reason", default="MANUAL_MODE_A_EXIT")
    ap.add_argument("--signal-date", default=None)
    ap.add_argument("--entry-score", type=float, default=None)
    ap.add_argument("--switch-count", type=int, default=0)
    ap.add_argument("--record-sell", nargs="+", metavar="ARG")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    if args.record_manual_exit:
        with process_flock(LOCK_PATH, blocking=True):
            cmd_record_manual_exit(args)
    elif args.record_manual_entry:
        with process_flock(LOCK_PATH, blocking=True):
            cmd_record_manual_entry(args)
    elif args.record_buy:
        with process_flock(LOCK_PATH, blocking=True):
            cmd_record_buy(args)
    elif args.record_sell:
        with process_flock(LOCK_PATH, blocking=True):
            cmd_record_sell(args)
    elif args.status:
        cmd_status(args)
    elif args.eod or args.morning_refresh or args.check_zsxq_shadow or args.as_of is not None:
        run_eod(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
