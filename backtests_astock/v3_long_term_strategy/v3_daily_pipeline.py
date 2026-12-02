#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""V3.3 Long-Term Strategy Daily EOD Operations Pipeline (Policy V3 C_sec_lead_125) & Single-Slot 100% Mode-A Ledger."""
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
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.stats import rankdata

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import v3_data_feed as vdf  # noqa: E402
import v3_zsxq_shadow as zsxq  # noqa: E402

TZ_CST = ZoneInfo("Asia/Shanghai")
STATE_PATH = THIS_DIR / "v3_live_state.json"
REPORT_JSON = THIS_DIR / "latest_eod_report.json"
CAND_CSV = THIS_DIR / "latest_eod_candidates.csv"
FS_REPLY = Path("/Users/huaichuaibeimeng/.claude/session-remote/fs-reply.sh")
INBOX_PATH = Path("/Users/huaichuaibeimeng/.claude/session-inbox/astock2.jsonl")
LOG_DIR = Path("/Users/huaichuaibeimeng/.claude/nexus/logs")

THRS = {"S1": 125, "S2": 91, "S3": 118, "S4": 118}
STRAT_CN = {"S1": "政策 V3", "S2": "轮动 V3", "S3": "主升浪 V3", "S4": "美股映射 V3"}
SLOT_ALLOWED = {"slot1": ("S1", "S2", "S3", "S4")}
PRIO_ORDER = ("S1", "S3", "S2", "S4")
PRIO_RANK = {"S1": 4, "S3": 3, "S2": 2, "S4": 1}


def _arbitrate_by_priority(picks: dict[str, list[dict]]) -> str:
    """Select winning strategy strictly by structural priority S1 > S3 > S2 > S4."""
    for st in PRIO_ORDER:
        if st in picks and picks[st]:
            return st
    raise RuntimeError(f"Empty picks passed to priority arbiter: {list(picks.keys())}")

WINDOW_GUIDES = {
    "S1": {"win_lo": 18, "win_hi": 40, "review_at": 40, "window_label": "第 18 至 40 天高位兑现（满 40 天提醒复核）"},
    "S2": {"win_lo": 4, "win_hi": 10, "review_at": 20, "window_label": "第 4 至 10 天冲高兑现（严禁拖过 20 天死扛）"},
    "S3": {"win_lo": 5, "win_hi": 20, "review_at": 20, "window_label": "第 5 至 20 天冲高兑现（满 20 天提醒复核）"},
    "S4": {"win_lo": 6, "win_hi": 20, "review_at": 20, "window_label": "第 6 至 20 天冲高兑现（满 20 天硬复核，D21 至 D30 转负，遇主战买点 R2 让位）"},
}


def _default_state() -> dict:
    return {
        "schema_version": "v3_2_single_slot_v1",
        "strategy_version": "V3.3",
        "architecture": "SINGLE_SLOT_100_P_S1S3S2S4_R2_S5A_MODE_A",
        "exit_mode": "MODE_A_ZERO_MECH_STOP",
        "updated_at": datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S CST"),
        "slot1": {
            "name": "政策 V3 + 轮动 V3 + 主升浪 V3 + 美股映射 V3（补位）",
            "capital_pct": 100,
            "position": None,
            "last_exit_date": None,
            "last_s1_signal_date": None,
        },
        "slot2": {
            "name": "主升浪 V3（V3.1 起并入 slot1 单仓 100%）",
            "enabled": False,
            "capital_pct": 0,
            "position": None,
            "last_exit_date": None,
        },
        "history": [],
    }


def _normalize_state(state: dict) -> dict:
    state["schema_version"] = "v3_2_single_slot_v1"
    state["strategy_version"] = "V3.2"
    state["architecture"] = "SINGLE_SLOT_100_P_S1S3S2S4_R2_S5A_MODE_A"
    state["exit_mode"] = "MODE_A_ZERO_MECH_STOP"
    s1 = state.setdefault("slot1", {})
    s1["name"] = "政策 V3 + 轮动 V3 + 主升浪 V3 + 美股映射 V3（补位）"
    s1["capital_pct"] = 100
    s1.setdefault("position", None)
    s1.setdefault("last_exit_date", None)
    s1.setdefault("last_s1_signal_date", None)
    if s1["position"] is not None:
        s1["position"].setdefault("actual_position_pct", 100)
    s2 = state.setdefault("slot2", {})
    s2["name"] = "主升浪 V3（V3.1 起并入 slot1 单仓 100%）"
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
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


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


def _infer_entry_meta(strat: str | None, c6: str) -> tuple[str | None, int, str | None]:
    ent_sc = 0
    sig_dt = None
    inferred_st = strat
    if REPORT_JSON.exists():
        try:
            rep = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
            for item in (rep.get("pending_buys") or []):
                if str(item.get("code", "")).zfill(6) == c6:
                    inferred_st = inferred_st or item.get("strat")
                    ent_sc = int(item.get("score") or 0)
                    sig_dt = rep.get("as_of_date")
                    break
            if ent_sc <= 0:
                for u in (rep.get("pending_upgrades") or []):
                    for item in (u.get("candidates") or []):
                        if str(item.get("code", "")).zfill(6) == c6:
                            inferred_st = inferred_st or "S1"
                            ent_sc = int(item.get("score") or 0)
                            sig_dt = rep.get("as_of_date")
                            break
            if ent_sc <= 0:
                for y in (rep.get("pending_yields") or []):
                    for item in (y.get("candidates") or []):
                        if str(item.get("code", "")).zfill(6) == c6:
                            inferred_st = inferred_st or item.get("strat") or y.get("win_strat")
                            ent_sc = int(item.get("score") or 0)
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
                ent_sc = int(_hit.iloc[0]["score"])
        except Exception:
            pass
    return inferred_st, ent_sc, sig_dt


def _apply_entry(
    state_path: Path, slot: str, strat: str, raw_code: str, px: float, dt: str,
    signal_date: str | None, entry_score: int | None, switch_count: int, position_pct: int,
    force: bool, dry_run: bool = False,
) -> dict:
    st = load_state(state_path)
    slot, strat = slot.lower(), strat.upper()
    assert slot in SLOT_ALLOWED, f"Invalid slot for V3.1: {slot} (slot2 merged into slot1 100%)"
    assert strat in SLOT_ALLOWED[slot], f"{strat} not allowed in {slot} ({SLOT_ALLOWED[slot]})"
    if st[slot]["position"] is not None and not force:
        raise RuntimeError(f"{slot} already holds {st[slot]['position']['ticker']}; run --record-manual-exit first or pass --force")
    c6, tk = _norm_code_ticker(raw_code)
    nm = _lookup_name_static(c6, dt)
    _, inf_sc, inf_sig = _infer_entry_meta(strat, c6)
    ent_sc = int(entry_score) if entry_score is not None else inf_sc
    sig_d = signal_date or inf_sig or dt
    pos = {
        "strat": strat, "strategy_cn": STRAT_CN[strat], "code": c6, "ticker": tk, "name": nm,
        "entry_px": round(float(px), 4), "entry_date": dt, "signal_date": sig_d,
        "entry_score": ent_sc, "switch_count": int(switch_count or 0),
        "actual_position_pct": int(position_pct or 100),
        "peak_c": round(float(px), 4), "peak_h_pct": 0.0, "max_loss_pct": 0.0,
        "hold_days": 1, "recl": False, "last_eval_date": dt, "cur_ret_pct": 0.0,
    }
    st[slot]["position"] = pos
    if strat == "S1":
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
        raise RuntimeError("--record-manual-entry requires --strat S1|S2|S3|S4 when strategy cannot be inferred from latest_eod_report.json")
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
    print(f"V3.3 Single-Slot 100% Mode-A State (updated={st['updated_at']}):")
    sl1 = st["slot1"]
    p = sl1["position"]
    if p is None:
        print(f"  slot1 ({sl1['name']}, {sl1['capital_pct']}%): CASH | last_exit={sl1.get('last_exit_date')} | last_s1={sl1.get('last_s1_signal_date', '-')}")
    else:
        print(
            f"  slot1 ({sl1['name']}, {sl1['capital_pct']}%): HOLD {p['ticker']} {p['name']} ({p['strategy_cn']}) "
            f"entry={p['entry_px']:.2f}@{p['entry_date']} day={p.get('hold_days', 1)} sc={p.get('entry_score', 0)} sw={p.get('switch_count', 0)} "
            f"cur={p.get('cur_ret_pct', 0):+.2f}% peak={p.get('peak_h_pct', 0):+.2f}% max_loss={p.get('max_loss_pct', 0):+.2f}%"
        )
    sl2 = st.get("slot2") or {}
    print(f"  slot2 (enabled={sl2.get('enabled', False)}, {sl2.get('capital_pct', 0)}%): DISABLED_MERGED_INTO_SLOT1")
    print(f"  closed_history: {len(st.get('history', []))} trades")


SW2_SEMI = {"半导体", "元件", "通信设备", "计算机设备", "软件开发", "IT服务Ⅱ", "光学光电子", "电子化学品Ⅱ", "军工电子Ⅱ", "航天装备Ⅱ", "自动化设备"}
SW2_BRK = {"证券Ⅱ", "多元金融"}
SW2_NEB = {"电池", "光伏设备", "风电设备", "电网设备", "化学制药", "生物制品", "医疗器械", "医疗服务", "乘用车", "汽车零部件"}
SW1_SOE = {"银行", "公用事业", "煤炭", "石油石化", "交通运输", "建筑装饰"}
SW1_RE = {"房地产", "建筑材料", "建筑装饰", "食品饮料", "家用电器", "商贸零售", "社会服务"}


def _s1_gov_blocked(env: dict, t: int, j: int, win: int = 20) -> list[str]:
    evs = env["gov_s1_by_j"].get(j)
    if not evs:
        return []
    return sorted({tg for eti, tgs in evs if (t - win) <= eti <= t for tg in tgs})


def _build_cand_row(rk: int, tk: str, c6: str, nm: str, sw2: str, sc: int, thr: int, cl_raw: float, r20v: float, amt_yi: float, bd: dict | None = None) -> dict:
    r20_pct = round((0.0 if not np.isfinite(r20v) else float(r20v)) * 100.0, 2)
    cap_pct = 5 if (np.isfinite(r20v) and r20v > 0.0) else 8
    sw_hi = 1.03 if cap_pct == 5 else 1.04
    return {
        "rank": int(rk), "ticker": tk, "code": c6, "name": nm, "sw2": sw2,
        "score": int(sc), "thr": int(thr), "excess": int(sc - thr), "passed": bool(sc >= thr),
        "close_raw": round(float(cl_raw), 2), "r20_pct": r20_pct, "amt_yi": round(float(amt_yi), 2),
        "sweet_lo": round(float(cl_raw) * 0.98, 2), "sweet_hi": round(float(cl_raw) * sw_hi, 2),
        "ban_cap_pct": int(cap_pct), "ban_px": round(float(cl_raw) * (1.0 + cap_pct / 100.0), 2),
        "breakdown": bd or {},
    }


def _fallback_c3_feats(m: dict, t: int) -> tuple[float, float, float]:
    c3s = pd.Series(np.asarray(m["c3c"][: t + 1], dtype=np.float64)).ffill()
    r5 = float(c3s.iloc[-1] / c3s.iloc[-6] - 1.0) if len(c3s) >= 6 else np.nan
    r20 = float(c3s.iloc[-1] / c3s.iloc[-21] - 1.0) if len(c3s) >= 21 else np.nan
    seg = c3s.iloc[max(0, len(c3s) - 120) :]
    dd120 = float(c3s.iloc[-1] / seg.max() - 1.0) if len(seg) >= 20 else np.nan
    return r5, r20, dd120


def _fallback_sw2_feats(env: dict, t: int) -> tuple[np.ndarray, np.ndarray]:
    sw2_r1_64 = np.asarray(env["sw2_r1"][: t + 1], dtype=np.float64)
    n_t, k2 = sw2_r1_64.shape
    sw2_idx = np.ones((n_t, k2), dtype=np.float64) * 100.0
    for ti in range(1, n_t):
        sw2_idx[ti] = sw2_idx[ti - 1] * (1.0 + np.clip(sw2_r1_64[ti], -0.25, 0.25))
    r5 = (sw2_idx[-1] / sw2_idx[-6] - 1.0) if n_t >= 6 else np.full(k2, np.nan, dtype=np.float64)
    lo_120 = max(0, n_t - 120)
    if (n_t - lo_120) >= 20:
        rmx = np.max(sw2_idx[lo_120:], axis=0)
        dd120 = sw2_idx[-1] / np.maximum(rmx, 1e-6) - 1.0
    else:
        dd120 = np.full(k2, np.nan, dtype=np.float64)
    return r5, dd120


def score_s1_v3(env: dict, t: int) -> tuple[dict, list[dict]]:
    """Two-stage Policy V3.3 (C_sec_lead_125): Stage 1 top-2 cleared+inst-led SW2 sectors -> Stage 2 intra-sector leaders."""
    m = env["macro"]
    ds = str(env["dates"][t])
    gate_open = bool(m["sched_valve"][t] != 0 and m["w1_exempt"][t] > 0)
    r1 = env["r1"][t].astype(np.float64)
    st, dl, amt20, rcl, fmv = env["is_st"][t], env["dl"][t], env["amt20_yi"][t].astype(np.float64), env["close_raw"][t].astype(np.float64), env["fmv"][t].astype(np.float64)
    trap150 = env["zt_150yi_trap_5d"][t]
    elig = (~st) & (dl >= 120) & (amt20 >= 2.0) & (rcl >= 1.2) & np.isfinite(r1) & (r1 >= 0.04) & (trap150 == 0)
    cjs = np.array([int(j) for j in np.flatnonzero(elig) if not _s1_gov_blocked(env, t, int(j), 20)], dtype=np.int32)

    if len(cjs) == 0:
        macro_info = {
            "sched_valve": int(m["sched_valve"][t]), "w1_exempt": float(m["w1_exempt"][t]), "surge": bool(m["surge"][t]),
            "gate_open": gate_open, "csi300_cc_ret_pct": round(float(m["csi300_cc_ret"][t]) * 100.0, 2),
            "chinext_cc_ret_pct": round(float(m["chinext_cc_ret"][t]) * 100.0, 2),
            "up_ratio_pct": round(float(m["up_ratio"][t]) * 100.0, 2), "amt_ratio20": round(float(m["amt_ratio20"][t]), 2),
            "wp_inj": round(float(m["wp_inj"][t]), 2), "n_eligible": 0, "n_passed": 0, "top_c_sectors": [],
        }
        return macro_info, []

    s1_id, s2_id = env["sw1"][t].astype(np.int32), env["sw2"][t].astype(np.int32)
    s1_sh_all, s1_r5_all = env["sw1_amt_sh"][t].astype(np.float64), env["sw1_r5"][t].astype(np.float64)
    top_s1 = set(np.argsort(np.where(s1_sh_all >= 0.05, s1_r5_all, -1e9))[::-1][:3].tolist())
    s2_sh_all, s2_nl_all, s2_r5_all = env["sw2_amt_sh"][t].astype(np.float64), env["sw2_n_liq"][t].astype(np.int32), env["sw2_r5"][t].astype(np.float64)
    top_s2 = set(np.argsort(np.where((s2_sh_all >= 0.015) & (s2_nl_all >= 8), s2_r5_all, -1e9))[::-1][:5].tolist())

    pick_us = np.where(env["us_idx_sw2"][s2_id] >= 0, env["us_idx_sw2"][s2_id], env["us_idx_sw1"][s1_id])
    us_r20 = env["us_tbl"][t][pick_us].astype(np.float64)
    p_row = m["pol_tbl"][t].astype(np.float64)
    s2_semi_f = np.array([nm in SW2_SEMI for nm in env["sw2_names"]], bool)[s2_id]
    s2_brk_f = np.array([nm in SW2_BRK for nm in env["sw2_names"]], bool)[s2_id]
    s2_neb_f = np.array([nm in SW2_NEB for nm in env["sw2_names"]], bool)[s2_id]
    s1_soe_f = np.array([nm in SW1_SOE for nm in env["sw1_names"]], bool)[s1_id]
    s1_re_f = np.array([nm in SW1_RE for nm in env["sw1_names"]], bool)[s1_id]
    pol_sc = p_row[0] * s2_semi_f + p_row[1] * s2_brk_f + p_row[2] * s2_neb_f + p_row[3] * s1_soe_f + p_row[4] * s1_re_f

    r20, dd60, dd120, p180 = env["r20"][t].astype(np.float64), env["dd60_s1"][t].astype(np.float64), env["dd120_s1"][t].astype(np.float64), env["pos180"][t].astype(np.float64)
    aspk, mr40 = env["amt_spk"][t].astype(np.float64), env["mr40_s1"][t].astype(np.float64)
    bc3, bdn = env["beta_c3"][t].astype(np.float64), env["beta_st"][t].astype(np.float64)
    fh, pm_m4, xq_sg = env["fund_cnt"][t].astype(np.float64), env["pm_max4q"][t].astype(np.float64), env["xq_surge_5v60"][t].astype(np.float64)
    inst_l3 = env["k_inst3_t1"][t][s2_id].astype(np.float64)
    gold20 = env["k_gold_20d_t1"][t][s2_id].astype(np.float64)
    br_z60 = env["k_br_z60_t1"][t][s2_id].astype(np.float64)
    ret_pct = env["k_ret_pct_t1"][t][s2_id].astype(np.float64)
    us_scis = us_r20 - r20
    amtr20_arr = env["amtr20"][t].astype(np.float64)

    # C_sec_lead_125 causal macro, sector, and intra-sector features
    if "c3_r5" in m and "c3_r20" in m and "c3_dd120" in m:
        c3_r5_raw = float(m["c3_r5"][t])
        c3_r20_raw = float(m["c3_r20"][t])
        c3_dd120_raw = float(m["c3_dd120"][t])
    else:
        c3_r5_raw, c3_r20_raw, c3_dd120_raw = _fallback_c3_feats(m, t)
    c3_r5_f = c3_r5_raw if np.isfinite(c3_r5_raw) else 0.0
    c3_r20_f = c3_r20_raw if np.isfinite(c3_r20_raw) else 0.0
    c3_dd120_f = c3_dd120_raw if np.isfinite(c3_dd120_raw) else 0.0

    if "sw2_r5_s1" in env and "sw2_dd120" in env:
        sw2_r5_row = np.asarray(env["sw2_r5_s1"][t], dtype=np.float64)
        sw2_dd120_row = np.asarray(env["sw2_dd120"][t], dtype=np.float64)
    else:
        sw2_r5_row, sw2_dd120_row = _fallback_sw2_feats(env, t)

    k2, unk2 = len(env["sw2_names"]), env["unk2"]
    if t >= 5:
        ac_5 = env["ac_ff"][t - 5]
        r5_t = np.where(env["ht"][t] & (ac_5 > 0), env["ac_ff"][t] / np.maximum(ac_5, np.float32(1e-6)) - np.float32(1.0), np.nan)
    else:
        r5_t = np.full(len(r1), np.nan, dtype=np.float32)

    ht_all = env["ht"][t] & np.isfinite(rcl) & (rcl > 0)
    act_m = _non_bj_mask(env) & ht_all & (~st) & (dl >= 60)
    intra_r20 = np.full(len(r1), np.nan, dtype=np.float64)
    for ki in np.unique(s2_id[cjs]).tolist():
        if ki < 0 or ki == unk2 or ki >= k2:
            continue
        gm = act_m & (s2_id == ki) & np.isfinite(r20)
        cnt = int(gm.sum())
        if cnt >= 3:
            intra_r20[gm] = (rankdata(r20[gm], method="average") - 0.5) / float(cnt)
        elif cnt >= 1:
            intra_r20[gm] = 0.5

    lo_120 = max(0, t - 119)
    ac_win120 = env["ac_ff"][lo_120 : t + 1, cjs]

    # Compute base_core (50 + R2 + R3 + R4 + R6 + R7 + R8 + R9 + R10) and aggregate valid SW2 sectors
    base_map: dict[int, dict] = {}
    sec_stats: dict[int, dict] = {}
    for idx_c, j in enumerate(cjs.tolist()):
        r1_us = 0
        if np.isfinite(us_scis[j]):
            u = us_scis[j]
            r1_us = 22 if u >= 0.30 else (16 if u >= 0.20 else (9 if u >= 0.10 else (-14 if u >= 0.0 else -30)))
        r2_lc = 0
        if fh[j] <= 50 and pm_m4[j] <= 4 and np.isfinite(dd120[j]):
            r2_lc = 16 if dd120[j] <= -0.45 else (11 if dd120[j] <= -0.30 else 0)
        elif fh[j] <= 80 and np.isfinite(dd120[j]) and dd120[j] <= -0.30:
            r2_lc = 5
        elif fh[j] > 120:
            r2_lc = -6
        is_wash_lo = (fh[j] <= 50 and pm_m4[j] <= 4 and np.isfinite(dd120[j]) and dd120[j] <= -0.30) or (fh[j] <= 80 and np.isfinite(dd120[j]) and dd120[j] <= -0.30)
        if (not is_wash_lo) and fh[j] > 120:
            r2_lc += 6  # S1_V3 upgrade

        low_mid = np.isfinite(p180[j]) and p180[j] < 0.65
        r3_in = 0
        if np.isfinite(inst_l3[j]):
            if inst_l3[j] >= 0.50 or (np.isfinite(gold20[j]) and gold20[j] >= 1):
                r3_in = 14 if low_mid else 7
            elif inst_l3[j] > 0.0:
                r3_in = 6
            elif inst_l3[j] < -0.30:
                r3_in = -8
        elif np.isfinite(br_z60[j]) and br_z60[j] >= 0.5:
            r3_in = 4

        r4_pol = 12 if pol_sc[j] >= 4.0 else (8 if pol_sc[j] >= 2.0 else (4 if pol_sc[j] > 0.0 else 0))
        r5_pos = (12 if (np.isfinite(p180[j]) and p180[j] < 0.25) else (6 if (np.isfinite(p180[j]) and p180[j] < 0.55) else 0))
        if np.isfinite(dd60[j]):
            r5_pos += 10 if dd60[j] <= -0.35 else (5 if dd60[j] <= -0.25 else (-6 if dd60[j] > -0.15 else 0))
        r6_ig = (10 + (8 if (low_mid and r1[j] >= 0.14) else (4 if (low_mid and r1[j] >= 0.08) else 0))) if env["is_20cm"][j] else 0
        r7_bt = 9 if ((np.isfinite(bc3[j]) and bc3[j] >= 1.8) or (np.isfinite(bdn[j]) and bdn[j] >= 1.5)) else (5 if ((np.isfinite(bc3[j]) and bc3[j] >= 1.3) or (np.isfinite(bdn[j]) and bdn[j] >= 1.2)) else (-8 if (np.isfinite(bc3[j]) and bc3[j] < 0.9) else 0))
        r8_sc = 0
        if np.isfinite(mr40[j]):
            r8_sc += (8 if mr40[j] >= 0.80 else (4 if mr40[j] >= 0.50 else 0)) + (6 if (mr40[j] >= 0.60 and amt20[j] >= 8.0) else 0)
        if fh[j] <= 50 and np.isfinite(dd120[j]) and dd120[j] <= -0.30 and np.isfinite(inst_l3[j]) and inst_l3[j] > 0:
            r8_sc += 6
        r9_cap = (5 + (5 if (int(s1_id[j]) in top_s1 or int(s2_id[j]) in top_s2) else 0)) if (s1_sh_all[s1_id[j]] >= 0.05 and s2_sh_all[s2_id[j]] >= 0.015 and s2_nl_all[s2_id[j]] >= 8) else 0
        r10_pen = (-16 if (np.isfinite(p180[j]) and p180[j] > 0.90) else (-8 if (np.isfinite(p180[j]) and p180[j] > 0.80) else 0))
        if ((np.isfinite(p180[j]) and p180[j] >= 0.65) or (np.isfinite(dd60[j]) and dd60[j] > -0.20)) and np.isfinite(aspk[j]) and aspk[j] >= 3.5:
            r10_pen -= 14
        if np.isfinite(xq_sg[j]) and xq_sg[j] >= 2.5: r10_pen -= 18
        if np.isfinite(ret_pct[j]) and ret_pct[j] >= 0.85: r10_pen -= 10
        if np.isfinite(fmv[j]) and fmv[j] < 25.0: r10_pen -= 12

        base_core = 50 + r2_lc + r3_in + r4_pol + r6_ig + r7_bt + r8_sc + r9_cap + r10_pen
        legacy_v3 = base_core + r1_us + r5_pos
        col120 = ac_win120[:, idx_c]
        dsh120_val = float(len(col120) - 1 - int(np.nanargmax(col120))) if np.isfinite(col120).any() else 60.0
        base_map[j] = {
            "base_core": int(base_core), "legacy_v3": int(legacy_v3),
            "r1_us": int(r1_us), "r2_lc": int(r2_lc), "r3_in": int(r3_in), "r4_pol": int(r4_pol),
            "r5_pos": int(r5_pos), "r6_ig": int(r6_ig), "r7_bt": int(r7_bt), "r8_sc": int(r8_sc),
            "r9_cap": int(r9_cap), "r10_pen": int(r10_pen), "dsh120": dsh120_val,
        }

        k2_j = int(s2_id[j])
        sw2_nm = env["sw2_names"][k2_j] if 0 <= k2_j < k2 else "未知"
        if sw2_nm != "未知" and 0 <= k2_j < k2 and int(s2_nl_all[k2_j]) >= 3:
            pol_v = round(float(pol_sc[j]), 2)
            if k2_j not in sec_stats:
                inst_v = round(float(inst_l3[j]), 3) if np.isfinite(inst_l3[j]) else np.nan
                sec_stats[k2_j] = {
                    "sw2": sw2_nm,
                    "sw2_dd120": float(sw2_dd120_row[k2_j]),
                    "sw2_r5": float(sw2_r5_row[k2_j]),
                    "sw2_inst": inst_v,
                    "sw2_max_pol": pol_v,
                    "sw2_n_cands": 1,
                }
            else:
                st_s = sec_stats[k2_j]
                st_s["sw2_max_pol"] = max(st_s["sw2_max_pol"], pol_v)
                st_s["sw2_n_cands"] += 1

    # Stage 1: Score and rank valid SW2 sectors (C_sec_score -> C_sec_rank)
    sec_mac_dep = (
        (np.isfinite(c3_r20_raw) and c3_r20_raw <= -0.025)
        or (np.isfinite(c3_r5_raw) and c3_r5_raw <= -0.020)
        or (np.isfinite(c3_dd120_raw) and c3_dd120_raw <= -0.080)
    )
    sec_rows = []
    for k2_j, st_s in sec_stats.items():
        s_dd120 = st_s["sw2_dd120"]
        s_r5 = st_s["sw2_r5"]
        s_inst = st_s["sw2_inst"]
        s_pol = st_s["sw2_max_pol"]
        s_nc = st_s["sw2_n_cands"]

        if np.isfinite(s_dd120) and s_dd120 <= -0.22:
            sec_clr_pts = 14
        elif np.isfinite(s_dd120) and s_dd120 <= -0.15:
            sec_clr_pts = 7
        elif (not sec_mac_dep) and np.isfinite(s_dd120) and s_dd120 > -0.15:
            sec_clr_pts = -10
        else:
            sec_clr_pts = 0

        sec_slump_pts = 10 if (np.isfinite(s_r5) and s_r5 <= -0.05) else (8 if sec_mac_dep else -4)
        sec_inst_pts = 8 if (np.isfinite(s_inst) and s_inst >= 0.30) else (2 if (np.isfinite(s_inst) and s_inst >= 0.0) else -6)
        sec_pol_pts = 6 if (s_pol >= 2.0 and s_nc >= 2) else (2 if s_pol >= 2.0 else 0)
        c_sec_sc = int(sec_clr_pts + sec_slump_pts + sec_inst_pts + sec_pol_pts)
        sec_tie = -s_dd120 if np.isfinite(s_dd120) else 0.0
        inst_fin = 1 if np.isfinite(s_inst) else 0
        inst_sort = s_inst if np.isfinite(s_inst) else 0.0
        sec_rows.append((
            (c_sec_sc, sec_tie, inst_fin, inst_sort),
            k2_j,
            {
                "sw2": st_s["sw2"],
                "C_sec_score": c_sec_sc,
                "sec_clr_pts": int(sec_clr_pts),
                "sec_slump_pts": int(sec_slump_pts),
                "sec_inst_pts": int(sec_inst_pts),
                "sec_pol_pts": int(sec_pol_pts),
                "sw2_dd120_pct": round(s_dd120 * 100.0, 2) if np.isfinite(s_dd120) else None,
                "sw2_r5_pct": round(s_r5 * 100.0, 2) if np.isfinite(s_r5) else None,
                "sw2_inst_l3": round(s_inst, 3) if np.isfinite(s_inst) else None,
                "sw2_n_cands": int(s_nc),
            },
        ))
    sec_rows.sort(key=lambda x: x[0], reverse=True)
    sec_map: dict[int, dict] = {}
    top_c_sectors = []
    for srk, (_, k2_j, s_info) in enumerate(sec_rows, 1):
        s_info["C_sec_rank"] = int(srk)
        sec_map[k2_j] = s_info
        if srk <= 3:
            top_c_sectors.append({
                "rank": int(srk),
                "sw2": s_info["sw2"],
                "C_sec_score": s_info["C_sec_score"],
                "sw2_dd120_pct": s_info["sw2_dd120_pct"],
                "sw2_r5_pct": s_info["sw2_r5_pct"],
                "sw2_inst_l3": s_info["sw2_inst_l3"],
                "n_cands": s_info["sw2_n_cands"],
            })

    # Stage 2: Score intra-sector leaders & sort deterministically by (score, pol_sc, r1, amt20_yi, -j)
    raw_cands = []
    for j in cjs.tolist():
        bm = base_map[j]
        k2_j = int(s2_id[j])
        s_info = sec_map.get(k2_j)
        if s_info is not None:
            c_sec_score = int(s_info["C_sec_score"])
            c_sec_rank = int(s_info["C_sec_rank"])
            sec_bd = s_info
        else:
            c_sec_score = -20
            c_sec_rank = 99
            sec_bd = {
                "sec_clr_pts": 0, "sec_slump_pts": 0, "sec_inst_pts": 0, "sec_pol_pts": 0,
                "sw2_dd120_pct": None, "sw2_r5_pct": None, "sw2_inst_l3": None, "sw2_n_cands": 0,
            }

        sw2_r5_j_raw = float(sw2_r5_row[k2_j]) if 0 <= k2_j < k2 else 0.0
        sw2_r5_f = sw2_r5_j_raw if np.isfinite(sw2_r5_j_raw) else 0.0
        dd120_f = float(dd120[j]) if np.isfinite(dd120[j]) else 0.0
        r20_f = float(r20[j]) if np.isfinite(r20[j]) else 0.0
        r1_f = float(r1[j]) if np.isfinite(r1[j]) else 0.0
        amtr20_f = float(amtr20_arr[j]) if np.isfinite(amtr20_arr[j]) else 1.0
        intra_rk_f = float(intra_r20[j]) if np.isfinite(intra_r20[j]) else 0.5
        r5_ex_raw = float(r5_t[j]) - sw2_r5_j_raw if (np.isfinite(r5_t[j]) and np.isfinite(sw2_r5_j_raw)) else np.nan
        r5_ex_f = r5_ex_raw if np.isfinite(r5_ex_raw) else 0.0
        dsh120_val = float(bm["dsh120"])

        slump_short = (c3_r20_f <= -0.025) or (c3_r5_f <= -0.020) or (sw2_r5_f <= -0.050)
        fall_knife = (not slump_short) and (dd120_f <= -0.30) and (r20_f <= -0.15)

        c_sec_gate = 10 if (c_sec_rank <= 2 and c_sec_score >= 14) else -40
        c_stk_clr = 12 if dd120_f <= -0.30 else (6 if dd120_f <= -0.18 else 0)
        c_macro = -14 if fall_knife else (10 if slump_short else (4 if c3_dd120_f <= -0.08 else -6))
        c_intra_lead = (
            (6 if intra_rk_f >= 0.65 else (3 if r5_ex_f > 0.0 else 0))
            + (8 if (r1_f >= 0.065 and amtr20_f >= 1.20) else (-6 if r1_f < 0.055 else 2))
            + (-8 if (dsh120_val >= 75.0 and r1_f < 0.065) else 0)
        )

        tot = int(bm["base_core"] + c_sec_gate + c_stk_clr + c_macro + c_intra_lead)
        pol_v = round(float(pol_sc[j]), 2)
        tie_k = (int(tot), pol_v, float(r1[j]), float(amt20[j]), -int(j))
        bd = {
            "阶段版本": "V3.3两阶段(C_sec_lead_125)",
            "C_sec_score": c_sec_score,
            "C_sec_rank": c_sec_rank,
            "C_sec_gate": int(c_sec_gate),
            "C_stk_clr": int(c_stk_clr),
            "C_macro": int(c_macro),
            "C_intra_lead": int(c_intra_lead),
            "base_core": int(bm["base_core"]),
            "板块出清与先导分": c_sec_score,
            "板块排名": c_sec_rank,
            "板块门控分": int(c_sec_gate),
            "个股出清分": int(c_stk_clr),
            "大盘恐慌分": int(c_macro),
            "业内领涨分": int(c_intra_lead),
            "底盘分": int(bm["base_core"]),
            "板块明细": {
                "出清分": int(sec_bd["sec_clr_pts"]),
                "急杀分": int(sec_bd["sec_slump_pts"]),
                "先导分": int(sec_bd["sec_inst_pts"]),
                "政策分": int(sec_bd["sec_pol_pts"]),
                "sw2_dd120_pct": sec_bd["sw2_dd120_pct"],
                "sw2_r5_pct": sec_bd["sw2_r5_pct"],
                "sw2_inst_l3": sec_bd["sw2_inst_l3"],
                "板块候选数": int(sec_bd["sw2_n_cands"]),
            },
            "业内指标": {
                "dd120_pct": round(dd120_f * 100.0, 2),
                "dsh120": int(round(dsh120_val)),
                "r1_pct": round(r1_f * 100.0, 2),
                "r5_ex_sw2_pct": round(r5_ex_f * 100.0, 2),
                "intra_r20_rk": round(intra_rk_f, 4),
                "amtr20": round(amtr20_f, 2),
            },
            "R2_wash": bm["r2_lc"],
            "R3_lead3": bm["r3_in"],
            "R4_pol": bm["r4_pol"],
            "R6_20cm": bm["r6_ig"],
            "R7_bt": bm["r7_bt"],
            "R8_dual": bm["r8_sc"],
            "R9_cap": bm["r9_cap"],
            "R10_pen": bm["r10_pen"],
            "legacy_score_v3": bm["legacy_v3"],
            "legacy_R1_us": bm["r1_us"],
            "legacy_R5_pos": bm["r5_pos"],
        }
        raw_cands.append((tie_k, j, int(tot), bd))

    raw_cands.sort(key=lambda x: x[0], reverse=True)
    out = []
    for rk, (_, j, sc, bd) in enumerate(raw_cands, 1):
        tk, c6 = str(env["tickers"][j]), str(env["codes"][j])
        nm = vdf.lookup_pit_name(c6, ds, env["pit_names"], env["live_names"], tk)
        sw2 = env["sw2_names"][int(s2_id[j])] if 0 <= int(s2_id[j]) < len(env["sw2_names"]) else "未知"
        out.append(_build_cand_row(rk, tk, c6, nm, sw2, sc, THRS["S1"], rcl[j], r20[j], env["amt_yi"][t, j], bd))
    macro_info = {
        "sched_valve": int(m["sched_valve"][t]), "w1_exempt": float(m["w1_exempt"][t]), "surge": bool(m["surge"][t]),
        "gate_open": gate_open, "csi300_cc_ret_pct": round(float(m["csi300_cc_ret"][t]) * 100.0, 2),
        "chinext_cc_ret_pct": round(float(m["chinext_cc_ret"][t]) * 100.0, 2),
        "up_ratio_pct": round(float(m["up_ratio"][t]) * 100.0, 2), "amt_ratio20": round(float(m["amt_ratio20"][t]), 2),
        "wp_inj": round(float(m["wp_inj"][t]), 2), "n_eligible": len(out), "n_passed": sum(1 for r in out if r["passed"]),
        "top_c_sectors": top_c_sectors,
    }
    return macro_info, out


def score_s2_rot1(env: dict, t: int) -> tuple[dict, list[dict]]:
    m = env["macro"]
    ds = str(env["dates"][t])
    g1c, reb = bool(m["g1c"][t]), bool(m["rebound_ok"][t])
    cjs = np.flatnonzero(env["elig_s2"][t])
    k2, unk2 = len(env["sw2_names"]), env["unk2"]
    s2_id = env["sw2"][t, cjs].astype(np.int32)
    ok2 = (s2_id >= 0) & (s2_id < k2) & (s2_id != unk2)

    def _m2(mat_k2: np.ndarray, dv: float = np.nan) -> np.ndarray:
        out = np.full(len(cjs), dv, dtype=np.float32)
        out[ok2] = mat_k2[t, s2_id[ok2]]
        return out

    il3 = _m2(env["k_inst3_t1"])
    d20 = _m2(env["d20_rk"])
    d5 = _m2(env["d5_rk"])
    zt5 = _m2(env["zt_5d"])
    sw2_el = (
        0.35 * np.nan_to_num(d20, nan=0.5)
        + 0.35 * np.nan_to_num(d5, nan=0.5)
        + 0.15 * np.clip(np.nan_to_num(zt5, nan=0.0) * 10.0, 0.0, 1.0)
        + 0.15 * np.nan_to_num(np.where(np.isfinite(il3), np.clip((il3 + 1.0) / 2.0, 0.0, 1.0), 0.5), nan=0.5)
    ).astype(np.float32)

    rkw = env["rk_wave"][t, cjs].astype(np.float32)
    rk20 = env["rk_20cm"][t, cjs].astype(np.float32)
    p180 = env["pos180"][t, cjs].astype(np.float32)
    brk180 = env["brk180"][t, cjs].astype(np.float32)
    a20v60 = env["amt20v60"][t, cjs].astype(np.float32)
    r1 = env["r1"][t, cjs].astype(np.float32)
    r20 = env["r20"][t, cjs].astype(np.float32)
    amtr20 = env["amtr20"][t, cjs].astype(np.float32)
    upsh1 = env["upsh1"][t, cjs].astype(np.float32)
    is_20 = env["is_20cm"][cjs]
    fh_sq = env["f_fh_sweet_qoq"][t, cjs].astype(np.float32)
    pm_nf = env["f_pm_newface_anti_old"][t, cjs].astype(np.float32)
    fh = env["fund_cnt"][t, cjs].astype(np.float32)
    pm_p4 = env["pm_prev4q_max"][t, cjs].astype(np.float32)
    sw2_r1 = _m2(env["sw2_r1"], 0.0)

    w_pts = np.where(rkw >= 0.90, 10, np.where(rkw >= 0.75, 5, np.where(rk20 >= 0.90, 5, 0)))
    r2_pt = np.where(brk180 >= 0.92, 6, np.where(brk180 >= 0.86, 3, 0)) + np.where(a20v60 >= 1.55, 4, 0)
    outp = r1 - sw2_r1
    r3_pt = np.where(is_20 & (r1 >= 0.06) & (amtr20 >= 1.3), 10, np.where((r1 >= 0.04) & (outp >= 0.015) & (amtr20 >= 1.2), 6, np.where((r1 >= 0.02) & (outp >= 0.01) & (amtr20 >= 1.1), 3, 0)))
    r5_pt = np.where(fh_sq >= 0.95, 10, np.where(fh_sq >= 0.78, 6, np.where(fh_sq >= 0.50, 2, 0))) + np.where(pm_nf >= 1.0, 4, 0)
    crd = np.where((pm_p4 >= 3) | (fh >= 220), -10, np.where((pm_p4 >= 2) | (fh >= 120), -5, 0))
    clx = np.where((p180 >= 0.70) & (amtr20 >= 2.2) & (upsh1 >= 0.35) & (r1 < 0), -12, 0)
    sc = (60 + w_pts + r2_pt + r3_pt + r5_pt + crd + clx).astype(np.int32)
    tie = (np.nan_to_num(rkw, nan=0.0) + 0.2 * np.nan_to_num(sw2_el, nan=0.5)).astype(np.float32)
    ord_i = np.lexsort((cjs, -tie, -sc))
    out = []
    for rk, idx_r in enumerate(ord_i.tolist(), 1):
        j = int(cjs[idx_r])
        tk, c6 = str(env["tickers"][j]), str(env["codes"][j])
        nm = vdf.lookup_pit_name(c6, ds, env["pit_names"], env["live_names"], tk)
        sw2 = env["sw2_names"][int(s2_id[idx_r])] if ok2[idx_r] else "未知"
        bd = {"W_pts": int(w_pts[idx_r]), "R2_brk": int(r2_pt[idx_r]), "R3_ign": int(r3_pt[idx_r]), "R5_chip": int(r5_pt[idx_r]), "Crd": int(crd[idx_r]), "Clx": int(clx[idx_r])}
        out.append(_build_cand_row(rk, tk, c6, nm, sw2, int(sc[idx_r]), THRS["S2"], env["close_raw"][t, j], r20[idx_r], env["amt_yi"][t, j], bd))
    macro_info = {"g1c": g1c, "rebound_ok": reb, "gate_open": bool(g1c and reb), "n_eligible": len(out), "n_bare_passed": sum(1 for r in out if r["passed"])}
    return macro_info, out


def score_s3_c(env: dict, t: int) -> tuple[dict, list[dict]]:
    m = env["macro"]
    ds = str(env["dates"][t])
    g1b = bool(m["g1b"][t])
    cjs = np.flatnonzero(env["elig_s3"][t])
    k2, unk2 = len(env["sw2_names"]), env["unk2"]
    s2_id = env["sw2"][t, cjs].astype(np.int32)
    ok2 = (s2_id >= 0) & (s2_id < k2) & (s2_id != unk2)

    def _m2(mat_k2: np.ndarray, dv: float = np.nan) -> np.ndarray:
        out = np.full(len(cjs), dv, dtype=np.float64)
        out[ok2] = mat_k2[t, s2_id[ok2]]
        return out

    def _f(arr: np.ndarray) -> np.ndarray:
        v = arr[t, cjs].astype(np.float64)
        return np.where(np.isfinite(v), v, 0.0)

    p18, bk18 = env["pos180"][t, cjs].astype(np.float64), env["brk180"][t, cjs].astype(np.float64)
    rlv = _m2(env["k_ret_pct"], 0.0)
    fin18 = np.isfinite(bk18) & np.isfinite(p18)
    r1_pt = np.zeros(len(cjs), dtype=np.int32)
    r1_pt[fin18 & (p18 < 0.45)] = 4
    r1_pt[fin18 & (p18 >= 0.55) & (p18 <= 0.88)] = 7
    r1_pt[fin18 & (bk18 >= 0.88) & (p18 <= 0.92)] = 10
    r1_pt[fin18 & (p18 > 0.92) & (rlv >= 0.70)] -= 10

    i20, i60 = env["f_intra_sw2_r20"][t, cjs].astype(np.float64), env["f_intra_sw2_r60"][t, cjs].astype(np.float64)
    fi20 = np.isfinite(i20)
    r2_noamt = np.where(fi20 & (i20 >= 0.85), 8, np.where(fi20 & (i20 >= 0.65), 5, np.where(fi20 & (i20 < 0.45), -4, 0))) + np.where(np.isfinite(i60) & (i60 >= 0.75), 4, 0)

    ac_v, m20_v, m60_v, sl_v = env["ac_ff"][t, cjs].astype(np.float64), env["ma20"][t, cjs].astype(np.float64), env["ma60"][t, cjs].astype(np.float64), env["ma20_sl5"][t, cjs].astype(np.float64)
    vw_v = _f(env["f_vwap_s20"])
    ab20 = np.isfinite(m20_v) & (ac_v > m20_v)
    bull = ab20 & np.isfinite(m60_v) & np.isfinite(sl_v) & (m60_v < m20_v) & (sl_v > 0)
    r3_trim = np.where(bull, 5, np.where(~ab20, -14, 0)) + np.where(vw_v >= 0.76, 3, 0)

    il = _m2(env["k_inst3_t1"])
    r4_strong = np.where(np.isfinite(il), np.where(il >= 0.50, 12, np.where(il > 0.0, 6, -12)), -6)
    fsq, fc, pm, dd, m4 = _f(env["f_fh_sweet_qoq"]), _f(env["fund_cnt"]), _f(env["pm_prev4q_max"]), _f(env["dd120_h"]), _f(env["mr40_s3"])
    dual_m = ((m4 >= 0.50) & (np.where(fi20, i20, 0.0) >= 0.70)) | ((fc <= 60.0) & (pm <= 2.0) & (dd <= -0.25))
    r7_pt = np.where(fsq >= 0.983, 8, np.where(fsq >= 0.788, 4, 0)) + np.where(dual_m, 4, 0)

    e20_v, wb_v = _f(env["d_is_20cm_el"]), _f(env["d_wash_bell"])
    r8_pt = np.where(env["is_20cm"][cjs], 4, 0) + np.where(e20_v >= 0.83, 8, 0) + np.where(wb_v >= 0.78, 4, 0)

    dist = np.isfinite(il) & (il < 0.0)
    tier_hi, tier_lo = (fc >= 200.0) & (pm >= 3.0), (fc >= 120.0) & (pm >= 2.0) & (~((fc >= 200.0) & (pm >= 3.0)))
    r9_base = np.where(dist & tier_hi, -8, np.where(dist & tier_lo, -4, 0))
    r9_uncond = np.where((fc >= 200.0) & (pm >= 2.0), np.where(dist, -10, -6), r9_base)

    t5_rk = np.full(len(cjs), 999, dtype=np.int16)
    t5_rk[ok2] = env["k2_t5_rk20"][t, s2_id[ok2]]
    il_pos = np.isfinite(il) & (il >= 0.0)
    sec_bonus = np.where((t5_rk <= 5) & il_pos, 12, np.where((t5_rk <= 12) & il_pos, 6, np.where(t5_rk <= 25, 0, -10)))
    sc = (50 + r1_pt + r2_noamt + r3_trim + r4_strong + r7_pt + r8_pt + r9_uncond + sec_bonus).astype(np.int32)
    amt20_v = env["amt20_yi"][t, cjs].astype(np.float64)
    bk_s = np.where(np.isfinite(bk18), bk18, 0.0)
    ord_i = np.lexsort((cjs, -amt20_v, -bk_s, -sc))

    out = []
    for rk, idx_r in enumerate(ord_i.tolist(), 1):
        j = int(cjs[idx_r])
        tk, c6 = str(env["tickers"][j]), str(env["codes"][j])
        nm = vdf.lookup_pit_name(c6, ds, env["pit_names"], env["live_names"], tk)
        sw2 = env["sw2_names"][int(s2_id[idx_r])] if ok2[idx_r] else "未知"
        bd = {"R1_cyc": int(r1_pt[idx_r]), "R2_sw2": int(r2_noamt[idx_r]), "R3_vw": int(r3_trim[idx_r]), "R4_lead": int(r4_strong[idx_r]), "R7_chip": int(r7_pt[idx_r]), "R8_el": int(r8_pt[idx_r]), "R9_crd": int(r9_uncond[idx_r]), "Sec_G5": int(sec_bonus[idx_r])}
        out.append(_build_cand_row(rk, tk, c6, nm, sw2, int(sc[idx_r]), THRS["S3"], env["close_raw"][t, j], env["r20"][t, j], env["amt_yi"][t, j], bd))
    macro_info = {"g1b": g1b, "gate_open": g1b, "n_eligible": len(out), "n_bare_passed": sum(1 for r in out if r["passed"])}
    return macro_info, out


def _non_bj_mask(env: dict) -> np.ndarray:
    bt = env["bt"]
    tickers = np.asarray(env["tickers"], dtype=str)
    codes = np.asarray(env["codes"], dtype=str)
    return ~(
        (bt == 2)
        | (bt == 3)
        | np.char.endswith(tickers, ".BJ")
        | np.char.startswith(codes, "8")
        | np.char.startswith(codes, "4")
        | np.char.startswith(codes, "920")
    )


def compute_s5a_strict_mask(env: dict, t: int) -> tuple[np.ndarray, dict[int, str]]:
    """Exact s5a_strict dead-cat-bounce filter matching _core_sim.py."""
    n_stk = len(env["tickers"])
    non_bj = _non_bj_mask(env)
    zt_5d = np.nan_to_num(env["zt_5d_stock"][t], nan=0.0)
    elig = (
        env["ht"][t]
        & env["buyable_day"][t]
        & (~env["is_st"][t])
        & (~env["gov_nofin"][t])
        & non_bj
        & (env["dl"][t] >= 120)
        & (env["close_raw"][t] >= 1.2)
        & (env["amt20_yi"][t] >= 2.5)
        & (zt_5d <= 2.0)
    )
    if t >= 3:
        amt_sl = (env["amt_yi"][t - 3 : t] * np.float32(1e8)).astype(np.float32)
        a3_raw = np.where(env["ht"][t - 3 : t] & (amt_sl > 0), amt_sl, np.nan)
        cnt_a3 = np.sum(np.isfinite(a3_raw), axis=0)
        amt_3d_lag1 = np.full(n_stk, np.nan, dtype=np.float32)
        ok_a3 = cnt_a3 >= 2
        if np.any(ok_a3):
            amt_3d_lag1[ok_a3] = np.nanmean(a3_raw[:, ok_a3], axis=0).astype(np.float32)
    else:
        amt_3d_lag1 = np.full(n_stk, np.nan, dtype=np.float32)
    reig = (env["amt_yi"][t].astype(np.float32) * np.float32(1e8)) / np.maximum(amt_3d_lag1, np.float32(1.0))
    prev_ah = env["ah_raw"][t - 1] if t >= 1 else np.full(n_stk, np.nan, dtype=np.float32)

    m20 = env["ma20"][t]
    m60 = env["ma60"][t]
    m20s = env["ma20_sl5"][t]
    ac = env["ac_ff"][t]
    ao = env["adj_open"][t]
    r1 = env["r1"][t]
    dd60 = env["dd60_h"][t]
    m20_up = np.isfinite(m20) & np.isfinite(m60) & (m20 > m60) & np.isfinite(m20s) & (m20s > 0)

    k2, unk2 = len(env["sw2_names"]), env["unk2"]
    s2_t = env["sw2"][t].astype(np.int32)
    ok2 = (s2_t >= 0) & (s2_t < k2) & (s2_t != unk2)
    s2d20 = np.full(n_stk, np.nan, dtype=np.float32)
    s2d20[ok2] = env["d20_rk"][t, s2_t[ok2]]

    e5w_pre = (
        elig
        & np.isfinite(dd60)
        & (dd60 <= -0.03)
        & (dd60 >= -0.16)
        & m20_up
        & (ac >= m20)
        & np.isfinite(prev_ah)
        & (ac > prev_ah)
        & (ac > ao)
        & np.isfinite(r1)
        & (r1 >= 0.03)
        & np.isfinite(reig)
        & (reig >= 1.40)
        & np.isfinite(s2d20)
        & (s2d20 >= 0.65)
    )
    out_mask = np.zeros(n_stk, dtype=bool)
    reasons: dict[int, str] = {}
    lo_r = max(0, t - 75)
    hi_r = max(0, t - 7)
    for j in np.flatnonzero(e5w_pre).tolist():
        if hi_r <= lo_r:
            continue
        r20_s = env["r20"][lo_r:hi_r, j]
        mr_j = float(np.nanmax(r20_s)) if np.sum(np.isfinite(r20_s)) >= 10 else 0.0
        if mr_j >= 0.20:
            out_mask[j] = True
            reasons[int(j)] = (
                f"老龙缩量回踩放量反包死猫跳(7至75日最大20日+{mr_j*100:.1f}%,"
                f"60日高点回撤{dd60[j]*100:.1f}%,放量{reig[j]:.2f}x破昨高,申万20日强度{s2d20[j]:.2f})"
            )
    return out_mask, reasons


def score_s4_v2(env: dict, t: int) -> tuple[dict, list[dict]]:
    """Exact S4_BEAR_V2 (美股映射 V3) matching _core_sim.py (gate_open = not g1c, thr >= 118)."""
    m = env["macro"]
    ds = str(env["dates"][t])
    g1c = bool(m["g1c"][t])
    gate_open = not g1c
    n_stk = len(env["tickers"])
    non_bj = _non_bj_mask(env)
    zt_5d = np.nan_to_num(env["zt_5d_stock"][t], nan=0.0)
    elig = (
        env["ht"][t]
        & env["buyable_day"][t]
        & (~env["is_st"][t])
        & (~env["gov_nofin"][t])
        & non_bj
        & (env["dl"][t] >= 120)
        & (env["close_raw"][t] >= 1.2)
        & (env["amt20_yi"][t] >= 2.5)
        & (zt_5d <= 2.0)
    )

    k1, k2 = len(env["sw1_names"]), len(env["sw2_names"])
    unk2 = env["unk2"]
    s1_t = env["sw1"][t].astype(np.int32)
    s2_t = env["sw2"][t].astype(np.int32)
    ok2 = (s2_t >= 0) & (s2_t < k2) & (s2_t != unk2)
    sw2_cid = env["us_s4_sw2_cid"]
    sw1_cid = env["us_s4_sw1_cid"]
    cid_t = np.where(
        ok2 & (sw2_cid[np.clip(s2_t, 0, max(k2 - 1, 0))] >= 0),
        sw2_cid[np.clip(s2_t, 0, max(k2 - 1, 0))],
        np.where((s1_t >= 0) & (s1_t < k1), sw1_cid[np.clip(s1_t, 0, max(k1 - 1, 0))], -1),
    )
    has_us = cid_t >= 0
    clip_cid = np.clip(cid_t, 0, 6)
    us_r20 = np.where(has_us, env["us_s4_r20"][t, clip_cid], np.nan)
    us_r60 = np.where(has_us, env["us_s4_r60"][t, clip_cid], np.nan)
    us_ex20 = np.where(has_us, env["us_s4_ex20"][t, clip_cid], np.nan)
    scis20 = us_r20 - np.nan_to_num(env["r20"][t], nan=0.0)
    scis60 = us_r60 - np.nan_to_num(env["r60"][t], nan=0.0)

    ac = env["ac_ff"][t]
    ao = env["adj_open"][t]
    m20 = env["ma20"][t]
    m60 = env["ma60"][t]
    m20s = env["ma20_sl5"][t]
    r1 = env["r1"][t]

    e4 = (
        elig
        & has_us
        & np.isfinite(us_r20)
        & (us_r20 >= 0.04)
        & np.isfinite(us_ex20)
        & (us_ex20 >= 0.01)
        & (scis20 >= 0.05)
        & np.isfinite(m20)
        & (ac >= m20 * 0.99)
        & np.isfinite(r1)
        & (r1 >= 0.015)
        & (ac > ao)
    )

    k2_i3 = env["k_inst3_t1"][t]
    k2_d20 = env["d20_rk"][t]
    k2_sh5 = env["k2_sh_5d"][t]
    scored = []
    for j in np.flatnonzero(e4).tolist():
        g2 = int(s2_t[j])
        is_ok2 = bool(ok2[j])
        s20 = float(scis20[j])
        ux20 = float(us_ex20[j])
        ur60 = float(us_r60[j])
        s60 = float(scis60[j])
        i3v = float(k2_i3[g2]) if is_ok2 else np.nan
        s2dv = float(k2_d20[g2]) if is_ok2 else np.nan
        in20v = float(env["f_intra_sw2_r20"][t, j])
        fhv = float(env["fund_cnt"][t, j])
        pmv = float(env["pm_prev4q_max"][t, j])
        r1v = float(r1[j])
        arv = float(env["amtr20"][t, j])
        i20v = bool(env["is_20cm"][j])
        acv = float(ac[j])
        m20v = float(m20[j])
        m60v = float(m60[j])
        m20sv = float(m20s[j])
        pv = float(env["pos120"][t, j]) if np.isfinite(env["pos120"][t, j]) else 0.5
        sh5v = float(k2_sh5[g2]) if (is_ok2 and np.isfinite(k2_sh5[g2])) else 0.0
        a20v60v = float(env["amt20v60"][t, j])
        xq5v = float(env["xq_surge_5v60"][t, j])
        ip95v = bool(env["ind_rep_p95"][t, j])
        br_fc_v = float(env["br_fc_30d"][t, j])
        br_acc_v = float(env["f_br_cov_accel"][t, j])

        b_sc20 = 16 if s20 >= 0.22 else (10 if s20 >= 0.12 else 4)
        b_ux20 = 8 if (np.isfinite(ux20) and ux20 >= 0.06) else (4 if (np.isfinite(ux20) and ux20 >= 0.02) else 0)
        b_us60 = 6 if (np.isfinite(ur60) and ur60 >= 0.15 and np.isfinite(s60) and s60 >= 0.10) else 0
        b_i3 = (12 if i3v >= 0.50 else (6 if i3v > 0 else (-12 if i3v < -0.20 else -4))) if np.isfinite(i3v) else 0
        b_s2d = ((8 if s2dv >= 0.70 else (4 if s2dv >= 0.55 else -6)) if np.isfinite(s2dv) else 0) + (4 if (np.isfinite(in20v) and in20v >= 0.65) else 0)
        b_crw = (12 if (fhv <= 50 and pmv <= 3) else (7 if (fhv <= 80 and pmv <= 4) else (-8 if (fhv > 140 or pmv >= 5) else 0))) + (
            5 if (env["f_pm_newface_anti_old"][t, j] >= 1.0 or env["f_fh_sweet_qoq"][t, j] >= 0.78) else 0
        )
        b_ign = (10 if (i20v and r1v >= 0.05 and arv >= 1.25) else (7 if (r1v >= 0.03 and arv >= 1.20) else (3 if (r1v >= 0.015 and arv >= 1.10) else 0))) + (
            4 if (np.isfinite(a20v60v) and a20v60v >= 1.20) else 0
        )
        b_trd = 6 if (acv >= m20v and np.isfinite(m60v) and m20v >= m60v * 0.97 and np.isfinite(m20sv) and m20sv > 0) else (2 if acv >= m20v else 0)
        b_pos = 4 if pv <= 0.72 else (-10 if pv > 0.85 else -6)
        b_clm = (-8 if sh5v >= 0.042 else 0) + (-10 if (xq5v >= 2.5 or ip95v) else 0)
        b_br = 4 if (br_fc_v >= 1 or (np.isfinite(br_acc_v) and br_acc_v >= 1.5)) else 0
        sc_v2 = int(50 + b_sc20 + b_ux20 + b_us60 + b_i3 + b_s2d + b_crw + b_ign + b_trd + b_pos + b_clm + b_br)
        bd = {
            "US_sc20": b_sc20, "US_ex20": b_ux20, "US_sc60": b_us60, "Inst3L": b_i3,
            "S2_str": b_s2d, "Crowd_NF": b_crw, "Ignite": b_ign, "Trend20": b_trd,
            "Pos120": b_pos, "Climax_Sh5": b_clm, "Br_Cov": b_br, "us_cid": int(cid_t[j]),
        }
        scored.append((j, sc_v2, bd))

    scored.sort(key=lambda x: (-x[1], x[0]))
    out = []
    for rk, (j, sc_v2, bd) in enumerate(scored, 1):
        tk, c6 = str(env["tickers"][j]), str(env["codes"][j])
        nm = vdf.lookup_pit_name(c6, ds, env["pit_names"], env["live_names"], tk)
        sw2 = env["sw2_names"][int(s2_t[j])] if ok2[j] else "未知"
        row = _build_cand_row(rk, tk, c6, nm, sw2, sc_v2, THRS["S4"], env["close_raw"][t, j], env["r20"][t, j], env["amt_yi"][t, j], bd)
        row["orig_rank"] = rk
        row["eff_rank"] = rk
        row["s5a_deadcat_filtered"] = False
        row["s5a_reason"] = None
        out.append(row)
    macro_info = {
        "g1c": g1c, "gate_open": gate_open, "role": "IDLE_FILLER",
        "n_eligible": len(out), "n_bare_passed": sum(1 for r in out if r["passed"]),
    }
    return macro_info, out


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


def _build_hold_advisory(
    sk: str, pos: dict, close_raw: float, hold_days: int, cur_ret_pct: float, peak_h_pct: float, max_loss_pct: float, max_loss_c_pct: float,
) -> dict:
    strat = str(pos["strat"])
    g = WINDOW_GUIDES[strat]
    lo, hi, rev = g["win_lo"], g["win_hi"], g["review_at"]
    if strat == "S1":
        if hold_days < lo:
            phase, txt = "PRE_WINDOW", f"蓄势观察期（第 {hold_days} 天 < 第 {lo} 天，模式 A 零机械止损，参考窗口第 {lo} 至 {hi} 天高位兑现）"
        elif hold_days < rev:
            phase, txt = "IN_WINDOW", f"进入政策 V3 高位兑现窗（第 {hold_days} 天 / 参考第 {lo} 至 {hi} 天，可结合冲高分批兑现）"
        else:
            phase, txt = "REVIEW_DUE", f"已满 {rev} 天复核提醒（第 {hold_days} 天 >= {rev} 天，请复核是否自主高位兑现或继续持有）"
    elif strat == "S2":
        if hold_days < lo:
            phase, txt = "PRE_WINDOW", f"起步观察期（第 {hold_days} 天 < 第 {lo} 天，参考第 {lo} 至 {hi} 天冲高兑现，严禁拖过 20 天死扛）"
        elif hold_days <= hi:
            phase, txt = "IN_WINDOW", f"进入轮动 V3 冲高兑现窗（第 {hold_days} 天 / 参考第 {lo} 至 {hi} 天，冲高优先兑现、严禁拖过 20 天死扛）"
        elif hold_days < rev:
            phase, txt = "POST_WINDOW", f"已过 10 天黄金窗（第 {hold_days} 天，严禁拖过 20 天死扛，逢冲高优先兑现）"
        else:
            phase, txt = "REVIEW_DUE", f"已满 20 天硬复核提醒（第 {hold_days} 天 >= 20 天，轮动 V3 严禁拖过 20 天死扛，建议复核了结）"
    elif strat == "S4":
        if hold_days < lo:
            phase, txt = "PRE_WINDOW", f"美股映射补位观察期（第 {hold_days} 天 < 第 {lo} 天，参考第 {lo} 至 {hi} 天冲高兑现，遇主战买点 R2 让位）"
        elif hold_days < rev:
            phase, txt = "IN_WINDOW", f"进入美股映射 V3 冲高兑现窗（第 {hold_days} 天 / 参考第 {lo} 至 {hi} 天，D21 至 D30 实证转负，逢高优先兑现）"
        else:
            phase, txt = "REVIEW_DUE", f"已满 20 天硬复核提醒（第 {hold_days} 天 >= 20 天，美股映射 V3 过 20 天均值转负 -3.39%，请复核兑现）"
    else:
        if hold_days < lo:
            phase, txt = "PRE_WINDOW", f"起步观察期（第 {hold_days} 天 < 第 {lo} 天，模式 A 零机械止损，参考第 {lo} 至 {hi} 天冲高兑现）"
        elif hold_days < rev:
            phase, txt = "IN_WINDOW", f"进入主升浪 V3 冲高兑现窗（第 {hold_days} 天 / 参考第 {lo} 至 {hi} 天，顺势逢高自主分批兑现）"
        else:
            phase, txt = "REVIEW_DUE", f"已满 {rev} 天复核提醒（第 {hold_days} 天 >= {rev} 天，请复核趋势强度决定兑现或续持）"

    return {
        "signal_type": "HOLD_ADVISORY",
        "slot": sk,
        "strat": strat,
        "strategy_cn": STRAT_CN[strat],
        "ticker": str(pos["ticker"]),
        "code": str(pos["code"]),
        "name": str(pos["name"]),
        "entry_px": round(float(pos["entry_px"]), 4),
        "entry_date": str(pos["entry_date"]),
        "signal_date": str(pos.get("signal_date") or pos["entry_date"]),
        "close_raw": round(float(close_raw), 2),
        "hold_days": int(hold_days),
        "cur_ret_pct": round(float(cur_ret_pct), 2),
        "peak_h_pct": round(float(peak_h_pct), 2),
        "max_loss_pct": round(float(max_loss_pct), 2),
        "max_loss_c_pct": round(float(max_loss_c_pct), 2),
        "window_label": g["window_label"],
        "phase": phase,
        "review_due": bool(hold_days >= rev),
        "advisory_text": txt,
        "zsxq_tags": [],
    }


def evaluate_held_positions_v31(
    env: dict, t: int, state: dict, as_of: str, notice_cutoff_ts: str | None = None,
) -> tuple[list[dict], list[dict]]:
    """Mode A evaluation: zero mechanical stop; emit ONLY HARD_RISK_ALERT (pending_sells) and HOLD_ADVISORY."""
    dates = env["dates"]
    t2j = {str(tk): j for j, tk in enumerate(env["tickers"])}
    pending_sells: list[dict] = []
    hold_advisories: list[dict] = []
    al_mat = env.get("adj_low", env["ac_ff"])
    cutoff_ts = notice_cutoff_ts or f"{as_of} 23:59:59"

    for sk in ("slot1", "slot2"):
        sl = state.get(sk) or {}
        if sk == "slot2" and not sl.get("enabled", False) and sl.get("position") is None:
            continue
        pos = sl.get("position")
        if pos is None:
            continue
        ent_dt = str(pos["entry_date"])
        if ent_dt > as_of:
            continue
        tk, c6, strat = str(pos["ticker"]), str(pos["code"]).zfill(6), str(pos["strat"])
        j = t2j.get(tk, -1)
        if j < 0:
            continue
        sig_dt = str(pos.get("signal_date") or ent_dt)
        ent_ti = int(np.searchsorted(dates, ent_dt, side="left"))
        sig_ti = max(0, min(t, int(np.searchsorted(dates, sig_dt, side="left"))))
        if ent_ti > t:
            continue

        px_in_raw = float(pos["entry_px"])
        q_ent = float(env["close_raw"][ent_ti, j] / env["ac_ff"][ent_ti, j]) if (
            np.isfinite(env["close_raw"][ent_ti, j]) and np.isfinite(env["ac_ff"][ent_ti, j]) and env["ac_ff"][ent_ti, j] > 0
        ) else 1.0
        px_in_adj = px_in_raw / max(q_ent, 1e-6)
        ac_seg = env["ac_ff"][ent_ti : t + 1, j]
        ah_seg = env["adj_high"][ent_ti : t + 1, j]
        al_seg = al_mat[ent_ti : t + 1, j]
        ht_seg = env["ht"][ent_ti : t + 1, j]

        cur_ac = float(ac_seg[ht_seg][-1]) if np.any(ht_seg & np.isfinite(ac_seg)) else px_in_adj
        peak_c = max(px_in_adj, float(np.nanmax(ac_seg[ht_seg]))) if np.any(ht_seg & np.isfinite(ac_seg)) else px_in_adj
        peak_h_px = max(px_in_adj, float(np.nanmax(np.where(ht_seg & np.isfinite(ah_seg), ah_seg, ac_seg)))) if np.any(ht_seg) else px_in_adj
        trough_c_px = min(px_in_adj, float(np.nanmin(ac_seg[ht_seg]))) if np.any(ht_seg & np.isfinite(ac_seg)) else px_in_adj
        trough_l_px = min(px_in_adj, float(np.nanmin(np.where(ht_seg & np.isfinite(al_seg), al_seg, ac_seg)))) if np.any(ht_seg) else px_in_adj

        cur_ret_pct = round((cur_ac / px_in_adj - 1.0) * 100.0, 2)
        peak_h_pct = round((peak_h_px / px_in_adj - 1.0) * 100.0, 2)
        max_loss_pct = round((trough_l_px / px_in_adj - 1.0) * 100.0, 2)
        max_loss_c_pct = round((trough_c_px / px_in_adj - 1.0) * 100.0, 2)
        hold_days = int(t - ent_ti + 1)
        close_raw = round(float(env["close_raw"][t, j]), 2) if np.isfinite(env["close_raw"][t, j]) else round(cur_ac * q_ent, 2)

        ent_b = bool(np.isfinite(env["ma20"][sig_ti, j]) and env["ac_ff"][sig_ti, j] < env["ma20"][sig_ti, j])
        recl = (not ent_b) or bool(np.any(np.isfinite(env["ma20"][ent_ti : t + 1, j]) & (ac_seg >= env["ma20"][ent_ti : t + 1, j])))

        pos["peak_c"] = round(peak_c * q_ent, 4)
        pos["peak_h_pct"] = peak_h_pct
        pos["max_loss_pct"] = max_loss_pct
        pos["hold_days"] = hold_days
        pos["cur_ret_pct"] = cur_ret_pct
        pos["cur_close_raw"] = close_raw
        pos["recl"] = recl
        pos["last_eval_date"] = str(dates[t])

        # HARD_RISK_ALERT ONLY: new *ST / delisting risk or gov_notice regulatory/governance blowup
        risk_reasons: list[str] = []
        matched_notices: list[dict] = []
        live_nm = str(env.get("live_names", {}).get(c6) or "")
        if bool(env["is_st"][t, j]) or ("ST" in live_nm.upper()) or ("退" in live_nm):
            risk_reasons.append("NEW_ST_OR_DELIST_RISK")

        s1_gov_hits = [tg for eti, tgs in env["gov_s1_by_j"].get(j, []) if ent_ti <= eti <= t for tg in tgs]
        if s1_gov_hits:
            risk_reasons.extend(sorted(set(s1_gov_hits)))
        if bool(env["gov_nofin"][t, j]) and not bool(env["gov_nofin"][sig_ti, j]):
            risk_reasons.append("GOV_NOFIN_NEW_BLOCK")

        direct_hits = _check_direct_gov_risk(c6, ent_dt, cutoff_ts)
        if direct_hits:
            for dh in direct_hits:
                risk_reasons.extend(dh["tags"])
                matched_notices.append(dh)

        if risk_reasons:
            uniq_rsn = ",".join(dict.fromkeys(risk_reasons))
            pending_sells.append({
                "signal_type": "HARD_RISK_ALERT",
                "slot": sk,
                "strat": strat,
                "strategy_cn": STRAT_CN[strat],
                "ticker": tk,
                "code": c6,
                "name": str(pos["name"]),
                "entry_px": px_in_raw,
                "close_raw": close_raw,
                "cur_ret_pct": cur_ret_pct,
                "hold_days": hold_days,
                "reason": f"HARD_RISK_ALERT:{uniq_rsn}",
                "matched_notices": matched_notices[:5],
            })

        hold_advisories.append(
            _build_hold_advisory(sk, pos, close_raw, hold_days, cur_ret_pct, peak_h_pct, max_loss_pct, max_loss_c_pct)
        )

    return pending_sells, hold_advisories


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
        subprocess.run([str(FS_REPLY), "--force-push", msg], check=False)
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


def _apply_s5a_filter(cands: list[dict], s5a_mask: np.ndarray, s5a_reasons: dict[int, str], t2j: dict[str, int]) -> list[dict]:
    """Tag s5a_deadcat_filtered on S1/S2/S3 candidates and return renumbered passed pool."""
    eff_rk = 0
    passed_eff: list[dict] = []
    for r in cands:
        orig_rk = int(r["rank"])
        j = t2j.get(str(r["ticker"]), -1)
        hit = bool(j >= 0 and s5a_mask[j])
        r["orig_rank"] = orig_rk
        r["s5a_deadcat_filtered"] = hit
        r["s5a_reason"] = s5a_reasons.get(j) if hit else None
        if hit:
            r["eff_rank"] = None
        else:
            eff_rk += 1
            r["eff_rank"] = eff_rk
            if r["passed"]:
                rc = dict(r)
                rc["rank"] = len(passed_eff) + 1
                passed_eff.append(rc)
    return passed_eff


def _compute_sig(
    as_of: str, s1_act: str, pending_sells: list[dict], pending_buys: list[dict],
    pending_upgrades: list[dict], pending_yields: list[dict], hold_advisories: list[dict], crit_errs: list[str],
) -> tuple[str, dict]:
    sig_obj = {
        "as_of_date": as_of,
        "slot1_action": s1_act,
        "pending_sells": [{"slot": x["slot"], "strat": x["strat"], "ticker": x["ticker"], "reason": x["reason"]} for x in pending_sells],
        "pending_buys": [{"slot": x["slot"], "strat": x["strat"], "ticker": x["ticker"], "rank": int(x["rank"]), "score": int(x["score"])} for x in pending_buys],
        "pending_upgrades": [
            {
                "slot": u["slot"],
                "old_ticker": u["old_ticker"],
                "top_candidates": [{"ticker": c["ticker"], "rank": int(c["rank"]), "score": int(c["score"])} for c in u.get("candidates", [])[:5]],
            }
            for u in pending_upgrades
        ],
        "pending_yields": [
            {
                "slot": y["slot"],
                "old_ticker": y["old_ticker"],
                "win_strat": y["win_strat"],
                "top_candidates": [{"ticker": c["ticker"], "rank": int(c["rank"]), "score": int(c["score"])} for c in y.get("candidates", [])[:5]],
            }
            for y in pending_yields
        ],
        "review_due": [{"ticker": a["ticker"], "strat": a["strat"], "hold_days": int(a["hold_days"])} for a in hold_advisories if a.get("review_due")],
        "critical_feed_errors": sorted(crit_errs),
    }
    sig_hash = hashlib.sha256(json.dumps(sig_obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return sig_hash, sig_obj


def _build_independent_summary(
    m1: dict, c1: list[dict], s1_pass: list[dict], s1_cd_ok: bool, s1_cd_gap: int,
    m2: dict, c2: list[dict], s2_pass: list[dict],
    m3: dict, c3: list[dict], s3_pass: list[dict],
    m4: dict, c4: list[dict], s4_pass: list[dict],
) -> dict:
    def _pack(st: str, macro: dict, cands: list[dict], passed: list[dict], cd_ok: bool, role: str) -> dict:
        kicked_passed = [
            {"orig_rank": r.get("orig_rank", r["rank"]), "ticker": r["ticker"], "code": r["code"], "name": r["name"], "score": r["score"], "reason": r.get("s5a_reason")}
            for r in cands if r["passed"] and r.get("s5a_deadcat_filtered")
        ]
        kicked_all = [
            {"orig_rank": r.get("orig_rank", r["rank"]), "ticker": r["ticker"], "code": r["code"], "name": r["name"], "score": r["score"], "passed_score": bool(r["passed"]), "reason": r.get("s5a_reason")}
            for r in cands if r.get("s5a_deadcat_filtered")
        ]
        kept_cands = [r for r in cands if not r.get("s5a_deadcat_filtered")]
        top1 = passed[0] if passed else (kept_cands[0] if kept_cands else (cands[0] if cands else None))
        top1_brief = (
            {
                "code": top1["code"], "ticker": top1["ticker"], "name": top1["name"],
                "score": top1["score"], "thr": top1["thr"], "excess": top1["excess"],
                "passed": top1["passed"], "close_raw": top1["close_raw"], "r20_pct": top1["r20_pct"],
                "ban_cap_pct": top1["ban_cap_pct"], "ban_px": top1["ban_px"],
                "orig_rank": top1.get("orig_rank", top1["rank"]),
                "s5a_deadcat_filtered": bool(top1.get("s5a_deadcat_filtered", False)),
            }
            if top1 else None
        )
        return {
            "strategy": st,
            "strategy_cn": STRAT_CN[st],
            "role": role,
            "thr": THRS[st],
            "gate_open": bool(macro["gate_open"]),
            "cooldown_ok": bool(cd_ok),
            "n_eligible": int(macro["n_eligible"]),
            "n_bare_passed": int(sum(1 for r in cands if r["passed"])),
            "n_s5a_filtered_passed": int(len(kicked_passed)),
            "n_s5a_filtered_all": int(len(kicked_all)),
            "n_passed": int(len(passed)),
            "would_trigger_standalone": bool(macro["gate_open"] and cd_ok and len(passed) > 0),
            "top1": top1_brief,
            "s5a_filtered_hits": kicked_passed,
            "s5a_filtered_all_hits": kicked_all[:10],
            "passed_top5": [
                {"rank": r["rank"], "orig_rank": r.get("orig_rank", r["rank"]), "ticker": r["ticker"], "name": r["name"], "score": r["score"], "excess": r["excess"]}
                for r in passed[:5]
            ],
        }

    out = {
        "S1": _pack("S1", m1, c1, s1_pass, s1_cd_ok, "MAIN"),
        "S2": _pack("S2", m2, c2, s2_pass, True, "MAIN"),
        "S3": _pack("S3", m3, c3, s3_pass, True, "MAIN"),
        "S4": _pack("S4", m4, c4, s4_pass, True, "IDLE_FILLER"),
    }
    out["S1"]["cooldown_gap_days"] = int(s1_cd_gap)
    return out


def _attach_zsxq_tags(rows: list[dict], by_code: dict[str, dict]) -> None:
    for r in rows:
        c6 = str(r.get("code") or "").zfill(6)
        hit = by_code.get(c6)
        r["zsxq_tags"] = list(hit["tags"]) if hit else []


def run_eod(args) -> dict:
    now_cst = datetime.now(TZ_CST)
    today_cst = now_cst.strftime("%Y-%m-%d")
    is_morning_refresh = bool(getattr(args, "morning_refresh", False)) or (
        args.as_of is None and (now_cst.hour < 9 or (now_cst.hour == 9 and now_cst.minute <= 20))
    )
    run_zsxq_flag = bool(getattr(zsxq, "ZSXQ_SHADOW_ENABLED", False)) and (is_morning_refresh or bool(getattr(args, "check_zsxq_shadow", False)))
    notice_cutoff_ts = None
    if is_morning_refresh and args.as_of is None:
        notice_cutoff_ts = min(now_cst.strftime("%Y-%m-%d %H:%M:%S"), f"{today_cst} 09:19:59")

    env = vdf.build_v3_env(
        as_of_date=args.as_of,
        morning_refresh=is_morning_refresh,
        notice_cutoff_ts=notice_cutoff_ts,
    )
    dates = env["dates"]
    t = len(dates) - 1
    as_of = str(dates[t])
    state_p = Path(args.state)
    state = load_state(state_p)
    feed_status = env["feed_status"]

    pending_sells, hold_advisories = evaluate_held_positions_v31(env, t, state, as_of, notice_cutoff_ts=notice_cutoff_ts)
    m1, c1 = score_s1_v3(env, t)
    m2, c2 = score_s2_rot1(env, t)
    m3, c3 = score_s3_c(env, t)
    m4, c4 = score_s4_v2(env, t)

    t2j_map = {str(tk): j for j, tk in enumerate(env["tickers"])}
    s5a_mask, s5a_reasons = compute_s5a_strict_mask(env, t)
    s1_pass = _apply_s5a_filter(c1, s5a_mask, s5a_reasons, t2j_map)
    s2_pass = _apply_s5a_filter(c2, s5a_mask, s5a_reasons, t2j_map)
    s3_pass = _apply_s5a_filter(c3, s5a_mask, s5a_reasons, t2j_map)
    s4_pass = [dict(r) for r in c4 if r["passed"]]
    m1["n_s5a_filtered"] = sum(1 for r in c1 if r["passed"] and r["s5a_deadcat_filtered"])
    m2["n_s5a_filtered"] = sum(1 for r in c2 if r["passed"] and r["s5a_deadcat_filtered"])
    m3["n_s5a_filtered"] = sum(1 for r in c3 if r["passed"] and r["s5a_deadcat_filtered"])
    m1["n_post_s5a_passed"] = len(s1_pass)
    m2["n_post_s5a_passed"] = len(s2_pass)
    m3["n_post_s5a_passed"] = len(s3_pass)

    s5a_kicked_passed = [
        {"strategy": st_k, "strategy_cn": STRAT_CN[st_k], "orig_rank": r["orig_rank"], "ticker": r["ticker"], "code": r["code"], "name": r["name"], "score": r["score"], "reason": r["s5a_reason"]}
        for st_k, cl in (("S1", c1), ("S2", c2), ("S3", c3))
        for r in cl if r["passed"] and r["s5a_deadcat_filtered"]
    ]
    s5a_kicked_all = [
        {"strategy": st_k, "strategy_cn": STRAT_CN[st_k], "orig_rank": r["orig_rank"], "ticker": r["ticker"], "code": r["code"], "name": r["name"], "score": r["score"], "passed_score": bool(r["passed"]), "reason": r["s5a_reason"]}
        for st_k, cl in (("S1", c1), ("S2", c2), ("S3", c3))
        for r in cl if r["s5a_deadcat_filtered"]
    ]
    s5a_pool_hits = [
        {
            "ticker": str(env["tickers"][j]),
            "code": str(env["codes"][j]),
            "name": vdf.lookup_pit_name(str(env["codes"][j]), as_of, env["pit_names"], env["live_names"], str(env["tickers"][j])),
            "reason": s5a_reasons.get(int(j)),
        }
        for j in np.flatnonzero(s5a_mask).tolist()
    ]
    s5a_report = {
        "filter_name": "s5a_strict",
        "filter_cn": "老龙缩量回踩放量反包死猫跳避雷器",
        "pool_hit_count": len(s5a_pool_hits),
        "candidate_hit_count": len(s5a_kicked_all),
        "passed_kicked_count": len(s5a_kicked_passed),
        "passed_kicked": s5a_kicked_passed,
        "candidate_kicked": s5a_kicked_all[:20],
        "pool_hits_sample": s5a_pool_hits[:20],
    }

    top_c6 = sorted({r["code"] for r in (c1[:10] + c2[:10] + c3[:10] + c4[:10])})
    notices_map = _query_notices_7d(top_c6, as_of, max_ts=(notice_cutoff_ts if (notice_cutoff_ts and as_of < today_cst) else None))
    for row in (c1[:10] + c2[:10] + c3[:10] + c4[:10]):
        row["notices_7d"] = notices_map.get(row["code"], [])

    # ZSXQ 08:35 zero-weight shadow tagger (strictly morning_refresh or explicit --check-zsxq-shadow)
    if run_zsxq_flag:
        zsxq_res = zsxq.run_zsxq_shadow(as_of_date=as_of, extra_names=env["live_names"], dry_run=args.dry_run)
    else:
        cached_morning = zsxq.read_cached_shadow_for_date(today_cst) if as_of == today_cst else None
        if cached_morning is not None:
            zsxq_res = cached_morning
        else:
            zsxq_res = {
                "status": "SKIP_EOD_MORNING_ONLY",
                "ok": False,
                "zero_weight": True,
                "from_cache": False,
                "as_of_date": as_of,
                "topic_count": 0,
                "mention_count": 0,
                "hit_count": 0,
                "hits": [],
                "by_code": {},
                "reason": "zsxq_shadow_runs_only_at_0835_morning_refresh",
            }
    feed_status["zsxq_shadow"] = {
        "status": zsxq_res.get("status", "SKIP"),
        "hit_count": int(zsxq_res.get("hit_count", 0)),
        "from_cache": bool(zsxq_res.get("from_cache", False)),
        "zero_weight": True,
        "critical": False,
    }

    # Historical --as-of guard: ignore future-dated state positions when inspecting earlier dates
    pos_raw = state["slot1"].get("position")
    pos_eff = pos_raw if (pos_raw is not None and str(pos_raw.get("entry_date", "")) <= as_of) else None
    last_s1_raw = state["slot1"].get("last_s1_signal_date")
    last_s1_eff = last_s1_raw if (last_s1_raw and (pos_eff is not None or last_s1_raw < as_of)) else None
    last_ex_raw = state["slot1"].get("last_exit_date")
    last_ex_eff = last_ex_raw if (last_ex_raw and last_ex_raw <= as_of) else None

    s1_cd_gap = _trading_day_gap(dates, last_s1_eff, t)
    s1_cd_ok = s1_cd_gap >= 8
    sl1_exit_gap = _trading_day_gap(dates, last_ex_eff, t + 1)

    indep_summary = _build_independent_summary(
        m1, c1, s1_pass, s1_cd_ok, s1_cd_gap,
        m2, c2, s2_pass, m3, c3, s3_pass, m4, c4, s4_pass,
    )

    main_picks: dict[str, list[dict]] = {}
    if m1["gate_open"] and s1_cd_ok and s1_pass:
        main_picks["S1"] = s1_pass
    if m2["gate_open"] and s2_pass:
        main_picks["S2"] = s2_pass
    if m3["gate_open"] and s3_pass:
        main_picks["S3"] = s3_pass

    pending_buys: list[dict] = []
    pending_upgrades: list[dict] = []
    pending_yields: list[dict] = []
    elig_picks: dict[str, list[dict]] = {}
    win_st: str | None = None

    if pos_eff is not None:
        if any(x["slot"] == "slot1" for x in pending_sells):
            s1_act = "HARD_RISK_ALERT"
        elif pos_eff.get("strat") == "S4" and main_picks:
            win_st = _arbitrate_by_priority(main_picks)
            s1_act = f"YIELD_TO_{win_st}"
            elig_picks = dict(main_picks)
            j_old = t2j_map.get(str(pos_eff["ticker"]), -1)
            old_cl = round(float(env["close_raw"][t, j_old]), 2) if j_old >= 0 and np.isfinite(env["close_raw"][t, j_old]) else float(pos_eff["entry_px"])
            pending_yields.append({
                "signal_type": "YIELD_SWITCH",
                "rule": "R2_YIELD_TO_MAIN",
                "slot": "slot1",
                "capital_pct": 100,
                "old_strat": "S4",
                "old_strategy_cn": STRAT_CN["S4"],
                "old_ticker": str(pos_eff["ticker"]),
                "old_code": str(pos_eff["code"]),
                "old_name": str(pos_eff["name"]),
                "old_entry_px": float(pos_eff["entry_px"]),
                "old_close_raw": old_cl,
                "old_cur_ret_pct": float(pos_eff.get("cur_ret_pct", 0.0)),
                "old_hold_days": int(pos_eff.get("hold_days") or 1),
                "win_strat": win_st,
                "win_strategy_cn": STRAT_CN[win_st],
                "candidates": [{"slot": "slot1", "capital_pct": 100, "strat": win_st, "strategy_cn": STRAT_CN[win_st], **r} for r in main_picks[win_st]],
            })
        else:
            s1_act = "HOLD"
            if pos_eff.get("strat") == "S1":
                sw_cnt = int(pos_eff.get("switch_count", 0))
                ent_sc = int(pos_eff.get("entry_score") or 0)
                sig_gap = _trading_day_gap(dates, pos_eff.get("signal_date"), t)
                if sw_cnt < 1 and ent_sc > 0 and 1 <= sig_gap <= 8 and m1["gate_open"] and s1_pass:
                    better = [r for r in s1_pass if int(r["score"]) > ent_sc and str(r["ticker"]) != str(pos_eff["ticker"])]
                    if better:
                        j_old = t2j_map.get(str(pos_eff["ticker"]), -1)
                        old_cl = round(float(env["close_raw"][t, j_old]), 2) if j_old >= 0 and np.isfinite(env["close_raw"][t, j_old]) else float(pos_eff["entry_px"])
                        s1_act = "UPGRADE_SWITCH_S1"
                        pending_upgrades.append({
                            "signal_type": "UPGRADE_SWITCH",
                            "slot": "slot1",
                            "capital_pct": 100,
                            "strat": "S1",
                            "strategy_cn": STRAT_CN["S1"],
                            "old_ticker": str(pos_eff["ticker"]),
                            "old_code": str(pos_eff["code"]),
                            "old_name": str(pos_eff["name"]),
                            "old_entry_score": ent_sc,
                            "old_entry_px": float(pos_eff["entry_px"]),
                            "old_close_raw": old_cl,
                            "old_cur_ret_pct": float(pos_eff.get("cur_ret_pct", 0.0)),
                            "days_since_sig": int(sig_gap),
                            "candidates": [{"slot": "slot1", "capital_pct": 100, "strat": "S1", "strategy_cn": STRAT_CN["S1"], **r} for r in better],
                        })
    elif sl1_exit_gap < 1:
        s1_act = "COOLDOWN_1D"
    else:
        if main_picks:
            elig_picks = dict(main_picks)
            win_st = _arbitrate_by_priority(elig_picks)
            s1_act = f"BUY_{win_st}"
        elif m4["gate_open"] and s4_pass:
            elig_picks = {"S4": s4_pass}
            win_st = "S4"
            s1_act = "BUY_S4"
        else:
            s1_act = "CASH"
        if win_st is not None:
            for r in elig_picks[win_st]:
                pending_buys.append({"slot": "slot1", "capital_pct": 100, "strat": win_st, "strategy_cn": STRAT_CN[win_st], **r})

    s2_act = "DISABLED_SINGLE_SLOT_100"

    # Attach zero-weight ZSXQ+ tags (pure informational display, zero score/rank effect)
    by_code_z = zsxq_res.get("by_code") or {}
    _attach_zsxq_tags(c1[:10], by_code_z)
    _attach_zsxq_tags(c2[:10], by_code_z)
    _attach_zsxq_tags(c3[:10], by_code_z)
    _attach_zsxq_tags(c4[:10], by_code_z)
    _attach_zsxq_tags(pending_buys, by_code_z)
    _attach_zsxq_tags(hold_advisories, by_code_z)
    for pu in pending_upgrades:
        _attach_zsxq_tags(pu.get("candidates") or [], by_code_z)
    for py in pending_yields:
        _attach_zsxq_tags(py.get("candidates") or [], by_code_z)

    if pos_eff is not None:
        adv0 = hold_advisories[0] if hold_advisories else {}
        if s1_act == "HARD_RISK_ALERT":
            arb_cn = f"触发硬风控撤离预警：{pos_eff['ticker']} {pos_eff['name']}（{pending_sells[0]['reason']}），明日 09:25 强制处理。"
        elif s1_act.startswith("YIELD_TO_"):
            py0 = pending_yields[0]
            b1 = py0["candidates"][0]
            arb_cn = (
                f"R2 无缝让位信号：平掉补位股 {py0['old_ticker']} {py0['old_name']}（美股映射 V3，浮盈 {py0['old_cur_ret_pct']:+.2f}%）"
                f"，明日 09:25 同步切换 {py0['win_strategy_cn']} #1 {b1['ticker']} {b1['name']}（{b1['score']}分/超额+{b1['excess']}分）。"
            )
        elif s1_act == "UPGRADE_SWITCH_S1":
            b1 = pending_upgrades[0]["candidates"][0]
            arb_cn = f"政策 V3 前 8 天高分换股信号：{pos_eff['ticker']} {pos_eff['name']}（{pos_eff.get('entry_score')}分）-> {b1['ticker']} {b1['name']}（{b1['score']}分）。"
        else:
            arb_cn = (
                f"100% 单仓持有 {pos_eff['ticker']} {pos_eff['name']}（{pos_eff['strategy_cn']}），"
                f"第 {adv0.get('hold_days', '?')} 天，现价浮盈 {adv0.get('cur_ret_pct', 0):+.2f}%，"
                f"最高 {adv0.get('peak_h_pct', 0):+.2f}% / 最大浮亏 {adv0.get('max_loss_pct', 0):+.2f}%，零跨策略抢占。"
            )
    elif s1_act == "BUY_S4":
        b1 = pending_buys[0]
        arb_cn = f"熊市空仓补位（IDLE_FILLER）：三主战空仓，单仓 100% 买入美股映射 V3 #1 {b1['ticker']} {b1['name']}（{b1['score']} 分 / 超额 +{b1['excess']} 分），d0 明日 09:25 开盘执行。"
    elif s1_act.startswith("BUY_"):
        b1 = pending_buys[0]
        arb_cn = f"单仓 100% 结构优先级（S1 > S3 > S2 > S4）合并裁决买入 {b1['strategy_cn']} #1 {b1['ticker']} {b1['name']}（{b1['score']} 分 / 超额 +{b1['excess']} 分），d0 明日 09:25 开盘执行。"
    elif s1_act == "COOLDOWN_1D":
        arb_cn = "单仓 100% 卖出冷却 1 日，明日 09:25 暂不开新仓。"
    else:
        arb_cn = "单仓 100% 空仓观望（三大主战与美股映射 V3 均未同时满足开闸与过线条件）。"

    merged_arb = {
        "slot": "slot1",
        "capital_pct": 100,
        "arbiter": "P_S1_S3_S2_S4_R2",
        "action": s1_act,
        "eligible_strategies": sorted(elig_picks.keys()),
        "winner_strategy": win_st or (pos_eff["strat"] if pos_eff else None),
        "holding_preempt": bool(s1_act.startswith("YIELD_TO_")),
        "rule": "100% 单仓纯结构优先级 S1 > S3 > S2 > S4（持有主战零互抢 + 全池 s5a_strict 避雷 + S4 空仓补位 + R2 遇主战无缝让位）",
        "summary_cn": arb_cn,
    }

    rss_val = vdf.rss_mb()
    assert rss_val < 1800.0, f"Peak RSS exceeded 1.8 GB: {rss_val}"
    crit_errs = [k for k, v in feed_status.items() if v.get("critical")]
    sig_hash, sig_obj = _compute_sig(as_of, s1_act, pending_sells, pending_buys, pending_upgrades, pending_yields, hold_advisories, crit_errs)
    m_raw = env["macro"]
    def _idx_snap(c_key: str, m_key: str) -> dict:
        cv = float(m_raw[c_key][t])
        mv = float(m_raw[m_key][t])
        dist = round((cv / mv - 1.0) * 100.0, 2) if (np.isfinite(cv) and np.isfinite(mv) and mv > 0) else None
        return {
            "close": round(cv, 2) if np.isfinite(cv) else None,
            "ma60": round(mv, 2) if np.isfinite(mv) else None,
            "dist_ma60_pct": dist,
            "above_ma60": bool(cv > mv) if (np.isfinite(cv) and np.isfinite(mv)) else None,
        }

    broad_index_ma60 = {
        "csi300": _idx_snap("c3c", "csi300_ma60"),
        "chinext": _idx_snap("chinext_c", "chinext_ma60"),
        "csi1000": _idx_snap("csi1000_c", "csi1000_ma60"),
    }

    handoff_for_0925 = _build_handoff_for_0925(
        as_of=as_of,
        slot1_action=s1_act,
        slot1_state=state["slot1"],
        pending_buys=pending_buys,
        pending_sells=pending_sells,
        pending_upgrades=pending_upgrades,
        pending_yields=pending_yields,
        hold_advisories=hold_advisories,
    )

    report = {
        "strategy_version": "V3.3",
        "architecture": "SINGLE_SLOT_100_P_S1S3S2S4_R2_S5A_MODE_A",
        "broad_index_ma60": broad_index_ma60,
        "exit_mode": "MODE_A_ZERO_MECH_STOP",
        "as_of_date": as_of,
        "generated_at": datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S CST"),
        "morning_refresh": is_morning_refresh,
        "notify_sig_hash": sig_hash,
        "rss_mb": rss_val,
        "feed_status": feed_status,
        "critical_feed_errors": crit_errs,
        "macro_gates": {"S1": m1, "S2": m2, "S3": m3, "S4": m4},
        "s5a_strict_filter": s5a_report,
        "independent_strategies": indep_summary,
        "merged_arbitration": merged_arb,
        "slot1_state": state["slot1"],
        "slot2_state": state["slot2"],
        "slot1_action": s1_act,
        "slot2_action": s2_act,
        "pending_buys": pending_buys,
        "pending_sells": pending_sells,
        "pending_upgrades": pending_upgrades,
        "pending_yields": pending_yields,
        "hold_advisories": hold_advisories,
        "zsxq_shadow": zsxq_res,
        "top_candidates": {"S1": c1[:10], "S2": c2[:10], "S3": c3[:10], "S4": c4[:10]},
        "handoff_for_0925": handoff_for_0925,
    }

    csv_rows = []
    for st_k, c_list in (("S1", c1), ("S2", c2), ("S3", c3), ("S4", c4)):
        keep_n = max(5, sum(1 for x in c_list if x["passed"]))
        for r in c_list[:keep_n]:
            csv_rows.append({"strategy": st_k, "strategy_cn": STRAT_CN[st_k], **{k: v for k, v in r.items() if k not in ("breakdown", "notices_7d")}})

    if not args.dry_run:
        REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        pd.DataFrame(csv_rows).to_csv(CAND_CSV, index=False, encoding="utf-8-sig")
        if (pos_raw is None) or (str(pos_raw.get("entry_date", "")) <= as_of):
            save_state(state, state_p)
    elif args.out_json:
        Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    done_flag = LOG_DIR / f"v3_eod_{as_of}.done"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if args.notify and not args.dry_run:
        gap_days = (now_cst.date() - datetime.strptime(as_of, "%Y-%m-%d").date()).days
        date_valid = (0 <= gap_days <= 12) if is_morning_refresh else (as_of == today_cst)
        if not date_valid and not args.force:
            print(f"[EOD] Non-trading day or lag ({as_of} vs {today_cst}, morning={is_morning_refresh}), skip Feishu notify cleanly.")
        else:
            prev_hash, prev_notified = _read_done_meta(done_flag)
            has_review_due = any(a.get("review_due") for a in hold_advisories)
            has_action = bool(pending_buys or pending_sells or pending_upgrades or pending_yields or has_review_due or crit_errs)
            if not has_action:
                if prev_notified and prev_hash and prev_hash != sig_hash:
                    _push_feishu_and_inbox(f"V3.3 长线早盘复扫变更（{as_of.replace('-', '/')}）：隔夜公告或美股更新后原拟操作已取消，当前维持 100% 单仓持仓/空仓，零新下单。")
                else:
                    print(f"[EOD] Quiet day for {as_of} (sig={sig_hash}), silent zero-push.")
                done_flag.write_text(json.dumps({"as_of": as_of, "sig_hash": sig_hash, "sig": sig_obj, "notified": False, "morning_refresh": is_morning_refresh, "updated_at": now_cst.isoformat()}, ensure_ascii=False), encoding="utf-8")
            elif (not args.force) and done_flag.exists() and prev_notified and (prev_hash == sig_hash):
                print(f"[EOD] Already notified with identical signature for {as_of} ({sig_hash}), skip duplicate push.")
            else:
                hdr = f"V3.3 长线早盘复扫（{as_of.replace('-', '/')}，100%单仓模式A）：" if (is_morning_refresh and prev_notified) else f"V3.3 长线收盘提醒（{as_of.replace('-', '/')}，100%单仓模式A）："
                parts = [hdr]
                parts.append(
                    f"【四策略独立】政策V3(open={m1['gate_open']},过线{m1['n_post_s5a_passed']}/避雷踢{m1['n_s5a_filtered']}) | "
                    f"轮动V3(open={m2['gate_open']},过线{m2['n_post_s5a_passed']}/避雷踢{m2['n_s5a_filtered']}) | "
                    f"主升浪V3(open={m3['gate_open']},过线{m3['n_post_s5a_passed']}/避雷踢{m3['n_s5a_filtered']}) | "
                    f"美股映射V3(open={m4['gate_open']},过线{m4['n_bare_passed']},补位)。"
                )
                if s5a_kicked_passed:
                    k_str = "、".join(f"{x['strategy_cn']}#{x['orig_rank']} {x['code']}{x['name']}({x['score']}分)" for x in s5a_kicked_passed[:6])
                    parts.append(f"【s5a_strict 死猫跳避雷剔除】{k_str}（已自动顺延下一名）。")
                for ps_it in pending_sells:
                    parts.append(f"【硬风控撤离预警 HARD_RISK_ALERT】{ps_it['ticker']} {ps_it['name']}（{ps_it['strategy_cn']}，原因 {ps_it['reason']}，当前 {ps_it['cur_ret_pct']:+.2f}%），建议明日 09:25 撤离。")
                for py in pending_yields:
                    b1 = py["candidates"][0]
                    zt = f" [ZSXQ+:{'+'.join(b1['zsxq_tags'])}]" if b1.get("zsxq_tags") else ""
                    parts.append(
                        f"【100%单仓 R2 主战让位 YIELD_SWITCH】卖出美股映射 V3 {py['old_ticker']} {py['old_name']}（当前 {py['old_cur_ret_pct']:+.2f}%）"
                        f"并同步买入 {py['win_strategy_cn']} #1 {b1['ticker']} {b1['name']}（{b1['score']} 分/超额 +{b1['excess']} 分，收 {b1['close_raw']:.2f} 元，红线 +{b1['ban_cap_pct']}%/{b1['ban_px']:.2f} 元）{zt}。"
                    )
                for pu in pending_upgrades:
                    b1 = pu["candidates"][0]
                    zt = f" [ZSXQ+:{'+'.join(b1['zsxq_tags'])}]" if b1.get("zsxq_tags") else ""
                    parts.append(f"【100%单仓 政策 V3 高分换股（限 1 次）】原 {pu['old_ticker']} {pu['old_name']}（原分 {pu['old_entry_score']}，当前 {pu['old_cur_ret_pct']:+.2f}%）至 新第 1 名 {b1['ticker']} {b1['name']}（{b1['score']} 分高出 +{int(b1['score'])-pu['old_entry_score']} 分，收 {b1['close_raw']:.2f} 元，红线 +{b1['ban_cap_pct']}%/{b1['ban_px']:.2f} 元）{zt}。")
                for adv in hold_advisories:
                    if not pending_sells and not pending_yields:
                        zt = f" [ZSXQ+:{'+'.join(adv['zsxq_tags'])}]" if adv.get("zsxq_tags") else ""
                        parts.append(
                            f"【持仓节奏提示 HOLD_ADVISORY】{adv['ticker']} {adv['name']}（{adv['strategy_cn']}）第 {adv['hold_days']} 天，"
                            f"收 {adv['close_raw']:.2f} 元（浮盈 {adv['cur_ret_pct']:+.2f}%，最高 {adv['peak_h_pct']:+.2f}%，最大浮亏 {adv['max_loss_pct']:+.2f}%），"
                            f"{adv['advisory_text']}{zt}。"
                        )
                if s1_act.startswith("BUY_"):
                    b1 = next(x for x in pending_buys if x["rank"] == 1)
                    zt = f" [ZSXQ+:{'+'.join(b1['zsxq_tags'])}]" if b1.get("zsxq_tags") else ""
                    tag_role = "补位" if s1_act == "BUY_S4" else "优先顺位"
                    parts.append(f"【100%单仓 {tag_role} 明日 09:25 拟买】{b1['strategy_cn']} #1 {b1['ticker']} {b1['name']}（{b1['score']} 分/超额 +{b1['excess']} 分，收 {b1['close_raw']:.2f} 元，红线 +{b1['ban_cap_pct']}%/{b1['ban_px']:.2f} 元）{zt}。")
                if zsxq_res.get("status") == "OK":
                    hits_z = zsxq_res.get("hits") or []
                    z_desc = "、".join(f"{h['name']}({'/'.join(h['tags'])})" for h in hits_z[:5]) if hits_z else "无涨价/断供命中"
                    parts.append(f"【ZSXQ+ 影子(0权重)】第1页{zsxq_res.get('topic_count', 0)}条：{z_desc}。")
                if crit_errs:
                    parts.append(f"数据源异常：{','.join(crit_errs)}。")
                parts.append(f"【合并总决】{arb_cn}")
                _push_feishu_and_inbox(" ".join(parts))
                done_flag.write_text(json.dumps({"as_of": as_of, "sig_hash": sig_hash, "sig": sig_obj, "notified": True, "morning_refresh": is_morning_refresh, "updated_at": now_cst.isoformat()}, ensure_ascii=False), encoding="utf-8")

    adv_str = ""
    if hold_advisories:
        a0 = hold_advisories[0]
        adv_str = f" | hold={a0['ticker']} d{a0['hold_days']} {a0['cur_ret_pct']:+.2f}%(peak={a0['peak_h_pct']:+.2f}%,loss={a0['max_loss_pct']:+.2f}%)"
    print(
        f"[V3.3 EOD] as_of={as_of} | rss={rss_val}MB | slot1(100%)={s1_act} | "
        f"S1={len(s1_pass)}/{m1['n_eligible']}(open={m1['gate_open']},k={m1['n_s5a_filtered']}) | "
        f"S2={len(s2_pass)}/{m2['n_bare_passed']}(open={m2['gate_open']},k={m2['n_s5a_filtered']}) | "
        f"S3={len(s3_pass)}/{m3['n_bare_passed']}(open={m3['gate_open']},k={m3['n_s5a_filtered']}) | "
        f"S4={len(s4_pass)}/{m4['n_eligible']}(open={m4['gate_open']}) | "
        f"s5a_pool={len(s5a_pool_hits)} | zsxq={zsxq_res.get('status')}(hits={zsxq_res.get('hit_count', 0)}){adv_str}"
    )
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
    tier_map = {"S1": "CORE", "S3": "CORE", "S2": "NORMAL", "S4": "FILLER"}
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
    buy_src = pending_buys or pending_upgrades or pending_yields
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
    must_sell = bool(pending_sells) or (str(slot1_action).upper().startswith("SELL"))

    if active_hold:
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
    ap.add_argument("--entry-score", type=int, default=None)
    ap.add_argument("--switch-count", type=int, default=0)
    ap.add_argument("--record-sell", nargs="+", metavar="ARG")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    if args.record_manual_exit:
        cmd_record_manual_exit(args)
    elif args.record_manual_entry:
        cmd_record_manual_entry(args)
    elif args.record_buy:
        cmd_record_buy(args)
    elif args.record_sell:
        cmd_record_sell(args)
    elif args.status:
        cmd_status(args)
    elif args.eod or args.morning_refresh or args.check_zsxq_shadow or args.as_of is not None:
        run_eod(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
