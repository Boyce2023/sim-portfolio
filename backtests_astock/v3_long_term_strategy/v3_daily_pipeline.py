#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""V3.0 Long-Term Strategy Daily EOD Operations Pipeline & Live Ledger."""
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
import sqlite3
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import v3_data_feed as vdf  # noqa: E402

TZ_CST = ZoneInfo("Asia/Shanghai")
STATE_PATH = THIS_DIR / "v3_live_state.json"
REPORT_JSON = THIS_DIR / "latest_eod_report.json"
CAND_CSV = THIS_DIR / "latest_eod_candidates.csv"
FS_REPLY = Path("/Users/huaichuaibeimeng/.claude/session-remote/fs-reply.sh")
INBOX_PATH = Path("/Users/huaichuaibeimeng/.claude/session-inbox/astock2.jsonl")
LOG_DIR = Path("/Users/huaichuaibeimeng/.claude/nexus/logs")

THRS = {"S1": 133, "S2": 91, "S3": 118}
STRAT_CN = {"S1": "政策 V3", "S2": "轮动 V3", "S3": "主升浪 V3"}
SLOT_ALLOWED = {"slot1": ("S1", "S2"), "slot2": ("S3",)}


def _default_state() -> dict:
    return {
        "schema_version": "v3_live_state_v1",
        "updated_at": datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S CST"),
        "slot1": {
            "name": "政策 V3 + 轮动 V3",
            "capital_pct": 50,
            "position": None,
            "last_exit_date": None,
            "last_s1_signal_date": None,
        },
        "slot2": {
            "name": "主升浪 V3",
            "capital_pct": 50,
            "position": None,
            "last_exit_date": None,
        },
        "history": [],
    }


def load_state(path: Path = STATE_PATH) -> dict:
    if not path.exists():
        st = _default_state()
        save_state(st, path)
        return st
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(state: dict, path: Path = STATE_PATH) -> None:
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


def cmd_record_buy(args) -> None:
    st = load_state(Path(args.state))
    slot, strat, raw_code, px_s, dt_s = args.record_buy
    slot, strat = slot.lower(), strat.upper()
    assert slot in SLOT_ALLOWED, f"Invalid slot: {slot}"
    assert strat in SLOT_ALLOWED[slot], f"{strat} not allowed in {slot} ({SLOT_ALLOWED[slot]})"
    if st[slot]["position"] is not None and not args.force:
        raise RuntimeError(f"{slot} already holds {st[slot]['position']['ticker']}; use --record-sell first or --force")
    c6, tk = _norm_code_ticker(raw_code)
    px = float(px_s)
    dt = datetime.strptime(dt_s, "%Y-%m-%d").strftime("%Y-%m-%d")
    nm = _lookup_name_static(c6, dt)
    ent_sc = int(args.entry_score) if getattr(args, "entry_score", None) is not None else 0
    if ent_sc <= 0 and CAND_CSV.exists():
        try:
            _cdf = pd.read_csv(CAND_CSV)
            _hit = _cdf[(_cdf["strategy"] == strat) & (_cdf["code"].astype(str).str.zfill(6) == c6)]
            if len(_hit):
                ent_sc = int(_hit.iloc[0]["score"])
        except Exception:
            pass
    pos = {
        "strat": strat, "strategy_cn": STRAT_CN[strat], "code": c6, "ticker": tk, "name": nm,
        "entry_px": round(px, 4), "entry_date": dt, "signal_date": args.signal_date or dt,
        "entry_score": ent_sc, "switch_count": int(getattr(args, "switch_count", 0) or 0),
        "peak_c": round(px, 4), "peak_h_pct": 0.0, "recl": False, "last_eval_date": dt, "cur_ret_pct": 0.0,
    }
    st[slot]["position"] = pos
    if strat == "S1":
        st["slot1"]["last_s1_signal_date"] = pos["signal_date"]
    save_state(st, Path(args.state))
    print(f"[RECORD-BUY OK] {slot} | {STRAT_CN[strat]} | {tk} {nm} | px={px:.2f} | date={dt}")


def cmd_record_sell(args) -> None:
    st = load_state(Path(args.state))
    vals = args.record_sell
    slot, px_s, dt_s = vals[0].lower(), vals[1], vals[2]
    reason = vals[3] if len(vals) >= 4 else "MANUAL_EXIT"
    assert slot in SLOT_ALLOWED, f"Invalid slot: {slot}"
    pos = st[slot].get("position")
    if pos is None:
        raise RuntimeError(f"{slot} has no open position to sell")
    ex_px = float(px_s)
    ex_dt = datetime.strptime(dt_s, "%Y-%m-%d").strftime("%Y-%m-%d")
    ret_pct = round((ex_px / max(float(pos["entry_px"]), 1e-6) - 1.0) * 100.0, 2)
    rec = {**pos, "slot": slot, "exit_px": round(ex_px, 4), "exit_date": ex_dt, "exit_reason": reason, "ret_pct": ret_pct}
    st["history"].append(rec)
    st[slot]["position"] = None
    st[slot]["last_exit_date"] = ex_dt
    save_state(st, Path(args.state))
    print(f"[RECORD-SELL OK] {slot} | {pos['ticker']} {pos['name']} | ex={ex_px:.2f} | ret={ret_pct:+.2f}% | reason={reason}")


def cmd_status(args) -> None:
    st = load_state(Path(args.state))
    print(f"V3.0 Live State (updated={st['updated_at']}):")
    for sk in ("slot1", "slot2"):
        sl = st[sk]
        p = sl["position"]
        if p is None:
            print(f"  {sk} ({sl['name']}, {sl['capital_pct']}%): CASH | last_exit={sl.get('last_exit_date')} | last_s1={sl.get('last_s1_signal_date', '-')}")
        else:
            print(f"  {sk} ({sl['name']}, {sl['capital_pct']}%): HOLD {p['ticker']} {p['name']} ({p['strategy_cn']}) entry={p['entry_px']:.2f}@{p['entry_date']} sc={p.get('entry_score', 0)} sw={p.get('switch_count', 0)} peak={p['peak_c']:.2f} cur_ret={p.get('cur_ret_pct', 0):+.2f}%")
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


def score_s1_v3(env: dict, t: int) -> tuple[dict, list[dict]]:
    m = env["macro"]
    ds = str(env["dates"][t])
    gate_open = bool(m["sched_valve"][t] != 0 and m["w1_exempt"][t] > 0)
    r1 = env["r1"][t].astype(np.float64)
    st, dl, amt20, rcl, fmv = env["is_st"][t], env["dl"][t], env["amt20_yi"][t].astype(np.float64), env["close_raw"][t].astype(np.float64), env["fmv"][t].astype(np.float64)
    trap150 = env["zt_150yi_trap_5d"][t]
    elig = (~st) & (dl >= 120) & (amt20 >= 2.0) & (rcl >= 1.2) & np.isfinite(r1) & (r1 >= 0.04) & (trap150 == 0)
    cjs = np.array([int(j) for j in np.flatnonzero(elig) if not _s1_gov_blocked(env, t, int(j), 20)], dtype=np.int32)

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

    raw_cands = []
    for j in cjs.tolist():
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

        tot = 50 + r1_us + r2_lc + r3_in + r4_pol + r5_pos + r6_ig + r7_bt + r8_sc + r9_cap + r10_pen
        us_v = float(us_scis[j]) if np.isfinite(us_scis[j]) else -9.0
        il3_v = float(inst_l3[j]) if np.isfinite(inst_l3[j]) else -9.0
        tie_k = (int(tot), int(r1_us + r2_lc + r3_in), round(us_v + 0.1 * il3_v, 6), round(float(amt20[j]), 4), -j)
        bd = {"R1_us": r1_us, "R2_wash": r2_lc, "R3_lead3": r3_in, "R4_pol": r4_pol, "R5_pos": r5_pos, "R6_20cm": r6_ig, "R7_bt": r7_bt, "R8_dual": r8_sc, "R9_cap": r9_cap, "R10_pen": r10_pen}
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


def evaluate_held_exits(env: dict, t: int, state: dict) -> list[dict]:
    """Evaluate exact 5 exit rules on held slot positions strictly through day t."""
    dates = env["dates"]
    t2j = {str(tk): j for j, tk in enumerate(env["tickers"])}
    pending_sells = []
    for sk in ("slot1", "slot2"):
        pos = state[sk].get("position")
        if pos is None:
            continue
        tk, strat = str(pos["ticker"]), str(pos["strat"])
        j = t2j.get(tk, -1)
        if j < 0:
            continue
        ent_dt = str(pos["entry_date"])
        sig_dt = str(pos.get("signal_date") or ent_dt)
        ent_ti = int(np.searchsorted(dates, ent_dt, side="left"))
        sig_ti = max(0, min(t, int(np.searchsorted(dates, sig_dt, side="left"))))
        if ent_ti > t:
            continue
        px_in_raw = float(pos["entry_px"])
        # Recompute forward-adjusted entry & path stats over [ent_ti..t]
        q_ent = float(env["close_raw"][ent_ti, j] / env["ac_ff"][ent_ti, j]) if (np.isfinite(env["close_raw"][ent_ti, j]) and np.isfinite(env["ac_ff"][ent_ti, j]) and env["ac_ff"][ent_ti, j] > 0) else 1.0
        px_in_adj = px_in_raw / max(q_ent, 1e-6)
        ac_seg = env["ac_ff"][ent_ti : t + 1, j]
        ah_seg = env["adj_high"][ent_ti : t + 1, j]
        ht_seg = env["ht"][ent_ti : t + 1, j]
        cur_ac = float(ac_seg[ht_seg][-1]) if np.any(ht_seg & np.isfinite(ac_seg)) else px_in_adj
        peak_c = max(px_in_adj, float(np.nanmax(ac_seg[ht_seg]))) if np.any(ht_seg & np.isfinite(ac_seg)) else px_in_adj
        peak_h_px = max(px_in_adj, float(np.nanmax(np.where(ht_seg & np.isfinite(ah_seg), ah_seg, ac_seg)))) if np.any(ht_seg) else px_in_adj
        cur_ret = cur_ac / px_in_adj - 1.0
        peak_gc = peak_c / px_in_adj - 1.0
        peak_h = peak_h_px / px_in_adj - 1.0
        ent_b = bool(np.isfinite(env["ma20"][sig_ti, j]) and env["ac_ff"][sig_ti, j] < env["ma20"][sig_ti, j])
        recl = (not ent_b) or bool(np.any(np.isfinite(env["ma20"][ent_ti : t + 1, j]) & (ac_seg >= env["ma20"][ent_ti : t + 1, j])))

        pos["peak_c"] = round(peak_c * q_ent, 4)
        pos["peak_h_pct"] = round(peak_h * 100.0, 2)
        pos["cur_ret_pct"] = round(cur_ret * 100.0, 2)
        pos["recl"] = recl
        pos["last_eval_date"] = str(dates[t])

        hd, held = t - ent_ti, t - ent_ti + 1
        ht_t = bool(env["ht"][t, j])
        m_v, sl_v = float(env["ma20"][t, j]), float(env["ma20_sl5"][t, j])
        k2_id = int(env["sw2"][t, j])
        rl_v = float(env["k_ret_pct"][t, k2_id]) if (0 <= k2_id < len(env["sw2_names"]) and np.isfinite(env["k_ret_pct"][t, k2_id])) else 0.0
        rp_t1 = float(env["k_ret_pct_t1"][t, k2_id]) if (0 <= k2_id < len(env["sw2_names"]) and np.isfinite(env["k_ret_pct_t1"][t, k2_id])) else 0.0
        xq_sg, xq_5 = float(env["xq_surge_5v60"][t, j]), float(env["xq_cnt_5d"][t, j])
        am_v, up1_v, r1_v, r20_v = float(env["amtr20"][t, j]), float(env["upsh1"][t, j]), float(env["r1"][t, j]), float(env["r20"][t, j])

        trig, rsn = False, ""
        if strat == "S1":
            clx_s1 = (
                (xq_sg >= 2.5 and xq_5 >= 3)
                or (rp_t1 >= 0.85 and np.isfinite(r1_v) and r1_v < 0.0)
                or (float(env["gb_surge_1v60"][t, j]) >= 6.0 and float(env["gb_euph_ratio_5d"][t, j]) >= 0.45 and np.isfinite(r1_v) and r1_v <= -0.02)
                or (np.isfinite(env["amt_spk"][t, j]) and env["amt_spk"][t, j] >= 2.5 and np.isfinite(env["ush_s1"][t, j]) and env["ush_s1"][t, j] >= 0.04 and np.isfinite(r1_v) and r1_v < 0.0)
            )
            if _s1_gov_blocked(env, t, j, 0):
                trig, rsn = True, "NOFIN_GOV_EXIT"
            elif hd >= 3 and peak_gc >= 0.20 and clx_s1:
                trig, rsn = True, "EXIT_CLIMAX_CIRCUIT"
            elif hd + 1 >= 20:
                trig, rsn = True, "EXIT_PRY_20D_WIN"
        elif strat == "S2":
            if bool(env["gov_nofin"][t, j]):
                trig, rsn = True, "EXIT_GOV_VETO"
            elif peak_gc >= 0.17 and cur_ret <= 0.005:
                trig, rsn = True, "EXIT_PROFIT_BREAKEVEN"
            elif peak_gc >= 0.30 and ((rl_v >= 0.85 and xq_sg >= 2.5) or (np.isfinite(r20_v) and r20_v >= 0.35 and np.isfinite(am_v) and am_v >= 2.2 and np.isfinite(up1_v) and up1_v >= 0.35 and np.isfinite(r1_v) and r1_v < 0)):
                trig, rsn = True, "EXIT_CLIMAX_CROWD"
            elif held >= 5 and recl and np.isfinite(m_v) and cur_ac < m_v and np.isfinite(sl_v) and sl_v < 0.0:
                trig, rsn = True, "EXIT_MA20_SLOPE_NEG"
            elif (not recl) and held >= 15 and np.isfinite(m_v) and cur_ac < m_v:
                trig, rsn = True, "EXIT_SCENB_NO_RECLAIM"
            elif held >= 60:
                trig, rsn = True, "EXIT_MAX_60D"
        elif strat == "S3" and hd >= 1:
            if bool(env["gov_nofin"][t, j]):
                trig, rsn = True, "NOFIN_GOV_EXIT"
            elif ht_t:
                if not bool(env["macro"]["g1b"][t]):
                    trig, rsn = True, "BEAR_GATE_OFF"
                elif hd >= 1 and peak_h >= 0.15 and cur_ret <= 0.0:
                    trig, rsn = True, "BREAKEVEN_GUARD"
                elif hd >= 5 and np.isfinite(m_v) and np.isfinite(sl_v) and cur_ac < m_v and sl_v < 0.0:
                    trig, rsn = True, "MA20_SLOPE_NEG"
                elif peak_gc >= 0.40 and hd >= 5 and ((rl_v >= 0.85 and xq_sg >= 2.5 and xq_5 >= 3.0) or (np.isfinite(am_v) and am_v >= 2.5 and np.isfinite(up1_v) and up1_v >= 0.40 and np.isfinite(r1_v) and r1_v < 0.0)):
                    trig, rsn = True, "CLIMAX_CIRCUIT"
                elif hd >= 150:
                    trig, rsn = True, "MAX_HOLD_150"
        if trig:
            pending_sells.append({"slot": sk, "strat": strat, "strategy_cn": STRAT_CN[strat], "ticker": tk, "code": str(pos["code"]), "name": str(pos["name"]), "entry_px": px_in_raw, "close_raw": round(float(env["close_raw"][t, j]), 2), "cur_ret_pct": pos["cur_ret_pct"], "hold_days": int(hd), "reason": rsn})
    return pending_sells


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


def _compute_sig(as_of: str, s1_act: str, s2_act: str, pending_sells: list[dict], pending_buys: list[dict], pending_upgrades: list[dict], crit_errs: list[str]) -> tuple[str, dict]:
    sig_obj = {
        "as_of_date": as_of,
        "slot1_action": s1_act,
        "slot2_action": s2_act,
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
        "critical_feed_errors": sorted(crit_errs),
    }
    sig_hash = hashlib.sha256(json.dumps(sig_obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return sig_hash, sig_obj


def run_eod(args) -> dict:
    now_cst = datetime.now(TZ_CST)
    today_cst = now_cst.strftime("%Y-%m-%d")
    is_morning_refresh = bool(getattr(args, "morning_refresh", False)) or (
        args.as_of is None and (now_cst.hour < 9 or (now_cst.hour == 9 and now_cst.minute <= 20))
    )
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

    pending_sells = evaluate_held_exits(env, t, state)
    m1, c1 = score_s1_v3(env, t)
    m2, c2 = score_s2_rot1(env, t)
    m3, c3 = score_s3_c(env, t)

    top_c6 = sorted({r["code"] for r in (c1[:10] + c2[:10] + c3[:10])})
    notices_map = _query_notices_7d(top_c6, as_of, max_ts=(notice_cutoff_ts if (notice_cutoff_ts and as_of < today_cst) else None))
    for row in (c1[:10] + c2[:10] + c3[:10]):
        row["notices_7d"] = notices_map.get(row["code"], [])

    # Slot 1 arbitration (S1 vs S2 via A3b, tie S1 > S2)
    s1_pass = [r for r in c1 if r["passed"]]
    s2_pass = [r for r in c2 if r["passed"]]
    s3_pass = [r for r in c3 if r["passed"]]

    s1_cd_gap = _trading_day_gap(dates, state["slot1"].get("last_s1_signal_date"), t)
    s1_cd_ok = s1_cd_gap >= 8
    sl1_exit_gap = _trading_day_gap(dates, state["slot1"].get("last_exit_date"), t + 1)
    sl2_exit_gap = _trading_day_gap(dates, state["slot2"].get("last_exit_date"), t + 1)

    pending_buys: list[dict] = []
    pending_upgrades: list[dict] = []
    if state["slot1"]["position"] is not None:
        s1_act = "SELL_PENDING" if any(x["slot"] == "slot1" for x in pending_sells) else "HOLD"
        p1_h = state["slot1"]["position"]
        if s1_act == "HOLD" and p1_h.get("strat") == "S1":
            sw_cnt = int(p1_h.get("switch_count", 0))
            ent_sc = int(p1_h.get("entry_score") or 0)
            sig_gap = _trading_day_gap(dates, p1_h.get("signal_date"), t)
            if sw_cnt < 1 and ent_sc > 0 and 1 <= sig_gap <= 8 and m1["gate_open"] and s1_pass:
                better = [r for r in s1_pass if int(r["score"]) > ent_sc and str(r["ticker"]) != str(p1_h["ticker"])]
                if better:
                    t2j_u = {str(tk): j for j, tk in enumerate(env["tickers"])}
                    j_old = t2j_u.get(str(p1_h["ticker"]), -1)
                    old_cl = round(float(env["close_raw"][t, j_old]), 2) if j_old >= 0 and np.isfinite(env["close_raw"][t, j_old]) else float(p1_h["entry_px"])
                    s1_act = "UPGRADE_SWITCH_S1"
                    pending_upgrades.append({
                        "slot": "slot1", "strat": "S1", "strategy_cn": STRAT_CN["S1"],
                        "old_ticker": str(p1_h["ticker"]), "old_code": str(p1_h["code"]), "old_name": str(p1_h["name"]),
                        "old_entry_score": ent_sc, "old_entry_px": float(p1_h["entry_px"]),
                        "old_close_raw": old_cl, "old_cur_ret_pct": float(p1_h.get("cur_ret_pct", 0.0)),
                        "days_since_sig": int(sig_gap),
                        "candidates": [{"slot": "slot1", "strat": "S1", "strategy_cn": STRAT_CN["S1"], **r} for r in better],
                    })
    elif sl1_exit_gap < 1:
        s1_act = "COOLDOWN_1D"
    else:
        elig_picks = {}
        if m1["gate_open"] and s1_cd_ok and s1_pass:
            elig_picks["S1"] = s1_pass
        if m2["gate_open"] and s2_pass:
            elig_picks["S2"] = s2_pass
        if not elig_picks:
            s1_act = "CASH"
        else:
            win_st = max(elig_picks.keys(), key=lambda st: (elig_picks[st][0]["excess"], 1 if st == "S1" else 0))
            s1_act = f"BUY_{win_st}"
            for r in elig_picks[win_st]:
                pending_buys.append({"slot": "slot1", "strat": win_st, "strategy_cn": STRAT_CN[win_st], **r})

    if state["slot2"]["position"] is not None:
        s2_act = "SELL_PENDING" if any(x["slot"] == "slot2" for x in pending_sells) else "HOLD"
    elif sl2_exit_gap < 1:
        s2_act = "COOLDOWN_1D"
    elif m3["gate_open"] and s3_pass:
        s2_act = "BUY_S3"
        for r in s3_pass:
            pending_buys.append({"slot": "slot2", "strat": "S3", "strategy_cn": STRAT_CN["S3"], **r})
    else:
        s2_act = "CASH"

    rss_val = vdf.rss_mb()
    assert rss_val < 1800.0, f"Peak RSS exceeded 1.8 GB: {rss_val}"
    crit_errs = [k for k, v in feed_status.items() if v.get("critical")]
    sig_hash, sig_obj = _compute_sig(as_of, s1_act, s2_act, pending_sells, pending_buys, pending_upgrades, crit_errs)
    report = {
        "as_of_date": as_of,
        "generated_at": datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S CST"),
        "morning_refresh": is_morning_refresh,
        "notify_sig_hash": sig_hash,
        "rss_mb": rss_val,
        "feed_status": feed_status,
        "critical_feed_errors": crit_errs,
        "macro_gates": {"S1": m1, "S2": m2, "S3": m3},
        "slot1_state": state["slot1"],
        "slot2_state": state["slot2"],
        "slot1_action": s1_act,
        "slot2_action": s2_act,
        "pending_buys": pending_buys,
        "pending_sells": pending_sells,
        "pending_upgrades": pending_upgrades,
        "top_candidates": {"S1": c1[:10], "S2": c2[:10], "S3": c3[:10]},
    }

    csv_rows = []
    for st_k, c_list in (("S1", c1), ("S2", c2), ("S3", c3)):
        keep_n = max(5, sum(1 for x in c_list if x["passed"]))
        for r in c_list[:keep_n]:
            csv_rows.append({"strategy": st_k, "strategy_cn": STRAT_CN[st_k], **{k: v for k, v in r.items() if k not in ("breakdown", "notices_7d")}})

    if not args.dry_run:
        REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        pd.DataFrame(csv_rows).to_csv(CAND_CSV, index=False, encoding="utf-8-sig")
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
            has_action = bool(pending_buys or pending_sells or pending_upgrades or crit_errs)
            if not has_action:
                if prev_notified and prev_hash and prev_hash != sig_hash:
                    _push_feishu_and_inbox(f"V3.0 长线早盘复扫变更（{as_of.replace('-', '/')}）：隔夜公告或美股更新后原拟操作已取消，当前维持持仓/空仓，零新下单。")
                else:
                    print(f"[EOD] Quiet day for {as_of} (sig={sig_hash}), silent zero-push.")
                done_flag.write_text(json.dumps({"as_of": as_of, "sig_hash": sig_hash, "sig": sig_obj, "notified": False, "morning_refresh": is_morning_refresh, "updated_at": now_cst.isoformat()}, ensure_ascii=False), encoding="utf-8")
            elif (not args.force) and done_flag.exists() and prev_notified and (prev_hash == sig_hash):
                print(f"[EOD] Already notified with identical signature for {as_of} ({sig_hash}), skip duplicate push.")
            else:
                hdr = f"V3.0 长线早盘复扫更新（{as_of.replace('-', '/')}）：" if (is_morning_refresh and prev_notified) else f"V3.0 长线收盘提醒（{as_of.replace('-', '/')}）："
                parts = [hdr]
                for ps_it in pending_sells:
                    parts.append(f"【{ps_it['slot']} 明日 09:25 卖出】{ps_it['ticker']} {ps_it['name']}（{ps_it['strategy_cn']}，原因 {ps_it['reason']}，当前 {ps_it['cur_ret_pct']:+.2f}%）。")
                for pu in pending_upgrades:
                    b1 = pu["candidates"][0]
                    parts.append(f"【{pu['slot']} 政策 V3 高分换股提醒（限 1 次）】原持仓 {pu['old_ticker']} {pu['old_name']}（原分 {pu['old_entry_score']}，当前 {pu['old_cur_ret_pct']:+.2f}%）-> 新第 1 名 {b1['ticker']} {b1['name']}（{b1['score']} 分高出 +{int(b1['score'])-pu['old_entry_score']} 分，收 {b1['close_raw']:.2f} 元，红线 +{b1['ban_cap_pct']}%/{b1['ban_px']:.2f} 元），明日 09:25 核验开盘后拍板。")
                for sk_i, act_i in (("slot1", s1_act), ("slot2", s2_act)):
                    if act_i.startswith("BUY_"):
                        b1 = next(x for x in pending_buys if x["slot"] == sk_i and x["rank"] == 1)
                        parts.append(f"【{sk_i} 明日 09:25 拟买】{b1['strategy_cn']} #1 {b1['ticker']} {b1['name']}（{b1['score']} 分过线 {b1['thr']}，收 {b1['close_raw']:.2f} 元，高开红线 +{b1['ban_cap_pct']}%/{b1['ban_px']:.2f} 元）。")
                if crit_errs:
                    parts.append(f"数据源异常：{','.join(crit_errs)}。")
                _push_feishu_and_inbox(" ".join(parts))
                done_flag.write_text(json.dumps({"as_of": as_of, "sig_hash": sig_hash, "sig": sig_obj, "notified": True, "morning_refresh": is_morning_refresh, "updated_at": now_cst.isoformat()}, ensure_ascii=False), encoding="utf-8")

    print(f"[V3 EOD] as_of={as_of} | rss={rss_val}MB | slot1={s1_act} | slot2={s2_act} | S1={m1['n_passed']}/{m1['n_eligible']}(open={m1['gate_open']}) | S2={m2['n_bare_passed']}(open={m2['gate_open']}) | S3={m3['n_bare_passed']}(open={m3['gate_open']})")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eod", action="store_true")
    ap.add_argument("--as-of", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--morning-refresh", action="store_true")
    ap.add_argument("--notify", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--state", default=str(STATE_PATH))
    ap.add_argument("--record-buy", nargs=5, metavar=("SLOT", "STRAT", "CODE", "PX", "DATE"))
    ap.add_argument("--signal-date", default=None)
    ap.add_argument("--entry-score", type=int, default=None)
    ap.add_argument("--switch-count", type=int, default=0)
    ap.add_argument("--record-sell", nargs="+", metavar="ARG")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    if args.record_buy:
        cmd_record_buy(args)
    elif args.record_sell:
        cmd_record_sell(args)
    elif args.status:
        cmd_status(args)
    elif args.eod:
        run_eod(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
