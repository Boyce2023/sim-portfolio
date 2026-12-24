#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""pull_tomorrow_all_candidates.py — S6.2 明日全量理论过线标的标准化一键拉取引擎。

触发词（Buwen）：「明天早上拉一下票」「明天早上拉一下票，全量的」「拉一下明天的票」。
铁律：
  1. 严格零 yfinance（D12），纯只读不改实盘快照/仓位/信号 JSON；
  2. 强校 sig_date == SFC 最新收盘日，且校验 5 份盘前缓存全部对齐 sig_date（滞后直接标 STALE 告警绝不混报昨日旧表）；
  3. 对 20cm 让路三腿执行 [-10.0%, +6.0%] 0.2% 步长精确数学扫参，不漏算动态竞价加分；
  4. 覆盖 S6.2 主仓 13+1 席全顺位（含 P0.1 独立五板、P0.2 独立卡异动、P15.0 尾盘独立四板、P15.5 astock2 科技前2提拔）+ L3 副仓 + L4 观察池 + 在持卖单守卫；
  5. 正文纯涨幅 % 与分数，严禁输出裸股价（元）。
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import cn_trading_calendar as cn_cal  # noqa: E402
import fast_20cm_ranglu_today as r20  # noqa: E402
import run_s44_morning_pipeline as pipe_mod  # noqa: E402
import s44_rules_engine as eng  # noqa: E402
from astock_mac import astock2_resonance as a2r  # noqa: E402

SIM_DIR = eng.SIM_DIR
DATA_DIR = SIM_DIR / "data"
BRIDGE_DIR = SIM_DIR / "qmt" / "qmt_bridge"


def _resolve_target_dates(sig_arg: str = "", buy_arg: str = "") -> tuple[str, str, str]:
    cal = eng.get_sfc_calendar()
    latest_sfc = str(cal[-1])[:10]
    sd = sig_arg.strip()[:10] if sig_arg.strip() else latest_sfc
    bd = buy_arg.strip()[:10] if buy_arg.strip() else cn_cal.next_cn_trading_day(sd)
    return sd, bd, latest_sfc


def _audit_caches(sig_date: str) -> dict[str, Any]:
    specs = [
        ("1to2", DATA_DIR / "1to2_premarket_cache.json", ("d1_date", "sig_date")),
        ("2to3", DATA_DIR / "2to3_premarket_cache.json", ("sig_date", "data_as_of_date")),
        ("3to4", DATA_DIR / "3to4_premarket_cache.json", ("d3_date", "sig_date", "data_as_of_date")),
        ("4to5", DATA_DIR / "4to5_premarket_cache.json", ("sig_date", "data_as_of_date")),
        ("high", DATA_DIR / "high_dragon_premarket_cache.json", ("as_of_d1", "sig_date")),
    ]
    dates: dict[str, str] = {}
    stale: list[str] = []
    for k, p, fields in specs:
        if not p.exists():
            dates[k] = "MISSING"
            stale.append(f"{k}=MISSING")
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        dt = ""
        for f in fields:
            v = str(d.get(f) or "")[:10]
            if len(v) == 10 and v[4] == "-":
                dt = v
                break
        dates[k] = dt or "UNKNOWN"
        if dates[k] != sig_date:
            stale.append(f"{k}={dates[k]}")
    return {"ok": len(stale) == 0, "dates": dates, "stale": stale}


def _load_subsector_kb() -> dict[str, dict[str, Any]]:
    p = DATA_DIR / "stock_subsector_kb.json"
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("stocks"), dict):
        return raw["stocks"]
    return raw if isinstance(raw, dict) else {}


def _sweep_20cm_open_ranges(buy_date: str) -> dict[str, dict[str, dict[str, Any]]]:
    """Sweep open_ret in [-10.0%, +6.0%] step 0.2% across L4/L2/L1 to find exact pass windows."""
    ctx = r20._load_ranglu_context(asof_date=buy_date, premarket=False, mock_open={})
    q_map = ctx.get("q_map") or {}
    if not q_map:
        return {"s_20cm_l4_v11": {}, "s_20cm_l2_inst": {}, "s_20cm_l1_lowopen": {}}
    out_map: dict[str, dict[str, dict[str, Any]]] = {
        "s_20cm_l4_v11": {},
        "s_20cm_l2_inst": {},
        "s_20cm_l1_lowopen": {},
    }
    fns = [
        ("s_20cm_l4_v11", r20.score_l4_v11),
        ("s_20cm_l2_inst", r20.score_l2_inst),
        ("s_20cm_l1_lowopen", r20.score_l1_lowopen),
    ]
    for step in range(-50, 31):  # -10.0% to +6.0% step 0.2%
        op = round(step * 0.002, 4)
        for q in q_map.values():
            pre = float(q.get("pre") or 10.0)
            q["opct"] = op
            q["open"] = round(pre * (1.0 + op), 2)
            q["raw_open"] = q["open"]
            q["is_yizi"] = False
            q["q_dt"] = "MOCK_LIVE"
            q["q_hhmm"] = "0925"
        for sid, fn in fns:
            res = fn(ctx)
            thr = float(res.get("thr") or 70.0)
            for row in res.get("candidates") or []:
                c6 = str(row.get("code") or row.get("c6") or row.get("code6") or "").zfill(6)
                if not c6 or c6 == "000000":
                    continue
                sc = float(row.get("score_uni") if row.get("score_uni") is not None else (row.get("score") or 0.0))
                row_thr = float(row.get("thr_uni") or thr)
                passed = bool(row.get("passed"))
                entry = out_map[sid].setdefault(
                    c6,
                    {
                        "code6": c6,
                        "name": str(row.get("name") or c6),
                        "sw2": str(row.get("sw2") or ""),
                        "thr": row_thr,
                        "pass_ops": [],
                        "max_score": -999.0,
                        "best_op_pct": None,
                        "veto_at_best": [],
                        "margin_elig": row.get("margin_elig"),
                    },
                )
                if sc > entry["max_score"]:
                    entry["max_score"] = round(sc, 2)
                    entry["best_op_pct"] = round(op * 100.0, 1)
                    entry["veto_at_best"] = [
                        v for v in (row.get("veto_reasons") or []) if "盘前模式" not in str(v) and "不在[" not in str(v)
                    ]
                if passed:
                    entry["pass_ops"].append(round(op * 100.0, 1))
    for sid in out_map:
        for entry in out_map[sid].values():
            ops = entry["pass_ops"]
            entry["can_pass"] = len(ops) > 0
            entry["pass_min_pct"] = min(ops) if ops else None
            entry["pass_max_pct"] = max(ops) if ops else None
    return out_map


def _fmt_pct(v: float) -> str:
    if v >= 0:
        return f"+{v:.1f}%"
    return f"跌 {abs(v):.1f}%"


def _collect_passable_and_rejected(sig_date: str, buy_date: str, pipe: dict[str, Any]) -> dict[str, Any]:
    kb = _load_subsector_kb()
    top2 = a2r.load_astock2_top2_pit(sig_date)
    tech_codes = set(top2.get("ai_top2_tech_codes") or [])
    macro = pipe.get("macro_switches") or {}
    s45 = pipe.get("s45_summary") or {}
    wl = pipe.get("premarket_watchlist") or []
    passable: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_slots: set[str] = set()

    def _kb_tag(c6: str, fallback: str = "") -> str:
        v = kb.get(c6) or {}
        seg = v.get("sub_link_std") or v.get("l3_pool_seg") or ""
        l1 = v.get("l3_pool_l1") or v.get("theme_l1") or ""
        if l1 and seg:
            return f"{l1}/{seg}"
        return fallback or l1 or seg or "待查"


    def _read_cache(fname: str) -> dict[str, Any]:
        p = DATA_DIR / fname
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def _add_slot(sid: str) -> None:
        seen_slots.add(sid)

    # 1) P0.1 独立五板 (s_5ban)
    wl_groups = (wl.get("groups") or []) if isinstance(wl, dict) else []
    s5_items = []
    for g in wl_groups:
        if "五板" in str(g.get("strategy_name") or ""):
            s5_items.extend(g.get("items") or [])
    if s5_items and not macro.get("veto_5ban_amt_oob"):
        _add_slot("s_5ban")
        for it in s5_items:
            c6 = str(it.get("code6") or "").zfill(6)
            passable.append({
                "prio": 0.1, "sid": "s_5ban", "strategy": "P0.1 独立五板",
                "code6": c6, "name": str(it.get("name") or c6),
                "sector": _kb_tag(c6, "待核真板块"),
                "score_str": "5连板(一字<=2)",
                "cond": "09:25 非一字且开盘 <= +5.5% 直接买（务必与 astock2 核实真板块）",
                "needs_astock2_check": True,
            })

    # 2) P0.2 独立卡异动 (s_duli_kayidong)
    dk = pipe.get("s_duli_kayidong") or {}
    dk_cands = dk.get("premarket_candidates") or dk.get("candidates") or []
    if dk_cands and dk.get("vol_gate_ok", True):
        _add_slot("s_duli_kayidong")
        for it in dk_cands:
            c6 = str(it.get("code6") or it.get("c6") or "").zfill(6)
            passable.append({
                "prio": 0.2, "sid": "s_duli_kayidong", "strategy": "P0.2 独立卡异动",
                "code6": c6, "name": str(it.get("name") or c6),
                "sector": _kb_tag(c6, str(it.get("sw2") or "")),
                "score_str": f"{it.get('streak', '')}B/sp10={it.get('sp10', '')}",
                "cond": "09:25 非一字且开盘 < +9.5% 直接买",
            })

    # 3) P1.0 三进四 (s_3to4) / P2.0 高位龙头 (s_high) / P4.5 四进五 (s_4to5)
    for prio, sid, label, fname, thr, max_boost, cond_txt in [
        (1.0, "s_3to4", "P1.0 三进四", "3to4_premarket_cache.json", 90.0, 20.0, "09:25 入窗且实算 >= 90 分直买"),
        (2.0, "s_high", "P2.0 高位龙头", "high_dragon_premarket_cache.json", 90.0, 20.0, "09:25 入窗且实算 >= 90 分直买"),
        (4.5, "s_4to5", "P4.5 四进五", "4to5_premarket_cache.json", 114.0, 15.0, "09:25 入窗且实算 >= 114 分直买"),
    ]:
        c_obj = _read_cache(fname)
        cb_paused = bool(c_obj.get("cb_paused")) if sid == "s_high" else False
        for row in c_obj.get("candidates") or []:
            c6 = str(row.get("code") or row.get("c6") or row.get("code6") or "").zfill(6)
            nm = str(row.get("name") or c6)
            st = float(row.get("static_score") or row.get("score") or 0.0)
            vetos = list(row.get("veto_reasons") or [])
            if cb_paused:
                vetos.append("高位preW1两连大亏熔断")
            if row.get("has_tox_90d"):
                vetos.append("近90日毒丸")
            if row.get("zdjk_active") or row.get("reg_letter_10d"):
                vetos.append("A1/A2监管否决")
            if (not vetos) and (st + max_boost >= thr):
                _add_slot(sid)
                passable.append({
                    "prio": prio, "sid": sid, "strategy": label, "code6": c6, "name": nm,
                    "sector": _kb_tag(c6, str(row.get("plate") or "")),
                    "score_str": f"静态 {st:.0f} / 门槛 {thr:.0f}",
                    "cond": cond_txt,
                })
            else:
                rejected.append({
                    "sid": sid, "strategy": label, "code6": c6, "name": nm,
                    "score_str": f"静态 {st:.0f} / {thr:.0f}",
                    "reason": "、".join(vetos) if vetos else f"满竞价最高 {st + max_boost:.0f} < {thr:.0f}",
                    "hard_veto": bool(vetos),
                })

    # 4) P4.0 二进三 (s_2to3)
    c23 = _read_cache("2to3_premarket_cache.json")
    s5_amt_t = float(macro.get("mkt_amt_t") or 0.0)
    thr23 = 96 if s5_amt_t < 1.3 else 90
    for row in c23.get("candidates") or []:
        c6 = str(row.get("code") or "").zfill(6)
        nm = str(row.get("name") or c6)
        st = int(row.get("static_score") or 0)
        pg = int(row.get("pre_score_green") or st)
        vetos = []
        if row.get("has_tox_90d"):
            vetos.append("90日毒丸")
        if row.get("has_reg_10d") or row.get("zdjk_active") or row.get("reg_letter_10d"):
            vetos.append("A1/A2监管")
        if int(row.get("sv_org_60d") or 0) >= 20:
            vetos.append(f"C2近60日调研{int(row['sv_org_60d'])}家>=20")
        if row.get("d1_is_dying_pulse"):
            vetos.append("退潮一日游脉冲")
        if (not vetos) and (pg >= thr23):
            _add_slot("s_2to3")
            passable.append({
                "prio": 4.0, "sid": "s_2to3", "strategy": "P4.0 二进三",
                "code6": c6, "name": nm,
                "sector": _kb_tag(c6, str(row.get("plate") or "")),
                "score_str": f"底分 {st} / 绿开最高 {pg} (门槛 {thr23})",
                "cond": f"09:25 竞价入窗且实算 >= {thr23} 分直买（NO_PROMOTE 不顶位）",
            })
        else:
            gap_txt = f"绿开最高 {pg} 差 {thr23 - pg} 分" if pg < thr23 else ""
            reason = "；".join([x for x in [gap_txt, "、".join(vetos)] if x])
            rejected.append({
                "sid": "s_2to3", "strategy": "P4.0 二进三", "code6": c6, "name": nm,
                "score_str": f"{st} / 最高 {pg} (槛 {thr23})",
                "reason": reason, "hard_veto": bool(vetos),
            })

    # 5) P5.0 一进二 (s_1to2: 主轨 m_t1 + 独苗 m_t2 + V19 候补轨 fb_dom295)
    c12 = _read_cache("1to2_premarket_cache.json")
    mkt12 = c12.get("mkt_sentiment") or {}
    thr12 = float(mkt12.get("tot_thr") or 304.8)
    is_mon = bool(c12.get("is_monday"))
    sp_min = 38.0 if is_mon else 45.0
    op_band_12 = "+2.0% 至 +8.8%" if is_mon else "+2.2% 至 +7.8%"
    exec_12 = "周一高分断层可竞价直买，其余走 11:30 前点火突破" if is_mon else "严禁竞价直买，11:30 前盘中点火突破买（上午未触发撤单）"
    cands12 = sorted(c12.get("candidates") or [], key=lambda r: float(r.get("static_tot") or 0.0), reverse=True)
    for row in cands12:
        c6 = str(row.get("c6") or "").zfill(6)
        nm = str(row.get("name") or c6)
        st = float(row.get("static_tot") or 0.0)
        need = int(row.get("need_auc") or 999)
        cat_ok = bool(row.get("notice_hard") or row.get("is_ma") or row.get("is_pioneer_word") or row.get("has_new_term") or row.get("own_new"))
        mt1 = bool(row.get("purifier_ok")) and (not row.get("veto_a1_a4")) and (float(row.get("s_prior_wk") or 0.0) >= sp_min) and (need <= 97)
        mt2 = (int(row.get("p_sz") or 0) == 1) and cat_ok and bool(row.get("pass_l2")) and bool(row.get("p_tight")) and ((float(row.get("dd20_d0") or 1.0) <= 0.88) or bool(row.get("clean_brk60"))) and (not row.get("veto_a1_a4"))
        fb = bool(row.get("purifier_ok")) and (not row.get("veto_a1_a4")) and (row.get("rk_theme") in (2, 3)) and (int(row.get("xq_cnt_pre") or 0) < 4) and (float(row.get("pos20_d0") or 0.5) <= 0.40) and cat_ok and (not row.get("lhb_bad_seat")) and (st - float(row.get("v18_t3_pen") or 0.0) + 97.0 >= 295.0)
        if mt1 or mt2 or fb:
            _add_slot("s_1to2")
            tag = "主轨" if mt1 else ("独苗先锋" if mt2 else "V19候补295")
            hard_s = "，含公告硬催化+18" if row.get("notice_hard") else ""
            auc_hint = f"需竞价 >= {need} 分（开盘 {op_band_12} 且板块竞价第 1）" if mt1 else ("独苗开盘 +3.5% 至 +7.8% 且全场前 3" if mt2 else "第 2/3 主线竞价第 1 且去压制 >= 295")
            passable.append({
                "prio": 5.0, "sid": "s_1to2", "strategy": f"P5.0 一进二({tag})",
                "code6": c6, "name": nm,
                "sector": f"#{row.get('elo_rk', '?')} {row.get('plate', '')}（{_kb_tag(c6, str(row.get('r_short') or ''))}）",
                "score_str": f"静态 {st:.1f} / 槛 {thr12:.1f}（需竞价 {need}{hard_s}）",
                "cond": f"{auc_hint}；{exec_12}",
            })
        else:
            reasons = []
            if row.get("veto_a1_a4"):
                reasons.append("A1/A4监管否决")
            if row.get("is_dying_pulse"):
                reasons.append("退潮一日游脉冲拦截")
            if not row.get("gate_ok"):
                reasons.append("基础硬门未过")
            elif not row.get("purifier_ok"):
                reasons.append("净化器未过")
            if float(row.get("s62_oh_pen") or 0.0) < 0:
                reasons.append(f"OH3套牢扣{abs(int(row['s62_oh_pen']))}分")
            if row.get("lhb_bad_seat"):
                reasons.append("龙虎榜劣席")
            if need > 97:
                reasons.append(f"需竞价{need}超满分97")
            elif float(row.get("s_prior_wk") or 0.0) < sp_min:
                reasons.append(f"题材先验{float(row.get('s_prior_wk') or 0):.1f}<{sp_min:.0f}")
            rejected.append({
                "sid": "s_1to2", "strategy": "P5.0 一进二", "code6": c6, "name": nm,
                "score_str": f"{st:.1f} / {thr12:.1f}",
                "reason": "、".join(reasons) or "未达入池条件",
                "hard_veto": bool(row.get("veto_a1_a4") or row.get("is_dying_pulse") or (not row.get("gate_ok"))),
            })

    # 6) P6.0 反攻 (s_fangong)
    for g in wl_groups:
        if "反攻" in str(g.get("strategy_name") or ""):
            for it in g.get("items") or []:
                _add_slot("s_fangong")
                c6 = str(it.get("code6") or "").zfill(6)
                passable.append({
                    "prio": 6.0, "sid": "s_fangong", "strategy": "P6.0 反攻",
                    "code6": c6, "name": str(it.get("name") or c6),
                    "sector": _kb_tag(c6), "score_str": f"分 {it.get('score', '')}",
                    "cond": str(g.get("open_band") or "09:25 竞价达标直买"),
                })

    # 7) P13.1/13.2/13.3 20cm 让路三腿（0.2% 精确数学扫参）
    swept20 = _sweep_20cm_open_ranges(buy_date)
    veto_ice = bool(macro.get("veto_l4_ice3"))
    blk_sw2 = set((macro.get("blocked_sw2_ge4") or {}).keys())
    for prio, sid, label in [
        (13.1, "s_20cm_l4_v11", "P13.1 20cm深水V1.1"),
        (13.2, "s_20cm_l2_inst", "P13.2 20cm早盘真公募"),
        (13.3, "s_20cm_l1_lowopen", "P13.3 20cm早盘低开"),
    ]:
        for c6, ent in sorted(swept20.get(sid, {}).items()):
            sw2 = ent.get("sw2") or ""
            ext_vetos = list(ent.get("veto_at_best") or [])
            if sid == "s_20cm_l4_v11" and veto_ice:
                ext_vetos.append("VetoL4_Ice>=3冰点熔断")
            if sid in ("s_20cm_l4_v11", "s_20cm_l1_lowopen") and sw2 in blk_sw2:
                ext_vetos.append(f"SW2>=4B虹吸拦阻({sw2})")
            if ent["can_pass"] and not ext_vetos:
                _add_slot(sid)
                w_lo, w_hi = _fmt_pct(ent["pass_min_pct"]), _fmt_pct(ent["pass_max_pct"])
                passable.append({
                    "prio": prio, "sid": sid, "strategy": label,
                    "code6": c6, "name": ent["name"],
                    "sector": f"{sw2}（{_kb_tag(c6, sw2)}）",
                    "score_str": f"最高 {ent['max_score']:.2f} / 槛 {ent['thr']:.1f}（最优开盘 {_fmt_pct(ent['best_op_pct'])}）",
                    "cond": f"09:25 低开落入 {w_lo} 至 {w_hi} 窄口径过线（主仓空仓时让路接力；若两只 20cm 同时深低开注意 V20 跨板规则）",
                })
            else:
                reason = "、".join(ext_vetos) if ext_vetos else f"全区间最高 {ent['max_score']:.2f} < {ent['thr']:.1f}"
                rejected.append({
                    "sid": sid, "strategy": label, "code6": c6, "name": ent["name"],
                    "score_str": f"最高 {ent['max_score']:.2f} / {ent['thr']:.1f}",
                    "reason": reason, "hard_veto": bool(ext_vetos),
                })

    # 8) P14.0 控异动双引擎 V3 (s_abn12)
    abn_sub = pipe.get("s_abn12_sub_account") or {}
    abn_cands = abn_sub.get("candidates") or abn_sub.get("premarket_candidates") or []
    for it in abn_cands:
        _add_slot("s_abn12")
        c6 = str(it.get("code6") or it.get("c6") or "").zfill(6)
        passable.append({
            "prio": 14.0, "sid": "s_abn12", "strategy": "P14.0 控异动双引擎",
            "code6": c6, "name": str(it.get("name") or c6),
            "sector": _kb_tag(c6), "score_str": str(it.get("engine") or "S4/C3"),
            "cond": "09:25 竞价入窗且主仓空仓时直买",
        })

    # 9) P14.5 尾盘独立四板 (s_duli_4b)
    d4b = pipe.get("s_duli_4b_tail_watch") or {}
    for it in d4b.get("candidates") or []:
        _add_slot("s_duli_4b")
        c6 = str(it.get("code6") or it.get("c6") or "").zfill(6)
        passable.append({
            "prio": 14.5, "sid": "s_duli_4b", "strategy": "P14.5 尾盘独立四板",
            "code6": c6, "name": str(it.get("name") or c6),
            "sector": _kb_tag(c6), "score_str": "4连板纯度候选",
            "cond": "14:54/14:54:50 未跌停且真换手/成交额达标，主仓空仓尾盘自动买",
        })

    # 10) P16.0 astock2 科技前2近线提拔尾槽 (s_a2_tech_top2_yield)
    a2_hits = [r for r in rejected if r["code6"] in tech_codes and not r.get("hard_veto")]
    for r in a2_hits:
        _add_slot("s_a2_tech_top2_yield")
        tm = (top2.get("track_meta_by_code") or {}).get(r["code6"]) or {}
        passable.append({
            "prio": 16.0, "sid": "s_a2_tech_top2_yield", "strategy": "P16.0 科技前2尾槽",
            "code6": r["code6"], "name": r["name"],
            "sector": f"astock2 AI#{tm.get('ai_rank', 1)} {tm.get('track_name', '')}",
            "score_str": r["score_str"],
            "cond": "仅当主仓前 13 席全空且符合近线提拔条件时按让位尾槽触发",
        })

    passable.sort(key=lambda x: (x["prio"], x["code6"]))

    all_main_slots = [
        ("s_5ban", "P0.1 独立五板"), ("s_duli_kayidong", "P0.2 独立卡异动"),
        ("s_3to4", "P1.0 三进四"), ("s_high", "P2.0 高位龙头"),
        ("s_2to3", "P4.0 二进三"), ("s_4to5", "P4.5 四进五"),
        ("s_1to2", "P5.0 一进二"), ("s_fangong", "P6.0 反攻"),
        ("s_20cm_l4_v11", "P13.1 20cm深水V1.1"), ("s_20cm_l2_inst", "P13.2 20cm早盘真公募"),
        ("s_20cm_l1_lowopen", "P13.3 20cm早盘低开"), ("s_abn12", "P14.0 控异动双引擎"),
        ("s_duli_4b", "P14.5 尾盘独立四板"), ("s_a2_tech_top2_yield", "P16.0 astock2科技前2尾槽"),
    ]
    zero_slots = [lbl for sid, lbl in all_main_slots if sid not in seen_slots]

    # L3 / L4 + sell plan (strictly zero raw 元 stock prices!)
    core30_raw = pipe.get("s_core30_ma5_sub_account") or {}
    core30_cands = []
    for c in core30_raw.get("candidates") or []:
        t1_c = float(c.get("t1_close") or 0.0)
        touch_px = float(c.get("ma5_touch_px") or 0.0)
        dip_pct = round((touch_px / t1_c - 1.0) * 100.0, 2) if t1_c > 0 and touch_px > 0 else None
        core30_cands.append({
            "code6": str(c.get("code6") or "").zfill(6),
            "name": str(c.get("name") or ""),
            "t1_amt_yi": round(float(c.get("t1_amt_yi") or 0.0), 1),
            "t1_ret_pct": round(float(c.get("t1_ret_pct") or 0.0), 2),
            "ma5_dip_pct": dip_pct,
            "rule": f"09:25 低开 <= 跌 0.50% 且 09:35 至 11:25 回踩触发跌 {abs(dip_pct):.2f}%" if dip_pct is not None else "待 09:25 低开回踩 5 日线",
        })

    sp_file = BRIDGE_DIR / "tomorrow_sell_plan.json"
    sp_obj = json.loads(sp_file.read_text(encoding="utf-8")) if sp_file.exists() else {}
    sp_guard = pipe.get("live_sell_plan_guard") or {}
    held_list = [
        {
            "code": str(p.get("code") or ""),
            "name": str(p.get("name") or ""),
            "volume": int(p.get("volume") or 0),
            "strategy": str(p.get("strategy") or sp_obj.get("strategy") or ""),
            "yield_on_any_buy": bool(p.get("yield_on_any_buy", sp_obj.get("yield_on_any_buy", False))),
            "buy_date": str(p.get("buy_date") or sp_obj.get("buy_date") or ""),
        }
        for p in (sp_obj.get("positions") or [])
    ]

    return {
        "sig_date": sig_date, "buy_date": buy_date,
        "macro": macro, "regime_guard": pipe.get("independent_regime_guard") or {},
        "s_high_cb": pipe.get("s_high_cb_state") or {},
        "astock2_top2": top2, "tgb": pipe.get("tgb_mainline_summary") or {},
        "sell_plan": {"guard": sp_guard.get("status"), "plan_date": sp_obj.get("plan_date"), "positions": held_list},
        "passable": passable, "zero_slots": zero_slots, "rejected": rejected,
        "l3_duli_20cm": pipe.get("s_duli_20cm_sub_account") or {},
        "l4_core30": {
            "t1_adv_pct": core30_raw.get("t1_adv_pct"),
            "breadth_pass": bool(core30_raw.get("breadth_gate_lt35_pass")),
            "candidates": core30_cands,
        },
        "l4_proto_a": pipe.get("s_proto_a_3to4_watch") or {},
    }


def _render_markdown(res: dict[str, Any], show_rejected: bool = False) -> str:
    m = res["macro"]
    s5r = m.get("s5_regime") or {}
    rg = res["regime_guard"]
    sp = res["sell_plan"]
    passable = res["passable"]
    d20 = res["l3_duli_20cm"]
    d20_cands = d20.get("candidates") or [] if d20.get("amt_ok_ge17t") else []
    names_s = "、".join(f"{x['code6']} {x['name']}" for x in passable) if passable else "无"
    lines: list[str] = []
    if not res["cache_audit"]["ok"]:
        lines.append(f"`[STALE 告警] 盘前缓存未齐平 {res['sig_date']}（滞后：{', '.join(res['cache_audit']['stale'])}），结果仅供参考`")
    else:
        lines.append(f"`明天 {res['buy_date']} 现役策略理论上能过线共 {len(passable)} 只（{names_s}）。`")
    lines.append("")
    amt_t = float(m.get("mkt_amt_t") or 0.0)
    held_s = "、".join(f"{p['code']} {p['name']}({p['volume']}股,{p['strategy']},让路={p['yield_on_any_buy']})" for p in (sp.get("positions") or [])) or "空仓"
    alerts = []
    if rg.get("overall_status") != "GREEN":
        alerts.append(f"独立策略守卫={rg.get('overall_status')}")
    if res["s_high_cb"].get("cb_paused"):
        alerts.append("高位preW1熔断暂停")
    if m.get("veto_l4_ice3"):
        alerts.append("20cm深水冰点熔断")
    alert_s = "；异常提示：" + "、".join(alerts) if alerts else "；风控全绿"
    lines.append(f"1. 昨日成交 {amt_t:.4f}T（{s5r.get('tier_label', 'N/A')}）{alert_s}。")
    lines.append(f"2. 实盘持仓：{held_s}，明日卖单守卫={sp.get('guard', 'UNKNOWN')}。")
    lines.append("")
    if passable:
        lines.append("| 顺位与策略 | 代码与简称 | 板块与细分 | 当前分与门槛 | 明日 09:25 过线条件与买法 |")
        lines.append("|---|---|---|---|---|")
        for x in passable:
            lines.append(f"| {x['strategy']} | `{x['code6']}` {x['name']} | {x['sector']} | {x['score_str']} | {x['cond']} |")
    else:
        lines.append("明日现役主仓策略全部 0 只可过线。")
    lines.append("")
    lines.append(f"其余现役主仓席位均为 0：{'、'.join(res['zero_slots']) or '无'}。")
    if show_rejected and res["rejected"]:
        lines.append("")
        lines.append("<details>")
        lines.append(f"<summary>内部核查：在池但过不了线底单（{len(res['rejected'])} 条）</summary>")
        lines.append("")
        lines.append("| 策略 | 代码与简称 | 当前分与门槛 | 过不了线或否决原因 |")
        lines.append("|---|---|---|---|")
        for r in res["rejected"]:
            lines.append(f"| {r['strategy']} | `{r['code6']}` {r['name']} | {r['score_str']} | {r['reason']} |")
        lines.append("")
        lines.append("</details>")
    md = "\n".join(lines)
    assert not re.search(r"\d+(?:\.\d+)?\s*元", md), "PRICE LEAK: 报告正文严禁出现裸股价（元）"
    for x in passable:
        assert "ST" not in str(x.get("name") or "").upper(), f"ST LEAK: {x}"
    return md


def main() -> int:
    ap = argparse.ArgumentParser(description="S6.2 明日现役策略全量理论过线标的标准化一键拉取")
    ap.add_argument("--sig-date", default="", help="信号日 YYYY-MM-DD（默认 SFC 最新收盘日）")
    ap.add_argument("--date", default="", help="目标买日 YYYY-MM-DD（默认 sig_date 下一 CN 交易日）")
    ap.add_argument("--json", action="store_true", help="输出完整结构化 JSON")
    ap.add_argument("--show-rejected", action="store_true", help="附加显示过不了线底单（默认关闭防刷屏）")
    ap.add_argument("--out", default="", help="可选：写入输出文件路径")
    args = ap.parse_args()
    sig_date, buy_date, latest_sfc = _resolve_target_dates(args.sig_date, args.date)
    cache_audit = _audit_caches(sig_date)
    tmp_p = Path(tempfile.gettempdir()) / f"pull_tomorrow_pipe_{sig_date}_{buy_date}.json"
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            pipe = pipe_mod.build_morning_report(
                buy_date=buy_date, sig_date=sig_date, live=False, premarket=True, out_path=tmp_p
            )
    finally:
        tmp_p.unlink(missing_ok=True)
    res = _collect_passable_and_rejected(sig_date, buy_date, pipe)
    res["latest_sfc_date"] = latest_sfc
    res["cache_audit"] = cache_audit
    out_text = (
        json.dumps(res, ensure_ascii=False, indent=2, default=lambda o: sorted(o) if isinstance(o, set) else str(o))
        if args.json
        else _render_markdown(res, show_rejected=args.show_rejected)
    )
    if args.out:
        Path(args.out).write_text(out_text, encoding="utf-8")
    print(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
