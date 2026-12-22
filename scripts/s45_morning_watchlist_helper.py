#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""s45_morning_watchlist_helper.py — Premarket full-watchlist extractor & wide-k1 execution enricher."""
from __future__ import annotations

import datetime
import json
from pathlib import Path
import sys
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
import render_v24_param_block as _RPB  # noqa: E402
sys.dont_write_bytecode = True


def _short_reason(text: str, limit: int = 56) -> str:
    s = str(text or "").replace("\n", " ").strip()
    for pfx in ("盘后待明日竞价 | ", "未过硬骨架："):
        if pfx in s:
            s = s.split(pfx, 1)[1].strip()
    return s[:limit] + ("..." if len(s) > limit else "")


def extract_premarket_watchlist(
    res_v22: dict[str, Any] | None,
    r20: dict[str, Any] | None,
    rfg: dict[str, Any] | None,
    t0_pend: list[dict[str, Any]],
    sh_cb: dict[str, Any],
    kd_res: dict[str, Any] | None = None,
    rg_res: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build complete priority-ordered premarket watchlist + high-profile rejections."""
    groups: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    t0_only = [x for x in (t0_pend or []) if x.get("sid") != "s_duli_kayidong"]
    if t0_only:
        has_d20 = any(x.get("sid") == "s_duli_20cm" for x in t0_only)
        groups.append({
            "prio": 0.1,
            "strategy_name": "Tier0(独立五板/20cm)" if has_d20 else "独立五板",
            "open_band": "竞价非一字(<5.5%上限)",
            "count": len(t0_only),
            "items": [{"code6": x["code6"], "name": x["name"], "score": x.get("score"), "note": x.get("note", "")} for x in t0_only],
        })
    kd_cands = list((kd_res or {}).get("premarket_candidates") or []) if isinstance(kd_res, dict) else []
    if kd_cands:
        vol_ok = bool(kd_res.get("vol_gate_ok"))
        mkt_t = float(kd_res.get("mkt_amt_t") or 0.0)
        paused = bool(kd_res.get("manually_paused"))
        if paused:
            gate_s = f"[1.3T,2.2T)人工暂停({kd_res.get('pause_reason', '')})"
            gate_short = "人工暂停"
        elif vol_ok:
            gate_s = f"[1.3T,2.2T)放行({mkt_t:.4f}T)" if mkt_t > 0 else "[1.3T,2.2T)放行"
            gate_short = "[1.3T,2.2T)放行"
        else:
            gate_s = f"[1.3T,2.2T)拦截({kd_res.get('veto_reason', '量能门关闭')})"
            gate_short = f"[1.3T,2.2T)拦截:{kd_res.get('veto_reason', '量能门关闭')}"
        kd_items = []
        for x in kd_cands:
            c6 = str(x.get("code6") or "").zfill(6)
            nm = str(x.get("name") or "")
            amt_yi = float(x.get("t_amt_yi") or 0.0)
            stk = int(x.get("streak") or 0)
            pre_stk = int(x.get("pre_stk") or 0)
            gap_d = int(x.get("gap_days") or 0)
            sp10 = float(x.get("sp10_t") or 0.0)
            px95 = float(x.get("px_95_limit") or 0.0)
            excl_tag = " | 同股锁/排除" if x.get("blocked_exclude") else ""
            kd_items.append({
                "code6": c6,
                "name": nm,
                "score": f"额{amt_yi:.2f}亿",
                "note": (
                    f"连板={stk}B | 前置洗盘={pre_stk}B隔{gap_d}日 | 贴10日异动余量={sp10:.2f}% | "
                    f"参考95%止盈线={px95:.2f} | 次日买点<+9.5%非一字 | {gate_short}{excl_tag}"
                ),
            })
        groups.append({
            "prio": 0.2,
            "strategy_name": "独立卡异动",
            "open_band": f"次日买点(<+9.5%非一字) | {gate_s}",
            "count": len(kd_items),
            "items": kd_items,
        })
    elif kd_res is None:
        kd_pend = [x for x in (t0_pend or []) if x.get("sid") == "s_duli_kayidong"]
        if kd_pend:
            groups.append({
                "prio": 0.2,
                "strategy_name": "独立卡异动",
                "open_band": "次日买点(<+9.5%非一字)",
                "count": len(kd_pend),
                "items": [{"code6": x["code6"], "name": x["name"], "score": x.get("score"), "note": x.get("note", "")} for x in kd_pend],
            })
    det = (res_v22 or {}).get("_details") or {}
    t34_ok, t34_rej = [], []
    c3_map = {str(x.get("code") or "").zfill(6): x for x in ((det.get("c3") or {}).get("candidates") or [])}
    static_veto_toks = ("三板首封未炸板", "三板一字", "重点监控", "发函", "异动", "毒瘤", "非连板", "ST")
    for r in det.get("t34_eval") or []:
        c6, nm = str(r.get("code") or "").zfill(6), str(r.get("name") or "")
        bstr = str(r.get("breakdown_str") or r.get("tier") or "")
        has_static_veto = any(tok in bstr for tok in static_veto_toks) or (int((c3_map.get(c6) or {}).get("open_board_count", 1) or 0) == 0)
        if r.get("passed_skeleton") or not has_static_veto:
            sc_v = r.get("sc_base")
            if sc_v is None or float(sc_v) <= -500:
                sc_v = (c3_map.get(c6) or {}).get("static_score") or r.get("static_score")
            pl = str((c3_map.get(c6) or {}).get("plate") or r.get("plate") or "")[:12]
            t34_ok.append({"code6": c6, "name": nm, "score": sc_v if sc_v is not None else "待竞价", "note": f"{pl} 触{r.get('trig_px','')}".strip()})
        else:
            t34_rej.append({"sid": "s_3to4", "strategy_name": "三进四", "code6": c6, "name": nm, "reason": _short_reason(bstr)})
    if t34_ok:
        groups.append({"prio": 1.0, "strategy_name": "三进四", "open_band": "+3.0%至+9.2%", "count": len(t34_ok), "items": t34_ok})
    rejected.extend(t34_rej)

    hd_ok = []
    for r in det.get("hd_eval") or []:
        c6, nm = str(r.get("code") or "").zfill(6), str(r.get("name") or "")
        st = r.get("static_score") or r.get("v51_raw")
        if sh_cb.get("cb_paused"):
            rejected.append({"sid": "s_high", "strategy_name": "高标首阴", "code6": c6, "name": nm, "reason": "preW1两连亏熔断暂停"})
        else:
            hd_ok.append({"code6": c6, "name": nm, "score": st, "note": f"静{st}分({r.get('streak_d0','')}B)"})
    if hd_ok:
        groups.append({"prio": 2.0, "strategy_name": "高标首阴", "open_band": "非一字(宽口径83+/窄88+)", "count": len(hd_ok), "items": hd_ok})

    e23_ok = []
    for r in det.get("e23_eval") or []:
        sp10 = r.get("space_10d100")
        sp30 = r.get("space_30d200")
        v_rsns = [str(x) for x in (r.get("veto_reasons") or [])]
        a1_a4_hit = (
            bool(r.get("zdjk_active"))
            or (int(r.get("reg_letter_10d") or 0) > 0)
            or (sp10 is not None and float(sp10) <= 0.0)
            or (sp30 is not None and float(sp30) <= 18.0)
            or any(v.startswith(("A1_", "A2_", "A3_", "A4_")) for v in v_rsns)
        )
        if not (r.get("prev_is_yizi") or r.get("has_tox_90d") or r.get("has_reg_10d") or a1_a4_hit):
            e23_ok.append({"code6": str(r.get("code") or "").zfill(6), "name": str(r.get("name") or ""), "score": r.get("static_score") or r.get("score"), "note": str(r.get("ths_tag") or "")})
    if e23_ok:
        groups.append({"prio": 4.0, "strategy_name": "二进三", "open_band": "竞价入窗且>=90分", "count": len(e23_ok), "items": e23_ok[:8]})

    e45_ok = [
        {"code6": str(r.get("code") or "").zfill(6), "name": str(r.get("name") or ""), "score": r.get("score"), "note": str(r.get("gate_status") or "")}
        for r in (det.get("eval45") or {}).get("evaluated") or []
        if r.get("score") is not None and float(r.get("score")) > -500.0
    ]
    if e45_ok:
        groups.append({"prio": 4.5, "strategy_name": "四进五", "open_band": "非一字竞价过门", "count": len(e45_ok), "items": e45_ok[:6]})

    df1 = det.get("df1")
    if df1 is not None and hasattr(df1, "empty") and not df1.empty:
        _d1_clean = df1.copy()
        if "is_st" in _d1_clean.columns:
            _d1_clean = _d1_clean[~_d1_clean["is_st"].fillna(False).astype(bool)]
        if "name" in _d1_clean.columns:
            _nm_s = _d1_clean["name"].fillna("").astype(str)
            _d1_clean = _d1_clean[~(_nm_s.str.upper().str.contains("ST", regex=False) | _nm_s.str.contains("退", regex=False))]
        if not _d1_clean.empty:
            sc_col = "tot" if "tot" in _d1_clean.columns else ("static_score" if "static_score" in _d1_clean.columns else None)
            d_s = _d1_clean.sort_values(sc_col, ascending=False) if sc_col else _d1_clean
            top12 = [{"code6": str(r.get("c6") or "").zfill(6), "name": str(r.get("name") or ""), "score": round(float(r.get(sc_col)), 1) if sc_col and r.get(sc_col) is not None else None, "note": str(r.get("plate") or "")[:10]} for r in d_s.head(8).to_dict("records")]
            groups.append({"prio": 5.0, "strategy_name": "一进二", "open_band": "竞价+3.0%至+7.8%/非周一突破", "count": int(len(_d1_clean)), "items": top12})

    if isinstance(rfg, dict) and (rfg.get("raw_signal") or rfg.get("all_candidates")):
        fg_c = rfg.get("top3") or rfg.get("all_candidates") or []
        groups.append({"prio": 12.0, "strategy_name": "反攻", "open_band": "T0信号触发Top3等权", "count": len(fg_c), "items": [{"code6": str(x.get("code") or "").zfill(6), "name": str(x.get("name") or ""), "score": x.get("score"), "note": ""} for x in fg_c[:5]]})

    for sid, prio, sname, band in [
        ("s_20cm_l4_v11", 13.1, "20cm深水V1.1(两融)", "低开-10%至-3.0%且两融"),
        ("s_20cm_l2_inst", 13.2, "20cm真公募", "竞价非一字过分"),
        ("s_20cm_l1_lowopen", 13.3, "20cm低开", "低开入窗过分"),
    ]:
        leg = ((r20 or {}).get("legs") or {}).get(sid) or {}
        cands = leg.get("candidates") or []
        if cands:
            groups.append({
                "prio": prio, "strategy_name": sname, "open_band": band, "count": len(cands),
                "items": [{"code6": str(x.get("code") or "").zfill(6), "name": str(x.get("name") or ""), "score": round(float(x.get("score_uni")), 1) if x.get("score_uni") is not None else None, "note": f"两融={x.get('margin_elig', '?')}" if sid == "s_20cm_l4_v11" else ""} for x in cands[:6]],
            })
    groups.sort(key=lambda g: g["prio"])
    out: dict[str, Any] = {
        "total_groups": len(groups),
        "total_candidates": sum(g["count"] for g in groups),
        "groups": groups,
        "rejected_high_profile": rejected,
    }
    if rg_res is not None:
        out["regime_guard"] = rg_res
    return out


def enrich_wide_execution(w_list: list[dict[str, Any]], res_v22: dict[str, Any] | None, buy_date: str) -> None:
    """Attach exact buy_mode, trigger_px, zt_px, cancel_time & 1-line emit_cmd to wide_fallback_k1."""
    det = (res_v22 or {}).get("_details") or {}
    df1 = det.get("df1")
    d1_map: dict[str, dict[str, Any]] = {}
    if df1 is not None and hasattr(df1, "empty") and not df1.empty:
        for r in df1.to_dict("records"):
            d1_map[str(r.get("c6") or "").zfill(6)] = r
    is_mon = datetime.date.fromisoformat(buy_date).weekday() == 0
    for w in w_list:
        c6, sid = w["code6"], w["sid"]
        w["emit_cmd"] = f"/opt/homebrew/bin/python3.13 sim-portfolio/scripts/s4_auto_signal_json_emitter.py --override-buy {c6}:{sid} --also-render-l24-l70 --pbcopy"
        if sid == "s_1to2" and c6 in d1_map:
            r = d1_map[c6]
            pc = float(r.get("pre_c") or 0.0)
            op = float(r.get("o_px") or r.get("open_px") or (pc * (1.0 + float(w["open_pct"]) / 100.0) if (pc > 0 and w.get("open_pct") is not None) else 0.0))
            zt = round(pc * 1.10, 2) if pc > 0 else 0.0
            if not is_mon and pc > 0 and op > 0:
                trig = min(zt, round(max(op * 1.012, pc * 1.065), 2))
                w.update({"buy_mode": "BREAKOUT", "open_px": round(op, 2), "trigger_px": trig, "zt_px": zt, "cancel_time": "11:30"})
            else:
                w.update({"buy_mode": "OPEN_DIRECT", "open_px": round(op, 2), "zt_px": zt})
        else:
            w.setdefault("buy_mode", "OPEN_DIRECT")


def format_premarket_section(
    wl: dict[str, Any],
    rg_res: dict[str, Any] | None = None,
) -> list[str]:
    lines = [f"\n[5] S6.1 主仓盘前待盯清单 (待09:25竞价 | 共{wl.get('total_groups', 0)}路 / 候选{wl.get('total_candidates', 0)}只):"]
    eff_rg = rg_res if rg_res is not None else (wl.get("regime_guard") or {})
    if isinstance(eff_rg, dict) and eff_rg:
        rg_status = str(eff_rg.get("overall_status") or eff_rg.get("alert_level") or "GREEN")
        if rg_status in ("RED_REGIME_SHIFT", "AMBER_1_BIG_LOSS", "ERROR") or eff_rg.get("has_red_alert") or eff_rg.get("has_amber_alert"):
            is_red = (rg_status in ("RED_REGIME_SHIFT", "ERROR")) or bool(eff_rg.get("has_red_alert"))
            banner = "!!! [红灯市场异变告警 RED_REGIME_SHIFT]" if is_red else "! [黄灯连亏预警 AMBER_1_BIG_LOSS]"
            warns = list(eff_rg.get("warnings") or [])
            if not warns:
                for s_id, st in (eff_rg.get("strategies") or {}).items():
                    if isinstance(st, dict) and st.get("warning"):
                        warns.append(f"[{st.get('name_cn', s_id)}] {st['warning']}")
            summary = eff_rg.get("summary_line") or (" | ".join(warns) if warns else "独立策略连续大亏(<=-5%)，请先查明原因再决定是否停做！")
            lines.append(f"  {banner} {summary}")
            for w in warns:
                lines.append(f"      -> {w}")
    for g in wl.get("groups") or []:
        prio_s = f"P{g['prio']}"
        head = " | ".join(f"{x['code6']}{x['name']}({x['score'] if x['score'] is not None else '?'}{' ' + x['note'] if x['note'] else ''})".strip() for x in g["items"])
        more = f" ...共{g['count']}只" if g["count"] > len(g["items"]) else ""
        lines.append(f"  * [{prio_s}] {g['strategy_name']} ({g['open_band']}): {head}{more}")
    if not wl.get("groups"):
        lines.append("  * 今日盘前主仓 0 候选")
    rej = wl.get("rejected_high_profile") or []
    if rej:
        lines.append("  * 盘前硬门已淘汰: " + " | ".join(f"[{r['strategy_name']}]{r['code6']}{r['name']}({r['reason']})" for r in rej))
    return lines


def render_wide_qmt_block(w_top: dict[str, Any], buy_date: str) -> dict[str, Any]:
    """Fast 0.01s in-memory QMT L25-L94 block render for top wide k=1 without mutating live AutoJSON."""
    try:
        c6 = str(w_top["code6"]).zfill(6)
        sid = str(w_top["sid"])
        qmt_code = f"{c6}.SH" if c6.startswith(("6", "9")) else f"{c6}.SZ"
        wire_strat = "s_20cm" if sid.startswith("s_20cm_") else sid
        buy_mode = str(w_top.get("buy_mode") or "OPEN_DIRECT")
        op_px = round(float(w_top.get("open_px") or 0.0), 2)
        zt_px = round(float(w_top.get("zt_px") or 0.0), 2)
        trig_px = round(float(w_top.get("trigger_px") or 0.0), 2) if buy_mode == "BREAKOUT" else 0.0
        cancel_hhmm = int(str(w_top.get("cancel_time") or "1130").replace(":", "")) if buy_mode == "BREAKOUT" else (1030 if sid == "s_3to4" else 1130)
        td_s = buy_date[:10]
        ov: dict[str, Any] = {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": False,
            "ACCOUNT_ID": "18890995",
            "TRADE_DATE": td_s,
            "BUY_CODE": qmt_code,
            "BUY_STRATEGY": wire_strat,
            "BUY_MODE": buy_mode,
            "BUY_TRIGGER_PX": trig_px,
            "BUY_OPEN_REF_PX": op_px,
            "BUY_LIMIT_PX": zt_px,
            "BUY_CANCEL_HHMM": cancel_hhmm,
            "BUY_BASKET": [],
            "BUY_BASKET_REF": {},
        }
        sig_p = Path(__file__).resolve().parent.parent / "qmt/qmt_bridge/daily_order_signal.json"
        sell_loaded = False
        if sig_p.exists():
            try:
                cur_sig = _load_json_tolerant(sig_p)
                if str(cur_sig.get("trade_date") or "") == td_s and isinstance(cur_sig.get("sell"), dict):
                    ov.update(cur_sig["sell"])
                    sell_loaded = bool(cur_sig["sell"].get("SELL_CODE") or cur_sig["sell"].get("SELL_BASKET"))
            except Exception as exc_sig:
                print(f"[WARN_WIDE_RENDER_SIG] {sig_p}: {type(exc_sig).__name__}:{exc_sig}", file=sys.stderr)
        if not sell_loaded:
            plan_p = Path(__file__).resolve().parent.parent / "qmt/qmt_bridge/tomorrow_sell_plan.json"
            if plan_p.exists():
                try:
                    pl = _load_json_tolerant(plan_p)
                    if str(pl.get("trade_date") or "")[:10] == td_s:
                        psrc = pl.get("sell") if isinstance(pl.get("sell"), dict) else pl
                        for k, v in psrc.items():
                            if str(k).startswith("SELL_"):
                                ov[k] = v
                except Exception as exc_pl:
                    print(f"[WARN_WIDE_RENDER_PLAN] {plan_p}: {type(exc_pl).__name__}:{exc_pl}", file=sys.stderr)
        block = _RPB.render_s4_block(ov)
        s4_s, s4_e = _RPB.get_s4_block_range()
        return {
            "ok": True, "code6": c6, "sid": sid, "line_range": f"{s4_s}-{s4_e}",
            "human_summary": f"[宽口径k=1备用] {qmt_code} {w_top.get('name','')} {buy_mode} trig={trig_px} zt={zt_px}",
            "qmt_block": block,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _load_json_tolerant(path: Path) -> dict[str, Any]:
    """Parse first JSON object via raw_decode (immune to Windows RDP \\tsclient\\ trailing bytes)."""
    raw = path.read_text(encoding="utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
    if not raw:
        raise ValueError("empty json")
    obj, _ = json.JSONDecoder().raw_decode(raw)
    if not isinstance(obj, dict):
        raise ValueError("non-dict json")
    return obj


def check_live_sell_plan_guard(trade_date: str, bridge_dir: Path | None = None) -> dict[str, Any]:
    """Verify every live holding in live_account_snapshot.json is covered by a valid tomorrow_sell_plan.json."""
    bdir = bridge_dir or (Path(__file__).resolve().parent.parent / "qmt/qmt_bridge")
    snap_p = bdir / "live_account_snapshot.json"
    plan_p = bdir / "tomorrow_sell_plan.json"
    td = str(trade_date or "")[:10]
    res: dict[str, Any] = {
        "status": "GREEN", "trade_date": td, "snap_date": "", "plan_date": "",
        "held_codes": [], "covered_codes": [], "missing_codes": [], "note": "无实盘在持或卖点计划已对齐",
    }
    if not snap_p.exists():
        res["note"] = "未发现 live_account_snapshot.json"
        return res
    try:
        snap = _load_json_tolerant(snap_p)
    except Exception as exc:
        return {**res, "status": "AMBER", "note": f"快照解析失败({type(exc).__name__})"}
    snap_dt = str(snap.get("date") or snap.get("updated_at") or "")[:10]
    res["snap_date"] = snap_dt
    held: list[str] = []
    for pos in (snap.get("positions") or []):
        vol = int(pos.get("volume") or 0)
        can_use = int(pos.get("can_use") or 0)
        if vol <= 0:
            continue
        if snap_dt == td and can_use <= 0:
            continue
        raw_c = str(pos.get("code") or "").strip().upper()
        c6 = raw_c.split(".")[0].zfill(6)
        if c6.isdigit():
            held.append(c6)
    res["held_codes"] = sorted(set(held))
    if not res["held_codes"]:
        res["note"] = "实盘空仓，无需卖出计划"
        return res
    covered: set[str] = set()
    plan_dt = ""
    if plan_p.exists():
        try:
            plan = _load_json_tolerant(plan_p)
            plan_dt = str(plan.get("plan_date") or plan.get("trade_date") or plan.get("sell_date") or plan.get("target_date") or "")[:10]
            res["plan_date"] = plan_dt
            if plan_dt and plan_dt == td:
                src = plan.get("sell") if isinstance(plan.get("sell"), dict) else plan
                sc = str(src.get("SELL_CODE") or "").strip().split(".")[0]
                if sc.isdigit():
                    covered.add(sc.zfill(6))
                for bc in (src.get("SELL_BASKET") or []):
                    b6 = str(bc or "").strip().split(".")[0]
                    if b6.isdigit():
                        covered.add(b6.zfill(6))
        except Exception as exc:
            return {**res, "status": "RED", "missing_codes": res["held_codes"], "note": f"tomorrow_sell_plan.json解析失败({type(exc).__name__})"}
    res["covered_codes"] = sorted(covered)
    missing = [c for c in res["held_codes"] if c not in covered]
    res["missing_codes"] = missing
    if missing:
        res["status"] = "RED"
        res["note"] = f"实盘在持{missing}缺少{td}有效tomorrow_sell_plan.json(当前plan_date={plan_dt or '无'})，QMT将无卖点保护！"
    else:
        res["note"] = f"实盘在持{res['held_codes']}已由{td}卖出计划全覆盖"
    return res
