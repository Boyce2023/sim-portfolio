#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
daily_3strategies_score_report.py — A股七大现役策略 V25.0 每日全量打分榜与早盘复盘数据引擎（含V23.2分时卖点深化）
输出：
  1. 顶部唯一总裁决「V25.0 (Pure_V21_P2_SJ114_E4_Pos5) 七策略五梯队（加零梯队双核）唯一买点 + RD049 五档红绿灯」：
     - 第一梯队(S档强占位): 三进四 S>=102 > 高标 S>=96
     - 第二梯队(09:25确定直买): 三进四 A(>=6.5%直买) > 高标 A(平红开) > 二进三>=90(96+重点提醒) > 一进二周一09:25 > 20cm S>=80
     - 第三梯队(盘中条件单): 三进四 A(90~101盘中) > 高标 A(绿开) > 一进二 V20 盘中
     - 第四梯队(Pos5空仓补位): 四进五 RD048 SJ114 + E4_DtDefer (门槛114，代码级硬锁>=110)
  2. V25.0 四大类七策略永久并列总览：连板(一进二/二进三/三进四/四进五[附独立五板]) · 超跌(20cm错杀[s_20cm_deepopen]) · 高标(高标首阴) · 反攻(s_fangong Top3等权)。（s_pry 已于 2026-12-03 永久退役；三进四已剥离 m4_4way_bl15）
  3. [1] 一进二 | [2] 三进四 | [3] 高标 | [4] 二进三 | [5] 20cm错杀 | [6] 四进五 | [独立五板] | [7] 反攻 | [8] 国家队救市雷达 | [9] 双核暂态雷达（独立五板 + 独立20cm）。
严格遵守 D12 铁律（严禁 import yfinance）。
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from astock_gto_mapper import classify_gto_hand
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"

SYSTEM_VERSION = "V25.0"

os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
DATA_DIR = f"{SIM}/data"
SCRIPTS_DIR = f"{SIM}/scripts"

if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import fast_v22_shadow_today as v22
import fast_4to5_today as f45
import fast_fangong_today as ffg


def fetch_qq(codes: list[str], max_workers: int = 24) -> dict[str, dict]:
    if not codes:
        return {}
    clist = sorted(set(codes))
    chunks = [clist[i : i + 80] for i in range(0, len(clist), 80)]

    def _chunk(ch: list[str]) -> dict[str, dict]:
        res = {}
        u = "http://qt.gtimg.cn/q=" + ",".join(ch)
        for _ in range(3):
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                raw = opener.open(req, timeout=4).read().decode("gbk", "ignore")
                for ln in raw.splitlines():
                    if '="' not in ln:
                        continue
                    f = ln.split('="')[1].split("~")
                    if len(f) > 38:
                        c6, nm = f[2].strip(), f[1].strip()
                        cur, pre, opn = float(f[3] or 0), float(f[4] or 0), float(f[5] or 0)
                        hi, lo, amt = float(f[33] or 0), float(f[34] or 0), float(f[37] or 0) / 10000.0
                        b1, s1 = float(f[10] or 0), float(f[20] or 0)
                        dt8 = str(f[30]).strip()[:8] if len(f) > 30 else ""
                        q_dt = f"{dt8[:4]}-{dt8[4:6]}-{dt8[6:8]}" if len(dt8) == 8 and dt8.isdigit() else ""
                        op_px = opn if opn > 0 else cur
                        opct = (op_px / pre - 1.0) if pre > 0 and op_px > 0 else 0.0
                        cpct = (cur / pre - 1.0) if pre > 0 and cur > 0 else 0.0
                        is20 = c6.startswith(("30", "688", "689"))
                        lim = 1.20 if is20 else 1.10
                        zt_thr_pct = 0.195 if is20 else 0.098
                        zt = float(np.floor(pre * lim * 100.0 + 0.5) / 100.0) if pre > 0 else 999.0
                        is_yz = bool(op_px >= zt - (0.011 if is20 else 0.005) or (b1 > 0 and s1 == 0 and opct >= zt_thr_pct))
                        res[c6] = {
                            "name": nm, "pre": pre, "open": op_px, "raw_open": opn, "cur": cur, "hi": hi, "lo": lo,
                            "b1": b1, "s1": s1, "opct": opct, "cpct": cpct, "amt_yi": amt, "zt": zt,
                            "is_yizi": is_yz, "q_dt": q_dt,
                        }
                if res:
                    return res
            except Exception:
                pass
        return res

    if len(chunks) == 1:
        return _chunk(chunks[0])
    qmap = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for res in executor.map(_chunk, chunks):
            qmap.update(res)
    return qmap


def _run_five_board_text() -> str:
    try:
        out = subprocess.check_output(
            [sys.executable, f"{SCRIPTS_DIR}/fast_five_board_today.py"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=12.0,
        )
        out = out.replace("=== [7] Buwen 实盘专属《五板策略》", "=== [独立五板] Buwen 实盘专属《五板策略》")
        return out.strip()
    except Exception as e:
        return f"=== [独立五板] Buwen 实盘专属《五板策略》加载跳过: {e} ==="


def _fetch_nt_and_policy_extras(latest_date: str, ev_p: str) -> dict:
    extras: dict = {"hot": None, "pulse_err": None, "policy_last": None, "policy_err": None}
    try:
        p_csrc = f"{SIM}/backtests_astock2/csrc_policy_model"
        if p_csrc not in sys.path:
            sys.path.insert(0, p_csrc)
        from csrc_monitor_lib import fetch_intraday_5m_pulses
        p5 = fetch_intraday_5m_pulses(latest_date)
        extras["hot"] = sorted(
            [(k, v) for k, v in p5.items() if v.get("max_5m_mult", 0) >= 3.0],
            key=lambda kv: -kv[1]["max_5m_mult"],
        )
    except Exception as e:
        extras["pulse_err"] = str(e)
    if os.path.exists(ev_p):
        try:
            ev = pd.read_parquet(ev_p, columns=["event_date", "speaker_or_body", "title_or_occasion"])
            last = ev.sort_values("event_date").iloc[-1]
            extras["policy_last"] = (
                str(last["event_date"]),
                str(last["speaker_or_body"]),
                str(last["title_or_occasion"])[:60],
            )
        except Exception as e:
            extras["policy_err"] = str(e)
    return extras





def _safe_run_dual_core() -> tuple[dict | None, str | None]:
    """非阻塞只读调用双核暂态雷达（独立五板 + 独立20cm），异常隔离零报错。"""
    try:
        import dual_core_temp_radar as dctr
        return dctr.run_radar(), None
    except Exception as e:
        return None, str(e)


def _print_dual_core_tier0_top(dc_res: dict | None, dc_err: str | None) -> None:
    try:
        if dc_res is not None:
            import dual_core_temp_radar as dctr
            print("=" * 98)
            print(dctr.format_dual_core_summary(dc_res))
        else:
            print("=" * 98)
            print("=== [0] 零梯队 · 当季专供双核最高优（独立五板 + 独立20cm，仅开关 ON 时压制 7 策略主仓） ===")
            print(f"  零梯队无触发({dc_err or '不可用'}) -> 正常执行 V25.0 七策略五梯队")
    except Exception as e:
        print("=" * 98)
        print("=== [0] 零梯队 · 当季专供双核最高优（独立五板 + 独立20cm，仅开关 ON 时压制 7 策略主仓） ===")
        print(f"  零梯队摘要渲染跳过({e}) -> 正常执行 V25.0 七策略五梯队")


def _print_dual_core_radar_brief(dc_res: dict | None, dc_err: str | None) -> None:
    if dc_res is not None:
        print(
            f"\n=== [9] 双核暂态雷达 {dc_res.get('radar_version', 'V25.0')}"
            f"（已置顶至顶部 [0] 零梯队模块展示，复用同一次只读结果 | PIT截至 {dc_res.get('asof_date', '?')} | 耗时 {dc_res.get('elapsed_sec', 0):.2f}s） ==="
        )
    else:
        print(f"\n=== [9] 双核暂态雷达（独立五板 + 独立20cm）加载跳过: {dc_err or '不可用'} ===")


def _safe_eval_fangong(premarket: bool, mock_open_str: str = "") -> dict:
    mock_map = {}
    if mock_open_str:
        for pair in mock_open_str.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                mock_map[k.strip().zfill(6)] = float(v.strip())
    try:
        return ffg.evaluate_fangong_today(premarket=premarket, mock_open=mock_map or None)
    except Exception as e:
        return {
            "strategy_id": "s_fangong", "strategy_name": "反攻", "scorecard": "M4_PureTape_Integer",
            "t0_date": "", "buy_date": "", "mode": "premarket" if premarket else "0925_live",
            "triggered": False, "raw_signal": False, "cooldown_blocked": False,
            "last_trigger_t0": None, "days_since_last_trigger": None,
            "trigger_reason": f"反攻模块异常跳过: {e}",
            "index_stats": {"chinext_cc_ret": 0.0, "csi300_cc_ret": 0.0, "csi1000_cc_ret": 0.0, "up_ratio": 0.0, "pre_ew_dd60": 0.0, "pre_c3_dd60": 0.0},
            "pool_count": 0, "top3": [], "all_candidates": [], "elapsed_sec": 0.0,
        }


QMT_LIVE_SNAPSHOT_PATH = f"{SIM}/qmt/qmt_bridge/live_account_snapshot.json"
V3_LIVE_STATE_PATH = f"{SIM}/backtests_astock/v3_long_term_strategy/v3_live_state.json"
V3_EOD_REPORT_PATH = f"{SIM}/backtests_astock/v3_long_term_strategy/latest_eod_report.json"


def _to_qq_symbol(code: str) -> str:
    c6 = str(code).strip().split(".")[0].zfill(6)
    if c6.startswith(("6", "5")):
        return f"sh{c6}"
    if c6.startswith(("8", "4", "92")):
        return f"bj{c6}"
    return f"sz{c6}"


def _fmt_qq_quote(c6: str, qmap: dict[str, dict], fallback_close: float = 0.0) -> str:
    q = qmap.get(c6) or {}
    pre = float(q.get("pre") or fallback_close or 0.0)
    opn = float(q.get("open") or 0.0)
    cur = float(q.get("cur") or 0.0)
    if cur <= 0 and opn <= 0:
        return f"昨收={pre:.2f}(实时行情暂缺)" if pre > 0 else "实时行情暂缺"
    op_pct = float(q.get("opct") or 0.0) * 100.0
    cur_pct = float(q.get("cpct") or 0.0) * 100.0
    pre_s = f"昨收={pre:.2f} " if pre > 0 else ""
    return f"{pre_s}今开={opn:.2f}({op_pct:+.2f}%) 现价={cur:.2f}({cur_pct:+.2f}%)"


def _build_long_term_v3_linkage_line(short_is_empty: bool) -> str | None:
    """纯只读读取 astock2 长线 V3 状态与实时腾讯行情，返回顶部单账户资金联动提示（异常安全返回 None）。"""
    try:
        if not (os.path.exists(V3_LIVE_STATE_PATH) and os.path.exists(V3_EOD_REPORT_PATH)):
            return None
        with open(V3_LIVE_STATE_PATH, "r", encoding="utf-8") as f:
            state = json.load(f)
        with open(V3_EOD_REPORT_PATH, "r", encoding="utf-8") as f:
            rep = json.load(f)
        if not isinstance(state, dict) or not isinstance(rep, dict):
            return None

        as_of_date = str(rep.get("as_of_date") or "").strip() or "未知"
        slot1_action = str(
            rep.get("slot1_action")
            or (rep.get("merged_arbitration") or {}).get("action")
            or "CASH"
        ).strip().upper()
        pos = ((state.get("slot1") or {}).get("position")) or ((rep.get("slot1_state") or {}).get("position"))
        pending_buys = rep.get("pending_buys") or []

        codes_to_fetch: list[str] = []
        pos_c6 = ""
        if isinstance(pos, dict) and pos.get("code"):
            pos_c6 = str(pos.get("code")).strip().split(".")[0].zfill(6)
            codes_to_fetch.append(_to_qq_symbol(pos_c6))
        pb_items: list[dict] = []
        for item in pending_buys:
            if isinstance(item, dict) and item.get("code"):
                c6 = str(item.get("code")).strip().split(".")[0].zfill(6)
                codes_to_fetch.append(_to_qq_symbol(c6))
                pb_items.append({**item, "_c6": c6})

        qmap: dict[str, dict] = {}
        if codes_to_fetch:
            try:
                qmap = fetch_qq(codes_to_fetch)
            except Exception:
                qmap = {}

        if isinstance(pos, dict) and pos_c6:
            name = str(pos.get("name") or "").strip()
            strat_cn = str(pos.get("strategy_cn") or pos.get("strat") or "").strip()
            entry_px = float(pos.get("entry_px") or 0.0)
            hold_days = int(pos.get("hold_days") or 0)
            fb_close = float(pos.get("cur_close_raw") or 0.0)
            q_str = _fmt_qq_quote(pos_c6, qmap, fallback_close=fb_close)
            target_desc = f"{pos_c6} {name}({strat_cn}, 成本{entry_px:.2f}, 持仓{hold_days}天)"
        elif pb_items:
            b0 = pb_items[0]
            b0_c6 = b0["_c6"]
            b0_name = str(b0.get("name") or "").strip()
            b0_strat = str(b0.get("strategy_cn") or b0.get("strat") or "").strip()
            b0_score = b0.get("score", "")
            fb_close = float(b0.get("close_raw") or 0.0)
            q_str = _fmt_qq_quote(b0_c6, qmap, fallback_close=fb_close)
            extra_cnt = f"(+{len(pb_items)-1}只待买)" if len(pb_items) > 1 else ""
            target_desc = f"{b0_c6} {b0_name}({b0_strat}, 分={b0_score}){extra_cnt}"
        else:
            return f"【单账户长线联动 (18890995)】长线状态={slot1_action}(as_of={as_of_date}) | 当前空仓无持仓与待买信号"

        if short_is_empty and (slot1_action == "HOLD" or bool(pb_items)):
            line1 = f"【单账户长线联动 (18890995)】长线状态={slot1_action}(as_of={as_of_date}) | 标的={target_desc} | {q_str}"
            line2 = f"  ↳ 提示：短线今日空仓，如账户已腾出空仓可立即评估竞价/开盘接回长线 {slot1_action}！"
            return f"{line1}\n{line2}"
        if (not short_is_empty) and slot1_action == "HOLD":
            line1 = f"【单账户长线联动 (18890995)】长线在持 {target_desc}(as_of={as_of_date}) | {q_str}"
            line2 = "  ↳ 提示：短线 09:30 连续竞价买入，可 09:25 竞价先卖长线、09:25:01 资金到账无缝接 09:30 短线买点。"
            return f"{line1}\n{line2}"
        return f"【单账户长线联动 (18890995)】长线状态={slot1_action}(as_of={as_of_date}) | 标的={target_desc} | {q_str}"
    except Exception:
        return None


def _build_qmt_live_account_line() -> str | None:
    """纯只读读取 BigQMT 桥接账户快照（容忍 RDP wb 尾字节；离线或缺失时优雅降级，零策略逻辑修改）。"""
    try:
        if not os.path.exists(QMT_LIVE_SNAPSHOT_PATH):
            return "【QMT实盘真相 (18890995)】未发现桥接快照（QMT离线/未挂观察器，已降级跳过）"
        with open(QMT_LIVE_SNAPSHOT_PATH, "rb") as f:
            raw = f.read().decode("utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
        if not raw:
            return "【QMT实盘真相 (18890995)】桥接快照为空（已降级跳过）"
        snap, _ = json.JSONDecoder().raw_decode(raw)
        if not isinstance(snap, dict):
            return None
        acct_id = str(snap.get("account_id") or "18890995")
        online = bool(snap.get("broker_online", False))
        upd = str(snap.get("updated_at") or "").strip()
        snap_dt = str(snap.get("date") or "").strip()
        today_dt = time.strftime("%Y-%m-%d")
        age_tag = "在线" if online else "离线"
        try:
            age_sec = max(0.0, time.time() - os.path.getmtime(QMT_LIVE_SNAPSHOT_PATH))
            if snap_dt and snap_dt != today_dt:
                age_tag = f"历史快照({snap_dt})"
            elif age_sec > 600:
                age_tag = f"延迟{int(age_sec // 60)}分钟"
        except Exception:
            pass
        acct = snap.get("account") or {}
        avail = float(acct.get("available") or 0.0)
        bal = float(acct.get("balance") or 0.0)
        mv = float(acct.get("market_value") or 0.0)
        pos_list = snap.get("positions") or []
        ord_list = snap.get("orders") or []
        deal_list = snap.get("deals") or []
        if pos_list:
            p_desc = "、".join(
                f"{p.get('code','')} {p.get('name','')} {int(p.get('volume') or 0)}股(浮盈{float(p.get('float_profit') or 0.0):+.2f})"
                for p in pos_list[:4]
            )
            pos_str = f"持仓={len(pos_list)}只({p_desc})"
        else:
            pos_str = "持仓=空仓"
        return (
            f"【QMT实盘真相 ({acct_id})】{age_tag}(更新={upd or '未知'}) | "
            f"总资产={bal:,.2f} 可用={avail:,.2f} 市值={mv:,.2f} | {pos_str} | "
            f"今日委托={len(ord_list)} 成交={len(deal_list)}"
        )
    except Exception:
        return "【QMT实盘真相 (18890995)】读取异常（QMT离线降级，不影响策略打分）"


def _extract_five_board_summary(five_txt: str) -> str:
    for ln in five_txt.splitlines():
        if "全市场主板非ST连板>=5" in ln:
            return ln.strip()
    return "见下方独立五板明细"


def _format_v23_8strategy_overview(
    res: dict,
    det: dict,
    fg_res: dict,
    five_txt: str,
    s23_status: str,
    pry_status: str,
    s20_status: str,
    s45_status: str,
    premarket: bool,
) -> str:
    v22_pick_obj = res.get("v22_pick_obj")
    occ_str = f"{v22_pick_obj['strategy']} {v22_pick_obj['code']}" if v22_pick_obj else ""

    p_12 = det["p_12"]
    df1 = det["df1"]
    s12_s = (
        f"过线{len(p_12)}只，首名{p_12[0]['c6']} {p_12[0]['name']}({p_12[0]['tot_v18']:.1f}分)"
        if p_12 else f"无过线(候选{len(df1)}只)"
    )
    t34_eval = det["t34_eval"]
    p34 = [r for r in t34_eval if r.get("passed_v22")]
    r49 = res["rd049"]
    s34_s = (
        f"过线{len(p34)}只，首名{p34[0]['code']} {p34[0]['name']}({p34[0]['sc_base']}分)"
        if p34 else f"无过线(候选{len(t34_eval)}只 | RD049 {r49['light_5']}门槛{r49['min_34_score']}分)"
    )
    hd_eval = det["hd_eval"]
    phd = [r for r in hd_eval if r.get("passed_base")]
    hd_veto_v231 = sum(1 for r in hd_eval if r.get("us_drop_veto") or r.get("early_launch_veto"))
    if phd:
        sw0 = f",甜区+{phd[0]['sweet_bonus']}升S" if phd[0].get("sweet_bonus", 0) > 0 else ""
        shd_s = f"过线{len(phd)}只，首名{phd[0]['code']} {phd[0]['name']}({phd[0]['sc_base']}分{sw0})"
    else:
        shd_s = f"无过线(候选{len(hd_eval)}只" + (f",V23.1风控过滤{hd_veto_v231}只)" if hd_veto_v231 else ")")
    five_s = _extract_five_board_summary(five_txt)

    idx = fg_res.get("index_stats") or {}
    idx_brief = (
        f"T0={fg_res.get('t0_date','')}: 创{idx.get('chinext_cc_ret',0)*100:+.2f}% "
        f"沪300{idx.get('csi300_cc_ret',0)*100:+.2f}% 中证1000{idx.get('csi1000_cc_ret',0)*100:+.2f}% "
        f"普涨{idx.get('up_ratio',0)*100:.1f}%"
    )
    if not fg_res.get("triggered"):
        s8_s = f"triggered=False ({idx_brief} | {fg_res.get('trigger_reason','')})"
    elif premarket:
        s8_s = f"triggered=True 盘前预备({idx_brief} | 候选{fg_res.get('pool_count',0)}只，待09:25确认前6策略无票后激活)"
    elif v22_pick_obj is not None:
        s8_s = f"triggered=True 但让路({occ_str}占槽)"
    elif fg_res.get("top3"):
        t3_str = " / ".join(f"{x['code']} {x['name']}({x['int_score']}分,题{x.get('s_fangong_theme',0):+d})" for x in fg_res["top3"])
        s8_s = f"✅第五梯队空仓激活 Top3等权: {t3_str}"
    else:
        s8_s = f"triggered=True 但20cm硬门过线0只({idx_brief})"

    lines = [
        f"【{SYSTEM_VERSION} 四大类七策略永久并列总览卡（固定顺序 · 含V23.2三策略隔离盘中卖点升级）】",
        "  [连板类（4个）]",
        f"    1. 一进二   : {s12_s}",
        f"    2. 二进三   : {s23_status}",
        f"    3. 三进四   : {s34_s}",
        f"    4. 四进五   : {s45_status}  [附·独立五板: {five_s}]",
        "  [超跌类（1个）]",
        f"    5. 20cm错杀 : {s20_status}",
        "  [高标类（1个）]",
        f"    6. 高标首阴 : {shd_s}",
        "  [反攻类（1个）]",
        f"    7. 反攻     : {s8_s}",
    ]
    if (not premarket) and (v22_pick_obj is None) and fg_res.get("triggered") and fg_res.get("top3"):
        lines.append("  【★ V23.2 第 7 策略《反攻》空仓补位激活 · M4+S_Fangong_Theme Top 3 等权篮子实盘买点卡】")
        lines.append("    触发前提：前 1 至 6 策略彻底空仓且无盘中条件单占槽；09:30 开盘等权买入（--strategy-id s_fangong）。")
        for p in fg_res["top3"]:
            gap_s = f"{p['gap_t1']*100:+.2f}%" if p.get("gap_t1") is not None else "待09:25"
            thm_fg = f"题材{p.get('s_fangong_theme',0):+d}" + (f"({'/'.join(p.get('s_fangong_reasons') or [])})" if p.get("s_fangong_reasons") else "")
            lines.append(
                f"    • [Top {p['rank']} · 权重{p['weight_pct']:.1f}%] {p['code']} {p['name']} ({p['sw2']}) | "
                f"M4+题={p['score']:.4f}({p['int_score']}分: 基础{p.get('m4_base_int_score', p['int_score'])},{thm_fg}) | 昨收{p['pre_close']:.2f} 今开{p['open_px']:.2f}({gap_s}) | "
                f"限价委托<= {p['limit_px']:.2f}元(min(涨停{p['zt_px']:.2f}, 开盘*1.005))"
            )
        lines.append("    出场纪律：不设提前止损；次日起遇前 6 策略出票立刻 09:25 清仓让路，否则最晚持有第 5 交易日 15:00 收盘清仓。")
    return "\n".join(lines)


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser(description="A股七大现役策略 V25.0 每日全量打分榜与早盘复盘数据引擎")
    ap.add_argument("--strict", action="store_true", default=True, help="默认开启：强制要求六大缓存同日且为开盘啦官方源")
    ap.add_argument("--no-strict", dest="strict", action="store_false", help="仅调试时关闭严格校验")
    ap.add_argument("--premarket", action="store_true", help="早盘盘前推演模式（秒读盘前缓存，跳过盘中全市场竞价扫描）")
    ap.add_argument("--mock-open", type=str, default="", help="模拟竞价涨幅，如 '603078=0.055,000011=0.02'")
    ap.add_argument("--threshold", type=int, default=f45.DEFAULT_4TO5_THRESHOLD, help="四进五入围门槛（默认114，硬锁>=110）")
    args = ap.parse_args()
    f45.validate_4to5_threshold(args.threshold)

    # 先快速确定 THS 基准日与国家队路径，并发预拉指数/连板、独立五板与国家队5m脉冲
    c1_p = f"{DATA_DIR}/1to2_premarket_cache.json"
    c3_p = f"{DATA_DIR}/3to4_premarket_cache.json"
    if os.path.exists(c1_p):
        with open(c1_p, encoding="utf-8") as _f:
            c1_hdr = json.load(_f)
    else:
        c1_hdr = {}
    if os.path.exists(c3_p):
        with open(c3_p, encoding="utf-8") as _f:
            c3_hdr = json.load(_f)
    else:
        c3_hdr = {}
    d1_peek = c1_hdr.get("d1_date", "")
    ref_peek = max([d for d in (d1_peek, c3_hdr.get("d3_date", "")) if d], default="")
    ths_p = f"{DATA_DIR}/ths_limit_up_daily/{ref_peek}.json" if ref_peek else ""
    if (not ths_p or not os.path.exists(ths_p)) and d1_peek:
        ths_p = f"{DATA_DIR}/ths_limit_up_daily/{d1_peek}.json"
    if ths_p and os.path.exists(ths_p):
        with open(ths_p, encoding="utf-8") as _f:
            ths_stocks = json.load(_f).get("stocks", [])
    else:
        ths_stocks = []

    idx_codes = ["sh000001", "sz399001", "sh000300", "sz399006", "sh000852"]
    for s in ths_stocks:
        sc = str(s.get("code", ""))[:6]
        if sc.startswith(("00", "60", "30")):
            idx_codes.append(("sh" if sc.startswith("6") else "sz") + sc)

    nt_p = f"{ROOT}/output/csrc_policy_100factors_20261114/national_team/latest_monitor_snapshot.json"
    ev_p = f"{ROOT}/output/csrc_policy_100factors_20261114/backtest/master_events_pit.parquet"
    if os.path.exists(nt_p):
        with open(nt_p, encoding="utf-8") as _f:
            nt_snap = json.load(_f)
    else:
        nt_snap = None

    v22_args = argparse.Namespace(
        premarket=args.premarket,
        strict=args.strict,
        refresh_cache=False,
        mock_open=args.mock_open,
        threshold=args.threshold,
    )

    with ThreadPoolExecutor(max_workers=5) as bg_ex:
        fut_idx = bg_ex.submit(fetch_qq, idx_codes)
        fut_five = bg_ex.submit(_run_five_board_text)
        fut_nt = bg_ex.submit(_fetch_nt_and_policy_extras, nt_snap.get("latest_date", "") if nt_snap else "", ev_p)
        fut_fg = bg_ex.submit(_safe_eval_fangong, args.premarket, args.mock_open)
        fut_dc = bg_ex.submit(_safe_run_dual_core)

        res = v22.run_v22_shadow(v22_args, return_details=True)
        try:
            q_idx = fut_idx.result(timeout=2.0)
        except Exception:
            q_idx = {}
        try:
            five_txt = fut_five.result(timeout=12.0)
        except Exception as _ef:
            five_txt = f"=== [独立五板] Buwen 实盘专属《五板策略》加载超时跳过: {_ef} ==="
        try:
            nt_extras = fut_nt.result(timeout=2.0)
        except Exception as _en:
            nt_extras = {"hot": None, "pulse_err": f"timeout ({_en})", "policy_last": None, "policy_err": None}
        try:
            fg_res = fut_fg.result(timeout=8.0)
        except Exception as _efg:
            fg_res = {
                "strategy_id": "s_fangong", "strategy_name": "反攻", "scorecard": "M4_PureTape_Integer",
                "t0_date": "", "buy_date": "", "mode": "premarket" if args.premarket else "0925_live",
                "triggered": False, "raw_signal": False, "cooldown_blocked": False,
                "last_trigger_t0": None, "days_since_last_trigger": None,
                "trigger_reason": f"反攻模块超时跳过: {_efg}",
                "index_stats": {"chinext_cc_ret": 0.0, "csi300_cc_ret": 0.0, "csi1000_cc_ret": 0.0, "up_ratio": 0.0, "pre_ew_dd60": 0.0, "pre_c3_dd60": 0.0},
                "pool_count": 0, "top3": [], "all_candidates": [], "elapsed_sec": 0.0,
            }
        try:
            dc_res, dc_err = fut_dc.result(timeout=5.5)
        except Exception as _edc:
            dc_res, dc_err = None, f"timeout/skip ({_edc})"

    det = res["_details"]
    c1, c3, c23, c45 = det["c1"], det["c3"], det["c23"], det["c45"]
    dates_map = det["dates_map"]
    d1_str, d3_str, dhd_str, d23_str, d20_str, d45_str = (
        dates_map["1to2"], dates_map["3to4"], dates_map["high"], dates_map["2to3"], dates_map["20cm"], dates_map["4to5"]
    )
    ref_date = res["sig_date"]
    buy_date_34 = c3.get("buy_date", res["date"])
    r49 = res["rd049"]
    df1, meta1 = det["df1"], det["meta1"]
    mkt = c1.get("mkt_sentiment", {})
    is_mon = bool(meta1.get("is_monday", False))

    hd_eval = det["hd_eval"]
    t34_eval = det["t34_eval"]
    e23_eval = det["e23_eval"]
    p23_v21 = det["p23_v21"]
    p23_96 = det["p23_96"]
    c20_v22_eval = det["c20_v22_eval"]
    p20_v21 = det["p20_v21"]
    p20_obs = det["p20_obs"]
    meta20 = det["meta20"]
    eval45 = det["eval45"]
    p_45 = det["p_45"]
    thr_45 = det["thr_45"]
    v22_pick_obj = res["v22_pick_obj"]

    pry_status = ""
    s23_status = f"二进三>=90分 {len(p23_v21)} 只" if p23_v21 else f"二进三无过线(候选{len(e23_eval)}只)"
    if meta20.get("halt_ge16"):
        s20_status = f"20cm错杀熔断空仓(昨涨停{meta20['mkt20_zt_cnt']}>=16)"
    elif p20_v21:
        s20_status = f"20cm错杀 V23.2(含题>=80) {len(p20_v21)}只(入二梯队,纯base序)" + (f"+观察(76~79) {len(p20_obs)}只" if p20_obs else "")
    elif p20_obs:
        s20_status = f"20cm错杀 S>=80为0 | 观察档(76~79) {len(p20_obs)}只[仅观察不入单仓]"
    else:
        s20_status = f"20cm错杀无过线(候选{len(c20_v22_eval)}只)"

    if p_45:
        if v22_pick_obj and v22_pick_obj.get("strategy") == "4to5":
            s45_status = f"四进五Pos5补位激活 {p_45[0]['code']} {p_45[0]['name']}({p_45[0]['score']}分)"
        else:
            occ = v22_pick_obj["strategy"] if v22_pick_obj else "V21"
            s45_status = f"四进五过线 {len(p_45)}只但让行({occ}占槽)"
    elif eval45["evaluated"]:
        s45_status = f"四进五候选 {len(eval45['evaluated'])}只({eval45['evaluated'][0]['gate_status']})"
    else:
        s45_status = "四进五无4连板候选"

    total_elapsed = round(time.time() - t0, 2)
    _print_dual_core_tier0_top(dc_res, dc_err)
    print("=" * 98)
    if c1.get("used_ths_plate_fallback", False):
        print("🚨[未定稿警告] 一进二缓存仍为同花顺临时兜底（开盘啦官方题材未落地），严禁据此出终版预案！")
    if not det["all_aligned"]:
        print(f"⚠️[S15基准日未全对齐] 1to2={d1_str} | 3to4={d3_str} | hd={dhd_str} | 2to3={d23_str} | 20cm={d20_str} | 4to5={d45_str}")
    if meta1.get("fb20_cln_triggered"):
        print(f"⚡[一进二V20跨板抑制生效] 20cm深水错杀>=2家扣25分 (命中{meta1.get('fb20_cln_cnt',0)}只)")
    print(f"【{SYSTEM_VERSION} 七策略五梯队（加零梯队双核）总裁决 ({res['version']})】{res['date']} (基准日={ref_date} | {res['mode_label']} | 耗时={total_elapsed:.2f}s)")
    print(f"【唯一官方买点】：`{res['v22_pick']}`")
    print(f"【RD049 五档红绿灯】：`{r49['light_5']}` (X={r49['X_score']:.1f}/Y={r49['Y_score']:.1f} | 三进四门槛={r49['min_34_score']}分{'且需af03' if r49['af03_req'] else ''} | P2低位pos750<0.50豁免) | 昨10cm={r49['mkt10_zt_cnt_t1']}家 / 全A跌停={r49['dt_cnt_t1']}家")
    print(f"【专项状态】二进三：`{s23_status}` | 20cm错杀：`{s20_status}` | 四进五：`{s45_status}`")
    if p23_96:
        for r96 in p23_96:
            print(f"【★二进三 >=96 高胜率重点提醒：{r96['code']} {r96['name']} {r96['score']}分】 (今开{r96['open_pct']*100:+.2f}% | 板块={r96['plate']} | 未封3板14:55清，封3板>+9.2%非一字09:25止盈，否则13:45摸+8.5%破+6.5%护利)")
    if p20_obs:
        obs_line = "，".join(f"{r['code']} {r['name']}(含题{r.get('score_thm_gate',r['score'])}[纯{r['score']}{r.get('s20_theme_delta',0):+d}],今开{r['open_pct']*100:+.2f}%)" for r in p20_obs)
        print(f"【👀20cm错杀 观察档 (含题材76至79分，仅观察不入单仓)】：{obs_line}")
    print("=" * 98)
    print(v22.format_v22_top3_operation_cards(res))
    short_is_empty = (v22_pick_obj is None) and not ((not args.premarket) and bool(fg_res.get("triggered")) and bool(fg_res.get("top3")))
    linkage_line = _build_long_term_v3_linkage_line(short_is_empty)
    if linkage_line:
        print(linkage_line)
    qmt_live_line = _build_qmt_live_account_line()
    if qmt_live_line:
        print(qmt_live_line)
    print("=" * 98)
    print(_format_v23_8strategy_overview(
        res=res, det=det, fg_res=fg_res, five_txt=five_txt,
        s23_status=s23_status, pry_status=pry_status, s20_status=s20_status, s45_status=s45_status,
        premarket=args.premarket,
    ))
    print("=" * 98)

    # === [0] 指数与前日连板梯队 ===
    print(f"\n=== [0] 指数与前日连板梯队实时表现 (THS基准日={ref_date}) ===")
    sh_amt = q_idx.get("000001", {}).get("amt_yi", 0) + q_idx.get("399001", {}).get("amt_yi", 0)
    print(f"两市实时总成交额={sh_amt:.1f}亿")
    for ic in ["000001", "000300", "399006", "000852"]:
        iq = q_idx.get(ic, {})
        print(f"  {ic} {iq.get('name','')}: 今开{iq.get('opct',0)*100:+.2f}% | 现涨跌{iq.get('cpct',0)*100:+.2f}% | 现点位={iq.get('cur',0):.2f}")
    for s in ths_stocks:
        hd = s.get("high_days", "")
        sc = str(s.get("code", ""))[:6]
        m_lb = re.match(r"^(\d+)天(\d+)板$", str(hd))
        if m_lb and m_lb.group(1) == m_lb.group(2) and int(m_lb.group(1)) >= 2 and sc in q_idx:
            sq = q_idx[sc]
            print(f"  [{m_lb.group(1)}连板] {sc} {sq['name']} ({s.get('reason_type','')[:20]}): 今开{sq['opct']*100:+.2f}% -> 现{sq['cpct']*100:+.2f}%")

    # === [1] 一进二全池打分榜（100%零截断） ===
    if not df1.empty:
        tot_thr = float(mkt.get("tot_thr", 304.8))
        v20_note = " [20cm深水错杀>=2家扣25分]" if meta1.get("fb20_cln_triggered") else f" | V20跨板20cm深开={meta1.get('fb20_cln_cnt',0)}只"
        print(f"\n=== [1] 一进二 全池打分榜 (基准日={d1_str} | 全场{len(df1)}只 | 主轨门槛{tot_thr}分 · V19候补>=295分暗牌低位催化{v20_note}) ===")
        for i, (_, r) in enumerate(df1.sort_values(["passed_base", "rank_sv", "tot_v18"], ascending=[False, False, False]).iterrows(), 1):
            why = []
            if r.get("fb_dom295"):
                why.append(f"V19候补过线(去T3={r['tot_no_t3']:.1f}>=295)")
            else:
                if not r.get("purifier_ok", True):
                    why.append("退潮脉冲/假题材拦截")
                if r.get("s_prior_wk", 0.0) < (38.0 if is_mon else 45.0):
                    why.append("题材分不足")
                if not r["gate_ok"]:
                    why.append("规则否决")
                if r["d2_is_yizi"]:
                    why.append("一字不可买")
                if r["o_pct"] <= -0.90:
                    why.append("待明日09:25竞价")
                elif not r.get("o_ok", False):
                    why.append("出甜区")
                if not r.get("pass_l3", True):
                    why.append("同板均值弱")
                if not r.get("pass_nd", True):
                    why.append("后排/首板松散")
                if r["tot_v18"] < tot_thr:
                    why.append(f"未满{tot_thr}")
            v20_t = " [20cm深水错杀>=2家扣25分]" if r.get("v20_fb20_pen", 0.0) < 0 else ""
            gto12 = classify_gto_hand('s_1to2', r['tot_v18'], bool(r.get('passed_base', False)), '，'.join(why), is_yizi=bool(r.get('d2_is_yizi', False)), thr_override=tot_thr)['short']
            print(f"{i:02d}|{r['c6']}|{r['name']}|{r['plate'][:6]}|静态{r['static_tot']:.1f}|V20得分{r['tot_v18']:.1f}{v20_t}|{gto12}|今开{r['o_pct']*100:+.2f}%|现{r['c_pct']*100:+.2f}%|{'，'.join(why[:2])}")

    # === [2] 三进四全池打分榜 ===
    print(f"\n=== [2] 三进四 全池打分榜 (基准日={d3_str}->{buy_date_34} | 今日共{len(t34_eval)}只 | V4.1基础分(已剔除m4四因子黑名单)+RD049[{r49['light_5']}]门槛{r49['min_34_score']}分+P2低位pos750<0.50豁免 | 撤单窗:09:30至10:30) ===")
    for i, r in enumerate(t34_eval, 1):
        p750_s = f"{r['pos750']:.2f}" if np.isfinite(r["pos750"]) else "缺失"
        v22_tag = "✅V22过线(P2低位挽救)" if r["p2_rescued"] else ("✅V22过线" if r["passed_v22"] else ("⛔RD049拦截" if r["passed_v21"] else "⛔未过线"))
        gto34 = classify_gto_hand('s_3to4', r['sc_base'], bool(r['passed_v22']), r.get('breakdown_str', ''), is_yizi=bool(r.get('is_yizi', False)), thr_override=float(r49['min_34_score']))['short']
        print(
            f"{i:02d}|{r['code']}|{r['name']}|{r['plate'][:10]}|触发涨幅{(r['trig_px']/r['px_d3']-1.0)*100.0 if r['px_d3']>0 else 0.0:+.2f}%(10:30撤)|"
            f"得分{r['sc_base']}|{v22_tag}|{gto34}|pos20={r['pos20_d0']:.2f} pos750={p750_s} xq={r['xq_cnt_2d']}帖|"
            f"今开{r['open_pct']*100:+.2f}%|现{r['cur_pct']*100:+.2f}%|{r['breakdown_str'][:50]}"
        )
    if not t34_eval:
        print("  今日无三连板标的")

    # === [3] 高标全池打分榜 ===
    cold40_note = f" | 冷市(<40家)剔除降分={det['yest_10cm_zt']}家" if det["yest_10cm_zt"] < 40 else ""
    print(f"\n=== [3] 高标 全池打分榜 (基准日={dhd_str} | 今日共{len(hd_eval)}只 | V5.1+冷市降噪+V23.1双风控过滤&甜区+6升S 门槛88分/S档96分{cold40_note}) ===")
    for i, r in enumerate(hd_eval, 1):
        veto_str = "；".join(r["veto_reasons"]) if r["is_vetoed"] else "无否决"
        gto_hd = classify_gto_hand('s_high', r['sc_base'], bool(r['passed_base']), veto_str, is_yizi=bool(r.get('is_yizi', False)))['short']
        drop_s = f"冷市-{r['drop_pts']}" if r.get("drop_pts", 0) else ""
        sw_s = f"甜区+{r['sweet_bonus']}升S" if r.get("sweet_bonus", 0) > 0 else ("甜区候补" if r.get("in_pion_sweet") else "")
        tag_hi = f"({','.join(x for x in (drop_s, sw_s) if x)})" if (drop_s or sw_s) else ""
        sh3_v = r.get("m1_pion_sh_3d")
        sh3_s = f" | 先锋3d={sh3_v*100:.1f}%" if sh3_v is not None else ""
        stg_s = f" | {r.get('lifecycle_stage','')}" if r.get("lifecycle_stage") else ""
        print(f"{i:02d}|{r['code']}|{r['name']}|D0={r['streak_d0']}板|静态{r['static_score']}|V23.1得分{r['sc_base']}{tag_hi}|{gto_hd}|今开{r['open_pct']*100:+.2f}%|现{r['cur_pct']*100:+.2f}%|{veto_str}{stg_s}{sh3_s}")
    if not hd_eval:
        print("  今日全市场无符合条件的高标首阴标的")

    # === [4] 二进三全池打分榜 ===
    v23_tag = c23.get("version", "2TO3")
    cold45_note = " | 冷市(<45家)因果配对调分激活" if det["yest_10cm_zt"] < 45 else ""
    print(f"\n=== [4] 二进三 全池打分榜 (基准日={d23_str} | 缓存={v23_tag} | 今日共{len(e23_eval)}只 | 底分60·标准90分·满96高胜率提醒{cold45_note}) ===")
    for i, r in enumerate(e23_eval, 1):
        tier_s = "★满96高严" if r["passed_strict96"] else ("✅标准过线" if r["passed_std90"] else "⛔未过线")
        veto_s = "；".join(r["veto_reasons"]) if r["veto_reasons"] else "规则全过"
        d23_s = f"(含冷市配对{r['delta_23']:+d})" if r.get("delta_23", 0) else ""
        gto_23 = classify_gto_hand('s_2to3', r['score'], bool(r.get('passed_std90', False)), veto_s, is_yizi=bool(r.get('is_yizi', False)))['short']
        print(f"{i:02d}|{r['code']}|{r['name']}|{r['ths_tag']}|{r['plate'][:6]}(sz={r['plate_sz']})|V22得分{r['score']:3d}{d23_s}|{gto_23}|今开{r['open_pct']*100:+.2f}%|现{r['cur_pct']*100:+.2f}%|{tier_s}|{veto_s}|{r['breakdown_str']}")
    if not e23_eval:
        print("  今日全市场无符合条件的二连板标的")

    # === [5] 20cm 全池打分榜 === (原[5]超跌撬板已于2026-12-03永久退役)
    halt20_note = f" | 🚨昨日20cm涨停={meta20['mkt20_zt_cnt']}>=16触发全天空仓熔断" if meta20.get("halt_ge16") else f" | 昨日20cm涨停={meta20['mkt20_zt_cnt']}家(<16)"
    f08_note = f" | 09:25 20cm一字={meta20['f1_mkt20_0925_zt']}家(F08={meta20['f08_pen']:+d})" if not args.premarket else ""
    print(f"\n=== [5] 20cm错杀 (s_20cm_deepopen) 全池打分榜 (基准日={d20_str}{halt20_note} | V23.2 stack_c50_avg纯排序 + S_20cm_Theme>=80入二梯队 · 观察76~79{f08_note}) ===")
    for i, r in enumerate(c20_v22_eval, 1):
        veto_20 = "；".join(r["veto_reasons"]) if r["veto_reasons"] else "规则全过"
        sc_gate = int(r.get("score_thm_gate", r["score"]))
        gto_20 = classify_gto_hand('s_20cm_deepopen', sc_gate, bool(r.get('passed_v22', False)), veto_20, is_yizi=bool(r.get('is_yizi', False)), thr_override=80.0)['short']
        op20_s = f"{r['open_pct']*100:+.2f}%" if r["is_live"] else "待09:25"
        td20 = int(r.get("s20_theme_delta", 0) or 0)
        rs20 = "/".join(r.get("s20_theme_reasons") or [])
        pa20 = f" peer={r['s20_peer_open_avg']*100:+.1f}%" if r.get("s20_peer_open_avg") is not None else ""
        thm_part = f",题材{td20:+d}[含题{sc_gate}]" + (f"({rs20})" if rs20 else "")
        adj_s = f"(冷F06-{r['cold_sub']},三路{r['delta20']:+d}{thm_part})"
        print(
            f"{i:02d}|{r['code']}|{r['name']}|底分{r['static_score']}|F01={r['f01_open_gap']:+d}|F08={r['f08_yizi20_siphon']:+d}|"
            f"V23纯={r['score']:2d}{adj_s}|{gto_20}|今开{op20_s}{pa20}|现{r['cur_pct']*100:+.2f}%|"
            f"rfm={r['real_free_mcap']:.1f}亿 zt60={r['zt_cnt_60d']}|{r['tier_label']}|{veto_20}"
        )
    if not c20_v22_eval:
        print("  昨日全市场无满足硬门槛的 20cm 非一字首板候选标的")

    # === [6] 四进五 全池打分榜 ===
    print(f"\n=== [6] 四进五 全池打分榜 (基准日={c45.get('sig_date','')}->{c45.get('buy_date','')} | 今日共{len(eval45['evaluated'])}只 | RD048 SJ114门槛{thr_45}分·硬锁{f45.MIN_4TO5_THRESHOLD}分 | Pos5空仓补位) ===")
    for i, r4 in enumerate(eval45["evaluated"], 1):
        op45_s = f"{r4['open_pct']*100:+.2f}%" if r4["open_pct"] is not None else "待09:25"
        if r4["passed"]:
            pos_tag = "✅Pos5补位激活" if (v22_pick_obj and v22_pick_obj.get("strategy") == "4to5" and v22_pick_obj.get("code") == r4["code"]) else f"⏭️过线让行({v22_pick_obj['strategy'] if v22_pick_obj else '占槽'})"
        else:
            pos_tag = f"⛔{r4['gate_status']}"
        tox_s = "毒丸否决" if r4["has_tox_strict"] else "毒丸正常"
        reg_s = "监管否决" if r4["has_stock_reg"] else "监管正常"
        pm_s = "午后炸板否决" if r4["d4_blown_pm"] else "封板正常"
        print(
            f"{i:02d}|{r4['code']}|{r4['name']}|昨收{r4['px_d4']:.2f}|今开{op45_s}|V22得分{str(r4['score']):>4s}|"
            f"异动空间{r4['hr_pit']*100:.1f}%|{pos_tag}|{tox_s}/{reg_s}/{pm_s}|"
            f"f47={float(r4.get('f47_reb_zt_r10') or 0)*100:.1f}% 核={int(r4.get('d4_mkt_nuke_cnt') or 0)} 同板3板={int(r4.get('plate_3b_cnt') or 0)}"
        )
    if not eval45["evaluated"]:
        print("  昨日全市场无 10cm 非 ST 四连板候选标的")

    print("\n" + five_txt)
    print("\n" + ffg.format_fangong_report(
        fg_res,
        v22_occupied=(v22_pick_obj is not None),
        occupying_desc=(f"{v22_pick_obj['strategy']} {v22_pick_obj['code']}" if v22_pick_obj else ""),
    ))
    _print_national_team_and_policy_brief(nt_snap=nt_snap, nt_extras=nt_extras)

    print(f"\n=== [唯一现役生产脚本路径清单 (S15 · {SYSTEM_VERSION} Full)] ===")
    print("  - V25.0 总控决策 : sim-portfolio/scripts/fast_v22_shadow_today.py (V23.1_Full_PureV21_P2_SJ114_E4_Pos5 | --strict / --hold / --self-test)")
    print("  - V25.0 题材核   : sim-portfolio/scripts/theme_engine_v1_pit.py (PIT零前视镜共用题材核 + 11/11后SW2快讯桥接)")
    print("  - RD049 五档红绿灯: sim-portfolio/scripts/fast_rd049_regime_today.py (L1..L5 微观+指数物理规则)")
    print("  - [1] 一进二 V20  : sim-portfolio/scripts/fast_1to2_today.py (含跨板 fb20_cln>=2 扣25分)")
    print("  - [2] 三进四 V23.2: sim-portfolio/scripts/fast_3to4_today.py (live_3to4_v40_engine.py + P2 pos750 + V23.2二次炸板/risk7护利 | 已剔除m4四因子黑名单)")
    print("  - [3] 高标  V23.1 : sim-portfolio/scripts/fast_high_dragon_today.py (双风控过滤[美股<-3%/初期D1至D3] + 甜区(4%,22%]>=88时+6升S)")
    print("  - [4] 二进三 V23.2: sim-portfolio/scripts/fast_2to3_today.py (冷市<45配对 + V23.2未封10:30/午后破VWAP + 13:45护利)")
    print("  - [5] 20cm错杀 V23.2: sim-portfolio/scripts/fast_20cm_deepopen_today.py (S_20cm_Theme>=80规则 + 纯base排序 | 76~79观察 | 四分支+V23.2>=13:15峰值>=+8%回撤3.5pp破VWAP锁盈)")
    print("  - [6] 四进五 V22  : sim-portfolio/scripts/fast_4to5_today.py (RD048 SJ114 + E4_DtDefer | 门槛114硬锁>=110 | Pos5补位)")
    print("  - [独立五板]       : sim-portfolio/scripts/fast_five_board_today.py (连板次日<=+5.5%硬门 + 95%异动止盈线)")
    print("  - [7] 反攻  V23.1 : sim-portfolio/scripts/fast_fangong_today.py (T0_TAPE + M4_PureTape_Integer+S_Fangong_Theme Top3等权 | 冲突让路)")
    print("  - [已退役 2026-12-03] s_pry (超跌撬板) 已永久退出实盘买点序列")
    print("  - 盘中盯盘核查     : sim-portfolio/scripts/astock_intraday_check.py (V25.0 · 含V23.2全策略 s_high..s_4to5)")
    print("  - 双核暂态雷达     : sim-portfolio/scripts/dual_core_temp_radar.py (V25.0 · 独立五板 + 独立20cm + Table 2 共振)")
    print("  - AutoJSON信号发射 : sim-portfolio/scripts/v25_auto_signal_json_emitter.py (包装 v231_auto_signal_json_emitter.py)")
    print("  - 统管打分日报     : sim-portfolio/scripts/daily_3strategies_score_report.py (V25.0)")
    _print_dual_core_radar_brief(dc_res, dc_err)




def _print_national_team_and_policy_brief(nt_snap=None, nt_extras=None):
    """只读读取 astock2 维护的国家队21只ETF(覆盖9大宽基指数)+5分钟脉冲+政策大模型最新事件（零修改策略打分）。"""
    nt_p = f"{ROOT}/output/csrc_policy_100factors_20261114/national_team/latest_monitor_snapshot.json"
    ev_p = f"{ROOT}/output/csrc_policy_100factors_20261114/backtest/master_events_pit.parquet"
    print("\n=== [8] 国家队救市雷达（9大宽基指数+5m脉冲）与政策大模型速览（只读同步 astock2） ===")
    nt = nt_snap
    if nt is None and os.path.exists(nt_p):
        try:
            nt = json.load(open(nt_p, encoding="utf-8"))
        except Exception as e:
            print(f"  [WARN] 读取国家队快照失败: {e}")
    if nt is not None:
        try:
            r300 = next((x for x in nt.get("per_etf", []) if x.get("code") == "510300"), {})
            print(
                f"  状态={nt.get('regime','未知')} | 更新={nt.get('run_at','')} | "
                f"今日({nt.get('latest_date','')})21只ETF成交={nt.get('cur_etf_amt_yi',0):.1f}亿(量比{nt.get('proj_spike',0):.2f}x) | "
                f"510300={r300.get('cur_amt_yi',0):.1f}亿(量比{r300.get('proj_spike',0):.2f}x) | "
                f"沪深300={nt.get('csi300_pct',0):+.2f}% 中证1000={nt.get('csi1000_pct',0):+.2f}% 四大行={nt.get('big4_pct',0):+.2f}%"
            )
            print(
                f"  已披露份额({nt.get('last_settled_date','')})：原始{nt.get('last_day_flow_yi',0):+.1f}亿 / 纯净加权{nt.get('last_day_wflow_yi',0):+.1f}亿 "
                f"(一队{nt.get('last_day_t1_yi',0):+.1f}亿 / 二队{nt.get('last_day_t2_yi',0):+.1f}亿 / 三队{nt.get('last_day_t3_yi',0):+.1f}亿) | "
                f"5日纯净{nt.get('wflow_5d_yi',0):+.1f}亿 | 20日纯净{nt.get('wflow_20d_yi',0):+.1f}亿"
            )
            grp_map = {
                "510300":"沪深300","510310":"沪深300","510330":"沪深300","159919":"沪深300",
                "510050":"上证50","510100":"上证50","510180":"上证180","510230":"180金融","159901":"深证100",
                "560010":"中证1000","512100":"中证1000","159845":"中证1000","159629":"中证1000",
                "510500":"中证500","512500":"中证500","159922":"中证500",
                "159915":"创业板","159952":"创业板","588080":"科创50","588050":"科创50","560170":"央企科技",
            }
            order = ["沪深300","上证50","中证500","中证1000","创业板","科创50","深证100","上证180","180金融","央企科技"]
            gagg = {k: {"n":0,"amt":0.0,"f1":0.0,"f5":0.0,"f20":0.0,"pcts":[]} for k in order}
            for x in nt.get("per_etf", []):
                g = grp_map.get(x.get("code",""))
                if g in gagg:
                    a = gagg[g]
                    a["n"] += 1; a["amt"] += float(x.get("cur_amt_yi",0)); a["f1"] += float(x.get("last_flow_yi",0))
                    a["f5"] += float(x.get("flow_5d_yi",0)); a["f20"] += float(x.get("flow_20d_yi",0)); a["pcts"].append(float(x.get("pct_chg",0)))
            print("  【宽基指数分项】")
            for g in order:
                a = gagg[g]
                if a["n"] == 0: continue
                ap = sum(a["pcts"])/a["n"]
                print(f"    {g:<6s}({a['n']}只) | 今日{ap:+.2f}% 成交{a['amt']:5.1f}亿 | 上日{a['f1']:+6.1f}亿 | 5日{a['f5']:+6.1f}亿 | 20日{a['f20']:+6.1f}亿")
            ex_d = nt_extras if nt_extras is not None else _fetch_nt_and_policy_extras(nt.get("latest_date", ""), ev_p)
            if ex_d.get("pulse_err"):
                print(f"  [WARN] 5m脉冲读取跳过: {ex_d['pulse_err']}")
            else:
                hot = ex_d.get("hot") or []
                if hot:
                    pline = " | ".join(f"{k}@{v['peak_hhmm']}({v['max_5m_mult']}x/{v['peak_5m_amt_yi']}亿)" for k, v in hot)
                    print(f"  【今日5m脉冲>=3倍】{pline}")
                else:
                    print("  【今日5m脉冲>=3倍】无")
            nh = nt.get("news_hits") or []
            if nh:
                print(f"  近期救市快讯最新：{nh[0].get('dt','')} {nh[0].get('title','')}")
        except Exception as e:
            print(f"  [WARN] 读取国家队快照失败: {e}")
    else:
        print("  暂无国家队雷达快照文件")
    ex_p = nt_extras if nt_extras is not None else _fetch_nt_and_policy_extras("", ev_p)
    if ex_p.get("policy_err"):
        print(f"  [WARN] 读取政策大模型事件库失败: {ex_p['policy_err']}")
    elif ex_p.get("policy_last"):
        ed, sp, tt = ex_p["policy_last"]
        print(f"  政策大模型最新入库：{ed} | {sp} | {tt}")

if __name__ == "__main__":
    main()
