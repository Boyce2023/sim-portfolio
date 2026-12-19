#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""美股慢账 thesis 盲审复核器 (2026-09-08 建, 2026-10-29 并入原 T9 反处置效应盲审)

核心纪律:
1. 只提示不下单: 美股走基本面慢账, 卖出仅基于基本面论点证伪、催化兑现预期打满或换入更优标的。
2. 反处置效应盲审(原 T9 正式落点): 全程故意隐藏买入成本价(avg_cost)与账面浮盈亏,
   严禁盯着回本线或浮亏幅度做去留判断, 只按权重高低逐只核验慢账三问与前瞻催化剂。
3. 慢账复核三问:
   ① 供给侧物理壁垒(产能/交期/专利/牌照)变了吗?
   ② 核心盈利驱动被客观事实证伪了吗?
   ③ 前瞻催化剂已兑现打满或关键节点大幅推迟了吗?
"""
import argparse
import datetime
import glob
import json
import os
import re
import sys

R = os.path.expanduser('~/claude-projects/sim-portfolio')
CFG = f'{R}/config/us_thesis_invalidation.json'
PF = f'{R}/portfolio_state.json'
LOG = f'{R}/data/thesis_review_log.jsonl'
DATE_RE = re.compile(r'(20\d{2}-\d{2}-\d{2})')


def load():
    """三态区分: 文件缺失或结构损坏绝不等同于没有问题。"""
    try:
        with open(CFG, encoding='utf-8') as f:
            cfg = json.load(f)['positions']
    except FileNotFoundError:
        return None, None, None, f'失效条件文件不存在({CFG}), 无法复核'
    except Exception as e:
        return None, None, None, f'失效条件文件损坏: {type(e).__name__}'
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from pathlib import Path
        from portfolio_io import load_portfolio_readonly
        us_acc = load_portfolio_readonly(Path(PF))['accounts']['us']
        pos = us_acc['positions']
        nav = float(us_acc.get('total_assets') or 0.0)
        if nav <= 0:
            return None, None, None, f'美股 total_assets={nav} 非正, 拒绝用多头市值替代'
    except Exception as e:
        return None, None, None, f'读不到美股持仓或净值: {type(e).__name__}'
    return cfg, pos, nav, None


def _upcoming_tag(watch_date_str: str, today: datetime.date, days_ahead: int) -> str:
    """提取 watch_date 中的 YYYY-MM-DD 日期, 标注临近或刚过的催化剂窗口。"""
    m = DATE_RE.search(watch_date_str or '')
    if not m:
        return ''
    try:
        dt = datetime.date.fromisoformat(m.group(1))
    except ValueError:
        return ''
    delta = (dt - today).days
    if 0 <= delta <= days_ahead:
        return f' [催化临近: 剩{delta}天]'
    if -3 <= delta < 0:
        return f' [刚过催化日{-delta}天: 核对财报或事件兑现]'
    return ''


def _load_research_ssot():
    ssot_p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'us_research_verdicts_ssot.json')
    if not os.path.exists(ssot_p):
        return {}
    try:
        with open(ssot_p, encoding='utf-8') as f:
            return json.load(f).get('tickers', {})
    except Exception:
        return {}



def _check_t19_sla(held_tickers, ssot_map, now_dt, *, verdict_path=None, pending_glob=None):
    """C4 硬检查: 在持 T4/FAIL 或 pending T19 卡超 48h 未写入 t19_verdicts.jsonl 则报红返回非 0。
    对坏 JSONL 行/缺失 ts 做容错保护与可见告警，绝不因单行格式错误整脚本崩溃。
    """
    verdict_p = verdict_path or f"{R}/data/t19_verdicts.jsonl"
    latest_v = {}
    bad_lines = []
    if os.path.exists(verdict_p):
        with open(verdict_p, encoding="utf-8") as f:
            for lineno, ln in enumerate(f, 1):
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                    if not isinstance(rec, dict):
                        bad_lines.append((lineno, "non-dict"))
                        continue
                    tk = str(rec.get("ticker") or "").upper()
                    ts_s = str(rec.get("ts") or "").strip()
                    if not ts_s:
                        bad_lines.append((lineno, "missing_ts"))
                        continue
                    vdt = datetime.datetime.fromisoformat(ts_s)
                    if vdt.tzinfo is None:
                        vdt = vdt.replace(tzinfo=now_dt.tzinfo)
                    if tk:
                        if tk not in latest_v or vdt > latest_v[tk]["dt"]:
                            latest_v[tk] = {
                                "dt": vdt,
                                "verdict": rec.get("verdict", ""),
                                "thesis_linked": rec.get("thesis_linked"),
                            }
                except Exception as exc:
                    bad_lines.append((lineno, type(exc).__name__))
    if bad_lines:
        print(f"  ⚠️ [t19_verdicts.jsonl] 跳过 {len(bad_lines)} 行异常记录(需补 ts 或修 JSON): {bad_lines[:5]}", file=sys.stderr)

    overdue = []
    for tk in sorted(held_tickers):
        srec = ssot_map.get(tk) or {}
        if srec.get("f9_tier") == "T4" or srec.get("verdict") in ("FAIL_40_BEAR_GATE", "FALSIFIED", "NO_BUY_EXIT_40PCT_BREACHED"):
            u_raw = str(srec.get("updated_at") or "")
            try:
                udt = datetime.datetime.fromisoformat(u_raw if "T" in u_raw else f"{u_raw}T00:00:00+08:00")
                if udt.tzinfo is None:
                    udt = udt.replace(tzinfo=now_dt.tzinfo)
            except Exception:
                udt = now_dt - datetime.timedelta(hours=49)
            lv = latest_v.get(tk)
            if (lv is None or lv["dt"] < udt) and (now_dt - udt).total_seconds() >= 48 * 3600:
                overdue.append(f"{tk}(在持T4自{u_raw[:16]}起超48h未写入t19_verdicts.jsonl)")
    glob_pat = pending_glob or os.path.expanduser("~/.claude/nexus/signals/pending/*t19*.json")
    for fp in sorted(glob.glob(glob_pat)):
        try:
            with open(fp, encoding="utf-8") as pf_in:
                c = json.load(pf_in)
            tk = str(c.get("ticker") or "").upper()
            cdt = datetime.datetime.fromisoformat(str(c.get("ts") or c.get("created_at")))
            if cdt.tzinfo is None:
                cdt = cdt.replace(tzinfo=now_dt.tzinfo)
            lv = latest_v.get(tk)
            if (lv is None or lv["dt"] < cdt) and (now_dt - cdt).total_seconds() >= 48 * 3600:
                overdue.append(f"{tk}(pending T19卡超48h未裁决)")
        except Exception:
            continue
    return overdue


def run(days_ahead=7, verbose=True, now_iso=None):
    cfg, pos, nav, err = load()
    if err:
        print(f'⛔ {err}')
        return 2

    held = {p['ticker']: p for p in pos}
    sum_mv = sum(p['market_value'] for p in pos)
    tot = nav
    tz_cst = datetime.timezone(datetime.timedelta(hours=8))
    if now_iso:
        now_dt = datetime.datetime.fromisoformat(now_iso)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=tz_cst)
    else:
        now_dt = datetime.datetime.now(tz_cst)
    today = now_dt.date()
    ssot_map = _load_research_ssot()
    t19_overdue = _check_t19_sla(set(held.keys()), ssot_map, now_dt)

    uncovered = [t for t in held if t not in cfg]
    stale_cfg = [t for t in cfg if t not in held]
    rows = sorted([t for t in cfg if t in held],
                  key=lambda t: -held[t]['market_value'])

    upcoming_list = []
    for t in rows:
        tag = _upcoming_tag(cfg[t].get('watch_date', ''), today, days_ahead)
        if tag:
            upcoming_list.append(f'{t}{tag}')

    if verbose:
        print(f"\n{'='*76}")
        print(f"  美股慢账论点盲审复核 (原T9反处置效应已并入) | {datetime.datetime.now():%Y-%m-%d %H:%M}")
        print("  盲审铁律: 已隐藏成本价与浮盈亏, 只审基本面论点与前瞻催化剂, 只提示不下单")
        print("  慢账三问: ①供给壁垒变了吗  ②盈利驱动证伪了吗  ③催化已打满或推迟了吗")
        print(f"{'='*76}")

        if uncovered:
            print(f"\n⛔ {len(uncovered)} 只持仓缺失失效条件定义(论点无人看管):")
            for t in uncovered:
                print(f"     {t} (权重{held[t]['market_value']/tot*100:.1f}%)")
            print("   处理: 立即补入 config/us_thesis_invalidation.json")

        if upcoming_list:
            print(f"\n  近期催化窗口({days_ahead}日内): " + " | ".join(upcoming_list))

        print(f"\n  总多头市值 ${sum_mv:,.0f} / 美股净值 ${nav:,.0f} | 当前总杠杆 {sum_mv/nav:.2f}x")
        print(f"\n{'代码':<7}{'占净值%':>7}  核心论点与关键证伪条件(按占净值降序)")
        for t in rows:
            c = cfg[t]
            w = held[t]['market_value'] / tot * 100
            wd = c.get('watch_date', '')
            tag = _upcoming_tag(wd, today, days_ahead)
            print(f"\n  {t:<7}{w:>5.1f}%  {c['thesis'][:68]}")
            print(f"          观察窗口: {wd[:60]}{tag}")
            hot = [x for x in c.get('invalidate', []) if x.startswith('⛔')]
            for h in (hot or c.get('invalidate', [])[:1] or ['⛔本条缺失效条件字段, 需补']):
                print(f"          {'🔴' if hot else '  '} {h[:72]}")

        if ssot_map:
            print(f"\n{'-'*76}")
            print("  [research SSOT 对齐] 现役持仓 F9 / 40% Bear Case 底价与 Critic 状态(盲审无成本价):")
            for t in sorted(held, key=lambda x: -held[x]['market_value']):
                rec = ssot_map.get(t)
                if rec:
                    fl = rec.get('bear_40_floor_px')
                    cur = held[t].get('current_price')
                    dist = f"{(float(fl)/float(cur)-1)*100:+.1f}%" if (fl and cur) else "NA"
                    flags = ','.join(rec.get('business_model_flags') or []) or '无'
                    print(f"    {t:<6} F9={str(rec.get('f9_tier') or 'NA'):<4} Bear底={str(fl or 'NA'):<8} (距现价{dist:<7}) Critic={str(rec.get('critic_verdict') or 'NA'):<6} 风险标={flags}")
                else:
                    print(f"    {t:<6} [未入research模型库 -> 待补盲]")
        if t19_overdue:
            print(f"\n⛔ [C4 T19 SLA 超时报错] 以下标的超 48h 未落二元裁决（仅报红不自动平仓）:")
            for item in t19_overdue:
                print(f"     🔴 {item}")
        print(f"\n{'-'*76}")
        print(f"  覆盖 {len(rows)}/{len(held)} 只 | 失效条件共 {sum(len(cfg[t].get('invalidate', [])) for t in rows)} 条 | T19超期 {len(t19_overdue)} 项")
        if stale_cfg:
            print(f"  ⚠️ 配置含 {len(stale_cfg)} 只非当前持仓(可移入归档): {stale_cfg}")
        print(f"{'='*76}\n")
    else:
        status = f"覆盖 {len(rows)}/{len(held)} 只"
        if uncovered:
            status += f" | ⛔漏配: {uncovered}"
        if upcoming_list:
            status += f" | 近期催化: {', '.join(upcoming_list)}"
        if t19_overdue:
            status += f" | ⛔T19超48h未裁决: {t19_overdue}"
        print(f"[us_thesis_review] {status}")

    try:
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        with open(LOG, 'a', encoding='utf-8') as f:
            f.write(json.dumps({
                'date': today.isoformat(),
                'covered': len(rows),
                'held': len(held),
                'uncovered': uncovered,
                'upcoming': upcoming_list,
                't19_overdue': t19_overdue,
                'blind_cost_review': True,
            }, ensure_ascii=False) + '\n')
    except Exception as e:
        print(f'⛔ 复核留痕失败: {e}', file=sys.stderr)

    # 退出码: 0=全覆盖且无超期 / 2=配置或持仓异常 / 3=有持仓未定义失效条件 / 4=在持T4或pending T19超48h未裁决
    if uncovered:
        return 3
    if t19_overdue:
        return 4
    return 0


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='美股慢账论点盲审复核器(含原T9反处置效应检查)')
    ap.add_argument('--quiet', action='store_true', help='仅输出单行摘要')
    ap.add_argument('--days-ahead', type=int, default=7, help='前瞻催化剂提醒天数(默认7)')
    ap.add_argument('--now', default=None, help='测试用 ISO 时间戳(如 2026-12-13T09:00:00+08:00)')
    a = ap.parse_args()
    sys.exit(run(days_ahead=a.days_ahead, verbose=not a.quiet, now_iso=a.now))
