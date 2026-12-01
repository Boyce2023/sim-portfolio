#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""V3.0 长线策略 常驻 Mon-Fri 09:25 实时集合竞价扫描脚本（独立于 VS Code，零静默假推送）。"""
import argparse, csv, datetime, json, os, subprocess, sys, time
from zoneinfo import ZoneInfo

TZ_CST = ZoneInfo("Asia/Shanghai")
ROOT = "/Users/huaichuaibeimeng/claude-projects"
DIR = os.path.join(ROOT, "sim-portfolio/backtests_astock/v3_long_term_strategy")
REPORT_PATH = os.path.join(DIR, "latest_eod_report.json")
CSV_DEFAULT = os.path.join(DIR, "monday_20261130_all42_policy_v3.csv")
OUT_PATH = os.path.join(DIR, "latest_0925_result.txt")
FS_REPLY = "/Users/huaichuaibeimeng/.claude/session-remote/fs-reply.sh"
INBOX_PATH = "/Users/huaichuaibeimeng/.claude/session-inbox/astock2.jsonl"
LOG_DIR = "/Users/huaichuaibeimeng/.claude/nexus/logs"


def is_20cm(code: str) -> bool:
    return code.startswith(("300", "301", "688", "689"))


def fetch_fresh_quotes(codes: list[str], close_map: dict[str, float], dry_run: bool) -> tuple[dict, bool]:
    sys.path.insert(0, os.path.join(ROOT, "sim-portfolio/scripts"))
    import astock_data_layer as adl
    quotes, fresh_ok = {}, False
    min_need = max(1, min(20, len(close_map) // 2))
    for attempt in range(1 if dry_run else 4):
        quotes = adl.get_batch_prices(codes)
        fresh, opened = 0, 0
        for c, c_prev in close_map.items():
            q = quotes.get(c)
            if not q:
                continue
            if float(q.get("open") or 0.0) > 0:
                opened += 1
            pclose = float(q.get("prev_close") or 0.0)
            if pclose > 0 and c_prev > 0 and abs(pclose - c_prev) / c_prev < 0.025:
                fresh += 1
        fresh_ok = (fresh >= min_need) and (opened >= 1)
        if dry_run or fresh_ok:
            break
        if attempt < 3:
            time.sleep(3)
    return quotes, fresh_ok


def _slot_label(sk: str) -> str:
    return "槽 1" if sk == "slot1" else "槽 2"


def _idle_desc(sk: str, act: str, rep: dict) -> str:
    nm = "政策/轮动 V3" if sk == "slot1" else "主升浪 V3"
    if act == "HOLD":
        pos = (rep.get(f"{sk}_state") or {}).get("position") or {}
        return f"{_slot_label(sk)}（{pos.get('strategy_cn', nm)}）继续持有 {pos.get('code', '')} {pos.get('name', '')}。"
    return f"{_slot_label(sk)}（{nm}）继续空仓 50%。"


def _pick_for_slot(cands: list[dict], quotes: dict) -> tuple[dict | None, list[tuple], list[tuple]]:
    picked, skipped, deferred = None, [], []
    for r in sorted(cands, key=lambda x: int(x["rank"])):
        code, name, rank = str(r["code"]), str(r["name"]), int(r["rank"])
        cap, c_prev = float(r["ban_cap_pct"]), float(r["close_raw"])
        q = quotes.get(code)
        if not q:
            skipped.append((rank, code, name, "无行情"))
            continue
        open_px, cur_px, prev_px = float(q.get("open") or 0.0), float(q.get("price") or 0.0), float(q.get("prev_close") or 0.0)
        px = open_px if open_px > 0 else cur_px
        base = prev_px if prev_px > 0 else c_prev
        if px <= 0 or base <= 0:
            skipped.append((rank, code, name, "停牌或零价"))
            continue
        gap = (px / base - 1.0) * 100.0
        lim = 19.5 if is_20cm(code) else 9.8
        if gap >= lim:
            skipped.append((rank, code, name, f"一字涨停({gap:+.2f}%)"))
            continue
        if gap > cap + 1e-6:
            skipped.append((rank, code, name, f"超+{cap:.0f}%红线({gap:+.2f}%)"))
            continue
        if gap < -3.0:
            rsn = f"深水低开({gap:+.2f}%<-3%)"
            skipped.append((rank, code, name, rsn))
            deferred.append((rank, code, name, gap, px, rsn))
            continue
        picked = {
            "slot": r["slot"], "strat": r["strat"], "strategy_cn": r["strategy_cn"], "rank": rank, "code": code,
            "ticker": r["ticker"], "name": name, "score": r["score"], "px": round(px, 2), "base": round(base, 2),
            "gap": round(gap, 2), "cap": cap, "ban_px": r["ban_px"], "source": q.get("source", ""),
        }
        break
    return picked, skipped, deferred


def scan_daily(report_path: str, args) -> tuple[str | None, dict]:
    if not os.path.exists(report_path):
        print("[09:25] latest_eod_report.json missing, skip silently.")
        return None, {}
    with open(report_path, encoding="utf-8") as f:
        rep = json.load(f)
    now_dt = datetime.datetime.now(TZ_CST)
    today_cst = now_dt.strftime("%Y-%m-%d")
    as_of = str(rep.get("as_of_date") or "")
    buys, sells, upgrades = rep.get("pending_buys") or [], rep.get("pending_sells") or [], rep.get("pending_upgrades") or []
    if not buys and not sells and not upgrades:
        print(f"[09:25] quiet day (as_of={as_of}, no pending_buys/sells/upgrades), exit silently.")
        return None, {}
    if not args.force:
        if now_dt.weekday() >= 5 and not args.dry_run:
            print("[09:25] weekend skip.")
            return None, {}
        if not as_of or as_of >= today_cst:
            print(f"[09:25] stale/same-day report (as_of={as_of} vs {today_cst}), skip silently.")
            return None, {}
        age_d = (now_dt.date() - datetime.date.fromisoformat(as_of)).days
        if age_d > 12:
            print(f"[09:25] report too old ({age_d}d > 12d), skip silently.")
            return None, {}

    flag_path = os.path.join(LOG_DIR, f"v3_0925_{today_cst}.done")
    if args.notify and not args.dry_run and not args.force and os.path.exists(flag_path):
        print("[09:25] already notified today, skip.")
        return None, {}
    if args.wait_sec > 0 and not args.dry_run:
        time.sleep(args.wait_sec)

    upg_codes = []
    upg_cmap = {}
    for u in upgrades:
        upg_codes.append(str(u["old_code"]))
        upg_cmap[str(u["old_code"])] = float(u["old_close_raw"])
        for rc in u.get("candidates") or []:
            upg_codes.append(str(rc["code"]))
            upg_cmap[str(rc["code"])] = float(rc["close_raw"])
    codes = list(dict.fromkeys([str(r["code"]) for r in buys + sells] + upg_codes))
    close_map = {**upg_cmap, **{str(r["code"]): float(r["close_raw"]) for r in buys + sells}}
    quotes, fresh_ok = fetch_fresh_quotes(codes, close_map, dry_run=args.dry_run)
    if (not args.dry_run) and (not args.force) and (not fresh_ok):
        print("[09:25] stale prev_close or market closed (holiday/lag), skip Feishu push.")
        return None, {"time": now_dt.strftime("%Y/%m/%d %H:%M:%S"), "stale_skip": True}

    parts, slot_res = [], {}
    sell_by_slot = {s["slot"]: s for s in sells}
    upg_by_slot = {u["slot"]: u for u in upgrades}
    buy_by_slot = {}
    for b in buys:
        buy_by_slot.setdefault(b["slot"], []).append(b)
    for sk in ("slot1", "slot2"):
        if sk in sell_by_slot:
            sr = sell_by_slot[sk]
            q = quotes.get(str(sr["code"])) or {}
            px = float(q.get("open") or q.get("price") or sr["close_raw"])
            base = float(q.get("prev_close") or sr["close_raw"])
            gap = (px / base - 1.0) * 100.0 if base > 0 else 0.0
            parts.append(f"{_slot_label(sk)}（{sr['strategy_cn']}）09:25 卖出 {sr['code']} {sr['name']}，开盘 {gap:+.2f}%（{px:.2f} 元，原因 {sr['reason']}）。")
            slot_res[sk] = {"action": "SELL", **sr, "open_px": round(px, 2), "open_gap": round(gap, 2)}
        elif sk in upg_by_slot:
            u = upg_by_slot[sk]
            qo = quotes.get(str(u["old_code"])) or {}
            opx = float(qo.get("open") or qo.get("price") or u["old_close_raw"])
            ob = float(qo.get("prev_close") or u["old_close_raw"])
            ogap = (opx / ob - 1.0) * 100.0 if ob > 0 else 0.0
            picked, skipped, deferred = _pick_for_slot(u["candidates"], quotes)
            if picked:
                dir_w = "高开" if picked["gap"] >= 0 else "低开"
                parts.append(f"{_slot_label(sk)}（政策 V3 高分换股，限 1 次）卖旧 {u['old_code']} {u['old_name']}（原分 {u['old_entry_score']}，开盘 {ogap:+.2f}%/{opx:.2f} 元）-> 买新第 {picked['rank']} 名 {picked['code']} {picked['name']}（{picked['score']} 分，{dir_w} {picked['gap']:+.2f}%/{picked['px']:.2f} 元，红线 +{picked['cap']:.0f}%）。")
            else:
                parts.append(f"{_slot_label(sk)}（政策 V3 高分换股）更高分新候选均超红线或深水暂缓，放弃换股继续持有 {u['old_code']} {u['old_name']}。")
            slot_res[sk] = {"action": "UPGRADE_SWITCH" if picked else "HOLD_KEEP", "old": u["old_ticker"], "picked": picked, "deferred": deferred, "skipped": skipped[:8]}
        elif sk in buy_by_slot:
            picked, skipped, deferred = _pick_for_slot(buy_by_slot[sk], quotes)
            strat_cn = buy_by_slot[sk][0]["strategy_cn"]
            if picked:
                dir_w = "高开" if picked["gap"] >= 0 else "低开"
                warn = f"（第{deferred[0][0]}名{deferred[0][2]}深水{deferred[0][3]:+.2f}%暂缓）" if deferred else ""
                rk_txt = "第 1 名" if picked["rank"] == 1 else f"顺延第 {picked['rank']} 名"
                parts.append(f"{_slot_label(sk)}（{strat_cn}）买{rk_txt} {picked['code']} {picked['name']}，{dir_w} {picked['gap']:+.2f}%（{picked['px']:.2f} 元，红线 +{picked['cap']:.0f}%）{warn}。")
            elif deferred:
                d0 = deferred[0]
                parts.append(f"{_slot_label(sk)}（{strat_cn}）暂缓买：第 {d0[0]} 名 {d0[1]} {d0[2]} 深水低开 {d0[3]:+.2f}%（{d0[4]:.2f} 元，低于 -3% 警示线）。")
            else:
                parts.append(f"{_slot_label(sk)}（{strat_cn}）全部 {len(buy_by_slot[sk])} 只过线股均涨停或超红线，今日空仓观望。")
            slot_res[sk] = {"action": "BUY" if picked else "SKIP", "picked": picked, "deferred": deferred, "skipped": skipped[:8]}
        else:
            parts.append(_idle_desc(sk, rep.get(f"{sk}_action", "CASH"), rep))
            slot_res[sk] = {"action": rep.get(f"{sk}_action", "CASH")}
    msg = "【V3.0 长线 09:25 竞价】" + "".join(parts)
    detail = {"time": now_dt.strftime("%Y/%m/%d %H:%M:%S"), "as_of_date": as_of, "dry_run": args.dry_run, "slots": slot_res, "msg": msg}
    return msg, detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--daily", action="store_true")
    ap.add_argument("--csv", nargs="?", const=CSV_DEFAULT, default=None)
    ap.add_argument("--report", default=REPORT_PATH)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--notify", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--wait-sec", type=int, default=0)
    args = ap.parse_args()
    if args.csv:
        with open(args.csv, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        cands = [{"slot": "slot1", "strat": "S1", "strategy_cn": "政策 V3", "rank": r["rank"], "code": r["ticker"].split(".")[0], "ticker": r["ticker"], "name": r["name"], "score": r["score"], "ban_cap_pct": r["cap_pct"], "close_raw": r["close_1127"], "ban_px": r["ban_redline"]} for r in rows]
        quotes, _ = fetch_fresh_quotes([c["code"] for c in cands], {c["code"]: float(c["close_raw"]) for c in cands}, args.dry_run)
        picked, skipped, deferred = _pick_for_slot(cands, quotes)
        msg = f"【V3.0 CSV 09:25 实扫】{picked['code']} {picked['name']} {picked['gap']:+.2f}%（{picked['px']:.2f} 元）" if picked else "【V3.0 CSV 09:25 实扫】无合适标的。"
        detail = {"time": datetime.datetime.now(TZ_CST).strftime("%Y/%m/%d %H:%M:%S"), "picked": picked, "deferred": deferred, "skipped": skipped, "msg": msg}
    else:
        msg, detail = scan_daily(args.report, args)
    if not msg:
        return
    print(msg)
    if args.dry_run:
        print(json.dumps(detail, ensure_ascii=False, indent=2)[:1500])
        return
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(msg + "\n\n" + json.dumps(detail, ensure_ascii=False, indent=2) + "\n")
    if args.notify:
        today_cst = datetime.datetime.now(TZ_CST).strftime("%Y-%m-%d")
        os.makedirs(LOG_DIR, exist_ok=True)
        if os.path.exists(FS_REPLY):
            subprocess.run(["bash", FS_REPLY, "--force-push", msg], check=False, timeout=45)
        os.makedirs(os.path.dirname(INBOX_PATH), exist_ok=True)
        with open(INBOX_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": detail["time"], "from": "launchd-v3-0925", "msg": msg}, ensure_ascii=False) + "\n")
        with open(os.path.join(LOG_DIR, f"v3_0925_{today_cst}.done"), "w", encoding="utf-8") as f:
            f.write(detail["time"] + "\n")


if __name__ == "__main__":
    main()
