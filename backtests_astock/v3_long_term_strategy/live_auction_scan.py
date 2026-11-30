#!/usr/bin/env python3
"""V3.0 长线策略 周一 2026/11/30 09:25 实时集合竞价扫描脚本（独立于 VS Code，可由 launchd 或会话直接调用）"""
import argparse, csv, datetime, json, os, subprocess, sys, time

ROOT = "/Users/huaichuaibeimeng/claude-projects"
DIR = os.path.join(ROOT, "sim-portfolio/backtests_astock/v3_long_term_strategy")
CSV_PATH = os.path.join(DIR, "monday_20261130_all42_policy_v3.csv")
OUT_PATH = os.path.join(DIR, "monday_20261130_0925_result.txt")
FLAG_PATH = "/Users/huaichuaibeimeng/.claude/nexus/logs/v3_monday_20261130_0925.done"
FS_REPLY = "/Users/huaichuaibeimeng/.claude/session-remote/fs-reply.sh"
INBOX_PATH = "/Users/huaichuaibeimeng/.claude/session-inbox/astock2.jsonl"

sys.path.insert(0, os.path.join(ROOT, "sim-portfolio/scripts"))
import astock_data_layer as adl


def load_candidates():
    with open(CSV_PATH, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def is_20cm(code: str) -> bool:
    return code.startswith(("300", "301", "688"))


def fetch_fresh_quotes(rows, dry_run: bool):
    codes = [r["ticker"].split(".")[0] for r in rows]
    close_map = {r["ticker"].split(".")[0]: float(r["close_1127"]) for r in rows}
    quotes = {}
    for attempt in range(1 if dry_run else 4):
        quotes = adl.get_batch_prices(codes)
        if dry_run:
            return quotes
        fresh = 0
        for c, c1127 in close_map.items():
            q = quotes.get(c)
            if not q:
                continue
            pclose = float(q.get("prev_close") or 0.0)
            if pclose > 0 and abs(pclose - c1127) / c1127 < 0.015:
                fresh += 1
        if fresh >= 30:
            return quotes
        time.sleep(3)
    return quotes


def scan_once(dry_run: bool = False):
    rows = load_candidates()
    quotes = fetch_fresh_quotes(rows, dry_run=dry_run)

    picked = None
    skipped = []
    for r in rows:
        code = r["ticker"].split(".")[0]
        name = r["name"]
        rank = int(r["rank"])
        cap = float(r["cap_pct"])
        close_1127 = float(r["close_1127"])
        q = quotes.get(code)
        if not q:
            skipped.append((rank, code, name, "无行情"))
            continue

        open_px = float(q.get("open") or 0.0)
        cur_px = float(q.get("price") or 0.0)
        prev_px = float(q.get("prev_close") or 0.0)
        # 实盘周一 09:25 用当日开盘价(若未落 open 字段则用最新竞价撮合价); prev_close 优先用行情昨收(兼容除权)
        px = open_px if open_px > 0 else cur_px
        base = prev_px if prev_px > 0 else close_1127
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

        picked = {
            "rank": rank, "code": code, "ticker": r["ticker"], "name": name,
            "score": r["score"], "px": px, "base": base, "gap": gap,
            "cap": cap, "ban_redline": float(r["ban_redline"]),
            "source": q.get("source", ""), "ts": q.get("timestamp", ""),
        }
        break

    now_s = datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S")
    if picked:
        if picked["rank"] == 1:
            msg = (
                f"【V3.0 长线策略 09:25 竞价实扫】槽 1（50% 仓位）买第 1 名 {picked['code']} {picked['name']}，"
                f"开盘涨幅 {picked['gap']:+.2f}%（开盘价 {picked['px']:.2f} 元，未破 +{picked['cap']:.0f}% 红线）。"
                f"槽 2（主升浪 V3）继续空仓 50%。"
            )
        else:
            head_skip = "、".join([f"第{rk}名{nm}{rs}" for rk, _, nm, rs in skipped[:3]])
            msg = (
                f"【V3.0 长线策略 09:25 竞价实扫】槽 1（50% 仓位）顺延买第 {picked['rank']} 名 {picked['code']} {picked['name']}，"
                f"开盘涨幅 {picked['gap']:+.2f}%（开盘价 {picked['px']:.2f} 元，未破 +{picked['cap']:.0f}% 红线）。"
                f"前排跳过：{head_skip}；槽 2（主升浪 V3）继续空仓 50%。"
            )
    else:
        msg = "【V3.0 长线策略 09:25 竞价实扫】全部 42 只过线股均涨停或超红线（或行情未返回），槽 1 暂不买，槽 2 继续空仓 50%。"

    detail = {"time": now_s, "dry_run": dry_run, "picked": picked, "skipped_before_pick": skipped, "msg": msg}
    return msg, detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--notify", action="store_true")
    ap.add_argument("--wait-sec", type=int, default=0)
    args = ap.parse_args()

    if args.wait_sec > 0 and not args.dry_run:
        time.sleep(args.wait_sec)

    if args.notify and not args.dry_run and os.path.exists(FLAG_PATH):
        print("already notified, skip")
        return

    msg, detail = scan_once(dry_run=args.dry_run)
    print(msg)
    if args.dry_run:
        print(json.dumps(detail, ensure_ascii=False, indent=2)[:1500])
        return

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(msg + "\n\n" + json.dumps(detail, ensure_ascii=False, indent=2) + "\n")

    if args.notify:
        os.makedirs(os.path.dirname(FLAG_PATH), exist_ok=True)
        if os.path.exists(FS_REPLY):
            subprocess.run(["bash", FS_REPLY, "--force-push", msg], check=False, timeout=45)
        os.makedirs(os.path.dirname(INBOX_PATH), exist_ok=True)
        with open(INBOX_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": detail["time"], "from": "launchd-v3-0925", "msg": msg}, ensure_ascii=False) + "\n")
        with open(FLAG_PATH, "w", encoding="utf-8") as f:
            f.write(detail["time"] + "\n")


if __name__ == "__main__":
    main()
