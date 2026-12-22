#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Daily production runner for 221-L3 Pure AI Forward-Looking Track Analyst."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from l3_packet_builder import RD074DataStore as Final221DataStore, get_rss_mb, latest_sfc_date  # noqa: E402
from history_ledger import build_15d_table_blocks, upsert_ledger_entry  # noqa: E402
from prompt_and_parser import ANALYST_SYSTEM_PROMPT, format_feishu_message, parse_l3_response  # noqa: E402
from anti_corr_radar import compute_eod_radar, load_daily_matrices  # noqa: E402
from entry_action_grader import (  # noqa: E402
    classify_action, compute_auction_structure, fetch_live_auction_gaps,
    fetch_live_auction_mcaps, format_auction_feishu_msg, format_interleaved_auction_chat_md,
    load_t0_pool_stats, update_and_check_dip_queue, update_and_check_hold_watch,
)
from sector_stock_picker import build_sector_stock_hint, collect_required_codes  # noqa: E402
from live_forward_ledger import build_30d_report_md, record_auction_pick, settle_open_records  # noqa: E402

CLAUDE_HEADLESS = "/Users/huaichuaibeimeng/.claude/nexus/scripts/claude-headless"
FS_REPLY = Path("/Users/huaichuaibeimeng/.claude/session-remote/fs-reply.sh")
STATE_JSON = THIS_DIR / "latest_l3_track_state.json"
ARCHIVE_DIR = THIS_DIR / "archive"


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _load_state() -> dict[str, Any]:
    if not STATE_JSON.exists():
        return {}
    try:
        return json.loads(STATE_JSON.read_text(encoding="utf-8"))
    except Exception:
        return {}


FLASH_DELTA_PQ = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/_live_cache/flash_news_delta.parquet")


def _flash_is_postclose_fresh(expected_date: str) -> bool:
    if not FLASH_DELTA_PQ.exists():
        return True
    mt = dt.datetime.fromtimestamp(FLASH_DELTA_PQ.stat().st_mtime)
    return mt.strftime("%Y-%m-%d") >= expected_date and mt.hour >= 20


def _wait_for_fresh_sfc(expected_date: str, wait_min: int) -> str:
    cur = latest_sfc_date()
    if (cur >= expected_date and _flash_is_postclose_fresh(expected_date)) or wait_min <= 0:
        return cur
    deadline = time.time() + wait_min * 60
    print(f"[WAIT] Waiting fresh SFC({cur}) & post-close flash for {expected_date} (up to {wait_min}m)...", flush=True)
    while time.time() < deadline:
        time.sleep(60)
        cur = latest_sfc_date()
        if cur >= expected_date and _flash_is_postclose_fresh(expected_date):
            print(f"[WAIT] SFC({cur}) & flash_news refreshed!", flush=True)
            return cur
    return latest_sfc_date()


def _call_ai_analyst(packet_text: str, valid_ids: set[str], name_to_id: dict[str, str]) -> tuple[dict[str, Any] | None, str, float]:
    full_prompt = f"{ANALYST_SYSTEM_PROMPT}\n\n以下是当日市场客观事实包：\n\n{packet_text}"
    t0 = time.time()
    last_out = ""
    for attempt in range(2):
        proc = subprocess.run(
            [CLAUDE_HEADLESS, "--effort", "high", "-p", full_prompt],
            capture_output=True, text=True, timeout=180, check=False,
        )
        raw = (proc.stdout or "").strip()
        last_out = raw or (proc.stderr or "").strip()
        parsed = parse_l3_response(raw, valid_ids=valid_ids, name_to_id=name_to_id)
        if parsed is not None:
            return parsed, raw, round(time.time() - t0, 1)
        time.sleep(3)
    return None, last_out[:300], round(time.time() - t0, 1)


def _push_feishu(msg: str) -> bool:
    if not FS_REPLY.exists():
        print(f"[ERR] FS_REPLY missing: {FS_REPLY}", file=sys.stderr)
        return False
    proc = subprocess.run(["bash", str(FS_REPLY), "--force-push", msg], capture_output=True, text=True, timeout=45, check=False)
    print(f"[FEISHU] rc={proc.returncode} out={(proc.stdout or '').strip()[:120]}", flush=True)
    return proc.returncode == 0


def _dispatch_top3_to_research(today_str: str, bullish_names: list[str], l3_ids: list[str], l3_map: dict) -> bool:
    """Idempotently dispatch morning Top-3 tracks to research (full screen+LOO+Feishu+astock3, NO Tonghuashun)."""
    st_f = THIS_DIR / "research_dispatch_state.json"
    prev = json.loads(st_f.read_text(encoding="utf-8")) if st_f.exists() else {}
    if prev.get("last_dispatched_date") == today_str:
        return False
    reg_f = Path.home() / ".claude/session-registry/research.json"
    if not reg_f.exists():
        return False
    cid = json.loads(reg_f.read_text(encoding="utf-8")).get("conversation_id", "")
    if not cid:
        return False
    items = []
    for idx, (nm, lid) in enumerate(zip(bullish_names[:3], l3_ids[:3]), 1):
        l1 = (l3_map.get(lid) or {}).get("l1", "")
        items.append(f"{idx}. {nm}（L1: {l1}）")
    msg = (
        f"[astock2 每日 09:10 自动派单 · {today_str} 前三板块完整核查]\n"
        f"按 Buwen 长期指令，请对今日盘前前 3 板块逐一完整跑一遍 research + astock3 协作流程（严禁自动打开同花顺）：\n"
        + "\n".join(items)
        + "\n核查清单：①全 A 筛选、纯度核查与错池改正；②60d/250d 板块相关性（LOO）校验；"
        "③边界不确定的票直接问 Buwen 拍板；④更新飞书表（Dual Guard 零损蓝字下划线）并派 astock3 更新 l3_core_pools_latest.json 入库及校验。"
    )
    proc = subprocess.run(["/Users/huaichuaibeimeng/.gemini/bin/agy", "agentapi", "send-message", cid, msg], capture_output=True, text=True, timeout=30, check=False)
    ok = proc.returncode == 0
    if ok:
        _atomic_write_json(st_f, {"last_dispatched_date": today_str, "tracks": bullish_names[:3], "sent_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
    print(f"[RESEARCH_DISPATCH] rc={proc.returncode} tracks={bullish_names[:3]}", flush=True)
    return ok


def _run_auction_slot(args: argparse.Namespace, now_cst: dt.datetime) -> int:
    t0 = time.time()
    today_str = now_cst.strftime("%Y-%m-%d")
    state = _load_state()
    if not state or not state.get("bullish_names"):
        print("[ABORT] No morning/eod state available for 09:26 auction slot.", file=sys.stderr)
        return 2
    if state.get("auction_pushed_date") == today_str and not args.force and not args.dry_run:
        print(f"[SKIP] Auction grade already pushed for {today_str}.", flush=True)
        return 0
    trade_date = str(state["trade_date"])
    nm1 = state["bullish_names"][0]
    mats = load_daily_matrices(start_date="2026-06-01")
    radar = state.get("radar")
    if not radar or radar.get("nm1") != nm1 or radar.get("trade_date") != trade_date or ("rel_vr" not in radar):
        l1_1 = mats["seg_to_grp"].get(nm1, "")
        for _l1, _segs in json.loads((Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/mainline_master/l3_core_pools_latest.json")).read_text(encoding="utf-8"))["l1_segments"].items():
            if any(s["seg"] == nm1 for s in _segs):
                l1_1 = _l1; break
        radar = compute_eod_radar(mats, trade_date, nm1, l1_1)
    og1 = radar["og1"]
    c1 = mats["seg_to_codes"].get(nm1, [])
    cog = mats["grp_to_codes"].get(og1, [])
    all_mkt_codes = sorted({c for cs in mats["grp_to_codes"].values() for c in cs})
    extra_pick_codes = collect_required_codes(state.get("bullish_names", [])[:3])
    gaps = fetch_live_auction_gaps(all_mkt_codes + c1 + cog + extra_pick_codes)
    g1_vals = [gaps[c][1] for c in c1 if c in gaps]
    og_vals = [gaps[c][1] for c in cog if c in gaps]
    mkt_vals = [gaps[c][1] for c in all_mkt_codes if c in gaps]
    if not g1_vals:
        print(f"[ABORT] Live 09:25 open gaps unavailable for {nm1}.", file=sys.stderr)
        return 3
    t1_gap = float(sum(g1_vals) / len(g1_vals))
    og_gap = float(sum(og_vals) / len(og_vals)) if og_vals else 0.0
    mkt_gap = float(sum(mkt_vals) / len(mkt_vals)) if mkt_vals else 0.0
    t0_stats = load_t0_pool_stats(c1, trade_date)
    code_gaps = {c: gaps[c][1] for c in c1 if c in gaps}
    code_mcaps = fetch_live_auction_mcaps(c1)
    structure = compute_auction_structure(g1_vals, t0_stats=t0_stats, code_gaps=code_gaps, code_mcaps=code_mcaps)
    grade = classify_action(radar, t1_gap=t1_gap, og_t1_gap=og_gap, mkt_t1_gap=mkt_gap, structure=structure)
    resonance_map: dict[int, float] = {}
    if grade.get("category") == "能买" and grade.get("buy_tier") == "S":
        for rk_i, seg_i in enumerate(state.get("bullish_names", [])[1:3], 2):
            cs_i = mats["seg_to_codes"].get(seg_i, [])
            g_i = [gaps[c][1] for c in cs_i if c in gaps]
            if len(g_i) >= 4:
                try:
                    rad_i = compute_eod_radar(mats, trade_date, seg_i, mats["seg_to_grp"].get(seg_i, ""))
                    st_i = compute_auction_structure(
                        g_i, t0_stats=load_t0_pool_stats(cs_i, trade_date),
                        code_gaps={c: gaps[c][1] for c in cs_i if c in gaps}, code_mcaps=fetch_live_auction_mcaps(cs_i),
                    )
                    gr_i = classify_action(rad_i, t1_gap=float(sum(g_i) / len(g_i)), og_t1_gap=0.0, mkt_t1_gap=mkt_gap, structure=st_i)
                    if gr_i.get("category") == "能买" and gr_i.get("buy_tier") == "S":
                        resonance_map[rk_i] = float(st_i["v2_score"])
                except Exception:
                    pass
    defer_item = {"signal_date": trade_date, "nm1": nm1, "l1_1": radar["l1_1"], "g1": radar["g1"]} if grade["category"] == "先等" else None
    dip_ready = update_and_check_dip_queue(mats, trade_date, new_defer_item=defer_item, write_disk=(not args.dry_run))
    buy_item = {"entry_date": today_str, "nm1": nm1, "og1": og1, "half_sold": False} if grade["category"] == "能买" else None
    if buy_item and not args.dry_run:
        update_and_check_hold_watch(mats, trade_date, new_buy_item=buy_item, write_disk=True)
    stock_hint, sector_picks = "", []
    try:
        stock_hint, sector_picks = build_sector_stock_hint(state.get("bullish_names", [])[:3], trade_date, "auction", live_gaps=gaps)
    except Exception as _exc:
        print(f"[WARN] sector_stock_picker skipped in auction: {_exc}", file=sys.stderr)
    msg = format_auction_feishu_msg(today_str, state, radar, grade, dip_ready, sector_picks=sector_picks, resonance_map=resonance_map)
    if not args.dry_run:
        try:
            record_auction_pick(today_str, trade_date, state.get("bullish_names", []), grade, sector_picks=sector_picks)
        except Exception as _exc:
            print(f"[WARN] live_forward_ledger record skipped: {_exc}", file=sys.stderr)
    table_30d_md = ""
    try:
        table_30d_md = build_30d_report_md(n_days=30)
    except Exception as _exc:
        print(f"[WARN] 30d table build skipped: {_exc}", file=sys.stderr)
    track_gaps: dict[int, float] = {1: t1_gap}
    for rk_i, seg_i in enumerate(state.get("bullish_names", [])[1:3], 2):
        cs_i = mats["seg_to_codes"].get(seg_i, [])
        gi = [gaps[c][1] for c in cs_i if c in gaps]
        if gi:
            track_gaps[rk_i] = float(sum(gi) / len(gi))
    chat_md = format_interleaved_auction_chat_md(
        today_str, state, radar, grade, sector_picks=sector_picks,
        resonance_map=resonance_map, table_30d_md=table_30d_md, track_gaps=track_gaps,
    )
    elapsed = round(time.time() - t0, 2)
    if args.dry_run:
        status_tag = "BUY" if grade.get("category") == "能买" else "UNMARKED"
        print(f"[DRY-RUN AUCTION {status_tag}] today={today_str} base={trade_date} {nm1} -> {status_tag} ({grade['score']}) elapsed={elapsed}s\n{'='*50}\n{msg}\n{'='*50}")
        return 0
    if args.notify:
        if not _push_feishu(msg):
            return 3
    state["radar"] = radar
    state["auction_grade"] = grade
    state["auction_feishu_msg"] = msg
    state["auction_chat_md"] = chat_md
    state["auction_resonance"] = resonance_map
    state["auction_sector_picks"] = sector_picks
    state["auction_ran_at"] = now_cst.strftime("%Y-%m-%d %H:%M:%S")
    if args.notify:
        state["auction_pushed_date"] = today_str
    _atomic_write_json(ARCHIVE_DIR / f"{today_str}_auction.json", {"today": today_str, "base_date": trade_date, "nm1": nm1, "radar": radar, "grade": grade, "dip_ready": dip_ready, "msg": msg})
    _atomic_write_json(STATE_JSON, state)
    print(f"[DONE AUCTION] today={today_str} {nm1} -> {grade['category']}({grade.get('buy_tier','')}/{grade['score']}) gap={t1_gap:+.2f}% v2={grade.get('v2_score')} elapsed={elapsed}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Daily 221-L3 Pure AI Track Analyst Production Runner")
    ap.add_argument("--slot", choices=["eod", "morning", "auction"], default="eod")
    ap.add_argument("--date", default="", help="Explicit YYYY-MM-DD trade date (bypass freshness wait)")
    ap.add_argument("--wait-fresh-min", type=int, default=25)
    ap.add_argument("--notify", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    now_cst = dt.datetime.now()
    if args.slot == "auction":
        return _run_auction_slot(args, now_cst)
    today_str = now_cst.strftime("%Y-%m-%d")
    if args.date:
        trade_date = args.date
    elif args.slot == "eod":
        trade_date = _wait_for_fresh_sfc(today_str, args.wait_fresh_min)
        if trade_date < today_str:
            print(f"[ABORT] SFC still stale ({trade_date} < {today_str}) after {args.wait_fresh_min}m; skip push.", file=sys.stderr)
            return 2
    else:
        trade_date = latest_sfc_date()

    state = _load_state()
    prev_same_day = (state.get("trade_date") == trade_date)
    if args.slot == "eod" and prev_same_day and state.get("eod_pushed") and not args.force and not args.dry_run:
        print(f"[SKIP] EOD already pushed for {trade_date}.", flush=True)
        return 0

    ov_cutoff = now_cst.strftime("%Y-%m-%d %H:%M:%S") if (args.slot == "morning" and not args.date) else None
    store = Final221DataStore(target_dates=[trade_date], load_text_sources=True, overnight_cutoff_ts=ov_cutoff)
    pkt = store.build_packet(trade_date, section_id=f"#LIVE_{args.slot.upper()}", anonymize=True)

    if args.slot == "morning" and prev_same_day and state.get("morning_pushed") and not args.force and not args.dry_run:
        print(f"[SKIP] Morning report already pushed for {trade_date}.", flush=True)
        return 0

    valid_ids = set(store.l3_map.keys())
    name_to_id = {v["l3"]: k for k, v in store.l3_map.items()}
    name_to_id.update({v["label"]: k for k, v in store.l3_map.items()})

    parsed, raw_out, elapsed = _call_ai_analyst(pkt["packet_text"], valid_ids, name_to_id)
    if parsed is None:
        print(f"[FAIL] AI parse failed ({elapsed}s): {raw_out[:200]}", file=sys.stderr)
        return 1

    prev_bull = state.get("bullish_tracks", []) if prev_same_day else []
    radar, pre_grade, dip_ready, sell_alerts = None, None, [], []
    try:
        mats = load_daily_matrices(start_date="2026-06-01")
        lid1 = parsed["bullish_tracks"][0]
        radar = compute_eod_radar(mats, trade_date, store.l3_map[lid1]["l3"], store.l3_map[lid1]["l1"])
        pre_grade = classify_action(radar, t1_gap=None)
        dip_ready = update_and_check_dip_queue(mats, trade_date, new_defer_item=None, write_disk=(args.slot == "eod" and not args.dry_run))
        sell_alerts = update_and_check_hold_watch(mats, trade_date, new_buy_item=None, write_disk=(args.slot == "eod" and not args.dry_run))
    except Exception as _exc:
        print(f"[WARN] anti_corr_radar skipped: {_exc}", file=sys.stderr)

    feishu_msg = format_feishu_message(
        trade_date, args.slot, parsed, store.l3_map, pkt["out_of_pool_highs"],
        prev_bull=prev_bull, pre_grade=pre_grade, dip_ready=dip_ready, sell_alerts=sell_alerts,
    )
    bullish_names_now = [store.l3_map[x]["l3"] for x in parsed["bullish_tracks"]]
    stock_hint, sector_picks = "", []
    try:
        stock_hint, sector_picks = build_sector_stock_hint(bullish_names_now[:3], trade_date, args.slot, live_gaps=None)
        if stock_hint:
            feishu_msg = feishu_msg + "\n\n" + stock_hint
    except Exception as _exc:
        print(f"[WARN] sector_stock_picker skipped in {args.slot}: {_exc}", file=sys.stderr)
    if not args.dry_run:
        upsert_ledger_entry(trade_date, parsed["bullish_tracks"], parsed["avoid_tracks"], store.l3_map, args.slot, now_cst.strftime("%Y-%m-%d %H:%M:%S"))
    fs_15d, md_15d = build_15d_table_blocks(store, trade_date, n_days=15)
    feishu_msg = feishu_msg + "\n\n" + fs_15d
    sig = hashlib.sha256(feishu_msg.encode("utf-8")).hexdigest()[:16]
    rec = {
        "trade_date": trade_date, "slot": args.slot, "ran_at": now_cst.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": elapsed, "rss_mb": round(get_rss_mb(), 1), "sig": sig,
        "overnight_zs_count": pkt["overnight_zs_count"], "last_packet_bytes": pkt["byte_len"],
        "bullish_tracks": parsed["bullish_tracks"],
        "bullish_names": [store.l3_map[x]["l3"] for x in parsed["bullish_tracks"]],
        "avoid_tracks": parsed["avoid_tracks"],
        "avoid_names": [store.l3_map[x]["l3"] for x in parsed["avoid_tracks"]],
        "core_contradiction": parsed["core_contradiction"],
        "next_day_anchor": parsed["next_day_anchor"],
        "out_of_pool_highs": pkt["out_of_pool_highs"],
        "radar": radar,
        "pre_grade": pre_grade,
        "sector_picks": sector_picks,
        "feishu_msg": feishu_msg,
        "eod_pushed": True if (args.slot == "eod" and args.notify and not args.dry_run) else bool(prev_same_day and state.get("eod_pushed")),
        "morning_pushed": True if (args.slot == "morning" and args.notify and not args.dry_run) else bool(prev_same_day and state.get("morning_pushed")),
    }
    if args.dry_run:
        print(f"[DRY-RUN OK] date={trade_date} slot={args.slot} elapsed={elapsed}s rss={rec['rss_mb']}MB\n{'='*50}\n{feishu_msg}\n{'='*50}")
        return 0

    _atomic_write_json(ARCHIVE_DIR / f"{trade_date}_{args.slot}.json", rec)
    if args.notify:
        ok = _push_feishu(feishu_msg)
        if not ok:
            return 3
    _atomic_write_json(STATE_JSON, rec)
    if args.slot == "eod":
        try:
            settle_open_records(dry_run=False)
            build_30d_report_md(n_days=30)
        except Exception as _exc:
            print(f"[WARN] live_forward_ledger settle skipped: {_exc}", file=sys.stderr)
    elif args.slot == "morning":
        try:
            _dispatch_top3_to_research(today_str, rec["bullish_names"], rec["bullish_tracks"], store.l3_map)
        except Exception as _exc:
            print(f"[WARN] research dispatch skipped: {_exc}", file=sys.stderr)
    print(f"[DONE] date={trade_date} slot={args.slot} bull={rec['bullish_names']} elapsed={elapsed}s rss={rec['rss_mb']}MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
