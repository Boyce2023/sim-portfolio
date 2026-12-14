import os, sys; assert "yfinance" not in sys.modules
"""Standalone read-only query tool for Buwen's 82-Track Front-Sight Roster."""

import argparse
import json
from pathlib import Path
from typing import Any

ROSTER_JSON = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214/frontsight_live_82tracks_20261214.json")


def match_tracks(tracks: list[dict[str, Any]], kw: str) -> list[dict[str, Any]]:
    q = kw.strip().lower()
    exact = [t for t in tracks if q in (t["l2_id"].lower(), t["l2_name"].lower())]
    if exact:
        return exact
    l2_prefix = [t for t in tracks if t["l2_name"].lower().startswith(q)]
    if l2_prefix:
        return l2_prefix
    l1_hit = [t for t in tracks if q in t["l1_name"].lower() or q in t["l1_id"].lower()]
    if l1_hit:
        return l1_hit
    l2_hit = [t for t in tracks if q in t["l2_name"].lower() or q in t["l2_id"].lower()]
    if l2_hit:
        return l2_hit
    return [t for t in tracks if any(q in (s.get("pitch", "") + s.get("name", "") + s.get("code6", "")).lower() for s in t.get("youzi_top5", []) + t.get("whitehorse_top2", []))]


def fmt_stock(s: dict[str, Any], idx: int) -> str:
    def_str = "是" if s.get("defected_flag") else "否"
    return (
        f"  {idx}. {s['code6']} {s['name']} | Elo:{s['wave_elo']:.1f} | "
        f"领涨:{s['lead_cnt']}波 缺席:{s['miss_streak']}波 变心:{def_str} | "
        f"流值:{s['float_mv_yi']:.1f}亿 公募:{s['fund_full_cnt']}家 涨停60d:{s['zt_cnt_60d']}次 | "
        f"{s['pitch']}"
    )


def print_track(t: dict[str, Any]) -> None:
    print(f"\n=== [{t['l1_name']}] {t['l2_name']} ({t['l2_id']}) | 历史波次:{t.get('n_waves', 0)} ===")
    print("【赛道A 游资中腰弹性活龙 Top 5（五洲新春/北特档）】")
    for i, s in enumerate(t.get("youzi_top5", []), 1):
        print(fmt_stock(s, i))
    if not t.get("youzi_top5"):
        print("  (暂无符合游资中腰活龙条件的标的)")
    print("【赛道B 机构大白马参考 Top 2（拓普/绿的档）】")
    for i, s in enumerate(t.get("whitehorse_top2", []), 1):
        print(fmt_stock(s, i))
    if not t.get("whitehorse_top2"):
        print("  (暂无大白马参考标的)")
    print("【已掉队/变心老龙警示】")
    for i, s in enumerate(t.get("demoted_warnings", []), 1):
        why = f"缺席{s['miss_streak']}波" if s.get("miss_streak", 0) >= 2 else "变心切新赛道"
        print(f"  ! {s['code6']} {s['name']} ({why}, 曾领涨{s['lead_cnt']}波, Elo:{s['wave_elo']:.1f}) | {s['pitch']}")
    if not t.get("demoted_warnings"):
        print("  (无掉队或变心老龙)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Query 82-Track Front-Sight Leader Roster")
    ap.add_argument("keyword", help="Track keyword, e.g. 机器人, 丝杠, 光模块, DeepSeek")
    ap.add_argument("--json", action="store_true", help="Output raw JSON")
    args = ap.parse_args()
    if not ROSTER_JSON.exists():
        sys.exit(f"Roster JSON not built yet: {ROSTER_JSON}")
    data = json.loads(ROSTER_JSON.read_text(encoding="utf-8"))
    hits = match_tracks(data.get("tracks", []), args.keyword)
    if not hits:
        sys.exit(f"No track matched keyword: {args.keyword}")
    if args.json:
        print(json.dumps(hits, ensure_ascii=False, indent=2))
        return
    for t in hits:
        print_track(t)


if __name__ == "__main__":
    main()
