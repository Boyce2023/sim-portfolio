#!/opt/homebrew/bin/python3.13
"""Atomically merge classified robotics facts + objective 987-stock tape co-movement into stock_subsector_kb.json."""
from __future__ import annotations
import fcntl, json, sys
from pathlib import Path

REPO = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = REPO / "sim-portfolio/data"
sys.path.insert(0, str(REPO / "sim-portfolio/scripts"))
import stock_subsector_kb_ops as kb_ops

def main() -> None:
    ev_rows = json.loads((DATA / "robotics_600_evidence_20261213.json").read_text(encoding="utf-8"))["rows"]
    ev_lu = {r["code6"]: r for r in ev_rows}
    tape = json.loads((DATA / "robotics_987_tape_comovement.json").read_text(encoding="utf-8"))
    cache = json.loads((DATA / "robotics_600_classified_cache.json").read_text(encoding="utf-8")) if (DATA / "robotics_600_classified_cache.json").exists() else {}

    with open(kb_ops.LOCK_PATH, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        kb = kb_ops.load_kb()
        deep_set = {k for k, v in kb["stocks"].items() if v.get("revenue_note") or v.get("customers")}
        now_s = kb_ops._now_str()
        for c6, r in ev_lu.items():
            prev = kb["stocks"].get(c6, {})
            item = cache.get(c6, {})
            tp = tape.get(c6, {})
            # Only write stocks that are already in KB OR have classified facts OR high tape co-movement
            if not item and c6 not in deep_set:
                continue
            rec = {
                **prev,
                "code6": c6, "name": r.get("name", prev.get("name", c6)), "theme_l1": "人形机器人",
                "sw2": r.get("sw2", prev.get("sw2", "")), "mcap_yi": r.get("mcap_yi", 0.0),
                "px_5m": r.get("px", {}).get("ret_5m", 0.0), "px_1m": r.get("px", {}).get("ret_1m", 0.0),
                "px_dec": r.get("px", {}).get("ret_dec", 0.0), "avg_amt_1m": r.get("px", {}).get("avg_amt_1m", 0.0),
                "rob_ex_corr_5m": tp.get("rob_ex_corr_5m", 0.0), "rob_ex_corr_1m": tp.get("rob_ex_corr_1m", 0.0),
                "rob_top15_mean_pct": tp.get("rob_top15_mean_pct", 0.0), "rob_top15_zt": tp.get("rob_top15_zt", 0),
                "zsxq_primary": r.get("zsxq_primary", ""), "em_boards": r.get("em_boards", []),
                "updated_at": now_s,
            }
            if item:
                # Store preliminary screen label clearly as draft until full 987+tape synthesis!
                rec["prelim_tier"] = str(item.get("orthodoxy_tier", ""))
                rec["real_market_narrative"] = str(item.get("real_market_narrative", ""))
                rec["sub_link_std"] = str(item.get("sub_link_l2", ""))
                if c6 not in deep_set:
                    rec["sub_link_l2"] = str(item.get("sub_link_l2", ""))
                    rec["exact_part_work"] = str(item.get("exact_part_work", ""))
                    rec["revenue_stage"] = str(item.get("revenue_stage", "零收入或未披露"))
                    rec["main_business"] = " | ".join(r.get("f10_rev", [])[:2])
            kb["stocks"][c6] = rec
        kb_ops._atomic_save(kb)
        fcntl.flock(lf, fcntl.LOCK_UN)
    print(f"MERGED_SNAPSHOT: total_kb_stocks={len(kb['stocks'])} (deep_protected={len(deep_set)}, cached_facts={len(cache)})")

if __name__ == "__main__":
    main()
