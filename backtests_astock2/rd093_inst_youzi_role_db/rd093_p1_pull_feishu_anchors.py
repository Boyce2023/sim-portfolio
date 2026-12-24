#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD093 P1: Strictly READ-ONLY extractor of Buwen's Feishu blue text, underlines & bg5 youzi tags across all 7 sector docs."""
from __future__ import annotations
import json, re, sys
from pathlib import Path

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/scripts"))
import feishu_l3_dual_track_sync as fds

STATE_P = ROOT / "sim-portfolio/data/feishu_sector_playbook_state.json"
L3_P = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
MM_PQ = ROOT / "sim-portfolio/data/mainline_master/all_a_mainline_live_master.parquet"
OUT_JSON = ROOT / "sim-portfolio/data/mainline_master/feishu_buwen_blue_anchor_latest.json"


def main() -> None:
    import pandas as pd
    mm = pd.read_parquet(MM_PQ, columns=["code6", "name"])
    nm2c = {}
    for r in mm.itertuples(index=False):
        nm = re.sub(r"^(?:XD|XR|DR|\*?ST)", "", str(r.name or "").replace("Ａ", "A")).strip()
        if len(nm) >= 2:
            nm2c[nm] = str(r.code6).zfill(6)
    # Build fast name matcher (longest first)
    all_nms = sorted(nm2c.keys(), key=len, reverse=True)
    nm_rx = re.compile("|".join(map(re.escape, all_nms)))

    state = json.loads(STATE_P.read_text(encoding="utf-8"))
    by_code: dict[str, dict] = {}
    doc_stats = []

    for doc_name, meta in (state.get("children") or {}).items():
        doc_id = meta.get("obj_token", "")
        if not doc_id:
            continue
        blocks = fds.fetch_all_blocks(doc_id)
        by_id = {b["block_id"]: b for b in blocks}
        # Identify REAL Buwen blue-note parent pools (ONLY bullet blocks != doc_id whose children have blue text/underline)
        blue_pool_bids: set[str] = set()
        for b in blocks:
            els = fds.get_els(b)
            if any(
                (e.get("text_run") or {}).get("text_element_style", {}).get("text_color") in (4, 5)
                or bool((e.get("text_run") or {}).get("text_element_style", {}).get("underline"))
                for e in els
            ):
                pid = b.get("parent_id")
                if pid and pid != doc_id and (by_id.get(pid) or {}).get("block_type") == 12:
                    blue_pool_bids.add(pid)
                if b.get("block_type") == 12:
                    blue_pool_bids.add(b["block_id"])

        n_bg5, n_ul, n_blue, n_bg5_skip = 0, 0, 0, 0
        for b in blocks:
            els = fds.get_els(b)
            if not els:
                continue
            full_txt = fds.get_txt(b).strip()
            in_blue_pool = (b["block_id"] in blue_pool_bids) or (b.get("parent_id") in blue_pool_bids)
            for e in els:
                tr = e.get("text_run") or {}
                txt = tr.get("content") or ""
                st = tr.get("text_element_style") or {}
                tc = st.get("text_color")
                bg = st.get("background_color")
                ul = bool(st.get("underline"))
                is_blue = (tc in (4, 5))
                # Only trust bg5 inside REAL blue-note pools; skip sync-script auto-bg5 on unannotated headers
                is_bg5 = (bg == 5) and in_blue_pool
                if bg == 5 and not in_blue_pool:
                    n_bg5_skip += 1
                if not (is_bg5 or is_blue or ul):
                    continue
                if is_bg5: n_bg5 += 1
                if ul and is_blue: n_ul += 1
                if is_blue: n_blue += 1
                # Match stock names inside this styled run
                for m in nm_rx.finditer(txt):
                    nm = m.group(0)
                    c6 = nm2c[nm]
                    # Skip sector noun "机器人" falsely matching 300024
                    if nm == "机器人" and re.search(r"人形机器人|按摩机器人|AI.{0,4}机器人|机器人(?:板块|产业链|概念|电机|主题|主线|一直|行业|其实)", full_txt):
                        continue
                    rec = by_code.setdefault(c6, {
                        "code6": c6, "name": nm, "docs": [],
                        "is_bg5_youzi": False, "is_blue_underline": False, "has_blue_note": False,
                        "explicit_role": "", "blue_snippets": [],
                    })
                    if doc_name not in rec["docs"]:
                        rec["docs"].append(doc_name)
                    if is_bg5:
                        rec["is_bg5_youzi"] = True
                    if ul and is_blue:
                        rec["is_blue_underline"] = True
                    if is_blue:
                        rec["has_blue_note"] = True
                    snip = full_txt[:110]
                    if snip and snip not in rec["blue_snippets"] and len(rec["blue_snippets"]) < 3:
                        rec["blue_snippets"].append(snip)
                    # Clause-scoped context check (prevents cross-clause / negation false triggers)
                    if is_bg5:
                        rec["explicit_role"] = "YOUZI"
                    elif is_blue:
                        pos = full_txt.find(nm)
                        sent = next((s for s in re.split(r"[。！？；\n]", full_txt) if nm in s), full_txt)
                        clause = next((c for c in re.split(r"[，,]", sent) if nm in c), sent)
                        pre = clause[: max(0, clause.find(nm))]
                        if re.search(r"机游共振|半机构半游资|机构会配置.*游资|也有游资参与", sent):
                            rec["explicit_role"] = "HYBRID"
                        elif re.search(r"没什么游资|没有游资|非游资|不是游资", sent):
                            if re.search(r"机构|白马|大票|中军", sent):
                                rec["explicit_role"] = "INST"
                        elif re.search(r"游资票|游资股|妖股|小票弹性|情绪龙|连板", pre):
                            rec["explicit_role"] = "YOUZI"
                        elif re.search(r"机构票|唯一机构|机构持股多|机构大票|中军|白马", pre):
                            if rec["explicit_role"] != "HYBRID":
                                rec["explicit_role"] = "INST"
        doc_stats.append({"doc": doc_name, "blocks": len(blocks), "blue_pools": len(blue_pool_bids), "bg5_kept": n_bg5, "bg5_script_skipped": n_bg5_skip, "ul_runs": n_ul, "blue_runs": n_blue})
        print(f"  [READ] {doc_name:14s} | blocks={len(blocks):4d} | bg5_kept={n_bg5:3d} (skip={n_bg5_skip:3d}) | ul={n_ul:3d} | blue={n_blue:3d}", flush=True)

    # Also summarize research blue_draft across sector_v4_library_20261223
    n_yz = sum(1 for v in by_code.values() if v["is_bg5_youzi"] or v["explicit_role"] == "YOUZI")
    n_inst = sum(1 for v in by_code.values() if v["explicit_role"] == "INST")
    n_ul_tot = sum(1 for v in by_code.values() if v["is_blue_underline"])
    out = {
        "updated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": "READ-ONLY pull of all 7 Feishu sector playbooks (zero doc writes)",
        "summary": {"total_stocks_tagged": len(by_code), "youzi_anchor": n_yz, "inst_anchor": n_inst, "blue_underline": n_ul_tot},
        "doc_stats": doc_stats,
        "by_code": by_code,
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {OUT_JSON.name}: total={len(by_code)} stocks | youzi_anchor={n_yz} | inst_anchor={n_inst} | blue_underline={n_ul_tot}")


if __name__ == "__main__":
    main()
