#!/opt/homebrew/bin/python3.13
"""Unified A-share sector review runner (Buwen 2026-12-17 permanent CLI v2).
Subcommands:
  sync-done : Feishu blue-underline sync (table+header dual-guard) + Local L3 gap audit + parking lot write + Track-A dispatch block.
  prep-next : Dump L3 + Feishu existing pool + cross-sector parking lot hits for upcoming seg + optional Tonghuashun auto-browse.
  park      : Record non-L3 / cross-sector / pending-audit stocks into l3_review_parking_lot.json.
  audit-l3  : Print pending_l3_audit & cross-sector parking summary across all reviewed subsectors.
"""
import argparse, json, re, subprocess, sys, tempfile
from datetime import datetime
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim-portfolio/scripts"))
import feishu_l3_dual_track_sync as fs

DOC_DEFAULT = "SQsHdt21XofLSOxuk0JcI9lonnf"
KB_PATH = ROOT / "sim-portfolio/data/stock_subsector_kb.json"
PARK_PATH = ROOT / "sim-portfolio/data/mainline_master/l3_review_parking_lot.json"
THS_SCRIPT = ROOT / "sim-portfolio/scripts/ths_recent_browse.py"


def load_name_map():
    l3 = json.load(open(fs.L3_PATH, encoding="utf-8"))
    kb = json.load(open(KB_PATH, encoding="utf-8")).get("stocks", {})
    nmap, notes = {}, {}
    for _, segs in l3["l1_segments"].items():
        for s in segs:
            notes.update(s.get("biz_notes", {}))
    for c, v in kb.items():
        if v.get("name"):
            nmap[re.sub(r"-[UW]$", "", v["name"])] = c
    pq = pd.read_parquet(fs.PQ_PATH, columns=["code6", "name"]).drop_duplicates("code6", keep="last")
    for c, n in zip(pq["code6"], pq["name"]):
        nmap.setdefault(re.sub(r"-[UW]$", "", str(n)), str(c).zfill(6))
    return nmap, notes, l3


def load_parking():
    if PARK_PATH.exists():
        return json.load(open(PARK_PATH, encoding="utf-8"))
    return {"schema_version": "1.0", "updated_at": "", "items": []}


FORBIDDEN_LOSS_PAT = re.compile(r"(连亏|连续亏损|巨亏|扣非亏|负毛利|连年亏损|亏损壳|亏损|微亏|薄利|业绩差)")


def validate_no_loss_filter(new_items):
    """Hard code gate (2026-12-22): NEVER park or filter out non-ST A-shares for being loss-making."""
    pq = pd.read_parquet(fs.PQ_PATH, columns=["code6", "name", "is_st"]).drop_duplicates("code6", keep="last")
    st_set = set(pq.loc[pq["is_st"] == True, "code6"].astype(str).str.zfill(6))
    for it in new_items:
        code = str(it.get("code", "")).zfill(6)
        name = str(it.get("name", ""))
        status = str(it.get("status", ""))
        note = str(it.get("note", ""))
        is_st_or_bse = (code in st_set) or ("ST" in name.upper()) or ("退" in name) or code.startswith(fs.BSE_PREFIXES) or (".HK" in code.upper())
        if status == "parked_weak_or_st" and not is_st_or_bse:
            raise ValueError(f"FORBIDDEN_LOSS_FILTER: 非ST标的 {code} {name} 严禁使用已废止的 parked_weak_or_st 状态！仅真ST/退市可用 parked_st_delist。")
        if status in ("parked_st_delist", "parked_non_core_low_corr", "parked_weak_or_st") and not is_st_or_bse:
            if FORBIDDEN_LOSS_PAT.search(note):
                raise ValueError(f"FORBIDDEN_LOSS_FILTER: 严禁以亏损/连亏/负毛利理由停放或屏蔽非ST标的 {code} {name} (note={note})！亏损非ST正业票必须入池。")


def upsert_parking(new_items):
    validate_no_loss_filter(new_items)
    doc = load_parking()
    today = datetime.now().strftime("%Y-%m-%d")
    idx = {(x["code"], x["source_seg"]): i for i, x in enumerate(doc["items"])}
    for it in new_items:
        it["updated_at"] = today
        k = (it["code"], it["source_seg"])
        if k in idx:
            doc["items"][idx[k]] = it
        else:
            idx[k] = len(doc["items"]); doc["items"].append(it)
    doc["updated_at"] = today
    PARK_PATH.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(doc["items"])


def fmt_disp(name, code):
    c = str(code or "").zfill(6) if code else ""
    if c.startswith(fs.BSE_PREFIXES): return f"{name}北"
    if c.startswith("688"): return f"{name}688"
    if c.startswith("301"): return f"{name}301"
    if c.startswith("300"): return f"{name}300"
    return name


def parse_underlined_names(blocks, pid):
    by_id = {b["block_id"]: b for b in blocks}
    raw = []
    for cid in by_id[pid].get("children", []):
        cb = by_id.get(cid, {})
        if cb.get("block_type") == 31: continue
        for e in fs.get_els(cb):
            st = (e.get("text_run") or {}).get("text_element_style") or {}
            if st.get("underline") and st.get("text_color") in (4, 5):
                raw.append(e["text_run"].get("content", ""))
    names, seen = [], set()
    for seg in raw:
        for tok in re.split(r"[、，,\s/]+", seg.strip()):
            t = re.sub(r"(688|300|301|北)$", "", tok.strip())
            if t and t not in seen:
                seen.add(t); names.append(t)
    return names


def audit_l3_seg(l3, seg, ul_pairs, l3_add_raw=""):
    seg_codes, code_map = set(), {}
    for l1, segs in l3["l1_segments"].items():
        for s in segs:
            for c in s.get("codes", []):
                code_map.setdefault(c, []).append(s["seg"])
            if s["seg"] == seg:
                seg_codes = set(s.get("codes", []))
    gaps = []
    for nm, c in ul_pairs:
        if c and c not in seg_codes:
            gaps.append({"code": c, "name": nm, "source_seg": seg, "status": "pending_l3_audit",
                         "suggested_target_seg": seg, "note": f"Buwen划线未入本L3(现属:{code_map.get(c,[])})"})
    for tok in [x.strip() for x in l3_add_raw.split(";") if x.strip()]:
        parts = tok.split(":", 2)
        c, nm = parts[0].strip(), parts[1].strip() if len(parts) > 1 else ""
        nt = parts[2].strip() if len(parts) > 2 else "调研新增正统候选"
        if c and c not in seg_codes:
            gaps.append({"code": c, "name": nm, "source_seg": seg, "status": "pending_l3_audit",
                         "suggested_target_seg": seg, "note": nt})
    return seg_codes, gaps


def parse_park_arg(raw, seg):
    out = []
    for tok in [x.strip() for x in (raw or "").split(";") if x.strip()]:
        p = tok.split(":", 4)
        if len(p) >= 4:
            out.append({"code": p[0].strip(), "name": p[1].strip(), "source_seg": seg,
                        "status": p[2].strip(), "suggested_target_seg": p[3].strip(),
                        "note": p[4].strip() if len(p) > 4 else ""})
    return out


def cmd_sync_done(args):
    blocks = fs.fetch_all_blocks(args.doc)
    by_id = {b["block_id"]: b for b in blocks}
    target = next((b for b in blocks if fs.get_txt(b).strip().startswith(args.seg + "：") or fs.get_txt(b).strip().startswith(args.seg + ":")), None)
    if not target:
        raise RuntimeError(f"Feishu bullet not found for seg={args.seg}")
    bid = target["block_id"]
    lock_ids = [b["block_id"] for b in blocks if b.get("block_type") == 12 and "：" in fs.get_txt(b) and b["block_id"] != bid]
    ul_names = parse_underlined_names(blocks, bid)
    if not ul_names:
        raise RuntimeError(f"No blue underlined stocks found under {args.seg} ({bid})")
    nmap, notes, l3 = load_name_map()
    disps, append_rows, ul_pairs = [], [], []
    existing_txt = ""
    for cid in target.get("children", []):
        cb = by_id.get(cid, {})
        if cb.get("block_type") == 31:
            cells = cb["table"]["cells"]; cn = cb["table"]["property"]["column_size"]
            for i in range(cn, len(cells), cn):
                existing_txt += "".join(fs.get_txt(by_id.get(x, {})) for x in by_id[cells[i]].get("children", [])) + " "
    for nm in ul_names:
        c = nmap.get(nm, "")
        disp = fmt_disp(nm, c)
        disps.append(disp); ul_pairs.append((nm, c))
        if c and nm not in existing_txt:
            append_rows.append({"disp": disp, "code": c, "note": notes.get(c, f"{args.seg}核心补录")})
    seg_codes, l3_gaps = audit_l3_seg(l3, args.seg, ul_pairs, args.l3_add)
    park_items = parse_park_arg(args.park, args.seg)
    print(f"[PARSED] seg={args.seg} bid={bid} underlined={disps} missing_in_table={[x['disp'] for x in append_rows]}")
    print(f"[L3_AUDIT] seg_l3={len(seg_codes)} missing_or_add={[(g['code'], g['name']) for g in l3_gaps]} park_new={len(park_items)}")
    if args.dry_run: return
    rm_list = [x.strip() for x in (args.remove_table or "").split(",") if x.strip()]
    if append_rows or rm_list:
        spec = {"doc_id": args.doc, "lock_headers": [bid] + lock_ids[:12], "tables": [{"bid": bid, "seg": args.seg, "remove_names": rm_list, "append_rows": append_rows}]}
        tf = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(spec, tf, ensure_ascii=False); tf.close()
        fs.cmd_patch_table(argparse.Namespace(spec_json=tf.name))
    fs.cmd_sync_header(argparse.Namespace(doc=args.doc, bid=bid, title=args.seg, stocks=",".join(disps), lock_headers=",".join(lock_ids[:12])))
    if l3_gaps or park_items:
        tot = upsert_parking(l3_gaps + park_items)
        print(f"[PARKING_SAVED] added={len(l3_gaps)+len(park_items)} total_parked={tot} ({PARK_PATH})")
    if l3_gaps:
        print("[TRACK_A_DISPATCH_FOR_ASTOCK3] " + "; ".join(f"{g['code']} {g['name']}({g['note']})" for g in l3_gaps))


def cmd_prep_next(args):
    _, _, l3 = load_name_map()
    seg_obj = next(s for s in l3["l1_segments"][args.l1] if s["seg"] == args.seg)
    blocks = fs.fetch_all_blocks(args.doc)
    by_id = {b["block_id"]: b for b in blocks}
    tb_rows = []
    for b in blocks:
        if fs.get_txt(b).strip().startswith(args.seg):
            for cid in b.get("children", []):
                cb = by_id.get(cid, {})
                if cb.get("block_type") == 31:
                    cells = cb["table"]["cells"]; cn = cb["table"]["property"]["column_size"]
                    tb_rows = ["".join(fs.get_txt(by_id.get(x, {})) for x in by_id[cells[i]].get("children", [])).strip() for i in range(cn, len(cells), cn)]
    park = load_parking().get("items", [])
    hits = [f"{x['code']} {x['name']}[{x['status']} from {x['source_seg']}:{x['note'][:24]}]" for x in park if x.get("suggested_target_seg") == args.seg]
    print(f"L3 ({len(seg_obj['codes'])}): {seg_obj['codes']}\nFEISHU ({len(tb_rows)}): {tb_rows}")
    print(f"PARKING_HITS ({len(hits)}): {hits}")
    if args.browse_codes:
        subprocess.run([sys.executable, str(THS_SCRIPT), "--codes", args.browse_codes], check=True)


def cmd_park(args):
    items = parse_park_arg(args.items, args.seg)
    tot = upsert_parking(items)
    print(f"[PARKED] seg={args.seg} added={len(items)} total={tot}")


def cmd_audit_l3(args):
    _, _, l3 = load_name_map()
    all_l3 = {c for segs in l3["l1_segments"].values() for s in segs for c in s.get("codes", [])}
    park = load_parking().get("items", [])
    pend = [x for x in park if x["status"] == "pending_l3_audit" and x["code"] not in all_l3]
    cross = [x for x in park if x["status"] == "parked_cross_sector"]
    bse = [x for x in park if x["status"] == "parked_bse_or_hk"]
    weak = [x for x in park if x["status"] == "parked_weak_or_st"]
    print(f"Parking total={len(park)} | pending_l3_audit(not_in_L3)={len(pend)} | cross_sector={len(cross)} | bse_hk={len(bse)} | weak_st={len(weak)}")
    for x in pend:
        print(f"  [PEND] {x['code']} {x['name']:8s} -> {x['suggested_target_seg']} | {x['note']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("sync-done")
    p1.add_argument("--doc", default=DOC_DEFAULT); p1.add_argument("--seg", required=True)
    p1.add_argument("--remove-table", default=""); p1.add_argument("--l3-add", default=""); p1.add_argument("--park", default="")
    p1.add_argument("--dry-run", action="store_true"); p1.set_defaults(fn=cmd_sync_done)
    p2 = sub.add_parser("prep-next")
    p2.add_argument("--doc", default=DOC_DEFAULT); p2.add_argument("--l1", required=True); p2.add_argument("--seg", required=True)
    p2.add_argument("--browse-codes", default=""); p2.set_defaults(fn=cmd_prep_next)
    p3 = sub.add_parser("park")
    p3.add_argument("--seg", required=True); p3.add_argument("--items", required=True); p3.set_defaults(fn=cmd_park)
    p4 = sub.add_parser("audit-l3"); p4.set_defaults(fn=cmd_audit_l3)
    a = ap.parse_args(); a.fn(a)
