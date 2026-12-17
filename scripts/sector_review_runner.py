#!/opt/homebrew/bin/python3.13
"""Unified A-share sector review runner (Buwen 2026-12-17 permanent CLI).
Subcommands:
  sync-done : Read latest Feishu blue underlines -> sync header + append missing underlined rows to table (dual-guard) + optional L3 patch.
  prep-next : Dump L3 + Feishu existing pool + 60d market-neutral excess corr vs competing themes + optional Tonghuashun auto-browse.
"""
import argparse, json, re, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim-portfolio/scripts"))
import feishu_l3_dual_track_sync as fs

DOC_DEFAULT = "SQsHdt21XofLSOxuk0JcI9lonnf"
KB_PATH = ROOT / "sim-portfolio/data/stock_subsector_kb.json"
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
        cn = re.sub(r"-[UW]$", "", str(n))
        nmap.setdefault(cn, str(c).zfill(6))
    return nmap, notes, l3


def fmt_disp(name, code):
    c = str(code or "").zfill(6) if code else ""
    if c.startswith(fs.BSE_PREFIXES): return f"{name}北"
    if c.startswith("688"): return f"{name}688"
    if c.startswith("301"): return f"{name}301"
    if c.startswith("300"): return f"{name}300"
    return name


def parse_underlined_names(blocks, pid):
    by_id = {b["block_id"]: b for b in blocks}
    pb = by_id[pid]
    raw = []
    for cid in pb.get("children", []):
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
    nmap, notes, _ = load_name_map()
    disps, append_rows = [], []
    # Collect existing table display names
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
        disps.append(disp)
        if nm not in existing_txt:
            append_rows.append({"disp": disp, "code": c, "note": notes.get(c, f"{args.seg}核心补录")})
    print(f"[PARSED] seg={args.seg} bid={bid} underlined={disps} missing_in_table={[x['disp'] for x in append_rows]}")
    if args.dry_run: return
    # Track B: patch table only if appends or removals exist
    rm_list = [x.strip() for x in (args.remove_table or "").split(",") if x.strip()]
    if append_rows or rm_list:
        spec = {"doc_id": args.doc, "lock_headers": [bid] + lock_ids[:12], "tables": [{"bid": bid, "seg": args.seg, "remove_names": rm_list, "append_rows": append_rows}]}
        tf = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(spec, tf, ensure_ascii=False); tf.close()
        fs.cmd_patch_table(argparse.Namespace(spec_json=tf.name))
    # Track C: sync collapsed first-line black text
    fs.cmd_sync_header(argparse.Namespace(doc=args.doc, bid=bid, title=args.seg, stocks=",".join(disps), lock_headers=",".join(lock_ids[:12])))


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
    print(f"L3 ({len(seg_obj['codes'])}): {seg_obj['codes']}\nFEISHU ({len(tb_rows)}): {tb_rows}")
    if args.browse_codes:
        subprocess.run([sys.executable, str(THS_SCRIPT), "--codes", args.browse_codes], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("sync-done")
    p1.add_argument("--doc", default=DOC_DEFAULT); p1.add_argument("--seg", required=True)
    p1.add_argument("--remove-table", default=""); p1.add_argument("--dry-run", action="store_true")
    p1.set_defaults(fn=cmd_sync_done)
    p2 = sub.add_parser("prep-next")
    p2.add_argument("--doc", default=DOC_DEFAULT); p2.add_argument("--l1", required=True); p2.add_argument("--seg", required=True)
    p2.add_argument("--browse-codes", default="")
    p2.set_defaults(fn=cmd_prep_next)
    a = ap.parse_args(); a.fn(a)
