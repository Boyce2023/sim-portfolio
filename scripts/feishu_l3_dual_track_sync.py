#!/opt/homebrew/bin/python3.13
"""Dual-track L3 DB & Feishu surgical sync tool (Buwen 2026-12-16 v2 SOP).

Track A: Local L3 (`l3_core_pools_latest.json`) audited by correlation + primary L1 + parity gate.
Track B: Feishu tables keep ONLY (original rows - moved/removed) + (Buwen underlined/explicit adds).
Track C: Feishu bullet headers sync ONLY black text to Buwen's blue-underlined stocks.
Dual Guard: Scoped byte-exact on touched bullets/headers + Global subset on doc blue/comments.
"""
import argparse, copy, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
L3_PATH = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
PQ_PATH = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
VERIFY_SCRIPT = ROOT / "sim-portfolio/scripts/verify_10src_core_pool_parity.py"

sys.path.insert(0, str(ROOT / "news-dashboard"))
import feishu_wiki as fw

R = fw._run
BSE_PREFIXES = ("920", "83", "87", "88", "43")


def fetch_tx_quotes(codes):
    out, qs = {}, []
    for c in codes:
        c6 = str(c).zfill(6)
        mkt = "bj" if c6.startswith(BSE_PREFIXES) else ("sh" if c6.startswith(("6", "9")) else "sz")
        qs.append(mkt + c6)
    if not qs:
        return out
    raw = urllib.request.urlopen("http://qt.gtimg.cn/q=" + ",".join(qs), timeout=12).read().decode("gbk", errors="ignore")
    for line in raw.strip().splitlines():
        if "=" not in line:
            continue
        p = line.split("=", 1)[1].strip('";').split("~")
        if len(p) >= 46:
            try:
                out[p[2]] = {"name": p[1], "price": float(p[3] or 0), "mcap": round(float(p[45] or 0))}
            except Exception:
                pass
    return out


def fetch_all_blocks(doc_id):
    all_b, pt = [], None
    while True:
        url = f"/docx/v1/documents/{doc_id}/blocks?page_size=500" + (f"&page_token={pt}" if pt else "")
        r = fw.api(url, method="GET").get("data", {})
        all_b.extend(r.get("items", []))
        if not r.get("has_more"):
            break
        pt = r.get("page_token")
    return all_b


def get_els(b):
    ek = next((k for k in ("text", "heading1", "heading2", "heading3", "bullet") if k in b), None)
    return b[ek].get("elements", []) if ek else []


def get_txt(b):
    return "".join(e.get("text_run", {}).get("content", "") for e in get_els(b))


def sanitize_el(el):
    if "text_run" not in el:
        return copy.deepcopy(el)
    tr = el["text_run"]
    st = tr.get("text_element_style") or {}
    clean_st = {k: st[k] for k in ("bold", "italic", "strikethrough", "underline", "inline_code", "text_color", "background_color") if st.get(k) not in (None, False)}
    out = {"text_run": {"content": tr.get("content", "")}}
    if clean_st:
        out["text_run"]["text_element_style"] = clean_st
    return out


def snapshot_dual_guard(blocks, scoped_parent_ids=None, lock_header_ids=None):
    scoped_set = set(scoped_parent_ids or [])
    by_id = {b["block_id"]: b for b in blocks}
    global_blue_ids, global_cmt_ids, scoped_exact, headers_exact, tables = set(), set(), {}, {}, {}
    for b in blocks:
        bid, pid = b["block_id"], b.get("parent_id", "")
        if b.get("block_type") == 31:
            tables[pid] = (bid, b["table"]["property"]["row_size"], b["table"]["property"]["column_size"])
        els = get_els(b)
        is_prot, runs = False, []
        for e in els:
            tr = e.get("text_run", {})
            st = tr.get("text_element_style", {})
            col, ul, cmts = st.get("text_color"), bool(st.get("underline")), tuple(st.get("comment_ids") or [])
            if col in (4, 5) or ul or cmts:
                is_prot = True
            global_cmt_ids.update(cmts)
            runs.append((tr.get("content", ""), col, ul, bool(st.get("bold")), cmts))
        if is_prot:
            global_blue_ids.add(bid)
            if pid in scoped_set or bid in scoped_set:
                scoped_exact[bid] = (pid, tuple(runs))
    for hid in (lock_header_ids or []):
        if hid in by_id:
            headers_exact[hid] = get_txt(by_id[hid])
    return {"blue_ids": global_blue_ids, "cmt_ids": global_cmt_ids, "scoped": scoped_exact, "headers": headers_exact, "tables": tables, "by_id": by_id}


def assert_dual_guard(before, after, check_tables_unchanged=None):
    blue_sub = before["blue_ids"].issubset(after["blue_ids"])
    cmt_sub = before["cmt_ids"].issubset(after["cmt_ids"])
    scoped_ok = (before["scoped"] == after["scoped"])
    hdrs_ok = (before["headers"] == after["headers"])
    tbl_ok = True
    if check_tables_unchanged:
        tbl_ok = all(before["tables"].get(pid) == after["tables"].get(pid) for pid in check_tables_unchanged)
    summary = {
        "GLOBAL_BLUE_SUBSET": blue_sub,
        "GLOBAL_CMTS_SUBSET": cmt_sub,
        "SCOPED_PROTECTED_EXACT": scoped_ok,
        "LOCKED_HEADERS_EXACT": hdrs_ok,
        "TABLES_UNCHANGED": tbl_ok,
        "blue_before": len(before["blue_ids"]),
        "blue_after": len(after["blue_ids"]),
        "cmts": sorted(after["cmt_ids"]),
    }
    print("DUAL_GUARD:", json.dumps(summary, ensure_ascii=False))
    if not (blue_sub and cmt_sub and scoped_ok and hdrs_ok and tbl_ok):
        raise RuntimeError(f"DUAL_GUARD_FAILED: {summary}")


def cmd_audit_cands(args):
    import pandas as pd
    l3 = json.load(open(L3_PATH, encoding="utf-8"))
    bench_segs = set(args.bench_segs.split(",")) if args.bench_segs else None
    bench = set()
    for s in l3["l1_segments"].get(args.l1, []):
        if bench_segs is None or s["seg"] in bench_segs:
            bench.update(s["codes"])
    cands = [c.strip().zfill(6) for c in args.cands.split(",") if c.strip()]
    other_l1 = {c: [] for c in cands}
    for l1, segs in l3["l1_segments"].items():
        if l1 == args.l1:
            continue
        for s in segs:
            for code in s["codes"]:
                if code in other_l1:
                    other_l1[code].append(f"{l1}/{s['seg']}")
    need = bench | set(cands)
    df = pd.read_parquet(PQ_PATH, columns=["code6", "date", "ret"])
    dates = sorted(df["date"].unique())[-125:]
    df = df[df["date"].isin(dates) & df["code6"].isin(need)]
    piv = df.pivot_table(index="date", columns="code6", values="ret").sort_index()
    idx_ret = piv[[c for c in bench if c in piv.columns]].mean(axis=1)
    quotes = fetch_tx_quotes(cands)
    print(f"AUDIT L1={args.l1} bench_n={len(bench)} latest_dt={piv.index[-1]}")
    for c in cands:
        q = quotes.get(c, {})
        if c.startswith(BSE_PREFIXES):
            print(f"  {c} {q.get('name','?'):<5} mcap={q.get('mcap',0):4d}亿 | BSE_BLOCK_L3 | otherL1={other_l1[c]}")
            continue
        s = piv[c] if c in piv.columns else pd.Series(dtype=float)
        c20, c60, c120 = (s.tail(w).corr(idx_ret.tail(w)) if len(s) else float("nan") for w in (20, 60, 120))
        ol1 = ",".join(other_l1[c]) or "PURE"
        print(f"  {c} {q.get('name','?'):<5} mcap={q.get('mcap',0):4d}亿 | corr 20/60/120d={c20:+.2f}/{c60:+.2f}/{c120:+.2f} | otherL1={ol1}")


def cmd_inspect_blue(args):
    blocks = fetch_all_blocks(args.doc)
    by_id = {b["block_id"]: b for b in blocks}
    parents = {}
    for b in blocks:
        els = get_els(b)
        has_bu = any(e.get("text_run", {}).get("text_element_style", {}).get("text_color") in (4, 5) or e.get("text_run", {}).get("text_element_style", {}).get("underline") for e in els)
        if has_bu:
            parents.setdefault(b["parent_id"], []).append(b)
    print(f"DOC={args.doc} total_blocks={len(blocks)} blue_parents={len(parents)}")
    for pid, kids in parents.items():
        if args.bid and pid != args.bid:
            continue
        pb = by_id.get(pid, {})
        tbl_rows = next((by_id[k]["table"]["property"]["row_size"] - 1 for k in pb.get("children", []) if by_id.get(k, {}).get("block_type") == 31), None)
        print(f"\n[{pid}] table_rows={tbl_rows} | HDR={get_txt(pb)}")
        for kb in kids:
            uls = [e["text_run"]["content"] for e in get_els(kb) if e.get("text_run", {}).get("text_element_style", {}).get("underline") and e.get("text_run", {}).get("text_element_style", {}).get("text_color") in (4, 5)]
            print(f"  BLUE {kb['block_id']}: {get_txt(kb)[:95]}")
            if uls:
                print(f"    UNDERLINED: {uls}")


def cmd_sync_header(args):
    lock_ids = [x for x in (args.lock_headers or "").split(",") if x and x != args.bid]
    before = snapshot_dual_guard(fetch_all_blocks(args.doc), scoped_parent_ids=[args.bid], lock_header_ids=lock_ids)
    old_hdr = get_txt(before["by_id"][args.bid])
    if args.bid in before["blue_ids"]:
        raise RuntimeError(f"ABORT: target bullet {args.bid} itself has blue/underline/comment!")
    stocks_str = "、".join(s.strip() for s in args.stocks.split(",") if s.strip())
    res = fw.api(f"/docx/v1/documents/{args.doc}/blocks/{args.bid}", {"update_text_elements": {"elements": [R(f"{args.title}：", bold=True), R(stocks_str)]}}, method="PATCH")
    if res.get("code") != 0:
        raise RuntimeError(f"sync-header PATCH failed: {res}")
    after = snapshot_dual_guard(fetch_all_blocks(args.doc), scoped_parent_ids=[args.bid], lock_header_ids=lock_ids)
    assert_dual_guard(before, after, check_tables_unchanged=[args.bid])
    print(f"HDR_SYNCED [{args.title}]\n  OLD: {old_hdr}\n  NEW: {get_txt(after['by_id'][args.bid])}")


def cmd_patch_table(args):
    spec = json.load(open(args.spec_json, encoding="utf-8"))
    doc_id = spec["doc_id"]
    ops = spec["tables"]
    scoped = [o["bid"] for o in ops]
    locks = spec.get("lock_headers") or scoped
    before = snapshot_dual_guard(fetch_all_blocks(doc_id), scoped_parent_ids=scoped, lock_header_ids=locks)
    by_id = before["by_id"]
    for idx, o in enumerate(ops):
        bid, seg = o["bid"], o["seg"]
        kids = fw.api(f"/docx/v1/documents/{doc_id}/blocks/{bid}/children?page_size=50", method="GET").get("data", {}).get("items", [])
        tis = [i for i, k in enumerate(kids) if k.get("block_type") == 31]
        if len(tis) != 1:
            raise RuntimeError(f"Expected 1 table under {seg} ({bid}), got {tis}")
        ti = tis[0]
        tb = by_id[kids[ti]["block_id"]]
        prop = tb["table"]["property"]
        rn, cn, cids = prop["row_size"], prop["column_size"], tb["children"]
        rm_names, upd_notes = set(o.get("remove_names", [])), o.get("update_notes", {})
        kept, seen_names = [], ""
        for r in range(rn):
            rc = [[sanitize_el(e) for p in by_id[cids[r * cn + c]].get("children", []) for e in get_els(by_id[p])] or [R("")] for c in range(cn)]
            if r == 0:
                kept.append(rc)
                continue
            c0 = "".join(e.get("text_run", {}).get("content", "") for e in rc[0])
            if any(x in c0 for x in rm_names):
                continue
            disp = c0.split(". ", 1)[1] if ". " in c0 else c0
            for k_nm, new_n in upd_notes.items():
                if k_nm in disp:
                    rc[3] = [R(new_n)]
            seen_names += disp + " "
            n_i = len(kept)
            rc[0] = [R(f"{n_i}. {disp}", bold=(n_i <= 3))]
            kept.append(rc)
        appends = [x for x in o.get("append_rows", []) if x["disp"].rstrip("0123456789北") not in seen_names]
        quotes = fetch_tx_quotes([x["code"] for x in appends if "code" in x and not x.get("mcap")])
        for x in appends:
            mcap = x.get("mcap") or quotes.get(x.get("code", ""), {}).get("mcap", 0)
            n_i = len(kept)
            kept.append([[R(f"{n_i}. {x['disp']}", bold=(n_i <= 3))], [R(f"{mcap}亿")], [R("新增补录", color=7)], [R(x["note"])]])
        desc, cnt, ncids = [], [0], []
        def nid():
            cnt[0] += 1
            return f"dt{idx}_{cnt[0]}"
        tid = nid()
        desc.append({"block_id": tid, "block_type": 31, "table": {"property": {"row_size": len(kept), "column_size": cn, "header_row": True, "column_width": prop.get("column_width") or [155, 75, 165, 255]}}, "children": ncids})
        for rc in kept:
            for cels in rc:
                cid, pid = nid(), nid()
                ncids.append(cid)
                desc.extend([{"block_id": cid, "block_type": 32, "table_cell": {}, "children": [pid]}, {"block_id": pid, "block_type": 2, "text": {"elements": cels, "style": {}}}])
        if fw.api(f"/docx/v1/documents/{doc_id}/blocks/{bid}/descendant", {"children_id": [tid], "index": ti + 1, "descendants": desc}).get("code") != 0:
            raise RuntimeError(f"Insert table failed {seg}")
        if fw.api(f"/docx/v1/documents/{doc_id}/blocks/{bid}/children/batch_delete", {"start_index": ti, "end_index": ti + 1}, method="DELETE").get("code") != 0:
            raise RuntimeError(f"Delete old table failed {seg}")
        print(f"[TABLE_SYNCED] {seg} kept_above={ti} rows={rn-1}->{len(kept)-1}")
        time.sleep(0.25)
    after = snapshot_dual_guard(fetch_all_blocks(doc_id), scoped_parent_ids=scoped, lock_header_ids=locks)
    assert_dual_guard(before, after)


def cmd_patch_l3(args):
    spec = json.load(open(args.spec_json, encoding="utf-8"))
    l3_real = Path(os.path.realpath(L3_PATH))
    l3 = json.load(open(l3_real, encoding="utf-8"))
    for op in spec["ops"]:
        s = next(x for x in l3["l1_segments"][op["l1"]] if x["seg"] == op["seg"])
        bn = s.setdefault("biz_notes", {})
        for c in op.get("remove", []):
            c6 = str(c).zfill(6)
            if c6 in s["codes"]:
                s["codes"].remove(c6)
            bn.pop(c6, None)
        for it in op.get("add", []):
            c6 = str(it["code"]).zfill(6)
            if c6.startswith(BSE_PREFIXES):
                raise RuntimeError(f"BSE code {c6} blocked from L3 JSON!")
            if c6 not in s["codes"]:
                s["codes"].append(c6)
            if it.get("note"):
                bn[c6] = it["note"]
        print(f"[L3_SYNCED] {op['l1']}/{op['seg']} n={len(s['codes'])}")
    json.dump(l3, open(l3_real, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    res = subprocess.run([sys.executable, str(VERIFY_SCRIPT), "--json"], capture_output=True, text=True, check=True)
    print("PARITY:", res.stdout.strip())


def main():
    ap = argparse.ArgumentParser(description="L3 + Feishu Dual-Track Surgical Sync CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("audit-cands"); p1.add_argument("--l1", required=True); p1.add_argument("--bench-segs", default=""); p1.add_argument("--cands", required=True); p1.set_defaults(fn=cmd_audit_cands)
    p2 = sub.add_parser("inspect-blue"); p2.add_argument("--doc", required=True); p2.add_argument("--bid", default=""); p2.set_defaults(fn=cmd_inspect_blue)
    p3 = sub.add_parser("sync-header"); p3.add_argument("--doc", required=True); p3.add_argument("--bid", required=True); p3.add_argument("--title", required=True); p3.add_argument("--stocks", required=True); p3.add_argument("--lock-headers", default=""); p3.set_defaults(fn=cmd_sync_header)
    p4 = sub.add_parser("patch-table"); p4.add_argument("--spec-json", required=True); p4.set_defaults(fn=cmd_patch_table)
    p5 = sub.add_parser("patch-l3"); p5.add_argument("--spec-json", required=True); p5.set_defaults(fn=cmd_patch_l3)
    args = ap.parse_args(); args.fn(args)


if __name__ == "__main__":
    main()
