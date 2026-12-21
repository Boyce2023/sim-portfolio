#!/opt/homebrew/bin/python3.13
"""Replace old 4-col Feishu sector tables with re-screened 5-col rich tables (Dual-Guard locked)."""
import argparse, importlib, json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "news-dashboard"))
sys.path.insert(0, str(ROOT / "sim-portfolio/scripts"))
fw = importlib.import_module("feishu_wiki")
fl3 = importlib.import_module("feishu_l3_dual_track_sync")
assert_dual_guard, fetch_all_blocks, fetch_tx_quotes, get_els, snapshot_dual_guard = (
    fl3.assert_dual_guard, fl3.fetch_all_blocks, fl3.fetch_tx_quotes, fl3.get_els, fl3.snapshot_dual_guard
)
rt = importlib.import_module("rich_table_screen_specs")
BSE_PFX, SPECS, _flatten, clean_txt, load_lookups, map_5cols, parse_htmls = (
    rt.BSE_PFX, rt.SPECS, rt._flatten, rt.clean_txt, rt.load_lookups, rt.map_5cols, rt.parse_htmls
)

R = fw._run
HDR_ROBOT = ["标的与市值", "归类与联动", "原本主业与客户", "机器人做什么与真营收", "财报体量与行情"]
HDR_CONS = ["标的与市值", "归类与联动", "主业品牌与渠道壁垒", "行情波段与盈利质量", "经营阶段与财报体量"]
COL_WIDTHS = [160, 180, 420, 420, 420]


def get_underlined_only(blocks: list, bid: str) -> str:
    by_id = {b["block_id"]: b for b in blocks}
    parts = []
    for k in by_id[bid].get("children", []):
        kb = by_id.get(k, {})
        if kb.get("block_type") == 31:
            continue
        for e in get_els(kb):
            if e.get("text_run", {}).get("text_element_style", {}).get("underline"):
                parts.append(e["text_run"].get("content", ""))
    return " ".join(parts)


def screen_sector_rows(spec, parsed, n2c, seg_codes, code_segs, drv, quotes, ul_txt, keep_all=False):
    _, _, _, fseg, l3seg, kind, srcs = spec
    raw_rows, seen = [], set()
    for fn, ks, fmt in srcs:
        obj = parsed[fn]
        for k in ks:
            val = (obj.get(k.split(".", 1)[0]) or {}).get(k.split(".", 1)[1]) if "." in k else obj.get(k)
            for r in _flatten(val):
                s0 = re.sub(r"^\d+\.\s*", "", clean_txt(r[0]))
                nm = re.split(r"[\(（\s]", s0)[0].strip()
                if nm and nm not in seen:
                    seen.add(nm)
                    raw_rows.append((nm, s0, r, fmt))
    kept, dropped = [], []
    for nm, s0, r, fmt in raw_rows:
        code = n2c.get(nm)
        is_ul = bool(nm and nm in ul_txt)
        is_bse = bool(code and code.startswith(BSE_PFX))
        is_ext = is_bse or any(t in s0 for t in ("港", ".HK", "美", "欧", "日", "瑞", "德", "未上市", "非上市", "北")) or (code is None and "ST" not in nm)
        in_l3 = bool(code and code in seg_codes.get(l3seg, set()))
        other_l3 = [x for x in code_segs.get(code, []) if x != l3seg] if code else []
        drow = drv.loc[code] if (code and code in drv.index) else None
        dtag = str(drow["driver_tag"]) if drow is not None else "NO_HS"
        if not keep_all and "ST" in nm and not is_ul:
            dropped.append(f"{nm}(ST)"); continue
        if not keep_all and not is_ul and not is_ext:
            if not in_l3:
                dropped.append(f"{nm}(归{other_l3[0][:4]})" if other_l3 else f"{nm}({dtag[:6]})"); continue
            if drow is not None and dtag in ("PURE_MICROCAP_NO_SECTOR", "IDIOSYNCRATIC_NO_SECTOR") and float(drow["max_l3_ex_corr_60d"]) < 0.35:
                dropped.append(f"{nm}(原L3微盘:{float(drow['max_l3_ex_corr_250d']):+.2f})"); continue
        q = quotes.get(code, {}) if code else {}
        pm = re.search(r"[\(（]([^\)）]+)[\)）]", s0)
        mv_str = f"{q['mcap']}亿" if q.get("mcap") else (pm.group(1) if pm else "")
        atr_str = f"波幅{float(drow['atr60_pct']):.1f}%" if drow is not None else ""
        sub_meta = " · ".join(x for x in (mv_str, atr_str) if x)
        sfx = "300" if (code and code.startswith("300")) else ("301" if (code and code.startswith("301")) else ("688" if (code and code.startswith("688")) else ("北" if is_bse else "")))
        disp_nm = f"{nm}{sfx}" if (sfx and not nm.endswith(sfx)) else nm
        corr_tag = f"250日{float(drow['max_l3_ex_corr_250d']):+.2f}" if drow is not None else ("北交所" if is_bse else "海外/标杆")
        kept.append((disp_nm, sub_meta, is_ul, map_5cols(r, fmt, disp_nm, sub_meta, corr_tag)))
    return kept, dropped


def replace_one_table(doc_id: str, bid: str, kind: str, kept: list, before_blocks: list) -> list:
    before = snapshot_dual_guard(before_blocks, scoped_parent_ids=[bid], lock_header_ids=[bid])
    kids = fw.api(f"/docx/v1/documents/{doc_id}/blocks/{bid}/children?page_size=50", method="GET").get("data", {}).get("items", [])
    tis = [i for i, k in enumerate(kids) if k.get("block_type") == 31]
    if len(tis) != 1:
        raise RuntimeError(f"Expected 1 table under {bid}, found {tis}")
    ti = tis[0]
    hdrs = HDR_ROBOT if kind == "robot" else HDR_CONS
    desc, cnt, cids = [], [0], []
    def nid():
        cnt[0] += 1; return f"rt{cnt[0]}"
    tid = nid()
    desc.append({"block_id": tid, "block_type": 31, "table": {"property": {"row_size": 1 + len(kept), "column_size": 5, "header_row": True, "column_width": COL_WIDTHS}}, "children": cids})
    for h in hdrs:
        cid, pid = nid(), nid(); cids.append(cid)
        desc.append({"block_id": cid, "block_type": 32, "table_cell": {}, "children": [pid]})
        desc.append({"block_id": pid, "block_type": 2, "text": {"elements": [R(h, bold=True)], "style": {}}})
    for idx, (disp_nm, sub_meta, is_ul, cols) in enumerate(kept, 1):
        c0_els = [R(f"{idx}. {disp_nm}", bold=(idx <= 3 or is_ul))] + ([R(f"\n{sub_meta}", color=7)] if sub_meta else [])
        row_els = [c0_els] + [[R(cols[j])] for j in range(1, 5)]
        for els in row_els:
            cid, pid = nid(), nid(); cids.append(cid)
            desc.append({"block_id": cid, "block_type": 32, "table_cell": {}, "children": [pid]})
            desc.append({"block_id": pid, "block_type": 2, "text": {"elements": els, "style": {}}})
    ins = fw.api(f"/docx/v1/documents/{doc_id}/blocks/{bid}/descendant", {"children_id": [tid], "index": ti, "descendants": desc})
    if ins.get("code") != 0:
        raise RuntimeError(f"Insert new table failed on {bid}: {ins}")
    time.sleep(0.25)
    dl = fw.api(f"/docx/v1/documents/{doc_id}/blocks/{bid}/children/batch_delete", {"start_index": ti + 1, "end_index": ti + 2}, method="DELETE")
    if dl.get("code") != 0:
        raise RuntimeError(f"Delete old table failed on {bid}: {dl}")
    time.sleep(0.25)
    after_blocks = fetch_all_blocks(doc_id)
    after = snapshot_dual_guard(after_blocks, scoped_parent_ids=[bid], lock_header_ids=[bid])
    assert_dual_guard(before, after)
    return after_blocks


def widen_all_tables() -> None:
    for _, did, bid, fseg, _, _, _ in SPECS:
        kids = fw.api(f"/docx/v1/documents/{did}/blocks/{bid}/children?page_size=50", method="GET").get("data", {}).get("items", [])
        tbl = next((k for k in kids if k.get("block_type") == 31), None)
        if not tbl:
            continue
        cur = tbl["table"]["property"].get("column_width") or []
        if cur == COL_WIDTHS:
            continue
        tid = tbl["block_id"]
        for i, w in enumerate(COL_WIDTHS):
            r = fw.api(f"/docx/v1/documents/{did}/blocks/{tid}", {"update_table_property": {"column_index": i, "column_width": w}}, method="PATCH")
            if r.get("code") != 0:
                raise RuntimeError(f"Widen failed {fseg} col {i}: {r}")
            time.sleep(0.12)
        print(f"[WIDENED] {fseg} ({tid}) -> {COL_WIDTHS}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="Comma-separated Feishu segment names to run")
    ap.add_argument("--skip", default="", help="Comma-separated Feishu segment names to skip")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--widen-all", action="store_true")
    ap.add_argument("--keep-all", action="store_true")
    args = ap.parse_args()
    if args.widen_all:
        widen_all_tables()
        return 0
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    skip = {x.strip() for x in args.skip.split(",") if x.strip()}
    parsed = parse_htmls()
    n2c, seg_codes, code_segs, drv = load_lookups()
    all_codes = sorted({c for c in n2c.values() if len(c) == 6})
    quotes = {}
    for i in range(0, len(all_codes), 80):
        quotes.update(fetch_tx_quotes(all_codes[i:i + 80]))
    doc_cache = {}
    for spec in SPECS:
        dk, did, bid, fseg, l3seg, kind, _ = spec
        if (only and fseg not in only) or fseg in skip:
            continue
        if did not in doc_cache:
            doc_cache[did] = fetch_all_blocks(did)
        ul_txt = get_underlined_only(doc_cache[did], bid)
        kept, dropped = screen_sector_rows(spec, parsed, n2c, seg_codes, code_segs, drv, quotes, ul_txt, keep_all=args.keep_all)
        print(f"[{'DRY' if args.dry_run else 'SYNC'}] {fseg} ({bid}): keep={len(kept)} drop={len(dropped)} | dropped={dropped[:5]}", flush=True)
        if not args.dry_run:
            doc_cache[did] = replace_one_table(did, bid, kind, kept, doc_cache[did])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
