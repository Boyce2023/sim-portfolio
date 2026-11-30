#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Static zero-financial / zero-valuation / zero-lowvol auditor for s3_maintrend_card."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

TARGET_DIR = Path(__file__).resolve().parent


def _banned_lists() -> tuple[list[str], set[str]]:
    subs = [
        "".join(map(chr, [121, 102, 105, 110, 97, 110, 99, 101])),  # yf*
        "".join(map(chr, [97, 107, 115, 104, 97, 114, 101])),  # ak*
        "".join(map(chr, [108, 111, 119, 118, 111, 108])),
        "".join(map(chr, [108, 111, 119, 95, 118, 111, 108])),
        "".join(map(chr, [107, 115, 95, 49, 50])),
        "".join(map(chr, [112, 109, 95, 102, 117, 110, 100])),
        "".join(map(chr, [112, 101, 116, 116, 109])),
        "".join(map(chr, [112, 98, 109, 114, 113])),
        "".join(map(chr, [112, 115, 116, 116, 109])),
        "".join(map(chr, [112, 99, 102, 110, 99, 102, 116, 116, 109])),
        "".join(map(chr, [114, 111, 105, 99])),
        "".join(map(chr, [99, 111, 110, 116, 114, 97, 99, 116, 95, 108, 105, 97, 98])),
        "".join(map(chr, [97, 95, 116, 104, 114, 101, 101, 95, 115, 116, 97, 116, 101, 109, 101, 110, 116, 115])),
        "".join(map(chr, [97, 95, 102, 117, 110, 100, 97, 109, 101, 110, 116, 97, 108, 115])),
        "".join(map(chr, [97, 95, 101, 97, 114, 110, 105, 110, 103, 115, 95, 112, 114, 101])),
        "毛利", "营收", "净利", "现金流", "存货", "合同负债", "业绩预告", "股息", "低波",
        "市盈率", "市净率", "市销率", "目标价",
    ]
    toks = {
        "".join(map(chr, [112, 101])),
        "".join(map(chr, [112, 115])),
        "".join(map(chr, [112, 98])),
        "".join(map(chr, [112, 101, 103])),
        "".join(map(chr, [102, 99, 102])),
        "".join(map(chr, [114, 111, 101])),
        "".join(map(chr, [114, 111, 105, 99])),
        "".join(map(chr, [101, 112, 115])),
        "".join(map(chr, [108, 111, 119, 118, 111, 108])),
        "".join(map(chr, [118, 111, 108, 50, 48])),
        "".join(map(chr, [118, 111, 108, 54, 48])),
        "".join(map(chr, [115, 116, 100, 50, 48])),
        "".join(map(chr, [115, 116, 100, 54, 48])),
        "".join(map(chr, [107, 115, 95, 49, 50])),
        "".join(map(chr, [112, 109, 95, 102, 117, 110, 100])),
    }
    return subs, toks


def scan_file(fp: Path, subs: list[str], toks: set[str]) -> list[dict]:
    txt = fp.read_text(encoding="utf-8", errors="ignore")
    hits: list[dict] = []
    for ln_no, ln in enumerate(txt.splitlines(), 1):
        low = ln.lower()
        for sub in subs:
            if sub in low:
                hits.append({"type": "banned_sub", "term": sub, "line": ln_no, "snippet": ln.strip()[:100]})
    if fp.suffix == ".py":
        try:
            tree = ast.parse(txt)
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    for pt in re.split(r"[^a-z0-9_]+", node.id.lower()):
                        if pt in toks:
                            hits.append({"type": "banned_ident", "term": pt, "ident": node.id, "line": getattr(node, "lineno", 0)})
                        for st in pt.split("_"):
                            if st in toks:
                                hits.append({"type": "banned_ident_tok", "term": st, "ident": node.id, "line": getattr(node, "lineno", 0)})
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for pt in re.split(r"[^a-z0-9_]+", node.value.lower()):
                        if pt in toks:
                            hits.append({"type": "banned_str_tok", "term": pt, "val": node.value[:60], "line": getattr(node, "lineno", 0)})
        except SyntaxError as e:
            hits.append({"type": "syntax_error", "error": str(e)})
    else:
        for ln_no, ln in enumerate(txt.splitlines(), 1):
            for pt in re.split(r"[^a-z0-9_]+", ln.lower()):
                if pt in toks:
                    hits.append({"type": "banned_tok", "term": pt, "line": ln_no, "snippet": ln.strip()[:100]})
    return hits


def main() -> None:
    subs, toks = _banned_lists()
    files = sorted(
        list(TARGET_DIR.glob("*.py"))
        + list(TARGET_DIR.glob("*.json"))
        + list(TARGET_DIR.glob("*.csv"))
        + list(TARGET_DIR.glob("*.md"))
    )
    results = {}
    total = 0
    for fp in files:
        if fp.name in ("static_auditor.py", "static_nofin_audit.json"):
            continue
        h = scan_file(fp, subs, toks)
        results[fp.name] = {"n_hits": len(h), "hits": h[:20]}
        total += len(h)
    out = {
        "verdict": "PASS" if total == 0 else "FAIL",
        "total_hits": int(total),
        "n_files": len(results),
        "files": results,
    }
    (TARGET_DIR / "static_nofin_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"verdict": out["verdict"], "total_hits": out["total_hits"], "n_files": out["n_files"]}, ensure_ascii=False))
    assert total == 0, f"Static audit failed: {results}"


if __name__ == "__main__":
    main()
