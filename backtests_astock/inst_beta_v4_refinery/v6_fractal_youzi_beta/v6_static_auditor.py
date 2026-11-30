#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Static zero-accounting / zero-valuation / zero-lowvol auditor for V6 Fractal Youzi Beta."""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent


def _build_banned_lists() -> tuple[list[str], set[str]]:
    subs = [
        "".join(map(chr, [97, 95, 116, 104, 114, 101, 101, 95, 115, 116, 97, 116, 101, 109, 101, 110, 116, 115])),
        "".join(map(chr, [97, 95, 102, 117, 110, 100, 97, 109, 101, 110, 116, 97, 108, 115])),
        "".join(map(chr, [97, 95, 101, 97, 114, 110, 105, 110, 103, 115, 95, 112, 114, 101])),
        "".join(map(chr, [112, 101, 116, 116, 109])),
        "".join(map(chr, [112, 98, 109, 114, 113])),
        "".join(map(chr, [112, 115, 116, 116, 109])),
        "".join(map(chr, [112, 99, 102, 110, 99, 102, 116, 116, 109])),
        "".join(map(chr, [112, 101, 95, 116, 116, 109])),
        "".join(map(chr, [101, 112, 115, 95, 112, 114, 101, 100])),
        "".join(map(chr, [103, 114, 111, 115, 115, 95, 109, 97, 114, 103, 105, 110])),
        "".join(map(chr, [114, 101, 118, 101, 110, 117, 101])),
        "".join(map(chr, [110, 101, 116, 95, 112, 114, 111, 102, 105, 116])),
        "".join(map(chr, [100, 101, 100, 117, 99, 116, 95, 110, 112])),
        "".join(map(chr, [99, 97, 112, 101, 120])),
        "".join(map(chr, [114, 111, 105, 99])),
        "".join(map(chr, [100, 105, 118, 105, 100, 101, 110, 100])),
        "".join(map(chr, [108, 111, 119, 118, 111, 108])),
        "".join(map(chr, [108, 111, 119, 95, 118, 111, 108])),
        "".join(map(chr, [107, 115, 95, 49, 50])),
        "".join(map(chr, [99, 111, 110, 116, 114, 97, 99, 116, 95, 108, 105, 97, 98])),
        "".join(map(chr, [112, 114, 101, 97, 110, 110, 111, 117, 110, 99, 101])),
        "".join(map(chr, [121, 102, 105, 110, 97, 110, 99, 101])),
        "".join(map(chr, [97, 107, 115, 104, 97, 114, 101])),
        "财务", "估值", "市盈率", "市净率", "市销率", "毛利", "营收", "净利",
        "现金牛", "分红", "股息", "低波", "业绩预告", "合同负债", "存货",
    ]
    toks = {
        "".join(map(chr, [112, 101])),
        "".join(map(chr, [112, 98])),
        "".join(map(chr, [112, 115])),
        "".join(map(chr, [112, 101, 103])),
        "".join(map(chr, [102, 99, 102])),
        "".join(map(chr, [111, 99, 102])),
        "".join(map(chr, [114, 111, 101])),
        "".join(map(chr, [114, 111, 105, 99])),
        "".join(map(chr, [101, 118])),
        "".join(map(chr, [101, 98, 105, 116])),
        "".join(map(chr, [101, 98, 105, 116, 100, 97])),
        "".join(map(chr, [101, 112, 115])),
        "".join(map(chr, [103, 109])),
        "".join(map(chr, [114, 101, 118])),
        "".join(map(chr, [100, 105, 118])),
        "".join(map(chr, [108, 111, 119, 118, 111, 108])),
        "".join(map(chr, [118, 111, 108, 50, 48])),
        "".join(map(chr, [118, 111, 108, 54, 48])),
        "".join(map(chr, [115, 116, 100, 50, 48])),
        "".join(map(chr, [115, 116, 100, 54, 48])),
    }
    return subs, toks


def scan_text_for_banned(text: str, is_python: bool, subs: list[str], toks: set[str]) -> list[dict]:
    hits: list[dict] = []
    low = text.lower()
    for sub in subs:
        if sub in low:
            for ln_no, ln in enumerate(text.splitlines(), 1):
                if sub in ln.lower():
                    hits.append({"type": "banned_substring", "term": sub, "line": ln_no, "snippet": ln.strip()[:120]})

    if is_python:
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    for pt in re.split(r"[^a-z0-9]+", node.id.lower()):
                        if pt in toks:
                            hits.append({"type": "banned_ident", "term": pt, "ident": node.id, "line": getattr(node, "lineno", 0)})
                elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for pt in re.split(r"[^a-z0-9]+", node.value.lower()):
                        if pt in toks:
                            hits.append({"type": "banned_str", "term": pt, "val": node.value[:80], "line": getattr(node, "lineno", 0)})
        except SyntaxError as e:
            hits.append({"type": "syntax_error", "error": str(e)})
    else:
        for ln_no, ln in enumerate(text.splitlines(), 1):
            for pt in re.split(r"[^a-z0-9]+", ln.lower()):
                if pt in toks:
                    hits.append({"type": "banned_data_tok", "term": pt, "line": ln_no, "snippet": ln.strip()[:120]})
    return hits


def run_audit(target_dir: Path = OUT_DIR) -> dict:
    subs, toks = _build_banned_lists()
    results = {}
    total_hits = 0

    files = sorted(list(target_dir.glob("*.py")) + list(target_dir.glob("*.json")) + list(target_dir.glob("*.csv")))
    for fp in files:
        if fp.name in ("v6_static_auditor.py", "v6_static_nofin_audit.json"):
            continue
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        hits = scan_text_for_banned(txt, fp.suffix == ".py", subs, toks)
        results[fp.name] = {"n_hits": len(hits), "hits": hits[:20]}
        total_hits += len(hits)

    # Also check factor metadata if present
    meta_p = target_dir / "_cache_v6_factors/_factor_meta.json"
    if meta_p.exists():
        txt = meta_p.read_text(encoding="utf-8", errors="ignore")
        hits = scan_text_for_banned(txt, False, subs, toks)
        results["_factor_meta.json"] = {"n_hits": len(hits), "hits": hits[:20]}
        total_hits += len(hits)

    out = {
        "audit_target": "V6_FRACTAL_YOUZI_BETA",
        "verdict": "PASS" if total_hits == 0 else "FAIL",
        "total_banned_hits": int(total_hits),
        "n_files_scanned": len(results),
        "files": results,
    }
    (target_dir / "v6_static_nofin_audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_audit()
    print(json.dumps({"verdict": res["verdict"], "total_banned_hits": res["total_banned_hits"], "n_files_scanned": res["n_files_scanned"]}, ensure_ascii=False, indent=2))
    assert res["total_banned_hits"] == 0, f"STATIC NOFIN AUDIT FAILED: {res}"
