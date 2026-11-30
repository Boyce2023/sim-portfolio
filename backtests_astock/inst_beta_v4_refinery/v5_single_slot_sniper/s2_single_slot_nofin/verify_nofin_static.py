#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
verify_nofin_static.py
Independent static code & metadata auditor for V5.1-S2-NOFIN.
Asserts ZERO hits of financial, valuation, cash-cow, or low-volatility tables, columns,
factors, filters, or imports across all production engine/data/signal files.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
TARGET_FILES = [
    OUT_DIR / "nofin_gov_ks.py",
    OUT_DIR / "nofin_data_env.py",
    OUT_DIR / "run_v51_s2_nofin.py",
]

BANNED_SUBSTRINGS = [
    "a_three_statements_pit",
    "a_fundamentals_pit",
    "a_earnings_preannounce_pit",
    "pettm",
    "pbmrq",
    "psttm",
    "pcfncfttm",
    "pe_ttm",
    "eps_pred",
    "pe_pred",
    "mainop_product_pit",
    "revenue_pct",
    "gross_margin",
    "revenue_amt",
    "profit_amt",
    "net_profit",
    "deduct_np",
    "capex",
    "roic",
    "dividend",
    "lowvol",
    "low_vol",
    "val_scis",
    "pm_fund",
    "fwd_order",
    "nf_anti",
    "ks_12",
    "tmt_oversold_rebound_gate",
    "asym_base",
    "april_guillotine",
    "contract_liab",
    "preannounce",
    "pit_kill_switch_v4",
    "s2_frontier_env",
    "s2_frontier_engine",
    "s2_v4_seal_engine",
    "yfinance",
    "akshare",
    "财务",
    "估值",
    "市盈率",
    "市净率",
    "市销率",
    "毛利",
    "营收",
    "净利润",
    "扣非",
    "现金流",
    "分红",
    "低波",
    "业绩预告",
    "合同负债",
]

BANNED_WORD_TOKENS = {
    "pe", "pb", "ps", "peg", "fcf", "ocf", "roe", "roic", "ebit", "ebitda",
    "eps", "gm", "rev", "div", "lowvol", "vol60", "vol20", "std60", "std20",
}

VAL_ISST_ALLOWED = {"date", "code", "ticker", "float_mv_yi", "total_mv_yi", "isST"}


def scan_file(path: Path) -> dict:
    if not path.exists():
        return {"exists": False, "hits": [f"MISSING_FILE:{path.name}"]}
    text = path.read_text(encoding="utf-8")
    low = text.lower()
    hits = []

    for sub in BANNED_SUBSTRINGS:
        if sub in low:
            for ln_no, ln in enumerate(text.splitlines(), 1):
                if sub in ln.lower():
                    hits.append({"type": "banned_substring", "term": sub, "line": ln_no, "snippet": ln.strip()[:120]})

    # Token check across identifiers, string literals, and comments
    try:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                parts = re.split(r"[^a-z0-9]+", node.id.lower())
                for pt in parts:
                    if pt in BANNED_WORD_TOKENS:
                        hits.append({"type": "banned_ident_token", "term": pt, "ident": node.id, "line": getattr(node, "lineno", 0)})
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                parts = re.split(r"[^a-z0-9]+", node.value.lower())
                for pt in parts:
                    if pt in BANNED_WORD_TOKENS:
                        hits.append({"type": "banned_string_token", "term": pt, "value": node.value[:80], "line": getattr(node, "lineno", 0)})
    except SyntaxError as e:
        hits.append({"type": "syntax_error", "error": str(e)})

    return {"exists": True, "lines": len(text.splitlines()), "n_hits": len(hits), "hits": hits}


def run_static_audit(spec_json_path: Path | None = None) -> dict:
    file_results = {}
    total_hits = 0
    for fp in TARGET_FILES:
        res = scan_file(fp)
        file_results[fp.name] = res
        total_hits += int(res.get("n_hits", len(res.get("hits", []))))

    # Also inspect spec/selected factors & cache metadata if available
    cache_meta_p = OUT_DIR / "_cache_nofin_full/_meta.json"
    factors_checked = []
    if cache_meta_p.exists():
        cm = json.loads(cache_meta_p.read_text(encoding="utf-8"))
        factors_checked = cm.get("factors", [])
        for fn in factors_checked:
            parts = re.split(r"[^a-z0-9]+", fn.lower())
            for pt in parts:
                if pt in BANNED_WORD_TOKENS or any(b in fn.lower() for b in BANNED_SUBSTRINGS):
                    total_hits += 1
                    file_results["_cache_factors_hit"] = fn

    spec_hits = []
    if spec_json_path and spec_json_path.exists():
        sp_txt = spec_json_path.read_text(encoding="utf-8").lower()
        for sub in BANNED_SUBSTRINGS:
            if sub in sp_txt:
                spec_hits.append(sub)
        parts = re.split(r"[^a-z0-9]+", sp_txt)
        for pt in parts:
            if pt in BANNED_WORD_TOKENS:
                spec_hits.append(f"tok:{pt}")
        total_hits += len(spec_hits)

    audit = {
        "audit_target": "V5.1-S2-NOFIN",
        "zero_finance_contract_verdict": "PASS" if total_hits == 0 else "FAIL",
        "total_banned_hits": int(total_hits),
        "scanned_files": file_results,
        "checked_factors_count": len(factors_checked),
        "checked_factors": factors_checked,
        "spec_banned_hits": spec_hits,
    }
    out_p = OUT_DIR / "nofin_static_audit_v51_s2.json"
    out_p.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    res = run_static_audit(OUT_DIR / "v51_s2_spec.json")
    print(json.dumps({
        "verdict": res["zero_finance_contract_verdict"],
        "total_banned_hits": res["total_banned_hits"],
        "files": {k: v.get("n_hits") for k, v in res["scanned_files"].items() if isinstance(v, dict)},
    }, ensure_ascii=False, indent=2))
    assert res["total_banned_hits"] == 0, f"NOFIN STATIC AUDIT FAILED: {res}"
