#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Deterministic one-shot L24-L70 parameter block renderer for v24_bigqmt_bundled_executor.py.
Guarantees exact L24-L70 coverage (incl. DRY_RUN, ACCOUNT_ID, TRADE_DATE), zero missing lines,
automatic filtering of V25-only V23.2 sell keys, and ast.parse validation.
"""
import argparse
import ast
import json
from pathlib import Path
import re
import subprocess
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

V24_PATH = Path(__file__).resolve().parent.parent / "qmt/v24_modular/dist/v24_bigqmt_bundled_executor.py"
START_LINE = 24  # 1-indexed inclusive
END_LINE = 70    # 1-indexed inclusive

# Keys exclusive to v25 (V23.2 intraday sell deepening & AutoJSON header); v24 L24-L70 ignores them safely.
V25_ONLY_SELL_KEYS = frozenset({
    "SELL_V232_3TO4_ENABLED",
    "SELL_3TO4_RISK7_CNT",
    "SELL_3TO4_REOPEN_START_HHMM",
    "SELL_3TO4_REOPEN_CNT_MIN",
    "SELL_V232_20CM_ENABLED",
    "SELL_20CM_TRAIL_START_HHMM",
    "SELL_20CM_TRAIL_ARM_PCT",
    "SELL_20CM_TRAIL_DD_PP",
    "SELL_V232_2TO3_ENABLED",
    "SELL_2TO3_BUY_DAY_SEALED",
    "SELL_2TO3_HOLD_DAY",
    "SELL_2TO3_UNSEAL_HHMM",
    "SELL_2TO3_UNSEAL_BARS",
    "SELL_2TO3_PM_HHMM",
    "SELL_2TO3_PM_BARS",
    "SELL_2TO3_PM_MAX_PCT",
})
V25_IGNORED_KEYS = V25_ONLY_SELL_KEYS | frozenset({
    "AUTO_JSON_ENABLED",
    "AUTO_JSON_PATH",
    "AUTO_JSON_MANUAL_OVERRIDE",
})


def _normalize_overrides(overrides: dict) -> dict:
    if not isinstance(overrides, dict):
        raise TypeError("overrides must be a dict")
    is_emitter_payload = (
        overrides.get("schema") == "v25_daily_order_signal_v1"
        or (
            "BUY_MODE" not in overrides
            and (isinstance(overrides.get("buy"), dict) or isinstance(overrides.get("sell"), dict))
        )
    )
    if is_emitter_payload:
        flat = {
            "DRY_RUN": bool(overrides.get("dry_run_l24", True)),
            "ACCOUNT_ID": str(overrides.get("account_id") or "18890995"),
        }
        if overrides.get("trade_date"):
            flat["TRADE_DATE"] = str(overrides["trade_date"])
        if isinstance(overrides.get("buy"), dict):
            flat.update(overrides["buy"])
        if isinstance(overrides.get("sell"), dict):
            flat.update(overrides["sell"])
    else:
        flat = dict(overrides)
    return {k: v for k, v in flat.items() if k not in V25_IGNORED_KEYS}


def render_block(overrides: dict) -> str:
    filtered = _normalize_overrides(overrides)
    raw_lines = V24_PATH.read_text(encoding="gb18030", errors="replace").splitlines()
    block_lines = raw_lines[START_LINE - 1 : END_LINE]
    assert block_lines[0].startswith("# ===="), f"Unexpected L{START_LINE}: {block_lines[0]}"
    assert block_lines[-1].startswith("# ===="), f"Unexpected L{END_LINE}: {block_lines[-1]}"

    applied = set()
    out_lines = []
    assign_re = re.compile(r"^([A-Z0-9_]+)\s*=\s*(.*?)(\s+#.*)?$")
    for ln in block_lines:
        m = assign_re.match(ln)
        if m and m.group(1) in filtered:
            key = m.group(1)
            comment = m.group(3) or ""
            val_repr = repr(filtered[key])
            lhs = f"{key} = {val_repr}"
            if comment:
                pad = max(1, 34 - len(lhs))
                out_lines.append(f"{lhs}{' ' * pad}{comment.lstrip()}")
            else:
                out_lines.append(lhs)
            applied.add(key)
        else:
            out_lines.append(ln)

    unknown = set(filtered.keys()) - applied
    if unknown:
        raise ValueError(f"Unknown v24 param keys not found in L{START_LINE}-L{END_LINE}: {sorted(unknown)}")

    rendered = "\n".join(out_lines)
    ast.parse(rendered)
    assert len(out_lines) == (END_LINE - START_LINE + 1), "Line count mismatch!"
    return rendered


def main():
    ap = argparse.ArgumentParser(description="Render exact L24-L70 v24 BigQMT param block (V23.2 compatible)")
    ap.add_argument("--json", default="", help="JSON dict of param overrides or emitter signal payload")
    ap.add_argument("--json-file", default="", help="Path to emitter signal JSON or overrides JSON file")
    ap.add_argument("--pbcopy", action="store_true", help="Also copy rendered block to macOS clipboard")
    args = ap.parse_args()
    if args.json_file:
        ov = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
    elif args.json:
        try:
            ov = json.loads(args.json)
        except json.JSONDecodeError:
            p = Path(args.json)
            if p.is_file():
                ov = json.loads(p.read_text(encoding="utf-8"))
            else:
                raise
    else:
        ap.error("one of --json or --json-file is required")
    rendered = render_block(ov)
    if args.pbcopy:
        subprocess.run(["pbcopy"], input=rendered.encode("utf-8"), check=True)
    print(f"# [覆盖 v24 第 {START_LINE} 行至第 {END_LINE} 行 · 共 {END_LINE - START_LINE + 1} 行 · ast.parse PASS]")
    print(rendered)


if __name__ == "__main__":
    main()
