#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Deterministic one-shot daily parameter block renderer for S4.0 (s4_bigqmt_autojson_executor.py) & V24 (L24-L70).
Guarantees exact line-range coverage (incl. DRY_RUN, AUTO_JSON_ENABLED, ACCOUNT_ID, TRADE_DATE, V23.2 sell fields),
zero missing lines, ast.parse + GBK validation, and strict unknown-key rejection.
"""
import argparse
import ast
import json
from pathlib import Path
import re
import os
import subprocess
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

SIM_DIR = Path(__file__).resolve().parent.parent
V24_PATH = SIM_DIR / "qmt/v24_modular/dist/v24_bigqmt_bundled_executor.py"
S4_PATH = SIM_DIR / "qmt/v25_modular/dist/s4_bigqmt_autojson_executor.py"
START_LINE = 24  # 1-indexed inclusive (v24)
END_LINE = 70    # 1-indexed inclusive (v24)

# Keys exclusive to v25/S4 (V23.2 intraday sell deepening & AutoJSON header); v24 L24-L70 ignores them safely.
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
    "SELL_OPEN_DELAY_SEC",
    "SELL_OPEN_UPTREND_MAX_SEC",
    "SELL_OPEN_INIT_LEVEL",
    "SELL_CHASE_STEP_SEC",
    "SELL_HARD_FLOOR_SEC",
    "SELL_LINKED_BO_WARN_PCT",
    "TAIL_D4B_CANDS",
    "TAIL_D4B_REAL_TURN_MIN",
    "TAIL_D4B_PARK_SWAP",
})
V25_IGNORED_KEYS = V25_ONLY_SELL_KEYS | frozenset({
    "AUTO_JSON_ENABLED",
    "AUTO_JSON_PATH",
    "AUTO_JSON_MANUAL_OVERRIDE",
    "_PARAM_BLOCK_START_GUARD",
    "_PARAM_BLOCK_END_GUARD",
})


def get_s4_block_range() -> tuple[int, int]:
    """Locate 1-indexed inclusive daily parameter block lines in s4_bigqmt_autojson_executor.py."""
    raw_lines = S4_PATH.read_text(encoding="gb18030", errors="replace").splitlines()
    start_idx = None
    end_idx = None
    for idx, ln in enumerate(raw_lines, 1):
        if start_idx is None and ln.startswith("# ==================== 每日参数区"):
            start_idx = idx
        elif start_idx is not None and ln.startswith("# ================================================================================="):
            end_idx = idx
            break
    if start_idx is None or end_idx is None:
        raise RuntimeError(f"Could not locate S4 daily parameter block markers in {S4_PATH}")
    return (start_idx, end_idx)


def _normalize_overrides(
    overrides: dict,
    keep_v25: bool = False,
    default_dry_run: bool = True,
    force_auto_json_false: bool = False,
) -> dict:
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
            "DRY_RUN": bool(overrides.get("dry_run_l24", default_dry_run)),
            "ACCOUNT_ID": str(overrides.get("account_id") or "18890995"),
        }
        if keep_v25:
            flat["AUTO_JSON_ENABLED"] = False if force_auto_json_false else bool(overrides.get("AUTO_JSON_ENABLED", False))
        if overrides.get("trade_date"):
            flat["TRADE_DATE"] = str(overrides["trade_date"])
        if isinstance(overrides.get("buy"), dict):
            flat.update(overrides["buy"])
        if isinstance(overrides.get("sell"), dict):
            flat.update(overrides["sell"])
        if keep_v25:
            if "tail_d4b_cands" in overrides and overrides["tail_d4b_cands"] is not None:
                flat["TAIL_D4B_CANDS"] = [
                    (str(x[0]), float(x[1]), float(x[2]))
                    for x in overrides["tail_d4b_cands"]
                    if isinstance(x, (list, tuple)) and len(x) == 3
                ]
            if "tail_d4b_real_turn_min" in overrides and overrides["tail_d4b_real_turn_min"] is not None:
                flat["TAIL_D4B_REAL_TURN_MIN"] = float(overrides["tail_d4b_real_turn_min"])
            if "tail_d4b_park_swap" in overrides and overrides["tail_d4b_park_swap"] is not None:
                flat["TAIL_D4B_PARK_SWAP"] = bool(overrides["tail_d4b_park_swap"])
    else:
        flat = dict(overrides)
        if keep_v25 and force_auto_json_false:
            flat["AUTO_JSON_ENABLED"] = False
    if keep_v25:
        return flat
    return {k: v for k, v in flat.items() if k not in V25_IGNORED_KEYS}


def _render_lines(raw_lines: list[str], start_line: int, end_line: int, filtered: dict, target_label: str) -> str:
    block_lines = raw_lines[start_line - 1 : end_line]
    assert block_lines[0].startswith("# ===="), f"Unexpected {target_label} L{start_line}: {block_lines[0]}"
    assert block_lines[-1].startswith("# ===="), f"Unexpected {target_label} L{end_line}: {block_lines[-1]}"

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
        raise ValueError(f"Unknown {target_label} param keys not found in L{start_line}-L{end_line}: {sorted(unknown)}")

    rendered = "\n".join(out_lines)
    ast.parse(rendered)
    rendered.encode("gbk")
    assert len(out_lines) == (end_line - start_line + 1), "Line count mismatch!"
    return rendered


def render_s4_block(overrides: dict) -> str:
    """Render full S4.0 top daily parameter block (incl. DRY_RUN=False, AUTO_JSON_ENABLED=False, V23.2 switches)."""
    filtered = _normalize_overrides(overrides, keep_v25=True, default_dry_run=False, force_auto_json_false=True)
    raw_lines = S4_PATH.read_text(encoding="gb18030", errors="replace").splitlines()
    s_line, e_line = get_s4_block_range()
    return _render_lines(raw_lines, s_line, e_line, filtered, "s4")


def render_block(overrides: dict, target: str = "v24") -> str:
    if target == "s4":
        return render_s4_block(overrides)
    if target != "v24":
        raise ValueError(f"Unsupported target={target!r}")
    filtered = _normalize_overrides(overrides, keep_v25=False, default_dry_run=True, force_auto_json_false=False)
    v25_only_err = []
    if filtered.get("BUY_MODE") == "TAIL_DIRECT":
        v25_only_err.append("BUY_MODE='TAIL_DIRECT'")
    if filtered.get("BUY_STRATEGY") in ("s_duli_4b", "s_duli_20cm", "s_duli_kayidong"):
        v25_only_err.append(f"BUY_STRATEGY={filtered.get('BUY_STRATEGY')!r}")
    if filtered.get("SELL_STRATEGY") in ("s_duli_4b", "s_duli_20cm", "s_duli_kayidong"):
        v25_only_err.append(f"SELL_STRATEGY={filtered.get('SELL_STRATEGY')!r}")
    if filtered.get("SELL_1455_MODE") in ("CLOSE_1345_NOT_ZT", "CLOSE_FORCE", "FORCE_1454_SWAP"):
        v25_only_err.append(f"SELL_1455_MODE={filtered.get('SELL_1455_MODE')!r}")
    if v25_only_err:
        raise ValueError(f"Legacy target='v24' does not support S6.0/S6.1/V25 values ({', '.join(v25_only_err)}); use --target s4")
    raw_lines = V24_PATH.read_text(encoding="gb18030", errors="replace").splitlines()
    return _render_lines(raw_lines, START_LINE, END_LINE, filtered, "v24")


def copy_text_verified(rendered: str, check_s4_sentinels: bool = True) -> int:
    """Copy UTF-8 text via pbcopy with strict UTF-8 env and pbpaste line-count/content/sentinel readback check."""
    clip_env = {**os.environ, "LANG": "en_US.UTF-8", "LC_ALL": "en_US.UTF-8"}
    clip_env.pop("__CF_USER_TEXT_ENCODING", None)
    subprocess.run(["pbcopy"], input=rendered.encode("utf-8"), check=True, env=clip_env)
    pasted = subprocess.run(["pbpaste"], capture_output=True, check=True, env=clip_env).stdout.decode("utf-8")
    exp_lines = rendered.splitlines()
    got_lines = pasted.splitlines()
    if len(got_lines) != len(exp_lines):
        raise RuntimeError(f"pbpaste line count mismatch: got={len(got_lines)} exp={len(exp_lines)}")
    if pasted != rendered:
        raise RuntimeError(f"pbpaste UTF-8 content mismatch: got={len(pasted)} chars exp={len(rendered)} chars")
    if ("???" in pasted) and ("???" not in rendered):
        raise RuntimeError("pbpaste UTF-8 corruption detected ('???' placeholder present)")
    if check_s4_sentinels:
        if ("_PARAM_BLOCK_START_GUARD" not in pasted) or ("_PARAM_BLOCK_END_GUARD" not in pasted):
            raise RuntimeError("pbpaste sentinel guard missing in S4 parameter block")
    return len(got_lines)


def main():
    ap = argparse.ArgumentParser(description="Render exact daily BigQMT param block (S4.0 or legacy V24 L24-L70)")
    ap.add_argument("--json", default="", help="JSON dict of param overrides or emitter signal payload")
    ap.add_argument("--json-file", default="", help="Path to emitter signal JSON or overrides JSON file")
    ap.add_argument("--target", choices=("s4", "v24"), default="s4", help="Target executor block (default: s4)")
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
    rendered = render_block(ov, target=args.target)
    if args.pbcopy:
        copy_text_verified(rendered, check_s4_sentinels=(args.target == "s4"))
    if args.target == "s4":
        s_ln, e_ln = get_s4_block_range()
        print(f"# [覆盖 s4 第 {s_ln} 行至第 {e_ln} 行 · 共 {e_ln - s_ln + 1} 行 · ast.parse PASS]")
    else:
        print(f"# [覆盖 v24 第 {START_LINE} 行至第 {END_LINE} 行 · 共 {END_LINE - START_LINE + 1} 行 · ast.parse PASS]")
    print(rendered)


if __name__ == "__main__":
    main()
