#!/opt/homebrew/bin/python3.13
"""Local MLX OCR verification tool for QMT and A-share market screenshots."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "yfinance is forbidden in A-share tools"

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from infra.local_media_ocr import ocr_image_mlx  # noqa: E402

DEFAULT_SNAPSHOT = REPO_ROOT / "sim-portfolio/qmt/qmt_bridge/live_account_snapshot.json"
STATUS_KEYWORDS: tuple[str, ...] = ("已成", "已报", "部成", "已撤", "废单")
CODE_RE = re.compile(r"(?<!\d)((?:00|30|60)\d{4}|68[89]\d{3})(?!\d)")
PCT_RE = re.compile(r"([+-]\s*\d+(?:\.\d+)?\s*%)")
SHARES_RE = re.compile(r"(?<![\d.,])([1-9]\d{0,2}(?:,\d{3})*|[1-9]\d*)(?![\d.%])")
TAG_RE = re.compile(r"<[^>]+>")
REPEAT_TOKEN_RE = re.compile(r"(\S+)(?:\s+\1){5,}")
MAX_STDOUT_BYTES = 2048


def _dedup(items: list[Any]) -> list[Any]:
    seen: set[Any] = set()
    out: list[Any] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _detect_repetition(raw_text: str) -> bool:
    if REPEAT_TOKEN_RE.search(raw_text):
        return True
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    return len(lines) >= 8 and Counter(lines).most_common(1)[0][1] >= 5


def parse_qmt_ocr_text(raw_text: str) -> dict[str, Any]:
    """Extract A-share codes, signed pcts, 100x share lots, and order statuses."""
    cleaned = TAG_RE.sub(" ", raw_text).replace("**", "").strip()
    codes: list[str] = _dedup(CODE_RE.findall(cleaned))
    code_set = set(codes)
    pct_changes: list[str] = _dedup([m.replace(" ", "") for m in PCT_RE.findall(cleaned)])

    shares_raw: list[int] = []
    for tok in SHARES_RE.findall(cleaned):
        num_str = tok.replace(",", "")
        if num_str in code_set:
            continue
        val = int(num_str)
        if val >= 100 and val % 100 == 0:
            shares_raw.append(val)
    shares_100x: list[int] = _dedup(shares_raw)

    statuses = [kw for kw in STATUS_KEYWORDS if kw in cleaned]
    preview = " | ".join(ln.strip() for ln in cleaned.splitlines() if ln.strip())[:200]
    return {
        "codes": codes,
        "pct_changes": pct_changes,
        "shares_100x": shares_100x,
        "order_statuses": statuses,
        "degenerated": _detect_repetition(cleaned),
        "raw_chars": len(raw_text),
        "raw_preview": preview,
    }


def compare_with_snapshot(parsed: dict[str, Any], snapshot_path: Path) -> dict[str, Any]:
    """Compare OCR-parsed codes and share volumes against live QMT account snapshot."""
    if not snapshot_path.is_file():
        return {"ok": False, "error": f"snapshot not found: {snapshot_path}"}
    data: dict[str, Any] = json.loads(snapshot_path.read_text(encoding="utf-8"))
    ocr_codes = set(parsed.get("codes", []))
    ocr_shares = set(parsed.get("shares_100x", []))

    checks: list[dict[str, Any]] = []
    snap_codes: set[str] = set()
    for pos in data.get("positions", []):
        code6 = str(pos.get("code", "")).split(".")[0]
        vol = int(pos.get("volume", 0))
        snap_codes.add(code6)
        code_ok, vol_ok = code6 in ocr_codes, vol in ocr_shares
        checks.append({
            "code": code6,
            "name": str(pos.get("name", "")),
            "snapshot_vol": vol,
            "code_matched": code_ok,
            "vol_matched": vol_ok,
            "matched": code_ok and vol_ok,
        })

    return {
        "snapshot_date": str(data.get("date", "")),
        "account_id": str(data.get("account_id", "")),
        "all_matched": all(c["matched"] for c in checks) if checks else len(ocr_codes) == 0,
        "position_checks": checks,
        "extra_ocr_codes": sorted(ocr_codes - snap_codes)[:15],
    }


def _fit_json_budget(payload: dict[str, Any], limit: int = MAX_STDOUT_BYTES) -> str:
    dump = lambda obj: json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    if len(dump(payload).encode("utf-8")) <= limit:
        return dump(payload)
    trimmed: dict[str, Any] = json.loads(dump(payload))
    parsed = trimmed.get("parsed", {})
    if isinstance(parsed, dict):
        parsed["raw_preview"] = str(parsed.get("raw_preview", ""))[:60]
        for key in ("pct_changes", "shares_100x", "codes"):
            lst = parsed.get(key)
            if isinstance(lst, list):
                while len(lst) > 3 and len(dump(trimmed).encode("utf-8")) > limit:
                    lst.pop()
                    trimmed["truncated"] = True
        if len(dump(trimmed).encode("utf-8")) > limit:
            parsed.pop("raw_preview", None)
    return dump(trimmed)


def _format_text(res: dict[str, Any]) -> str:
    p = res["parsed"]
    lines = [
        f"image={Path(res['image']).name} prompt={res['prompt']!r} "
        f"elapsed={res['elapsed_s']}s degenerated={p['degenerated']} raw_chars={p['raw_chars']}",
        f"codes({len(p['codes'])}): {','.join(p['codes'][:20]) or '-'}",
        f"pcts({len(p['pct_changes'])}): {','.join(p['pct_changes'][:16]) or '-'}",
        f"shares_100x({len(p['shares_100x'])}): {','.join(str(x) for x in p['shares_100x'][:16]) or '-'}",
        f"statuses: {','.join(p['order_statuses']) or '-'}",
    ]
    if "snapshot_compare" in res:
        sc = res["snapshot_compare"]
        lines.append(f"snapshot_match={sc.get('all_matched')} date={sc.get('snapshot_date', '')}")
        for c in sc.get("position_checks", []):
            lines.append(
                f"  pos {c['code']}({c['name']}) vol={c['snapshot_vol']} "
                f"code_ok={c['code_matched']} vol_ok={c['vol_matched']}"
            )
    encoded = "\n".join(lines).encode("utf-8")
    if len(encoded) <= MAX_STDOUT_BYTES:
        return encoded.decode("utf-8")
    return encoded[: MAX_STDOUT_BYTES - 4].decode("utf-8", errors="ignore") + "\n..."


def main(argv: list[str] | None = None) -> int:
    assert "yfinance" not in sys.modules
    ap = argparse.ArgumentParser(description="Local MLX OCR verification for QMT/A-share screenshots.")
    ap.add_argument("image", type=Path, help="Path to screenshot image")
    ap.add_argument("--prompt", default="OCR:", help='OCR prompt: "OCR:" or "Table Recognition:"')
    ap.add_argument("--compare-snapshot", nargs="?", const=str(DEFAULT_SNAPSHOT), default=None)
    ap.add_argument("--json", action="store_true", dest="as_json", help="Print compact JSON (<=2KB)")
    args = ap.parse_args(argv)
    if not args.image.is_file():
        print(json.dumps({"ok": False, "error": f"image not found: {args.image}"}), file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    ocr_res = ocr_image_mlx(args.image, prompt=args.prompt)
    parsed = parse_qmt_ocr_text(str(ocr_res.get("text", "")))
    degen = bool(parsed.get("degenerated"))
    result: dict[str, Any] = {
        "ok": not degen,
        "usage_guard": "INDEX_ASSIST_ONLY_MUST_VERIFY_ORIGINAL_IMAGE",
        "image": str(args.image),
        "prompt": args.prompt,
        "model": str(ocr_res.get("model", "")),
        "ocr_elapsed_s": ocr_res.get("elapsed_s"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "parsed": parsed,
    }
    if degen:
        result["guard_action"] = "FAIL_CLOSED_DEGENERATED_READ_ORIGINAL_IMAGE_DIRECTLY"
    if args.compare_snapshot is not None:
        result["snapshot_compare"] = compare_with_snapshot(parsed, Path(args.compare_snapshot))
    print(_fit_json_budget(result) if args.as_json else _format_text(result))
    return 3 if degen else 0


if __name__ == "__main__":
    sys.exit(main())
