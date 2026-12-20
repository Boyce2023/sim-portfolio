#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Safe optional adapter for infra.local_media_ocr.ocr_image_mlx with loop/hallucination guard and Vision fallback."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_BAD_DATE_RE = re.compile(r"20\d{2}[/-](?:0[1-9]|1[0-2])[/-](?:[4-9]\d|\d{3,})")


def _is_degenerate_mlx(text: str) -> tuple[bool, str]:
    s = (text or "").strip()
    if not s:
        return True, "empty"
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if len(lines) >= 20 and (len(set(lines)) / len(lines)) < 0.35:
        return True, "line_loop"
    if s.count(" | ") >= 40:
        cells = [c.strip() for c in s.split(" | ") if c.strip()]
        if cells and (len(set(cells)) / len(cells)) < 0.25:
            return True, "cell_loop"
    if os.environ.get("OCR_ALLOW_OTSL", "0") != "1":
        otsl_cnt = sum(s.count(tok) for tok in ("<fcel>", "<lcel>", "<ecel>", "<nl>"))
        if otsl_cnt >= 10:
            return True, "raw_otsl"
    if _BAD_DATE_RE.search(s):
        return True, "hallucinated_date"
    return False, "ok"


def try_mlx_ocr(image_path: str | Path) -> tuple[str, str]:
    """Attempt local MLX PaddleOCR-VL-4bit when OCR_ENGINE is 'mlx' or 'mlx_table'.

    Defaults to OCR_ENGINE='vision' until infra/local_media_ocr.py ships height slicing,
    repetition guard, OTSL->Markdown conversion, and persistent worker loading.
    Returns (text, status_tag). Empty text signals caller to fall back to Apple Vision.
    """
    mode = os.environ.get("OCR_ENGINE", "vision").strip().lower()
    if mode not in ("mlx", "mlx_table"):
        return "", "vision_default"
    prompt = "Table Recognition:" if mode == "mlx_table" else "OCR:"
    try:
        from infra.local_media_ocr import ocr_image_mlx

        out = ocr_image_mlx(image_path, prompt=prompt)
        txt = str(out.get("text") or "").strip()
        bad, reason = _is_degenerate_mlx(txt)
        if bad:
            return "", f"mlx_rejected_{reason}"
        return txt, f"mlx_paddleocr_{mode}"
    except Exception as exc:
        return "", f"mlx_err_{type(exc).__name__}"
