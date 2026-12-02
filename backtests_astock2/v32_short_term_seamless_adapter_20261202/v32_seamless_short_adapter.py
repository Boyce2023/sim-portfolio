#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v32_seamless_short_adapter.py
Read-only, zero-dependency production prototype for V3.2 Seamless Short-Slot Adapter.
Passed all 6 Red-Team Gates (G1-G6) under CICC QMT 120 bps cross-line switch friction:
  - Champion rule: V3.2 S3 (主升浪 V3) fresh D0 candidate only (score >= 118, G1B open, post-s5a_strict,
    not already holding same S3 wave, open gap in [-4.0%, +4.0%], 09:30:00 cage factor 0.985).
  - Never touches production files; pure function `build_seamless_short_slot(v3_state, latest_eod_report, env_or_quotes)`.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
from pathlib import Path
from typing import Any

CHAMPION_SPEC: dict[str, Any] = {
    "adapter_version": "V3.2_S3_D0_SEAMLESS_V1",
    "strat": "S3",
    "slice_tag": "S3_D0_SEAMLESS",
    "day_offset": 0,
    "score_thr": 118,
    "min_open_gap_pct": -4.0,
    "max_open_gap_pct": 4.0,
    "sell_on_short_signal_cage_factor": 0.985,
    "require_s3_g1b_open": True,
    "require_c_strict_empty": True,
    "max_hold_cap_days": None,
}


def _extract_open_gap_pct(code: str, ticker: str, prev_close: float | None, env_or_quotes: dict | None) -> float | None:
    """Resolve 09:25 live open gap (%) from optional quotes dict without touching external network."""
    if not isinstance(env_or_quotes, dict) or prev_close is None or prev_close <= 0:
        return None
    q = env_or_quotes.get(code) or env_or_quotes.get(ticker)
    if isinstance(q, dict):
        if q.get("open_gap_pct") is not None:
            return float(q["open_gap_pct"])
        op = q.get("open") or q.get("open_px") or q.get("px_open")
        if op is not None and float(op) > 0:
            return round((float(op) / float(prev_close) - 1.0) * 100.0, 2)
    return None


def build_seamless_short_slot(
    v3_state: dict[str, Any],
    latest_eod_report: dict[str, Any],
    env_or_quotes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Pure read-only function producing the standardized `seamless_short_slot` block
    for `latest_eod_report.json["handoff_for_0925"]["seamless_short_slot"]`.
    """
    as_of = str(latest_eod_report.get("as_of_date", ""))
    macro_s3 = (latest_eod_report.get("macro_gates") or {}).get("S3") or {}
    s3_gate_open = bool(macro_s3.get("gate_open", False))
    s3_cands = (latest_eod_report.get("top_candidates") or {}).get("S3") or []

    # Check if V3.2 already holds an active S3 wave (avoid mid-wave chase on consecutive days)
    slot1_pos = ((v3_state or {}).get("slot1") or {}).get("position")
    active_s3_hold = isinstance(slot1_pos, dict) and str(slot1_pos.get("strat", "")) == "S3"
    active_s3_days = int(slot1_pos.get("hold_days") or 0) if active_s3_hold else 0

    def _empty_resp(reason_cn: str, code: str | None = None, name: str | None = None,
                    score: int | None = None, gap_pct: float | None = None) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "adapter_version": CHAMPION_SPEC["adapter_version"],
            "as_of_date": as_of,
            "eligible_today": False,
            "slice_tag": "NONE",
            "strat": None,
            "code": None,
            "name": None,
            "day_offset": None,
            "score": score,
            "thr": CHAMPION_SPEC["score_thr"],
            "max_open_gap_pct": CHAMPION_SPEC["max_open_gap_pct"],
            "min_open_gap_pct": CHAMPION_SPEC["min_open_gap_pct"],
            "sell_on_short_signal_cage_factor": CHAMPION_SPEC["sell_on_short_signal_cage_factor"],
            "s3_gate_open": s3_gate_open,
            "observed_top1_code": code,
            "observed_top1_name": name,
            "observed_open_gap_pct": gap_pct,
            "short_term_precondition": "仅限短线八大策略当日 09:25 无买点且无盘中条件候选(C 档纯空仓)方可执行",
            "rationale_cn": reason_cn,
        }

    if not s3_gate_open:
        top1 = s3_cands[0] if s3_cands else {}
        return _empty_resp(
            reason_cn=(
                f"S3 主升浪 G1B 宏观开关未开（沪深 300 与创业板指均在 60 日线下），"
                f"且最高候选 {top1.get('code', '无')} {top1.get('name', '')} 仅 {top1.get('score', 0)} 分（门槛 118），"
                f"今日短线空仓保持现金。"
            ),
            code=top1.get("code"),
            name=top1.get("name"),
            score=top1.get("score"),
        )

    if active_s3_hold and active_s3_days >= 1:
        return _empty_resp(
            reason_cn=(
                f"当前已处于 S3 主升浪波段持有第 {active_s3_days} 天（{slot1_pos.get('code')} {slot1_pos.get('name')}），"
                f"S3 D0 适配器仅吃新鲜首日波段起点、禁止半途追买后续信号。"
            )
        )

    # Filter passing, non-s5a_deadcat candidates sorted by score desc, eff_rank asc
    valid_cands = [
        c for c in s3_cands
        if isinstance(c, dict)
        and int(c.get("score") or 0) >= CHAMPION_SPEC["score_thr"]
        and bool(c.get("passed", False))
        and not bool(c.get("s5a_deadcat_filtered", False))
    ]
    if not valid_cands:
        top1 = s3_cands[0] if s3_cands else {}
        return _empty_resp(
            reason_cn=(
                f"S3 G1B 已开闸但无 >=118 分且过 s5a_strict 避雷器的 D0 新买点"
                f"（最高 {top1.get('code', '无')} {top1.get('name', '')} {top1.get('score', 0)} 分），今日短线空仓保持现金。"
            ),
            code=top1.get("code"),
            name=top1.get("name"),
            score=top1.get("score"),
        )

    # Evaluate 09:25 live open gap if quotes are supplied; cascade across top 3 valid candidates
    picked = None
    picked_gap = None
    for cand in valid_cands[:3]:
        c6 = str(cand.get("code", "")).zfill(6)
        tk = str(cand.get("ticker", ""))
        pc = cand.get("close_raw")
        gap_pct = _extract_open_gap_pct(c6, tk, float(pc) if pc is not None else None, env_or_quotes)
        if gap_pct is not None:
            if gap_pct < CHAMPION_SPEC["min_open_gap_pct"] or gap_pct > CHAMPION_SPEC["max_open_gap_pct"]:
                continue
        picked = cand
        picked_gap = gap_pct
        break

    if picked is None:
        top1 = valid_cands[0]
        return _empty_resp(
            reason_cn=(
                f"S3 D0 候选均触发 09:25 开盘高开或深水红线"
                f"（须在 {CHAMPION_SPEC['min_open_gap_pct']:+.1f}% 至 {CHAMPION_SPEC['max_open_gap_pct']:+.1f}% 之间），"
                f"今日放弃追高保持现金。"
            ),
            code=top1.get("code"),
            name=top1.get("name"),
            score=top1.get("score"),
        )

    c6 = str(picked.get("code", "")).zfill(6)
    nm = str(picked.get("name", ""))
    sc = int(picked.get("score") or 0)
    pc = picked.get("close_raw")
    gap_note = f"实时高开 {picked_gap:+.2f}% 落入安全区" if picked_gap is not None else "待 09:25 竞价确认开盘涨跌在 -4.0% 至 +4.0% 内"
    return {
        "schema_version": "1.0",
        "adapter_version": CHAMPION_SPEC["adapter_version"],
        "as_of_date": as_of,
        "eligible_today": True,
        "slice_tag": CHAMPION_SPEC["slice_tag"],
        "strat": "S3",
        "code": c6,
        "ticker": str(picked.get("ticker", "")),
        "name": nm,
        "day_offset": 0,
        "score": sc,
        "thr": CHAMPION_SPEC["score_thr"],
        "prev_close": pc,
        "observed_open_gap_pct": picked_gap,
        "max_open_gap_pct": CHAMPION_SPEC["max_open_gap_pct"],
        "min_open_gap_pct": CHAMPION_SPEC["min_open_gap_pct"],
        "sell_on_short_signal_cage_factor": CHAMPION_SPEC["sell_on_short_signal_cage_factor"],
        "short_term_precondition": "仅限短线八大策略当日 09:25 无买点且无盘中条件候选(C 档纯空仓)方可执行",
        "rationale_cn": (
            f"S3 主升浪 V3 唯一 D0 极净切片命中 {c6} {nm}（{sc} 分 >= 118，过 s5a_strict，{gap_note}）；"
            f"短线若为 C 档纯空仓可 100% 全仓单槽切入，次日起只要短线出买点即按 09:30:00 笼子因子 0.985 瞬卖无缝交棒。"
        ),
    }


def main() -> None:
    v3_dir = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy")
    state = json.loads((v3_dir / "v3_live_state.json").read_text(encoding="utf-8"))
    report = json.loads((v3_dir / "latest_eod_report.json").read_text(encoding="utf-8"))

    live_out = build_seamless_short_slot(state, report, env_or_quotes=None)
    print("=== Live Smoke Test (2026-12-01 EOD / 2026-12-02 State) ===")
    print(json.dumps(live_out, indent=2, ensure_ascii=False))

    # Synthetic active S3_D0 test verifying eligible_today=True & gap filter behavior
    mock_report = json.loads(json.dumps(report))
    mock_report["macro_gates"]["S3"]["gate_open"] = True
    mock_report["top_candidates"]["S3"][0]["score"] = 121
    mock_report["top_candidates"]["S3"][0]["passed"] = True
    mock_quotes = {"688636": {"open": 22.80}}  # +1.33% gap vs 22.50
    mock_out = build_seamless_short_slot({"slot1": {"position": None}}, mock_report, env_or_quotes=mock_quotes)
    print("\n=== Synthetic Active S3_D0 Smoke Test ===")
    print(json.dumps(mock_out, indent=2, ensure_ascii=False))

    out_p = Path(__file__).resolve().parent / "smoke_test_handoff_sample.json"
    out_p.write_text(json.dumps({"live_20261201_eod": live_out, "synthetic_active_s3_d0": mock_out}, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
