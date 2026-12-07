#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""verify_shadow_b6_exec.py — Exact parity dry-run for F5A_B6_PURITY60 shadow execution + display."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SHAD_DIR = Path(__file__).resolve().parent
UPG_DIR = SHAD_DIR.parent
PROD_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"

sys.path[:0] = [str(SHAD_DIR), str(UPG_DIR), str(PROD_DIR)]

import build_zsxq_pit_theme_overlay as bov  # noqa: E402
import l41_live_engine as l41  # noqa: E402
import l46_rules as l46  # noqa: E402

assert "shadow_b6_exec" in str(l46.__file__), f"Wrong l46_rules loaded: {l46.__file__}"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True


def _eval_single(dt: str, check_fb: bool = False) -> dict:
    ov_pq = SHAD_DIR / f"_tmp_overlay_{dt.replace('-', '')}.parquet"
    if not ov_pq.exists():
        bov.build_overlay(as_of=dt, k_thr=3, min_share=0.15, out_overlay=ov_pq, out_master_shadow=None)
    env = l41.build_l41_env(as_of_date=dt, eval_dates=[dt], warmup_cal_days=580, allow_live_fetch=False)
    res = l46.score_l46_date(env, dt, apply_t1_open_filter=False, overlay_pq=ov_pq)
    l46.attach_zsxq_pit_themes(res["candidates"], overlay_pq=ov_pq)
    l46.attach_zsxq_pit_themes(res["passed"], overlay_pq=ov_pq)
    fb_meta = None
    if check_fb:
        fb_meta = l46.score_l46_date(env, dt, apply_t1_open_filter=False, overlay_pq=SHAD_DIR / "nonexistent.parquet")["zsxq_b6_meta"]
    rss = round(float(l41.rss_mb()), 1)
    return {"res": res, "rss_mb": rss, "fb_meta": fb_meta}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-date", default="")
    ap.add_argument("--check-fb", action="store_true")
    args = ap.parse_args()

    if args.worker_date:
        dt = args.worker_date
        out = _eval_single(dt, check_fb=args.check_fb)
        res = out["res"]
        payload = {
            "dt": dt, "rss_mb": out["rss_mb"], "b6_meta": res["zsxq_b6_meta"],
            "n_cands": len(res["candidates"]), "n_passed": len(res["passed"]),
            "passed": res["passed"], "candidates": res["candidates"], "fb_meta": out["fb_meta"],
        }
        (SHAD_DIR / f"_tmp_worker_{dt.replace('-', '')}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return 0

    runs: dict[str, dict] = {}
    for dt, fb in [("2025-07-15", False), ("2025-11-10", False), ("2026-12-04", True)]:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker-date", dt] + (["--check-fb"] if fb else [])
        subprocess.run(cmd, check=True)
        runs[dt] = json.loads((SHAD_DIR / f"_tmp_worker_{dt.replace('-', '')}.json").read_text(encoding="utf-8"))

    # 1. 2025-07-15
    r0715 = runs["2025-07-15"]
    c0715 = [c for c in r0715["passed"] if c["code"] == "688498"][0]
    assert c0715["branch"] == "SG" and c0715["rank"] == 1
    assert abs(float(c0715["score"]) - 103.94) < 0.02

    # 2. 2025-11-10
    r1110 = runs["2025-11-10"]
    c1110 = [c for c in r1110["passed"] if c["code"] == "600115"][0]
    assert c1110["branch"] == "SG" and c1110["rank"] == 1
    assert abs(float(c1110["score"]) - 107.80) < 0.02

    # 3. 2026-12-04
    r1204 = runs["2026-12-04"]
    assert r1204["rss_mb"] < 1800.0, f"RSS exceeded 1800 MB: {r1204['rss_mb']}"
    assert r1204["fb_meta"]["status"] == "MISSING_FALLBACK"
    prod_rep = json.loads((PROD_DIR / "latest_eod_report.json").read_text(encoding="utf-8"))
    prod_cands = prod_rep["top_candidates"]["L46"]
    assert len(r1204["candidates"]) == len(prod_cands)

    summary = {
        "ok": True,
        "2025-07-15": {
            "code": c0715["code"], "name": c0715["name"], "branch": c0715["branch"], "rank": c0715["rank"],
            "score": round(float(c0715["score"]), 4), "bt_target": 103.94, "diff": round(float(c0715["score"]) - 103.94, 4),
            "fam_id": c0715["zsxq_fam_id"], "lead_pos_share": c0715["zsxq_lead_pos_share"], "sub_branch_note": c0715["zsxq_sub_branch_note"],
            "b6_meta": r0715["b6_meta"], "rss_mb": r0715["rss_mb"],
        },
        "2025-11-10": {
            "code": c1110["code"], "name": c1110["name"], "branch": c1110["branch"], "rank": c1110["rank"],
            "score": round(float(c1110["score"]), 4), "bt_target": 107.80, "diff": round(float(c1110["score"]) - 107.80, 4),
            "fam_id": c1110["zsxq_fam_id"], "lead_pos_share": c1110["zsxq_lead_pos_share"], "sub_branch_note": c1110["zsxq_sub_branch_note"],
            "b6_meta": r1110["b6_meta"], "rss_mb": r1110["rss_mb"],
        },
        "2026-12-04": {
            "n_cands": r1204["n_cands"], "n_passed": r1204["n_passed"], "rss_mb": r1204["rss_mb"],
            "b6_meta": r1204["b6_meta"], "fallback_check": r1204["fb_meta"],
            "candidates": [{k: c[k] for k in ("code", "name", "branch", "score", "rank", "zsxq_fam_id", "zsxq_lead_pos_share", "zsxq_sub_branch_note")} for c in r1204["candidates"]],
        },
    }
    (SHAD_DIR / "verify_shadow_b6_exec_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[SHADOW B6 EXEC PARITY] PASS")
    for dt in ("2025-07-15", "2025-11-10"):
        s = summary[dt]
        print(f"  {dt}: {s['code']} {s['name']} {s['branch']}#{s['rank']} score={s['score']} (bt={s['bt_target']}, diff={s['diff']}) rss={s['rss_mb']}MB | {s['sub_branch_note']}")
    s24 = summary["2026-12-04"]
    print(f"  2026-12-04: cands={s24['n_cands']} passed={s24['n_passed']} replaced={s24['b6_meta']['n_replaced']} rss={s24['rss_mb']}MB fallback={s24['fallback_check']['status']}")
    for c in s24["candidates"]:
        print("   ", c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
