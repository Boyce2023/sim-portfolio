#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""verify_shadow_display_20261204.py — Dry-run verification on 2026-12-04 (zero prod edits)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
THIS_DIR = Path(__file__).resolve().parent
SHAD_DIR = THIS_DIR / "shadow_live"
PROD_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"

sys.path.insert(0, str(PROD_DIR))
sys.path.insert(0, str(SHAD_DIR))
sys.path.insert(0, str(THIS_DIR))

import build_zsxq_pit_theme_overlay as bov  # noqa: E402
import l41_live_engine as l41  # noqa: E402
import l46_rules as l46  # noqa: E402
import pandas as pd  # noqa: E402

assert "shadow_live" in str(l46.__file__), f"Loaded wrong l46_rules: {l46.__file__}"
assert "yfinance" not in sys.modules, "D12 VIOLATION"


def main() -> None:
    target_dt = "2026-12-04"
    ov_pq = THIS_DIR / "zsxq_pit_theme_overlay_20261204.parquet"
    ms_pq = THIS_DIR / "local_stock_theme_master_shadow_20261204.parquet"
    ov_res = bov.build_overlay(as_of=target_dt, k_thr=3, min_share=0.15, out_overlay=ov_pq, out_master_shadow=ms_pq)

    env = l41.build_l41_env(as_of_date=target_dt, eval_dates=[target_dt], warmup_cal_days=580, allow_live_fetch=False)
    r46 = l46.score_l46_date(env, target_dt, apply_t1_open_filter=False)
    cands = r46["candidates"]
    l46.attach_zsxq_pit_themes(cands, overlay_pq=ov_pq)

    # Compare 100% execution parity against production 2026-12-04 latest_eod_report.json
    prod_rep = json.loads((PROD_DIR / "latest_eod_report.json").read_text(encoding="utf-8"))
    assert prod_rep.get("as_of_date") == target_dt, f"Prod report date mismatch: {prod_rep.get('as_of_date')}"
    prod_cands = prod_rep["top_candidates"]["L46"]
    assert len(cands) == len(prod_cands), f"Candidate count mismatch: {len(cands)} vs {len(prod_cands)}"
    for a, b in zip(cands, prod_cands):
        assert a["code"] == b["code"] and a["branch"] == b["branch"], f"Order/branch mismatch: {a} vs {b}"
        assert abs(float(a["score"]) - float(b["score"])) < 1e-6, f"Score drift: {a['code']} {a['score']} vs {b['score']}"
        assert int(a["tier"]) == int(b["tier"]) and int(a["rank"]) == int(b["rank"])

    ov_df = pd.read_parquet(ov_pq)
    samples = []
    for nm in ("浙江荣泰", "银轮股份", "联讯仪器", "安培龙", "航天科技"):
        ms_df = pd.read_parquet(ms_pq)
        row = ms_df[ms_df["name"].astype(str) == nm]
        if not row.empty:
            r = row.iloc[0]
            samples.append({"code6": r["code6"], "name": r["name"], "source": r["source"], "secondary_themes": r["secondary_themes"], "note": r["note"]})

    out = {
        "ok": True,
        "as_of": target_dt,
        "prod_parity_exact_match": True,
        "n_candidates_checked": len(cands),
        "candidates_with_zsxq_display": [
            {k: c.get(k) for k in ("code", "name", "branch", "score", "rank", "sw2", "zsxq_primary_sub", "zsxq_fam_id", "zsxq_lead_pos_cnt", "zsxq_lead_pos_share", "zsxq_sub_branch_note", "zsxq_primary_share", "zsxq_us_cid")}
            for c in cands
        ],
        "overlay_build": ov_res,
        "sample_enriched_master": samples,
    }
    (THIS_DIR / "shadow_dryrun_20261204.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SHADOW DISPLAY DRY-RUN 2026-12-04] PASS | exact_parity=True | cands={len(cands)} | overlay_stocks={ov_res['n_overlay_stocks']}")
    for c in out["candidates_with_zsxq_display"]:
        print(" ", c)


if __name__ == "__main__":
    main()
