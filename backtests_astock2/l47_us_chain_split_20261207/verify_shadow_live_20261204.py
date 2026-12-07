#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""verify_shadow_live_20261204.py — Dry-run shadow live verification on 2026-12-04 (zero prod edits)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
THIS_DIR = Path(__file__).resolve().parent
SHAD_DIR = THIS_DIR / "shadow_live"
PROD_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"

# Load shadow taxonomy & live engine first so l46_rules binds to shadow modules cleanly
sys.path.insert(0, str(PROD_DIR))
sys.path.insert(0, str(SHAD_DIR))

import l41_theme_taxonomy as tax  # noqa: E402
import l41_live_engine as l41  # noqa: E402
import l46_rules as l46  # noqa: E402

assert "shadow_live" in str(tax.__file__), f"Loaded wrong taxonomy: {tax.__file__}"
assert "shadow_live" in str(l41.__file__), f"Loaded wrong live_engine: {l41.__file__}"
assert "yfinance" not in sys.modules, "D12 VIOLATION"


def main() -> None:
    target_dt = "2026-12-04"
    assert sorted(tax.US_CHAINS.keys()) == list(range(10)), f"Bad US_CHAINS keys: {tax.US_CHAINS.keys()}"

    env = l41.build_l41_env(as_of_date=target_dt, eval_dates=[target_dt], warmup_cal_days=580, allow_live_fetch=False)
    crit = [k for k, v in env["feed_status"].items() if v.get("critical")]
    assert not crit, f"Critical feed errors: {crit}"

    us_ctx = env["us_ctx"]
    t = int(env["d2i"][target_dt])
    assert us_ctx["r20"].shape[1] == 10, f"Expected 10 US chain cols, got {us_ctx['r20'].shape}"
    chain_summary = {}
    for cid in range(10):
        vals = {k: round(float(us_ctx[k][t, cid]), 6) for k in ("r1", "r5", "r20", "r60", "ex20", "ex60")}
        assert all(np.isfinite(v) for v in vals.values()), f"NaN in cid={cid}: {vals}"
        chain_summary[str(cid)] = vals

    r41 = l41.score_l41_date(env, target_dt, apply_t1_open_filter=False)
    r45 = l41.score_l45_date(env, target_dt, apply_t1_open_filter=False)
    r46 = l46.score_l46_date(env, target_dt, apply_t1_open_filter=False)

    # Check gold / metal / energy stocks specifically on 2026-12-04
    ext = l46._extract_day_b1_candidates(env, target_dt, apply_t1_open_filter=False)
    fd = ext["feat_d"]
    b1 = ext["b1_res"]
    res_rows = []
    for ri in range(ext["M"]):
        cid = int(fd["us_cid"][ri])
        if cid in (6, 8, 9) and (b1["sc_us"][ri] > -1e8 or b1["sc_out"][ri] > -1e8):
            jv = int(ext["cand_jj"][ri])
            res_rows.append({
                "code": str(ext["cand_c6"][ri]),
                "name": str(env["names_last"][jv] or ""),
                "sw2": str(ext["cand_sw2_str"][ri]),
                "us_cid": cid,
                "us_r1": round(float(fd["us_chain_r1"][ri]), 4),
                "us_sc20": round(float(fd["us_scissor_20d"][ri]), 4),
                "us_sc60": round(float(fd["us_scissor_60d"][ri]), 4),
                "us_ex20": round(float(fd["us_chain_ex20"][ri]), 4),
                "sc_us": round(float(b1["sc_us"][ri]), 2) if b1["sc_us"][ri] > -1e8 else None,
                "sc_out": round(float(b1["sc_out"][ri]), 2) if b1["sc_out"][ri] > -1e8 else None,
                "branch": str(b1["branch"][ri]),
            })

    # Compare non-resource passed candidates against production 2026-12-04 latest_eod_report.json
    prod_rep = json.loads((PROD_DIR / "latest_eod_report.json").read_text(encoding="utf-8"))
    prod_l46 = prod_rep.get("top_candidates", {}).get("L46", []) if prod_rep.get("as_of_date") == target_dt else []

    out = {
        "as_of": target_dt,
        "rss_mb": l41.rss_mb(),
        "us_chains_shape": list(us_ctx["r20"].shape),
        "us_chain_20261204": chain_summary,
        "l41_summary": {"n_eligible": r41["n_eligible"], "n_passed": r41["n_passed"], "ties": r41["n_code6_ties"]},
        "l45_summary": {"n_eligible": r45["n_eligible"], "n_passed": r45["n_passed"], "ties": r45["n_code6_ties"]},
        "l46_summary": {"n_eligible": r46["n_eligible"], "n_passed": r46["n_passed"], "ties": r46["n_code6_ties"], "passed": r46["passed"], "top5": r46["candidates"][:5]},
        "prod_20261204_l46_top5": prod_l46[:5],
        "resource_cid689_active": sorted(res_rows, key=lambda x: -(x["sc_out"] or -999)),
    }
    (THIS_DIR / "shadow_dryrun_20261204.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SHADOW DRY-RUN 2026-12-04] PASS | rss={out['rss_mb']:.1f}MB | L46 passed={r46['n_passed']}/{r46['n_eligible']}")
    print("  US Chain 2026-12-04: cid6(Gold)=", chain_summary["6"], "cid8(Metals)=", chain_summary["8"], "cid9(OilChem)=", chain_summary["9"])
    print("  Resource cid6/8/9 active rows:", len(res_rows))
    for r in out["resource_cid689_active"][:10]:
        print("   ", r)


if __name__ == "__main__":
    main()
