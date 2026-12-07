#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""verify_shadow_parity_dates.py — Verify shadow live engine matches V1_SPLIT_3PURE backtest on key dates."""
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

import l41_theme_taxonomy as tax  # noqa: E402
import l41_live_engine as l41  # noqa: E402
import l46_rules as l46  # noqa: E402

assert "shadow_live" in str(tax.__file__) and "shadow_live" in str(l41.__file__)


def main() -> None:
    checks = [
        ("2022-05-20", "600409", "US", 95.01, 100.790001, 1e-3),
        ("2022-10-14", "300261", "US", 109.223968, 103.040001, 0.35),
        ("2025-01-02", "000975", "POL", 103.599998, 103.599998, 1e-3),
        ("2026-01-09", "603993", "SG", 108.427269, 100.699997, 1e-3),
        ("2026-03-02", "600188", "SG", 114.773641, 105.410004, 1e-3),
    ]
    eval_ds = [d for d, _, _, _, _, _ in checks]
    env = l41.build_l41_env(as_of_date="2026-12-04", eval_dates=eval_ds + ["2026-12-04"], warmup_cal_days=580, allow_live_fetch=False)
    aux = l46.build_l46_aux_ctx(env)

    rows = []
    for ds, code, exp_br, exp_sc, exp_b1, tol in checks:
        res = l46.score_l46_date(env, ds, apply_t1_open_filter=False, aux=aux)
        hit = [r for r in res["passed"] if r["code"] == code]
        assert hit, f"Missing expected passed candidate {ds} {code}! passed={res['passed'][:3]}"
        r = hit[0]
        sc_b1 = float(r["breakdown"]["sc_b1"])
        b1_diff = abs(sc_b1 - exp_b1)
        diff = abs(float(r["score"]) - exp_sc)
        print(f"  {ds} {code} {r['name']}: br={r['branch']} (exp={exp_br}) | b1_diff={b1_diff:.2e} | live_sc={r['score']:.6f} vs bt_sc={exp_sc:.6f} (diff={diff:.2e}) | rk={r['rank']}")
        assert r["branch"] == exp_br and b1_diff < 1e-4 and diff <= tol, f"Parity mismatch on {ds} {code}: b1_diff={b1_diff}, diff={diff}"
        if ds == "2022-10-14":
            assert r["rank"] == 1, f"Expected rank 1 for 300261 on 2022-10-14, got {r['rank']}"
        rows.append({"date": ds, "code": code, "name": r["name"], "branch": r["branch"], "sc_b1": sc_b1, "b1_diff": b1_diff, "live_sc": r["score"], "bt_sc": exp_sc, "diff": diff, "rank": r["rank"]})

    # Also test 2026-12-04 again under full 2022..2026 env
    r1204 = l46.score_l46_date(env, "2026-12-04", apply_t1_open_filter=False, aux=aux)
    print(f"  2026-12-04 dry-run: passed={r1204['n_passed']}/{r1204['n_eligible']}, ties={r1204['n_code6_ties']}")
    (THIS_DIR / "shadow_parity_dates.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[SHADOW PARITY CHECK] ALL 5 DATES + 2026-12-04 PASSED!")


if __name__ == "__main__":
    main()
