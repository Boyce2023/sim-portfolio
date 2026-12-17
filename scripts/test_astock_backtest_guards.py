#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""test_astock_backtest_guards.py — Positive & adversarial negative tests for S6.2 anti-stale-pool guards."""
from __future__ import annotations
import sys, tempfile
from pathlib import Path
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(Path.home() / ".claude/hooks"))
import astock_backtest_engine as abe
import verify_astock_rd_gate as rdg
from role_rules import rules_astock


def _must_fail(fn, expect_tok: str, label: str) -> None:
    try:
        fn()
    except AssertionError as exc:
        assert expect_tok in str(exc), f"{label}: missing {expect_tok} in {exc}"
        print(f"  [PASS-BLOCK] {label}: caught {expect_tok}")
        return
    raise AssertionError(f"{label}: expected failure containing {expect_tok} but passed!")


def main() -> None:
    pkg = abe.load_s62_ssot(verify_sha=True)
    lg = pd.read_csv(abe.SSOT_TRADES_CSV)
    v2, v3, t2_m2, t2_m3, hi = pkg["v2_s62"], pkg["v3_s62"], pkg["t2_m2_s62"], pkg["t2_m3_s62"], pkg["hi_dt"]

    # 1. Positive: real S6.2 SSOT passes both M2 & M3 cleanly
    r2 = abe.validate_pool_and_ledger(v2, t2_m2, lg[lg["window"] == "M2_IS"], "2021-11-16", "2024-12-31", ssot_version=pkg["version"])
    r3 = abe.validate_pool_and_ledger(v3, t2_m3, lg[lg["window"] == "M3_OOS"], "2025-02-13", hi, ssot_version=pkg["version"])
    assert r2["ok"] and r3["ok"]
    print(f"  [PASS-REAL] M2({r2['n_ledger']}) + M3({r3['n_ledger']}) S6.2 SSOT verified green")

    # 2. Negative A: missing s_duli_kayidong MUST fail closed
    v3_nokd = v3[v3["sid"] != "s_duli_kayidong"].copy()
    _must_fail(lambda: abe.validate_pool_and_ledger(v3_nokd, t2_m3, None, "2025-02-13", hi), "MISSING_LIVE_STRATEGY: s_duli_kayidong", "MissingKayidong")

    # 3. Negative B: 2025 out-of-window s_5ban MUST fail closed
    v3_bad5 = pd.concat([v3, pd.DataFrame([{"buy_date": "2025-07-01", "sid": "s_5ban", "code6": "001236"}])], ignore_index=True)
    _must_fail(lambda: abe.validate_pool_and_ledger(v3_bad5, t2_m3, None, "2025-02-13", hi), "OUT_OF_WINDOW_POOL: s_5ban", "OutOfWindow5ban")

    # 4. Negative C: opaque tier2_fill in ledger MUST fail closed
    lg_bad = lg[lg["window"] == "M3_OOS"].copy()
    lg_bad.iloc[0, lg_bad.columns.get_loc("cn_strategy")] = "tier2_fill"
    _must_fail(lambda: abe.validate_pool_and_ledger(v3, t2_m3, lg_bad, "2025-02-13", hi), "OPAQUE_LABEL", "OpaqueTier2Fill")

    # 5. Negative D: R&D gate catches stale pool ref, old hardcoded S45_PRIO, tier2_fill & out-of-window CSV
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        (tp / "bad_bt.py").write_text('p = open("portfolio_pools_enriched.pkl", "rb")\nS45_PRIO = {"s_duli_20cm": 0.2}\n', encoding="utf-8")
        (tp / "trades_best.csv").write_text("buy_date,code6,sid\n2025-07-01,001236,s_5ban\n2026-12-08,301316,tier2_fill\n", encoding="utf-8")
        fails, warns = [], []
        rdg._check_astock_ssot_and_hygiene(tp, fails, warns)
        joined = " | ".join(fails)
        for tok in ("G_STALE_POOL_REF", "G_HARDCODED_OLD_PRIO", "G_OPAQUE_TIER2_FILL", "G_OUT_OF_WINDOW_TRADE"):
            assert tok in joined, f"RD gate missed {tok}: {fails}"
        print(f"  [PASS-RDGATE] caught all 4 poisoned backtest violations ({len(fails)} fails)")

    # 6. Negative E: Runtime PreToolUse / Stop hooks block stale pool execution & unquoted tier2_fill
    blk_pool = rules_astock.check_stop("", "", "", [{"name": "run_command", "Arguments": {"CommandLine": "python3 -c \"open('portfolio_pools_enriched.pkl')\""}}])
    assert blk_pool and "旧回测底池硬拦截" in blk_pool, f"Hook missed stale pool: {blk_pool}"
    ok_ro = rules_astock.check_stop("", "", "", [{"name": "run_command", "Arguments": {"CommandLine": "rg portfolio_pools_enriched.pkl sim-portfolio/"}}])
    assert ok_ro is None, f"Hook falsely blocked rg: {ok_ro}"
    blk_t2 = rules_astock.check_stop("", "这笔 301316 来自 tier2_fill 策略", "", [])
    assert blk_t2 and "策略名未解析拦截" in blk_t2, f"Hook missed tier2_fill: {blk_t2}"
    print("  [PASS-HOOK] runtime stale-pool block + readonly pass + tier2_fill stop block verified")

    # 7. Symmetry helper catches below-threshold promotion when dropping negative penalty
    df_sym = pd.DataFrame({"sc": [85.0, 91.0], "delta": [-8.0, 3.0], "can_buy": [True, True]})
    sym = abe.audit_factor_drop_symmetry(df_sym, "sc", "delta", 90.0, "can_buy")
    assert sym["n_promoted"] == 1 and sym["n_dropped"] == 1
    print("  [PASS-SYMMETRY] factor-drop two-sided promotion/drop checker verified")
    print("=== ALL 7 ASTOCK BACKTEST GUARD TESTS PASS (0 ERRORS) ===")


if __name__ == "__main__":
    main()
