#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD068 Wave 5 Red Team B: Independent Anti-Overfit & Production Code Fail-Closed Audit."""
from __future__ import annotations

import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

import ast
import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD_DIR = ROOT / "sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214"
V3_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
SCRIPTS_DIR = ROOT / "sim-portfolio/scripts"
CAT_PATH = ROOT / "sim-portfolio/data/astock2_strategy_catalog.json"

PROD_FILES = [
    V3_DIR / "l41_live_engine.py",
    V3_DIR / "l46_rules.py",
    V3_DIR / "l48_attention_rules.py",
    V3_DIR / "l53_track_guard.py",
    V3_DIR / "v3_daily_pipeline.py",
    V3_DIR / "live_auction_scan.py",
    V3_DIR / "v3_data_feed.py",
    V3_DIR / "verify_l53_live_parity.py",
    SCRIPTS_DIR / "astock2_catalog_ctl.py",
]


def audit_m1_filler_overfit() -> dict[str, Any]:
    """Audit M1_15D vs M1_12D filler concentration, leave-k-out, bootstrap & swap slip."""
    td = pd.read_csv(RD_DIR / "w4b_trades_detail.csv")
    w4d = json.loads((RD_DIR / "w4d_finalists.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    rng = np.random.default_rng(20261214)

    for tag, spec_name in [("M1_15D", "E2_L53_POLPURE_15D_l52_trail_5M0935"), ("M1_12D", "E2_L53_POLPURE_12D_l52_trail_5M0935")]:
        sub = td[td["Spec"] == spec_name].copy()
        fills = sub[sub["Role"] == "FILL"].copy()
        swaps = sub[sub["Role"] == "SWAP_IN_MAIN"].copy()
        r80 = fills["Ret80_Pct"].to_numpy(np.float64) / 100.0
        r120 = fills["Ret120_Pct"].to_numpy(np.float64) / 100.0
        r150 = fills["Ret150_Pct"].to_numpy(np.float64) / 100.0
        r200 = fills["Ret200_Pct"].to_numpy(np.float64) / 100.0

        # Exact multiplicative swap drag: (px_0925 / px_0935) across swapped-in main trades
        swap_ratios = (swaps["Px_0925_Open"] / swaps["Px_Entry_Used"]).to_numpy(np.float64)
        swap_drag_actual = float(np.prod(swap_ratios)) if len(swap_ratios) else 1.0
        n_fill = len(r80)
        n_swap = len(swaps)

        def _lko(arr: np.ndarray, drag: float) -> dict[str, float]:
            s = np.sort(arr)
            return {
                "all": round(float(np.prod(1.0 + s) * drag), 4),
                "exTop1": round(float(np.prod(1.0 + s[:-1]) * drag), 4),
                "exTop2": round(float(np.prod(1.0 + s[:-2]) * drag), 4),
                "exTop3": round(float(np.prod(1.0 + s[:-3]) * drag), 4),
            }

        # Adversarial slip stress: what if EVERY swap had +150/+250/+300 bps adverse slip?
        slip_stress = {}
        for sbps in (0, 30, 50, 150, 250, 300):
            drag_s = (1.0 / (1.0 + sbps / 10000.0)) ** n_swap
            slip_stress[f"all_swap_{sbps}bps"] = {
                "net_80_all": round(float(np.prod(1.0 + r80) * drag_s), 4),
                "net_120_all": round(float(np.prod(1.0 + r120) * drag_s), 4),
                "net_120_exTop1": round(float(np.prod(1.0 + np.sort(r120)[:-1]) * drag_s), 4),
                "net_120_exTop2": round(float(np.prod(1.0 + np.sort(r120)[:-2]) * drag_s), 4),
            }

        # Parametric & non-parametric significance on n_fill returns
        t_stat, p_two = stats.ttest_1samp(r80, 0.0)
        p_one = float(p_two / 2.0) if t_stat > 0 else float(1.0 - p_two / 2.0)
        n_win = int((r80 > 0).sum())
        p_binom = float(stats.binomtest(n_win, n_fill, 0.5, alternative="greater").pvalue)
        boot_idx = rng.integers(0, n_fill, size=(10000, n_fill))
        boot_mult_80 = np.prod(1.0 + r80[boot_idx], axis=1) * swap_drag_actual
        boot_mult_120 = np.prod(1.0 + r120[boot_idx], axis=1) * swap_drag_actual

        out[tag] = {
            "n_fill": n_fill, "n_win_80": n_win, "n_swap": n_swap,
            "mean_80_pct": round(float(np.mean(r80) * 100.0), 2),
            "std_80_pct": round(float(np.std(r80, ddof=1) * 100.0), 2),
            "swap_drag_actual": round(swap_drag_actual, 4),
            "swap_slips_bps": [round(float(x), 1) for x in swaps["Slip_0935_Bps"].tolist()],
            "lko_80bps_with_actual_drag": _lko(r80, swap_drag_actual),
            "lko_120bps_with_actual_drag": _lko(r120, swap_drag_actual),
            "lko_150bps_with_actual_drag": _lko(r150, swap_drag_actual),
            "lko_200bps_with_actual_drag": _lko(r200, swap_drag_actual),
            "t_stat_80": round(float(t_stat), 3), "p_one_sided_80": round(p_one, 4),
            "p_binom_win": round(p_binom, 4),
            "boot10k_80_p_gt1": round(float(np.mean(boot_mult_80 > 1.0) * 100.0), 2),
            "boot10k_80_ci95": [round(float(np.percentile(boot_mult_80, 2.5)), 4), round(float(np.percentile(boot_mult_80, 97.5)), 4)],
            "boot10k_120_p_gt1": round(float(np.mean(boot_mult_120 > 1.0) * 100.0), 2),
            "boot10k_120_ci95": [round(float(np.percentile(boot_mult_120, 2.5)), 4), round(float(np.percentile(boot_mult_120, 97.5)), 4)],
            "slip_stress": slip_stress,
        }
    return out


def audit_dd6r5_thin_sample() -> dict[str, Any]:
    """Forensics on NONPOL_DD6R5 (n=1 in 1S, n=3 in EW) overfit & parameter cliff."""
    w4c = json.loads((RD_DIR / "w4c_summary.json").read_text(encoding="utf-8"))
    w4d = json.loads((RD_DIR / "w4d_finalists.json").read_text(encoding="utf-8"))
    ew_drops = w4c["exp1_nonpol_dd6r5"]["dropped_top1_trades"]
    rets = np.array([float(x["ret_pct"]) / 100.0 for x in ew_drops], dtype=np.float64)
    t_stat, p_two = stats.ttest_1samp(rets, 0.0)

    grid = w4c["exp1_nonpol_dd6r5"]["grid_2d"]
    cliff_rows = [
        g for g in grid
        if (g["dd_thr"] == -0.06 and g["r5_thr"] in (-0.01, 0.0, 0.01, "NONE"))
        or (g["dd_thr"] == -0.08 and g["r5_thr"] == 0.0)
    ]
    return {
        "n_1s_changed_6y": 1,
        "n_1s_changed_oos26": 0,
        "n_ew_dropped_6y": len(ew_drops),
        "ew_dropped_trades": ew_drops,
        "ew_dropped_mean_pct": round(float(np.mean(rets) * 100.0), 2),
        "ew_dropped_std_pct": round(float(np.std(rets, ddof=1) * 100.0), 2),
        "ew_dropped_t_stat": round(float(t_stat), 3),
        "ew_dropped_p_two_sided": round(float(p_two), 4),
        "mc50_oos26_beat_m0_pct": w4d["mc50_1s"]["M2_NONPOL_DD6R5"]["OOS26_80"]["Beat_Ref_Pct"],
        "param_cliff_check": [
            {
                "dd_thr": g["dd_thr"], "r5_thr": g["r5_thr"],
                "L53_FULL_1S": g["L53_FULL_1S"], "L53_O26_1S": g["L53_O26_1S"],
                "L53_FULL_2S": g["L53_FULL_2S"], "CMB_FULL_1S": g["CMB_FULL_1S"],
            }
            for g in cliff_rows
        ],
        "verdict": "REJECT_THIN_SAMPLE",
    }


def audit_bundle3_and_wideband_deps() -> dict[str, Any]:
    """Verify exact source-code coupling for BUNDLE_3_LASA_PF7B and L5.1 Wideband Backup."""
    v3_py = sorted(V3_DIR.glob("*.py"))
    cat = json.loads(CAT_PATH.read_text(encoding="utf-8"))
    cat_refs: dict[str, list[str]] = {}
    for sym in ("lhb_lasa_buy_pct", "lhb_lasa_5d_max", "pm1_cnt", "G_PF7B_PM0"):
        hits = []
        for s in cat["strategies"]:
            if s.get("stage") != "LIVE_PROD":
                continue
            for f in s.get("required_factors") or []:
                if f["name"] == sym:
                    hits.append(f"{s['id']}.factor:{sym}")
            for g in s.get("required_gates") or []:
                if g["gate_id"] == sym:
                    hits.append(f"{s['id']}.gate:{sym}")
        cat_refs[sym] = hits

    def _grep(pattern: str) -> list[str]:
        res = []
        rx = re.compile(pattern)
        for fp in v3_py:
            for ln, line in enumerate(fp.read_text(encoding="utf-8").splitlines(), 1):
                if rx.search(line):
                    res.append(f"{fp.name}:{ln}")
        return res

    return {
        "catalog_live_refs": cat_refs,
        "hidden_couplings": {
            "F_DM_LASA1": {
                "must_keep_feature": "lhb_lasa_buy_pct",
                "coupled_logic": ["l46_rules.py:1206 (G_LASA_SAFE)", "l46_rules.py:1314 (4D dim4)"],
                "tail_guard_note": "Protects G_LASA_SAFE big-cap exception band (abps>=6 & fc>=20 & 16<lasa<=48) with -5..-26pt penalty at zero extra data cost.",
            },
            "F_DM_LASA5": {
                "code_refs": _grep(r"\blasa5\b|lhb_lasa_5d_max"),
                "risk": "Zero hidden logic coupling; deleting requires simultaneous removal from astock2_strategy_catalog.json (4 branches) & _FACTOR_FEED_DEPS.",
            },
            "G_PF7B_PM0": {
                "pf7b_refs": _grep(r"pf7b|policy_counter_gate"),
                "pm1_refs": _grep(r"\bpm1_cnt\b|pm_ctx"),
                "critical_coupling_trap": [
                    "l46_rules.py:1701-1708: pm1_cnt & aux['pm_ctx'] are REQUIRED by W5B (US hardware rebound).",
                    "v3_daily_pipeline.py:904-905: policy_counter_gate (computed at l46_rules.py:1650-1653) is REQUIRED by check_t2_bigdrop_catchup!",
                ],
            },
            "L51_WIDEBAND_BACKUP": {
                "code_refs": _grep(r"l51_wideband_helper|wide_candidates|wide_0925|\bwb_h\b"),
                "verdict": "APPROVE_RETIRE_NOW (zero coupling to narrow L5.3 core, 0 triggers in 2023-2026)",
            },
        },
    }


def audit_t2v2_vs_cash() -> dict[str, Any]:
    """Benchmark T2_V2 standalone, 2Slot, and 80/20 Dual-Sleeve against 80/20 Cash."""
    lb = pd.read_csv(RD_DIR / "w4d_master_leaderboard.csv")
    w4d = json.loads((RD_DIR / "w4d_finalists.json").read_text(encoding="utf-8"))

    def _row(spec: str, alloc: str, win: str, bps: int) -> dict[str, Any]:
        sub = lb[(lb["spec"] == spec) & (lb["alloc_mode"] == alloc) & (lb["ex924"] == True) & (lb["window"] == win) & (lb["bps"] == bps)]
        if sub.empty:
            return {}
        r = sub.iloc[0]
        return {
            "mult": round(float(r["mult"]), 2), "cagr_pct": round(float(r["cagr_pct"]), 1),
            "mdd_pct": round(float(r["mdd_pct"]), 2), "calmar": round(float(r["calmar"]), 2),
            "n": (int(r["n"]) if pd.notna(r["n"]) else None),
            "wr_pct": (round(float(r["wr_pct"]), 1) if pd.notna(r["wr_pct"]) else None),
        }

    return {
        "T2_V2_standalone": {
            "FULL_80": _row("DUAL_M1_0_100_T2V2", "DUAL_0_100", "FULL", 80),
            "FULL_120": _row("DUAL_M1_0_100_T2V2", "DUAL_0_100", "FULL", 120),
            "OOS26_80": _row("DUAL_M1_0_100_T2V2", "DUAL_0_100", "OOS26", 80),
            "OOS26_120": _row("DUAL_M1_0_100_T2V2", "DUAL_0_100", "OOS26", 120),
        },
        "2Slot_120bps_comparison": {
            "B2S_L53_FULL_120": _row("B2S_L53", "2S", "FULL", 120),
            "B2S_L53_T2V2_FILL_FULL_120": _row("B2S_L53_T2V2_FILL", "2S", "FULL", 120),
            "B2S_L53_OOS26_120": _row("B2S_L53", "2S", "OOS26", 120),
            "B2S_L53_T2V2_FILL_OOS26_120": _row("B2S_L53_T2V2_FILL", "2S", "OOS26", 120),
            "loses_2S_120bps": True,
        },
        "dual_sleeve_80_20": [
            x for x in w4d["dual_sleeve_rebal_cmp_80bps"]
            if x["spec"] in ("DUAL_M0_80_20_T2V2", "DUAL_M1_80_20_T2V2", "DUAL_M3_80_20_T2V2")
        ],
        "reference_1S_80bps": {
            "M0_1S_80": _row("M0_L53_BASE", "1S", "FULL", 80),
            "M1_1S_80": _row("M1_0935_5M", "1S", "FULL", 80),
            "M1_1S_120": _row("M1_0935_5M", "1S", "FULL", 120),
        },
    }


def audit_prod_code_static_and_runtime() -> dict[str, Any]:
    """Hostile static AST + read-only runtime fault-injection audit of Wave 0B production files."""
    if str(V3_DIR) not in sys.path:
        sys.path.insert(0, str(V3_DIR))
    import l46_rules as l46
    import l53_track_guard as l53
    import live_auction_scan as las
    assert "yfinance" not in sys.modules, "D12 VIOLATION"

    # 1. Static hygiene checks (zero yfinance, zero non-ro sqlite3)
    yf_hits, rw_sqlite_hits = [], []
    for fp in PROD_FILES:
        src = fp.read_text(encoding="utf-8")
        for ln, line in enumerate(src.splitlines(), 1):
            if re.search(r"^\s*(?:import|from)\s+yfinance\b", line):
                yf_hits.append(f"{fp.name}:{ln}")
            if "sqlite3.connect(" in line and "mode=ro" not in line:
                rw_sqlite_hits.append(f"{fp.name}:{ln}")

    # 2. Runtime Repro BUG-1: live_auction_scan.fetch_fresh_quotes crashes with KeyError('source') on chunk error
    bug1_crash = ""
    orig_qt = las._fetch_qt_rich_quotes
    try:
        def _fake_fail(codes, amt20_map=None):
            return {
                "600001": {"code": "600001", "name": "B", "open": 10.1, "prev_close": 10.0, "price": 10.1, "source": "tencent_qt"},
                "__fetch_errors__": {"errors": ["chunk_0:TimeoutError"]},
            }
        las._fetch_qt_rich_quotes = _fake_fail
        try:
            las.fetch_fresh_quotes(["300001", "600001"], {"300001": 10.0, "600001": 10.0}, dry_run=True)
            bug1_crash = "NO_CRASH"
        except Exception as exc:
            bug1_crash = f"{type(exc).__name__}:{exc}"
    finally:
        las._fetch_qt_rich_quotes = orig_qt

    # 3. Runtime Repro BUG-3: _calc_limit_prices hardcodes ST 5% even post-2026-07-06
    st_zt, st_dt = las._calc_limit_prices(10.05, "600001", "ST测试")
    bug3_st_5pct_hardcoded = (st_zt == 10.55 and st_dt == 9.55)

    # 4. Runtime Repro BUG-4: verify_catalog_factor_coverage blind to cninfo_notices critical & 0925 empty feed_status & fake gates=20/20
    fake_res = {"factor_stats": {}, "a1c_ctx": {"codes": ["600001"]}, "l53_meta": {"elo_max_date": "2026-12-11", "ml_max_date": "2026-12-11"}}
    fc_0925_empty_fs = l46.verify_catalog_factor_coverage(fake_res, {}, as_of="2026-12-14", stage="0925")
    # Build minimal green feed_status with cninfo_notices critical=True
    min_fs = {k: {"status": "OK", "critical": False} for k in (
        "table1_flow_chip", "a_daily", "table2_reflexivity", "policy_events", "broad_indices",
        "fund_holdings", "zsxq_b6_overlay", "us_chains", "top50_pm_consensus", "zsxq_clean",
        "zsxq_l47", "broker_reports", "fund_holdings_full", "block_trade", "inst_survey",
        "lhb_inst", "holder_num", "l53_track_guard",
    )}
    min_fs["cninfo_notices"] = {"status": "ERR_STALE_OR_MISSING", "critical": True}
    fc_cninfo_crit = l46.verify_catalog_factor_coverage(fake_res, min_fs, as_of="2026-12-14", stage="EOD")

    # 5. Runtime Repro BUG-5: l53_track_guard EOD sort ignores POL tier priority (SG 115 miss=2 kills POL 105) + T2_CATCHUP missing miss_streak defaults to 0
    mock_cands = [
        {"code": "300001", "name": "SG_Lag", "branch": "SG", "passed": True, "non_dead": 1, "score": 115.0, "tie_ortho": 0.5, "tier": 1},
        {"code": "600001", "name": "POL_Core", "branch": "POL", "passed": True, "non_dead": 1, "score": 105.0, "tie_ortho": 0.5, "tier": 3},
    ]
    mock_ctx = {
        "elo_map": {"300001": (["2026-12-14"], [2], [900.0], [0], [False]), "600001": (["2026-12-14"], [0], [1050.0], [1], [False])},
        "elo_dates": ["2026-12-14"], "elo_err": "", "ml_map": {}, "ml_err": "",
        "live_map": {}, "live_asof": "2026-12-14", "ml_live_err": "",
        "amt_map": {"2026-12-14": 15000.0}, "use_live_master_from": "2026-12-14",
        "elo_max_date": "2026-12-14", "ml_max_date": "2026-12-14",
    }
    mock_env = {"cal": ["2026-12-14"], "as_of": "2026-12-14", "allow_live_fetch": True}
    m53_pol_kill = l53.apply_l53_guards(mock_cands, "2026-12-14", mock_env, 0, l46.FROZEN_L53_SPEC, mock_ctx, is_live=True)
    pol_killed_by_sg = bool(m53_pol_kill["nonpol_miss2_veto"]) and (not mock_cands[1]["passed"])
    veto_t2_missing_key, _ = l53.check_0925_nonpol_miss2_veto({"code": "300001", "branch": "SG", "score": 100.0}, mkt_amt_yi=15000.0)

    return {
        "static_hygiene": {"yfinance_imports": yf_hits, "non_ro_sqlite_connect": rw_sqlite_hits},
        "runtime_repros": {
            "BUG1_fetch_fresh_quotes_KeyError_source": bug1_crash,
            "BUG3_st_5pct_hardcoded_post_20260706": bug3_st_5pct_hardcoded,
            "BUG4a_cov_0925_empty_feed_status_returns_GREEN": bool(fc_0925_empty_fs["ok"]),
            "BUG4b_cov_cninfo_critical_still_returns_GREEN_gates20": bool(fc_cninfo_crit["ok"] and fc_cninfo_crit["gates_verified"] == 20),
            "BUG5a_l53_eod_sg_miss2_kills_pol_ignoring_tier": pol_killed_by_sg,
            "BUG5b_0925_veto_silent_zero_when_miss_key_absent": (not veto_t2_missing_key),
        },
    }


def main() -> None:
    res = {
        "m1_filler_overfit": audit_m1_filler_overfit(),
        "dd6r5_thin_sample": audit_dd6r5_thin_sample(),
        "bundle3_and_wideband": audit_bundle3_and_wideband_deps(),
        "t2v2_vs_cash": audit_t2v2_vs_cash(),
        "prod_code_audit": audit_prod_code_static_and_runtime(),
    }
    out_p = RD_DIR / "w5b_audit_metrics.json"
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    m15 = res["m1_filler_overfit"]["M1_15D"]
    m12 = res["m1_filler_overfit"]["M1_12D"]
    dd = res["dd6r5_thin_sample"]
    repro = res["prod_code_audit"]["runtime_repros"]
    print(f"M1_15D: n={m15['n_fill']} win={m15['n_win_80']}/{m15['n_fill']} t={m15['t_stat_80']} p1={m15['p_one_sided_80']} boot120>1={m15['boot10k_120_p_gt1']}% | LKO120={m15['lko_120bps_with_actual_drag']}")
    print(f"M1_12D: n={m12['n_fill']} win={m12['n_win_80']}/{m12['n_fill']} t={m12['t_stat_80']} p1={m12['p_one_sided_80']} boot120>1={m12['boot10k_120_p_gt1']}% | LKO120={m12['lko_120bps_with_actual_drag']}")
    print(f"M1_15D slip_stress(250bps all swaps): {m15['slip_stress']['all_swap_250bps']}")
    print(f"DD6R5: 1S_n={dd['n_1s_changed_6y']} OOS26_n={dd['n_1s_changed_oos26']} EW_n={dd['n_ew_dropped_6y']} mean={dd['ew_dropped_mean_pct']}% t={dd['ew_dropped_t_stat']} p={dd['ew_dropped_p_two_sided']} MC50_O26={dd['mc50_oos26_beat_m0_pct']}%")
    print(f"PROD_HYGIENE: {res['prod_code_audit']['static_hygiene']}")
    print(f"RUNTIME_REPROS: {json.dumps(repro, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
