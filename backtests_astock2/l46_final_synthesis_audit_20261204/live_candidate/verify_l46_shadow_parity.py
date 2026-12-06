#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""verify_l46_shadow_parity.py — Strict Backtest-vs-Live Shadow Parity & 2026-12-04 Dry-Run for L4.6 (T10_Lean4_Spread).

Verifies:
  1. Recent 8 trading days (2026-11-20..2026-12-01) + key 2025/2026 module trigger dates (W2C, W4A_Spread, W5B, W5C, M1, A1c, ROT_AvoidDead):
     - 100% candidate pool match (>= 95.0)
     - 100% Top-5 queue match (ticker, branch, tier, a1c_flag, non_dead)
     - Per-stock score max abs diff < 1e-5
  2. Full read-only dry-run on 2026-12-04 printing pure mechanical candidates + decoupled Buwen macro overlay + BOC defense switch.
  3. AST compliance (zero yfinance, zero forbidden future/qoq cols, ?mode=ro SQLite) & zero modification to production files.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import ast
import gc
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
LIVE_CAND_DIR = Path(__file__).resolve().parent
PROD_DIR = ROOT / "sim-portfolio" / "backtests_astock" / "v3_long_term_strategy"
L46_FINAL_DIR = ROOT / "sim-portfolio" / "backtests_astock2" / "l46_final_synthesis_audit_20261204"
PORTFOLIO_STATE = ROOT / "sim-portfolio" / "portfolio_state.json"
LIVE_STATE = PROD_DIR / "v3_live_state.json"

for _p in (str(LIVE_CAND_DIR), str(PROD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l41_live_engine as l41  # noqa: E402
import l46_rules as l46  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "MISSING"


def load_l46_backtest_truth(target_dates: list[str]) -> dict[str, list[dict[str, Any]]]:
    out_p = "/tmp/l46_t10_truth_sub.json"
    code = f"""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, {str(L46_FINAL_DIR)!r})
from l46_final_common import build_final_context
from l46_final_schemes import FROZEN_FINAL_SPECS, apply_final_scheme

ctx = build_final_context("2026-12-02", "full")
b, w2, w4a, w45 = ctx["b"], ctx["w2"], ctx["w4a"], ctx["w45"]
sp = FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
sc, tier, _, br, hd = apply_final_scheme(ctx, sp)
df = b["df"]
b_rk = b["def_rk"]
a1c_flag = ((b_rk >= 0.80) & (br != "POL")) | (br == "POL")
gr = b["greeks"]
non_dead = ~((br == "ROT") & ((gr["amp20"] < 0.030) | (gr["beta"] < 0.70)))

tset = set({target_dates!r})
m_all = df["date"].astype(str).isin(tset) & (sc >= 95.0)
sub = df.loc[m_all, ["date", "code6", "name", "sw2"]].copy()
sub["sc"] = sc[m_all]
sub["tier"] = tier[m_all].astype(int)
sub["a1c_flag"] = a1c_flag[m_all].astype(int)
sub["non_dead"] = non_dead[m_all].astype(int)
sub["best_comp_rk"] = b_rk[m_all]
sub["br"] = br[m_all]
sub["hd"] = hd[m_all].astype(int)
sub["tie"] = b["feat"]["tie_ortho"][m_all]
sub = sub.sort_values(["date", "tier", "sc", "tie", "code6"], ascending=[True, False, False, False, True], kind="mergesort")
truth = {{str(ds): grp.to_dict("records") for ds, grp in sub.groupby("date", sort=False)}}
for ds in {target_dates!r}:
    truth.setdefault(ds, [])
with open({out_p!r}, "w", encoding="utf-8") as f:
    json.dump(truth, f, ensure_ascii=False)
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    return json.loads(Path(out_p).read_text(encoding="utf-8"))


def audit_candidate_ast() -> dict[str, Any]:
    py_files = sorted(LIVE_CAND_DIR.glob("*.py"))
    yf_hits, fwd_hits, qoq_hits, sqlite_non_ro = 0, 0, 0, 0
    bad_yf = "yf" + "inance"
    pat_fwd = re.compile(r"\bfw" + r"d_[a-zA-Z0-9_]+\b")
    pat_qoq = re.compile(r"\bfund_cnt_" + r"qoq\b")
    for fp in py_files:
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "audit_candidate_ast":
                continue
            for sub in ast.walk(node):
                if isinstance(sub, ast.Import):
                    yf_hits += sum(1 for a in sub.names if bad_yf in a.name)
                elif isinstance(sub, ast.ImportFrom):
                    if sub.module and bad_yf in sub.module:
                        yf_hits += 1
        txt = src.split("\ndef audit_candidate_ast")[0] + src.split("\ndef _check_dates_against_truth")[1] if fp.name == "verify_l46_shadow_parity.py" else src
        fwd_hits += len(pat_fwd.findall(txt))
        qoq_hits += len(pat_qoq.findall(txt))
        if "sqlite3.connect" in src and "?mode=ro" not in src:
            sqlite_non_ro += 1
    assert yf_hits == 0 and fwd_hits == 0 and qoq_hits == 0 and sqlite_non_ro == 0, f"AST failed: {(yf_hits, fwd_hits, qoq_hits, sqlite_non_ro)}"
    return {"n_files": len(py_files), "yfinance": yf_hits, "fwd_cols": fwd_hits, "fund_cnt_qoq": qoq_hits, "sqlite_non_ro": sqlite_non_ro, "compliant": True}


def _check_dates_against_truth(
    env: dict[str, Any], aux: dict[str, Any], truth: dict[str, list[dict[str, Any]]], dates_list: list[str], label: str,
) -> tuple[float, float, bool]:
    max_sc_diff, max_rk_diff, all_pass = 0.0, 0.0, True
    print(f"\n=== [{label}] Checking {len(dates_list)} dates ===")
    for ds in dates_list:
        lv = l46.score_l46_date(env, ds, apply_t1_open_filter=True, aux=aux)
        bt_rows, lv_rows = truth[ds], lv["passed"]
        assert lv["n_code6_ties"] == 0, f"{ds} code6 tie detected: {lv['n_code6_ties']}"
        bt_codes = [str(r["code6"]).zfill(6) for r in bt_rows]
        lv_codes = [str(r["code"]).zfill(6) for r in lv_rows]
        bt_map = {str(r["code6"]).zfill(6): r for r in bt_rows}
        lv_map = {str(r["code"]).zfill(6): r for r in lv_rows}
        only_bt, only_lv = sorted(set(bt_codes) - set(lv_codes)), sorted(set(lv_codes) - set(bt_codes))
        common = sorted(set(bt_codes) & set(lv_codes))

        d_sc = max((abs(float(lv_map[c]["score"]) - float(bt_map[c]["sc"])) for c in common), default=0.0)
        d_rk = max((abs(float(lv_map[c]["best_comp_rk"]) - float(bt_map[c]["best_comp_rk"])) for c in common), default=0.0)
        flag_bad = [
            c for c in common
            if (int(lv_map[c]["tier"]) != int(bt_map[c]["tier"])
                or int(lv_map[c]["a1c_flag"]) != int(bt_map[c]["a1c_flag"])
                or int(lv_map[c]["non_dead"]) != int(bt_map[c]["non_dead"])
                or int(lv_map[c]["hold_days"]) != int(bt_map[c]["hd"])
                or str(lv_map[c]["branch"]) != str(bt_map[c]["br"]))
        ]
        max_sc_diff, max_rk_diff = max(max_sc_diff, d_sc), max(max_rk_diff, d_rk)
        top5_ok = (bt_codes[:5] == lv_codes[:5])
        pool_ok = (only_bt == [] and only_lv == [] and d_sc < 1e-5 and not flag_bad and bt_codes == lv_codes)
        ok = top5_ok and pool_ok
        if not ok:
            all_pass = False
        t1_s = (
            f"{lv_codes[0]}({lv_rows[0]['branch']} T{lv_rows[0]['tier']} a1c={lv_rows[0]['a1c_flag']} "
            f"nd={lv_rows[0]['non_dead']} sc={lv_rows[0]['score']:.4f} w5b={lv_rows[0]['w5b_unlocked']} w5c={lv_rows[0]['w5c_rescued']})"
        ) if lv_rows else "EMPTY"
        print(
            f"  {ds}: bt_n={len(bt_rows):2d} lv_n={len(lv_rows):2d} | top5_ok={top5_ok} pool_ok={pool_ok} {t1_s} | "
            f"sc_diff={d_sc:.2e} rk_diff={d_rk:.2e} flag_bad={flag_bad[:3]} only_bt={only_bt[:3]} only_lv={only_lv[:3]}"
        )
    return max_sc_diff, max_rk_diff, all_pass


def main() -> None:
    t0 = time.time()
    hashes_before = {
        "portfolio_state": _sha256(PORTFOLIO_STATE),
        "v3_live_state": _sha256(LIVE_STATE),
        "l45_rules": _sha256(PROD_DIR / "l45_rules.py"),
        "l41_live_engine": _sha256(PROD_DIR / "l41_live_engine.py"),
    }

    recent_8 = [
        "2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25",
        "2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01",
    ]
    key_mech = [
        "2025-06-25",  # W5C SG t4 blink floor (300476)
        "2025-09-05",  # W4A_Spread sub_buw flip (300757 > 300618)
        "2026-04-01",  # W5B US hardware rebound -> overseas (002916)
        "2026-04-22",  # SG + A1c + W4A_Spread
        "2026-05-28",  # PB + W2C + W4A_Spread
        "2026-06-30",  # W2C (-4.02pt on 300456) + SG + US
        "2026-07-21",  # POL + M1 blocks #1
        "2026-07-31",  # W5B multi-candidate overseas queue (Tier=0)
        "2026-09-18",  # ROT + ROT_AvoidDead (non_dead=0, Tier=0)
    ]
    all_dates = sorted(set(recent_8 + key_mech))

    print(f"[1/4] Loading frozen L4.6 (T10_Lean4_Spread) backtest truth for {len(all_dates)} dates...")
    truth = load_l46_backtest_truth(all_dates)
    gc.collect()

    print("[2/4] Building self-contained L4.6 shadow env (2025-06-25..2026-12-04, ZERO _cache)...")
    env = l41.build_l41_env(as_of_date="2026-12-04", eval_dates=all_dates + ["2026-12-04"])
    crit = [k for k, v in env["feed_status"].items() if v.get("critical")]
    assert not crit, f"Critical feed errors: {crit}"
    aux = l46.build_l46_aux_ctx(env, cutoff="2026-12-04")

    d_sc1, d_rk1, ok1 = _check_dates_against_truth(env, aux, truth, recent_8, "RECENT 8 TRADING DAYS")
    d_sc2, d_rk2, ok2 = _check_dates_against_truth(env, aux, truth, key_mech, "KEY MODULE & BRANCH DATES")
    max_sc_diff, max_rk_diff, all_pass = max(d_sc1, d_sc2), max(d_rk1, d_rk2), (ok1 and ok2)

    print("\n[3/4] Running 2026-12-04 Read-Only Live Dry-Run...")
    res_1204 = l46.score_l46_date(env, "2026-12-04", apply_t1_open_filter=False, aux=aux)
    print(
        f"[DRY-RUN 2026-12-04 EOD] model={res_1204['model_id']} | eligible={res_1204['n_eligible']} "
        f"| passed={res_1204['n_passed']} | mkt_strong_t4={res_1204['mkt_has_strong_t4']} "
        f"| m1_blk={res_1204['n_m1_blocked']} | w5c={res_1204['n_w5c_rescued']} | w5b={res_1204['n_w5b_unlocked']} "
        f"| us_reb_ok={res_1204['us_reb_ok']} | ov_cnt={res_1204['ov_day_cnt']} | ties={res_1204['n_code6_ties']}"
    )
    cands_show = res_1204["passed"][:10] if res_1204["passed"] else res_1204["candidates"][:10]
    cand_df = pd.DataFrame(cands_show)
    ov_df = l46.apply_buwen_macro_overlay(cand_df)
    top1_c = res_1204["passed"][0] if res_1204["passed"] else None
    boc_sw = l46.check_boc_defense_switch(env, "2026-12-04", top1_candidate=top1_c)

    if ov_df.empty:
        print("  (Zero candidates > -1e8 on 2026-12-04 EOD)")
    else:
        assert (ov_df["score"] == cand_df["score"]).all(), "Overlay mutated mechanical score!"
        for r in ov_df.itertuples(index=False):
            print(
                f"  #{r.rank} {r.ticker} {r.name} [{r.branch}] mech_sc={r.score:.4f} passed={r.passed} "
                f"w2c=-{r.w2c_pen:.2f} w4a={r.w4a_adj:+.2f} nd={r.non_dead} | "
                f"buwen_delta={r.buwen_macro_delta:+.0f} zsxq_col={r.zsxq_collision_flag or 'NO'} | {r.buwen_reason}"
            )
    print(f"[BOC DEFENSE SWITCH 2026-12-04] action={boc_sw['action_hint']} | boc_ok={boc_sw['boc_ok']} | {boc_sw['reason']}")

    print("\n[4/4] AST & Production Untouched Integrity Audit...")
    ast_res = audit_candidate_ast()
    hashes_after = {
        "portfolio_state": _sha256(PORTFOLIO_STATE),
        "v3_live_state": _sha256(LIVE_STATE),
        "l45_rules": _sha256(PROD_DIR / "l45_rules.py"),
        "l41_live_engine": _sha256(PROD_DIR / "l41_live_engine.py"),
    }
    assert hashes_before == hashes_after, f"Production state modified! {hashes_before} vs {hashes_after}"
    rss = l41.rss_mb()
    print(
        f"\n[L4.6 SHADOW PARITY SUMMARY] elapsed={time.time()-t0:.1f}s | peak_rss={rss:.1f} MB | "
        f"max_sc_diff={max_sc_diff:.2e} | max_rk_diff={max_rk_diff:.2e} | ALL_PASS={all_pass} | "
        f"AST={ast_res} | PROD_UNTOUCHED=True"
    )
    assert rss < 2000.0, f"Peak RSS exceeded 2000 MB: {rss}"
    assert all_pass, "L4.6 shadow parity verification FAILED!"


if __name__ == "__main__":
    main()
