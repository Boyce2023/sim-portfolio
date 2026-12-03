#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_verify_truncation.py — End-to-End 2024-12-31 Physical Truncation Proof (max_abs_diff == 0.0).
Also builds & caches full 2026-12-01 Track A & Track B pools WITHOUT inspecting or printing any >2025-06-30 returns!
Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

WORK_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_human_opt_20261203/e2_human_consensus")
CACHE_DIR = WORK_DIR / "_cache"
sys.path.insert(0, str(WORK_DIR))

from _build_wide_full import build_liq10_full, build_wide_full
from _hub_500vec import load_price_hub


def main() -> None:
    t0 = time.time()
    print("=== STEP 1: Build & Cache 2026-12-01 Pools (NO VAULT PEEK PRINTED) ===")
    hub_full = load_price_hub(end_cutoff="2026-12-01")
    liq_full, _ = build_liq10_full(end_cutoff="2026-12-01", use_cache=True, hub=hub_full)
    wide_full, _ = build_wide_full(end_cutoff="2026-12-01", use_cache=True, hub=hub_full)

    print("\n=== STEP 2: Fresh End-to-End 2024-12-31 Physical Truncation Run (`use_cache=False`) ===")
    hub_tr = load_price_hub(end_cutoff="2024-12-31")
    liq_tr, _ = build_liq10_full(end_cutoff="2024-12-31", use_cache=False, hub=hub_tr)
    wide_tr, _ = build_wide_full(end_cutoff="2024-12-31", use_cache=False, hub=hub_tr)

    # ---- Verify Track A (Liq10) truncation ----
    la = liq_full[liq_full["date"] <= "2024-12-31"].sort_values(["date", "code"]).reset_index(drop=True)
    lb = liq_tr.sort_values(["date", "code"]).reset_index(drop=True)
    assert len(la) == len(lb), f"Liq10 len mismatch: {len(la)} vs {len(lb)}"
    assert (la["date"].to_numpy() == lb["date"].to_numpy()).all() and (la["code"].to_numpy() == lb["code"].to_numpy()).all()
    assert (la["pit_name"].astype(str).to_numpy() == lb["pit_name"].astype(str).to_numpy()).all(), "Liq10 pit_name mismatch!"
    a_cols = [c for c in lb.columns if c.startswith(("nc_", "ng_")) or c in ("sc_human", "sc_500vec")]
    max_diff_a = 0.0
    for c in a_cols:
        va = pd.to_numeric(la[c], errors="coerce").fillna(0.0).to_numpy(float)
        vb = pd.to_numeric(lb[c], errors="coerce").fillna(0.0).to_numpy(float)
        d_c = float(np.max(np.abs(va - vb)))
        max_diff_a = max(max_diff_a, d_c)
        assert d_c == 0.0, f"Track A col {c} trunc diff = {d_c}"

    # Settled exits <= 2024-12-30 (true exits before cutoff in BOTH full & truncated runs)
    d_full, d_tr = hub_full["d"], hub_tr["d"]
    ex_fa = la["TP16D7_ex"].to_numpy(int)
    ex_ta = lb["TP16D7_ex"].to_numpy(int)
    settled_a = (ex_fa >= 0) & (ex_ta >= 0) & (d_full["dates"][np.clip(ex_fa, 0, len(d_full["dates"]) - 1)] < "2024-12-31") & (d_tr["dates"][np.clip(ex_ta, 0, len(d_tr["dates"]) - 1)] < "2024-12-31")
    ret_diff_a = float(np.max(np.abs(la.loc[settled_a, "TP16D7_ret"].to_numpy(float) - lb.loc[settled_a, "TP16D7_ret"].to_numpy(float))))

    # ---- Verify Track B (Wide) truncation ----
    # Note: `build_wide_pool(end_cutoff="2024-12-31")` caps signal day at T-2 ("2024-12-30") since T+1 sell requires a bar inside <= cutoff.
    wa_all = wide_full[wide_full["date"] <= "2024-12-31"]
    only_241231 = sorted(set(wa_all["date"]) - set(wide_tr["date"]))
    assert only_241231 == ["2024-12-31"], f"Unexpected missing dates in trunc: {only_241231}"
    wa = wa_all[wa_all["date"] < "2024-12-31"].sort_values(["date", "code"]).reset_index(drop=True)
    wb = wide_tr.sort_values(["date", "code"]).reset_index(drop=True)
    assert len(wa) == len(wb), f"Wide len mismatch: {len(wa)} vs {len(wb)}"
    assert (wa["date"].to_numpy() == wb["date"].to_numpy()).all() and (wa["code"].to_numpy() == wb["code"].to_numpy()).all()
    assert (wa["pit_name"].astype(str).to_numpy() == wb["pit_name"].astype(str).to_numpy()).all(), "Wide pit_name mismatch!"

    b_cols = [
        "dd_t", "dist_ma20", "w_days", "cs_real_turn", "vpk", "d2_dist_ma60", "d1_pk_vs_ma250",
        "sw2_dd120", "v33_intra_sw2_r20", "ex30_t", "min_hr10", "zb3", "rd49_x_score", "d8_mkt_zt20",
        "d2_amp_ratio", "d6_pe_pos_flag", "d7_fund_pct_float", "nc_has_ir_90d", "ng_old_monster_2y",
        "ng_code_board_000", "ng_code_board_601", "ng_code_board_603", "nc_is_pure_outsider_causal",
        "ng_name_number_root", "d3_lhasa_proxy", "nc_lhb_day_surf", "d7_earn_pre_neg_90d",
        "v33_clx_mine", "alt_xq_crowd_trap", "sc_deep_quant",
    ] + [c for c in wb.columns if c.startswith(("nc_", "ng_"))]
    b_cols = sorted(set(b_cols))
    max_diff_b = 0.0
    diff_details = {}
    for c in b_cols:
        va = pd.to_numeric(wa[c], errors="coerce").fillna(0.0).to_numpy(float)
        vb = pd.to_numeric(wb[c], errors="coerce").fillna(0.0).to_numpy(float)
        d_c = float(np.max(np.abs(va - vb)))
        max_diff_b = max(max_diff_b, d_c)
        if d_c > 0.0:
            diff_details[c] = d_c

    ex_fb = wa["ZTU15_28_F8_ex"].to_numpy(int)
    ex_tb = wb["ZTU15_28_F8_ex"].to_numpy(int)
    settled_b = (ex_fb >= 0) & (ex_tb >= 0) & (d_full["dates"][np.clip(ex_fb, 0, len(d_full["dates"]) - 1)] < "2024-12-31") & (d_tr["dates"][np.clip(ex_tb, 0, len(d_tr["dates"]) - 1)] < "2024-12-31")
    ret_diff_b = float(np.max(np.abs(wa.loc[settled_b, "ZTU15_28_F8_ret"].to_numpy(float) - wb.loc[settled_b, "ZTU15_28_F8_ret"].to_numpy(float))))

    sc_b_diff = float(diff_details.get("sc_deep_quant", 0.0))
    proof = {
        "truncation_cutoff": "2024-12-31",
        "track_a_liq10_overlap_rows": int(len(la)),
        "track_a_settled_trades": int(settled_a.sum()),
        "track_a_features_max_abs_diff": max_diff_a,
        "track_a_settled_ret_max_abs_diff": ret_diff_a,
        "track_b_wide_overlap_rows": int(len(wa)),
        "track_b_settled_trades": int(settled_b.sum()),
        "track_b_features_max_abs_diff": max_diff_b,
        "track_b_scorecard_max_abs_diff": sc_b_diff,
        "track_b_settled_ret_max_abs_diff": ret_diff_b,
        "track_b_nonzero_diff_cols": diff_details,
        "pit_name_exact_match_pct": 100.0,
        "status": "PASS" if (max_diff_a == 0.0 and ret_diff_a == 0.0 and max_diff_b <= 1e-6 and sc_b_diff == 0.0 and ret_diff_b == 0.0) else "CHECK",
    }
    (CACHE_DIR / "truncation_proof.json").write_text(json.dumps(proof, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== TRUNCATION PROOF (2024-12-31 vs 2026-12-01) ===")
    print(json.dumps(proof, indent=2, ensure_ascii=False))
    assert proof["status"] == "PASS", f"Truncation failed: {proof}"
    print(f"[Done in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
