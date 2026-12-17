#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_causality_collinearity_and_fdr_audit.py — W6 causality, collinearity, L2 tox contradiction & global FDR audit."""
from __future__ import annotations

import os, pickle, re, sqlite3, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
RD_S62 = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217"
RD_OH3 = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217"
OUT = RD_S62 / "w6_s62_joint_qa"
OUT.mkdir(parents=True, exist_ok=True)


def audit_causality_and_collinearity() -> pd.DataFrame:
    w1 = pd.read_parquet(RD_S62 / "w1_prezt_bad_pattern_penalties/w1_prezt_features.parquet")
    w1["buy_date"] = w1["buy_date"].astype(str).str[:10]
    w1["sig_date"] = w1["sig_date"].astype(str).str[:10]
    w1["ws_date"] = w1["ws_date"].astype(str).str[:10]
    # Note: 6 s_duli_4b rows are tail 14:55 entries where sig_date == buy_date; all others strictly ws_date < sig_date < buy_date
    bad_ws = int((w1["ws_date"] >= w1["sig_date"]).sum())
    bad_sig = int((w1["sig_date"] > w1["buy_date"]).sum())
    print(f"[Causality] W1 rows={len(w1)}, ws>=sig={bad_ws}, sig>buy={bad_sig}")

    rows = []
    pairs = [
        ("s_3to4", "zt_cnt_pre20", ["dd20_hl", "pos20_cc", "overhead_amt_ratio_20d", "days_since_peak_60d"]),
        ("s_3to4", "stepup_20d", ["dd20_hl", "pos20_cc", "overhead_amt_ratio_20d"]),
        ("s_2to3", "ret_pre20", ["dd20_hl", "dd60_hl", "pos20_cc", "overhead_amt_ratio_20d"]),
        ("s_1to2", "ret_pre20", ["dd20_hl", "dd60_hl", "runup_20d_hl", "overhead_amt_ratio_20d"]),
        ("s_1to2", "bias20_pre", ["dd20_hl", "pos20_cc", "overhead_amt_ratio_20d"]),
        ("s_20cm_l1_lowopen", "stepup_20d", ["dd20_hl", "dd60_hl", "days_since_peak_60d", "overhead_amt_ratio_60d"]),
        ("s_20cm_l1_lowopen", "ret_pre20", ["dd20_hl", "dd60_hl", "days_since_peak_60d"]),
    ]
    for sid, f_new, f_olds in pairs:
        sub = w1[w1["strategy_id"] == sid].copy()
        if "stepup_20d" not in sub.columns:
            sub["stepup_20d"] = sub.get("post_zt_cum_ret_20d", np.nan)
        for fo in f_olds:
            if f_new in sub.columns and fo in sub.columns:
                v = sub[[f_new, fo]].dropna()
                r = float(v[f_new].corr(v[fo])) if len(v) > 5 and v[f_new].std() > 0 and v[fo].std() > 0 else np.nan
                rows.append({"strategy_id": sid, "new_feat": f_new, "oh3_feat": fo, "n": len(v), "pearson_r": round(r, 4)})
    df_c = pd.DataFrame(rows)
    df_c.to_csv(OUT / "w6_collinearity_doublecount_audit.csv", index=False)
    return df_c


def audit_l2_tox_discrepancy() -> pd.DataFrame:
    """Reconcile W3 (L2 allow_tox=True protects 300502) vs W5 (L2 veto A_True_Toxic)."""
    pack3 = pickle.load(open(RD_S62 / "w3_hard_gates_20cm/_cache_w3_20cm_gates.pkl", "rb"))
    l2 = pack3["df_l2"].copy()
    g_base = (l2["score_pre_c2"] >= 70.0) & l2["gate_inst08"] & l2["gate_c2_fund8"] & l2["gate_a1"] & l2["gate_a2"] & l2["gate_halt10"] & l2["gate_a3"] & l2["gate_a4"]
    l2p = l2[g_base & (~l2["gate_tox"])].copy()

    sys.path.insert(0, str(RD_S62 / "w5_hard_gates_10cm_low_global"))
    import _w5_global_tox as gtox  # noqa: E402
    pairs = list(zip(l2p["sig_date"].astype(str).str[:10], l2p["code6"].astype(str).str.zfill(6)))
    notices = gtox.query_notices_pit(pairs)
    cls_df = gtox.classify_90d_notices(pairs, notices)
    m = l2p.merge(cls_df, left_on=["sig_date", "code6"], right_on=["ref_dt", "code6"], how="left")
    m["bucket"] = m["bucket"].fillna("E_Other_NoEvil")
    m["r80"] = m["ret_m30"].astype(float)
    m["r120"] = (1.0 + m["r80"]) / 0.992 * 0.988 - 1.0
    m["period"] = np.where(m["buy_date"] < "2025-01-01", "IS_21_24", np.where(m["buy_date"] < "2026-01-01", "OOS_2025", "OOS_2026"))
    out = []
    for bkt, g in m.groupby("bucket"):
        for per in ["ALL", "IS_21_24", "OOS_2025", "OOS_2026"]:
            sub = g if per == "ALL" else g[g["period"] == per]
            if sub.empty:
                continue
            out.append({
                "bucket": bkt, "period": per, "n": len(sub),
                "wr120%": round(float((sub["r120"] > 0).mean() * 100), 1),
                "avg80%": round(float(sub["r80"].mean() * 100), 2),
                "avg120%": round(float(sub["r120"].mean() * 100), 2),
                "samples": "; ".join(f"{r.buy_date}|{r.code6}({r.name}:{r.r120*100:+.1f}%)" for r in sub.head(4).itertuples(index=False)),
            })
    df_out = pd.DataFrame(out)
    df_out.to_csv(OUT / "w6_l2_tox_discrepancy_audit.csv", index=False)
    m[["buy_date", "sig_date", "code6", "name", "score", "bucket", "r80", "r120", "sample_title"]].to_csv(OUT / "w6_l2_tox_trades_detail.csv", index=False)
    return df_out


def audit_global_fdr() -> pd.DataFrame:
    rows = []
    files = [
        ("W1", RD_S62 / "w1_prezt_bad_pattern_penalties/w1_fdr_audit.csv", "p_mw", "q_bh_mw"),
        ("W2", RD_S62 / "w2_astock2_scoring_system/w2_mech_a_near_threshold_resonance.csv", "p_all", "bh_q_all"),
        ("W3", RD_S62 / "w3_hard_gates_20cm/w3_single_leg_gate_ablation.csv", "mw_p_vs_base", "q_oos_vs_base"),
        ("W4", RD_S62 / "w4_hard_gates_10cm_midhigh/w4_bh_fdr.csv", "p_raw", "bh_q"),
        ("W5", RD_S62 / "w5_hard_gates_10cm_low_global/w5_fdr_audit.csv", "pval", "bh_q_global"),
        ("W7", RD_S62 / "w7_factor_prune_10cm/w7_standalone_loo_all6.csv", "diff_p_val", "bh_fdr_5y"),
        ("W8", RD_S62 / "w8_factor_prune_20cm/w8_single_leg_loo_factors.csv", "5Y_A_p", "5Y_A_fdr"),
        ("W9_A", RD_S62 / "w9_reverse_bonus_factors/w9_dir_a_full_grid.csv", "pull_5Y_pval", "bh_fdr_pull_5y"),
        ("W9_B", RD_S62 / "w9_reverse_bonus_factors/w9_dir_b_factor_gate_flips.csv", "add_5Y_pval", "bh_fdr_5y"),
    ]
    for w, fp, pc, qc in files:
        if not fp.exists():
            continue
        d = pd.read_csv(fp)
        q_s = pd.to_numeric(d[qc], errors="coerce").dropna() if qc in d.columns else pd.Series(dtype=float)
        p_s = pd.to_numeric(d[pc], errors="coerce").dropna() if pc in d.columns else pd.Series(dtype=float)
        rows.append({
            "worker": w, "file": fp.name, "rows": len(d),
            "n_p_valid": len(p_s), "min_p": round(float(p_s.min()), 6) if len(p_s) else np.nan,
            "n_q_lt005": int((q_s < 0.05).sum()) if len(q_s) else 0,
            "min_q": round(float(q_s.min()), 4) if len(q_s) else np.nan,
        })
    df_fdr = pd.DataFrame(rows)
    df_fdr.to_csv(OUT / "w6_global_fdr_summary.csv", index=False)
    return df_fdr


if __name__ == "__main__":
    t0 = time.time()
    c = audit_causality_and_collinearity()
    print("=== COLLINEARITY ==="); print(c.to_string(index=False))
    l2t = audit_l2_tox_discrepancy()
    print("\n=== L2 TOX DISCREPANCY ==="); print(l2t.to_string(index=False))
    fdr = audit_global_fdr()
    print("\n=== GLOBAL FDR SUMMARY ==="); print(fdr.to_string(index=False))
    print(f"[Step 1 DONE in {time.time()-t0:.1f}s]")
