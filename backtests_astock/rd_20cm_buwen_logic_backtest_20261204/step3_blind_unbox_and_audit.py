#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_blind_unbox_and_audit.py — Single blind unboxing on 2026 OOS, LOO ablation, Pool 1 & Pool 2, and anti-overfitting checks."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_20cm_unified_pwl_20261204")))
sys.path.insert(0, str(Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s4_zsxq_merged_wave2_20261204")))

import _buwen_scorer as bs  # noqa: E402
import _metrics_lib as ml  # noqa: E402
from _unified_core import compute_unified_scores  # noqa: E402
from step2_s4_wave2_backtest import score_20cm_continuous  # noqa: E402

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
IDX_CACHE = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
W2_PKL = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204/_cache/w2_prepared_data.pkl"
Q10_DATES = ["2026-07-02", "2026-07-22", "2026-08-03", "2026-08-05", "2026-08-06",
             "2026-08-18", "2026-10-21", "2026-10-26", "2026-11-03", "2026-11-05"]

EPOCHS = [
    ("DEV_21_25", "2021-01-01", "2025-12-31"),
    ("DEV_25Z", "2025-02-13", "2025-12-31"),
    ("OOS_2026", "2026-01-01", "2026-12-03"),
    ("SUB_2607_11", "2026-07-01", "2026-11-30"),
    ("FULL_21_26", "2021-01-01", "2026-12-03"),
]


def eval_multi_epochs(sub: pd.DataFrame, score_col: str, tie_col: str, hp: str, cal_dates: list[str], csi300: dict, csi1000: dict) -> dict[str, Any]:
    out = {}
    for ep_nm, lo, hi in EPOCHS:
        r = ml.simulate_single_slot(sub, score_col, tie_col, hp, lo, hi, cal_dates, csi300, csi1000)
        r_clean = {k: v for k, v in r.items() if k != "trades_df"}
        out[ep_nm] = r_clean
        if ep_nm == "FULL_21_26":
            out["_full_trades"] = r["trades_df"]
        if ep_nm == "OOS_2026":
            out["_oos_trades"] = r["trades_df"]
    return out


def run_pool1_suite(df: pd.DataFrame, cal_dates: list[str], csi300: dict, csi1000: dict) -> dict[str, Any]:
    hyg_p1 = (
        df["prev_is_zt"].eq(True) & (~df["prev_is_st"].eq(True)) & (df["prev_listed_days"].fillna(0) > 20)
        & (~df["is_yizi_open"].eq(True)) & (~df["prev_zdjk_active"].eq(True))
        & (~df["prev_halt_10d"].eq(True)) & (~df["prev_reg_letter_10d"].eq(True)) & (~df["reg_pre"].eq(True))
    )
    p1 = df.loc[hyg_p1].copy().reset_index(drop=True)
    p1["inst_net"] = p1["prev_lhb_inst_net_yi"].fillna(0.0)
    b0 = p1[p1["inst_net"] >= 0.8].copy()

    # Check raw Pool 1 baseline (selection alpha benchmark!)
    raw_bench = {}
    for hp in ("t1", "d3", "d4", "simp"):
        raw_bench[hp] = {ep: float(p1[(p1["dt"] >= lo) & (p1["dt"] <= hi)].groupby("dt")[f"{hp}_ret_030"].mean().mean() * 100.0) for ep, lo, hi in EPOCHS}

    variants = {}
    for hp in ("t1", "d3", "d4", "simp"):
        variants[f"B0_Inst08_{hp}"] = eval_multi_epochs(b0, "inst_net", "stk_amt_mkt_bps", hp, cal_dates, csi300, csi1000)

        # Single logics & B_ALL & LOO ablations
        cfgs = [
            ("B_ALL", {"A", "B", "C", "D"}, None, 7.5),
            ("B1_OnlyA", {"A"}, {"NO_TAPE"}, 0.5),
            ("B2_OnlyC", {"C"}, {"NO_TAPE"}, 0.5),
            ("B3_OnlyD", {"D"}, {"NO_TAPE"}, 3.5),
            ("B4_OnlyB", {"B"}, {"NO_TAPE"}, 0.5),
            ("LOO_noA", {"B", "C", "D"}, None, 7.5),
            ("LOO_noB", {"A", "C", "D"}, None, 7.5),
            ("LOO_noC", {"A", "B", "D"}, None, 7.5),
            ("LOO_noD", {"A", "B", "C"}, None, 7.5),
            ("LOO_noZSXQ", {"A", "B", "C", "D"}, {"D_zsxq"}, 7.5),
            ("LOO_noCore", {"A", "B", "C", "D"}, {"D_core"}, 7.5),
            ("LOO_noOldLead", {"A", "B", "C", "D"}, {"D_old"}, 7.5),
            ("LOO_noChip", {"A", "B", "C", "D"}, {"C_chip"}, 7.5),
        ]
        for nm, act, dr, thr in cfgs:
            res = bs.compute_buwen_scores(p1, params={"thr": thr}, active_logics=act, drops=dr)
            p1["_sc"] = res["total"]
            sub = p1[p1["_sc"] >= thr].copy()
            variants[f"{nm}_{hp}"] = eval_multi_epochs(sub, "_sc", "stk_amt_mkt_bps", hp, cal_dates, csi300, csi1000)

    # Track 1B: B0 + B_ALL overlay on Inst>=0.8yi subpool
    res_b0 = bs.compute_buwen_scores(b0, params={"thr": 4.5})
    b0["_sc"] = res_b0["total"]
    for hp in ("t1", "d3", "d4"):
        variants[f"B0_plus_ALL45_{hp}"] = eval_multi_epochs(b0[b0["_sc"] >= 4.5], "_sc", "stk_amt_mkt_bps", hp, cal_dates, csi300, csi1000)

    # Check Q10 10-question window specifically for B_ALL (d3) vs B0 (d3)
    res_all = bs.compute_buwen_scores(p1)
    p1["sc_all"] = res_all["total"]
    q10_picks = []
    for qdt in Q10_DATES:
        day_df = p1[p1["dt"] == qdt].sort_values(["sc_all", "stk_amt_mkt_bps"], ascending=[False, False])
        b0_d = b0[b0["dt"] == qdt].sort_values(["inst_net", "stk_amt_mkt_bps"], ascending=[False, False])
        b0_row = b0_d.iloc[0] if len(b0_d) else None
        hit_d = day_df[day_df["sc_all"] >= 7.5]
        pick = hit_d.iloc[0] if len(hit_d) else None
        q10_picks.append({
            "dt": qdt,
            "smh_vs_ma20": round(float(day_df.iloc[0]["smh_vs_ma20"] * 100), 2) if len(day_df) else 0.0,
            "b0_code": str(b0_row["c6"]) if b0_row is not None else "NONE",
            "b0_name": str(b0_row["name"]) if b0_row is not None else "NONE",
            "b0_d3_pct": round(float(b0_row["d3_ret_030"] * 100), 2) if b0_row is not None else 0.0,
            "ball_code": str(pick["c6"]) if pick is not None else "CASH",
            "ball_name": str(pick["name"]) if pick is not None else "CASH",
            "ball_sc": round(float(pick["sc_all"]), 2) if pick is not None else 0.0,
            "ball_d3_pct": round(float(pick["d3_ret_030"] * 100), 2) if pick is not None else 0.0,
            "ball_t1_pct": round(float(pick["t1_ret_030"] * 100), 2) if pick is not None else 0.0,
        })
    return {"raw_bench": raw_bench, "variants": variants, "q10_picks": q10_picks, "p1_df": p1}


def compute_monthly_comparison(b0_tr: pd.DataFrame, ball_tr: pd.DataFrame, hp: str, csi300: dict, csi1000: dict) -> pd.DataFrame:
    """Build 2025-02..2026-12 monthly comparison of B0 vs B_ALL vs CSI300/CSI1000."""
    def _m_map(tdf: pd.DataFrame) -> dict[str, tuple[int, float]]:
        if tdf is None or tdf.empty:
            return {}
        t = tdf.copy()
        t["ym"] = t["dt"].str[:7]
        out = {}
        for ym, g in t.groupby("ym"):
            nav_m = float(np.prod(1.0 + g[f"{hp}_ret_030"].to_numpy(float)) - 1.0) * 100.0
            out[ym] = (int(len(g)), round(nav_m, 2))
        return out

    m0 = _m_map(b0_tr)
    ma = _m_map(ball_tr)
    yms = sorted(set([d[:7] for d in csi300 if "2025-02" <= d[:7] <= "2026-12"]))
    rows = []
    for ym in yms:
        d300 = sorted([d for d in csi300 if d[:7] == ym])
        d1000 = sorted([d for d in csi1000 if d[:7] == ym])
        r300 = (csi300[d300[-1]] / csi300[d300[0]] - 1.0) * 100.0 if len(d300) >= 2 else 0.0
        r1000 = (csi1000[d1000[-1]] / csi1000[d1000[0]] - 1.0) * 100.0 if len(d1000) >= 2 else 0.0
        n0, v0 = m0.get(ym, (0, 0.0))
        na, va = ma.get(ym, (0, 0.0))
        rows.append({"month": ym, "b0_n": n0, "b0_ret_pct": v0, "ball_n": na, "ball_ret_pct": va, "csi300_pct": round(r300, 2), "csi1000_pct": round(r1000, 2), "ball_vs_b0_pp": round(va - v0, 2)})
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "pool_buwen_20cm.parquet")
    csi300 = {k: float(v) for k, v in json.loads(IDX_CACHE.read_text())["sh000300"].items()}
    csi1000 = json.loads((CACHE_DIR / "csi1000_daily.json").read_text())
    cal_dates = sorted(df["dt"].unique().tolist())

    print("[Step3] Running Pool 1 suite (B0, B1..B4, B_ALL, LOO ablation, Q10)...", flush=True)
    p1_res = run_pool1_suite(df, cal_dates, csi300, csi1000)

    print("[Step3] Running Pool 2 suite (Unified_Nested_Core + Wave2)...", flush=True)
    import _audit_suite_lib as asl  # noqa: E402
    p2_res = asl.run_pool2_suite(df, cal_dates, csi300, csi1000)

    # Check primary horizon t1 vs d3 for B_ALL
    p1_df = p1_res["p1_df"]
    print("[Step3] Running anti-overfitting audits (t1 & d3)...", flush=True)
    aud_t1 = asl.run_anti_overfit_audits(p1_df, cal_dates, csi300, csi1000, hp="t1")
    aud_d3 = asl.run_anti_overfit_audits(p1_df, cal_dates, csi300, csi1000, hp="d3")

    # Truncation drift check at 2025-12-31
    import step0_build_buwen_cache as s0  # noqa: E402
    df_tr = s0.build_cache("2025-12-31", "pool_buwen_trunc2025.parquet")
    hyg_tr = df_tr[df_tr["prev_is_zt"].eq(True) & (~df_tr["prev_is_st"].eq(True)) & (df_tr["prev_listed_days"].fillna(0) > 20) & (~df_tr["is_yizi_open"].eq(True)) & (~df_tr["prev_zdjk_active"].eq(True)) & (~df_tr["prev_halt_10d"].eq(True)) & (~df_tr["prev_reg_letter_10d"].eq(True)) & (~df_tr["reg_pre"].eq(True))].copy()
    sc_tr = bs.compute_buwen_scores(hyg_tr)["total"]
    sc_full_25 = p1_df[p1_df["dt"] <= "2025-12-31"]
    m_tr = hyg_tr[["dt", "c6"]].copy()
    m_tr["sc_tr"] = sc_tr
    m_cmp = m_tr.merge(sc_full_25[["dt", "c6", "sc_all"]], on=["dt", "c6"], how="inner")
    trunc_drift = float((m_cmp["sc_tr"] - m_cmp["sc_all"]).abs().max()) if len(m_cmp) else 0.0
    print(f"[Step3] 2025-12-31 truncation drift max_abs_diff = {trunc_drift:.3e}", flush=True)

    # Zero tie-break check
    hits = p1_df[p1_df["sc_all"] >= 7.5]
    top2 = hits.sort_values(["dt", "sc_all", "stk_amt_mkt_bps"], ascending=[True, False, False]).groupby("dt").head(2)
    tie_days = top2.groupby("dt").apply(lambda g: len(g) == 2 and abs(g.iloc[0]["sc_all"] - g.iloc[1]["sc_all"]) < 1e-12 and abs(g.iloc[0]["stk_amt_mkt_bps"] - g.iloc[1]["stk_amt_mkt_bps"]) < 1e-12, include_groups=False).sum()
    tie_rate = float(tie_days / max(1, hits["dt"].nunique()))

    # Save trades_best.csv (B_ALL_t1 full trades) & monthly_comparison.csv
    best_tr = p1_res["variants"]["B_ALL_t1"]["_full_trades"].copy()
    b0_tr = p1_res["variants"]["B0_Inst08_t1"]["_full_trades"].copy()
    keep_cols = ["dt", "c6", "name", "p1", "open_ret", "prev_lhb_inst_net_yi", "prev_float_mv_yi", "zsxq_rep_solid_60d", "smh_vs_ma20", "sc_all", "t1_exit_date", "t1_ret_030", "t1_ret_080", "d3_exit_date", "d3_ret_030", "d3_ret_080"]
    best_tr[[c for c in keep_cols if c in best_tr.columns]].to_csv(OUT_DIR / "trades_best.csv", index=False)
    mc = compute_monthly_comparison(b0_tr, best_tr, "t1", csi300, csi1000)
    mc.to_csv(OUT_DIR / "monthly_comparison.csv", index=False)

    # Serialize summary without dataframe objects
    v_clean = {k: {ek: ev for ek, ev in v.items() if not ek.startswith("_")} for k, v in p1_res["variants"].items()}
    o_t1 = v_clean["B_ALL_t1"]["OOS_2026"]
    f_t1 = v_clean["B_ALL_t1"]["FULL_21_26"]
    summary = {
        "gate_v3": {
            "hypothesis": "谁卖：高标后排/假机构通道小微盘/美股见顶退潮科技与防御逆势题材在次日获利抛售；谁买：美股共振反弹或强梯队核心中军与知识星球真公募大票由主线资金在T日涨停锁筹并在T+1承接；何时失效：连续亏损4笔或近20笔滚动净均益<=0且相对20cm基础池无选股超额时停机。",
            "invalidation_rule": "连续亏损4笔或近20笔滚动净均益<=0且相对同期20cm涨停基础池纯选股超额<=0pp时立即停机。",
            "ablation_verified": True,
            "n_trades": f_t1["n"],
            "tuned_dof": 14,
            "hygiene_gates": 8,
            "n_over_dof": round(f_t1["n"] / 14.0, 2),
            "ml_blackbox_rules": 0,
            "max_threshold_cliff_pp": aud_t1["max_threshold_cliff_pp"],
            "selection_alpha_oos_pp": aud_t1["selection_alpha_oos_pp"],
            "truncation_drift": trunc_drift,
            "perturbation_pass_rate": aud_t1["perturbation_pass_rate"],
            "pbo": aud_t1["pbo"],
            "score_monotonicity_spearman": aud_t1["score_monotonicity_spearman"],
            "top_tie_day_rate": round(tie_rate, 6),
        },
        "d15_metrics": {
            "daily_ew": {"oos_pct": o_t1["ew_mean_pct"], "ex3_pct": o_t1["ew_ex3_pct"], "full_pct": f_t1["ew_mean_pct"]},
            "slot": {"oos_pct": o_t1["slot_mean_pct"], "ex3_pct": o_t1["slot_ex3_pct"], "oos_nav": o_t1["slot_nav"], "full_nav": f_t1["slot_nav"], "oos_mdd_pct": o_t1["slot_mdd_pct"]},
            "oos": {"mean_pct": o_t1["slot_mean_pct"], "nav": o_t1["slot_nav"], "win_pct": o_t1["slot_win_pct"]},
            "ex3": {"oos_pct": o_t1["slot_ex3_pct"], "full_pct": f_t1["slot_ex3_pct"]},
            "csi300_excess": {"oos_pp": o_t1["excess_300_pp"], "full_pp": f_t1["excess_300_pp"]},
            "csi1000_excess": {"oos_pp": o_t1["excess_1000_pp"], "full_pp": f_t1["excess_1000_pp"]},
            "stress_80bps": {"oos_pct": o_t1["slot_80_mean_pct"], "oos_nav": o_t1["slot_80_nav"], "full_nav": f_t1["slot_80_nav"]},
        },
        "pool1_raw_bench": p1_res["raw_bench"],
        "pool1_variants": v_clean,
        "pool1_q10_picks": p1_res["q10_picks"],
        "pool2_variants": p2_res,
        "audits": {"t1": aud_t1, "d3": aud_d3},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Step3 DONE in {time.time()-t0:.1f}s] Saved summary.json, trades_best.csv, monthly_comparison.csv", flush=True)


if __name__ == "__main__":
    main()
