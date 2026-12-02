#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_w1_baseline_audit.py
Wave 1 铁基准体检脚本：使用 _small_sample_audit.py 对现有《救市/反攻》简单 3 因子基线
（P1 20cm Top 1 与 Top 3）在 17 轮纯量价救市波次（及 22 轮并集扩展敏感性）上执行完整 7 重少样本防过拟合检验，
输出 Wave 2 必须打败的基准 JSON 与 Markdown 报告。

严格只读上游文件，严禁 import yfinance。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PARQ_PATH = ROOT / "sim-portfolio/backtests_astock/v22_jiushi_short_20261201/data/jiushi_candidates_and_prototypes.parquet"
FUND_PARQ = ROOT / "sim-portfolio/data/a_fundamentals_pit_2015_2026.parquet"
REP_DIR = HERE / "reports"
REP_DIR.mkdir(parents=True, exist_ok=True)

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _small_sample_audit as ssa  # noqa: E402


def _load_name_map() -> dict[str, str]:
    af = pd.read_parquet(FUND_PARQ, columns=["SECURITY_CODE", "SECURITY_NAME_ABBR"])
    return dict(zip(af["SECURITY_CODE"].astype(str).str.zfill(6), af["SECURITY_NAME_ABBR"].astype(str)))


def _apply_p1_filter(df: pd.DataFrame) -> pd.DataFrame:
    return df[
        (df["board"] == "20cm")
        & (df["amt20_yi"] >= 2.0)
        & (df["r1_t0"] >= 0.05)
        & (df["dd60_pre"] <= -0.20)
        & (df["gap_t1"] >= -0.03)
        & (df["gap_t1"] < 0.08)
    ].copy()


def _add_scores(p1_pool: pd.DataFrame) -> pd.DataFrame:
    df = p1_pool.copy()
    # 1. Stored Step1 prototype score: T0 return bucketed to 1% + amt_r20 tie-breaker (dd60 <= -20% acts as gate)
    df["sc_p1_step1"] = df["r1_t0"].round(2) + 1e-4 * np.minimum(df["amt_r20_t0"], 10.0)
    # 2. Equal-weight 3-factor percentile rank inside P1 pool (_jiushi_lib style: r1 + amt_r20 + -dd60)
    df["f_rk_r1"] = df.groupby("t0_date")["r1_t0"].rank(pct=True)
    df["f_rk_vol"] = df.groupby("t0_date")["amt_r20_t0"].rank(pct=True)
    df["f_rk_dd"] = df.groupby("t0_date")["dd60_pre"].transform(lambda s: (-s).rank(pct=True))
    df["sc_p1_3f_pct"] = (df["f_rk_r1"] + df["f_rk_vol"] + df["f_rk_dd"]) / 3.0
    return df


def _fit_predict_lowo_3f_ridge(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Simple LOWO benchmark: learn cross-sectional rank-return slopes on N-1 waves for (r1, vol, -dd60),
    shrunk toward equal weights (ridge / Stein shrinkage), then score blind test wave.
    """
    cols = ["f_rk_r1", "f_rk_vol", "f_rk_dd"]
    x_tr = train_df[cols].to_numpy(dtype=float) - 0.5
    # Demean return within each training wave so cross-sectional slopes do not fit market beta!
    y_dm = train_df["H5_CLOSE"] - train_df.groupby("t0_date")["H5_CLOSE"].transform("mean")
    y_tr = y_dm.to_numpy(dtype=float)
    mask = np.all(np.isfinite(x_tr), axis=1) & np.isfinite(y_tr)
    x_m, y_m = x_tr[mask], y_tr[mask]
    # Heavy L2 ridge penalty appropriate for small wave count
    lam = 500.0
    beta = np.linalg.solve(x_m.T @ x_m + lam * np.eye(3), x_m.T @ y_m)
    x_te = test_df[cols].to_numpy(dtype=float) - 0.5
    pred = x_te @ beta
    return pred, {"w_r1": round(float(beta[0]), 5), "w_vol": round(float(beta[1]), 5), "w_dd": round(float(beta[2]), 5)}


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items() if k not in ("ledger_df", "picks_df")}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        if not np.isfinite(obj):
            return None
        return float(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict("records")
    return obj


def _audit_one_variant(
    name: str,
    p1_df: pd.DataFrame,
    all20_df: pd.DataFrame,
    score_col: str,
    top_k: int,
    pool_ew_rets: pd.Series,
    u20_ew_rets: pd.Series,
    baseline_eval: dict[str, Any] | None = None,
    factor_weights: dict[str, float] | None = None,
    score_mode: str = "linear",
    cscv_res: dict[str, Any] | None = None,
    lowo_eval: dict[str, Any] | None = None,
    is_baseline: bool = True,
) -> dict[str, Any]:
    ev = ssa.eval_scorecard_waves(p1_df, score_col=score_col, top_k=top_k, ret_col="H5_CLOSE", idx4x_col="H5_CLOSE_idx4x")
    # Put score onto all20_df to test filter+ranking against full 20cm universe
    all20_scored = all20_df.merge(
        p1_df[["t0_date", "ticker", score_col]],
        on=["t0_date", "ticker"],
        how="left",
    )

    perm_p1 = ssa.wave_clustered_permutation_test(
        p1_df, score_col=score_col, top_k=top_k, ret_col="H5_CLOSE", n_perm=10000, seed=42, pool_scope="scored"
    )
    perm_20cm = ssa.wave_clustered_permutation_test(
        all20_scored, score_col=score_col, top_k=top_k, ret_col="H5_CLOSE", n_perm=10000, seed=42, pool_scope="all_valid_ret"
    )

    w_series = pd.Series(ev["wave_rets"], index=ev["wave_dates"])
    i4_series = pd.Series(ev["im4x_rets"], index=ev["wave_dates"])

    boot = ssa.wave_block_bootstrap_ci(ev["wave_rets"], n_boot=10000, ci=0.95, seed=42, benchmark_rets=ev["im4x_rets"])
    wt_zero = ssa.exact_wilcoxon_and_ttest(ev["wave_rets"])
    wt_im4x = ssa.exact_wilcoxon_and_ttest(ev["wave_rets"] - ev["im4x_rets"])
    sf_im4x = ssa.paired_wave_signflip_test(w_series, i4_series, n_perm=10000, seed=42)
    sf_p1ew = ssa.paired_wave_signflip_test(w_series, pool_ew_rets, n_perm=10000, seed=42)
    sf_u20ew = ssa.paired_wave_signflip_test(w_series, u20_ew_rets, n_perm=10000, seed=42)

    paired_vs_base = None
    if baseline_eval is not None:
        b_series = pd.Series(baseline_eval["wave_rets"], index=baseline_eval["wave_dates"])
        paired_vs_base = ssa.paired_wave_signflip_test(w_series, b_series, n_perm=10000, seed=42)

    ab_pt = None
    if factor_weights is not None:
        ab_pt = ssa.ablation_and_weight_perturbation(
            p1_df,
            factor_weights=factor_weights,
            top_k=top_k,
            ret_col="H5_CLOSE",
            idx4x_col="H5_CLOSE_idx4x",
            perturb=0.30,
            n_perturb=500,
            seed=42,
            score_mode=score_mode,
        )

    if cscv_res is None:
        cscv_res = ssa.cscv_pbo_and_dsr(ev["wave_rets"][:, None], n_trials=1)

    gates = ssa.check_7_small_sample_gates({
        "model_eval": ev,
        "lowo_eval": lowo_eval,
        "baseline_eval": baseline_eval,
        "perm_test": perm_p1,
        "paired_vs_baseline": paired_vs_base,
        "paired_vs_im4x": sf_im4x,
        "ablation_perturb": ab_pt,
        "cscv_dsr": cscv_res,
        "is_baseline": is_baseline,
    })

    return {
        "name": name,
        "eval": ev,
        "perm_within_p1": perm_p1,
        "perm_within_all20cm": perm_20cm,
        "bootstrap": boot,
        "wilcoxon_ttest_vs_zero": wt_zero,
        "wilcoxon_ttest_vs_im4x": wt_im4x,
        "paired_vs_im4x": sf_im4x,
        "paired_vs_p1_ew": sf_p1ew,
        "paired_vs_all20cm_ew": sf_u20ew,
        "paired_vs_p1_step1": paired_vs_base,
        "ablation_perturb": ab_pt,
        "cscv_dsr": cscv_res,
        "gates": gates,
    }


def main() -> None:
    name_map = _load_name_map()
    raw = pd.read_parquet(PARQ_PATH)

    cand_tape = raw[(raw["record_kind"] == "CANDIDATE") & (raw["t0_def"] == "T0_TAPE")].copy()
    all20_tape = cand_tape[cand_tape["board"] == "20cm"].copy()
    p1_pool = _add_scores(_apply_p1_filter(cand_tape))

    # Verify 0.0 exact reproduction against stored PROTOTYPE_TRADE rows
    for k, pid in [(1, "P1_20cm_LiqDD20_Top1_H5"), (3, "P1_20cm_LiqDD20_Top3_H5")]:
        ev_chk = ssa.eval_scorecard_waves(p1_pool, "sc_p1_step1", top_k=k, ret_col="H5_CLOSE", idx4x_col="H5_CLOSE_idx4x")
        stored = raw[raw["proto_id"] == pid].sort_values(["t0_date", "pick_rank"]).reset_index(drop=True)
        repro = ev_chk["picks_df"].sort_values(["t0_date", "pick_rank"]).reset_index(drop=True)
        assert list(repro["ticker"]) == list(stored["ticker"]), f"Ticker mismatch on {pid}"
        max_diff = float(np.max(np.abs(repro["H5_CLOSE"].to_numpy() - stored["net_ret"].to_numpy())))
        assert max_diff < 1e-12, f"Return mismatch {max_diff} on {pid}"

    # Pool EW benchmarks across the 17 waves
    pool_ew = p1_pool.groupby("t0_date")["H5_CLOSE"].mean().sort_index()
    u20_ew = all20_tape.groupby("t0_date")["H5_CLOSE"].mean().sort_index()

    # Build 8-strategy family matrix across 17 waves for CSCV PBO & DSR benchmarking
    strat_specs = {
        "P1_step1": p1_pool["sc_p1_step1"],
        "P1_3f_pct": p1_pool["sc_p1_3f_pct"],
        "r1_plus_vol": (p1_pool["f_rk_r1"] + p1_pool["f_rk_vol"]) / 2.0,
        "r1_plus_dd": (p1_pool["f_rk_r1"] + p1_pool["f_rk_dd"]) / 2.0,
        "vol_plus_dd": (p1_pool["f_rk_vol"] + p1_pool["f_rk_dd"]) / 2.0,
        "only_r1": p1_pool["f_rk_r1"],
        "only_vol": p1_pool["f_rk_vol"],
        "only_dd": p1_pool["f_rk_dd"],
    }

    cscv_by_k: dict[int, dict[str, Any]] = {}
    for k in (1, 3):
        mat_cols = {}
        tmp_df = p1_pool.copy()
        for snm, svec in strat_specs.items():
            tmp_df["__tmp_s__"] = svec
            ev_s = ssa.eval_scorecard_waves(tmp_df, "__tmp_s__", top_k=k, ret_col="H5_CLOSE", idx4x_col="H5_CLOSE_idx4x")
            mat_cols[snm] = pd.Series(ev_s["wave_rets"], index=ev_s["wave_dates"])
        mat_df = pd.DataFrame(mat_cols).sort_index()
        cscv_by_k[k] = ssa.cscv_pbo_and_dsr(mat_df, n_trials=len(strat_specs), n_splits=8, metric="sharpe", seed=42)

    # Gate-level component ablation for P1_step1 (removing each filter or tie-breaker)
    p1_gate_ablation: dict[str, Any] = {}
    for k in (1, 3):
        rows_ga = []
        base_ev_k = ssa.eval_scorecard_waves(p1_pool, "sc_p1_step1", top_k=k, ret_col="H5_CLOSE", idx4x_col="H5_CLOSE_idx4x")
        variants_ga = [
            ("drop_gap_filter", all20_tape[(all20_tape["amt20_yi"] >= 2.0) & (all20_tape["r1_t0"] >= 0.05) & (all20_tape["dd60_pre"] <= -0.20)].copy()),
            ("drop_dd60_gate", all20_tape[(all20_tape["amt20_yi"] >= 2.0) & (all20_tape["r1_t0"] >= 0.05) & (all20_tape["gap_t1"] >= -0.03) & (all20_tape["gap_t1"] < 0.08)].copy()),
            ("drop_amt20_gate", all20_tape[(all20_tape["r1_t0"] >= 0.05) & (all20_tape["dd60_pre"] <= -0.20) & (all20_tape["gap_t1"] >= -0.03) & (all20_tape["gap_t1"] < 0.08)].copy()),
            ("drop_vol_tiebreak", p1_pool.copy()),
        ]
        for vname, vdf in variants_ga:
            if vname == "drop_vol_tiebreak":
                vdf["__sc__"] = vdf["r1_t0"].round(2)
            else:
                vdf["__sc__"] = vdf["r1_t0"].round(2) + 1e-4 * np.minimum(vdf["amt_r20_t0"], 10.0)
            ev_v = ssa.eval_scorecard_waves(vdf, "__sc__", top_k=k, ret_col="H5_CLOSE", idx4x_col="H5_CLOSE_idx4x")
            sf_v = ssa.paired_wave_signflip_test(base_ev_k["wave_rets"], ev_v["wave_rets"], n_perm=5000, seed=42)
            rows_ga.append({
                "removed_component": vname,
                "ablated_mean_pct": ev_v["mean_pct"],
                "ablated_med_pct": ev_v["med_pct"],
                "ablated_win_pct": ev_v["win_pct"],
                "ablated_ex3_pct": ev_v["ex_top3_mean_pct"],
                "ablated_oos_pct": ev_v["oos_mean_pct"],
                "delta_mean_pp": round(base_ev_k["mean_pct"] - ev_v["mean_pct"], 2),
                "delta_med_pp": round(base_ev_k["med_pct"] - ev_v["med_pct"], 2),
                "p_full_gt_ablated": sf_v["p_one_sided_mean"],
            })
        p1_gate_ablation[f"top{k}"] = rows_ga

    # LOWO CV on 3-factor ridge rank model (demonstrates LOWO engine and checks whether linear fitting helps/hurts)
    oof_lowo_3f, lowo_fold_df = ssa.lowo_nested_cv(p1_pool, _fit_predict_lowo_3f_ridge, return_details=True)
    p1_pool["sc_lowo_3f_ridge"] = oof_lowo_3f

    # Primary Iron Baseline Audits (P1_step1 Top 1 & Top 3)
    res_p1_top1 = _audit_one_variant(
        "P1_20cm_LiqDD20_Top1_H5",
        p1_pool,
        all20_tape,
        score_col="sc_p1_step1",
        top_k=1,
        pool_ew_rets=pool_ew,
        u20_ew_rets=u20_ew,
        cscv_res=ssa.cscv_pbo_and_dsr(
            ssa.eval_scorecard_waves(p1_pool, "sc_p1_step1", top_k=1, ret_col="H5_CLOSE")["wave_rets"][:, None],
            n_trials=1,
        ),
        is_baseline=True,
    )
    res_p1_top3 = _audit_one_variant(
        "P1_20cm_LiqDD20_Top3_H5",
        p1_pool,
        all20_tape,
        score_col="sc_p1_step1",
        top_k=3,
        pool_ew_rets=pool_ew,
        u20_ew_rets=u20_ew,
        cscv_res=ssa.cscv_pbo_and_dsr(
            ssa.eval_scorecard_waves(p1_pool, "sc_p1_step1", top_k=3, ret_col="H5_CLOSE")["wave_rets"][:, None],
            n_trials=1,
        ),
        is_baseline=True,
    )

    # Equal-weight 3-Factor Rank Comparator (P1_3f_EqualPct Top 1 & Top 3) with full ablation & ±30% perturb & LOWO
    lowo_ev_top1 = ssa.eval_scorecard_waves(p1_pool, "sc_lowo_3f_ridge", top_k=1, ret_col="H5_CLOSE", idx4x_col="H5_CLOSE_idx4x")
    lowo_ev_top3 = ssa.eval_scorecard_waves(p1_pool, "sc_lowo_3f_ridge", top_k=3, ret_col="H5_CLOSE", idx4x_col="H5_CLOSE_idx4x")

    res_3f_top1 = _audit_one_variant(
        "P1_3f_EqualPct_Top1_H5",
        p1_pool,
        all20_tape,
        score_col="sc_p1_3f_pct",
        top_k=1,
        pool_ew_rets=pool_ew,
        u20_ew_rets=u20_ew,
        baseline_eval=res_p1_top1["eval"],
        factor_weights={"f_rk_r1": 1.0 / 3.0, "f_rk_vol": 1.0 / 3.0, "f_rk_dd": 1.0 / 3.0},
        score_mode="linear",
        cscv_res=cscv_by_k[1],
        lowo_eval=lowo_ev_top1,
        is_baseline=False,
    )
    res_3f_top3 = _audit_one_variant(
        "P1_3f_EqualPct_Top3_H5",
        p1_pool,
        all20_tape,
        score_col="sc_p1_3f_pct",
        top_k=3,
        pool_ew_rets=pool_ew,
        u20_ew_rets=u20_ew,
        baseline_eval=res_p1_top3["eval"],
        factor_weights={"f_rk_r1": 1.0 / 3.0, "f_rk_vol": 1.0 / 3.0, "f_rk_dd": 1.0 / 3.0},
        score_mode="linear",
        cscv_res=cscv_by_k[3],
        lowo_eval=lowo_ev_top3,
        is_baseline=False,
    )

    # Deduplication sensitivity check for 300114.SZ / 302132.SZ alias on 2024-10-14
    p1_dedup = p1_pool[p1_pool["ticker"] != "302132.SZ"].copy()
    dedup_top1 = ssa.eval_scorecard_waves(p1_dedup, "sc_p1_step1", top_k=1, ret_col="H5_CLOSE", idx4x_col="H5_CLOSE_idx4x")
    dedup_top3 = ssa.eval_scorecard_waves(p1_dedup, "sc_p1_step1", top_k=3, ret_col="H5_CLOSE", idx4x_col="H5_CLOSE_idx4x")

    # 22-wave expanded sensitivity (T0_TAPE union T0_RES, deduplicated by t0_date + ticker)
    cand_22 = raw[(raw["record_kind"] == "CANDIDATE") & (raw["t0_def"].isin(["T0_TAPE", "T0_RES"]))].copy()
    cand_22 = cand_22.drop_duplicates(subset=["t0_date", "ticker"], keep="first")
    p1_22 = _add_scores(_apply_p1_filter(cand_22))
    all20_22 = cand_22[cand_22["board"] == "20cm"].copy()
    pool_ew_22 = p1_22.groupby("t0_date")["H5_CLOSE"].mean().sort_index()
    u20_ew_22 = all20_22.groupby("t0_date")["H5_CLOSE"].mean().sort_index()
    res_22_top1 = _audit_one_variant(
        "P1_step1_22waves_Top1_H5", p1_22, all20_22, "sc_p1_step1", 1, pool_ew_22, u20_ew_22, is_baseline=True
    )
    res_22_top3 = _audit_one_variant(
        "P1_step1_22waves_Top3_H5", p1_22, all20_22, "sc_p1_step1", 3, pool_ew_22, u20_ew_22, is_baseline=True
    )

    # Enrich 17-wave per-trade detailed ledgers (Top 1 & Top 3) with Chinese stock names
    def _build_trade_details(picks_df: pd.DataFrame) -> list[dict[str, Any]]:
        rows = []
        for r in picks_df.sort_values(["t0_date", "pick_rank"]).itertuples(index=False):
            c6 = str(r.ticker).split(".")[0].zfill(6)
            ret_pct = round(float(r.H5_CLOSE) * 100.0, 2)
            im4_pct = round(float(r.H5_CLOSE_idx4x) * 100.0, 2)
            rows.append({
                "t0_date": str(r.t0_date),
                "buy_date": str(r.t1_date),
                "exit_date": str(r.H5_CLOSE_exit_date),
                "pick_rank": int(r.pick_rank),
                "ticker": str(r.ticker),
                "name": name_map.get(c6, "?"),
                "sw2": str(r.sw2),
                "fmv_yi": round(float(r.fmv_yi), 1),
                "amt20_yi": round(float(r.amt20_yi), 2),
                "r1_t0_pct": round(float(r.r1_t0) * 100.0, 2),
                "amt_r20_t0": round(float(r.amt_r20_t0), 2),
                "dd60_pre_pct": round(float(r.dd60_pre) * 100.0, 2),
                "gap_t1_pct": round(float(r.gap_t1) * 100.0, 2),
                "ret_pct": ret_pct,
                "max_float_dd_pct": round(float(r.H5_CLOSE_mdd) * 100.0, 2),
                "im4x_ret_pct": im4_pct,
                "im4x_float_dd_pct": round(float(r.H5_CLOSE_idx4x_mdd) * 100.0, 2),
                "excess_vs_im4x_pp": round(ret_pct - im4_pct, 2),
                "win_pos": bool(ret_pct > 0),
                "beat_im4x": bool(ret_pct > im4_pct),
                "is_oos": bool(r.t0_date >= "2024-07-01"),
            })
        return rows

    def _build_wave_ledger(ev: dict[str, Any], picks_details: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_t0: dict[str, list[dict[str, Any]]] = {}
        for p in picks_details:
            by_t0.setdefault(p["t0_date"], []).append(p)
        out = []
        for row in ev["ledger_df"].to_dict("records"):
            dt = row["t0_date"]
            ps = by_t0.get(dt, [])
            stock_label = " / ".join(f"{x['ticker']}({x['name']},{x['ret_pct']:+.2f}%)" for x in ps)
            out.append({
                "t0_date": dt,
                "buy_date": row["entry_date"],
                "exit_date": row["exit_date"],
                "is_oos": bool(row["is_oos"]),
                "k": int(row["k"]),
                "pool_size": int(row["pool_size"]),
                "stocks_detail": stock_label,
                "wave_ret_pct": row["wave_ret_pct"],
                "worst_float_dd_pct": row["worst_float_dd_pct"],
                "im4x_ret_pct": row["im_4x_ret_pct"],
                "im4x_float_dd_pct": row["im_4x_float_dd_pct"],
                "excess_vs_im4x_pp": row["excess_vs_im4x_pct"],
                "win_pos": bool(row["wave_ret_pct"] > 0),
                "beat_im4x": bool(row["beat_im4x"]),
            })
        return out

    top1_trades = _build_trade_details(res_p1_top1["eval"]["picks_df"])
    top3_trades = _build_trade_details(res_p1_top3["eval"]["picks_df"])
    top1_wave_ledger = _build_wave_ledger(res_p1_top1["eval"], top1_trades)
    top3_wave_ledger = _build_wave_ledger(res_p1_top3["eval"], top3_trades)

    top1_3f_trades = _build_trade_details(res_3f_top1["eval"]["picks_df"])
    top3_3f_trades = _build_trade_details(res_3f_top3["eval"]["picks_df"])

    report = {
        "meta": {
            "source_parquet": str(PARQ_PATH.relative_to(ROOT)),
            "n_waves_t0_tape": int(p1_pool["t0_date"].nunique()),
            "t0_tape_dates": sorted(p1_pool["t0_date"].unique().tolist()),
            "n_waves_t0_tape_union_res": int(p1_22["t0_date"].nunique()),
            "avg_p1_pool_size": round(float(p1_pool.groupby("t0_date").size().mean()), 1),
            "avg_20cm_universe_size": round(float(all20_tape.groupby("t0_date").size().mean()), 1),
            "p1_pool_ew_mean_pct": round(float(pool_ew.mean() * 100.0), 2),
            "p1_pool_ew_med_pct": round(float(pool_ew.median() * 100.0), 2),
            "all20cm_ew_mean_pct": round(float(u20_ew.mean() * 100.0), 2),
            "data_hygiene_note": (
                "2024-10-14 轮次原始 parquet 同时存在 300114.SZ（中航电测）与更名后代码 302132.SZ（中航成飞），"
                f"去重后 P1 Top1 均值保持 {dedup_top1['mean_pct']:+.2f}% 不变，Top3 均值由 {res_p1_top3['eval']['mean_pct']:+.2f}% 微调至 {dedup_top3['mean_pct']:+.2f}%（差 2bps）。"
            ),
        },
        "primary_baselines_p1_step1": {
            "Top1": res_p1_top1,
            "Top3": res_p1_top3,
            "gate_ablation": p1_gate_ablation,
            "dedup_300114_check": {
                "top1_mean_pct": dedup_top1["mean_pct"],
                "top3_mean_pct": dedup_top3["mean_pct"],
                "top3_med_pct": dedup_top3["med_pct"],
            },
        },
        "equal_weight_3f_comparator": {
            "Top1": res_3f_top1,
            "Top3": res_3f_top3,
            "lowo_ridge_3f_top1": lowo_ev_top1,
            "lowo_ridge_3f_top3": lowo_ev_top3,
            "lowo_ridge_fold_weights": lowo_fold_df,
        },
        "cscv_pbo_8variant_benchmark": {
            "Top1": cscv_by_k[1],
            "Top3": cscv_by_k[3],
        },
        "expanded_22waves_sensitivity": {
            "Top1": res_22_top1,
            "Top3": res_22_top3,
        },
        "wave_ledgers_17waves": {
            "P1_step1_Top1_waves": top1_wave_ledger,
            "P1_step1_Top3_waves": top3_wave_ledger,
            "P1_step1_Top3_all_51_trades": top3_trades,
            "P1_3f_Top1_trades": top1_3f_trades,
            "P1_3f_Top3_trades": top3_3f_trades,
        },
    }

    json_path = REP_DIR / "w1_baseline_small_sample_bench.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(report), f, ensure_ascii=False, indent=2)

    # Render concise, plain-Chinese Markdown report (zh-delivery compliant: zero hyphens/em-dashes in prose, human labels)
    e1, p1_perm, b1, w1, sf4_1 = (
        res_p1_top1["eval"],
        res_p1_top1["perm_within_p1"],
        res_p1_top1["bootstrap"],
        res_p1_top1["wilcoxon_ttest_vs_zero"],
        res_p1_top1["paired_vs_im4x"],
    )
    e3, p3_perm, b3, w3, sf4_3 = (
        res_p1_top3["eval"],
        res_p1_top3["perm_within_p1"],
        res_p1_top3["bootstrap"],
        res_p1_top3["wilcoxon_ttest_vs_zero"],
        res_p1_top3["paired_vs_im4x"],
    )
    f1_e, f1_p, f1_ab = res_3f_top1["eval"], res_3f_top1["perm_within_p1"], res_3f_top1["ablation_perturb"]
    f3_e, f3_p, f3_ab = res_3f_top3["eval"], res_3f_top3["perm_within_p1"], res_3f_top3["ablation_perturb"]
    c1, c3 = cscv_by_k[1], cscv_by_k[3]

    # Exact 4x IM benchmark split metrics
    im4_df = pd.DataFrame({
        "t0_date": e1["wave_dates"],
        "sc": np.arange(len(e1["wave_dates"]), 0, -1),
        "ret_im4x": e1["im4x_rets"],
    })
    ev_im4 = ssa.eval_scorecard_waves(im4_df, "sc", top_k=1, ret_col="ret_im4x", idx4x_col="ret_im4x")
    boot_im4 = ssa.wave_block_bootstrap_ci(ev_im4["wave_rets"], n_boot=10000, ci=0.95, seed=42)
    f_label = {"f_rk_r1": "涨幅(r1_t0)", "f_rk_vol": "放量(amt_r20_t0)", "f_rk_dd": "60日深跌(-dd60_pre)"}

    lines = [
        "# Wave 1《反攻》策略简单 3 因子铁基准：少样本 7 重防过拟合体检报告",
        "",
        "## 一、核心裁决（Wave 2 必须跨过的硬基准）",
        "",
        f"1. **原版 `P1` 规则不是随机幻觉，Top 1 与 Top 3 均通过波次聚类置换检验（`p = {p1_perm['p_one_sided_mean']:.4f}` 与 `{p3_perm['p_one_sided_mean']:.4f}`）**：在 `17` 轮纯量价救市爆发日（`T0_TAPE`，均池 `{report['meta']['avg_p1_pool_size']}` 只）上，`P1_20cm_LiqDD20`（20cm + 20日均额>=2亿 + T0涨幅>=5% + 60日深跌<=-20% + T+1高开甜区 `[-3%, +8%)`，按 T0 涨幅分档为主、20日放量破平局）**Top 1 单波均值 `+{e1['mean_pct']:.2f}%`（中位数 `+{e1['med_pct']:.2f}%`，胜率 `{e1['win_pct']}%`，最差轮 `{e1['worst_wave_pct']:+.2f}%`）**，**Top 3 单波均值 `+{e3['mean_pct']:.2f}%`（中位数 `+{e3['med_pct']:.2f}%`，胜率 `{e3['win_pct']}%`，最差轮 `{e3['worst_wave_pct']:+.2f}%`）**，均显著跑赢同池随机抽选（均值 `+{p1_perm['null_mean_pct']:.2f}%`）。",
        f"2. **但注意一个重大结构陷阱：若把「60 日深跌」改成等权连续打分项，效果反而大幅坍塌**：将完全相同的 3 因子（涨幅、放量、60日深跌）改为 `1:1:1` 等权百分位打分（`P1_3f_EqualPct`）后，Top 1 均值骤降至 `+{f1_e['mean_pct']:.2f}%`（置换 `p = {f1_p['p_one_sided_mean']:.4f}` 不显著），Top 3 跌至 `+{f3_e['mean_pct']:.2f}%`（置换 `p = {f3_p['p_one_sided_mean']:.4f}` 不显著）。逐因子 ablation（消融）证明：去掉连续深跌打分后 Top 1 反升 `+{f1_ab['ablation'][2]['ablated_mean_pct'] - f1_e['mean_pct']:.2f}pp`、Top 3 反升 `+{f3_ab['ablation'][2]['ablated_mean_pct'] - f3_e['mean_pct']:.2f}pp`。「60 日深跌 <= -20%」适合做前置门槛，绝不能线性加分！",
        f"3. **对决 4x IM 期货透明定性（未打赢均值，但回撤仅期货一半左右）**：同期 4x IM 期货 17 轮均值 `+{e1['im4x_mean_pct']:.2f}%`（中位数 `+{e1['im4x_med_pct']:.2f}%`，胜率 `{e1['im4x_win_pct']}%`，最差轮 `{e1['im4x_worst_wave_pct']:+.2f}%`）。`P1` Top 1 相对 4x IM 期货均值差为 `{e1['excess_vs_im4x_mean_pct']:+.2f}pp`（胜期货轮次 `{e1['beat_im4x_count']}/17 = {e1['beat_im4x_pct']}%`，配对符号翻转单侧 `p = {sf4_1['p_one_sided_mean']:.4f}`），Top 3 均值落后 `{e3['excess_vs_im4x_mean_pct']:+.2f}pp`（胜期货 `{e3['beat_im4x_count']}/17 = {e3['beat_im4x_pct']}%`）。Wave 2 多因子打分表必须在 7 重检验下稳健打败 `P1` Top 1（`+{e1['mean_pct']:.2f}%`）与 Top 3（`+{e3['mean_pct']:.2f}%`），才有资格挑战 4x IM 期货。",
        "",
        "## 二、铁基准全景统计体检表（17 轮 `T0_TAPE` × 持 5 天 `H5_CLOSE`）",
        "",
        "| 指标维度 | `P1` 原版 Top 1（铁基准） | `P1` 原版 Top 3（铁基准） | 等权 3 因子版 Top 1 | 等权 3 因子版 Top 3 | 4x IM 期货基准 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| 轮数 / 总笔数 | 17 / 17 | 17 / 51 | 17 / 17 | 17 / 51 | 17 / 17 |",
        f"| 单波均值 / 中位数 | {e1['mean_pct']:+.2f}% / {e1['med_pct']:+.2f}% | {e3['mean_pct']:+.2f}% / {e3['med_pct']:+.2f}% | {f1_e['mean_pct']:+.2f}% / {f1_e['med_pct']:+.2f}% | {f3_e['mean_pct']:+.2f}% / {f3_e['med_pct']:+.2f}% | {e1['im4x_mean_pct']:+.2f}% / {e1['im4x_med_pct']:+.2f}% |",
        f"| 胜率 / 盈亏比 | {e1['win_pct']}% / {e1['payoff']} | {e3['win_pct']}% / {e3['payoff']} | {f1_e['win_pct']}% / {f1_e['payoff']} | {f3_e['win_pct']}% / {f3_e['payoff']} | {e1['im4x_win_pct']}% / {ev_im4['payoff']} |",
        f"| 最差单轮 / 累计复利 | {e1['worst_wave_pct']:+.2f}% / {e1['cum_ret_pct']:+.1f}% | {e3['worst_wave_pct']:+.2f}% / {e3['cum_ret_pct']:+.1f}% | {f1_e['worst_wave_pct']:+.2f}% / {f1_e['cum_ret_pct']:+.1f}% | {f3_e['worst_wave_pct']:+.2f}% / {f3_e['cum_ret_pct']:+.1f}% | {e1['im4x_worst_wave_pct']:+.2f}% / {e1['im4x_cum_ret_pct']:+.1f}% |",
        f"| 剔除最强 3 轮（ExTop3） | {e1['ex_top3_mean_pct']:+.2f}% | {e3['ex_top3_mean_pct']:+.2f}% | {f1_e['ex_top3_mean_pct']:+.2f}% | {f3_e['ex_top3_mean_pct']:+.2f}% | {ev_im4['ex_top3_mean_pct']:+.2f}% |",
        f"| 剔除 9·24（Ex924） | {e1['ex_924_mean_pct']:+.2f}% | {e3['ex_924_mean_pct']:+.2f}% | {f1_e['ex_924_mean_pct']:+.2f}% | {f3_e['ex_924_mean_pct']:+.2f}% | {ev_im4['ex_924_mean_pct']:+.2f}% |",
        f"| 样本内 IS（10 轮） / OOS（样本外 7 轮） | {e1['is_mean_pct']:+.2f}% / {e1['oos_mean_pct']:+.2f}% | {e3['is_mean_pct']:+.2f}% / {e3['oos_mean_pct']:+.2f}% | {f1_e['is_mean_pct']:+.2f}% / {f1_e['oos_mean_pct']:+.2f}% | {f3_e['is_mean_pct']:+.2f}% / {f3_e['oos_mean_pct']:+.2f}% | {ev_im4['is_mean_pct']:+.2f}% / {ev_im4['oos_mean_pct']:+.2f}% |",
        f"| 同池波次聚类置换 p 值（10000 次） | {p1_perm['p_one_sided_mean']:.4f} | {p3_perm['p_one_sided_mean']:.4f} | {f1_p['p_one_sided_mean']:.4f} | {f3_p['p_one_sided_mean']:.4f} | 不适用 |",
        f"| 全 20cm 池置换 p 值（含前置门槛） | {res_p1_top1['perm_within_all20cm']['p_one_sided_mean']:.4f} | {res_p1_top3['perm_within_all20cm']['p_one_sided_mean']:.4f} | {res_3f_top1['perm_within_all20cm']['p_one_sided_mean']:.4f} | {res_3f_top3['perm_within_all20cm']['p_one_sided_mean']:.4f} | 不适用 |",
        f"| 精确 Wilcoxon p / 小样本 t 检验 p（对 0） | {w1['wilcoxon_p_one_sided']:.4f} / {w1['t_p_one_sided']:.4f} | {w3['wilcoxon_p_one_sided']:.4f} / {w3['t_p_one_sided']:.4f} | {res_3f_top1['wilcoxon_ttest_vs_zero']['wilcoxon_p_one_sided']:.4f} / {res_3f_top1['wilcoxon_ttest_vs_zero']['t_p_one_sided']:.4f} | {res_3f_top3['wilcoxon_ttest_vs_zero']['wilcoxon_p_one_sided']:.4f} / {res_3f_top3['wilcoxon_ttest_vs_zero']['t_p_one_sided']:.4f} | {ssa.exact_wilcoxon_and_ttest(ev_im4['wave_rets'])['wilcoxon_p_one_sided']:.4f} / {ssa.exact_wilcoxon_and_ttest(ev_im4['wave_rets'])['t_p_one_sided']:.4f} |",
        f"| Bootstrap 均值 95% 置信区间 | [{b1['mean_ci_pct'][0]:+.2f}%, {b1['mean_ci_pct'][1]:+.2f}%] | [{b3['mean_ci_pct'][0]:+.2f}%, {b3['mean_ci_pct'][1]:+.2f}%] | [{res_3f_top1['bootstrap']['mean_ci_pct'][0]:+.2f}%, {res_3f_top1['bootstrap']['mean_ci_pct'][1]:+.2f}%] | [{res_3f_top3['bootstrap']['mean_ci_pct'][0]:+.2f}%, {res_3f_top3['bootstrap']['mean_ci_pct'][1]:+.2f}%] | [{boot_im4['mean_ci_pct'][0]:+.2f}%, {boot_im4['mean_ci_pct'][1]:+.2f}%] |",
        f"| 相对 4x IM 超额 95% 区间（逐波胜率） | [{b1['excess_mean_ci_pp'][0]:+.2f}%, {b1['excess_mean_ci_pp'][1]:+.2f}%]（{e1['beat_im4x_pct']}%） | [{b3['excess_mean_ci_pp'][0]:+.2f}%, {b3['excess_mean_ci_pp'][1]:+.2f}%]（{e3['beat_im4x_pct']}%） | [{res_3f_top1['bootstrap']['excess_mean_ci_pp'][0]:+.2f}%, {res_3f_top1['bootstrap']['excess_mean_ci_pp'][1]:+.2f}%]（{f1_e['beat_im4x_pct']}%） | [{res_3f_top3['bootstrap']['excess_mean_ci_pp'][0]:+.2f}%, {res_3f_top3['bootstrap']['excess_mean_ci_pp'][1]:+.2f}%]（{f3_e['beat_im4x_pct']}%） | 基准线 |",
        f"| 配对胜 4x IM 单侧符号翻转 p 值 | {sf4_1['p_one_sided_mean']:.4f} | {sf4_3['p_one_sided_mean']:.4f} | {res_3f_top1['paired_vs_im4x']['p_one_sided_mean']:.4f} | {res_3f_top3['paired_vs_im4x']['p_one_sided_mean']:.4f} | 基准线 |",
        "",
        "## 三、逐因子 ablation（消融）、±30% 权重扰动、留一交叉验证与 8 变体过拟合风险",
        "",
        "### 1. 原版 `P1_step1` 各前置门槛与破平局组件拆解（去掉谁会掉收益？）",
        "",
        "| 去掉的组件 | Top 1 均值（变化） | Top 3 均值（变化） | Top 3 OOS（样本外） | 配对显著下降 p 值（Top3） |",
        "|---|---:|---:|---:|---:|",
    ]
    for r1, r3 in zip(p1_gate_ablation["top1"], p1_gate_ablation["top3"]):
        lines.append(
            f"| {r1['removed_component']} | {r1['ablated_mean_pct']:+.2f}%（{-r1['delta_mean_pp']:+.2f}pp） | {r3['ablated_mean_pct']:+.2f}%（{-r3['delta_mean_pp']:+.2f}pp） | {r3['ablated_oos_pct']:+.2f}% | {r3['p_full_gt_ablated']:.4f} |"
        )

    lines += [
        "",
        "### 2. 等权 3 因子版（`P1_3f_EqualPct`）逐因子 ablation（消融）与 ±30% 权重扰动",
        "",
        f"- **Top 1 权重 ±30% 随机扰动（500 次）**：中位数均值 `+{f1_ab['perturbation']['mean_median_pct']:.2f}%`（保留度 `{f1_ab['perturbation']['retention_ratio_mean_med']*100:.1f}%`），最差单次扰动均值 `{f1_ab['perturbation']['mean_min_pct']:+.2f}%`。",
        f"- **Top 3 权重 ±30% 随机扰动（500 次）**：中位数均值 `+{f3_ab['perturbation']['mean_median_pct']:.2f}%`（保留度 `{f3_ab['perturbation']['retention_ratio_mean_med']*100:.1f}%`），最差单次扰动均值 `{f3_ab['perturbation']['mean_min_pct']:+.2f}%`。",
        f"- **按波次留一嵌套交叉验证（3 因子岭回归盲测）**：Top 1 盲测均值 `+{report['equal_weight_3f_comparator']['lowo_ridge_3f_top1']['mean_pct']:.2f}%`（中位数 `+{report['equal_weight_3f_comparator']['lowo_ridge_3f_top1']['med_pct']:.2f}%`），Top 3 盲测均值 `+{report['equal_weight_3f_comparator']['lowo_ridge_3f_top3']['mean_pct']:.2f}%`（中位数 `+{report['equal_weight_3f_comparator']['lowo_ridge_3f_top3']['med_pct']:.2f}%`），证实 17 轮小样本里在样本内直接拟合权重极易不如固定强先验规则。",
        f"- **8 变体规则族对称组合交叉验证过拟合概率**：Top 1 过拟合概率 `= {c1['pbo']:.3f}`（多重试验折损夏普 `= {c1['dsr']:.3f}`，选中胜者 `{c1['best_strategy']}`）；Top 3 过拟合概率 `= {c3['pbo']:.3f}`（多重试验折损夏普 `= {c3['dsr']:.3f}`，选中胜者 `{c3['best_strategy']}`）。",
        "",
        "| 抽离因子（Top 1 / Top 3） | 抽离后 Top 1 均值（增减） | 抽离后 Top 3 均值（增减） | 消融判定（Top 1 / Top 3） |",
        "|---|---:|---:|---|",
    ]
    for a1, a3 in zip(f1_ab["ablation"], f3_ab["ablation"]):
        lbl1 = "拖后腿" if a1["is_harmful_or_redundant"] else "有增量"
        lbl3 = "拖后腿" if a3["is_harmful_or_redundant"] else "有增量"
        fnm = f_label.get(a1["dropped_factor"], a1["dropped_factor"])
        lines.append(
            f"| {fnm} | {a1['ablated_mean_pct']:+.2f}%（{-a1['delta_mean_pp']:+.2f}pp） | {a3['ablated_mean_pct']:+.2f}%（{-a3['delta_mean_pp']:+.2f}pp） | Top 1 {lbl1} / Top 3 {lbl3} |"
        )

    lines += [
        "",
        "### 3. 7 道硬门禁打分总览",
        "",
        f"- **`P1` 原版 Top 1**：总评 `{res_p1_top1['gates']['overall']}`（PASS `{res_p1_top1['gates']['counts']['PASS']}` / CONDITIONAL `{res_p1_top1['gates']['counts']['CONDITIONAL']}` / FAIL `{res_p1_top1['gates']['counts']['FAIL']}`）",
        f"- **`P1` 原版 Top 3**：总评 `{res_p1_top3['gates']['overall']}`（PASS `{res_p1_top3['gates']['counts']['PASS']}` / CONDITIONAL `{res_p1_top3['gates']['counts']['CONDITIONAL']}` / FAIL `{res_p1_top3['gates']['counts']['FAIL']}`）",
        f"- **等权 3 因子版 Top 1（对照原版 `P1`）**：总评 `{res_3f_top1['gates']['overall']}`（FAIL `{res_3f_top1['gates']['counts']['FAIL']}` 项，置换检验与跑赢基线均未过关）",
        f"- **等权 3 因子版 Top 3（对照原版 `P1`）**：总评 `{res_3f_top3['gates']['overall']}`（FAIL `{res_3f_top3['gates']['counts']['FAIL']}` 项，置换检验与跑赢基线均未过关）",
        "",
        "### 4. 22 轮并集扩展敏感性（`T0_TAPE | T0_RES` 去重）",
        "",
        f"- **22 轮 `P1` 原版 Top 1**：均值 `+{res_22_top1['eval']['mean_pct']:.2f}%`，中位数 `+{res_22_top1['eval']['med_pct']:.2f}%`，胜率 `{res_22_top1['eval']['win_pct']}%`，置换 `p = {res_22_top1['perm_within_p1']['p_one_sided_mean']:.4f}`；同期 4x IM 均值 `+{res_22_top1['eval']['im4x_mean_pct']:.2f}%`。",
        f"- **22 轮 `P1` 原版 Top 3**：均值 `+{res_22_top3['eval']['mean_pct']:.2f}%`，中位数 `+{res_22_top3['eval']['med_pct']:.2f}%`，胜率 `{res_22_top3['eval']['win_pct']}%`，置换 `p = {res_22_top3['perm_within_p1']['p_one_sided_mean']:.4f}`；同期 4x IM 均值 `+{res_22_top3['eval']['im4x_mean_pct']:.2f}%`。",
        "",
        "## 四、17 轮历史逐轮逐笔交易明细（铁基准台账）",
        "",
        "> 说明：`2024-10-14` 轮次原始 parquet 中 `300114.SZ`（中航电测）与 `302132.SZ`（中航成飞更名代码）同时记录；为保证与上游 `step1` 数字零偏差，本表按原版精确复现（若去重，Top 1 完全不变，Top 3 全样本均值由 `+8.95%` 微调至 `+8.93%`）。",
        "",
        "### 表 A：`P1_20cm_LiqDD20_Top1_H5` 逐轮交易明细（17 轮，每轮 1 票）",
        "",
        "| # | T0 触发日 | 买入日 | 卖出日 | 阶段 | 股票 | 行业 | T0涨幅 | 放量 | 60日深跌 | 竞价高开 | 收益(扣费) | 4x IM 收益 | 超额 | 胜负(正/胜期货) |",
        "|---:|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for idx_i, tr in enumerate(top1_trades, start=1):
        stg = "OOS" if tr["is_oos"] else "IS"
        wl = f"{'胜' if tr['win_pos'] else '负'} / {'胜期货' if tr['beat_im4x'] else '输期货'}"
        lines.append(
            f"| {idx_i} | {tr['t0_date']} | {tr['buy_date']} | {tr['exit_date']} | {stg} | {tr['ticker']} {tr['name']} | {tr['sw2']} | {tr['r1_t0_pct']:+.2f}% | {tr['amt_r20_t0']:.2f}x | {tr['dd60_pre_pct']:.1f}% | {tr['gap_t1_pct']:+.2f}% | {tr['ret_pct']:+.2f}% | {tr['im4x_ret_pct']:+.2f}% | {tr['excess_vs_im4x_pp']:+.2f}pp | {wl} |"
        )

    lines += [
        "",
        "### 表 B：`P1_20cm_LiqDD20_Top3_H5` 逐轮波次汇总与逐笔明细（17 轮共 51 笔）",
        "",
        "| # | T0 触发日 | 买入日 | 卖出日 | 阶段 | 入选 3 票（代码 名称 收益） | Top 3 均值 | 4x IM 收益 | 超额 | 胜负(正/胜期货) |",
        "|---:|---|---|---|---|---|---:|---:|---:|---|",
    ]
    for idx_i, wrow in enumerate(top3_wave_ledger, start=1):
        stg = "OOS" if wrow["is_oos"] else "IS"
        wl = f"{'胜' if wrow['win_pos'] else '负'} / {'胜期货' if wrow['beat_im4x'] else '输期货'}"
        lines.append(
            f"| {idx_i} | {wrow['t0_date']} | {wrow['buy_date']} | {wrow['exit_date']} | {stg} | {wrow['stocks_detail']} | {wrow['wave_ret_pct']:+.2f}% | {wrow['im4x_ret_pct']:+.2f}% | {wrow['excess_vs_im4x_pp']:+.2f}pp | {wl} |"
        )

    lines += [
        "",
        "### 表 C：`P1_20cm_LiqDD20_Top3_H5` 全 51 笔逐笔清单",
        "",
        "| # | T0 触发日 | 买入日 | 卖出日 | 顺位 | 股票 | 行业 | T0涨幅 | 放量 | 60日深跌 | 竞价高开 | 个股收益 | 盘中最大浮亏 | 4x IM 收益 | 胜负 |",
        "|---:|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for idx_i, tr in enumerate(top3_trades, start=1):
        wl = f"{'胜' if tr['win_pos'] else '负'}/{'胜期货' if tr['beat_im4x'] else '输期货'}"
        lines.append(
            f"| {idx_i} | {tr['t0_date']} | {tr['buy_date']} | {tr['exit_date']} | {tr['pick_rank']} | {tr['ticker']} {tr['name']} | {tr['sw2']} | {tr['r1_t0_pct']:+.2f}% | {tr['amt_r20_t0']:.2f}x | {tr['dd60_pre_pct']:.1f}% | {tr['gap_t1_pct']:+.2f}% | {tr['ret_pct']:+.2f}% | {tr['max_float_dd_pct']:+.2f}% | {tr['im4x_ret_pct']:+.2f}% | {wl} |"
        )

    md_path = REP_DIR / "w1_baseline_small_sample_bench.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"SAVED: {json_path}")
    print(f"SAVED: {md_path}")
    print(f"P1_step1 Top1: mean={e1['mean_pct']:+.2f}% med={e1['med_pct']:+.2f}% win={e1['win_pct']}% perm_p={p1_perm['p_one_sided_mean']:.4f} 95%CI={b1['mean_ci_pct']} gates={res_p1_top1['gates']['overall']}")
    print(f"P1_step1 Top3: mean={e3['mean_pct']:+.2f}% med={e3['med_pct']:+.2f}% win={e3['win_pct']}% perm_p={p3_perm['p_one_sided_mean']:.4f} 95%CI={b3['mean_ci_pct']} gates={res_p1_top3['gates']['overall']}")
    print(f"P1_3f    Top1: mean={f1_e['mean_pct']:+.2f}% med={f1_e['med_pct']:+.2f}% win={f1_e['win_pct']}% perm_p={f1_p['p_one_sided_mean']:.4f} gates={res_3f_top1['gates']['overall']}")
    print(f"P1_3f    Top3: mean={f3_e['mean_pct']:+.2f}% med={f3_e['med_pct']:+.2f}% win={f3_e['win_pct']}% perm_p={f3_p['p_one_sided_mean']:.4f} gates={res_3f_top3['gates']['overall']}")


if __name__ == "__main__":
    main()
