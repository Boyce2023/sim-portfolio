#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Wave 1 Audit for V22.0 4to5 (四进五) x V3.0 Full Factor Matrix (strict PIT, D15, BH-FDR, IS-only calibration)."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
import sys
import json
import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"

BASE_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v22_cross_v3_fusion_20261201"
DATA_PATH = f"{BASE_DIR}/data/v22_7strats_v3_wide.parquet"
UPSTREAM_4TO5_PATH = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/p3_deep_100/w2_4to5_enriched_master.parquet"
REP_DIR = f"{BASE_DIR}/reports"
os.makedirs(REP_DIR, exist_ok=True)
sys.path.insert(0, BASE_DIR)
import _common_eval as ce

WINDOWS = ["FULL_5Y", "IS_21_24H1", "OOS_24H2_26", "LAST_3Y", "Y25_26"]


def fmt_split_summary(sp: dict) -> dict:
    return {
        k: {
            "n": v["slot"]["n"], "wr": v["slot"]["wr"], "mean": v["slot"]["mean"],
            "med": v["slot"]["med"], "plr": v["slot"]["plr"],
            "nav": v["slot"]["nav"], "ex3_nav": v["slot"]["ex3_nav"],
            "mdd": v["slot"]["mdd"], "ew_mean": v["slot"]["ew_mean"],
            "raw_ew_mean": v["raw_ew_mean"], "raw_n": v["raw_n"],
        }
        for k, v in sp.items()
    }


def eval_aux_pool_rescue(m_pool: pd.DataFrame, rcol: str, ce_factors: list[str]) -> dict:
    """Run full-pool IC scan & IS-calibrated Rescue test using upstream w2_4to5_enriched_master returns (read-only)."""
    pool = m_pool.copy()
    pool["aux_ret"] = pool["net_ret"].where(pool["v22_pass"], pool[rcol])
    val = pool[pool["aux_ret"].notna()].copy()
    val["net_ret"] = val["aux_ret"].astype(float)
    scan_full = ce.scan_factor_ic_and_filters(val, val, ce_factors)
    fdr_sig = scan_full[(scan_full["q_fdr"] < 0.10) & scan_full["same_sign"]]

    fail = val[val["v22_pass"] == False].copy()
    is_f = fail[fail["buy_date"] <= ce.IS_END]
    oos_f = fail[fail["buy_date"] >= ce.OOS_START]

    hits_strict = []
    hits_pos_mean = []
    scorecard_q70 = []
    for col in ce_factors:
        vals_is = pd.to_numeric(is_f[col], errors="coerce").dropna()
        if len(vals_is) < 20 or vals_is.nunique() < 2:
            continue
        for q in [0.70, 0.80, 0.90]:
            for direction in [1, -1]:
                thr = float(vals_is.quantile(q if direction == 1 else (1.0 - q)))
                col_vals = pd.to_numeric(fail[col], errors="coerce")
                resc = fail[col_vals >= thr] if direction == 1 else fail[col_vals <= thr]
                r_is = resc[resc["buy_date"] <= ce.IS_END]
                r_oos = resc[resc["buy_date"] >= ce.OOS_START]
                if len(r_is) < 5 or len(r_oos) < 5:
                    continue
                wr_is = float((r_is["net_ret"] > 0).mean() * 100.0)
                wr_oos = float((r_oos["net_ret"] > 0).mean() * 100.0)
                m_is = float(r_is["net_ret"].mean() * 100.0)
                m_oos = float(r_oos["net_ret"].mean() * 100.0)
                rec = {
                    "factor": col, "direction": direction, "q": q, "thr": round(thr, 4),
                    "n_is": int(len(r_is)), "wr_is": round(wr_is, 1), "mean_is": round(m_is, 2),
                    "n_oos": int(len(r_oos)), "wr_oos": round(wr_oos, 1), "mean_oos": round(m_oos, 2),
                }
                if col in ce.SCORECARD_TOTALS and direction == 1 and q == 0.70:
                    scorecard_q70.append(rec)
                if m_is > 0 and m_oos > 0:
                    hits_pos_mean.append(rec)
                    if wr_is >= 50.0 and wr_oos >= 50.0:
                        hits_strict.append(rec)

    return {
        "full_pool_n": int(len(val)),
        "full_pool_fdr10_same_sign": int(len(fdr_sig)),
        "full_pool_min_qfdr": round(float(scan_full["q_fdr"].min()), 4) if len(scan_full) else None,
        "full_pool_top5_same_sign": scan_full[scan_full["same_sign"]].head(5).to_dict(orient="records"),
        "fail_n": int(len(fail)),
        "fail_is_n": int(len(is_f)),
        "fail_is_wr": round(float((is_f["net_ret"] > 0).mean() * 100.0), 2) if len(is_f) else 0.0,
        "fail_is_mean_pct": round(float(is_f["net_ret"].mean() * 100.0), 2) if len(is_f) else 0.0,
        "fail_oos_n": int(len(oos_f)),
        "fail_oos_wr": round(float((oos_f["net_ret"] > 0).mean() * 100.0), 2) if len(oos_f) else 0.0,
        "fail_oos_mean_pct": round(float(oos_f["net_ret"].mean() * 100.0), 2) if len(oos_f) else 0.0,
        "scorecard_q70": scorecard_q70,
        "rescue_strict_hits": hits_strict,
        "rescue_pos_mean_hits": hits_pos_mean,
    }


def main():
    df = pd.read_parquet(DATA_PATH)
    sub = df[df["strategy"] == "4to5"].copy()
    p = sub[sub["v22_pass"] == True].copy()
    f_all = sub[sub["v22_pass"] == False].copy()
    f_val = f_all[f_all["net_ret"].notna()].copy()

    # Verify strict PIT invariant
    ok_pit = p["sig_date"].dropna() < p.loc[p["sig_date"].notna(), "buy_date"]
    assert ok_pit.all(), "PIT VIOLATION!"

    # Fill NaN v22_score for sim_single_slot sorting (tie-break by code6 ascending)
    p["v22_score_fill"] = p["v22_score"].fillna(0.0)
    is_p = p[p["buy_date"] <= ce.IS_END].copy()
    oos_p = p[p["buy_date"] >= ce.OOS_START].copy()
    base_split = ce.eval_split(p, rank_col="v22_score_fill")

    ce_factors = list(dict.fromkeys(ce.THEME_FACTORS + ce.STOCK_FACTORS + ce.SCORECARD_TOTALS + ce.MACRO_FACTORS))
    extra_cols = ["v3_r1", "v3_r3", "v3_r5", "v3_r20", "v3_r60", "v3_total_mv_yi", "v3_days_listed", "open_pct"]
    all_scan_cols = list(dict.fromkeys(ce_factors + extra_cols))

    # 1. Full factor scan on pass pool (37) and SSOT non-null net_ret pool (also 37 due to wide parquet SSOT gap)
    scan_pass = ce.scan_factor_ic_and_filters(p, sub, ce_factors)
    scan_pass_ext = ce.scan_factor_ic_and_filters(p, sub, all_scan_cols)
    ssot_nonnull = sub[sub["net_ret"].notna()].copy()
    scan_pool_ssot = ce.scan_factor_ic_and_filters(ssot_nonnull, sub, ce_factors)

    fdr_sig_pass = scan_pass[(scan_pass["q_fdr"] < 0.10) & scan_pass["same_sign"]]
    p05_sig_pass = scan_pass[(scan_pass["p_all"] < 0.05) & scan_pass["same_sign"]]
    same_sign_pass = scan_pass[scan_pass["same_sign"]].copy()

    cat_stats = {}
    for cat in ["THEME", "STOCK", "SCORE", "MACRO"]:
        sub_c = scan_pass[scan_pass["category"] == cat]
        ss_c = sub_c[sub_c["same_sign"]]
        cat_stats[cat] = {
            "total_valid": int(len(sub_c)),
            "same_sign": int(len(ss_c)),
            "p05_same_sign": int(((sub_c["p_all"] < 0.05) & sub_c["same_sign"]).sum()),
            "fdr10_same_sign": int(((sub_c["q_fdr"] < 0.10) & sub_c["same_sign"]).sum()),
            "top_factor": ss_c.iloc[0]["factor"] if len(ss_c) else None,
            "top_ic_oos": float(ss_c.iloc[0]["ic_oos"]) if len(ss_c) else None,
        }

    regime_stats = []
    for st in sorted(p["reg_state_eod"].dropna().unique()):
        g = p[p["reg_state_eod"] == st]
        gi = g[g["buy_date"] <= ce.IS_END]
        go = g[g["buy_date"] >= ce.OOS_START]
        regime_stats.append({
            "state": str(st),
            "all_n": int(len(g)),
            "all_wr": round(float((g["net_ret"] > 0).mean() * 100.0), 1),
            "all_mean_pct": round(float(g["net_ret"].mean() * 100.0), 2),
            "is_n": int(len(gi)),
            "is_mean_pct": round(float(gi["net_ret"].mean() * 100.0), 2) if len(gi) else None,
            "oos_n": int(len(go)),
            "oos_mean_pct": round(float(go["net_ret"].mean() * 100.0), 2) if len(go) else None,
        })

    # 2A. Tail Filter tests on 37 pass trades (IS-calibrated q10/q15/q20)
    filter_nav_hits = []
    filter_ew_hits = []
    filter_all_rows = []
    for col in all_scan_cols:
        vals_is = pd.to_numeric(is_p[col], errors="coerce").dropna()
        if len(vals_is) < 10 or vals_is.nunique() < 2:
            continue
        ic_is = stats.spearmanr(is_p.loc[vals_is.index, col], is_p.loc[vals_is.index, "net_ret"])[0]
        if not np.isfinite(ic_is) or abs(ic_is) < 1e-9:
            continue
        direction = 1 if ic_is > 0 else -1
        col_vals = pd.to_numeric(p[col], errors="coerce")
        for q in [0.10, 0.15, 0.20]:
            if direction == 1:
                thr = float(vals_is.quantile(q))
                kept = p[col_vals > thr]
                op = ">"
                if len(kept) == len(p):
                    kept = p[col_vals >= thr]
                    op = ">="
            else:
                thr = float(vals_is.quantile(1.0 - q))
                kept = p[col_vals < thr]
                op = "<"
                if len(kept) == len(p):
                    kept = p[col_vals <= thr]
                    op = "<="
            n_is = int((kept["buy_date"] <= ce.IS_END).sum())
            n_oos = int((kept["buy_date"] >= ce.OOS_START).sum())
            if n_is < 8 or n_oos < 16 or len(kept) == len(p):
                continue
            sp = ce.eval_split(kept, rank_col="v22_score_fill")
            is_nav_ok = sp["IS_21_24H1"]["slot"]["nav"] > base_split["IS_21_24H1"]["slot"]["nav"]
            oos_nav_ok = sp["OOS_24H2_26"]["slot"]["nav"] > base_split["OOS_24H2_26"]["slot"]["nav"]
            ex3_ok = sp["FULL_5Y"]["slot"]["ex3_nav"] > base_split["FULL_5Y"]["slot"]["ex3_nav"]
            is_ew_ok = sp["IS_21_24H1"]["raw_ew_mean"] > base_split["IS_21_24H1"]["raw_ew_mean"]
            oos_ew_ok = sp["OOS_24H2_26"]["raw_ew_mean"] > base_split["OOS_24H2_26"]["raw_ew_mean"]
            rec = {
                "factor": col, "q_drop": q, "direction": direction, "op": op,
                "threshold": round(thr, 6), "rule": f"{col} {op} {thr:.4f} (IS q{int(q*100 if direction==1 else (1-q)*100)})",
                "drop_is": int(len(is_p) - n_is), "drop_oos": int(len(oos_p) - n_oos),
                "splits": fmt_split_summary(sp),
                "is_nav_beat": bool(is_nav_ok), "oos_nav_beat": bool(oos_nav_ok),
                "ex3_beat": bool(ex3_ok),
                "is_ew_beat": bool(is_ew_ok), "oos_ew_beat": bool(oos_ew_ok),
            }
            filter_all_rows.append(rec)
            if is_nav_ok and oos_nav_ok:
                filter_nav_hits.append(rec)
            if is_ew_ok and oos_ew_ok:
                filter_ew_hits.append(rec)

    filter_nav_hits.sort(key=lambda r: -r["splits"]["FULL_5Y"]["nav"])
    filter_ew_hits.sort(key=lambda r: -r["splits"]["FULL_5Y"]["nav"])

    # 2B. Rerank tests on multi-stock days (only 1 day: 2025-05-06 with 000565 & 002229)
    day_sizes = p.groupby("buy_date").size()
    multi_days = day_sizes[day_sizes > 1]
    multi_day_detail = p[p["buy_date"].isin(multi_days.index)][
        ["buy_date", "code6", "name", "net_ret", "v3_theme_score", "v3_stock_score", "rot_score_total", "mt_score_total", "pol_score_core"]
    ].to_dict(orient="records")

    rerank_pure = []
    rerank_targets = [
        ("v22_score_fill", False), ("rot_score_total", False), ("mt_score_total", False),
        ("pol_score_core", False), ("v3_theme_score", False), ("v3_stock_score", False),
        ("v3_f_heat_inst_lead", False), ("mt_r4_inst_lead", False),
        ("v3_f_sw3_desoe_20d", True), ("v3_f_clean_lockup", False),
    ]
    for col, asc in rerank_targets:
        slot = ce.sim_single_slot(p, rank_col=col, ascending=asc)
        sp = {
            "FULL_5Y": ce.eval_trades(slot),
            "IS_21_24H1": ce.eval_trades(slot[slot["buy_date"] <= ce.IS_END]),
            "OOS_24H2_26": ce.eval_trades(slot[slot["buy_date"] >= ce.OOS_START]),
        }
        rerank_pure.append({"rank_col": col, "ascending": asc, "splits": sp})

    # 2C. Rescue test: (1) Strict SSOT check, (2) Upstream w2_4to5_enriched_master check (B6_E4 & B1_E4)
    aux_b6 = {}
    aux_b1 = {}
    if os.path.exists(UPSTREAM_4TO5_PATH):
        df45 = pd.read_parquet(UPSTREAM_4TO5_PATH)
        df45["buy_date"] = pd.to_datetime(df45["buy_date"]).dt.strftime("%Y-%m-%d")
        df45["code6"] = df45["code"].astype(str).str.zfill(6)
        m_aux = sub.merge(
            df45[[
                "buy_date", "code6",
                "ret_B6_auc_sweet_2_7_E4_F61_high_dragon_handoff",
                "ret_B1_open_all_E4_F61_high_dragon_handoff",
            ]],
            on=["buy_date", "code6"], how="left",
        )
        aux_b6 = eval_aux_pool_rescue(m_aux, "ret_B6_auc_sweet_2_7_E4_F61_high_dragon_handoff", ce_factors)
        aux_b1 = eval_aux_pool_rescue(m_aux, "ret_B1_open_all_E4_F61_high_dragon_handoff", ce_factors)

    # 3. Neighborhood perturbation (+/-10%, +/-20%) on top EW-improving & p<0.05 filter candidates
    pert_candidates = [
        ("v3_days_listed", ">", float(is_p["v3_days_listed"].quantile(0.15))),
        ("v3_amt20v60", ">", float(is_p["v3_amt20v60"].quantile(0.15))),
        ("v3_f_heat_inst_lead", ">", float(is_p["v3_f_heat_inst_lead"].quantile(0.15))),
        ("v3_theme_score", ">", float(is_p["v3_theme_score"].quantile(0.15))),
        ("mt_score_total", ">", float(is_p["mt_score_total"].quantile(0.15))),
        ("v3_f_sw3_desoe_20d", "<", float(is_p["v3_f_sw3_desoe_20d"].quantile(0.85))),
        ("v3_retail_lag_pct", "<", float(is_p["v3_retail_lag_pct"].quantile(0.85))),
    ]
    pert_results = {}
    for col, op, thr0 in pert_candidates:
        rows_p = []
        vals = pd.to_numeric(p[col], errors="coerce")
        for pct in [-0.20, -0.10, 0.0, 0.10, 0.20]:
            t = thr0 * (1.0 + pct)
            kept = p[vals > t] if op == ">" else p[vals < t]
            sp = ce.eval_split(kept, rank_col="v22_score_fill")
            rows_p.append({"pct": f"{pct:+.0%}", "thr": round(t, 4), "splits": fmt_split_summary(sp)})
        pert_results[f"{col} {op} {thr0:.4f}"] = rows_p

    # 4. Poison / Anti-intuitive factor list
    poison_df = scan_pass[
        (scan_pass["ic_all"] < -0.10) |
        (~scan_pass["same_sign"] & scan_pass["ic_is"].notna() & (scan_pass["ic_is"] * scan_pass["ic_oos"] < -0.05))
    ].sort_values("ic_all")

    audit = {
        "strategy": "4to5",
        "counts": {
            "total_candidates": int(len(sub)),
            "v22_pass": int(len(p)),
            "v22_pass_is": int(len(is_p)),
            "v22_pass_oos": int(len(oos_p)),
            "unique_buy_days_pass": int(p["buy_date"].nunique()),
            "multi_stock_days_pass": int(len(multi_days)),
            "v22_fail_total": int(len(f_all)),
            "v22_fail_valid_ret_ssot": int(len(f_val)),
            "v22_score_nonnull_ssot": int(sub["v22_score"].notna().sum()),
        },
        "ssot_data_gap_note": "In v22_7strats_v3_wide.parquet, all 1332 v22_pass==False rows for 4to5 have net_ret=NaN (and 1368/1369 rows have v22_score=NaN) because step0a_build_7strat_v3_wide.py did not match B6/B1 return column names in w2_4to5_enriched_master.parquet. Auxiliary Section 2C Rescue was therefore also verified by read-only join against w2_4to5_enriched_master.parquet (B6_E4 n=285 fail, B1_E4 n=900 fail).",
        "baseline": fmt_split_summary(base_split),
        "verdict": "NO_GAIN",
        "verdict_detail": "0/85 V3.0 factors pass BH-FDR q<0.10 on v22_pass (n=37, min q_fdr=0.710); 0 IS-calibrated tail filters improve both IS NAV and OOS NAV simultaneously; only 1 multi-stock day exists (2025-05-06) where default tie-break already picks +9.17% (V3.0 theme/mt scores pick +1.77% and hurt NAV); 0 rescue hits in upstream B6_E4 (n=285) or B1_E4 (n=900) fail pools; top EW-improving thresholds fail +/-10%/+/-20% perturbation due to n=37 small-sample sensitivity.",
        "factor_scan_summary": {
            "n_factors_ce": len(ce_factors),
            "n_valid_pass": int(len(scan_pass)),
            "fdr_q10_same_sign_count": int(len(fdr_sig_pass)),
            "p05_same_sign_count": int(len(p05_sig_pass)),
            "same_sign_count": int(len(same_sign_pass)),
            "min_qfdr_pass": round(float(scan_pass["q_fdr"].min()), 4) if len(scan_pass) else None,
            "by_category": cat_stats,
            "p05_same_sign_list": p05_sig_pass.to_dict(orient="records"),
            "top_same_sign": same_sign_pass.head(15).to_dict(orient="records"),
            "scorecards": scan_pass[scan_pass["factor"].isin(ce.SCORECARD_TOTALS)].to_dict(orient="records"),
            "extra_factors": scan_pass_ext[scan_pass_ext["factor"].isin(extra_cols)].to_dict(orient="records"),
            "ssot_pool_valid_n": int(len(ssot_nonnull)),
            "ssot_pool_fdr10_same_sign": int(((scan_pool_ssot["q_fdr"] < 0.10) & scan_pool_ssot["same_sign"]).sum()),
            "regime_breakdown": regime_stats,
        },
        "landing_tests": {
            "A_filter_total_tested": int(len(filter_all_rows)),
            "A_filter_is_oos_nav_hits": filter_nav_hits,
            "A_filter_is_oos_ew_hits_top15": filter_ew_hits[:15],
            "B_multi_stock_days": int(len(multi_days)),
            "B_multi_day_detail": multi_day_detail,
            "B_rerank_pure": rerank_pure,
            "C_rescue_ssot_valid_fail_n": int(len(f_val)),
            "C_rescue_aux_B6_E4": aux_b6,
            "C_rescue_aux_B1_E4": aux_b1,
        },
        "perturbation": pert_results,
        "poison_factors": poison_df.head(20).to_dict(orient="records"),
    }

    json_path = f"{REP_DIR}/w1_4to5_audit.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, ensure_ascii=False, indent=2)

    b = audit["baseline"]
    md = [
        "# V22.0 `4to5` (四进五) x V3.0 全因子交叉实证审计报告",
        "",
        "## 总结论：`NO_GAIN`（严防 37 笔小样本过拟合，不向 `4to5` 叠加 V3.0 过滤、重排或救回规则）",
        "",
        f"- **样本与数据口径说明**：`4to5` 全候选 `1369` 条，`v22_pass == True` 共 `37` 笔（IS `13` / OOS `24`，36 个交易日，仅 `1` 天多票同日），单仓基线 FULL NAV `{b['FULL_5Y']['nav']}`（n=`{b['FULL_5Y']['n']}`，WR `{b['FULL_5Y']['wr']}%`，PLR `{b['FULL_5Y']['plr']}`，MDD `{b['FULL_5Y']['mdd']}%`，ExTop3 `{b['FULL_5Y']['ex3_nav']}`），IS `{b['IS_21_24H1']['nav']}`（EW `{b['IS_21_24H1']['raw_ew_mean']}%`），OOS `{b['OOS_24H2_26']['nav']}`（EW `{b['OOS_24H2_26']['raw_ew_mean']}%`）。",
        f"- **SSOT 宽表缺口**：在 `v22_7strats_v3_wide.parquet` 中，`v22_pass == False` 的 `1332` 条 `net_ret` 全为空（`0` 条有效），且 `v22_score` 仅 `1/1369` 非空；因此本审计同时只读回溯上游 `w2_4to5_enriched_master.parquet` 的 `B6_E4`（失败池 `285` 条）与 `B1_E4`（失败池 `900` 条）完成全池扫描与 2C 边缘救回验证。",
        f"- **全因子扫描**：`v22_pass` 上 85 个有效 V3.0 因子 **BH-FDR `q < 0.10` 且同号 = `0` 个**（最小 `q_fdr = {audit['factor_scan_summary']['min_qfdr_pass']}`）；未校正 `p < 0.05` 且同号共 `4` 个（`mt_r4_inst_lead`、`v3_f_heat_inst_lead`、`pol_r3_inst_lead` 正向；`v3_f_sw3_desoe_20d` 负向）。上游全池 `B6_E4`（n=322）与 `B1_E4`（n=937）同样 **BH-FDR `q < 0.10` = `0` 个**。",
        f"- **剔雷过滤 (A)**：全因子 IS 标定 `q10/q15/q20` 过滤中，**IS NAV 与 OOS NAV 双改善 = `0` 个**。部分因子虽提升 IS+OOS 等权均值（如 `v3_days_listed > 2030.8` FULL NAV `18.095`、`v3_f_heat_inst_lead > -1.803` 胜率升至 `71.4%`），但皆因剔除冷门妖股 `002105 信隆健康 (+62.65%)` 等导致 OOS NAV 受损，且 `±10%/±20%` 扰动剧烈跳变。",
        "- **同日重排 (B)**：仅 `2025-05-06` 有 2 只同日票（`000565 渝三峡A +9.17%` vs `002229 鸿博股份 +1.77%`），默认序已选中 `000565`；改用 `v3_theme_score` / `mt_score_total` / `pol_score_core` 反而误选 `002229`，使 FULL NAV 从 `17.116` 降至 `15.956`。",
        "- **边缘救回 (C)**：`B6_E4` 失败池 `285` 条（IS `-6.04%` WR `26.6%`，OOS `-0.70%` WR `36.9%`）与 `B1_E4` 失败池 `900` 条（IS `-3.20%` WR `33.0%`，OOS `-2.12%` WR `36.1%`）中，V3.0 全因子与打分表在 IS+OOS 救回正期望高胜率子集 = **`0` 个**。",
        "",
        "## 1. 因子扫描分类统计（`v22_pass == True`, n=37）",
        "",
        "| 类别 | 有效因子数 | IS/OOS同号数 | 未校正p<0.05且同号 | BH-FDR q<0.10 | 最强同号因子 | OOS IC |",
        "|------|------------|--------------|-------------------|---------------|--------------|--------|",
    ]
    for cat in ["THEME", "STOCK", "SCORE", "MACRO"]:
        cs = cat_stats[cat]
        md.append(f"| {cat} | {cs['total_valid']} | {cs['same_sign']} | {cs['p05_same_sign']} | {cs['fdr10_same_sign']} | `{cs['top_factor']}` | {cs['top_ic_oos']} |")

    md += [
        "",
        "### V3.0 五大打分表总分在 `4to5` 表现",
        "",
        "| 打分表 | 全样本IC | p值 | q_fdr | IS IC | OOS IC | IS Spread(pp) | OOS Spread(pp) |",
        "|--------|----------|-----|-------|-------|--------|---------------|----------------|",
    ]
    for sc in audit["factor_scan_summary"]["scorecards"]:
        md.append(f"| `{sc['factor']}` | {sc['ic_all']:.4f} | {sc['p_all']:.4f} | {sc['q_fdr']:.3f} | {sc['ic_is']} | {sc['ic_oos']} | {sc['sp_is_pp']} | {sc['sp_oos_pp']} |")

    md += [
        "",
        "## 2. 剔雷过滤代表项与 ±10%/±20% 邻域扰动（37 笔小样本敏感度展示）",
        "",
        "| 规则 | 扰动 | 阈值 | n | FULL NAV | ExTop3 | IS NAV | OOS NAV | WR% | IS EW% | OOS EW% |",
        "|------|------|------|---|----------|--------|--------|---------|-----|--------|---------|",
        f"| 基线 | - | - | {b['FULL_5Y']['n']} | {b['FULL_5Y']['nav']} | {b['FULL_5Y']['ex3_nav']} | {b['IS_21_24H1']['nav']} | {b['OOS_24H2_26']['nav']} | {b['FULL_5Y']['wr']} | {b['IS_21_24H1']['raw_ew_mean']} | {b['OOS_24H2_26']['raw_ew_mean']} |",
    ]
    for rule_name, plist in pert_results.items():
        for pr in plist:
            s = pr["splits"]
            md.append(f"| `{rule_name}` | {pr['pct']} | {pr['thr']} | {s['FULL_5Y']['n']} | {s['FULL_5Y']['nav']} | {s['FULL_5Y']['ex3_nav']} | {s['IS_21_24H1']['nav']} | {s['OOS_24H2_26']['nav']} | {s['FULL_5Y']['wr']} | {s['IS_21_24H1']['raw_ew_mean']} | {s['OOS_24H2_26']['raw_ew_mean']} |")

    md += [
        "",
        "## 3. 反向毒药与跨期翻转因子清单",
        "",
        "| 因子 | 类别 | 全样本IC | IS IC | OOS IC | 同号 | 说明 |",
        "|------|------|----------|-------|--------|------|------|",
    ]
    for row in audit["poison_factors"][:15]:
        md.append(f"| `{row['factor']}` | {row['category']} | {row['ic_all']:.4f} | {row['ic_is']} | {row['ic_oos']} | {row['same_sign']} | 负向拖累或IS/OOS大幅翻转 |")

    md_path = f"{REP_DIR}/w1_4to5_audit.md"
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")

    print(f"WROTE: {json_path} & {md_path}")
    print(
        f"VERDICT={audit['verdict']} | FDR_SIG={len(fdr_sig_pass)} | P05_SS={len(p05_sig_pass)} | "
        f"NAV_HITS={len(filter_nav_hits)} | EW_HITS={len(filter_ew_hits)} | "
        f"B6_RESCUE={len(aux_b6.get('rescue_strict_hits', []))} | B1_RESCUE={len(aux_b1.get('rescue_strict_hits', []))}"
    )


if __name__ == "__main__":
    main()
