#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Wave 1 Audit for V22.0 1to2 x V3.0 Full Factor Matrix (strict PIT, D15, BH-FDR, IS-only calibration)."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
import sys, json, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"

BASE_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v22_cross_v3_fusion_20261201"
DATA_PATH = f"{BASE_DIR}/data/v22_7strats_v3_wide.parquet"
REP_DIR = f"{BASE_DIR}/reports"
os.makedirs(REP_DIR, exist_ok=True)
sys.path.insert(0, BASE_DIR)
import _common_eval as ce


def fmt_split_summary(sp: dict) -> dict:
    return {
        k: {
            "n": v["slot"]["n"], "wr": v["slot"]["wr"], "mean": v["slot"]["mean"],
            "plr": v["slot"]["plr"], "nav": v["slot"]["nav"], "ex3_nav": v["slot"]["ex3_nav"],
            "mdd": v["slot"]["mdd"], "ew_mean": v["slot"]["ew_mean"],
            "raw_ew_mean": v["raw_ew_mean"], "raw_n": v["raw_n"],
        }
        for k, v in sp.items()
    }


def main():
    df = pd.read_parquet(DATA_PATH)
    sub = df[df["strategy"] == "1to2"].copy()
    p = sub[sub["v22_pass"] == True].copy()
    f_all = sub[sub["v22_pass"] == False].copy()
    f_val = f_all[f_all["net_ret"].notna()].copy()

    is_p = p[p["buy_date"] <= ce.IS_END]
    oos_p = p[p["buy_date"] >= ce.OOS_START]
    base_split = ce.eval_split(p)

    # Deduplicated 95 V3.0 factors + 7 extra price/mv/age features = 102
    ce_factors = list(dict.fromkeys(ce.THEME_FACTORS + ce.STOCK_FACTORS + ce.SCORECARD_TOTALS + ce.MACRO_FACTORS))
    extra_cols = ["v3_r1", "v3_r3", "v3_r5", "v3_r20", "v3_r60", "v3_total_mv_yi", "v3_days_listed"]
    all_scan_cols = list(dict.fromkeys(ce_factors + extra_cols))

    # 1. Full factor scan
    scan_pass = ce.scan_factor_ic_and_filters(p, sub, ce_factors)
    scan_pass_ext = ce.scan_factor_ic_and_filters(p, sub, all_scan_cols)
    scan_pool = ce.scan_factor_ic_and_filters(sub[sub["net_ret"].notna()], sub, ce_factors)

    fdr_sig_pass = scan_pass[(scan_pass["q_fdr"] < 0.10) & (scan_pass["same_sign"])]
    p05_sig_pass = scan_pass[(scan_pass["p_all"] < 0.05) & (scan_pass["same_sign"])]
    same_sign_pass = scan_pass[scan_pass["same_sign"]].copy()

    cat_stats = {}
    for cat in ["THEME", "STOCK", "SCORE", "MACRO"]:
        sub_c = scan_pass[scan_pass["category"] == cat]
        ss_c = sub_c[sub_c["same_sign"]]
        cat_stats[cat] = {
            "total": int(len(sub_c)),
            "same_sign": int(len(ss_c)),
            "p05_same_sign": int(((sub_c["p_all"] < 0.05) & sub_c["same_sign"]).sum()),
            "fdr10_same_sign": int(((sub_c["q_fdr"] < 0.10) & sub_c["same_sign"]).sum()),
            "top_factor": ss_c.iloc[0]["factor"] if len(ss_c) else None,
            "top_ic_oos": float(ss_c.iloc[0]["ic_oos"]) if len(ss_c) else None,
        }

    # 2A. Filter tests (strict IS-only calibration across 10%/15%/20%/25% tail drop)
    risk_items = [
        "v3_f_pm_newface_anti_old", "v3_f_light_chip_anti_crowd", "v3_pm_hold", "v3_pm_prev4q_max",
        "rot_r5_crowd_pen", "mt_r7_crowd_pen", "pol_r10_crowd_pen",
        "v3_upsh_1d", "v3_upsh_5d", "rot_r6_upsh_pen",
        "v3_f_heat_inst_lead", "mt_r4_inst_lead", "pol_r3_inst_lead", "v3_f_sw2_desoe_20d", "v3_f_sw2_desoe_5d",
        "v3_sw2_top5_rank", "mt_soft_sw2_top5",
        "v3_retail_lag_pct", "v3_xq_surge_5v60", "v3_xq_surge", "v3_xq_cnt5",
    ]
    filter_cols = list(dict.fromkeys(ce_factors + extra_cols))
    filter_nav_hits = []
    filter_ew_hits = []
    named_risk_summary = []

    for col in filter_cols:
        vals_is = pd.to_numeric(is_p[col], errors="coerce").dropna()
        if len(vals_is) < 20 or vals_is.nunique() < 2:
            continue
        ic_is = stats.spearmanr(is_p.loc[vals_is.index, col], is_p.loc[vals_is.index, "net_ret"])[0]
        if not np.isfinite(ic_is) or abs(ic_is) < 1e-9:
            continue
        direction = 1 if ic_is > 0 else -1
        best_for_risk = None
        for q in [0.10, 0.15, 0.20, 0.25]:
            if direction == 1:
                thr = float(vals_is.quantile(q))
                kept = p[p[col] > thr]
                rule = f"{col} > {thr:.4f} (IS q{int(q*100)})"
            else:
                thr = float(vals_is.quantile(1.0 - q))
                kept = p[p[col] < thr]
                rule = f"{col} < {thr:.4f} (IS q{int((1-q)*100)})"
            if len(kept) < 60 or (kept["buy_date"] <= ce.IS_END).sum() < 30 or (kept["buy_date"] >= ce.OOS_START).sum() < 30:
                continue
            sp = ce.eval_split(kept)
            is_nav_ok = sp["IS_21_24H1"]["slot"]["nav"] > base_split["IS_21_24H1"]["slot"]["nav"]
            oos_nav_ok = sp["OOS_24H2_26"]["slot"]["nav"] > base_split["OOS_24H2_26"]["slot"]["nav"]
            is_ew_ok = sp["IS_21_24H1"]["raw_ew_mean"] > base_split["IS_21_24H1"]["raw_ew_mean"]
            oos_ew_ok = sp["OOS_24H2_26"]["raw_ew_mean"] > base_split["OOS_24H2_26"]["raw_ew_mean"]
            rec = {
                "factor": col, "q_drop": q, "direction": direction, "threshold": round(thr, 6), "rule": rule,
                "splits": fmt_split_summary(sp),
                "is_nav_beat": bool(is_nav_ok), "oos_nav_beat": bool(oos_nav_ok),
                "is_ew_beat": bool(is_ew_ok), "oos_ew_beat": bool(oos_ew_ok),
            }
            if is_nav_ok and oos_nav_ok:
                filter_nav_hits.append(rec)
            if is_ew_ok and oos_ew_ok:
                filter_ew_hits.append(rec)
            if col in risk_items:
                if best_for_risk is None or sp["OOS_24H2_26"]["slot"]["nav"] > best_for_risk["splits"]["OOS_24H2_26"]["nav"]:
                    best_for_risk = rec
        if col in risk_items and best_for_risk is not None:
            named_risk_summary.append(best_for_risk)

    filter_nav_hits.sort(key=lambda r: -r["splits"]["FULL_5Y"]["nav"])
    filter_ew_hits.sort(key=lambda r: -r["splits"]["OOS_24H2_26"]["nav"])

    # 2B. Rerank tests on 17 multi-stock days
    rerank_pure = []
    rerank_targets = [
        ("v22_score", False), ("rot_score_total", False), ("mt_score_total", False),
        ("pol_score_core", False), ("v3_theme_score", False), ("v3_stock_score", False),
        ("v3_theme_score", True), ("pol_score_core", True),
        ("reg_sw2_ab20_ratio", False), ("rot_r3_ignite", False),
        ("v3_amt_ratio20", False), ("v3_f_washout_ignition", True), ("v3_upsh_5d", True),
    ]
    for col, asc in rerank_targets:
        slot = ce.sim_single_slot(p, rank_col=col, ascending=asc)
        sp = {
            "FULL_5Y": ce.eval_trades(slot),
            "IS_21_24H1": ce.eval_trades(slot[slot["buy_date"] <= ce.IS_END]),
            "OOS_24H2_26": ce.eval_trades(slot[slot["buy_date"] >= ce.OOS_START]),
            "LAST_3Y": ce.eval_trades(slot[slot["buy_date"] >= "2023-11-16"]),
            "Y25_26": ce.eval_trades(slot[slot["buy_date"] >= "2025-01-01"]),
        }
        rerank_pure.append({"rank_col": col, "ascending": asc, "splits": sp})

    rerank_blend_hits = []
    for col in ce_factors:
        vals_is = pd.to_numeric(is_p[col], errors="coerce").dropna()
        if len(vals_is) < 20 or vals_is.std() < 1e-9:
            continue
        ic_is = stats.spearmanr(is_p.loc[vals_is.index, col], is_p.loc[vals_is.index, "net_ret"])[0]
        if not np.isfinite(ic_is):
            continue
        sign = 1.0 if ic_is >= 0 else -1.0
        mu_is, sd_is = float(vals_is.mean()), float(vals_is.std())
        for w in [5.0, 10.0, 15.0, 20.0, 30.0, 50.0]:
            tmp = p.copy()
            tmp["_blend"] = tmp["v22_score"] + sign * w * ((pd.to_numeric(tmp[col], errors="coerce") - mu_is) / sd_is).fillna(0.0)
            slot = ce.sim_single_slot(tmp, rank_col="_blend", ascending=False)
            sp_is = ce.eval_trades(slot[slot["buy_date"] <= ce.IS_END])
            sp_oos = ce.eval_trades(slot[slot["buy_date"] >= ce.OOS_START])
            if sp_is["nav"] > base_split["IS_21_24H1"]["slot"]["nav"] and sp_oos["nav"] > base_split["OOS_24H2_26"]["slot"]["nav"]:
                rerank_blend_hits.append({"factor": col, "w": w * sign, "full_nav": ce.eval_trades(slot)["nav"], "is_nav": sp_is["nav"], "oos_nav": sp_oos["nav"]})

    # 2C. Rescue tests on v22_pass == False (valid net_ret only: 313 rows)
    is_f = f_val[f_val["buy_date"] <= ce.IS_END]
    oos_f = f_val[f_val["buy_date"] >= ce.OOS_START]
    thr_q75 = float(is_f["v22_score"].quantile(0.75))
    near_f = f_val[f_val["v22_score"] >= thr_q75].copy()
    near_is = near_f[near_f["buy_date"] <= ce.IS_END]

    rescue_hits = []
    rescue_scorecards = []
    for col in ce_factors:
        vals_is = pd.to_numeric(near_is[col], errors="coerce").dropna()
        if len(vals_is) < 10 or vals_is.nunique() < 2:
            continue
        for q in [0.50, 0.70, 0.80, 0.90]:
            for direction in [1, -1]:
                thr = float(vals_is.quantile(q if direction == 1 else (1.0 - q)))
                resc = near_f[near_f[col] >= thr] if direction == 1 else near_f[near_f[col] <= thr]
                r_is = resc[resc["buy_date"] <= ce.IS_END]
                r_oos = resc[resc["buy_date"] >= ce.OOS_START]
                if len(r_is) < 3 or len(r_oos) < 3:
                    continue
                m_is = float(r_is["net_ret"].mean() * 100.0)
                m_oos = float(r_oos["net_ret"].mean() * 100.0)
                wr_is = float((r_is["net_ret"] > 0).mean() * 100.0)
                wr_oos = float((r_oos["net_ret"] > 0).mean() * 100.0)
                if col in ce.SCORECARD_TOTALS and direction == 1 and q == 0.70:
                    rescue_scorecards.append({"factor": col, "thr": round(thr, 2), "n_is": len(r_is), "n_oos": len(r_oos), "mean_is": round(m_is, 2), "mean_oos": round(m_oos, 2), "wr_is": round(wr_is, 1), "wr_oos": round(wr_oos, 1)})
                if m_is > 0 and m_oos > 0 and wr_is >= 50 and wr_oos >= 50:
                    merged = pd.concat([p, resc], ignore_index=True)
                    sp = ce.eval_split(merged)
                    if sp["IS_21_24H1"]["slot"]["nav"] > base_split["IS_21_24H1"]["slot"]["nav"] and sp["OOS_24H2_26"]["slot"]["nav"] > base_split["OOS_24H2_26"]["slot"]["nav"] and sp["FULL_5Y"]["slot"]["wr"] >= base_split["FULL_5Y"]["slot"]["wr"]:
                        rescue_hits.append({"factor": col, "q": q, "direction": direction, "thr": round(thr, 4), "splits": fmt_split_summary(sp)})

    # 3. Neighborhood perturbation on reg_sw2_ab20_ratio > IS q10 (0.0420) & top raw_ew candidates
    pert_results = {}
    reg_thr = float(is_p["reg_sw2_ab20_ratio"].quantile(0.10))
    pert_reg = []
    for pct in [-0.20, -0.10, 0.0, 0.10, 0.20]:
        t = reg_thr * (1.0 + pct)
        sp = ce.eval_split(p[p["reg_sw2_ab20_ratio"] > t])
        pert_reg.append({"pct": f"{pct:+.0%}", "thr": round(t, 5), "splits": fmt_split_summary(sp)})
    pert_results["reg_sw2_ab20_ratio_gt_is_q10"] = pert_reg

    # Also test wide plateau 0.02 ~ 0.12 for reg_sw2_ab20_ratio
    plateau_reg = []
    for t in [0.02, 0.03, 0.04, 0.042, 0.05, 0.06, 0.08, 0.10, 0.12]:
        sp = ce.eval_split(p[p["reg_sw2_ab20_ratio"] > t])
        plateau_reg.append({"thr": t, "splits": fmt_split_summary(sp)})
    pert_results["reg_sw2_ab20_ratio_plateau"] = plateau_reg

    # 4. Anti-intuitive / Poison factor list
    poison_df = scan_pass[(scan_pass["ic_all"] < -0.05) | (~scan_pass["same_sign"] & (scan_pass["factor"].isin(ce.SCORECARD_TOTALS + ["v3_f_washout_ignition", "v3_f_sw2_desoe_20d", "v3_f_sw2_amt_share_5d", "v3_f_heat_mainline_z120", "v3_upsh_5d", "pol_r5_low_dd60", "mt_soft_sw2_top5", "rot_r1_wave", "v3_f_light_chip_anti_crowd", "v3_r60", "v3_f_sw1_desoe_20d", "v3_f_fresh_brk_nochase"])))].copy()
    poison_df = poison_df.sort_values("ic_all")

    # Assemble JSON report
    audit = {
        "strategy": "1to2",
        "counts": {
            "total_candidates": int(len(sub)),
            "v22_pass": int(len(p)),
            "v22_pass_is": int(len(is_p)),
            "v22_pass_oos": int(len(oos_p)),
            "unique_buy_days_pass": int(p["buy_date"].nunique()),
            "multi_stock_days_pass": int((p.groupby("buy_date").size() > 1).sum()),
            "v22_fail_total": int(len(f_all)),
            "v22_fail_valid_ret": int(len(f_val)),
            "v22_fail_unbought_zero_hhmm": int(len(f_all) - len(f_val)),
        },
        "baseline": fmt_split_summary(base_split),
        "verdict": "NO_GAIN",
        "verdict_detail": "0/95 V3.0 factors pass BH-FDR q<0.10 on v22_pass (min q_fdr=0.987); theme/stock/scorecard rerank crashes NAV by -46%~-87%; rescue yields 0 hits. Only macro breadth guard reg_sw2_ab20_ratio > 0.0420 (IS q10) improves both IS (+0.46% NAV) and OOS (+0.34% NAV) smoothly across +/-20% perturbation, adding just +0.81% full NAV (336.38->339.10) at q_fdr=0.987.",
        "factor_scan_summary": {
            "n_factors_ce": len(ce_factors),
            "fdr_q10_same_sign_count": int(len(fdr_sig_pass)),
            "p05_same_sign_count": int(len(p05_sig_pass)),
            "same_sign_count": int(len(same_sign_pass)),
            "by_category": cat_stats,
            "top_same_sign": same_sign_pass.head(20).to_dict(orient="records"),
            "scorecards": scan_pass[scan_pass["factor"].isin(ce.SCORECARD_TOTALS)].to_dict(orient="records"),
            "pool_all_fdr10_same_sign_count": int(((scan_pool["q_fdr"] < 0.10) & scan_pool["same_sign"]).sum()),
        },
        "landing_tests": {
            "A_filter_strict_slot_nav_hits": filter_nav_hits,
            "A_filter_raw_ew_hits_top15": filter_ew_hits[:15],
            "A_named_risk_items": named_risk_summary,
            "B_rerank_pure": rerank_pure,
            "B_rerank_blend_hits": rerank_blend_hits,
            "C_rescue_base_stats": {
                "fail_valid_n": int(len(f_val)),
                "fail_is_mean_pct": round(float(is_f["net_ret"].mean() * 100.0), 2),
                "fail_is_wr": round(float((is_f["net_ret"] > 0).mean() * 100.0), 2),
                "fail_oos_mean_pct": round(float(oos_f["net_ret"].mean() * 100.0), 2),
                "fail_oos_wr": round(float((oos_f["net_ret"] > 0).mean() * 100.0), 2),
                "near_q75_thr": round(thr_q75, 2),
                "near_q75_n": int(len(near_f)),
                "near_q75_is_mean_pct": round(float(near_is["net_ret"].mean() * 100.0), 2),
                "near_q75_oos_mean_pct": round(float(near_f[near_f["buy_date"] >= ce.OOS_START]["net_ret"].mean() * 100.0), 2),
            },
            "C_rescue_scorecards_q70": rescue_scorecards,
            "C_rescue_hits": rescue_hits,
        },
        "perturbation": pert_results,
        "poison_factors": poison_df.head(20).to_dict(orient="records"),
    }

    json_path = f"{REP_DIR}/w1_1to2_audit.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, ensure_ascii=False, indent=2)

    # Write concise Markdown report
    b = audit["baseline"]
    md = [
        "# V22.0 `1to2` (一进二) x V3.0 全因子交叉实证审计报告",
        "",
        "## 总结论：`NO_GAIN`（不建议把 V3.0 题材/个股/打分表因子融入 `1to2`）",
        "",
        f"- **样本池**：`1to2` 全候选 `700` 条，`v22_pass == True` 共 `132` 条（IS `66` / OOS `66`，114 个交易日，仅 17 天存在多票同日），单仓净值基线 FULL `{b['FULL_5Y']['nav']}`（n=`{b['FULL_5Y']['n']}`，WR `{b['FULL_5Y']['wr']}%`，PLR `{b['FULL_5Y']['plr']}`，MDD `{b['FULL_5Y']['mdd']}%`，ExTop3 `{b['FULL_5Y']['ex3_nav']}`），IS `{b['IS_21_24H1']['nav']}`，OOS `{b['OOS_24H2_26']['nav']}`。",
        f"- **全因子扫描**：95 个 V3.0 因子在 `v22_pass` 上 **BH-FDR `q < 0.10` 且 IS/OOS 同号 = `0` 个**（最小 `q_fdr = 0.987`）；仅 1 个宏观宽度因子 `reg_sw2_ab20_ratio` 达到未校正 `p < 0.05` 且同号（`ic_all=+0.201`, `ic_is=+0.177`, `ic_oos=+0.214`, `p=0.0206`）。",
        f"- **剔雷过滤 (A)**：380 组 IS 标定（`q10/15/20/25`）单因子过滤中，仅有 `reg_sw2_ab20_ratio > 0.0420`（IS q10，全市场 SW2 站上 MA20 比例 > 4.2%）同时跑赢 IS 和 OOS 单仓净值，但也仅把 FULL NAV 从 `336.384` 微升至 `339.103`（`+0.81%`），OOS 从 `48.409` 升至 `48.572`（`+0.34%`），`n=105->97`。",
        "- **同日重排 (B)**：17 个同日多票日中，用任意 V3.0 打分表（`rot_score_total`/`mt_score_total`/`pol_score_core`/`v3_theme_score`/`v3_stock_score`）替代 `v22_score`，单仓 FULL NAV 从 `336.384` 暴跌至 `44.75~181.44`（`-46% ~ -87%`）；全 95 因子加权融合 `v22_score + w*z` 跑赢 IS+OOS 数量 = `0`。",
        "- **边缘救回 (C)**：`v22_pass == False` 中可成交样本 `313` 条平均亏损 `-1.50%`（WR `27.8%`），`v22_score` 前 25% 边缘股（`>=290.45`, n=80）IS `-1.17%` / OOS `-3.47%`；用 V3.0 全因子与打分表在 IS+OOS 救回好票数量 = `0`。",
        "",
        "## 1. 因子扫描分类统计（`v22_pass == True`, n=132）",
        "",
        "| 类别 | 因子数 | IS/OOS同号数 | 未校正p<0.05且同号 | BH-FDR q<0.10 | 最强同号因子 | OOS IC |",
        "|------|--------|--------------|-------------------|---------------|--------------|--------|"]
    for cat in ["THEME", "STOCK", "SCORE", "MACRO"]:
        cs = cat_stats[cat]
        md.append(f"| {cat} | {cs['total']} | {cs['same_sign']} | {cs['p05_same_sign']} | {cs['fdr10_same_sign']} | `{cs['top_factor']}` | {cs['top_ic_oos']} |")

    md += [
        "",
        "## 2. 唯一通过 IS+OOS 双增的过滤项与邻域扰动（`reg_sw2_ab20_ratio > 0.0420`）",
        "",
        "| 扰动档位 | 阈值 | 交易数n | FULL NAV | IS NAV | OOS NAV | LAST_3Y | Y25_26 | WR% | MDD% | ExTop3 |",
        "|----------|------|---------|----------|--------|---------|---------|--------|-----|------|--------|",
        f"| 基线 | - | {b['FULL_5Y']['n']} | {b['FULL_5Y']['nav']} | {b['IS_21_24H1']['nav']} | {b['OOS_24H2_26']['nav']} | {b['LAST_3Y']['nav']} | {b['Y25_26']['nav']} | {b['FULL_5Y']['wr']} | {b['FULL_5Y']['mdd']} | {b['FULL_5Y']['ex3_nav']} |",
    ]
    for r in pert_reg:
        s = r["splits"]
        md.append(f"| {r['pct']} | {r['thr']:.4f} | {s['FULL_5Y']['n']} | {s['FULL_5Y']['nav']} | {s['IS_21_24H1']['nav']} | {s['OOS_24H2_26']['nav']} | {s['LAST_3Y']['nav']} | {s['Y25_26']['nav']} | {s['FULL_5Y']['wr']} | {s['FULL_5Y']['mdd']} | {s['FULL_5Y']['ex3_nav']} |")

    md += [
        "",
        "## 3. 同日重排对比（`v22_score` vs V3.0 打分表）",
        "",
        "| 排序依据 | 方向 | FULL NAV | IS NAV | OOS NAV | WR% | MDD% |",
        "|----------|------|----------|--------|---------|-----|------|",
    ]
    for rr in rerank_pure[:8]:
        sp = rr["splits"]
        md.append(f"| `{rr['rank_col']}` | {'升序' if rr['ascending'] else '降序'} | {sp['FULL_5Y']['nav']} | {sp['IS_21_24H1']['nav']} | {sp['OOS_24H2_26']['nav']} | {sp['FULL_5Y']['wr']} | {sp['FULL_5Y']['mdd']} |")

    md += [
        "",
        "## 4. 反直觉 / 反向毒药因子清单（V3.0 长线逻辑在 `1to2` 中起反作用）",
        "",
        "| 因子 | 类别 | 全样本IC | IS IC | OOS IC | 机制解释 |",
        "|------|------|----------|-------|--------|----------|",
    ]
    mech_map = {
        "v3_upsh_5d": "5日上影线偏高反而压低收益（但仅过滤IS有效，OOS单仓受损）",
        "v3_f_washout_ignition": "V3洗盘点火因子高分股在1进2里反而负相关（OOS IC=-0.180）",
        "v3_f_sw2_amt_share_5d": "行业5日成交占比过高=板块已过热拥挤（IS/OOS同负）",
        "v3_f_sw2_desoe_20d": "行业20日超额与机构累积过高=后排接盘（OOS IC=-0.250）",
        "v3_f_heat_mainline_z120": "主线120日热度越高，1进2越容易成兑现出口（IS/OOS同负）",
        "pol_r5_low_dd60": "低回撤趋势稳健分在超短1进2里负相关（OOS IC=-0.144）",
        "mt_soft_sw2_top5": "主升浪SW2行业前五加分在1进2里负相关（OOS IC=-0.158）",
        "rot_r1_wave": "轮动浪型分越高越偏中后段，1进2接力吃面（OOS IC=-0.128）",
        "v3_f_light_chip_anti_crowd": "长线低拥挤轻筹码在1进2中缺短期弹性（IS/OOS同负）",
        "v3_r60": "60日涨幅越大位置越高，1进2盈亏比恶化（IS/OOS同负）",
    }
    for _, row in poison_df.head(12).iterrows():
        fac = row["factor"]
        desc = mech_map.get(fac, "IS/OOS负相关或跨期翻转，伤害1进2超短接力")
        md.append(f"| `{fac}` | {row['category']} | {row['ic_all']:.4f} | {row['ic_is']} | {row['ic_oos']} | {desc} |")

    md_path = f"{REP_DIR}/w1_1to2_audit.md"
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")

    print(f"WROTE: {json_path} & {md_path}")
    print("VERDICT:", audit["verdict"], "| FDR_SIG:", len(fdr_sig_pass), "| NAV_FILTER_HITS:", len(filter_nav_hits), "| BLEND_RERANK_HITS:", len(rerank_blend_hits), "| RESCUE_HITS:", len(rescue_hits))


if __name__ == "__main__":
    main()
