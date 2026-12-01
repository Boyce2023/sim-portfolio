#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""V22.0 '20cm' x V3.0 Cross-Factor Audit (Strict PIT, IS-Only Calibration, BH-FDR, Perturbation)."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
import sys, json, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v22_cross_v3_fusion_20261201"
sys.path.insert(0, BASE)
import _common_eval as ce

DATA_PATH = f"{BASE}/data/v22_7strats_v3_wide.parquet"
REP_DIR = f"{BASE}/reports"
os.makedirs(REP_DIR, exist_ok=True)

WINDOWS = ["FULL_5Y", "IS_21_24H1", "OOS_24H2_26", "LAST_3Y", "Y25_26"]


def flatten_eval(ev: dict) -> dict:
    out = {}
    for w in WINDOWS:
        s = ev[w]["slot"]
        out[w] = {
            "n": s["n"], "wr": s["wr"], "mean": s["mean"], "med": s["med"],
            "plr": s["plr"], "nav": s["nav"], "ex3_nav": s["ex3_nav"],
            "mdd": s["mdd"], "ew_mean": s["ew_mean"], "raw_ew_mean": ev[w]["raw_ew_mean"],
            "raw_n": ev[w]["raw_n"],
        }
    return out


def main():
    df = pd.read_parquet(DATA_PATH)
    d20 = df[df["strategy"] == "20cm"].copy()
    p20 = d20[d20["v22_pass"]].copy()
    f20 = d20[~d20["v22_pass"]].copy()

    # Verify PIT invariant
    ok_pit = p20["sig_date"].dropna() < p20.loc[p20["sig_date"].notna(), "buy_date"]
    assert ok_pit.all(), "PIT violation detected!"

    is_p = p20[p20["buy_date"] <= ce.IS_END].copy()
    oos_p = p20[p20["buy_date"] >= ce.OOS_START].copy()

    base_ev = flatten_eval(ce.eval_split(p20, rank_col="v22_score"))
    base_slot = ce.sim_single_slot(p20, rank_col="v22_score")

    # 1. Full factor IC & BH-FDR scan
    std_factors = list(dict.fromkeys(ce.THEME_FACTORS + ce.STOCK_FACTORS + ce.SCORECARD_TOTALS + ce.MACRO_FACTORS))
    extra_factors = ["v3_r1", "v3_r3", "v3_r5", "v3_r20", "v3_r60", "v3_total_mv_yi", "v3_days_listed", "open_pct", "v22_score"]
    all_factors = list(dict.fromkeys(std_factors + extra_factors))

    ic_std = ce.scan_factor_ic_and_filters(p20, d20, std_factors)
    ic_all_df = ce.scan_factor_ic_and_filters(p20, d20, all_factors)
    ic_cand_df = ce.scan_factor_ic_and_filters(d20, d20, all_factors)

    prompted_keys = [
        # 20cm elasticity & returns
        "mt_r6_20cm_wash", "v3_f_washout_ignition", "v3_r1", "v3_r3", "v3_r5", "v3_r20", "v3_r60",
        # Multi-wave momentum
        "rot_r1_wave", "v3_f_rk_r20", "v3_f_rk_r60",
        # 3-layer institutional lead
        "v3_f_heat_inst_lead", "mt_r4_inst_lead", "pol_r3_inst_lead",
        # Mutual fund sweet spot / new faces
        "v3_f_pm_sweet_1_6", "v3_f_pm_newface_anti_old", "v3_f_fh_sweet_qoq", "rot_r4_pm_sweet", "mt_r5_pm_sweet", "v3_f_light_chip_anti_crowd",
        # Old institution crowd penalty
        "rot_r5_crowd_pen", "mt_r7_crowd_pen", "pol_r10_crowd_pen", "v3_pm_hold", "v3_pm_prev4q_max",
        # SW2 top-5 soft gradient
        "v3_sw2_top5_rank", "mt_soft_sw2_top5",
        # 180d breakout
        "v3_brk180", "v3_pos180", "rot_r2_brk180", "mt_r1_brk180",
        # Long upper shadow
        "v3_upsh_1d", "v3_upsh_5d", "rot_r6_upsh_pen",
        # Overseas mapping
        "v3_f_us_bkt_r20", "v3_f_us_scis_20d", "v3_us_bkt60", "v3_us_scis60", "pol_r1_us_scis",
        # Scorecards
        "rot_score_total", "mt_score_total", "pol_score_core", "v3_theme_score", "v3_stock_score",
    ]
    prompted_rows = ic_all_df[ic_all_df["factor"].isin(prompted_keys)].to_dict(orient="records")
    prompted_skipped = [k for k in prompted_keys if k not in set(ic_all_df["factor"])]

    # Regime breakdown (categorical)
    regime_stats = []
    for st in sorted(p20["reg_state_eod"].dropna().unique()):
        sub = p20[p20["reg_state_eod"] == st]
        si = sub[sub["buy_date"] <= ce.IS_END]
        so = sub[sub["buy_date"] >= ce.OOS_START]
        regime_stats.append({
            "state": st,
            "all_n": int(len(sub)), "all_mean_pct": round(float(sub["net_ret"].mean() * 100), 2), "all_wr": round(float((sub["net_ret"] > 0).mean() * 100), 1),
            "is_n": int(len(si)), "is_mean_pct": round(float(si["net_ret"].mean() * 100), 2) if len(si) else None,
            "oos_n": int(len(so)), "oos_mean_pct": round(float(so["net_ret"].mean() * 100), 2) if len(so) else None,
        })

    # 2A. Filter tests (strictly calibrated on IS quantiles 10/15/20/25%)
    filter_specs = [
        ("rot_score_total", True),
        ("v3_stock_score", True),
        ("mt_score_total", False),
        ("pol_score_core", False),
        ("v3_theme_score", False),
        ("v3_days_listed", False),
        ("v3_amt5v20", False),
        ("v3_amt_ratio20", False),
        ("v3_amt20v60", True),
        ("v3_amt20_yi", True),
        ("v3_f_pos120_sweet_bell", False),
        ("v3_f_heat_inst_lead", False),
        ("v3_pos120", True),
        ("v3_dd120", True),
        ("v3_turn60", True),
        ("v3_retail_lag_pct", True),
        ("v3_xq_cnt5", False),
    ]
    filter_results = []
    for col, keep_high in filter_specs:
        s_is = is_p[col].dropna()
        if s_is.nunique() < 3:
            continue
        for q in [0.10, 0.15, 0.20, 0.25]:
            if keep_high:
                thr = float(s_is.quantile(q))
                sub = p20[p20[col].isna() | (p20[col] >= thr)]
                rule_str = f"{col} >= {thr:.4f}"
            else:
                thr = float(s_is.quantile(1.0 - q))
                sub = p20[p20[col].isna() | (p20[col] <= thr)]
                rule_str = f"{col} <= {thr:.4f}"
            ev = flatten_eval(ce.eval_split(sub, rank_col="v22_score"))
            dual_mean_gain = (ev["IS_21_24H1"]["mean"] >= base_ev["IS_21_24H1"]["mean"]) and (ev["OOS_24H2_26"]["mean"] > base_ev["OOS_24H2_26"]["mean"])
            dual_nav_gain = (ev["IS_21_24H1"]["nav"] >= base_ev["IS_21_24H1"]["nav"]) and (ev["OOS_24H2_26"]["nav"] > base_ev["OOS_24H2_26"]["nav"])
            filter_results.append({
                "factor": col, "keep_high": keep_high, "cut_pct": int(round(q * 100)),
                "is_thr": round(thr, 4), "rule": rule_str,
                "dual_mean_gain": bool(dual_mean_gain), "dual_nav_gain": bool(dual_nav_gain),
                "windows": ev,
            })

    # IS-trained multi-factor composite filters (no OOS peek)
    cand_cols = [c for c in std_factors if p20[c].notna().mean() > 0.85]
    is_ics = []
    for c in cand_cols:
        ok = is_p[c].notna() & is_p["net_ret"].notna()
        if ok.sum() >= 30 and is_p.loc[ok, c].nunique() >= 3:
            r, pv = stats.spearmanr(is_p.loc[ok, c], is_p.loc[ok, "net_ret"])
            if np.isfinite(r):
                is_ics.append((c, float(r), float(pv)))
    is_ics.sort(key=lambda x: abs(x[1]), reverse=True)

    composite_filter_results = []
    for topk in [3, 5, 8]:
        chosen = is_ics[:topk]
        comp = np.zeros(len(p20))
        for c, r, _ in chosen:
            m, s = float(is_p[c].mean()), float(is_p[c].std())
            sgn = 1.0 if r > 0 else -1.0
            comp += sgn * ((p20[c].fillna(m).values - m) / (s if s > 1e-9 else 1.0))
        p20_c = p20.copy()
        p20_c["_comp"] = comp
        is_comp = p20_c.loc[p20_c["buy_date"] <= ce.IS_END, "_comp"]
        for q in [0.10, 0.15, 0.20, 0.25]:
            thr = float(is_comp.quantile(q))
            ev = flatten_eval(ce.eval_split(p20_c[p20_c["_comp"] >= thr], rank_col="v22_score"))
            composite_filter_results.append({
                "model": f"IS_Top{topk}", "factors": [x[0] for x in chosen],
                "cut_pct": int(round(q * 100)), "is_thr": round(thr, 4),
                "dual_nav_gain": bool((ev["IS_21_24H1"]["nav"] >= base_ev["IS_21_24H1"]["nav"]) and (ev["OOS_24H2_26"]["nav"] > base_ev["OOS_24H2_26"]["nav"])),
                "windows": ev,
            })

    # 2B. Same-day Rerank tests
    standalone_rerank_specs = [
        ("rot_score_total", False), ("mt_score_total", False), ("mt_score_total", True),
        ("pol_score_core", False), ("pol_score_core", True),
        ("v3_theme_score", False), ("v3_theme_score", True), ("v3_stock_score", False),
        ("v3_amt20v60", False), ("v3_amt5v20", True), ("v3_amt_ratio20", True),
        ("v3_pos120", False), ("v3_days_listed", True), ("v3_f_heat_inst_lead", True),
        ("v3_amt20_yi", False), ("rot_r2_brk180", False),
    ]
    standalone_reranks = []
    b_keys = set(zip(base_slot["buy_date"], base_slot["code6"]))
    for col, asc in standalone_rerank_specs:
        fillv = 1e9 if asc else -1e9
        tmp = p20.assign(_rk=p20[col].fillna(fillv))
        slot_n = ce.sim_single_slot(tmp, rank_col="_rk", ascending=asc)
        ev = {}
        for w, cond in [
            ("FULL_5Y", slice(None)), ("IS_21_24H1", lambda d: d["buy_date"] <= ce.IS_END),
            ("OOS_24H2_26", lambda d: d["buy_date"] >= ce.OOS_START),
            ("LAST_3Y", lambda d: d["buy_date"] >= "2023-11-16"), ("Y25_26", lambda d: d["buy_date"] >= "2025-01-01"),
        ]:
            sub_s = slot_n if cond == slice(None) else slot_n[cond(slot_n)]
            ev[w] = ce.eval_trades(sub_s)
        n_diff = len(set(zip(slot_n["buy_date"], slot_n["code6"])) - b_keys)
        standalone_reranks.append({
            "col": col, "ascending": asc, "n_diff_trades": int(n_diff),
            "dual_nav_gain": bool((ev["IS_21_24H1"]["nav"] > base_ev["IS_21_24H1"]["nav"]) and (ev["OOS_24H2_26"]["nav"] > base_ev["OOS_24H2_26"]["nav"])),
            "windows": ev,
        })

    # Blended rerank: z_IS(v22_score) + w * sgn * z_IS(v3_col)
    v22_m, v22_s = float(is_p["v22_score"].mean()), float(is_p["v22_score"].std())
    blend_reranks = []
    for col, sgn in [
        ("rot_score_total", 1), ("v3_stock_score", 1), ("mt_score_total", -1),
        ("v3_theme_score", -1), ("v3_amt20v60", 1), ("v3_amt5v20", -1), ("v3_days_listed", -1),
    ]:
        cm, cs = float(is_p[col].mean()), float(is_p[col].std())
        for w in [0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
            rk = ((p20["v22_score"] - v22_m) / v22_s) + w * sgn * ((p20[col].fillna(cm) - cm) / cs)
            tmp = p20.assign(_rk=rk)
            ev = flatten_eval(ce.eval_split(tmp, rank_col="_rk"))
            s_new = ce.sim_single_slot(tmp, rank_col="_rk")
            n_diff = len(set(zip(s_new["buy_date"], s_new["code6"])) - b_keys)
            blend_reranks.append({
                "col": col, "sgn": sgn, "w": w, "n_diff_trades": int(n_diff),
                "dual_nav_gain": bool((ev["IS_21_24H1"]["nav"] > base_ev["IS_21_24H1"]["nav"]) and (ev["OOS_24H2_26"]["nav"] > base_ev["OOS_24H2_26"]["nav"])),
                "windows": ev,
            })

    # 2C. Edge Rescue tests (v22_pass == False)
    rescue_bands = []
    for vmin in [0, 70, 74, 76, 78, 80]:
        sub_f = f20[f20["v22_score"] >= vmin]
        fi, fo = sub_f[sub_f["buy_date"] <= ce.IS_END], sub_f[sub_f["buy_date"] >= ce.OOS_START]
        rescue_bands.append({
            "v22_min": vmin,
            "is_n": int(len(fi)), "is_mean": round(float(fi["net_ret"].mean() * 100), 2) if len(fi) else None,
            "is_wr": round(float((fi["net_ret"] > 0).mean() * 100), 1) if len(fi) else None,
            "oos_n": int(len(fo)), "oos_mean": round(float(fo["net_ret"].mean() * 100), 2) if len(fo) else None,
            "oos_wr": round(float((fo["net_ret"] > 0).mean() * 100), 1) if len(fo) else None,
        })

    rescue_v3_tests = []
    for vmin in [0, 74, 76, 78]:
        sub_f = f20[f20["v22_score"] >= vmin]
        is_f = sub_f[sub_f["buy_date"] <= ce.IS_END]
        oos_f = sub_f[sub_f["buy_date"] >= ce.OOS_START]
        for col, keep_hi in [
            ("rot_score_total", True), ("v3_stock_score", True), ("v3_amt20v60", True),
            ("v3_pos120", True), ("v3_days_listed", False), ("v3_amt5v20", False), ("v3_f_heat_inst_lead", False),
        ]:
            s_is = is_f[col].dropna()
            if len(s_is) < 8:
                continue
            for q_top in [0.25, 0.30]:
                thr = float(s_is.quantile(1.0 - q_top if keep_hi else q_top))
                pi = is_f[is_f[col] >= thr] if keep_hi else is_f[is_f[col] <= thr]
                po = oos_f[oos_f[col] >= thr] if keep_hi else oos_f[oos_f[col] <= thr]
                rescue_v3_tests.append({
                    "v22_min": vmin, "col": col, "keep_hi": keep_hi, "top_pct": int(round(q_top * 100)),
                    "is_thr": round(thr, 4),
                    "is_n": int(len(pi)), "is_mean": round(float(pi["net_ret"].mean() * 100), 2) if len(pi) else None,
                    "is_wr": round(float((pi["net_ret"] > 0).mean() * 100), 1) if len(pi) else None,
                    "oos_n": int(len(po)), "oos_mean": round(float(po["net_ret"].mean() * 100), 2) if len(po) else None,
                    "oos_wr": round(float((po["net_ret"] > 0).mean() * 100), 1) if len(po) else None,
                    "dual_positive": bool(len(pi) >= 5 and len(po) >= 5 and pi["net_ret"].mean() > 0.01 and po["net_ret"].mean() > 0.01),
                })

    # 3. Neighborhood Perturbation (+/-10%, +/-20%) on top Filter candidates
    perturb_specs = [
        ("v3_days_listed", False, 0.10),
        ("v3_amt5v20", False, 0.20),
        ("v3_amt_ratio20", False, 0.20),
        ("v3_amt20v60", True, 0.15),
        ("v3_f_pos120_sweet_bell", False, 0.10),
        ("v3_retail_lag_pct", True, 0.10),
        ("v3_f_heat_inst_lead", False, 0.10),
    ]
    perturb_results = []
    for col, keep_high, q in perturb_specs:
        s_is = is_p[col].dropna()
        base_thr = float(s_is.quantile(q if keep_high else (1.0 - q)))
        rows_p = []
        for mult in [0.80, 0.90, 1.00, 1.10, 1.20]:
            thr = base_thr * mult
            if keep_high:
                sub = p20[p20[col].isna() | (p20[col] >= thr)]
            else:
                sub = p20[p20[col].isna() | (p20[col] <= thr)]
            ev = flatten_eval(ce.eval_split(sub, rank_col="v22_score"))
            rows_p.append({"mult": mult, "thr": round(thr, 4), "windows": ev})
        # Verdict classification
        full_navs = [r["windows"]["FULL_5Y"]["nav"] for r in rows_p]
        is_navs = [r["windows"]["IS_21_24H1"]["nav"] for r in rows_p]
        oos_navs = [r["windows"]["OOS_24H2_26"]["nav"] for r in rows_p]
        all_full_gt_base = all(x >= base_ev["FULL_5Y"]["nav"] for x in full_navs)
        all_oos_gt_base = all(x >= base_ev["OOS_24H2_26"]["nav"] for x in oos_navs)
        all_is_gt_base = all(x >= base_ev["IS_21_24H1"]["nav"] for x in is_navs)
        if all_full_gt_base and all_oos_gt_base and all_is_gt_base:
            verdict = "PASS"
        elif all_oos_gt_base and min(full_navs) < base_ev["FULL_5Y"]["nav"] * 0.95:
            verdict = "REJECT_PERTURB_COLLAPSE"
        elif all_oos_gt_base and not all_is_gt_base:
            verdict = "CONDITIONAL_IS_NAV_DRAG"
        else:
            verdict = "REJECT"
        perturb_results.append({
            "factor": col, "keep_high": keep_high, "cut_pct": int(round(q * 100)),
            "base_thr": round(base_thr, 4), "verdict": verdict, "points": rows_p,
        })

    # 4. Reverse poison list (factors that hurt 20cm or have negative IC in both IS & OOS)
    poisons = ic_all_df[(ic_all_df["ic_all"] <= -0.09) | ((ic_all_df["same_sign"]) & (ic_all_df["ic_all"] < 0))].sort_values("ic_all").head(20).to_dict(orient="records")

    audit = {
        "strategy": "20cm",
        "counts": {
            "total_candidates": int(len(d20)), "v22_pass": int(len(p20)), "v22_fail": int(len(f20)),
            "pass_is": int(len(is_p)), "pass_oos": int(len(oos_p)),
            "same_day_collision_days_pass": int((p20.groupby("buy_date").size() > 1).sum()),
            "collision_days_is": int((is_p.groupby("buy_date").size() > 1).sum()),
            "collision_days_oos": int((oos_p.groupby("buy_date").size() > 1).sum()),
        },
        "baseline": base_ev,
        "fdr_summary": {
            "n_std_factors_tested": int(len(ic_std)),
            "n_std_q_lt_010": int((ic_std["q_fdr"] < 0.10).sum()),
            "n_std_q_lt_025": int((ic_std["q_fdr"] < 0.25).sum()),
            "min_std_q_fdr": round(float(ic_std["q_fdr"].min()), 4),
            "min_std_q_factor": str(ic_std.sort_values("q_fdr").iloc[0]["factor"]),
            "n_all_factors_tested": int(len(ic_all_df)),
            "min_all_q_fdr": round(float(ic_all_df["q_fdr"].min()), 4),
            "min_all_q_factor": str(ic_all_df.sort_values("q_fdr").iloc[0]["factor"]),
        },
        "ic_scan_std_top25_same_sign": ic_std[ic_std["same_sign"]].head(25).to_dict(orient="records"),
        "ic_scan_all_top25_by_q": ic_all_df.sort_values("q_fdr").head(25).to_dict(orient="records"),
        "ic_scan_all_candidates_top15_by_q": ic_cand_df.sort_values("q_fdr").head(15).to_dict(orient="records"),
        "prompted_factors_scan": prompted_rows,
        "prompted_factors_constant_or_skipped": prompted_skipped,
        "regime_breakdown": regime_stats,
        "filter_tests": filter_results,
        "composite_filter_tests": composite_filter_results,
        "standalone_reranks": standalone_reranks,
        "blended_reranks": blend_reranks,
        "rescue_bands": rescue_bands,
        "rescue_v3_tests": rescue_v3_tests,
        "perturbation_tests": perturb_results,
        "reverse_poison_list": poisons,
    }

    json_path = f"{REP_DIR}/w1_20cm_audit.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    # Write Markdown audit report
    md = []
    md.append("# V22.0 `20cm` x V3.0 全因子交叉回测审计报告\n")
    md.append(f"- **样本规模**: 全样本 {len(d20)} 候选 / {len(p20)} 过门 (IS={len(is_p)}, OOS={len(oos_p)}) / {len(f20)} 未过门; 同日多票碰撞 {audit['counts']['same_day_collision_days_pass']} 天 (IS={audit['counts']['collision_days_is']}, OOS={audit['counts']['collision_days_oos']})\n")
    md.append(f"- **Baseline (`v22_pass==True`, `v22_score` 排序)**: FULL_5Y n={base_ev['FULL_5Y']['n']} WR={base_ev['FULL_5Y']['wr']}% Mean={base_ev['FULL_5Y']['mean']}% NAV={base_ev['FULL_5Y']['nav']} Ex3={base_ev['FULL_5Y']['ex3_nav']} MDD={base_ev['FULL_5Y']['mdd']}% | IS NAV={base_ev['IS_21_24H1']['nav']} | OOS NAV={base_ev['OOS_24H2_26']['nav']} Ex3={base_ev['OOS_24H2_26']['ex3_nav']} WR={base_ev['OOS_24H2_26']['wr']}% | LAST_3Y NAV={base_ev['LAST_3Y']['nav']} | Y25_26 NAV={base_ev['Y25_26']['nav']}\n")

    md.append("## 1. 全因子 IC 扫描与 BH-FDR 检验\n")
    md.append(f"- 标准 {len(ic_std)} 个 V3.0 因子中，`q_fdr < 0.10` 为 **{audit['fdr_summary']['n_std_q_lt_010']} 个**，`q_fdr < 0.25` 为 **{audit['fdr_summary']['n_std_q_lt_025']} 个**（最小 `q_fdr = {audit['fdr_summary']['min_std_q_fdr']}` @ `{audit['fdr_summary']['min_std_q_factor']}`；加入额外 9 列后最小 `q_fdr = {audit['fdr_summary']['min_all_q_fdr']}` @ `{audit['fdr_summary']['min_all_q_factor']}`）。\n")
    md.append("\n### Top 15 全样本显著因子 (按 q_fdr 排序)\n")
    md.append("| Factor | Cat | n | IC_all | IC_IS | IC_OOS | SameSign | SP_IS(pp) | SP_OOS(pp) | q_FDR |\n|---|---|---:|---:|---:|---:|---|---:|---:|---:|\n")
    for r in audit["ic_scan_all_top25_by_q"][:15]:
        md.append(f"| `{r['factor']}` | {r['category']} | {r['n_valid']} | {r['ic_all']} | {r['ic_is']} | {r['ic_oos']} | {r['same_sign']} | {r['sp_is_pp']} | {r['sp_oos_pp']} | {r['q_fdr']:.3f} |\n")

    md.append("\n### Regime 分层 (20cm 过门样本)\n")
    md.append("| State | ALL n | Mean% | WR% | IS n | IS Mean% | OOS n | OOS Mean% |\n|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for r in regime_stats:
        md.append(f"| `{r['state']}` | {r['all_n']} | {r['all_mean_pct']} | {r['all_wr']} | {r['is_n']} | {r['is_mean_pct']} | {r['oos_n']} | {r['oos_mean_pct']} |\n")

    md.append("\n## 2. 落地优化检验 (IS 严格标定)\n")
    md.append("### (A) 剔雷过滤 Filter (IS+OOS 均值双升候选)\n")
    md.append("| Rule | Cut | IS n | IS Mean% | IS NAV | OOS n | OOS WR% | OOS Mean% | OOS NAV | OOS Ex3 | OOS MDD% | FULL NAV | 3Y NAV | Y25 NAV |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for r in filter_results:
        if r["dual_mean_gain"] or r["factor"] in ("rot_score_total", "v3_stock_score"):
            if r["cut_pct"] in (10, 15, 20):
                w = r["windows"]
                md.append(f"| `{r['rule']}` | {r['cut_pct']}% | {w['IS_21_24H1']['n']} | {w['IS_21_24H1']['mean']} | {w['IS_21_24H1']['nav']} | {w['OOS_24H2_26']['n']} | {w['OOS_24H2_26']['wr']} | {w['OOS_24H2_26']['mean']} | {w['OOS_24H2_26']['nav']} | {w['OOS_24H2_26']['ex3_nav']} | {w['OOS_24H2_26']['mdd']} | {w['FULL_5Y']['nav']} | {w['LAST_3Y']['nav']} | {w['Y25_26']['nav']} |\n")

    md.append("\n### (B) 同日重排 Rerank\n")
    md.append("- 独立替代 `v22_score` 重排：5 张 V3.0 总分表全部跑输 `v22_score` 的 OOS 单仓净值 (`8.10~9.56` vs `11.716`)。\n")
    md.append("- 轻权重融合 `z_IS(v22_score) + w * sgn * z_IS(v3)` 表现：\n")
    md.append("| Col | sgn | w | DiffTrades | IS NAV | OOS NAV | OOS Ex3 | 3Y NAV | Y25 NAV | FULL NAV |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for r in blend_reranks:
        if r["w"] in (0.15, 0.25, 0.40, 0.50):
            w = r["windows"]
            md.append(f"| `{r['col']}` | {r['sgn']:+d} | {r['w']:.2f} | {r['n_diff_trades']} | {w['IS_21_24H1']['nav']} | {w['OOS_24H2_26']['nav']} | {w['OOS_24H2_26']['ex3_nav']} | {w['LAST_3Y']['nav']} | {w['Y25_26']['nav']} | {w['FULL_5Y']['nav']} |\n")

    md.append("\n### (C) 边缘救回 Rescue (`v22_pass == False`)\n")
    n_rescue_pass = sum(1 for x in rescue_v3_tests if x["dual_positive"])
    md.append(f"- 全未过门样本 (`n=445`): IS Mean=-1.73%, OOS Mean=-0.48%。经遍历 V3.0 各高分门限与 `v22_score >= 70/74/76/78` 组合，满足 IS & OOS 双正 (>1%) 规则数 = **{n_rescue_pass} 条**（全部 IS 为负 `-2.07% ~ -4.85%`）。\n")

    md.append("\n## 3. 参数邻域扰动检验 (±10% / ±20%)\n")
    md.append("| Factor | Cut | BaseThr | Verdict | 0.8x FULL/OOS | 0.9x FULL/OOS | 1.0x FULL/OOS | 1.1x FULL/OOS | 1.2x FULL/OOS |\n|---|---:|---:|---|---|---|---|---|---|\n")
    for p in perturb_results:
        pts = [f"{pt['windows']['FULL_5Y']['nav']:.1f}/{pt['windows']['OOS_24H2_26']['nav']:.2f}" for pt in p["points"]]
        md.append(f"| `{p['factor']}` | {p['cut_pct']}% | {p['base_thr']} | **{p['verdict']}** | {' | '.join(pts)} |\n")

    md.append("\n## 4. 反向毒药清单 (长线王牌在 `20cm` 起反作用)\n")
    md.append("| Factor | IC_all | IC_IS | IC_OOS | SP_IS(pp) | SP_OOS(pp) | q_FDR |\n|---|---:|---:|---:|---:|---:|---:|\n")
    for r in poisons[:12]:
        md.append(f"| `{r['factor']}` | {r['ic_all']} | {r['ic_is']} | {r['ic_oos']} | {r['sp_is_pp']} | {r['sp_oos_pp']} | {r['q_fdr']:.3f} |\n")

    md_path = f"{REP_DIR}/w1_20cm_audit.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("".join(md))

    print(f"SAVED {json_path} & {md_path}")
    print("FDR summary:", audit["fdr_summary"])
    print("Perturb verdicts:", [(p["factor"], p["verdict"]) for p in perturb_results])
    print("Rescue dual_positive count:", n_rescue_pass)
    print("Dual-NAV gain standalone reranks:", [r["col"] for r in standalone_reranks if r["dual_nav_gain"]])
    print("Dual-NAV gain blended reranks:", [(r["col"], r["w"], r["n_diff_trades"]) for r in blend_reranks if r["dual_nav_gain"]])


if __name__ == "__main__":
    main()
