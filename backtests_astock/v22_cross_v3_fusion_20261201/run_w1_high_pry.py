#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Wave 1 Audit for V22.0 'high' & 'pry' x V3.0 Full Factor Matrix (strict PIT, D15, BH-FDR, IS-only calibration)."""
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
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

BASE_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v22_cross_v3_fusion_20261201"
DATA_PATH = f"{BASE_DIR}/data/v22_7strats_v3_wide.parquet"
REP_DIR = f"{BASE_DIR}/reports"
os.makedirs(REP_DIR, exist_ok=True)
sys.path.insert(0, BASE_DIR)
import _common_eval as ce

WINDOWS = ["FULL_5Y", "IS_21_24H1", "OOS_24H2_26", "LAST_3Y", "Y25_26"]
STD_FACTORS = list(dict.fromkeys(ce.THEME_FACTORS + ce.STOCK_FACTORS + ce.SCORECARD_TOTALS + ce.MACRO_FACTORS))
EXTRA_FACTORS = ["v3_r1", "v3_r3", "v3_r5", "v3_r20", "v3_r60", "v3_total_mv_yi", "v3_days_listed", "open_pct", "v22_score"]
ALL_FACTORS = list(dict.fromkeys(STD_FACTORS + EXTRA_FACTORS))

POLICY_FOCUS_FACTORS = [
    "pol_r1_us_scis", "pol_r2_light_dd", "pol_r3_inst_lead", "pol_r5_low_dd60", "pol_r10_crowd_pen", "pol_score_core",
    "v3_dd60", "v3_dd120", "v3_mr40", "v3_f_us_scis_20d", "v3_us_scis60", "v3_f_us_bkt_r20",
    "v3_f_heat_inst_lead", "v3_f_light_chip_anti_crowd", "v3_f_washout_ignition", "v3_f_clean_lockup",
]


def fmt_split(sp: dict) -> dict:
    """Flatten ce.eval_split output cleanly across all 5 windows."""
    out = {}
    for w in WINDOWS:
        s = sp[w]["slot"]
        out[w] = {
            "n": s["n"], "wr": s["wr"], "mean": s["mean"], "med": s["med"],
            "plr": s["plr"], "nav": s["nav"], "ex3_nav": s["ex3_nav"],
            "mdd": s["mdd"], "ew_mean": s["ew_mean"],
            "raw_ew_mean": sp[w]["raw_ew_mean"], "raw_n": sp[w]["raw_n"],
        }
    return out


def eval_slots_only(slot_df: pd.DataFrame, raw_df: pd.DataFrame) -> dict:
    """Evaluate a pre-computed slot DataFrame + raw_df across all 5 windows."""
    out = {}
    for w, cond in [
        ("FULL_5Y", slice(None)),
        ("IS_21_24H1", lambda d: d["buy_date"] <= ce.IS_END),
        ("OOS_24H2_26", lambda d: d["buy_date"] >= ce.OOS_START),
        ("LAST_3Y", lambda d: d["buy_date"] >= "2023-11-16"),
        ("Y25_26", lambda d: d["buy_date"] >= "2025-01-01"),
    ]:
        sub_s = slot_df if cond == slice(None) else slot_df[cond(slot_df)]
        sub_r = raw_df if cond == slice(None) else raw_df[cond(raw_df)]
        s = ce.eval_trades(sub_s)
        raw_ew = round(float(sub_r.groupby("buy_date")["net_ret"].mean().mean() * 100.0), 2) if len(sub_r) else 0.0
        out[w] = {
            "n": s["n"], "wr": s["wr"], "mean": s["mean"], "med": s["med"],
            "plr": s["plr"], "nav": s["nav"], "ex3_nav": s["ex3_nav"],
            "mdd": s["mdd"], "ew_mean": s["ew_mean"],
            "raw_ew_mean": raw_ew, "raw_n": int(len(sub_r)),
        }
    return out


def cat_breakdown(scan_df: pd.DataFrame) -> dict:
    """Summarize scan results by factor category."""
    cat_stats = {}
    for cat in ["THEME", "STOCK", "SCORE", "MACRO"]:
        sub_c = scan_df[scan_df["category"] == cat]
        ss_c = sub_c[sub_c["same_sign"]]
        cat_stats[cat] = {
            "total": int(len(sub_c)),
            "same_sign": int(len(ss_c)),
            "p05_same_sign": int(((sub_c["p_all"] < 0.05) & sub_c["same_sign"]).sum()),
            "fdr10_same_sign": int(((sub_c["q_fdr"] < 0.10) & sub_c["same_sign"]).sum()),
            "top_factor": str(ss_c.iloc[0]["factor"]) if len(ss_c) else None,
            "top_ic_is": float(ss_c.iloc[0]["ic_is"]) if len(ss_c) else None,
            "top_ic_oos": float(ss_c.iloc[0]["ic_oos"]) if len(ss_c) else None,
        }
    return cat_stats


def eval_multiday_topk(df_pass: pd.DataFrame, col: str, asc: bool, k: int = 1) -> dict:
    """Evaluate daily Top-K equal-weight selection across all multi-stock days and all days."""
    d = df_pass.dropna(subset=["net_ret", "buy_date"]).copy()
    fillv = 1e9 if asc else -1e9
    d["_rk"] = pd.to_numeric(d[col], errors="coerce").fillna(fillv)
    d = d.sort_values(["buy_date", "_rk", "code6"], ascending=[True, asc, True])

    day_sizes = d.groupby("buy_date").size()
    multi_days = set(day_sizes[day_sizes > 1].index)
    dm = d[d["buy_date"].isin(multi_days)]

    top_all = d.groupby("buy_date").head(k)
    top_multi = dm.groupby("buy_date").head(k)

    def _day_stats(sub_df):
        if sub_df.empty:
            return {"days": 0, "n": 0, "ew_mean": 0.0, "wr": 0.0, "nav_ew": 1.0}
        day_r = sub_df.groupby("buy_date")["net_ret"].mean()
        nav_ew = float(np.prod(1.0 + day_r.values))
        return {
            "days": int(len(day_r)), "n": int(len(sub_df)),
            "ew_mean": round(float(day_r.mean() * 100.0), 2),
            "wr": round(float((day_r > 0).mean() * 100.0), 1),
            "nav_ew": round(nav_ew, 3),
        }

    return {
        "all_days": _day_stats(top_all),
        "all_is": _day_stats(top_all[top_all["buy_date"] <= ce.IS_END]),
        "all_oos": _day_stats(top_all[top_all["buy_date"] >= ce.OOS_START]),
        "multi_is": _day_stats(top_multi[top_multi["buy_date"] <= ce.IS_END]),
        "multi_oos": _day_stats(top_multi[top_multi["buy_date"] >= ce.OOS_START]),
    }


def run_filter_scan(p: pd.DataFrame, base_ev: dict, min_is: int, min_oos: int) -> tuple[list, list]:
    """Run strict IS-only tail-drop filter scan across 10/15/20/25% quantiles."""
    is_p = p[p["buy_date"] <= ce.IS_END]
    slot_hits, ew_hits = [], []
    for col in STD_FACTORS:
        vals_is = pd.to_numeric(is_p[col], errors="coerce").dropna()
        if len(vals_is) < 12 or vals_is.nunique() < 2:
            continue
        ic_is = stats.spearmanr(is_p.loc[vals_is.index, col], is_p.loc[vals_is.index, "net_ret"])[0]
        if not np.isfinite(ic_is) or abs(ic_is) < 1e-9:
            continue
        direction = 1 if ic_is > 0 else -1
        for q in [0.10, 0.15, 0.20, 0.25]:
            if direction == 1:
                thr = float(vals_is.quantile(q))
                kept = p[p[col] > thr]
                rule = f"{col} > {thr:.4f} (IS q{int(q*100)})"
            else:
                thr = float(vals_is.quantile(1.0 - q))
                kept = p[p[col] < thr]
                rule = f"{col} < {thr:.4f} (IS q{int((1-q)*100)})"
            n_is = int((kept["buy_date"] <= ce.IS_END).sum())
            n_oos = int((kept["buy_date"] >= ce.OOS_START).sum())
            if n_is < min_is or n_oos < min_oos:
                continue
            ev = fmt_split(ce.eval_split(kept, rank_col="v22_score"))
            is_slot_beat = ev["IS_21_24H1"]["nav"] > base_ev["IS_21_24H1"]["nav"]
            oos_slot_beat = ev["OOS_24H2_26"]["nav"] > base_ev["OOS_24H2_26"]["nav"]
            is_ew_beat = ev["IS_21_24H1"]["raw_ew_mean"] > base_ev["IS_21_24H1"]["raw_ew_mean"]
            oos_ew_beat = ev["OOS_24H2_26"]["raw_ew_mean"] > base_ev["OOS_24H2_26"]["raw_ew_mean"]
            rec = {
                "factor": col, "q_drop": q, "direction": direction, "threshold": round(thr, 6),
                "rule": rule, "ic_is": round(float(ic_is), 4), "windows": ev,
                "dual_slot_nav_beat": bool(is_slot_beat and oos_slot_beat),
                "dual_raw_ew_beat": bool(is_ew_beat and oos_ew_beat),
            }
            if is_slot_beat and oos_slot_beat:
                slot_hits.append(rec)
            if is_ew_beat and oos_ew_beat:
                ew_hits.append(rec)
    slot_hits.sort(key=lambda r: -r["windows"]["FULL_5Y"]["nav"])
    ew_hits.sort(key=lambda r: -(r["windows"]["OOS_24H2_26"]["raw_ew_mean"] + r["windows"]["IS_21_24H1"]["raw_ew_mean"]))
    return slot_hits, ew_hits


def run_perturbation_filter(p: pd.DataFrame, base_ev: dict, col: str, direction: int, base_thr: float, q_drop: float) -> dict:
    """Perturb threshold by +/-10% and +/-20% (handling negative thresholds properly via |thr|)."""
    pts = []
    for pct in [-0.20, -0.10, 0.0, 0.10, 0.20]:
        thr = base_thr + pct * abs(base_thr) if abs(base_thr) > 1e-9 else pct * 0.01
        kept = p[p[col] > thr] if direction == 1 else p[p[col] < thr]
        ev = fmt_split(ce.eval_split(kept, rank_col="v22_score"))
        pts.append({"pct": f"{pct:+.0%}", "thr": round(float(thr), 5), "windows": ev})
    full_navs = [x["windows"]["FULL_5Y"]["nav"] for x in pts]
    is_navs = [x["windows"]["IS_21_24H1"]["nav"] for x in pts]
    oos_navs = [x["windows"]["OOS_24H2_26"]["nav"] for x in pts]
    is_ews = [x["windows"]["IS_21_24H1"]["raw_ew_mean"] for x in pts]
    oos_ews = [x["windows"]["OOS_24H2_26"]["raw_ew_mean"] for x in pts]
    slot_pass = (
        all(v > base_ev["IS_21_24H1"]["nav"] for v in is_navs)
        and all(v > base_ev["OOS_24H2_26"]["nav"] for v in oos_navs)
        and all(v > base_ev["FULL_5Y"]["nav"] for v in full_navs)
    )
    ew_pass = (
        all(v > base_ev["IS_21_24H1"]["raw_ew_mean"] for v in is_ews)
        and all(v > base_ev["OOS_24H2_26"]["raw_ew_mean"] for v in oos_ews)
    )
    return {
        "factor": col, "direction": direction, "q_drop": q_drop, "base_thr": round(float(base_thr), 5),
        "slot_all_5_beat": bool(slot_pass), "raw_ew_all_5_beat": bool(ew_pass),
        "points": pts,
    }


def run_rescue_scan(p: pd.DataFrame, f_val: pd.DataFrame, base_ev: dict, min_rescue_is: int, min_rescue_oos: int) -> dict:
    """Test whether unpassed candidates can be rescued with IS-only calibrated thresholds, plus +/-20% perturbation."""
    is_f = f_val[f_val["buy_date"] <= ce.IS_END]
    oos_f = f_val[f_val["buy_date"] >= ce.OOS_START]
    summary = {
        "fail_total": int(len(f_val)),
        "fail_is_n": int(len(is_f)),
        "fail_is_mean_pct": round(float(is_f["net_ret"].mean() * 100.0), 2) if len(is_f) else None,
        "fail_is_wr": round(float((is_f["net_ret"] > 0).mean() * 100.0), 1) if len(is_f) else None,
        "fail_oos_n": int(len(oos_f)),
        "fail_oos_mean_pct": round(float(oos_f["net_ret"].mean() * 100.0), 2) if len(oos_f) else None,
        "fail_oos_wr": round(float((oos_f["net_ret"] > 0).mean() * 100.0), 1) if len(oos_f) else None,
    }
    if len(is_f) < 5:
        bands = [("all_fail", f_val)]
    else:
        q50 = float(is_f["v22_score"].quantile(0.50))
        q75 = float(is_f["v22_score"].quantile(0.75))
        bands = [
            ("all_fail", f_val),
            (f"v22_ge_{q50:.0f}(IS_q50)", f_val[f_val["v22_score"] >= q50]),
            (f"v22_ge_{q75:.0f}(IS_q75)", f_val[f_val["v22_score"] >= q75]),
        ]

    band_stats, hits, scorecard_checks = [], [], []
    band_map = dict(bands)
    for bname, bdf in bands:
        bi = bdf[bdf["buy_date"] <= ce.IS_END]
        bo = bdf[bdf["buy_date"] >= ce.OOS_START]
        band_stats.append({
            "band": bname,
            "is_n": int(len(bi)), "is_mean": round(float(bi["net_ret"].mean() * 100.0), 2) if len(bi) else None,
            "is_wr": round(float((bi["net_ret"] > 0).mean() * 100.0), 1) if len(bi) else None,
            "oos_n": int(len(bo)), "oos_mean": round(float(bo["net_ret"].mean() * 100.0), 2) if len(bo) else None,
            "oos_wr": round(float((bo["net_ret"] > 0).mean() * 100.0), 1) if len(bo) else None,
        })
        for col in STD_FACTORS:
            vals_is = pd.to_numeric(bi[col], errors="coerce").dropna()
            if len(vals_is) < min_rescue_is or vals_is.nunique() < 2:
                continue
            for q in [0.50, 0.70, 0.80, 0.90]:
                for direction in [1, -1]:
                    thr = float(vals_is.quantile(q if direction == 1 else (1.0 - q)))
                    resc = bdf[bdf[col] >= thr] if direction == 1 else bdf[bdf[col] <= thr]
                    ri = resc[resc["buy_date"] <= ce.IS_END]
                    ro = resc[resc["buy_date"] >= ce.OOS_START]
                    if len(ri) < min_rescue_is or len(ro) < min_rescue_oos:
                        continue
                    mi = float(ri["net_ret"].mean() * 100.0)
                    mo = float(ro["net_ret"].mean() * 100.0)
                    wri = float((ri["net_ret"] > 0).mean() * 100.0)
                    wro = float((ro["net_ret"] > 0).mean() * 100.0)
                    if bname == "all_fail" and col in ce.SCORECARD_TOTALS and direction == 1 and q == 0.70:
                        scorecard_checks.append({
                            "factor": col, "thr": round(thr, 3),
                            "n_is": int(len(ri)), "n_oos": int(len(ro)),
                            "mean_is": round(mi, 2), "mean_oos": round(mo, 2),
                            "wr_is": round(wri, 1), "wr_oos": round(wro, 1),
                        })
                    if mi > 2.0 and mo > 2.0 and wri >= 60.0 and wro >= 60.0:
                        merged = pd.concat([p, resc], ignore_index=True).drop_duplicates(subset=["buy_date", "code6"])
                        ev = fmt_split(ce.eval_split(merged, rank_col="v22_score"))
                        if ev["IS_21_24H1"]["nav"] > base_ev["IS_21_24H1"]["nav"] and ev["OOS_24H2_26"]["nav"] > base_ev["OOS_24H2_26"]["nav"]:
                            # Also check IS vs OOS IC sign of col within this band
                            ic_bi = stats.spearmanr(bi[col], bi["net_ret"], nan_policy="omit")[0] if bi[col].nunique() > 1 else np.nan
                            ic_bo = stats.spearmanr(bo[col], bo["net_ret"], nan_policy="omit")[0] if bo[col].nunique() > 1 else np.nan
                            hits.append({
                                "band": bname, "factor": col, "q": q, "direction": direction, "thr": round(thr, 5),
                                "resc_is_n": int(len(ri)), "resc_is_mean": round(mi, 2), "resc_is_wr": round(wri, 1),
                                "resc_oos_n": int(len(ro)), "resc_oos_mean": round(mo, 2), "resc_oos_wr": round(wro, 1),
                                "band_ic_is": round(float(ic_bi), 4) if np.isfinite(ic_bi) else None,
                                "band_ic_oos": round(float(ic_bo), 4) if np.isfinite(ic_bo) else None,
                                "merged_windows": ev,
                            })
    hits.sort(key=lambda h: -(h["merged_windows"]["OOS_24H2_26"]["nav"] * h["merged_windows"]["IS_21_24H1"]["nav"]))

    # Run +/-20% perturbation on all rescue hits
    pert_survivors = []
    for h in hits:
        bdf = band_map[h["band"]]
        col, d_dir, thr0 = h["factor"], h["direction"], h["thr"]
        ok_all = True
        pts = []
        for pct in [-0.20, -0.10, 0.0, 0.10, 0.20]:
            t = thr0 + pct * abs(thr0) if abs(thr0) > 1e-9 else pct * 0.01
            resc = bdf[bdf[col] >= t] if d_dir == 1 else bdf[bdf[col] <= t]
            merged = pd.concat([p, resc], ignore_index=True).drop_duplicates(subset=["buy_date", "code6"])
            ev = fmt_split(ce.eval_split(merged, rank_col="v22_score"))
            if not (ev["IS_21_24H1"]["nav"] > base_ev["IS_21_24H1"]["nav"] and ev["OOS_24H2_26"]["nav"] > base_ev["OOS_24H2_26"]["nav"] and ev["FULL_5Y"]["wr"] >= base_ev["FULL_5Y"]["wr"] - 5.0):
                ok_all = False
            pts.append({"pct": f"{pct:+.0%}", "thr": round(t, 5), "windows": ev})
        if ok_all:
            pert_survivors.append({
                "band": h["band"], "factor": col, "q": h["q"], "direction": d_dir, "thr": thr0,
                "band_ic_is": h["band_ic_is"], "band_ic_oos": h["band_ic_oos"],
                "points": pts,
            })

    return {
        "summary": summary, "bands": band_stats, "scorecard_q70": scorecard_checks,
        "hits_count": len(hits), "hits_top15": hits[:15], "pert_survivors": pert_survivors,
    }


def audit_high(df: pd.DataFrame) -> dict:
    """Full 5-part audit for strategy == 'high'."""
    sub = df[df["strategy"] == "high"].copy()
    p = sub[sub["v22_pass"] == True].copy()
    f_val = sub[(sub["v22_pass"] == False) & (sub["net_ret"].notna())].copy()
    is_p = p[p["buy_date"] <= ce.IS_END]
    oos_p = p[p["buy_date"] >= ce.OOS_START]
    base_ev = fmt_split(ce.eval_split(p, rank_col="v22_score"))

    scan_std = ce.scan_factor_ic_and_filters(p, sub, STD_FACTORS)
    scan_all = ce.scan_factor_ic_and_filters(p, sub, ALL_FACTORS)
    scan_pool = ce.scan_factor_ic_and_filters(sub[sub["net_ret"].notna()], sub, STD_FACTORS)
    same_sign = scan_std[scan_std["same_sign"]].copy()

    slot_hits, ew_hits = run_filter_scan(p, base_ev, min_is=12, min_oos=18)
    multi_days = int((p.groupby("buy_date").size() > 1).sum())
    rescue = run_rescue_scan(p, f_val, base_ev, min_rescue_is=2, min_rescue_oos=2)
    perts = [run_perturbation_filter(p, base_ev, h["factor"], h["direction"], h["threshold"], h["q_drop"]) for h in slot_hits]
    poisons = scan_std[(scan_std["ic_all"] < -0.10) | (scan_std["same_sign"] & (scan_std["ic_all"] < -0.05))].sort_values("ic_all").head(15)

    return {
        "strategy": "high",
        "counts": {
            "total": int(len(sub)), "v22_pass": int(len(p)), "v22_fail": int(len(f_val)),
            "pass_is": int(len(is_p)), "pass_oos": int(len(oos_p)),
            "fail_is": int((f_val["buy_date"] <= ce.IS_END).sum()),
            "fail_oos": int((f_val["buy_date"] >= ce.OOS_START).sum()),
            "unique_buy_days_pass": int(p["buy_date"].nunique()),
            "multi_stock_days_pass": multi_days,
        },
        "baseline": base_ev,
        "verdict": "NO_GAIN",
        "verdict_reason": "极小样本(46过门: 19 IS / 27 OOS) + 0个同日多票日 + 0/84因子通过BH-FDR q<0.10(最小q=0.897)。仅3个IS标定过滤在IS+OOS微增(+2.6%~+7.6% NAV，仅删3笔)，0个通过±20%全5档邻域扰动；未过门IS仅4笔(仅1笔盈利)，无法做有效救回。",
        "factor_scan": {
            "n_std_tested": int(len(scan_std)),
            "same_sign_count": int(len(same_sign)),
            "p05_same_sign_count": int(((scan_std["p_all"] < 0.05) & scan_std["same_sign"]).sum()),
            "fdr10_same_sign_count": int(((scan_std["q_fdr"] < 0.10) & scan_std["same_sign"]).sum()),
            "min_q_fdr": round(float(scan_std["q_fdr"].min()), 4),
            "by_category": cat_breakdown(scan_std),
            "top_same_sign": same_sign.head(15).to_dict(orient="records"),
            "scorecards": scan_std[scan_std["factor"].isin(ce.SCORECARD_TOTALS)].to_dict(orient="records"),
            "extra_scan": scan_all[scan_all["factor"].isin(EXTRA_FACTORS)].to_dict(orient="records"),
            "pool_fdr10_same_sign": int(((scan_pool["q_fdr"] < 0.10) & scan_pool["same_sign"]).sum()),
        },
        "landing": {
            "A_filter_slot_hits": slot_hits,
            "A_filter_ew_hits_top10": ew_hits[:10],
            "B_rerank": {"multi_stock_days": multi_days, "note": "v22_pass==True 共46个独立交易日，0天多票碰撞，同日重排无适用场景。"},
            "C_rescue": rescue,
        },
        "perturbation": perts,
        "poison_factors": poisons.to_dict(orient="records"),
    }


def audit_pry(df: pd.DataFrame) -> dict:
    """Full 5-part audit for strategy == 'pry'."""
    sub = df[df["strategy"] == "pry"].copy()
    p = sub[sub["v22_pass"] == True].copy()
    f_val = sub[(sub["v22_pass"] == False) & (sub["net_ret"].notna())].copy()
    is_p = p[p["buy_date"] <= ce.IS_END]
    oos_p = p[p["buy_date"] >= ce.OOS_START]
    base_ev = fmt_split(ce.eval_split(p, rank_col="v22_score"))
    base_slot = ce.sim_single_slot(p, rank_col="v22_score")
    b_keys = set(zip(base_slot["buy_date"], base_slot["code6"]))

    scan_std = ce.scan_factor_ic_and_filters(p, sub, STD_FACTORS)
    scan_pool = ce.scan_factor_ic_and_filters(sub[sub["net_ret"].notna()], sub, STD_FACTORS)
    same_sign = scan_std[scan_std["same_sign"]].copy()

    explosion_days = [("2024-02-07", "IS_278"), ("2024-02-08", "IS_50"), ("2024-02-19", "IS_30"), ("2025-04-10", "OOS_21")]
    within_day_ics = []
    for col in POLICY_FOCUS_FACTORS + ["v3_amt20v60", "v3_ma20_slope5", "rot_score_total", "mt_score_total", "v3_theme_score", "v3_stock_score", "v22_score"]:
        rec = {"factor": col}
        for dt, tag in explosion_days:
            dsub = p[p["buy_date"] == dt]
            ok = dsub[col].notna() & dsub["net_ret"].notna()
            if ok.sum() >= 10 and dsub.loc[ok, col].nunique() >= 2:
                rec[tag] = round(float(stats.spearmanr(dsub.loc[ok, col], dsub.loc[ok, "net_ret"])[0]), 4)
            else:
                rec[tag] = None
        within_day_ics.append(rec)

    slot_hits, ew_hits = run_filter_scan(p, base_ev, min_is=250, min_oos=15)

    p_ex_0205 = p[p["buy_date"] != "2024-02-05"]
    base_ex0205_is_ew = round(float(p_ex_0205[p_ex_0205["buy_date"] <= ce.IS_END].groupby("buy_date")["net_ret"].mean().mean() * 100.0), 2)
    for h in ew_hits[:12]:
        col, d, thr = h["factor"], h["direction"], h["threshold"]
        kept_ex = p_ex_0205[p_ex_0205[col] > thr] if d == 1 else p_ex_0205[p_ex_0205[col] < thr]
        ki = kept_ex[kept_ex["buy_date"] <= ce.IS_END]
        h["is_ew_ex_20240205"] = round(float(ki.groupby("buy_date")["net_ret"].mean().mean() * 100.0), 2) if len(ki) else None
        h["base_is_ew_ex_20240205"] = base_ex0205_is_ew

    day_counts = p.groupby("buy_date").size()
    multi_is_days = int((is_p.groupby("buy_date").size() > 1).sum())
    multi_oos_days = int((oos_p.groupby("buy_date").size() > 1).sum())

    rerank_specs = [
        ("v22_score", False), ("pol_score_core", False), ("v3_dd60", True), ("v3_dd120", True),
        ("v3_f_us_scis_20d", False), ("pol_r2_light_dd", False), ("pol_r1_us_scis", False),
        ("rot_score_total", False), ("mt_score_total", False), ("v3_theme_score", False),
        ("v3_stock_score", False), ("v3_amt20v60", True), ("v3_ma20_slope5", True),
    ]
    rerank_pure = []
    for col, asc in rerank_specs:
        fillv = 1e9 if asc else -1e9
        tmp = p.assign(_rk=pd.to_numeric(p[col], errors="coerce").fillna(fillv))
        slot = ce.sim_single_slot(tmp, rank_col="_rk", ascending=asc)
        ev = eval_slots_only(slot, tmp)
        n_diff = len(set(zip(slot["buy_date"], slot["code6"])) - b_keys)
        rerank_pure.append({
            "col": col, "asc": asc, "n_diff_slot": int(n_diff),
            "slot_windows": ev,
            "top1_ew": eval_multiday_topk(p, col, asc, k=1),
            "top3_ew": eval_multiday_topk(p, col, asc, k=3),
            "top5_ew": eval_multiday_topk(p, col, asc, k=5),
        })

    v22_m, v22_s = float(is_p["v22_score"].mean()), float(is_p["v22_score"].std())
    blend_hits_slot, blend_hits_top1 = [], []
    base_top1 = eval_multiday_topk(p, "v22_score", False, k=1)
    for col in STD_FACTORS:
        vals_is = pd.to_numeric(is_p[col], errors="coerce").dropna()
        if len(vals_is) < 30 or vals_is.std() < 1e-9:
            continue
        ic_is = stats.spearmanr(is_p.loc[vals_is.index, col], is_p.loc[vals_is.index, "net_ret"])[0]
        if not np.isfinite(ic_is):
            continue
        sgn = 1.0 if ic_is >= 0 else -1.0
        cm, cs = float(vals_is.mean()), float(vals_is.std())
        for w in [0.25, 0.50, 1.0, 2.0]:
            rk = ((p["v22_score"] - v22_m) / v22_s) + w * sgn * ((pd.to_numeric(p[col], errors="coerce").fillna(cm) - cm) / cs)
            tmp = p.assign(_rk=rk)
            slot = ce.sim_single_slot(tmp, rank_col="_rk", ascending=False)
            ev = eval_slots_only(slot, tmp)
            t1 = eval_multiday_topk(tmp, "_rk", False, k=1)
            if ev["IS_21_24H1"]["nav"] > base_ev["IS_21_24H1"]["nav"] and ev["OOS_24H2_26"]["nav"] > base_ev["OOS_24H2_26"]["nav"]:
                blend_hits_slot.append({"col": col, "sgn": int(sgn), "w": w, "slot_windows": ev})
            if t1["all_is"]["ew_mean"] > base_top1["all_is"]["ew_mean"] and t1["all_oos"]["ew_mean"] > base_top1["all_oos"]["ew_mean"]:
                blend_hits_top1.append({
                    "col": col, "sgn": int(sgn), "w": w,
                    "all_is_ew": t1["all_is"]["ew_mean"], "all_oos_ew": t1["all_oos"]["ew_mean"],
                    "multi_is_ew": t1["multi_is"]["ew_mean"], "multi_oos_ew": t1["multi_oos"]["ew_mean"],
                    "all_nav_ew": t1["all_days"]["nav_ew"],
                })
    blend_hits_top1.sort(key=lambda r: -(r["all_is_ew"] + r["all_oos_ew"]))

    rescue = run_rescue_scan(p, f_val, base_ev, min_rescue_is=10, min_rescue_oos=5)
    perts_slot = [run_perturbation_filter(p, base_ev, h["factor"], h["direction"], h["threshold"], h["q_drop"]) for h in slot_hits]

    seen_ew = set()
    perts_ew = []
    for h in ew_hits:
        key = (h["factor"], h["q_drop"])
        if key in seen_ew:
            continue
        if h["factor"] in ("v3_upsh_5d", "v3_dd60", "v3_dd120", "v3_amt20v60", "v3_f_sw2_amt_share_5d", "v3_ma20_slope5", "v3_f_us_scis_20d"):
            seen_ew.add(key)
            perts_ew.append(run_perturbation_filter(p, base_ev, h["factor"], h["direction"], h["threshold"], h["q_drop"]))
        if len(perts_ew) >= 10:
            break

    poisons = scan_std[(scan_std["ic_all"] < -0.05) | (~scan_std["same_sign"] & scan_std["factor"].isin(POLICY_FOCUS_FACTORS + ce.SCORECARD_TOTALS))].sort_values("ic_all").head(18)

    return {
        "strategy": "pry",
        "counts": {
            "total": int(len(sub)), "v22_pass": int(len(p)), "v22_fail": int(len(f_val)),
            "pass_is": int(len(is_p)), "pass_oos": int(len(oos_p)),
            "fail_is": int((f_val["buy_date"] <= ce.IS_END).sum()),
            "fail_oos": int((f_val["buy_date"] >= ce.OOS_START).sum()),
            "unique_buy_days_pass": int(p["buy_date"].nunique()),
            "unique_buy_days_is": int(is_p["buy_date"].nunique()),
            "unique_buy_days_oos": int(oos_p["buy_date"].nunique()),
            "multi_stock_days_pass": int((day_counts > 1).sum()),
            "multi_stock_days_is": multi_is_days,
            "multi_stock_days_oos": multi_oos_days,
            "max_stocks_single_day": int(day_counts.max()),
        },
        "baseline": base_ev,
        "baseline_top1_ew": base_top1,
        "verdict": "NO_GAIN",
        "verdict_reason": "结构错配(IC强但落地单仓无真实增益): 15/85因子在435只过门池过BH-FDR q<0.10且爆发日内横截面有效(v3_dd60/v3_f_us_scis_20d/v3_amt20v60/pol_score_core)，但OOS单仓仅4笔(4个单票日全胜100%, NAV=1.285)。(A)过滤仅v3_upsh_5d过IS+OOS实为2026-07-21换2026-07-22单日锁死幻觉且-20%扰动崩塌，政策因子均未全档过扰动；(B)单仓重排0个击败v22_score，仅多票日Top-3/Top-5篮子排序(v3_f_us_scis_20d/v3_amt20v60)IS+OOS微升；(C)71条救回仅1条过±20%扰动(v22>=150+v3_us_bkt60<=-0.0569)，但该因子IS IC=+0.252/OOS IC=-0.436跨期反号且OOS Ex3降至0.991。",
        "factor_scan": {
            "n_std_tested": int(len(scan_std)),
            "same_sign_count": int(len(same_sign)),
            "p05_same_sign_count": int(((scan_std["p_all"] < 0.05) & scan_std["same_sign"]).sum()),
            "fdr10_same_sign_count": int(((scan_std["q_fdr"] < 0.10) & scan_std["same_sign"]).sum()),
            "min_q_fdr": float(scan_std["q_fdr"].min()),
            "by_category": cat_breakdown(scan_std),
            "top_same_sign": same_sign.head(20).to_dict(orient="records"),
            "policy_focus": scan_std[scan_std["factor"].isin(POLICY_FOCUS_FACTORS)].to_dict(orient="records"),
            "scorecards": scan_std[scan_std["factor"].isin(ce.SCORECARD_TOTALS)].to_dict(orient="records"),
            "within_explosion_day_ic": within_day_ics,
            "pool_fdr10_same_sign": int(((scan_pool["q_fdr"] < 0.10) & scan_pool["same_sign"]).sum()),
        },
        "landing": {
            "A_filter_slot_hits": slot_hits,
            "A_filter_ew_hits_top15": ew_hits[:15],
            "B_rerank_pure": rerank_pure,
            "B_rerank_blend_slot_hits": blend_hits_slot,
            "B_rerank_blend_top1_hits": blend_hits_top1[:15],
            "C_rescue": rescue,
        },
        "perturbation": {
            "slot_hits": perts_slot,
            "ew_hits": perts_ew,
        },
        "poison_factors": poisons.to_dict(orient="records"),
    }


def write_markdown(audit: dict, md_path: str) -> None:
    """Write structured Markdown audit report for high and pry."""
    h, pr = audit["high"], audit["pry"]
    hb, pb = h["baseline"], pr["baseline"]
    md = [
        "# V22.0 `high（高标）` & `pry（超跌）` x V3.0 全因子交叉实证审计报告",
        "",
        "## 总结论",
        f"- **`high（高标）`：`{h['verdict']}`** — {h['verdict_reason']}",
        f"- **`pry（超跌）`：`{pr['verdict']}`** — {pr['verdict_reason']}",
        "",
        "---",
        "",
        "## Part I: `high`（高标，62 候选 / 46 过门 / 16 未过门）",
        "",
        f"- **基线（`v22_pass == True`）**：46 笔（IS 19 / OOS 27），46 个独立交易日（**0 天多票碰撞**）。FULL NAV `{hb['FULL_5Y']['nav']}`（WR `{hb['FULL_5Y']['wr']}%`，Mean `{hb['FULL_5Y']['mean']}%`，PLR `{hb['FULL_5Y']['plr']}`，MDD `{hb['FULL_5Y']['mdd']}%`，ExTop3 `{hb['FULL_5Y']['ex3_nav']}`）；IS `{hb['IS_21_24H1']['nav']}`（WR `{hb['IS_21_24H1']['wr']}%`）；OOS `{hb['OOS_24H2_26']['nav']}`（WR `{hb['OOS_24H2_26']['wr']}%`）；3Y `{hb['LAST_3Y']['nav']}`；Y25-26 `{hb['Y25_26']['nav']}`。",
        f"- **全因子扫描**：{h['factor_scan']['n_std_tested']} 个有效 V3.0 因子中，IS/OOS 同号 `{h['factor_scan']['same_sign_count']}` 个，未校正 `p<0.05` 且同号 `{h['factor_scan']['p05_same_sign_count']}` 个（`v3_amt20_yi` `p=0.044`），**BH-FDR `q<0.10` = `0` 个**（最小 `q_fdr = {h['factor_scan']['min_q_fdr']}`）。",
        "",
        "| 类别 | 因子数 | 同号数 | p<0.05且同号 | FDR q<0.10 | 最强同号因子 | IS IC | OOS IC |",
        "|------|------:|------:|------------:|-----------:|--------------|------:|-------:|",
    ]
    for cat in ["THEME", "STOCK", "SCORE", "MACRO"]:
        cs = h["factor_scan"]["by_category"][cat]
        md.append(f"| {cat} | {cs['total']} | {cs['same_sign']} | {cs['p05_same_sign']} | {cs['fdr10_same_sign']} | `{cs['top_factor']}` | {cs['top_ic_is']} | {cs['top_ic_oos']} |")

    md += [
        "",
        "### `high` 三类优化与 ±10%/±20% 邻域扰动",
        "- **(A) 剔雷过滤**：仅 3 个因子在 IS q10 微胜基线（各仅删 3 笔，`46 -> 43`），FULL NAV `12.843 -> 13.346~13.822`，**0 个**全通过 ±20% 邻域扰动。",
        "- **(B) 同日重排**：46 笔分布于 46 个独立日，**0 天多票碰撞**，不适用。",
        "- **(C) 边缘救回**：16 笔未过门（IS 4 笔 Mean `-2.02%`/WR `25.0%`，OOS 12 笔 Mean `-0.09%`/WR `41.7%`），**0 条** IS+OOS 有效救回规则。",
        "",
        "| 规则 | 档位 | 阈值 | IS NAV (基线1.719) | OOS NAV (基线7.472) | FULL NAV (基线12.843) | 留存n |",
        "|------|------|-----:|------------------:|-------------------:|---------------------:|------:|",
    ]
    for pt_block in h["perturbation"]:
        for pt in pt_block["points"]:
            w = pt["windows"]
            md.append(f"| `{pt_block['factor']}` | {pt['pct']} | {pt['thr']} | {w['IS_21_24H1']['nav']} | {w['OOS_24H2_26']['nav']} | {w['FULL_5Y']['nav']} | {w['FULL_5Y']['n']} |")

    md += [
        "",
        "### `high` 反向毒药因子清单（Top 8）",
        "| 因子 | 类别 | 全样本IC | IS IC | OOS IC | q_FDR |",
        "|------|------|--------:|------:|-------:|------:|",
    ]
    for r in h["poison_factors"][:8]:
        md.append(f"| `{r['factor']}` | {r['category']} | {r['ic_all']} | {r['ic_is']} | {r['ic_oos']} | {r['q_fdr']:.3f} |")

    md += [
        "",
        "---",
        "",
        "## Part II: `pry`（超跌，759 候选 / 435 过门 / 324 未过门）",
        "",
        f"- **基线（`v22_pass == True`）**：435 笔高度聚集于 **25 个交易日**（IS 19 日 408 笔，OOS 6 日 27 笔；10 天多票碰撞，2024-02-07 单日占 278 笔，2025-04-10 单日占 21 笔）。单仓轮动受持仓期锁死限制仅 **18 笔**（IS 14 / OOS 4，OOS 4 笔全胜 WR 100%）：FULL NAV `{pb['FULL_5Y']['nav']}`（WR `{pb['FULL_5Y']['wr']}%`，Mean `{pb['FULL_5Y']['mean']}%`，PLR `{pb['FULL_5Y']['plr']}`，MDD `{pb['FULL_5Y']['mdd']}%`，ExTop3 `{pb['FULL_5Y']['ex3_nav']}`，日等权均值 `{pb['FULL_5Y']['raw_ew_mean']}%`）；IS NAV `{pb['IS_21_24H1']['nav']}`（EW `{pb['IS_21_24H1']['raw_ew_mean']}%`）；OOS NAV `{pb['OOS_24H2_26']['nav']}`（EW `{pb['OOS_24H2_26']['raw_ew_mean']}%`）；3Y `{pb['LAST_3Y']['nav']}`；Y25-26 `{pb['Y25_26']['nav']}`。",
        f"- **全因子扫描**：{pr['factor_scan']['n_std_tested']} 个有效因子中，IS/OOS 同号 `{pr['factor_scan']['same_sign_count']}` 个，**BH-FDR `q<0.10` 且同号 = `{pr['factor_scan']['fdr10_same_sign_count']}` 个**（最小 `q_fdr = {pr['factor_scan']['min_q_fdr']:.2e}`）。",
        "",
        "| 类别 | 因子数 | 同号数 | p<0.05且同号 | FDR q<0.10 | 最强同号因子 | IS IC | OOS IC |",
        "|------|------:|------:|------------:|-----------:|--------------|------:|-------:|",
    ]
    for cat in ["THEME", "STOCK", "SCORE", "MACRO"]:
        cs = pr["factor_scan"]["by_category"][cat]
        md.append(f"| {cat} | {cs['total']} | {cs['same_sign']} | {cs['p05_same_sign']} | {cs['fdr10_same_sign']} | `{cs['top_factor']}` | {cs['top_ic_is']} | {cs['top_ic_oos']} |")

    md += [
        "",
        "### `pry` 政策 V3 核心因子横截面 & 爆发日内（D15 去救市日聚集检验）IC",
        "| 因子 | 全样本IC | IS IC | OOS IC | 同号 | q_FDR | 2024-02-07(278) | 2024-02-08(50) | 2024-02-19(30) | 2025-04-10 OOS(21) |",
        "|------|--------:|------:|-------:|:----:|------:|----------------:|---------------:|---------------:|-------------------:|",
    ]
    wd_map = {x["factor"]: x for x in pr["factor_scan"]["within_explosion_day_ic"]}
    pf_map = {x["factor"]: x for x in pr["factor_scan"]["policy_focus"]}
    for fac in ["v3_dd60", "v3_dd120", "pol_r2_light_dd", "v3_f_us_scis_20d", "pol_r1_us_scis", "pol_score_core", "v3_amt20v60", "v3_ma20_slope5", "v3_mr40", "pol_r3_inst_lead", "v3_f_heat_inst_lead", "pol_r10_crowd_pen", "v3_f_light_chip_anti_crowd", "v3_us_scis60"]:
        r = pf_map.get(fac) or next((x for x in pr["factor_scan"]["top_same_sign"] if x["factor"] == fac), None)
        if not r:
            continue
        w = wd_map.get(fac, {})
        md.append(f"| `{fac}` | {r['ic_all']} | {r['ic_is']} | {r['ic_oos']} | {r['same_sign']} | {r['q_fdr']:.2e} | {w.get('IS_278')} | {w.get('IS_50')} | {w.get('IS_30')} | {w.get('OOS_21')} |")

    md += [
        "",
        "### `pry` 三类落地优化与邻域扰动",
        "- **(A) 剔雷过滤**：单仓双胜仅 `v3_upsh_5d > 0.1521`（IS q20），但系删除 `2026-07-21(+1.47%)` 解锁 `2026-07-22(+4.13%)` 单日换仓幻觉（`q_fdr=0.72`，`-20%` 扰动退回基线）；按日等权 (`raw_ew_mean`) 政策深度过滤（`v3_dd60` / `v3_dd120` / `v3_amt20v60` / `pol_score_core`）均未通过 ±20% 全5档 IS+OOS 检验。",
        "- **(B) 同日重排**：10 个多票日（IS 8 / OOS 2），单仓 `sim_single_slot` 在 OOS 被 4 个单票日锁死（所有因子 OOS NAV 恒为 `1.285`，0 个融合规则击败 `v22_score`）。若按不锁仓多票日篮子 Top-5 等权：`v3_f_us_scis_20d`（IS `6.69%` vs `5.58%`, OOS `6.32%` vs `5.97%`）与 `v3_amt20v60`（IS `5.93%`, OOS `6.10%`）稳健优于 `v22_score`。",
        "- **(C) 边缘救回**：324 笔未过门（IS 229 Mean `+2.60%` / OOS 95 Mean `+1.37%`）中 71 条初筛命中仅 1 条（`v22>=150` 且 `v3_us_bkt60<=-0.0569`）过 ±20% 扰动，但 `v3_us_bkt60` 在该池内 IS IC=`+0.252`、OOS IC=`-0.436` 跨期反号，且合并后 OOS `ExTop3` 从 `1.285` 跌至 `0.991`，判定为伪救回。",
        "",
        "| 排序方式（`pry` 过门池） | 单仓 FULL | 单仓 IS | 单仓 OOS | Top1 IS EW | Top1 OOS EW | Top5 IS EW | Top5 OOS EW |",
        "|--------------------------|----------:|--------:|---------:|-----------:|------------:|-----------:|------------:|",
    ]
    for rr in pr["landing"]["B_rerank_pure"]:
        sw = rr["slot_windows"]
        md.append(f"| `{rr['col']}` ({'升' if rr['asc'] else '降'}) | {sw['FULL_5Y']['nav']} | {sw['IS_21_24H1']['nav']} | {sw['OOS_24H2_26']['nav']} | {rr['top1_ew']['all_is']['ew_mean']}% | {rr['top1_ew']['all_oos']['ew_mean']}% | {rr['top5_ew']['all_is']['ew_mean']}% | {rr['top5_ew']['all_oos']['ew_mean']}% |")

    md += [
        "",
        "### `pry` 反向毒药因子清单（Top 10）",
        "| 因子 | 类别 | 全样本IC | IS IC | OOS IC | q_FDR |",
        "|------|------|--------:|------:|-------:|------:|",
    ]
    for r in pr["poison_factors"][:10]:
        md.append(f"| `{r['factor']}` | {r['category']} | {r['ic_all']} | {r['ic_is']} | {r['ic_oos']} | {r['q_fdr']:.3f} |")

    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")


def main():
    df = pd.read_parquet(DATA_PATH)
    ok_pit = df["sig_date"].dropna() < df.loc[df["sig_date"].notna(), "buy_date"]
    assert ok_pit.all(), "PIT violation detected!"

    res_high = audit_high(df)
    res_pry = audit_pry(df)
    out = {"high": res_high, "pry": res_pry}

    json_path = f"{REP_DIR}/w1_high_pry_audit.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

    md_path = f"{REP_DIR}/w1_high_pry_audit.md"
    write_markdown(out, md_path)

    print(f"WROTE {json_path} & {md_path}")
    print("HIGH verdict:", res_high["verdict"])
    print("PRY verdict:", res_pry["verdict"])


if __name__ == "__main__":
    main()
