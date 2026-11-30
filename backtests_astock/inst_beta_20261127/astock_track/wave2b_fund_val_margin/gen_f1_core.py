#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""gen_f1_core.py: PIT quarterly 3-statement decomposition engine (single-quarter, TTM, QoQ, YoY, streaks)."""
from __future__ import annotations
import os, sys, gc
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_2b import DATA

READ_COLS = [
    "code", "report_date", "NOTICE_DATE", "UPDATE_DATE", "OPINION_TYPE", "ORG_TYPE",
    "TOTAL_ASSETS", "TOTAL_PARENT_EQUITY", "ACCOUNTS_RECE", "PREPAYMENT", "INVENTORY",
    "contract_liab_eff", "FIXED_ASSET", "CIP", "GOODWILL", "TOTAL_OPERATE_INCOME",
    "OPERATE_INCOME", "OPERATE_COST", "RESEARCH_EXPENSE", "SALE_EXPENSE", "MANAGE_EXPENSE",
    "OPERATE_PROFIT", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT", "NETCASH_OPERATE",
    "CONSTRUCT_LONG_ASSET", "rev_yoy", "np_yoy", "contract_liab_yoy", "contract_liab_qoq",
]

Q_METRICS = [
    "f1_cl_yoy", "f1_cl_qoq", "f1_cl_accel", "f1_cl_to_rev_q", "f1_cl_to_rev_chg_qoq", "f1_cl_to_rev_chg_yoy",
    "f1_prep_inv_to_cogs_q", "f1_prep_inv_chg_qoq", "f1_prep_to_inv_ratio", "f1_prep_yoy", "f1_inv_yoy",
    "f1_prep_inv_scissors", "f1_inv_turnover_chg_yoy", "f1_inv_to_rev_chg_yoy", "f1_stocking_quality_x_gm",
    "f1_cip_yoy", "f1_cip_qoq", "f1_cip_to_fa", "f1_cip_fa_turning", "f1_fa_yoy",
    "f1_capex_to_rev_ttm", "f1_capex_to_rev_q", "f1_capex_slope_4q", "f1_capex_yoy",
    "f1_rd_to_rev_ttm", "f1_rd_to_rev_chg_yoy", "f1_gm_sga_diff_q", "f1_gm_sga_chg_yoy", "f1_sga_to_rev_chg_yoy",
    "f1_gm_q", "f1_gm_chg_qoq", "f1_gm_chg_yoy", "f1_gm_8q_pos", "f1_opm_q", "f1_opm_chg_qoq", "f1_opm_chg_yoy",
    "f1_rev_yoy_q", "f1_rev_accel_qoq", "f1_rev_q_vs_ttm", "f1_deduct_np_yoy_q", "f1_deduct_np_accel_qoq",
    "f1_np_to_rev_elast", "f1_dbl_inflect_score",
    "f1_ocf_to_ni_ttm", "f1_ocf_to_rev_ttm", "f1_ocf_to_rev_chg_yoy", "f1_fcf_to_rev_ttm", "f1_fcf_improve_yoy",
    "f1_ar_health_diff", "f1_deduct_ratio", "f1_roe_ttm", "f1_roe_chg_yoy", "f1_neg_goodwill_to_eq",
    "_fcf_ttm_yuan",
]

def _pct_chg(cur, prv, floor=1e5, lo=-0.95, hi=5.0):
    if cur is not None and prv is not None and np.isfinite(cur) and np.isfinite(prv) and prv > floor:
        return float(np.clip((cur - prv) / prv, lo, hi))
    return np.nan

def _signed_chg(cur, prv, floor=1e6, lo=-3.0, hi=6.0):
    if cur is not None and prv is not None and np.isfinite(cur) and np.isfinite(prv) and abs(prv) > floor:
        return float(np.clip((cur - prv) / abs(prv), lo, hi))
    return np.nan

def compute_quarterly_3stmt_table(cutoff: str, dates_all: np.ndarray, restatement_mode: str = "full") -> pd.DataFrame:
    df = pd.read_parquet(f"{DATA}/a_three_statements_pit_2015_2026.parquet", columns=READ_COLS)
    df = df[df["NOTICE_DATE"] <= cutoff].copy()
    if restatement_mode == "excl_restated":
        dt_diff = (pd.to_datetime(df["UPDATE_DATE"]) - pd.to_datetime(df["NOTICE_DATE"])).dt.days
        bad_rst = ((dt_diff > 0) & (dt_diff < 330)) | (dt_diff > 400)
        bad_op = df["OPINION_TYPE"].isin(["保留意见", "无法表示意见", "否定意见"])
        df = df[~(bad_rst | bad_op)].copy()

    df["avail_idx"] = np.searchsorted(dates_all, df["NOTICE_DATE"].to_numpy(dtype="<U10"), side="right").astype(np.int32)
    if restatement_mode == "lag5d":
        df["avail_idx"] = df["avail_idx"] + 5
    df = df[df["avail_idx"] < len(dates_all)].copy()
    df["yr"] = df["report_date"].str.slice(0, 4).astype(np.int32)
    df["qm"] = df["report_date"].str.slice(5, 7).astype(np.int32) // 3
    df = df.sort_values(["code", "avail_idx", "report_date"]).reset_index(drop=True)

    n = len(df)
    res = {k: np.full(n, np.nan, dtype=np.float32) for k in Q_METRICS}
    res["f1_dbl_inflect_score"] = np.zeros(n, dtype=np.float32)

    rev_ytd = df["OPERATE_INCOME"].where(df["OPERATE_INCOME"] > 0, df["TOTAL_OPERATE_INCOME"]).to_numpy(np.float64)
    cogs_ytd = df["OPERATE_COST"].to_numpy(np.float64)
    rd_ytd = df["RESEARCH_EXPENSE"].to_numpy(np.float64)
    sale_ytd = df["SALE_EXPENSE"].to_numpy(np.float64)
    mgmt_ytd = df["MANAGE_EXPENSE"].to_numpy(np.float64)
    op_ytd = df["OPERATE_PROFIT"].to_numpy(np.float64)
    np_ytd = df["PARENT_NETPROFIT"].to_numpy(np.float64)
    dnp_ytd = df["DEDUCT_PARENT_NETPROFIT"].to_numpy(np.float64)
    ocf_ytd = df["NETCASH_OPERATE"].to_numpy(np.float64)
    cap_ytd = df["CONSTRUCT_LONG_ASSET"].to_numpy(np.float64)
    cl_bs = df["contract_liab_eff"].to_numpy(np.float64)
    prep_bs = df["PREPAYMENT"].to_numpy(np.float64)
    inv_bs = df["INVENTORY"].to_numpy(np.float64)
    fa_bs = df["FIXED_ASSET"].to_numpy(np.float64)
    cip_bs = df["CIP"].to_numpy(np.float64)
    ar_bs = df["ACCOUNTS_RECE"].to_numpy(np.float64)
    gw_bs = df["GOODWILL"].to_numpy(np.float64)
    eq_bs = df["TOTAL_PARENT_EQUITY"].to_numpy(np.float64)
    pre_ry, pre_ny = df["rev_yoy"].to_numpy(np.float64), df["np_yoy"].to_numpy(np.float64)
    pre_cly, pre_clq = df["contract_liab_yoy"].to_numpy(np.float64), df["contract_liab_qoq"].to_numpy(np.float64)
    codes, yrs, qms, orgs = df["code"].to_numpy(), df["yr"].to_numpy(), df["qm"].to_numpy(), df["ORG_TYPE"].to_numpy()

    prev_c = ""
    h_ytd, h_q, h_m = {}, {}, {}
    gm_hist, stk = [], 0
    for i in range(n):
        c = codes[i]
        if c != prev_c:
            prev_c = c; h_ytd.clear(); h_q.clear(); h_m.clear(); gm_hist.clear(); stk = 0
        yr, qm = int(yrs[i]), int(qms[i])
        is_gen = (orgs[i] == "通用")
        ytd = (rev_ytd[i], cogs_ytd[i], rd_ytd[i], sale_ytd[i], mgmt_ytd[i], op_ytd[i], np_ytd[i], dnp_ytd[i], ocf_ytd[i], cap_ytd[i])
        h_ytd[(yr, qm)] = ytd

        def _flow_q(k):
            if qm == 1: return ytd[k]
            p = h_ytd.get((yr, qm - 1))
            return (ytd[k] - p[k]) if (p is not None and np.isfinite(ytd[k]) and np.isfinite(p[k])) else np.nan

        def _flow_ttm(k):
            if qm == 4: return ytd[k]
            fy, sq = h_ytd.get((yr - 1, 4)), h_ytd.get((yr - 1, qm))
            if fy is not None and sq is not None and np.isfinite(ytd[k]) and np.isfinite(fy[k]) and np.isfinite(sq[k]):
                return ytd[k] + fy[k] - sq[k]
            return ytd[k] * (4.0 / qm) if np.isfinite(ytd[k]) else np.nan

        rq, cgq, rdq, slq, mgq, opq, npq, dnpq, ocfq, capq = [_flow_q(k) for k in range(10)]
        rt, _, rdt, _, _, _, npt, dnpt, ocft, capt = [_flow_ttm(k) for k in range(10)]
        pq = (yr - 1, qm) if qm == 1 else (yr, qm - 1)
        if qm == 1: pq = (yr - 1, 4)
        p1, p4 = h_m.get(pq, {}), h_m.get((yr - 1, qm), {})
        hq1, hq4 = h_q.get(pq), h_q.get((yr - 1, qm))

        gm_q = ((rq - cgq) / rq) if (is_gen and np.isfinite(rq) and rq > 1e5 and np.isfinite(cgq)) else np.nan
        if np.isfinite(gm_q): gm_q = float(np.clip(gm_q, -0.5, 0.99))
        opm_q = (opq / rq) if (np.isfinite(rq) and rq > 1e5 and np.isfinite(opq)) else np.nan
        if np.isfinite(opm_q): opm_q = float(np.clip(opm_q, -1.5, 1.0))

        ryq = _pct_chg(rq, hq4[0]) if hq4 is not None else np.nan
        if np.isnan(ryq) and np.isfinite(pre_ry[i]): ryq = float(np.clip(pre_ry[i], -0.95, 5.0))
        dnyq = _signed_chg(dnpq, hq4[2]) if hq4 is not None else np.nan
        if np.isnan(dnyq) and np.isfinite(pre_ny[i]): dnyq = float(np.clip(pre_ny[i], -3.0, 6.0))
        ryt = _pct_chg(rt, p4.get("rt"))

        h_q[(yr, qm)] = (rq, cgq, dnpq, cl_bs[i], prep_bs[i], inv_bs[i], fa_bs[i], cip_bs[i], ar_bs[i], eq_bs[i], rt, capt)

        # Contract liab & stocking (general corporates only)
        if is_gen:
            cly = _pct_chg(cl_bs[i], hq4[3], 1e4, -0.95, 8.0) if hq4 else (float(np.clip(pre_cly[i], -0.95, 8.0)) if np.isfinite(pre_cly[i]) else np.nan)
            clq = _pct_chg(cl_bs[i], hq1[3], 1e4, -0.95, 8.0) if hq1 else (float(np.clip(pre_clq[i], -0.95, 8.0)) if np.isfinite(pre_clq[i]) else np.nan)
            cl_r = float(np.clip(cl_bs[i] / rq, 0.0, 5.0)) if (np.isfinite(cl_bs[i]) and np.isfinite(rq) and rq > 1e5) else np.nan
            pi_r = float(np.clip(((prep_bs[i] if np.isfinite(prep_bs[i]) else 0.0) + (inv_bs[i] if np.isfinite(inv_bs[i]) else 0.0)) / cgq, 0.0, 15.0)) if (np.isfinite(cgq) and cgq > 1e5 and (np.isfinite(prep_bs[i]) or np.isfinite(inv_bs[i]))) else np.nan
            prpy = _pct_chg(prep_bs[i], hq4[4], 1e4, -0.95, 8.0) if hq4 else np.nan
            invy = _pct_chg(inv_bs[i], hq4[5], 1e4, -0.95, 8.0) if hq4 else np.nan
            inv_to = float(np.clip(cgq / inv_bs[i], 0.0, 30.0)) if (np.isfinite(cgq) and np.isfinite(inv_bs[i]) and inv_bs[i] > 1e5) else np.nan
            inv_rv = float(np.clip(inv_bs[i] / rt, 0.0, 5.0)) if (np.isfinite(inv_bs[i]) and np.isfinite(rt) and rt > 1e5) else np.nan
            cipy = _pct_chg(cip_bs[i], hq4[7], 1e4, -0.95, 8.0) if hq4 else np.nan
            cipq = _pct_chg(cip_bs[i], hq1[7], 1e4, -0.95, 8.0) if hq1 else np.nan
            fay = _pct_chg(fa_bs[i], hq4[6], 1e5, -0.8, 5.0) if hq4 else np.nan
            cip_fa = float(np.clip(cip_bs[i] / fa_bs[i], 0.0, 5.0)) if (np.isfinite(cip_bs[i]) and np.isfinite(fa_bs[i]) and fa_bs[i] > 1e5) else np.nan
            cap_rt = float(np.clip(capt / rt, 0.0, 2.0)) if (np.isfinite(capt) and np.isfinite(rt) and rt > 1e5) else np.nan
            cap_rq = float(np.clip(capq / rq, 0.0, 2.0)) if (np.isfinite(capq) and np.isfinite(rq) and rq > 1e5) else np.nan
            capy = _pct_chg(capt, hq4[11], 1e4, -0.95, 5.0) if hq4 else np.nan
            rd_rt = float(np.clip(rdt / rt, 0.0, 0.8)) if (np.isfinite(rdt) and np.isfinite(rt) and rt > 1e5) else np.nan
            sga_r = float(np.clip(((slq if np.isfinite(slq) else 0.0) + (mgq if np.isfinite(mgq) else 0.0)) / rq, 0.0, 1.5)) if (np.isfinite(rq) and rq > 1e5) else np.nan
            tot_exp_r = float(np.clip(((slq if np.isfinite(slq) else 0.0) + (mgq if np.isfinite(mgq) else 0.0) + (rdq if np.isfinite(rdq) else 0.0)) / rq, 0.0, 1.5)) if (np.isfinite(rq) and rq > 1e5) else np.nan
            gs_d = (gm_q - tot_exp_r) if (np.isfinite(gm_q) and np.isfinite(tot_exp_r)) else np.nan
            ary = _pct_chg(ar_bs[i], hq4[8], 1e4, -0.95, 6.0) if hq4 else np.nan
        else:
            cly = clq = cl_r = pi_r = prpy = invy = inv_to = inv_rv = cipy = cipq = fay = cip_fa = cap_rt = cap_rq = capy = rd_rt = sga_r = gs_d = ary = np.nan

        ocf_ni = float(np.clip(ocft / npt, -5.0, 10.0)) if (np.isfinite(ocft) and np.isfinite(npt) and npt > 1e5) else np.nan
        ocf_rv = float(np.clip(ocft / rt, -1.5, 2.0)) if (np.isfinite(ocft) and np.isfinite(rt) and rt > 1e5) else np.nan
        fcf_y = (ocft - capt) if (np.isfinite(ocft) and np.isfinite(capt)) else np.nan
        fcf_rv = float(np.clip(fcf_y / rt, -2.0, 2.0)) if (np.isfinite(fcf_y) and np.isfinite(rt) and rt > 1e5) else np.nan
        ded_r = float(np.clip(dnpt / npt, -1.0, 2.0)) if (np.isfinite(dnpt) and np.isfinite(npt) and abs(npt) > 1e5) else np.nan
        avg_eq = (0.5 * (eq_bs[i] + hq4[9])) if (hq4 and np.isfinite(eq_bs[i]) and np.isfinite(hq4[9])) else eq_bs[i]
        roe_t = float(np.clip(npt / avg_eq, -1.0, 1.5)) if (np.isfinite(npt) and np.isfinite(avg_eq) and avg_eq > 1e5) else np.nan
        ngw = float(np.clip(-(gw_bs[i] if np.isfinite(gw_bs[i]) else 0.0) / eq_bs[i], -2.0, 0.0)) if (np.isfinite(eq_bs[i]) and eq_bs[i] > 1e5) else np.nan

        gm_qoq = (gm_q - p1["gm"]) if (np.isfinite(gm_q) and np.isfinite(p1.get("gm", np.nan))) else np.nan
        ry_acc = (ryq - p1["ryq"]) if (np.isfinite(ryq) and np.isfinite(p1.get("ryq", np.nan))) else np.nan
        dn_acc = (dnyq - p1["dnyq"]) if (np.isfinite(dnyq) and np.isfinite(p1.get("dnyq", np.nan))) else np.nan
        if np.isfinite(gm_q):
            gm_hist.append(gm_q); gm_w = gm_hist[-8:]
            gm8 = float((gm_q - min(gm_w)) / max(max(gm_w) - min(gm_w), 0.01)) if len(gm_w) >= 4 else np.nan
        else:
            gm8 = np.nan
        if np.isfinite(ry_acc) and np.isfinite(gm_qoq):
            stk = min(stk + 1, 6) if (ry_acc > 0 and gm_qoq > 0) else 0
        dbl_sc = float((1 if (np.isfinite(ry_acc) and ry_acc > 0) else 0) + (1 if (np.isfinite(gm_qoq) and gm_qoq > 0) else 0) + (1 if (np.isfinite(dn_acc) and dn_acc > 0) else 0) + 0.5 * stk)

        res["f1_cl_yoy"][i] = cly; res["f1_cl_qoq"][i] = clq
        res["f1_cl_accel"][i] = (cly - p1["cly"]) if (np.isfinite(cly) and np.isfinite(p1.get("cly", np.nan))) else np.nan
        res["f1_cl_to_rev_q"][i] = cl_r
        res["f1_cl_to_rev_chg_qoq"][i] = (cl_r - p1["cl_r"]) if (np.isfinite(cl_r) and np.isfinite(p1.get("cl_r", np.nan))) else np.nan
        res["f1_cl_to_rev_chg_yoy"][i] = (cl_r - p4["cl_r"]) if (np.isfinite(cl_r) and np.isfinite(p4.get("cl_r", np.nan))) else np.nan
        res["f1_prep_inv_to_cogs_q"][i] = pi_r
        pi_qoq = (pi_r - p1["pi_r"]) if (np.isfinite(pi_r) and np.isfinite(p1.get("pi_r", np.nan))) else np.nan
        res["f1_prep_inv_chg_qoq"][i] = pi_qoq
        res["f1_prep_to_inv_ratio"][i] = float(np.clip(prep_bs[i] / inv_bs[i], 0.0, 5.0)) if (is_gen and np.isfinite(prep_bs[i]) and np.isfinite(inv_bs[i]) and inv_bs[i] > 1e4) else np.nan
        res["f1_prep_yoy"][i] = prpy; res["f1_inv_yoy"][i] = invy
        res["f1_prep_inv_scissors"][i] = (prpy - invy) if (np.isfinite(prpy) and np.isfinite(invy)) else np.nan
        res["f1_inv_turnover_chg_yoy"][i] = (inv_to - p4["inv_to"]) if (np.isfinite(inv_to) and np.isfinite(p4.get("inv_to", np.nan))) else np.nan
        res["f1_inv_to_rev_chg_yoy"][i] = -(inv_rv - p4["inv_rv"]) if (np.isfinite(inv_rv) and np.isfinite(p4.get("inv_rv", np.nan))) else np.nan
        res["f1_stocking_quality_x_gm"][i] = (pi_qoq if (np.isfinite(pi_qoq) and np.isfinite(gm_qoq) and gm_qoq > 0) else (0.0 if np.isfinite(pi_qoq) else np.nan))
        res["f1_cip_yoy"][i] = cipy; res["f1_cip_qoq"][i] = cipq; res["f1_cip_to_fa"][i] = cip_fa; res["f1_fa_yoy"][i] = fay
        if np.isfinite(cip_fa) and np.isfinite(p1.get("cip_fa", np.nan)):
            res["f1_cip_fa_turning"][i] = -(cip_fa - p1["cip_fa"]) if (np.isfinite(fay) and fay > 0.05) else 0.0
        res["f1_capex_to_rev_ttm"][i] = cap_rt; res["f1_capex_to_rev_q"][i] = cap_rq
        res["f1_capex_slope_4q"][i] = (cap_rt - p4["cap_rt"]) if (np.isfinite(cap_rt) and np.isfinite(p4.get("cap_rt", np.nan))) else np.nan
        res["f1_capex_yoy"][i] = capy; res["f1_rd_to_rev_ttm"][i] = rd_rt
        res["f1_rd_to_rev_chg_yoy"][i] = (rd_rt - p4["rd_rt"]) if (np.isfinite(rd_rt) and np.isfinite(p4.get("rd_rt", np.nan))) else np.nan
        res["f1_gm_sga_diff_q"][i] = gs_d
        res["f1_gm_sga_chg_yoy"][i] = (gs_d - p4["gs_d"]) if (np.isfinite(gs_d) and np.isfinite(p4.get("gs_d", np.nan))) else np.nan
        res["f1_sga_to_rev_chg_yoy"][i] = -(sga_r - p4["sga_r"]) if (np.isfinite(sga_r) and np.isfinite(p4.get("sga_r", np.nan))) else np.nan
        res["f1_gm_q"][i] = gm_q; res["f1_gm_chg_qoq"][i] = gm_qoq
        res["f1_gm_chg_yoy"][i] = (gm_q - p4["gm"]) if (np.isfinite(gm_q) and np.isfinite(p4.get("gm", np.nan))) else np.nan
        res["f1_gm_8q_pos"][i] = gm8; res["f1_opm_q"][i] = opm_q
        res["f1_opm_chg_qoq"][i] = (opm_q - p1["opm"]) if (np.isfinite(opm_q) and np.isfinite(p1.get("opm", np.nan))) else np.nan
        res["f1_opm_chg_yoy"][i] = (opm_q - p4["opm"]) if (np.isfinite(opm_q) and np.isfinite(p4.get("opm", np.nan))) else np.nan
        res["f1_rev_yoy_q"][i] = ryq; res["f1_rev_accel_qoq"][i] = ry_acc
        res["f1_rev_q_vs_ttm"][i] = (ryq - ryt) if (np.isfinite(ryq) and np.isfinite(ryt)) else np.nan
        res["f1_deduct_np_yoy_q"][i] = dnyq; res["f1_deduct_np_accel_qoq"][i] = dn_acc
        res["f1_np_to_rev_elast"][i] = (dnyq - ryq) if (np.isfinite(dnyq) and np.isfinite(ryq)) else np.nan
        res["f1_dbl_inflect_score"][i] = dbl_sc
        res["f1_ocf_to_ni_ttm"][i] = ocf_ni; res["f1_ocf_to_rev_ttm"][i] = ocf_rv
        res["f1_ocf_to_rev_chg_yoy"][i] = (ocf_rv - p4["ocf_rv"]) if (np.isfinite(ocf_rv) and np.isfinite(p4.get("ocf_rv", np.nan))) else np.nan
        res["f1_fcf_to_rev_ttm"][i] = fcf_rv
        res["f1_fcf_improve_yoy"][i] = (fcf_rv - p4["fcf_rv"]) if (np.isfinite(fcf_rv) and np.isfinite(p4.get("fcf_rv", np.nan))) else np.nan
        res["f1_ar_health_diff"][i] = (ryq - ary) if (np.isfinite(ryq) and np.isfinite(ary)) else np.nan
        res["f1_deduct_ratio"][i] = ded_r; res["f1_roe_ttm"][i] = roe_t
        res["f1_roe_chg_yoy"][i] = (roe_t - p4["roe_t"]) if (np.isfinite(roe_t) and np.isfinite(p4.get("roe_t", np.nan))) else np.nan
        res["f1_neg_goodwill_to_eq"][i] = ngw; res["_fcf_ttm_yuan"][i] = fcf_y
        h_m[(yr, qm)] = {"rt": rt, "cly": cly, "cl_r": cl_r, "pi_r": pi_r, "inv_to": inv_to, "inv_rv": inv_rv,
                         "cip_fa": cip_fa, "cap_rt": cap_rt, "rd_rt": rd_rt, "gs_d": gs_d, "sga_r": sga_r,
                         "gm": gm_q, "opm": opm_q, "ryq": ryq, "dnyq": dnyq, "ocf_rv": ocf_rv, "fcf_rv": fcf_rv, "roe_t": roe_t}

    out = pd.DataFrame({"code": codes, "avail_idx": df["avail_idx"].to_numpy(np.int32)})
    for k, v in res.items(): out[k] = v
    del df; gc.collect()
    return out
