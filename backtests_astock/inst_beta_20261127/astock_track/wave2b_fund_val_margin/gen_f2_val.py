#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""gen_f2_val.py: 48 D8-compliant Valuation, G1/G3 PEG & SW OLS Residual factors (Streaming RSS < 950MB)."""
from __future__ import annotations
import os, sys, gc, json, time, argparse
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_2b import ROOT, DATA, get_eval_slice, cs_rank_pct, within_sw_rank_pct, register_factors, check_mem

CN10Y_P1 = f"{ROOT}/output/china_policy_macro_rd027_20261125/data_pillars/pillar1_market_breadth_daily.parquet"
CN10Y_BZU = f"{ROOT}/sim-portfolio/backtests_astock2/china_policy_macro_rd027/raw_cache/bond_zh_us_rate.parquet"

def _load_cn10y(dates_e: np.ndarray, cutoff: str) -> np.ndarray:
    p1 = pd.read_parquet(CN10Y_P1, columns=["date", "cn10y_eod"])
    p1["dt"] = pd.to_datetime(p1["date"]).dt.strftime("%Y-%m-%d")
    p1 = p1[(p1["dt"] < cutoff) & p1["cn10y_eod"].notna()][["dt", "cn10y_eod"]]
    bzu = pd.read_parquet(CN10Y_BZU, columns=["日期", "中国国债收益率10年"]).rename(columns={"中国国债收益率10年": "cn10y_eod"})
    bzu["dt"] = pd.to_datetime(bzu["日期"]).dt.strftime("%Y-%m-%d")
    bzu = bzu[(bzu["dt"] < cutoff) & bzu["cn10y_eod"].notna()][["dt", "cn10y_eod"]]
    comb = pd.concat([p1, bzu], ignore_index=True).drop_duplicates("dt", keep="first").sort_values("dt")
    comb["ts"] = pd.to_datetime(comb["dt"])
    cal = pd.DataFrame({"prev_ts": pd.to_datetime([str(d) for d in dates_e]) - pd.Timedelta(days=1)})
    return pd.merge_asof(cal, comb[["ts", "cn10y_eod"]], left_on="prev_ts", right_on="ts", direction="backward")["cn10y_eod"].ffill().fillna(2.5).to_numpy(np.float32) / 100.0

def _rolling_hist_pct_chunked(mat_full: np.ndarray, i0: int, w: int = 750, min_p: int = 120) -> np.ndarray:
    T_all, N = mat_full.shape
    out = np.full((T_all - i0, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, 1000):
        c1 = min(c0 + 1000, N)
        out[:, c0:c1] = (1.0 - pd.DataFrame(mat_full[:, c0:c1]).rolling(w, min_periods=min_p).rank(pct=True).values[i0:]).astype(np.float32)
    return out

def _ols_resid(y_e, x_list, active, sw2_e=None, unk2=-1):
    T_e, N = y_e.shape
    out = np.full((T_e, N), np.nan, dtype=np.float32)
    for t in range(T_e):
        m = active[t] & np.isfinite(y_e[t])
        for xm in x_list: m &= np.isfinite(xm[t])
        if sw2_e is not None: m &= (sw2_e[t] != unk2)
        cols = np.flatnonzero(m)
        if len(cols) < 50: continue
        y = np.clip(y_e[t, cols].astype(np.float64), *np.quantile(y_e[t, cols].astype(np.float64), [0.01, 0.99]))
        X = np.column_stack([np.clip(xm[t, cols].astype(np.float64), *np.quantile(xm[t, cols].astype(np.float64), [0.01, 0.99])) for xm in x_list])
        if sw2_e is not None:
            df_d = pd.DataFrame(np.column_stack([y, X])); df_d["g"] = sw2_e[t, cols]
            keep = (df_d.groupby("g")[0].transform("count").to_numpy() >= 3)
            if keep.sum() < 40: continue
            dm = (df_d.iloc[:, :-1] - df_d.groupby("g").transform("mean")).to_numpy()[keep]
            beta, _, _, _ = np.linalg.lstsq(dm[:, 1:], dm[:, 0], rcond=None)
            out[t, cols[keep]] = (dm[:, 0] - dm[:, 1:] @ beta).astype(np.float32)
        else:
            Xi = np.column_stack([np.ones(len(y)), X])
            beta, _, _, _ = np.linalg.lstsq(Xi, y, rcond=None)
            out[t, cols] = (y - Xi @ beta).astype(np.float32)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    ap.add_argument("--mmap-dir", required=True)
    args = ap.parse_args()
    t0, mdir = time.time(), args.mmap_dir
    rdir, fdir = f"{mdir}/raw", f"{mdir}/factors"
    dates_all, _, codes, i0, T_all, T_e = get_eval_slice(mdir)
    N = len(codes); dates_e = dates_all[i0:]
    trad_e = np.load(f"{rdir}/tradable_T.npy", mmap_mode="r")[i0:].copy()
    sw2_e = np.load(f"{rdir}/sw_l2.npy", mmap_mode="r")[i0:].copy()
    sw3_e = np.load(f"{rdir}/sw_l3.npy", mmap_mode="r")[i0:].copy()
    with open(f"{rdir}/sw_vocab.json", encoding="utf-8") as f: vocab = json.load(f)
    unk2, unk3 = vocab["unk2"], vocab["unk3"]

    items = []
    def _save(k, arr):
        np.save(f"{fdir}/{k}.npy", np.asarray(arr, dtype=np.float32))
        items.append({"factor": k, "kind": "valuation_peg"})

    def _inv(fname: str, lo=-0.5, hi=0.5, pos=False):
        arr = np.load(f"{rdir}/{fname}.npy")
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(np.isfinite(arr) & ((arr > 0) if pos else (arr != 0)), 1.0 / arr, np.nan)
        del arr
        return np.clip(v, lo, hi).astype(np.float32)

    for col_raw, fn_base, lo, hi, pos in [("peTTM", "ep_ttm", -0.5, 0.5, False), ("pbMRQ", "bp_mrq", -0.5, 2.0, False), ("psTTM", "sp_ttm", 0.0, 5.0, True)]:
        fv = _inv(col_raw, lo, hi, pos)
        _save(f"f2_{fn_base}", fv[i0:])
        if fn_base == "ep_ttm":
            _save("f2_ep_ttm_chg_20d", (fv[i0:] - fv[i0 - 20: T_all - 20]).astype(np.float32))
            _save("f2_ep_ttm_chg_60d", (fv[i0:] - fv[i0 - 60: T_all - 60]).astype(np.float32))
        _save(f"f2_{fn_base}_pct_3y", _rolling_hist_pct_chunked(fv, i0))
        del fv; gc.collect()

    _save("f2_cfp_ttm", _inv("pcfNcfTTM", -1.0, 1.0)[i0:])
    _save("f2_ep_pit", _inv("peTTM_pit", -0.5, 0.5)[i0:])
    gc.collect()

    # PEG G3 & G1
    ep_e = np.load(f"{fdir}/f2_ep_ttm.npy")
    dnp_yoy = np.load(f"{fdir}/f1_deduct_np_yoy_q.npy") * 100.0

    pred = pd.read_parquet(f"{DATA}/a_earnings_preannounce_pit_2015_2026.parquet",
                           columns=["SECURITY_CODE", "NOTICE_DATE", "REPORT_DATE", "PREDICT_FINANCE", "PREDICT_TYPE", "ADD_AMP_LOWER", "ADD_AMP_UPPER"])
    pred["c6"] = pred["SECURITY_CODE"].astype(str).str.zfill(6)
    pred["ntc"] = pd.to_datetime(pred["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    pred = pred[(pred["ntc"] <= args.cutoff) & pred["PREDICT_FINANCE"].isin(["归属于上市公司股东的净利润", "净利润", "扣除非经常性损益后的净利润"])].copy()
    pred["ai"] = np.searchsorted(dates_all, pred["ntc"].to_numpy(dtype="<U10"), side="right")
    pred = pred[(pred["ai"] < T_all) & pred["PREDICT_TYPE"].isin(["预增", "略增", "扭亏", "续盈"])].copy()
    pred["amp"] = ((pred["ADD_AMP_LOWER"] + pred["ADD_AMP_UPPER"]) / 2.0).fillna(pred["ADD_AMP_LOWER"]).fillna(pred["ADD_AMP_UPPER"])
    pred = pred.sort_values(["c6", "ai", "REPORT_DATE"]).drop_duplicates(["c6", "ai"], keep="last")
    g1_full = np.full((T_all, N), np.nan, dtype=np.float32); c6_j = {str(c): j for j, c in enumerate(codes)}
    for c6, g in pred.groupby("c6", sort=False):
        j = c6_j.get(c6)
        if j is None: continue
        ais, amps = g["ai"].to_numpy(np.int32), g["amp"].to_numpy(np.float32)
        for k in range(len(ais)):
            hi = min(ais[k + 1] if k + 1 < len(ais) else T_all, ais[k] + 90)
            if np.isfinite(amps[k]) and amps[k] >= 5.0: g1_full[ais[k]:hi, j] = amps[k]
    g1_e = g1_full[i0:]; del pred, g1_full; gc.collect()

    g3c = np.clip(dnp_yoy, 1.0, 300.0); g1c = np.where(np.isfinite(g1_e), np.clip(g1_e, 5.0, 300.0), g3c)
    pg3 = np.where((ep_e > 0) & np.isfinite(dnp_yoy), np.clip((g3c * ep_e) / 100.0, 0.0, 20.0), np.nan).astype(np.float32)
    pg1 = np.where((ep_e > 0) & np.isfinite(g1c), np.clip((g1c * ep_e) / 100.0, 0.0, 20.0), np.nan).astype(np.float32)
    del g1_e, g1c, g3c; gc.collect()

    _save("f2_peg_g3_inv", pg3)
    _save("f2_peg_g3_raw_neg", np.where(pg3 > 0, -np.clip(1.0 / pg3, 0.05, 15.0), np.nan))
    _save("f2_peg_g1_inv", pg1)
    _save("f2_peg_g1_raw_neg", np.where(pg1 > 0, -np.clip(1.0 / pg1, 0.05, 15.0), np.nan))
    p60 = np.full((T_e, N), np.nan, dtype=np.float32); p60[60:] = pg3[:-60]
    _save("f2_peg_g3_chg_qoq", pg3 - p60); del p60; gc.collect()

    sp_e = np.load(f"{fdir}/f2_sp_ttm.npy")
    rev_yoy = np.load(f"{fdir}/f1_rev_yoy_q.npy") * 100.0
    _save("f2_peg_g3_rev_inv", np.where((sp_e > 0) & np.isfinite(rev_yoy), np.clip((np.clip(rev_yoy, 1.0, 300.0) * sp_e) / 100.0, 0.0, 20.0), np.nan))
    ps_e = np.load(f"{rdir}/psTTM.npy", mmap_mode="r")[i0:]
    _save("f2_rev_vs_ps_scissors", cs_rank_pct(rev_yoy, trad_e) - cs_rank_pct(np.where(ps_e > 0, ps_e, np.nan), trad_e))
    del ps_e, sp_e; gc.collect()

    pe_e = np.load(f"{rdir}/peTTM.npy", mmap_mode="r")[i0:]
    rev_acc = np.load(f"{fdir}/f1_rev_accel_qoq.npy")
    g_sc = np.where(dnp_yoy >= 50, 3.0 + (rev_acc > 0), np.where(dnp_yoy >= 30, 3.0, np.where(dnp_yoy >= 15, 2.0, np.where(dnp_yoy > 0, 1.0, 0.0))))
    _save("f2_g3_tier_score", np.where(np.isfinite(dnp_yoy) & (pe_e > 0), g_sc / np.log1p(np.maximum(pe_e, 1.0)), np.nan))
    del pe_e, rev_acc, g_sc

    tmv_e = np.load(f"{rdir}/total_mv_yi.npy", mmap_mode="r")[i0:].copy()
    fcf_yuan = np.load(f"{fdir}/_tmp_fcf_ttm_yuan.npy")
    with np.errstate(divide="ignore", invalid="ignore"):
        fcf_y = np.where(np.isfinite(fcf_yuan) & (tmv_e > 0), np.clip(fcf_yuan / (tmv_e * 1e8), -0.5, 0.5), np.nan).astype(np.float32)
    _save("f2_fcf_yield_mv", fcf_y); del fcf_yuan; gc.collect()
    _save("f2_ep_minus_cn10y", ep_e - _load_cn10y(dates_e, args.cutoff)[:, None])

    def _sw_med_diff(mat, sw_m, unk, mp=3):
        out = np.full((T_e, N), np.nan, dtype=np.float32)
        for t in range(T_e):
            cols = np.flatnonzero(trad_e[t] & np.isfinite(mat[t]) & (sw_m[t] != unk))
            if len(cols) < mp: continue
            s = pd.Series(mat[t, cols]).groupby(sw_m[t, cols])
            out[t, cols] = np.where(s.transform("count").to_numpy() >= mp, mat[t, cols] - s.transform("median").to_numpy(), np.nan).astype(np.float32)
        return out

    bp_e = np.load(f"{fdir}/f2_bp_mrq.npy"); sp_e = np.load(f"{fdir}/f2_sp_ttm.npy")
    _save("f2_ep_vs_sw2_med", _sw_med_diff(ep_e, sw2_e, unk2, 4))
    _save("f2_bp_vs_sw2_med", _sw_med_diff(bp_e, sw2_e, unk2, 4))
    _save("f2_sp_vs_sw2_med", _sw_med_diff(sp_e, sw2_e, unk2, 4))
    _save("f2_peg_g3_vs_sw2_med", _sw_med_diff(pg3, sw2_e, unk2, 4))
    _save("f2_ep_vs_sw3_med", _sw_med_diff(ep_e, sw3_e, unk3, 3))
    _save("f2_peg_g3_vs_sw3_med", _sw_med_diff(pg3, sw3_e, unk3, 3))

    log_mv = np.where(tmv_e > 0, np.log(tmv_e), np.nan).astype(np.float32)
    roe_e = np.load(f"{fdir}/f1_roe_ttm.npy"); gm_e = np.load(f"{fdir}/f1_gm_q.npy")
    _save("f2_roic_pb_ols_resid_mkt", _ols_resid(bp_e, [roe_e, log_mv], trad_e))
    _save("f2_roic_pb_ols_resid_sw2", _ols_resid(bp_e, [roe_e, dnp_yoy, log_mv], trad_e, sw2_e, unk2))
    del roe_e, dnp_yoy; gc.collect()
    _save("f2_growth_ps_ols_resid_mkt", _ols_resid(sp_e, [rev_yoy, gm_e, log_mv], trad_e))
    _save("f2_growth_ps_ols_resid_sw2", _ols_resid(sp_e, [rev_yoy, gm_e, log_mv], trad_e, sw2_e, unk2))
    del rev_yoy, gm_e; gc.collect()

    ep_ld = np.full((T_e, N), np.nan, dtype=np.float32)
    for t in range(T_e):
        cols = np.flatnonzero(trad_e[t] & np.isfinite(ep_e[t]) & np.isfinite(tmv_e[t]) & (sw2_e[t] != unk2))
        if len(cols) < 10: continue
        d = pd.DataFrame({"g": sw2_e[t, cols], "mv": tmv_e[t, cols], "ep": ep_e[t, cols]})
        ld_ep = d.loc[d.groupby("g")["mv"].idxmax()].set_index("g")["ep"]
        ep_ld[t, cols] = (d["ep"].to_numpy() - d["g"].map(ld_ep).to_numpy()).astype(np.float32)
    _save("f2_ep_leader_discount_sw2", ep_ld); del ep_ld

    _save("f2_log_total_mv", log_mv); _save("f2_neg_log_total_mv", -log_mv); del log_mv
    mv_pct = cs_rank_pct(tmv_e, trad_e); _save("f2_total_mv_pct_mkt", mv_pct)
    fmv_e = np.load(f"{rdir}/float_mv_yi.npy", mmap_mode="r")[i0:]
    _save("f2_float_to_total_mv", np.where((tmv_e > 0) & (fmv_e > 0), np.clip(fmv_e / tmv_e, 0.0, 1.05), np.nan))
    _save("f2_sweet_cap_p50_p85", np.exp(-0.5 * ((mv_pct - 0.70) / 0.18) ** 2))
    del mv_pct, tmv_e, fmv_e; gc.collect()

    cfp_e = np.load(f"{fdir}/f2_cfp_ttm.npy")
    for col, mat in [("f2_ep_ttm", ep_e), ("f2_bp_mrq", bp_e), ("f2_sp_ttm", sp_e), ("f2_cfp_ttm", cfp_e), ("f2_peg_g3_inv", pg3), ("f2_peg_g1_inv", pg1)]:
        _save(f"{col}_sw2_pct", within_sw_rank_pct(mat, sw2_e, trad_e, unk2, 4))
    for col, mat in [("f2_ep_ttm", ep_e), ("f2_bp_mrq", bp_e), ("f2_sp_ttm", sp_e), ("f2_peg_g3_inv", pg3), ("f2_peg_g1_inv", pg1), ("f2_fcf_yield_mv", fcf_y)]:
        _save(f"{col}_sw3_pct", within_sw_rank_pct(mat, sw3_e, trad_e, unk3, 3))

    register_factors(f"{mdir}/factor_manifest.json", "F2_Valuation_PEG_D8", items)
    check_mem("gen_f2_val")
    print(f"[F2 DONE] count={len(items)}, elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
