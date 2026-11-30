#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Wave 2C Step 1 & Step 2 (Subprocess-Isolated Year-by-Year < 1.1 GB Peak RSS):
Screens 2B+1C candidates, runs 5x +-20% noise perturbation, annual/regime/15-20 guardrail audit.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import multiprocessing as mp
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata

warnings.filterwarnings("ignore")
pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass
assert "yfinance" not in sys.modules and "akshare" not in sys.modules
sys.dont_write_bytecode = True

BASE = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127")
T2 = BASE / "astock2_track"
OUT = T2 / "wave2c_alt_steel"
OUT.mkdir(parents=True, exist_ok=True)
SAMP_DIR = OUT / "_samp_cache"
SAMP_DIR.mkdir(exist_ok=True)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def check_mem(tag: str, limit_mb: float = 1750.0) -> None:
    mb = rss_mb()
    print(f"[MEM] {tag}: RSS={mb:.1f} MB", flush=True)
    if mb > limit_mb:
        raise MemoryError(f"RSS {mb:.1f} MB > {limit_mb} MB at {tag}")


def parse_ann(s: str) -> list[float]:
    try:
        return [float(x) if x is not None else np.nan for x in json.loads(s)]
    except Exception:
        return [np.nan] * 6


def build_step1_candidates() -> pd.DataFrame:
    lb2b = pd.read_csv(T2 / "inst_alt_factors_ic_leaderboard.csv")
    lb1c = pd.read_csv(T2 / "inst_fund_us_ic_leaderboard.csv")
    cat2b = {d["factor"]: d for d in json.load(open(T2 / "inst_alt_factors_catalog.json"))}

    bad_subfams = {"guba", "community", "smart_vs_retail_div", "corp_catalysts", "pre_profit"}
    main_slices = ["ALL", "UNIV_INST_200Y", "UNIV_20CM_CORE"]

    s2b = lb2b[(~lb2b["sub_family"].isin(bad_subfams)) & lb2b["slice"].isin(main_slices) & lb2b["horizon"].isin(["20d", "60d"])].copy()
    ann2b = np.array([parse_ann(x) for x in s2b["annual_ic_list"]])
    s2b["yr_same"] = np.sum((ann2b * np.sign(s2b["ic_oos"]).to_numpy()[:, None]) > 0, axis=1)
    asum = np.nansum(np.abs(ann2b), axis=1); myr = np.nanmax(np.abs(ann2b), axis=1)
    s2b["yr_conc"] = np.where(asum > 1e-6, myr / asum, 1.0)
    p2b = s2b[(s2b["ic_is"] * s2b["ic_oos"] > 0) & (s2b["ic_oos"].abs() >= 0.020)
              & (s2b["valid_days_is"] >= 600) & (s2b["valid_days_oos"] >= 200)
              & (s2b["yr_same"] >= 4) & (s2b["yr_conc"] <= 0.60)].copy()
    p2b["abs_icir"] = p2b["icir_oos"].abs()
    best2b = p2b.sort_values("abs_icir", ascending=False).drop_duplicates("factor")

    quota_2b = {
        "ir_activity": 5, "ir_kw": 4, "reg_tox": 3,
        "lhb_seats": 5, "top10_freeholders": 5,
        "xueqiu": 4, "flash_news_pit": 3,
        "sw_leader_diffusion": 5, "kpl_concept_cluster": 4, "rd050_industry_etf": 4, "rd047_main_theme": 3,
        "board_20cm_30cm_elasticity": 3,
        "rd048b_us_supply_chain": 3, "rd027_pillar3_traffic": 3, "global_commodities": 2, "rd029_nt_rd049_regime": 3,
        "company_name_genes": 2, "listing_age_sector_flags": 2,
    }
    sel_2b = pd.concat([best2b[best2b["sub_family"] == sf].head(k) for sf, k in quota_2b.items()], ignore_index=True)

    s2bj = lb2b[(~lb2b["sub_family"].isin(bad_subfams)) & (lb2b["slice"] == "UNIV_30CM_BJ") & lb2b["horizon"].isin(["20d", "60d"])].copy()
    annbj = np.array([parse_ann(x) for x in s2bj["annual_ic_list"]])
    s2bj["yr_same"] = np.sum((annbj * np.sign(s2bj["ic_oos"]).to_numpy()[:, None]) > 0, axis=1)
    abj = np.nansum(np.abs(annbj), axis=1); mbj = np.nanmax(np.abs(annbj), axis=1)
    s2bj["yr_conc"] = np.where(abj > 1e-6, mbj / abj, 1.0)
    p2bj = s2bj[(s2bj["ic_is"] * s2bj["ic_oos"] > 0) & (s2bj["ic_oos"].abs() >= 0.020)
                & (s2bj["valid_days_is"] >= 600) & (s2bj["valid_days_oos"] >= 200)
                & (s2bj["yr_same"] >= 4) & (s2bj["yr_conc"] <= 0.60)].copy()
    p2bj["abs_icir"] = p2bj["icir_oos"].abs()
    bj_focus = p2bj.sort_values("abs_icir", ascending=False).drop_duplicates("factor")
    bj_focus = bj_focus[bj_focus["factor"].str.contains("bj_|theme|20cm|days_since_inst_buy")].head(6)
    sel_2b = pd.concat([sel_2b, bj_focus], ignore_index=True)

    for mf in ["f4_xq_cov_flag", "f4_xq_inter_20d", "f6_us_lag_20d", "f6_p3_days_since_red",
               "f5_etf_all_concept_cnt_t1", "f5_kpl_cnt_40d", "f3_lhb_days_since_inst_buy",
               "f5_bj_amt_share_t1", "f5_sw2_leader_lag_20d_t1", "f5_kpl_leader_lag_20d_t1",
               "f1_ir_prosperity_ind_rank_60d"]:
        if mf not in set(sel_2b["factor"]):
            cand = best2b[best2b["factor"] == mf]
            if len(cand) > 0:
                sel_2b = pd.concat([sel_2b, cand], ignore_index=True)
    sel_2b = sel_2b.drop_duplicates("factor").reset_index(drop=True)

    s1c = lb1c[lb1c["slice"].isin(main_slices) & lb1c["horizon"].isin(["20d", "60d"])].copy()
    yr_cols = [f"ic_{y}" for y in range(2021, 2027)]
    ann1c = s1c[yr_cols].to_numpy(dtype=float)
    s1c["yr_same"] = np.sum((ann1c * np.sign(s1c["ic_oos_2526"]).to_numpy()[:, None]) > 0, axis=1)
    as1 = np.nansum(np.abs(ann1c), axis=1); my1 = np.nanmax(np.abs(ann1c), axis=1)
    s1c["yr_conc"] = np.where(as1 > 1e-6, my1 / as1, 1.0)
    p1c = s1c[(s1c["ic_is_2124"] * s1c["ic_oos_2526"] > 0) & (s1c["ic_oos_2526"].abs() >= 0.020)
              & (s1c["valid_days_2124"] >= 600) & (s1c["valid_days_2526"] >= 200)
              & (s1c["yr_same"] >= 4) & (s1c["yr_conc"] <= 0.60)].copy()
    p1c["abs_icir"] = p1c["icir_oos_2526"].abs()
    best1c = p1c.sort_values("abs_icir", ascending=False).drop_duplicates("factor")
    quota_1c = {"F5_US_CHAIN_CAPEX_MACRO": 6, "F4_PREANNOUNCE_CATALYST": 5, "F2_QUALITY_INFLECT_ANTITRAP": 4,
                "F6_MUTUAL_FUND_HOLDINGS": 3, "F1_GROWTH_ACCEL": 2, "F3_VALUATION_PEG_ERP": 2}
    sel_1c = pd.concat([best1c[best1c["family"] == fm].head(k) for fm, k in quota_1c.items()], ignore_index=True)

    rows = []
    for _, r in sel_2b.iterrows():
        fn = r["factor"]; cm = cat2b.get(fn, {})
        rows.append({
            "factor": fn, "source": "2B", "family": r["family"], "sub_family": r["sub_family"],
            "lb_slice": r["slice"], "lb_horizon": r["horizon"],
            "lb_is_ic": float(r["ic_is"]), "lb_oos_ic": float(r["ic_oos"]), "lb_oos_icir": float(r["icir_oos"]),
            "direction": 1 if float(r["ic_oos"]) >= 0 else -1,
            "is_long_2015": bool(cm.get("is_long_2015_2026", False)),
            "is_mainboard_only": bool(cm.get("is_mainboard_only", False)),
            "lb_vd_is": int(r["valid_days_is"]), "lb_vd_oos": int(r["valid_days_oos"]),
        })
    for _, r in sel_1c.iterrows():
        fn = r["factor"]
        rows.append({
            "factor": fn, "source": "1C", "family": r["family"], "sub_family": r["family"],
            "lb_slice": r["slice"], "lb_horizon": r["horizon"],
            "lb_is_ic": float(r["ic_is_2124"]), "lb_oos_ic": float(r["ic_oos_2526"]), "lb_oos_icir": float(r["icir_oos_2526"]),
            "direction": 1 if float(r["ic_oos_2526"]) >= 0 else -1,
            "is_long_2015": True, "is_mainboard_only": False,
            "lb_vd_is": int(r["valid_days_2124"]), "lb_vd_oos": int(r["valid_days_2526"]),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "step1_candidates.csv", index=False)
    print(f"[Step1] Selected {len(df)} candidates (2B={(df['source']=='2B').sum()}, 1C={(df['source']=='1C').sum()})", flush=True)
    return df


def choose_eval_scope(r) -> str:
    if r["is_mainboard_only"]:
        return "MAINBOARD_00_60"
    if r["lb_slice"] == "UNIV_30CM_BJ" or "bj_" in r["factor"]:
        return "UNIV_30CM_BJ"
    if r["lb_slice"] in ("ALL", "UNIV_INST_200Y", "UNIV_20CM_CORE"):
        return r["lb_slice"]
    return "ALL"


def make_scopes(u_df: pd.DataFrame) -> dict[str, np.ndarray]:
    bj = u_df["is_bj"].to_numpy() == 1
    cm20 = u_df["is_20cm"].to_numpy() == 1
    mc = u_df["mcap_yi_t1"].to_numpy()
    a20 = u_df["amt20_yi_t1"].to_numpy()
    mb = u_df["c6"].str.startswith(("00", "60")).to_numpy(dtype=bool)
    return {
        "ALL": np.ones(len(u_df), dtype=bool),
        "UNIV_INST_200Y": (~bj) & (mc >= 200.0),
        "UNIV_20CM_CORE": cm20 & (mc >= 100.0),
        "UNIV_30CM_BJ": bj,
        "MAINBOARD_00_60": mb,
        "Main_3e8": (~bj) & (a20 >= 3.0),
    }


def eval_noise_day(x: np.ndarray, y: np.ndarray, ry_unit: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float, float]:
    k = len(x)
    if k < 15 or float(x.max()) <= float(x.min()) + 1e-12:
        return np.nan, np.nan, np.nan, np.nan
    xsd = float(np.std(x))
    if xsd <= 1e-12:
        return np.nan, np.nan, np.nan, np.nan
    kt = max(1, int(np.ceil(k * 0.20)))

    xg = x[:, None] + rng.normal(0.0, 0.20 * xsd, size=(k, 5)).astype(np.float32)
    rxg = np.argsort(np.argsort(xg, axis=0, kind="quicksort"), axis=0).astype(np.float64) + 1.0 - (k + 1.0) / 2.0
    ic_g = float(np.mean((rxg / np.maximum(np.linalg.norm(rxg, axis=0), 1e-9)).T @ ry_unit))
    hi_g = xg >= np.partition(xg, -kt, axis=0)[-kt, :][None, :]
    lo_g = xg <= np.partition(xg, kt - 1, axis=0)[kt - 1, :][None, :]
    ls_g = float(np.mean((hi_g.T @ y) / np.maximum(hi_g.sum(axis=0), 1) - (lo_g.T @ y) / np.maximum(lo_g.sum(axis=0), 1)))

    pct = (rankdata(x, method="average") / float(k)).astype(np.float32)
    xr = pct[:, None] + rng.uniform(-0.20, 0.20, size=(k, 5)).astype(np.float32)
    rxr = np.argsort(np.argsort(xr, axis=0, kind="quicksort"), axis=0).astype(np.float64) + 1.0 - (k + 1.0) / 2.0
    ic_r = float(np.mean((rxr / np.maximum(np.linalg.norm(rxr, axis=0), 1e-9)).T @ ry_unit))
    hi_r = xr >= np.partition(xr, -kt, axis=0)[-kt, :][None, :]
    lo_r = xr <= np.partition(xr, kt - 1, axis=0)[kt - 1, :][None, :]
    ls_r = float(np.mean((hi_r.T @ y) / np.maximum(hi_r.sum(axis=0), 1) - (lo_r.T @ y) / np.maximum(lo_r.sum(axis=0), 1)))
    return ic_g, ls_g, ic_r, ls_r


def _worker_year(yr: str, cands_records: list[dict], out_yr_npz: str, out_samp_npz: str) -> None:
    t_y = time.time()
    n_c = len(cands_records)
    ev_scopes = [choose_eval_scope(r) for r in cands_records]
    signs = np.array([r["direction"] for r in cands_records], dtype=np.float32)
    hzs = [r["lb_horizon"] for r in cands_records]
    idx_2b = [i for i, r in enumerate(cands_records) if r["source"] == "2B"]
    idx_1c = [i for i, r in enumerate(cands_records) if r["source"] == "1C"]
    scope_list = ["ALL", "UNIV_INST_200Y", "UNIV_20CM_CORE", "UNIV_30CM_BJ", "Main_3e8"]
    sc_to_id = {s: i for i, s in enumerate(scope_list)}

    flt = [("dt", ">=", f"{yr}-01-01"), ("dt", "<=", f"{yr}-12-31")]
    u_cols = ["dt", "c6", "is_bj", "is_20cm", "mcap_yi_t1", "amt20_yi_t1",
              "fwd_ret_20d", "fwd_ret_60d", "fwd_ex300_20d", "fwd_ex300_60d"]
    rng = np.random.default_rng(20261127 + int(yr))

    # 1. Load 2B universe for yr
    u2b = pd.read_parquet(T2 / "_cache/univ_full.parquet", columns=u_cols, filters=flt).reset_index(drop=True)
    dts_yr = u2b["dt"].to_numpy(); c6_yr = u2b["c6"].to_numpy()
    uniq_dts, dt_inv = np.unique(dts_yr, return_inverse=True)
    n_dy = len(uniq_dts)
    uniq_c6, c6_inv = np.unique(c6_yr, return_inverse=True)
    n_stk = len(uniq_c6); c6_inv = c6_inv.astype(np.int32)
    scopes_2b = make_scopes(u2b)
    day_rows_2b = [np.flatnonzero(dt_inv == d) for d in range(n_dy)]
    sc_days_2b = {sc: [dr[msk[dr]] for dr in day_rows_2b] for sc, msk in scopes_2b.items()}
    R_2b = {
        "20d": (u2b["fwd_ret_20d"].to_numpy(dtype=np.float32), u2b["fwd_ex300_20d"].to_numpy(dtype=np.float32)),
        "60d": (u2b["fwd_ret_60d"].to_numpy(dtype=np.float32), u2b["fwd_ex300_60d"].to_numpy(dtype=np.float32)),
    }

    samp_d_idx = list(range(0, n_dy, 5))
    samp_rows_2b = np.concatenate([day_rows_2b[d] for d in samp_d_idx])
    n_samp_yr = len(samp_rows_2b)
    s_dt = dts_yr[samp_rows_2b]; s_c6 = c6_yr[samp_rows_2b]
    s_bds = np.cumsum([0] + [len(day_rows_2b[d]) for d in samp_d_idx])
    samp_ranks_yr = np.full((n_c, n_samp_yr), np.nan, dtype=np.float32)
    samp_dt_set = {str(uniq_dts[d]) for d in samp_d_idx}
    key_to_pos = {(str(d), str(c)): i for i, (d, c) in enumerate(zip(s_dt, s_c6))}

    sc_ic_y = np.full((n_c, 5, n_dy), np.nan, dtype=np.float32)
    ev_ic_y = np.full((n_c, n_dy), np.nan, dtype=np.float32)
    ev_ls_y = np.full((n_c, n_dy), np.nan, dtype=np.float32)
    ev_ex_y = np.full((n_c, n_dy), np.nan, dtype=np.float32)
    g_ic_y = np.full((n_c, n_dy), np.nan, dtype=np.float32)
    g_ls_y = np.full((n_c, n_dy), np.nan, dtype=np.float32)
    r_ic_y = np.full((n_c, n_dy), np.nan, dtype=np.float32)
    r_ls_y = np.full((n_c, n_dy), np.nan, dtype=np.float32)
    tot_fin = np.zeros(n_c, dtype=np.int64)
    tot_obs = np.zeros(n_c, dtype=np.int64)
    ac_sum = np.zeros(n_c, dtype=np.float64); ac_cnt = np.zeros(n_c, dtype=np.int32)
    to_sum = np.zeros(n_c, dtype=np.float64); to_cnt = np.zeros(n_c, dtype=np.int32)

    def build_ry_cache(sc_days, R_mp):
        cache = {}
        for sc_nm, d_list in sc_days.items():
            for hz in ("20d", "60d"):
                y_ret, _ = R_mp[hz]
                arr = []
                for d in range(n_dy):
                    loc = d_list[d]
                    if len(loc) < 15:
                        arr.append(None); continue
                    yv = y_ret[loc]; rf = np.isfinite(yv)
                    if rf.sum() < 15:
                        arr.append(None); continue
                    ry = rankdata(yv[rf], method="average"); ry -= ry.mean()
                    ny = np.linalg.norm(ry)
                    arr.append((rf, (ry / ny).astype(np.float64)) if ny > 1e-9 else None)
                cache[(sc_nm, hz)] = arr
        return cache

    def run_source(b_list, fac_path, sc_days, R_mp, ry_cache, c6_i_arr, n_s, s_src_rows, s_dst_pos):
        for b0 in range(0, len(b_list), 35):
            b_idx = b_list[b0:b0 + 35]
            b_cols = [cands_records[i]["factor"] for i in b_idx]
            tbl = pq.read_table(fac_path, columns=b_cols, filters=flt, use_threads=False)
            X_b = np.column_stack([tbl[c].to_numpy(zero_copy_only=False) for c in b_cols]).astype(np.float32, copy=False)
            del tbl; pa.default_memory_pool().release_unused()

            for lj, ci in enumerate(b_idx):
                sign = float(signs[ci]); hz = hzs[ci]; ev_sc = ev_scopes[ci]
                x_all = X_b[:, lj] * sign; y_ret, y_ex3 = R_mp[hz]

                tmp_s = np.full(n_samp_yr, np.nan, dtype=np.float32)
                tmp_s[s_dst_pos] = X_b[s_src_rows, lj]
                for dk in range(len(samp_d_idx)):
                    sa, sb = int(s_bds[dk]), int(s_bds[dk + 1])
                    xv = tmp_s[sa:sb]; ok = np.isfinite(xv)
                    if ok.sum() >= 15:
                        rk = np.full(sb - sa, np.nan, dtype=np.float32)
                        rk[ok] = (rankdata(xv[ok], method="average") / float(ok.sum())).astype(np.float32)
                        samp_ranks_yr[ci, sa:sb] = rk

                for sc_nm, si_id in sc_to_id.items():
                    s_days = sc_days[sc_nm]; rc = ry_cache[(sc_nm, hz)]
                    for d in range(n_dy):
                        r_info = rc[d]
                        if r_info is None: continue
                        rf, ry_u = r_info; loc = s_days[d]; xv = x_all[loc]; fx = np.isfinite(xv)
                        if fx.all() and rf.all():
                            rx = rankdata(xv, method="average"); rx -= rx.mean(); nx = np.linalg.norm(rx)
                            if nx > 1e-9: sc_ic_y[ci, si_id, d] = float(np.dot(rx / nx, ry_u))
                        else:
                            m = fx & rf
                            if m.sum() >= 15:
                                rx = rankdata(xv[m]); rx -= rx.mean(); nx = np.linalg.norm(rx)
                                ry = rankdata(y_ret[loc[m]]); ry -= ry.mean(); ny = np.linalg.norm(ry)
                                if nx > 1e-9 and ny > 1e-9: sc_ic_y[ci, si_id, d] = float(np.dot(rx / nx, ry / ny))

                ev_days = sc_days[ev_sc]; rc_ev = ry_cache[(ev_sc, hz)]
                prev_rk_vec = None; prev_t20 = None
                for d in range(n_dy):
                    loc = ev_days[d]; tot_obs[ci] += len(loc)
                    if len(loc) < 15:
                        if d % 5 == 0: prev_rk_vec = None; prev_t20 = None
                        continue
                    xv_raw, yv, ev_v = x_all[loc], y_ret[loc], y_ex3[loc]
                    fx = np.isfinite(xv_raw); tot_fin[ci] += int(fx.sum())
                    r_info = rc_ev[d]
                    if r_info is not None:
                        rf, ry_u_full = r_info
                        m = fx & rf & np.isfinite(ev_v)
                        if m.sum() >= 15:
                            xm, ym, em = xv_raw[m], yv[m], ev_v[m]
                            rx = rankdata(xm, method="average"); rx -= rx.mean(); nx = np.linalg.norm(rx)
                            if m.sum() == rf.sum():
                                ry_u = ry_u_full
                            else:
                                ry = rankdata(ym, method="average"); ry -= ry.mean()
                                ry_u = ry / (np.linalg.norm(ry) + 1e-12)
                            if nx > 1e-9:
                                ic_v = float(np.dot(rx / nx, ry_u))
                                ev_ic_y[ci, d] = ic_v
                                q20, q80 = np.percentile(xm, [20.0, 80.0])
                                xmax, xmin = float(xm.max()), float(xm.min())
                                if xmax > xmin + 1e-12:
                                    tm = (xm >= q80) if q80 > q20 + 1e-12 else ((xm > q20) if xmax > q20 + 1e-12 else (xm >= q80))
                                    bm = (xm <= q20) if q80 > q20 + 1e-12 else ((xm <= q20) if xmax > q20 + 1e-12 else (xm < q80))
                                    if tm.sum() >= 2 and bm.sum() >= 2:
                                        ev_ls_y[ci, d] = float(ym[tm].mean() - ym[bm].mean())
                                        ev_ex_y[ci, d] = float(em[tm].mean())
                                if (d % 2 == 0):
                                    g_ic_y[ci, d], g_ls_y[ci, d], r_ic_y[ci, d], r_ls_y[ci, d] = eval_noise_day(xm, ym, ry_u, rng)

                    if (d % 5 == 0) and fx.sum() >= 20:
                        rk_d = (rankdata(xv_raw[fx], method="average") / float(fx.sum())).astype(np.float32)
                        sids = c6_i_arr[loc[fx]]
                        cur_vec = np.full(n_s, np.nan, dtype=np.float32); cur_vec[sids] = rk_d
                        cur_t20 = set(sids[rk_d >= 0.80].tolist())
                        if prev_rk_vec is not None:
                            both = np.isfinite(prev_rk_vec) & np.isfinite(cur_vec)
                            if both.sum() >= 20:
                                a, b = prev_rk_vec[both], cur_vec[both]; sa, sb = a.std(), b.std()
                                if sa > 1e-4 and sb > 1e-4:
                                    ac_sum[ci] += float(np.dot(a - a.mean(), b - b.mean()) / (len(a) * sa * sb)); ac_cnt[ci] += 1
                            if prev_t20 and len(cur_t20) >= 3:
                                to_sum[ci] += 1.0 - len(prev_t20 & cur_t20) / float(len(cur_t20)); to_cnt[ci] += 1
                        prev_rk_vec = cur_vec; prev_t20 = cur_t20
            del X_b; gc.collect()

    ry_2b = build_ry_cache(sc_days_2b, R_2b)
    run_source(idx_2b, T2 / "inst_alt_factors_500_pit.parquet", sc_days_2b, R_2b, ry_2b, c6_inv, n_stk, samp_rows_2b, np.arange(n_samp_yr, dtype=np.int32))
    del u2b, dts_yr, c6_yr, scopes_2b, day_rows_2b, sc_days_2b, R_2b, ry_2b, c6_inv, uniq_c6, samp_rows_2b
    pa.default_memory_pool().release_unused(); gc.collect()

    # 2. Load 1C universe for yr
    u1c = pd.read_parquet(T2 / "_cache_1c/univ_full.parquet", columns=u_cols, filters=flt).reset_index(drop=True)
    d1c = u1c["dt"].to_numpy(); c1c = u1c["c6"].to_numpy()
    _, dt_inv1c = np.unique(d1c, return_inverse=True)
    uc1c, c6_inv1c = np.unique(c1c, return_inverse=True); c6_inv1c = c6_inv1c.astype(np.int32)
    sc1c = make_scopes(u1c)
    dr1c = [np.flatnonzero(dt_inv1c == d) for d in range(n_dy)]
    sc_days_1c = {sc: [dr[msk[dr]] for dr in dr1c] for sc, msk in sc1c.items()}
    R_1c = {
        "20d": (u1c["fwd_ret_20d"].to_numpy(dtype=np.float32), u1c["fwd_ex300_20d"].to_numpy(dtype=np.float32)),
        "60d": (u1c["fwd_ret_60d"].to_numpy(dtype=np.float32), u1c["fwd_ex300_60d"].to_numpy(dtype=np.float32)),
    }
    cand_r1c = np.flatnonzero(np.isin(d1c, list(samp_dt_set)))
    src_l, dst_l = [], []
    for ri in cand_r1c:
        p = key_to_pos.get((str(d1c[ri]), str(c1c[ri])))
        if p is not None: src_l.append(ri); dst_l.append(p)
    ry_1c = build_ry_cache(sc_days_1c, R_1c)
    run_source(idx_1c, T2 / "inst_fund_us_factors_2015_2026_pit.parquet", sc_days_1c, R_1c, ry_1c, c6_inv1c, len(uc1c),
               np.array(src_l, dtype=np.int32), np.array(dst_l, dtype=np.int32))
    del u1c, d1c, c1c, sc1c, dr1c, sc_days_1c, R_1c, ry_1c, uc1c, c6_inv1c, key_to_pos
    pa.default_memory_pool().release_unused(); gc.collect()

    np.savez_compressed(out_samp_npz, samp_ranks=samp_ranks_yr, samp_dt=s_dt, samp_c6=s_c6)
    np.savez_compressed(
        out_yr_npz,
        dts=uniq_dts, sc_ic=sc_ic_y, ev_ic=ev_ic_y, ev_ls=ev_ls_y, ev_ex=ev_ex_y,
        g_ic=g_ic_y, g_ls=g_ls_y, r_ic=r_ic_y, r_ls=r_ls_y,
        tot_fin=tot_fin, tot_obs=tot_obs, ac_sum=ac_sum, ac_cnt=ac_cnt, to_sum=to_sum, to_cnt=to_cnt,
    )
    check_mem(f"Worker {yr} ({time.time()-t_y:.1f}s)")


def _worker_guardrail_1520(cands_records: list[dict], out_15_npz: str) -> None:
    t0 = time.time()
    n_c = len(cands_records)
    ev_scopes = [choose_eval_scope(r) for r in cands_records]
    signs = np.array([r["direction"] for r in cands_records], dtype=np.float32)
    hzs = [r["lb_horizon"] for r in cands_records]
    p2b_long = T2 / "inst_alt_factors_long_2015_2026_pit.parquet"
    p1c_all = T2 / "inst_fund_us_factors_2015_2026_pit.parquet"
    long_2b_cols = set(pq.ParquetFile(p2b_long).schema_arrow.names)

    idx_2b_l = [i for i, r in enumerate(cands_records) if r["source"] == "2B" and r["factor"] in long_2b_cols]
    idx_1c = [i for i, r in enumerate(cands_records) if r["source"] == "1C"]
    ic15_sum = np.zeros(n_c, dtype=np.float64)
    ic15_cnt = np.zeros(n_c, dtype=np.int32)

    for src_tag, idx_s, univ_p, fac_p in [
        ("2B", idx_2b_l, T2 / "_cache/univ_full.parquet", p2b_long),
        ("1C", idx_1c, T2 / "_cache_1c/univ_full.parquet", p1c_all),
    ]:
        if not idx_s: continue
        for yr15 in ("2015", "2016", "2017", "2018", "2019", "2020"):
            flt15 = [("dt", ">=", f"{yr15}-01-01"), ("dt", "<=", f"{yr15}-12-31")]
            u15 = pd.read_parquet(univ_p, columns=["dt", "c6", "is_bj", "is_20cm", "mcap_yi_t1", "amt20_yi_t1", "fwd_ret_20d", "fwd_ret_60d"], filters=flt15).reset_index(drop=True)
            _, inv15 = np.unique(u15["dt"].to_numpy(), return_inverse=True)
            n_d15 = int(inv15.max()) + 1
            dr15 = [np.flatnonzero(inv15 == d) for d in range(n_d15)]
            sc15 = make_scopes(u15)
            sc15_rows = {sc: [dr[msk[dr]] for dr in dr15] for sc, msk in sc15.items() if sc != "Main_3e8"}
            R15 = {"20d": u15["fwd_ret_20d"].to_numpy(dtype=np.float32), "60d": u15["fwd_ret_60d"].to_numpy(dtype=np.float32)}
            del u15, sc15, dr15; gc.collect()

            for b0 in range(0, len(idx_s), 20):
                b_idx = idx_s[b0:b0 + 20]
                bcols = [cands_records[i]["factor"] for i in b_idx]
                t15 = pq.read_table(fac_p, columns=bcols, filters=flt15, use_threads=False)
                X15 = np.column_stack([t15[c].to_numpy(zero_copy_only=False) for c in bcols]).astype(np.float32, copy=False)
                del t15; pa.default_memory_pool().release_unused()

                for lj, ci in enumerate(b_idx):
                    ev_sc = ev_scopes[ci]
                    if ev_sc == "UNIV_30CM_BJ": continue
                    x15 = X15[:, lj] * float(signs[ci]); y15 = R15[hzs[ci]]
                    for loc in sc15_rows[ev_sc]:
                        if len(loc) < 15: continue
                        m = np.isfinite(x15[loc]) & np.isfinite(y15[loc])
                        if m.sum() >= 15:
                            rx = rankdata(x15[loc][m]); rx -= rx.mean(); nx = np.linalg.norm(rx)
                            ry = rankdata(y15[loc][m]); ry -= ry.mean(); ny = np.linalg.norm(ry)
                            if nx > 1e-9 and ny > 1e-9:
                                ic15_sum[ci] += float(np.dot(rx / nx, ry / ny)); ic15_cnt[ci] += 1
                del X15; gc.collect()
            del sc15_rows, R15; gc.collect()
    np.savez(out_15_npz, ic15_sum=ic15_sum, ic15_cnt=ic15_cnt)
    check_mem(f"Guardrail 15-20 ({time.time()-t0:.1f}s)")


def main():
    t0 = time.time()
    cands = build_step1_candidates()
    cands_rec = cands.to_dict("records")
    n_c = len(cands)
    ctx = mp.get_context("spawn")

    yr_npzs = []
    for yr in ("2021", "2022", "2023", "2024", "2025", "2026"):
        yp = SAMP_DIR / f"yr_eval_{yr}.npz"
        sp = SAMP_DIR / f"samp_{yr}.npz"
        if not (yp.exists() and sp.exists()):
            p = ctx.Process(target=_worker_year, args=(yr, cands_rec, str(yp), str(sp)))
            p.start(); p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"Worker {yr} failed exitcode={p.exitcode}")
        else:
            print(f"[Step2] Reusing cached {yp.name}", flush=True)
        yr_npzs.append(yp)

    g15_p = SAMP_DIR / "guardrail_1520.npz"
    pg = ctx.Process(target=_worker_guardrail_1520, args=(cands_rec, str(g15_p)))
    pg.start(); pg.join()
    if pg.exitcode != 0:
        raise RuntimeError(f"Guardrail worker failed exitcode={pg.exitcode}")

    # Assemble results (< 20 MB in parent process)
    reg = pd.read_parquet(T2 / "beta_regimes_2015_2026_pit.parquet",
                          columns=["date", "driver_regime_t1", "pace_regime_t1", "is_beta_on_t1"]).rename(columns={"date": "dt"})
    drv_map = dict(zip(reg["dt"], reg["driver_regime_t1"].fillna("")))
    pace_map = dict(zip(reg["dt"], reg["pace_regime_t1"].fillna("")))
    beta_map = dict(zip(reg["dt"], reg["is_beta_on_t1"].fillna(0).astype(int)))
    del reg

    all_dts = []
    sc_l, ev_ic_l, ev_ls_l, ev_ex_l = [], [], [], []
    g_ic_l, g_ls_l, r_ic_l, r_ls_l = [], [], [], []
    tot_fin = np.zeros(n_c, dtype=np.int64); tot_obs = np.zeros(n_c, dtype=np.int64)
    ac_sum = np.zeros(n_c, dtype=np.float64); ac_cnt = np.zeros(n_c, dtype=np.int32)
    to_sum = np.zeros(n_c, dtype=np.float64); to_cnt = np.zeros(n_c, dtype=np.int32)

    for yp in yr_npzs:
        with np.load(yp, allow_pickle=True) as d:
            all_dts.extend([str(x) for x in d["dts"]])
            sc_l.append(d["sc_ic"]); ev_ic_l.append(d["ev_ic"]); ev_ls_l.append(d["ev_ls"]); ev_ex_l.append(d["ev_ex"])
            g_ic_l.append(d["g_ic"]); g_ls_l.append(d["g_ls"]); r_ic_l.append(d["r_ic"]); r_ls_l.append(d["r_ls"])
            tot_fin += d["tot_fin"]; tot_obs += d["tot_obs"]
            ac_sum += d["ac_sum"]; ac_cnt += d["ac_cnt"]; to_sum += d["to_sum"]; to_cnt += d["to_cnt"]

    with np.load(g15_p) as d15:
        ic15_sum = d15["ic15_sum"]; ic15_cnt = d15["ic15_cnt"]

    all_dts_arr = np.array(all_dts)
    yr_d = np.array([int(d[:4]) for d in all_dts_arr])
    is_d = yr_d <= 2024; oos_d = yr_d >= 2025
    drv_d = np.array([drv_map.get(d, "") for d in all_dts_arr])
    pace_d = np.array([pace_map.get(d, "") for d in all_dts_arr])
    beta_d = np.array([beta_map.get(d, 0) for d in all_dts_arr]) == 1

    sc_ic_all = np.concatenate(sc_l, axis=2)
    ev_ic_all = np.concatenate(ev_ic_l, axis=1); ev_ls_all = np.concatenate(ev_ls_l, axis=1); ev_ex_all = np.concatenate(ev_ex_l, axis=1)
    g_ic_all = np.concatenate(g_ic_l, axis=1); g_ls_all = np.concatenate(g_ls_l, axis=1)
    r_ic_all = np.concatenate(r_ic_l, axis=1); r_ls_all = np.concatenate(r_ls_l, axis=1)

    scope_list = ["ALL", "UNIV_INST_200Y", "UNIV_20CM_CORE", "UNIV_30CM_BJ", "Main_3e8"]
    audit_rows = []
    for ci in range(n_c):
        rec = cands.loc[ci].to_dict()
        rec["eval_scope"] = choose_eval_scope(rec)
        for si_id, sc_nm in enumerate(scope_list):
            ic_d = sc_ic_all[ci, si_id]
            v_is = ic_d[is_d]; v_is = v_is[np.isfinite(v_is)]
            v_oo = ic_d[oos_d]; v_oo = v_oo[np.isfinite(v_oo)]
            rec[f"{sc_nm}_IS_IC"] = round(float(v_is.mean()), 5) if len(v_is) >= 30 else np.nan
            rec[f"{sc_nm}_OOS_IC"] = round(float(v_oo.mean()), 5) if len(v_oo) >= 30 else np.nan
            rec[f"{sc_nm}_OOS_ICIR"] = round(float(v_oo.mean() / (v_oo.std(ddof=1) + 1e-9)), 4) if len(v_oo) >= 30 else np.nan

        ic_s = ev_ic_all[ci]; ls_s = ev_ls_all[ci]; ex_s = ev_ex_all[ci]
        v_all = ic_s[np.isfinite(ic_s)]
        v_is = ic_s[is_d]; v_is = v_is[np.isfinite(v_is)]
        v_oo = ic_s[oos_d]; v_oo = v_oo[np.isfinite(v_oo)]
        ls_oo = ls_s[oos_d]; ls_oo = ls_oo[np.isfinite(ls_oo)]
        ex_oo = ex_s[oos_d]; ex_oo = ex_oo[np.isfinite(ex_oo)]
        ls_5y = ls_s[np.isfinite(ls_s)]

        rec["ev_cov_rate"] = round(float(tot_fin[ci]) / max(1, int(tot_obs[ci])), 4)
        rec["ev_5Y_IC"] = round(float(v_all.mean()), 5) if len(v_all) else np.nan
        rec["ev_IS_IC"] = round(float(v_is.mean()), 5) if len(v_is) else np.nan
        rec["ev_OOS_IC"] = round(float(v_oo.mean()), 5) if len(v_oo) else np.nan
        rec["ev_OOS_ICIR"] = round(float(v_oo.mean() / (v_oo.std(ddof=1) + 1e-9)), 4) if len(v_oo) >= 30 else np.nan
        rec["ev_5Y_LS_pct"] = round(float(ls_5y.mean() * 100.0), 3) if len(ls_5y) else np.nan
        rec["ev_OOS_LS_pct"] = round(float(ls_oo.mean() * 100.0), 3) if len(ls_oo) else np.nan
        rec["ev_OOS_Ex300_pct"] = round(float(ex_oo.mean() * 100.0), 3) if len(ex_oo) else np.nan
        rec["rank_autocorr_5d"] = round(float(ac_sum[ci] / ac_cnt[ci]), 4) if ac_cnt[ci] >= 10 else np.nan
        rec["top20_turnover_5d"] = round(float(to_sum[ci] / to_cnt[ci]), 4) if to_cnt[ci] >= 10 else np.nan

        yr_ics = []
        for yy in range(2021, 2027):
            vy = ic_s[yr_d == yy]; vy = vy[np.isfinite(vy)]
            yic = float(vy.mean()) if len(vy) >= 15 else np.nan
            rec[f"IC_{yy}"] = round(yic, 5) if np.isfinite(yic) else np.nan
            yr_ics.append(yic)
        fin_yrs = [x for x in yr_ics if np.isfinite(x)]
        rec["pos_yrs"] = int(sum(1 for x in fin_yrs if x > 0))
        rec["n_yrs"] = len(fin_yrs)
        rec["worst_yr_IC"] = round(float(min(fin_yrs)), 5) if fin_yrs else np.nan
        psum = sum(max(0.0, x) for x in fin_yrs)
        rec["yr_conc"] = round(float(max(fin_yrs) / psum), 3) if (fin_yrs and psum > 1e-6) else 1.0

        nm_d = np.isfinite(g_ic_all[ci]) & np.isfinite(ic_s)
        if nm_d.sum() >= 30:
            c_ic_m, c_ls_m = float(np.nanmean(ic_s[nm_d])), float(np.nanmean(ls_s[nm_d]))
            rec["gauss20_ic_ret"] = round(float(np.nanmean(g_ic_all[ci, nm_d])) / c_ic_m, 4) if c_ic_m > 0.003 else np.nan
            rec["gauss20_ls_ret"] = round(float(np.nanmean(g_ls_all[ci, nm_d])) / c_ls_m, 4) if c_ls_m > 0.0005 else np.nan
            rec["rank20_ic_ret"] = round(float(np.nanmean(r_ic_all[ci, nm_d])) / c_ic_m, 4) if c_ic_m > 0.003 else np.nan
            rec["rank20_ls_ret"] = round(float(np.nanmean(r_ls_all[ci, nm_d])) / c_ls_m, 4) if c_ls_m > 0.0005 else np.nan
        else:
            rec["gauss20_ic_ret"] = rec["gauss20_ls_ret"] = rec["rank20_ic_ret"] = rec["rank20_ls_ret"] = np.nan

        drv_vals = {}
        for dk in ("POLICY_LIQUIDITY", "INDUSTRY_CYCLE", "DUAL_ENGINE", "NON_BETA"):
            vd = ic_s[drv_d == dk]; vd = vd[np.isfinite(vd)]
            val = float(vd.mean()) if len(vd) >= 20 else np.nan
            rec[f"DRV_{dk}_IC"] = round(val, 5) if np.isfinite(val) else np.nan
            if np.isfinite(val): drv_vals[dk] = val
        rec["best_drv"] = max(drv_vals, key=drv_vals.get) if drv_vals else ""
        rec["worst_drv"] = min(drv_vals, key=drv_vals.get) if drv_vals else ""
        rec["worst_drv_IC"] = round(drv_vals[rec["worst_drv"]], 5) if drv_vals else np.nan

        pace_vals = {}
        for pk in ("SURGE_WEEK1", "MANIA_BULL", "SLOW_TREND_BULL", "DEFENSIVE_FLAT"):
            vp = ic_s[pace_d == pk]; vp = vp[np.isfinite(vp)]
            val = float(vp.mean()) if len(vp) >= 15 else np.nan
            rec[f"PACE_{pk}_IC"] = round(val, 5) if np.isfinite(val) else np.nan
            if np.isfinite(val): pace_vals[pk] = val
        rec["best_pace"] = max(pace_vals, key=pace_vals.get) if pace_vals else ""
        rec["worst_pace_IC"] = round(min(pace_vals.values()), 5) if pace_vals else np.nan
        vb = ic_s[beta_d]; vb = vb[np.isfinite(vb)]
        rec["BETA_ON_IC"] = round(float(vb.mean()), 5) if len(vb) >= 30 else np.nan
        rec["IC_1520"] = round(float(ic15_sum[ci] / ic15_cnt[ci]), 5) if ic15_cnt[ci] >= 50 else np.nan
        audit_rows.append(rec)

    df_out = pd.DataFrame(audit_rows)
    df_out.to_csv(OUT / "step2_candidates_audit.csv", index=False)
    print(f"[Step2 DONE] {len(df_out)} factors audited in {time.time()-t0:.1f}s | Parent RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
