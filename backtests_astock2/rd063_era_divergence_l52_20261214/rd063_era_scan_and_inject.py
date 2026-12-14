import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/rd063_era_divergence_l52_20261214"
for _p in (str(OUT_DIR), str(ROOT / "sim-portfolio/l51_factor_lab"),
           str(ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"),
           str(ROOT / "sim-portfolio/backtests_astock2/rd062_mainline_master_l52_20261214")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import l51_lab_core as core  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402
import stage1_experiments as exp_lib  # noqa: E402
import rd063_daily_l2_builder as dl2b  # noqa: E402


def _to_80bps(r30: np.ndarray) -> np.ndarray:
    cb30, cs30 = calc_fee_rates(30.0)
    cb80, cs80 = calc_fee_rates(80.0)
    f80 = ((1.0 - cs80) / (1.0 - cs30)) * ((1.0 + cb30) / (1.0 + cb80))
    return ((1.0 + r30.astype(np.float64)) * f80 - 1.0) * 100.0


def build_scan_table(df: pd.DataFrame, dl2: pd.DataFrame, base52: dict[str, Any]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Assemble clean non-financial 6-dimension feature matrix + metadata specs (zero fwd_* inputs)."""
    tab: dict[str, np.ndarray] = {}
    raw_cols = [
        ("D1", "lhb_lasa_1d", "pos_gt0"), ("D1", "lhb_lasa_5d", "pos_gt0"), ("D1", "youzi_famous_5d", "pos_gt0"),
        ("D1", "clv", "cont"), ("D1", "upper_shadow", "cont"), ("D1", "real_turn", "cont"),
        ("D1", "real_turn_ratio", "cont"), ("D1", "real_turn_20d", "cont"), ("D1", "amp20", "cont"),
        ("D1", "t1_open_gap_pct", "cont"),
        ("D2", "float_mv_yi", "cont"), ("D2", "amt_yi", "cont"), ("D2", "amt_vs_ma20", "cont"),
        ("D2", "amt_vs_ma5", "cont"), ("D2", "abps", "cont"), ("D2", "mkt_rk_abps", "cont"),
        ("D2", "is_20cm", "bin01"),
        ("D3", "margin_net_buy_5d_to_amt", "cont"), ("D3", "lhb_inst_1d", "pos_gt0"),
        ("D3", "lhb_inst_10d", "pos_gt0"), ("D3", "lhb_inst_cnt60", "pos_gt0"),
        ("D3", "inst_survey_60d", "pos_gt0"), ("D3", "inst_survey_org_60d", "pos_gt0"),
        ("D3", "fund_cnt", "cont"), ("D3", "fund_full_cnt", "cont"), ("D3", "fund_yoy_log", "cont"),
        ("D3", "pm_nh", "pos_gt0"), ("D3", "brok_cnt_90d", "pos_gt0"), ("D3", "brok_orgs_90d", "pos_gt0"),
        ("D3", "zsxq_cnt30", "pos_gt0"), ("D3", "bt_inst_30d_cnt", "pos_gt0"),
        ("D4", "sw2_r5", "cont"), ("D4", "sw2_r20", "cont"), ("D4", "sw2_pct_r20", "cont"),
        ("D4", "t2_bsub_ext_zt_sh", "cont"), ("D4", "t2_dual_t4", "cont"), ("D4", "t2_bsub_sp2", "cont"),
        ("D4", "mkt_zt20_cnt", "mkt"), ("D4", "mkt_up_ratio", "mkt"),
        ("D5", "intra_sw2_rk_r1", "cont"), ("D5", "intra_sw2_rk_r20", "cont"),
        ("D6", "pos60", "cont"), ("D6", "dd20", "cont"), ("D6", "dd60", "cont"), ("D6", "dd120", "cont"),
        ("D6", "dist_ma5", "cont"), ("D6", "dist_ma20", "cont"), ("D6", "dist_ma60", "cont"),
        ("D6", "zt_cnt_20d", "pos_gt0"), ("D6", "zt_cnt_60d", "pos_gt0"),
        ("D6", "ret1", "cont"), ("D6", "ret5", "cont"), ("D6", "ret20", "cont"),
        ("D6", "ret60", "cont"), ("D6", "brk_180d", "cont"), ("D6", "hr30", "cont"),
    ]
    specs: list[dict[str, Any]] = []
    for dim, c, kind in raw_cols:
        tab[c] = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float32)
        specs.append({"dim": dim, "col": c, "kind": kind})

    dl2_cols = [
        ("D4", "dl2_r1", "cont"), ("D4", "dl2_r5", "cont"), ("D4", "dl2_r20", "cont"),
        ("D4", "dl2_ex_r1", "cont"), ("D4", "dl2_ex_r5", "cont"), ("D4", "dl2_ex_r20", "cont"),
        ("D4", "dl2_r5_accel", "cont"), ("D4", "dl2_amt_share", "cont"), ("D4", "dl2_amt_surge_20d", "cont"),
        ("D4", "dl2_sh_surge_20d", "cont"), ("D4", "dl2_sh_5v20", "cont"), ("D4", "dl2_pct_up_1d", "cont"),
        ("D4", "dl2_pct_gt_ma20", "cont"), ("D4", "dl2_pgt20_5d_chg", "cont"),
        ("D4", "dl2_zt_rate_1d", "cont"), ("D4", "dl2_zt_rate_5d", "cont"),
        ("D4", "dl2_rk_r5", "cont"), ("D4", "dl2_rk_r20", "cont"),
        ("D4", "dl2_rk_amt_sh", "cont"), ("D4", "dl2_rk_surge", "cont"),
        ("D4", "mkt_amt_vs_ma20", "mkt"),
        ("D5", "total_score", "cont"), ("D5", "tape_score", "cont"), ("D5", "chain_score", "cont"),
        ("D5", "pct_rank_in_l2", "cont"), ("D5", "pct_rank_in_l1", "cont"),
        ("D5", "shift_vs_3m", "cont"), ("D5", "dragon_decouple_flag", "bin01"),
        ("D5", "pure_tape_discovery_flag", "bin01"), ("D5", "debunk_penalty", "pos_gt0"),
        ("D5", "intra_l2_rk_r1", "cont"), ("D5", "intra_l2_rk_r5", "cont"),
        ("D5", "intra_l2_rk_r20", "cont"), ("D5", "intra_l2_amt_rank", "cont"),
        ("D5", "l2_prior_lead_sh", "cont"), ("D5", "l2_prior_upm_ex", "cont"), ("D5", "l2_prior_is_core", "bin01"),
        ("D4", "dl1_r1", "cont"), ("D4", "dl1_r5", "cont"), ("D4", "dl1_ex_r1", "cont"), ("D4", "dl1_ex_r5", "cont"),
        ("D4", "dl1_sh_surge_20d", "cont"), ("D4", "dl1_pct_up_1d", "cont"), ("D4", "dl1_zt_rate_1d", "cont"),
        ("D4", "dl1_rk_r1", "cont"), ("D4", "dl1_rk_r5", "cont"),
        ("D4", "dl2_vs_dl1_r1", "cont"), ("D4", "dl2_vs_dl1_r5", "cont"), ("D4", "dl2_is_l1_top_1d", "bin01"),
    ]
    for dim, c, kind in dl2_cols:
        tab[c] = pd.to_numeric(dl2[c], errors="coerce").to_numpy(np.float32)
        specs.append({"dim": dim, "col": c, "kind": kind})

    # Engineered non-financial structural & capacity features
    tier = dl2["tier_clean"].astype(str).to_numpy()
    tmap = {"T1_双硬核核心": 4.0, "T2_中军与新切活票": 3.0, "T3_弱共振慢票": 2.0, "T4_边缘观察": 1.0}
    tab["tier_num"] = np.array([tmap.get(x, 0.0) for x in tier], dtype=np.float32)
    tab["is_t1_t2"] = np.isin(tier, ["T1_双硬核核心", "T2_中军与新切活票"]).astype(np.float32)
    tab["stk_amt_ge10"] = (tab["amt_yi"] >= 10.0).astype(np.float32)
    tab["float_mv_ge100"] = (tab["float_mv_yi"] >= 100.0).astype(np.float32)
    tab["margin_elig"] = np.isfinite(tab["margin_net_buy_5d_to_amt"]).astype(np.float32)
    tab["prev_avm20"] = base52["prev_avm20"].astype(np.float32)
    tab["stk_l2_amt_pct"] = (tab["amt_yi"] / np.maximum(pd.to_numeric(dl2["dl2_amt_yi"], errors="coerce").to_numpy(np.float32), 1.0)).astype(np.float32)
    tab["first_surge_flag"] = (np.isfinite(tab["prev_avm20"]) & (tab["prev_avm20"] < 1.5) & (tab["amt_vs_ma20"] >= 1.8)).astype(np.float32)
    # Buwen Slow Prior x Fast Daily L1 Ignition composites
    l1_ign = 0.5 * np.clip(np.nan_to_num(tab["dl1_ex_r1"], nan=0.0) / 0.015, -1.0, 2.0) + 0.5 * np.clip(np.nan_to_num(tab["dl1_sh_surge_20d"], nan=1.0) - 1.0, -0.5, 1.5)
    prior_sh = np.nan_to_num(tab["l2_prior_lead_sh"], nan=0.33)
    tab["buwen_l1_ign_cont"] = l1_ign.astype(np.float32)
    tab["buwen_prior_x_l1_ign"] = (prior_sh * (0.5 + 0.5 * tab["is_t1_t2"]) * np.maximum(l1_ign, 0.0)).astype(np.float32)
    tab["buwen_core_l2_l1_ign"] = ((prior_sh >= 0.45) & (tab["is_t1_t2"] > 0.5) & (tab["dl1_ex_r1"] >= 0.008) & (tab["dl1_sh_surge_20d"] >= 1.05)).astype(np.float32)
    tab["buwen_core_or_rot_ign"] = (((tab["l2_prior_is_core"] > 0.5) | (tab["dl2_vs_dl1_r1"] > 0.005)) & (tab["is_t1_t2"] > 0.5) & (tab["dl1_ex_r1"] >= 0.008)).astype(np.float32)
    for dim, c, kind in [
        ("D5", "tier_num", "cont"), ("D5", "is_t1_t2", "bin01"), ("D2", "stk_amt_ge10", "bin01"),
        ("D2", "float_mv_ge100", "bin01"), ("D3", "margin_elig", "bin01"),
        ("D2", "prev_avm20", "cont"), ("D2", "stk_l2_amt_pct", "cont"), ("D1", "first_surge_flag", "bin01"),
        ("D4", "buwen_l1_ign_cont", "cont"), ("D4", "buwen_prior_x_l1_ign", "cont"),
        ("D4", "buwen_core_l2_l1_ign", "bin01"), ("D4", "buwen_core_or_rot_ign", "bin01"),
    ]:
        specs.append({"dim": dim, "col": c, "kind": kind})

    return pd.DataFrame(tab), specs


def _daily_spread_series(
    ds: np.ndarray, x: np.ndarray, y80: np.ndarray, kind: str,
    med_cut: float, min_per_side: int = 3,
) -> pd.DataFrame:
    """Compute per-day High-vs-Low Day-EW 80bps return series + Spearman IC (for cont)."""
    fin = np.isfinite(x) & np.isfinite(y80)
    if not fin.any():
        return pd.DataFrame(columns=["d", "hi", "lo", "sp", "ic", "n_hi", "n_lo", "n_tot"])
    d_f, x_f, y_f = ds[fin], x[fin].astype(np.float64), y80[fin].astype(np.float64)
    order = np.argsort(d_f, kind="mergesort")
    d_s, x_s, y_s = d_f[order], x_f[order], y_f[order]
    sp_i = np.flatnonzero(d_s[1:] != d_s[:-1]) + 1
    starts, ends = np.concatenate(([0], sp_i)), np.concatenate((sp_i, [len(d_s)]))

    recs: list[tuple[str, float, float, float, float, int, int, int]] = []
    for s, e in zip(starts, ends):
        n = e - s
        xt, yt = x_s[s:e], y_s[s:e]
        if kind == "bin01":
            mh, ml = xt >= 0.5, xt < 0.5
        elif kind == "pos_gt0":
            mh, ml = xt > 0.0, xt <= 0.0
        elif n >= 10:
            q80, q20 = np.quantile(xt, 0.8), np.quantile(xt, 0.2)
            mh, ml = (xt >= q80) if q80 > q20 else (xt > med_cut), (xt <= q20) if q80 > q20 else (xt <= med_cut)
        else:
            mh, ml = xt > med_cut, xt <= med_cut
        nh, nl = int(mh.sum()), int(ml.sum())
        if nh < min_per_side or nl < min_per_side:
            continue
        hi_m, lo_m = float(yt[mh].mean()), float(yt[ml].mean())
        ic = np.nan
        if kind == "cont" and n >= 10 and np.std(xt) > 1e-10 and np.std(yt) > 1e-10:
            rx, ry = rankdata(xt) - 0.5 * (n + 1), rankdata(yt) - 0.5 * (n + 1)
            nx, ny = np.linalg.norm(rx), np.linalg.norm(ry)
            if nx > 1e-9 and ny > 1e-9:
                ic = float(np.dot(rx, ry) / (nx * ny))
        recs.append((str(d_s[s]), hi_m, lo_m, hi_m - lo_m, ic, nh, nl, n))
    return pd.DataFrame(recs, columns=["d", "hi", "lo", "sp", "ic", "n_hi", "n_lo", "n_tot"])


def _eval_dense_pool_scan(
    ds: np.ndarray, mkt_amt: np.ndarray, noncrash: np.ndarray,
    X: np.ndarray, y80: np.ndarray, specs: list[dict[str, Any]],
    pool_name: str, slices_def: list[tuple[str, np.ndarray]],
) -> list[dict[str, Any]]:
    """Fast vectorized per-day Q5-Q1 (or Hit-vs-Miss) 80bps spread + Rank IC scan for dense pools."""
    P = X.shape[1]
    u_dates, idx_st, cnts = np.unique(ds, return_index=True, return_counts=True)
    ord_d = np.argsort(idx_st)
    u_dates = u_dates[ord_d]
    day_slices = [(int(idx_st[i]), int(idx_st[i] + cnts[i])) for i in ord_d]
    T = len(u_dates)
    d_mkt = np.array([float(mkt_amt[s]) for s, _ in day_slices], dtype=np.float64)
    d_nc = np.array([bool(noncrash[s]) for s, _ in day_slices], dtype=bool)
    d_n = np.array([e - s for s, e in day_slices], dtype=np.int32)

    hi_m = np.full((T, P), np.nan, dtype=np.float64)
    lo_m = np.full((T, P), np.nan, dtype=np.float64)
    ic_m = np.full((T, P), np.nan, dtype=np.float64)
    kinds = [sp["kind"] for sp in specs]
    cont_idx = [p for p, k in enumerate(kinds) if k == "cont"]
    bin_idx = [p for p, k in enumerate(kinds) if k == "bin01"]
    pos_idx = [p for p, k in enumerate(kinds) if k == "pos_gt0"]
    mkt_idx = [p for p, k in enumerate(kinds) if k == "mkt"]

    for t, (s, e) in enumerate(day_slices):
        yt = y80[s:e]
        fy = np.isfinite(yt)
        if fy.sum() < 10:
            continue
        yt_f = yt[fy].astype(np.float64)
        Xt = X[s:e][fy]
        ry = rankdata(yt_f) - 0.5 * (len(yt_f) + 1.0)
        ny = np.linalg.norm(ry)

        if cont_idx:
            Xc = Xt[:, cont_idx]
            fin_c = np.isfinite(Xc)
            n_c = fin_c.sum(axis=0)
            for k_i, p in enumerate(cont_idx):
                if n_c[k_i] < 10:
                    continue
                m_k = fin_c[:, k_i]
                xv, yv = Xc[m_k, k_i].astype(np.float64), yt_f[m_k]
                q20, q80 = np.quantile(xv, [0.2, 0.8])
                mh = xv >= q80 if q80 > q20 else xv > np.median(xv)
                ml = xv <= q20 if q80 > q20 else xv <= np.median(xv)
                if mh.sum() >= 2 and ml.sum() >= 2:
                    hi_m[t, p] = float(yv[mh].mean())
                    lo_m[t, p] = float(yv[ml].mean())
                if np.std(xv) > 1e-10 and np.std(yv) > 1e-10:
                    rx = rankdata(xv) - 0.5 * (len(xv) + 1.0)
                    ry_k = ry[m_k] if m_k.all() else (rankdata(yv) - 0.5 * (len(yv) + 1.0))
                    nx, nyk = np.linalg.norm(rx), np.linalg.norm(ry_k)
                    if nx > 1e-9 and nyk > 1e-9:
                        ic_m[t, p] = float(np.dot(rx, ry_k) / (nx * nyk))

        for p_list, is_bin in [(bin_idx, True), (pos_idx, False)]:
            for p in p_list:
                xp = Xt[:, p]
                mk = np.isfinite(xp)
                if mk.sum() < 6:
                    continue
                xv, yv = xp[mk], yt_f[mk]
                mh = (xv >= 0.5) if is_bin else (xv > 0.0)
                ml = ~mh
                if mh.sum() >= 2 and ml.sum() >= 2:
                    hi_m[t, p] = float(yv[mh].mean())
                    lo_m[t, p] = float(yv[ml].mean())

        for p in mkt_idx:
            val = float(Xt[0, p])
            if np.isfinite(val):
                hi_m[t, p] = val  # store market scalar temporarily
                lo_m[t, p] = float(yt_f.mean())

    # Aggregate slice metrics
    d_slices_map = {nm: m for nm, m in slices_def}
    dev_med_mkt = {p: float(np.nanmedian(hi_m[d_slices_map["DEV25"], p])) for p in mkt_idx}
    rows: list[dict[str, Any]] = []
    for p, sp in enumerate(specs):
        rec: dict[str, Any] = {"pool": pool_name, "dim": sp["dim"], "factor": sp["col"], "kind": sp["kind"]}
        if sp["kind"] == "mkt":
            cut_m = dev_med_mkt[p]
            mval, y_day = hi_m[:, p], lo_m[:, p]
            for snm, smask in slices_def:
                ok = smask & np.isfinite(mval) & np.isfinite(y_day)
                mh, ml = ok & (mval > cut_m), ok & (mval <= cut_m)
                sp_v = float(y_day[mh].mean() - y_day[ml].mean()) if (mh.sum() >= 5 and ml.sum() >= 5) else np.nan
                rec[f"{snm}_sp"] = round(sp_v, 3) if np.isfinite(sp_v) else np.nan
                rec[f"{snm}_ic"] = np.nan
                rec[f"{snm}_nd"] = int(min(mh.sum(), ml.sum()))
            ok_n = d_slices_map["DEV25_NEW"] & np.isfinite(mval) & np.isfinite(y_day) & d_nc
            mhn, mln = ok_n & (mval > cut_m), ok_n & (mval <= cut_m)
            rec["NEW_nc_sp"] = round(float(y_day[mhn].mean() - y_day[mln].mean()), 3) if (mhn.sum() >= 5 and mln.sum() >= 5) else np.nan
            rec["NEW_ex5_sp"] = rec["NEW_nc_sp"]
        else:
            sp_vec = hi_m[:, p] - lo_m[:, p]
            ic_vec = ic_m[:, p]
            for snm, smask in slices_def:
                ok_s = smask & np.isfinite(sp_vec)
                rec[f"{snm}_sp"] = round(float(sp_vec[ok_s].mean()), 3) if ok_s.sum() >= 3 else np.nan
                ok_i = smask & np.isfinite(ic_vec)
                rec[f"{snm}_ic"] = round(float(ic_vec[ok_i].mean()), 4) if ok_i.sum() >= 3 else np.nan
                rec[f"{snm}_nd"] = int(ok_s.sum())
            ok_nc = d_slices_map["DEV25_NEW"] & d_nc & np.isfinite(sp_vec)
            rec["NEW_nc_sp"] = round(float(sp_vec[ok_nc].mean()), 3) if ok_nc.sum() >= 3 else np.nan
            # Drop top-5 most crowded days in DEV25_NEW
            idx_new = np.flatnonzero(d_slices_map["DEV25_NEW"] & np.isfinite(sp_vec))
            if len(idx_new) > 5:
                keep_ex5 = idx_new[np.argsort(d_n[idx_new])[:-5]]
                rec["NEW_ex5_sp"] = round(float(sp_vec[keep_ex5].mean()), 3)
            else:
                rec["NEW_ex5_sp"] = np.nan
        rows.append(rec)
    return rows


def _eval_sparse_pool_scan(
    ds: np.ndarray, mkt_amt: np.ndarray, noncrash: np.ndarray,
    X: np.ndarray, y80: np.ndarray, specs: list[dict[str, Any]],
    pool_name: str, row_slices: list[tuple[str, np.ndarray]], dev_row_mask: np.ndarray,
) -> list[dict[str, Any]]:
    """Day-EW High-vs-Low 80bps scan for sparse/selective pools (L52_ELIG80, L52_PASS95)."""
    def _day_ew_stats(d_sub: np.ndarray, y_sub: np.ndarray) -> tuple[float, float, int]:
        if len(d_sub) == 0:
            return np.nan, np.nan, 0
        df_tmp = pd.DataFrame({"d": d_sub, "y": y_sub}).groupby("d", sort=False)["y"].mean()
        if len(df_tmp) < 2:
            return np.nan, np.nan, int(len(df_tmp))
        vals = df_tmp.to_numpy(np.float64)
        return float(vals.mean()), float((vals > 0.0).mean() * 100.0), int(len(vals))

    row_map = {nm: m for nm, m in row_slices}
    m_new = row_map["DEV25_NEW"]
    day_cnt = pd.Series(ds).map(pd.Series(ds[m_new]).value_counts()).fillna(0).to_numpy()
    top5_days = set(pd.Series(ds[m_new]).value_counts().head(5).index.tolist())
    m_ex5 = m_new & (~np.isin(ds, list(top5_days)))

    rows: list[dict[str, Any]] = []
    for p, sp in enumerate(specs):
        xp = X[:, p]
        fin = np.isfinite(xp) & np.isfinite(y80)
        if sp["kind"] in ("cont", "mkt"):
            dv = xp[fin & dev_row_mask]
            cut = float(np.median(dv)) if len(dv) >= 10 else np.nan
            mh_all = fin & (xp > cut) if np.isfinite(cut) else np.zeros_like(fin)
            ml_all = fin & (xp <= cut) if np.isfinite(cut) else np.zeros_like(fin)
        elif sp["kind"] == "bin01":
            mh_all, ml_all = fin & (xp >= 0.5), fin & (xp < 0.5)
        else:
            mh_all, ml_all = fin & (xp > 0.0), fin & (xp <= 0.0)

        rec: dict[str, Any] = {"pool": pool_name, "dim": sp["dim"], "factor": sp["col"], "kind": sp["kind"]}
        for snm, sm in row_slices:
            mh, ml = sm & mh_all, sm & ml_all
            hm, _, nd_h = _day_ew_stats(ds[mh], y80[mh])
            lm, _, nd_l = _day_ew_stats(ds[ml], y80[ml])
            rec[f"{snm}_sp"] = round(hm - lm, 3) if (np.isfinite(hm) and np.isfinite(lm) and nd_h >= 2 and nd_l >= 2) else np.nan
            rec[f"{snm}_ic"] = np.nan
            rec[f"{snm}_nd"] = int(min(nd_h, nd_l))

        for tag, mm in [("NEW_nc", m_new & noncrash), ("NEW_ex5", m_ex5)]:
            hm, _, nd_h = _day_ew_stats(ds[mm & mh_all], y80[mm & mh_all])
            lm, _, nd_l = _day_ew_stats(ds[mm & ml_all], y80[mm & ml_all])
            rec[f"{tag}_sp"] = round(hm - lm, 3) if (np.isfinite(hm) and np.isfinite(lm) and nd_h >= 2 and nd_l >= 2) else np.nan
        rows.append(rec)
    return rows


def _make_period_masks(d_arr: np.ndarray, mkt_arr: np.ndarray, include_2026: bool) -> list[tuple[str, np.ndarray]]:
    m_dev = d_arr <= "2025-12-31"
    masks = [
        ("DEV25", m_dev),
        ("P1a_21_24Q3", d_arr <= "2024-09-23"),
        ("P1b_24Q4", (d_arr >= "2024-10-11") & (d_arr <= "2024-12-31")),
        ("P2_2025", (d_arr >= "2025-01-01") & (d_arr <= "2025-12-31")),
        ("DEV25_NEW", (d_arr >= "2024-10-11") & (d_arr <= "2025-12-31")),
        ("M1_LT13T", mkt_arr < 13000.0),
        ("M2_13_17T", (mkt_arr >= 13000.0) & (mkt_arr < 17000.0)),
        ("M3_17_20T", (mkt_arr >= 17000.0) & (mkt_arr < 20000.0)),
        ("M4_GE20T", mkt_arr >= 20000.0),
        ("M_GE13T", mkt_arr >= 13000.0),
        ("M_GE17T", mkt_arr >= 17000.0),
        ("DEV_LT13T", m_dev & (mkt_arr < 13000.0)),
        ("DEV_13_17T", m_dev & (mkt_arr >= 13000.0) & (mkt_arr < 17000.0)),
        ("DEV_17_20T", m_dev & (mkt_arr >= 17000.0) & (mkt_arr < 20000.0)),
        ("DEV_GE13T", m_dev & (mkt_arr >= 13000.0)),
        ("DEV_GE17T", m_dev & (mkt_arr >= 17000.0)),
        ("DEV_GE20T", m_dev & (mkt_arr >= 20000.0)),
    ]
    if include_2026:
        masks.extend([
            ("P3a_26H1", (d_arr >= "2026-01-01") & (d_arr <= "2026-06-30")),
            ("P3b_26H2", d_arr >= "2026-07-01"),
            ("OOS26", d_arr >= "2026-01-01"),
        ])
    return masks


def run_6dim_era_scan(
    df: pd.DataFrame, dl2: pd.DataFrame, base52: dict[str, Any], px: dict[str, Any],
    include_2026: bool = False,
) -> pd.DataFrame:
    """Run unbiased 6-dimension era-divergence & 3-tier turnover scan across SWING and L5.2 pools."""
    ds = df["date"].astype(str).to_numpy()
    mkt = dl2["mkt_amt_yi"].to_numpy(np.float64)
    hyg = (
        (df["buyable_t1o"].to_numpy(np.int8) == 1) & (df["is_yizi"].to_numpy(np.int8) == 0)
        & (df["tox_90d_t1_0925"].to_numpy(np.int8) == 0) & (df["reg_risk_10d"].to_numpy(np.int16) == 0)
        & (df["t1_open_gap_pct"].to_numpy(np.float64) >= -2.0) & (df["t1_open_gap_pct"].to_numpy(np.float64) <= 4.5)
        & ~((ds >= core.CUTOFF_924_LO) & (ds <= core.CUTOFF_924_HI))
    )
    c300 = px["c300_c"].astype(np.float64)
    c3_r1 = np.zeros(len(c300), dtype=np.float64)
    c3_r1[1:] = c300[1:] / np.maximum(c300[:-1], 1e-6) - 1.0
    noncrash = c3_r1[df["sig_ti"].to_numpy(np.int32)] > -0.015

    r80_10d = _to_80bps(df["fwd_l41exit_10d_net30"].to_numpy(np.float64))
    hd = base52["hd"]
    r30_hd = np.select(
        [hd == 8, hd == 15, hd == 20],
        [df["fwd_l41exit_8d_net30"].to_numpy(np.float64),
         df["fwd_l41exit_15d_net30"].to_numpy(np.float64),
         df["fwd_l41exit_20d_net30"].to_numpy(np.float64)],
        default=df["fwd_l41exit_10d_net30"].to_numpy(np.float64),
    )
    r80_hd = _to_80bps(r30_hd)

    feat_df, specs = build_scan_table(df, dl2, base52)
    X_all = feat_df[[sp["col"] for sp in specs]].to_numpy(np.float32)

    m_mom = hyg & (df["ret1"].to_numpy(np.float64) >= 0.03) & (df["abps"].to_numpy(np.float64) >= 4.0)
    m_el80 = hyg & (base52["sc_pre_l52"] >= 80.0) & np.isin(base52["br"], ["POL", "US", "SG", "PB"])
    m_p95 = hyg & (base52["sc_l52"] >= 95.0) & np.isin(base52["br"], ["POL", "US", "SG", "PB"])

    all_rows: list[dict[str, Any]] = []
    for p_nm, pm, y_vec, is_dense in [
        ("SWING_UNI", hyg, r80_10d, True),
        ("SWING_MOM", m_mom, r80_10d, True),
        ("L52_ELIG80", m_el80, r80_hd, False),
        ("L52_PASS95", m_p95, r80_hd, False),
    ]:
        idx = np.flatnonzero(pm)
        ds_p, mk_p, nc_p, X_p, y_p = ds[idx], mkt[idx], noncrash[idx], X_all[idx], y_vec[idx]
        if is_dense:
            u_d, idx_st, _ = np.unique(ds_p, return_index=True, return_counts=True)
            ord_d = np.argsort(idx_st)
            u_d_s = u_d[ord_d]
            d_mk = mk_p[idx_st[ord_d]]
            d_slices = _make_period_masks(u_d_s, d_mk, include_2026=include_2026)
            all_rows.extend(_eval_dense_pool_scan(ds_p, mk_p, nc_p, X_p, y_p, specs, p_nm, d_slices))
        else:
            r_slices = _make_period_masks(ds_p, mk_p, include_2026=include_2026)
            all_rows.extend(_eval_sparse_pool_scan(ds_p, mk_p, nc_p, X_p, y_p, specs, p_nm, r_slices, ds_p <= "2025-12-31"))

    out = pd.DataFrame(all_rows)
    # Classify strictly using DEV25 metrics (zero 2026 usage in classification)
    p1a, p1b, p2, pnew = out["P1a_21_24Q3_sp"], out["P1b_24Q4_sp"], out["P2_2025_sp"], out["DEV25_NEW_sp"]
    lt13, ge13, ge17, ge20 = out["DEV_LT13T_sp"], out["DEV_GE13T_sp"], out["DEV_GE17T_sp"], out["DEV_GE20T_sp"]
    p1b_p2_ok = (p1b * p2 > 0) & (pnew * out["NEW_nc_sp"] > 0) & (pnew * out["NEW_ex5_sp"] > 0)
    is_flip = p1b_p2_ok & (p1a * p1b < 0) & (p1a * p2 < 0) & ((pnew - p1a).abs() >= 1.0)
    is_amp = p1b_p2_ok & (p1a * p2 > 0) & (pnew.abs() > p1a.abs() * 1.4) & ((pnew - p1a).abs() >= 0.8)
    is_to_split = ((ge20 - lt13).abs() >= 1.2) | ((ge17 - lt13).abs() >= 1.0)
    out["p1b_p2_ok"] = p1b_p2_ok.fillna(False)
    out["era_delta_sp"] = (pnew - p1a).round(3)
    out["to_delta_20v13"] = (ge20 - lt13).round(3)
    out["era_class"] = np.where(is_flip, "ERA_FLIP", np.where(is_amp, "ERA_AMP", np.where(is_to_split, "TURNOVER_SPLIT", "STABLE_OR_WEAK")))
    out["coverage_note"] = np.where(out["factor"] == "zsxq_cnt30", "ONLY_POST_2025_05_15", "FULL_5Y")
    return out


def run_dev25_scan_only() -> pd.DataFrame:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_all = pd.read_parquet(core.L50_DIR / "l50_master_panel_2021_2026.parquet")
    df_dev = df_all[df_all["date"].astype(str) <= core.DEV_END].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    del df_all; gc.collect()
    px_dev = core.ref._get_px(core.DEV_END)
    base52 = exp_lib.build_exact_l52_base(df_dev, px_dev, core.DEV_END)
    dl2 = dl2b.build_daily_l2_features(df_dev, px_dev, core.DEV_END)
    scan_df = run_6dim_era_scan(df_dev, dl2, base52, px_dev, include_2026=False)
    scan_df.to_csv(OUT_DIR / "era_divergence_top_factors_dev25.csv", index=False)
    print(f"[DEV25 SCAN DONE] rows={len(scan_df)} elapsed={time.time()-t0:.1f}s", flush=True)
    return scan_df


def _pwl(x: np.ndarray, xp: list[float], fp: list[float], fill: float | None = None) -> np.ndarray:
    fval = xp[0] if fill is None else fill
    arr = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=fval)
    return np.round(np.interp(arr, xp, fp), 4)


def build_injection_vectors(df: pd.DataFrame, dl2: pd.DataFrame, base52: dict[str, Any]) -> dict[str, np.ndarray]:
    """Build strictly-PIT feature arrays for Task 3 L5.2 injections & Task 4 transient prototypes."""
    tier = dl2["tier_clean"].astype(str).to_numpy()
    is_t12 = np.isin(tier, ["T1_双硬核核心", "T2_中军与新切活票"])
    mv = pd.to_numeric(df["float_mv_yi"], errors="coerce").fillna(50.0).to_numpy(np.float64)
    amt = pd.to_numeric(df["amt_yi"], errors="coerce").fillna(5.0).to_numpy(np.float64)
    ff = pd.to_numeric(df["fund_full_cnt"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    zt60 = pd.to_numeric(df["zt_cnt_60d"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    mkt = pd.to_numeric(dl2["mkt_amt_yi"], errors="coerce").fillna(10000.0).to_numpy(np.float64)

    dl2_sh_rk = pd.to_numeric(dl2["dl2_rk_amt_sh"], errors="coerce").fillna(0.5).to_numpy(np.float64)
    dl2_r5_rk = pd.to_numeric(dl2["dl2_rk_r5"], errors="coerce").fillna(0.5).to_numpy(np.float64)
    dl2_pgt20 = pd.to_numeric(dl2["dl2_pct_gt_ma20"], errors="coerce").fillna(0.5).to_numpy(np.float64)
    dl2_ztr = pd.to_numeric(dl2["dl2_zt_rate_1d"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    dl2_sh_sg = pd.to_numeric(dl2["dl2_sh_surge_20d"], errors="coerce").fillna(1.0).to_numpy(np.float64)

    prior_sh = pd.to_numeric(dl2["l2_prior_lead_sh"], errors="coerce").fillna(0.33).to_numpy(np.float64)
    prior_core = pd.to_numeric(dl2["l2_prior_is_core"], errors="coerce").fillna(0.0).to_numpy(np.float64) > 0.5
    dl1_ex1 = pd.to_numeric(dl2["dl1_ex_r1"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    dl1_sh_sg = pd.to_numeric(dl2["dl1_sh_surge_20d"], errors="coerce").fillna(1.0).to_numpy(np.float64)
    dl2_vs1 = pd.to_numeric(dl2["dl2_vs_dl1_r1"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    l1_ign = 0.5 * np.clip(dl1_ex1 / 0.015, -1.0, 2.0) + 0.5 * np.clip(dl1_sh_sg - 1.0, -0.5, 1.5)

    return {
        "mkt": mkt, "mv": mv, "amt": amt, "ff": ff, "zt60": zt60, "tier": tier, "is_t12": is_t12,
        "dl2_sh_rk": dl2_sh_rk, "dl2_r5_rk": dl2_r5_rk, "dl2_pgt20": dl2_pgt20, "dl2_ztr": dl2_ztr, "dl2_sh_sg": dl2_sh_sg,
        "prior_sh": prior_sh, "prior_core": prior_core, "dl1_ex1": dl1_ex1, "dl1_sh_sg": dl1_sh_sg, "dl2_vs1": dl2_vs1,
        "l1_ign": l1_ign,
        "u_dl2_sh": _pwl(dl2_sh_rk, [0.15, 0.45, 0.70, 0.90], [-0.5, 0.0, 0.5, 1.0], 0.5),
        "u_prior": _pwl(prior_sh, [0.15, 0.35, 0.55, 0.75], [-0.5, 0.0, 0.5, 1.0], 0.33),
        "u_l1_ign": _pwl(l1_ign, [-0.5, 0.0, 0.6, 1.4], [-0.5, 0.0, 0.5, 1.0], 0.0),
        "u_ff_crowd": _pwl(ff, [150.0, 280.0, 420.0, 600.0], [0.25, 0.0, -0.5, -1.0], 200.0),
        "mid_yz": (mv >= 40.0) & (mv < 300.0) & (ff < 250.0) & (zt60 >= 2.0) & (amt >= 8.0),
        "wh_300": (ff >= 300.0) | (mv >= 300.0),
        "ret5": pd.to_numeric(df["ret5"], errors="coerce").fillna(0.0).to_numpy(np.float64),
        "clv": pd.to_numeric(df["clv"], errors="coerce").fillna(0.5).to_numpy(np.float64),
        "rtr": pd.to_numeric(df["real_turn_ratio"], errors="coerce").fillna(1.0).to_numpy(np.float64),
        "mkt_zt20": pd.to_numeric(df["mkt_zt20_cnt"], errors="coerce").fillna(5.0).to_numpy(np.float64),
        "sv60": pd.to_numeric(df["inst_survey_60d"], errors="coerce").fillna(0.0).to_numpy(np.float64),
    }


def _sp(out: list[dict[str, Any]], grp: str, nm: str, br: str, md: str, sw: str, pval: float, delta_fn=None, veto_fn=None) -> None:
    out.append({"group": grp, "name": nm, "branch": br, "mode": md, "switch": sw, "pval": pval, "delta_fn": delta_fn, "veto_fn": veto_fn})


def build_rd063_l52_specs() -> list[dict[str, Any]]:
    """Build Task 3 L5.2 injection matrix across ALL_TIME / 1.3T / 1.7T / 2.0T & Non-Bumping / Soft modes."""
    specs: list[dict[str, Any]] = []
    switches = [("ALL", 0.0), ("GE13T", 13000.0), ("GE17T", 17000.0), ("GE20T", 20000.0)]

    # 1. Anti-White-Horse Crowding (Non-Bumping -> Cash & Soft Penalties)
    for sw, mt in switches:
        for br in ("ALL", "NONPOL"):
            _sp(specs, "F1_ANTI_WH", f"NB_WH300_{sw}_{br}", br, "non_bumping", sw, mt,
                veto_fn=lambda f, ts, m=mt: (f["mkt"] >= m * ts) & f["wh_300"])
            _sp(specs, "F1_ANTI_WH", f"NB_FF300_{sw}_{br}", br, "non_bumping", sw, mt,
                veto_fn=lambda f, ts, m=mt: (f["mkt"] >= m * ts) & (f["ff"] >= 300.0 * ts))
            _sp(specs, "F1_ANTI_WH", f"NB_FF400_{sw}_{br}", br, "non_bumping", sw, mt,
                veto_fn=lambda f, ts, m=mt: (f["mkt"] >= m * ts) & (f["ff"] >= 400.0 * ts))
        for w in (6.0, 10.0):
            for br in ("ALL", "NONPOL"):
                _sp(specs, "F1_ANTI_WH", f"SOFT_WH_PWL_W{int(w)}_{sw}_{br}", br, "passed_unclamp", sw, w,
                    delta_fn=lambda f, ws, ts, m=mt, w0=w: np.where(f["mkt"] >= m * ts, f["u_ff_crowd"] * (w0 * ws), 0.0))
                _sp(specs, "F1_ANTI_WH", f"RR_WH_PWL_W{int(w)}_{sw}_{br}", br, "rerank_only", sw, w,
                    delta_fn=lambda f, ws, ts, m=mt, w0=w: np.where(f["mkt"] >= m * ts, f["u_ff_crowd"] * (w0 * ws), 0.0))

    # 2. Active Mid-Cap Youzi Boost (五洲新春/北特科技)
    for sw, mt in switches:
        for w in (5.0, 8.0):
            for md in ("pre_unclamp", "passed_unclamp", "rerank_only"):
                _sp(specs, "F1_MID_YOUZI", f"{md[:3].upper()}_MYZ_W{int(w)}_{sw}_ALL", "ALL", md, sw, w,
                    delta_fn=lambda f, ws, ts, m=mt, w0=w: np.where((f["mkt"] >= m * ts) & f["mid_yz"], w0 * ws, 0.0))
                _sp(specs, "F1_MID_YOUZI", f"{md[:3].upper()}_MYZT12_W{int(w)}_{sw}_ALL", "ALL", md, sw, w,
                    delta_fn=lambda f, ws, ts, m=mt, w0=w: np.where((f["mkt"] >= m * ts) & f["mid_yz"] & f["is_t12"], w0 * ws, 0.0))

    # 3. Daily 82-Track Strength & Cold-Track Non-Bumping Guard (Zero Monthly Lag)
    for sw, mt in switches:
        for br in ("ALL", "NONPOL"):
            _sp(specs, "F2_DAILY_L2", f"NB_DL2_COLD35_{sw}_{br}", br, "non_bumping", sw, mt,
                veto_fn=lambda f, ts, m=mt: (f["mkt"] >= m * ts) & (f["dl2_sh_rk"] < 0.35 * ts))
            _sp(specs, "F2_DAILY_L2", f"NB_T34_DL2COLD_{sw}_{br}", br, "non_bumping", sw, mt,
                veto_fn=lambda f, ts, m=mt: (f["mkt"] >= m * ts) & (~f["is_t12"]) & (f["dl2_sh_rk"] < 0.50 * ts))
        for w in (5.0, 8.0):
            for md in ("rerank_only", "passed_unclamp"):
                _sp(specs, "F2_DAILY_L2", f"{md[:2].upper()}_DL2SH_W{int(w)}_{sw}_NONPOL", "NONPOL", md, sw, w,
                    delta_fn=lambda f, ws, ts, m=mt, w0=w: np.where(f["mkt"] >= m * ts, f["u_dl2_sh"] * (w0 * ws), 0.0))
                _sp(specs, "F2_DAILY_L2", f"{md[:2].upper()}_DL2SH_W{int(w)}_{sw}_ALL", "ALL", md, sw, w,
                    delta_fn=lambda f, ws, ts, m=mt, w0=w: np.where(f["mkt"] >= m * ts, f["u_dl2_sh"] * (w0 * ws), 0.0))

    # 4. Buwen Slow Structural Prior x Fast Daily L1 Ignition
    for sw, mt in switches:
        for w in (5.0, 8.0):
            for md in ("rerank_only", "passed_unclamp"):
                _sp(specs, "F3_PRIOR_IGN", f"{md[:2].upper()}_PRIOR_W{int(w)}_{sw}_ALL", "ALL", md, sw, w,
                    delta_fn=lambda f, ws, ts, m=mt, w0=w: np.where(f["mkt"] >= m * ts, f["u_prior"] * (w0 * ws), 0.0))
                _sp(specs, "F3_PRIOR_IGN", f"{md[:2].upper()}_L1IGN_W{int(w)}_{sw}_NONPOL", "NONPOL", md, sw, w,
                    delta_fn=lambda f, ws, ts, m=mt, w0=w: np.where(f["mkt"] >= m * ts, f["u_l1_ign"] * (w0 * ws), 0.0))
                _sp(specs, "F3_PRIOR_IGN", f"{md[:2].upper()}_PRI_IGN_W{int(w)}_{sw}_ALL", "ALL", md, sw, w,
                    delta_fn=lambda f, ws, ts, m=mt, w0=w: np.where(f["mkt"] >= m * ts, (0.5 * f["u_prior"] + 0.5 * f["u_l1_ign"]) * (w0 * ws), 0.0))
        _sp(specs, "F3_PRIOR_IGN", f"NB_WEAK_PRI_L1_{sw}_ALL", "ALL", "non_bumping", sw, mt,
            veto_fn=lambda f, ts, m=mt: (f["mkt"] >= m * ts) & (f["prior_sh"] < 0.30 * ts) & (f["dl1_ex1"] < 0.003))

    # 5. Mega-Volume Exhaustion & POL Inst Survey
    for sw, mt in [("GE13T", 13000.0), ("GE17T", 17000.0), ("GE20T", 20000.0)]:
        _sp(specs, "F4_EXHAUST", f"NB_OVEREXT_{sw}_NONPOL", "NONPOL", "non_bumping", sw, mt,
            veto_fn=lambda f, ts, m=mt: (f["mkt"] >= m * ts) & ((f["ret5"] > 0.25 * ts) | (f["mkt_zt20"] >= 14.0 * ts)))
        _sp(specs, "F4_EXHAUST", f"NB_CLV_RTR_{sw}_NONPOL", "NONPOL", "non_bumping", sw, mt,
            veto_fn=lambda f, ts, m=mt: (f["mkt"] >= m * ts) & (f["clv"] < 0.35 * ts) & (f["rtr"] > 1.8 * ts))
    for w in (4.0, 6.0):
        _sp(specs, "F4_EXHAUST", f"POL_SV60_W{int(w)}_ALL", "POL", "passed_unclamp", "ALL", w,
            delta_fn=lambda f, ws, ts, w0=w: np.where(f["sv60"] >= 1.0, w0 * ws, 0.0))

    # 6. Clean 2-3 Factor Bundles (Anti-WH + Mid-Cap Youzi + Daily L2 / Slow Prior)
    for sw, mt in switches:
        _sp(specs, "F5_BUNDLE", f"BND_WH8_MYZ6_{sw}_ALL", "ALL", "passed_unclamp", sw, mt,
            delta_fn=lambda f, ws, ts, m=mt: np.where(f["mkt"] >= m * ts, f["u_ff_crowd"] * (8.0 * ws) + np.where(f["mid_yz"] & f["is_t12"], 6.0 * ws, 0.0), 0.0))
        _sp(specs, "F5_BUNDLE", f"BND_RR_WH8_MYZ6_{sw}_ALL", "ALL", "rerank_only", sw, mt,
            delta_fn=lambda f, ws, ts, m=mt: np.where(f["mkt"] >= m * ts, f["u_ff_crowd"] * (8.0 * ws) + np.where(f["mid_yz"] & f["is_t12"], 6.0 * ws, 0.0), 0.0))
        _sp(specs, "F5_BUNDLE", f"BND_WH6_DL2_4_PRI4_{sw}_ALL", "ALL", "passed_unclamp", sw, mt,
            delta_fn=lambda f, ws, ts, m=mt: np.where(f["mkt"] >= m * ts, (f["u_ff_crowd"] * 6.0 + f["u_dl2_sh"] * 4.0 + f["u_prior"] * 4.0) * ws, 0.0))
        _sp(specs, "F5_BUNDLE", f"BND_RR_WH6_DL2_4_PRI4_{sw}_ALL", "ALL", "rerank_only", sw, mt,
            delta_fn=lambda f, ws, ts, m=mt: np.where(f["mkt"] >= m * ts, (f["u_ff_crowd"] * 6.0 + f["u_dl2_sh"] * 4.0 + f["u_prior"] * 4.0) * ws, 0.0))
        _sp(specs, "F5_BUNDLE", f"BND_NB_WH300_OR_T34COLD_{sw}_NONPOL", "NONPOL", "non_bumping", sw, mt,
            veto_fn=lambda f, ts, m=mt: (f["mkt"] >= m * ts) & (f["wh_300"] | ((~f["is_t12"]) & (f["dl2_sh_rk"] < 0.45 * ts))))
        _sp(specs, "F5_BUNDLE", f"BND_NB_FF300_ALL_OR_T34_{sw}_ALL", "ALL", "non_bumping", sw, mt,
            veto_fn=lambda f, ts, m=mt: (f["mkt"] >= m * ts) & ((f["ff"] >= 300.0 * ts) | ((~f["is_t12"]) & (f["dl2_sh_rk"] < 0.40 * ts))))
    return specs


def _calc_uni_stats(ev: core.Dev25Evaluator, top1: dict[int, int]) -> dict[str, Any]:
    r_all, r_is, r_vl = [], [], []
    for et in sorted(top1):
        ds_e = str(ev.dates[et])
        if core.CUTOFF_924_LO <= ds_e <= core.CUTOFF_924_HI:
            continue
        r80 = ev._get_trace(top1[et], 80.0)[2] * 100.0
        r_all.append(r80)
        (r_is if ds_e <= core.IS_HI else r_vl).append(r80)

    def _s(arr: list[float], pfx: str) -> dict[str, Any]:
        if not arr:
            return {f"{pfx}_WR80": np.nan, f"{pfx}_Mean80": np.nan, f"{pfx}_Med80": np.nan, f"{pfx}_Ex3_80": np.nan}
        a = np.asarray(arr, dtype=np.float64)
        ex3m = float(np.sort(a)[:-3].mean()) if len(a) > 3 else np.nan
        return {
            f"{pfx}_WR80": round(float((a > 0).mean() * 100.0), 1),
            f"{pfx}_Mean80": round(float(a.mean()), 2),
            f"{pfx}_Med80": round(float(np.median(a)), 2),
            f"{pfx}_Ex3_80": round(ex3m, 2) if np.isfinite(ex3m) else np.nan,
        }
    return {**_s(r_all, "EW_DEV"), **_s(r_is, "EW_IS"), **_s(r_vl, "EW_VL")}


def _judge_dev25(row: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    b_is, b_vl, b_dev = float(b["EW_IS_80"]), float(b["EW_VL_80"]), float(b["EW_DEV_80"])
    b_2s, b_act, b_mc, b_p10 = float(b["2S_DEV_80"]), float(b["Act1S_DEV_80"]), float(b["MC50_Med"]), float(b["MC50_P10"])
    r_is, r_vl, r_dev = float(row["EW_IS_80"]), float(row["EW_VL_80"]), float(row["EW_DEV_80"])
    r_2s, r_act, r_mc, r_p10 = float(row["2S_DEV_80"]), float(row["Act1S_DEV_80"]), float(row["MC50_Med"]), float(row["MC50_P10"])
    active = (int(row["add_n"]) + int(row["drop_n"]) >= 3) or (int(row["diff_days"]) >= 3)
    era_ok = (r_is >= b_is * 0.98) and (r_vl >= b_vl * 0.98) and (float(row["2S_IS_80"]) >= float(b["2S_IS_80"]) * 0.95) and (float(row["2S_VL_80"]) >= float(b["2S_VL_80"]) * 0.95)
    gain_ok = (
        (r_dev >= b_dev * 1.03 and r_2s >= b_2s * 1.01 and r_act >= b_act * 1.00 and r_mc >= b_mc * 1.01 and r_p10 >= b_p10 * 0.98)
        or (r_is > b_is and r_vl > b_vl and r_2s >= b_2s * 1.02 and r_mc >= b_mc * 1.02)
    )
    flags = []
    if int(row["add_n"]) >= 5 and pd.notna(row["add_mean80"]) and float(row["add_mean80"]) <= 0.0:
        flags.append("POISON_ADDS")
    if int(row["drop_n"]) >= 3 and pd.notna(row["drop_mean80"]) and float(row["drop_mean80"]) > 2.5 and float(row["diff_dmean80"]) <= 1.0:
        flags.append("KILL_WINNERS")
    if int(row["diff_days"]) >= 2 and (float(row["diff_dmean80"]) <= 0.0 or (pd.notna(row["diff_d_ex1_80"]) and float(row["diff_d_ex1_80"]) <= -0.5)):
        flags.append("DIFF_NEG_OR_TOP1_LUCK")
    sc_dev = 0.30 * (r_is / max(b_is, 1e-6)) + 0.30 * (r_vl / max(b_vl, 1e-6)) + 0.20 * (r_2s / max(b_2s, 1e-6)) + 0.20 * (r_mc / max(b_mc, 1e-6))
    return {"pass_is_val": active and era_ok and gain_ok and not flags, "dev_score": round(sc_dev, 4), "flags": ",".join(flags)}


def build_transient_prototypes(df: pd.DataFrame, dl2: pd.DataFrame, fv: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build Task 4 standalone transient swing masks & continuous tie-free scores (100% PIT)."""
    hyg = (
        (df["buyable_t1o"].to_numpy(np.int8) == 1) & (df["is_yizi"].to_numpy(np.int8) == 0)
        & (df["tox_90d_t1_0925"].to_numpy(np.int8) == 0) & (df["reg_risk_10d"].to_numpy(np.int16) == 0)
        & (df["t1_open_gap_pct"].to_numpy(np.float64) >= -2.0) & (df["t1_open_gap_pct"].to_numpy(np.float64) <= 4.5)
    )
    ret1 = pd.to_numeric(df["ret1"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    dma20 = pd.to_numeric(df["dist_ma20"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    avm20 = pd.to_numeric(df["amt_vs_ma20"], errors="coerce").fillna(1.0).to_numpy(np.float64)
    is_zt = pd.to_numeric(df["is_zt"], errors="coerce").fillna(0.0).to_numpy(np.float64) == 1.0
    lasa = pd.to_numeric(df["lhb_lasa_1d"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    ir20 = pd.to_numeric(dl2["intra_l2_rk_r20"], errors="coerce").fillna(0.5).to_numpy(np.float64)
    dl2_ex1 = pd.to_numeric(dl2["dl2_ex_r1"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    dl2_ex5 = pd.to_numeric(dl2["dl2_ex_r5"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    dl2_pup = pd.to_numeric(dl2["dl2_pct_up_1d"], errors="coerce").fillna(0.5).to_numpy(np.float64)
    tot = pd.to_numeric(dl2["total_score"], errors="coerce").fillna(25.0).to_numpy(np.float64)

    base_yz = hyg & fv["is_t12"] & fv["mid_yz"] & (is_zt == False) & (lasa <= 12.0)
    sc_base = 95.0 + 4.0 * fv["dl2_sh_rk"] + 3.0 * ir20 + np.clip(tot / 50.0, 0.0, 2.0) + np.clip(fv["prior_sh"], 0.0, 1.0)
    m_tr1 = base_yz & (fv["dl2_sh_rk"] >= 0.65) & (dl2_ex1 >= 0.010) & (dl2_pup >= 0.62) & (ret1 >= 0.03) & (dma20 >= -0.03) & (dma20 <= 0.16)
    m_tr2 = hyg & fv["is_t12"] & (fv["amt"] >= 10.0) & (fv["mv"] >= 50.0) & (fv["ff"] < 250.0) & (fv["zt60"] >= 2.0) & (is_zt == False) & (lasa <= 12.0) & (fv["dl2_sh_rk"] >= 0.65) & (dl2_ex5 >= 0.015) & (ir20 >= 0.65) & (ret1 >= 0.03) & (dma20 >= -0.03) & (dma20 <= 0.18)
    m_tr3 = base_yz & (fv["prior_sh"] >= 0.45) & (fv["dl1_ex1"] >= 0.008) & (fv["dl1_sh_sg"] >= 1.05) & (ret1 >= 0.03) & (dma20 >= -0.03) & (dma20 <= 0.18)
    m_tr4 = base_yz & (fv["dl2_sh_rk"] >= 0.65) & (dl2_ex5 >= 0.02) & (dma20 >= -0.03) & (dma20 <= 0.08) & (avm20 >= 0.45) & (avm20 <= 1.15) & (ret1 >= -0.04) & (ret1 <= 0.035)
    return {
        "TR1_DL2_IGN_MYZ": (m_tr1, sc_base),
        "TR2_DL2_CORE_CAP": (m_tr2, sc_base),
        "TR3_L1IGN_PRI_MYZ": (m_tr3, sc_base),
        "TR4_DL2_HOT_PB_MYZ": (m_tr4, sc_base),
    }


def run_dev25_inject_and_task4() -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_all = pd.read_parquet(core.L50_DIR / "l50_master_panel_2021_2026.parquet")
    df_dev = df_all[df_all["date"].astype(str) <= core.DEV_END].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    del df_all; gc.collect()
    px_dev = core.ref._get_px(core.DEV_END)
    base52 = exp_lib.build_exact_l52_base(df_dev, px_dev, core.DEV_END)
    dl2 = dl2b.build_daily_l2_features(df_dev, px_dev, core.DEV_END)
    fv = build_injection_vectors(df_dev, dl2, base52)

    ev = core.Dev25Evaluator(df_dev, {**base52, "sc_l51": base52["sc_l52"]}, px_dev)
    b_d = {k: v for k, v in ev.base_res.items() if not k.startswith("_")}
    b_u = _calc_uni_stats(ev, ev.base_top1)
    base_aut = {
        "add_n": 0, "add_is_n": 0, "add_vl_n": 0, "add_wr80": np.nan, "add_mean30": np.nan, "add_mean80": np.nan,
        "add_exTop1_80": np.nan, "drop_n": 0, "drop_is_n": 0, "drop_vl_n": 0, "drop_wr80": np.nan,
        "drop_mean30": np.nan, "drop_mean80": np.nan, "drop_exTop1_80": np.nan, "diff_days": 0,
        "diff_is_days": 0, "diff_vl_days": 0, "to_cash": 0, "rerank_days": 0, "diff_dmean80": 0.0,
        "diff_d_ex1_80": np.nan, "diff_win_pct": np.nan,
    }
    rows: list[dict[str, Any]] = [{
        "group": "BASE", "name": "L52_BASE", "branch": "ALL", "mode": "base", "switch": "ALL", "pval": 0.0,
        **b_d, **b_u, **base_aut, "pass_is_val": False, "dev_score": 1.0, "flags": "",
    }]
    specs = build_rd063_l52_specs()
    for sp in specs:
        d_vec = sp["delta_fn"](fv, 1.0, 1.0) if sp["delta_fn"] else None
        v_vec = sp["veto_fn"](fv, 1.0) if sp["veto_fn"] else None
        sc_n = exp_lib.apply_l52_variant(df_dev, base52, delta=d_vec, veto_mask=v_vec, branch_target=sp["branch"], mode=sp["mode"])
        res_v = ev.eval_variant(sc_n)
        aut_v = ev.autopsy_trades(sc_n, res_v["_top1"])
        u_v = _calc_uni_stats(ev, res_v["_top1"])
        v_d = {k: v for k, v in res_v.items() if not k.startswith("_")}
        jd = _judge_dev25({**v_d, **aut_v}, b_d)
        rows.append({
            "group": sp["group"], "name": sp["name"], "branch": sp["branch"], "mode": sp["mode"],
            "switch": sp["switch"], "pval": sp["pval"], **v_d, **u_v, **aut_v, **jd,
        })
    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "l52_era_injection_dev25.csv", index=False)

    # Task 4b: Standalone & L5.2-Filler Transient Prototypes on DEV25
    protos = build_transient_prototypes(df_dev, dl2, fv)
    ent_ti_all = df_dev["sig_ti"].to_numpy(np.int32) + 1
    l52_active_ets = set(ev.base_top1.keys())
    is_l52_empty = ~np.isin(ent_ti_all, list(l52_active_ets))
    hd10 = np.where(base52["sc_l52"] >= 95.0, base52["hd"], 10).astype(np.int16)
    ev10 = core.Dev25Evaluator(df_dev, {
        **base52, "sc_l51": base52["sc_l52"],
        "hd": np.full(len(df_dev), 10, dtype=np.int16),
        "tr": np.ones(len(df_dev), dtype=np.int32),
        "tie": pd.to_numeric(dl2["intra_l2_rk_r20"], errors="coerce").fillna(0.5).to_numpy(np.float64) + 0.1 * fv["dl2_sh_rk"],
        "veto": None,
    }, px_dev)
    ev_mix = core.Dev25Evaluator(df_dev, {
        **base52, "sc_l51": base52["sc_l52"], "hd": hd10,
        "tr": np.where(base52["sc_l52"] >= 95.0, base52["tr"], 0).astype(np.int32),
        "tie": np.where(base52["sc_l52"] >= 95.0, base52["tie"], pd.to_numeric(dl2["intra_l2_rk_r20"], errors="coerce").fillna(0.5).to_numpy(np.float64)),
    }, px_dev)
    t4_rows: list[dict[str, Any]] = []
    for pnm, (pmask, psc) in protos.items():
        for sw, mt in [("GE13T", 13000.0), ("GE17T", 17000.0), ("ALL", 0.0)]:
            m_st = pmask & (fv["mkt"] >= mt)
            sc_st = np.where(m_st, psc, -1e9)
            r_st = ev10.eval_variant(sc_st)
            u_st = _calc_uni_stats(ev10, r_st["_top1"])
            t4_rows.append({"proto": pnm, "role": "STANDALONE", "switch": sw, **{k: v for k, v in r_st.items() if not k.startswith("_")}, **u_st})
            if sw != "ALL":
                sc_mx = np.where(base52["sc_l52"] >= 95.0, base52["sc_l52"], np.where(m_st & is_l52_empty, psc, -1e9))
                r_mx = ev_mix.eval_variant(sc_mx)
                u_mx = _calc_uni_stats(ev_mix, r_mx["_top1"])
                t4_rows.append({"proto": pnm, "role": "L52_FILLER", "switch": sw, **{k: v for k, v in r_mx.items() if not k.startswith("_")}, **u_mx})
    t4_df = pd.DataFrame(t4_rows)
    t4_df.to_csv(OUT_DIR / "task4_transient_dev25.csv", index=False)
    print(f"[DEV25 INJECT+TASK4 DONE] specs={len(specs)} elapsed={time.time()-t0:.1f}s", flush=True)
    return res_df, t4_df


def run_task4a_dormant_forensics(df: pd.DataFrame, base52: dict[str, Any], dl2: pd.DataFrame) -> pd.DataFrame:
    """Gate-by-gate forensics explaining why SG and PB had 0 triggers in 26H2 vs DEV25 & 26H1."""
    ds = df["date"].astype(str).to_numpy()
    safe_m = (df["tox_90d_t1_0925"].to_numpy() == 0) & (df["reg_risk_10d"].to_numpy() == 0) & (df["is_yizi"].to_numpy() == 0)
    abps = df["abps"].to_numpy(np.float64)
    fc = df["fund_cnt"].to_numpy(np.float64)
    lasa = df["lhb_lasa_1d"].to_numpy(np.float64)
    safe_l48 = safe_m & ((lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0)))
    ret1, r20, r60 = df["ret1"].to_numpy(np.float64), df["ret20"].to_numpy(np.float64), df["ret60"].to_numpy(np.float64)
    dma20, dma60 = df["dist_ma20"].to_numpy(np.float64), df["dist_ma60"].to_numpy(np.float64)
    avm20, rturn = df["amt_vs_ma20"].to_numpy(np.float64), df["real_turn"].to_numpy(np.float64)
    is_zt = df["is_zt"].to_numpy(np.float64) == 1
    ma_bull, ma20_60 = df["ma_bull"].to_numpy(np.float64) == 1, df["ma20_gt_ma60"].to_numpy(np.float64) == 1
    rk1, rk20 = df["intra_sw2_rk_r1"].to_numpy(np.float64), df["intra_sw2_rk_r20"].to_numpy(np.float64)
    b180, hr30 = df["brk_180d"].to_numpy(np.float64), df["hr30"].to_numpy(np.float64)
    sw2_r20 = df["sw2_r20"].to_numpy(np.float64)
    buy_gap = (df["buyable_t1o"].to_numpy(np.int8) == 1) & (df["t1_open_gap_pct"].to_numpy(np.float64) >= -2.0) & (df["t1_open_gap_pct"].to_numpy(np.float64) <= 4.5)

    sg_gates = [
        ("SG_01_safe_abps_fc", safe_l48 & (abps >= 4.5) & (fc >= 4.0) & (~is_zt)),
        ("SG_02_ma_bull", ma_bull), ("SG_03_sw2_r20>=0.02", sw2_r20 >= 0.02),
        ("SG_04_rk20>=0.90&rk1>=0.84", (rk20 >= 0.90) & (rk1 >= 0.84)),
        ("SG_05_brk180>=0.88", b180 >= 0.88), ("SG_06_r20[0.18,0.85]&r60>=0.25", (r20 >= 0.18) & (r20 <= 0.85) & (r60 >= 0.25)),
        ("SG_07_ret1[0.04,0.165]", (ret1 >= 0.04) & (ret1 <= 0.165)),
        ("SG_08_avm20[1.1,2.8]&rturn<=25&dma60<=0.65", (avm20 >= 1.10) & (avm20 <= 2.80) & (rturn <= 25.0) & (dma60 <= 0.65)),
    ]
    pb_gates = [
        ("PB_01_safe_abps_fc", safe_l48 & (abps >= 4.2) & (fc >= 5.0) & (~is_zt)),
        ("PB_02_ma20_gt_ma60", ma20_60), ("PB_03_sw2_r20>=0.025", sw2_r20 >= 0.025),
        ("PB_04_rk20>=0.88", rk20 >= 0.88), ("PB_05_hr30>=1.5&r60>=0.45&r20>=0.08", (hr30 >= 1.50) & (r60 >= 0.45) & (r20 >= 0.08)),
        ("PB_06_ret1[-0.05,0.045]", (ret1 >= -0.05) & (ret1 <= 0.045)),
        ("PB_07_dma20[-0.015,0.20]", (dma20 >= -0.015) & (dma20 <= 0.20)),
        ("PB_08_avm20[0.45,1.15]&rturn<=24", (avm20 >= 0.45) & (avm20 <= 1.15) & (rturn <= 24.0)),
    ]
    rows: list[dict[str, Any]] = []
    for pnm, pm in [("DEV25", ds <= "2025-12-31"), ("P3a_26H1", (ds >= "2026-01-01") & (ds <= "2026-06-30")), ("P3b_26H2", ds >= "2026-07-01")]:
        n_tot = int(pm.sum())
        for br_nm, gates in [("SG", sg_gates), ("PB", pb_gates)]:
            cum = pm.copy()
            for gnm, gm in gates:
                cum = cum & gm
                rows.append({"period": pnm, "branch": br_nm, "gate": gnm, "solo_pass": int((pm & gm).sum()), "solo_pct": round(float((pm & gm).mean() * 100.0), 2), "cum_pass": int(cum.sum())})
            m_l48 = pm & (df["br_l48"].to_numpy() == br_nm) & (df["sc_l48"].to_numpy(np.float64) >= 95.0)
            m_l52 = pm & (base52["br"] == br_nm) & (base52["sc_l52"] >= 95.0)
            m_buy = m_l52 & buy_gap
            for gnm, gm in [(f"{br_nm}_09_L48_SC>=95", m_l48), (f"{br_nm}_10_L52_SC>=95", m_l52), (f"{br_nm}_11_BUYABLE_GAP", m_buy)]:
                rows.append({"period": pnm, "branch": br_nm, "gate": gnm, "solo_pass": int(gm.sum()), "solo_pct": round(float(gm.sum() / max(n_tot, 1) * 100.0), 4), "cum_pass": int(gm.sum())})
    return pd.DataFrame(rows)



def _ew80_uni_dict(df: pd.DataFrame, sc_vec: np.ndarray, base: dict[str, Any], px: dict[str, Any]) -> dict[str, Any]:
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, core.FULL_END, side="right")) - 1
    top1, *_ = ref._pick_and_sort_pool(df, sc_vec, base["hd"], None, None, -2.0, 4.5, 95.0, base["tr"], base["tie"], base["veto"], i1_cut)
    cb80, cs80 = calc_fee_rates(80.0)
    jj, hd = df["j"].to_numpy(np.int32), base["hd"]
    r_fu, r_26 = [], []
    for et in sorted(top1):
        ds_e = str(dates[et])
        if core.CUTOFF_924_LO <= ds_e <= core.CUTOFF_924_HI:
            continue
        r0 = top1[et]
        m = int(jj[r0])
        _, _, n80 = ref._trace_trade_px(px, m, et, i1_cut, int(hd[r0]), float(px["ao"][et, m]), cb80, cs80)
        v = n80 * 100.0
        r_fu.append(v)
        if ds_e >= core.OOS26_LO:
            r_26.append(v)

    def _u(arr: list[float], pfx: str) -> dict[str, Any]:
        if not arr:
            return {f"{pfx}_WR80": np.nan, f"{pfx}_Mean80": np.nan, f"{pfx}_Med80": np.nan, f"{pfx}_Ex3_Mean80": np.nan, f"{pfx}_Ex5_Mean80": np.nan}
        a = np.asarray(arr, dtype=np.float64)
        s = np.sort(a)
        return {
            f"{pfx}_WR80": round(float((a > 0).mean() * 100.0), 1),
            f"{pfx}_Mean80": round(float(a.mean()), 2),
            f"{pfx}_Med80": round(float(np.median(a)), 2),
            f"{pfx}_Ex3_Mean80": round(float(s[:-3].mean()), 2) if len(a) > 3 else np.nan,
            f"{pfx}_Ex5_Mean80": round(float(s[:-5].mean()), 2) if len(a) > 5 else np.nan,
        }
    return {**_u(r_fu, "FU"), **_u(r_26, "OOS26")}


def run_single_blind_unbox_2026() -> dict[str, Any]:
    """Single blind unbox on 5 frozen DEV25 candidates + 1.1T..2.2T plateau + Task 4 audit + 26H1/26H2 scan."""
    import stage1_l52_mainline_audit as s1a  # noqa: E402
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    freeze_names = [
        "NB_FF300_GE20T_ALL",
        "NB_FF400_GE17T_ALL",
        "NB_FF300_GE17T_ALL",
        "BND_NB_FF300_ALL_OR_T34_GE20T_ALL",
        "NB_WEAK_PRI_L1_GE17T_ALL",
    ]
    df = pd.read_parquet(core.L50_DIR / "l50_master_panel_2021_2026.parquet")
    px = core.ref._get_px(core.FULL_END)
    base52 = exp_lib.build_exact_l52_base(df, px, core.FULL_END)
    dl2 = dl2b.build_daily_l2_features(df, px, core.FULL_END)
    fv = build_injection_vectors(df, dl2, base52)
    drift_dl2 = dl2b.verify_truncation_drift_daily(df, dl2, "2024-12-31")
    print(f"[UNBOX] full rows={len(df)} dl2_trunc24_drift={drift_dl2:.2e}", flush=True)

    # Physical 2024-12-31 truncated base for candidate score drift check
    m_24 = df["date"].astype(str).to_numpy() <= "2024-12-31"
    df_24 = df.loc[m_24].reset_index(drop=True)
    px_24 = core.ref._get_px("2024-12-31")
    base52_24 = exp_lib.build_exact_l52_base(df_24, px_24, "2024-12-31")
    dl2_24 = dl2b.build_daily_l2_features(df_24, px_24, "2024-12-31")
    fv_24 = build_injection_vectors(df_24, dl2_24, base52_24)

    spec_map = {s["name"]: s for s in build_rd063_l52_specs()}
    cands: list[tuple[str, dict[str, Any] | None, np.ndarray, np.ndarray]] = [
        ("L52_BASE", None, base52["sc_l52"], base52_24["sc_l52"]),
    ]
    for fn in freeze_names:
        sp = spec_map[fn]
        d_f = sp["delta_fn"](fv, 1.0, 1.0) if sp["delta_fn"] else None
        v_f = sp["veto_fn"](fv, 1.0) if sp["veto_fn"] else None
        sc_f = exp_lib.apply_l52_variant(df, base52, delta=d_f, veto_mask=v_f, branch_target=sp["branch"], mode=sp["mode"])
        d_24 = sp["delta_fn"](fv_24, 1.0, 1.0) if sp["delta_fn"] else None
        v_24 = sp["veto_fn"](fv_24, 1.0) if sp["veto_fn"] else None
        sc_24 = exp_lib.apply_l52_variant(df_24, base52_24, delta=d_24, veto_mask=v_24, branch_target=sp["branch"], mode=sp["mode"])
        cands.append((fn, sp, sc_f, sc_24))

    rows, spot_all = [], {}
    p5_ref = None
    for nm, sp, sc_f, sc_24 in cands:
        met, p5_raw = s1a._compute_d15_metrics_full(df, sc_f, base52, px, p5_ref=p5_ref)
        if nm == "L52_BASE":
            p5_ref = p5_raw
            assert met["nDays"] == 254 and abs(met["EW_FU_30"] - 121.99) < 0.02 and abs(met["Act1S_FU_30"] - 552.88) < 0.05
        chk_m = (df["date"].astype(str).to_numpy() <= "2024-12-27") if (sp and sp["mode"] == "non_bumping") else m_24
        sc_24_a = sc_24[df_24["date"].astype(str).to_numpy() <= "2024-12-27"] if (sp and sp["mode"] == "non_bumping") else sc_24
        sc_drift = float(np.max(np.abs(np.where(sc_f[chk_m] > -1e8, sc_f[chk_m], -999.0) - np.where(sc_24_a > -1e8, sc_24_a, -999.0))))
        assert sc_drift < 1e-6, f"Score 2024 truncation drift for {nm}: {sc_drift}"
        j50 = s1a._run_joint50_mc(df, base52, px, exp_lib.build_l52_perturb_fn(sp, fv, df, base52))
        j50["Joint50_Retain_Pct"] = round(j50["Joint50_Act1S_Med"] / max(float(met["Act1S_FU_30"]), 1e-6) * 100.0, 1)
        uni = _ew80_uni_dict(df, sc_f, base52, px)
        scs = [] if nm == "L52_BASE" else core.spot_check_a_daily(df, base52["sc_l52"], sc_f, base52, px, core.FULL_END, top_k=5)
        spot_all[nm] = scs
        rows.append({"Kind": "FROZEN_UNBOX", "Spec": nm, **met, **uni, **j50, "Trunc24_Drift": round(sc_drift, 10), "SpotCheck_MaxDiff": max([x["abs_diff"] for x in scs], default=0.0)})

    # 1.1T..2.2T smooth turnover plateau for NB_FF300_ALL and NB_FF400_ALL
    for fam, ff_thr in [("PLATEAU_NB_FF300", 300.0), ("PLATEAU_NB_FF400", 400.0)]:
        for mt in (11000.0, 13000.0, 15000.0, 17000.0, 19000.0, 20000.0, 22000.0):
            sc_p = exp_lib.apply_l52_variant(df, base52, veto_mask=(fv["mkt"] >= mt) & (fv["ff"] >= ff_thr), branch_target="ALL", mode="non_bumping")
            met_p, _ = s1a._compute_d15_metrics_full(df, sc_p, base52, px, p5_ref=p5_ref)
            uni_p = _ew80_uni_dict(df, sc_p, base52, px)
            rows.append({"Kind": fam, "Spec": f"{fam}_GE{mt/1e4:.1f}T", **met_p, **uni_p, "Trunc24_Drift": 0.0, "SpotCheck_MaxDiff": 0.0})

    unbox_df = pd.DataFrame(rows)
    unbox_df.to_csv(OUT_DIR / "l52_era_injection_results.csv", index=False)
    (OUT_DIR / "rd063_spot_checks.json").write_text(json.dumps(spot_all, indent=2, ensure_ascii=False), encoding="utf-8")

    # Era & Turnover breakdown for L52_BASE + frozen candidates
    mdf_like = dl2.assign(stock_amt_yi=pd.to_numeric(df["amt_yi"], errors="coerce"))
    era_df = s1a.compute_era_turnover_breakdown(df, mdf_like, [(nm, sc_f) for nm, _, sc_f, _ in cands], base52, px)
    era_df.to_csv(OUT_DIR / "l52_era_turnover_breakdown.csv", index=False)

    # Print exact 2026 avoided trades for frozen candidates
    i1_cut = int(np.searchsorted(px["dates"], core.FULL_END, side="right")) - 1
    top1_b, *_ = ref._pick_and_sort_pool(df, base52["sc_l52"], base52["hd"], None, None, -2.0, 4.5, 95.0, base52["tr"], base52["tie"], base52["veto"], i1_cut)
    cb80, cs80 = calc_fee_rates(80.0)
    jj, hd = df["j"].to_numpy(np.int32), base52["hd"]
    av26_rows = []
    for nm, sp, sc_f, _ in cands[1:]:
        top1_n, *_ = ref._pick_and_sort_pool(df, sc_f, hd, None, None, -2.0, 4.5, 95.0, base52["tr"], base52["tie"], base52["veto"], i1_cut)
        for et in sorted(set(top1_b) - set(top1_n)):
            r0 = top1_b[et]
            if str(df["date"].iat[r0]) >= "2026-01-01":
                _, _, n80 = ref._trace_trade_px(px, int(jj[r0]), et, i1_cut, int(hd[r0]), float(px["ao"][et, int(jj[r0])]), cb80, cs80)
                av26_rows.append({"Spec": nm, "date": str(df["date"].iat[r0]), "code6": str(df["code6"].iat[r0]), "name": str(df["name"].iat[r0]), "br": str(base52["br"][r0]), "mkt_T": round(float(fv["mkt"][r0] / 1e4), 2), "ff": int(fv["ff"][r0]), "mv": round(float(fv["mv"][r0]), 1), "tier": str(fv["tier"][r0])[:2], "dl2rk": round(float(fv["dl2_sh_rk"][r0]), 2), "ret80_pct": round(n80 * 100.0, 2)})
    pd.DataFrame(av26_rows).to_csv(OUT_DIR / "rd063_2026_avoided_trades.csv", index=False)

    # Task 4a dormant forensics + Task 4b 2026 OOS single unbox on TR2 & TR3
    t4a_df = run_task4a_dormant_forensics(df, base52, dl2)
    t4a_df.to_csv(OUT_DIR / "task4a_dormant_forensics.csv", index=False)
    protos = build_transient_prototypes(df, dl2, fv)
    ent_ti_all = df["sig_ti"].to_numpy(np.int32) + 1
    is_l52_empty = ~np.isin(ent_ti_all, list(top1_b.keys()))
    t4b_rows = []
    hd10_v = np.full(len(df), 10, dtype=np.int16)
    tr1_v = np.ones(len(df), dtype=np.int32)
    tie_v = pd.to_numeric(dl2["intra_l2_rk_r20"], errors="coerce").fillna(0.5).to_numpy(np.float64) + 0.1 * fv["dl2_sh_rk"]
    base10 = {**base52, "hd": hd10_v, "tr": tr1_v, "tie": tie_v, "veto": None}
    base_mx = {**base52, "hd": np.where(base52["sc_l52"] >= 95.0, base52["hd"], 10).astype(np.int16), "tr": np.where(base52["sc_l52"] >= 95.0, base52["tr"], 0).astype(np.int32), "tie": np.where(base52["sc_l52"] >= 95.0, base52["tie"], tie_v)}
    for pnm in ("TR2_DL2_CORE_CAP", "TR3_L1IGN_PRI_MYZ"):
        pmask, psc = protos[pnm]
        for sw, mt in [("GE13T", 13000.0), ("GE17T", 17000.0)]:
            m_st = pmask & (fv["mkt"] >= mt)
            m_st_res, _ = s1a._compute_d15_metrics_full(df, np.where(m_st, psc, -1e9), base10, px, p5_ref=p5_ref)
            t4b_rows.append({"proto": pnm, "role": "STANDALONE", "switch": sw, **m_st_res})
            sc_mx = np.where(base52["sc_l52"] >= 95.0, base52["sc_l52"], np.where(m_st & is_l52_empty, psc, -1e9))
            m_mx_res, _ = s1a._compute_d15_metrics_full(df, sc_mx, base_mx, px, p5_ref=p5_ref)
            t4b_rows.append({"proto": pnm, "role": "L52_FILLER", "switch": sw, **m_mx_res})
    pd.DataFrame(t4b_rows).to_csv(OUT_DIR / "task4_dormant_and_transient_audit.csv", index=False)

    # Post-unboxing 6-dimension scan audit including 26H1 & 26H2
    scan_full = run_6dim_era_scan(df, dl2, base52, px, include_2026=True)
    scan_full.to_csv(OUT_DIR / "era_divergence_top_factors.csv", index=False)
    print(f"[UNBOX COMPLETE] elapsed={time.time()-t0:.1f}s", flush=True)
    return {"unbox": unbox_df, "avoided_2026": av26_rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dev25_scan", "dev25_inject", "unbox_2026"), default="unbox_2026")
    args = ap.parse_args()
    if args.mode == "dev25_scan":
        run_dev25_scan_only()
    elif args.mode == "dev25_inject":
        run_dev25_inject_and_task4()
    elif args.mode == "unbox_2026":
        run_single_blind_unbox_2026()
