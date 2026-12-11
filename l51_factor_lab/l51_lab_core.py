import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
FS_DIR = DATA_DIR / "feature_store"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
if str(L50_DIR) not in sys.path:
    sys.path.insert(0, str(L50_DIR))

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402

FORBIDDEN_SUBSTRS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq", "fwd_ew_", "fwd_oc_", "fwd_zt_")
IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-12-31"
OOS26_LO, OOS26_HI = "2026-01-01", "2026-12-02"
DEV_END = "2025-12-31"
FULL_END = "2026-12-02"
CUTOFF_924_LO, CUTOFF_924_HI = ref.CUTOFF_924_LO, ref.CUTOFF_924_HI

L51_BASELINE_PARITY = {
    "nDays": 255, "EW_FULL_30": 106.97, "EW_FULL_80": 70.40, "EW_FULL_120": 50.39,
    "2Slot_FULL_30": 69.54, "Act_1S_FULL_30": 552.88, "Act_1S_Ex3": 190.54,
    "OOS26_1S_30": 4.85, "MC50_Med": 361.66, "MC50_P10": 207.62,
}

L52_BASELINE_PARITY = {
    "nDays": 254, "EW_FULL_30": 121.99, "EW_FULL_80": 80.28, "EW_FULL_120": 57.46,
    "2Slot_FULL_30": 69.54, "Act_1S_FULL_30": 552.88, "Act_1S_Ex3": 190.54,
    "OOS26_1S_30": 4.85, "MC50_Med": 361.66, "MC50_P10": 210.25,
}


def compute_exact_avm_pair(df: pd.DataFrame, px: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact trading-day amt_vs_ma20 and prev_avm20 strictly from px up to sig_ti."""
    amt_m, ht_m = px["amt_yi"], px["ht"]
    ti_arr = df["sig_ti"].to_numpy(np.int32)
    jj_arr = df["j"].to_numpy(np.int32)
    cur_v = np.full(len(df), np.nan, dtype=np.float64)
    prv_v = np.full(len(df), np.nan, dtype=np.float64)
    for jv in np.unique(jj_arr):
        m_j = jj_arr == jv
        tr_pos = np.flatnonzero(ht_m[:, int(jv)])
        if not len(tr_pos):
            continue
        am_s = amt_m[tr_pos, int(jv)].astype(np.float64)
        cs = np.concatenate(([0.0], np.cumsum(am_s)))
        idx = np.arange(len(am_s))
        lo = np.maximum(0, idx - 19)
        avm_s = am_s / np.maximum((cs[idx + 1] - cs[lo]) / (idx - lo + 1), 0.05)
        r_idx = np.flatnonzero(m_j)
        pos_k = np.searchsorted(tr_pos, ti_arr[r_idx])
        ok = (pos_k < len(tr_pos)) & (tr_pos[np.minimum(pos_k, len(tr_pos) - 1)] == ti_arr[r_idx])
        cur_v[r_idx[ok]] = avm_s[pos_k[ok]]
        ok_p = ok & (pos_k >= 1)
        prv_v[r_idx[ok_p]] = avm_s[pos_k[ok_p] - 1]
    return cur_v, prv_v


def build_l51_base(
    df: pd.DataFrame, px: dict[str, Any], cutoff: str,
    m2_daily: dict[str, np.ndarray] | None = None,
    m3_mat: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build exact L51_CORE_CLEAN base scores (both pre-npol>=2 and final L51) strictly <= cutoff."""
    if m2_daily is None:
        m2_daily = s4a.build_m2_seesaw_pit(px, cutoff)
    if m3_mat is None:
        m3_mat = s4a.build_m3_resid_pit(px, cutoff)
    bun = s4a.build_pit_bundle(df, px, cutoff, m2_daily=m2_daily, m3_mat=m3_mat)
    l5_clean = s4a.apply_spec(df, bun, "L5_CORE_CLEAN")

    dates = df["date"].astype(str).to_numpy()
    sc48 = df["sc_l48"].to_numpy(np.float64)
    br48 = l5_clean["br"]
    zsxq_win = dates >= "2025-05-15"
    sil = zsxq_win & ((df["zsxq_gap"].to_numpy(np.float64) > 14.0) | (df["zsxq_cnt30"].to_numpy(np.float64) < 3.0))
    b0 = df["brok_cnt_90d"].to_numpy(np.float64) == 0.0
    fc_full = df["fund_full_cnt"].to_numpy(np.float64)
    pm_nh = df["pm_nh"].to_numpy(np.float64)
    cr_pen = np.clip((fc_full - 350.0) / 200.0, 0.0, 1.0) * (br48 != "PB") * (pm_nh == 0.0)
    sc_pre = np.where(br48 == "ROT", -1e9, sc48).copy()
    wc = np.abs(sc_pre - 95.01) < 1e-3
    sc_pre[wc & sil] -= 3.0
    sc_pre[wc & np.isin(br48, ["US", "PB", "POL"]) & b0] -= 3.0
    sc_pre[wc & (cr_pen > 0.3)] -= 3.5 * cr_pen[wc & (cr_pen > 0.3)]

    amt_yi = df["amt_yi"].to_numpy(np.float64)
    abps = df["abps"].to_numpy(np.float64)
    b_cnt = df["brok_cnt_90d"].to_numpy(np.float64)
    z_gap = df["zsxq_gap"].to_numpy(np.float64)
    z_c30 = df["zsxq_cnt30"].to_numpy(np.float64)
    strict_kick = (abps < 3.5) & (((b_cnt == 0.0) & (fc_full < 30.0)) | (zsxq_win & ((z_gap > 14.0) | (z_c30 < 3.0))))
    sc_pre = np.where((br48 == "POL") & strict_kick, -1e9, sc_pre)
    sc_pre[(br48 == "POL") & (sc_pre >= 95.0) & (amt_yi > 180.0)] -= 3.0
    sv30_hit = (bun["sv_org_30d"] >= 20) | (bun["sv_cnt_30d"] >= 2)
    sc_pre[(br48 == "US") & (sc_pre >= 88.0) & sv30_hit] += 4.0
    sc_pre[(br48 == "POL") & (sc_pre >= 95.0) & (bun["bt_inst_rfm_pct_60d"] > 0.5)] += 3.0
    wc_ori = np.abs(sc48 - 95.01) < 1e-3
    sc_pre[wc_ori & sil & (sc_pre > -1e8)] -= 2.0
    sc_pre[zsxq_win & (sc_pre >= 95.0) & (z_c30 > 25.0)] += 2.0

    avm_c, avm_p = compute_exact_avm_pair(df, px)
    c6_mask = (br48 != "POL") & np.isfinite(avm_p) & (avm_p < 1.5) & (avm_c >= 1.8)
    sc_l51 = np.where((l5_clean["sc"] >= 95.0) & c6_mask, -1e9, l5_clean["sc"])
    return {
        "sc_pre_npol": sc_pre, "sc_l51": sc_l51, "br": br48,
        "tr": l5_clean["tr"], "hd": l5_clean["hd"], "tie": l5_clean["tie"], "veto": l5_clean["veto"],
        "c6_mask": c6_mask, "avm20": avm_c, "prev_avm20": avm_p, "bun": bun,
    }


def inject_factor_scores(
    df: pd.DataFrame, base: dict[str, Any], delta: np.ndarray | None = None,
    veto_mask: np.ndarray | None = None, branch_target: str = "ALL", time_class: str = "A",
) -> np.ndarray:
    """Inject factor score delta/veto per branch & time bucket, preserving C6 non-POL veto and POL n>=2."""
    br = base["br"]
    sc0 = base["sc_pre_npol"]
    m_br = (br != "ROT") & (br != "NONE") if branch_target == "ALL" else (br == branch_target)
    m_elig = m_br & (sc0 > -1e8)
    d_vec = np.zeros(len(sc0), dtype=np.float64) if delta is None else np.nan_to_num(np.asarray(delta, dtype=np.float64), nan=0.0)
    v_vec = np.zeros(len(sc0), dtype=bool) if veto_mask is None else np.asarray(veto_mask, dtype=bool)

    if time_class == "B":
        # S+1 09:25 factor: POL n>=2 & C6 decide at S 15:00 BEFORE seeing S+1 open gap!
        sc_s15 = np.where((sc0 >= 95.0) & base["c6_mask"], -1e9, sc0)
        sc_s15 = s4a._apply_npol_ge2(df, sc_s15, br)
        m_act = m_elig & (sc_s15 > -1e8)
        return np.where(m_act, np.where(v_vec, -1e9, sc_s15 + d_vec), sc_s15)

    sc_new = np.where(m_elig, np.where(v_vec, -1e9, sc0 + d_vec), sc0)
    sc_new = np.where((sc_new >= 95.0) & base["c6_mask"], -1e9, sc_new)
    return s4a._apply_npol_ge2(df, sc_new, br)


def eval_80bps_and_ex(
    df: pd.DataFrame, sc: np.ndarray, hd: np.ndarray, tr: np.ndarray, tie: np.ndarray,
    veto: np.ndarray | None, px: dict[str, Any], end_date: str = FULL_END,
) -> dict[str, Any]:
    """Compute exact 80bps EW, 2Slot, Act_1S, 120bps Act_1S, and ExTop3/ExTop5 across windows."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    top1_by_ent, pool_by_ent, sig_ti, _, _, hd_v, jj = ref._pick_and_sort_pool(
        df, sc, hd, None, None, -2.0, 4.5, 95.0, tr, tie, veto, i1_cut,
    )
    s2_80 = rext.eval_k_slot_portfolio(
        px, df, pool_by_ent, sig_ti, jj, hd_v, None, None, veto, i0_full, i1_cut, K=2, rt_bps=80.0,
    )
    cb30, cs30 = calc_fee_rates(30.0)
    cb80, cs80 = calc_fee_rates(80.0)
    cb120, cs120 = calc_fee_rates(120.0)
    T_w = i1_cut + 1
    day_r80: list[list[float]] = [[] for _ in range(T_w)]
    tr80: dict[int, tuple[int, np.ndarray, float, int]] = {}
    tr120: dict[int, tuple[int, np.ndarray, float, int]] = {}
    ew_rows80, top1_rets30, top1_rets80 = [], [], []
    for et in sorted(top1_by_ent):
        if CUTOFF_924_LO <= str(dates[et]) <= CUTOFF_924_HI:
            continue
        r0 = top1_by_ent[et]
        m = int(jj[r0])
        px_in = float(px["ao"][et, m])
        ex80, dr80, net80 = ref._trace_trade_px(px, m, et, i1_cut, int(hd_v[r0]), px_in, cb80, cs80)
        ex120, dr120, net120 = ref._trace_trade_px(px, m, et, i1_cut, int(hd_v[r0]), px_in, cb120, cs120)
        _, _, net30 = ref._trace_trade_px(px, m, et, i1_cut, int(hd_v[r0]), px_in, cb30, cs30)
        tr80[et] = (ex80, dr80, net80, int(sig_ti[r0]))
        tr120[et] = (ex120, dr120, net120, int(sig_ti[r0]))
        top1_rets30.append(net30)
        top1_rets80.append(net80)
        for si, rv in enumerate(dr80):
            if et + si < T_w:
                day_r80[et + si].append(float(rv))
        ew_rows80.append({"entry_date": str(dates[et]), "exit_date": str(dates[min(ex80, i1_cut)]), "ret": net80})
    p80 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r80], dtype=np.float64)
    hf = np.array([1.0 if x else 0.0 for x in day_r80], dtype=np.float64)
    ew_df80 = pd.DataFrame(ew_rows80)
    ew80_fu = ref._slice_metrics(dates[:T_w], p80, hf, c300[:T_w], ew_df80, IS_LO, str(dates[i1_cut]))
    ew80_tr = ref._slice_metrics(dates[:T_w], p80, hf, c300[:T_w], ew_df80, IS_LO, IS_HI)
    ew80_vl = ref._slice_metrics(dates[:T_w], p80, hf, c300[:T_w], ew_df80, VAL_LO, VAL_HI)
    ew80_26 = ref._slice_metrics(dates[:T_w], p80, hf, c300[:T_w], ew_df80, OOS26_LO, str(dates[i1_cut]))
    act80 = ref._replay_single_slot(tr80, dates[:T_w], c300[:T_w], i0_full, i1_cut, 0)
    act120 = ref._replay_single_slot(tr120, dates[:T_w], c300[:T_w], i0_full, i1_cut, 0)
    ex5_30 = float(np.prod(np.sort(1.0 + np.asarray(top1_rets30))[:-5])) if len(top1_rets30) > 5 else 1.0
    ex5_80 = float(np.prod(np.sort(1.0 + np.asarray(top1_rets80))[:-5])) if len(top1_rets80) > 5 else 1.0
    return {
        "EW80_FU": ew80_fu["mult"], "EW80_TR": ew80_tr["mult"], "EW80_VL": ew80_vl["mult"], "EW80_26": ew80_26["mult"],
        "EW80_MDD": ew80_fu["mdd_pct"], "EW80_Cal": ew80_fu["calmar"], "EW80_Ex300": ew80_fu["ex300_pct"],
        "EW_Ex5_30": round(ex5_30, 2), "EW_Ex5_80": round(ex5_80, 2),
        "2S80_FU": s2_80["FULL"]["mult"], "2S80_TR": s2_80["TRAIN"]["mult"],
        "2S80_VL": s2_80["VAL"]["mult"], "2S80_26": s2_80["OOS26"]["mult"],
        "2S80_MDD": s2_80["FULL"]["mdd_pct"], "2S80_Cal": s2_80["FULL"]["calmar"],
        "Act1S80_FU": act80["mult"], "Act1S80_Ex3": act80["ex3_mult"], "Act1S80_MDD": act80["mdd_pct"],
        "Act1S80_Cal": act80["calmar"], "Act1S80_WR": act80["wr_pct"], "Act1S80_Ex300": act80["ex300_pct"],
        "Act1S120_FU": act120["mult"],
    }


def verify_l51_baseline_parity(df: pd.DataFrame, base: dict[str, Any], px: dict[str, Any], end_date: str = FULL_END) -> dict[str, Any]:
    """Assert 100% parity against frozen L51_CORE_CLEAN baseline before any factor audit."""
    r = rext.evaluate_strategy_ext(
        df, base["sc_l51"], base["hd"], sweet_lo=-2.0, sweet_hi=4.5, thr=95.0,
        tier_vec=base["tr"], tie_vec=base["tie"], veto_mask=base["veto"], px=px, end_date=end_date,
    )
    ex = eval_80bps_and_ex(df, base["sc_l51"], base["hd"], base["tr"], base["tie"], base["veto"], px, end_date)
    ew, s2, p5f, p5o = r["EW_Top1"], r["TwoSlot"]["30bps"], r["MC50_Perturb5"]["FULL"], r["MC50_Perturb5"]["OOS26"]
    par = {
        "nDays": int(ew["n_signal_days"]), "EW_FULL_30": ew["FULL_30"]["mult"], "EW_FULL_80": ex["EW80_FU"],
        "EW_FULL_120": ew["FULL_120"]["mult"], "2Slot_FULL_30": s2["FULL"]["mult"],
        "Act_1S_FULL_30": p5f["Actual_Start0"], "Act_1S_Ex3": p5f["Actual_Start0_Ex3"],
        "OOS26_1S_30": p5o["Actual_Start0"], "MC50_Med": p5f["Perturb5_Med"], "MC50_P10": p5f["Perturb5_P10"],
    }
    for k, exp in L51_BASELINE_PARITY.items():
        assert par[k] == exp, f"L5.1 PARITY MISMATCH on {k}: expected {exp}, got {par[k]}"
    return {"parity": par, "ref_ext": r, "ex80": ex, "p5_raw": r["perturb5_raw_mults"]}


def run_gate0_audit(
    df: pd.DataFrame, fdf: pd.DataFrame, fdf_trunc24: pd.DataFrame,
    specs: dict[str, dict[str, Any]], px: dict[str, Any],
) -> list[dict[str, Any]]:
    """Gate 0: PIT, coverage >=95% (or sparse event), 12m seasonality <=0.35, and 2024-12-31 truncation drift == 0.0."""
    assert "yfinance" not in sys.modules, "D12 VIOLATION"
    bad_cols = [c for c in list(df.columns) + list(fdf.columns) if any(k in c.lower() for k in FORBIDDEN_SUBSTRS)]
    assert not bad_cols, f"FORBIDDEN COLS DETECTED: {bad_cols}"
    assert not df["code6"].astype(str).str.endswith(".BJ").any(), "BJ STOCK LEAK"

    ds = df["date"].astype(str).to_numpy()
    m_ex924 = ~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI))
    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_vl = (ds >= VAL_LO) & (ds <= VAL_HI) & m_ex924
    m_26 = (ds >= OOS26_LO) & (ds <= OOS26_HI)
    m_24 = ds <= "2024-12-31"
    ym_m = pd.Series(ds).str[5:7]

    rows: list[dict[str, Any]] = []
    for fid, meta in specs.items():
        col = meta["val_col"]
        hit_col = meta["hit_col"]
        v = pd.to_numeric(fdf[col], errors="coerce").to_numpy(np.float64)
        h = fdf[hit_col].fillna(False).to_numpy(bool)
        cov_all = float(np.isfinite(v).mean() * 100.0)
        cov_is = float(np.isfinite(v[m_is]).mean() * 100.0)
        cov_vl = float(np.isfinite(v[m_vl]).mean() * 100.0)
        cov_26 = float(np.isfinite(v[m_26]).mean() * 100.0)
        hit_is = float(h[m_is].mean() * 100.0)
        hit_vl = float(h[m_vl].mean() * 100.0)
        hit_26 = float(h[m_26].mean() * 100.0)

        # 12-month seasonality range on DEV25 (2021-2025)
        m_dev = m_is | m_vl
        m_rates = pd.Series(h[m_dev].astype(float)).groupby(ym_m[m_dev].reset_index(drop=True)).mean()
        seas_rng = float(m_rates.max() - m_rates.min())

        # Physical 2024-12-31 truncation drift
        v_f24 = np.nan_to_num(v[m_24], nan=-999999.0)
        v_t24 = np.nan_to_num(pd.to_numeric(fdf_trunc24[col], errors="coerce").to_numpy(np.float64), nan=-999999.0)
        trunc_drift = float(np.max(np.abs(v_f24 - v_t24))) if len(v_f24) == len(v_t24) else 999.0

        # Anti-T12 check for breadth
        extra_note = ""
        if fid == "NF13_LOW_BREADTH_INVERSE":
            c_br = float(np.corrcoef(np.nan_to_num(v, nan=50.0), df["mkt_up_ratio"].to_numpy(np.float64) * 100.0)[0, 1])
            extra_note = f"corr(adv_pct,mkt_up_ratio)={c_br:.4f}"
            assert c_br > 0.99, f"T12 DOUBLE LAG SUSPECTED: corr={c_br:.4f}"

        cov_ok = True if meta.get("is_sparse", False) else (cov_is >= 95.0 and cov_vl >= 95.0)
        cont_ok = (hit_is > 0.0) and (hit_vl > 0.0)
        seas_ok = seas_rng <= 0.35
        trunc_ok = trunc_drift <= 1e-8
        g0_pass = cov_ok and cont_ok and seas_ok and trunc_ok
        rows.append({
            "fid": fid, "time_class": meta["time_class"], "is_sparse": bool(meta.get("is_sparse", False)),
            "cov_all_pct": round(cov_all, 2), "cov_is_pct": round(cov_is, 2),
            "cov_vl_pct": round(cov_vl, 2), "cov_26_pct": round(cov_26, 2),
            "hit_is_pct": round(hit_is, 2), "hit_vl_pct": round(hit_vl, 2), "hit_26_pct": round(hit_26, 2),
            "seas_12m_range": round(seas_rng, 4), "trunc_2024_drift": round(trunc_drift, 10),
            "gate0_pass": g0_pass, "note": extra_note,
        })
    return rows


def run_gate1_unbiased_scan(
    df: pd.DataFrame, fdf: pd.DataFrame, base: dict[str, Any],
    specs: dict[str, dict[str, Any]], px: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Gate 1: Unbiased IS & VAL bucket scan (80bps/120bps, non-crash, ex5-crowd) on Full Market & L5.1 Eligible Pool."""
    ds = df["date"].astype(str).to_numpy()
    ex924 = ~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI))
    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_vl = (ds >= VAL_LO) & (ds <= VAL_HI) & ex924
    hyg_std = (
        (df["buyable_t1o"].fillna(0).to_numpy() == 1)
        & (df["tox_90d_t1_0925"].fillna(0).to_numpy() == 0)
        & (df["reg_risk_10d"].fillna(0).to_numpy() == 0)
        & (df["t1_open_gap_pct"].fillna(99.0).to_numpy(np.float64) >= -2.0)
        & (df["t1_open_gap_pct"].fillna(99.0).to_numpy(np.float64) <= 4.5)
    )
    elig_pool = hyg_std & (base["sc_pre_npol"] > -1e8)

    cb30, cs30 = calc_fee_rates(30.0)
    cb80, cs80 = calc_fee_rates(80.0)
    cb120, cs120 = calc_fee_rates(120.0)
    f80 = ((1.0 - cs80) / (1.0 - cs30)) * ((1.0 + cb30) / (1.0 + cb80))
    f120 = ((1.0 - cs120) / (1.0 - cs30)) * ((1.0 + cb30) / (1.0 + cb120))
    r30 = df["fwd_l41exit_10d_net30"].to_numpy(np.float64)
    r80 = ((1.0 + r30) * f80 - 1.0) * 100.0
    r120 = ((1.0 + r30) * f120 - 1.0) * 100.0
    fin_r = np.isfinite(r80)

    c300 = px["c300_c"].astype(np.float64)
    c3_r1 = np.zeros(len(c300), dtype=np.float64)
    c3_r1[1:] = c300[1:] / np.maximum(c300[:-1], 1e-6) - 1.0
    noncrash = c3_r1[df["sig_ti"].to_numpy(np.int32)] > -0.015

    # Pool daily benchmarks (80bps & 120bps)
    def _pool_bmk(pm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = pm & fin_r
        g = pd.DataFrame({"d": ds[m], "r80": r80[m], "r120": r120[m]}).groupby("d").mean()
        return pd.Series(ds).map(g["r80"]).to_numpy(np.float64), pd.Series(ds).map(g["r120"]).to_numpy(np.float64)

    b80_mkt, b120_mkt = _pool_bmk(hyg_std)
    b80_el, b120_el = _pool_bmk(elig_pool)

    bucket_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for fid, meta in specs.items():
        b_labels = meta["bucket_labels"]
        b_codes = meta["bucket_fn"](df, fdf)
        is_mkt_daily = (fid == "NF13_LOW_BREADTH_INVERSE")
        for pool_nm, pm, b80, b120 in [
            ("FULL_HYG", hyg_std, b80_mkt, b120_mkt),
            ("L51_ELIG", elig_pool, b80_el, b120_el),
        ]:
            if is_mkt_daily:
                # Daily macro factor: compare each day against whole-period pool day-EW mean (not same-day mean)
                p_is = pm & fin_r & m_is
                p_vl = pm & fin_r & m_vl
                mu80_is = float(pd.DataFrame({"d": ds[p_is], "r": r80[p_is]}).groupby("d")["r"].mean().mean())
                mu80_vl = float(pd.DataFrame({"d": ds[p_vl], "r": r80[p_vl]}).groupby("d")["r"].mean().mean())
                mu120_is = float(pd.DataFrame({"d": ds[p_is], "r": r120[p_is]}).groupby("d")["r"].mean().mean())
                mu120_vl = float(pd.DataFrame({"d": ds[p_vl], "r": r120[p_vl]}).groupby("d")["r"].mean().mean())
                ex80 = np.where(m_is, r80 - mu80_is, np.where(m_vl, r80 - mu80_vl, r80 - b80))
                ex120 = np.where(m_is, r120 - mu120_is, np.where(m_vl, r120 - mu120_vl, r120 - b120))
            else:
                ex80, ex120 = r80 - b80, r120 - b120
            bkt_stats: list[dict[str, Any]] = []
            for bi, blbl in enumerate(b_labels):
                mb = pm & fin_r & (b_codes == bi)
                rec: dict[str, Any] = {"fid": fid, "pool": pool_nm, "bucket": blbl, "n_dev": int(mb[m_is | m_vl].sum())}
                for wnm, wm in [("IS", m_is), ("VAL", m_vl)]:
                    mw = mb & wm
                    if mw.sum() == 0:
                        rec[f"{wnm}_n"], rec[f"{wnm}_d"] = 0, 0
                        rec[f"{wnm}_dew80"], rec[f"{wnm}_dew120"] = np.nan, np.nan
                        rec[f"{wnm}_nc80"], rec[f"{wnm}_ex5_80"] = np.nan, np.nan
                        continue
                    gdf = pd.DataFrame({"d": ds[mw], "e80": ex80[mw], "e120": ex120[mw], "nc": noncrash[mw]}).groupby("d").agg(
                        n=("e80", "size"), e80=("e80", "mean"), e120=("e120", "mean"), nc=("nc", "first"),
                    )
                    rec[f"{wnm}_n"] = int(mw.sum())
                    rec[f"{wnm}_d"] = int(len(gdf))
                    rec[f"{wnm}_dew80"] = round(float(gdf["e80"].mean()), 3)
                    rec[f"{wnm}_dew120"] = round(float(gdf["e120"].mean()), 3)
                    g_nc = gdf[gdf["nc"]]
                    rec[f"{wnm}_nc80"] = round(float(g_nc["e80"].mean()), 3) if len(g_nc) else np.nan
                    g_ex5 = gdf.sort_values("n", ascending=False).iloc[5:] if len(gdf) > 5 else gdf.iloc[0:0]
                    rec[f"{wnm}_ex5_80"] = round(float(g_ex5["e80"].mean()), 3) if len(g_ex5) else np.nan
                bucket_rows.append(rec)
                bkt_stats.append(rec)

            # Check whether at least one bucket shows consistent IS & VAL edge >= 0.30pp (both noncrash & ex5)
            valid_b = [x for x in bkt_stats if x["IS_d"] >= 10 and x["VAL_d"] >= 10 and pd.notna(x["IS_nc80"]) and pd.notna(x["VAL_nc80"])]
            same_pos = [x for x in valid_b if x["IS_nc80"] >= 0.30 and x["VAL_nc80"] >= 0.30 and pd.notna(x["IS_ex5_80"]) and x["IS_ex5_80"] > 0 and pd.notna(x["VAL_ex5_80"]) and x["VAL_ex5_80"] > 0]
            same_neg = [x for x in valid_b if x["IS_nc80"] <= -0.30 and x["VAL_nc80"] <= -0.30 and pd.notna(x["IS_ex5_80"]) and x["IS_ex5_80"] < 0 and pd.notna(x["VAL_ex5_80"]) and x["VAL_ex5_80"] < 0]
            status = "GATE1_PASS" if (same_pos or same_neg) else "GATE1_CONDITIONAL"
            dir_obs = "POS" if (len(same_pos) >= len(same_neg) and same_pos) else ("REV" if same_neg else "NEUTRAL")
            summary_rows.append({
                "fid": fid, "pool": pool_nm, "gate1_status": status, "dir_obs": dir_obs,
                "n_pos_bkts": len(same_pos), "n_neg_bkts": len(same_neg),
            })
    return bucket_rows, summary_rows


class Dev25Evaluator:
    """Fast cached Gate 2+3 evaluator strictly locked on IS+VAL (<= 2025-12-31, ZERO 2026 peeking)."""

    def __init__(self, df: pd.DataFrame, base: dict[str, Any], px: dict[str, Any]) -> None:
        self.df = df
        self.base = base
        self.px = px
        self.dates = px["dates"]
        self.c300 = px["c300_c"]
        self.i0 = int(np.searchsorted(self.dates, IS_LO, side="left"))
        self.i1_cut = int(np.searchsorted(self.dates, DEV_END, side="right")) - 1
        self.i0_val = int(np.searchsorted(self.dates, VAL_LO, side="left"))
        self.sig_ti = df["sig_ti"].to_numpy(np.int32)
        self.ent_ti = self.sig_ti + 1
        self.jj = df["j"].to_numpy(np.int32)
        self.ds = df["date"].astype(str).to_numpy()
        self.c6 = df["code6"].astype(str).to_numpy()
        self.hd = base["hd"]
        self.tr = base["tr"]
        self.tie = base["tie"]
        self.veto = base["veto"]
        self.gap = df["t1_open_gap_pct"].to_numpy(np.float64)
        self.buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
        self.m_924 = (self.ds >= CUTOFF_924_LO) & (self.ds <= CUTOFF_924_HI)
        self.elig_dev = (
            self.buy_ok & (self.ent_ti < self.i1_cut) & (~self.m_924)
            & (self.gap >= -2.0) & (self.gap <= 4.5) & (self.ds <= DEV_END)
        )
        self.fees = {b: calc_fee_rates(b) for b in (30.0, 80.0, 120.0)}
        self._trace_cache: dict[tuple[int, int, float], tuple[int, np.ndarray, float]] = {}
        self._pool_cache: dict[bytes, dict[str, Any]] = {}
        self.base_pass = (base["sc_l51"] >= 95.0) & self.elig_dev
        self.base_res = self.eval_variant(base["sc_l51"], is_base=True)
        self.base_top1 = self.base_res["_top1"]

    def _get_trace(self, r0: int, rt_bps: float) -> tuple[int, np.ndarray, float]:
        hb = int(self.hd[r0])
        key = (r0, hb, rt_bps)
        if key not in self._trace_cache:
            et = int(self.ent_ti[r0])
            m = int(self.jj[r0])
            cb, cs = self.fees[rt_bps]
            self._trace_cache[key] = ref._trace_trade_px(
                self.px, m, et, self.i1_cut, hb, float(self.px["ao"][et, m]), cb, cs,
            )
        return self._trace_cache[key]

    def _kslot(self, pool_by_ent: dict[int, list[int]], rt_bps: float) -> dict[str, Any]:
        Tw = self.i1_cut - self.i0 + 1
        slot_dr = np.zeros((2, Tw), dtype=np.float64)
        slot_act = np.zeros((2, Tw), dtype=bool)
        busy, held_j = [-1, -1], [-1, -1]
        trades: list[dict[str, Any]] = []
        veto_b = self.veto
        for t in range(self.i0, self.i1_cut):
            ds_t = str(self.dates[t])
            if CUTOFF_924_LO <= ds_t <= CUTOFF_924_HI:
                continue
            free_s = [k for k in (0, 1) if t > busy[k]]
            if not free_s or t not in pool_by_ent:
                continue
            hj = {held_j[k] for k in (0, 1) if busy[k] >= t and held_j[k] >= 0}
            ch = -1
            for rid in pool_by_ent[t]:
                if veto_b is not None and bool(veto_b[rid]):
                    continue
                if int(self.sig_ti[rid]) >= self.i0 and int(self.jj[rid]) not in hj:
                    ch = int(rid)
                    break
            if ch < 0:
                continue
            ex_t, dr, net_r = self._get_trace(ch, rt_bps)
            k0 = free_s[0]
            dur = min(len(dr), self.i1_cut - t + 1)
            slot_dr[k0, t - self.i0 : t - self.i0 + dur] = dr[:dur]
            slot_act[k0, t - self.i0 : t - self.i0 + dur] = True
            busy[k0], held_j[k0] = int(ex_t), int(self.jj[ch])
            trades.append({"entry_date": ds_t, "exit_date": str(self.dates[min(ex_t, self.i1_cut)]), "ret": float(net_r)})
        p_dr, p_hf = np.mean(slot_dr, axis=0), np.any(slot_act, axis=0).astype(np.float64)
        t_df = pd.DataFrame(trades)
        d_sub, c_sub = self.dates[self.i0 : self.i1_cut + 1], self.c300[self.i0 : self.i1_cut + 1]
        return {
            nm: ref._slice_metrics(d_sub, p_dr, p_hf, c_sub, t_df, lo, hi)
            for nm, lo, hi in [("IS", IS_LO, IS_HI), ("VAL", VAL_LO, VAL_HI), ("DEV", IS_LO, DEV_END)]
        }

    def eval_variant(self, sc: np.ndarray, is_base: bool = False) -> dict[str, Any]:
        sc_a = np.asarray(sc, dtype=np.float64)
        m_ok = np.isfinite(sc_a) & (sc_a >= 95.0) & self.elig_dev
        idxs = np.flatnonzero(m_ok)
        if not len(idxs):
            return {
                "nDays": 0, "EW_IS_30": 1.0, "EW_VL_30": 1.0, "EW_DEV_30": 1.0,
                "EW_IS_80": 1.0, "EW_VL_80": 1.0, "EW_DEV_80": 1.0, "EW_DEV_120": 1.0,
                "EW_DEV_MDD": 0.0, "2S_IS_80": 1.0, "2S_VL_80": 1.0, "2S_DEV_80": 1.0,
                "2S_DEV_30": 1.0, "2S_DEV_120": 1.0, "2S_DEV_MDD": 0.0,
                "Act1S_DEV_30": 1.0, "Act1S_DEV_80": 1.0, "MC50_Med": 1.0, "MC50_P10": 1.0,
                "Beat_L51_Pct": 0.0, "_top1": {}, "_p5_raw": [1.0] * 50,
            }
        order = np.lexsort((self.c6[idxs], -self.tie[idxs], -sc_a[idxs], -self.tr[idxs], self.ent_ti[idxs]))
        idxs_s = idxs[order]
        sig_key = idxs_s.tobytes()
        if (not is_base) and sig_key in self._pool_cache:
            return self._pool_cache[sig_key]

        et_s = self.ent_ti[idxs_s]
        splits = np.flatnonzero(np.diff(et_s)) + 1
        starts, ends = np.concatenate([[0], splits]), np.concatenate([splits, [len(idxs_s)]])
        top1: dict[int, int] = {}
        pool: dict[int, list[int]] = {}
        for s, e in zip(starts, ends):
            et = int(et_s[s])
            rids = idxs_s[s:e].tolist()
            pool[et] = rids
            if self.veto is None or not bool(self.veto[rids[0]]):
                top1[et] = rids[0]

        Tw = self.i1_cut + 1
        dr30, dr80, dr120 = [[] for _ in range(Tw)], [[] for _ in range(Tw)], [[] for _ in range(Tw)]
        tr30, tr80 = {}, {}
        ew_r30, ew_r80, ew_r120 = [], [], []
        for et in sorted(top1):
            if CUTOFF_924_LO <= str(self.dates[et]) <= CUTOFF_924_HI:
                continue
            r0 = top1[et]
            ex30, d30, n30 = self._get_trace(r0, 30.0)
            ex80, d80, n80 = self._get_trace(r0, 80.0)
            ex120, d120, n120 = self._get_trace(r0, 120.0)
            tr30[et] = (ex30, d30, n30, int(self.sig_ti[r0]))
            tr80[et] = (ex80, d80, n80, int(self.sig_ti[r0]))
            for si in range(len(d30)):
                if et + si < Tw:
                    dr30[et + si].append(float(d30[si]))
                    dr80[et + si].append(float(d80[si]))
                    dr120[et + si].append(float(d120[si]))
            ed_s, ex_s = str(self.dates[et]), str(self.dates[min(ex30, self.i1_cut)])
            ew_r30.append({"entry_date": ed_s, "exit_date": ex_s, "ret": n30})
            ew_r80.append({"entry_date": ed_s, "exit_date": ex_s, "ret": n80})
            ew_r120.append({"entry_date": ed_s, "exit_date": ex_s, "ret": n120})

        d_cut, c_cut = self.dates[:Tw], self.c300[:Tw]
        hf = np.array([1.0 if x else 0.0 for x in dr30], dtype=np.float64)
        p30 = np.array([float(np.mean(x)) if x else 0.0 for x in dr30], dtype=np.float64)
        p80 = np.array([float(np.mean(x)) if x else 0.0 for x in dr80], dtype=np.float64)
        p120 = np.array([float(np.mean(x)) if x else 0.0 for x in dr120], dtype=np.float64)
        df30, df80, df120 = pd.DataFrame(ew_r30), pd.DataFrame(ew_r80), pd.DataFrame(ew_r120)
        m30 = {k: ref._slice_metrics(d_cut, p30, hf, c_cut, df30, lo, hi) for k, lo, hi in [("IS", IS_LO, IS_HI), ("VL", VAL_LO, VAL_HI), ("DEV", IS_LO, DEV_END)]}
        m80 = {k: ref._slice_metrics(d_cut, p80, hf, c_cut, df80, lo, hi) for k, lo, hi in [("IS", IS_LO, IS_HI), ("VL", VAL_LO, VAL_HI), ("DEV", IS_LO, DEV_END)]}
        m120 = ref._slice_metrics(d_cut, p120, hf, c_cut, df120, IS_LO, DEV_END)
        s2_30, s2_80, s2_120 = self._kslot(pool, 30.0), self._kslot(pool, 80.0), self._kslot(pool, 120.0)
        act80 = ref._replay_single_slot(tr80, d_cut, c_cut, self.i0, self.i1_cut, 0)
        ref_raw = None if is_base else self.base_res["_p5_raw"]
        p5_sum, p5_raw = rext.eval_mc50_perturb5_window(tr30, d_cut, c_cut, self.i0, self.i1_cut, 0.05, 50, 42, ref_raw)

        out = {
            "nDays": len(ew_r30),
            "EW_IS_30": m30["IS"]["mult"], "EW_VL_30": m30["VL"]["mult"], "EW_DEV_30": m30["DEV"]["mult"],
            "EW_IS_80": m80["IS"]["mult"], "EW_VL_80": m80["VL"]["mult"], "EW_DEV_80": m80["DEV"]["mult"],
            "EW_DEV_120": m120["mult"], "EW_DEV_MDD": m80["DEV"]["mdd_pct"],
            "2S_IS_80": s2_80["IS"]["mult"], "2S_VL_80": s2_80["VAL"]["mult"], "2S_DEV_80": s2_80["DEV"]["mult"],
            "2S_DEV_30": s2_30["DEV"]["mult"], "2S_DEV_120": s2_120["DEV"]["mult"], "2S_DEV_MDD": s2_80["DEV"]["mdd_pct"],
            "Act1S_DEV_30": p5_sum["Actual_Start0"], "Act1S_DEV_80": act80["mult"],
            "MC50_Med": p5_sum["Perturb5_Med"], "MC50_P10": p5_sum["Perturb5_P10"],
            "Beat_L51_Pct": p5_sum["Beat_L48_Pct"], "_top1": top1, "_p5_raw": p5_raw,
        }
        if not is_base:
            self._pool_cache[sig_key] = out
        return out

    def autopsy_trades(self, sc_new: np.ndarray, top1_new: dict[int, int]) -> dict[str, Any]:
        """Compute marginal add_n / drop_n and Top-1 diff_days trade autopsy on DEV25 (IS+VAL)."""
        new_pass = np.isfinite(sc_new) & (sc_new >= 95.0) & self.elig_dev
        add_idx = np.flatnonzero((~self.base_pass) & new_pass)
        drop_idx = np.flatnonzero(self.base_pass & (~new_pass))

        def _grp_stats(idxs: np.ndarray, pfx: str) -> dict[str, Any]:
            n = int(len(idxs))
            if n == 0:
                return {f"{pfx}_n": 0, f"{pfx}_is_n": 0, f"{pfx}_vl_n": 0, f"{pfx}_wr80": np.nan,
                        f"{pfx}_mean30": np.nan, f"{pfx}_mean80": np.nan, f"{pfx}_exTop1_80": np.nan}
            r30 = np.array([self._get_trace(int(r), 30.0)[2] * 100.0 for r in idxs], dtype=np.float64)
            r80 = np.array([self._get_trace(int(r), 80.0)[2] * 100.0 for r in idxs], dtype=np.float64)
            d_i = self.ds[idxs]
            return {
                f"{pfx}_n": n, f"{pfx}_is_n": int((d_i <= IS_HI).sum()), f"{pfx}_vl_n": int((d_i >= VAL_LO).sum()),
                f"{pfx}_wr80": round(float((r80 > 0).mean() * 100.0), 1),
                f"{pfx}_mean30": round(float(r30.mean()), 2), f"{pfx}_mean80": round(float(r80.mean()), 2),
                f"{pfx}_exTop1_80": round(float(np.sort(r80)[:-1].mean()), 2) if n > 1 else np.nan,
            }

        a_st = _grp_stats(add_idx, "add")
        d_st = _grp_stats(drop_idx, "drop")
        all_ets = sorted(set(self.base_top1.keys()) | set(top1_new.keys()))
        deltas80, d_is, d_vl, n_tocash, n_rerank = [], 0, 0, 0, 0
        for et in all_ets:
            rb, rn = self.base_top1.get(et), top1_new.get(et)
            if rb == rn:
                continue
            ds_e = str(self.dates[et])
            if ds_e <= IS_HI:
                d_is += 1
            else:
                d_vl += 1
            r_b = self._get_trace(rb, 80.0)[2] * 100.0 if rb is not None else 0.0
            r_n = self._get_trace(rn, 80.0)[2] * 100.0 if rn is not None else 0.0
            if rn is None:
                n_tocash += 1
            elif rb is not None:
                n_rerank += 1
            deltas80.append(r_n - r_b)
        nd = len(deltas80)
        da = np.asarray(deltas80, dtype=np.float64)
        diff_st = {
            "diff_days": nd, "diff_is_days": d_is, "diff_vl_days": d_vl,
            "to_cash": n_tocash, "rerank_days": n_rerank,
            "diff_dmean80": round(float(da.mean()), 2) if nd else 0.0,
            "diff_d_ex1_80": round(float(np.sort(da)[:-1].mean()), 2) if nd > 1 else np.nan,
            "diff_win_pct": round(float((da > 0).mean() * 100.0), 1) if nd else np.nan,
        }
        return {**a_st, **d_st, **diff_st}


def judge_track1_gate23(df_branch: pd.DataFrame) -> dict[str, Any]:
    """Judge one (factor, branch) ladder strictly on IS+VAL against Traps T1/T2/T3."""
    if df_branch.empty:
        return {"gate23_pass": False, "winning_side": "NONE", "passing_steps": [], "flags": ["EMPTY"]}
    b = df_branch.iloc[0]
    b_is80, b_vl80, b_dev80 = float(b["EW_IS_80"]), float(b["EW_VL_80"]), float(b["EW_DEV_80"])
    b_2s80, b_act80, b_mdd = float(b["2S_DEV_80"]), float(b["Act1S_DEV_80"]), float(b["EW_DEV_MDD"])
    b_mc50, b_p10 = float(b["MC50_Med"]), float(b["MC50_P10"])

    step_seq: dict[str, list[tuple[str, float, bool, list[str]]]] = {}
    pass_steps, pos_wins, rev_wins = [], [], []
    all_flags: list[str] = []

    def _subfam(vn: str) -> str:
        if vn.startswith("POS_PWL"):
            return "POS_PWL"
        if vn.startswith("POS_"):
            return "POS_STEP"
        if vn.startswith("REV_PWL"):
            return "REV_PWL"
        if vn.startswith("REV_GT3"):
            return "REV_GT3"
        if vn.startswith("REV_"):
            return "REV_STEP"
        return "ALT"

    for rd in df_branch.iloc[1:].to_dict("records"):
        vname = str(rd["step"])
        side = "POS" if vname.startswith("POS_") else ("REV" if vname.startswith("REV_") else "ALT")
        fam = _subfam(vname)
        v_is80, v_vl80, v_dev80 = float(rd["EW_IS_80"]), float(rd["EW_VL_80"]), float(rd["EW_DEV_80"])
        v_2s80, v_act80, v_mdd = float(rd["2S_DEV_80"]), float(rd["Act1S_DEV_80"]), float(rd["EW_DEV_MDD"])
        v_mc50, v_p10 = float(rd["MC50_Med"]), float(rd["MC50_P10"])
        n_chg = int(rd["add_n"]) + int(rd["drop_n"]) + int(rd["diff_days"])

        active_ok = (int(rd["add_n"]) + int(rd["drop_n"]) >= 5) or (int(rd["rerank_days"]) >= 5)
        era_ok = (v_is80 >= b_is80 * 0.98) and (v_vl80 >= b_vl80 * 0.98) and (float(rd["2S_IS_80"]) >= float(b["2S_IS_80"]) * 0.95) and (float(rd["2S_VL_80"]) >= float(b["2S_VL_80"]) * 0.95)
        gain_ok = (
            (v_dev80 >= b_dev80 * 1.04 and float(rd["2S_DEV_80"]) >= b_2s80 * 1.02 and v_act80 >= b_act80 * 1.01 and v_mc50 >= b_mc50 * 1.02 and v_p10 >= b_p10 * 1.00)
            or (abs(v_mdd) <= abs(b_mdd) - 1.5 and v_dev80 >= b_dev80 * 0.98 and v_p10 >= b_p10 * 1.00)
        )
        # Autopsy T1/T3 guards
        row_flags: list[str] = []
        if int(rd["add_n"]) >= 5 and pd.notna(rd["add_mean80"]) and float(rd["add_mean80"]) <= 0.0:
            row_flags.append("T1_POISON_ADDS")
        if int(rd["drop_n"]) >= 3 and pd.notna(rd["drop_mean80"]) and float(rd["drop_mean80"]) > 2.0 and float(rd["diff_dmean80"]) <= 1.0:
            row_flags.append("T3_KILL_WINNERS")
        if int(rd["diff_days"]) >= 2 and (float(rd["diff_dmean80"]) <= 0.0 or (pd.notna(rd["diff_d_ex1_80"]) and float(rd["diff_d_ex1_80"]) <= -0.5)):
            row_flags.append("DIFF_NEG_OR_TOP1_LUCK")

        ok = active_ok and era_ok and gain_ok and (len(row_flags) == 0)
        step_seq.setdefault(fam, []).append((vname, v_dev80, ok, row_flags))
        if ok:
            pass_steps.append(vname)
            (pos_wins if side == "POS" else rev_wins).append(vname)
        all_flags.extend(row_flags)

    flags: list[str] = []
    if pos_wins and rev_wins:
        flags.append("T2_BIDIR_BOTH_WIN")
    fam_pass: list[str] = []
    for fam, seq in step_seq.items():
        if any(x[2] for x in seq):
            first_i = next(i for i, x in enumerate(seq) if x[2])
            if any(seq[j][1] < b_dev80 * 0.97 for j in range(first_i)):
                flags.append(f"T2_{fam}_FOLDBACK")
            elif sum(1 for x in seq if x[2]) >= 2:
                fam_pass.append(fam)
    if pass_steps and not fam_pass and not any("FOLDBACK" in f for f in flags):
        flags.append("SINGLE_POINT_PLATEAU_LT2")
    passed = (len(fam_pass) >= 1) and (len(flags) == 0)
    win_side = "POS" if (pos_wins and not rev_wins) else ("REV" if (rev_wins and not pos_wins) else ("BOTH_NOISE" if pos_wins and rev_wins else "NONE"))
    return {
        "gate23_pass": passed, "winning_side": win_side, "passing_steps": pass_steps,
        "flags": sorted(set(flags + all_flags)),
        "best_step": max(pass_steps, key=lambda s: float(df_branch.loc[df_branch["step"] == s, "EW_DEV_80"].iloc[0])) if pass_steps else "",
    }


def run_gate4_collinearity(
    df: pd.DataFrame, fdf: pd.DataFrame, base: dict[str, Any], specs: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Gate 4: Pearson r & Jaccard vs ALL existing L5.1 atoms on L51_ELIG & FULL_HYG (DEV25)."""
    ds = df["date"].astype(str).to_numpy()
    ex924 = ~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI))
    m_dev = (ds >= IS_LO) & (ds <= DEV_END) & ex924
    hyg = (
        (df["buyable_t1o"].fillna(0).to_numpy() == 1)
        & (df["tox_90d_t1_0925"].fillna(0).to_numpy() == 0)
        & (df["reg_risk_10d"].fillna(0).to_numpy() == 0)
        & (df["t1_open_gap_pct"].fillna(99.0).to_numpy(np.float64) >= -2.0)
        & (df["t1_open_gap_pct"].fillna(99.0).to_numpy(np.float64) <= 4.5)
    )
    elig_mask = m_dev & hyg & (base["sc_pre_npol"] > -1e8)
    hyg_mask = m_dev & hyg

    bun = base["bun"]
    atom_vecs: dict[str, np.ndarray] = {}
    atom_cols = [
        "ret1", "ret5", "ret20", "ret60", "dist_ma5", "dist_ma20", "dist_ma60", "pos60", "dd20", "hr30", "brk_180d",
        "is_zt", "is_20cm", "amt_yi", "abps", "amt_vs_ma20", "real_turn", "real_turn_20d", "ma_bull", "ma20_gt_ma60",
        "sw2_r20", "sw2_dd120", "sw2_pct_r20", "intra_sw2_rk_r1", "intra_sw2_rk_r20", "mkt_rk_r1", "mkt_rk_abps",
        "lhb_inst_1d", "lhb_inst_10d", "lhb_inst_cnt60", "lhb_lasa_1d", "lhb_lasa_5d",
        "fund_cnt", "fund_full_cnt", "fund_yoy_log", "pm_nh", "pm1_cnt", "hn_clean",
        "inst_survey_60d", "inst_survey_org_60d", "brok_cnt_90d", "brok_orgs_90d", "brok_gap",
        "zsxq_cnt30", "zsxq_gap", "zsxq_90", "ew_r5", "ew_dd20", "c3_dd120", "mkt_zt20_cnt", "mkt_up_ratio",
        "climax_mine", "pol_dom_5d", "pol_macro_shock", "pol_crack_5d", "pol_rescue_10d", "pol_liq_5d",
        "us_cid", "us_scissor_20d", "us_scissor_60d", "us_chain_ex20", "us_r1",
        "t2_dual_t4", "t2_bsub_sp2", "t2_bsub_ext_zt_sh", "t2_any_brk", "fine_sub_buw", "b2_bad", "t1_open_gap_pct",
    ]
    for c in atom_cols:
        if c in df.columns:
            atom_vecs[c] = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float64)
    atom_vecs["prev_avm20"] = base["prev_avm20"]
    atom_vecs["sv_cnt_30d"] = np.asarray(bun["sv_cnt_30d"], dtype=np.float64)
    atom_vecs["sv_org_30d"] = np.asarray(bun["sv_org_30d"], dtype=np.float64)
    atom_vecs["bt_inst_rfm_pct_60d"] = np.asarray(bun["bt_inst_rfm_pct_60d"], dtype=np.float64)

    rows: list[dict[str, Any]] = []
    summary: dict[str, dict[str, Any]] = {}
    for fid, meta in specs.items():
        fv = pd.to_numeric(fdf[meta["val_col"]], errors="coerce").to_numpy(np.float64)
        fh = fdf[meta["hit_col"]].fillna(False).to_numpy(bool)
        top_elig, top_hyg = (0.0, ""), (0.0, "")
        best_jacc = 0.0
        for pool_nm, pm in [("L51_ELIG", elig_mask), ("FULL_HYG", hyg_mask)]:
            for aname, av in atom_vecs.items():
                m = pm & np.isfinite(fv) & np.isfinite(av)
                if m.sum() < 30 or np.std(fv[m]) < 1e-12 or np.std(av[m]) < 1e-12:
                    continue
                r = float(np.corrcoef(fv[m], av[m])[0, 1])
                ab = av[m] > 0
                ab_rate = float(ab.mean())
                fb = fh[m]
                un = int((fb | ab).sum())
                jc = float((fb & ab).sum() / un) if (un > 0 and ab_rate <= 0.65) else 0.0
                ar = abs(r)
                if pool_nm == "L51_ELIG" and ar > top_elig[0]:
                    top_elig = (ar, f"{aname}({r:+.3f})")
                if pool_nm == "FULL_HYG" and ar > top_hyg[0]:
                    top_hyg = (ar, f"{aname}({r:+.3f})")
                if pool_nm == "L51_ELIG" and jc > best_jacc:
                    best_jacc = jc
                if ar >= 0.35 or (jc >= 0.50 and ab_rate <= 0.65):
                    rows.append({
                        "fid": fid, "pool": pool_nm, "atom": aname, "pearson_r": round(r, 4),
                        "abs_r": round(ar, 4), "jaccard": round(jc, 4),
                        "flag_track3": bool(ar >= 0.60 or (jc >= 0.70 and ar >= 0.45)),
                    })
        max_r = max(top_elig[0], top_hyg[0])
        route_t3 = (max_r >= 0.60) or (best_jacc >= 0.70 and max_r >= 0.45)
        summary[fid] = {
            "max_abs_r": round(max_r, 4), "max_elig_r": round(top_elig[0], 4), "top_elig_atom": top_elig[1],
            "max_hyg_r": round(top_hyg[0], 4), "top_hyg_atom": top_hyg[1], "max_jaccard_elig": round(best_jacc, 4),
            "gate4_pass": not route_t3, "route": "ROUTE_TO_TRACK3_REPLACEMENT" if route_t3 else "TRACK1_OK",
        }
    return rows, summary


def spot_check_a_daily(
    df: pd.DataFrame, base_sc: np.ndarray, new_sc: np.ndarray, base: dict[str, Any],
    px: dict[str, Any], end_date: str = FULL_END, top_k: int = 5,
) -> list[dict[str, Any]]:
    """Verify top-k changed trades (by |ret|) against raw a_daily.parquet + a_delisted_daily.parquet (< 1e-6)."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    top1_b, *_ = ref._pick_and_sort_pool(df, base_sc, base["hd"], None, None, -2.0, 4.5, 95.0, base["tr"], base["tie"], base["veto"], i1_cut)
    top1_n, *_ = ref._pick_and_sort_pool(df, new_sc, base["hd"], None, None, -2.0, 4.5, 95.0, base["tr"], base["tie"], base["veto"], i1_cut)
    cb30, cs30 = calc_fee_rates(30.0)
    jj = df["j"].to_numpy(np.int32)
    hd = base["hd"]
    diffs: list[tuple[float, int, int, int, float]] = []
    for et in sorted(set(top1_b) | set(top1_n)):
        rb, rn = top1_b.get(et), top1_n.get(et)
        if rb == rn:
            continue
        r_chk = rn if rn is not None else rb
        m = int(jj[r_chk])
        ex_t, _, net_r = ref._trace_trade_px(px, m, et, i1_cut, int(hd[r_chk]), float(px["ao"][et, m]), cb30, cs30)
        diffs.append((abs(net_r), int(r_chk), et, ex_t, float(net_r)))
    diffs.sort(reverse=True)
    picked = diffs[:top_k]
    if not picked:
        return []

    tks = {str(px["tickers"][int(jj[r])]) for _, r, _, _, _ in picked}
    ad_parts = []
    for pq_p in (DATA_DIR / "cn_hk_price_db/a_daily.parquet", DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"):
        if pq_p.exists():
            part = pd.read_parquet(pq_p, columns=["date", "ticker", "open", "close", "adj_close", "qfq_factor"], filters=[("ticker", "in", list(tks))])
            if not part.empty:
                ad_parts.append(part)
    ad = pd.concat(ad_parts, ignore_index=True)
    ad["ds"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ad_lu = ad.drop_duplicates(["ticker", "ds"]).set_index(["ticker", "ds"])

    out: list[dict[str, Any]] = []
    for _, r, et, ex_t, net_r in picked:
        m = int(jj[r])
        tk = str(px["tickers"][m])
        d_in, d_out = str(dates[et]), str(dates[ex_t])
        row_in, row_out = ad_lu.loc[(tk, d_in)], ad_lu.loc[(tk, d_out)]
        q_in = float(row_in["adj_close"]) / float(row_in["close"]) if float(row_in["close"]) > 0 else 1.0
        q_out = float(row_out["adj_close"]) / float(row_out["close"]) if float(row_out["close"]) > 0 else 1.0
        px_in_raw = float(row_in["open"]) * q_in
        px_out_raw = (float(row_out["adj_close"]) if ex_t == i1_cut else float(row_out["open"]) * q_out)
        raw_ret = float((px_out_raw * (1.0 - cs30)) / (px_in_raw * (1.0 + cb30)) - 1.0)
        err = abs(raw_ret - net_r)
        out.append({
            "ticker": tk, "code6": str(df["code6"].iat[r]), "name": str(df["name"].iat[r]),
            "entry_date": d_in, "exit_date": d_out, "bt_ret_pct": round(net_r * 100.0, 4),
            "raw_ret_pct": round(raw_ret * 100.0, 4), "abs_diff": float(f"{err:.2e}"), "pass": err < 1e-6,
        })
    return out


def _build_perturbed_l5_pre(df: pd.DataFrame, base: dict[str, Any], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Perturb L5.1 core parameters synchronously by +-10%."""
    dates = df["date"].astype(str).to_numpy()
    sc48 = df["sc_l48"].to_numpy(np.float64)
    br = base["br"]
    zsxq_win = dates >= "2025-05-15"
    sil = zsxq_win & ((df["zsxq_gap"].to_numpy(np.float64) > 14.0 * rng.uniform(0.9, 1.1)) | (df["zsxq_cnt30"].to_numpy(np.float64) < 3.0 * rng.uniform(0.9, 1.1)))
    b0 = df["brok_cnt_90d"].to_numpy(np.float64) == 0.0
    fc_full = df["fund_full_cnt"].to_numpy(np.float64)
    pm_nh = df["pm_nh"].to_numpy(np.float64)
    cr_pen = np.clip((fc_full - 350.0) / 200.0, 0.0, 1.0) * (br != "PB") * (pm_nh == 0.0)
    sc_pre = np.where(br == "ROT", -1e9, sc48).copy()
    wc = np.abs(sc_pre - 95.01) < 1e-3
    sc_pre[wc & sil] -= 3.0
    sc_pre[wc & np.isin(br, ["US", "PB", "POL"]) & b0] -= 3.0
    sc_pre[wc & (cr_pen > 0.3)] -= 3.5 * cr_pen[wc & (cr_pen > 0.3)]

    amt_yi = df["amt_yi"].to_numpy(np.float64)
    abps = df["abps"].to_numpy(np.float64)
    b_cnt = df["brok_cnt_90d"].to_numpy(np.float64)
    z_c30 = df["zsxq_cnt30"].to_numpy(np.float64)
    strict_kick = (abps < 3.5 * rng.uniform(0.9, 1.1)) & (((b_cnt == 0.0) & (fc_full < 30.0)) | (zsxq_win & ((df["zsxq_gap"].to_numpy(np.float64) > 14.0) | (z_c30 < 3.0))))
    sc_pre = np.where((br == "POL") & strict_kick, -1e9, sc_pre)
    sc_pre[(br == "POL") & (sc_pre >= 95.0) & (amt_yi > 180.0 * rng.uniform(0.9, 1.1))] -= 3.0 * rng.uniform(0.9, 1.1)
    bun = base["bun"]
    sv_hit = (bun["sv_org_30d"] >= 20.0 * rng.uniform(0.9, 1.1)) | (bun["sv_cnt_30d"] >= 2)
    sc_pre[(br == "US") & (sc_pre >= 88.0) & sv_hit] += 4.0 * rng.uniform(0.9, 1.1)
    sc_pre[(br == "POL") & (sc_pre >= 95.0) & (bun["bt_inst_rfm_pct_60d"] > 0.5 * rng.uniform(0.9, 1.1))] += 3.0 * rng.uniform(0.9, 1.1)
    wc_ori = np.abs(sc48 - 95.01) < 1e-3
    sc_pre[wc_ori & sil & (sc_pre > -1e8)] -= 2.0
    sc_pre[zsxq_win & (sc_pre >= 95.0) & (z_c30 > 25.0 * rng.uniform(0.9, 1.1))] += 2.0 * rng.uniform(0.9, 1.1)
    c6_p = (br != "POL") & np.isfinite(base["prev_avm20"]) & (base["prev_avm20"] < 1.5 * rng.uniform(0.9, 1.1)) & (base["avm20"] >= 1.8 * rng.uniform(0.9, 1.1))
    return sc_pre, c6_p


def run_gate5_full_oos_and_mc(
    df: pd.DataFrame, base: dict[str, Any], px: dict[str, Any],
    base_par: dict[str, Any], candidates: list[dict[str, Any]], end_date: str = FULL_END,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Gate 5: Single blind 2026 OOS open + l50_referee_ext 30/80/120bps + 50x +-10% joint perturb + a_daily spot check."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    i0_o26 = int(np.searchsorted(dates, OOS26_LO, side="left"))
    p5_ref = base_par["p5_raw"]
    cb30, cs30 = calc_fee_rates(30.0)
    tr_cache: dict[tuple[int, int], tuple[int, np.ndarray, float]] = {}
    s2_cache: dict[tuple[int, int, float], tuple[int, np.ndarray, float]] = {}
    jj, sig_ti, hd = df["j"].to_numpy(np.int32), df["sig_ti"].to_numpy(np.int32), base["hd"]

    def _tr(r0: int) -> tuple[int, np.ndarray, float]:
        k = (r0, int(hd[r0]))
        if k not in tr_cache:
            et = int(sig_ti[r0]) + 1
            m = int(jj[r0])
            tr_cache[k] = ref._trace_trade_px(px, m, et, i1_cut, int(hd[r0]), float(px["ao"][et, m]), cb30, cs30)
        return tr_cache[k]

    rows, spot_checks = [], {}
    for item in candidates:
        nm, sc_u = item["name"], item["sc_full"]
        is_base = (nm == "L51_BASELINE")
        r = base_par["ref_ext"] if is_base else rext.evaluate_strategy_ext(
            df, sc_u, hd, sweet_lo=-2.0, sweet_hi=4.5, thr=95.0,
            tier_vec=base["tr"], tie_vec=base["tie"], veto_mask=base["veto"],
            px=px, l48_p5_ref=p5_ref, end_date=end_date,
        )
        ex = base_par["ex80"] if is_base else eval_80bps_and_ex(df, sc_u, hd, base["tr"], base["tie"], base["veto"], px, end_date)
        ew, s2, s2_120 = r["EW_Top1"], r["TwoSlot"]["30bps"], r["TwoSlot"]["120bps"]
        p5f, p5o = r["MC50_Perturb5"]["FULL"], r["MC50_Perturb5"]["OOS26"]

        # 50x +-10% joint perturbation
        rng = np.random.default_rng(20261211)
        ew_ms, s2_ms, a1_ms, o26_ms = [], [], [], []
        for _ in range(50):
            sc_pre_p, c6_p = _build_perturbed_l5_pre(df, base, rng)
            if item.get("perturb_fn"):
                sc_p = item["perturb_fn"](sc_pre_p, c6_p, rng)
            else:
                sc_p = s4a._apply_npol_ge2(df, np.where((sc_pre_p >= 95.0) & c6_p, -1e9, sc_pre_p), base["br"])
            top1, pool, *_ = ref._pick_and_sort_pool(df, sc_p, hd, None, None, -2.0, 4.5, 95.0, base["tr"], base["tie"], base["veto"], i1_cut)
            dr_l = [[] for _ in range(i1_cut + 1)]
            tr30_p = {}
            for et, r0 in sorted(top1.items()):
                if CUTOFF_924_LO <= str(dates[et]) <= CUTOFF_924_HI:
                    continue
                ex_t, dr_t, net_t = _tr(r0)
                tr30_p[et] = (ex_t, dr_t, net_t, int(sig_ti[r0]))
                for si, rv in enumerate(dr_t):
                    if et + si <= i1_cut:
                        dr_l[et + si].append(float(rv))
            p30_a = np.array([float(np.mean(x)) if x else 0.0 for x in dr_l], dtype=np.float64)
            ew_ms.append(float(np.prod(1.0 + p30_a[i0_full:])))
            act_p = ref._replay_single_slot(tr30_p, dates[: i1_cut + 1], c300[: i1_cut + 1], i0_full, i1_cut, 0)
            act26_p = ref._replay_single_slot(tr30_p, dates[: i1_cut + 1], c300[: i1_cut + 1], i0_o26, i1_cut, 0)
            s2_p = rext.eval_k_slot_portfolio(px, df, pool, sig_ti, jj, hd, None, None, base["veto"], i0_full, i1_cut, K=2, rt_bps=30.0, trace_cache=s2_cache)
            a1_ms.append(act_p["mult"])
            o26_ms.append(act26_p["mult"])
            s2_ms.append(s2_p["FULL"]["mult"])

        spot_checks[nm] = [] if is_base else spot_check_a_daily(df, base["sc_l51"], sc_u, base, px, end_date, top_k=5)
        rows.append({
            "Spec": nm, "Role": item.get("role", "SURVIVOR"), "nDays": int(ew["n_signal_days"]),
            "EW_IS_30": ew["TRAIN_30"]["mult"], "EW_VL_30": ew["VAL_30"]["mult"], "EW_26_30": ew["OOS26_30"]["mult"],
            "EW_FU_30": ew["FULL_30"]["mult"], "EW_FU_80": ex["EW80_FU"], "EW_FU_120": ew["FULL_120"]["mult"],
            "EW_Ex3": ew["FULL_30"]["ex3_mult"], "EW_Ex5": ex["EW_Ex5_30"], "EW_MDD": ew["FULL_30"]["mdd_pct"],
            "EW_Cal": ew["FULL_30"]["calmar"], "EW_Ex300": ew["FULL_30"]["ex300_pct"],
            "2S_FU_30": s2["FULL"]["mult"], "2S_FU_80": ex["2S80_FU"], "2S_FU_120": s2_120["FULL"]["mult"],
            "2S_26_30": s2["OOS26"]["mult"], "2S_MDD": s2["FULL"]["mdd_pct"], "2S_Cal": s2["FULL"]["calmar"],
            "Act1S_30": p5f["Actual_Start0"], "Act1S_80": ex["Act1S80_FU"], "Act1S_120": ex["Act1S120_FU"],
            "Act1S_Ex3": p5f["Actual_Start0_Ex3"], "Act1S_MDD": p5f["Actual_Start0_MDD"],
            "OOS26_1S_30": p5o["Actual_Start0"], "OOS26_1S_WR": p5o["Actual_Start0_WR"], "OOS26_Ex300": p5o["Actual_Start0_Ex300"],
            "MC50_Med": p5f["Perturb5_Med"], "MC50_P10": p5f["Perturb5_P10"], "Beat_L51_Pct": p5f["Beat_L48_Pct"],
            "Joint50_EW_Med": round(float(np.median(ew_ms)), 2),
            "Joint50_2S_Med": round(float(np.median(s2_ms)), 2),
            "Joint50_Act1S_Med": round(float(np.median(a1_ms)), 2),
            "Joint50_Act1S_P10": round(float(np.percentile(a1_ms, 10)), 2),
            "Joint50_OOS26_Med": round(float(np.median(o26_ms)), 2),
            "Joint50_Retain_Pct": round(float(np.median(a1_ms)) / max(float(p5f["Actual_Start0"]), 1e-6) * 100.0, 1),
            "SpotCheck_MaxDiff": max([x["abs_diff"] for x in spot_checks[nm]], default=0.0),
        })
    return rows, spot_checks
