import os, sys; assert "yfinance" not in sys.modules
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import importlib.util
import json
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = ROOT / "backtests_astock2/rd065_l3_beta_gate_l53_20261214"
MM_DIR = ROOT / "data/mainline_master"
sys.path.insert(0, str(ROOT / "backtests_astock2/rd062_mainline_master_l52_20261214"))
sys.path.insert(0, str(ROOT / "l51_factor_lab"))
sys.path.insert(0, str(ROOT / "l51_factor_lab/track3_replacement"))

import stage2_small_reassembly_and_new_branches as s2

_w04_spec = importlib.util.spec_from_file_location("w04", ROOT / "backtests_astock2/rd064_wave_leader_engine_20261214/04_wave_elo_strategy_backtest.py")
w04 = importlib.util.module_from_spec(_w04_spec)
_w04_spec.loader.exec_module(w04)

TRUNC_CUT = "2024-12-31"
DEV_CUT = "2025-12-31"
FULL_END = "2026-12-02"
IS_LO = "2021-01-04"
NEAR3Y_LO = "2023-12-01"
OOS26_LO = "2026-01-01"
WINDOWS = [
    ("DEV25", IS_LO, DEV_CUT),
    ("NEAR3Y", NEAR3Y_LO, FULL_END),
    ("26H1", "2026-01-01", "2026-06-30"),
    ("26_07", "2026-07-01", "2026-07-31"),
    ("26_0812", "2026-08-01", FULL_END),
    ("OOS26", OOS26_LO, FULL_END),
    ("FULL", IS_LO, FULL_END),
]
FORBIDDEN_PREFIXES = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq")


def cs_z(vals: np.ndarray, grp: np.ndarray) -> np.ndarray:
    """Compute clipped [-3, +3] daily cross-sectional z-score cleanly."""
    s = pd.Series(vals)
    g = s.groupby(grp)
    mu = g.transform("mean").to_numpy(np.float64)
    sd = g.transform("std").to_numpy(np.float64)
    z = np.where((sd > 1e-8) & np.isfinite(vals), (vals - mu) / sd, 0.0)
    return np.clip(z, -3.0, 3.0)


def compute_causal_mkt_features(df: pd.DataFrame, px: dict[str, Any], i1_cut: int) -> dict[str, np.ndarray]:
    """Compute causal ew_above_ma20 and rel_r120 strictly from px[:i1_cut+1]."""
    act = px["ht"][: i1_cut + 1] & (px["ac_ff"][: i1_cut + 1] > 0)
    ac = np.where(act, px["ac_ff"][: i1_cut + 1].astype(np.float64), np.nan)
    T, M = ac.shape
    cs = np.cumsum(np.where(act, ac, 0.0), axis=0)
    cnt = np.cumsum(act.astype(np.int32), axis=0)
    cs_p = np.vstack([np.zeros((1, M), dtype=np.float64), cs[:-20]])
    cnt_p = np.vstack([np.zeros((1, M), dtype=np.int32), cnt[:-20]])
    w_cnt = cnt[19:] - cnt_p
    ma20 = np.full((T, M), np.nan, dtype=np.float64)
    ma20[19:] = np.where((w_cnt >= 15) & act[19:], (cs[19:] - cs_p) / np.maximum(w_cnt, 1), np.nan)
    valid_m20 = np.isfinite(ma20)
    sum_m20 = np.sum(np.where(valid_m20 & (ac > ma20), 1.0, 0.0), axis=1)
    cnt_m20 = np.sum(valid_m20, axis=1)
    abv20_day = np.where(cnt_m20 > 0, sum_m20 / np.maximum(cnt_m20, 1), np.nan)

    r120 = np.full((T, M), np.nan, dtype=np.float64)
    r120[120:] = np.where(act[120:] & act[:-120], ac[120:] / np.where(act[:-120], ac[:-120], 1.0) - 1.0, np.nan)
    cnt_r = np.sum(np.isfinite(r120), axis=1)
    ew_r120 = np.where(cnt_r > 0, np.nansum(r120, axis=1) / np.maximum(cnt_r, 1), np.nan)
    rel_r120_mat = r120 - ew_r120[:, None]

    sig_ti = df["sig_ti"].to_numpy(np.int32)
    c2m = px["c2m"]
    m_idx = np.array([c2m.get(c, -1) for c in df["code6"].astype(str).str.zfill(6)], dtype=np.int32)
    rel_r120_row = np.where(m_idx >= 0, rel_r120_mat[sig_ti, np.maximum(m_idx, 0)], np.nan)
    fast_onset = 0.60 * cs_z(df["ret3"].to_numpy(np.float64), sig_ti) - 0.40 * cs_z(rel_r120_row, sig_ti)
    return {
        "ew_abv20_row": abv20_day[sig_ti],
        "rel_r120_row": rel_r120_row,
        "fast_onset": fast_onset,
        "abv20_day": abv20_day,
    }


def load_rd065_features(df: pd.DataFrame, px: dict[str, Any], amt_map: dict[str, float], cutoff: str) -> dict[str, Any]:
    """Assemble strictly causal PIT features up to `cutoff` with zero financial/valuation leakage."""
    assert not any(str(t).endswith(".BJ") for t in px["tickers"]), "ZERO .BJ VIOLATION"
    assert not any(c.startswith(FORBIDDEN_PREFIXES) for c in df.columns), "Forbidden financial column in panel"
    i1_cut = int(np.searchsorted(px["dates"], cutoff, side="right")) - 1
    mm = s2.align_82track_pit(df, cutoff)
    ds_str = df["date"].astype(str).str[:10]
    mkt_amt_t1 = np.array([amt_map.get(d, np.nan) for d in ds_str], dtype=np.float64)
    br_sig = s2.build_branch_signals(df, mm, mkt_amt_t1)

    elo, awh, _ = w04.load_pit_upstream(cutoff)
    ta = w04.build_track_a_features(df, elo, awh, amt_map)
    df_k = pd.DataFrame({"date": ds_str, "code6": df["code6"].astype(str).str.zfill(6)})

    awh_s = awh[["date", "code6", "is_financial"]].drop_duplicates(["date", "code6"]).copy()
    awh_s["date"] = awh_s["date"].astype(str).str[:10]
    awh_s["code6"] = awh_s["code6"].astype(str).str.zfill(6)
    is_fin = df_k.merge(awh_s, on=["date", "code6"], how="left")["is_financial"].fillna(0).to_numpy() == 1

    zs_f = pd.read_parquet(
        ROOT / "data/feature_store/zsxq_stock_pit_features.parquet",
        columns=["trade_date", "code6", "eod_indep_cnt", "eod_focused_indep_cnt", "eod_all_z60", "eod_all_surge60"],
    )
    zs_f = zs_f[zs_f["trade_date"].astype(str).str[:10] <= cutoff].copy()
    zs_f["date"] = zs_f["trade_date"].astype(str).str[:10]
    zs_f["code6"] = zs_f["code6"].astype(str).str.zfill(6)
    zs_m = df_k.merge(zs_f.drop(columns=["trade_date"]), on=["date", "code6"], how="left")

    mkt_c = compute_causal_mkt_features(df, px, i1_cut)
    return {
        "mm": mm, "br_sig": br_sig, "mkt_amt_t1": mkt_amt_t1, "ta": ta, "is_fin": is_fin,
        "ds_str": ds_str.to_numpy(str),
        "zs_cnt30": df["zsxq_cnt30"].fillna(0.0).to_numpy(np.float64),
        "zs_gap": df["zsxq_gap"].fillna(0.0).to_numpy(np.float64),
        "eod_surge60": zs_m["eod_all_surge60"].fillna(0.0).to_numpy(np.float64),
        "eod_z60": zs_m["eod_all_z60"].fillna(0.0).to_numpy(np.float64),
        "eod_indep": zs_m["eod_indep_cnt"].fillna(0.0).to_numpy(np.float64),
        "ew_dd20": df["ew_dd20"].fillna(0.0).to_numpy(np.float64),
        "ew_r5": df["ew_r5"].fillna(0.0).to_numpy(np.float64),
        "up_ratio": df["mkt_up_ratio"].fillna(0.5).to_numpy(np.float64),
        **mkt_c,
    }


def build_frozen_specs(df: pd.DataFrame, d: dict[str, Any]) -> list[tuple[str, str, np.ndarray, np.ndarray, int, str]]:
    """Build DEV25-frozen candidate specs: (name, group, mask, score, hold_days, exit_mode)."""
    base_elig = d["br_sig"]["l2pb_elig"]
    sc0 = d["br_sig"]["sc_l2pb"]
    amt = d["mkt_amt_t1"]
    nofin = ~d["is_fin"]
    ta = d["ta"]
    miss_ok = (ta["miss_s"] < 2) & (~ta["defect"])
    lead_ok = ta["lead_c"] >= 1
    elo_act = miss_ok & lead_ok
    reg_awh = np.where(amt >= 20000.0, True, (ta["awh_sc"] >= 0.50) | (~ta["is_wh"]))

    m17 = base_elig & (amt >= 17000.0)
    m17nf = m17 & nofin
    m13nf = base_elig & (amt >= 13000.0) & nofin
    dd6 = d["ew_dd20"] > -0.06
    dd6r5 = dd6 | (d["ew_r5"] >= 0.0)
    dd6_r5m1 = dd6 & (d["ew_r5"] >= -0.01)
    abv35 = d["ew_abv20_row"] >= 0.35

    m_core_v2 = m17nf & elo_act & abv35
    m_core_v2_dd6 = m_core_v2 & dd6
    m_core_v2_dd6r5 = m_core_v2 & dd6r5
    m_zs_filt = m_core_v2 & ((d["ds_str"] < "2025-02-13") | (d["zs_cnt30"] >= 1.0))
    sc_zs_bonus = sc0 + 0.5 * (d["zs_cnt30"] >= 1.0) + 1.0 * np.clip(d["eod_surge60"], 0.0, 2.0)
    sc_fo = sc0 + 2.0 * d["fast_onset"]

    return [
        ("T2_L2PB_BASE_17T_5D", "BASELINE", m17, sc0, 5, "l52_trail"),
        ("T2_V2_NOFIN_17T_5D", "HYGIENE", m17nf, sc0, 5, "l52_trail"),
        ("T2_V2_DD6_17T_5D", "BETA_GATE", m17nf & dd6, sc0, 5, "l52_trail"),
        ("T2_V2_DD6R5_17T_5D", "BETA_GATE", m17nf & dd6r5, sc0, 5, "l52_trail"),
        ("T2_V2_DD6_R5m1_17T_5D", "BETA_GATE", m17nf & dd6_r5m1, sc0, 5, "l52_trail"),
        ("T2_V2_ABV35_17T_5D", "BETA_GATE", m17nf & abv35, sc0, 5, "l52_trail"),
        ("T2_V2_ABV35_DD6_17T_5D", "BETA_GATE", m17nf & abv35 & dd6, sc0, 5, "l52_trail"),
        ("T2_V2_ELO_17T_5D", "WAVE_ELO", m17nf & elo_act, sc0, 5, "l52_trail"),
        ("T2_V2_CORE_BETA_ELO", "CANDIDATE_V2", m_core_v2, sc0, 5, "l52_trail"),
        ("T2_V2_CORE_BETA_ELO_DD6", "CANDIDATE_V2", m_core_v2_dd6, sc0, 5, "l52_trail"),
        ("T2_V2_CORE_BETA_ELO_DD6R5", "CANDIDATE_V2", m_core_v2_dd6r5, sc0, 5, "l52_trail"),
        ("T2_V2_13T_ELO_AWH_BETA", "POOL_EXP_13T", m13nf & elo_act & reg_awh & abv35 & dd6, sc0, 5, "l52_trail"),
        ("T2_V2_ZSXQ_FILTER", "ZSXQ", m_zs_filt, sc0, 5, "l52_trail"),
        ("T2_V2_ZSXQ_SURGE_SCORE", "ZSXQ", m_core_v2, sc_zs_bonus, 5, "l52_trail"),
        ("T2_V2_FAST_ONSET_CTRL", "NEG_CONTROL", m_core_v2, sc_fo, 5, "l52_trail"),
        ("T2_V2_HOLD_7D", "HOLD_SENS", m_core_v2, sc0, 7, "l52_trail"),
        ("T2_V2_HOLD_8D", "HOLD_SENS", m_core_v2, sc0, 8, "l52_trail"),
        ("T2_V2_HOLD_10D", "HOLD_SENS", m_core_v2, sc0, 10, "l52_trail"),
        ("T2_V2_HOLD_CLOSE5D", "HOLD_SENS", m_core_v2, sc0, 5, "close_n"),
    ]


def verify_truncation_2024(df_all: pd.DataFrame, d_full: dict[str, Any], amt_map: dict[str, float]) -> float:
    """Assert 2024-12-31 physical truncation zero-drift across all new RD065 features and masks."""
    m_tr = df_all["date"].astype(str).str[:10].to_numpy() <= TRUNC_CUT
    df_tr = df_all.loc[m_tr].reset_index(drop=True)
    px_tr = s2.ref._get_px(TRUNC_CUT)
    d_tr = load_rd065_features(df_tr, px_tr, amt_map, TRUNC_CUT)
    diffs = []
    for col in ("total_score", "chain_score", "l2_ex_1m", "cl1m_avg_corr"):
        a = d_full["mm"].loc[m_tr, col].fillna(-999.0).to_numpy(np.float64)
        b = d_tr["mm"][col].fillna(-999.0).to_numpy(np.float64)
        diffs.append((col, float(np.nanmax(np.abs(a - b)))))
    for k in ("ew_abv20_row", "fast_onset", "eod_surge60", "eod_z60", "eod_indep"):
        a = np.nan_to_num(d_full[k][m_tr], nan=-999.0)
        b = np.nan_to_num(d_tr[k], nan=-999.0)
        diffs.append((k, float(np.max(np.abs(a - b)))))
    for k in ("miss_s", "lead_c", "awh_sc", "w_elo"):
        a = np.nan_to_num(d_full["ta"][k][m_tr], nan=-999.0)
        b = np.nan_to_num(d_tr["ta"][k], nan=-999.0)
        diffs.append((f"ta.{k}", float(np.max(np.abs(a - b)))))
    diffs.append(("is_fin", float(np.max(np.abs(d_full["is_fin"][m_tr].astype(float) - d_tr["is_fin"].astype(float))))))
    sp_f = dict((x[0], (x[2], x[3])) for x in build_frozen_specs(df_all, d_full))
    sp_t = dict((x[0], (x[2], x[3])) for x in build_frozen_specs(df_tr, d_tr))
    m_flip = int(np.sum(sp_f["T2_V2_CORE_BETA_ELO"][0][m_tr] != sp_t["T2_V2_CORE_BETA_ELO"][0]))
    sc_diff = float(np.max(np.abs(sp_f["T2_V2_CORE_BETA_ELO"][1][m_tr] - sp_t["T2_V2_CORE_BETA_ELO"][1])))
    max_d = max(v for _, v in diffs)
    assert max_d == 0.0 and m_flip == 0 and sc_diff == 0.0, f"2024 trunc drift: {diffs}, flip={m_flip}, sc={sc_diff}"
    print(f"[TRUNC_2024_ZERO_DRIFT_PASS] max_abs_diff={max_d:.1e} mask_flips={m_flip} sc_diff={sc_diff:.1e}")
    return max_d


def _trace_spec(
    df: pd.DataFrame, px: dict[str, Any], sc_arr: np.ndarray, hd_arr: np.ndarray,
    tr_s: np.ndarray, tie_s: np.ndarray, i1_cut: int, rt_bps: float, exit_mode: str,
) -> tuple[np.ndarray, dict[int, tuple[int, np.ndarray, float, int]], list[dict[str, Any]], dict[int, int]]:
    dates = px["dates"]
    T_w = i1_cut + 1
    top1, pool, sig_ti, _, _, hd_v, jj = s2.ref._pick_and_sort_pool(
        df, sc_arr, hd_arr, None, None, -2.0, 4.5, 95.0, tr_s, tie_s, None, i1_cut,
    )
    cb, cs = s2.core.calc_fee_rates(rt_bps)
    day_r: list[list[float]] = [[] for _ in range(T_w)]
    tr_map: dict[int, tuple[int, np.ndarray, float, int]] = {}
    rows: list[dict[str, Any]] = []
    for et in sorted(top1):
        if s2.ref.CUTOFF_924_LO <= str(dates[et]) <= s2.ref.CUTOFF_924_HI:
            continue
        r0 = top1[et]
        m = int(jj[r0])
        if exit_mode == "l52_trail":
            ex_t, dr_t, net_r = s2.ref._trace_trade_px(px, m, et, i1_cut, int(hd_v[r0]), float(px["ao"][et, m]), cb, cs)
        else:
            ex_t, dr_t, net_r = w04._trace_fixed_or_l52(px, m, et, i1_cut, int(hd_v[r0]), exit_mode, cb, cs)
        tr_map[et] = (ex_t, dr_t, net_r, int(sig_ti[r0]))
        rows.append({"et": et, "entry_date": str(dates[et]), "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": float(net_r), "code6": str(df["code6"].iloc[r0])})
        for si, rv in enumerate(dr_t):
            if et + si < T_w:
                day_r[et + si].append(float(rv))
    p_arr = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
    return p_arr, tr_map, rows, top1


def eval_spec_full(
    name: str, group: str, df: pd.DataFrame, px: dict[str, Any],
    sc0: np.ndarray, mask: np.ndarray, tie_s: np.ndarray,
    i1_cut: int, i0_full: int, hold_d: int, exit_mode: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate exact D15 windows (30/80/120bps, ExTop3, CSI300 excess, 2S, Act1S)."""
    dates, c300 = px["dates"][: i1_cut + 1], px["c300_c"][: i1_cut + 1]
    sc = np.where(mask, sc0, -1e9)
    hd = np.full(len(df), hold_d, dtype=np.int16)
    tr_s = np.full(len(df), 2, dtype=np.int16)
    p30, tr30, rows30, _ = _trace_spec(df, px, sc, hd, tr_s, tie_s, i1_cut, 30.0, exit_mode)
    p80, tr80, rows80, _ = _trace_spec(df, px, sc, hd, tr_s, tie_s, i1_cut, 80.0, exit_mode)
    p120, tr120, _, _ = _trace_spec(df, px, sc, hd, tr_s, tie_s, i1_cut, 120.0, exit_mode)
    tdf80 = pd.DataFrame(rows80)
    tdf30 = pd.DataFrame(rows30)
    hf = np.ones(len(dates), dtype=np.float64)

    # Exact EW80 ExTop3 on FULL (drop top 3 trades by net_r from daily EW)
    top3_et = set(tdf80.sort_values("ret", ascending=False)["et"].head(3).tolist()) if len(tdf80) > 3 else set()
    day_ex3 = [[] for _ in range(i1_cut + 1)]
    for et, (_, dr_t, _, _) in tr80.items():
        if et in top3_et:
            continue
        for si, rv in enumerate(dr_t):
            if et + si <= i1_cut:
                day_ex3[et + si].append(float(rv))
    p80_ex3 = np.array([float(np.mean(x)) if x else 0.0 for x in day_ex3], dtype=np.float64)
    ew80_ex3_fu = s2.ref._slice_metrics(dates, p80_ex3, hf, c300, pd.DataFrame(), IS_LO, FULL_END)["mult"]

    row: dict[str, Any] = {"Table": "PIT_T2_L2PB_V2", "Spec": name, "Group": group, "HoldD": hold_d, "ExitMode": exit_mode, "nTrades": len(tdf80)}
    for w_nm, w_lo, w_hi in WINDOWS:
        m30 = s2.ref._slice_metrics(dates, p30, hf, c300, tdf30, w_lo, w_hi)
        m80 = s2.ref._slice_metrics(dates, p80, hf, c300, tdf80, w_lo, w_hi)
        m120 = s2.ref._slice_metrics(dates, p120, hf, c300, pd.DataFrame(), w_lo, w_hi)
        a80 = s2.ref._replay_single_slot(tr80, dates, c300, int(np.searchsorted(dates, w_lo, side="left")), int(np.searchsorted(dates, w_hi, side="right")) - 1, 0)
        row[f"{w_nm}_n"] = m80["n"]
        row[f"{w_nm}_EW30"] = m30["mult"]
        row[f"{w_nm}_EW80"] = m80["mult"]
        row[f"{w_nm}_EW120"] = m120["mult"]
        row[f"{w_nm}_Ex300_80"] = m80["ex300_pct"]
        row[f"{w_nm}_MDD80"] = m80["mdd_pct"]
        row[f"{w_nm}_WR80"] = m80["wr_pct"]
        row[f"{w_nm}_PLR80"] = m80["pnl_ratio"]
        row[f"{w_nm}_1S80"] = a80["mult"]
    row["FULL_EW80_Ex3"] = ew80_ex3_fu
    a80_fu = s2.ref._replay_single_slot(tr80, dates, c300, i0_full, i1_cut, 0)
    a30_fu = s2.ref._replay_single_slot(tr30, dates, c300, i0_full, i1_cut, 0)
    a120_fu = s2.ref._replay_single_slot(tr120, dates, c300, i0_full, i1_cut, 0)
    row["FULL_1S30"] = a30_fu["mult"]
    row["FULL_1S80"] = a80_fu["mult"]
    row["FULL_1S120"] = a120_fu["mult"]
    row["FULL_1S80_Ex3"] = a80_fu["ex3_mult"]
    row["FULL_1S80_MDD"] = a80_fu["mdd_pct"]
    if exit_mode == "l52_trail":
        _, pool, sig_ti, _, _, hd_v, jj = s2.ref._pick_and_sort_pool(df, sc, hd, None, None, -2.0, 4.5, 95.0, tr_s, tie_s, None, i1_cut)
        s2_80 = s2.rext.eval_k_slot_portfolio(px, df, pool, sig_ti, jj, hd_v, None, None, None, i0_full, i1_cut, K=2, rt_bps=80.0)
        row["FULL_2S80"] = s2_80["FULL"]["mult"]
        row["OOS26_2S80"] = s2_80["OOS26"]["mult"]
    else:
        row["FULL_2S80"] = np.nan
        row["OOS26_2S80"] = np.nan

    # Daily 1S80 vector for Task 3 blend
    act1s_80 = np.zeros(i1_cut + 1, dtype=np.float64)
    t = i0_full
    while t < i1_cut:
        tri = tr80.get(t)
        if tri is None or tri[3] < i0_full:
            t += 1
            continue
        dur = min(len(tri[1]), i1_cut - t + 1)
        act1s_80[t : t + dur] = tri[1][:dur]
        t = tri[0] + 1
    traces = {"dates": dates, "p30": p30, "p80": p80, "act1s_80": act1s_80}
    return row, traces


def run_mc50_and_plateau(df: pd.DataFrame, px: dict[str, Any], d: dict[str, Any], i1_cut: int) -> list[dict[str, Any]]:
    """Run threshold plateau check and 50x +-10% parameter MC on T2_L2PB_V2."""
    dates, c300 = px["dates"][: i1_cut + 1], px["c300_c"][: i1_cut + 1]
    hf = np.ones(len(dates), dtype=np.float64)
    hd5 = np.full(len(df), 5, dtype=np.int16)
    tr_s = np.full(len(df), 2, dtype=np.int16)
    tie_s = d["br_sig"]["tie"]
    sc0 = d["br_sig"]["sc_l2pb"]
    base_m = d["br_sig"]["l2pb_elig"] & (d["mkt_amt_t1"] >= 17000.0) & (~d["is_fin"])
    elo_act = (d["ta"]["miss_s"] < 2) & (~d["ta"]["defect"]) & (d["ta"]["lead_c"] >= 1)

    rows: list[dict[str, Any]] = []
    for th in (0.25, 0.30, 0.35, 0.40, 0.45):
        m = base_m & elo_act & (d["ew_abv20_row"] >= th)
        p80, _, _, _ = _trace_spec(df, px, np.where(m, sc0, -1e9), hd5, tr_s, tie_s, i1_cut, 80.0, "l52_trail")
        r = {
            "Table": "PLATEAU_ABV20", "Spec": f"ABV>={th:.2f}",
            "DEV25_EW80": s2.ref._slice_metrics(dates, p80, hf, c300, pd.DataFrame(), IS_LO, DEV_CUT)["mult"],
            "H1_26_EW80": s2.ref._slice_metrics(dates, p80, hf, c300, pd.DataFrame(), "2026-01-01", "2026-06-30")["mult"],
            "JUL26_EW80": s2.ref._slice_metrics(dates, p80, hf, c300, pd.DataFrame(), "2026-07-01", "2026-07-31")["mult"],
            "AUG12_EW80": s2.ref._slice_metrics(dates, p80, hf, c300, pd.DataFrame(), "2026-08-01", FULL_END)["mult"],
            "OOS26_EW80": s2.ref._slice_metrics(dates, p80, hf, c300, pd.DataFrame(), OOS26_LO, FULL_END)["mult"],
            "FULL_EW80": s2.ref._slice_metrics(dates, p80, hf, c300, pd.DataFrame(), IS_LO, FULL_END)["mult"],
        }
        rows.append(r)

    for dd_th in (-0.04, -0.05, -0.06, -0.07, -0.08):
        m = base_m & elo_act & (d["ew_dd20"] > dd_th)
        p80, _, _, _ = _trace_spec(df, px, np.where(m, sc0, -1e9), hd5, tr_s, tie_s, i1_cut, 80.0, "l52_trail")
        rows.append({
            "Table": "PLATEAU_DD20", "Spec": f"DD20>{dd_th:.2f}",
            "DEV25_EW80": s2.ref._slice_metrics(dates, p80, hf, c300, pd.DataFrame(), IS_LO, DEV_CUT)["mult"],
            "H1_26_EW80": s2.ref._slice_metrics(dates, p80, hf, c300, pd.DataFrame(), "2026-01-01", "2026-06-30")["mult"],
            "JUL26_EW80": s2.ref._slice_metrics(dates, p80, hf, c300, pd.DataFrame(), "2026-07-01", "2026-07-31")["mult"],
            "AUG12_EW80": s2.ref._slice_metrics(dates, p80, hf, c300, pd.DataFrame(), "2026-08-01", FULL_END)["mult"],
            "OOS26_EW80": s2.ref._slice_metrics(dates, p80, hf, c300, pd.DataFrame(), OOS26_LO, FULL_END)["mult"],
            "FULL_EW80": s2.ref._slice_metrics(dates, p80, hf, c300, pd.DataFrame(), IS_LO, FULL_END)["mult"],
        })

    rng = np.random.default_rng(42)
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    i0_o26 = int(np.searchsorted(dates, OOS26_LO, side="left"))
    for v_name, mode_mc in [("MC50_BASE_17T", "base"), ("MC50_T2_V2_CORE", "core"), ("MC50_T2_V2_DD6R5", "dd6r5")]:
        fu80, o26_80, s1_fu = [], [], []
        for _ in range(50):
            m_p = s2._perturb_l2pb_mask(df, d["mm"], d["mkt_amt_t1"], 17000.0, rng)
            if mode_mc == "core":
                abv_th = 0.35 * float(rng.uniform(0.9, 1.1))
                m_p = m_p & (~d["is_fin"]) & elo_act & (d["ew_abv20_row"] >= abv_th)
            elif mode_mc == "dd6r5":
                dd_p = -0.06 * float(rng.uniform(0.9, 1.1))
                r5_p = float(rng.uniform(-0.005, 0.005))
                m_p = m_p & (~d["is_fin"]) & ((d["ew_dd20"] > dd_p) | (d["ew_r5"] >= r5_p))
            p80, tr80, _, _ = _trace_spec(df, px, np.where(m_p, sc0, -1e9), hd5, tr_s, tie_s, i1_cut, 80.0, "l52_trail")
            fu80.append(s2.ref._slice_metrics(dates, p80, hf, c300, pd.DataFrame(), IS_LO, FULL_END)["mult"])
            o26_80.append(s2.ref._slice_metrics(dates, p80, hf, c300, pd.DataFrame(), OOS26_LO, FULL_END)["mult"])
            s1_fu.append(s2.ref._replay_single_slot(tr80, dates, c300, i0_full, i1_cut, 0)["mult"])
        rows.append({
            "Table": "MC50_PERTURB", "Spec": v_name,
            "FULL_EW80": round(float(np.median(fu80)), 2),
            "MC50_EW80_Med": round(float(np.median(fu80)), 2),
            "MC50_EW80_P10": round(float(np.percentile(fu80, 10)), 2),
            "MC50_O26_EW80_Med": round(float(np.median(o26_80)), 2),
            "MC50_O26_EW80_P10": round(float(np.percentile(o26_80, 10)), 2),
            "MC50_1S80_Med": round(float(np.median(s1_fu)), 2),
            "MC50_1S80_P10": round(float(np.percentile(s1_fu, 10)), 2),
        })
    return rows


def _extract_l3_codes(json_path: Path) -> tuple[set[str], dict[str, list[str]]]:
    d = json.loads(json_path.read_text(encoding="utf-8"))
    union_codes: set[str] = set()
    code_to_seg: dict[str, str] = {}
    seg_codes: dict[str, list[str]] = {}
    for l1_nm, segs in d.get("l1_segments", {}).items():
        for s in segs:
            key = f"{l1_nm}::{s['seg']}"
            codes = [str(c).zfill(6) for c in s.get("codes", [])]
            seg_codes[key] = codes
            union_codes.update(codes)
            for c in codes:
                code_to_seg.setdefault(c, key)
    return union_codes, seg_codes


def run_static_l3_diagnostic(df: pd.DataFrame, px: dict[str, Any], d: dict[str, Any], i1_cut: int) -> list[dict[str, Any]]:
    """DIAGNOSTIC_STATIC_L3_ONLY (NOT PIT): Evaluate 2026-12-14 static 179/181 L3 pools ONLY in 2026."""
    dates, c300 = px["dates"][: i1_cut + 1], px["c300_c"][: i1_cut + 1]
    hf = np.ones(len(dates), dtype=np.float64)
    hd5 = np.full(len(df), 5, dtype=np.int16)
    tr_s = np.full(len(df), 2, dtype=np.int16)
    sc0, tie_s = d["br_sig"]["sc_l2pb"], d["br_sig"]["tie"]
    codes = df["code6"].astype(str).str.zfill(6)
    base_v2 = d["br_sig"]["l2pb_elig"] & (d["mkt_amt_t1"] >= 17000.0) & (~d["is_fin"]) & (d["ta"]["miss_s"] < 2) & (~d["ta"]["defect"]) & (d["ta"]["lead_c"] >= 1) & (d["ew_abv20_row"] >= 0.35)
    m26_row = d["ds_str"] >= "2026-01-01"

    # Precompute causal 20d stock returns strictly from px[:i1_cut+1] for L3 segment momentum diagnostic
    act_20 = px["ht"][: i1_cut + 1] & (px["ac_ff"][: i1_cut + 1] > 0)
    ac_20 = np.where(act_20, px["ac_ff"][: i1_cut + 1].astype(np.float64), np.nan)
    r20_mat = np.full_like(ac_20, np.nan)
    r20_mat[20:] = np.where(act_20[20:] & act_20[:-20], ac_20[20:] / np.where(act_20[:-20], ac_20[:-20], 1.0) - 1.0, np.nan)
    ew_r20_day = np.nanmean(r20_mat, axis=1)
    ex20_mat = r20_mat - ew_r20_day[:, None]
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    c2m = px["c2m"]

    # Apples-to-apples base mask on FULL clean pool (with vs without L2 signal)
    no_l2_elig = (
        (df["buyable_t1o"].to_numpy() == 1) & (df["tox_90d_t1_0925"].to_numpy() == 0) & (df["reg_risk_10d"].to_numpy() == 0)
        & (df["t1_open_gap_pct"].to_numpy() >= -2.0) & (df["t1_open_gap_pct"].to_numpy() <= 4.5)
        & (df["is_zt"].fillna(0).to_numpy() == 0) & (df["listed_days"].fillna(0).to_numpy() >= 60)
        & (df["abps"].fillna(0).to_numpy() >= 4.5) & (df["lhb_lasa_1d"].fillna(0).to_numpy() <= 14.0)
        & (d["mm"]["chain_score"].fillna(20.0).to_numpy() >= 10.0)
        & (df["amt_vs_ma20"].fillna(1).to_numpy() >= 0.50) & (df["amt_vs_ma20"].fillna(1).to_numpy() <= 1.10)
        & (df["dist_ma20"].fillna(0).to_numpy() >= -0.02) & (df["dist_ma20"].fillna(0).to_numpy() <= 0.08)
        & (df["ret1"].fillna(0).to_numpy() >= 0.0) & (df["ret1"].fillna(0).to_numpy() <= 0.045)
        & (df["clv"].fillna(0.5).to_numpy() >= 0.50)
        & (d["mkt_amt_t1"] >= 17000.0) & (~d["is_fin"]) & ((d["ew_dd20"] > -0.06) | (d["ew_r5"] >= 0.0))
    )

    out: list[dict[str, Any]] = []
    for tag, jpath in [
        ("L3_179_GRANULAR", MM_DIR / "l3_granular_core_pools_20261214.json"),
        ("L3_181_9PT_AUDITED", MM_DIR / "l3_9pt_audited_core_pools_20261214.json"),
    ]:
        ucodes, segs = _extract_l3_codes(jpath)
        in_l3 = codes.isin(ucodes).to_numpy()
        # Build segment 20d excess per (ti, code) on the same clean pool
        code_seg_ex20 = np.zeros(len(df), dtype=np.float64)
        seg_ex_day: dict[str, np.ndarray] = {}
        c2seg: dict[str, str] = {}
        for sk, scodes in segs.items():
            idxs = [c2m[c] for c in scodes if c in c2m]
            seg_ex_day[sk] = np.nanmean(ex20_mat[:, idxs], axis=1) if idxs else np.zeros(i1_cut + 1)
            for c in scodes:
                c2seg.setdefault(c, sk)
        for idx_r in np.flatnonzero(m26_row & in_l3):
            sk = c2seg.get(codes.iloc[idx_r])
            if sk is not None:
                v = seg_ex_day[sk][sig_ti[idx_r]]
                code_seg_ex20[idx_r] = float(v) if np.isfinite(v) else 0.0

        variants = [
            (f"STATIC_{tag}_CORE_ONLY_82L2_DD6R5", m26_row & in_l3 & no_l2_elig & (d["mm"]["l2_ex_1m"].fillna(0).to_numpy() >= 0.03)),
            (f"STATIC_{tag}_L3SEG_SIGNAL_DD6R5", m26_row & in_l3 & no_l2_elig & (code_seg_ex20 >= 0.03)),
            (f"STATIC_{tag}_CORE_ONLY_V2_CORE", base_v2 & m26_row & in_l3),
        ]
        for v_nm, m_diag in variants:
            p80, _, rows80, _ = _trace_spec(df, px, np.where(m_diag, sc0, -1e9), hd5, tr_s, tie_s, i1_cut, 80.0, "l52_trail")
            tdf = pd.DataFrame(rows80)
            o26 = s2.ref._slice_metrics(dates, p80, hf, c300, tdf, OOS26_LO, FULL_END)
            h1 = s2.ref._slice_metrics(dates, p80, hf, c300, tdf, "2026-01-01", "2026-06-30")
            jul = s2.ref._slice_metrics(dates, p80, hf, c300, tdf, "2026-07-01", "2026-07-31")
            aug = s2.ref._slice_metrics(dates, p80, hf, c300, tdf, "2026-08-01", FULL_END)
            out.append({
                "Table": "DIAGNOSTIC_STATIC_L3_ONLY_NOT_PIT", "Spec": f"{v_nm}_{len(segs)}seg_{len(ucodes)}c",
                "Group": "NON_PIT_DIAGNOSTIC", "PIT_Status": "STATIC_20261214_NOT_PIT",
                "OOS26_n": o26["n"], "OOS26_EW80": o26["mult"], "OOS26_Ex300_80": o26["ex300_pct"],
                "26H1_EW80": h1["mult"], "26_07_EW80": jul["mult"], "26_0812_EW80": aug["mult"], "OOS26_WR80": o26["wr_pct"],
            })
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, _ = s2.build_and_cache_step0(force=False)
    px = s2.ref._get_px(FULL_END)
    i1_cut = int(np.searchsorted(px["dates"], FULL_END, side="right")) - 1
    i0_full = int(np.searchsorted(px["dates"], IS_LO, side="left"))

    mr_amt = pd.read_parquet(ROOT / "data/feature_store/mainline_reflexivity_pit.parquet", columns=["trade_date", "mkt_amt_yi"]).drop_duplicates("trade_date")
    amt_map = dict(zip(mr_amt["trade_date"].astype(str).str[:10], mr_amt["mkt_amt_yi"].astype(float)))
    d_full = load_rd065_features(df, px, amt_map, FULL_END)

    verify_truncation_2024(df, d_full, amt_map)
    specs = build_frozen_specs(df, d_full)

    all_rows: list[dict[str, Any]] = []
    trace_cache: dict[str, dict[str, np.ndarray]] = {}
    for nm, grp, msk, sc_arr, hd_d, em in specs:
        row, trc = eval_spec_full(nm, grp, df, px, sc_arr, msk, d_full["br_sig"]["tie"], i1_cut, i0_full, hd_d, em)
        all_rows.append(row)
        if nm in ("T2_L2PB_BASE_17T_5D", "T2_V2_DD6_17T_5D", "T2_V2_DD6R5_17T_5D", "T2_V2_CORE_BETA_ELO", "T2_V2_CORE_BETA_ELO_DD6R5", "T2_V2_ABV35_17T_5D"):
            trace_cache[nm] = trc
        print(f"[{grp:12s}] {nm:26s} | DEV={row['DEV25_EW80']:4.2f}x(n={row['DEV25_n']:3d}) | H1={row['26H1_EW80']:4.2f}x JUL={row['26_07_EW80']:4.2f}x A12={row['26_0812_EW80']:4.2f}x O26={row['OOS26_EW80']:4.2f}x(Ex300={row['OOS26_Ex300_80']:+5.1f}%) | FU80={row['FULL_EW80']:4.2f}x(Ex3={row['FULL_EW80_Ex3']:4.2f}x MDD={row['FULL_MDD80']:6.2f}% 1S80={row['FULL_1S80']:4.2f}x)")

    mc_rows = run_mc50_and_plateau(df, px, d_full, i1_cut)
    for r in mc_rows:
        print(f"[{r['Table']:14s}] {r['Spec']:16s} | {r}")
    l3_rows = run_static_l3_diagnostic(df, px, d_full, i1_cut)
    for r in l3_rows:
        print(f"[NOT_PIT_DIAG] {r['Spec']} | O26={r['OOS26_EW80']}x(n={r['OOS26_n']}) H1={r['26H1_EW80']}x JUL={r['26_07_EW80']}x A12={r['26_0812_EW80']}x")

    out_df = pd.concat([pd.DataFrame(all_rows), pd.DataFrame(mc_rows), pd.DataFrame(l3_rows)], ignore_index=True)
    out_df.to_csv(OUT_DIR / "rd065_t2_l2pb_v2_results.csv", index=False, encoding="utf-8-sig")

    day_df = df[["date", "ew_dd20", "ew_r5", "mkt_up_ratio"]].drop_duplicates("date").set_index("date")
    d_list = [str(x) for x in px["dates"][: i1_cut + 1]]
    np.savez(
        "/tmp/rd065_t2_v2_traces.npz",
        dates=px["dates"][: i1_cut + 1],
        c300_c=px["c300_c"][: i1_cut + 1],
        ew_abv20_day=d_full["abv20_day"],
        ew_dd20_day=np.array([float(day_df.loc[x, "ew_dd20"]) if x in day_df.index else np.nan for x in d_list]),
        ew_r5_day=np.array([float(day_df.loc[x, "ew_r5"]) if x in day_df.index else np.nan for x in d_list]),
        mkt_amt_day=np.array([amt_map.get(x, np.nan) for x in d_list]),
        **{f"{k}_{sub}": v[sub] for k, v in trace_cache.items() for sub in ("p30", "p80", "act1s_80")},
    )
    print(f"[SAVED] {OUT_DIR / 'rd065_t2_l2pb_v2_results.csv'} rows={len(out_df)}")


if __name__ == "__main__":
    main()
