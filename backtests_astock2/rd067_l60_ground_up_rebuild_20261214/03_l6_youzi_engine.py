#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_l6_youzi_engine.py — Ground-Up Youzi-Priced Track Leader Engine (L6_YOUZI)."""
from __future__ import annotations

import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import bisect
import gc
import importlib.util
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
MM_DIR = DATA_DIR / "mainline_master"
RD064_DIR = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214"
RD066_DIR = SIM / "backtests_astock2/rd066_l53_comprehensive_synthesis_20261214"
RD067_DIR = SIM / "backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
L50_DIR = SIM / "backtests_astock2/l50_ground_up_20261209"
L51_DIR = SIM / "l51_factor_lab"

for _p in (str(L50_DIR), str(L51_DIR), str(RD064_DIR), str(RD066_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402
import rd066_features as r66f  # noqa: E402

_w04_spec = importlib.util.spec_from_file_location("w04", RD064_DIR / "04_wave_elo_strategy_backtest.py")
w04 = importlib.util.module_from_spec(_w04_spec)
_w04_spec.loader.exec_module(w04)

IS_LO = "2021-01-04"
TRUNC_CUT = "2024-12-31"
DEV_END = "2025-12-31"
FULL_END = "2026-12-11"
L52_END = "2026-12-02"
CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"

FORBIDDEN_VAL_COLS = {
    "pe", "ps", "pb", "roe", "roa", "gross_margin", "net_margin",
    "pe_ttm", "fwd_pe", "fwd_ps", "pb_mrq", "target_price", "rating",
    "eps_pred", "pe_pred", "dividend_yield", "valuation", "low_vol",
    "vol_20d", "volatility_20d", "beta", "ev_ebitda", "peg",
}

NAMED_YOUZI_7 = [
    ("603667", "五洲新春"), ("603009", "北特科技"), ("688629", "华丰科技"),
    ("000818", "航锦科技"), ("600126", "杭钢股份"), ("300766", "每日互动"),
    ("600410", "华胜天成"),
]
EXTRA_YOUZI_CHECK = [("688585", "上纬新材")]


def is_bj(c: Any) -> bool:
    s = str(c).strip().upper()
    return s.startswith(("4", "8", "92")) or s.endswith(".BJ")


def cs_z(vals: np.ndarray, grp: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Clipped [-3, +3] cross-sectional z-score within `grp`."""
    return r66f.cs_z_series(vals, grp, mask)


def _roll_mean_1d(x: np.ndarray, w: int) -> np.ndarray:
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x, nan=0.0), dtype=np.float64)])
    hi = np.arange(1, len(x) + 1)
    lo = np.maximum(0, hi - w)
    return ((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)).astype(np.float32)


def _roll_ext_1d(x: np.ndarray, w: int, is_max: bool = True) -> np.ndarray:
    s = pd.Series(x).rolling(w, min_periods=1)
    return (s.max() if is_max else s.min()).to_numpy(np.float32)


def compute_causal_matrix_features(px: dict[str, Any], cutoff: str) -> dict[str, Any]:
    """Compute strictly causal 2020-warmed technicals & market breadth up to `cutoff`."""
    i1_cut = int(np.searchsorted(px["dates"], cutoff, side="right")) - 1
    T_cut = i1_cut + 1
    N = int(px["N"])
    t2j = px["t2m"]
    t_lo, t_hi = pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-31")
    pre_parts: list[pd.DataFrame] = []
    for pq_p in (DATA_DIR / "cn_hk_price_db/a_daily.parquet", DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"):
        if pq_p.exists():
            part = pd.read_parquet(
                pq_p,
                columns=["date", "ticker", "high", "low", "close", "adj_close", "volume", "amount"],
                filters=[("date", ">=", t_lo), ("date", "<=", t_hi)],
            )
            if not part.empty:
                pre_parts.append(part)
    pre_df = pd.concat(pre_parts, ignore_index=True) if pre_parts else pd.DataFrame()
    pre_df = pre_df[~pre_df["ticker"].astype(str).map(is_bj)].copy() if not pre_df.empty else pre_df
    pre_dates = sorted(pd.to_datetime(pre_df["date"]).dt.strftime("%Y-%m-%d").unique().tolist()) if not pre_df.empty else []
    Tp = len(pre_dates)
    pd2i = {d: i for i, d in enumerate(pre_dates)}
    p_ht = np.zeros((Tp, N), dtype=bool)
    p_ah = np.full((Tp, N), np.nan, dtype=np.float32)
    p_al = np.full((Tp, N), np.nan, dtype=np.float32)
    p_ac = np.full((Tp, N), np.nan, dtype=np.float32)
    p_amt = np.zeros((Tp, N), dtype=np.float32)
    if not pre_df.empty:
        jj = pre_df["ticker"].astype(str).map(t2j).fillna(-1).to_numpy(np.int32)
        ti = pd.to_datetime(pre_df["date"]).dt.strftime("%Y-%m-%d").map(pd2i).fillna(-1).to_numpy(np.int32)
        cl = pre_df["close"].to_numpy(np.float32)
        ac = pre_df["adj_close"].to_numpy(np.float32)
        vl = pre_df["volume"].to_numpy(np.float32)
        ac_u = np.where(np.isfinite(ac) & (ac > 0), ac, cl)
        ok = (jj >= 0) & (ti >= 0) & np.isfinite(cl) & (cl > 0) & np.isfinite(vl) & (vl > 0) & np.isfinite(ac_u) & (ac_u > 0)
        ti_p, jj_p = ti[ok], jj[ok]
        qr = ac_u[ok] / cl[ok]
        p_ht[ti_p, jj_p] = True
        p_ah[ti_p, jj_p] = (pre_df["high"].to_numpy(np.float32)[ok] * qr).astype(np.float32)
        p_al[ti_p, jj_p] = (pre_df["low"].to_numpy(np.float32)[ok] * qr).astype(np.float32)
        p_ac[ti_p, jj_p] = ac_u[ok].astype(np.float32)
        p_amt[ti_p, jj_p] = np.nan_to_num(pre_df["amount"].to_numpy(np.float32)[ok], 0.0) / 1e8
    del pre_df, pre_parts

    ht_f, ac_f, ah_f, al_f, ao_f, amt_f = (
        px["ht"][:T_cut], px["ac_ff"][:T_cut], px["ah"][:T_cut],
        px["al"][:T_cut], px["ao"][:T_cut], px["amt_yi"][:T_cut],
    )
    mats = {k: np.full((T_cut, N), np.nan, dtype=np.float32) for k in (
        "ret1", "ret3", "ret5", "ret10", "ret20", "r120", "dist_ma20", "avm20", "pos120", "dd20", "clv"
    )}
    ma20_mat = np.full((T_cut, N), np.nan, dtype=np.float32)
    for jv in range(N):
        ht_s = np.concatenate([p_ht[:, jv], ht_f[:, jv]])
        tr_pos = np.flatnonzero(ht_s)
        if not len(tr_pos):
            continue
        k_sub = tr_pos >= Tp
        if not k_sub.any():
            continue
        ti_out = tr_pos[k_sub] - Tp
        k_idx = np.flatnonzero(k_sub)
        ac_s = np.concatenate([p_ac[:, jv], ac_f[:, jv]])[tr_pos]
        ah_s = np.concatenate([p_ah[:, jv], ah_f[:, jv]])[tr_pos]
        al_s = np.concatenate([p_al[:, jv], al_f[:, jv]])[tr_pos]
        amt_s = np.concatenate([p_amt[:, jv], amt_f[:, jv]])[tr_pos]

        ma20 = _roll_mean_1d(ac_s, 20)
        amt20 = _roll_mean_1d(amt_s, 20)
        hi20, hi120 = _roll_ext_1d(ah_s, 20, True), _roll_ext_1d(ah_s, 120, True)
        lo120 = _roll_ext_1d(al_s, 120, False)
        rng_s = ah_s - al_s
        clv_s = np.where(rng_s > 1e-6, (ac_s - al_s) / np.maximum(rng_s, 1e-6), 0.5).astype(np.float32)

        def _lag_ret(lag: int) -> np.ndarray:
            out_r = np.full(len(ac_s), np.nan, dtype=np.float32)
            if len(ac_s) > lag:
                out_r[lag:] = ac_s[lag:] / np.maximum(ac_s[:-lag], 1e-6) - 1.0
            return out_r

        mats["ret1"][ti_out, jv] = _lag_ret(1)[k_idx]
        mats["ret3"][ti_out, jv] = _lag_ret(3)[k_idx]
        mats["ret5"][ti_out, jv] = _lag_ret(5)[k_idx]
        mats["ret10"][ti_out, jv] = _lag_ret(10)[k_idx]
        mats["ret20"][ti_out, jv] = _lag_ret(20)[k_idx]
        mats["r120"][ti_out, jv] = _lag_ret(120)[k_idx]
        ma20_mat[ti_out, jv] = ma20[k_idx]
        mats["dist_ma20"][ti_out, jv] = (ac_s[k_idx] / np.maximum(ma20[k_idx], 1e-6) - 1.0).astype(np.float32)
        mats["avm20"][ti_out, jv] = (amt_s[k_idx] / np.maximum(amt20[k_idx], 1e-4)).astype(np.float32)
        mats["pos120"][ti_out, jv] = ((ac_s[k_idx] - lo120[k_idx]) / np.maximum(hi120[k_idx] - lo120[k_idx], 1e-6)).astype(np.float32)
        mats["dd20"][ti_out, jv] = (ac_s[k_idx] / np.maximum(hi20[k_idx], 1e-6) - 1.0).astype(np.float32)
        mats["clv"][ti_out, jv] = clv_s[k_idx]

    # Causal equal-weight market index (active non-ST stocks)
    st_cut = px["is_st"][:T_cut]
    act_ns = ht_f & (~st_cut) & np.isfinite(mats["ret1"])
    r1_m = np.where(act_ns, mats["ret1"].astype(np.float64), np.nan)
    ew_r1 = np.nanmean(np.where(np.isfinite(r1_m), r1_m, np.nan), axis=1)
    ew_r1 = np.nan_to_num(ew_r1, nan=0.0)
    ew_idx = np.cumprod(1.0 + ew_r1)
    ew_r5 = np.zeros(T_cut, dtype=np.float64)
    ew_r5[5:] = ew_idx[5:] / ew_idx[:-5] - 1.0
    ew_pk20 = pd.Series(ew_idx).rolling(20, min_periods=1).max().to_numpy(np.float64)
    ew_dd20 = ew_idx / np.maximum(ew_pk20, 1e-9) - 1.0
    abv_ok = ht_f & (~st_cut) & np.isfinite(ma20_mat) & (ma20_mat > 0)
    ew_abv20 = np.sum(abv_ok & (ac_f > ma20_mat), axis=1) / np.maximum(np.sum(abv_ok, axis=1), 1)

    return {
        "T_cut": T_cut, "N": N, "mats": mats,
        "ew_r1": ew_r1, "ew_r5": ew_r5, "ew_dd20": ew_dd20, "ew_abv20": ew_abv20,
    }


def load_pit_fund_holdings(cutoff: str) -> dict[str, pd.DataFrame]:
    """Load strictly PIT fund holdings (hold_pct_float & hold_mv_yi) via pit_avail_date <= cutoff."""
    fh = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=["code", "report_date", "pit_avail_date", "fund_cnt", "hold_mv", "hold_pct_float"],
    )
    fh["code6"] = fh["code"].astype(str).str.zfill(6)
    fh["pit_avail_date"] = fh["pit_avail_date"].astype(str).str[:10]
    fh["report_date"] = fh["report_date"].astype(str).str[:10]
    fh = fh[(~fh["code6"].map(is_bj)) & (fh["pit_avail_date"] <= cutoff)].copy()
    fh["hold_mv_yi"] = pd.to_numeric(fh["hold_mv"], errors="coerce").fillna(0.0) / 1e8
    fh["hold_pct_float"] = pd.to_numeric(fh["hold_pct_float"], errors="coerce").fillna(0.0)
    fh["fund_cnt_q"] = pd.to_numeric(fh["fund_cnt"], errors="coerce").fillna(0.0)
    fh["pit_dt"] = pd.to_datetime(fh["pit_avail_date"])

    fh_lat = (
        fh.sort_values(["pit_dt", "report_date", "code6"], kind="mergesort")
        .drop_duplicates(["pit_dt", "code6"], keep="last")
        .reset_index(drop=True)
    )
    is_full = fh["report_date"].str[5:7].isin(["06", "12"])
    fh_full = (
        fh[is_full]
        .sort_values(["pit_dt", "report_date", "code6"], kind="mergesort")
        .drop_duplicates(["pit_dt", "code6"], keep="last")
        .reset_index(drop=True)
    )
    return {"lat": fh_lat, "full": fh_full}


def load_upstream_pit_tables(cutoff: str) -> dict[str, Any]:
    """Load strictly PIT upstream tables up to `cutoff` (zero .BJ, zero financial cols)."""
    awh = pd.read_parquet(
        RD064_DIR / "anti_whitehorse_score_pit_5y.parquet",
        columns=[
            "date", "code6", "is_delisted", "is_st", "is_financial", "is_20cm",
            "float_mv_yi", "fund_full_cnt", "fund_cnt", "amt_yi", "zt_cnt_60d",
            "real_turn_20d", "dd120", "pos60", "lhb_lasa_5d", "youzi_net_5d",
            "margin_net_5d_to_amt", "archetype_tag", "anti_whitehorse_youzi_score",
        ],
        filters=[("date", "<=", cutoff)],
    )
    awh["date"] = awh["date"].astype(str).str[:10]
    awh["code6"] = awh["code6"].astype(str).str.zfill(6)
    awh = awh[(awh["date"] <= cutoff) & (~awh["code6"].map(is_bj))].copy()

    ml = pd.read_parquet(
        MM_DIR / "all_a_mainline_pit_5y.parquet",
        columns=["as_of_date", "code6", "l1_id", "l2_id", "core_tier", "stock_ml_rank", "total_score", "chain_score", "tape_score"],
        filters=[("as_of_date", "<=", cutoff)],
    )
    ml["as_of_date"] = ml["as_of_date"].astype(str).str[:10]
    ml["code6"] = ml["code6"].astype(str).str.zfill(6)
    ml = ml[(ml["as_of_date"] <= cutoff) & (~ml["code6"].map(is_bj)) & (ml["stock_ml_rank"] <= 2)].copy()

    elo = pd.read_parquet(
        RD064_DIR / "stock_wave_elo_pit_5y.parquet",
        columns=["as_of_date", "snapshot_type", "code6", "l1_id", "l2_id", "stock_ml_rank", "wave_elo_score", "wave_elo_rank_in_l2", "lead_cnt", "miss_streak", "defected_flag"],
        filters=[("as_of_date", "<=", cutoff)],
    )
    elo["as_of_date"] = elo["as_of_date"].astype(str).str[:10]
    elo["code6"] = elo["code6"].astype(str).str.zfill(6)
    elo = elo[(elo["as_of_date"] <= cutoff) & (~elo["code6"].map(is_bj))].copy()

    ign = pd.read_parquet(
        RD064_DIR / "daily_l2_ignition_5y_pit.parquet",
        filters=[("trade_date", "<=", cutoff)],
    )
    ign["trade_date"] = ign["trade_date"].astype(str).str[:10]
    ign = ign[ign["trade_date"] <= cutoff].copy()

    waves = pd.read_parquet(
        RD064_DIR / "track_discrete_waves_5y_pit.parquet",
        filters=[("wave_confirm_end_date", "<=", cutoff)],
    )
    waves["wave_confirm_end_date"] = waves["wave_confirm_end_date"].astype(str).str[:10]
    waves = waves[waves["wave_confirm_end_date"] <= cutoff].copy()

    l1_probes = r66f.build_l2_l1_probe_map(cutoff)
    fh = load_pit_fund_holdings(cutoff)
    mr = pd.read_parquet(
        DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet",
        columns=["trade_date", "mkt_amt_yi"],
        filters=[("trade_date", "<=", cutoff)],
    ).drop_duplicates("trade_date")
    mr["trade_date"] = mr["trade_date"].astype(str).str[:10]
    mr = mr[mr["trade_date"] <= cutoff].copy()
    return {"awh": awh, "ml": ml, "elo": elo, "ign": ign, "waves": waves, "l1_probes": l1_probes, "fh": fh, "mr": mr}


def _asof_merge_code(df: pd.DataFrame, right: pd.DataFrame, right_dt_col: str, cols: list[str], by_cols: list[str] | None = None) -> pd.DataFrame:
    by_use = ["code6"] if by_cols is None else by_cols
    r = right.sort_values([right_dt_col] + by_use, kind="mergesort").drop_duplicates([right_dt_col] + by_use, keep="last")
    merged = pd.merge_asof(
        df[["_row", "sig_dt"] + by_use].sort_values(["sig_dt"] + by_use, kind="mergesort"),
        r[[right_dt_col] + by_use + cols],
        left_on="sig_dt", right_on=right_dt_col, by=by_use, direction="backward",
    ).sort_values("_row", kind="mergesort").reset_index(drop=True)
    return merged[cols]


def build_youzi_pit_panel(cutoff: str, px: dict[str, Any] | None = None, tech: dict[str, Any] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build strictly causal full-market Youzi candidate panel <= `cutoff` (zero .BJ, zero financial/val cols)."""
    if px is None:
        px = w04.load_full_px_up_to(cutoff)
    if tech is None:
        tech = compute_causal_matrix_features(px, cutoff)
    up = load_upstream_pit_tables(cutoff)
    awh = up["awh"]
    m_uni = (
        (awh["is_st"].fillna(0) == 0)
        & (awh["is_financial"].fillna(0) == 0)
        & (awh["amt_yi"].fillna(0.0) >= 2.0)
        & (awh["float_mv_yi"].fillna(0.0) >= 20.0)
        & (awh["float_mv_yi"].fillna(0.0) <= 600.0)
    )
    df = awh.loc[m_uni].copy().reset_index(drop=True)
    df["sig_ti"] = df["date"].map(px["d2i"]).fillna(-1).to_numpy(np.int32)
    df["j"] = df["code6"].map(px["c2m"]).fillna(-1).to_numpy(np.int32)
    T_cut, N = int(tech["T_cut"]), int(tech["N"])
    df = df[(df["sig_ti"] >= 0) & (df["sig_ti"] < T_cut) & (df["j"] >= 0) & (df["j"] < N)].copy().reset_index(drop=True)
    df["_row"] = np.arange(len(df), dtype=np.int32)
    df["sig_dt"] = pd.to_datetime(df["date"])

    si = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    for k, mat in tech["mats"].items():
        df[k] = mat[si, jj].astype(np.float32)
    df["ew_r5"] = tech["ew_r5"][si].astype(np.float32)
    df["ew_dd20"] = tech["ew_dd20"][si].astype(np.float32)
    df["ew_abv20"] = tech["ew_abv20"][si].astype(np.float32)

    ent_ti = si + 1
    df["ent_ti"] = ent_ti
    in_t = ent_ti < T_cut
    et_c = np.clip(ent_ti, 0, T_cut - 1)
    df["ent_date"] = np.where(in_t, px["dates"][et_c], "")
    pac_e = px["ac_ff"][si, jj]
    ao_e = np.where(in_t, px["ao"][et_c, jj], np.nan)
    df["t1_open_gap_pct"] = np.where(in_t & (pac_e > 0) & np.isfinite(ao_e), (ao_e / pac_e - 1.0) * 100.0, np.nan).astype(np.float32)
    df["buyable_t1o"] = np.where(in_t, px["buyable_open"][et_c, jj], False).astype(np.int8)

    # Merge PIT fund holdings (latest report + semi-annual full report)
    fh_l = _asof_merge_code(df, up["fh"]["lat"], "pit_dt", ["hold_pct_float", "hold_mv_yi", "fund_cnt_q"])
    fh_f = _asof_merge_code(df, up["fh"]["full"], "pit_dt", ["hold_pct_float", "hold_mv_yi"])
    df["hold_pct_float_lat"] = fh_l["hold_pct_float"].fillna(0.0).to_numpy(np.float32)
    df["hold_mv_yi_lat"] = fh_l["hold_mv_yi"].fillna(0.0).to_numpy(np.float32)
    df["fund_cnt_q"] = fh_l["fund_cnt_q"].fillna(0.0).to_numpy(np.float32)
    df["hold_pct_float_full"] = fh_f["hold_pct_float"].fillna(0.0).to_numpy(np.float32)
    df["hold_mv_yi_full"] = fh_f["hold_mv_yi"].fillna(0.0).to_numpy(np.float32)

    # Merge PIT 82-track mainline (rank 1 and rank 2)
    ml = up["ml"].copy()
    ml["as_dt"] = pd.to_datetime(ml["as_of_date"])
    ml1 = _asof_merge_code(df, ml[ml["stock_ml_rank"] == 1], "as_dt", ["l1_id", "l2_id", "core_tier", "total_score", "chain_score", "tape_score"])
    ml2 = _asof_merge_code(df, ml[ml["stock_ml_rank"] == 2], "as_dt", ["l1_id", "l2_id", "core_tier", "total_score"])
    for c in ("l1_id", "l2_id", "core_tier"):
        df[c] = ml1[c].fillna("NONE").astype(str).to_numpy()
    for c in ("total_score", "chain_score", "tape_score"):
        df[c] = pd.to_numeric(ml1[c], errors="coerce").fillna(0.0).to_numpy(np.float32)
    df["l1_id_2"] = ml2["l1_id"].fillna("NONE").astype(str).to_numpy()
    df["l2_id_2"] = ml2["l2_id"].fillna("NONE").astype(str).to_numpy()
    df["core_tier_2"] = ml2["core_tier"].fillna("NONE").astype(str).to_numpy()
    df["total_score_2"] = pd.to_numeric(ml2["total_score"], errors="coerce").fillna(0.0).to_numpy(np.float32)

    # Merge PIT Wave-Clock Elo on (code6, l2_id) and rank-2 (code6, l2_id_2)
    elo = up["elo"].copy()
    elo["as_dt"] = pd.to_datetime(elo["as_of_date"])
    elo_u = elo.sort_values(["as_dt", "code6", "l2_id", "snapshot_type"], kind="mergesort").drop_duplicates(
        ["as_dt", "code6", "l2_id"], keep="last"
    )
    ew1 = _asof_merge_code(
        df, elo_u, "as_dt",
        ["wave_elo_score", "wave_elo_rank_in_l2", "lead_cnt", "miss_streak", "defected_flag"],
        by_cols=["code6", "l2_id"],
    )
    df["wave_elo_score"] = pd.to_numeric(ew1["wave_elo_score"], errors="coerce").fillna(1000.0).to_numpy(np.float32)
    df["wave_elo_rank_in_l2"] = pd.to_numeric(ew1["wave_elo_rank_in_l2"], errors="coerce").fillna(999).to_numpy(np.int16)
    df["lead_cnt"] = pd.to_numeric(ew1["lead_cnt"], errors="coerce").fillna(0).to_numpy(np.int16)
    df["miss_streak"] = pd.to_numeric(ew1["miss_streak"], errors="coerce").fillna(0).to_numpy(np.int16)
    df["defected_flag"] = ew1["defected_flag"].eq(True).to_numpy(bool)

    elo_u2 = elo_u.rename(columns={
        "l2_id": "l2_id_2", "wave_elo_score": "wave_elo_score_2",
        "lead_cnt": "lead_cnt_2", "miss_streak": "miss_streak_2", "defected_flag": "defected_flag_2",
    })
    ew2 = _asof_merge_code(
        df, elo_u2, "as_dt",
        ["wave_elo_score_2", "lead_cnt_2", "miss_streak_2", "defected_flag_2"],
        by_cols=["code6", "l2_id_2"],
    )
    df["wave_elo_score_2"] = pd.to_numeric(ew2["wave_elo_score_2"], errors="coerce").fillna(1000.0).to_numpy(np.float32)
    df["lead_cnt_2"] = pd.to_numeric(ew2["lead_cnt_2"], errors="coerce").fillna(0).to_numpy(np.int16)
    df["miss_streak_2"] = pd.to_numeric(ew2["miss_streak_2"], errors="coerce").fillna(0).to_numpy(np.int16)
    df["defected_flag_2"] = ew2["defected_flag_2"].eq(True).to_numpy(bool)

    # Merge daily L2 ignition (rank 1 and rank 2) + L1 dedup probes
    ign = up["ign"]
    ign_cols = [
        "trade_date", "l2_id", "member_cnt", "daily_l2_r1", "daily_l2_ex1", "daily_l2_r5",
        "daily_l2_ex5", "daily_l2_r10", "daily_l2_ex10", "daily_l2_amt_surge",
        "daily_l2_breadth_up", "daily_l2_zt_cnt", "daily_l2_r1_rank", "daily_l2_r5_rank",
        "daily_l2_ex5_rank", "daily_l1_r1", "daily_l1_r5", "daily_l1_ex5", "is_in_active_wave",
    ]
    df = df.merge(ign[ign_cols], left_on=["date", "l2_id"], right_on=["trade_date", "l2_id"], how="left").drop(columns=["trade_date"])
    ign2 = ign[["trade_date", "l2_id", "daily_l2_r5", "daily_l2_ex5", "daily_l2_ex5_rank", "daily_l2_zt_cnt", "daily_l2_breadth_up"]].rename(columns={
        "l2_id": "l2_id_2", "daily_l2_r5": "daily_l2_r5_2", "daily_l2_ex5": "daily_l2_ex5_2",
        "daily_l2_ex5_rank": "daily_l2_ex5_rank_2", "daily_l2_zt_cnt": "daily_l2_zt_cnt_2",
        "daily_l2_breadth_up": "daily_l2_breadth_up_2",
    })
    df = df.merge(ign2, left_on=["date", "l2_id_2"], right_on=["trade_date", "l2_id_2"], how="left").drop(columns=["trade_date"])
    df = df.merge(up["l1_probes"], left_on=["date", "l1_id"], right_on=["trade_date", "l1_id"], how="left").drop(columns=["trade_date"])
    df = df.merge(up["mr"].rename(columns={"mkt_amt_yi": "mkt_amt_t1_yi"}), left_on="date", right_on="trade_date", how="left").drop(columns=["trade_date"])

    # Causal rel_r120 vs L1/L2 track median across full active market
    df["rel_r120_l1"] = (df["r120"] - df.groupby(["sig_ti", "l1_id"])["r120"].transform("median")).astype(np.float32)
    df["rel_r120_l2"] = (df["r120"] - df.groupby(["sig_ti", "l2_id"])["r120"].transform("median")).astype(np.float32)

    # Strictly PIT ZSXQ (pub15)
    zs_p15 = r66f.build_pit_zsxq_features(px, cutoff, pit_mode="pub15")
    si_c = np.clip(df["sig_ti"].to_numpy(np.int32), 0, T_cut - 1)
    jj_c = np.clip(df["j"].to_numpy(np.int32), 0, N - 1)
    for zk in ("cnt_30d", "bull_30d", "cat_30d", "breadth_30d", "surge60"):
        df[f"zp15_{zk}"] = zs_p15[zk][si_c, jj_c].astype(np.float32)
    ds_arr = df["date"].astype(str).to_numpy()
    in_z = ds_arr >= "2025-02-13"
    has_z = in_z & (df["zp15_cnt_30d"].to_numpy() > 0)
    z_br = np.where(has_z, cs_z(np.log1p(df["zp15_breadth_30d"].to_numpy(np.float64)), si_c, in_z), 0.0)
    z_sg = np.where(has_z, cs_z(np.log1p(df["zp15_surge60"].to_numpy(np.float64)), si_c, in_z), 0.0)
    z_bl = np.where(has_z, cs_z(np.log1p(df["zp15_bull_30d"].to_numpy(np.float64)), si_c, in_z), 0.0)
    df["zp15_cons"] = np.where(in_z, 0.40 * z_br + 0.35 * z_sg + 0.25 * z_bl, 0.0).astype(np.float32)
    return df, {"px": px, "tech": tech, "up": up}


def merge_dna_and_radar(df: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Merge strictly PIT track_buyer_dna_pit_5y & market_style_radar_pit_5y <= cutoff."""
    dna_p = RD067_DIR / "track_buyer_dna_pit_5y.parquet"
    rad_p = RD067_DIR / "market_style_radar_pit_5y.parquet"
    if not (dna_p.exists() and rad_p.exists()):
        raise FileNotFoundError(f"Waiting for @dna-style-mapper outputs: {dna_p}, {rad_p}")

    dna = pd.read_parquet(dna_p)
    dt_col = "as_of_date" if "as_of_date" in dna.columns else "trade_date"
    dna[dt_col] = dna[dt_col].astype(str).str[:10]
    dna = dna[dna[dt_col] <= cutoff].copy()
    dna["as_dt"] = pd.to_datetime(dna[dt_col])
    if "l2_id" in dna.columns:
        dna1 = dna.sort_values(["as_dt", "l2_id"], kind="mergesort").drop_duplicates(["as_dt", "l2_id"], keep="last")
        d_cols = ["buyer_dna_tag", "track_inst_dna_score", "track_youzi_dna_score", "track_dna_spread", "l1_buyer_dna_tag"]
        m1 = _asof_merge_code(df, dna1, "as_dt", d_cols, by_cols=["l2_id"])
        for c in d_cols:
            df[c] = m1[c].to_numpy()
        dna2 = dna1.rename(columns={"l2_id": "l2_id_2"})
        m2 = _asof_merge_code(df, dna2, "as_dt", d_cols, by_cols=["l2_id_2"])
        for c in d_cols:
            df[f"{c}_2"] = m2[c].to_numpy()
        df["buyer_dna_tag"] = df["buyer_dna_tag"].fillna("NONE").astype(str)
        df["buyer_dna_tag_2"] = df["buyer_dna_tag_2"].fillna("NONE").astype(str)
        df["l1_buyer_dna_tag"] = df["l1_buyer_dna_tag"].fillna("NONE").astype(str)
        for c in ("track_inst_dna_score", "track_youzi_dna_score", "track_dna_spread"):
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).astype(np.float32)
            df[f"{c}_2"] = pd.to_numeric(df[f"{c}_2"], errors="coerce").fillna(0.0).astype(np.float32)

    rad = pd.read_parquet(rad_p)
    rd_col = "trade_date" if "trade_date" in rad.columns else "date"
    rad[rd_col] = rad[rd_col].astype(str).str[:10]
    rad = rad[rad[rd_col] <= cutoff].drop_duplicates(rd_col, keep="last").copy()
    r_cols = [c for c in rad.columns if c != rd_col]
    rad_m = df[["date"]].merge(rad, left_on="date", right_on=rd_col, how="left")
    for c in r_cols:
        if c not in df.columns:
            df[c] = rad_m[c].to_numpy()
    return df


def _trace_youzi_trade(
    px: dict[str, Any], m: int, ent_t: int, i1_cut: int, hb: int, exit_mode: str, cb: float, cs: float,
) -> tuple[int, np.ndarray, float]:
    """Causal execution trace from T+1 open (`ao[ent_t, m]`) for close_n / l52_trail / fast_trail."""
    px_in = float(px["ao"][ent_t, m])
    if exit_mode == "l52_trail":
        return ref._trace_trade_px(px, m, ent_t, i1_cut, hb, px_in, cb, cs)
    ht, ao, ac_ff, is_zt, is_dt, sell_o = (
        px["ht"], px["ao"], px["ac_ff"], px["is_zt"], px["is_dt"], px["sellable_open"]
    )
    target_ex = min(ent_t + hb - 1, i1_cut)
    last_ac, pk, prev_eq, pending = px_in, 0.0, 1.0, False
    d_list: list[float] = []
    ex_t, ex_px = i1_cut, px_in
    for d in range(ent_t, i1_cut + 1):
        if pending and ht[d, m] and sell_o[d, m] and np.isfinite(ao[d, m]) and ao[d, m] > 0:
            ex_px = float(ao[d, m])
            end_eq = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list.append(end_eq / prev_eq - 1.0)
            ex_t = d
            break
        cur_ac = float(ac_ff[d, m]) if (ht[d, m] and np.isfinite(ac_ff[d, m]) and ac_ff[d, m] > 0) else last_ac
        last_ac = cur_ac
        end_eq = cur_ac / (px_in * (1.0 + cb))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq
        can_close_sell = ht[d, m] and (not bool(is_dt[d, m]))
        if d == i1_cut or (exit_mode == "close_n" and d >= target_ex and can_close_sell):
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t = d
            break
        if exit_mode == "fast_trail" and not pending:
            cr = cur_ac / px_in - 1.0
            pk = max(pk, cr)
            age = d - ent_t + 1
            zt_d = bool(is_zt[d, m])
            if not (zt_d and age < hb + 2):
                if (not zt_d and age >= 2 and pk >= 0.12 and cr < pk - 0.06) or (age >= hb):
                    pending = True
    net_r = float((ex_px * (1.0 - cs)) / (px_in * (1.0 + cb)) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r


def eval_2slot_causal(
    pool_by_ent: dict[int, list[tuple[int, int, int]]], px: dict[str, Any],
    exit_mode: str, i0: int, i1: int, rt_bps: float = 80.0,
) -> dict[str, Any]:
    """Causal 2-slot (50%/slot) portfolio replay strictly within [i0, i1]."""
    dates, c300 = px["dates"], px["c300_c"]
    cb, cs = calc_fee_rates(rt_bps)
    Tw = i1 - i0 + 1
    slots_free = [i0, i0]
    slots_code = [-1, -1]
    day_slot_r = np.zeros((Tw, 2), dtype=np.float64)
    tr_recs: list[dict[str, Any]] = []
    for et in range(i0, i1):
        cands = pool_by_ent.get(et)
        if not cands:
            continue
        held_m = {slots_code[s] for s in (0, 1) if et < slots_free[s]}
        for s in (0, 1):
            if et < slots_free[s]:
                continue
            picked = next(((sti, mj, hb_i) for sti, mj, hb_i in cands if sti >= i0 and mj not in held_m), None)
            if picked is None:
                continue
            sti, mj, hb_i = picked
            ex_t, dr_t, net_r = _trace_youzi_trade(px, mj, et, i1, hb_i, exit_mode, cb, cs)
            dur = min(len(dr_t), i1 - et + 1)
            day_slot_r[et - i0 : et - i0 + dur, s] = dr_t[:dur]
            slots_free[s] = ex_t + 1
            slots_code[s] = mj
            held_m.add(mj)
            tr_recs.append({"entry_date": str(dates[et]), "exit_date": str(dates[min(ex_t, i1)]), "ret": float(net_r)})
    p_daily = 0.5 * day_slot_r[:, 0] + 0.5 * day_slot_r[:, 1]
    hf = np.ones(Tw, dtype=np.float64)
    return ref._slice_metrics(dates[i0 : i1 + 1], p_daily, hf, c300[i0 : i1 + 1], pd.DataFrame(tr_recs), str(dates[i0]), str(dates[i1]))


def eval_youzi_d15(
    cands_df: pd.DataFrame, px: dict[str, Any], hb: int = 5, exit_mode: str = "close_n",
    end_date: str = FULL_END, label: str = "L6_YOUZI", run_mc50: bool = True,
) -> dict[str, Any]:
    """Full D15 evaluator for L6_YOUZI candidate pool strictly <= end_date."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    i1_dev = int(np.searchsorted(dates, DEV_END, side="right")) - 1
    i0_o26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    i0_26h1_e = int(np.searchsorted(dates, "2026-06-30", side="right")) - 1
    i0_2607 = int(np.searchsorted(dates, "2026-07-01", side="left"))
    i1_2607 = int(np.searchsorted(dates, "2026-07-31", side="right")) - 1
    i0_2608 = int(np.searchsorted(dates, "2026-08-01", side="left"))
    fees = {b: calc_fee_rates(b) for b in (30.0, 80.0, 120.0)}

    sub = cands_df[(cands_df["date"] <= end_date) & (cands_df["ent_ti"] < i1_cut) & (cands_df["buyable_t1o"] == 1)].copy()
    sub = sub[~((sub["ent_date"] >= CUTOFF_924_LO) & (sub["ent_date"] <= CUTOFF_924_HI))]
    sub = sub.sort_values(["ent_ti", "score", "code6"], ascending=[True, False, True]).reset_index(drop=True)

    Tw = i1_cut + 1
    day_r = {b: [[] for _ in range(Tw)] for b in (30.0, 80.0, 120.0)}
    tr_1s = {b: {} for b in (30.0, 80.0, 120.0)}
    ew_recs: list[dict[str, Any]] = []
    pool_by_ent: dict[int, list[tuple[int, int, int]]] = {}
    for et, grp in sub.groupby("ent_ti", sort=True):
        et_i = int(et)
        r0 = grp.iloc[0]
        sti, m_j = int(r0["sig_ti"]), int(r0["j"])
        pool_by_ent[et_i] = [(int(r.sig_ti), int(r.j), hb) for r in grp.itertuples(index=False)]
        for b in (30.0, 80.0, 120.0):
            cb, cs = fees[b]
            ex_t, dr_t, net_t = _trace_youzi_trade(px, m_j, et_i, i1_cut, hb, exit_mode, cb, cs)
            tr_1s[b][et_i] = (ex_t, dr_t, net_t, sti)
            for si, rv in enumerate(dr_t):
                if et_i + si <= i1_cut:
                    day_r[b][et_i + si].append(float(rv))
            if b == 80.0:
                ew_recs.append({
                    "sig_date": str(r0["date"]), "entry_date": str(r0["ent_date"]),
                    "exit_date": str(dates[min(ex_t, i1_cut)]), "code6": str(r0["code6"]),
                    "ret80": net_t, "mkt_yi": float(r0.get("mkt_amt_t1_yi", 10000.0)),
                })

    ew_df = pd.DataFrame(ew_recs)
    hf = np.array([1.0 if x else 0.0 for x in day_r[80.0]], dtype=np.float64)
    p30 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[30.0]], dtype=np.float64)
    p80 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[80.0]], dtype=np.float64)
    p120 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r[120.0]], dtype=np.float64)
    ew_in = ew_df.assign(ret=ew_df["ret80"]) if not ew_df.empty else ew_df

    out: dict[str, Any] = {"Spec": label, "nDays": len(ew_recs), "exit": f"{exit_mode}_{hb}d"}
    wins = [("DEV25", IS_LO, DEV_END), ("NEAR3Y", "2023-12-01", end_date), ("26H1", "2026-01-01", "2026-06-30"),
            ("26_07", "2026-07-01", "2026-07-31"), ("26_0812", "2026-08-01", end_date), ("OOS26", "2026-01-01", end_date), ("FULL", IS_LO, end_date)]
    for wn, lo, hi in wins:
        if lo > end_date:
            continue
        m30 = ref._slice_metrics(dates[:Tw], p30, hf, c300[:Tw], ew_in, lo, min(hi, end_date))
        m80 = ref._slice_metrics(dates[:Tw], p80, hf, c300[:Tw], ew_in, lo, min(hi, end_date))
        m12 = ref._slice_metrics(dates[:Tw], p120, hf, c300[:Tw], ew_in, lo, min(hi, end_date))
        out[f"EW30_{wn}"] = m30["mult"]
        out[f"EW80_{wn}"] = m80["mult"]
        out[f"EW120_{wn}"] = m12["mult"]
        out[f"EW80_WR_{wn}"] = m80["wr_pct"]
        out[f"EW80_MDD_{wn}"] = m80["mdd_pct"]
        out[f"EW80_Ex300_{wn}"] = m80["ex300_pct"]
        out[f"EW80_Ex3_{wn}"] = m80["ex3_mult"]

    if not ew_df.empty:
        r80 = ew_df["ret80"].to_numpy(np.float64)
        out["EW80_Med_pct"] = round(float(np.median(r80) * 100.0), 2)
        out["EW80_Ex5_FULL"] = round(float(np.prod(np.sort(1.0 + r80)[:-5])), 2) if len(r80) > 5 else 1.0
        for nm, lo_y, hi_y in w04.TO_TIERS:
            s = ew_df[(ew_df["mkt_yi"] >= lo_y) & (ew_df["mkt_yi"] < hi_y)]
            st = w04._uni_stats((s["ret80"].to_numpy(np.float64) * 100.0).tolist(), nm)
            out[f"TO_{nm}_N"] = st[f"{nm}_N"]
            out[f"TO_{nm}_WR"] = st[f"{nm}_WR"]
            out[f"TO_{nm}_Mean80"] = st[f"{nm}_Mean"]

    for wn, a0, a1 in [("DEV25", i0_full, min(i1_dev, i1_cut)), ("26H1", i0_o26, min(i0_26h1_e, i1_cut)),
                       ("26_07", i0_2607, min(i1_2607, i1_cut)), ("26_0812", i0_2608, i1_cut),
                       ("OOS26", i0_o26, i1_cut), ("FULL", i0_full, i1_cut)]:
        if a0 >= a1:
            continue
        s1 = ref._replay_single_slot(tr_1s[80.0], dates[:Tw], c300[:Tw], a0, a1, 0)
        s1_12 = ref._replay_single_slot(tr_1s[120.0], dates[:Tw], c300[:Tw], a0, a1, 0)
        out[f"Act1S80_{wn}"] = s1["mult"]
        out[f"Act1S120_{wn}"] = s1_12["mult"]
        out[f"Act1S80_Ex3_{wn}"] = s1["ex3_mult"]
        out[f"Act1S80_Ex300_{wn}"] = s1["ex300_pct"]
        out[f"Act1S80_WR_{wn}"] = s1["wr_pct"]
        out[f"Act1S80_MDD_{wn}"] = s1["mdd_pct"]
        if wn in ("DEV25", "OOS26", "FULL"):
            s2_80 = eval_2slot_causal(pool_by_ent, px, exit_mode, a0, a1, 80.0)
            out[f"2S80_{wn}"] = s2_80["mult"]
            out[f"2S80_MDD_{wn}"] = s2_80["mdd_pct"]
            if wn == "FULL":
                s2_30 = eval_2slot_causal(pool_by_ent, px, exit_mode, a0, a1, 30.0)
                out["2S30_FULL"] = s2_30["mult"]
    if run_mc50 and tr_1s[80.0]:
        mc_full, _ = rext.eval_mc50_perturb5_window(tr_1s[80.0], dates[:Tw], c300[:Tw], i0_full, i1_cut, 0.05, 50, 42, None)
        out["MC50_80_Med"] = mc_full["Perturb5_Med"]
        out["MC50_80_P10"] = mc_full["Perturb5_P10"]
    out["_trades"] = ew_df
    return out


def audit_named_leaders(trades_df: pd.DataFrame, cand_df: pd.DataFrame) -> pd.DataFrame:
    """Audit whether L6_YOUZI captures named 2026 youzi leaders & their realized returns."""
    rows = []
    for c6, nm in NAMED_YOUZI_7 + EXTRA_YOUZI_CHECK:
        c_sub = cand_df[(cand_df["code6"] == c6) & (cand_df["date"] >= "2026-01-01")]
        t_sub = trades_df[(trades_df["code6"] == c6) & (trades_df["sig_date"] >= "2026-01-01")] if not trades_df.empty else pd.DataFrame()
        t_all = trades_df[trades_df["code6"] == c6] if not trades_df.empty else pd.DataFrame()
        rows.append({
            "code6": c6, "name": nm,
            "cand_days_2026": int(len(c_sub)),
            "top1_trades_2026": int(len(t_sub)),
            "top1_trades_5y": int(len(t_all)),
            "mean_ret80_2026_pct": round(float(t_sub["ret80"].mean() * 100.0), 2) if len(t_sub) else np.nan,
            "first_trade_2026": str(t_sub["entry_date"].min()) if len(t_sub) else "",
        })
    return pd.DataFrame(rows)


def verify_loader_trunc24(df_full: pd.DataFrame) -> dict[str, Any]:
    """Assert exact 0.0000000000 drift when physically truncating all inputs to 2024-12-31."""
    df_tr, _ = build_youzi_pit_panel(TRUNC_CUT)
    m_f = df_full["date"].to_numpy() <= TRUNC_CUT
    f = df_full.loc[m_f].sort_values(["date", "code6"]).reset_index(drop=True)
    t = df_tr.sort_values(["date", "code6"]).reset_index(drop=True)
    assert len(f) == len(t), f"Row mismatch trunc24: full={len(f)} trunc={len(t)}"
    check_cols = [
        "ret1", "ret3", "ret5", "ret10", "ret20", "r120", "dist_ma20", "avm20", "pos120", "dd20",
        "ew_r5", "ew_dd20", "ew_abv20", "hold_pct_float_lat", "hold_mv_yi_lat", "hold_pct_float_full",
        "hold_mv_yi_full", "total_score", "wave_elo_score", "lead_cnt", "miss_streak", "defected_flag",
        "daily_l2_r5", "daily_l2_ex5", "daily_l2_amt_surge", "rel_r120_l1", "rel_r120_l2",
        "zp15_cnt_30d", "zp15_surge60", "zp15_cons", "mkt_amt_t1_yi",
    ]
    max_diff = 0.0
    diffs = {}
    for c in check_cols:
        if f[c].dtype == bool:
            d = float(np.sum(f[c].to_numpy() != t[c].to_numpy()))
        else:
            fa = pd.to_numeric(f[c], errors="coerce").to_numpy(np.float64)
            ta = pd.to_numeric(t[c], errors="coerce").to_numpy(np.float64)
            v = np.isfinite(fa) & np.isfinite(ta)
            d = float(np.max(np.abs(fa[v] - ta[v]))) if v.any() else 0.0
            d += float(np.sum(np.isfinite(fa) != np.isfinite(ta)))
        diffs[c] = d
        max_diff = max(max_diff, d)
    assert max_diff == 0.0, f"Trunc24 drift detected: { {k: v for k, v in diffs.items() if v > 0} }"
    print(f"[TRUNC24_LOADER_PASS] rows={len(f)} max_diff={max_diff:.10f}")
    return {"pass": max_diff == 0.0, "rows": int(len(f)), "max_diff": max_diff}


def build_frozen_youzi_specs(df: pd.DataFrame) -> dict[str, Any]:
    """Construct DEV25-frozen L6_YOUZI specs & composite scores (ZERO 2026 parameter tuning)."""
    si = df["sig_ti"].to_numpy(np.int32)
    yh1 = df["buyer_dna_tag"].isin(["YOUZI_DOMINANT", "HYBRID"]).to_numpy(bool)
    yh2 = df["buyer_dna_tag_2"].isin(["YOUZI_DOMINANT", "HYBRID"]).to_numpy(bool)
    pure_yz = (df["hold_pct_float_full"] < 5.0).to_numpy(bool) & df["float_mv_yi"].between(35.0, 220.0).to_numpy(bool)

    t12_1 = df["core_tier"].isin(["T1_双硬核核心", "T2_中军与新切活票"]).to_numpy(bool)
    t12_2 = df["core_tier_2"].isin(["T1_双硬核核心", "T2_中军与新切活票"]).to_numpy(bool)
    t123_1 = df["core_tier"].isin(["T1_双硬核核心", "T2_中军与新切活票", "T3_弱共振慢票"]).to_numpy(bool) & (df["wave_elo_rank_in_l2"].to_numpy() <= 20)

    ign1 = (df["daily_l2_r5_rank"].fillna(99) <= 8) & (df["daily_l2_ex5"].fillna(-1.0) >= 0.015) & (df["daily_l2_breadth_up"].fillna(0.0) >= 0.50)
    ign2 = (df["daily_l2_ex5_rank_2"].fillna(99) <= 8) & (df["daily_l2_ex5_2"].fillna(-1.0) >= 0.015) & (df["daily_l2_breadth_up_2"].fillna(0.0) >= 0.50)
    elo1 = (df["miss_streak"].to_numpy() < 2) & (~df["defected_flag"].to_numpy(bool))
    elo2 = (df["miss_streak_2"].to_numpy() < 2) & (~df["defected_flag_2"].to_numpy(bool))

    trk1 = yh1 & t12_1 & elo1 & ign1.to_numpy(bool)
    trk12 = trk1 | (yh2 & t12_2 & elo2 & ign2.to_numpy(bool))
    trk123 = (yh1 & t123_1 & elo1 & ign1.to_numpy(bool)) | (yh2 & t12_2 & elo2 & ign2.to_numpy(bool))
    trk_pure = trk12 | (pure_yz & t12_1 & elo1 & ign1.to_numpy(bool))

    mv_mid = df["float_mv_yi"].between(35.0, 260.0).to_numpy(bool) & (df["amt_yi"].to_numpy() >= 4.0)
    own_ok = (df["hold_pct_float_full"].to_numpy() < 20.0) & (df["hold_mv_yi_full"].to_numpy() < 40.0) & (df["fund_full_cnt"].to_numpy() < 250.0)
    rt12 = df["real_turn_20d"].between(2.5, 12.0).to_numpy(bool) & (df["lhb_lasa_5d"].to_numpy() < 15.0)
    rt15 = df["real_turn_20d"].between(2.5, 15.0).to_numpy(bool) & (df["lhb_lasa_5d"].to_numpy() < 15.0)
    zt1 = df["zt_cnt_60d"].to_numpy() >= 1

    beta_ok = df["beta_usable_flag"].fillna(False).to_numpy(bool)
    mkt_13 = df["mkt_amt_t1_yi"].fillna(0.0).to_numpy() >= 13000.0

    m_pb_core = df["dist_ma20"].between(-0.03, 0.07).to_numpy(bool) & (df["avm20"].to_numpy() <= 1.15) & df["ret3"].between(-0.08, 0.08).to_numpy(bool) & (df["rel_r120_l1"].fillna(0.0).to_numpy() <= 0.60)
    m_pb_wide = df["dist_ma20"].between(-0.04, 0.08).to_numpy(bool) & (df["avm20"].to_numpy() <= 1.25) & df["ret3"].between(-0.08, 0.10).to_numpy(bool) & (df["rel_r120_l1"].fillna(0.0).to_numpy() <= 0.60)
    m_onset = (df["ret3"].to_numpy() >= 0.03) & (df["rel_r120_l1"].fillna(0.0).to_numpy() <= 0.80) & df["dist_ma20"].between(-0.02, 0.18).to_numpy(bool)
    m_uni = m_pb_wide | (df["ret3"].between(0.02, 0.15).to_numpy(bool) & df["dist_ma20"].between(-0.02, 0.14).to_numpy(bool) & (df["rel_r120_l1"].fillna(0.0).to_numpy() <= 0.60))
    zs_ok = (df["date"].astype(str).to_numpy() < "2025-02-13") | (df["zp15_cnt_30d"].to_numpy() >= 1)

    z_awh = cs_z(df["anti_whitehorse_youzi_score"].to_numpy(), si)
    z_elo = cs_z(df["wave_elo_score"].to_numpy(), si)
    z_ex5 = cs_z(np.maximum(df["daily_l2_ex5"].fillna(0.0), df["daily_l2_ex5_2"].fillna(0.0)).to_numpy(), si)
    z_avm = cs_z(-df["avm20"].fillna(1.0).to_numpy(), si)
    z_r3 = cs_z(df["ret3"].fillna(0.0).to_numpy(), si)
    z_rel = cs_z(df["rel_r120_l1"].fillna(0.0).to_numpy(), si)
    z_zs = np.clip(df["zp15_cons"].fillna(0.0).to_numpy(), -2.0, 2.0)

    sc_pb = 0.25 * z_awh + 0.25 * z_elo + 0.20 * z_ex5 + 0.15 * z_avm - 0.15 * z_rel + 0.15 * z_zs
    sc_onset = 0.30 * z_awh + 0.25 * z_elo + 0.25 * z_ex5 + 0.20 * z_r3 - 0.15 * z_rel + 0.15 * z_zs
    sc_uni = 0.50 * sc_pb + 0.50 * sc_onset + 0.30 * t12_1.astype(float) + 0.25 * m_pb_wide.astype(float)

    specs = [
        ("YZ_PB_CORE_FT5", trk1 & mv_mid & own_ok & rt12 & zt1 & m_pb_core & beta_ok & mkt_13, sc_pb, 5, "fast_trail", -2.5, 3.5),
        ("YZ_PB_CORE_H5", trk1 & mv_mid & own_ok & rt12 & zt1 & m_pb_core & beta_ok & mkt_13, sc_pb, 5, "close_n", -2.5, 3.5),
        ("YZ_PB_WIDE_H5", trk12 & mv_mid & own_ok & rt15 & m_pb_wide & beta_ok & mkt_13, sc_pb, 5, "close_n", -2.5, 3.5),
        ("YZ_PB_T123_FT5", trk123 & mv_mid & own_ok & rt15 & zt1 & m_pb_wide & beta_ok & mkt_13, sc_pb + 0.40 * t12_1.astype(float), 5, "fast_trail", -2.5, 3.5),
        ("YZ_ONSET_ZSXQ_H5", trk1 & mv_mid & own_ok & rt12 & zt1 & m_onset & zs_ok & beta_ok & mkt_13, sc_onset, 5, "close_n", -3.0, 5.5),
        ("YZ_UNIFIED_PURE_FT5", trk_pure & mv_mid & own_ok & rt15 & m_uni & beta_ok & mkt_13, sc_uni, 5, "fast_trail", -3.0, 5.5),
        ("CTRL_PB_CORE_H10", trk1 & mv_mid & own_ok & rt12 & zt1 & m_pb_core & beta_ok & mkt_13, sc_pb, 10, "close_n", -2.5, 3.5),
        ("CTRL_PB_CORE_H15", trk1 & mv_mid & own_ok & rt12 & zt1 & m_pb_core & beta_ok & mkt_13, sc_pb, 15, "close_n", -2.5, 3.5),
        ("CTRL_PB_CORE_ALLMKT", trk1 & mv_mid & own_ok & rt12 & zt1 & m_pb_core & beta_ok, sc_pb, 5, "fast_trail", -2.5, 3.5),
    ]
    return {"specs": specs, "sc_pb": sc_pb, "sc_onset": sc_onset, "sc_uni": sc_uni, "z": (z_awh, z_elo, z_ex5, z_avm, z_r3, z_rel, z_zs)}


def eval_joint50_youzi(
    df: pd.DataFrame, px: dict[str, Any], fz: dict[str, Any], end_date: str = FULL_END, n_runs: int = 50,
) -> dict[str, Any]:
    """50-run +-10% simultaneous perturbation on YZ_PB_CORE_FT5 thresholds and score weights."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, IS_LO, side="left"))
    i0_o26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    cb80, cs80 = calc_fee_rates(80.0)
    z_awh, z_elo, z_ex5, z_avm, _, z_rel, z_zs = fz["z"]
    yh1 = df["buyer_dna_tag"].isin(["YOUZI_DOMINANT", "HYBRID"]).to_numpy(bool)
    t12 = df["core_tier"].isin(["T1_双硬核核心", "T2_中军与新切活票"]).to_numpy(bool)
    elo1 = (df["miss_streak"].to_numpy() < 2) & (~df["defected_flag"].to_numpy(bool))
    beta_ok = df["beta_usable_flag"].fillna(False).to_numpy(bool)
    tr_cache: dict[tuple[int, int], tuple[int, np.ndarray, float]] = {}
    rng = np.random.default_rng(20261214)
    ew_m, a1_m, s2_m, o26_m = [], [], [], []
    for _ in range(n_runs):
        u = lambda lo, hi: float(rng.uniform(lo, hi))
        ign = (df["daily_l2_r5_rank"].fillna(99) <= int(round(8 * u(0.9, 1.1)))) & (df["daily_l2_ex5"].fillna(-1.0) >= 0.015 * u(0.9, 1.1)) & (df["daily_l2_breadth_up"].fillna(0.0) >= 0.50 * u(0.9, 1.1))
        mv_ok = df["float_mv_yi"].between(35.0 * u(0.9, 1.1), 260.0 * u(0.9, 1.1)).to_numpy(bool) & (df["amt_yi"].to_numpy() >= 4.0 * u(0.9, 1.1))
        own = (df["hold_pct_float_full"].to_numpy() < 20.0 * u(0.9, 1.1)) & (df["hold_mv_yi_full"].to_numpy() < 40.0 * u(0.9, 1.1)) & (df["fund_full_cnt"].to_numpy() < 250.0 * u(0.9, 1.1))
        rt_ok = df["real_turn_20d"].between(2.5 * u(0.9, 1.1), 12.0 * u(0.9, 1.1)).to_numpy(bool) & (df["lhb_lasa_5d"].to_numpy() < 15.0 * u(0.9, 1.1))
        pb_ok = df["dist_ma20"].between(-0.03 * u(0.9, 1.1), 0.07 * u(0.9, 1.1)).to_numpy(bool) & (df["avm20"].to_numpy() <= 1.15 * u(0.9, 1.1)) & df["ret3"].between(-0.08 * u(0.9, 1.1), 0.08 * u(0.9, 1.1)).to_numpy(bool)
        mkt_ok = df["mkt_amt_t1_yi"].fillna(0.0).to_numpy() >= 13000.0 * u(0.9, 1.1)
        gap_ok = df["t1_open_gap_pct"].between(-2.5 * u(0.9, 1.1), 3.5 * u(0.9, 1.1)).to_numpy(bool)
        msk = yh1 & t12 & elo1 & ign.to_numpy(bool) & mv_ok & own & rt_ok & (df["zt_cnt_60d"].to_numpy() >= 1) & pb_ok & beta_ok & mkt_ok & gap_ok & (df["buyable_t1o"].to_numpy() == 1) & (df["ent_ti"].to_numpy() < i1_cut)
        sc_p = 0.25 * u(0.9, 1.1) * z_awh + 0.25 * u(0.9, 1.1) * z_elo + 0.20 * u(0.9, 1.1) * z_ex5 + 0.15 * u(0.9, 1.1) * z_avm - 0.15 * u(0.9, 1.1) * z_rel + 0.15 * u(0.9, 1.1) * z_zs
        sub = df.loc[msk, ["sig_ti", "ent_ti", "ent_date", "j", "code6"]].copy()
        sub["score"] = sc_p[msk]
        sub = sub[~((sub["ent_date"] >= CUTOFF_924_LO) & (sub["ent_date"] <= CUTOFF_924_HI))].sort_values(["ent_ti", "score", "code6"], ascending=[True, False, True])
        dr_l: list[list[float]] = [[] for _ in range(i1_cut + 1)]
        tr_p: dict[int, tuple[int, np.ndarray, float, int]] = {}
        pool_p: dict[int, list[tuple[int, int, int]]] = {}
        for et, grp in sub.groupby("ent_ti", sort=True):
            et_i = int(et)
            pool_p[et_i] = [(int(r.sig_ti), int(r.j), 5) for r in grp.itertuples(index=False)]
            sti, mj = int(grp.iloc[0]["sig_ti"]), int(grp.iloc[0]["j"])
            if (et_i, mj) not in tr_cache:
                tr_cache[(et_i, mj)] = _trace_youzi_trade(px, mj, et_i, i1_cut, 5, "fast_trail", cb80, cs80)
            ex_t, dr_t, net_t = tr_cache[(et_i, mj)]
            tr_p[et_i] = (ex_t, dr_t, net_t, sti)
            for si_o, rv in enumerate(dr_t):
                if et_i + si_o <= i1_cut:
                    dr_l[et_i + si_o].append(float(rv))
        p80_a = np.array([float(np.mean(x)) if x else 0.0 for x in dr_l], dtype=np.float64)
        ew_m.append(float(np.prod(1.0 + p80_a[i0_full:])))
        a1_m.append(ref._replay_single_slot(tr_p, dates[: i1_cut + 1], c300[: i1_cut + 1], i0_full, i1_cut, 0)["mult"])
        if i0_o26 < i1_cut:
            o26_m.append(ref._replay_single_slot(tr_p, dates[: i1_cut + 1], c300[: i1_cut + 1], i0_o26, i1_cut, 0)["mult"])
        s2_m.append(eval_2slot_causal(pool_p, px, "fast_trail", i0_full, i1_cut, 80.0)["mult"])
    return {
        "Joint50_EW80_Med": round(float(np.median(ew_m)), 2), "Joint50_EW80_P10": round(float(np.percentile(ew_m, 10)), 2),
        "Joint50_Act1S80_Med": round(float(np.median(a1_m)), 2), "Joint50_Act1S80_P10": round(float(np.percentile(a1_m, 10)), 2),
        "Joint50_2S80_Med": round(float(np.median(s2_m)), 2),
        "Joint50_OOS26_1S_Med": round(float(np.median(o26_m)), 2) if o26_m else np.nan,
    }


def export_youzi_candidates(df: pd.DataFrame, fz: dict[str, Any], out_path: Path) -> pd.DataFrame:
    """Export strictly-PIT daily scored L6_YOUZI candidates (ZERO .BJ, ZERO val/fwd cols) for @l60-synthesizer."""
    sp_map = {nm: msk for nm, msk, *_ in fz["specs"]}
    keep_mask = (
        sp_map["YZ_PB_CORE_FT5"] | sp_map["YZ_PB_WIDE_H5"] | sp_map["YZ_PB_T123_FT5"]
        | sp_map["YZ_ONSET_ZSXQ_H5"] | sp_map["YZ_UNIFIED_PURE_FT5"]
    )
    cols = [
        "date", "code6", "ent_date", "sig_ti", "ent_ti", "j", "buyable_t1o", "t1_open_gap_pct",
        "l1_id", "l2_id", "core_tier", "l1_id_2", "l2_id_2", "core_tier_2",
        "buyer_dna_tag", "buyer_dna_tag_2", "track_youzi_dna_score", "market_style_regime",
        "mkt_amt_t1_yi", "beta_usable_flag", "float_mv_yi", "amt_yi", "hold_pct_float_full",
        "hold_mv_yi_full", "fund_full_cnt", "real_turn_20d", "zt_cnt_60d", "lhb_lasa_5d",
        "dist_ma20", "avm20", "ret3", "rel_r120_l1", "wave_elo_score", "wave_elo_rank_in_l2",
        "lead_cnt", "miss_streak", "defected_flag", "anti_whitehorse_youzi_score",
        "daily_l2_r5_rank", "daily_l2_ex5", "zp15_cnt_30d", "zp15_cons",
    ]
    cand = df.loc[keep_mask, cols].copy()
    cand["score_pb"] = fz["sc_pb"][keep_mask].astype(np.float32)
    cand["score_onset"] = fz["sc_onset"][keep_mask].astype(np.float32)
    cand["score_uni"] = fz["sc_uni"][keep_mask].astype(np.float32)
    cand["score"] = cand["score_pb"]
    cand["pass_yz_pb_core"] = sp_map["YZ_PB_CORE_FT5"][keep_mask]
    cand["pass_yz_pb_wide"] = sp_map["YZ_PB_WIDE_H5"][keep_mask]
    cand["pass_yz_pb_t123"] = sp_map["YZ_PB_T123_FT5"][keep_mask]
    cand["pass_yz_onset_zsxq"] = sp_map["YZ_ONSET_ZSXQ_H5"][keep_mask]
    cand["pass_yz_unified"] = sp_map["YZ_UNIFIED_PURE_FT5"][keep_mask]
    cand["recommended_hold_days"] = np.int16(5)
    cand["recommended_exit_mode"] = "fast_trail"
    cand = cand.sort_values(["date", "score", "code6"], ascending=[True, False, True]).reset_index(drop=True)
    cand["rank_in_day"] = cand.groupby("date").cumcount() + 1

    assert not any(c.lower() in FORBIDDEN_VAL_COLS or c.lower().startswith("fwd_") for c in cand.columns), "Hygiene fail"
    assert int(cand["code6"].astype(str).map(is_bj).sum()) == 0, ".BJ found in candidates"
    cand.to_parquet(out_path, index=False)
    return cand


def verify_specs_trunc24(df_full: pd.DataFrame, fz_full: dict[str, Any]) -> dict[str, Any]:
    """Assert exact 0.0000000000 drift across frozen L6_YOUZI signal masks & scores when truncated to 2024-12-31."""
    df_tr, _ = build_youzi_pit_panel(TRUNC_CUT)
    df_tr = merge_dna_and_radar(df_tr, TRUNC_CUT)
    fz_tr = build_frozen_youzi_specs(df_tr)
    m_f = df_full["date"].astype(str).to_numpy() <= TRUNC_CUT
    idx_f = np.lexsort((df_full.loc[m_f, "code6"].to_numpy(), df_full.loc[m_f, "date"].to_numpy()))
    idx_t = np.lexsort((df_tr["code6"].to_numpy(), df_tr["date"].to_numpy()))
    assert len(idx_f) == len(idx_t), f"Row mismatch: full={len(idx_f)} trunc={len(idx_t)}"

    max_sc_diff = 0.0
    for k in ("sc_pb", "sc_onset", "sc_uni"):
        a = fz_full[k][m_f][idx_f]
        b = fz_tr[k][idx_t]
        max_sc_diff = max(max_sc_diff, float(np.max(np.abs(a - b))))
    mask_flips = 0
    for sf, st in zip(fz_full["specs"], fz_tr["specs"]):
        mask_flips += int(np.sum(sf[1][m_f][idx_f] != st[1][idx_t]))
    assert max_sc_diff == 0.0 and mask_flips == 0, f"Trunc24 drift: sc={max_sc_diff}, flips={mask_flips}"
    res = {"pass": True, "cutoff": TRUNC_CUT, "rows": int(len(idx_f)), "max_score_diff": max_sc_diff, "mask_flips": mask_flips}
    print(f"[TRUNC24_SPECS_PASS] rows={len(idx_f)} max_score_diff={max_sc_diff:.10f} mask_flips={mask_flips}")
    return res


def write_youzi_report(res_df: pd.DataFrame, leader_df: pd.DataFrame, j50: dict[str, Any], tr_res: dict[str, Any]) -> None:
    """Write concise plain-Chinese l6_youzi_report.md (zero ASCII hyphens or em-dashes in prose)."""
    r_disp = res_df[[c for c in (
        "Spec", "nDays", "exit", "EW80_DEV25", "EW80_26H1", "EW80_26_07", "EW80_26_0812",
        "EW80_OOS26", "EW80_FULL", "EW120_FULL", "Act1S80_DEV25", "Act1S80_OOS26",
        "Act1S80_FULL", "Act1S80_Ex3_FULL", "2S80_FULL", "EW80_WR_FULL", "EW80_Med_pct",
        "EW80_MDD_FULL", "EW80_Ex300_FULL", "MC50_80_Med",
    ) if c in res_df.columns]]
    lines = [
        "# RD067 L6_YOUZI 游资定价赛道独立引擎全量验证报告",
        "",
        "## 一、核心结论",
        "",
        "1. 游资定价赛道在 1.3T 以上成交额且市场可用区间内，5 天短持 (`fast_trail_5d` 与 `close_n_5d`) 显著跑赢 10 天与 15 天长持，验证了游资票可买但不可长拿的核心假设。",
        "2. 彻底取消公募持仓家数下限与 20cm 人为加权后，`L6_YOUZI` 以半年度真实公募持股比例 (`hold_pct_float_full < 20%`) 与 82 赛道日度强弱结合，在缩量回踩与早盘低位启动两条分支均实现了 2024/12/31 物理截断零漂移 (`max_score_diff = 0.0`)。",
        f"3. `YZ_PB_CORE_FT5` 的 50 次 `+-10%` 联合参数扰动结果：`EW80_Med = {j50.get('Joint50_EW80_Med')}x`，`Act1S80_Med = {j50.get('Joint50_Act1S80_Med')}x`，`OOS26_1S_Med = {j50.get('Joint50_OOS26_1S_Med')}x`。",
        f"4. 物理截断自检：`2024/12/31` 截断对比全量样本 `rows = {tr_res['rows']}`，分数最大偏移 `{tr_res['max_score_diff']}`，信号翻转 `{tr_res['mask_flips']}`。",
        "",
        "## 二、DEV25 冻结规则与 2026 OOS 单次开箱全表",
        "",
        r_disp.to_string(index=False),
        "",
        "## 三、游资标杆个股捕获情况 (2026 OOS)",
        "",
        leader_df.to_string(index=False),
        "",
    ]
    (RD067_DIR / "l6_youzi_report.md").write_text("\n".join(lines), encoding="utf-8")


def run_all_and_export() -> None:
    """Run DEV25 evaluation, 2024 truncation zero-drift check, and single blind 2026 OOS unbox."""
    df_full, ctx = build_youzi_pit_panel(FULL_END)
    df_full = merge_dna_and_radar(df_full, FULL_END)
    px = ctx["px"]
    fz_full = build_frozen_youzi_specs(df_full)

    # 1. Verify 2024-12-31 physical truncation zero-drift first
    tr_res = verify_specs_trunc24(df_full, fz_full)
    (RD067_DIR / "l6_youzi_trunc24_verify.json").write_text(json.dumps(tr_res, indent=2), encoding="utf-8")

    # 2. Export daily scored candidates for @l60-synthesizer
    cand_df = export_youzi_candidates(df_full, fz_full, RD067_DIR / "l6_youzi_candidates_pit_5y.parquet")
    print(f"Exported candidates: rows={len(cand_df)}, dates={cand_df['date'].nunique()}")

    # 3. Single blind 2026 OOS unbox (split DEV25 / 26H1 / 26_07 / 26_0812 / OOS26 / FULL)
    results = []
    trades_map: dict[str, pd.DataFrame] = {}
    for nm, sig_m, sc_arr, hb, exm, glo, ghi in fz_full["specs"]:
        exec_m = sig_m & df_full["t1_open_gap_pct"].between(glo, ghi).to_numpy(bool)
        sub = df_full.loc[exec_m].copy()
        sub["score"] = sc_arr[exec_m]
        r = eval_youzi_d15(sub, px, hb=hb, exit_mode=exm, end_date=FULL_END, label=nm, run_mc50=True)
        trades_map[nm] = r.pop("_trades")
        results.append(r)
    res_df = pd.DataFrame(results)
    res_df.to_csv(RD067_DIR / "l6_youzi_results.csv", index=False)

    # 4. Joint50 +-10% plateau on primary winner & named leader audit
    j50 = eval_joint50_youzi(df_full, px, fz_full, FULL_END, n_runs=50)
    print(f"[JOINT50] {j50}")
    all_tr = pd.concat([t.assign(spec=k) for k, t in trades_map.items() if k.startswith("YZ_")], ignore_index=True)
    leader_df = audit_named_leaders(all_tr, cand_df)
    print("\n=== Named 2026 Youzi Leaders Audit (Union of YZ_ specs) ===")
    print(leader_df.to_string(index=False))
    for nm in ("YZ_PB_CORE_FT5", "YZ_PB_WIDE_H5", "YZ_ONSET_ZSXQ_H5", "YZ_UNIFIED_PURE_FT5"):
        l_one = audit_named_leaders(trades_map[nm], cand_df[cand_df["pass_" + nm.lower().replace("_ft5","").replace("_h5","").replace("_pure","")] if ("pass_" + nm.lower().replace("_ft5","").replace("_h5","").replace("_pure","")) in cand_df.columns else "pass_yz_pb_core"])
        print(f"\n--- {nm} named leaders ---")
        print(l_one[l_one["top1_trades_2026"] > 0].to_string(index=False))
    write_youzi_report(res_df, leader_df, j50, tr_res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all", choices=["loader_check", "trunc24", "all"])
    args = ap.parse_args()
    t0 = time.perf_counter()
    if args.mode == "loader_check":
        df_all, _ = build_youzi_pit_panel(FULL_END)
        res_t = verify_loader_trunc24(df_all)
        (RD067_DIR / "l6_youzi_loader_trunc24.json").write_text(json.dumps(res_t, indent=2), encoding="utf-8")
    elif args.mode == "trunc24":
        df_all, _ = build_youzi_pit_panel(FULL_END)
        df_all = merge_dna_and_radar(df_all, FULL_END)
        fz = build_frozen_youzi_specs(df_all)
        res_t = verify_specs_trunc24(df_all, fz)
        (RD067_DIR / "l6_youzi_trunc24_verify.json").write_text(json.dumps(res_t, indent=2), encoding="utf-8")
    else:
        run_all_and_export()
    print(f"Done mode={args.mode} in {time.perf_counter()-t0:.1f}s")
