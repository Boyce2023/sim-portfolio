#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w0_mother_panel_audit.py — RD068 Wave 0 Mother Panel & PIT Universe Audit."""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import importlib.util
import json
import resource
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
L50_DIR = SIM / "backtests_astock2/l50_ground_up_20261209"
L51_DIR = SIM / "l51_factor_lab"
RD062_DIR = SIM / "backtests_astock2/rd062_mainline_master_l52_20261214"
RD064_DIR = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214"
RD067_DIR = SIM / "backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
OUT_DIR = SIM / "backtests_astock2/rd068_grand_marathon_and_parity_20261214"

for _p in (str(L50_DIR), str(L51_DIR), str(RD062_DIR), str(RD064_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
import stage1_experiments as exp_lib  # noqa: E402

TABLE2_FORBIDDEN_7 = (
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
)
FIN_FORBIDDEN_SUBS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq")


def _is_bj(val: Any) -> bool:
    s = str(val).strip().upper()
    return s.startswith(("4", "8", "92")) or s.endswith(".BJ")


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def audit_table_metadata(rel_path: str, date_col: str | None, key_col: str | None) -> dict[str, Any]:
    p = ROOT / rel_path
    if not p.exists():
        return {"path": rel_path, "exists": False}
    pf = pq.ParquetFile(p)
    cols = pf.schema_arrow.names
    read_cols = [c for c in (date_col, key_col) if c and c in cols]
    df = pd.read_parquet(p, columns=read_cols) if read_cols else pd.DataFrame()
    rec: dict[str, Any] = {"path": rel_path, "exists": True, "rows": int(pf.metadata.num_rows), "n_cols": len(cols)}
    if date_col and date_col in df.columns:
        ds = df[date_col].dropna().astype(str).str[:10]
        rec["date_min"] = str(ds.min()) if len(ds) else ""
        rec["date_max"] = str(ds.max()) if len(ds) else ""
        rec["n_dates"] = int(ds.nunique())
    if key_col and key_col in df.columns:
        ks = df[key_col].dropna().astype(str)
        rec["n_keys"] = int(ks.nunique())
        rec["bj_rows"] = int(ks.map(_is_bj).sum()) if key_col in ("ticker", "code", "code6", "stock_code") else 0
    return rec


def audit_mother_and_delisted(df_m: pd.DataFrame, df_s: pd.DataFrame, px: dict[str, Any]) -> dict[str, Any]:
    m_cols = list(df_m.columns)
    s_cols = list(df_s.columns)
    df_all = pd.concat([df_m, df_s], ignore_index=True)
    bj_cnt = int(df_all["code6"].astype(str).map(_is_bj).sum())
    t2_leak = [c for c in m_cols if c in TABLE2_FORBIDDEN_7]
    fin_leak = [c for c in m_cols if any(sub in c.lower() for sub in FIN_FORBIDDEN_SUBS)]

    mr_cols = pq.ParquetFile(DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet").schema_arrow.names
    mr_t2_present = [c for c in TABLE2_FORBIDDEN_7 if c in mr_cols]

    dl = pd.read_parquet(DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet", columns=["date", "ticker"])
    dl["ds"] = pd.to_datetime(dl["date"]).dt.strftime("%Y-%m-%d")
    dl = dl[(dl["ds"] >= "2021-01-04") & (dl["ds"] <= "2026-12-08") & (~dl["ticker"].astype(str).map(_is_bj))]
    dl_c6 = set(dl["ticker"].astype(str).str[:6].str.zfill(6).unique())
    px_c6 = set(str(c).zfill(6) for c in px["codes"])
    mp_c6 = set(df_all["code6"].astype(str).str.zfill(6).unique())

    ad = pd.read_parquet(DATA_DIR / "cn_hk_price_db/a_daily.parquet", columns=["date", "ticker"])
    ad["ds"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ad_recent = sorted(ad.loc[ad["ds"] >= "2026-12-08", "ds"].unique().tolist())

    return {
        "master_rows": int(len(df_m)),
        "master_dates": int(df_m["date"].nunique()),
        "master_range": [str(df_m["date"].min()), str(df_m["date"].max())],
        "sanity_rows": int(len(df_s)),
        "sanity_dates": int(df_s["date"].nunique()),
        "sanity_range": [str(df_s["date"].min()), str(df_s["date"].max())],
        "combined_rows": int(len(df_all)),
        "combined_dates": int(df_all["date"].nunique()),
        "schema_identical": bool(m_cols == s_cols),
        "n_cols": len(m_cols),
        "bj_count": bj_cnt,
        "table2_fwd_leak_in_mother": t2_leak,
        "table2_fwd_cols_in_raw_mainline_reflexivity": mr_t2_present,
        "fin_val_leak_in_mother": fin_leak,
        "delisted_2021_2026_codes_nonbj": len(dl_c6),
        "delisted_in_l50_px": len(dl_c6 & px_c6),
        "delisted_in_mother_panel": len(dl_c6 & mp_c6),
        "a_daily_dates_from_2026_12_08": ad_recent,
    }


def compute_l53_bundle(df: pd.DataFrame, px: dict[str, Any], cutoff: str) -> dict[str, Any]:
    w04 = _load_mod("w04_audit", RD064_DIR / "04_wave_elo_strategy_backtest.py")
    df_c = df[df["date"].astype(str).str[:10] <= cutoff].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    b52 = exp_lib.build_exact_l52_base(df_c, px, cutoff)
    mr = pd.read_parquet(
        DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet",
        columns=["trade_date", "mkt_amt_yi"],
        filters=[("trade_date", "<=", cutoff)],
    ).drop_duplicates("trade_date")
    amt_map = dict(zip(mr["trade_date"].astype(str).str[:10], pd.to_numeric(mr["mkt_amt_yi"], errors="coerce")))
    elo_d, awh_d, _ = w04.load_pit_upstream(cutoff)
    ta_d = w04.build_track_a_features(df_c, elo_d, awh_d, amt_map)
    veto_d = (ta_d["mkt"] >= 13000.0) & (ta_d["miss_s"] >= 2.0)
    sc53 = exp_lib.apply_l52_variant(df_c, b52, veto_mask=veto_d, branch_target="NONPOL", mode="non_bumping")

    mm = pd.read_parquet(
        DATA_DIR / "mainline_master/all_a_mainline_pit_5y.parquet",
        columns=["as_of_date", "code6", "stock_ml_rank", "l1_id", "l2_id", "core_tier"],
        filters=[("as_of_date", "<=", cutoff)],
    )
    mm = mm[(mm["as_of_date"].astype(str).str[:10] <= cutoff) & (mm["stock_ml_rank"] == 1)].drop_duplicates(["as_of_date", "code6"])
    mm["asof_ns"] = pd.to_datetime(mm["as_of_date"]).astype("int64")
    mm = mm.sort_values(["asof_ns", "code6"])
    dk = pd.DataFrame({
        "_i": np.arange(len(df_c), dtype=np.int32),
        "dt_ns": pd.to_datetime(df_c["date"]).astype("int64"),
        "code6": df_c["code6"].astype(str).str.zfill(6),
    }).sort_values(["dt_ns", "code6"])
    al = pd.merge_asof(dk, mm[["asof_ns", "code6", "l1_id", "l2_id", "core_tier"]], left_on="dt_ns", right_on="asof_ns", by="code6", direction="backward").sort_values("_i").reset_index(drop=True)
    is_pol = b52["br"] == "POL"
    is_t4 = al["core_tier"].fillna("NONE").astype(str).to_numpy() == "T4_边缘观察"
    sc_hyb = np.where(is_pol & (sc53 >= 95.0), np.maximum(sc53 + np.where(is_t4, -10.0, 0.0), 95.01), sc53)
    return {
        "df": df_c, "b52": b52, "ta_d": ta_d, "veto_d": veto_d,
        "sc52": b52["sc_l52"], "sc53": sc53, "sc53_pol_hyb": sc_hyb,
        "core_tier": al["core_tier"].fillna("NONE").astype(str).to_numpy(),
        "is_t4": is_t4,
    }


def compute_5m_coverage(df: pd.DataFrame, sc53_h: np.ndarray, br: np.ndarray, px: dict[str, Any]) -> dict[str, Any]:
    m5 = pd.read_parquet(DATA_DIR / "all_strategies_5m_complete_pit.parquet", columns=["date", "c6"]).drop_duplicates()
    m5["date"] = m5["date"].astype(str).str[:10]
    m5["c6"] = m5["c6"].astype(str).str.zfill(6)
    pair_set = set(zip(m5["date"], m5["c6"]))

    dates_px = px["dates"]
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    ent_ti = np.minimum(sig_ti + 1, len(dates_px) - 1)
    sig_d = df["date"].astype(str).str[:10].to_numpy()
    ent_d = np.array([str(dates_px[i]) for i in ent_ti], dtype=object)
    c6 = df["code6"].astype(str).str.zfill(6).to_numpy()
    years = np.array([d[:4] for d in sig_d], dtype=object)
    is_pass = sc53_h >= 95.0
    buy_ok = is_pass & (df["buyable_t1o"].to_numpy() == 1) & df["t1_open_gap_pct"].between(-2.0, 4.5).to_numpy()

    # Daily Top-1 among buy_ok
    top1_idx: set[int] = set()
    if buy_ok.any():
        tmp = pd.DataFrame({
            "idx": np.flatnonzero(buy_ok),
            "d": sig_d[buy_ok],
            "tr": np.where(br[buy_ok] == "POL", 3, 1),
            "sc": sc53_h[buy_ok],
            "c6": c6[buy_ok],
        }).sort_values(["d", "tr", "sc", "c6"], ascending=[True, False, False, True])
        top1_idx = set(tmp.drop_duplicates("d")["idx"].tolist())

    has_sig_5m = np.array([(d, c) in pair_set for d, c in zip(sig_d, c6)], dtype=bool)
    has_ent_5m = np.array([(d, c) in pair_set for d, c in zip(ent_d, c6)], dtype=bool)

    by_year: list[dict[str, Any]] = []
    for yr in sorted(set(years)):
        ym = years == yr
        pm = ym & is_pass
        bm = ym & buy_ok
        tm = ym & np.array([i in top1_idx for i in range(len(df))], dtype=bool)
        by_year.append({
            "year": yr,
            "all_rows": int(ym.sum()),
            "l53_pass_n": int(pm.sum()),
            "l53_pass_sig_5m_n": int((pm & has_sig_5m).sum()),
            "l53_pass_sig_5m_pct": round(float((pm & has_sig_5m).sum() / max(int(pm.sum()), 1) * 100.0), 2),
            "l53_pass_ent_5m_n": int((pm & has_ent_5m).sum()),
            "l53_pass_ent_5m_pct": round(float((pm & has_ent_5m).sum() / max(int(pm.sum()), 1) * 100.0), 2),
            "l53_buyable_n": int(bm.sum()),
            "l53_buyable_ent_5m_pct": round(float((bm & has_ent_5m).sum() / max(int(bm.sum()), 1) * 100.0), 2),
            "l53_top1_n": int(tm.sum()),
            "l53_top1_ent_5m_n": int((tm & has_ent_5m).sum()),
            "l53_top1_ent_5m_pct": round(float((tm & has_ent_5m).sum() / max(int(tm.sum()), 1) * 100.0), 2),
        })
    return {
        "total_5m_pairs": len(pair_set),
        "total_l53_pass": int(is_pass.sum()),
        "total_l53_pass_ent_5m_pct": round(float((is_pass & has_ent_5m).sum() / max(int(is_pass.sum()), 1) * 100.0), 2),
        "total_l53_top1": len(top1_idx),
        "total_l53_top1_ent_5m_pct": round(float(sum(1 for i in top1_idx if has_ent_5m[i]) / max(len(top1_idx), 1) * 100.0), 2),
        "by_year": by_year,
    }


def compute_l53_trigger_rates(df: pd.DataFrame, bun53: dict[str, Any]) -> dict[str, Any]:
    b52 = bun53["b52"]
    bun = b52["bun"]
    br = b52["br"]
    sc48 = df["sc_l48"].to_numpy(np.float64)
    sc52 = bun53["sc52"]
    sc53 = bun53["sc53"]
    sc_h = bun53["sc53_pol_hyb"]
    n = len(df)
    dates = df["date"].astype(str).to_numpy()
    zsxq_win = dates >= "2025-05-15"

    def _rec(mask: np.ndarray, denom: int | None = None) -> dict[str, Any]:
        cnt = int(np.asarray(mask, dtype=bool).sum())
        den = n if denom is None else max(int(denom), 1)
        return {"count": cnt, "denom": den, "pct": round(cnt / den * 100.0, 4)}

    is_pol = br == "POL"
    is_us = br == "US"
    is_sg = br == "SG"
    is_pb = br == "PB"
    is_rot = br == "ROT"
    n_pass53 = int((sc_h >= 95.0).sum())
    n_pass48 = int((sc48 >= 95.0).sum())

    # Sub-terms on sc48 >= 95 (or pre-L48/L50)
    z_gap = df["zsxq_gap"].to_numpy(np.float64)
    z_c30 = df["zsxq_cnt30"].to_numpy(np.float64)
    b_cnt = df["brok_cnt_90d"].to_numpy(np.float64)
    b_gap = df["brok_gap"].to_numpy(np.float64)
    b_orgs = df["brok_orgs_90d"].to_numpy(np.float64)
    fc_full = df["fund_full_cnt"].to_numpy(np.float64)
    pm_nh = df["pm_nh"].to_numpy(np.float64)
    hn_v = df["hn_clean"].to_numpy(np.float64)
    lhb_i60 = df["lhb_inst_cnt60"].to_numpy(np.float64)
    abps = df["abps"].to_numpy(np.float64)
    amt_yi = df["amt_yi"].to_numpy(np.float64)
    dma20 = df["dist_ma20"].to_numpy(np.float64)
    m_pass_pre = b52["sc_pre_npol"] >= 95.0

    return {
        "n_universe_rows": n,
        "n_l48_pass": n_pass48,
        "n_l52_pass": int((sc52 >= 95.0).sum()),
        "n_l53_pass": n_pass53,
        "branch_pass_l53": {
            "POL": _rec((sc_h >= 95.0) & is_pol, n_pass53),
            "US": _rec((sc_h >= 95.0) & is_us, n_pass53),
            "SG": _rec((sc_h >= 95.0) & is_sg, n_pass53),
            "PB": _rec((sc_h >= 95.0) & is_pb, n_pass53),
            "ROT_disabled": _rec(is_rot),
        },
        "gates_and_mods": {
            "rot_excluded": _rec(is_rot),
            "l48_zsxq_silence": _rec(zsxq_win & ((z_gap > 14.0) | (z_c30 < 3.0)) & (sc48 >= 95.0), n_pass48),
            "l48_brok0_pol": _rec(is_pol & (b_cnt == 0.0) & (sc48 >= 95.0), max(int((is_pol & (sc48 >= 95.0)).sum()), 1)),
            "l48_brok_warm_nonpol": _rec((~is_pol) & (~is_rot) & ((b_gap <= 30.0) | (b_orgs >= 2.0)) & (sc48 >= 95.0), n_pass48),
            "l48_lhb_inst60_pb": _rec(is_pb & (lhb_i60 >= 1.0) & (sc48 >= 95.0), max(int((is_pb & (sc48 >= 95.0)).sum()), 1)),
            "l48_crowd350_pen": _rec((~is_pb) & (pm_nh == 0.0) & (fc_full > 350.0) & (sc48 >= 95.0), n_pass48),
            "l48_pm_nh_bonus": _rec((~is_pol) & (~is_rot) & (pm_nh >= 1.0) & (sc48 >= 95.0), n_pass48),
            "l48_pb_hn10_veto": _rec(is_pb & np.isfinite(hn_v) & (hn_v >= 10.0)),
            "l50_pol_strict_kick": _rec(is_pol & (abps < 3.5) & (((b_cnt == 0.0) & (fc_full < 30.0)) | (zsxq_win & ((z_gap > 14.0) | (z_c30 < 3.0)))) & (sc48 >= 95.0), n_pass48),
            "l50_pol_gt180_pen": _rec(is_pol & (amt_yi > 180.0) & m_pass_pre, max(int((is_pol & m_pass_pre).sum()), 1)),
            "l50_us_sv30_bon": _rec(is_us & ((bun["sv_org_30d"] >= 20) | (bun["sv_cnt_30d"] >= 2)) & (b52["sc_pre_npol"] >= 88.0), max(int((is_us & (b52["sc_pre_npol"] >= 88.0)).sum()), 1)),
            "l50_pol_bt60_bon": _rec(is_pol & (bun["bt_inst_rfm_pct_60d"] > 0.5) & m_pass_pre, max(int((is_pol & m_pass_pre).sum()), 1)),
            "l50_zsxq_hot25_bon": _rec(zsxq_win & (z_c30 > 25.0) & m_pass_pre, max(int(m_pass_pre.sum()), 1)),
            "l50_pol_n_ge_2_veto": _rec(is_pol & (b52["sc_pre_npol"] >= 95.0) & (sc52 < 95.0)),
            "l51_nonpol_vol1d_veto": _rec(b52["c6_mask"] & (b52["sc_pre_npol"] >= 95.0)),
            "l52_pb_dma20_band_hit": _rec(is_pb & (dma20 >= -0.03) & (dma20 <= 0.08) & (sc_h >= 95.0), max(int((is_pb & (sc_h >= 95.0)).sum()), 1)),
            "l53_nonpol_miss2_veto": _rec((sc52 >= 95.0) & (sc53 < 95.0)),
            "l53_pol_t4_pen10": _rec(is_pol & (sc53 >= 95.0) & bun53["is_t4"], max(int((is_pol & (sc53 >= 95.0)).sum()), 1)),
        },
        "universe_feature_stats": {
            "is_20cm": _rec(df["is_20cm"].to_numpy() >= 1),
            "w2c_lag_pos": _rec((~is_pol) & (sc_h >= 95.0), n_pass53),
            "w4a_b2_bad": _rec((df["b2_bad"].to_numpy() == 1) & (sc_h >= 95.0), n_pass53),
            "lasa_gt14": _rec((df["lhb_lasa_1d"].to_numpy() > 14.0) & (sc_h >= 95.0), n_pass53),
            "climax_mine": _rec((df["climax_mine"].to_numpy() >= 1) & (sc_h >= 95.0), n_pass53),
            "t2_any_brk": _rec((df["t2_any_brk"].to_numpy() >= 1) & (sc_h >= 95.0), n_pass53),
            "pol_crack_gt0": _rec((df["pol_crack_5d"].to_numpy() > 0) & is_pol & (sc_h >= 95.0), n_pass53),
            "inst1_gt0": _rec((df["lhb_inst_1d"].to_numpy() > 0) & (sc_h >= 95.0), n_pass53),
            "inst10_gt0": _rec((df["lhb_inst_10d"].to_numpy() > 0) & (sc_h >= 95.0), n_pass53),
            "is_overseas": _rec(df["is_overseas"].to_numpy() >= 1),
        },
    }


def hydrate_sanity_l48(df_s: pd.DataFrame, px: dict[str, Any], cutoff: str) -> pd.DataFrame:
    df_out = df_s.copy()
    m3 = s4a.build_m3_resid_pit(px, cutoff)
    rec = s4a.compute_l48_exact_and_wide_pol(df_out, m3)
    df_out["sc_l48"] = rec["sc_l48_recon_clamped"]
    df_out["br_l48"] = rec["br_recon"]
    df_out["tr_l48"] = rec["tr_recon"]
    df_out["hd_l48"] = rec["hd_recon"]
    df_out["tie_l48"] = rec["tie_recon"]
    return df_out


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cutoff_full = "2026-12-08"
    trunc_cut = "2024-12-31"

    df_m = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    df_s = pd.read_parquet(L50_DIR / "l50_sanity_20261208.parquet")
    px = ref._get_px(cutoff_full)

    mother_audit = audit_mother_and_delisted(df_m, df_s, px)
    df_s_hyd = hydrate_sanity_l48(df_s, px, cutoff_full)
    df_all = pd.concat([df_m, df_s_hyd], ignore_index=True).sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    del df_s_hyd
    gc.collect()

    # Full L5.3 compute up to 2026-12-08 & 2024-12-31 truncation parity check
    bun_full = compute_l53_bundle(df_all, px, cutoff_full)
    bun_trunc = compute_l53_bundle(df_all, px, trunc_cut)
    m24 = bun_full["df"]["date"].astype(str).str[:10].to_numpy() <= trunc_cut

    def _max_diff(a: np.ndarray, b: np.ndarray) -> float:
        va = np.where(a > -1e8, a, 0.0)
        vb = np.where(b > -1e8, b, 0.0)
        return float(np.max(np.abs(va - vb)))

    d_sc52 = _max_diff(bun_full["sc52"][m24], bun_trunc["sc52"])
    d_sc53 = _max_diff(bun_full["sc53"][m24], bun_trunc["sc53"])
    d_sc53h = _max_diff(bun_full["sc53_pol_hyb"][m24], bun_trunc["sc53_pol_hyb"])
    d_elo = float(np.max(np.abs(bun_full["ta_d"]["miss_s"][m24] - bun_trunc["ta_d"]["miss_s"])))
    br_eq = bool(np.array_equal(bun_full["b52"]["br"][m24], bun_trunc["b52"]["br"]))
    trunc_audit = {
        "cutoff": trunc_cut,
        "rows_2024": int(m24.sum()),
        "max_diff_sc52": d_sc52,
        "max_diff_sc53": d_sc53,
        "max_diff_sc53_pol_hyb": d_sc53h,
        "max_diff_wave_elo_miss": d_elo,
        "branch_exact_match": br_eq,
        "pass": bool(max(d_sc52, d_sc53, d_sc53h, d_elo) == 0.0 and br_eq),
    }
    assert trunc_audit["pass"], f"TRUNCATION DRIFT DETECTED: {trunc_audit}"

    cov_5m = compute_5m_coverage(bun_full["df"], bun_full["sc53_pol_hyb"], bun_full["b52"]["br"], px)
    trig_stats = compute_l53_trigger_rates(bun_full["df"], bun_full)

    upstream_specs = [
        ("a_daily", "sim-portfolio/data/cn_hk_price_db/a_daily.parquet", "date", "ticker"),
        ("a_delisted_daily", "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet", "date", "ticker"),
        ("all_strategies_5m_complete_pit", "sim-portfolio/data/all_strategies_5m_complete_pit.parquet", "date", "c6"),
        ("stock_wave_elo_pit_5y", "sim-portfolio/data/mainline_master/stock_wave_elo_pit_5y.parquet", "as_of_date", "code6"),
        ("all_a_mainline_pit_5y", "sim-portfolio/data/mainline_master/all_a_mainline_pit_5y.parquet", "as_of_date", "code6"),
        ("stock_flow_chip_pit", "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet", "date", "code6"),
        ("mainline_reflexivity_pit", "sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet", "trade_date", "theme_id"),
        ("a_fund_holdings_pit_2015_2026", "sim-portfolio/data/a_fund_holdings_pit_2015_2026.parquet", "pit_avail_date", "code"),
        ("zsxq_stock_pit_features", "sim-portfolio/data/feature_store/zsxq_stock_pit_features.parquet", "trade_date", "code6"),
        ("zsxq_pit_theme_overlay", "sim-portfolio/data/feature_store/zsxq_pit_theme_overlay.parquet", "as_of_date", "code6"),
        ("holder_num_pit_2021_2026", "sim-portfolio/data/attention_pit/holder_num_pit_2021_2026.parquet", "pit_avail_date", "code6"),
        ("inst_survey_pit_2021_2026", "sim-portfolio/data/attention_pit/inst_survey_pit_2021_2026.parquet", "pit_avail_date", "code6"),
        ("block_trade_pit_2021_2026", "sim-portfolio/data/attention_pit/block_trade_pit_2021_2026.parquet", "pit_avail_date", "code6"),
        ("a_broker_reports_5y_pit", "sim-portfolio/data/a_broker_reports_5y_pit.parquet", "publish_date", "code"),
        ("top50_pm_quarterly_consensus", "sim-portfolio/data/v3_deps/top50_pm_quarterly_consensus_2016_2026.parquet", "pit_avail_date", "stock_code"),
        ("rd064_anti_whitehorse", "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214/anti_whitehorse_score_pit_5y.parquet", "date", "code6"),
        ("rd064_daily_l2_ignition", "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214/daily_l2_ignition_5y_pit.parquet", "date", "l2_id"),
        ("rd067_track_buyer_dna", "sim-portfolio/backtests_astock2/rd067_l60_ground_up_rebuild_20261214/track_buyer_dna_pit_5y.parquet", "as_of_date", "l2_id"),
        ("rd067_market_style_radar", "sim-portfolio/backtests_astock2/rd067_l60_ground_up_rebuild_20261214/market_style_radar_pit_5y.parquet", "date", None),
    ]
    upstream_tables = {nm: audit_table_metadata(rp, dc, kc) for nm, rp, dc, kc in upstream_specs}

    # Recent dates 2026-12-09..2026-12-14 incremental readiness
    recent_4d_dates = [d for d in mother_audit["a_daily_dates_from_2026_12_08"] if d > "2026-12-08"]
    windows = {
        "IS": ["2021-01-04", "2024-12-31"],
        "VAL": ["2025-01-01", "2025-12-31"],
        "DEV25": ["2021-01-04", "2025-12-31"],
        "OOS26": ["2026-01-01", "2026-12-08"],
        "26H2_exJul": ["2026-08-01", "2026-12-08"],
        "FULL": ["2021-01-04", "2026-12-08"],
        "RECENT_LIVE_4D": {
            "dates": recent_4d_dates,
            "can_extend_backtest_safely": "2026-12-09..2026-12-11 have full PIT wave_elo/mainline_pit/5m_complete and T+1 open; 2026-12-14 has no T+1 open yet (today EOD) and wave_elo/5m_complete lag at 2026-12-11, so keep 2026-12-09..2026-12-14 as live forward-verification slice while locking Wave 1-5 FULL to 2021-01-04..2026-12-08.",
        },
    }

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)
    meta = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb,
        "mother_panel_audit": mother_audit,
        "truncation_2024_audit": trunc_audit,
        "five_m_coverage_l53": cov_5m,
        "l53_trigger_rates": trig_stats,
        "upstream_tables": upstream_tables,
        "wave_windows": windows,
    }
    (OUT_DIR / "w0_mother_panel_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[W0 AUDIT DONE] elapsed={meta['elapsed_sec']}s rss={rss_mb}MB trunc_pass={trunc_audit['pass']} l53_pass={trig_stats['n_l53_pass']}")


if __name__ == "__main__":
    main()
