#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v5_s3_engine.py
InstBeta V5 Strategy 3 (Single-Slot 100% Full-Position Sniper · No Tight Mechanical Stop-Loss).

Core principles:
  1. Single-slot 100% conviction (`max_slots = 1`, `alloc_frac = 1.0`, zero dual-rail dilution).
  2. Zero tight mechanical price stop-loss (`-10%/-12%/-15%` early stop completely removed).
  3. Pure buy-side exits:
     - Fundamental falsification (GM crack, inventory scissors > +20pp, preannounce decel, live hygiene KS).
     - Institutional & retail crowding / euphoria top exit (PM >= 11 net reduce, Xueqiu/Guba/IndRep P95).
     - Profit-unlocked trailing guard (activated ONLY after `peak_gain >= unlock_gain`, e.g. +35%/+50%):
       trailing drawdown from peak OR heavy-vol break MA30 OR close < MA60.
  4. Strictly causal (`T` signal -> `T+1` open, `cutoff_date` safe), ZERO `akshare`/`yfinance`, `?mode=ro`, RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from dataclasses import dataclass
import gc
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass
sys.dont_write_bytecode = True
assert "akshare" not in sys.modules and "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
REFINERY = ROOT / "sim-portfolio/backtests_astock/inst_beta_v4_refinery"
S3_ROOT = REFINERY / "s3_maintrend_leader"
W1_DIR = S3_ROOT / "w1_s3_base_and_gatekeeper"
W567A_DIR = S3_ROOT / "w567a_entry_exit_macro_grid"
SEAL_DIR = S3_ROOT / "s3_v4_final_seal"
W2A_DIR = S3_ROOT / "_cache/w2a_top60_factors"
W2B_DIR = S3_ROOT / "_cache/w2b_top60_factors"
NL_DIR = REFINERY / "nonlinear_u_shape_mine/nonlinear_bell_factors_pit"
SHARED_AUDIT_DIR = REFINERY / "shared_audit_engine"
V5_DIR = REFINERY / "v5_single_slot_sniper/s3_single_slot"

for p_ins in (str(W1_DIR), str(W567A_DIR), str(SEAL_DIR), str(SHARED_AUDIT_DIR)):
    if p_ins not in sys.path:
        sys.path.insert(0, p_ins)

from s3_pit_hygiene import assert_no_forbidden_imports, assert_rss_budget  # noqa: E402
from s3_exit_engine_v4 import S3PanelStore, _find_next_bar  # noqa: E402
import w567a_core as wc  # noqa: E402
import pit_kill_switch_v4 as ks4  # noqa: E402

assert_no_forbidden_imports()

KS_HYGIENE_4 = frozenset({"KS_00_IS_ST_PIT", "KS_00_AUDIT_NON_STD", "KS_00_PREANN_NR_TEXT", "KS_11"})

# Slim panel columns for V5 Store (only 2 cols over V4 SIM_PANEL_COLS -> keeps RSS ~1.25 GB)
V5_PANEL_COLS = list(dict.fromkeys(list(wc.SIM_PANEL_COLS) + ["adj_high", "isST"]))

# Curated 100% LEGAL_NEUTRAL 10y_full steel factors for Step 1.5 Big-Knife Ablation
CANDIDATE_STEEL_NPY: list[tuple[str, Path, int]] = [
    ("sf_a5_dist_ath",         W2A_DIR / "a5_dist_ath.npy", 1),
    ("sf_a5_fresh_brk",        W2A_DIR / "a5_fresh_breakout_no_chase.npy", 1),
    ("sf_a5_lowvol_up",        W2A_DIR / "a5_low_vol_uptrend_qual.npy", 1),
    ("sf_a5_shrink_pb",        W2A_DIR / "a5_shrink_vol_pullback.npy", 1),
    ("sf_a1_tri_inflect",      W2A_DIR / "a1_w8_tri_inflection_cont.npy", 1),
    ("sf_a1_pre_health",       W2A_DIR / "a1_pre_anti_decel_health.npy", 1),
    ("sf_a1_cl_qoq",           W2A_DIR / "a1_cl_qoq.npy", 1),
    ("sf_a3_crack_shield",     W2A_DIR / "a3_shield_cont_crack_deduction.npy", 1),
    ("sf_a3_pm_anti_crowd",    W2A_DIR / "a3_pm_anti_crowd_decay.npy", 1),
    ("sf_a3_nw44_wave2",       W2A_DIR / "a3_nw44_wave2_cont_soft.npy", 1),
    ("sf_a3_fh_semi",          W2A_DIR / "a3_fh_semi_hpf.npy", 1),
    ("sf_a4_sfcf16",           W2A_DIR / "a4_sfcf16_cashcow_composite.npy", 1),
    ("sf_a4_sfcf33",           W2A_DIR / "a4_sfcf33_low_pe_fcf_dual.npy", 1),
    ("sf_a4_sfcf40",           W2A_DIR / "a4_sfcf40_all_weather_ballast.npy", 1),
    ("sf_a4_lowvol_fcf",       W2A_DIR / "a4_low_vol_fcf_ev.npy", 1),
    ("sf_a4_ebit_ev",          W2A_DIR / "a4_ebit_proxy_to_ev.npy", 1),
    ("sf_a6_ev_gp_ord",        W2A_DIR / "a6_ev_gp_order_adj.npy", 1),
    ("sf_a6_g2_ps_sp",         W2A_DIR / "a6_g2_minus_ps_spread.npy", 1),
    ("sf_a7_gm_peg1",          W2A_DIR / "a7_a1a6_gm_turn_x_peg1.npy", 1),
    ("sf_a7_pm_early_gp",      W2A_DIR / "a7_a1a3_pm_early_x_gp_yoy.npy", 1),
    ("sf_a7_anti_overheat",    W2A_DIR / "a7_a2_anti_overheat_x_all.npy", 1),
    ("sf_a2_vol60_sweet",      W2A_DIR / "a2_phys_vol60_25_45_sweet.npy", 1),
    ("sf_a2_fmv_sweet",        W2A_DIR / "a2_phys_fmv_200_1200_inst.npy", 1),
    ("sf_a2_dual_sweet",       W2A_DIR / "a2_phys_dual_sweet_anti_overheat.npy", 1),
    ("sf_b7_s70_quad",         W2B_DIR / "b7_s70_nl10y_x_is_quad_bell.npy", 1),
    ("sf_b7_s69_lowvol",       W2B_DIR / "b7_s69_nl10y_x_r90_lowvol.npy", 1),
    ("sf_b1_glb33_uscn",       W2B_DIR / "b1_glb_33_corr60_us_cn.npy", 1),
    ("sf_b1_glb54_scis",       W2B_DIR / "b1_glb_54_scis60_sweet_5_25_corr.npy", 1),
    ("sf_b5_m77_br_brk",       W2B_DIR / "b5_m77_br_on_x_brk120.npy", 1),
    ("sf_b6_s01_pm3_5",        W2B_DIR / "b6_s01_pm_cnt_3_5_sweet_bell.npy", 1),
    ("sf_b6_s33_lockup",       W2B_DIR / "b6_s33_lockup_trend_vs_crowd.npy", 1),
    ("sf_b6_s30_clean_adv",    W2B_DIR / "b6_s30_clean_advance_lockup.npy", 1),
    ("sf_nl01_vol120",         NL_DIR / "nl01_pb_raw_vol_120d_bell.npy", -1),
    ("sf_nl04_turn60",         NL_DIR / "nl04_pb_raw_turn_60d_szinv.npy", -1),
]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _cost_pair(bps: float) -> tuple[float, float]:
    bi = int(round(bps))
    if bi == 30:
        return 0.00125, 0.00175
    if bi == 50:
        return 0.00225, 0.00275
    if bi == 80:
        return 0.00375, 0.00425
    return (bps - 5.0) / 20000.0, (bps + 5.0) / 20000.0


def calc_leg_ret_v4(entry_px: float, exit_px: float, one_way_bps: float) -> float:
    if entry_px <= 0 or not np.isfinite(entry_px) or not np.isfinite(exit_px):
        return 0.0
    bc, sc = _cost_pair(one_way_bps)
    return float((exit_px * (1.0 - sc)) / (entry_px * (1.0 + bc)) - 1.0)


def _rank01_slice(vals: np.ndarray, direction: int = 1) -> np.ndarray:
    out = np.full(len(vals), 0.5, dtype=np.float32)
    fin = np.isfinite(vals)
    k = int(fin.sum())
    if k < 10:
        return out
    sub = vals[fin].astype(np.float64)
    if np.std(sub) <= 1e-10:
        return out
    rk = ((rankdata(sub, method="average") - 0.5) / float(k)).astype(np.float32)
    if direction < 0:
        rk = np.float32(1.0) - rk
    out[fin] = rk
    return out


def build_v5_signal_cache(
    out_parquet: Path,
    cutoff_date: str | None = None,
) -> dict:
    """
    Build strictly causal V5 signal + raw feature + steel factor panel on `is_s3_trend_pool`.
    Reuses exact V4 signal columns where applicable and verifies 100% causal truncation.
    """
    t0 = time.time()
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    panel_path = W1_DIR / "s3_base_panel_2016_2026_pit.parquet"
    need_cols = [
        "date", "ticker", "code6", "sw1_name", "sw2_name", "is_tmt",
        "is_liq_2yi", "is_non_st", "is_listed_60d", "is_s3_trend_pool", "has_trade",
        "is_bull_align_20_60_120", "is_bull_align_5_10_20_60", "is_new_high_250d",
        "dist_high_120d", "dist_high_250d", "dd_from_high_60d", "dd_from_high_120d",
        "ret_20d", "ret_60d", "ret_120d", "vol_20d", "vol_60d",
        "amt20_yi", "amt5_vs_amt20", "washout_dn_up_amt_ratio", "turn_20d", "float_mv_yi",
        "peTTM_pit", "pbMRQ_pit", "psTTM_pit", "peg_pit_g3",
        "rev_q_yoy", "dnp_q_yoy", "dnp_q_qoq", "deduct_np_ratio_q",
        "gm_q", "gm_q_qoq", "gm_q_yoy", "neg_inv_scissors", "inv_minus_rev_yoy",
        "cl_qoq", "cl_yoy", "ocf_to_ni_ttm", "preann_decel_pp", "preann_bad_exit_flag",
        "top50_pm_cnt", "top50_pm_cnt_qoq", "top50_pm_wt_chg_pp", "top50_pm_new_entry_cnt",
        "top50_pm_heavy_add_cnt", "top50_pm_prev4q_max_cnt", "is_fresh_face_pit",
        "fund_cnt", "fund_cnt_yoy", "hold_pct_float", "hold_pct_float_yoy",
        "w8_inv_crack_flag", "w8_gm_crack_flag", "w8_ocf_crack_flag", "w8_old_king_trap_flag",
    ]
    pf = pq.ParquetFile(panel_path)
    parts = []
    f64_cols_to_f32 = set()
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=need_cols).to_pandas()
        if cutoff_date:
            df = df[df["date"] <= cutoff_date]
        if df.empty:
            del df
            continue
        m_pool = (
            df["is_liq_2yi"].astype(bool)
            & df["is_non_st"].astype(bool)
            & df["is_listed_60d"].astype(bool)
            & df["has_trade"].astype(bool)
            & df["is_s3_trend_pool"].astype(bool)
        )
        if m_pool.any():
            sub_p = df.loc[m_pool].copy()
            for c in sub_p.select_dtypes(include=["float64"]).columns:
                sub_p[c] = sub_p[c].astype(np.float32)
            parts.append(sub_p)
        del df
    del pf
    pa.default_memory_pool().release_unused()
    gc.collect()

    sig = pd.concat(parts, ignore_index=True)
    del parts
    sig["date"] = sig["date"].astype(str)
    sig["ticker"] = sig["ticker"].astype(str)
    sig["code6"] = sig["code6"].astype(str).str.zfill(6)
    sig = sig.sort_values(["date", "ticker"]).reset_index(drop=True)
    gc.collect()

    # Attach exact V4 signal pillars WITHOUT giant pd.merge copy (strictly 1:1 aligned on date, ticker)
    v4_sig_path = SEAL_DIR / "_cache_s3_v4_signals.parquet"
    import s3_v4_seal_engine as v4e  # noqa: E402

    if cutoff_date is None and v4_sig_path.exists():
        v4s = pd.read_parquet(v4_sig_path).sort_values(["date", "ticker"]).reset_index(drop=True)
    else:
        import subprocess
        tmp_v4 = out_parquet.parent / f"_tmp_v4_sub_{cutoff_date or 'full'}.parquet"
        cmd_v4 = (
            "from pathlib import Path; import sys; sys.path.insert(0, " + repr(str(SEAL_DIR)) + "); "
            "import s3_v4_seal_engine as v4e; "
            f"v4e.build_s3_v4_signal_cache(Path({repr(str(tmp_v4))}), cutoff_date={repr(cutoff_date)})"
        )
        subprocess.run([sys.executable, "-c", cmd_v4], check=True)
        v4s = pd.read_parquet(tmp_v4).sort_values(["date", "ticker"]).reset_index(drop=True)
        if tmp_v4.exists():
            tmp_v4.unlink()

    assert len(sig) == len(v4s), f"Row mismatch sig={len(sig)} vs v4s={len(v4s)}"
    assert (sig["date"].to_numpy() == v4s["date"].to_numpy()).all()
    assert (sig["ticker"].to_numpy() == v4s["ticker"].to_numpy()).all()
    v4_cols = [c for c in v4s.columns if c not in ("date", "ticker", "sw1_name", "sw2_name", "is_bull_align_20_60_120", "amt20_yi")]
    for c in v4_cols:
        arr_v = v4s[c].to_numpy()
        sig[c] = arr_v.astype(np.float32) if arr_v.dtype == np.float64 else arr_v
    del v4s
    pa.default_memory_pool().release_unused()
    gc.collect()

    # Compute pure first-principles raw cross-sectional percentile ranks (strictly per date, inside bull_align)
    m_bull = sig["is_bull_align_20_60_120"].to_numpy(dtype=bool)
    n_sig = len(sig)
    sig_dates_arr = sig["date"].to_numpy(dtype=object)
    d_chg = np.flatnonzero(sig_dates_arr[1:] != sig_dates_arr[:-1]) + 1
    d_st = np.concatenate([[0], d_chg])
    d_ed = np.concatenate([d_chg, [n_sig]])

    def _rank_raw_col(col_name: str, direction: int = 1, bull_only: bool = True) -> np.ndarray:
        raw = sig[col_name].to_numpy(dtype=np.float32)
        out = np.full(n_sig, 0.5, dtype=np.float32)
        for a, b in zip(d_st, d_ed):
            sl_m = m_bull[a:b] if bull_only else np.ones(b - a, dtype=bool)
            idx_local = np.flatnonzero(sl_m)
            if len(idx_local) < 5:
                continue
            out[a + idx_local] = _rank01_slice(raw[a + idx_local], direction=direction)
        return out

    raw_rank_specs = [
        ("rk_dh250",      "dist_high_250d",      1),
        ("rk_dh120",      "dist_high_120d",      1),
        ("rk_nisc",       "neg_inv_scissors",    1),
        ("rk_gmq",        "gm_q_qoq",            1),
        ("rk_gmy",        "gm_q_yoy",            1),
        ("rk_dnp_yoy",    "dnp_q_yoy",           1),
        ("rk_rev_yoy",    "rev_q_yoy",           1),
        ("rk_ocf_ni",     "ocf_to_ni_ttm",       1),
        ("rk_cl_qoq",     "cl_qoq",              1),
        ("rk_pm_wchg",    "top50_pm_wt_chg_pp",  1),
        ("rk_lowvol60",   "vol_60d",            -1),
        ("rk_washout",    "washout_dn_up_amt_ratio", -1),
        ("rk_r60",        "ret_60d",             1),
    ]
    for new_c, src_c, sdir in raw_rank_specs:
        sig[new_c] = _rank_raw_col(src_c, direction=sdir, bull_only=True)

    # First-principles PM positioning rank (1-5 PM sweet / fresh-face / non-crowded)
    pm_c = sig["top50_pm_cnt"].to_numpy(dtype=np.float32)
    pm_wc = np.nan_to_num(sig["top50_pm_wt_chg_pp"].to_numpy(dtype=np.float32), nan=0.0)
    ff = sig["is_fresh_face_pit"].to_numpy(dtype=np.float32)
    pm_fp_raw = (
        np.where((pm_c >= 1.0) & (pm_c <= 5.0), 1.0, np.where((pm_c >= 6.0) & (pm_c <= 10.0), 0.5, 0.0))
        + 0.8 * (ff > 0.5).astype(np.float32)
        + np.where((pm_c >= 1.0) & (pm_c <= 10.0) & (pm_wc > 0.0), 0.5, 0.0)
        - np.where((pm_c >= 12.0) & (pm_wc <= 0.0), 1.0, 0.0)
    ).astype(np.float32)
    sig["_pm_fp_tmp"] = pm_fp_raw
    sig["rk_pm_fp"] = _rank_raw_col("_pm_fp_tmp", direction=1, bull_only=True)
    sig.drop(columns=["_pm_fp_tmp"], inplace=True)

    # Map & rank curated individual 10y_full legal neutral steel factors from W2A/W2B/NL
    meta = json.loads((W2A_DIR / "_meta.json").read_text(encoding="utf-8"))
    d_map = {str(d)[:10]: i for i, d in enumerate(meta["dates_ev"])}
    c_map = {str(c).zfill(6): j for j, c in enumerate(meta["codes"])}
    t_max_cache = len(meta["dates_ev"])
    if cutoff_date:
        valid_ev = [i for i, d in enumerate(meta["dates_ev"]) if str(d)[:10] <= cutoff_date]
        t_max_cache = (max(valid_ev) + 1) if valid_ev else 0

    tf_arr = np.array([d_map.get(d, -1) for d in sig_dates_arr], dtype=np.int32)
    jf_arr = np.array([c_map.get(c, -1) for c in sig["code6"].to_numpy(dtype=object)], dtype=np.int32)
    tf_arr = np.where((tf_arr >= 0) & (tf_arr < t_max_cache), tf_arr, -1)

    day_groups = []
    for a, b in zip(d_st, d_ed):
        t_c = int(tf_arr[a])
        if t_c < 0:
            continue
        rows_slice = np.arange(a, b, dtype=np.int32)
        j_sub = jf_arr[a:b]
        ok_j = j_sub >= 0
        if ok_j.any():
            day_groups.append((t_c, rows_slice[ok_j], j_sub[ok_j]))

    for col_nm, npy_path, sdir in CANDIDATE_STEEL_NPY:
        assert npy_path.exists(), f"Missing {npy_path}"
        mm = np.load(npy_path, mmap_mode="r")
        vec = np.full(n_sig, 0.5, dtype=np.float32)
        for t_c, r_idx, j_idx in day_groups:
            if t_c >= mm.shape[0]:
                continue
            vec[r_idx] = _rank01_slice(np.asarray(mm[t_c, j_idx], dtype=np.float32), direction=sdir)
        del mm
        sig[col_nm] = vec

    sig.to_parquet(out_parquet, index=False)
    rss = assert_rss_budget(tag="v5_signal_cache")
    info = {
        "cutoff_date": cutoff_date or "FULL",
        "n_rows": int(len(sig)),
        "n_cols": int(sig.shape[1]),
        "max_date": str(sig["date"].max()),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": round(rss, 1),
    }
    print(f"[V5SigCache] cutoff={info['cutoff_date']} rows={info['n_rows']} cols={info['n_cols']} RSS={info['peak_rss_mb']} MB ({info['elapsed_sec']}s)", flush=True)
    return info


@dataclass
class V5Config:
    config_id: str = "V5_S3_SINGLE"
    # Entry execution
    entry_mode: str = "OPEN_SWEET"
    sweet_lo: float = -0.02
    sweet_hi_10cm: float = 0.02
    sweet_hi_20cm: float = 0.04
    cooldown_days: int = 0
    # Mechanical early stop (MUST BE False in V5 production; True only for Step 1 counterfactual!)
    enable_early_stop: bool = False
    early_stop_pct: float = 0.12
    early_stop_gain_cap: float = 0.15
    # Fundamental falsification exits
    enable_pm_cut: bool = True
    enable_inv_crack: bool = True
    inv_crack_thresh: float = 0.20
    enable_gm_crack: bool = True
    gm_crack_thresh: float = -0.02
    gm_need_vol_or_ma20: bool = True
    enable_preann_decel: bool = True
    preann_decel_min_pp: float = 15.0  # matches preann_bad_exit_flag
    fund_gate_gp_min: float = 0.25     # require gain >= fund_gate_gp_min OR below_ma20 (set -999 to always check)
    enable_st_exit: bool = True        # immediate exit if isST becomes 1
    # Crowding / euphoria top exits
    crowding_exit_mode: str = "FULL_EXIT"  # "NONE", "TRIM_50", "FULL_EXIT"
    crowd_gain_thresh: float = 0.40        # only trigger crowd euphoria exit when gain >= +40%
    enable_xq_crowd: bool = True
    enable_gb_crowd: bool = True
    enable_indrep_crowd: bool = True
    # Profit-unlocked trend trailing guard (never triggers during early washout!)
    hv_ma30_unlock_peak_gain: float = 0.35  # -999 = always active (E6), 0.35 = unlocked only after +35% peak gain, 999 = off
    ma60_unlock_peak_gain: float = 999.0    # 999 = off, 0.35 = exit below MA60 after +35% peak gain
    trail_dd_unlock_peak_gain: float = 999.0  # e.g. 0.40 -> after +40% peak gain, exit on trailing drawdown from peak
    trail_dd_pct: float = 0.20
    enable_washout_shield: bool = True
    max_hold_days: int = 180
    one_way_bps: float = 30.0
    # Macro entry weight series (binary 0.0 or 1.0 indexed by T_ent d_idx)
    entry_weight_vec: np.ndarray | None = None


def simulate_v5_single_slot(
    store: S3PanelStore,
    by_day: dict[int, tuple[np.ndarray, np.ndarray]],
    cfg: V5Config,
    max_t: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Strictly zero-lookahead 100% Single-Slot (`max_slots=1`, `alloc=1.0`) V5 S3 Simulator."""
    cols = store.cols
    n_dates = min(store.n_dates, max_t) if max_t is not None else store.n_dates

    d_idx_col = store.d_idx
    adj_open_c = cols["adj_open"]
    adj_high_c = cols["adj_high"]
    adj_close_c = cols["adj_close"]
    raw_open_c = cols["raw_open"]
    prev_close_c = cols["prev_close"]
    unbuy_c = cols["unbuyable_open"]
    unsell_c = cols["unsellable_open"]
    is_tmt_c = cols["is_tmt"]
    is_st_c = cols["isST"]
    ma20_c = cols["ma20"]
    ma30_c = cols["ma30"]
    ma60_c = cols["ma60"]
    amt_rat_c = cols["amt_ratio_20d"]
    turn_c = cols["turn"]
    stmt_n_c = cols["stmt_notice_int"]
    pre_n_c = cols["preann_notice_int"]
    pm_av_c = cols["pm_pit_avail_int"]
    inv_sc_c = cols["inv_minus_rev_yoy"]
    gm_qoq_c = cols["gm_q_qoq"]
    pre_bad_c = cols["preann_bad_exit_flag"]
    pm_cnt_c = cols["top50_pm_cnt"]
    pm_wchg_c = cols["top50_pm_wt_chg_pp"]
    pm_nred_c = cols["top50_pm_net_reduce_cnt"]
    xq5_c = cols["xq_cnt_5d"]
    gb5_c = cols["gb_cnt_5d"]
    gbe_c = cols["gb_euph_5d"]
    irp_c = cols["indrep_30d_p95"]

    pos: dict[str, Any] | None = None
    pending_entries: list[dict[str, Any]] = []
    last_exit_di: int = -10_000
    all_legs: list[dict] = []
    all_diags: list[dict] = []
    parent_id_seq = 0

    def _finalize(p: dict[str, Any], exit_leg: dict) -> None:
        trim_l = p["trim_leg"]
        trim_dt = trim_l["exit_date"] if trim_l is not None else ""
        trim_r = float(trim_l["ret"]) if trim_l is not None else np.nan
        p_legs = p["legs"] + [exit_leg]
        for lg in p_legs:
            lg["is_trimmed"] = int(p["trimmed"])
            lg["trim_date"] = trim_dt
            lg["trim_ret"] = trim_r
            all_legs.append(lg)
        blended = sum(lg["alloc_frac"] * lg["ret"] for lg in p_legs)
        all_diags.append({
            "status": "OK",
            "parent_trade_id": p["parent_trade_id"],
            "ticker": p["ticker"],
            "signal_date": p["signal_date"],
            "entry_date": p["entry_date"],
            "final_exit_date": exit_leg["exit_date"],
            "final_reason": exit_leg["reason"],
            "is_trimmed": int(p["trimmed"]),
            "trim_date": trim_dt,
            "trim_reason": trim_l["reason"] if trim_l else "",
            "trim_ret": trim_r,
            "blended_ret": float(blended),
            "hold_days": int(exit_leg["hold_days"]),
            "peak_gain": float(p["peak_gain"]),
            "min_gain": float(p["min_gain"]),
            "dt_defer_days": int(p["dt_defer_days"]),
            "washout_shield_days": int(p["washout_shield_days"]),
            "n_legs": len(p_legs),
        })

    for di in range(n_dates):
        d_str = str(store.dates_ev[di])

        # STEP 1: Execute pending exit/trim on existing single position at day di open
        if pos is not None:
            row = _find_next_bar(store, pos["ent_row"], pos["e_row"], di)
            if row >= 0 and int(d_idx_col[row]) == di:
                pos["cur_row"] = row
                if pos["pending_exit_reason"] or pos["pending_trim"]:
                    if bool(unsell_c[row]):
                        pos["dt_defer_days"] += 1
                    else:
                        ex_px = float(adj_open_c[row])
                        if pos["pending_exit_reason"]:
                            frac = 0.5 if pos["trimmed"] else 1.0
                            r_val = calc_leg_ret_v4(pos["entry_px"], ex_px, cfg.one_way_bps)
                            leg = {
                                "config_id": cfg.config_id,
                                "parent_trade_id": pos["parent_trade_id"],
                                "leg_type": "REM_50" if pos["trimmed"] else "FULL",
                                "signal_date": pos["signal_date"],
                                "entry_date": pos["entry_date"],
                                "exit_date": d_str,
                                "ticker": pos["ticker"],
                                "sw1": pos["sw1"],
                                "sw2": pos["sw2"],
                                "reason": pos["pending_exit_reason"],
                                "alloc_frac": float(frac),
                                "ret": float(r_val),
                                "hold_days": int(di - pos["entry_d_idx"]),
                                "entry_px": float(pos["entry_px"]),
                                "exit_px": float(ex_px),
                                "score": float(pos["score"]),
                                "dt_defer_days": int(pos["dt_defer_days"]),
                                "washout_shield_days": int(pos["washout_shield_days"]),
                            }
                            _finalize(pos, leg)
                            pos = None
                            last_exit_di = di
                        elif pos["pending_trim"] and not pos["trimmed"]:
                            r_trim = calc_leg_ret_v4(pos["entry_px"], ex_px, cfg.one_way_bps)
                            tl = {
                                "config_id": cfg.config_id,
                                "parent_trade_id": pos["parent_trade_id"],
                                "leg_type": "TRIM_50",
                                "signal_date": pos["signal_date"],
                                "entry_date": pos["entry_date"],
                                "exit_date": d_str,
                                "ticker": pos["ticker"],
                                "sw1": pos["sw1"],
                                "sw2": pos["sw2"],
                                "reason": pos["pending_trim_reason"],
                                "alloc_frac": 0.5,
                                "ret": float(r_trim),
                                "hold_days": int(di - pos["entry_d_idx"]),
                                "entry_px": float(pos["entry_px"]),
                                "exit_px": float(ex_px),
                                "score": float(pos["score"]),
                                "dt_defer_days": int(pos["dt_defer_days"]),
                                "washout_shield_days": int(pos["washout_shield_days"]),
                            }
                            pos["legs"].append(tl)
                            pos["trim_leg"] = tl
                            pos["trimmed"] = True
                            pos["pending_trim"] = False
                            pos["pending_trim_reason"] = ""
            else:
                if pos is not None:
                    pos["cur_row"] = -1

        # Execute queued new entry ONLY if slot is completely empty
        if pending_entries and pos is None:
            for cand in pending_entries:
                tkr = cand["ticker"]
                ent_row = _find_next_bar(store, cand["sig_row"] + 1, cand["e_row"], di)
                if ent_row < 0 or int(d_idx_col[ent_row]) != di:
                    continue
                if bool(unbuy_c[ent_row]):
                    continue
                if cfg.entry_mode == "OPEN_SWEET":
                    prev_c = float(prev_close_c[ent_row])
                    raw_o = float(raw_open_c[ent_row])
                    if not wc._check_gap(tkr, prev_c, raw_o, cfg.sweet_lo, cfg.sweet_hi_10cm, cfg.sweet_hi_20cm):
                        continue
                epx = float(adj_open_c[ent_row])
                if not np.isfinite(epx) or epx <= 0:
                    continue
                parent_id_seq += 1
                sig_row = cand["sig_row"]
                pos = {
                    "parent_trade_id": parent_id_seq,
                    "ticker": tkr,
                    "s_row": cand["s_row"],
                    "e_row": cand["e_row"],
                    "last_row": cand["e_row"] - 1,
                    "ent_row": ent_row,
                    "cur_row": ent_row,
                    "entry_d_idx": di,
                    "entry_date": d_str,
                    "entry_d_int": int(store.date_ints[di]),
                    "signal_date": cand["signal_date"],
                    "entry_px": float(epx),
                    "sw1": cand["sw1"],
                    "sw2": cand["sw2"],
                    "score": float(cand["score"]),
                    "is_tmt": bool(is_tmt_c[ent_row]),
                    "entry_stmt_notice": int(stmt_n_c[sig_row]),
                    "entry_pre_notice": int(pre_n_c[sig_row]),
                    "entry_pm_avail": int(pm_av_c[sig_row]),
                    "entry_had_inv_crack": bool(np.isfinite(inv_sc_c[sig_row]) and inv_sc_c[sig_row] > cfg.inv_crack_thresh),
                    "entry_had_gm_crack": bool(np.isfinite(gm_qoq_c[sig_row]) and gm_qoq_c[sig_row] < cfg.gm_crack_thresh),
                    "trimmed": False,
                    "trim_leg": None,
                    "pending_trim": False,
                    "pending_trim_reason": "",
                    "pending_exit_reason": "",
                    "dt_defer_days": 0,
                    "washout_shield_days": 0,
                    "peak_close": float(epx),
                    "peak_gain": 0.0,
                    "min_gain": 0.0,
                    "legs": [],
                }
                break
        pending_entries = []

        # STEP 2: EOD check on active single position
        if pos is not None:
            row = pos.get("cur_row", -1)
            if row >= 0 and int(d_idx_col[row]) == di:
                # Truncation / final bar check
                is_last_ticker_bar = (row == pos["last_row"])
                is_last_horizon_bar = (di == n_dates - 1)
                if is_last_ticker_bar or is_last_horizon_bar:
                    rem_frac = 0.5 if pos["trimmed"] else 1.0
                    ex_px = float(adj_close_c[row])
                    reason_end = "EOD_OPEN" if di >= n_dates - 2 else "DELIST_END"
                    r_end = calc_leg_ret_v4(pos["entry_px"], ex_px, cfg.one_way_bps)
                    leg = {
                        "config_id": cfg.config_id,
                        "parent_trade_id": pos["parent_trade_id"],
                        "leg_type": "REM_50" if pos["trimmed"] else "FULL",
                        "signal_date": pos["signal_date"],
                        "entry_date": pos["entry_date"],
                        "exit_date": d_str,
                        "ticker": pos["ticker"],
                        "sw1": pos["sw1"],
                        "sw2": pos["sw2"],
                        "reason": reason_end,
                        "alloc_frac": float(rem_frac),
                        "ret": float(r_end),
                        "hold_days": int(di - pos["entry_d_idx"]),
                        "entry_px": float(pos["entry_px"]),
                        "exit_px": float(ex_px),
                        "score": float(pos["score"]),
                        "dt_defer_days": int(pos["dt_defer_days"]),
                        "washout_shield_days": int(pos["washout_shield_days"]),
                    }
                    _finalize(pos, leg)
                    pos = None
                else:
                    hold_days = di - pos["entry_d_idx"] + 1
                    close_px = float(adj_close_c[row])
                    high_px = float(adj_high_c[row]) if np.isfinite(adj_high_c[row]) else close_px
                    gain_unr = close_px / pos["entry_px"] - 1.0
                    hi_gain = max(high_px, close_px) / pos["entry_px"] - 1.0
                    if close_px > pos["peak_close"]:
                        pos["peak_close"] = close_px
                    pos["peak_gain"] = max(pos["peak_gain"], hi_gain)
                    pos["min_gain"] = min(pos["min_gain"], gain_unr)
                    dd_from_peak = close_px / max(pos["peak_close"], 1e-9) - 1.0

                    ma20 = float(ma20_c[row])
                    ma30 = float(ma30_c[row])
                    ma60 = float(ma60_c[row])
                    amt_ratio = float(amt_rat_c[row])
                    turn_v = float(turn_c[row])
                    below_ma20 = np.isfinite(ma20) and (close_px < ma20)
                    below_ma30 = np.isfinite(ma30) and (close_px < ma30)
                    below_ma60 = np.isfinite(ma60) and (close_px < ma60)
                    heavy_vol = (np.isfinite(amt_ratio) and amt_ratio >= 2.0) or (np.isfinite(turn_v) and turn_v >= 0.12)
                    mod_vol = (np.isfinite(amt_ratio) and amt_ratio >= 1.5) or (np.isfinite(turn_v) and turn_v >= 0.10)

                    new_reason = ""
                    # Counterfactual only: mechanical tight early stop
                    if cfg.enable_early_stop and gain_unr < cfg.early_stop_gain_cap and gain_unr <= -cfg.early_stop_pct:
                        new_reason = "V4_EARLY_STOP_12PCT"

                    # 1. Hygiene / ST exit
                    if not new_reason and cfg.enable_st_exit and float(is_st_c[row]) > 0.5:
                        new_reason = "V5_EXIT_IS_ST"

                    # 2. Institutional PM crowding & net reduce
                    if not new_reason and cfg.enable_pm_cut:
                        pm_cnt = float(pm_cnt_c[row])
                        pm_wchg = float(pm_wchg_c[row])
                        pm_nred = float(pm_nred_c[row])
                        pm_av = int(pm_av_c[row])
                        if pm_cnt >= 11.0 and (pm_wchg < -1.0 or pm_nred >= 11.0) and pm_av > pos["entry_pm_avail"]:
                            new_reason = "V5_EXIT01_PM_11PLUS_CUT"
                        elif pm_cnt >= 11.0 and pm_wchg < -1.0 and pos["entry_pm_avail"] == pm_av and pm_av >= pos["entry_d_int"]:
                            new_reason = "V5_EXIT01_PM_11PLUS_CUT"

                    # 3. Fundamental falsification cracks
                    if not new_reason:
                        st_not = int(stmt_n_c[row])
                        pr_not = int(pre_n_c[row])
                        inv_sc = float(inv_sc_c[row])
                        gm_qoq = float(gm_qoq_c[row])
                        pre_bad = float(pre_bad_c[row])
                        gate_gp = (gain_unr >= cfg.fund_gate_gp_min) or below_ma20

                        if cfg.enable_inv_crack and np.isfinite(inv_sc) and inv_sc > cfg.inv_crack_thresh and gate_gp and ((st_not > pos["entry_stmt_notice"]) or (not pos["entry_had_inv_crack"])):
                            new_reason = "V5_EXIT02_INV_SCISSORS"
                        elif cfg.enable_preann_decel and np.isfinite(pre_bad) and pre_bad > 0.5 and (pr_not > pos["entry_pre_notice"]) and gate_gp:
                            new_reason = "V5_EXIT03_PREANN_DECEL"
                        elif cfg.enable_gm_crack and np.isfinite(gm_qoq) and gm_qoq < cfg.gm_crack_thresh:
                            cond_vol_ma = (mod_vol or below_ma20) if cfg.gm_need_vol_or_ma20 else True
                            if cond_vol_ma and gate_gp and ((st_not > pos["entry_stmt_notice"]) or (not pos["entry_had_gm_crack"])):
                                new_reason = "V5_EXIT04_GM_CRACK"

                    # 4. Profit-unlocked heavy-vol break MA30
                    if not new_reason and (pos["peak_gain"] >= cfg.hv_ma30_unlock_peak_gain) and below_ma30 and heavy_vol:
                        new_reason = "V5_EXIT05_HV_MA30_LOCK"

                    # 5. Profit-unlocked trailing drawdown from peak
                    if not new_reason and (pos["peak_gain"] >= cfg.trail_dd_unlock_peak_gain) and (dd_from_peak <= -cfg.trail_dd_pct):
                        new_reason = "V5_EXIT06_TRAIL_DD_LOCK"

                    # 6. Profit-unlocked MA60 floor
                    if not new_reason and (pos["peak_gain"] >= cfg.ma60_unlock_peak_gain) and below_ma60:
                        new_reason = "V5_EXIT07_MA60_LOCK"

                    # 7. Crowding / euphoria top exit (FULL_EXIT vs TRIM_50)
                    crowd_hit = ""
                    if (not new_reason) and (cfg.crowding_exit_mode != "NONE") and (gain_unr >= cfg.crowd_gain_thresh):
                        xq5 = float(xq5_c[row])
                        gb5 = float(gb5_c[row])
                        gbe = float(gbe_c[row])
                        irp = float(irp_c[row])
                        if cfg.enable_xq_crowd and np.isfinite(xq5) and xq5 >= 2.0:
                            crowd_hit = "V5_CROWD01_XQ"
                        elif cfg.enable_gb_crowd and np.isfinite(gb5) and gb5 >= 3.0 and np.isfinite(gbe) and gbe >= 0.25:
                            crowd_hit = "V5_CROWD02_GUBA"
                        elif cfg.enable_indrep_crowd and np.isfinite(irp) and irp >= 1.0 and ((not pos["is_tmt"]) or (np.isfinite(turn_v) and turn_v >= 0.10) or below_ma20):
                            crowd_hit = "V5_CROWD03_INDREP"

                    if new_reason:
                        pos["pending_exit_reason"] = new_reason
                        pos["pending_trim"] = False
                    elif crowd_hit and cfg.crowding_exit_mode == "FULL_EXIT":
                        pos["pending_exit_reason"] = crowd_hit
                        pos["pending_trim"] = False
                    else:
                        if crowd_hit and cfg.crowding_exit_mode == "TRIM_50" and (not pos["trimmed"]) and (not pos["pending_trim"]):
                            pos["pending_trim"] = True
                            pos["pending_trim_reason"] = crowd_hit
                        if cfg.enable_washout_shield and (not below_ma60) and (not heavy_vol) and (below_ma20 or below_ma30):
                            pos["washout_shield_days"] += 1
                        if hold_days >= cfg.max_hold_days:
                            pos["pending_exit_reason"] = f"V5_HORIZON_{cfg.max_hold_days}D"

        if di >= n_dates - 1:
            break

        # STEP 3: Signal selection ONLY when completely flat & cooldown elapsed
        if pos is not None:
            continue
        if (di - last_exit_di) < cfg.cooldown_days:
            continue
        w_ent = float(cfg.entry_weight_vec[di + 1]) if cfg.entry_weight_vec is not None else 1.0
        if w_ent <= 0.0:
            continue
        cands_raw = by_day.get(di)
        if not cands_raw:
            continue

        tids_c, scs_c = cands_raw
        q_list: list[dict[str, Any]] = []
        for tid_c, sc_c in zip(tids_c, scs_c):
            tkr = store.ticker_vocab[int(tid_c)]
            sl = store.ticker_slices.get(tkr)
            if sl is None:
                continue
            sig_r = _find_next_bar(store, sl[0], sl[1], di)
            if sig_r < 0 or int(d_idx_col[sig_r]) != di:
                continue
            q_list.append({
                "ticker": tkr,
                "score": float(sc_c),
                "sw1": store.sw1_at(sig_r),
                "sw2": store.sw2_at(sig_r),
                "s_row": sl[0],
                "e_row": sl[1],
                "sig_row": sig_r,
                "signal_date": d_str,
            })
        pending_entries = q_list

    legs_df = pd.DataFrame(all_legs)
    diags_df = pd.DataFrame(all_diags)
    import s3_v4_seal_engine as v4e  # noqa: E402
    nav_df = v4e.build_daily_nav_v4_exact(store, legs_df, one_way_bps=cfg.one_way_bps)
    if max_t is not None and max_t < store.n_dates:
        nav_df = nav_df.iloc[:max_t].copy()
        nav_df["nav"] = np.cumprod(1.0 + nav_df["ret"].to_numpy(np.float64))
    return legs_df, diags_df, nav_df


def build_by_day_from_scores(
    sig_df: pd.DataFrame,
    store: S3PanelStore,
    mask: np.ndarray,
    scores: np.ndarray,
    score_min: float = 0.0,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Convert pre-masked/scored signal vector into per-day sorted `(t_id, score)` arrays."""
    m = mask.copy()
    if score_min > 0.0:
        m &= (scores >= float(score_min))
    if not m.any():
        return {}
    sub_dates = sig_df["date"].iloc[m]
    sub_tickers = sig_df["ticker"].iloc[m]
    sc = scores[m]

    tkr_to_tid = {t: i for i, t in enumerate(store.ticker_vocab)}
    d_idx_s = sub_dates.map(store.date_to_idx)
    valid = d_idx_s.notna().to_numpy()
    d_arr = d_idx_s[valid].to_numpy(dtype=np.int32)
    t_arr = sub_tickers.iloc[valid].map(tkr_to_tid).fillna(-1).to_numpy(dtype=np.int32)
    s_arr = sc[valid].astype(np.float64)

    ok_t = t_arr >= 0
    d_arr, t_arr, s_arr = d_arr[ok_t], t_arr[ok_t], s_arr[ok_t]
    if len(d_arr) == 0:
        return {}
    order = np.lexsort((t_arr, -s_arr, d_arr))
    d_arr, t_arr, s_arr = d_arr[order], t_arr[order], s_arr[order]

    by_day: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    chg = np.flatnonzero(d_arr[1:] != d_arr[:-1]) + 1
    starts = np.concatenate([[0], chg])
    ends = np.concatenate([chg, [len(d_arr)]])
    for a, b in zip(starts, ends):
        by_day[int(d_arr[a])] = (t_arr[a:b], s_arr[a:b])
    return by_day


def compute_pl_ratio(rets: np.ndarray) -> float | None:
    if len(rets) == 0:
        return None
    w = rets[rets > 0]
    l = rets[rets <= 0]
    if len(w) == 0:
        return 0.0
    if len(l) == 0:
        return 99.0
    al = abs(float(np.mean(l)))
    return round(float(np.mean(w)) / al, 2) if al > 1e-9 else 99.0


def evaluate_v5_summary(
    store: S3PanelStore,
    legs30: pd.DataFrame,
    diags30: pd.DataFrame,
    nav30: pd.DataFrame,
    csi_ret: np.ndarray,
    config_id: str,
    max_t: int | None = None,
) -> dict[str, Any]:
    """Evaluate 10Y, IS, OOS24, Near-5Y (2022-2026) and exact 2022..2026 annual breakdown (with 80bps)."""
    import s3_v4_seal_engine as v4e  # noqa: E402
    n_t = min(store.n_dates, max_t) if max_t is not None else store.n_dates
    dates = store.dates_ev[:n_t].astype(str)
    r30 = nav30["ret"].to_numpy(np.float64)[:n_t]
    exp = nav30["exposure"].to_numpy(np.float64)[:n_t]
    csi = csi_ret[:n_t]

    if legs30.empty:
        r80 = np.zeros_like(r30)
    else:
        l80 = legs30.copy()
        bc80, sc80 = _cost_pair(80.0)
        l80["ret"] = (l80["exit_px"].to_numpy(np.float64) * (1.0 - sc80)) / (l80["entry_px"].to_numpy(np.float64) * (1.0 + bc80)) - 1.0
        nav80 = v4e.build_daily_nav_v4_exact(store, l80, one_way_bps=80.0)
        r80 = nav80["ret"].to_numpy(np.float64)[:n_t]

    def _span(d0: str, d1: str) -> dict[str, Any]:
        w30 = wc._window_stats(dates, r30, csi, exp, d0, d1)
        w80 = wc._window_stats(dates, r80, csi, exp, d0, d1)
        if not diags30.empty:
            sub_d = diags30[(diags30["entry_date"] >= d0) & (diags30["entry_date"] <= d1)]
            ra = sub_d["blended_ret"].to_numpy(np.float64)
            n_tr = int(len(ra))
            wr = round(float(np.mean(ra > 0) * 100.0), 1) if n_tr else None
            pl = compute_pl_ratio(ra)
            mret = round(float(np.mean(ra) * 100.0), 2) if n_tr else None
            hmed = round(float(sub_d["hold_days"].median()), 1) if n_tr else None
        else:
            n_tr, wr, pl, mret, hmed = 0, None, None, None, None
        return {
            "n_trades": n_tr,
            "wr_pct": wr,
            "pl_ratio": pl,
            "mean_ret_pct": mret,
            "hold_med": hmed,
            "ret_30bps_pct": w30.get("ret_pct", 0.0),
            "cagr_30bps_pct": w30.get("cagr_pct", 0.0),
            "csi300_ret_pct": w30.get("csi300_ret_pct", 0.0),
            "excess_30bps_pct": w30.get("excess_ret_pct", 0.0),
            "mdd_30bps_pct": w30.get("mdd_pct", 0.0),
            "calmar_30bps": w30.get("calmar", 0.0),
            "sharpe_30bps": w30.get("sharpe", 0.0),
            "avg_exp_pct": w30.get("avg_exp_pct", 0.0),
            "ret_80bps_pct": w80.get("ret_pct", 0.0),
            "excess_80bps_pct": w80.get("excess_ret_pct", 0.0),
        }

    out = {
        "config_id": config_id,
        "Full_10Y": _span("2016-01-01", "2026-12-31"),
        "IS_16_23": _span("2016-01-01", "2023-12-31"),
        "OOS_24_26": _span("2024-01-01", "2026-12-31"),
        "Near_5Y": _span("2022-01-01", "2026-12-31"),
        "years": {str(y): _span(f"{y}-01-01", f"{y}-12-31") for y in range(2016, 2027)},
    }
    yrs5 = [out["years"][str(y)] for y in range(2022, 2027)]
    wrs5 = [x["wr_pct"] for x in yrs5 if x["wr_pct"] is not None]
    out["min_annual_wr_5y"] = min(wrs5) if wrs5 else 0.0
    out["pos_excess_years_5y"] = sum(1 for x in yrs5 if x["excess_30bps_pct"] > 0.0)
    return out


def _cli() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--out-parquet", type=Path, default=V5_DIR / "_cache_v5_s3_signals.parquet")
    ap.add_argument("--cutoff-date", type=str, default=None)
    args = ap.parse_args()
    if args.build_cache:
        build_v5_signal_cache(args.out_parquet, cutoff_date=args.cutoff_date)


if __name__ == "__main__":
    _cli()
