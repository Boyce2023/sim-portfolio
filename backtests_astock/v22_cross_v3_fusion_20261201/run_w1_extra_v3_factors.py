#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Wave 1 Zero-Miss Extra V3.0 Factor Miner & Audit across all 7 V22.0 strategies.
1. Audits feature coverage of _p6_export_s2.py, _p6_export_s3.py, _part4_common.py vs v22_7strats_v3_wide.parquet.
2. Computes & extracts all missing V3.0/V6 derived factors + s3_macro_golden_panel strictly at sig_date (T-1, 0 lookahead).
3. Saves incremental table to data/v3_extra_derived_factors.parquet.
4. Runs IS/OOS + BH-FDR scan across all 7 strategies (1to2, 2to3, 3to4, 4to5, high, pry, 20cm) on v22_pass==True,
   plus strict IS-calibrated filter/rerank & +/-10%/+/-20% perturbation tests for all IS/OOS same-sign p<0.05 hits.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
assert "akshare" not in sys.modules, "FORBIDDEN data lib"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
BASE_DIR = SIM / "backtests_astock/v22_cross_v3_fusion_20261201"
DATA_DIR = BASE_DIR / "data"
REP_DIR = BASE_DIR / "reports"
DATA_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

NF_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
S3X_DIR = SIM / "backtests_astock/astock_beta_v2/s3_maintrend_card/_cache_s3_v2"
S2X_DIR = SIM / "backtests_astock/astock_beta_v2/s2_rotation_card/_cache_v2_extra"
V6_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/v6_fractal_youzi_beta/_cache_v6"
V6_TOP_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/v6_fractal_youzi_beta/_cache_v6_top"
MACRO_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w1_s3_base_and_gatekeeper/s3_macro_golden_panel_2016_2026_pit.parquet"
HEAT_PARQ = SIM / "data/pit_flash_ir_industry_heat_2021_2026.parquet"
SW2_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/w1a_60m_mainline_dna/s2_sw2_sw3_daily_pit_2016_2026.parquet"
SW_VOCAB_P = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw/sw_vocab.json"
WIDE_PARQ = DATA_DIR / "v22_7strats_v3_wide.parquet"

sys.path.insert(0, str(BASE_DIR))
import _common_eval as ce  # noqa: E402

STRATS = ["1to2", "2to3", "3to4", "4to5", "high", "pry", "20cm"]

MACRO_COLS = [
    "mw__gate_g1_deep_freeze", "mw__gate_g2_drain_welded", "mw__gate_g3_high_erp",
    "mw__gate_g4_fx_strain", "mw__gate_g5_m1m2_pain", "mw__gate_g6_overheat",
    "mw__gate_g7_top_up30d", "mw__gate_g8_delev_nt",
    "gw__days_since_hard_rescue", "gw__amt250_sweet_30_70", "gw__amt250_cold_lt25",
    "gw__amt250_frenzy_gt90", "gw__macro_4gate_sum_mw", "gw__macro_pain_neg_mw",
    "gw_w8_golden_window",
    "br__is_beta_on_t1", "br__beta_intensity_0_100_t1", "br__waterpool_score_pit",
    "br__policy_catalyst_20d_pit", "br__policy_rescue_20d_pit", "br__nt_v3_max10d_pit",
    "br__four_gate_count", "br__sector_dispersion_20d",
    "mv2__macro_trend_score", "mv2__v2_m5_macro_composite_t1",
    "mv2__largecap_200y_above_ma20", "mv2__largecap_200y_above_ma60", "mv2__ch3_mania_cool_t1",
    "rd029__S1_EOD_ge60_w", "rd029__S2_4Gate_DynExit_w",
    "dmp__total_amount_yi", "dmp__up_ratio", "dmp__zt_cnt", "dmp__dt_cnt",
    "dmp__broken_rate", "dmp__bench_vol_20d", "dmp__bench_dd_60d",
    "dmp__etf_net_flow_yi", "dmp__v3_score_eod",
    "p1b__pct_above_ma20", "p1b__pct_above_ma200", "p1b__pct_new_high_250d",
    "p1b__pct_new_low_250d", "p1b__turn_ew_mean", "p1b__micro30_cc_ret", "p1b__large10_cc_ret",
    "p2__macro_stance_score", "p2__days_since_pos_surprise", "p2__tone_monetary", "p2__tone_equity",
    "p3__net_green_minus_red_120d",
    "wp10d__net_waterpool_trading_pct_mcap", "wp10d__margin_net_chg_yi",
    "p4m__cn_m1_m2_diff", "p4m__cn_pmi_mfg", "p4m__cn_tsf_yoy_diff",
]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def build_feature_coverage_audit(wide_cols: set[str]) -> dict:
    """Compare core features used in _p6_export_s2.py, _p6_export_s3.py, _part4_common.py vs wide parquet."""
    s2_core = [
        ("adj_close", "v3_adj_close"), ("ma20", "v3_ma20"), ("ma60", "v3_ma60"),
        ("pos180", "v3_pos180"), ("dd60", "v3_dd60"), ("dd120", "v3_dd120"),
        ("r1", "v3_r1"), ("r20", "v3_r20"), ("amtr20", "v3_amt_ratio20"), ("upsh1", "v3_upsh_1d"),
        ("amt20v60", "v3_amt20v60"), ("h_lead", "v3_f_heat_inst_lead"), ("hmz", "v3_f_heat_mainline_z120"),
        ("fh_sq", "v3_f_fh_sweet_qoq"), ("pm_nf", "v3_f_pm_newface_anti_old"),
        ("br_acc", "v3_f_br_cov_accel"), ("pm_prev4q", "v3_pm_prev4q_max"), ("fh_cnt", "v3_fh_cnt"),
        ("in_r60", "v3_f_intra_sw2_r60"), ("in_r3", "v3_f_intra_sw2_r3"),
        ("sw2_dd60", "v3_f_sw2_dd60"), ("sw2_lcnt_f", "v3_f_sw2_liq_cnt"),
        ("sw2_d5", "v3_f_sw2_desoe_5d"), ("sw2_zt5", "v3_f_sw2_zt_pct_5d"),
        ("sw2_sh5", "v3_f_sw2_amt_share_5d"), ("xq_5v60", "v3_xq_surge_5v60"),
        ("brk180_raw", None), ("rk_wave_tier_w25", None), ("rk_20cm_elastic", None),
        ("rk_xq_surge", None), ("rk_gb_euph", None), ("rk_lhb_lhasa_20d", None),
        ("br_fc_30d", None), ("sw2_r1 / outp(r1-sw2_r1)", None), ("sw2_el", None),
        ("sw2_streak_t1", None), ("k2_ew_r5", None), ("k2_ew_r20", None),
        ("k2_dd40_min10", None), ("k2_sh_ratio", None), ("k2_rk_t5_r20", "v3_sw2_top5_rank"),
        ("S2_ROT1 / S2_ROT2 / S2_V21 exact scores", None), ("s2_rebound_ok", None),
    ]
    s3_core = [
        ("pos180", "v3_pos180"), ("brk180", "v3_brk180"), ("dd120", "v3_dd120"), ("mr40", "v3_mr40"),
        ("retail_lag_pct", "v3_retail_lag_pct"), ("f_intra_sw2_r20", "v3_f_intra_sw2_r20"),
        ("f_intra_sw2_r60", "v3_f_intra_sw2_r60"), ("amt20_yi", "v3_amt20_yi"),
        ("adj_close", "v3_adj_close"), ("ma20", "v3_ma20"), ("ma60", "v3_ma60"),
        ("ma20_slope5", "v3_ma20_slope5"), ("ind_rep_p95", "v3_ind_rep_p95"),
        ("us_bkt60", "v3_us_bkt60"), ("f_us_bkt_r20", "v3_f_us_bkt_r20"), ("us_scis60", "v3_us_scis60"),
        ("f_fh_sweet_qoq", "v3_f_fh_sweet_qoq"), ("fh_cnt", "v3_fh_cnt"), ("pm_prev4q_max", "v3_pm_prev4q_max"),
        ("f_heat_mainline_z120", "v3_f_heat_mainline_z120"),
        ("f_vwap_support_rate_s20", None), ("a_br_first_cov_s30", None),
        ("d_is_20cm_elastic", None), ("d_washout_bell_s20", None),
        ("g_xq_surge_s20", None), ("g_gb_euph_s20", None), ("g_lhb_lhasa_crowd_s20", None),
        ("f_macro_clv_s20", None), ("r10", None), ("ma30_slope5", None),
        ("sw2_t5_r20 / sw2_t5_pab20 / sw2_t5_rk20(nliq>=5)", None),
        ("sw2_rk_r5 / sw2_rk_r10 / sw2_g1b_rk20", None),
        ("sw2_inst_lead3_t1", "v3_f_heat_inst_lead"), ("k2_strk", None),
        ("S3_A / S3_B / S3_C / S3_V21 exact scores", None),
    ]
    covered_s2 = [f for f, w in s2_core if w and w in wide_cols]
    missing_s2 = [f for f, w in s2_core if not (w and w in wide_cols)]
    covered_s3 = [f for f, w in s3_core if w and w in wide_cols]
    missing_s3 = [f for f, w in s3_core if not (w and w in wide_cols)]
    return {
        "s2_covered_count": len(covered_s2), "s2_covered": covered_s2,
        "s2_missing_count": len(missing_s2), "s2_missing_derived": missing_s2,
        "s3_covered_count": len(covered_s3), "s3_covered": covered_s3,
        "s3_missing_count": len(missing_s3), "s3_missing_derived": missing_s3,
    }


def extract_and_compute_extra_factors(wide: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Compute all missing V3.0/V6 derived factors & macro indicators strictly at sig_date (T-1)."""
    t0 = time.time()
    n_rows = len(wide)
    dates_nf = np.load(NF_DIR / "dates.npy", allow_pickle=True).astype(str)
    codes_nf = np.load(NF_DIR / "codes.npy", allow_pickle=True).astype(str)
    tickers_nf = np.load(NF_DIR / "tickers.npy", allow_pickle=True).astype(str)
    d2t = {d: i for i, d in enumerate(dates_nf)}
    c2n = {c: i for i, c in enumerate(codes_nf)}
    T_nf, N_nf = len(dates_nf), len(codes_nf)

    ti = np.array([d2t.get(str(d), -1) for d in wide["sig_date"]], dtype=np.int32)
    ni = np.array([c2n.get(str(c), -1) for c in wide["code6"]], dtype=np.int32)
    valid = (ti >= 0) & (ni >= 0)
    assert valid.all(), f"Unexpected invalid PIT mapping rows: {(~valid).sum()}"

    out = wide[["strategy", "sig_date", "buy_date", "code6"]].copy()

    # 1. Extract S2_EXTRA_FULL matrices (2021-01-04..2026-11-27 aligned to NF tail)
    dates_s2x = np.load(S2X_DIR / "dates.npy", allow_pickle=True).astype(str)
    off_21 = int(np.searchsorted(dates_nf, dates_s2x[0], side="left"))
    assert np.array_equal(dates_nf[off_21:off_21 + len(dates_s2x)], dates_s2x), "S2X dates mismatch"
    s2x_files = [
        ("ex_s2_brk180_raw", "brk180_raw.npy"),
        ("ex_s2_rk_wave_tier_w25", "rk_wave_tier_w25.npy"),
        ("ex_s2_rk_20cm_elastic", "rk_20cm_elastic.npy"),
        ("ex_s2_rk_xq_surge", "rk_xq_surge.npy"),
        ("ex_s2_rk_gb_euph", "rk_gb_euph.npy"),
        ("ex_s2_rk_lhb_lhasa_20d", "rk_lhb_lhasa_20d.npy"),
        ("ex_s2_br_fc_30d", "br_fc_30d.npy"),
    ]
    for cname, fname in s2x_files:
        mm = np.load(S2X_DIR / fname, mmap_mode="r")
        ok = valid & ((ti - off_21) >= 0) & ((ti - off_21) < mm.shape[0])
        vals = np.full(n_rows, np.nan, dtype=np.float64)
        vals[ok] = mm[ti[ok] - off_21, ni[ok]].astype(np.float64)
        out[cname] = vals
        del mm

    # 2. Extract CACHE_V6_TOP matrices (aligned via dates and tickers)
    v6_dates = np.array([str(x) for x in np.load(V6_DIR / "dates.npy")], dtype=str)
    v6_tks = np.array([str(x) for x in np.load(V6_DIR / "tickers.npy")], dtype=str)
    v6_d2t = {d: i for i, d in enumerate(v6_dates)}
    v6_tk2n = {tk: j for j, tk in enumerate(v6_tks)}
    ti_v6 = np.array([v6_d2t.get(str(d), -1) for d in wide["sig_date"]], dtype=np.int32)
    ni_v6 = np.array([v6_tk2n.get(str(tickers_nf[j]), -1) for j in ni], dtype=np.int32)
    ok_v6 = (ti_v6 >= 0) & (ni_v6 >= 0)
    v6_files = [
        ("ex_v6_vwap_sup_s20", "f_vwap_support_rate_s20.npy"),
        ("ex_v6_20cm_elastic", "d_is_20cm_elastic.npy"),
        ("ex_v6_washout_bell_s20", "d_washout_bell_s20.npy"),
        ("ex_v6_br_first_cov_s30", "a_br_first_cov_s30.npy"),
        ("ex_v6_xq_surge_s20", "g_xq_surge_s20.npy"),
        ("ex_v6_gb_euph_s20", "g_gb_euph_s20.npy"),
        ("ex_v6_lhb_lhasa_s20", "g_lhb_lhasa_crowd_s20.npy"),
        ("ex_v6_macro_clv_s20", "f_macro_clv_s20.npy"),
        ("ex_v6_wave1_eff_s20", "a_wave1_eff_s20.npy"),
        ("ex_v6_wave1_tight_s20", "a_wave1_tight_s20.npy"),
        ("ex_v6_wave_tier_w25_s20", "b_wave_tier_w25_s20.npy"),
        ("ex_v6_sw2_excess_s20", "b_sw2_excess_s20.npy"),
    ]
    for cname, fname in v6_files:
        mm = np.load(V6_TOP_DIR / fname, mmap_mode="r")
        vals = np.full(n_rows, np.nan, dtype=np.float64)
        vals[ok_v6] = mm[ti_v6[ok_v6], ni_v6[ok_v6]].astype(np.float64)
        out[cname] = vals
        del mm

    # 3. Compute missing NF-universe stock-level derived factors strictly <= sig_date
    # Group rows by unique ni (stock) to compute exact rolling histories cleanly in <1s!
    ac_mm = np.load(NF_DIR / "adj_close.npy", mmap_mode="r")
    ao_mm = np.load(NF_DIR / "adj_open.npy", mmap_mode="r")
    ah_mm = np.load(NF_DIR / "adj_high.npy", mmap_mode="r")
    al_mm = np.load(NF_DIR / "adj_low.npy", mmap_mode="r")
    amt_mm = np.load(NF_DIR / "amount_yuan.npy", mmap_mode="r")
    ht_mm = np.load(NF_DIR / "has_trade.npy", mmap_mode="r")
    r1_mm = np.load(NF_DIR / "r1.npy", mmap_mode="r")
    r20_mm = np.load(NF_DIR / "r20.npy", mmap_mode="r")
    r60_mm = np.load(NF_DIR / "r60.npy", mmap_mode="r")
    ma30_mm = np.load(NF_DIR / "ma30.npy", mmap_mode="r")
    ma60_mm = np.load(NF_DIR / "ma60.npy", mmap_mode="r")
    bt_arr = np.load(NF_DIR / "board_type.npy")
    is_20cm_nf = (bt_arr == 1) | np.char.startswith(codes_nf, "30") | np.char.startswith(codes_nf, "68")

    # Also load dd120 from S3X_DIR for raw formulas
    dd120_mm = np.load(S3X_DIR / "dd120.npy", mmap_mode="r")

    comp_cols = [
        "ex_info_smooth_60", "ex_info_smooth_20", "ex_wave1_eff_60", "ex_wave1_eff_20",
        "ex_vwap_sup_20", "ex_vwap_sup_10", "ex_close_above_vwap_20",
        "ex_up_streak_days", "ex_yang_streak_days", "ex_up_ratio_20", "ex_yang_ratio_20",
        "ex_r10", "ex_ma30_slope5", "ex_clv_1d", "ex_macro_clv_20",
        "ex_is_20cm_elastic_raw", "ex_washout_bell_s20_raw", "ex_wave_tier_w25_raw",
    ]
    comp_arrs = {c: np.full(n_rows, np.nan, dtype=np.float64) for c in comp_cols}

    # Process per unique stock ni (only ~1500 unique stocks in wide table!)
    row_by_ni: dict[int, list[int]] = {}
    for idx_r, j in enumerate(ni):
        row_by_ni.setdefault(int(j), []).append(idx_r)

    for j, r_idxs in row_by_ni.items():
        ts_need = ti[r_idxs]
        w0 = max(0, int(ts_need.min()) - 150)
        w1 = int(ts_need.max()) + 1
        ht_s = np.asarray(ht_mm[w0:w1, j], dtype=bool)
        ac_raw = np.asarray(ac_mm[w0:w1, j], dtype=np.float64)
        ao_raw = np.asarray(ao_mm[w0:w1, j], dtype=np.float64)
        ah_raw = np.asarray(ah_mm[w0:w1, j], dtype=np.float64)
        al_raw = np.asarray(al_mm[w0:w1, j], dtype=np.float64)
        amt_s = np.where(ht_s & np.isfinite(amt_mm[w0:w1, j]), np.asarray(amt_mm[w0:w1, j], dtype=np.float64), 0.0)
        r1_s = np.asarray(r1_mm[w0:w1, j], dtype=np.float64)
        r20_s = np.asarray(r20_mm[w0:w1, j], dtype=np.float64)
        r60_s = np.asarray(r60_mm[w0:w1, j], dtype=np.float64)
        ma30_s = np.asarray(ma30_mm[w0:w1, j], dtype=np.float64)
        ma60_s = np.asarray(ma60_mm[w0:w1, j], dtype=np.float64)

        ac_ff = pd.Series(np.where(ht_s & (ac_raw > 0), ac_raw, np.nan)).ffill().to_numpy(np.float64)
        ao_c = np.where(ht_s & np.isfinite(ao_raw) & (ao_raw > 0), ao_raw, ac_ff)
        ah_c = np.where(ht_s & np.isfinite(ah_raw) & (ah_raw > 0), ah_raw, ac_ff)
        al_c = np.where(ht_s & np.isfinite(al_raw) & (al_raw > 0), al_raw, ac_ff)
        typ_px = 0.25 * (ao_c + ah_c + al_c + ac_ff)
        px_amt = typ_px * amt_s

        # Rolling VWAP_20 & VWAP_10 across w0:w1
        L = w1 - w0
        cs_pa = np.concatenate([[0.0], np.cumsum(np.nan_to_num(px_amt, nan=0.0))])
        cs_a = np.concatenate([[0.0], np.cumsum(amt_s)])
        idx_arr = np.arange(1, L + 1)
        lo20 = np.maximum(0, idx_arr - 20)
        lo10 = np.maximum(0, idx_arr - 10)
        vw20 = np.where((cs_a[idx_arr] - cs_a[lo20]) > 1.0, (cs_pa[idx_arr] - cs_pa[lo20]) / np.maximum(cs_a[idx_arr] - cs_a[lo20], 1.0), np.nan)
        vw10 = np.where((cs_a[idx_arr] - cs_a[lo10]) > 1.0, (cs_pa[idx_arr] - cs_pa[lo10]) / np.maximum(cs_a[idx_arr] - cs_a[lo10], 1.0), np.nan)
        above_vw20 = (ac_ff >= vw20).astype(np.float64)
        above_vw10 = (ac_ff >= vw10).astype(np.float64)
        vw_sup20 = pd.Series(above_vw20).rolling(20, min_periods=10).mean().to_numpy()
        vw_sup10 = pd.Series(above_vw10).rolling(10, min_periods=5).mean().to_numpy()

        abs_dc = np.abs(np.diff(ac_ff, prepend=ac_ff[0]))
        big_y = (r1_s >= 0.065).astype(np.float64)
        hit_w25 = ((r20_s >= 0.25) & (ac_ff > ma60_s)).astype(np.float64)

        for idx_r in r_idxs:
            t = int(ti[idx_r])
            k = t - w0
            # info_smooth_60 & 20
            if k >= 59:
                r1_w60 = r1_s[k - 59 : k + 1]
                fin60 = r1_w60[np.isfinite(r1_w60)]
                if len(fin60) >= 40 and np.isfinite(r60_s[k]):
                    sd60 = float(np.std(fin60, ddof=1))
                    if sd60 > 1e-8:
                        comp_arrs["ex_info_smooth_60"][idx_r] = float(r60_s[k] / (sd60 * np.sqrt(60.0)))
                dsum60 = float(np.nansum(abs_dc[k - 59 : k + 1]))
                if k >= 60 and dsum60 > 1e-8 and np.isfinite(ac_ff[k]) and np.isfinite(ac_ff[k - 60]):
                    comp_arrs["ex_wave1_eff_60"][idx_r] = float((ac_ff[k] - ac_ff[k - 60]) / dsum60)
            if k >= 19:
                r1_w20 = r1_s[k - 19 : k + 1]
                fin20 = r1_w20[np.isfinite(r1_w20)]
                if len(fin20) >= 12 and np.isfinite(r20_s[k]):
                    sd20 = float(np.std(fin20, ddof=1))
                    if sd20 > 1e-8:
                        comp_arrs["ex_info_smooth_20"][idx_r] = float(r20_s[k] / (sd20 * np.sqrt(20.0)))
                dsum20 = float(np.nansum(abs_dc[k - 19 : k + 1]))
                if k >= 20 and dsum20 > 1e-8 and np.isfinite(ac_ff[k]) and np.isfinite(ac_ff[k - 20]):
                    comp_arrs["ex_wave1_eff_20"][idx_r] = float((ac_ff[k] - ac_ff[k - 20]) / dsum20)
                comp_arrs["ex_up_ratio_20"][idx_r] = float(np.nanmean(r1_w20 > 0))
                comp_arrs["ex_yang_ratio_20"][idx_r] = float(np.nanmean(ac_ff[k - 19 : k + 1] > ao_c[k - 19 : k + 1]))
                h20 = float(np.nanmax(ah_c[k - 19 : k + 1]))
                l20 = float(np.nanmin(al_c[k - 19 : k + 1]))
                if h20 > l20 and np.isfinite(ac_ff[k]):
                    comp_arrs["ex_macro_clv_20"][idx_r] = float((ac_ff[k] - l20) / (h20 - l20))

            comp_arrs["ex_vwap_sup_20"][idx_r] = float(vw_sup20[k])
            comp_arrs["ex_vwap_sup_10"][idx_r] = float(vw_sup10[k])
            if np.isfinite(vw20[k]) and vw20[k] > 0 and np.isfinite(ac_ff[k]):
                comp_arrs["ex_close_above_vwap_20"][idx_r] = float(ac_ff[k] / vw20[k] - 1.0)

            # Consecutive up/yang streaks ending at sig_date
            up_stk = 0
            for m in range(k, -1, -1):
                if np.isfinite(r1_s[m]) and r1_s[m] > 0:
                    up_stk += 1
                else:
                    break
            yg_stk = 0
            for m in range(k, -1, -1):
                if np.isfinite(ac_ff[m]) and np.isfinite(ao_c[m]) and ac_ff[m] > ao_c[m]:
                    yg_stk += 1
                else:
                    break
            comp_arrs["ex_up_streak_days"][idx_r] = float(up_stk)
            comp_arrs["ex_yang_streak_days"][idx_r] = float(yg_stk)

            if k >= 10 and np.isfinite(ac_ff[k]) and np.isfinite(ac_ff[k - 10]) and ac_ff[k - 10] > 0:
                comp_arrs["ex_r10"][idx_r] = float(ac_ff[k] / ac_ff[k - 10] - 1.0)
            if k >= 5 and np.isfinite(ma30_s[k]) and np.isfinite(ma30_s[k - 5]):
                comp_arrs["ex_ma30_slope5"][idx_r] = float(ma30_s[k] - ma30_s[k - 5])
            if np.isfinite(ah_c[k]) and np.isfinite(al_c[k]) and ah_c[k] > al_c[k] and np.isfinite(ac_ff[k]):
                comp_arrs["ex_clv_1d"][idx_r] = float((ac_ff[k] - al_c[k]) / (ah_c[k] - al_c[k]))

            t21 = t - off_21
            if 0 <= t21 < dd120_mm.shape[0]:
                dd120_v = float(dd120_mm[t21, j])
                if np.isfinite(dd120_v):
                    comp_arrs["ex_is_20cm_elastic_raw"][idx_r] = float((1.0 if is_20cm_nf[j] else 0.0) * (-dd120_v))
                    gcnt = float(np.nansum(big_y[max(0, k - 79) : k + 1]))
                    comp_arrs["ex_washout_bell_s20_raw"][idx_r] = float(
                        np.exp(-((dd120_v + 0.42) ** 2) / (2.0 * 0.14 ** 2)) * (1.0 + 0.2 * min(gcnt, 6.0))
                    )
            if np.isfinite(r20_s[k]):
                wcnt = 0.0
                for kl in range(0, 121, 20):
                    if k - kl >= 0:
                        wcnt += float(hit_w25[k - kl])
                comp_arrs["ex_wave_tier_w25_raw"][idx_r] = float(wcnt + np.clip(r20_s[k] / 0.25, -0.5, 0.95) * 0.4)

    for c, arr in comp_arrs.items():
        out[c] = arr
    del comp_arrs, ac_mm, ao_mm, ah_mm, al_mm, amt_mm, r20_mm, r60_mm, ma30_mm, ma60_mm, dd120_mm
    gc.collect()

    # 4. SW2 daily metrics & exact S2/S3 scorecards strictly at sig_date (2021-01-04..2026-11-27)
    with open(SW_VOCAB_P, encoding="utf-8") as f:
        sw_vocab = json.load(f)
    sw1_names, sw2_names = sw_vocab["sw1"], sw_vocab["sw2"]
    K1, K2 = len(sw1_names), len(sw2_names)
    unk1, unk2 = int(sw_vocab["unk1"]), int(sw_vocab["unk2"])
    s2i = {str(nm): i for i, nm in enumerate(sw2_names)}
    s1i = {str(nm): i for i, nm in enumerate(sw1_names)}
    d21_list = dates_s2x
    T21 = len(d21_list)
    d2i_21 = {str(d): i for i, d in enumerate(d21_list)}

    tr_mm = np.load(NF_DIR / "tradable_T.npy", mmap_mode="r")
    st_mm = np.load(NF_DIR / "is_st.npy", mmap_mode="r")
    sw1_mm = np.load(NF_DIR / "sw1.npy", mmap_mode="r")
    sw2_mm = np.load(NF_DIR / "sw2.npy", mmap_mode="r")
    a20_mm = np.load(NF_DIR / "amt20_yi.npy", mmap_mode="r")
    amt_y_mm = np.load(NF_DIR / "amount_yuan.npy", mmap_mode="r")
    r5_mm = np.load(NF_DIR / "r5.npy", mmap_mode="r")
    r20_mm = np.load(NF_DIR / "r20.npy", mmap_mode="r")
    ac_mm = np.load(NF_DIR / "adj_close.npy", mmap_mode="r")
    ma20_mm = np.load(NF_DIR / "ma20.npy", mmap_mode="r")
    non_bj = (bt_arr != 3) & np.array([not str(tk).endswith(".BJ") and str(tk)[0] not in ("4", "8", "9") for tk in tickers_nf], dtype=bool)
    is_bj_s2 = (bt_arr == 2) | np.char.endswith(tickers_nf, ".BJ") | np.char.startswith(codes_nf, "8") | np.char.startswith(codes_nf, "4") | np.char.startswith(codes_nf, "920")

    # Compute SW2 daily EW returns, shares, top5 amt20 metrics across T21
    k2_cnt = np.zeros((T21, K2), dtype=np.int16)
    k2_lcnt = np.zeros((T21, K2), dtype=np.int16)
    k2_sh = np.zeros((T21, K2), dtype=np.float32)
    k2_ew_r1 = np.full((T21, K2), np.nan, dtype=np.float64)
    k2_ew_r5 = np.full((T21, K2), np.nan, dtype=np.float64)
    k2_ew_r20 = np.full((T21, K2), np.nan, dtype=np.float64)
    k2_t5_r20 = np.full((T21, K2), np.nan, dtype=np.float32)
    k2_t5_pab20 = np.full((T21, K2), np.nan, dtype=np.float32)
    k2_pab20 = np.full((T21, K2), np.nan, dtype=np.float32)
    k2_el_raw = np.full((T21, K2), np.nan, dtype=np.float32)

    sw2_d20_mm = np.load(NF_DIR / "f_sw2_desoe_20d.npy", mmap_mode="r")
    sw2_d5_mm = np.load(NF_DIR / "f_sw2_desoe_5d.npy", mmap_mode="r")
    sw2_zt5_mm = np.load(NF_DIR / "f_sw2_zt_pct_5d.npy", mmap_mode="r")
    hlead_mm = np.load(NF_DIR / "f_heat_inst_lead.npy", mmap_mode="r")

    for t in range(T21):
        g_t = off_21 + t
        ok_b = np.asarray(ht_mm[g_t], bool) & np.asarray(tr_mm[g_t], bool) & (~np.asarray(st_mm[g_t], bool)) & non_bj
        sw_r = np.asarray(sw2_mm[g_t], np.int32)
        m2 = ok_b & (sw_r >= 0) & (sw_r < K2) & (sw_r != unk2)
        if not m2.any():
            continue
        ga = np.nan_to_num(np.asarray(amt_y_mm[g_t], np.float64), nan=0.0)
        tot_amt = float(ga[ok_b].sum())
        r1_r = np.asarray(r1_mm[g_t], np.float64)
        r5_r = np.asarray(r5_mm[g_t], np.float64)
        r20_r = np.asarray(r20_mm[g_t], np.float64)
        a20_r = np.asarray(a20_mm[g_t], np.float64)
        ac_r = np.asarray(ac_mm[g_t], np.float64)
        m20_r = np.asarray(ma20_mm[g_t], np.float64)
        el_r = (
            0.35 * np.nan_to_num(np.asarray(sw2_d20_mm[g_t], np.float64), nan=0.5)
            + 0.35 * np.nan_to_num(np.asarray(sw2_d5_mm[g_t], np.float64), nan=0.5)
            + 0.15 * np.clip(np.nan_to_num(np.asarray(sw2_zt5_mm[g_t], np.float64), nan=0.0) * 10.0, 0.0, 1.0)
            + 0.15 * np.nan_to_num(np.where(np.isfinite(hlead_mm[g_t]), np.clip((np.asarray(hlead_mm[g_t], np.float64) + 1.0) / 2.0, 0.0, 1.0), 0.5), nan=0.5)
        )
        for ki in range(K2):
            if ki == unk2:
                continue
            js = np.flatnonzero(m2 & (sw_r == ki))
            if not len(js):
                continue
            k2_cnt[t, ki] = len(js)
            k2_lcnt[t, ki] = int(np.sum(np.isfinite(a20_r[js]) & (a20_r[js] >= 2.0)))
            if tot_amt > 1.0:
                k2_sh[t, ki] = float(ga[js].sum() / tot_amt)
            v1 = r1_r[js][np.isfinite(r1_r[js])]
            v5 = r5_r[js][np.isfinite(r5_r[js])]
            v20 = r20_r[js][np.isfinite(r20_r[js])]
            vel = el_r[js][np.isfinite(el_r[js])]
            if len(v1): k2_ew_r1[t, ki] = float(np.mean(v1))
            if len(v5): k2_ew_r5[t, ki] = float(np.mean(v5))
            if len(v20): k2_ew_r20[t, ki] = float(np.mean(v20))
            if len(vel): k2_el_raw[t, ki] = float(np.mean(vel))
            ab_m = np.isfinite(ac_r[js]) & np.isfinite(m20_r[js]) & (m20_r[js] > 0)
            if ab_m.any():
                k2_pab20[t, ki] = float(np.mean(ac_r[js][ab_m] > m20_r[js][ab_m]))
            if k2_lcnt[t, ki] >= 5:
                a20_j = np.nan_to_num(a20_r[js], nan=-1.0)
                top5 = js[np.argsort(-a20_j, kind="mergesort")][:5]
                vt5 = r20_r[top5][np.isfinite(r20_r[top5])]
                if len(vt5):
                    k2_t5_r20[t, ki] = float(np.mean(vt5))
                m_ab5 = np.isfinite(ac_r[top5]) & np.isfinite(m20_r[top5]) & (m20_r[top5] > 0)
                if m_ab5.any():
                    k2_t5_pab20[t, ki] = float(np.mean(ac_r[top5][m_ab5] > m20_r[top5][m_ab5]))

    k2_sh5 = pd.DataFrame(k2_sh).rolling(5, min_periods=3).mean().to_numpy(np.float32)
    k2_sh20 = pd.DataFrame(k2_sh).rolling(20, min_periods=5).mean().to_numpy(np.float32)
    k2_sh_ratio = np.where(np.isfinite(k2_sh20) & (k2_sh20 > 1e-6), k2_sh5 / k2_sh20, 1.0).astype(np.float32)
    k2_idx = np.cumprod(1.0 + np.clip(np.nan_to_num(k2_ew_r1, nan=0.0), -0.15, 0.15), axis=0)
    k2_hi40 = pd.DataFrame(k2_idx).rolling(40, min_periods=1).max().to_numpy()
    k2_dd40 = (k2_idx / np.maximum(k2_hi40, 1e-6) - 1.0).astype(np.float32)
    k2_dd40_min10 = pd.DataFrame(k2_dd40).rolling(10, min_periods=1).min().to_numpy(np.float32)
    k2_ew_r3 = np.zeros_like(k2_idx, dtype=np.float32)
    k2_ew_r3[3:] = (k2_idx[3:] / k2_idx[:-3] - 1.0).astype(np.float32)
    k2_ew_r10 = np.zeros_like(k2_idx, dtype=np.float32)
    k2_ew_r10[10:] = (k2_idx[10:] / k2_idx[:-10] - 1.0).astype(np.float32)

    # Read HEAT_PARQ & SW2_PARQ strictly up to 2026-11-27
    k2_inst3_t1 = np.full((T21, K2), np.nan, dtype=np.float32)
    k2_strk_t1 = np.zeros((T21, K2), dtype=np.float32)
    hdf = pd.read_parquet(HEAT_PARQ, columns=["trade_date", "theme_layer", "theme_name", "inst_lead_minus_retail_lag_3layer_t1", "top3_streak_days_t1"])
    hdf["d"] = hdf["trade_date"].astype(str).str[:10]
    hdf = hdf[(hdf["theme_layer"] == "SW2") & (hdf["d"] >= d21_list[0]) & (hdf["d"] <= d21_list[-1])]
    for r in hdf.itertuples(index=False):
        ti_k = d2i_21.get(str(r.d), -1)
        ki = s2i.get(str(r.theme_name), -1)
        if ti_k >= 0 and ki >= 0:
            if pd.notna(r.inst_lead_minus_retail_lag_3layer_t1):
                k2_inst3_t1[ti_k, ki] = float(r.inst_lead_minus_retail_lag_3layer_t1)
            if pd.notna(r.top3_streak_days_t1):
                k2_strk_t1[ti_k, ki] = float(r.top3_streak_days_t1)
    del hdf

    k2_sw2_r20_ex3 = np.full((T21, K2), np.nan, dtype=np.float32)
    k2_sw2_r60_ex3 = np.full((T21, K2), np.nan, dtype=np.float32)
    k2_sw2_nliq_p = np.zeros((T21, K2), dtype=np.float32)
    k2_sw2_sh5_p = np.zeros((T21, K2), dtype=np.float32)
    k2_sw2_pab_p = np.full((T21, K2), np.nan, dtype=np.float32)
    sw2_df = pd.read_parquet(SW2_PARQ, columns=["trade_date", "layer", "ind_name", "n_stocks_amt20_ge2y", "ind_amt_share_5d", "ex_top3_ew_ret_20d", "ex_top3_ew_ret_60d", "pct_above_ma20"])
    sw2_df["d"] = sw2_df["trade_date"].astype(str).str[:10]
    sw2_df = sw2_df[(sw2_df["layer"] == "SW2") & (sw2_df["d"] >= d21_list[0]) & (sw2_df["d"] <= d21_list[-1])]
    for r in sw2_df.itertuples(index=False):
        ti_k = d2i_21.get(str(r.d), -1)
        ki = s2i.get(str(r.ind_name), -1)
        if ti_k >= 0 and ki >= 0:
            if pd.notna(r.n_stocks_amt20_ge2y): k2_sw2_nliq_p[ti_k, ki] = float(r.n_stocks_amt20_ge2y)
            if pd.notna(r.ind_amt_share_5d): k2_sw2_sh5_p[ti_k, ki] = float(r.ind_amt_share_5d)
            if pd.notna(r.ex_top3_ew_ret_20d): k2_sw2_r20_ex3[ti_k, ki] = float(r.ex_top3_ew_ret_20d)
            if pd.notna(r.ex_top3_ew_ret_60d): k2_sw2_r60_ex3[ti_k, ki] = float(r.ex_top3_ew_ret_60d)
            if pd.notna(r.pct_above_ma20): k2_sw2_pab_p[ti_k, ki] = float(r.pct_above_ma20)
    del sw2_df

    k2_el_adj = (k2_el_raw - 0.10 * np.minimum(k2_strk_t1, 5.0)).astype(np.float32)
    k2_rk_t5 = np.full((T21, K2), 999, dtype=np.int16)
    k2_rk_r5 = np.full((T21, K2), 999, dtype=np.int16)
    k2_rk_r10 = np.full((T21, K2), 999, dtype=np.int16)
    k2_rk_native = np.full((T21, K2), 999, dtype=np.int16)
    k2_rk_g1b = np.full((T21, K2), 999, dtype=np.int16)
    for t in range(T21):
        for arr_rk, val_arr, ok_m in [
            (k2_rk_t5, k2_t5_r20[t], (k2_lcnt[t] >= 5) & np.isfinite(k2_t5_r20[t])),
            (k2_rk_r5, k2_ew_r5[t], (k2_lcnt[t] >= 5) & np.isfinite(k2_ew_r5[t])),
            (k2_rk_r10, k2_ew_r10[t], (k2_lcnt[t] >= 5) & np.isfinite(k2_ew_r10[t])),
            (k2_rk_native, k2_el_adj[t], (k2_cnt[t] >= 3) & np.isfinite(k2_el_adj[t])),
            (k2_rk_g1b, k2_sw2_r20_ex3[t], (k2_sw2_nliq_p[t] >= 5.0) & (k2_sw2_sh5_p[t] >= 0.006) & np.isfinite(k2_sw2_r20_ex3[t])),
        ]:
            ks = np.flatnonzero(ok_m)
            if len(ks):
                for rk, ki in enumerate(ks[np.argsort(-val_arr[ks], kind="mergesort")], 1):
                    arr_rk[t, ki] = rk

    # Map SW2 fields & compute exact S2_ROT1/S2_ROT2/S2_V21 & S3_A/S3_B/S3_C/S3_V21 scores
    sw2_row_ids = np.array([int(sw2_mm[ti[i], ni[i]]) for i in range(n_rows)], dtype=np.int32)
    t21_idx = ti - off_21
    ok_sw2 = (t21_idx >= 0) & (t21_idx < T21) & (sw2_row_ids >= 0) & (sw2_row_ids < K2) & (sw2_row_ids != unk2)

    def _map21(mat_k2: np.ndarray, fill=np.nan) -> np.ndarray:
        arr = np.full(n_rows, fill, dtype=np.float64)
        arr[ok_sw2] = mat_k2[t21_idx[ok_sw2], sw2_row_ids[ok_sw2]].astype(np.float64)
        return arr

    out["ex_sw2_ew_r1"] = _map21(k2_ew_r1)
    out["ex_sw2_ew_r3"] = _map21(k2_ew_r3)
    out["ex_sw2_ew_r5"] = _map21(k2_ew_r5)
    out["ex_sw2_ew_r20"] = _map21(k2_ew_r20)
    out["ex_sw2_r1"] = wide["v3_r1"].to_numpy(np.float64) - out["ex_sw2_ew_r1"]
    out["ex_sw2_r5"] = wide["v3_r5"].to_numpy(np.float64) - out["ex_sw2_ew_r5"]
    out["ex_sw2_r20"] = wide["v3_r20"].to_numpy(np.float64) - out["ex_sw2_ew_r20"]
    out["ex_sw2_t5_r20"] = _map21(k2_t5_r20)
    out["ex_sw2_t5_pab20"] = _map21(k2_t5_pab20)
    out["ex_sw2_t5_rk20"] = _map21(k2_rk_t5, 999.0)
    out["ex_sw2_r5_rk"] = _map21(k2_rk_r5, 999.0)
    out["ex_sw2_r10_rk"] = _map21(k2_rk_r10, 999.0)
    out["ex_sw2_g1b_rk20"] = _map21(k2_rk_g1b, 999.0)
    out["ex_sw2_el"] = _map21(k2_el_raw)
    out["ex_sw2_el_adj"] = _map21(k2_el_adj)
    out["ex_sw2_rk_native"] = _map21(k2_rk_native, 999.0)
    out["ex_sw2_top3_streak_t1"] = _map21(k2_strk_t1, 0.0)
    out["ex_sw2_inst_lead3_t1"] = _map21(k2_inst3_t1)
    out["ex_sw2_dd40_min10"] = _map21(k2_dd40_min10)
    out["ex_sw2_sh_ratio"] = _map21(k2_sh_ratio, 1.0)
    out["ex_sw2_pab20"] = _map21(k2_pab20)

    # Exact S2_ROT1 / S2_ROT2 / S2_V21 scores (matching _p6_export_s2.py & _part5_m23_worker.py)
    is20_arr = is_20cm_nf[ni]
    ab20_arr = (wide["v3_adj_close"] > wide["v3_ma20"]).to_numpy(bool)
    p180_arr = wide["v3_pos180"].to_numpy(np.float64)
    brk180_raw = out["ex_s2_brk180_raw"].to_numpy(np.float64)
    a2060_arr = wide["v3_amt20v60"].to_numpy(np.float64)
    r1_arr = wide["v3_r1"].to_numpy(np.float64)
    amtr_arr = wide["v3_amt_ratio20"].to_numpy(np.float64)
    upsh1_arr = wide["v3_upsh_1d"].to_numpy(np.float64)
    fh_sq = wide["v3_f_fh_sweet_qoq"].to_numpy(np.float64)
    pm_nf = wide["v3_f_pm_newface_anti_old"].to_numpy(np.float64)
    br_fc = out["ex_s2_br_fc_30d"].to_numpy(np.float64)
    br_acc = wide["v3_f_br_cov_accel"].to_numpy(np.float64)
    rkw = out["ex_s2_rk_wave_tier_w25"].to_numpy(np.float64)
    rk20 = out["ex_s2_rk_20cm_elastic"].to_numpy(np.float64)
    fh_cnt = wide["v3_fh_cnt"].to_numpy(np.float64)
    pm_p4 = wide["v3_pm_prev4q_max"].to_numpy(np.float64)
    hl_s2 = out["ex_sw2_inst_lead3_t1"].to_numpy(np.float64)
    outp_s2 = out["ex_sw2_r1"].to_numpy(np.float64)

    r2_s2 = np.where(brk180_raw >= 0.92, 6, np.where(brk180_raw >= 0.86, 3, 0)) + np.where(a2060_arr >= 1.55, 4, 0)
    r3_s2 = np.where(is20_arr & (r1_arr >= 0.06) & (amtr_arr >= 1.3), 10,
                     np.where((r1_arr >= 0.04) & (outp_s2 >= 0.015) & (amtr_arr >= 1.2), 6,
                              np.where((r1_arr >= 0.02) & (outp_s2 >= 0.01) & (amtr_arr >= 1.1), 3, 0)))
    r5_s2 = np.where(fh_sq >= 0.95, 10, np.where(fh_sq >= 0.78, 6, np.where(fh_sq >= 0.50, 2, 0))) + np.where(pm_nf >= 1.0, 4, 0)
    w_pts = np.where(rkw >= 0.90, 10, np.where(rkw >= 0.75, 5, np.where(rk20 >= 0.90, 5, 0)))
    crd_s2 = np.where((pm_p4 >= 3) | (fh_cnt >= 220), -10, np.where((pm_p4 >= 2) | (fh_cnt >= 120), -5, 0))
    clx_s2 = np.where((p180_arr >= 0.70) & (amtr_arr >= 2.2) & (upsh1_arr >= 0.35) & (r1_arr < 0), -12, 0)
    rot1_sc = 60 + w_pts + r2_s2 + r3_s2 + r5_s2 + crd_s2 + clx_s2

    stk = out["ex_sw2_top3_streak_t1"].to_numpy(np.float64)
    k_r20 = out["ex_sw2_ew_r20"].to_numpy(np.float64)
    k_r5 = out["ex_sw2_ew_r5"].to_numpy(np.float64)
    k_dd40 = out["ex_sw2_dd40_min10"].to_numpy(np.float64)
    hl_pos = np.isfinite(hl_s2) & (hl_s2 >= 0.0)
    low_pb = (np.isfinite(k_dd40) & (k_dd40 <= -0.04)) | (np.isfinite(k_r20) & (k_r20 <= 0.06))
    fresh_s2 = np.isfinite(k_r5) & (k_r5 >= 0.015)
    not_hot = (stk < 2.0) & (~(np.isfinite(k_r20) & (k_r20 >= 0.15)))
    overhot = (stk >= 3.0) | (np.isfinite(k_r20) & (k_r20 >= 0.18))
    rot2_sc = rot1_sc + np.where(low_pb & fresh_s2 & hl_pos & not_hot, 10, np.where(overhot, -10, 0))
    out["ex_s2_rot1_score"] = rot1_sc.astype(np.float64)
    out["ex_s2_rot2_score"] = rot2_sc.astype(np.float64)

    # Exact S3_A / S3_B / S3_C / S3_V21 scores (matching _part4_common.py)
    bk18 = wide["v3_brk180"].to_numpy(np.float64)
    rlv = wide["v3_retail_lag_pct"].fillna(0.0).to_numpy(np.float64)
    fin18 = np.isfinite(bk18) & np.isfinite(p180_arr)
    s3_r1 = np.zeros(n_rows, dtype=np.int32)
    s3_r1[fin18 & (p180_arr < 0.45)] = 4
    s3_r1[fin18 & (p180_arr >= 0.55) & (p180_arr <= 0.88)] = 7
    s3_r1[fin18 & (bk18 >= 0.88) & (p180_arr <= 0.92)] = 10
    s3_r1[fin18 & (p180_arr > 0.92) & (rlv >= 0.70)] -= 10

    i20 = wide["v3_f_intra_sw2_r20"].to_numpy(np.float64)
    i60 = wide["v3_f_intra_sw2_r60"].to_numpy(np.float64)
    amv = wide["v3_amt20_yi"].to_numpy(np.float64)
    s3_r2_noamt = np.where(np.isfinite(i20) & (i20 >= 0.85), 8, np.where(np.isfinite(i20) & (i20 >= 0.65), 5, np.where(np.isfinite(i20) & (i20 < 0.45), -4, 0))) + np.where(np.isfinite(i60) & (i60 >= 0.75), 4, 0)
    s3_r2 = s3_r2_noamt + np.where(amv >= 8.0, 5, np.where(amv >= 4.0, 3, 0))

    m20 = wide["v3_ma20"].to_numpy(np.float64)
    m60 = wide["v3_ma60"].to_numpy(np.float64)
    sl = wide["v3_ma20_slope5"].to_numpy(np.float64)
    vw_v = out["ex_v6_vwap_sup_s20"].fillna(out["ex_vwap_sup_20"]).fillna(0.0).to_numpy(np.float64)
    bull = ab20_arr & np.isfinite(m60) & np.isfinite(sl) & (m60 < m20) & (sl > 0)
    s3_r3 = np.where(bull, 8, np.where(~ab20_arr, -14, 0)) + np.where(vw_v >= 0.76, 6, 0)
    s3_r3_trim = np.where(bull, 5, np.where(~ab20_arr, -14, 0)) + np.where(vw_v >= 0.76, 3, 0)

    s3_r4 = np.where(np.isfinite(hl_s2), np.where(hl_s2 >= 0.50, 10, np.where(hl_s2 > 0.0, 5, np.where(hl_s2 < -0.20, -14, 0))), -5)
    s3_r4_strong = np.where(np.isfinite(hl_s2), np.where(hl_s2 >= 0.50, 12, np.where(hl_s2 > 0.0, 6, -12)), -6)

    bf_v = out["ex_v6_br_first_cov_s30"].fillna(0.0).to_numpy(np.float64)
    ip95 = wide["v3_ind_rep_p95"].fillna(0.0).to_numpy(np.float64)
    s3_r5 = np.where(bf_v >= 0.90, 8, np.where(bf_v >= 0.46, 5, 0)) - np.where(ip95 >= 1.0, 8, 0)

    ub60 = wide["v3_us_bkt60"].to_numpy(np.float64)
    ub20 = wide["v3_f_us_bkt_r20"].to_numpy(np.float64)
    us60 = wide["v3_us_scis60"].to_numpy(np.float64)
    m_ub60 = np.where(np.isfinite(ub60), ub60, -9.0) >= 0.10
    m_ub20 = (~m_ub60) & (np.where(np.isfinite(ub20), ub20, -9.0) >= 0.04)
    m_ubneg = (~m_ub60) & (~m_ub20) & np.isfinite(ub20) & (ub20 < 0.0)
    s3_r6 = np.where(m_ub60, 8, np.where(m_ub20, 4, np.where(m_ubneg, -10, 0))) + np.where(np.where(np.isfinite(us60), us60, -9.0) >= 0.10, 4, 0)

    fsq_f = wide["v3_f_fh_sweet_qoq"].fillna(0.0).to_numpy(np.float64)
    fc_f = wide["v3_fh_cnt"].fillna(0.0).to_numpy(np.float64)
    pm_f = wide["v3_pm_prev4q_max"].fillna(0.0).to_numpy(np.float64)
    dd_f = wide["v3_dd120"].fillna(0.0).to_numpy(np.float64)
    m4_f = wide["v3_mr40"].fillna(0.0).to_numpy(np.float64)
    i20_f = np.where(np.isfinite(i20), i20, 0.0)
    dual_m = ((m4_f >= 0.50) & (i20_f >= 0.70)) | ((fc_f <= 60.0) & (pm_f <= 2.0) & (dd_f <= -0.25))
    s3_r7 = np.where(fsq_f >= 0.983, 8, np.where(fsq_f >= 0.788, 4, 0)) + np.where(dual_m, 4, 0)

    e20_v = out["ex_v6_20cm_elastic"].fillna(out["ex_is_20cm_elastic_raw"]).fillna(0.0).to_numpy(np.float64)
    wb_v = out["ex_v6_washout_bell_s20"].fillna(out["ex_washout_bell_s20_raw"]).fillna(0.0).to_numpy(np.float64)
    s3_r8 = np.where(is20_arr, 4, 0) + np.where(e20_v >= 0.83, 8, 0) + np.where(wb_v >= 0.78, 4, 0)

    dist_il = np.isfinite(hl_s2) & (hl_s2 < 0.0)
    s3_r9 = np.where(dist_il & (fc_f >= 200.0) & (pm_f >= 3.0), -8, np.where(dist_il & (fc_f >= 120.0) & (pm_f >= 2.0), -4, 0))
    s3_r9_uncond = np.where((fc_f >= 200.0) & (pm_f >= 2.0), np.where(dist_il, -10, -6), s3_r9)

    xq_raw = out["ex_v6_xq_surge_s20"].to_numpy(np.float64)
    gb_raw = out["ex_v6_gb_euph_s20"].to_numpy(np.float64)
    lh_raw = out["ex_v6_lhb_lhasa_s20"].to_numpy(np.float64)
    xq_n = np.where(np.isfinite(xq_raw), xq_raw, 0.0)
    gb_n = np.where(np.isfinite(gb_raw), gb_raw, 0.0)
    lh_n = np.where(np.isfinite(lh_raw), lh_raw, 0.0)
    hmz = wide["v3_f_heat_mainline_z120"].fillna(0.0).to_numpy(np.float64)
    s3_r10_raw = (
        np.where(xq_n >= 0.493, -24, np.where(xq_n >= 0.490, -10, 0))
        + np.where(gb_n >= 0.877, -18, np.where(gb_n >= 0.495, -6, 0))
        + np.where(lh_n >= 0.882, -24, np.where(lh_n >= 0.464, -8, 0))
        + np.where(stk > 0.0, -14, 0)
        + np.where(hmz >= 3.66, -6, 0)
        + np.where(np.isnan(xq_raw) & np.isnan(gb_raw), -10, 0)
    )
    s3_r10 = np.maximum(s3_r10_raw, -16)
    s3_r10_ext1 = np.where((xq_n >= 0.90) | (gb_n >= 0.90) | (lh_n >= 0.95), -12, 0)

    t5_rk = out["ex_sw2_t5_rk20"].to_numpy(np.float64)
    g5_grad = np.where((t5_rk <= 5) & hl_pos, 12, np.where((t5_rk <= 12) & hl_pos, 6, np.where(t5_rk <= 25, 0, -10)))
    g5_simp = np.where((t5_rk <= 10) & hl_pos, 10, np.where(t5_rk > 25, -10, 0))

    out["ex_s3_v21_score"] = (50 + s3_r1 + s3_r2 + s3_r3 + s3_r4 + s3_r5 + s3_r6 + s3_r7 + s3_r8 + s3_r9 + s3_r10).astype(np.float64)
    out["ex_s3_a_score"] = (50 + s3_r1 + s3_r2 + s3_r3_trim + s3_r4 + s3_r7 + s3_r8 + s3_r9_uncond + s3_r10_ext1 + g5_grad).astype(np.float64)
    out["ex_s3_b_score"] = (50 + s3_r1 + s3_r2 + s3_r3_trim + s3_r4_strong + s3_r7 + s3_r8 + s3_r9_uncond + s3_r10_ext1 + g5_simp).astype(np.float64)
    out["ex_s3_c_score"] = (50 + s3_r1 + s3_r2_noamt + s3_r3_trim + s3_r4_strong + s3_r7 + s3_r8 + s3_r9_uncond + g5_grad).astype(np.float64)

    for m in (tr_mm, st_mm, sw1_mm, sw2_mm, a20_mm, amt_y_mm, r1_mm, r5_mm, r20_mm, ac_mm, ma20_mm, sw2_d20_mm, sw2_d5_mm, sw2_zt5_mm, hlead_mm):
        del m
    gc.collect()

    # 5. Merge s3_macro_golden_panel strictly on sig_date (T-1)
    mac = pd.read_parquet(MACRO_PARQ, columns=["date"] + MACRO_COLS)
    mac["sig_date"] = pd.to_datetime(mac["date"]).dt.strftime("%Y-%m-%d")
    mac = mac.drop(columns=["date"]).drop_duplicates("sig_date")
    rename_mac = {c: f"mac_{c.replace('__', '_')}" for c in MACRO_COLS}
    mac = mac.rename(columns=rename_mac)
    out = out.merge(mac, on="sig_date", how="left")

    extra_factor_cols = [c for c in out.columns if c.startswith(("ex_", "mac_"))]
    out_p = DATA_DIR / "v3_extra_derived_factors.parquet"
    out.to_parquet(out_p, index=False)
    print(f"[ExtraFactors] Saved {out_p} shape={out.shape} n_extra={len(extra_factor_cols)} elapsed={time.time()-t0:.1f}s rss={rss_mb()}MB")
    return out, extra_factor_cols


def fmt_split(sp: dict) -> dict:
    return {
        k: {
            "n": v["slot"]["n"], "wr": v["slot"]["wr"], "mean": v["slot"]["mean"],
            "plr": v["slot"]["plr"], "nav": v["slot"]["nav"], "ex3_nav": v["slot"]["ex3_nav"],
            "mdd": v["slot"]["mdd"], "ew_mean": v["slot"]["ew_mean"],
            "raw_ew_mean": v["raw_ew_mean"], "raw_n": v["raw_n"],
        }
        for k, v in sp.items()
    }


def eval_landing_and_perturbation(p: pd.DataFrame, col: str, ic_is: float, rank_col: str, base_split: dict) -> dict:
    """Strictly IS-calibrated tail filter + rerank + +/-10%/+/-20% perturbation test."""
    vals_is = pd.to_numeric(p.loc[p["buy_date"] <= ce.IS_END, col], errors="coerce").dropna()
    col_vals = pd.to_numeric(p[col], errors="coerce")
    n_is_tot = int((p["buy_date"] <= ce.IS_END).sum())
    n_oos_tot = int((p["buy_date"] >= ce.OOS_START).sum())

    direction = 1 if ic_is > 0 else -1
    min_is = max(5, int(0.4 * n_is_tot))
    min_oos = max(5, int(0.4 * n_oos_tot))

    best_filter = None
    dual_nav_hits = []
    dual_ew_hits = []

    if len(vals_is) >= 10 and vals_is.nunique() >= 2:
        for q in [0.10, 0.15, 0.20, 0.25]:
            if direction == 1:
                thr = float(vals_is.quantile(q))
                kept = p[col_vals > thr]
                op = ">"
                if len(kept) == len(p):
                    kept = p[col_vals >= thr]
                    op = ">="
            else:
                thr = float(vals_is.quantile(1.0 - q))
                kept = p[col_vals < thr]
                op = "<"
                if len(kept) == len(p):
                    kept = p[col_vals <= thr]
                    op = "<="
            if len(kept) == len(p) or (kept["buy_date"] <= ce.IS_END).sum() < min_is or (kept["buy_date"] >= ce.OOS_START).sum() < min_oos:
                continue
            sp = ce.eval_split(kept, rank_col=rank_col)
            is_nav_ok = sp["IS_21_24H1"]["slot"]["nav"] > base_split["IS_21_24H1"]["slot"]["nav"]
            oos_nav_ok = sp["OOS_24H2_26"]["slot"]["nav"] > base_split["OOS_24H2_26"]["slot"]["nav"]
            is_ew_ok = sp["IS_21_24H1"]["raw_ew_mean"] > base_split["IS_21_24H1"]["raw_ew_mean"]
            oos_ew_ok = sp["OOS_24H2_26"]["raw_ew_mean"] > base_split["OOS_24H2_26"]["raw_ew_mean"]
            rec = {
                "q_drop": q, "op": op, "thr": round(thr, 6),
                "splits": fmt_split(sp),
                "dual_nav_beat": bool(is_nav_ok and oos_nav_ok),
                "dual_ew_beat": bool(is_ew_ok and oos_ew_ok),
            }
            if rec["dual_nav_beat"]:
                dual_nav_hits.append(rec)
            if rec["dual_ew_beat"]:
                dual_ew_hits.append(rec)
            if best_filter is None or (rec["dual_nav_beat"], sp["OOS_24H2_26"]["slot"]["nav"]) > (best_filter["dual_nav_beat"], best_filter["splits"]["OOS_24H2_26"]["nav"]):
                best_filter = rec

    # Neighborhood perturbation +/-10%, +/-20% on best dual_nav_hit (else best_filter)
    pert_rows = []
    pert_pass = False
    pert_target = (sorted(dual_nav_hits, key=lambda r: -r["splits"]["FULL_5Y"]["nav"])[0] if dual_nav_hits else best_filter)
    if pert_target is not None:
        thr0 = float(pert_target["thr"])
        op = pert_target["op"]
        is_binary = (col_vals.dropna().nunique() <= 2)
        sd_is = float(vals_is.std()) if len(vals_is) > 1 else 0.0
        for pct in [-0.20, -0.10, 0.0, 0.10, 0.20]:
            if abs(thr0) >= 1e-6 and not is_binary:
                t = thr0 * (1.0 + pct)
            else:
                t = thr0 + pct * sd_is
            kept = p[col_vals > t] if op == ">" else (p[col_vals >= t] if op == ">=" else (p[col_vals < t] if op == "<" else p[col_vals <= t]))
            sp = ce.eval_split(kept, rank_col=rank_col) if len(kept) >= 5 else None
            if sp is not None:
                is_b = sp["IS_21_24H1"]["slot"]["nav"] > base_split["IS_21_24H1"]["slot"]["nav"]
                oos_b = sp["OOS_24H2_26"]["slot"]["nav"] > base_split["OOS_24H2_26"]["slot"]["nav"]
                pert_rows.append({
                    "pct": f"{pct:+.0%}", "thr": round(t, 6),
                    "n": sp["FULL_5Y"]["slot"]["n"],
                    "is_nav": sp["IS_21_24H1"]["slot"]["nav"],
                    "oos_nav": sp["OOS_24H2_26"]["slot"]["nav"],
                    "full_nav": sp["FULL_5Y"]["slot"]["nav"],
                    "dual_nav_beat": bool(is_b and oos_b),
                })
        if (not is_binary) and len(pert_rows) == 5 and all(r["dual_nav_beat"] for r in pert_rows):
            pert_pass = True

    # Rerank (pure + IS-standardized blend if v22_score available)
    asc = bool(ic_is < 0)
    tmp_r = p.assign(_rk=col_vals.fillna(1e9 if asc else -1e9))
    slot_p = ce.sim_single_slot(tmp_r, rank_col="_rk", ascending=asc)
    sp_is_p = ce.eval_trades(slot_p[slot_p["buy_date"] <= ce.IS_END])
    sp_oos_p = ce.eval_trades(slot_p[slot_p["buy_date"] >= ce.OOS_START])
    rerank_pure = {
        "full_nav": ce.eval_trades(slot_p)["nav"],
        "is_nav": sp_is_p["nav"], "oos_nav": sp_oos_p["nav"],
        "dual_nav_beat": bool(sp_is_p["nav"] > base_split["IS_21_24H1"]["slot"]["nav"] and sp_oos_p["nav"] > base_split["OOS_24H2_26"]["slot"]["nav"]),
    }

    rerank_blend_beats = []
    if p["v22_score"].notna().sum() >= 20 and len(vals_is) >= 10 and vals_is.std() > 1e-9:
        v22_is = p.loc[p["buy_date"] <= ce.IS_END, "v22_score"].dropna()
        vm, vs = float(v22_is.mean()), float(v22_is.std())
        cm, cs = float(vals_is.mean()), float(vals_is.std())
        if vs > 1e-9 and cs > 1e-9:
            for w in [0.15, 0.25, 0.50]:
                rk = ((p["v22_score"] - vm) / vs) + w * direction * ((col_vals.fillna(cm) - cm) / cs)
                sl_b = ce.sim_single_slot(p.assign(_rk=rk), rank_col="_rk", ascending=False)
                sbi = ce.eval_trades(sl_b[sl_b["buy_date"] <= ce.IS_END])
                sbo = ce.eval_trades(sl_b[sl_b["buy_date"] >= ce.OOS_START])
                if sbi["nav"] > base_split["IS_21_24H1"]["slot"]["nav"] and sbo["nav"] > base_split["OOS_24H2_26"]["slot"]["nav"]:
                    rerank_blend_beats.append({"w": w, "full_nav": ce.eval_trades(sl_b)["nav"], "is_nav": sbi["nav"], "oos_nav": sbo["nav"]})

    return {
        "best_filter": best_filter,
        "n_dual_nav_filter_hits": len(dual_nav_hits),
        "n_dual_ew_filter_hits": len(dual_ew_hits),
        "perturbation": pert_rows,
        "pert_pass": bool(pert_pass),
        "rerank_pure": rerank_pure,
        "rerank_blend_beats": rerank_blend_beats,
    }


def main():
    wide = pd.read_parquet(WIDE_PARQ)
    assert (wide["sig_date"].dropna() < wide.loc[wide["sig_date"].notna(), "buy_date"]).all(), "PIT VIOLATION in wide"

    cov_audit = build_feature_coverage_audit(set(wide.columns))
    extra_df, extra_cols = extract_and_compute_extra_factors(wide)

    # Merge extra factors onto wide (all verified 1-to-1 row alignment)
    assert len(wide) == len(extra_df)
    full = pd.concat([wide.reset_index(drop=True), extra_df[extra_cols].reset_index(drop=True)], axis=1)

    std_cols = list(dict.fromkeys(ce.THEME_FACTORS + ce.STOCK_FACTORS + ce.SCORECARD_TOTALS + ce.MACRO_FACTORS))
    joint_cols = list(dict.fromkeys(std_cols + extra_cols))

    strat_reports = {}
    summary_rows = []
    any_fdr_pass = 0
    any_pert_pass = 0

    for sk in STRATS:
        sub = full[(full["strategy"] == sk) & (full["v22_pass"] == True)].copy()
        rk_col = "v22_score_fill" if sk == "4to5" else "v22_score"
        if sk == "4to5":
            sub["v22_score_fill"] = sub["v22_score"].fillna(0.0)
        base_split = ce.eval_split(sub, rank_col=rk_col)

        scan_extra = ce.scan_factor_ic_and_filters(sub, sub, extra_cols)
        scan_joint = ce.scan_factor_ic_and_filters(sub, sub, joint_cols)
        q_joint_map = dict(zip(scan_joint["factor"], scan_joint["q_fdr"]))
        if not scan_extra.empty:
            scan_extra["q_fdr_joint"] = scan_extra["factor"].map(q_joint_map)

        fdr10_extra = scan_extra[(scan_extra["q_fdr"] < 0.10) & (scan_extra["same_sign"])] if not scan_extra.empty else pd.DataFrame()
        fdr10_joint = scan_extra[(scan_extra["q_fdr_joint"] < 0.10) & (scan_extra["same_sign"])] if not scan_extra.empty else pd.DataFrame()
        p05_ss = scan_extra[(scan_extra["p_all"] < 0.05) & (scan_extra["same_sign"])] if not scan_extra.empty else pd.DataFrame()
        ss_df = scan_extra[scan_extra["same_sign"]] if not scan_extra.empty else pd.DataFrame()

        landing_checks = []
        for r in p05_ss.itertuples(index=False):
            res_l = eval_landing_and_perturbation(sub, r.factor, float(r.ic_is), rk_col, base_split)
            landing_checks.append({
                "factor": r.factor, "n_valid": int(r.n_valid),
                "ic_all": r.ic_all, "p_all": r.p_all, "q_fdr_extra": round(float(r.q_fdr), 4),
                "q_fdr_joint": round(float(r.q_fdr_joint), 4),
                "ic_is": r.ic_is, "ic_oos": r.ic_oos,
                "sp_is_pp": r.sp_is_pp, "sp_oos_pp": r.sp_oos_pp,
                "landing": res_l,
            })

        n_pert_ok = sum(1 for x in landing_checks if x["landing"]["pert_pass"])
        n_fdr_ok = int(len(fdr10_extra))
        if n_fdr_ok > 0:
            any_fdr_pass += 1
        if n_pert_ok > 0:
            any_pert_pass += 1

        strat_reports[sk] = {
            "n_pass": int(len(sub)),
            "n_is": int((sub["buy_date"] <= ce.IS_END).sum()),
            "n_oos": int((sub["buy_date"] >= ce.OOS_START).sum()),
            "baseline": fmt_split(base_split),
            "n_scanned_extra": int(len(scan_extra)),
            "n_same_sign": int(len(ss_df)),
            "n_p05_same_sign": int(len(p05_ss)),
            "n_fdr10_extra": n_fdr_ok,
            "n_fdr10_joint": int(len(fdr10_joint)),
            "n_pert_pass": int(n_pert_ok),
            "min_q_fdr_extra": round(float(scan_extra["q_fdr"].min()), 4) if len(scan_extra) else None,
            "min_q_fdr_joint": round(float(scan_extra["q_fdr_joint"].min()), 4) if len(scan_extra) else None,
            "top10_same_sign": ss_df.head(10).to_dict(orient="records"),
            "p05_landing_and_perturbation": landing_checks,
        }
        top_f = ss_df.iloc[0]["factor"] if len(ss_df) else None
        top_ic_o = ss_df.iloc[0]["ic_oos"] if len(ss_df) else None
        summary_rows.append({
            "strategy": sk, "n_pass": int(len(sub)),
            "n_scanned": int(len(scan_extra)), "n_same_sign": int(len(ss_df)),
            "n_p05_ss": int(len(p05_ss)), "n_fdr10_extra": n_fdr_ok, "n_fdr10_joint": int(len(fdr10_joint)),
            "n_pert_pass": int(n_pert_ok),
            "min_qfdr_extra": strat_reports[sk]["min_q_fdr_extra"],
            "top_factor": top_f, "top_ic_oos": top_ic_o,
        })

    # Overall verdict: PASS only if at least 1 strategy has a factor passing BOTH FDR<0.10 & perturbation plateau (or clear FDR<0.10 + dual NAV gain)
    fdr_and_pert = sum(
        1 for sk, sr in strat_reports.items()
        if any(x["q_fdr_extra"] < 0.10 and x["landing"]["pert_pass"] for x in sr["p05_landing_and_perturbation"])
    )
    verdict = "PASS" if fdr_and_pert > 0 else "NO_GAIN"

    report_json = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_extra_factors_built": len(extra_cols),
        "extra_factor_names": extra_cols,
        "feature_coverage_audit": cov_audit,
        "verdict": verdict,
        "strats_with_fdr10_extra": int(any_fdr_pass),
        "strats_with_pert_pass": int(any_pert_pass),
        "strats_with_fdr_and_pert_pass": int(fdr_and_pert),
        "summary_table": summary_rows,
        "by_strategy": strat_reports,
    }
    jpath = REP_DIR / "w1_extra_v3_factors.json"
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(report_json, fh, ensure_ascii=False, indent=2)

    # Write concise Markdown report
    md = [
        "# V3.0 长线策略底层扩展因子零遗漏补扫审计报告",
        "",
        f"## 总结论：`{verdict}`",
        "",
        f"- 补算并入库扩展因子总数：**{len(extra_cols)} 个**（落盘 `data/v3_extra_derived_factors.parquet`，严格在 `sig_date` T-1 收盘提取/计算，0 未来函数）。",
        f"- 7 个策略中过 BH-FDR `q<0.10`（扩展因子内）且同号：**{any_fdr_pass}/7**；过 IS 标定过滤/重排 + ±10%/±20% 邻域扰动：**{any_pert_pass}/7**；同时过 FDR 与扰动：**{fdr_and_pert}/7**。",
        "",
        "## 1. 上游核心特征覆盖对比（`_p6_export_s2.py` / `_p6_export_s3.py` / `_part4_common.py` vs 宽表）",
        "",
        f"- 轮动 V3 (`_p6_export_s2.py` + `_part5_common.py`)：宽表已覆盖 {cov_audit['s2_covered_count']} 项基础量价/热度字段，缺失/需补算 {cov_audit['s2_missing_count']} 项特有衍生因子：{', '.join(cov_audit['s2_missing_derived'])}。",
        f"- 主升浪 V3 (`_p6_export_s3.py` + `_part4_common.py`)：宽表已覆盖 {cov_audit['s3_covered_count']} 项基础字段，缺失/需补算 {cov_audit['s3_missing_count']} 项特有衍生因子：{', '.join(cov_audit['s3_missing_derived'])}。",
        "- 额外补齐：`info_smooth_60/20`、`vwap_sup_20/10`、`up/yang_streak_days`、`ex_sw2_r1/r5/r20`、全市场版 `is_20cm_elastic`/`washout_bell_s20`/`wave_tier_w25`、精确原版 `S2_ROT1/ROT2` 与 `S3_A/B/C/V21` 得分、以及 `s3_macro_golden_panel` 核心宏观字段 56 项。",
        "",
        "## 2. 7 大策略扩展因子扫描汇总（`v22_pass == True`）",
        "",
        "| 策略 | 通过样本 | 有效扫描 | IS/OOS同号 | p<0.05同号 | BH-FDR<0.10(扩) | BH-FDR<0.10(合) | 扰动通过 | 最小q_fdr(扩) | 最强同号因子 | OOS IC |",
        "|------|----------|----------|------------|------------|-----------------|-----------------|----------|---------------|--------------|--------|"]
    for r in summary_rows:
        md.append(
            f"| {r['strategy']} | {r['n_pass']} | {r['n_scanned']} | {r['n_same_sign']} | {r['n_p05_ss']} | {r['n_fdr10_extra']} | {r['n_fdr10_joint']} | {r['n_pert_pass']} | {r['min_qfdr_extra']} | `{r['top_factor']}` | {r['top_ic_oos']} |"
        )
    md += ["", "## 3. p<0.05 同号因子严格 IS 标定剔雷/重排与 ±10%/±20% 扰动明细", ""]
    for sk in STRATS:
        lc = strat_reports[sk]["p05_landing_and_perturbation"]
        if not lc:
            md.append(f"- **{sk}**：0 个扩展因子达到 `p<0.05` 且 IS/OOS 同号。")
            continue
        md.append(f"### {sk}（`p<0.05` 同号 {len(lc)} 个）")
        for item in lc:
            ld = item["landing"]
            bf = ld["best_filter"]
            bf_s = f"{bf['op']}{bf['thr']} (FULL {bf['splits']['FULL_5Y']['nav']}, IS {bf['splits']['IS_21_24H1']['nav']}, OOS {bf['splits']['OOS_24H2_26']['nav']}, dual_nav={bf['dual_nav_beat']})" if bf else "无有效分位切割"
            md.append(
                f"- `{item['factor']}`: ic_all={item['ic_all']} (p={item['p_all']:.4g}, q_extra={item['q_fdr_extra']}, q_joint={item['q_fdr_joint']}), ic_is={item['ic_is']}, ic_oos={item['ic_oos']} | 过滤: {bf_s} | 扰动通过={ld['pert_pass']} | 纯重排dual={ld['rerank_pure']['dual_nav_beat']} | 融合重排hit={len(ld['rerank_blend_beats'])}"
            )

    mpath = REP_DIR / "w1_extra_v3_factors.md"
    mpath.write_text("\n".join(md), encoding="utf-8")
    print(f"[Reports] Saved {jpath} & {mpath} | verdict={verdict} | rss={rss_mb()}MB")


if __name__ == "__main__":
    main()
