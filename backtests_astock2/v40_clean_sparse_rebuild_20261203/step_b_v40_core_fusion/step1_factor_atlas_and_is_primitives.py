#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_factor_atlas_and_is_primitives.py — 240+ Factor Atlas (IS+VAL_EX924, Zero VAULT) +
Strict IS-Only Purged 5-Fold & 3/3 Cross-Year Coarse Physical Primitive Discovery across:
  1) EXO_Lite (Policy / US Scissor Catalyst)
  2) ENDO_Lite (Mainwave Breakout / Pullback)
  3) Lite_S2 (Sector Rotation Leaders)
  4) Lite_W6B (Mainline First-Board Mode B)
  5) A1_Unified (Unified Market Active Pool)
Strictly ZERO yfinance, ZERO legacy shells, ZERO VAULT access!
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

from v40_common import (
    CACHE_DIR, CUTOFF_924_HI, CUTOFF_924_LO, FORBIDDEN_FWD_COLS, FORBIDDEN_OLD_SHELLS,
    IS_HI, IS_LO, VAL_HI, VAL_LO, V40_DIR, W8_CACHE,
    load_w8_parquet, load_w8_px_hub, purged_5fold_spread_t, rss_mb,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION"

META_EXCLUDE = frozenset({
    "date", "code6", "ticker", "sig_ti", "j", "sw2_id", "sw2", "name",
    "best_sub_id", "best_sub_k", "kpl_best_plate", "buyable_t1o",
    "mkt_amt_yi", "trig_ch1", "trig_ch2", "trig_ch3", "us_cid",
    "tox_90d", "tox_90d_t1_0925", "reg_risk_10d", "is_yizi",
})


def _assign_dim(col: str) -> str:
    c = col.lower()
    if c.startswith(("pol_", "us_", "zt_rsn_")) or "us_" in c or "ix_pol" in c or "ix_us" in c:
        return "D1_ExogenousCatalyst"
    if c.startswith(("t2_", "kpl_", "ih_", "ir_qa", "ind_rep", "stk_rep", "stk_first", "biz_")) or "cold" in c:
        return "D2_ThemeReflexivity_ColdStart"
    if c.startswith(("lhb_lasa", "comm_", "mkt_", "ew_", "csi300_", "l_vs_m", "sw2_r1_siphon")) or "brk" in c or "climax" in c:
        return "D5_ToxicDemine_Eco"
    if c.startswith(("stk_lhb", "stk_rz", "stk_amt", "stk_fmv", "stk_rfmv", "real_turn", "turn_", "lock_", "fund_", "top50_", "margin_", "lhb_listed", "rz_", "listed_days")):
        return "D4_RelInstChip_Flow"
    return "D3_StockIgnition_Lead"


def _fast_ic_sp(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 60:
        return 0.0, 0.0
    xv, yv = x[ok], y[ok]
    if np.std(xv) < 1e-12:
        return 0.0, 0.0
    ic = float(spearmanr(xv, yv).statistic)
    ic = ic if np.isfinite(ic) else 0.0
    u = np.unique(xv)
    if len(u) <= 4:
        lo_m, hi_m = xv <= u[0], xv >= u[-1]
    else:
        q20, q80 = np.quantile(xv, 0.20), np.quantile(xv, 0.80)
        lo_m, hi_m = xv <= q20, xv >= q80
        if lo_m.sum() < 15 or hi_m.sum() < 15:
            med = np.median(xv)
            lo_m, hi_m = xv <= med, xv > med
    sp = float((np.mean(yv[hi_m]) - np.mean(yv[lo_m])) * 1e4) if (lo_m.any() and hi_m.any()) else 0.0
    return round(ic, 4), round(sp, 1)


def compute_causal_mode_b(df_keys: pd.DataFrame, px: dict[str, Any], hold_days: int = 10) -> dict[str, np.ndarray]:
    T, d2i, c2m = int(px["T"]), px["d2i"], px["c2m"]
    ao, ac, is_zt = px["ao"], px["ac_ff"], px["is_zt"]
    ht, bo, so = px["ht"], px["buyable_open"], px["sellable_open"]
    dates_s = df_keys["date"].astype(str).to_numpy()
    codes_s = df_keys["code6"].astype(str).str.zfill(6).to_numpy()
    n = len(df_keys)

    t1_cl_ret = np.full(n, np.nan, dtype=np.float32)
    t1_is_zt = np.zeros(n, dtype=np.int8)
    t2_op_ret = np.full(n, np.nan, dtype=np.float32)
    t2_buyable = np.zeros(n, dtype=bool)
    fwd_mb = np.full(n, np.nan, dtype=np.float32)

    for i in range(n):
        t0 = d2i.get(dates_s[i], -1)
        m = c2m.get(codes_s[i], -1)
        if t0 < 0 or m < 0 or t0 + 2 >= T:
            continue
        t1, t2 = t0 + 1, t0 + 2
        if not (ht[t0, m] and ht[t1, m]):
            continue
        ac0, ac1 = float(ac[t0, m]), float(ac[t1, m])
        if ac0 > 0 and ac1 > 0:
            t1_cl_ret[i] = ac1 / ac0 - 1.0
        t1_is_zt[i] = int(bool(is_zt[t1, m]))
        if ht[t2, m] and np.isfinite(ao[t2, m]) and ao[t2, m] > 0 and ac1 > 0:
            t2_op_ret[i] = float(ao[t2, m]) / ac1 - 1.0
            if bo[t2, m]:
                t2_buyable[i] = True
                p_in = float(ao[t2, m])
                ex_t = None
                pending = False
                for t in range(t2, T):
                    if pending:
                        if ht[t, m] and so[t, m] and np.isfinite(ao[t, m]) and ao[t, m] > 0:
                            ex_t = t
                            break
                        continue
                    age = t - t2 + 1
                    if age >= hold_days and (not bool(is_zt[t, m]) or age >= hold_days + 5):
                        pending = True
                if ex_t is not None:
                    p_ex = float(ao[ex_t, m])
                    fwd_mb[i] = (p_ex * (1.0 - 0.00175)) / (p_in * (1.0 + 0.00125)) - 1.0

    return {
        "t1_cl_ret": t1_cl_ret, "t1_is_zt": t1_is_zt,
        "t2_op_ret": t2_op_ret, "t2_buyable": t2_buyable, "fwd_mb_10d": fwd_mb,
    }


def _scan_is_primitives(
    ds: np.ndarray, pool_mask: np.ndarray, y: np.ndarray, bull_mask: np.ndarray,
    prims: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    m_is = pool_mask & (ds >= IS_LO) & (ds <= IS_HI) & np.isfinite(y)
    ds_i = ds[m_is]
    y_i = y[m_is]
    bu_i = bull_mask[m_is]
    be_i = ~bu_i
    yr_i = np.array([d[:4] for d in ds_i])
    m21, m22, m23 = (yr_i == "2021"), (yr_i == "2022"), (yr_i == "2023")

    rows = []
    for pnm, raw_f in prims.items():
        fl = raw_f[m_is].astype(bool)
        freq = float(np.mean(fl))
        if freq < 0.03 or freq > 0.97:
            continue
        sp_all = float((np.mean(y_i[fl]) - np.mean(y_i[~fl])) * 100.0)
        def _sp(sub_m: np.ndarray) -> float:
            sf, sy = fl[sub_m], y_i[sub_m]
            if sf.sum() < 5 or (~sf).sum() < 5:
                return 0.0
            return round(float((np.mean(sy[sf]) - np.mean(sy[~sf])) * 100.0), 3)
        s21, s22, s23 = _sp(m21), _sp(m22), _sp(m23)
        s_bu, s_be = _sp(bu_i), _sp(be_i)
        same_3yr = (s21 > 0 and s22 > 0 and s23 > 0) or (s21 < 0 and s22 < 0 and s23 < 0)
        sign_dir = +1 if sp_all > 0 else -1
        bull_ok = (s_bu * sign_dir > -0.3)
        cv = purged_5fold_spread_t(ds_i, fl, y_i)
        consistent_folds = cv["pos_folds"] if sign_dir > 0 else cv["neg_folds"]
        rows.append({
            "primitive": pnm, "n_pool_is": int(m_is.sum()), "freq": round(freq, 3),
            "dir": sign_dir, "sp_is_pp": round(sp_all, 3),
            "y21": s21, "y22": s22, "y23": s23, "same_3yr": bool(same_3yr),
            "sp_bull_pp": s_bu, "sp_bear_pp": s_be, "bull_ok": bool(bull_ok),
            "cv_mean_pp": cv["mean_spread_pp"], "cv_t": cv["mean_t"],
            "cv_consistent_folds": consistent_folds, "fold_spreads": cv["fold_spreads"],
        })
    rows.sort(key=lambda r: (r["same_3yr"] and r["bull_ok"], r["cv_consistent_folds"], abs(r["cv_t"])), reverse=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-atlas", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    px = load_w8_px_hub(VAL_HI)
    fwd = pd.read_parquet(W8_CACHE / "w8_fwd_iv.parquet")
    assert FORBIDDEN_FWD_COLS.isdisjoint(set(fwd.columns))

    df_keys = load_w8_parquet(W8_CACHE / "w8_feat_1a_iv.parquet", columns=[
        "date", "code6", "buyable_t1o", "reg_risk_10d", "is_zt", "is_yizi", "is_20cm",
        "streak", "listed_days", "ew_gt_ma20", "ret", "ret_5d", "ret_20d", "ret_60d",
        "dist_ma20", "dist_ma60", "prev_pos_60d_box", "brk_180d", "dd_from_20d_high",
        "zt_cnt_20d", "zt_cnt_60d", "days_since_prev_zt", "hr30_t",
        "stk_amt_mkt_bps", "stk_amt20_mkt_bps", "stk_amt_vs_ma20", "real_turn",
        "fund_cnt", "fund_cnt_qoq", "fund_hold_pct_float", "top50_pm_cnt",
        "stk_lhb_inst_to_amt", "lhb_lasa_buy_pct", "lhb_lasa_5d_max", "climax_mine",
        "sw2_r5", "sw2_r20", "sw2_dd120", "intra_sw2_rk_r1", "intra_sw2_rk_r20",
        "ew_dd20", "csi300_dd120", "mkt_zt_cnt", "mkt_zt20_cnt", "mkt_amt_jump",
        "up_days_5d", "stk_fmv_mkt_ratio", "stk_rfmv_mkt_ratio", "ma_bull_align", "ma20_gt_ma60",
    ])
    df_1b = load_w8_parquet(W8_CACHE / "w8_feat_1b_iv.parquet", columns=[
        "tox_90d_t1_0925", "pol_aligned_score", "pol_macro_shock", "pol_liq_5d", "pol_rescue_10d", "pol_dom_5d", "pol_crack_5d",
        "us_cid", "us_scissor_20d", "us_scissor_60d", "us_chain_ex20", "us_chain_r1",
        "t2_dual_t4", "t2_bsub_t4", "t2_bsub_sp1", "t2_bsub_sp2", "t2_bsub_bcn08", "t2_bcn_rel_mkt_2d",
        "t2_bcn_rel_net_mkt_bps", "t2_bsub_cold_ign", "kpl_best_cold_ign", "t2_bsub_ext_zt_sh", "t2_dual_ext_zt_sh",
        "t2_sw2_news_z7", "t2_sw2_ir_z60", "ih_heat_z_60d", "ih_ir_surge_z_60d",
        "t2_any_brk", "t2_bsub_early_r", "t2_dual_ex10_prior", "t2_bsub_other_top1_r1",
        "stk_seal_to_fmv_pct", "intra_sub_fb_time_rk", "intra_kpl_fb_time_rk", "seal_sec", "ix_sp_x_lowpos60",
    ])
    assert len(df_keys) == len(df_1b) == len(fwd)
    assert FORBIDDEN_OLD_SHELLS.isdisjoint(set(df_keys.columns) | set(df_1b.columns))

    ds = df_keys["date"].astype(str).to_numpy()
    safe = (
        (df_keys["buyable_t1o"].to_numpy() == 1)
        & (df_1b["tox_90d_t1_0925"].to_numpy() == 0)
        & (df_keys["reg_risk_10d"].to_numpy() == 0)
        & (df_keys["is_yizi"].to_numpy() == 0)
    )
    m_is = safe & (ds >= IS_LO) & (ds <= IS_HI)
    m_val = safe & (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
    bull_is = (df_keys["ew_gt_ma20"].to_numpy() == 1)

    fb_idx = np.flatnonzero((df_keys["is_zt"].to_numpy() == 1) & (df_keys["streak"].to_numpy() == 1) & (df_1b["tox_90d_t1_0925"].to_numpy() == 0) & (df_keys["reg_risk_10d"].to_numpy() == 0))
    mb_sub = compute_causal_mode_b(df_keys.iloc[fb_idx], px, hold_days=10)
    mb_t1_cl = np.full(len(df_keys), np.nan, dtype=np.float32)
    mb_t1_zt = np.zeros(len(df_keys), dtype=np.int8)
    mb_t2_op = np.full(len(df_keys), np.nan, dtype=np.float32)
    mb_buy = np.zeros(len(df_keys), dtype=bool)
    mb_fwd = np.full(len(df_keys), np.nan, dtype=np.float32)
    mb_t1_cl[fb_idx] = mb_sub["t1_cl_ret"]
    mb_t1_zt[fb_idx] = mb_sub["t1_is_zt"]
    mb_t2_op[fb_idx] = mb_sub["t2_op_ret"]
    mb_buy[fb_idx] = mb_sub["t2_buyable"]
    mb_fwd[fb_idx] = mb_sub["fwd_mb_10d"]
    del px
    gc.collect()

    y10 = fwd["fwd_10d"].to_numpy(np.float64)
    y5 = fwd["fwd_5d"].to_numpy(np.float64)
    y15 = fwd["fwd_15d"].to_numpy(np.float64)
    y20 = fwd["fwd_20d"].to_numpy(np.float64)
    y_map = {5: y5, 10: y10, 15: y15, 20: y20}

    atlas_p = V40_DIR / "factor_atlas_200plus.csv"
    if args.force_atlas or not atlas_p.exists() or len(pd.read_csv(atlas_p)) < 200:
        p1a_cols = [c for c in pq.ParquetFile(sorted(W8_CACHE.glob("w8_feat_1a_iv*.parquet"))[0]).schema.names if c not in META_EXCLUDE]
        p1b_cols = [c for c in pq.ParquetFile(sorted(W8_CACHE.glob("w8_feat_1b_iv*.parquet"))[0]).schema.names if c not in META_EXCLUDE]
        atlas_rows: list[dict[str, Any]] = []
        def _eval_atlas(nm: str, arr: np.ndarray) -> None:
            v = np.asarray(arr, dtype=np.float64)
            best_h, best_abs, best_ici, best_spi = 10, -1.0, 0.0, 0.0
            for h in (5, 10, 15, 20):
                ici, spi = _fast_ic_sp(v[m_is], y_map[h][m_is])
                if abs(ici) > best_abs:
                    best_abs, best_h, best_ici, best_spi = abs(ici), h, ici, spi
            icv, spv = _fast_ic_sp(v[m_val], y_map[best_h][m_val])
            ic_bu, _ = _fast_ic_sp(v[m_is & bull_is], y_map[best_h][m_is & bull_is])
            ic_be, _ = _fast_ic_sp(v[m_is & (~bull_is)], y_map[best_h][m_is & (~bull_is)])
            same_sign = (best_ici * icv > 0) and abs(best_ici) >= 0.015 and abs(icv) >= 0.012
            bull_kill = (best_ici > 0.02 and ic_bu < -0.02) or (best_ici < -0.02 and ic_bu > 0.02)
            verdict = "PRUNE_BULLKILL" if bull_kill else ("PRUNE_FLIPPED_VAL" if (best_ici * icv < -0.0002 and abs(best_ici) >= 0.02) else (("KEEP_BOOST" if best_ici > 0 else "KEEP_DEMINE") if same_sign else "NEUTRAL_OR_WEAK"))
            atlas_rows.append({
                "factor": nm, "dimension": _assign_dim(nm), "best_hold": f"{best_h}d",
                "ic_is": best_ici, "ic_val": icv, "sp_is_bps": best_spi, "sp_val_bps": spv,
                "ic_bull_is": ic_bu, "ic_bear_is": ic_be,
                "abs_ic_mean": round(0.5 * (abs(best_ici) + abs(icv)), 4), "verdict": verdict,
            })
        for bnm, cols_l in [("w8_feat_1a_iv.parquet", p1a_cols), ("w8_feat_1b_iv.parquet", p1b_cols)]:
            for i0 in range(0, len(cols_l), 30):
                ch_c = cols_l[i0 : i0 + 30]
                cdf = load_w8_parquet(W8_CACHE / bnm, columns=ch_c)
                for c in ch_c:
                    _eval_atlas(c, pd.to_numeric(cdf[c], errors="coerce").to_numpy(np.float64))
                del cdf; gc.collect()
        atlas_df = pd.DataFrame(atlas_rows).drop_duplicates("factor").sort_values(["verdict", "abs_ic_mean"], ascending=[True, False]).reset_index(drop=True)
        atlas_df.to_csv(atlas_p, index=False)
    else:
        atlas_df = pd.read_csv(atlas_p)
    print(f"[Atlas] ready: {len(atlas_df)} unique PIT factors | RSS={rss_mb()} MB", flush=True)

    g1a = lambda c, d=0.0: np.nan_to_num(df_keys[c].to_numpy(np.float32), nan=d)
    g1b = lambda c, d=0.0: np.nan_to_num(df_1b[c].to_numpy(np.float32), nan=d)

    prims: dict[str, np.ndarray] = {
        "p_pol_shock_ge03": g1b("pol_macro_shock") >= 0.30,
        "p_pol_liq_ge1": g1b("pol_liq_5d") >= 1.0,
        "p_pol_rescue_ge1": g1b("pol_rescue_10d") >= 1.0,
        "p_pol_dom_ge1": g1b("pol_dom_5d") >= 1.0,
        "p_pol_aligned_ge1": g1b("pol_aligned_score") >= 1.0,
        "p_pol_nocrack": g1b("pol_crack_5d") == 0.0,
        "p_us_scis20_ge06": g1b("us_scissor_20d") >= 0.06,
        "p_us_scis60_ge12": g1b("us_scissor_60d") >= 0.12,
        "p_us_ex20_ge05": g1b("us_chain_ex20") >= 0.05,
        "p_t2_dual_t4_ge50": g1b("t2_dual_t4") >= 50.0,
        "p_t2_bsub_t4_ge55": g1b("t2_bsub_t4") >= 55.0,
        "p_t2_sp1_ge035": g1b("t2_bsub_sp1") >= 0.35,
        "p_t2_sp2_ge015": g1b("t2_bsub_sp2") >= 0.15,
        "p_t2_bcn08_ge1": g1b("t2_bsub_bcn08") >= 1.0,
        "p_t2_extzt_ge03": g1b("t2_dual_ext_zt_sh") >= 0.03,
        "p_t2_cold_ge1": np.maximum(g1b("t2_bsub_cold_ign"), g1b("kpl_best_cold_ign")) >= 1.0,
        "p_t2_nobrk": g1b("t2_any_brk") == 0.0,
        "p_t2_dead_sw2": ((np.maximum(g1b("t2_sw2_news_z7"), g1b("ih_ir_surge_z_60d")) >= 0.8) & (g1a("sw2_r5") <= 0.01)),
        "p_t2_news_surge": g1b("t2_sw2_news_z7") >= 1.0,
        "p_t2_otop1_ge04": g1b("t2_bsub_other_top1_r1") >= 0.04,
        "p_sw2_r20_pos": g1a("sw2_r20") >= 0.02,
        "p_sw2_r20_strong": g1a("sw2_r20") >= 0.06,
        "p_sw2_dd120_deep": g1a("sw2_dd120") <= -0.10,
        "p_is20cm": g1a("is_20cm") == 1.0,
        "p_brk180_ge88": g1a("brk_180d") >= 0.88,
        "p_brk180_ge93": g1a("brk_180d") >= 0.93,
        "p_pos60_low55": g1a("prev_pos_60d_box", 0.5) <= 0.55,
        "p_pos60_low35": g1a("prev_pos_60d_box", 0.5) <= 0.35,
        "p_dma60_le25": g1a("dist_ma60") <= 0.25,
        "p_dma60_le15": g1a("dist_ma60") <= 0.15,
        "p_dma20_sweet": (g1a("dist_ma20") >= -0.02) & (g1a("dist_ma20") <= 0.22),
        "p_dma20_le15": g1a("dist_ma20") <= 0.15,
        "p_r20_moderate": (g1a("ret_20d") >= 0.12) & (g1a("ret_20d") <= 0.55),
        "p_r20_not_ext": g1a("ret_20d") <= 0.35,
        "p_r60_ge25": g1a("ret_60d") >= 0.25,
        "p_r60_le45": g1a("ret_60d") <= 0.45,
        "p_pullback_dd": g1a("dd_from_20d_high") <= -0.05,
        "p_wash_5d_neg": g1a("ret_5d") <= 0.02,
        "p_up5d_le2": g1a("up_days_5d", 2.5) <= 2.0,
        "p_hr30_ge14": g1a("hr30_t", 1.0) >= 1.4,
        "p_intra_rk20_hi": g1a("intra_sw2_rk_r20", 0.5) >= 0.85,
        "p_intra_rk1_hi": g1a("intra_sw2_rk_r1", 0.5) >= 0.85,
        "p_ma_bull": g1a("ma_bull_align") == 1.0,
        "p_dzt_fresh": g1a("days_since_prev_zt", 99.0) >= 5.0,
        "p_zt20_ge2": g1a("zt_cnt_20d") >= 2.0,
        "p_zt60_ge2": g1a("zt_cnt_60d") >= 2.0,
        "p_abps_ge3": g1a("stk_amt_mkt_bps") >= 3.0,
        "p_abps_ge5": g1a("stk_amt_mkt_bps") >= 5.0,
        "p_amt20_ge2": g1a("stk_amt20_mkt_bps") >= 2.0,
        "p_avm20_exp": g1a("stk_amt_vs_ma20", 1.0) >= 1.25,
        "p_avm20_shrink": (g1a("stk_amt_vs_ma20", 1.0) >= 0.45) & (g1a("stk_amt_vs_ma20", 1.0) <= 1.05),
        "p_rturn_le16": g1a("real_turn", 10.0) <= 16.0,
        "p_rturn_le12": g1a("real_turn", 10.0) <= 12.0,
        "p_inst_pos": g1a("stk_lhb_inst_to_amt") >= 0.02,
        "p_fund_sweet": (g1a("fund_cnt") >= 3.0) & (g1a("fund_cnt") <= 45.0),
        "p_fund_ge5": g1a("fund_cnt") >= 5.0,
        "p_fund_ge15": g1a("fund_cnt") >= 15.0,
        "p_fund_qoq_pos": g1a("fund_cnt_qoq") > 0.0,
        "p_top50_ge1": g1a("top50_pm_cnt") >= 1.0,
        "p_top50_ge2": g1a("top50_pm_cnt") >= 2.0,
        "p_seal_natural": (g1b("stk_seal_to_fmv_pct", 1.0) > 0.0) & (g1b("stk_seal_to_fmv_pct", 1.0) <= 1.5),
        "p_seal_early": g1b("seal_sec", 9999.0) <= 3600.0,
        "p_sub_fb_lead": g1b("intra_sub_fb_time_rk", 99.0) <= 2.0,
        "p_ix_sp_lowpos": g1b("ix_sp_x_lowpos60") >= 0.12,
        "p_no_lasa": g1a("lhb_lasa_buy_pct") <= 12.0,
        "p_no_lasa5": g1a("lhb_lasa_5d_max") <= 15.0,
        "p_no_climax": g1a("climax_mine") == 0.0,
        "p_mkt_zt_ge55": g1a("mkt_zt_cnt") >= 55.0,
        "p_mkt_zt20_ge8": g1a("mkt_zt20_cnt") >= 8.0,
        "p_mkt_amt_up": g1a("mkt_amt_jump", 1.0) >= 1.05,
        "p_mb_t1_green": mb_t1_cl >= 0.0,
        "p_mb_t1_sweet": (mb_t1_cl >= -0.02) & (mb_t1_cl <= 0.075),
        "p_mb_t1_no_2b": mb_t1_zt == 0,
        "p_mb_t2_nohi": mb_t2_op <= 0.04,
        "p_mb_t2_lowopen": mb_t2_op <= 0.015,
    }

    pool_exo = safe & (
        (g1b("pol_aligned_score") >= 0.5) | (g1b("pol_macro_shock") >= 0.25)
        | ((g1b("us_cid") >= 0) & (g1b("us_scissor_20d") >= 0.05))
    ) & (g1a("ret") >= 0.02) & (g1a("is_zt") == 0)

    pool_endo = safe & (
        (g1a("ret_20d") >= 0.12) | (g1a("zt_cnt_20d") >= 2.0) | (g1a("brk_180d") >= 0.88)
    ) & (g1a("dist_ma20") >= -0.02) & (g1a("stk_amt_mkt_bps") >= 2.5)

    pool_s2 = safe & (g1a("listed_days") >= 60.0) & (g1a("stk_amt20_mkt_bps") >= 1.5) & (
        (g1a("ret_20d") >= 0.15) | (g1a("brk_180d") >= 0.88)
    ) & (g1a("dist_ma20") >= -0.01) & (g1a("ret") >= 0.015)

    pool_w6b = (
        (df_keys["is_zt"].to_numpy() == 1) & (df_keys["streak"].to_numpy() == 1)
        & (df_1b["tox_90d_t1_0925"].to_numpy() == 0) & (df_keys["reg_risk_10d"].to_numpy() == 0)
        & mb_buy
    )

    pool_unified = safe & (g1a("stk_amt_mkt_bps") >= 2.0)

    discoveries: dict[str, Any] = {}
    for pname, pm, py in [
        ("EXO_15d", pool_exo, y15),
        ("EXO_10d", pool_exo, y10),
        ("ENDO_10d", pool_endo, y10),
        ("ENDO_5d", pool_endo, y5),
        ("S2_10d", pool_s2, y10),
        ("W6B_ModeB_10d", pool_w6b, mb_fwd.astype(np.float64)),
        ("UNIFIED_10d", pool_unified, y10),
    ]:
        res_p = _scan_is_primitives(ds, pm, py, bull_is, prims)
        good = [r for r in res_p if r["same_3yr"] and r["bull_ok"] and r["cv_consistent_folds"] >= 4]
        discoveries[pname] = {"n_pool_is": int((pm & (ds >= IS_LO) & (ds <= IS_HI) & np.isfinite(py)).sum()), "top_consistent": good[:18], "all_top": res_p[:15]}
        print(f"\n=== IS Purged 5F + 3/3 Year Discovery: {pname} (N_IS={discoveries[pname]['n_pool_is']}) ===")
        for r in (good[:12] if good else res_p[:8]):
            print(f"  {r['primitive']:20s} dir={r['dir']:+d} freq={r['freq']:.2f} | sp_IS={r['sp_is_pp']:+6.2f} | Y21/22/23={r['y21']:+.2f}/{r['y22']:+.2f}/{r['y23']:+.2f} (3/3={r['same_3yr']}) | Bull={r['sp_bull_pp']:+.2f} | CV5F={r['cv_consistent_folds']}/5 t={r['cv_t']:+.2f}")

    (CACHE_DIR / "is_primitive_discovery.json").write_text(json.dumps(discoveries, indent=2, ensure_ascii=False))
    print(f"\n[Step 1 DONE in {time.time()-t0:.1f}s | RSS={rss_mb()} MB]", flush=True)


if __name__ == "__main__":
    main()
