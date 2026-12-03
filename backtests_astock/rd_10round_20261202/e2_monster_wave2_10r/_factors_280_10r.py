#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_factors_280_10r.py — Round 4: Expand Strictly PIT Factor Library to 275+ Factors
across 9 Cross-Source Dimensions & Export IS (2020-08-24..2023-12-31) `factor_atlas_200plus.csv`.
Zero yfinance (D12). All SQLite mode=ro. Factor IC evaluated STRICTLY inside IS ONLY!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import bisect
import json
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _modern_hub import CACHE_DIR, DATA, SIM, WORK_DIR, load_modern_hub
from _exits_10r import _defer_close, _try_tp, build_sell_helpers

VAL_PARQ = DATA / "a_valuation_isst_pit_2015_2026.parquet"
CONCEPT_BIZ_PARQ = DATA / "a_concept_business_pit.parquet"
FUND_HOLD_PARQ = DATA / "a_fund_holdings_pit_2015_2026.parquet"
TOP50_PM_PARQ = DATA / "top50_pm_holdings_2016_2026_pit.parquet"
EARN_PRE_PARQ = DATA / "a_earnings_preannounce_pit_2015_2026.parquet"
IR_QA_DB = DATA / "cninfo_ir_qa_5y_pit.db"
NEWS_DB = DATA / "astock_news_5y_pit.db"
FLASH_DB = DATA / "flash_news_5y_pit.db"
COMM_DB = DATA / "astock_community_5y_pit.db"
XQ_GB_DB = DATA / "xueqiu_guba_5y_pit.db"
REGIME_PARQ = DATA / "pit_flash_ir_regime_daily_2021_2026.parquet"
ZT_TAPE_DB = DATA / "zt_micro_tape_5y_pit.db"
CNINFO_DB = DATA / "cninfo_notices_5y_pit.db"
REG_TOX_PARQ = DATA / "pit_reg_tox_notices_5y_complete.parquet"
THS_YOUZI_PARQ = SIM / "backtests_astock2/rd016_famous_youzi_seats_20261117/ths_pit_youzi_5y.parquet"
CLEAN_LHB_PARQ = SIM / "backtests_astock2/rd016_famous_youzi_seats_20261117/clean_lhb_5y.parquet"
LEDGER_PATH = WORK_DIR / "rounds_ledger.json"

RISK_HINT_RE = re.compile(r"(?:股票交易风险提示|风险提示)")
ABN_NOTICE_RE = re.compile(r"(?:异常波动|严重异常波动)")
INQUIRY_RE = re.compile(r"(?:问询函|关注函|监管工作函)")
TRUE_REG_EXC = ("回复", "取消", "撤销", "解除", "不予")
POS_NOTICE_RE = re.compile(r"(?:预增|大幅上升|扭亏|中标|重大合同|回购|增持|战略合作)")


def _count_in_dt_range(arr: np.ndarray | None, lo_dt: str, hi_dt_hms: str) -> int:
    if arr is None or len(arr) == 0:
        return 0
    r = bisect.bisect_right(arr, hi_dt_hms)
    l = bisect.bisect_left(arr, lo_dt)
    return max(0, r - l)


def _sim_r3_exits_inline(sh: dict[str, Any], df_sub: pd.DataFrame) -> pd.DataFrame:
    T = sh["T"]
    ht, ac, ah, al, ma5, is_zt, sc = sh["ht"], sh["ac"], sh["ah"], sh["al"], sh["ma5"], sh["is_zt"], sh["sellable_close"]
    out = df_sub.copy().reset_index(drop=True)
    n = len(out)
    ti_a = out["ti"].to_numpy(dtype=np.int32)
    pk_a = out["pk_ti"].to_numpy(dtype=np.int32)
    j_a = out["j"].to_numpy(dtype=np.int32)

    specs = [
        ("X_T5_CLOSE", 0.0, 5, False),
        ("X_TP15", 0.15, 10, False),
        ("X_TP15_D7STALL", 0.15, 10, True),
        ("X_TP16_D7STALL", 0.16, 10, True),
    ]
    for nm, tp, max_h, d7_stall in specs:
        exs = np.full(n, -1, dtype=np.int32)
        rets = np.full(n, np.nan, dtype=np.float64)
        rsns = [""] * n
        for i in range(n):
            ti, j = int(ti_a[i]), int(j_a[i])
            p_in = float(ac[ti, j])
            if not (np.isfinite(p_in) and p_in > 0) or ti + 1 >= T:
                continue
            if nm == "X_T5_CLOSE":
                ei, ep = _defer_close(sh, min(ti + 5, T - 1), j, T)
                exs[i], rets[i], rsns[i] = ei, ep / p_in - 1.0, "T5"
                continue
            lows_3d = al[max(0, ti - 2) : ti + 1, j]
            fin = lows_3d[np.isfinite(lows_3d)]
            stop_3d = max(p_in * 0.89, float(np.min(fin)) if len(fin) > 0 else p_in * 0.90)
            tgt = p_in * (1.0 + tp)
            max_tr = min(ti + max_h, T - 1)
            ex_i, ex_p, rsn = -1, np.nan, ""
            for tr in range(ti + 1, max_tr + 1):
                if not ht[tr, j]:
                    continue
                hit, px = _try_tp(sh, tr, j, tgt)
                if hit:
                    ex_i, ex_p, rsn = tr, px, f"TP{int(tp*100)}"
                    break
                if is_zt[tr, j] and tr < T - 1:
                    continue
                cv = float(ac[tr, j])
                d_h = tr - ti
                if cv < stop_3d:
                    rsn = "STOP_3DLOW"
                elif d7_stall and d_h >= 7 and cv < p_in * 1.02:
                    rsn = "STALL_7D"
                elif tr == max_tr:
                    rsn = f"MAX_{max_h}D"
                if rsn:
                    if sc[tr, j]:
                        ex_i, ex_p = tr, cv
                    else:
                        ex_i, ex_p = _defer_close(sh, tr + 1, j, T)
                        rsn += "_DEF"
                    break
            if ex_i < 0:
                ex_i, ex_p = _defer_close(sh, max_tr, j, T)
                rsn = "END"
            exs[i], rets[i], rsns[i] = ex_i, ex_p / p_in - 1.0, rsn
        out[f"r4_{nm}_ex"] = exs
        out[f"r4_{nm}_ret"] = rets
        out[f"r4_{nm}_rsn"] = rsns
    return out


def build_280_factors(use_cache: bool = True) -> tuple[pd.DataFrame, dict[str, str]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_parq = CACHE_DIR / "modern_candidates_280f.parquet"
    dim_json = CACHE_DIR / "factor_dim_map_280.json"
    if use_cache and out_parq.exists() and dim_json.exists():
        t0 = time.time()
        df = pd.read_parquet(out_parq)
        dmap = json.loads(dim_json.read_text(encoding="utf-8"))
        print(f"[280F Cache Hit] {len(df)} rows x {len(dmap)} factors in {time.time()-t0:.2f}s.")
        return df, dmap

    t0 = time.time()
    hub = load_modern_hub(use_cache=True)
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    sw2p = hub["sw2_panel"]
    dates, codes, d2i, c2j, T, N = d["dates"], d["codes"], d["d2i"], d["c2j"], d["T"], d["N"]

    print("[280F 1/6] Loading modern_candidates & simulating Round-3 exits...")
    df_raw = pd.read_parquet(CACHE_DIR / "modern_candidates.parquet")
    eod_mask = (df_raw["is_v2_eod"] == 1) | (df_raw["b6_cool_eod"] == 1)
    df_eod = df_raw[eod_mask].copy().reset_index(drop=True)
    df_eod["buy_ti"] = df_eod["ti"]
    df_eod = _sim_r3_exits_inline(sh, df_eod)

    cand_codes = set(df_eod["code"].unique())
    cand_dates = set(df_eod["date"].unique())
    ti_arr = df_eod["ti"].to_numpy(dtype=np.int32)
    pk_arr = df_eod["pk_ti"].to_numpy(dtype=np.int32)
    j_arr = df_eod["j"].to_numpy(dtype=np.int32)
    n_rows = len(df_eod)

    print("[280F 2/6] Computing matrix-based Dim 1/2/4/5/6/8 features (incl. new microstructure & rolloff)...")
    ac, ao, ah, al, ht = d["adj_close_ff"], d["adj_open"], d["adj_high"], d["adj_low"], d["has_trade"]
    vol, amt, ret1 = d["vol"], d["amt"], d["ret1"]
    ma5, ma10, ma20 = d["ma5"], d["ma10"], d["ma20"]
    ma60 = pd.DataFrame(ac).rolling(60, min_periods=20).mean().to_numpy(dtype=np.float32)
    ma250 = pd.DataFrame(ac).rolling(250, min_periods=60).mean().to_numpy(dtype=np.float32)
    hi250 = pd.DataFrame(np.where(ht, ah, np.nan)).rolling(250, min_periods=60).max().to_numpy(dtype=np.float32)
    lo250 = pd.DataFrame(np.where(ht, al, np.nan)).rolling(250, min_periods=60).min().to_numpy(dtype=np.float32)
    lo60 = pd.DataFrame(np.where(ht, al, np.nan)).rolling(60, min_periods=20).min().to_numpy(dtype=np.float32)
    al_valid = np.where(ht & np.isfinite(al) & (al > 0), al, np.nan)
    lo15 = pd.DataFrame(al_valid).shift(1).rolling(15, min_periods=3).min().to_numpy(dtype=np.float32)
    wave_gain_15 = np.where(lo15 > 0, ac / lo15 - 1.0, np.nan).astype(np.float32)

    zt_10 = pd.DataFrame(d["is_zt"].astype(np.float32)).rolling(10, min_periods=1).sum().to_numpy(dtype=np.float32)
    big_y20 = pd.DataFrame((ret1 >= np.where(d["is_20_mat"], 0.12, 0.08)).astype(np.float32)).rolling(20, min_periods=1).sum().to_numpy(dtype=np.float32)
    ow_20 = pd.DataFrame(d["is_one_word_zt"].astype(np.float32)).rolling(20, min_periods=1).sum().to_numpy(dtype=np.float32)
    max_turn_str_10 = pd.DataFrame(d["turn_zt_streak"].astype(np.float32)).rolling(11, min_periods=1).max().to_numpy(dtype=np.float32)

    vol_ma5, vol_ma20, amt_ma5, amt_ma20 = hub["vol_ma5"], hub["vol_ma20"], hub["amt_ma5"], hub["amt_ma20"]
    turn_ma20 = pd.DataFrame(np.where(ht, d["turn_pct"], np.nan)).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    diff_c = np.diff(ac, axis=0, prepend=ac[:1])
    up_d = pd.DataFrame(np.maximum(diff_c, 0.0)).rolling(6, min_periods=3).mean().to_numpy(dtype=np.float32)
    dn_d = pd.DataFrame(np.maximum(-diff_c, 0.0)).rolling(6, min_periods=3).mean().to_numpy(dtype=np.float32)
    rsi6 = np.where(up_d + dn_d > 1e-8, 100.0 * up_d / (up_d + dn_d), 50.0).astype(np.float32)

    # Market daily stats & High-board ecology
    mkt_ew = d["mkt_ew_ret"]
    mkt_ew_3d = pd.Series(mkt_ew).rolling(3, min_periods=1).sum().to_numpy(dtype=np.float32)
    mkt_ew_5d = pd.Series(mkt_ew).rolling(5, min_periods=1).sum().to_numpy(dtype=np.float32)
    mkt_amt_ma20 = pd.Series(d["mkt_amt_yi"]).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    mkt_max_str_chg3 = d["mkt_max_streak"].astype(np.float32) - np.roll(d["mkt_max_streak"].astype(np.float32), 3)
    mkt_zb_3d = pd.Series(d["mkt_zhaban_rate"]).rolling(3, min_periods=1).mean().to_numpy(dtype=np.float32)

    zt_prev = np.vstack([np.zeros((1, N), dtype=bool), d["is_zt"][:-1]]) & ht & np.isfinite(ret1)
    str_prev = np.vstack([np.zeros((1, N), dtype=np.int16), d["zt_streak"][:-1]])
    non_st_tr = ht & (~d["is_st"]) & (d["days_listed"] >= 6) & np.isfinite(ret1)
    zt_prem = np.zeros(T, dtype=np.float32)
    mkt_zt2plus_cnt = np.sum((d["zt_streak"] >= 2) & non_st_tr, axis=1).astype(np.float32)
    mkt_zt2plus_prom = np.zeros(T, dtype=np.float32)
    mkt_hb_bigloss = np.zeros(T, dtype=np.float32)
    for t_i in range(1, T):
        m_z = zt_prev[t_i]
        if m_z.any():
            zt_prem[t_i] = float(np.mean(ret1[t_i, m_z]))
        prev_zt1 = np.sum((str_prev[t_i] >= 1) & non_st_tr[t_i])
        if prev_zt1 > 0:
            mkt_zt2plus_prom[t_i] = float(np.sum((d["zt_streak"][t_i] >= 2) & non_st_tr[t_i]) / prev_zt1)
        mkt_hb_bigloss[t_i] = float(np.sum((str_prev[t_i] >= 3) & non_st_tr[t_i] & (ret1[t_i] <= -0.05)))

    csi_c = d["csi300_c"]
    csi_r20 = np.zeros(T, dtype=np.float32); csi_r20[20:] = (csi_c[20:] / np.maximum(csi_c[:-20], 1e-6) - 1.0).astype(np.float32)
    csi_hi60 = pd.Series(csi_c).rolling(60, min_periods=10).max().to_numpy(dtype=np.float32)
    csi_lo60 = pd.Series(csi_c).rolling(60, min_periods=10).min().to_numpy(dtype=np.float32)
    csi_pos60 = np.where(csi_hi60 > csi_lo60, (csi_c - csi_lo60) / (csi_hi60 - csi_lo60), 0.5).astype(np.float32)
    idx_r10 = np.zeros(T, dtype=np.float32); idx_r10[10:] = (csi_c[10:] / np.maximum(csi_c[:-10], 1e-6) - 1.0).astype(np.float32)
    idx_r30 = np.zeros(T, dtype=np.float32); idx_r30[30:] = (csi_c[30:] / np.maximum(csi_c[:-30], 1e-6) - 1.0).astype(np.float32)

    # Precompute 10d / 30d rolloff headroom release (how much headroom unlocks in next 1d / 2d as old big bars drop off!)
    sh_a_c, sz_a_c = d["sh_a_c"], d["sz_a_c"]
    is_sh = np.array([c.startswith("6") for c in codes], dtype=bool)
    hr10_rolloff_1d = np.zeros((T, N), dtype=np.float32)
    hr10_rolloff_2d = np.zeros((T, N), dtype=np.float32)
    hr30_rolloff_3d = np.zeros((T, N), dtype=np.float32)
    # Tomorrow (t+1) looks at [t-9..t] instead of [t-10..t-1]: min headroom over k=1..9 vs k=1..10!
    hr10_9 = np.full((T, N), np.nan, dtype=np.float32)
    hr10_8 = np.full((T, N), np.nan, dtype=np.float32)
    hr30_27 = np.full((T, N), np.nan, dtype=np.float32)
    for k in range(1, 10):
        c_k = np.vstack([np.full((k, N), np.nan, dtype=np.float32), ac[:-k]])
        r_sh = np.concatenate([np.full(k, np.nan), sh_a_c[k:] / sh_a_c[:-k]])[:, None]
        r_sz = np.concatenate([np.full(k, np.nan), sz_a_c[k:] / sz_a_c[:-k]])[:, None]
        lim_px = c_k * (2.0 + (np.where(is_sh[None, :], r_sh, r_sz) - 1.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            hk = (lim_px / np.maximum(ac, 1e-6) - 1.0).astype(np.float32)
        hr10_9 = np.fmin(hr10_9, hk)
        if k <= 8:
            hr10_8 = np.fmin(hr10_8, hk)
    for k in range(1, 28):
        c_k = np.vstack([np.full((k, N), np.nan, dtype=np.float32), ac[:-k]])
        r_sh = np.concatenate([np.full(k, np.nan), sh_a_c[k:] / sh_a_c[:-k]])[:, None]
        r_sz = np.concatenate([np.full(k, np.nan), sz_a_c[k:] / sz_a_c[:-k]])[:, None]
        lim_px = c_k * (3.0 + (np.where(is_sh[None, :], r_sh, r_sz) - 1.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            hk = (lim_px / np.maximum(ac, 1e-6) - 1.0).astype(np.float32)
        hr30_27 = np.fmin(hr30_27, hk)
    hr10_rolloff_1d = np.maximum(0.0, hr10_9 - d["hr10_pit"]).astype(np.float32)
    hr10_rolloff_2d = np.maximum(0.0, hr10_8 - d["hr10_pit"]).astype(np.float32)
    hr30_rolloff_3d = np.maximum(0.0, hr30_27 - d["hr30_pit"]).astype(np.float32)

    # Row-wise computations
    d1_wave_len = np.zeros(n_rows, dtype=np.float32)
    d2_vol_shrink_str = np.zeros(n_rows, dtype=np.float32)
    d2_amp_pull_mean = np.zeros(n_rows, dtype=np.float32)
    d2_pull_yin_cnt = np.zeros(n_rows, dtype=np.float32)
    d2_pull_yang_cnt = np.zeros(n_rows, dtype=np.float32)
    d2_pull_min_l = np.zeros(n_rows, dtype=np.float32)
    d2_vol_shrink_slope = np.zeros(n_rows, dtype=np.float32)
    d2_close_tight_3d = np.zeros(n_rows, dtype=np.float32)
    d2_c_vs_pull_vwap = np.zeros(n_rows, dtype=np.float32)
    d2_c_vs_vwap_t = np.zeros(n_rows, dtype=np.float32)
    d2_up_dn_vol_rat = np.zeros(n_rows, dtype=np.float32)
    d2_higher_low = np.zeros(n_rows, dtype=np.float32)
    d2_pull_lsh_mean = np.zeros(n_rows, dtype=np.float32)
    d2_pull_ush_mean = np.zeros(n_rows, dtype=np.float32)

    d4_sw2_pull_alive_zt = np.zeros(n_rows, dtype=np.float32)
    d4_sw2_new_follower = np.zeros(n_rows, dtype=np.float32)
    d4_sw2_other_zt_t = np.zeros(n_rows, dtype=np.float32)
    d4_sw2_up5_t = np.zeros(n_rows, dtype=np.float32)
    d4_kpl_w1_plate_cnt = np.zeros(n_rows, dtype=np.float32)
    d4_kpl_w1_plate_zt_t = np.zeros(n_rows, dtype=np.float32)
    d4_kpl_w1_plate_zt_pull = np.zeros(n_rows, dtype=np.float32)
    d4_kpl_w1_alive_ratio = np.zeros(n_rows, dtype=np.float32)

    d5_min_hr30_wave = np.zeros(n_rows, dtype=np.float32)
    d5_days_since_min_hr10 = np.zeros(n_rows, dtype=np.float32)
    d6_amihud_5d = np.zeros(n_rows, dtype=np.float32)

    zt_tape_detail = hub["aux_maps"]["zt_tape"]
    d1_pk_avg_seal = np.full(n_rows, np.nan, dtype=np.float32)
    d1_pk_max_seal_amt = np.full(n_rows, np.nan, dtype=np.float32)
    d1_pk_last_ob = np.zeros(n_rows, dtype=np.float32)

    sw2_mat, unk2, sw2_zt_mat = d["sw2"], int(d["unk2"]), sw2p["sw2_zt"]
    hr10_mat, hr30_mat = d["hr10_pit"], d["hr30_pit"]
    kpl_by_date = d["kpl_by_date"]
    low_sh_mat, up_sh_mat = d["lower_shadow"], d["upper_shadow"]

    for i in range(n_rows):
        t, pk, j = int(ti_arr[i]), int(pk_arr[i]), int(j_arr[i])
        c6 = str(codes[j])

        lo_w = max(0, pk - 20)
        sl_l = al[lo_w:pk, j]
        d1_wave_len[i] = float(pk - (lo_w + int(np.nanargmin(sl_l)))) if (len(sl_l) > 0 and np.isfinite(sl_l).any()) else 5.0

        vs = 0
        for u in range(t, max(pk, t - 6), -1):
            if vol[u, j] < vol[u - 1, j]: vs += 1
            else: break
        d2_vol_shrink_str[i] = float(vs)

        p_ac = ac[pk + 1 : t + 1, j]
        p_ao = ao[pk + 1 : t + 1, j]
        p_ah = ah[pk + 1 : t + 1, j]
        p_al = al[pk + 1 : t + 1, j]
        p_vol = vol[pk + 1 : t + 1, j]
        p_ht = ht[pk + 1 : t + 1, j]

        d2_amp_pull_mean[i] = float(np.nanmean((p_ah - p_al) / np.maximum(p_ac, 1e-6)))
        d2_pull_yin_cnt[i] = float(np.sum(p_ac < p_ao))
        d2_pull_yang_cnt[i] = float(np.sum(p_ac > p_ao))
        d2_pull_min_l[i] = float(np.nanmin(p_al)) if np.isfinite(p_al).any() else float(ac[t, j])

        # New D2 pullback microstructure
        if len(p_vol) >= 2 and np.sum(p_vol > 0) >= 2:
            lv = np.log1p(np.maximum(p_vol, 0.0))
            xs = np.arange(len(lv), dtype=np.float64) - 0.5 * (len(lv) - 1)
            denom = float(np.sum(xs ** 2))
            d2_vol_shrink_slope[i] = float(np.sum(xs * (lv - np.mean(lv))) / denom) if denom > 1e-9 else 0.0
        c3 = ac[max(0, t - 2) : t + 1, j]
        d2_close_tight_3d[i] = float((np.nanmax(c3) - np.nanmin(c3)) / max(float(ac[t, j]), 1e-6))

        typ_p = (p_ao + p_ah + p_al + p_ac) / 4.0
        ok_vw = p_ht & np.isfinite(typ_p) & (p_vol > 0)
        if ok_vw.any():
            p_vwap = float(np.sum(typ_p[ok_vw] * p_vol[ok_vw]) / np.sum(p_vol[ok_vw]))
            d2_c_vs_pull_vwap[i] = float(ac[t, j] / max(p_vwap, 1e-6) - 1.0)
        typ_t = float((ao[t, j] + ah[t, j] + al[t, j] + ac[t, j]) / 4.0)
        d2_c_vs_vwap_t[i] = float(ac[t, j] / max(typ_t, 1e-6) - 1.0)

        up_m = (p_ac >= p_ao) & p_ht
        dn_m = (p_ac < p_ao) & p_ht
        up_v = float(np.mean(p_vol[up_m])) if up_m.any() else float(np.mean(p_vol))
        dn_v = float(np.mean(p_vol[dn_m])) if dn_m.any() else float(np.mean(p_vol))
        d2_up_dn_vol_rat[i] = float(up_v / max(dn_v, 1.0))
        d2_higher_low[i] = float((al[t, j] > al[max(0, t - 1), j]) and (al[t, j] > d2_pull_min_l[i] * 1.001))
        d2_pull_lsh_mean[i] = float(np.nanmean(low_sh_mat[pk + 1 : t + 1, j]))
        d2_pull_ush_mean[i] = float(np.nanmean(up_sh_mat[pk + 1 : t + 1, j]))

        s_id = int(sw2_mat[t, j])
        if 0 <= s_id < len(d["sw2_names"]) and s_id != unk2:
            d4_sw2_pull_alive_zt[i] = float(np.mean(sw2_zt_mat[pk + 1 : t + 1, s_id]))
            d4_sw2_new_follower[i] = float(np.sum((sw2_mat[t] == s_id) & (d["zt_streak"][t] == 1) & (np.arange(N) != j)))
            d4_sw2_other_zt_t[i] = float(np.sum((sw2_mat[t] == s_id) & d["is_zt"][t] & (np.arange(N) != j)))
            d4_sw2_up5_t[i] = float(np.sum((sw2_mat[t] == s_id) & (ret1[t] >= 0.05) & (np.arange(N) != j)))

        # KPL Wave-1 Plate Wingman Tracking (Fixes V2 NaN bug!)
        w1_plates: dict[str, int] = {}
        for u in range(max(0, pk - 5), pk + 1):
            ko = kpl_by_date.get(str(dates[u]))
            if ko:
                for pnm, _rk, pcnt in ko["code_plates"].get(c6, []):
                    w1_plates[pnm] = max(w1_plates.get(pnm, 0), int(pcnt))
        if w1_plates:
            d4_kpl_w1_plate_cnt[i] = float(len(w1_plates))
            # Pick main Wave-1 KPL plate (largest member count)
            top_pnm, top_pk_cnt = max(w1_plates.items(), key=lambda x: x[1])
            ko_t = kpl_by_date.get(str(dates[t]))
            zt_today_cnt = int(ko_t["plates"][top_pnm][1]) if (ko_t and top_pnm in ko_t["plates"]) else 0
            d4_kpl_w1_plate_zt_t[i] = float(zt_today_cnt)
            d4_kpl_w1_alive_ratio[i] = float(zt_today_cnt / max(top_pk_cnt, 1))
            p_cnts = []
            for u in range(pk + 1, t + 1):
                ko_u = kpl_by_date.get(str(dates[u]))
                p_cnts.append(int(ko_u["plates"][top_pnm][1]) if (ko_u and top_pnm in ko_u["plates"]) else 0)
            d4_kpl_w1_plate_zt_pull[i] = float(np.mean(p_cnts)) if p_cnts else 0.0

        hr10_sl = hr10_mat[max(0, pk - 5) : min(t + 1, pk + 2), j]
        hr30_sl = hr30_mat[max(0, pk - 5) : min(t + 1, pk + 2), j]
        d5_min_hr30_wave[i] = float(np.nanmin(hr30_sl)) if np.isfinite(hr30_sl).any() else 1.0
        d5_days_since_min_hr10[i] = float(t - (max(0, pk - 5) + int(np.nanargmin(hr10_sl)))) if np.isfinite(hr10_sl).any() else float(t - pk)
        d6_amihud_5d[i] = float(np.nanmean(np.abs(ret1[max(0, t - 4) : t + 1, j]) / np.maximum(amt[max(0, t - 4) : t + 1, j] / 1e8, 0.05)))

        seals, samts, obs = [], [], []
        for u in range(max(0, pk - 5), pk + 1):
            zt_u = zt_tape_detail.get((u, j))
            if zt_u is not None:
                if np.isfinite(zt_u[0]): seals.append(zt_u[0])
                samts.append(zt_u[1])
                obs.append(zt_u[2])
        if seals: d1_pk_avg_seal[i] = float(np.mean(seals))
        if samts: d1_pk_max_seal_amt[i] = float(np.max(samts))
        if obs: d1_pk_last_ob[i] = float(obs[-1])

    print("[280F 3/6] Merging Valuation, Concept/Biz (FIXED emerging), Fund Holdings, Top50 PM, Earnings Preannounce...")
    val = pd.read_parquet(VAL_PARQ, columns=["date", "code", "total_mv_yi", "peTTM_pit", "pbMRQ_pit", "psTTM_pit"])
    val = val[val["code"].isin(cand_codes) & val["date"].isin(cand_dates)].drop_duplicates(["date", "code"])
    df_eod = df_eod.merge(val, on=["date", "code"], how="left")
    del val

    # Concept / Biz (Read ALL 3 record types cleanly!)
    cb = pd.read_parquet(CONCEPT_BIZ_PARQ, columns=["record_type", "pit_avail_date", "code", "is_emerging_year_add"])
    cb = cb[cb["code"].isin(cand_codes)].copy()
    cb_kpl = cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"].sort_values(["code", "pit_avail_date"])
    cb_ir = cb[cb["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT"].sort_values(["code", "pit_avail_date"])
    kpl_c_dates = {str(c6): np.sort(g["pit_avail_date"].to_numpy(dtype=str)) for c6, g in cb_kpl.groupby("code", sort=False)}
    kpl_em_dates = {str(c6): np.sort(g.loc[g["is_emerging_year_add"] == True, "pit_avail_date"].to_numpy(dtype=str)) for c6, g in cb_kpl[cb_kpl["is_emerging_year_add"] == True].groupby("code", sort=False)}
    ir_c_dates = {str(c6): np.sort(g["pit_avail_date"].to_numpy(dtype=str)) for c6, g in cb_ir.groupby("code", sort=False)}
    del cb, cb_kpl, cb_ir

    # Fund Holdings & Top50 PM Holdings (strictly pit_avail_date <= date)
    fh_df = pd.read_parquet(FUND_HOLD_PARQ, columns=["code", "pit_avail_date", "fund_cnt", "hold_pct_float", "fund_cnt_qoq"]).sort_values(["code", "pit_avail_date"])
    fh_df = fh_df[fh_df["code"].isin(cand_codes)]
    fh_by_c = {str(c6): (g["pit_avail_date"].to_numpy(dtype=str), g["fund_cnt"].to_numpy(dtype=np.float32), g["hold_pct_float"].to_numpy(dtype=np.float32), g["fund_cnt_qoq"].to_numpy(dtype=np.float32)) for c6, g in fh_df.groupby("code", sort=False)}
    del fh_df

    pm_df = pd.read_parquet(TOP50_PM_PARQ, columns=["stock_code", "pit_avail_date", "fund_code", "is_new_or_heavy_add"])
    pm_df["c6"] = pm_df["stock_code"].astype(str).str[:6].str.zfill(6)
    pm_df = pm_df[pm_df["c6"].isin(cand_codes)].groupby(["c6", "pit_avail_date"], as_index=False).agg(pm_cnt=("fund_code", "nunique"), pm_add=("is_new_or_heavy_add", "sum")).sort_values(["c6", "pit_avail_date"])
    pm_by_c = {str(c6): (g["pit_avail_date"].to_numpy(dtype=str), g["pm_cnt"].to_numpy(dtype=np.float32), g["pm_add"].to_numpy(dtype=np.float32)) for c6, g in pm_df.groupby("c6", sort=False)}
    del pm_df

    # Earnings Preannounce (strictly NOTICE_DATE <= date)
    ep_df = pd.read_parquet(EARN_PRE_PARQ, columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_TYPE"]).dropna(subset=["SECURITY_CODE", "NOTICE_DATE"])
    ep_df["c6"] = ep_df["SECURITY_CODE"].astype(str).str.zfill(6)
    ep_df["nd"] = ep_df["NOTICE_DATE"].astype(str).str[:10]
    ep_df = ep_df[ep_df["c6"].isin(cand_codes) & (ep_df["nd"] >= "2020-01-01")].sort_values(["c6", "nd"])
    ep_pos = {str(c6): np.sort(g.loc[g["PREDICT_TYPE"].astype(str).str.contains("增|扭亏|盈"), "nd"].to_numpy(dtype=str)) for c6, g in ep_df.groupby("c6", sort=False)}
    ep_neg = {str(c6): np.sort(g.loc[g["PREDICT_TYPE"].astype(str).str.contains("减|首亏|续亏|降"), "nd"].to_numpy(dtype=str)) for c6, g in ep_df.groupby("c6", sort=False)}
    del ep_df

    codes_str_arr = df_eod["code"].to_numpy(dtype=str)
    dates_str_arr = df_eod["date"].to_numpy(dtype=str)
    dt_series = pd.to_datetime(df_eod["date"])
    s_d30 = (dt_series - pd.Timedelta(days=30)).dt.strftime("%Y-%m-%d").to_numpy()
    s_d90 = (dt_series - pd.Timedelta(days=90)).dt.strftime("%Y-%m-%d").to_numpy()
    s_d365 = (dt_series - pd.Timedelta(days=365)).dt.strftime("%Y-%m-%d").to_numpy()

    d7_kpl_c_cnt = np.zeros(n_rows, dtype=np.float32)
    d7_ir_c_cnt = np.zeros(n_rows, dtype=np.float32)
    d7_has_em_kpl = np.zeros(n_rows, dtype=np.float32)
    d7_kpl_new_30d = np.zeros(n_rows, dtype=np.float32)
    d7_kpl_new_90d = np.zeros(n_rows, dtype=np.float32)
    d7_ir_new_30d = np.zeros(n_rows, dtype=np.float32)
    d7_fund_cnt = np.zeros(n_rows, dtype=np.float32)
    d7_fund_pct = np.zeros(n_rows, dtype=np.float32)
    d7_fund_qoq = np.zeros(n_rows, dtype=np.float32)
    d7_pm50_cnt = np.zeros(n_rows, dtype=np.float32)
    d7_earn_pos_90d = np.zeros(n_rows, dtype=np.float32)
    d7_earn_neg_90d = np.zeros(n_rows, dtype=np.float32)

    for i in range(n_rows):
        c6, dt_i = codes_str_arr[i], dates_str_arr[i]
        kd = kpl_c_dates.get(c6)
        if kd is not None:
            d7_kpl_c_cnt[i] = float(bisect.bisect_right(kd, dt_i))
            d7_kpl_new_30d[i] = float(bisect.bisect_right(kd, dt_i) - bisect.bisect_left(kd, s_d30[i]))
            d7_kpl_new_90d[i] = float(bisect.bisect_right(kd, dt_i) - bisect.bisect_left(kd, s_d90[i]))
        ked = kpl_em_dates.get(c6)
        if ked is not None:
            d7_has_em_kpl[i] = float((bisect.bisect_right(ked, dt_i) - bisect.bisect_left(ked, s_d365[i])) > 0)
        ird = ir_c_dates.get(c6)
        if ird is not None:
            d7_ir_c_cnt[i] = float(bisect.bisect_right(ird, dt_i))
            d7_ir_new_30d[i] = float(bisect.bisect_right(ird, dt_i) - bisect.bisect_left(ird, s_d30[i]))
        fht = fh_by_c.get(c6)
        if fht is not None:
            idx = bisect.bisect_right(fht[0], dt_i) - 1
            if idx >= 0:
                d7_fund_cnt[i], d7_fund_pct[i], d7_fund_qoq[i] = fht[1][idx], fht[2][idx], fht[3][idx]
        pmt = pm_by_c.get(c6)
        if pmt is not None:
            idx = bisect.bisect_right(pmt[0], dt_i) - 1
            if idx >= 0:
                d7_pm50_cnt[i] = pmt[1][idx]
        epp = ep_pos.get(c6)
        if epp is not None and len(epp):
            d7_earn_pos_90d[i] = float((bisect.bisect_right(epp, dt_i) - bisect.bisect_left(epp, s_d90[i])) > 0)
        epn = ep_neg.get(c6)
        if epn is not None and len(epn):
            d7_earn_neg_90d[i] = float((bisect.bisect_right(epn, dt_i) - bisect.bisect_left(epn, s_d90[i])) > 0)

    print("[280F 4/6] Loading LHB deep rolling, IR QA, Notices, News, Flash & Community (SQLite mode=ro)...")
    ths = pd.read_parquet(THS_YOUZI_PARQ, columns=["date", "stock_code", "is_three", "all_inflow", "cap_inflow", "cap_count", "org_inflow", "org_count", "capital_icons_str"])
    ths = ths[ths["stock_code"].astype(str).str.zfill(6).isin(cand_codes)].sort_values(["date", "stock_code", "is_three"]).drop_duplicates(["date", "stock_code"], keep="first")
    ths_ext = {}
    for r in ths.itertuples(index=False):
        t_v, j_v = d2i.get(str(r.date)[:10]), c2j.get(str(r.stock_code).zfill(6))
        if t_v is None or j_v is None: continue
        ic_s = str(r.capital_icons_str or "")
        has_fam = 1 if any(k in ic_s for k in ("章盟主", "方新侠", "作手新一", "炒股养家", "宁波桑田路", "赵老哥", "欢乐海岸", "呼家楼", "古北路", "交易猿", "六一中路")) else 0
        has_q = 1 if "量化" in ic_s else 0
        ths_ext[(int(t_v), int(j_v))] = (0.0 if pd.isna(r.all_inflow) else float(r.all_inflow)/1e4, 0.0 if pd.isna(r.cap_inflow) else float(r.cap_inflow)/1e4, int(r.cap_count or 0), 0.0 if pd.isna(r.org_inflow) else float(r.org_inflow)/1e4, int(r.org_count or 0), has_fam, has_q)
    del ths

    lhb_map = hub["aux_maps"]["lhb_map"]
    d3_w1_days = np.zeros(n_rows, dtype=np.float32); d3_pull_days = np.zeros(n_rows, dtype=np.float32)
    d3_cap_cnt = np.zeros(n_rows, dtype=np.float32); d3_org_cnt = np.zeros(n_rows, dtype=np.float32)
    d3_fam_in_pull = np.zeros(n_rows, dtype=np.float32); d3_fam_reflow = np.zeros(n_rows, dtype=np.float32)
    d3_org_in_pull = np.zeros(n_rows, dtype=np.float32); d3_org_pull_net = np.zeros(n_rows, dtype=np.float32)
    d3_quant_net = np.zeros(n_rows, dtype=np.float32); d3_quant_cnt = np.zeros(n_rows, dtype=np.float32)
    d3_lhasa_mean = np.zeros(n_rows, dtype=np.float32); d3_lhasa_pull_max = np.zeros(n_rows, dtype=np.float32)
    d3_lhasa_trend = np.zeros(n_rows, dtype=np.float32)
    d3_hhi_mean = np.zeros(n_rows, dtype=np.float32); d3_top1_buy_max = np.zeros(n_rows, dtype=np.float32)
    d3_tot_net = np.zeros(n_rows, dtype=np.float32); d3_bs_net = np.zeros(n_rows, dtype=np.float32)
    d3_wave_amt_sum = np.zeros(n_rows, dtype=np.float32)

    for i in range(n_rows):
        t, pk, j = int(ti_arr[i]), int(pk_arr[i]), int(j_arr[i])
        lo = max(0, pk - 10)
        d3_wave_amt_sum[i] = float(np.sum(amt[lo:t, j]) / 1e4)
        lh_vals, hhi_vals, lh_w1, lh_pull = [], [], [], []
        fam_w1, fam_pl = False, False
        for u in range(lo, t):
            tr_u = ths_ext.get((u, j))
            if tr_u is not None:
                d3_cap_cnt[i] += tr_u[2]; d3_org_cnt[i] += tr_u[4]; d3_quant_cnt[i] += tr_u[6]
                if u <= pk and tr_u[5] > 0: fam_w1 = True
                if u > pk:
                    if tr_u[5] > 0: d3_fam_in_pull[i] = 1.0; fam_pl = True
                    if tr_u[3] > 0: d3_org_in_pull[i] = 1.0
            lr_u = lhb_map.get((u, j))
            if lr_u is not None:
                if u <= pk:
                    d3_w1_days[i] += 1.0; lh_w1.append(lr_u[0])
                else:
                    d3_pull_days[i] += 1.0; lh_pull.append(lr_u[0])
                    d3_org_pull_net[i] += lr_u[3]
                lh_vals.append(lr_u[0]); hhi_vals.append(lr_u[2])
                d3_top1_buy_max[i] = max(d3_top1_buy_max[i], lr_u[1])
                d3_tot_net[i] += lr_u[4]; d3_quant_net[i] += lr_u[5]; d3_bs_net[i] += lr_u[6]
        d3_fam_reflow[i] = float(fam_w1 and fam_pl)
        if lh_vals:
            d3_lhasa_mean[i] = float(np.mean(lh_vals)); d3_hhi_mean[i] = float(np.mean(hhi_vals))
        if lh_pull:
            d3_lhasa_pull_max[i] = float(np.max(lh_pull))
        if lh_w1 and lh_pull:
            d3_lhasa_trend[i] = float(np.mean(lh_pull) - np.mean(lh_w1))

    # IR QA, Notices, News, Flash, Community
    ir_by_code = defaultdict(list)
    con_ir = sqlite3.connect(f"file:{IR_QA_DB}?mode=ro", uri=True)
    for sc, pub in con_ir.execute("SELECT sec_code, pub_datetime_cst FROM ir_qa"):
        c6 = str(sc or "").zfill(6)
        if c6 in cand_codes and pub: ir_by_code[c6].append(str(pub)[:19])
    con_ir.close()
    ir_arr_code = {c6: np.array(sorted(lst), dtype=str) for c6, lst in ir_by_code.items()}

    rh_tmp, abn_tmp, inq_tmp, pos_tmp, alln_tmp = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    con_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    for sc, pub, tit in con_cn.execute("SELECT sec_code, pub_datetime_cst, title FROM notices"):
        c6 = str(sc or "").zfill(6)
        if c6 not in cand_codes or not pub: continue
        p_s, t_s = str(pub)[:19], str(tit or "")
        alln_tmp[c6].append(p_s)
        if RISK_HINT_RE.search(t_s): rh_tmp[c6].append(p_s)
        if ABN_NOTICE_RE.search(t_s): abn_tmp[c6].append(p_s)
        if INQUIRY_RE.search(t_s) and not any(w in t_s for w in TRUE_REG_EXC): inq_tmp[c6].append(p_s)
        if POS_NOTICE_RE.search(t_s): pos_tmp[c6].append(p_s)
    con_cn.close()
    rtx = pd.read_parquet(REG_TOX_PARQ, columns=["sec_code", "pub_datetime_cst", "title"])
    for r in rtx.itertuples(index=False):
        c6 = str(r.sec_code).zfill(6)
        if c6 not in cand_codes or not r.pub_datetime_cst: continue
        p_s, t_s = str(r.pub_datetime_cst)[:19], str(r.title or "")
        alln_tmp[c6].append(p_s)
        if RISK_HINT_RE.search(t_s): rh_tmp[c6].append(p_s)
        if ABN_NOTICE_RE.search(t_s): abn_tmp[c6].append(p_s)
        if INQUIRY_RE.search(t_s) and not any(w in t_s for w in TRUE_REG_EXC): inq_tmp[c6].append(p_s)
        if POS_NOTICE_RE.search(t_s): pos_tmp[c6].append(p_s)
    del rtx
    def sort_dict(mp): return {k: np.array(sorted(set(v)), dtype=str) for k, v in mp.items()}
    rh_d, abn_d, inq_d, pos_d, alln_d = sort_dict(rh_tmp), sort_dict(abn_tmp), sort_dict(inq_tmp), sort_dict(pos_tmp), sort_dict(alln_tmp)

    xq_pre15, gb_pre15 = defaultdict(int), defaultdict(int)
    con_xg = sqlite3.connect(f"file:{XQ_GB_DB}?mode=ro", uri=True)
    for sym, dt_s in con_xg.execute("SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2020-07-01' AND created_time_str <= '2026-11-13 23:59:59'"):
        c6 = str(sym)[-6:].zfill(6)
        if c6 in cand_codes and str(dt_s)[11:19] <= "15:00:00": xq_pre15[(c6, str(dt_s)[:10])] += 1
    con_xg.close()
    con_cm = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
    for src, sym, dt_s in con_cm.execute("SELECT source, symbol, pub_datetime_cst FROM community_posts WHERE source IN ('xueqiu','eastmoney_guba') AND pub_datetime_cst >= '2020-07-01'"):
        c6 = str(sym or "")[-6:].zfill(6)
        if c6 not in cand_codes or str(dt_s)[11:19] > "15:00:00": continue
        ds_p = str(dt_s)[:10]
        if src == "xueqiu" and ds_p >= "2026-11-14": xq_pre15[(c6, ds_p)] += 1
        elif src == "eastmoney_guba": gb_pre15[(c6, ds_p)] += 1
    con_cm.close()

    stock_names = hub["stock_names"]
    nm_to_code = {str(nm).replace("*", "").replace("ST", "").strip(): c6 for c6, nm in stock_names.items() if c6 in cand_codes and len(str(nm).strip()) >= 3}
    nm_keys = sorted(nm_to_code.keys(), key=len, reverse=True)
    nm_pats = [re.compile("|".join(re.escape(x) for x in nm_keys[k : k + 800])) for k in range(0, len(nm_keys), 800)]
    news_by_code = defaultdict(list)
    con_nw = sqlite3.connect(f"file:{NEWS_DB}?mode=ro", uri=True)
    for pub_s, tit in con_nw.execute("SELECT pub_datetime_cst, title FROM news_pit"):
        t_s = str(tit or "")
        if not t_s: continue
        p_s = str(pub_s or "")[:19]
        for pat in nm_pats:
            for m_nm in pat.findall(t_s):
                c6 = nm_to_code.get(m_nm)
                if c6: news_by_code[c6].append(p_s)
    con_nw.close()
    news_d = sort_dict(news_by_code)

    flash_by_code = defaultdict(list)
    if FLASH_DB.exists():
        con_fl = sqlite3.connect(f"file:{FLASH_DB}?mode=ro", uri=True)
        for pub_s, tit in con_fl.execute("SELECT pub_datetime_cst, title FROM flash_news WHERE pub_datetime_cst >= '2020-07-01'"):
            t_s = str(tit or "")
            if not t_s: continue
            p_s = str(pub_s or "")[:19]
            for pat in nm_pats:
                for m_nm in pat.findall(t_s):
                    c6 = nm_to_code.get(m_nm)
                    if c6: flash_by_code[c6].append(p_s)
        con_fl.close()
    flash_d = sort_dict(flash_by_code)

    print("[280F 5/6] Assembling all 275+ PIT factors across 9 dimensions...")
    s_d5 = (dt_series - pd.Timedelta(days=5)).dt.strftime("%Y-%m-%d").to_numpy()
    s_d10 = (dt_series - pd.Timedelta(days=10)).dt.strftime("%Y-%m-%d").to_numpy()
    s_d15 = (dt_series - pd.Timedelta(days=15)).dt.strftime("%Y-%m-%d").to_numpy()
    s_d20 = (dt_series - pd.Timedelta(days=20)).dt.strftime("%Y-%m-%d").to_numpy()

    d7_rh10 = np.zeros(n_rows, dtype=np.float32); d7_rh90 = np.zeros(n_rows, dtype=np.float32)
    d5_abn10 = np.zeros(n_rows, dtype=np.float32); d5_abn30 = np.zeros(n_rows, dtype=np.float32)
    d7_inq10 = np.zeros(n_rows, dtype=np.float32); d7_inq30 = np.zeros(n_rows, dtype=np.float32)
    d7_pos10 = np.zeros(n_rows, dtype=np.float32); d7_n5 = np.zeros(n_rows, dtype=np.float32); d7_n20 = np.zeros(n_rows, dtype=np.float32)
    d7_ir5 = np.zeros(n_rows, dtype=np.float32); d7_ir15 = np.zeros(n_rows, dtype=np.float32); d7_ir30 = np.zeros(n_rows, dtype=np.float32)
    d7_xq_t = np.zeros(n_rows, dtype=np.float32); d7_xq_3d = np.zeros(n_rows, dtype=np.float32); d7_xq_20d = np.zeros(n_rows, dtype=np.float32)
    d7_gb_t = np.zeros(n_rows, dtype=np.float32); d7_gb_3d = np.zeros(n_rows, dtype=np.float32)
    d7_news5 = np.zeros(n_rows, dtype=np.float32); d7_flash5 = np.zeros(n_rows, dtype=np.float32)

    for i in range(n_rows):
        c6, dt_i = codes_str_arr[i], dates_str_arr[i]
        cut_hms = dt_i + " 14:55:00"
        d7_rh10[i] = float(_count_in_dt_range(rh_d.get(c6), s_d10[i], cut_hms))
        d7_rh90[i] = float(_count_in_dt_range(rh_d.get(c6), s_d90[i], cut_hms))
        d5_abn10[i] = float(_count_in_dt_range(abn_d.get(c6), s_d10[i], cut_hms))
        d5_abn30[i] = float(_count_in_dt_range(abn_d.get(c6), s_d30[i], cut_hms))
        d7_inq10[i] = float(_count_in_dt_range(inq_d.get(c6), s_d10[i], cut_hms))
        d7_inq30[i] = float(_count_in_dt_range(inq_d.get(c6), s_d30[i], cut_hms))
        d7_pos10[i] = float(_count_in_dt_range(pos_d.get(c6), s_d10[i], cut_hms))
        d7_n5[i] = float(_count_in_dt_range(alln_d.get(c6), s_d5[i], cut_hms))
        d7_n20[i] = float(_count_in_dt_range(alln_d.get(c6), s_d20[i], cut_hms))
        d7_ir5[i] = float(_count_in_dt_range(ir_arr_code.get(c6), s_d5[i], cut_hms))
        d7_ir15[i] = float(_count_in_dt_range(ir_arr_code.get(c6), s_d15[i], cut_hms))
        d7_ir30[i] = float(_count_in_dt_range(ir_arr_code.get(c6), s_d30[i], cut_hms))
        d7_news5[i] = float(_count_in_dt_range(news_d.get(c6), s_d5[i], cut_hms))
        d7_flash5[i] = float(_count_in_dt_range(flash_d.get(c6), s_d5[i], cut_hms))

        t_i = int(ti_arr[i])
        d7_xq_t[i], d7_gb_t[i] = float(xq_pre15.get((c6, dt_i), 0)), float(gb_pre15.get((c6, dt_i), 0))
        s_xq3 = s_gb3 = 0
        for u in range(max(0, t_i - 2), t_i + 1):
            du = str(dates[u])
            s_xq3 += xq_pre15.get((c6, du), 0); s_gb3 += gb_pre15.get((c6, du), 0)
        d7_xq_3d[i], d7_gb_3d[i] = float(s_xq3), float(s_gb3)
        s_xq20 = 0
        for u in range(max(0, t_i - 19), t_i + 1):
            s_xq20 += xq_pre15.get((c6, str(dates[u])), 0)
        d7_xq_20d[i] = float(s_xq20)

    reg_df = pd.read_parquet(REGIME_PARQ, columns=[
        "trade_date", "text_regime_t1", "heat_hhi_5d_t1", "top3_share_20d_t1", "top3_jaccard_5d_t1", "top3_20v120_z_t1"
    ]).rename(columns={"trade_date": "date"})
    df_eod = df_eod.merge(reg_df, on="date", how="left")

    dim_map: dict[str, str] = {}
    new_cols: dict[str, np.ndarray] = {}
    def add_f(name: str, vals: Any, dim: str) -> None:
        new_cols[name] = np.asarray(vals, dtype=np.float32)
        dim_map[name] = dim

    # D1 (31 factors)
    D1 = "D1_wave_monster"
    add_f("d1_wave_gain", df_eod["wave_gain"], D1)
    add_f("d1_wave_gain_15d", wave_gain_15[pk_arr, j_arr], D1)
    add_f("d1_max_streak_pk", df_eod["max_streak_pk"], D1)
    add_f("d1_max_turn_streak_pk", max_turn_str_10[pk_arr, j_arr], D1)
    add_f("d1_zt_cnt_20", df_eod["zt_cnt_20_pk"], D1)
    add_f("d1_zt_cnt_10", zt_10[pk_arr, j_arr], D1)
    add_f("d1_big_yang_20", big_y20[pk_arr, j_arr], D1)
    add_f("d1_one_word_cnt_20", ow_20[pk_arr, j_arr], D1)
    add_f("d1_one_word_ratio_20", ow_20[pk_arr, j_arr] / np.maximum(df_eod["zt_cnt_20_pk"].to_numpy(float), 1.0), D1)
    add_f("d1_is_top_space", df_eod["is_top_space"], D1)
    add_f("d1_is_abs_top_space", df_eod["is_abs_top_space"], D1)
    add_f("d1_m_high_board", df_eod["m_high_board"], D1)
    add_f("d1_m_trend_monster", df_eod["m_trend_monster"], D1)
    add_f("d1_m_big_capacity", df_eod["m_big_capacity"], D1)
    add_f("d1_m_leader_plate", df_eod["m_leader_plate"], D1)
    add_f("d1_m_tier_cnt", df_eod["m_tier_cnt"], D1)
    h250_pk, l250_pk, ac_pk, ma250_pk, l60_pk = hi250[pk_arr, j_arr], lo250[pk_arr, j_arr], ac[pk_arr, j_arr], ma250[pk_arr, j_arr], lo60[pk_arr, j_arr]
    add_f("d1_pk_pos250", np.where(h250_pk > l250_pk, (ac_pk - l250_pk) / (h250_pk - l250_pk), 0.5), D1)
    add_f("d1_pk_vs_ma250", np.where(ma250_pk > 0, ac_pk / ma250_pk - 1.0, 0.0), D1)
    add_f("d1_pk_vs_60d_low", np.where(l60_pk > 0, ac_pk / l60_pk - 1.0, 0.0), D1)
    add_f("d1_wave_len_days", d1_wave_len, D1)
    add_f("d1_wave_speed", df_eod["wave_gain"].to_numpy(float) / np.maximum(d1_wave_len, 1.0), D1)
    add_f("d1_amt_rank_pk", df_eod["wave_min_amt_rank"], D1)
    add_f("d1_pk_amt_yi", df_eod["wave_peak_amt_yi"], D1)
    add_f("d1_avg_amt5_pk", df_eod["wave_avg_amt5_yi"], D1)
    add_f("d1_pk_min_seal_min", df_eod["pk_min_seal_min"], D1)
    add_f("d1_pk_avg_seal_min", d1_pk_avg_seal, D1)
    add_f("d1_pk_max_seal_amt_yi", d1_pk_max_seal_amt, D1)
    add_f("d1_pk_tot_open_cnt", df_eod["pk_tot_open_cnt"], D1)
    add_f("d1_pk_seal_amt_ratio", d1_pk_max_seal_amt / np.maximum(df_eod["wave_peak_amt_yi"].to_numpy(float), 0.1), D1)
    add_f("d1_pk_seal_fmv_pct", d1_pk_max_seal_amt / np.maximum(df_eod["real_free_mcap_yi"].to_numpy(float), 0.5), D1)
    add_f("d1_pk_last_open_cnt", d1_pk_last_ob, D1)

    # D2 (50 factors)
    D2 = "D2_pullback_tech"
    add_f("d2_w_days", df_eod["w_days"], D2)
    add_f("d2_pull_dd_pct", df_eod["pull_dd_pct"], D2)
    add_f("d2_retrace_fib", df_eod["retrace_fib"], D2)
    add_f("d2_rebound_vs_pk", df_eod["rebound_vs_pk"], D2)
    add_f("d2_rebound_from_low", ac[ti_arr, j_arr] / np.maximum(d2_pull_min_l, 1e-6) - 1.0, D2)
    add_f("d2_vol_ratio_pk", df_eod["vol_ratio_pk"], D2)
    add_f("d2_pull_min_vol_ratio", df_eod["pull_min_vol_ratio"], D2)
    add_f("d2_vol_vs_ma5", vol[ti_arr, j_arr] / np.maximum(vol_ma5[ti_arr, j_arr], 1.0), D2)
    add_f("d2_vol_vs_ma20", vol[ti_arr, j_arr] / np.maximum(vol_ma20[ti_arr, j_arr], 1.0), D2)
    add_f("d2_vol_shrink_streak", d2_vol_shrink_str, D2)
    add_f("d2_vol_shrink_slope", d2_vol_shrink_slope, D2)
    add_f("d2_amp_ratio", df_eod["amp_ratio"], D2)
    add_f("d2_amp_t", df_eod["amp_t"], D2)
    add_f("d2_amp_pull_mean", d2_amp_pull_mean, D2)
    add_f("d2_amp_t_vs_pull", df_eod["amp_t"].to_numpy(float) / np.maximum(d2_amp_pull_mean, 1e-4), D2)
    add_f("d2_close_tight_3d", d2_close_tight_3d, D2)
    add_f("d2_close_vs_pull_vwap", d2_c_vs_pull_vwap, D2)
    add_f("d2_close_vs_vwap_t", d2_c_vs_vwap_t, D2)
    add_f("d2_up_dn_vol_ratio", d2_up_dn_vol_rat, D2)
    add_f("d2_higher_low_flag", d2_higher_low, D2)
    add_f("d2_pull_lsh_mean", d2_pull_lsh_mean, D2)
    add_f("d2_pull_ush_mean", d2_pull_ush_mean, D2)
    add_f("d2_dist_ma5", df_eod["dist_ma5_t"], D2)
    add_f("d2_dist_ma10", df_eod["dist_ma10_t"], D2)
    add_f("d2_dist_ma20", df_eod["dist_ma20_t"], D2)
    m60_t = ma60[ti_arr, j_arr]
    add_f("d2_dist_ma60", np.where(m60_t > 0, ac[ti_arr, j_arr] / m60_t - 1.0, 0.0), D2)
    m5_t, m5_3 = ma5[ti_arr, j_arr], ma5[np.maximum(0, ti_arr - 3), j_arr]
    m10_t, m20_t, m20_5 = ma10[ti_arr, j_arr], ma20[ti_arr, j_arr], ma20[np.maximum(0, ti_arr - 5), j_arr]
    add_f("d2_ma5_slope_3d", np.where(m5_3 > 0, m5_t / m5_3 - 1.0, 0.0), D2)
    add_f("d2_ma10_slope_5d", df_eod["ma10_slope_5d"], D2)
    add_f("d2_ma20_slope_5d", np.where(m20_5 > 0, m20_t / m20_5 - 1.0, 0.0), D2)
    add_f("d2_ma5_ma10_gap", np.where(m10_t > 0, m5_t / m10_t - 1.0, 0.0), D2)
    add_f("d2_ma_bull_align", df_eod["ma_bull_align"], D2)
    ma_max, ma_min = np.maximum(np.maximum(m5_t, m10_t), m20_t), np.minimum(np.minimum(m5_t, m10_t), m20_t)
    add_f("d2_ma_adhesion", np.where(m20_t > 0, (ma_max - ma_min) / m20_t, 0.0), D2)
    add_f("d2_ma5_cross_flag", (ac[ti_arr, j_arr] > m5_t) & (ac[np.maximum(0, ti_arr - 1), j_arr] <= ma5[np.maximum(0, ti_arr - 1), j_arr]), D2)
    add_f("d2_touch_ma10", df_eod["b1_ma10"], D2)
    add_f("d2_touch_ma20", df_eod["b1_ma20"], D2)
    add_f("d2_ret1_t", df_eod["ret1_t"], D2)
    add_f("d2_ret3_t", ac[ti_arr, j_arr] / np.maximum(ac[np.maximum(0, ti_arr - 3), j_arr], 1e-6) - 1.0, D2)
    add_f("d2_ret5_t", ac[ti_arr, j_arr] / np.maximum(ac[np.maximum(0, ti_arr - 5), j_arr], 1e-6) - 1.0, D2)
    add_f("d2_clv_t", df_eod["clv_t"], D2)
    add_f("d2_body_ratio_t", (ac[ti_arr, j_arr] - ao[ti_arr, j_arr]) / np.maximum(ah[ti_arr, j_arr] - al[ti_arr, j_arr], 1e-6), D2)
    add_f("d2_lsh_t", df_eod["lsh_t"], D2)
    add_f("d2_ush_t", df_eod["ush_t"], D2)
    add_f("d2_vol_rebound_ratio", vol[ti_arr, j_arr] / np.maximum(vol[np.maximum(0, ti_arr - 1), j_arr], 1.0), D2)
    add_f("d2_pull_dt_cnt", df_eod["pull_dt_cnt"], D2)
    add_f("d2_pull_yin_cnt", d2_pull_yin_cnt, D2)
    add_f("d2_pull_yang_cnt", d2_pull_yang_cnt, D2)
    add_f("d2_top_vol_yin", df_eod["top_vol_yin"], D2)
    add_f("d2_pos20_t", df_eod["pos20_t"], D2)
    add_f("d2_pos60_t", df_eod["pos60_t"], D2)
    add_f("d2_rsi6_t", rsi6[ti_arr, j_arr], D2)

    # D3 (32 factors)
    D3 = "D3_lhb_youzi"
    add_f("d3_lhb_days_eod", df_eod["lhb_days_eod"], D3)
    add_f("d3_lhb_w1_days", d3_w1_days, D3)
    add_f("d3_lhb_pull_days", d3_pull_days, D3)
    add_f("d3_lhb_reflow_eod", df_eod["lhb_reflow_eod"], D3)
    add_f("d3_fam_reflow_pull", d3_fam_reflow, D3)
    add_f("d3_cap_in_eod", df_eod["lhb_cap_pre_eod"], D3)
    add_f("d3_cap_in_pct_amt", df_eod["lhb_cap_pre_eod"].to_numpy(float) / np.maximum(d3_wave_amt_sum, 1.0), D3)
    add_f("d3_cap_cnt_eod", d3_cap_cnt, D3)
    add_f("d3_fam_cnt_eod", df_eod["lhb_fam_cnt_eod"], D3)
    add_f("d3_has_famous_eod", (df_eod["lhb_fam_cnt_eod"] > 0).astype(float), D3)
    add_f("d3_fam_in_pull", d3_fam_in_pull, D3)
    add_f("d3_org_in_eod", df_eod["lhb_org_pre_eod"], D3)
    add_f("d3_org_cnt_eod", d3_org_cnt, D3)
    add_f("d3_org_in_pct_amt", df_eod["lhb_org_pre_eod"].to_numpy(float) / np.maximum(d3_wave_amt_sum, 1.0), D3)
    add_f("d3_has_org_eod", (df_eod["lhb_org_pre_eod"] > 0).astype(float), D3)
    add_f("d3_org_in_pull", d3_org_in_pull, D3)
    add_f("d3_org_pull_net_wan", d3_org_pull_net, D3)
    add_f("d3_all_in_eod", df_eod["lhb_all_pre_eod"], D3)
    add_f("d3_tot_net_eod", d3_tot_net, D3)
    add_f("d3_bs_net_ratio", d3_bs_net / np.maximum(d3_wave_amt_sum, 1.0), D3)
    add_f("d3_quant_net_eod", d3_quant_net, D3)
    add_f("d3_quant_cnt_eod", d3_quant_cnt, D3)
    add_f("d3_lhasa_max_eod", df_eod["lhb_lhasa_max_eod"], D3)
    add_f("d3_lhasa_mean_eod", d3_lhasa_mean, D3)
    add_f("d3_lhasa_pull_max", d3_lhasa_pull_max, D3)
    add_f("d3_lhasa_trend", d3_lhasa_trend, D3)
    add_f("d3_no_lhasa_eod", np.where(df_eod["lhb_days_eod"] > 0, (df_eod["lhb_lhasa_max_eod"] < 0.10).astype(float), 0.5), D3)
    add_f("d3_hhi_max_eod", df_eod["lhb_hhi_max_eod"], D3)
    add_f("d3_hhi_mean_eod", d3_hhi_mean, D3)
    add_f("d3_top1_buy_max_eod", d3_top1_buy_max, D3)
    add_f("d3_inst_minus_lhasa", (df_eod["lhb_org_pre_eod"] > 0).astype(float) - df_eod["lhb_lhasa_max_eod"].to_numpy(float), D3)
    add_f("d3_youzi_minus_lhasa", (df_eod["lhb_cap_pre_eod"] > 0).astype(float) - df_eod["lhb_lhasa_max_eod"].to_numpy(float), D3)

    # D4 (37 factors, including fixed KPL Wave-1 plate wingman echelon!)
    D4 = "D4_sector_heat"
    sw_t = sw2_mat[ti_arr, j_arr]
    sw_valid = (sw_t >= 0) & (sw_t < len(d["sw2_names"])) & (sw_t != unk2)
    def sw_pick(arr_ts):
        v = np.full(n_rows, np.nan, dtype=np.float32)
        v[sw_valid] = arr_ts[ti_arr[sw_valid], sw_t[sw_valid]]
        return v
    add_f("d4_sw2_r1_t", sw_pick(sw2p["sw2_ew"]), D4)
    add_f("d4_sw2_r3_t", sw_pick(sw2p["sw2_r3"]), D4)
    add_f("d4_sw2_r5_t", df_eod["sw2_r5_t"], D4)
    add_f("d4_sw2_r10_t", sw_pick(sw2p["sw2_r10"]), D4)
    add_f("d4_sw2_ex3_t", df_eod["sw2_ex3_t"], D4)
    add_f("d4_sw2_ex5_t", df_eod["sw2_ex5_t"], D4)
    add_f("d4_sw2_ex10_t", sw_pick(sw2p["sw2_ex10"]), D4)
    add_f("d4_sw2_pull_ex", df_eod["sw2_pull_ex"], D4)
    add_f("d4_sw2_zt_1d", sw_pick(sw2p["sw2_zt"]), D4)
    add_f("d4_sw2_zt_3d", df_eod["sw2_zt_3d"], D4)
    add_f("d4_sw2_zt_5d", df_eod["sw2_zt_5d"], D4)
    add_f("d4_sw2_zt_10d", sw_pick(sw2p["sw2_zt10"]), D4)
    add_f("d4_sw2_strong_1d", sw_pick(sw2p["sw2_strong"]), D4)
    add_f("d4_sw2_lb2_1d", sw_pick(sw2p["sw2_lb2"]), D4)
    add_f("d4_sw2_rk_r5", df_eod["sw2_rk_r5"], D4)
    add_f("d4_sw2_rk_r10", df_eod["sw2_rk_r10"], D4)
    add_f("d4_sw2_rk_zt5", df_eod["sw2_rk_zt5"], D4)
    add_f("d4_sw2_pull_alive_zt", d4_sw2_pull_alive_zt, D4)
    add_f("d4_sw2_new_follower", d4_sw2_new_follower, D4)
    add_f("d4_sw2_other_zt_t", d4_sw2_other_zt_t, D4)
    add_f("d4_sw2_up5_t", d4_sw2_up5_t, D4)
    add_f("d4_kpl_w1_plate_cnt", d4_kpl_w1_plate_cnt, D4)
    add_f("d4_kpl_w1_plate_zt_t", d4_kpl_w1_plate_zt_t, D4)
    add_f("d4_kpl_w1_plate_zt_pull", d4_kpl_w1_plate_zt_pull, D4)
    add_f("d4_kpl_w1_alive_ratio", d4_kpl_w1_alive_ratio, D4)
    fsw = hub["flash_sw2"]
    add_f("d4_fh_share_5d", sw_pick(fsw["flash_share_5d_t1"]), D4)
    add_f("d4_fh_heat_z60", df_eod["fh_heat_z60"], D4)
    add_f("d4_fh_mainline_z", df_eod["fh_mainline_z"], D4)
    add_f("d4_fh_surge_ratio", sw_pick(fsw["surge_ratio_5d_vs_60d_t1"]), D4)
    add_f("d4_fh_top3_streak", sw_pick(fsw["top3_streak_days_t1"]), D4)
    add_f("d4_fh_top3_streak20", df_eod["fh_top3_streak20"], D4)
    add_f("d4_fh_ir_z60", df_eod["fh_ir_z60"], D4)
    add_f("d4_fh_resonance", sw_pick(fsw["flash_x_ir_resonance_t1"]), D4)
    add_f("d4_fh_inst_lead", df_eod["fh_inst_lead"], D4)
    add_f("d4_fh_retail_lag", sw_pick(fsw["retail_lag_z_t1"]), D4)
    add_f("d4_fh_lead_minus_ret", df_eod["fh_lead_minus_ret"], D4)
    add_f("d4_fh_broker_z60", sw_pick(fsw["broker_report_share_z_60d_t1"]), D4)

    # D5 (23 factors, including rolloff headroom release!)
    D5 = "D5_abn_pressure"
    hr10_v, hr30_v, min_h10_v = df_eod["hr10_t"].to_numpy(float), df_eod["hr30_t"].to_numpy(float), df_eod["min_hr10_wave"].to_numpy(float)
    add_f("d5_hr10_t", hr10_v, D5)
    add_f("d5_hr30_t", hr30_v, D5)
    add_f("d5_min_hr10_wave", min_h10_v, D5)
    add_f("d5_min_hr30_wave", d5_min_hr30_wave, D5)
    add_f("d5_hr10_released", hr10_v - min_h10_v, D5)
    add_f("d5_hr30_released", hr30_v - d5_min_hr30_wave, D5)
    add_f("d5_hr10_rel_pct", (hr10_v - min_h10_v) / np.maximum(1.0 - min_h10_v, 0.05), D5)
    add_f("d5_hr10_rolloff_1d", hr10_rolloff_1d[ti_arr, j_arr], D5)
    add_f("d5_hr10_rolloff_2d", hr10_rolloff_2d[ti_arr, j_arr], D5)
    add_f("d5_hr30_rolloff_3d", hr30_rolloff_3d[ti_arr, j_arr], D5)
    add_f("d5_hr_tight_t", np.minimum(hr10_v, hr30_v), D5)
    add_f("d5_touched_abn10", (min_h10_v <= 0.05).astype(float), D5)
    add_f("d5_near_abn10", (min_h10_v <= 0.15).astype(float), D5)
    add_f("d5_abn_safe_2zt", (hr10_v >= 0.21).astype(float), D5)
    add_f("d5_abn_safe_3zt", (hr10_v >= 0.33).astype(float), D5)
    r10_stk = ac[ti_arr, j_arr] / np.maximum(ac[np.maximum(0, ti_arr - 10), j_arr], 1e-6) - 1.0
    r30_stk = ac[ti_arr, j_arr] / np.maximum(ac[np.maximum(0, ti_arr - 30), j_arr], 1e-6) - 1.0
    add_f("d5_ex10_pct_t", r10_stk - idx_r10[ti_arr], D5)
    add_f("d5_ex30_pct_t", r30_stk - idx_r30[ti_arr], D5)
    add_f("d5_hr10_drop_speed", (hr10_v - min_h10_v) / np.maximum(df_eod["w_days"].to_numpy(float), 1.0), D5)
    add_f("d5_days_since_min_hr10", d5_days_since_min_hr10, D5)
    add_f("d5_hr10_vs_hr30_ratio", hr10_v / np.maximum(hr30_v, 0.05), D5)
    add_f("d5_can_2zt_free", ((hr10_v >= 0.21) & (hr30_v >= 0.21)).astype(float), D5)
    add_f("d5_abn_notice_10d", d5_abn10, D5)
    add_f("d5_abn_notice_30d", d5_abn30, D5)

    # D6 (32 factors, including top10 lockup, real free turn, margin marginal change!)
    D6 = "D6_liquidity_margin"
    add_f("d6_close_raw", df_eod["close_raw_t"], D6)
    add_f("d6_float_mv_yi", df_eod["float_mv_yi"], D6)
    add_f("d6_log_fmv", np.log1p(np.maximum(df_eod["float_mv_yi"].to_numpy(float), 0.0)), D6)
    add_f("d6_total_mv_yi", df_eod["total_mv_yi"], D6)
    add_f("d6_lock10_pct", df_eod["lock10_pct"], D6)
    add_f("d6_real_free_mcap_yi", df_eod["real_free_mcap_yi"], D6)
    add_f("d6_real_turn_pct_t", df_eod["real_turn_pct_t"], D6)
    add_f("d6_free_float_ratio", df_eod["float_mv_yi"].to_numpy(float) / np.maximum(df_eod["total_mv_yi"].to_numpy(float), 0.1), D6)
    add_f("d6_pe_ttm_pit", df_eod["peTTM_pit"], D6)
    add_f("d6_pb_mrq_pit", df_eod["pbMRQ_pit"], D6)
    add_f("d6_ps_ttm_pit", df_eod["psTTM_pit"], D6)
    add_f("d6_pe_pos_flag", (df_eod["peTTM_pit"].to_numpy(float) > 0).astype(float), D6)
    amt_v = df_eod["amt_t_yi"].to_numpy(float)
    add_f("d6_amt_t_yi", amt_v, D6)
    add_f("d6_log_amt", np.log1p(np.maximum(amt_v, 0.0)), D6)
    add_f("d6_amt_rank_t", df_eod["amt_rank_t"], D6)
    add_f("d6_amt_rank_chg_pk", df_eod["amt_rank_t"].to_numpy(float) - df_eod["wave_min_amt_rank"].to_numpy(float), D6)
    add_f("d6_amt_rank_ratio_pk", df_eod["amt_rank_t"].to_numpy(float) / np.maximum(df_eod["wave_min_amt_rank"].to_numpy(float), 1.0), D6)
    add_f("d6_amt_vs_ma5", amt[ti_arr, j_arr] / np.maximum(amt_ma5[ti_arr, j_arr], 1.0), D6)
    add_f("d6_amt_vs_ma20", amt[ti_arr, j_arr] / np.maximum(amt_ma20[ti_arr, j_arr], 1.0), D6)
    add_f("d6_turn_pct_t", df_eod["turn_pct_t"], D6)
    add_f("d6_turn_vs_ma20", df_eod["turn_pct_t"].to_numpy(float) / np.maximum(turn_ma20[ti_arr, j_arr], 0.1), D6)
    add_f("d6_turn_vs_pk", df_eod["turn_pct_t"].to_numpy(float) / np.maximum(d["turn_pct"][pk_arr, j_arr], 0.1), D6)
    add_f("d6_amihud_t", np.abs(df_eod["ret1_t"].to_numpy(float)) / np.maximum(amt_v, 0.1), D6)
    add_f("d6_amihud_5d", d6_amihud_5d, D6)
    add_f("d6_is_margin_elig", df_eod["d6_is_margin_elig"], D6)
    add_f("d6_rzye_yi", df_eod["d6_rzye_yi"], D6)
    add_f("d6_rzyezb_pct", df_eod["d6_rzyezb_pct"], D6)
    add_f("d6_rzjme_5d_yi", df_eod["d6_rzjme_5d_yi"], D6)
    add_f("d6_rzye_chg_5d", df_eod["d6_rzye_chg_5d"], D6)
    add_f("d6_rzye_chg_3d", df_eod["d6_rzye_chg_3d"], D6)
    add_f("d6_rzye_vs_amt", df_eod["d6_rzye_vs_amt"], D6)
    add_f("d6_rz_net_to_amt", df_eod["d6_rzjme_5d_yi"].to_numpy(float) / np.maximum(amt_v * 5.0, 0.2), D6)

    # D7 (34 factors, with fixed emerging biz, new concept dates, fund holdings, top50 PM, flash mentions!)
    D7 = "D7_notices_ir_news_comm"
    add_f("d7_risk_hint_10d", d7_rh10, D7)
    add_f("d7_risk_hint_90d", d7_rh90, D7)
    add_f("d7_inquiry_10d", d7_inq10, D7)
    add_f("d7_inquiry_30d", d7_inq30, D7)
    add_f("d7_old_veto_eod", d7_rh10 > 0, D7)
    add_f("d7_pos_notice_10d", d7_pos10, D7)
    add_f("d7_notice_cnt_5d", d7_n5, D7)
    add_f("d7_notice_cnt_20d", d7_n20, D7)
    add_f("d7_ir_cnt_5d", d7_ir5, D7)
    add_f("d7_ir_cnt_15d", d7_ir15, D7)
    add_f("d7_ir_cnt_30d", d7_ir30, D7)
    add_f("d7_ir_surge", d7_ir5 / (d7_ir30 / 6.0 + 0.2), D7)
    add_f("d7_main_rev_pct", df_eod["d7_main_rev_pct"], D7)
    add_f("d7_main_gm", df_eod["d7_main_gm"], D7)
    add_f("d7_n_mainop", df_eod["d7_n_mainop"], D7)
    add_f("d7_has_emerging_kpl", d7_has_em_kpl, D7)
    add_f("d7_kpl_concept_cnt", d7_kpl_c_cnt, D7)
    add_f("d7_kpl_concept_new_30d", d7_kpl_new_30d, D7)
    add_f("d7_kpl_concept_new_90d", d7_kpl_new_90d, D7)
    add_f("d7_ir_concept_cnt", d7_ir_c_cnt, D7)
    add_f("d7_ir_concept_new_30d", d7_ir_new_30d, D7)
    add_f("d7_fund_cnt", d7_fund_cnt, D7)
    add_f("d7_fund_pct_float", d7_fund_pct, D7)
    add_f("d7_fund_cnt_qoq", d7_fund_qoq, D7)
    add_f("d7_top50_pm_cnt", d7_pm50_cnt, D7)
    add_f("d7_earn_pre_pos_90d", d7_earn_pos_90d, D7)
    add_f("d7_earn_pre_neg_90d", d7_earn_neg_90d, D7)
    add_f("d7_xq_pre15_t", d7_xq_t, D7)
    add_f("d7_xq_3d", d7_xq_3d, D7)
    add_f("d7_xq_surge_3v20", d7_xq_3d / (d7_xq_20d / 6.67 + 0.5), D7)
    add_f("d7_gb_pre15_t", d7_gb_t, D7)
    add_f("d7_gb_3d", d7_gb_3d, D7)
    add_f("d7_xq_vs_gb_3d", (d7_xq_3d + 1.0) / (d7_gb_3d + 1.0), D7)
    add_f("d7_news_mention_5d", d7_news5, D7)
    add_f("d7_flash_mention_5d", d7_flash5, D7)

    # D8 (29 factors, incl high-board ecology!)
    D8 = "D8_market_regime"
    add_f("d8_mkt_ew_ret_t", df_eod["mkt_ew_ret_t"], D8)
    add_f("d8_mkt_ew_ret_3d", mkt_ew_3d[ti_arr], D8)
    add_f("d8_mkt_ew_ret_5d", mkt_ew_5d[ti_arr], D8)
    add_f("d8_mkt_up_ratio_t", d["mkt_up_ratio"][ti_arr], D8)
    add_f("d8_mkt_zt10_t", d["mkt_zt10"][ti_arr], D8)
    add_f("d8_mkt_zt20_t", d["mkt_zt20"][ti_arr], D8)
    add_f("d8_mkt_zt_tot_t", df_eod["mkt_zt_tot_t"], D8)
    add_f("d8_mkt_dt_tot_t", df_eod["mkt_dt_tot_t"], D8)
    add_f("d8_mkt_zt_dt_ratio", d["mkt_zt_tot"][ti_arr] / np.maximum(d["mkt_dt_tot"][ti_arr].astype(float), 1.0), D8)
    add_f("d8_mkt_zhaban_rate_t", d["mkt_zhaban_rate"][ti_arr], D8)
    add_f("d8_mkt_zb_3d_avg", mkt_zb_3d[ti_arr], D8)
    add_f("d8_mkt_max_str_t", df_eod["mkt_max_str_t"], D8)
    add_f("d8_mkt_max_str_chg3", mkt_max_str_chg3[ti_arr], D8)
    add_f("d8_mkt_zt2plus_cnt", mkt_zt2plus_cnt[ti_arr], D8)
    add_f("d8_mkt_zt2plus_prom", mkt_zt2plus_prom[ti_arr], D8)
    add_f("d8_mkt_hb_bigloss_cnt", mkt_hb_bigloss[ti_arr], D8)
    add_f("d8_mkt_amt_yi_t", d["mkt_amt_yi"][ti_arr], D8)
    add_f("d8_mkt_amt_vs_20d", d["mkt_amt_yi"][ti_arr] / np.maximum(mkt_amt_ma20[ti_arr], 100.0), D8)
    add_f("d8_csi300_r1_t", d["csi300_r1"][ti_arr], D8)
    add_f("d8_csi300_r5_t", df_eod["csi300_r5_t"], D8)
    add_f("d8_csi300_r20_t", csi_r20[ti_arr], D8)
    add_f("d8_csi300_pos60", csi_pos60[ti_arr], D8)
    add_f("d8_stk_rel_csi300_5d", new_cols["d2_ret5_t"] - df_eod["csi300_r5_t"].to_numpy(float), D8)
    add_f("d8_zt_premium_prev", zt_prem[ti_arr], D8)
    add_f("d8_heat_hhi_5d", df_eod["heat_hhi_5d_t1"], D8)
    add_f("d8_top3_share_20d", df_eod["top3_share_20d_t1"], D8)
    add_f("d8_top3_jaccard_5d", df_eod["top3_jaccard_5d_t1"], D8)
    add_f("d8_top3_20v120_z", df_eod["top3_20v120_z_t1"], D8)
    add_f("d8_is_unipolar_mainline", (df_eod["text_regime_t1"] == "UNIPOLAR_MAINLINE").astype(float), D8)

    # D9 (30 factors, high-value second-order interactions!)
    D9 = "D9_interactions"
    turn_v = np.maximum(df_eod["turn_pct_t"].to_numpy(float), 0.5)
    rturn_v = np.maximum(df_eod["real_turn_pct_t"].to_numpy(float), 0.5)
    vr_v = np.maximum(df_eod["vol_ratio_pk"].to_numpy(float), 0.05)
    hr10_rel = new_cols["d5_hr10_released"]
    add_f("d9_monster_x_sector", df_eod["wave_gain"].to_numpy(float) * df_eod["sw2_zt_5d"].fillna(0.0).to_numpy(float), D9)
    add_f("d9_monster_x_sw2_ex", df_eod["wave_gain"].to_numpy(float) * df_eod["sw2_ex5_t"].fillna(0.0).to_numpy(float), D9)
    add_f("d9_dryvol_x_lowturn", (1.0 / vr_v) * (1.0 / (turn_v + 1.0)), D9)
    add_f("d9_dryvol_x_real_lowturn", (1.0 / vr_v) * (1.0 / (rturn_v + 1.0)), D9)
    add_f("d9_dryvol_x_youzi", (1.0 - np.minimum(vr_v, 1.0)) * np.log1p(np.maximum(df_eod["lhb_cap_pre_eod"].to_numpy(float), 0.0)), D9)
    add_f("d9_dryvol_x_nolhasa", (1.0 - np.minimum(vr_v, 1.0)) * (1.0 - df_eod["lhb_lhasa_max_eod"].to_numpy(float)), D9)
    add_f("d9_press_x_rebound", hr10_rel * df_eod["ret1_t"].to_numpy(float), D9)
    add_f("d9_press_x_lowturn", hr10_rel / turn_v, D9)
    add_f("d9_press_x_vol_dry", hr10_v * (1.0 - np.minimum(vr_v, 1.0)), D9)
    add_f("d9_abn_roll_x_dryvol", new_cols["d5_hr10_rolloff_1d"] * (1.0 - np.minimum(vr_v, 1.0)), D9)
    add_f("d9_bigcap_x_ma_hold", np.log1p(np.maximum(df_eod["wave_peak_amt_yi"].to_numpy(float), 0.0)) * (-np.abs(df_eod["dist_ma10_t"].to_numpy(float))), D9)
    add_f("d9_bigcap_x_dryvol", np.log1p(np.maximum(df_eod["wave_peak_amt_yi"].to_numpy(float), 0.0)) / vr_v, D9)
    add_f("d9_cool_ma20_x_lowturn", (-df_eod["dist_ma20_t"].to_numpy(float)) * (10.0 / turn_v), D9)
    add_f("d9_retrace_x_dryvol", df_eod["retrace_fib"].to_numpy(float) * (1.0 - np.minimum(vr_v, 1.0)), D9)
    add_f("d9_org_x_cool", (df_eod["lhb_org_pre_eod"].to_numpy(float) > 0).astype(float) * hr10_v, D9)
    add_f("d9_lhasa_x_highturn", df_eod["lhb_lhasa_max_eod"].to_numpy(float) * turn_v, D9)
    add_f("d9_mkt_x_lowturn", df_eod["mkt_ew_ret_t"].to_numpy(float) / turn_v, D9)
    add_f("d9_10cm_x_press", (1.0 - df_eod["is_20"].to_numpy(float)) * hr10_rel, D9)
    add_f("d9_sector_x_mkt", df_eod["sw2_ex5_t"].fillna(0.0).to_numpy(float) * df_eod["mkt_ew_ret_t"].to_numpy(float), D9)
    add_f("d9_kpl_alive_x_abn", d4_kpl_w1_alive_ratio * hr10_v, D9)
    add_f("d9_seal_x_dryvol", (1.0 / (1.0 + df_eod["pk_min_seal_min"].fillna(60.0).to_numpy(float) / 30.0)) * (1.0 - np.minimum(vr_v, 1.0)), D9)
    add_f("d9_amp_x_vol_shrink", df_eod["amp_ratio"].to_numpy(float) * vr_v, D9)
    add_f("d9_clv_x_vol_rebound", df_eod["clv_t"].to_numpy(float) * new_cols["d2_vol_rebound_ratio"], D9)
    add_f("d9_ir_x_lowturn", np.log1p(d7_ir15) / turn_v, D9)
    add_f("d9_margin_x_cool", np.nan_to_num(df_eod["d6_rzjme_5d_yi"].to_numpy(float), 0.0) * hr10_v, D9)
    add_f("d9_margin_hold_x_cool", np.nan_to_num(df_eod["d6_rzye_vs_amt"].to_numpy(float), 0.0) * (-df_eod["dist_ma20_t"].to_numpy(float)), D9)
    add_f("d9_vwap_supp_x_dryvol", d2_c_vs_pull_vwap / vr_v, D9)
    add_f("d9_updnvol_x_lowturn", d2_up_dn_vol_rat / turn_v, D9)
    add_f("d9_streak_x_hr10", df_eod["max_streak_pk"].to_numpy(float) * hr10_v, D9)
    add_f("d9_xq_crowd_x_turn", np.log1p(d7_xq_3d) * turn_v, D9)

    dup_cols = [c for c in new_cols if c in df_eod.columns]
    if dup_cols:
        df_eod = df_eod.drop(columns=dup_cols)
    df_eod = pd.concat([df_eod, pd.DataFrame(new_cols, index=df_eod.index)], axis=1)
    dim_json.write_text(json.dumps(dim_map, ensure_ascii=False, indent=2), encoding="utf-8")
    df_eod.to_parquet(out_parq, index=False)
    print(f"[280F Done] {len(df_eod)} rows, {len(dim_map)} unique PIT factors -> {out_parq} in {time.time()-t0:.1f}s.")
    return df_eod, dim_map


def export_is_factor_atlas(df_all: pd.DataFrame, dim_map: dict[str, str]) -> pd.DataFrame:
    """
    Evaluate ALL 275+ PIT factors STRICTLY inside IS (2020-08-24 .. 2023-12-31) ONLY!
    Computes Spearman IC across X_TP16_D7STALL, X_TP15, X_T5_CLOSE, plus Liq10cm subset IC!
    """
    df_is = df_all[(df_all["date"] >= "2020-08-24") & (df_all["date"] <= "2023-12-31") & (df_all["true_veto_eod"] == 0)].copy()
    liq10_m = ((df_is["is_20"] == 0) & (df_is["amt_t_yi"] >= 1.5)).to_numpy()
    yr_arr = np.where(df_is["date"].str[:4] == "2020", "2020H2", df_is["date"].str[:4].to_numpy())

    y_tp16d7 = df_is["r4_X_TP16_D7STALL_ret"].to_numpy(float)
    y_tp15 = df_is["r4_X_TP15_ret"].to_numpy(float)
    y_t5 = df_is["r4_X_T5_CLOSE_ret"].to_numpy(float)

    rows = []
    for fname, dim in dim_map.items():
        x = df_is[fname].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y_tp16d7) & np.isfinite(y_tp15) & np.isfinite(y_t5)
        n_ok = int(ok.sum())
        if n_ok < 50 or np.std(x[ok]) < 1e-12:
            rows.append({
                "factor": fname, "dimension": dim, "n_is": n_ok,
                "ic_tp16d7": np.nan, "p_tp16d7": np.nan, "ic_tp15": np.nan, "ic_t5": np.nan,
                "q5_mean_pct": np.nan, "q1_mean_pct": np.nan, "q5_q1_spread_pct": np.nan,
                "q5_wr_pct": np.nan, "q5_plr": np.nan, "yr_consistency": "0/4",
                "liq10_ic_tp16d7": np.nan, "liq10_spread_pct": np.nan,
            })
            continue

        xv, y16, y15, yt5, yrv = x[ok], y_tp16d7[ok], y_tp15[ok], y_t5[ok], yr_arr[ok]
        ic16, p16 = spearmanr(xv, y16)
        ic15, _ = spearmanr(xv, y15)
        ic5, _ = spearmanr(xv, yt5)

        uniq = np.unique(xv)
        if len(uniq) <= 3:
            q_hi, q_lo = xv == uniq[-1], xv == uniq[0]
        else:
            p20, p80 = np.nanpercentile(xv, [20.0, 80.0])
            q_hi, q_lo = xv >= p80, xv <= p20
            if q_hi.sum() < 20 or q_lo.sum() < 20:
                med = np.median(xv)
                q_hi, q_lo = xv > med, xv <= med

        m_hi = float(np.mean(y16[q_hi]) * 100) if q_hi.any() else 0.0
        m_lo = float(np.mean(y16[q_lo]) * 100) if q_lo.any() else 0.0
        wr_hi = float((y16[q_hi] > 0).mean() * 100) if q_hi.any() else 0.0
        aw = float(y16[q_hi][y16[q_hi] > 0].mean()) if (y16[q_hi] > 0).any() else 0.0
        al = float(-y16[q_hi][y16[q_hi] <= 0].mean()) if (y16[q_hi] <= 0).any() else 0.0
        plr_hi = aw / al if al > 1e-9 else 99.0

        same_sign = 0
        main_sign = 1 if ic16 >= 0 else -1
        for y_str in ("2020H2", "2021", "2022", "2023"):
            ym = yrv == y_str
            if ym.sum() >= 30 and np.std(xv[ym]) > 1e-12:
                ry, _ = spearmanr(xv[ym], y16[ym])
                if np.isfinite(ry) and ry * main_sign > 0:
                    same_sign += 1

        ok_l = ok & liq10_m
        lic, lsp = np.nan, np.nan
        if ok_l.sum() >= 100 and np.std(x[ok_l]) > 1e-12:
            xl, yl = x[ok_l], y_tp16d7[ok_l]
            lic, _ = spearmanr(xl, yl)
            unq_l = np.unique(xl)
            if len(unq_l) <= 3:
                lhi, llo = xl == unq_l[-1], xl == unq_l[0]
            else:
                p20l, p80l = np.nanpercentile(xl, [20, 80])
                lhi, llo = xl >= p80l, xl <= p20l
                if lhi.sum() < 20 or llo.sum() < 20:
                    ml = np.median(xl); lhi, llo = xl > ml, xl <= ml
            lsp = float((yl[lhi].mean() - yl[llo].mean()) * 100) if (lhi.any() and llo.any()) else 0.0

        rows.append({
            "factor": fname, "dimension": dim, "n_is": n_ok,
            "ic_tp16d7": round(float(ic16), 4), "p_tp16d7": round(float(p16), 5),
            "ic_tp15": round(float(ic15), 4), "ic_t5": round(float(ic5), 4),
            "q5_mean_pct": round(m_hi, 3), "q1_mean_pct": round(m_lo, 3),
            "q5_q1_spread_pct": round(m_hi - m_lo, 3),
            "q5_wr_pct": round(wr_hi, 2), "q5_plr": round(plr_hi, 3),
            "yr_consistency": f"{same_sign}/4",
            "liq10_ic_tp16d7": round(float(lic), 4) if np.isfinite(lic) else np.nan,
            "liq10_spread_pct": round(lsp, 3) if np.isfinite(lsp) else np.nan,
        })

    atlas = pd.DataFrame(rows)
    atlas["abs_ic"] = atlas["ic_tp16d7"].abs().fillna(0.0)
    atlas = atlas.sort_values("abs_ic", ascending=False).drop(columns=["abs_ic"]).reset_index(drop=True)
    atlas.to_csv(WORK_DIR / "factor_atlas_200plus.csv", index=False)
    print(f"[Atlas Saved] {len(atlas)} factors exported -> {WORK_DIR / 'factor_atlas_200plus.csv'}")
    return atlas


def main() -> None:
    df_all, dmap = build_280_factors(use_cache=False)
    atlas = export_is_factor_atlas(df_all, dmap)
    dim_cnts = {str(k): int(v) for k, v in atlas["dimension"].value_counts().sort_index().items()}
    print("\n=== Dimension Counts ===", dim_cnts, "TOTAL:", len(atlas))
    print("\n=== Top 20 Positive Factors (IS X_TP16_D7STALL) ===")
    print(atlas[atlas["ic_tp16d7"] > 0].head(20).to_string(index=False))
    print("\n=== Top 20 Negative Factors (IS X_TP16_D7STALL) ===")
    print(atlas[atlas["ic_tp16d7"] < 0].head(20).to_string(index=False))
    print("\n=== Top 20 Factors on Liq10cm (10cm & amt>=1.5yi) in IS ===")
    lt = atlas.dropna(subset=["liq10_ic_tp16d7"]).assign(la=lambda x: x["liq10_ic_tp16d7"].abs()).sort_values("la", ascending=False).head(20)
    print(lt.drop(columns=["la"]).to_string(index=False))

    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != 4]
    ledger["rounds"].append({
        "round": 4,
        "name": f"Strictly PIT {len(atlas)}-Factor Expansion & IS Census (2020-08-24..2023-12-31)",
        "total_factors": int(len(atlas)),
        "active_factors_is": int(atlas["ic_tp16d7"].notna().sum()),
        "dim_counts": dim_cnts,
        "top10_pos": atlas[atlas["ic_tp16d7"] > 0].head(10).to_dict(orient="records"),
        "top10_neg": atlas[atlas["ic_tp16d7"] < 0].head(10).to_dict(orient="records"),
        "top10_liq10": lt.drop(columns=["la"]).head(10).to_dict(orient="records"),
    })
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Round 4 Logged] -> {LEDGER_PATH}")


if __name__ == "__main__":
    main()
