#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_cand_builder_10r.py — Build Strictly Modern (2020-08-24..2026-12-01) True Monster
Candidate Pool with V2 baseline columns + Round 2 expanded morphologies (B1..B6)
and core PIT margin/valuation/lockup/mainop fields.
Zero yfinance (D12). All SQLite mode=ro.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import bisect
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _modern_hub import CACHE_DIR, DATA, MODERN_END, MODERN_START, load_modern_hub
from _exits_10r import build_sell_helpers, simulate_exits_batch

VAL_PARQ = DATA / "a_valuation_isst_pit_2015_2026.parquet"
MARGIN_PARQ = DATA / "a_margin_pit_2015_2026.parquet"
CONCEPT_BIZ_PARQ = DATA / "a_concept_business_pit.parquet"
CNINFO_DB = DATA / "cninfo_notices_5y_pit.db"
REG_TOX_PARQ = DATA / "pit_reg_tox_notices_5y_complete.parquet"

TRUE_TOX_RE = re.compile(r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规)")
TRUE_REG_INC = ("监管函", "关注函", "通报批评", "公开谴责", "立案")
TRUE_REG_EXC = ("回复", "取消", "撤销", "解除", "不予")


def _has_in_win(dt_arr: np.ndarray | None, win_start: str, cutoff_dt_hms: str) -> bool:
    if dt_arr is None or len(dt_arr) == 0:
        return False
    idx = bisect.bisect_right(dt_arr, cutoff_dt_hms)
    if idx <= 0:
        return False
    return str(dt_arr[idx - 1])[:10] >= win_start


def build_true_poison_dicts(cand_codes: set[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    tox_tmp, reg_tmp = defaultdict(list), defaultdict(list)
    con_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    for sc, pub, tit in con_cn.execute("SELECT sec_code, pub_datetime_cst, title FROM notices"):
        c6 = str(sc or "").zfill(6)
        if c6 not in cand_codes or not pub:
            continue
        p_s, t_s = str(pub)[:19], str(tit or "")
        if p_s < "2019-11-01":
            continue
        if TRUE_TOX_RE.search(t_s):
            tox_tmp[c6].append(p_s)
        if any(w in t_s for w in TRUE_REG_INC) and not any(w in t_s for w in TRUE_REG_EXC):
            reg_tmp[c6].append(p_s)
    con_cn.close()

    rtx = pd.read_parquet(REG_TOX_PARQ, columns=["sec_code", "pub_datetime_cst", "title"])
    for r in rtx.itertuples(index=False):
        c6 = str(r.sec_code).zfill(6)
        if c6 not in cand_codes or not r.pub_datetime_cst:
            continue
        p_s, t_s = str(r.pub_datetime_cst)[:19], str(r.title or "")
        if p_s < "2019-11-01":
            continue
        if TRUE_TOX_RE.search(t_s):
            tox_tmp[c6].append(p_s)
        if any(w in t_s for w in TRUE_REG_INC) and not any(w in t_s for w in TRUE_REG_EXC):
            reg_tmp[c6].append(p_s)
    del rtx
    return (
        {k: np.array(sorted(set(v)), dtype=str) for k, v in tox_tmp.items()},
        {k: np.array(sorted(set(v)), dtype=str) for k, v in reg_tmp.items()},
    )


def precompute_sw2_leader_matrix(hub: dict[str, Any]) -> np.ndarray:
    d, sw2p = hub["d"], hub["sw2_panel"]
    T, N = d["T"], d["N"]
    sw2, unk2 = d["sw2"], int(d["unk2"])
    ac = d["adj_close_ff"]
    al = np.where(d["has_trade"], d["adj_low"], np.nan)
    lo15 = pd.DataFrame(al).rolling(15, min_periods=3).min().to_numpy(dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        g15 = np.where(lo15 > 0, ac / lo15 - 1.0, np.nan)
    zt_10d = pd.DataFrame(d["is_zt"].astype(np.float32)).rolling(10, min_periods=1).sum().to_numpy(dtype=np.int16)
    hot_sw2 = (
        (np.minimum(np.minimum(sw2p["sw2_rank_r5"], sw2p["sw2_rank_r10"]), sw2p["sw2_rank_zt5"]) <= 5)
        & (sw2p["sw2_zt5"] >= 3)
    )
    active = d["has_trade"] & (~d["is_st"]) & (d["days_listed"] >= 30) & (d["close_raw"] >= 2.0)
    is_leader = np.zeros((T, N), dtype=bool)
    for t in range(30, T):
        hot_sectors = np.flatnonzero(hot_sw2[t])
        if len(hot_sectors) == 0:
            continue
        act_t, sw_t, g_t, zt_t, str_t = active[t], sw2[t], g15[t], zt_10d[t], d["zt_streak"][t]
        for s in hot_sectors:
            if s == unk2:
                continue
            members = np.flatnonzero(act_t & (sw_t == s) & np.isfinite(g_t) & (g_t >= 0.35) & (zt_t >= 1))
            if len(members) == 0:
                continue
            is_leader[t, members[np.argmax(g_t[members])]] = True
            if str_t[members].max() >= 2:
                is_leader[t, members[np.argmax(str_t[members] * 10.0 + g_t[members])]] = True
    return is_leader


def build_modern_candidates(use_cache: bool = True) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_parq = CACHE_DIR / "modern_candidates.parquet"
    if use_cache and out_parq.exists():
        t0 = time.time()
        df = pd.read_parquet(out_parq)
        print(f"[CandCache Hit] {len(df)} modern rows ({df['date'].min()}..{df['date'].max()}) in {time.time()-t0:.2f}s.")
        return df

    t0 = time.time()
    hub = load_modern_hub(use_cache=True)
    d = hub["d"]
    sh_v2 = build_sell_helpers(d, strict_dt_close=False)   # V2 parity baseline
    sh_strict = build_sell_helpers(d, strict_dt_close=True)  # Strict limit-down deferral

    sw2p, fsw = hub["sw2_panel"], hub["flash_sw2"]
    ths_map, lhb_map, zt_tape, holders_map = (
        hub["aux_maps"]["ths_map"],
        hub["aux_maps"]["lhb_map"],
        hub["aux_maps"]["zt_tape"],
        hub["aux_maps"]["holders"],
    )
    stock_names = hub["stock_names"]
    dates, codes, T, N = d["dates"], d["codes"], d["T"], d["N"]
    amt_rank, amt_ma5, amt_ma20, vol_ma5 = hub["amt_rank"], hub["amt_ma5"], hub["amt_ma20"], hub["vol_ma5"]

    print("[Cand 1/4] Precomputing SW2 leaders & True Monster 4-tier matrix...")
    is_sw2_leader = precompute_sw2_leader_matrix(hub)
    ac, ac_ff, ao, ah, al = d["adj_close"], d["adj_close_ff"], d["adj_open"], d["adj_high"], d["adj_low"]
    ht, vol, amt, is_zt, is_dt, is_20 = d["has_trade"], d["vol"], d["amt"], d["is_zt"], d["is_dt"], d["is_20_mat"]
    ma5, ma10, ma20, ret1 = d["ma5"], d["ma10"], d["ma20"], d["ret1"]
    hr10, hr30, clv, low_sh, up_sh = d["hr10_pit"], d["hr30_pit"], d["clv"], d["lower_shadow"], d["upper_shadow"]
    turn_pct, float_mv = d["turn_pct"], d["float_mv"]
    zt_streak, turn_zt_streak, mkt_max_streak = d["zt_streak"], d["turn_zt_streak"], d["mkt_max_streak"]
    sw2, sw2_names, unk2, kpl_by_date = d["sw2"], d["sw2_names"], int(d["unk2"]), d["kpl_by_date"]

    al_valid = np.where(ht & np.isfinite(al) & (al > 0), al, np.nan)
    trough_20 = pd.DataFrame(al_valid).shift(1).rolling(20, min_periods=5).min().to_numpy(dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        wave_gain_pk = np.where(trough_20 > 0, ac_ff / trough_20 - 1.0, np.nan).astype(np.float32)

    zt_cnt_20 = pd.DataFrame(is_zt.astype(np.float32)).rolling(20, min_periods=1).sum().to_numpy(dtype=np.int16)
    zt_cnt_10 = pd.DataFrame(is_zt.astype(np.float32)).rolling(10, min_periods=1).sum().to_numpy(dtype=np.int16)
    big_yang = (ret1 >= np.where(is_20, 0.12, 0.08)).astype(np.float32)
    big_yang_20 = pd.DataFrame(big_yang).rolling(20, min_periods=1).sum().to_numpy(dtype=np.int16)
    max_str_10 = pd.DataFrame(zt_streak.astype(np.float32)).rolling(11, min_periods=1).max().to_numpy(dtype=np.int16)

    is_top_space_day = (zt_streak >= np.maximum(3, mkt_max_streak[:, None] - 1)) & (turn_zt_streak >= 2) & (~is_20)
    top_space_10 = pd.DataFrame(is_top_space_day.astype(np.float32)).rolling(11, min_periods=1).max().to_numpy(dtype=np.int8) > 0
    abs_top_day = (zt_streak >= np.maximum(3, mkt_max_streak[:, None])) & (turn_zt_streak >= 2) & (~is_20)
    abs_top_10 = pd.DataFrame(abs_top_day.astype(np.float32)).rolling(11, min_periods=1).max().to_numpy(dtype=np.int8) > 0

    peak_amt_10_yi = (pd.DataFrame(np.where(ht, amt, 0.0)).rolling(11, min_periods=1).max().to_numpy(dtype=np.float32)) / 1e8
    avg_amt_5_yi = (pd.DataFrame(np.where(ht, amt, np.nan)).rolling(5, min_periods=1).mean().to_numpy(dtype=np.float32)) / 1e8
    min_amt_rank_10 = pd.DataFrame(amt_rank.astype(np.float32)).rolling(11, min_periods=1).min().to_numpy(dtype=np.int16)
    peak_vol_10 = pd.DataFrame(np.where(ht, vol, 0.0)).rolling(11, min_periods=1).max().to_numpy(dtype=np.float32)

    pk_ok_base = ht & (~d["is_st"]) & (d["days_listed"] >= 30) & (d["close_raw"] >= 2.0) & np.isfinite(wave_gain_pk)
    m_hb_mat = pk_ok_base & np.where(is_20, (max_str_10 >= 2) | (zt_cnt_10 >= 3), (max_str_10 >= 4) | ((max_str_10 >= 3) & top_space_10))
    m_tm_mat = pk_ok_base & (wave_gain_pk >= 0.50) & np.where(is_20, (zt_cnt_20 >= 1) | (big_yang_20 >= 3), zt_cnt_20 >= 2) & (peak_amt_10_yi >= 3.0)
    m_bc_mat = pk_ok_base & (wave_gain_pk >= 0.40) & ((zt_cnt_20 >= 1) | (big_yang_20 >= 2)) & ((peak_amt_10_yi >= 10.0) | (min_amt_rank_10 <= 30)) & (avg_amt_5_yi >= 5.0)
    m_lp_mat = pk_ok_base & is_sw2_leader
    m_any_mat = m_hb_mat | m_tm_mat | m_bc_mat | m_lp_mat

    start_ti = int(np.searchsorted(dates, MODERN_START))
    end_ti = int(np.searchsorted(dates, MODERN_END, side="right")) - 1
    end_ti = min(end_ti, T - 2)
    print(f"[Cand 2/4] Scanning modern window {dates[start_ti]}..{dates[end_ti]} (ti {start_ti}..{end_ti})...")

    rows: list[dict[str, Any]] = []
    for t in range(start_ti, end_ti + 1):
        act = ht[t] & (~d["is_st"][t]) & (d["days_listed"][t] >= 30) & (d["close_raw"][t] >= 2.0) & (amt[t] >= 5e7)
        js_act = np.flatnonzero(act)
        if len(js_act) == 0:
            continue
        w_lo = max(20, t - 18)
        win_ac = ac_ff[w_lo:t, js_act]
        rev_idx = np.argmax(win_ac[::-1], axis=0)
        pk_t_arr = w_lo + (win_ac.shape[0] - 1) - rev_idx
        w_arr = t - pk_t_arr
        valid_w = (w_arr >= 2) & (w_arr <= 15)
        if not valid_w.any():
            continue
        js_w, pk_w, w_vals = js_act[valid_w], pk_t_arr[valid_w], w_arr[valid_w]
        is_mon = m_any_mat[pk_w, js_w]
        if not is_mon.any():
            continue
        js_m, pk_m, w_m = js_w[is_mon], pk_w[is_mon], w_vals[is_mon]
        dt_t, dt_t1 = str(dates[t]), str(dates[t + 1])

        for idx_k in range(len(js_m)):
            j = int(js_m[idx_k])
            pk = int(pk_m[idx_k])
            w = int(w_m[idx_k])

            c_t, o_t, h_t, l_t = float(ac[t, j]), float(ao[t, j]), float(ah[t, j]), float(al[t, j])
            m5_t = float(ma5[t, j]) if np.isfinite(ma5[t, j]) else c_t
            m10_t = float(ma10[t, j]) if np.isfinite(ma10[t, j]) else c_t
            m20_t = float(ma20[t, j]) if np.isfinite(ma20[t, j]) else c_t
            r1_t = float(ret1[t, j])
            clv_t, lsh_t = float(clv[t, j]), float(low_sh[t, j])
            zt_t, dt_flag_t, is20_t = bool(is_zt[t, j]), bool(is_dt[t, j]), bool(is_20[t, j])
            c_prev = float(ac_ff[t - 1, j])
            m5_prev = float(ma5[t - 1, j]) if np.isfinite(ma5[t - 1, j]) else c_prev
            v_t, v_prev = float(vol[t, j]), float(vol[t - 1, j])
            pk_vol = float(max(peak_vol_10[pk, j], vol[min(t - 1, pk + 1), j], 1.0))
            v_ratio_pk = v_t / pk_vol
            hr10_t = float(hr10[t, j]) if np.isfinite(hr10[t, j]) else 1.0
            hr30_t = float(hr30[t, j]) if np.isfinite(hr30[t, j]) else 1.0
            min_hr10_wave = float(np.nanmin(hr10[max(0, pk - 5) : min(t, pk + 2), j]))

            can_eod = (not zt_t) and (not dt_flag_t)
            o_t1, oraw_t1 = float(ao[t + 1, j]), float(d["open_raw"][t + 1, j])
            ztp_t1, dtp_t1 = float(d["zt_px"][t + 1, j]), float(d["dt_px"][t + 1, j])
            can_t1o = (
                bool(ht[t + 1, j]) and np.isfinite(o_t1) and (o_t1 > 0)
                and np.isfinite(ztp_t1) and (oraw_t1 < ztp_t1 - 0.005)
                and np.isfinite(dtp_t1) and (oraw_t1 > dtp_t1 + 0.005)
            )
            gap_t1 = float(o_t1 / c_t - 1.0) if (can_t1o and c_t > 0) else np.nan

            touch_ma5 = (l_t <= m5_t * 1.02) and (c_t >= m5_t * 0.98)
            touch_ma10 = (l_t <= m10_t * 1.02) and (c_t >= m10_t * 0.98)
            touch_ma20 = (l_t <= m20_t * 1.02) and (c_t >= m20_t * 0.98)

            b1_eod = can_eod and (touch_ma5 or touch_ma10 or touch_ma20) and (v_ratio_pk < 0.45) and ((c_t >= o_t) or (lsh_t >= 0.35)) and (r1_t >= -0.025)
            pulled_below_ma5 = bool((ac_ff[pk + 1 : t, j] < ma5[pk + 1 : t, j]).any()) if t > pk + 1 else False
            was_below_m5_prev = (c_prev < m5_prev * 1.005)
            b2_min_r = 0.04 if is20_t else 0.025
            b2_eod = can_eod and pulled_below_ma5 and was_below_m5_prev and (c_t > m5_t) and (c_t > o_t) and (v_t > v_prev) and (r1_t >= b2_min_r)
            had_non_zt_pull = bool((~is_zt[pk + 1 : t, j]).any()) if t > pk + 1 else False
            b3_zt_t1 = zt_t and had_non_zt_pull and can_t1o
            b4_eod = can_eod and (min_hr10_wave <= 0.15) and (hr10_t >= 0.20) and (c_t > o_t) and (clv_t >= 0.55) and (r1_t >= (0.04 if is20_t else 0.025))
            is_bc = bool(m_bc_mat[pk, j])
            b5_eod = is_bc and can_eod and (w <= 8) and (touch_ma5 or touch_ma10) and ((r1_t <= 0.01) or (lsh_t >= 0.30)) and (r1_t >= -0.06)
            b5_t1 = is_bc and can_t1o and (w <= 8) and (r1_t < 0.0) and (-0.06 <= gap_t1 <= 0.005)

            # B6: Expanded non-narrow cool pullback (supports Round 2 check: did B1..B5 miss valid high-board/cool monsters?)
            dist_m20 = float(c_t / m20_t - 1.0)
            b6_cool_eod = can_eod and (not (b1_eod or b2_eod or b4_eod or b5_eod)) and (v_ratio_pk < 0.40) and (c_t >= m20_t * 0.97) and (dist_m20 <= 0.18) and (r1_t >= -0.03) and (w <= 12) and (bool(m_hb_mat[pk, j]) or (min_hr10_wave <= 0.25))

            if not (b1_eod or b2_eod or b3_zt_t1 or b4_eod or b5_eod or b5_t1 or b6_cool_eod):
                continue

            code = str(codes[j])
            pk_ac = float(ac_ff[pk, j])
            pull_slice_ac = ac_ff[pk + 1 : t + 1, j]
            pull_slice_al = np.where(ht[pk + 1 : t + 1, j], al[pk + 1 : t + 1, j], ac_ff[pk + 1 : t + 1, j])
            pull_slice_ah = np.where(ht[pk + 1 : t + 1, j], ah[pk + 1 : t + 1, j], ac_ff[pk + 1 : t + 1, j])
            pull_min_c = float(np.nanmin(pull_slice_ac))
            pull_dd_pct = float(pull_min_c / pk_ac - 1.0)
            wave_gain_v = float(wave_gain_pk[pk, j])
            retrace_fib = float((pk_ac - pull_min_c) / max(pk_ac - float(trough_20[pk, j]), 1e-6))
            rebound_vs_pk = float(c_t / pk_ac - 1.0)
            pull_dt_cnt = int(np.sum(is_dt[pk + 1 : t + 1, j]))
            pull_min_vol_ratio = float(np.nanmin(vol[pk + 1 : t + 1, j]) / pk_vol)
            amp_pull = float(np.nanmean((pull_slice_ah - pull_slice_al) / np.maximum(pull_slice_ac, 1e-6)))
            amp_t = float((h_t - l_t) / max(c_t, 1e-6))
            amp_pk = float(np.nanmean((ah[max(0, pk - 2) : pk + 1, j] - al[max(0, pk - 2) : pk + 1, j]) / np.maximum(ac_ff[max(0, pk - 2) : pk + 1, j], 1e-6)))
            amp_ratio = amp_pull / max(amp_pk, 1e-6)
            ma_bull_align = int((m5_t > m10_t) and (m10_t > m20_t))
            ma10_slope_5d = float(ma10[t, j] / ma10[max(0, t - 5), j] - 1.0) if (np.isfinite(ma10[t, j]) and np.isfinite(ma10[max(0, t - 5), j]) and ma10[max(0, t - 5), j] > 0) else 0.0
            top_vol_yin = int(((ret1[max(0, pk - 1) : t, j] < -0.02) & (ac_ff[max(0, pk - 1) : t, j] < ao[max(0, pk - 1) : t, j]) & (vol[max(0, pk - 1) : t, j] > 1.8 * vol_ma5[max(0, pk - 1) : t, j])).any())

            s_idx = int(sw2[t, j])
            sw2_nm = str(sw2_names[s_idx]) if 0 <= s_idx < len(sw2_names) else "未知"
            if 0 <= s_idx < len(sw2_names) and s_idx != unk2:
                sw2_r5_t, sw2_ex5_t, sw2_ex3_t = float(sw2p["sw2_r5"][t, s_idx]), float(sw2p["sw2_ex5"][t, s_idx]), float(sw2p["sw2_ex3"][t, s_idx])
                sw2_zt_3d, sw2_zt_5d = float(sw2p["sw2_zt3"][t, s_idx]), float(sw2p["sw2_zt5"][t, s_idx])
                sw2_rk_r5, sw2_rk_r10, sw2_rk_zt5 = int(sw2p["sw2_rank_r5"][t, s_idx]), int(sw2p["sw2_rank_r10"][t, s_idx]), int(sw2p["sw2_rank_zt5"][t, s_idx])
                sw2_pull_ex = float(np.sum(sw2p["sw2_ew"][pk + 1 : t + 1, s_idx]) - (d["csi300_c"][t] / max(d["csi300_c"][pk], 1e-6) - 1.0))
                fh_heat_z60, fh_mainline_z = float(fsw["heat_z_60d_t1"][t, s_idx]), float(fsw["mainline_20d_z120_t1"][t, s_idx])
                fh_ir_z60, fh_inst_lead = float(fsw["ir_surge_z_60d_t1"][t, s_idx]), float(fsw["inst_ind_lead_z_t1"][t, s_idx])
                fh_lead_minus_ret, fh_top3_streak20 = float(fsw["inst_lead_minus_retail_lag_t1"][t, s_idx]), float(fsw["top3_streak_20d_t1"][t, s_idx])
            else:
                sw2_r5_t = sw2_ex5_t = sw2_ex3_t = sw2_zt_3d = sw2_zt_5d = sw2_pull_ex = np.nan
                sw2_rk_r5 = sw2_rk_r10 = sw2_rk_zt5 = 999
                fh_heat_z60 = fh_mainline_z = fh_ir_z60 = fh_inst_lead = fh_lead_minus_ret = fh_top3_streak20 = np.nan

            # LHB & THS strictly <= t-1 for EOD
            wave_s_lo = max(0, pk - 10)
            lhb_cap_pre = lhb_org_pre = lhb_all_pre = lhb_lhasa_max = lhb_hhi_max = 0.0
            lhb_fam_cnt = lhb_days = 0
            seen_w1 = seen_pull = False
            for u in range(wave_s_lo, t):
                tr_u = ths_map.get((u, j))
                if tr_u is not None:
                    lhb_all_pre += tr_u[0]; lhb_cap_pre += tr_u[1]; lhb_org_pre += tr_u[3]; lhb_fam_cnt += tr_u[5]
                lr_u = lhb_map.get((u, j))
                if lr_u is not None:
                    lhb_days += 1
                    lhb_lhasa_max = max(lhb_lhasa_max, lr_u[0])
                    lhb_hhi_max = max(lhb_hhi_max, lr_u[2])
                    if u <= pk:
                        seen_w1 = True
                    elif lr_u[4] > 0:
                        seen_pull = True
            lhb_reflow_eod = int(seen_w1 and seen_pull)

            # Top-10 lockup strictly notice_date < date
            lock10_pct = np.nan
            hl_lst = holders_map.get(code)
            if hl_lst:
                # binary search notice_date < dt_t
                best_l = None
                for nd, _ed, lp in hl_lst:
                    if nd < dt_t:
                        best_l = lp
                    else:
                        break
                if best_l is not None:
                    lock10_pct = float(best_l)

            # Wave-1 ZT micro tape
            seal_mins, ob_cnts = [], []
            for u in range(max(0, pk - 5), pk + 1):
                zt_u = zt_tape.get((u, j))
                if zt_u is not None:
                    if np.isfinite(zt_u[0]):
                        seal_mins.append(zt_u[0])
                    ob_cnts.append(zt_u[2])

            rows.append({
                "ti": t, "t1": t + 1, "pk_ti": pk, "j": j,
                "date": dt_t, "t1_date": dt_t1, "pk_date": str(dates[pk]),
                "code": code, "name": stock_names.get(code, code), "sw2": sw2_nm,
                "board_id": int(d["board_id"][j]), "is_20": int(is20_t), "w_days": w,
                "m_high_board": int(m_hb_mat[pk, j]), "m_trend_monster": int(m_tm_mat[pk, j]),
                "m_big_capacity": int(m_bc_mat[pk, j]), "m_leader_plate": int(m_lp_mat[pk, j]),
                "m_tier_cnt": int(m_hb_mat[pk, j]) + int(m_tm_mat[pk, j]) + int(m_bc_mat[pk, j]) + int(m_lp_mat[pk, j]),
                "b1_eod": int(b1_eod), "b1_t1": int(b1_eod and can_t1o), "b1_ma5": int(touch_ma5), "b1_ma10": int(touch_ma10), "b1_ma20": int(touch_ma20),
                "b2_eod": int(b2_eod), "b3_zt_t1": int(b3_zt_t1), "b4_eod": int(b4_eod),
                "b5_eod": int(b5_eod), "b5_t1": int(b5_t1), "b6_cool_eod": int(b6_cool_eod),
                "is_v2_eod": int(b1_eod or b2_eod or b4_eod or b5_eod),
                "can_eod": int(can_eod), "can_t1o": int(can_t1o),
                "close_raw_t": float(d["close_raw"][t, j]), "ret1_t": r1_t, "clv_t": clv_t, "lsh_t": lsh_t, "ush_t": float(up_sh[t, j]),
                "gap_t1": gap_t1, "amt_t_yi": float(amt[t, j] / 1e8), "amt_rank_t": int(amt_rank[t, j]),
                "wave_peak_amt_yi": float(peak_amt_10_yi[pk, j]), "wave_avg_amt5_yi": float(avg_amt_5_yi[pk, j]),
                "wave_min_amt_rank": int(min_amt_rank_10[pk, j]),
                "float_mv_yi": float(float_mv[t, j]) if np.isfinite(float_mv[t, j]) else np.nan,
                "turn_pct_t": float(turn_pct[t, j]) if np.isfinite(turn_pct[t, j]) else np.nan,
                "lock10_pct": lock10_pct,
                "wave_gain": wave_gain_v, "max_streak_pk": int(max_str_10[pk, j]), "zt_cnt_20_pk": int(zt_cnt_20[pk, j]),
                "is_top_space": int(top_space_10[pk, j]), "is_abs_top_space": int(abs_top_10[pk, j]),
                "pull_dd_pct": pull_dd_pct, "retrace_fib": retrace_fib, "rebound_vs_pk": rebound_vs_pk,
                "pull_dt_cnt": pull_dt_cnt, "vol_ratio_pk": v_ratio_pk, "pull_min_vol_ratio": pull_min_vol_ratio,
                "amp_ratio": amp_ratio, "amp_t": amp_t, "ma_bull_align": ma_bull_align, "ma10_slope_5d": ma10_slope_5d,
                "dist_ma5_t": float(c_t / m5_t - 1.0), "dist_ma10_t": float(c_t / m10_t - 1.0), "dist_ma20_t": dist_m20,
                "hr10_t": hr10_t, "hr30_t": hr30_t, "min_hr10_wave": min_hr10_wave, "top_vol_yin": top_vol_yin,
                "pos20_t": float(d["pos20"][t, j]), "pos60_t": float(d["pos60"][t, j]),
                "sw2_r5_t": sw2_r5_t, "sw2_ex5_t": sw2_ex5_t, "sw2_ex3_t": sw2_ex3_t, "sw2_pull_ex": sw2_pull_ex,
                "sw2_zt_3d": sw2_zt_3d, "sw2_zt_5d": sw2_zt_5d, "sw2_rk_r5": sw2_rk_r5, "sw2_rk_r10": sw2_rk_r10, "sw2_rk_zt5": sw2_rk_zt5,
                "fh_heat_z60": fh_heat_z60, "fh_mainline_z": fh_mainline_z, "fh_ir_z60": fh_ir_z60,
                "fh_inst_lead": fh_inst_lead, "fh_lead_minus_ret": fh_lead_minus_ret, "fh_top3_streak20": fh_top3_streak20,
                "mkt_zt_tot_t": int(d["mkt_zt_tot"][t]), "mkt_dt_tot_t": int(d["mkt_dt_tot"][t]),
                "mkt_zhaban_rate_t": float(d["mkt_zhaban_rate"][t]),
                "mkt_max_str_t": int(mkt_max_streak[t]), "mkt_ew_ret_t": float(d["mkt_ew_ret"][t]),
                "csi300_r5_t": float(d["csi300_r5"][t]) if np.isfinite(d["csi300_r5"][t]) else 0.0,
                "lhb_days_eod": lhb_days, "lhb_cap_pre_eod": lhb_cap_pre, "lhb_org_pre_eod": lhb_org_pre,
                "lhb_all_pre_eod": lhb_all_pre, "lhb_fam_cnt_eod": lhb_fam_cnt, "lhb_lhasa_max_eod": lhb_lhasa_max,
                "lhb_hhi_max_eod": lhb_hhi_max, "lhb_reflow_eod": lhb_reflow_eod,
                "pk_min_seal_min": float(min(seal_mins)) if seal_mins else np.nan,
                "pk_tot_open_cnt": int(sum(ob_cnts)) if ob_cnts else 0,
            })

    df = pd.DataFrame(rows)
    print(f"[Cand 3/4] Collected {len(df)} candidate rows. Attaching True Poison Vetos, Margin & MainOp PIT...")
    cand_codes = set(df["code"].unique())
    cand_dates = set(df["date"].unique())
    tox_true_d, reg_true_d = build_true_poison_dicts(cand_codes)

    dt_s = pd.to_datetime(df["date"])
    d90 = (dt_s - pd.Timedelta(days=90)).dt.strftime("%Y-%m-%d").to_numpy()
    d10 = (dt_s - pd.Timedelta(days=10)).dt.strftime("%Y-%m-%d").to_numpy()
    d90_t1 = (pd.to_datetime(df["t1_date"]) - pd.Timedelta(days=90)).dt.strftime("%Y-%m-%d").to_numpy()
    d10_t1 = (pd.to_datetime(df["t1_date"]) - pd.Timedelta(days=10)).dt.strftime("%Y-%m-%d").to_numpy()

    codes_arr, dates_arr, t1_arr = df["code"].to_numpy(), df["date"].to_numpy(), df["t1_date"].to_numpy()
    veto_eod = np.zeros(len(df), dtype=np.int8)
    veto_t1 = np.zeros(len(df), dtype=np.int8)
    for i in range(len(df)):
        c6 = str(codes_arr[i])
        veto_eod[i] = int(_has_in_win(tox_true_d.get(c6), d90[i], str(dates_arr[i]) + " 14:55:00") or _has_in_win(reg_true_d.get(c6), d10[i], str(dates_arr[i]) + " 14:55:00"))
        veto_t1[i] = int(_has_in_win(tox_true_d.get(c6), d90_t1[i], str(t1_arr[i]) + " 09:25:00") or _has_in_win(reg_true_d.get(c6), d10_t1[i], str(t1_arr[i]) + " 09:25:00"))
    df["true_veto_eod"] = veto_eod
    df["true_veto_t1"] = veto_t1

    # Margin PIT
    mar = pd.read_parquet(MARGIN_PARQ, columns=["pit_avail_date", "code", "rzye", "rzjme", "rzyezb"])
    mar = mar[(mar["code"].isin(cand_codes)) & (mar["pit_avail_date"] >= "2020-07-01")].sort_values(["code", "pit_avail_date"]).copy()
    mar["rzye_chg_5d"] = mar.groupby("code")["rzye"].pct_change(5)
    mar["rzye_chg_3d"] = mar.groupby("code")["rzye"].pct_change(3)
    mar["rzjme_5d_yi"] = mar.groupby("code")["rzjme"].rolling(5, min_periods=1).sum().reset_index(level=0, drop=True) / 1e8
    mar["rzye_yi"] = mar["rzye"] / 1e8
    mar_by_code = {
        str(c6): (g["pit_avail_date"].to_numpy(dtype=str), g["rzye_yi"].to_numpy(dtype=np.float32), g["rzyezb"].to_numpy(dtype=np.float32), g["rzjme_5d_yi"].to_numpy(dtype=np.float32), g["rzye_chg_5d"].to_numpy(dtype=np.float32), g["rzye_chg_3d"].to_numpy(dtype=np.float32))
        for c6, g in mar.groupby("code", sort=False)
    }
    del mar
    d15_str = (dt_s - pd.Timedelta(days=15)).dt.strftime("%Y-%m-%d").to_numpy()
    d6_is_margin = np.zeros(len(df), dtype=np.float32)
    d6_rzye_yi = np.full(len(df), np.nan, dtype=np.float32)
    d6_rzyezb = np.full(len(df), np.nan, dtype=np.float32)
    d6_rzjme_5d = np.full(len(df), np.nan, dtype=np.float32)
    d6_rzye_chg5 = np.full(len(df), np.nan, dtype=np.float32)
    d6_rzye_chg3 = np.full(len(df), np.nan, dtype=np.float32)
    for i in range(len(df)):
        tup = mar_by_code.get(str(codes_arr[i]))
        if tup is None:
            continue
        p_dts, rz_v, zb_v, jm_v, chg5_v, chg3_v = tup
        idx = bisect.bisect_right(p_dts, str(dates_arr[i])) - 1
        if idx >= 0 and str(p_dts[idx]) >= d15_str[i]:
            d6_is_margin[i] = 1.0
            d6_rzye_yi[i], d6_rzyezb[i], d6_rzjme_5d[i], d6_rzye_chg5[i], d6_rzye_chg3[i] = rz_v[idx], zb_v[idx], jm_v[idx], chg5_v[idx], chg3_v[idx]
    df["d6_is_margin_elig"] = d6_is_margin
    df["d6_rzye_yi"] = d6_rzye_yi
    df["d6_rzyezb_pct"] = d6_rzyezb
    df["d6_rzjme_5d_yi"] = d6_rzjme_5d
    df["d6_rzye_chg_5d"] = d6_rzye_chg5
    df["d6_rzye_chg_3d"] = d6_rzye_chg3
    df["d6_rzye_vs_amt"] = d6_rzye_yi / np.maximum(df["amt_t_yi"].to_numpy(float), 0.1)

    # MainOp PIT
    cb = pd.read_parquet(CONCEPT_BIZ_PARQ, columns=["record_type", "pit_avail_date", "code", "revenue_pct", "gross_margin"])
    cb_main = cb[(cb["code"].isin(cand_codes)) & (cb["record_type"] == "MAINOP_PRODUCT_PIT")].sort_values(["code", "pit_avail_date"])
    mainop_by_code = {}
    for c6, g in cb_main.groupby("code", sort=False):
        agg = g.groupby("pit_avail_date", as_index=True).agg(rev_max=("revenue_pct", "max"), gm_mean=("gross_margin", "mean"), n_op=("revenue_pct", "count")).sort_index()
        mainop_by_code[str(c6)] = (agg.index.to_numpy(dtype=str), agg["rev_max"].to_numpy(dtype=np.float32), agg["gm_mean"].to_numpy(dtype=np.float32), agg["n_op"].to_numpy(dtype=np.float32))
    del cb, cb_main
    d7_rev = np.full(len(df), np.nan, dtype=np.float32)
    d7_gm = np.full(len(df), np.nan, dtype=np.float32)
    d7_nop = np.full(len(df), np.nan, dtype=np.float32)
    for i in range(len(df)):
        mt = mainop_by_code.get(str(codes_arr[i]))
        if mt is not None:
            idx = bisect.bisect_right(mt[0], str(dates_arr[i])) - 1
            if idx >= 0:
                d7_rev[i], d7_gm[i], d7_nop[i] = mt[1][idx], mt[2][idx], mt[3][idx]
    df["d7_main_rev_pct"] = d7_rev
    df["d7_main_gm"] = d7_gm
    df["d7_n_mainop"] = d7_nop

    # Wide_12F V2 Baseline Scorecard (for Round 1-3 controlled comparison)
    turn = df["turn_pct_t"].to_numpy(float)
    vpk = df["vol_ratio_pk"].to_numpy(float)
    dma20 = df["dist_ma20_t"].to_numpy(float)
    min_h10, h10 = df["min_hr10_wave"].to_numpy(float), df["hr10_t"].to_numpy(float)
    r1, clv_v, amp = df["ret1_t"].to_numpy(float), df["clv_t"].to_numpy(float), df["amp_t"].to_numpy(float)
    rz_rat = df["d6_rzye_vs_amt"].to_numpy(float)
    zb, mew = df["mkt_zhaban_rate_t"].to_numpy(float), df["mkt_ew_ret_t"].to_numpy(float)
    sw2ex = df["sw2_ex5_t"].fillna(0.0).to_numpy(float)
    lhd, lhm = df["lhb_days_eod"].to_numpy(float), df["lhb_lhasa_max_eod"].to_numpy(float)
    revp = df["d7_main_rev_pct"].fillna(0.5).to_numpy(float)
    is20, pkamt = df["is_20"].to_numpy(float), df["wave_peak_amt_yi"].to_numpy(float)
    f1 = np.where(turn < 5.0, 16.0, np.where(turn < 8.0, 11.0, np.where(turn < 11.0, 5.0, np.where(turn >= 16.0, -15.0, 0.0))))
    f2 = np.where(vpk < 0.25, 12.0, np.where(vpk < 0.40, 6.0, np.where(vpk >= 0.70, -10.0, 0.0)))
    f3 = np.where(dma20 <= 0.05, 8.0, np.where(dma20 <= 0.12, 4.0, np.where(dma20 >= 0.25, -10.0, 0.0)))
    f4 = np.where((min_h10 <= 0.18) & (h10 >= 0.30), 14.0, np.where((min_h10 <= 0.28) & (h10 >= 0.20), 8.0, np.where(min_h10 > 0.50, -10.0, 0.0)))
    f5 = np.where((r1 >= 0.025) & (clv_v >= 0.55), 10.0, np.where((r1 >= 0.01) & (clv_v >= 0.50), 4.0, np.where(r1 < -0.01, -8.0, 0.0)))
    f6 = np.where(amp <= 0.055, 5.0, np.where(amp >= 0.10, -6.0, 0.0))
    f7 = np.where(np.isfinite(rz_rat) & (rz_rat >= 8.0), 4.0, np.where(np.isfinite(rz_rat) & (rz_rat < 2.0), -4.0, 0.0))
    f8 = np.where((zb <= 0.25) & (mew >= 0.0), 6.0, np.where((zb >= 0.38) | (mew <= -0.01), -10.0, 0.0))
    f9 = np.where(sw2ex >= 0.05, -6.0, np.where(sw2ex < 0.02, 3.0, 0.0))
    f10 = np.where(lhm >= 0.25, -12.0, np.where((lhd > 0) & (lhm < 0.10), 4.0, 0.0))
    f11 = np.where(revp >= 0.60, 3.0, np.where(revp < 0.30, -2.0, 0.0))
    f12 = np.where(is20 == 0, 5.0, -5.0) + np.where(pkamt >= 8.0, 2.0, 0.0)
    df["sc_wide_12f"] = np.clip(24.0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8 + f9 + f10 + f11 + f12, 0.0, 100.0)

    # Real free float turnover using PIT top10 lockup
    l10 = np.clip(df["lock10_pct"].to_numpy(float), 0.0, 95.0)
    fmv = df["float_mv_yi"].to_numpy(float)
    rfmv = np.where(np.isfinite(l10), fmv * (1.0 - l10 / 100.0), fmv)
    df["real_free_mcap_yi"] = rfmv
    df["real_turn_pct_t"] = np.where(rfmv > 0.1, df["amt_t_yi"].to_numpy(float) / rfmv * 100.0, turn)

    # Simulate baseline exits cleanly (V2 TP15 + Round-3 candidates later)
    print("[Cand 4/4] Simulating baseline V2 X_TP15 (V2-parity) + strict exits...")
    # Attach baseline V2 X_TP15 (with ~is_locked_dt parity) on V2 rows
    df_tmp = simulate_exits_batch(sh_v2, df, ["X_TP15"], is_eod=True)
    df["v2_X_TP15_ex"] = df_tmp["eod_X_TP15_ex"]
    df["v2_X_TP15_ret"] = df_tmp["eod_X_TP15_ret"]
    df["v2_X_TP15_rsn"] = df_tmp["eod_X_TP15_rsn"]

    df.to_parquet(out_parq, index=False)
    print(f"[Cand Done] Saved {len(df)} modern rows -> {out_parq} in {time.time()-t0:.1f}s.")
    return df


if __name__ == "__main__":
    build_modern_candidates(use_cache=False)
