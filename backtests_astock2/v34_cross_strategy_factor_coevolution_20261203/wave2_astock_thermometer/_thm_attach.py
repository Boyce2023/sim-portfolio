#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_thm_attach.py — Compute all ~145 strictly PIT zero-financial Thermometer & Short-Term
features for any candidate DataFrame `(date/sig_date, code/ticker)`.
Strictly separates `thm_*` (EOD <= T 14:45/15:00) and `t1o_*` (T+1 09:25 only).
Zero yfinance (D12).
"""
from __future__ import annotations

import bisect
import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

from _thm_flash_dedup import compute_flash_features_dual_ts
from _thm_pit_builders import map_themes_to_us_sector
from _thm_us_extra import query_us_as_of


def _get_pit_concepts(c6: str, t0_idx: int, t0_dt: str, dyn: dict[str, Any]) -> tuple[set[str], int]:
    evs = dyn["stock_zt_events"].get(c6, [])
    for ti, tags in reversed(evs):
        if ti == t0_idx:
            return set(tags), 1
        if ti < t0_idx:
            break
    recent: set[str] = set()
    for ti, tags in reversed(evs):
        if t0_idx - 180 <= ti <= t0_idx:
            recent.update(tags)
        elif ti < t0_idx - 180:
            break
    if recent:
        return recent, 0
    fb: set[str] = set()
    for ti, tags in reversed(evs):
        if ti <= t0_idx:
            fb.update(tags)
            break
    for dt_s, it in dyn["cb_fallback"].get(c6, []):
        if dt_s <= t0_dt:
            fb.add(it)
    return fb, 0


def _resolve_fc_themes(c6: str, t0_idx: int, t0_dt: str, dyn: dict[str, Any]) -> tuple[list[str], list[str]]:
    evs = dyn["stock_fc_events"].get(c6, [])
    prior = [x for x in evs if x[0] <= t0_idx]
    if prior:
        rec = [x for x in prior if x[0] >= t0_idx - 20]
        use = rec[-3:] if rec else prior[-2:]
        fn = list(dict.fromkeys(t for x in use for t in x[1]))
        co = list(dict.fromkeys(t for x in use for t in x[2]))
        if fn:
            return fn, co
    cb = [it for dt_s, it in dyn["cb_fallback"].get(c6, []) if dt_s <= t0_dt]
    return list(dict.fromkeys(cb[-5:])), []


def _classify_stage(f: str, ti: int, dyn: dict[str, Any]) -> tuple[str, int, int]:
    f_zt, f_ge3, f_maxb = dyn["fine_zt"], dyn["fine_ge3"], dyn["fine_maxb"]
    yest_zt = f_zt[ti][f]
    rec3_mx = max((f_zt[k][f] for k in range(max(0, ti - 2), ti + 1)), default=0)
    if rec3_mx < 2 or yest_zt == 0:
        return "Orphan_OneDay_Niche", 0, 999
    k = ti
    while k >= 0:
        if f_zt[k][f] >= 2:
            k -= 1
        elif k - 1 >= 0 and f_zt[k - 1][f] >= 2 and k < ti:
            k -= 1
        else:
            break
    wave_start = k + 1
    wave_len = (ti + 1) - wave_start
    act_10d = sum(1 for t in range(max(0, ti - 9), ti + 1) if f_zt[t][f] >= 2)
    max_b_5d = max((f_maxb[t][f] for t in range(max(0, ti - 4), ti + 1)), default=0)
    prev_act = None
    for t in range(wave_start - 1, max(-1, wave_start - 180), -1):
        if f_zt[t][f] >= 3 or f_ge3[t][f] >= 1:
            prev_act = t
            break
    dormant_gap = (wave_start - 1 - prev_act) if prev_act is not None else 999
    if wave_len <= 3 and 15 <= dormant_gap <= 59:
        return "Dormant_Restart_15_59d", wave_len, dormant_gap
    if (wave_len >= 4 and max_b_5d >= 3) or (act_10d >= 5 and max_b_5d >= 3) or (yest_zt >= 6 and max_b_5d >= 4):
        return "Climax_Accel", wave_len, dormant_gap
    if wave_len <= 3:
        return "Early_Launch_D1_D3", wave_len, dormant_gap
    return "Climax_Accel", wave_len, dormant_gap


def _lookup_ffill(lu: dict[tuple[str, str], tuple[float, ...]], key_name: str, ti: int, dates: np.ndarray) -> tuple[float, ...] | None:
    for back in range(5):
        tk = ti - back
        if tk < 0:
            break
        v = lu.get((key_name, str(dates[tk])))
        if v is not None:
            return v
    return None


def attach_thermometer_core(
    df_cand: pd.DataFrame,
    thm_ctx: dict[str, Any],
    env: dict[str, Any],
    include_flash_dedup: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    hub, alt = env["hub"], env["alt"]
    dyn, hs, us_ctx = thm_ctx["dyn"], thm_ctx["hs"], thm_ctx["us_ctx"]
    dates, T, N = hub["dates"], hub["T"], hub["N"]
    d2i, c2j = hub["d2i"], hub["c2j"]

    out = df_cand.copy().reset_index(drop=True)
    d_col = "sig_date" if "sig_date" in out.columns else "date"
    dates_arr = out[d_col].astype(str).str[:10].to_numpy()
    codes_arr = (
        out["code"].astype(str).str[:6].str.zfill(6).to_numpy()
        if "code" in out.columns
        else out["ticker"].astype(str).str[:6].str.zfill(6).to_numpy()
    )
    ti_a = np.array([d2i.get(str(d), -1) for d in dates_arr], dtype=np.int32)
    j_a = np.array([c2j.get(str(c), -1) for c in codes_arr], dtype=np.int32)
    valid_m = (ti_a >= 0) & (j_a >= 0)
    if not valid_m.all():
        out = out[valid_m].copy().reset_index(drop=True)
        dates_arr, codes_arr = dates_arr[valid_m], codes_arr[valid_m]
        ti_a, j_a = ti_a[valid_m], j_a[valid_m]
    n = len(out)

    # 20-day box amplitude & zt_tape lookups
    ah_u, al_u, ac_ff = hub["ah_u"], hub["al_u"], hub["ac_ff"]
    sw2, sw2_names, unk2 = hub["sw2"], hub["sw2_names"], int(hub["unk2"])
    sw1, sw1_names = hub["sw1"], hub["sw1_names"]
    K2 = len(sw2_names)
    wd_arr = pd.to_datetime(pd.Series(dates_arr)).dt.weekday.to_numpy(np.int32)

    cols: dict[str, np.ndarray] = {}
    meta_rows: list[tuple[str, str, str, int]] = []

    def reg(nm: str, arr: np.ndarray, dim: str, desc: str, t1o: int = 0) -> None:
        cols[nm] = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        meta_rows.append((nm, dim, desc, t1o))

    # Preallocate core arrays
    m1_names = [
        "thm_m1_n_tags", "thm_m1_has_t0_zt", "thm_m1_zt_1d", "thm_m1_zt_3d", "thm_m1_zt_5d",
        "thm_m1_pion_w_1d", "thm_m1_pion_sh_1d", "thm_m1_pion_w_3d", "thm_m1_pion_sh_3d",
        "thm_m1_pion_sweet_4_22", "thm_m1_early_turn_1d", "thm_m1_early35_1d", "thm_m1_early_turn_3d",
        "thm_m1_early_no_siphon", "thm_m1_island_zt0", "thm_m1_big_yizi_1d",
        "thm_m1_hi_board_1d", "thm_m1_max_board_1d", "thm_m1_max_board_3d",
    ]
    m1x_names = [
        "thm_m1x_20cm_1d", "thm_m1x_20cm_3d", "thm_m1x_lb2_1d", "thm_m1x_lb3_1d", "thm_m1x_lb3_3d",
        "thm_cs_same_theme_promo2", "thm_cs_same_theme_20cm_zt", "thm_cs_same_theme_hd_brk",
        "thm_cs_mkt_max_board", "thm_cs_mkt_zt_cnt", "thm_cs_mkt_promo_1to2", "thm_cs_mkt_promo_2to3",
        "thm_cs_high_brk_cnt", "thm_cs_high_nuke_cnt", "thm_cs_20cm_zt_cnt", "thm_cs_in_fangong_5d",
    ]
    m2_names = [
        "thm_m2_sw2_flash_avail", "thm_m2_sw2_heat_z60", "thm_m2_sw2_flash_rk5", "thm_m2_sw2_ir_z60",
        "thm_m2_sw2_retail_rk", "thm_m2_sw2_flash_x_ir", "thm_m2_sw2_ew_ret5", "thm_m2_sw2_ret5_rk",
        "thm_m2_sw2_zt5", "thm_m2_sw2_news_minus_px", "thm_m2_dead_narrative_sw2", "thm_m2_dead_ir_sw2",
        "thm_m2_dead_any_sw2", "thm_m2_spring_sw2",
        "thm_m2_sub_heat_z60", "thm_m2_sub_ir_z60", "thm_m2_sub_ew_ret5", "thm_m2_dead_narrative_sub",
    ]
    m3_names = [
        "thm_m3_awake_strict", "thm_m3_awake_loose", "thm_m3_climax_cont", "thm_m3_best_ml_gap",
        "thm_m3_old_cold_gt90", "thm_m3_best_quiet_streak", "thm_m3_dormant_8_35",
        "thm_m3_max_zt_20_90", "thm_m3_max_bd_20_90", "thm_m3_recent7_max_zt",
        "thm_u2_fine_ml_match", "thm_u2_fine_ml2_match", "thm_u2_coarse_only_pseudo",
        "thm_u2_fine_ml_jaccard", "thm_u2_best_maxb5d",
        "thm_u3_stage_early", "thm_u3_stage_dormant", "thm_u3_stage_climax", "thm_u3_stage_orphan",
        "thm_u3_wave_len", "thm_u3_dormant_gap",
    ]
    t0_auc_us_names = [
        "thm_t0_yizi_cnt", "thm_t0_peer_cnt", "thm_t0_mkt_yizi",
        "thm_t0_auc_peer_open_avg", "thm_t0_auc_peer_yizi_cnt", "thm_t0_auc_peer_nuke", "thm_t0_auc_peer_gt45",
        "thm_t0_us_has_sec", "thm_t0_us_1d_ret", "thm_t0_us_3d_ret", "thm_t0_us_20d_ret",
        "thm_t0_us_s4_1d", "thm_t0_us_drop_lt3",
    ]
    st_names = [
        "thm_st_zt20_cnt_t", "thm_st_zt10_cnt_t", "thm_st_zb20_rate_t", "thm_st_weekday_fri",
        "thm_st_box20_amp", "thm_st_seal_early575", "thm_st_seal_1030",
        "thm_st_seal_amt_ratio", "thm_st_seal_fmv_ratio", "thm_st_yest_zt20_prem",
    ]
    t1o_names = [
        "t1o_m4_peer_cnt", "t1o_m4_peer_open_avg", "t1o_m4_peer_open_max", "t1o_m4_peer_yizi_cnt",
        "t1o_m4_peer_gt5_ratio", "t1o_m4_peer_gt3_ratio", "t1o_m4_peer_neg2_ratio",
        "t1o_m4_peer_nuke", "t1o_m4_peer_overheat_gt45",
        "t1o_m4_all_peer_open_avg", "t1o_m4_all_peer_gt5_ratio", "t1o_m4_all_peer_yizi_cnt",
        "t1o_m4_mkt_yizi", "t1o_m4_self_minus_peer_gap",
        "t1o_us_1d_ret", "t1o_us_3d_ret", "t1o_us_20d_ret",
        "t1o_us_s4_1d", "t1o_us_s4_5d", "t1o_us_s4_20d",
        "t1o_us_drop_lt3", "t1o_us_drop_x_low_open", "t1o_us_drop_x_high_open", "t1o_us_strong_20d",
        "t1o_m2_sw2_heat_z60", "t1o_m2_sw2_flash_rk5", "t1o_m2_sw2_ir_z60",
        "t1o_m2_sw2_news_minus_px", "t1o_m2_dead_any_sw2", "t1o_m2_spring_sw2",
    ]
    buf = {nm: np.zeros(n, dtype=np.float32) for nm in (m1_names + m1x_names + m2_names + m3_names + t0_auc_us_names + st_names + t1o_names)}
    buf["thm_m3_best_ml_gap"][:] = 999.0
    buf["thm_u3_dormant_gap"][:] = 999.0

    cd_list = dyn["concept_daily"]
    m1_roll = dyn["m1_roll_cache"]
    m3_cache = dyn["m3_state_cache"]
    t0_tape_tis = dyn["t0_tape_tis"]
    op_pct = dyn["op_pct"]
    is_open_zt = dyn["is_open_zt"]
    is_yizi_open = dyn["is_yizi_open"]
    zt_tape_map = alt["zt_tape_map"]
    name_tl = alt["name_tl"]

    names_clean: list[str] = [""] * n
    primary_themes_fn: list[str] = [""] * n
    t0_dates_list: list[str] = [""] * n
    t1_dates_list: list[str] = [""] * n

    for i in range(n):
        ti, j = int(ti_a[i]), int(j_a[i])
        t0_dt, c6 = str(dates_arr[i]), str(codes_arr[i])
        t0_dates_list[i] = t0_dt
        has_t1 = (ti + 1 < T)
        t1_dt = str(dates[ti + 1]) if has_t1 else ""
        t1_dates_list[i] = t1_dt

        # PIT name for flash dedup
        tl = name_tl.get(j)
        if tl is not None:
            idx_nm = int(np.searchsorted(tl[0], ti, side="right")) - 1
            if idx_nm >= 0:
                nm_raw = str(tl[1][idx_nm]).replace("Ａ", "A").strip()
                cn_s = nm_raw.replace("*ST", "").replace("ST", "").strip()
                names_clean[i] = cn_s if len(cn_s) >= 3 else nm_raw

        tags, has_t0_zt = _get_pit_concepts(c6, ti, t0_dt, dyn)
        buf["thm_m1_n_tags"][i] = float(len(tags))
        buf["thm_m1_has_t0_zt"][i] = float(has_t0_zt)

        # --- M1 & M3 & best concepts ---
        w1_tot = max(float(dyn["day_tot_pion_w"][ti]), 1.0)
        w3_tot = max(float(sum(dyn["day_tot_pion_w"][max(0, ti - k)] for k in range(3))), 1.0)
        pw1_mx, sh1_mx, pw3_mx, sh3_mx = 0.0, 0.0, 0.0, 0.0
        et1, et35, et3, by1, hb1, mb1, mb3, zt1, zt3, zt5 = 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        x20_1, x20_3, xlb2_1, xlb3_1, xlb3_3 = 0, 0, 0, 0, 0
        best_c_1d, best_c_1d_zt = None, -1
        best_c_3d, best_c_3d_zt = None, -1

        aw_s, aw_l, cl_c, gap_min, qs_mx, mz_mx, mbd_mx, r7_mx = 0, 0, 0, 999, 0, 0, 0, 0
        for c in sorted(tags):
            s0 = cd_list[ti].get(c)
            if s0 is not None:
                pw1 = float(s0["pion_w"])
                if pw1 > pw1_mx:
                    pw1_mx, sh1_mx = pw1, pw1 / w1_tot
                et1 = max(et1, int(s0["early_turn_cnt"]))
                et35 = max(et35, int(s0["early35_cnt"]))
                by1 = max(by1, int(s0["big_yizi_cnt"]))
                hb1 = max(hb1, int(s0["hi_board_cnt"]))
                mb1 = max(mb1, int(s0["max_board"]))
                zt1 = max(zt1, int(s0["zt_cnt"]))
                x20_1 = max(x20_1, int(s0["cm20_cnt"]))
                xlb2_1 = max(xlb2_1, int(s0["lb2_cnt"]))
                xlb3_1 = max(xlb3_1, int(s0["lb3_cnt"]))
                if int(s0["zt_cnt"]) > best_c_1d_zt:
                    best_c_1d_zt, best_c_1d = int(s0["zt_cnt"]), c
            rc = m1_roll[ti].get(c)
            if rc is not None:
                pw3_c, et3_c, zt3_c, mb3_c, cm20_3_c, lb3_3_c, zt5_c = rc
                if pw3_c > pw3_mx:
                    pw3_mx, sh3_mx = pw3_c, pw3_c / w3_tot
                et3 = max(et3, et3_c); zt3 = max(zt3, zt3_c); zt5 = max(zt5, zt5_c)
                mb3 = max(mb3, mb3_c); x20_3 = max(x20_3, cm20_3_c); xlb3_3 = max(xlb3_3, lb3_3_c)
                if zt3_c > best_c_3d_zt:
                    best_c_3d_zt, best_c_3d = zt3_c, c
            m3s = m3_cache[ti].get(c)
            if m3s is not None:
                aw_s = max(aw_s, m3s[0]); aw_l = max(aw_l, m3s[1]); cl_c = max(cl_c, m3s[2])
                gap_min = min(gap_min, m3s[3]); qs_mx = max(qs_mx, m3s[4])
                mz_mx = max(mz_mx, m3s[5]); mbd_mx = max(mbd_mx, m3s[6]); r7_mx = max(r7_mx, m3s[7])

        buf["thm_m1_zt_1d"][i] = zt1; buf["thm_m1_zt_3d"][i] = zt3; buf["thm_m1_zt_5d"][i] = zt5
        buf["thm_m1_pion_w_1d"][i] = pw1_mx; buf["thm_m1_pion_sh_1d"][i] = sh1_mx
        buf["thm_m1_pion_w_3d"][i] = pw3_mx; buf["thm_m1_pion_sh_3d"][i] = sh3_mx
        buf["thm_m1_pion_sweet_4_22"][i] = float(0.04 < sh3_mx <= 0.22)
        buf["thm_m1_early_turn_1d"][i] = et1; buf["thm_m1_early35_1d"][i] = et35; buf["thm_m1_early_turn_3d"][i] = et3
        buf["thm_m1_early_no_siphon"][i] = float((zt1 >= 1) and (et1 == 0))
        buf["thm_m1_island_zt0"][i] = float(zt1 == 0)
        buf["thm_m1_big_yizi_1d"][i] = by1; buf["thm_m1_hi_board_1d"][i] = hb1
        buf["thm_m1_max_board_1d"][i] = mb1; buf["thm_m1_max_board_3d"][i] = mb3

        buf["thm_m1x_20cm_1d"][i] = x20_1; buf["thm_m1x_20cm_3d"][i] = x20_3
        buf["thm_m1x_lb2_1d"][i] = xlb2_1; buf["thm_m1x_lb3_1d"][i] = xlb3_1; buf["thm_m1x_lb3_3d"][i] = xlb3_3

        buf["thm_m3_awake_strict"][i] = aw_s; buf["thm_m3_awake_loose"][i] = aw_l
        buf["thm_m3_climax_cont"][i] = cl_c; buf["thm_m3_best_ml_gap"][i] = gap_min
        buf["thm_m3_old_cold_gt90"][i] = float(gap_min > 90)
        buf["thm_m3_best_quiet_streak"][i] = qs_mx
        buf["thm_m3_dormant_8_35"][i] = float(8 <= qs_mx <= 35)
        buf["thm_m3_max_zt_20_90"][i] = mz_mx; buf["thm_m3_max_bd_20_90"][i] = mbd_mx; buf["thm_m3_recent7_max_zt"][i] = r7_mx

        # --- Universal Engine M2/M3 & Cross-Strategy Mutual Feed ---
        fn_list, co_list = _resolve_fc_themes(c6, ti, t0_dt, dyn)
        fml, fml2, cml = dyn["fine_ml_by_ti"][ti], dyn["fine_ml2_by_ti"][ti], dyn["coarse_ml_by_ti"][ti]
        f_hits = [f for f in fn_list if f in fml]
        f_hits2 = [f for f in fn_list if f in fml2]
        c_hits = [c_p for c_p in co_list if c_p in cml]
        buf["thm_u2_fine_ml_match"][i] = float(len(f_hits) > 0)
        buf["thm_u2_fine_ml2_match"][i] = float(len(f_hits2) > 0)
        buf["thm_u2_coarse_only_pseudo"][i] = float((len(c_hits) > 0) and (len(f_hits) == 0))
        if fn_list:
            buf["thm_u2_fine_ml_jaccard"][i] = float(len(f_hits) / max(len(set(fn_list) | fml), 1))
            best_f = max(fn_list, key=lambda f: (dyn["fine_zt"][ti][f], sum(dyn["fine_zt"][t][f] for t in range(max(0, ti - 4), ti + 1))))
            primary_themes_fn[i] = best_f
            stg, w_len, d_gap = _classify_stage(best_f, ti, dyn)
            buf["thm_u3_wave_len"][i] = w_len
            buf["thm_u3_dormant_gap"][i] = d_gap
            buf["thm_u3_stage_early"][i] = float(stg == "Early_Launch_D1_D3")
            buf["thm_u3_stage_dormant"][i] = float(stg == "Dormant_Restart_15_59d")
            buf["thm_u3_stage_climax"][i] = float(stg == "Climax_Accel")
            buf["thm_u3_stage_orphan"][i] = float(stg == "Orphan_OneDay_Niche")
        else:
            buf["thm_u3_stage_orphan"][i] = 1.0
        if f_hits:
            buf["thm_u2_best_maxb5d"][i] = float(max((max((dyn["fine_maxb"][t][f] for t in range(max(0, ti - 4), ti + 1)), default=0) for f in f_hits), default=0))

        buf["thm_cs_same_theme_promo2"][i] = float(any(dyn["theme_promo2"][ti].get(f, 0) > 0 for f in fn_list))
        buf["thm_cs_same_theme_20cm_zt"][i] = float(any(dyn["theme_20cm"][ti].get(f, 0) > 0 for f in fn_list))
        buf["thm_cs_same_theme_hd_brk"][i] = float(any(dyn["theme_hd_brk"][ti].get(f, 0) > 0 for f in fn_list))
        buf["thm_cs_mkt_max_board"][i] = float(hub["mkt_max_streak"][ti])
        buf["thm_cs_mkt_zt_cnt"][i] = float(hub["mkt_zt_tot"][ti])
        buf["thm_cs_mkt_promo_1to2"][i] = float(dyn["promo_1to2"][ti])
        buf["thm_cs_mkt_promo_2to3"][i] = float(dyn["promo_2to3"][ti])
        buf["thm_cs_high_brk_cnt"][i] = float(dyn["hd_brk_cnt"][ti])
        buf["thm_cs_high_nuke_cnt"][i] = float(dyn["hd_nuke_cnt"][ti])
        buf["thm_cs_20cm_zt_cnt"][i] = float(hub["zt_20_cnt"][ti])
        buf["thm_cs_in_fangong_5d"][i] = float(any(1 <= (ti - t0i) <= 5 for t0i in t0_tape_tis))

        # --- M2 SW2 & SUB_THEME Heat (strictly EOD _t1 news + T price vs T+1 T-close news) ---
        s2_id = int(sw2[ti, j])
        sw2_nm = str(sw2_names[s2_id]) if (0 <= s2_id < K2 and s2_id != unk2) else ""
        r5_sw2 = float(hub["sw2_r5"][ti, s2_id]) if sw2_nm else 0.0
        r5_rk_sw2 = float(hs["sw2_r5_rk"][ti, s2_id]) if (sw2_nm and np.isfinite(hs["sw2_r5_rk"][ti, s2_id])) else 0.5
        zt5_sw2 = float(hub["sw2_zt5"][ti, s2_id]) if sw2_nm else 0.0
        buf["thm_m2_sw2_ew_ret5"][i] = r5_sw2 if np.isfinite(r5_sw2) else 0.0
        buf["thm_m2_sw2_ret5_rk"][i] = r5_rk_sw2
        buf["thm_m2_sw2_zt5"][i] = zt5_sw2

        if sw2_nm:
            tup_s2 = _lookup_ffill(hs["sw2_lu"], sw2_nm, ti, dates)
            tup_prev = _lookup_ffill(hs["sw2_lu"], sw2_nm, ti - 1, dates) if ti > 0 else None
            if tup_s2 is not None:
                av_prev = float(tup_prev[0]) if tup_prev is not None else 0.0
                hz_eod = tup_s2[7] if np.isfinite(tup_s2[7]) else 0.0
                ir_eod = tup_s2[8] if np.isfinite(tup_s2[8]) else 0.0
                fx_eod = tup_s2[9] if np.isfinite(tup_s2[9]) else 0.0
                fr_eod = tup_s2[10] if np.isfinite(tup_s2[10]) else np.nan
                rt_eod = tup_s2[11] if np.isfinite(tup_s2[11]) else np.nan
                buf["thm_m2_sw2_flash_avail"][i] = av_prev
                buf["thm_m2_sw2_heat_z60"][i] = hz_eod
                buf["thm_m2_sw2_flash_rk5"][i] = fr_eod if np.isfinite(fr_eod) else 0.5
                buf["thm_m2_sw2_ir_z60"][i] = ir_eod
                buf["thm_m2_sw2_retail_rk"][i] = rt_eod if np.isfinite(rt_eod) else 0.5
                buf["thm_m2_sw2_flash_x_ir"][i] = fx_eod
                nmp_eod = (fr_eod - r5_rk_sw2) if np.isfinite(fr_eod) else 0.0
                buf["thm_m2_sw2_news_minus_px"][i] = nmp_eod
                d_fl = float((av_prev > 0.5) and (hz_eod >= 0.8) and (r5_sw2 <= 0.01))
                d_ir = float((ir_eod >= 1.2) and (r5_sw2 <= 0.01))
                buf["thm_m2_dead_narrative_sw2"][i] = d_fl
                buf["thm_m2_dead_ir_sw2"][i] = d_ir
                buf["thm_m2_dead_any_sw2"][i] = max(d_fl, d_ir)
                buf["thm_m2_spring_sw2"][i] = float((av_prev > 0.5) and np.isfinite(fr_eod) and (nmp_eod >= 0.30))

                if has_t1:
                    av_t = float(tup_s2[0])
                    hz_t1o = tup_s2[2] if np.isfinite(tup_s2[2]) else 0.0
                    fr_t1o = tup_s2[1] if np.isfinite(tup_s2[1]) else np.nan
                    ir_t1o = tup_s2[4] if np.isfinite(tup_s2[4]) else 0.0
                    buf["t1o_m2_sw2_heat_z60"][i] = hz_t1o
                    buf["t1o_m2_sw2_flash_rk5"][i] = fr_t1o if np.isfinite(fr_t1o) else 0.5
                    buf["t1o_m2_sw2_ir_z60"][i] = ir_t1o
                    nmp_t = (fr_t1o - r5_rk_sw2) if np.isfinite(fr_t1o) else 0.0
                    buf["t1o_m2_sw2_news_minus_px"][i] = nmp_t
                    d_fl_t = float((av_t > 0.5) and (hz_t1o >= 0.8) and (r5_sw2 <= 0.01))
                    d_ir_t = float((ir_t1o >= 1.2) and (r5_sw2 <= 0.01))
                    buf["t1o_m2_dead_any_sw2"][i] = max(d_fl_t, d_ir_t)
                    buf["t1o_m2_spring_sw2"][i] = float((av_t > 0.5) and np.isfinite(fr_t1o) and (nmp_t >= 0.30))

        # SUB_THEME Heat (EOD _t1)
        dts_sb, sbs_j = hs["sub_members_by_j"][j]
        sub_ids_j = [sbs_j[idx_sb] for idx_sb in range(len(dts_sb)) if dts_sb[idx_sb] <= t0_dt]
        sb_hz, sb_ir, best_sb = np.nan, np.nan, None
        best_fr_sb = -1.0
        for sid in sorted(sub_ids_j):
            tsb = _lookup_ffill(hs["sub_lu"], sid, ti, dates)
            if tsb is not None:
                if np.isfinite(tsb[6]) and tsb[6] > best_fr_sb:
                    best_fr_sb, best_sb = tsb[6], sid
                elif best_sb is None:
                    best_sb = sid
                if np.isfinite(tsb[4]):
                    sb_hz = max(sb_hz, tsb[4]) if np.isfinite(sb_hz) else tsb[4]
                if np.isfinite(tsb[5]):
                    sb_ir = max(sb_ir, tsb[5]) if np.isfinite(sb_ir) else tsb[5]
        if best_sb is not None:
            ki_sb = hs["sid2k"][best_sb]
            sr5 = float(hs["sub_ew_ret5"][ti, ki_sb])
            buf["thm_m2_sub_heat_z60"][i] = sb_hz if np.isfinite(sb_hz) else 0.0
            buf["thm_m2_sub_ir_z60"][i] = sb_ir if np.isfinite(sb_ir) else 0.0
            buf["thm_m2_sub_ew_ret5"][i] = sr5 if np.isfinite(sr5) else 0.0
            if np.isfinite(sr5) and sr5 <= 0.01:
                if (np.isfinite(sb_hz) and sb_hz >= 0.8) or (np.isfinite(sb_ir) and sb_ir >= 1.2):
                    buf["thm_m2_dead_narrative_sub"][i] = 1.0

        # --- T0 M4 + Same-day T 09:25 Morning Auction (strictly <= T 09:25) ---
        c_star = best_c_1d if best_c_1d is not None else best_c_3d
        buf["thm_t0_mkt_yizi"][i] = float(is_open_zt[ti].sum())
        if c_star is not None:
            s_star = cd_list[ti].get(c_star)
            if s_star is not None:
                p_js = [pj for pj in s_star["zt_j"] if pj != j]
                buf["thm_t0_peer_cnt"][i] = float(len(p_js))
                self_yz = int(is_yizi_open[ti, j])
                buf["thm_t0_yizi_cnt"][i] = float(max(0, int(s_star["yizi_cnt"]) - self_yz))

                # T+1 09:25 M4 peer auction (STRICTLY t1o_!)
                if has_t1 and p_js:
                    ti1 = ti + 1
                    ops = [float(op_pct[ti1, pj]) for pj in p_js if np.isfinite(op_pct[ti1, pj])]
                    if ops:
                        o_avg = float(np.mean(ops))
                        buf["t1o_m4_peer_cnt"][i] = float(len(ops))
                        buf["t1o_m4_peer_open_avg"][i] = o_avg
                        buf["t1o_m4_peer_open_max"][i] = float(np.max(ops))
                        buf["t1o_m4_peer_yizi_cnt"][i] = float(sum(int(is_open_zt[ti1, pj]) for pj in p_js if hub["ht"][ti1, pj]))
                        buf["t1o_m4_peer_gt5_ratio"][i] = float(sum(1 for x in ops if x > 0.05) / len(ops))
                        buf["t1o_m4_peer_gt3_ratio"][i] = float(sum(1 for x in ops if x > 0.03) / len(ops))
                        buf["t1o_m4_peer_neg2_ratio"][i] = float(sum(1 for x in ops if x < -0.02) / len(ops))
                        buf["t1o_m4_peer_nuke"][i] = float(o_avg < -0.02)
                        buf["t1o_m4_peer_overheat_gt45"][i] = float(o_avg > 0.045)
                        if np.isfinite(op_pct[ti1, j]):
                            buf["t1o_m4_self_minus_peer_gap"][i] = float(op_pct[ti1, j]) - o_avg

        # All-tags union T+1 09:25 M4 peer auction + market yizi
        if has_t1:
            ti1 = ti + 1
            buf["t1o_m4_mkt_yizi"][i] = float(is_open_zt[ti1].sum())
            all_p = {pj for c in tags if c in cd_list[ti] for pj in cd_list[ti][c]["zt_j"] if pj != j}
            if all_p:
                ops_a = [float(op_pct[ti1, pj]) for pj in sorted(all_p) if np.isfinite(op_pct[ti1, pj])]
                if ops_a:
                    buf["t1o_m4_all_peer_open_avg"][i] = float(np.mean(ops_a))
                    buf["t1o_m4_all_peer_gt5_ratio"][i] = float(sum(1 for x in ops_a if x > 0.05) / len(ops_a))
                    buf["t1o_m4_all_peer_yizi_cnt"][i] = float(sum(int(is_open_zt[ti1, pj]) for pj in all_p if hub["ht"][ti1, pj]))

        # EOD-safe same-day morning auction temperature: T-1 active concept peers opening at T 09:25!
        if ti > 0:
            prev_tags, _ = _get_pit_concepts(c6, ti - 1, str(dates[ti - 1]), dyn)
            c_prev = None
            c_prev_zt = -1
            for c in sorted(prev_tags):
                sp = cd_list[ti - 1].get(c)
                if sp is not None and int(sp["zt_cnt"]) > c_prev_zt:
                    c_prev_zt, c_prev = int(sp["zt_cnt"]), c
            if c_prev is not None:
                sp_star = cd_list[ti - 1].get(c_prev)
                if sp_star is not None:
                    p_js_prev = [pj for pj in sp_star["zt_j"] if pj != j]
                    if p_js_prev:
                        ops_t0 = [float(op_pct[ti, pj]) for pj in p_js_prev if np.isfinite(op_pct[ti, pj])]
                        if ops_t0:
                            o0_avg = float(np.mean(ops_t0))
                            buf["thm_t0_auc_peer_open_avg"][i] = o0_avg
                            buf["thm_t0_auc_peer_yizi_cnt"][i] = float(sum(int(is_open_zt[ti, pj]) for pj in p_js_prev if hub["ht"][ti, pj]))
                            buf["thm_t0_auc_peer_nuke"][i] = float(o0_avg < -0.02)
                            buf["thm_t0_auc_peer_gt45"][i] = float(o0_avg > 0.045)

        # --- Module 4 US Sector Baskets & S4 1d/5d/20d (Dual Causal Timestamps!) ---
        us_sec = map_themes_to_us_sector(fn_list, co_list)
        s1_id = int(sw1[ti, j])
        sw2_cid = int(hub["us_s4_sw2_cid"][s2_id]) if (0 <= s2_id < K2 and s2_id != unk2) else -1
        sw1_cid = int(hub["us_s4_sw1_cid"][s1_id]) if (0 <= s1_id < len(sw1_names)) else -1
        s4_cid = sw2_cid if sw2_cid >= 0 else sw1_cid
        if us_sec or s4_cid >= 0:
            buf["thm_t0_us_has_sec"][i] = 1.0
            u1, u3, u20, s4_1, _, _ = query_us_as_of(us_ctx, us_sec, s4_cid, t0_dt)
            u_eff1 = u1 if np.isfinite(u1) else (s4_1 if np.isfinite(s4_1) else 0.0)
            buf["thm_t0_us_1d_ret"][i] = u_eff1
            buf["thm_t0_us_3d_ret"][i] = u3 if np.isfinite(u3) else 0.0
            buf["thm_t0_us_20d_ret"][i] = u20 if np.isfinite(u20) else 0.0
            buf["thm_t0_us_s4_1d"][i] = s4_1 if np.isfinite(s4_1) else 0.0
            buf["thm_t0_us_drop_lt3"][i] = float((np.isfinite(u1) and u1 < -0.03) or (np.isfinite(s4_1) and s4_1 < -0.03))
            if has_t1:
                v1, v3, v20, c1, c5, c20 = query_us_as_of(us_ctx, us_sec, s4_cid, t1_dt)
                v_eff1 = v1 if np.isfinite(v1) else (c1 if np.isfinite(c1) else 0.0)
                buf["t1o_us_1d_ret"][i] = v_eff1
                buf["t1o_us_3d_ret"][i] = v3 if np.isfinite(v3) else 0.0
                buf["t1o_us_20d_ret"][i] = v20 if np.isfinite(v20) else 0.0
                buf["t1o_us_s4_1d"][i] = c1 if np.isfinite(c1) else 0.0
                buf["t1o_us_s4_5d"][i] = c5 if np.isfinite(c5) else 0.0
                buf["t1o_us_s4_20d"][i] = c20 if np.isfinite(c20) else 0.0
                drop3 = float((np.isfinite(v1) and v1 < -0.03) or (np.isfinite(c1) and c1 < -0.03))
                buf["t1o_us_drop_lt3"][i] = drop3
                buf["t1o_us_strong_20d"][i] = float((np.isfinite(v20) and v20 >= 0.08) or (np.isfinite(c20) and c20 >= 0.08))
                if np.isfinite(op_pct[ti + 1, j]):
                    g1 = float(op_pct[ti + 1, j])
                    buf["t1o_us_drop_x_low_open"][i] = drop3 * float(g1 < -0.01)
                    buf["t1o_us_drop_x_high_open"][i] = drop3 * float(g1 > 0.015)

        # --- Short-Term Latest Effective Factors (strategy_astock.md) ---
        buf["thm_st_zt20_cnt_t"][i] = float(hub["zt_20_cnt"][ti])
        buf["thm_st_zt10_cnt_t"][i] = float(hub["mkt_zt_tot"][ti] - hub["zt_20_cnt"][ti])
        buf["thm_st_zb20_rate_t"][i] = float(hub["zb20_rate"][ti])
        buf["thm_st_weekday_fri"][i] = float(wd_arr[i] == 4)
        buf["thm_st_yest_zt20_prem"][i] = float(hub["yest_zt20_open_prem"][ti])
        lo20 = max(0, ti - 19)
        hi20 = float(np.nanmax(ah_u[lo20 : ti + 1, j]))
        lo20v = float(np.nanmin(al_u[lo20 : ti + 1, j]))
        if np.isfinite(hi20) and np.isfinite(lo20v) and lo20v > 0:
            buf["thm_st_box20_amp"][i] = (hi20 - lo20v) / lo20v
        for u in range(ti, max(-1, ti - 10), -1):
            rec = zt_tape_map.get((u, j))
            if rec is not None:
                smin = float(rec[0]) if np.isfinite(rec[0]) else 900.0
                buf["thm_st_seal_early575"][i] = float(smin <= 575.0)
                buf["thm_st_seal_1030"][i] = float(smin <= 630.0)
                sa_yi = float(rec[2]) / 1e8
                amt_t_yi = max(float(hub["amt"][ti, j]) / 1e8, 0.1)
                fmv_t_yi = max(float(hub["float_mv"][ti, j]), 1.0)
                buf["thm_st_seal_amt_ratio"][i] = sa_yi / amt_t_yi
                buf["thm_st_seal_fmv_ratio"][i] = sa_yi / fmv_t_yi
                break

    for nm, arr in buf.items():
        dim = "Thm_T1O_Auction_US" if nm.startswith("t1o_") else ("Thm_M1_Pioneer" if nm.startswith("thm_m1_") else ("Thm_M1X_Cross" if nm.startswith(("thm_m1x_", "thm_cs_")) else ("Thm_M2_DeadNarr" if nm.startswith("thm_m2_") else ("Thm_M3_Lifecycle" if nm.startswith(("thm_m3_", "thm_u")) else "Thm_ShortTerm_Micro"))))
        reg(nm, arr, dim, nm, t1o=int(nm.startswith("t1o_")))

    if include_flash_dedup:
        fn_dict = compute_flash_features_dual_ts(
            names_clean, primary_themes_fn, t0_dates_list, t1_dates_list,
            dates, d2i, thm_ctx["flash_avail"], thm_ctx["end_cutoff"],
        )
        for nm, arr in fn_dict.items():
            reg(nm, arr, "Thm_Flash_Dedup_7d", nm, t1o=int(nm.startswith("t1o_")))

    feat_df = pd.DataFrame(cols, index=out.index)
    overlap = [c for c in feat_df.columns if c in out.columns]
    if overlap:
        out = out.drop(columns=overlap)
    res_df = pd.concat([out, feat_df], axis=1)
    cat_df = pd.DataFrame([
        {"factor": f, "dimension": d, "description": desc, "t1o_only": t1o}
        for f, d, desc, t1o in meta_rows
    ])
    return res_df, cat_df
