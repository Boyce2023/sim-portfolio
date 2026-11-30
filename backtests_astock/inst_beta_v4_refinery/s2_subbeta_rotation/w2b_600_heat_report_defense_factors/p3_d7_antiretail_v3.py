#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
p3_d7_antiretail_v3.py
Domain 7 (`B7_AntiRetail_V3_Overlay`, 70 factors):
  - 7A (28, 2021+): Xueqiu >=150yi ZT surge vetos, 5v60/20v120 blowoffs, Guba mania-vs-panic title NLP
                    (strictly `created_time_str`/`pub_time <= T 15:00`, NEVER `d1_date`, ranked in `guba_180d>0`),
                    read/comment surges & inst-lead-minus-retail divergence
  - 7B (24, 10y_full): National Team Policy V3 (`policy_bottom_daily_pit_2016_2026.parquet`: `v3_score_eod`,
                       `s2_four_gate_on`, `etf510300_amt_spike`, `nt_consec_buy_days_calc`, `etf22_wflow_5d`,
                       `days_since_hard_rescue`, `me_eod_is_hard_rescue_5d`, `p2_upgrade_5d/20d`) resonance overlays
  - 7C (18, 2021+): Anti-Retail Washout x Policy V3 Bottom x Institutional Inflection Master Overlays
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import gc
import re
import time

import numpy as np
import pandas as pd

from s2_w2b_common import (
    DATA_DIR,
    S1_W1_DIR,
    DiskArrayStore,
    FactorCollector,
    check_mem,
    cs_rank_pct,
    lag_mat,
    map_pub_dt_to_idx,
    rolling_sum,
    sqlite_ro,
)


def build_domain7_antiretail_v3(ctx: dict, collector: FactorCollector, ds: DiskArrayStore) -> None:
    t0 = time.time()
    print("[S2-W2B-P3] Building Domain 7 (B7_AntiRetail_V3_Overlay, 70 factors)...", flush=True)

    M = int(ds.get("M"))
    ge21_pos = ds["ge21_pos"]
    idx_21_req = ds["idx_21_req"]
    dates_req = ds["dates_req"]
    trad_e = ds["trad_e"].copy()
    ht_e = ds["ht_e"].copy()
    listed_e = ds["listed_e"].copy()
    sw1_e = ds["sw1_e"].copy()
    sw2_e = ds["sw2_e"].copy()
    vocab = ds.get("vocab")
    ds._lru.clear()

    dates_ev = ctx["dates_ev"]
    i21_ev, T_ev, N = ctx["i21_ev"], ctx["T_ev"], ctx["N"]
    T_21 = T_ev - i21_ev
    M21 = len(ge21_pos)
    cutoff = ctx["cutoff"]
    c6_j = ctx["c6_to_j"]

    sw1_names, sw2_names = vocab["sw1"], vocab["sw2"]
    sw1_to_id = {nm: i for i, nm in enumerate(sw1_names)}
    sw2_to_id = {nm: i for i, nm in enumerate(sw2_names)}
    K2 = len(sw2_names)
    tmt_ids = [sw1_to_id[x] for x in ("电子", "通信", "计算机", "传媒") if x in sw1_to_id]
    is_tmt = np.isin(sw1_e, tmt_ids).astype(np.float32)

    def _d(k: str) -> np.ndarray:
        return ds[k]

    def _emit(nm: str, mat: np.ndarray, desc: str = "", era: str = "10y_full", gr: str = "continuous") -> None:
        out = np.where(ht_e, mat, np.nan).astype(np.float32)
        if era == "2021_plus_only":
            pre = np.ones(M, dtype=bool)
            pre[ge21_pos] = False
            if pre.any():
                out[pre] = np.nan
        collector.add(nm, "B7_AntiRetail_V3_Overlay", out, desc, gr, era)

    def _emit21(nm: str, mat21: np.ndarray | None, desc: str = "", gr: str = "continuous") -> None:
        full = np.full((M, N), np.nan, dtype=np.float32)
        if M21 > 0 and mat21 is not None:
            full[ge21_pos] = mat21
        _emit(nm, full, desc, "2021_plus_only", gr)

    # Stock-level 10y_full anchors
    rk_dd60 = _d("rk_dd60")
    rk_r20 = _d("rk_r20")
    rk_spk5 = _d("rk_spk5")
    in_sw2_r20 = np.nan_to_num(_d("in_sw2_r20"), nan=0.5)
    prev_ldr = _d("prev_ldr")
    r20_e = _d("r20_e")
    fmv_e = _d("fmv_e")
    is_20_e = _d("is_20_e")
    is_zt_e = _d("is_zt_e")
    turn_e = _d("turn_e")
    ts_rd = _d("ts_rd_to_rev")
    fh_cnt = _d("fh_cnt")
    mg_ratio5_e = _d("mg_ratio5_e")
    ds._lru.clear()

    rk_rd = np.nan_to_num(cs_rank_pct(ts_rd, trad_e), nan=0.4)
    rk_fh = np.nan_to_num(cs_rank_pct(np.log1p(np.nan_to_num(fh_cnt, 0.0)), trad_e), nan=0.4)
    rk_mg5 = np.nan_to_num(cs_rank_pct(mg_ratio5_e, trad_e), nan=0.5)

    # =========================================================================
    # Load National Team Policy V3 Daily Panel (`10y_full`, joined on `'date'`)
    # =========================================================================
    pb_cols = [
        "date", "v3_score_eod", "v3_eod_max_5d", "v3_eod_max_10d", "v3_eod_jump_1d",
        "etf510300_amt_spike", "etf22_amt_spike", "etf22_wflow_5d", "etf_300_minus_1000_flow_yi",
        "nt_consec_buy_days_calc", "four_gate_cnt", "s2_four_gate_on",
        "days_since_hard_rescue", "me_eod_is_hard_rescue_5d", "me_eod_is_strong_rescue_5d",
        "p2_upgrade_5d", "p2_upgrade_20d", "fn_eod_policy_pulse_z20", "fn_eod_tech_pol_z20",
    ]
    pb = pd.read_parquet(S1_W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet", columns=pb_cols)
    pb["ds"] = pb["date"].astype(str).str.slice(0, 10)
    pb = pb[pb["ds"] <= cutoff].copy()
    pm = pd.DataFrame({"ds": dates_req}).merge(pb.drop(columns=["date"]), on="ds", how="left")
    del pb

    v3_eod = pm["v3_score_eod"].fillna(0.0).to_numpy(np.float32)[:, None]
    v3_m5 = pm["v3_eod_max_5d"].fillna(0.0).to_numpy(np.float32)[:, None]
    v3_m10 = pm["v3_eod_max_10d"].fillna(0.0).to_numpy(np.float32)[:, None]
    v3_jmp = pm["v3_eod_jump_1d"].fillna(0.0).to_numpy(np.float32)[:, None]
    s2_fg = (pm["s2_four_gate_on"].fillna(0.0).to_numpy(np.float32) > 0.5).astype(np.float32)[:, None]
    fg_cnt = pm["four_gate_cnt"].fillna(0.0).to_numpy(np.float32)[:, None]
    e300_spk = pm["etf510300_amt_spike"].fillna(1.0).to_numpy(np.float32)[:, None]
    e22_spk = pm["etf22_amt_spike"].fillna(1.0).to_numpy(np.float32)[:, None]
    e22_wf5 = pm["etf22_wflow_5d"].fillna(0.0).to_numpy(np.float32)[:, None]
    e300_m1000 = pm["etf_300_minus_1000_flow_yi"].fillna(0.0).to_numpy(np.float32)[:, None]
    nt_days = pm["nt_consec_buy_days_calc"].fillna(0.0).to_numpy(np.float32)[:, None]
    d_hard = pm["days_since_hard_rescue"].fillna(999.0).to_numpy(np.float32)[:, None]
    hr_5d = (pm["me_eod_is_hard_rescue_5d"].fillna(0.0).to_numpy(np.float32) > 0.5).astype(np.float32)[:, None]
    sr_5d = (pm["me_eod_is_strong_rescue_5d"].fillna(0.0).to_numpy(np.float32) > 0.5).astype(np.float32)[:, None]
    p2_u5 = pm["p2_upgrade_5d"].fillna(0.0).to_numpy(np.float32)[:, None]
    p2_u20 = pm["p2_upgrade_20d"].fillna(0.0).to_numpy(np.float32)[:, None]
    del pm

    # Pre-built V3 quality & turnaround sleeves (`10y_full`)
    v3_on = (v3_m10 >= 55.0).astype(np.float32)
    v3_sc_n = np.clip(v3_eod / 80.0, 0.2, 1.5).astype(np.float32)
    mid_liq = ((fmv_e >= 30.0) & (fmv_e <= 250.0)).astype(np.float32)
    os_qual = (0.35 * rk_dd60 + 0.25 * rk_rd + 0.20 * rk_spk5 + 0.20 * prev_ldr).astype(np.float32)
    os_20cm = (0.35 * rk_dd60 + 0.25 * is_20_e * rk_rd + 0.20 * is_tmt + 0.20 * rk_spk5).astype(np.float32)
    clean_base = (0.40 * in_sw2_r20 + 0.35 * prev_ldr + 0.25 * rk_spk5).astype(np.float32)

    # =========================================================================
    # 7B (24 factors, `10y_full`): Policy V3 Bottom Resonance Overlay
    # =========================================================================
    _emit("b7_v3_score_x_dd60_rd", v3_sc_n * (0.5 * rk_dd60 + 0.5 * rk_rd), "V3 score intensity x oversold R&D quality")
    _emit("b7_v3_max10_x_os_qual", (0.2 + 0.8 * (v3_m10 >= 55.0).astype(np.float32)) * os_qual, "V3 10d>=55 gate x oversold quality turnaround")
    _emit("b7_v3_fourgate_x_20cm_tmt", (0.2 + 0.8 * s2_fg) * os_20cm, "V3 S2 four-gate x 20cm TMT R&D rebound")
    _emit("b7_v3_fourgate_cnt_x_dd60", (0.25 + 0.25 * fg_cnt) * os_qual, "V3 four-gate count [0..4] x oversold quality")
    _emit("b7_v3_hard_rescue20_x_rebound", (0.2 + 0.8 * (d_hard <= 20.0).astype(np.float32)) * os_20cm, "Hard rescue <=20d window x 20cm tech rebound")
    _emit("b7_v3_hard_rescue45_x_in_sw2", (0.2 + 0.8 * (d_hard <= 45.0).astype(np.float32)) * clean_base, "Post-hard-rescue <=45d Wave-2 mainline follow-through")
    _emit("b7_v3_etf300_spike_x_mid", (0.3 + np.clip(e300_spk - 1.0, 0.0, 2.0)) * (0.4 + 0.6 * mid_liq) * os_qual, "ETF 510300 spike x 30-250yi quality oversold")
    _emit("b7_v3_etf22_wflow5_x_dd60", (0.3 + np.clip(e22_wf5 / 50.0, 0.0, 1.5)) * os_qual, "22-ETF 5d weighted net flow x oversold quality")
    _emit("b7_v3_nt_consec_days_x_tmt", (0.2 + np.clip(nt_days / 5.0, 0.0, 1.5)) * (0.3 + 0.7 * is_tmt) * rk_dd60, "National Team consec buy days x oversold TMT")
    _emit("b7_v3_jump1d_x_spk5_turn", (0.2 + np.clip(v3_jmp / 25.0, 0.0, 1.2)) * rk_spk5 * rk_dd60, "V3 single-day jump x volume breakout turnaround")
    _emit("b7_v3_strong_rescue5_x_os", (0.2 + 0.8 * sr_5d) * os_qual, "5d strong policy rescue x oversold quality")
    _emit("b7_v3_hard_rescue5_x_20cm", (0.2 + 0.8 * hr_5d) * (0.4 + 0.6 * is_20_e) * os_qual, "5d hard rescue x 20cm elasticity rebound")
    _emit("b7_v3_p2_upgrade20_x_ldr", (0.2 + 0.8 * (p2_u20 > 0.0).astype(np.float32)) * clean_base, "Policy P2 upgrade 20d x mainline diffusion")
    _emit("b7_v3_p2_upgrade5_x_spk5", (0.2 + 0.8 * (p2_u5 > 0.0).astype(np.float32)) * rk_spk5 * rk_rd, "Policy P2 5d fast upgrade x volume+R&D")
    _emit("b7_v3_anti_micro_lt30_bottom", -(v3_on * (fmv_e < 30.0).astype(np.float32)) + 0.1 * os_qual, "Guard: avoid <30yi microcaps when V3 stabilizes large/mid")
    _emit("b7_v3_etf22_amt_spike_x_fh", (0.3 + np.clip(e22_spk - 1.0, 0.0, 2.0)) * (0.5 * rk_fh + 0.5 * rk_dd60), "ETF22 spike x institutional fund-held oversold")
    _emit("b7_v3_300_vs_1000_flow_spread", (0.5 + np.clip(e300_m1000 / 80.0, -0.4, 1.0)) * (0.5 * prev_ldr + 0.5 * rk_dd60), "ETF 300 minus 1000 rescue flow tilt x quality leaders")
    _emit("b7_v3_mid_sweep_30_150_x_v3", (0.2 + v3_on) * ((fmv_e >= 30.0) & (fmv_e <= 150.0)).astype(np.float32) * os_qual + 0.05 * os_qual, "V3 bottom x 30-150yi S2 mid-cap quality")
    _emit("b7_v3_margin_x_v3_turn", (0.2 + v3_on) * rk_mg5 * rk_dd60 + 0.1 * rk_mg5, "V3 bottom x 5d margin net buy turnaround")
    _emit("b7_v3_non_zt_bottom_entry", (0.2 + v3_on) * (~is_zt_e).astype(np.float32) * os_qual, "V3 bottom non-limit-up liquid pullback entry")
    _emit("b7_v3_decay_60d_window_x_rd", (0.2 + np.exp(-np.minimum(d_hard, 120.0) / 30.0)) * (0.5 * rk_rd + 0.5 * in_sw2_r20), "Smooth 30d exponential decay since hard rescue x R&D+SW2")
    _emit("b7_v3_anti_late_chase_no_v3", -((d_hard > 90.0) & (r20_e >= 0.25)).astype(np.float32) + 0.1 * os_qual, "Late-cycle post-90d extended +25% chase penalty")
    _emit("b7_v3_eod_max5_x_in_sw2", (0.2 + 0.8 * (v3_m5 >= 60.0).astype(np.float32)) * (0.5 * in_sw2_r20 + 0.5 * rk_dd60), "V3 5d>=60 ignition x SW2 leadership + dd60")
    _emit("b7_v3_master_policy_rotator", (0.4 * (0.3 + v3_sc_n) * os_qual + 0.4 * clean_base + 0.2 * (0.3 + s2_fg) * os_20cm).astype(np.float32), "Master 10y Policy V3 bottom-to-mainline rotator")

    # =========================================================================
    # 7A (28) & 7C (18): Anti-Retail Xueqiu/Guba NLP + V3 Master (`2021_plus_only`)
    # =========================================================================
    if M21 == 0:
        f21_names = [f"b7_ar_{i:02d}" for i in range(1, 29)] + [f"b7_ov_{i:02d}" for i in range(1, 19)]
        for nm in f21_names:
            _emit21(nm, None, "pre-2021 NaN")
    else:
        pad_s0 = max(0, i21_ev - 200); off21 = i21_ev - pad_s0; T_pad = T_ev - pad_s0
        d_min = str(dates_ev[pad_s0])
        trad_21 = trad_e[ge21_pos]; listed_21 = listed_e[ge21_pos]
        fmv_21 = fmv_e[ge21_pos]; r20_21 = r20_e[ge21_pos]; is_zt_21 = is_zt_e[ge21_pos]
        turn_21 = turn_e[ge21_pos]; rk_dd60_21 = rk_dd60[ge21_pos]; rk_spk5_21 = rk_spk5[ge21_pos]
        rk_rd_21 = rk_rd[ge21_pos]; rk_mg5_21 = rk_mg5[ge21_pos]; rk_fh_21 = rk_fh[ge21_pos]
        os_qual_21 = os_qual[ge21_pos]; v3_on_21 = v3_on[ge21_pos]; d_hard_21 = d_hard[ge21_pos]

        xq_cnt = np.zeros((T_pad, N), dtype=np.float32); xq_eng = np.zeros((T_pad, N), dtype=np.float32)
        gb_cnt = np.zeros((T_pad, N), dtype=np.float32); gb_read = np.zeros((T_pad, N), dtype=np.float32)
        gb_com = np.zeros((T_pad, N), dtype=np.float32)
        gb_mania = np.zeros((T_pad, N), dtype=np.float32); gb_panic = np.zeros((T_pad, N), dtype=np.float32)

        rx_mania = re.compile(r"(暴涨|翻倍|十倍|龙头|妖股|买爆|梭哈|起飞|满仓|连板|起爆|发财|主升浪|涨停)")
        rx_panic = re.compile(r"(跌停|崩了|割肉|退市|垃圾|骗子|套牢|清仓|绝望|暴跌|大面|完蛋|腰斩|核按钮)")

        conn = sqlite_ro(DATA_DIR / "xueqiu_guba_5y_pit.db")
        conn.execute("PRAGMA cache_size = -16384")
        # Strictly created_time_str <= T 15:00, NEVER d1_date!
        cur_x = conn.execute(
            "SELECT symbol, created_time_str, reply_count, retweet_count, fav_count FROM xueqiu_posts "
            "WHERE substr(created_time_str,1,10) >= ? AND substr(created_time_str,1,10) <= ?",
            (d_min, cutoff),
        )
        xb = cur_x.fetchmany(15000)
        while xb:
            eod = map_pub_dt_to_idx(np.array([r[1] or "" for r in xb], dtype=object), dates_ev, "15:00:00") - pad_s0
            for i, (sym, _, rp, rt, fv) in enumerate(xb):
                ei = int(eod[i])
                if ei < 0 or ei >= T_pad: continue
                cj = c6_j.get(str(sym or "").strip().zfill(6))
                if cj is None: continue
                xq_cnt[ei, cj] += 1.0
                xq_eng[ei, cj] += float((rp or 0) + 2 * (rt or 0) + (fv or 0))
            xb = cur_x.fetchmany(15000)

        # Strictly pub_time <= T 15:00, NEVER d1_date!
        cur_g = conn.execute(
            "SELECT sec_code, pub_time, title, read_cnt, comment_cnt FROM guba_posts "
            "WHERE substr(pub_time,1,10) >= ? AND substr(pub_time,1,10) <= ?",
            (d_min, cutoff),
        )
        gb = cur_g.fetchmany(40000)
        while gb:
            eod = map_pub_dt_to_idx(np.array([r[1] or "" for r in gb], dtype=object), dates_ev, "15:00:00") - pad_s0
            c_arr = np.array([c6_j.get(str(r[0] or "").strip().zfill(6), -1) for r in gb], dtype=np.int32)
            for i, (_, _, ti, rd, cm) in enumerate(gb):
                ei = int(eod[i]); cj = int(c_arr[i])
                if ei < 0 or ei >= T_pad or cj < 0: continue
                gb_cnt[ei, cj] += 1.0
                gb_read[ei, cj] += max(0.0, float(rd or 0.0))
                gb_com[ei, cj] += max(0.0, float(cm or 0.0))
                s = str(ti or "")
                if s:
                    if rx_mania.search(s): gb_mania[ei, cj] += 1.0
                    if rx_panic.search(s): gb_panic[ei, cj] += 1.0
            gb = cur_g.fetchmany(40000)
        conn.close()

        sl = off21 + idx_21_req
        xq_1 = xq_cnt[sl].copy(); xq_5 = rolling_sum(xq_cnt, 5, min_p=1)[sl].copy()
        xq_20 = rolling_sum(xq_cnt, 20, min_p=1)[sl].copy()
        xq_60p = lag_mat(rolling_sum(xq_cnt, 60, min_p=1), 5)[sl].copy()
        xq_120p = lag_mat(rolling_sum(xq_cnt, 120, min_p=1), 20)[sl].copy()
        xq_eng5 = rolling_sum(xq_eng, 5, min_p=1)[sl].copy()
        del xq_cnt, xq_eng

        gb_180 = rolling_sum(gb_cnt, 180, min_p=1)[sl].copy()
        gb_5 = rolling_sum(gb_cnt, 5, min_p=1)[sl].copy()
        gb_20 = rolling_sum(gb_cnt, 20, min_p=1)[sl].copy()
        gb_60p = lag_mat(rolling_sum(gb_cnt, 60, min_p=1), 5)[sl].copy()
        rd_5 = rolling_sum(gb_read, 5, min_p=1)[sl].copy(); rd_60p = lag_mat(rolling_sum(gb_read, 60, min_p=1), 5)[sl].copy()
        cm_5 = rolling_sum(gb_com, 5, min_p=1)[sl].copy(); cm_60p = lag_mat(rolling_sum(gb_com, 60, min_p=1), 5)[sl].copy()
        mn_5 = rolling_sum(gb_mania, 5, min_p=1)[sl].copy(); mn_20 = rolling_sum(gb_mania, 20, min_p=1)[sl].copy()
        pn_5 = rolling_sum(gb_panic, 5, min_p=1)[sl].copy(); pn_20 = rolling_sum(gb_panic, 20, min_p=1)[sl].copy()
        del gb_cnt, gb_read, gb_com, gb_mania, gb_panic
        gc.collect()

        # Active coverage masks (strictly truncation-invariant over `listed_21`!)
        gb_mask = trad_21 & (gb_180 > 0.0) & (np.sum(listed_21 & (gb_180 > 0.0), axis=1, keepdims=True) >= 100) & (np.sum(np.where(listed_21, gb_20, 0.0), axis=1, keepdims=True) >= 50.0)
        xq_mask = trad_21 & (np.sum(listed_21 & (xq_20 > 0.0), axis=1, keepdims=True) >= 60) & (np.sum(np.where(listed_21, xq_20, 0.0), axis=1, keepdims=True) >= 30.0)

        rk_gb5 = cs_rank_pct(gb_5, gb_mask, min_n=20)
        rk_gb20 = cs_rank_pct(gb_20, gb_mask, min_n=20)
        rk_xq5 = cs_rank_pct(xq_5, xq_mask, min_n=20)
        rk_xq20 = cs_rank_pct(xq_20, xq_mask, min_n=20)

        xq_5v60 = np.where(xq_mask, (xq_5 + 0.2) / (xq_60p / 12.0 + 0.2), np.nan).astype(np.float32)
        xq_20v120 = np.where(xq_mask, (xq_20 + 0.5) / (xq_120p / 6.0 + 0.5), np.nan).astype(np.float32)
        gb_5v60 = np.where(gb_mask, (gb_5 + 0.5) / (gb_60p / 12.0 + 0.5), np.nan).astype(np.float32)
        rpp_s = np.where(gb_mask & (gb_5 >= 1.0) & (gb_60p >= 3.0), np.clip((rd_5 / np.maximum(gb_5, 1.0)) / np.maximum(rd_60p / np.maximum(gb_60p, 1.0), 1.0), 0.1, 15.0), np.nan).astype(np.float32)
        cpp_s = np.where(gb_mask & (gb_5 >= 1.0) & (gb_60p >= 3.0), np.clip((cm_5 / np.maximum(gb_5, 1.0)) / np.maximum(cm_60p / np.maximum(gb_60p, 1.0), 0.1), 0.1, 15.0), np.nan).astype(np.float32)

        mania_rat5 = np.where(gb_mask & (gb_5 >= 1.0), mn_5 / np.maximum(gb_5, 1.0), np.nan).astype(np.float32)
        panic_rat5 = np.where(gb_mask & (gb_5 >= 1.0), pn_5 / np.maximum(gb_5, 1.0), np.nan).astype(np.float32)
        mania_rat20 = np.where(gb_mask & (gb_20 >= 2.0), mn_20 / np.maximum(gb_20, 1.0), np.nan).astype(np.float32)
        panic_rat20 = np.where(gb_mask & (gb_20 >= 2.0), pn_20 / np.maximum(gb_20, 1.0), np.nan).astype(np.float32)
        net_panic_5 = (panic_rat5 - mania_rat5).astype(np.float32)
        net_panic_20 = (panic_rat20 - mania_rat20).astype(np.float32)
        rk_net_pan20 = np.nan_to_num(cs_rank_pct(net_panic_20, gb_mask, min_n=20), nan=0.5)

        # Load SW2 3-layer LMR for inst-vs-retail cross-source gap
        heat = pd.read_parquet(DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet", columns=["trade_date", "theme_layer", "theme_id", "inst_lead_minus_retail_lag_3layer", "retail_lag_z"])
        heat = heat[(heat["trade_date"] <= cutoff) & (heat["theme_layer"] == "SW2")].copy()
        d21_i = {str(d): i for i, d in enumerate(dates_ev[i21_ev:])}
        heat["di"] = heat["trade_date"].map(d21_i).fillna(-1).astype(np.int32)
        heat["ki"] = heat["theme_id"].map(sw2_to_id).fillna(-1).astype(np.int32)
        heat = heat[(heat["di"] >= 0) & (heat["ki"] >= 0)]
        s2_21 = np.where((sw2_e[ge21_pos] >= 0) & (sw2_e[ge21_pos] < K2), sw2_e[ge21_pos], K2)
        m_l3 = np.full((T_21, K2 + 1), np.nan, dtype=np.float32); m_l3[heat["di"], heat["ki"]] = heat["inst_lead_minus_retail_lag_3layer"].to_numpy(np.float32)
        m_rz = np.full((T_21, K2 + 1), np.nan, dtype=np.float32); m_rz[heat["di"], heat["ki"]] = heat["retail_lag_z"].to_numpy(np.float32)
        sw2_lmr3 = m_l3[idx_21_req[:, None], s2_21]; sw2_rlz = m_rz[idx_21_req[:, None], s2_21]
        del heat, m_l3, m_rz

        # 7A (28 Anti-Retail Xueqiu & Guba factors)
        _emit21("b7_ar_01", -((fmv_21 >= 150.0) & is_zt_21 & ((xq_1 >= 1.0) | (xq_5v60 >= 2.0))).astype(np.float32), ">=150yi ZT day Xueqiu surge veto", "binary")
        _emit21("b7_ar_02", -((fmv_21 >= 150.0) & (xq_5v60 >= 2.5)).astype(np.float32), ">=150yi Xueqiu 5v60 >=2.5x retail overheat veto", "binary")
        _emit21("b7_ar_03", -cs_rank_pct(xq_5v60, xq_mask, min_n=20), "Anti-Xueqiu 5v60 post surge rank (negative)")
        _emit21("b7_ar_04", -cs_rank_pct(xq_20v120, xq_mask, min_n=20), "Anti-Xueqiu 20v120 post crowding rank (negative)")
        _emit21("b7_ar_05", -rk_xq5, "Anti-Xueqiu 5d active buzz percentile (negative)")
        _emit21("b7_ar_06", -rk_xq20, "Anti-Xueqiu 20d active buzz percentile (negative)")
        _emit21("b7_ar_07", -cs_rank_pct(xq_eng5 / np.maximum(xq_5, 1.0), xq_mask, min_n=20), "Anti-Xueqiu engagement climax per post (negative)")
        _emit21("b7_ar_08", -(is_zt_21 & (xq_5v60 >= 2.0)).astype(np.float32), "ZT day x Xueqiu 5v60 >=2.0 blowout mine veto", "binary")
        _emit21("b7_ar_09", -rk_gb5, "Anti-Guba 5d active post percentile (within guba_180d>0)")
        _emit21("b7_ar_10", -rk_gb20, "Anti-Guba 20d active post percentile (within guba_180d>0)")
        _emit21("b7_ar_11", -cs_rank_pct(gb_5v60, gb_mask, min_n=20), "Anti-Guba 5v60 post surge rank (within guba_180d>0)")
        _emit21("b7_ar_12", -cs_rank_pct(mania_rat5, gb_mask, min_n=20), "Anti-Guba 5d mania-keyword title ratio")
        _emit21("b7_ar_13", -cs_rank_pct(mania_rat20, gb_mask, min_n=20), "Anti-Guba 20d mania-keyword title ratio")
        _emit21("b7_ar_14", cs_rank_pct(panic_rat5, gb_mask, min_n=20), "Contrarian Guba 5d panic-keyword title ratio")
        _emit21("b7_ar_15", cs_rank_pct(panic_rat20, gb_mask, min_n=20), "Contrarian Guba 20d panic-keyword title ratio")
        _emit21("b7_ar_16", cs_rank_pct(net_panic_5, gb_mask, min_n=20), "Guba 5d net panic minus mania title score")
        _emit21("b7_ar_17", rk_net_pan20, "Guba 20d net panic minus mania title score")
        _emit21("b7_ar_18", cs_rank_pct(rpp_s, gb_mask, min_n=20), "Guba read-per-post 5v60 quiet interest surge")
        _emit21("b7_ar_19", -cs_rank_pct(cpp_s, gb_mask, min_n=20), "Anti-Guba comment-per-post 5v60 argument climax")
        _emit21("b7_ar_20", np.nan_to_num(cs_rank_pct(rpp_s, gb_mask, min_n=20), 0.5) * (1.0 - np.nan_to_num(rk_gb5, 0.5)), "Silent reading surge while posting volume quiet")
        _emit21("b7_ar_21", -((r20_21 >= 0.25) & (np.nan_to_num(rk_gb5, 0.0) >= 0.85) & (np.nan_to_num(rk_xq5, 0.0) >= 0.80)).astype(np.float32), "Triple retail blowoff exit (+25% + Guba>=85% + XQ>=80%)", "binary")
        _emit21("b7_ar_22", -((turn_21 >= 15.0) & (np.nan_to_num(rk_gb5, 0.0) >= 0.85)).astype(np.float32), "High turnover >=15% + >=85% Guba mania distribution veto", "binary")
        _emit21("b7_ar_23", (np.nan_to_num(cs_rank_pct(sw2_lmr3, trad_21), 0.5) - np.nan_to_num(rk_gb5, 0.5)).astype(np.float32), "SW2 3L inst_lead rank minus stock Guba 5d rank")
        _emit21("b7_ar_24", (np.nan_to_num(cs_rank_pct(sw2_lmr3, trad_21), 0.5) - np.nan_to_num(rk_xq5, 0.5)).astype(np.float32), "SW2 3L inst_lead rank minus stock Xueqiu 5d rank")
        _emit21("b7_ar_25", -(np.nan_to_num(rk_gb20, 0.0) >= 0.85).astype(np.float32) * (0.3 + 0.7 * rk_r20[ge21_pos]), "Penalize high-momentum top-15% Guba retail darlings")
        _emit21("b7_ar_26", ((1.0 - np.nan_to_num(rk_gb20, 0.5)) * (0.5 * rk_dd60_21 + 0.5 * rk_rd_21)).astype(np.float32), "Retail neglect (low Guba) x oversold high-R&D accumulation")
        _emit21("b7_ar_27", ((1.0 - np.nan_to_num(rk_xq20, 0.5)) * (0.5 * rk_dd60_21 + 0.5 * rk_spk5_21)).astype(np.float32), "Quiet Xueqiu x oversold volume breakout")
        _emit21("b7_ar_28", -(np.nan_to_num(mania_rat5, 0.0) >= 0.25).astype(np.float32) * (r20_21 >= 0.15).astype(np.float32), "Mania title share >=25% + +15% 20d run top warning")

        # 7C (18 Combined Anti-Retail x Policy V3 x Institutional Inflection Overlays)
        quiet_ret = 1.0 - 0.5 * np.nan_to_num(rk_gb5, 0.5) - 0.5 * np.nan_to_num(rk_xq5, 0.5)
        rk_lmr3 = np.nan_to_num(cs_rank_pct(sw2_lmr3, trad_21), 0.5)
        pb_21 = pd.read_parquet(S1_W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet", columns=["date", "fn_eod_policy_pulse_z20", "fn_eod_tech_pol_z20"])
        pb_21["ds"] = pb_21["date"].astype(str).str.slice(0, 10)
        pm_21 = pd.DataFrame({"ds": dates_req[ge21_pos]}).merge(pb_21[pb_21["ds"] <= cutoff].drop(columns=["date"]), on="ds", how="left")
        pol_pz20 = pm_21["fn_eod_policy_pulse_z20"].fillna(0.0).to_numpy(np.float32)[:, None]
        tk_pz20 = pm_21["fn_eod_tech_pol_z20"].fillna(0.0).to_numpy(np.float32)[:, None]
        del pb_21, pm_21

        _emit21("b7_ov_01", ((0.2 + v3_on_21) * quiet_ret * os_qual_21).astype(np.float32), "V3 bottom x quiet retail (low Guba/XQ) x oversold quality")
        _emit21("b7_ov_02", ((0.2 + (d_hard_21 <= 30.0).astype(np.float32)) * rk_net_pan20 * os_qual_21).astype(np.float32), "Post-hard-rescue <=30d x Guba net panic washout x quality")
        _emit21("b7_ov_03", (np.clip(0.3 + tk_pz20 * 0.3, 0.1, 2.0) * (0.3 + 0.7 * is_tmt[ge21_pos]) * rk_dd60_21 * quiet_ret).astype(np.float32), "Tech policy pulse z20 x oversold TMT x quiet retail")
        _emit21("b7_ov_04", (np.clip(0.3 + pol_pz20 * 0.3, 0.1, 2.0) * os_qual_21 * quiet_ret).astype(np.float32), "Macro policy pulse z20 x quality oversold x low retail")
        _emit21("b7_ov_05", (quiet_ret * rk_lmr3 * rk_rd_21).astype(np.float32), "Low stock retail x high SW2 3L inst_lead x R&D")
        _emit21("b7_ov_06", (rk_net_pan20 * rk_mg5_21 * (0.3 + 0.7 * (fmv_21 >= 30.0).astype(np.float32))).astype(np.float32), "Guba panic washout x margin net buy x >=30yi liquidity")
        _emit21("b7_ov_07", ((0.2 + v3_on_21) * (rk_fh_21 * quiet_ret) * rk_dd60_21).astype(np.float32), "V3 bottom x fund-held oversight x washed-out retail x dd60")
        _emit21("b7_ov_08", (quiet_ret * rk_spk5_21 * (1.0 - 0.5 * (r20_21 >= 0.20).astype(np.float32))).astype(np.float32), "Quiet retail x 5d volume ignition before +20% extension")
        _emit21("b7_ov_09", -((v3_on_21 < 0.5) & (np.nan_to_num(sw2_rlz, 0.0) >= 1.5) & (np.nan_to_num(rk_gb5, 0.0) >= 0.85)).astype(np.float32), "Non-V3 macro + SW2 & stock retail double overheat veto", "binary")
        _emit21("b7_ov_10", (0.4 * quiet_ret + 0.3 * rk_net_pan20 + 0.3 * rk_lmr3).astype(np.float32), "Composite anti-retail washout + SW2 institutional lead")
        _emit21("b7_ov_11", ((0.2 + (d_hard_21 <= 20.0).astype(np.float32)) * (0.4 + 0.6 * is_20_e[ge21_pos]) * quiet_ret * rk_dd60_21).astype(np.float32), "Hard rescue <=20d x 20cm x quiet retail x dd60")
        _emit21("b7_ov_12", (np.nan_to_num(cs_rank_pct(rpp_s, gb_mask, min_n=20), 0.5) * (0.3 + v3_on_21) * rk_rd_21).astype(np.float32), "Guba silent read/post surge x V3 bottom x R&D")
        _emit21("b7_ov_13", -(is_zt_21 & (fmv_21 >= 150.0) & (np.nan_to_num(xq_5v60, 0.0) >= 1.5) & (np.nan_to_num(rk_gb5, 0.0) >= 0.80)).astype(np.float32), ">=150yi ZT + Xueqiu+Guba double climax veto", "binary")
        _emit21("b7_ov_14", (0.5 * in_sw2_r20[ge21_pos] + 0.5 * rk_dd60_21) * quiet_ret * (0.3 + 0.7 * (fmv_21 >= 30.0).astype(np.float32)), "Clean S2 momentum+dd60 x quiet retail >=30yi")
        _emit21("b7_ov_15", ((0.2 + s2_fg[ge21_pos]) * rk_net_pan20 * (0.5 * is_tmt[ge21_pos] * rk_dd60_21 + 0.5 * os_qual_21)).astype(np.float32), "V3 four-gate x Guba panic x TMT+quality oversold")
        _emit21("b7_ov_16", (quiet_ret * (1.0 - np.nan_to_num(mania_rat20, 0.0)) * prev_ldr[ge21_pos]).astype(np.float32), "Anti-mania clean prev_leader institutional anchor")
        _emit21("b7_ov_17", ((0.2 + (p2_u20[ge21_pos] > 0).astype(np.float32)) * quiet_ret * (0.5 * rk_spk5_21 + 0.5 * in_sw2_r20[ge21_pos])).astype(np.float32), "P2 policy upgrade x quiet retail x SW2 volume wave")
        _emit21("b7_ov_18", (0.35 * os_qual_21 * (0.3 + v3_on_21) + 0.35 * quiet_ret * rk_lmr3 + 0.30 * rk_net_pan20 * rk_spk5_21).astype(np.float32), "Master 2021+ Anti-Retail x Policy V3 x SW2 LMR blend")

    gc.collect()
    check_mem("W2B_P3_Domain7")
    print(f"[S2-W2B-P3 D7 DONE] {len(collector.registry)} factors in {time.time()-t0:.1f}s", flush=True)
