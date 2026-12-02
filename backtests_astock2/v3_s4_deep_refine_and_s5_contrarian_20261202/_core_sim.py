#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Core simulation & signal extraction engine for S4 refinement and S5 contrarian study."""
from __future__ import annotations

import gc, json, resource, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock2/v3_s4_deep_refine_and_s5_contrarian_20261202"

sys.path.insert(0, str(SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"))
sys.path.insert(0, str(SIM / "backtests_astock2/v3_single_slot_turnover_20261201"))
sys.path.insert(0, str(SIM / "backtests_astock2/v3_nostop_peak_window_20261201"))
sys.path.insert(0, str(SIM / "backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout"))

import run_s4_s5_rescue as r0
import _metrics as mt
import _p6_common as p6
import run_nostop_peak_study as ns


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _extend_env_tickers(env, NF: Path, sl: slice, dates: np.ndarray, tickers_all: np.ndarray, codes_all: np.ndarray,
                        bt_all: np.ndarray, t2j_all: dict, tk2m: dict, extra: list[str]) -> None:
    if not extra:
        return
    T = env.T
    old_M = env.M
    extra_j = np.array([t2j_all[tk] for tk in extra], dtype=np.int32)
    env.tickers = np.concatenate([env.tickers, np.array(extra, dtype=str)])
    env.codes = np.concatenate([env.codes, codes_all[extra_j]])
    env.M = old_M + len(extra)
    for m_i, tk in enumerate(extra, old_M):
        tk2m[tk] = m_i
    _m = lambda nm: np.load(NF / f"{nm}.npy", mmap_mode="r")[sl][:, extra_j]
    env.ht = np.hstack([env.ht, np.array(_m("has_trade"), dtype=bool)])
    env.buy_d = np.hstack([env.buy_d, np.array(_m("buyable_day"), dtype=bool)])
    env.gov = np.hstack([env.gov, np.array(_m("gov_block"), dtype=bool)])
    env.ao = np.hstack([env.ao, np.array(_m("adj_open"), dtype=np.float32)])
    env.ah = np.hstack([env.ah, np.array(_m("adj_high"), dtype=np.float32)])
    env.al = np.hstack([env.al, np.array(_m("adj_low"), dtype=np.float32)])
    env.pac = np.hstack([env.pac, np.array(_m("prev_adj_close"), dtype=np.float32)])
    env.r20 = np.hstack([env.r20, np.array(_m("r20"), dtype=np.float32)])
    ac_e = np.array(_m("adj_close"), dtype=np.float32)
    ac_ff = pd.DataFrame(np.where(env.ht[:, old_M:] & np.isfinite(ac_e) & (ac_e > 0), ac_e, np.nan).astype(np.float32)).ffill().to_numpy(np.float32)
    env.ac_ff = np.hstack([env.ac_ff, ac_ff])
    is_st_e = np.array(_m("is_st"), dtype=bool)
    bt_e = np.array(bt_all[extra_j], dtype=np.int32)
    lim_e = np.full((T, len(extra)), 0.10, dtype=np.float32)
    lim_e[:, (bt_e == 1) | (bt_e == 2)] = 0.20
    lim_e[:, bt_e == 3] = 0.30
    lim_e[is_st_e & (bt_e != 1) & (bt_e != 2)] = 0.05
    with np.errstate(divide="ignore", invalid="ignore"):
        op_e = np.where(env.ht[:, old_M:] & (env.pac[:, old_M:] > 0), env.ao[:, old_M:] / env.pac[:, old_M:] - 1.0, np.nan)
    one_e = env.ht[:, old_M:] & (np.abs(env.ah[:, old_M:] - env.al[:, old_M:]) <= np.maximum(env.ah[:, old_M:] * 1e-4, 1e-4)) & (op_e <= (-lim_e + 0.0025))
    env.sell_d = np.hstack([env.sell_d, env.ht[:, old_M:] & (~one_e) & (op_e > (-lim_e + 0.0025))])
    last_e = np.array([int(np.flatnonzero(env.ht[:, m])[-1]) if env.ht[:, m].any() else -1 for m in range(old_M, env.M)], dtype=np.int32)
    env.last_idx = np.concatenate([env.last_idx, last_e])
    del ac_e, ac_ff, is_st_e, bt_e, lim_e, op_e, one_e
    gc.collect()


def load_context(nf_dir: Path, bundle_dir: Path, cutoff_str: str | None = None) -> dict:
    r0.BUNDLE_DIR = bundle_dir
    env, sigs, gate_info = r0._build_sigs_from_nf(nf_dir, cutoff_str)
    dates, T = env.dates, env.T
    w1b = pd.read_parquet(r0.W1B_PARQ, columns=["date", "dmp_csi300_close", "dmp_csi1000_close"])
    w1b["d"] = w1b["date"].astype(str).str[:10]
    w1b = w1b.sort_values("d").drop_duplicates("d").set_index("d").reindex([str(d) for d in dates])
    env.c1000c = w1b["dmp_csi1000_close"].to_numpy(dtype=np.float64)
    c300_r20 = (w1b["dmp_csi300_close"] / w1b["dmp_csi300_close"].shift(20) - 1.0).fillna(0.0).to_numpy(np.float32)
    del w1b

    dates_all = np.load(nf_dir / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, str(dates[0]), side="left"))
    sl = slice(i0, i0 + T)
    tickers_all = np.load(nf_dir / "tickers.npy").astype(str)
    codes_all = np.load(nf_dir / "codes.npy").astype(str)
    bt_all = np.load(nf_dir / "board_type.npy").astype(np.int8)
    N_all = len(tickers_all)
    tk2m = {str(tk): m for m, tk in enumerate(env.tickers)}
    t2j_all = {str(tk): j for j, tk in enumerate(tickers_all)}
    non_bj_all = ~((bt_all == 2) | (bt_all == 3) | np.char.endswith(tickers_all, ".BJ")
                   | np.char.startswith(codes_all, "8") | np.char.startswith(codes_all, "4") | np.char.startswith(codes_all, "920"))
    is_20cm_all = np.array([str(t).startswith(("300", "301", "688", "689")) for t in tickers_all], dtype=bool)

    with open(r0.SW_VOCAB_P, encoding="utf-8") as f:
        sw_vocab = json.load(f)
    sw1_names, sw2_names = list(sw_vocab["sw1"]), list(sw_vocab["sw2"])
    K2, unk2 = len(sw2_names), int(sw_vocab["unk2"])
    s2i = {nm: idx for idx, nm in enumerate(sw2_names)}
    d2i = {str(d): i for i, d in enumerate(dates)}
    sw2_us_cid = np.array([r0.map_sw_to_us_chain("", nm2) for nm2 in sw2_names], dtype=np.int8)
    sw1_us_cid = np.array([r0.map_sw_to_us_chain(nm1, "") for nm1 in sw1_names], dtype=np.int8)
    sw2_is_res = np.array([nm in r0.CYCLE_RES_ONLY_SW2 for nm in sw2_names], dtype=bool)
    us_info, _ = r0.load_us_and_comm_aligned(dates, str(dates[-1]))

    ih = pd.read_parquet(r0.IR_HEAT_PARQ, columns=["trade_date", "theme_layer", "theme_name", "inst_lead_minus_retail_lag_3layer_t1"])
    ih["d"] = ih["trade_date"].astype(str).str[:10]
    ih = ih[(ih["theme_layer"] == "SW2") & (ih["d"] >= str(dates[0])) & (ih["d"] <= str(dates[-1]))]
    k2_inst3 = np.full((T, K2), np.nan, dtype=np.float32)
    for row in ih.itertuples(index=False):
        ti, ki = d2i.get(str(row.d), -1), s2i.get(str(row.theme_name), -1)
        if ti >= 0 and ki >= 0 and pd.notna(row.inst_lead_minus_retail_lag_3layer_t1):
            k2_inst3[ti, ki] = float(row.inst_lead_minus_retail_lag_3layer_t1)
    del ih

    c6_to_j = {str(c).zfill(6): j for j, c in enumerate(codes_all)}
    br = pd.read_parquet(r0.BROKER_PARQ, columns=["publish_date", "publish_datetime", "code", "org_name", "is_first_coverage"])
    br["d"] = br["publish_date"].astype(str).str[:10]
    br = br[(br["d"] >= "2020-10-01") & (br["d"] <= str(dates[-1])) & (br["org_name"].astype(str) != "头豹研究院")].copy()
    pdt = br["publish_datetime"].fillna("").astype(str).str.slice(11, 19)
    is_post = (pdt == "00:00:00") | (pdt == "") | (pdt >= "15:00:00")
    ei_l = np.searchsorted(dates, br["d"].to_numpy("<U10"), side="left")
    ei_r = np.searchsorted(dates, br["d"].to_numpy("<U10"), side="right")
    on_cal = (ei_l < T) & (dates[np.minimum(ei_l, T - 1)] == br["d"].to_numpy("<U10"))
    ai = np.where(on_cal & (~is_post.to_numpy()), ei_l, ei_r)
    cj = br["code"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6).map(c6_to_j).fillna(-1).to_numpy(np.int32)
    fc = br["is_first_coverage"].fillna(0).to_numpy(np.float32)
    ok_b = (ai >= 0) & (ai < T) & (cj >= 0) & (fc > 0)
    br_fc_1d = np.zeros((T, N_all), dtype=np.float32)
    np.add.at(br_fc_1d, (ai[ok_b], cj[ok_b]), 1.0)
    cs_b = np.cumsum(br_fc_1d, axis=0, dtype=np.float32)
    br_fc_30d = cs_b.copy()
    br_fc_30d[30:] = cs_b[30:] - cs_b[:-30]
    del br, br_fc_1d, cs_b
    def _mm(nm):
        return np.load(nf_dir / f"{nm}.npy", mmap_mode="r")

    zt_mm, ht_mm, amt_mm, ah_mm, r20_mm = _mm("zt_flag"), _mm("has_trade"), _mm("amount_yuan"), _mm("adj_high"), _mm("r20")
    ht = _mm("has_trade")[sl]; trad = _mm("tradable_T")[sl]; is_st = _mm("is_st")[sl]; gov = _mm("gov_block")[sl]
    dl = _mm("days_listed")[sl]; cr = _mm("close_raw")[sl]; a20 = _mm("amt20_yi")[sl]; amt_y = _mm("amount_yuan")[sl]
    fmv = _mm("float_mv_yi")[sl]; a20v60 = _mm("amt20v60")[sl]; amtr20 = _mm("amt_ratio20")[sl]
    r1 = _mm("r1")[sl]; r5 = _mm("r5")[sl]; r20 = _mm("r20")[sl]; r60 = _mm("r60")[sl]
    ac = _mm("adj_close")[sl]; ao = _mm("adj_open")[sl]; pac = _mm("prev_adj_close")[sl]
    m20 = _mm("ma20")[sl]; m60 = _mm("ma60")[sl]; m20s = _mm("ma20_slope5")[sl]
    dd60 = _mm("dd60")[sl]; p120 = _mm("pos120")[sl]; upsh1 = _mm("upsh_1d")[sl]
    sw1 = _mm("sw1")[sl]; sw2 = _mm("sw2")[sl]
    s2d20 = _mm("f_sw2_desoe_20d")[sl]; s2sh5 = _mm("f_sw2_amt_share_5d")[sl]; in2_20 = _mm("f_intra_sw2_r20")[sl]
    fh_cnt = _mm("fh_cnt")[sl]; pm_p4 = _mm("pm_prev4q_max")[sl]; pm_nf = _mm("f_pm_newface_anti_old")[sl]
    fh_sq = _mm("f_fh_sweet_qoq")[sl]; xq5 = _mm("xq_surge_5v60")[sl]; ip95 = _mm("ind_rep_p95")[sl]; br_acc = _mm("f_br_cov_accel")[sl]

    k2_r20 = np.full((T, K2), np.nan, dtype=np.float32)
    k2_r1 = np.zeros((T, K2), dtype=np.float64)
    for t in range(T):
        g2 = np.asarray(sw2[t], np.int32)
        ok_b = np.asarray(ht[t], bool) & np.asarray(trad[t], bool) & (~np.asarray(is_st[t], bool)) & non_bj_all
        for ki in np.flatnonzero(sw2_is_res):
            js = ok_b & (g2 == ki)
            if js.sum() >= 3:
                rv, r1v = r20[t, js], r1[t, js]
                if np.isfinite(rv).any(): k2_r20[t, ki] = float(np.nanmean(rv))
                if np.isfinite(r1v).any(): k2_r1[t, ki] = float(np.nanmean(r1v))
    k2_idx = np.cumprod(1.0 + np.clip(k2_r1, -0.15, 0.15), axis=0)
    k2_m20 = pd.DataFrame(k2_idx).rolling(20, min_periods=10).mean().to_numpy()
    k2_m60 = pd.DataFrame(k2_idx).rolling(60, min_periods=25).mean().to_numpy()

    v3_cand_ts_m: dict[int, set[int]] = {}
    for st_k in ("S1", "S2", "S3"):
        for ts_i, lst in sigs[st_k].items():
            for c in lst:
                v3_cand_ts_m.setdefault(ts_i, set()).add(c["m"])

    pit_names = p6.load_pit_names()
    res_sw2_str_cnt = np.zeros(T, dtype=np.int32)
    s5b_e5b_cnt = np.zeros(T, dtype=np.int32)
    s5a_w2_cnt = np.zeros(T, dtype=np.int32)
    s5a_med_cnt = np.zeros(T, dtype=np.int32)
    s5a_sb_cnt = np.zeros(T, dtype=np.int32)
    v3_tags: dict[tuple[int, int], dict] = {}
    s4_v2_raw: list[dict] = []
    e4_rows: list[dict] = []
    new_s4_tickers: set[str] = set()

    for t in range(T - 1):
        g_t = i0 + t
        zt_5d = np.sum(zt_mm[g_t - 4 : g_t + 1], axis=0, dtype=np.float32) if g_t >= 4 else np.zeros(N_all, dtype=np.float32)
        elig = np.asarray(ht[t], bool) & np.asarray(trad[t], bool) & (~np.asarray(is_st[t], bool)) & (~np.asarray(gov[t], bool)) & non_bj_all & (dl[t] >= 120) & (cr[t] >= 1.2) & (a20[t] >= 2.5) & (zt_5d <= 2)
        elig60 = np.asarray(ht[t], bool) & np.asarray(trad[t], bool) & (~np.asarray(is_st[t], bool)) & (~np.asarray(gov[t], bool)) & non_bj_all & (dl[t] >= 60) & (cr[t] >= 1.2) & (a20[t] >= 2.0) & (zt_5d <= 2)
        s1_t, s2_t = np.asarray(sw1[t], np.int32), np.asarray(sw2[t], np.int32)
        ok2 = (s2_t >= 0) & (s2_t < K2) & (s2_t != unk2)

        if (not env.g1c[t]) and elig.any():
            cid_t = np.where(ok2 & (sw2_us_cid[np.clip(s2_t, 0, K2 - 1)] >= 0), sw2_us_cid[np.clip(s2_t, 0, K2 - 1)],
                             np.where((s1_t >= 0) & (s1_t < len(sw1_names)), sw1_us_cid[np.clip(s1_t, 0, len(sw1_names) - 1)], -1))
            has_us = cid_t >= 0
            us_r20 = np.where(has_us, us_info["r20"][t, np.clip(cid_t, 0, 6)], np.nan)
            us_r60 = np.where(has_us, us_info["r60"][t, np.clip(cid_t, 0, 6)], np.nan)
            us_ex20 = np.where(has_us, us_info["ex20"][t, np.clip(cid_t, 0, 6)], np.nan)
            scis20 = us_r20 - np.nan_to_num(r20[t], nan=0.0)
            scis60 = us_r60 - np.nan_to_num(r60[t], nan=0.0)
            inst3 = np.full(N_all, np.nan, dtype=np.float32); inst3[ok2] = k2_inst3[t, s2_t[ok2]]
            e4 = elig & has_us & np.isfinite(us_r20) & (us_r20 >= 0.04) & (us_ex20 >= 0.01) & (scis20 >= 0.05) & np.isfinite(m20[t]) & (ac[t] >= m20[t] * 0.99) & (r1[t] >= 0.015) & (ac[t] > ao[t])
            l_v2 = []
            for j in np.flatnonzero(e4):
                s20, s60, ux20, ur60 = float(scis20[j]), float(scis60[j]), float(us_ex20[j]), float(us_r60[j])
                i3v, s2dv, in20v = float(inst3[j]), float(s2d20[t, j]), float(in2_20[t, j])
                fhv, pmv = float(fh_cnt[t, j]), float(pm_p4[t, j])
                r1v, arv, i20v = float(r1[t, j]), float(amtr20[t, j]), bool(is_20cm_all[j])
                m20v, m60v, m20sv, acv = float(m20[t, j]), float(m60[t, j]), float(m20s[t, j]), float(ac[t, j])
                pv = float(p120[t, j]) if np.isfinite(p120[t, j]) else 0.5
                sh5v = float(s2sh5[t, j]) if np.isfinite(s2sh5[t, j]) else 0.0
                b_sc20 = 16 if s20 >= 0.22 else (10 if s20 >= 0.12 else 4)
                b_ux20 = 8 if (np.isfinite(ux20) and ux20 >= 0.06) else (4 if (np.isfinite(ux20) and ux20 >= 0.02) else 0)
                b_us60 = 6 if (np.isfinite(ur60) and ur60 >= 0.15 and np.isfinite(s60) and s60 >= 0.10) else 0
                b_i3 = (12 if i3v >= 0.50 else (6 if i3v > 0 else (-12 if i3v < -0.20 else -4))) if np.isfinite(i3v) else 0
                b_s2d = ((8 if s2dv >= 0.70 else (4 if s2dv >= 0.55 else -6)) if np.isfinite(s2dv) else 0) + (4 if (np.isfinite(in20v) and in20v >= 0.65) else 0)
                b_crw = (12 if (fhv <= 50 and pmv <= 3) else (7 if (fhv <= 80 and pmv <= 4) else (-8 if (fhv > 140 or pmv >= 5) else 0))) + (5 if (pm_nf[t, j] >= 1.0 or fh_sq[t, j] >= 0.78) else 0)
                b_ign = (10 if (i20v and r1v >= 0.05 and arv >= 1.25) else (7 if (r1v >= 0.03 and arv >= 1.20) else (3 if (r1v >= 0.015 and arv >= 1.10) else 0))) + (4 if (np.isfinite(a20v60[t, j]) and a20v60[t, j] >= 1.20) else 0)
                b_trd = 6 if (acv >= m20v and np.isfinite(m60v) and m20v >= m60v * 0.97 and np.isfinite(m20sv) and m20sv > 0) else (2 if acv >= m20v else 0)
                b_pos_v2 = 4 if pv <= 0.72 else (-10 if pv > 0.85 else -6)
                b_pos_v0 = 4 if (0.25 <= pv <= 0.78) else (-10 if pv > 0.88 else 0)
                b_clm_v2 = (-8 if sh5v >= 0.042 else 0) + (-10 if (xq5[t, j] >= 2.5 or ip95[t, j]) else 0)
                b_xq_v0 = -10 if (xq5[t, j] >= 2.5 or ip95[t, j]) else 0
                b_up_v0 = -10 if (upsh1[t, j] >= 0.35 and arv >= 2.0 and r1v < 0.02) else 0
                b_br = 4 if (br_fc_30d[t, j] >= 1 or (np.isfinite(br_acc[t, j]) and br_acc[t, j] >= 1.5)) else 0
                sc_v2 = 50 + b_sc20 + b_ux20 + b_us60 + b_i3 + b_s2d + b_crw + b_ign + b_trd + b_pos_v2 + b_clm_v2 + b_br
                sc_v0 = 50 + b_sc20 + b_ux20 + b_us60 + b_i3 + b_s2d + b_crw + b_ign + b_trd + b_pos_v0 + b_xq_v0 + b_up_v0 + b_br
                r20v = float(r20[t, j]) if np.isfinite(r20[t, j]) else 0.0
                e4_rows.append({
                    "ts": t, "j": int(j), "date": str(dates[t]), "ticker": str(tickers_all[j]), "r20v": r20v,
                    "sc_v2": int(sc_v2), "sc_v0": int(sc_v0),
                    "b_sc20": b_sc20, "b_ux20": b_ux20, "b_us60": b_us60, "b_i3": b_i3, "b_s2d": b_s2d,
                    "b_crw": b_crw, "b_ign": b_ign, "b_trpos": b_trd + b_pos_v2, "b_clm": b_clm_v2, "b_br": b_br,
                })
                if sc_v2 >= 110:
                    l_v2.append((int(j), int(sc_v2), r20v))
            if l_v2:
                l_v2.sort(key=lambda x: (x[1], -x[0]), reverse=True)
                for rk, (j_idx, sc_v, r20v) in enumerate(l_v2[:5], 1):
                    tk = str(tickers_all[j_idx]); c6 = str(codes_all[j_idx])
                    sw2_nm = sw2_names[int(s2_t[j_idx])] if ok2[j_idx] else "未知"
                    s4_v2_raw.append({"ts": t, "j": j_idx, "tk": tk, "c6": c6, "sw2": sw2_nm, "sc": sc_v, "rk": rk, "r20": r20v})
                    if tk not in tk2m:
                        new_s4_tickers.add(tk)

        if t >= 75:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                a3_raw = np.where(np.asarray(ht_mm[g_t - 3 : g_t], bool) & (np.asarray(amt_mm[g_t - 3 : g_t], np.float32) > 0),
                                  np.asarray(amt_mm[g_t - 3 : g_t], np.float32), np.nan)
                amt_3d_lag1 = np.where(np.sum(np.isfinite(a3_raw), axis=0) >= 2, np.nanmean(a3_raw, axis=0), np.nan).astype(np.float32)
            prev_ah = np.asarray(ah_mm[g_t - 1], dtype=np.float32)
            dry_20 = amt_3d_lag1 / np.maximum(np.asarray(a20[t], np.float32) * 1e8, 1.0)
            reig = np.asarray(amt_y[t], np.float32) / np.maximum(amt_3d_lag1, 1.0)
            m20_up = np.isfinite(m20[t]) & np.isfinite(m60[t]) & (m20[t] > m60[t]) & (m20s[t] > 0)
            e5w_pre = (elig & np.isfinite(dd60[t]) & (dd60[t] <= -0.03) & (dd60[t] >= -0.16) & m20_up & (ac[t] >= m20[t])
                       & np.isfinite(prev_ah) & (ac[t] > prev_ah) & (ac[t] > ao[t]) & (r1[t] >= 0.03) & (reig >= 1.40) & (s2d20[t] >= 0.65))
            e5_med = (elig60 & np.isfinite(dd60[t]) & (dd60[t] <= -0.04) & (dd60[t] >= -0.22) & (dry_20 <= 0.85) & (r1[t] >= 0.02) & (ac[t] > ao[t]) & (reig >= 1.25))
            cm20_d = ac[t] / np.maximum(m20[t], 1e-4) - 1.0
            e5_sb = (elig & m20_up & np.isfinite(r60[t]) & (r60[t] >= 0.12) & np.isfinite(r20[t]) & (r20[t] >= 0.0) & (r20[t] <= 0.250)
                     & (cm20_d >= -0.01) & (cm20_d <= 0.08) & (fmv[t] >= 50.0) & (r1[t] >= 0.02) & (ac[t] > ao[t]) & (amtr20[t] >= 1.15))

            cand_med = np.flatnonzero(e5_med | e5w_pre)
            mr_map = {}
            if len(cand_med):
                with np.errstate(all="ignore"):
                    r20_sub = np.asarray(r20_mm[g_t - 75 : g_t - 7, cand_med], dtype=np.float32)
                    mr_v = np.where(np.sum(np.isfinite(r20_sub), axis=0) >= 15, np.nanmax(r20_sub, axis=0), np.nan)
                for idx_k, j_k in enumerate(cand_med):
                    mr_map[int(j_k)] = float(mr_v[idx_k]) if np.isfinite(mr_v[idx_k]) else 0.0
            s5a_w2_cnt[t] = sum(1 for j_k in np.flatnonzero(e5w_pre) if mr_map.get(int(j_k), 0.0) >= 0.20)
            s5a_med_cnt[t] = sum(1 for j_k in np.flatnonzero(e5_med) if mr_map.get(int(j_k), 0.0) >= 0.20)
            s5a_sb_cnt[t] = int(e5_sb.sum())

            in_res = np.zeros(N_all, dtype=bool); in_res[ok2] = sw2_is_res[s2_t[ok2]]
            cyc_str = sw2_is_res & (k2_idx[t] > k2_m20[t]) & (k2_idx[t] > k2_m60[t]) & ((k2_r20[t] - c300_r20[t]) >= 0.05)
            res_sw2_str_cnt[t] = int(cyc_str.sum())
            sec_res = np.zeros(N_all, dtype=bool); sec_res[ok2] = cyc_str[s2_t[ok2]]
            e5b = (elig & in_res & sec_res & (fmv[t] >= 50.0) & (a20[t] >= 2.5) & (a20v60[t] >= 0.75) & np.isfinite(m20[t]) & np.isfinite(m60[t])
                   & (ac[t] >= m20[t] * 0.99) & (ac[t] <= m20[t] * 1.15) & (ac[t] >= m60[t]) & (r20[t] >= 0.0) & (r20[t] <= 0.250)
                   & (zt_5d <= 1) & (amtr20[t] < 2.6) & ((in2_20[t] >= 0.55) | (r5[t] >= 0.04)))
            s5b_e5b_cnt[t] = int(e5b.sum())

            for m_idx in v3_cand_ts_m.get(t, ()):
                j = t2j_all[str(env.tickers[m_idx])]
                with np.errstate(all="ignore"):
                    r20_s = np.asarray(r20_mm[g_t - 75 : g_t - 7, j], dtype=np.float32)
                    mr_j = float(np.nanmax(r20_s)) if np.sum(np.isfinite(r20_s)) >= 10 else 0.0
                dd_j = float(dd60[t, j]) if np.isfinite(dd60[t, j]) else 0.0
                dry_j = float(dry_20[j]) if np.isfinite(dry_20[j]) else 1.0
                reig_j = float(reig[j]) if np.isfinite(reig[j]) else 1.0
                s2d_j = float(s2d20[t, j]) if np.isfinite(s2d20[t, j]) else 0.0
                base_w2 = bool((dl[t, j] >= 120) and (a20[t, j] >= 2.5) and (mr_j >= 0.20) and m20_up[j] and (ac[t, j] >= m20[t, j]) and np.isfinite(prev_ah[j]) and (ac[t, j] > prev_ah[j]) and (ac[t, j] > ao[t, j]))
                sw2nm = sw2_names[int(s2_t[j])] if ok2[j] else "未知"
                v3_tags[(t, m_idx)] = {
                    "s5a_strict": bool(e5w_pre[j] and mr_j >= 0.20),
                    "s5a_strict_ddwide": bool(base_w2 and (-0.18 <= dd_j <= -0.02) and (r1[t, j] >= 0.03) and (reig_j >= 1.40) and (s2d_j >= 0.65)),
                    "s5a_strict_reig13": bool(base_w2 and (-0.16 <= dd_j <= -0.03) and (r1[t, j] >= 0.03) and (reig_j >= 1.30) and (s2d_j >= 0.65)),
                    "s5a_strict_nos2d": bool(base_w2 and (-0.16 <= dd_j <= -0.03) and (r1[t, j] >= 0.03) and (reig_j >= 1.40)),
                    "s5a_med": bool((mr_j >= 0.20) and (dd_j <= -0.04) and (dd_j >= -0.25) and (dry_j <= 0.85)),
                    "s5a_loose": bool((mr_j >= 0.20) and (dd_j <= -0.05)),
                    "s5a_sb": bool(e5_sb[j]),
                    "s5b_res": sw2nm in r0.CYCLE_RES_ONLY_SW2,
                    "s5b_ca": sw2nm in r0.CYCLE_ENERGY_AERO_SW2,
                    "s5b_sig": bool(e5b[j]),
                }
    _extend_env_tickers(env, nf_dir, sl, dates, tickers_all, codes_all, bt_all, t2j_all, tk2m, sorted(new_s4_tickers))
    d_v2: dict[int, list[dict]] = {}
    for r in s4_v2_raw:
        ts, m_idx = r["ts"], tk2m[r["tk"]]
        ent_t = ts + 1
        ok_b, gap_pct = False, 0.0
        if ent_t < T:
            ok_px = bool(env.ht[ent_t, m_idx] and env.buy_d[ent_t, m_idx] and np.isfinite(env.ao[ent_t, m_idx]) and env.ao[ent_t, m_idx] > 0)
            px_e = float(env.ao[ent_t, m_idx]) if ok_px else np.nan
            pac_v = float(env.pac[ent_t, m_idx])
            ref_px = pac_v if (np.isfinite(pac_v) and pac_v > 0) else float(env.ac_ff[ts, m_idx])
            if ok_px and np.isfinite(ref_px) and ref_px > 0:
                gap = px_e / ref_px - 1.0
                ok_b = not (gap > 0.08 or (r["r20"] > 0.0 and gap > 0.05))
                gap_pct = round(gap * 100.0, 2)
        d_v2.setdefault(ts, []).append({
            "m": m_idx, "score": r["sc"], "rank": r["rk"], "buyable_next": ok_b, "gap_pct": gap_pct,
            "name": p6.lookup_pit_name(r["c6"], str(dates[ts]), pit_names, r["tk"]), "sw2": r["sw2"],
        })
    sigs["S4_BEAR_V2"] = d_v2

    # Free all full-universe memmap slices before simulation & audits
    del ht, trad, is_st, gov, dl, cr, a20, amt_y, fmv, a20v60, amtr20, r1, r5, r20, r60, ac, ao, pac
    del m20, m60, m20s, dd60, p120, upsh1, sw1, sw2, s2d20, s2sh5, in2_20, fh_cnt, pm_p4, pm_nf, fh_sq
    del xq5, ip95, br_acc, zt_mm, ht_mm, amt_mm, ah_mm, r20_mm, k2_inst3, br_fc_30d, us_info
    gc.collect()

    return {
        "env": env, "sigs": sigs, "gate_info": gate_info, "dates": dates, "T": T,
        "tk2m": tk2m, "v3_tags": v3_tags, "e4_df": pd.DataFrame(e4_rows),
        "cnts": {
            "res_sw2_str": res_sw2_str_cnt, "s5b_e5b": s5b_e5b_cnt,
            "s5a_w2": s5a_w2_cnt, "s5a_med": s5a_med_cnt, "s5a_sb": s5a_sb_cnt,
        },
    }


def sim_portfolio(
    ctx: dict,
    strat_spec: dict[str, tuple[str, int, int]],
    mode: str = "PURE_TIME_NO_SL",
    arbiter_mode: str = "A3b",
    rt_bps: int = 30,
    yield_rule: str = "R0",
    strong_margin: int = 8,
    delay: int = 0,
    stock_filter_col: str | None = None,
    stock_filter_mode: str = "skip",
    stock_pen: int = 15,
    mkt_rule_fn=None,
    mkt_target_fams: tuple[str, ...] = ("S1", "S2", "S3"),
    base_res: dict | None = None,
    sigs_override: dict | None = None,
    max_entry_t: int | None = None,
) -> tuple[dict, dict]:
    env = ctx["env"]
    dates, T = env.dates, env.T
    sigs = sigs_override if sigs_override is not None else ctx["sigs"]
    v3_tags = ctx["v3_tags"]
    c_buy = 0.00125 if rt_bps == 30 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if rt_bps == 30 else (rt_bps / 20000.0 + 0.00025)
    cash, pos, last_exit, last_s1_sig = 1.0, None, -99, -999
    held_vec = np.zeros(T, dtype=np.float64)
    pret = np.zeros(T, dtype=np.float64)
    ret_owner = np.zeros(T, dtype=np.int8)
    trades: list[dict] = []
    eff_pri = ("S1", "S3", "S2", "S4", "S5b", "S5a")
    pri_rk = {st: -i for i, st in enumerate(eff_pri)}

    def try_pick(t: int, fam: str):
        if fam not in strat_spec:
            return None
        sig_key, thr_v, _ = strat_spec[fam]
        ts = t - 1 - delay
        if ts < 0:
            return None
        if fam == "S1" and (ts - last_s1_sig < 8):
            return None
        eff_thr = int(thr_v)
        if mkt_rule_fn is not None and fam in mkt_target_fams:
            act = mkt_rule_fn(ts, fam)
            if act == "pause":
                return None
            if isinstance(act, tuple) and act[0] == "boost":
                eff_thr += int(act[1])
        raw_cands = sigs[sig_key].get(ts, [])
        if not raw_cands:
            return None
        if stock_filter_col is not None and fam in ("S1", "S2", "S3"):
            adj = []
            for c in raw_cands:
                hit = v3_tags.get((ts, c["m"]), {}).get(stock_filter_col, False)
                if stock_filter_mode == "skip" and hit:
                    continue
                eff_sc = c["score"] - (stock_pen if (stock_filter_mode == "pen" and hit) else 0)
                if eff_sc >= eff_thr:
                    c2 = dict(c); c2["score"] = eff_sc
                    adj.append(c2)
            adj.sort(key=lambda x: (x["score"], -x["rank"]), reverse=True)
            cands = adj
        else:
            cands = [c for c in raw_cands if int(c["score"]) >= eff_thr]
        if not cands:
            return None
        if delay > 0:
            for rk_i, c in enumerate(cands[:3], 1):
                m = int(c["m"])
                if bool(env.ht[t, m] and env.buy_d[t, m] and np.isfinite(env.ao[t, m]) and env.ao[t, m] > 0):
                    px_e = float(env.ao[t, m]); pac_v = float(env.pac[t, m])
                    ref_px = pac_v if (np.isfinite(pac_v) and pac_v > 0) else float(env.ac_ff[t - 1, m])
                    if np.isfinite(ref_px) and ref_px > 0:
                        gap = px_e / ref_px - 1.0
                        r20v = float(env.r20[ts, m]) if np.isfinite(env.r20[ts, m]) else 0.0
                        if not (gap > 0.08 or (r20v > 0.0 and gap > 0.05)):
                            return c, px_e, round(gap * 100.0, 2), rk_i, ts, eff_thr
            return None
        if fam == "S2":
            buy_cands = [c for c in cands if bool(env.ht[t, c["m"]] and env.buy_d[t, c["m"]] and np.isfinite(env.ao[t, c["m"]]) and env.ao[t, c["m"]] > 0)]
            for rk_i, c in enumerate(buy_cands[:3], 1):
                if c["buyable_next"]:
                    return c, float(env.ao[t, c["m"]]), float(c["gap_pct"]), rk_i, ts, eff_thr
            return None
        for rk_i, c in enumerate(cands[:3], 1):
            if c["buyable_next"]:
                return c, float(env.ao[t, c["m"]]), float(c["gap_pct"]), rk_i, ts, eff_thr
        return None
    def pick_winner(picks: dict) -> str:
        if arbiter_mode == "IDLE_FILLER":
            v3_keys = [k for k in picks if k in ("S1", "S2", "S3")]
            pool = v3_keys if v3_keys else list(picks.keys())
        else:
            pool = list(picks.keys())
        return max(pool, key=lambda st: (picks[st][0]["score"] - picks[st][5], pri_rk.get(st, -9)))

    def rec_trade(p: dict, ex_t: int, ex_px: float, proc: float, rsn: str, inc_ex: bool = False) -> None:
        net_r = float(proc / p["cb"] - 1.0)
        mae_low, mae_cls = ns._compute_mae(env, p["ent_t"], ex_t, p["m"], p["px_in"], include_ex=inc_ex)
        trades.append({
            "orig_strat": p["orig_strat"], "sig_key": p["sig_key"], "ticker": str(env.tickers[p["m"]]),
            "code": str(env.codes[p["m"]]), "name": p["name"], "sw2": p["sw2"],
            "signal_date": str(dates[p["sig_t"]]), "entry_date": str(dates[p["ent_t"]]), "exit_date": str(dates[ex_t]),
            "sig_t": int(p["sig_t"]), "ent_t": int(p["ent_t"]), "ex_t": int(ex_t), "hold_days": int(ex_t - p["ent_t"]),
            "score": int(p["sc"]), "thr": int(p["thr"]), "pick_rank": int(p["rank"]),
            "open_gap_pct": float(p["gap"]), "entry_adj_px": float(p["px_in"]), "exit_adj_px": float(ex_px),
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2), "peak_held_pct": round(float(p["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_low, "mae_cls_pct": mae_cls, "exit_reason": rsn,
        })

    def open_pos(win_st: str, pk: tuple, cb_amt: float, t_ent: int) -> dict:
        nonlocal last_s1_sig
        c, px_e, gap_v, rk_i, ts, eff_thr = pk
        m = int(c["m"]); sig_key, _, H = strat_spec[win_st]
        sh = (cb_amt / (1.0 + c_buy)) / px_e
        if win_st == "S1":
            last_s1_sig = ts
        j_last = int(env.last_idx[m]) if env.last_idx[m] >= 0 else (T - 1)
        t_peak = -1; w_hi = min(t_ent + H - 1, j_last, T - 1)
        if mode == "PEAK_IN_WINDOW" and (t_ent + 1) <= w_hi:
            best_ah = -1.0
            for k in range(t_ent + 1, w_hi + 1):
                if env.ht[k, m] and env.sell_d[k, m]:
                    ah_k = float(env.ah[k, m])
                    if np.isfinite(ah_k) and ah_k > 0.0 and ah_k > best_ah:
                        best_ah = ah_k; t_peak = k
        return {
            "orig_strat": win_st, "sig_key": sig_key, "m": m, "sig_t": ts, "ent_t": t_ent,
            "px_in": px_e, "cb": cb_amt, "sh": sh, "last_ac": px_e, "peak_h": 0.0,
            "pending": False, "reason": "", "sc": int(c["score"]), "thr": int(eff_thr),
            "gap": gap_v, "rank": rk_i, "name": c["name"], "sw2": c["sw2"], "H": int(H),
            "t_peak": t_peak, "w_hi": w_hi,
        }

    ent_lim = (T - 1) if max_entry_t is None else min(T - 1, int(max_entry_t))
    for t in range(1, T):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        day_owner = r0.STRAT_IDS[pos["orig_strat"]] if pos is not None else 0
        preempt_v3_pick = None

        if pos is not None and pos["orig_strat"] == "S4" and t > pos["ent_t"] and not pos["pending"] and yield_rule != "R0":
            ts = t - 1
            v3_picks = {}
            for fam in ("S1", "S2", "S3"):
                pk = try_pick(t, fam)
                if pk is not None:
                    v3_picks[fam] = pk
            if yield_rule == "R1_g1c":
                if bool(env.g1c[ts]): pos["pending"] = True; pos["reason"] = "YIELD_R1_G1C"
            elif yield_rule == "R1_g1b":
                if bool(env.g1b[ts]): pos["pending"] = True; pos["reason"] = "YIELD_R1_G1B"
            elif yield_rule == "R1_g1c_rot":
                if bool(env.g1c[ts]):
                    pos["pending"] = True; pos["reason"] = "YIELD_R1_G1C"
                    if v3_picks and t < ent_lim:
                        wst = pick_winner(v3_picks); preempt_v3_pick = (wst, v3_picks[wst])
            elif yield_rule == "R2":
                if v3_picks and t < ent_lim:
                    wst = pick_winner(v3_picks)
                    pos["pending"] = True; pos["reason"] = f"YIELD_R2_TO_{wst}"
                    preempt_v3_pick = (wst, v3_picks[wst])
            elif yield_rule == "R3":
                held_so_far = ts - pos["ent_t"] + 1
                strong_picks = {f: pk for f, pk in v3_picks.items() if (pk[0]["score"] - pk[5]) >= strong_margin}
                if bool(env.g1c[ts]) and held_so_far >= 5:
                    pos["pending"] = True; pos["reason"] = "YIELD_R3_G1C_5D"
                    if v3_picks and t < ent_lim:
                        wst = pick_winner(v3_picks); preempt_v3_pick = (wst, v3_picks[wst])
                elif strong_picks and t < ent_lim:
                    wst = pick_winner(strong_picks)
                    pos["pending"] = True; pos["reason"] = f"YIELD_R3_STR_{wst}"
                    preempt_v3_pick = (wst, strong_picks[wst])

        if pos is not None and pos["pending"]:
            m = pos["m"]
            if bool(env.ht[t, m]) and bool(env.sell_d[t, m]) and np.isfinite(env.ao[t, m]) and env.ao[t, m] > 0:
                ex_px = float(env.ao[t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                rec_trade(pos, t, ex_px, proc, pos["reason"], inc_ex=False)
                cash = proc; pos = None; last_exit = t
                if preempt_v3_pick is not None:
                    wst, pk = preempt_v3_pick
                    pos = open_pos(wst, pk, cash, t)
                    cash = 0.0; day_owner = r0.STRAT_IDS[wst]

        if t < ent_lim and pos is None and (t - last_exit >= 1):
            picks = {}
            for fam in strat_spec:
                pk = try_pick(t, fam)
                if pk is not None:
                    picks[fam] = pk
            if picks:
                wst = pick_winner(picks)
                pos = open_pos(wst, picks[wst], cash, t)
                cash = 0.0; day_owner = r0.STRAT_IDS[wst]

        if pos is not None:
            m = pos["m"]; held_vec[t] = 1.0; ret_owner[t] = day_owner
            if mode == "PEAK_IN_WINDOW" and t == pos["t_peak"]:
                ex_px = float(env.ah[t, m]); pos["peak_h"] = max(pos["peak_h"], ex_px / pos["px_in"] - 1.0)
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                rec_trade(pos, t, ex_px, proc, f"PEAK_IN_{pos['H']}D", inc_ex=False)
                cash = proc; pos = None; last_exit = t; end_eq = cash
            else:
                ht_t = bool(env.ht[t, m])
                cur_ac = float(env.ac_ff[t, m]) if (ht_t and np.isfinite(env.ac_ff[t, m]) and env.ac_ff[t, m] > 0) else pos["last_ac"]
                cur_ah = float(env.ah[t, m]) if (ht_t and np.isfinite(env.ah[t, m]) and env.ah[t, m] > 0) else cur_ac
                pos["last_ac"] = cur_ac; pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
                end_eq = pos["sh"] * cur_ac
                if not pos["pending"]:
                    if mode == "PURE_TIME_NO_SL" and (t - pos["ent_t"] + 1) >= pos["H"]:
                        pos["pending"] = True; pos["reason"] = f"TIME_EXIT_{pos['H']}D"
                    elif mode == "PEAK_IN_WINDOW" and pos["t_peak"] == -1 and t >= pos["w_hi"]:
                        pos["pending"] = True; pos["reason"] = f"PEAK_FALLBACK_{pos['H']}D"
        else:
            ret_owner[t] = day_owner; end_eq = cash
        pret[t] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        ex_px = float(pos["last_ac"]); proc = pos["sh"] * ex_px * (1.0 - c_sell)
        rec_trade(pos, T - 1, ex_px, proc, "HOLDING_OPEN_EOD", inc_ex=True)
    res = {"trades": pd.DataFrame(trades), "daily_ret": pret, "held_frac": held_vec, "ret_owner": ret_owner,
           "util_pct": round(float(held_vec[1:].sum()) / max(T - 1, 1) * 100.0, 1)}
    if str(dates[-1]) <= "2024-12-31":
        return res, {}
    ev = r0.eval_rescue_metrics(env, res, base_res=base_res)
    c1k_ret_arr = np.zeros(T, dtype=np.float64)
    c1k_ret_arr[1:] = env.c1000c[1:] / env.c1000c[:-1] - 1.0
    for wname, lo, hi in mt.WINDOWS:
        mask = (dates >= lo) & (dates <= hi)
        c1 = c1k_ret_arr[mask].copy()
        if lo == r0.IS_START and len(c1) > 0:
            c1[0] = 0.0
        c1k_pct = (float(np.cumprod(1.0 + c1)[-1]) - 1.0) * 100.0 if len(c1) else 0.0
        ev[wname]["csi1000_ret_pct"] = round(c1k_pct, 2)
        ev[wname]["excess_csi1000_pct"] = round(ev[wname]["ret_pct"] - c1k_pct, 2)
    return res, ev
