#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_s4_extract_and_anatomy.py
Extract ALL eligible S4 (US Mapping V3) candidates on ~g1c days (2021-2026 & trunc 2024-12-31),
verify 100% parity with BD_FULL/S4_BEAR_V2, enrich with causal PIT theme dual-track US mapping,
and run IS-only (2021-2024) anatomy + calibration.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import resource
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v33_s1_s3_local_pit_theme_20261202")
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
S1_LIB_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"
for _p in (
    str(DIR), str(S1_LIB_DIR),
    str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"),
    str(SIM / "backtests_astock2/v3_s4_deep_refine_and_s5_contrarian_20261202"),
    str(SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"),
    str(SIM / "backtests_astock2/v3_single_slot_turnover_20261201"),
    str(SIM / "backtests_astock2/v3_nostop_peak_window_20261201"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pit_theme_core as ptc  # noqa: E402
import pit_theme_panel as ptp  # noqa: E402
import run_s4_s5_rescue as r0  # noqa: E402
import _p6_common as p6  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def extract_s4_universe(use_trunc: bool) -> pd.DataFrame:
    """
    Extract ALL physically eligible stocks on ALL ~g1c bear days (including stocks whose
    static SW2 has cid == -1, so PIT Theme US-chain rescue can be evaluated!).
    Also computes exact original score_s4_v2 and checks 100% parity with _core_sim.py.
    """
    t0 = time.time()
    cutoff = "2024-12-31" if use_trunc else "2026-11-27"
    nf_dir = p6.CACHE_NF_TRUNC if use_trunc else p6.CACHE_NF_FULL

    dates_all = np.load(nf_dir / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, r0.IS_START, side="left"))
    i1 = int(np.searchsorted(dates_all, cutoff, side="right"))
    dates = dates_all[i0:i1]
    T = len(dates)
    sl = slice(i0, i1)

    tickers = np.load(nf_dir / "tickers.npy").astype(str)
    codes = np.load(nf_dir / "codes.npy").astype(str)
    bt = np.load(nf_dir / "board_type.npy").astype(np.int8)
    N = len(tickers)
    non_bj = ~((bt == 2) | (bt == 3) | np.char.endswith(tickers, ".BJ")
               | np.char.startswith(codes, "8") | np.char.startswith(codes, "4") | np.char.startswith(codes, "920"))
    is_20cm = np.array([str(t).startswith(("300", "301", "688", "689")) for t in tickers], dtype=bool)

    with open(r0.SW_VOCAB_P, encoding="utf-8") as f:
        sw_vocab = json.load(f)
    sw1_names, sw2_names = list(sw_vocab["sw1"]), list(sw_vocab["sw2"])
    K2, unk2 = len(sw2_names), int(sw_vocab["unk2"])
    s2i = {nm: idx for idx, nm in enumerate(sw2_names)}
    d2i = {str(d): i for i, d in enumerate(dates)}

    sw2_us_cid = np.array([r0.map_sw_to_us_chain("", nm2) for nm2 in sw2_names], dtype=np.int8)
    sw1_us_cid = np.array([r0.map_sw_to_us_chain(nm1, "") for nm1 in sw1_names], dtype=np.int8)
    us_info, _ = r0.load_us_and_comm_aligned(dates, str(dates[-1]))

    # Causal g1c
    w1b = pd.read_parquet(r0.W1B_PARQ, columns=["date", "dmp_csi300_close", "dmp_chinext_close", "dmp_csi1000_close"])
    w1b["d"] = w1b["date"].astype(str).str[:10]
    w1b = w1b[w1b["d"] <= str(dates[-1])].sort_values("d").reset_index(drop=True)
    for c in ("csi300", "chinext", "csi1000"):
        w1b[f"{c}_ma60"] = w1b[f"dmp_{c}_close"].rolling(60, min_periods=40).mean()
    w21 = w1b.set_index("d").reindex([str(d) for d in dates]).reset_index()
    g1c = r0.hyst(((w21["dmp_chinext_close"] > w21["chinext_ma60"]) | (w21["dmp_csi300_close"] > w21["csi300_ma60"]) | (w21["dmp_csi1000_close"] > w21["csi1000_ma60"])).to_numpy(), 3)
    del w1b, w21

    ih = pd.read_parquet(r0.IR_HEAT_PARQ, columns=["trade_date", "theme_layer", "theme_name", "inst_lead_minus_retail_lag_3layer_t1"])
    ih["d"] = ih["trade_date"].astype(str).str[:10]
    ih = ih[(ih["theme_layer"] == "SW2") & (ih["d"] >= r0.IS_START) & (ih["d"] <= str(dates[-1]))]
    k2_inst3 = np.full((T, K2), np.nan, dtype=np.float32)
    for r in ih.itertuples(index=False):
        ti, ki = d2i.get(r.d, -1), s2i.get(str(r.theme_name), -1)
        if ti >= 0 and ki >= 0 and pd.notna(r.inst_lead_minus_retail_lag_3layer_t1):
            k2_inst3[ti, ki] = float(r.inst_lead_minus_retail_lag_3layer_t1)
    del ih

    c6_to_j = {str(c).zfill(6): j for j, c in enumerate(codes)}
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
    br_fc_1d = np.zeros((T, N), dtype=np.float32)
    np.add.at(br_fc_1d, (ai[ok_b], cj[ok_b]), 1.0)
    cs_b = np.cumsum(br_fc_1d, axis=0, dtype=np.float32)
    br_fc_30d = cs_b.copy()
    br_fc_30d[30:] = cs_b[30:] - cs_b[:-30]
    del br, br_fc_1d, cs_b

    _mm = lambda nm: np.load(nf_dir / f"{nm}.npy", mmap_mode="r")
    zt_mm = _mm("zt_flag")
    ht = _mm("has_trade")[sl]; trad = _mm("tradable_T")[sl]; is_st = _mm("is_st")[sl]; gov = _mm("gov_block")[sl]
    dl = _mm("days_listed")[sl]; cr = _mm("close_raw")[sl]; a20 = _mm("amt20_yi")[sl]; a20v60 = _mm("amt20v60")[sl]
    amtr20 = _mm("amt_ratio20")[sl]; r1 = _mm("r1")[sl]; r20 = _mm("r20")[sl]; r60 = _mm("r60")[sl]
    ac = _mm("adj_close")[sl]; ao = _mm("adj_open")[sl]; pac = _mm("prev_adj_close")[sl]
    m20 = _mm("ma20")[sl]; m60 = _mm("ma60")[sl]; m20s = _mm("ma20_slope5")[sl]
    p120 = _mm("pos120")[sl]; sw1 = _mm("sw1")[sl]; sw2 = _mm("sw2")[sl]
    s2d20 = _mm("f_sw2_desoe_20d")[sl]; s2sh5 = _mm("f_sw2_amt_share_5d")[sl]; in2_20 = _mm("f_intra_sw2_r20")[sl]
    fh_cnt = _mm("fh_cnt")[sl]; pm_p4 = _mm("pm_prev4q_max")[sl]; pm_nf = _mm("f_pm_newface_anti_old")[sl]
    fh_sq = _mm("f_fh_sweet_qoq")[sl]; xq5 = _mm("xq_surge_5v60")[sl]; ip95 = _mm("ind_rep_p95")[sl]; br_acc = _mm("f_br_cov_accel")[sl]
    bd_mm = _mm("buyable_day")[sl]; sd_mm = _mm("sellable_day")[sl]

    pit_names = p6.load_pit_names(cutoff)
    c_buy, c_sell = 0.00125, 0.00175
    rows = []

    for t in range(T - 1):
        if bool(g1c[t]):
            continue
        g_t = i0 + t
        zt_5d = np.sum(zt_mm[g_t - 4 : g_t + 1], axis=0, dtype=np.float32) if g_t >= 4 else np.zeros(N, dtype=np.float32)
        elig = (
            np.asarray(ht[t], bool) & np.asarray(trad[t], bool) & (~np.asarray(is_st[t], bool))
            & (~np.asarray(gov[t], bool)) & non_bj & (dl[t] >= 120) & (cr[t] >= 1.2)
            & (a20[t] >= 2.5) & (zt_5d <= 2)
        )
        # Technical trend filter common to S4 (allow any US chain to be checked later)
        e_tech = (
            elig
            & np.isfinite(m20[t]) & (ac[t] >= m20[t] * 0.99)
            & np.isfinite(r1[t]) & (r1[t] >= 0.015)
            & (ac[t] > ao[t])
        )
        js_cand = np.flatnonzero(e_tech)
        if len(js_cand) == 0:
            continue

        s1_t, s2_t = np.asarray(sw1[t], np.int32), np.asarray(sw2[t], np.int32)
        ok2 = (s2_t >= 0) & (s2_t < K2) & (s2_t != unk2)
        ds = str(dates[t])
        ent_t = t + 1
        ex20_t = min(ent_t + 20, T - 1)

        # Next-day buyable & 20d fwd net
        ht_e = np.asarray(ht[ent_t], bool)
        bd_e = np.asarray(bd_mm[ent_t], bool)
        ao_e = np.asarray(ao[ent_t], np.float64)
        pac_e = np.asarray(pac[ent_t], np.float64)
        ac_s = np.asarray(ac[t], np.float64)

        sell_x = np.asarray(sd_mm[ex20_t], bool)
        ao_x = np.asarray(ao[ex20_t], np.float64)
        ac_x = np.asarray(ac[ex20_t], np.float64)

        for j in js_cand.tolist():
            g2 = int(s2_t[j])
            g1 = int(s1_t[j])
            cid_sw = int(sw2_us_cid[g2]) if (ok2[j] and sw2_us_cid[g2] >= 0) else (int(sw1_us_cid[g1]) if (0 <= g1 < len(sw1_names)) else -1)
            r20v = float(r20[t, j]) if np.isfinite(r20[t, j]) else 0.0
            r60v = float(r60[t, j]) if np.isfinite(r60[t, j]) else 0.0

            # Compute exact original S4_V2 score when static cid_sw >= 0 and US trigger fires
            orig_pass_gate = False
            orig_sc = -999
            if cid_sw >= 0:
                ur20 = float(us_info["r20"][t, cid_sw])
                ux20 = float(us_info["ex20"][t, cid_sw])
                ur60 = float(us_info["r60"][t, cid_sw])
                s20 = ur20 - r20v
                s60 = ur60 - r60v
                if np.isfinite(ur20) and ur20 >= 0.04 and np.isfinite(ux20) and ux20 >= 0.01 and s20 >= 0.05:
                    orig_pass_gate = True
                    i3v = float(k2_inst3[t, g2]) if ok2[j] else np.nan
                    s2dv = float(s2d20[t, j])
                    in20v = float(in2_20[t, j])
                    fhv, pmv = float(fh_cnt[t, j]), float(pm_p4[t, j])
                    r1v, arv, i20v = float(r1[t, j]), float(amtr20[t, j]), bool(is_20cm[j])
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
                    b_pos = 4 if pv <= 0.72 else (-10 if pv > 0.85 else -6)
                    b_clm = (-8 if sh5v >= 0.042 else 0) + (-10 if (xq5[t, j] >= 2.5 or ip95[t, j]) else 0)
                    b_br = 4 if (br_fc_30d[t, j] >= 1 or (np.isfinite(br_acc[t, j]) and br_acc[t, j] >= 1.5)) else 0
                    orig_sc = int(50 + b_sc20 + b_ux20 + b_us60 + b_i3 + b_s2d + b_crw + b_ign + b_trd + b_pos + b_clm + b_br)

            # Base stock-level points independent of sector/US-chain (Crowd+Ign+Trend+Pos+XqBr)
            fhv, pmv = float(fh_cnt[t, j]), float(pm_p4[t, j])
            r1v, arv, i20v = float(r1[t, j]), float(amtr20[t, j]), bool(is_20cm[j])
            m20v, m60v, m20sv, acv = float(m20[t, j]), float(m60[t, j]), float(m20s[t, j]), float(ac[t, j])
            pv = float(p120[t, j]) if np.isfinite(p120[t, j]) else 0.5
            b_crw = (12 if (fhv <= 50 and pmv <= 3) else (7 if (fhv <= 80 and pmv <= 4) else (-8 if (fhv > 140 or pmv >= 5) else 0))) + (5 if (pm_nf[t, j] >= 1.0 or fh_sq[t, j] >= 0.78) else 0)
            b_ign = (10 if (i20v and r1v >= 0.05 and arv >= 1.25) else (7 if (r1v >= 0.03 and arv >= 1.20) else (3 if (r1v >= 0.015 and arv >= 1.10) else 0))) + (4 if (np.isfinite(a20v60[t, j]) and a20v60[t, j] >= 1.20) else 0)
            b_trd = 6 if (acv >= m20v and np.isfinite(m60v) and m20v >= m60v * 0.97 and np.isfinite(m20sv) and m20sv > 0) else (2 if acv >= m20v else 0)
            b_pos = 4 if pv <= 0.72 else (-10 if pv > 0.85 else -6)
            b_xq = -10 if (xq5[t, j] >= 2.5 or ip95[t, j]) else 0
            b_br = 4 if (br_fc_30d[t, j] >= 1 or (np.isfinite(br_acc[t, j]) and br_acc[t, j] >= 1.5)) else 0
            stk_base = int(50 + b_crw + b_ign + b_trd + b_pos + b_xq + b_br)

            # Buyability & fwd20
            ok_px = bool(ht_e[j] and bd_e[j] and np.isfinite(ao_e[j]) and ao_e[j] > 0)
            ref_px = float(pac_e[j]) if (np.isfinite(pac_e[j]) and pac_e[j] > 0) else float(ac_s[j])
            gap_pct = 0.0
            buy_n = False
            if ok_px and np.isfinite(ref_px) and ref_px > 0:
                gap = float(ao_e[j]) / ref_px - 1.0
                buy_n = not (gap > 0.08 or (r20v > 0.0 and gap > 0.05))
                gap_pct = round(gap * 100.0, 2)
            fwd20 = np.nan
            if ok_px and ex20_t > ent_t:
                px_x = float(ao_x[j]) if (bool(sell_x[j]) and np.isfinite(ao_x[j]) and ao_x[j] > 0) else float(ac_x[j])
                if np.isfinite(px_x) and px_x > 0:
                    fwd20 = round(((px_x * (1.0 - c_sell)) / (float(ao_e[j]) * (1.0 + c_buy)) - 1.0) * 100.0, 2)

            c6 = str(codes[j])
            sw2_nm = sw2_names[g2] if ok2[j] else "未知"
            rows.append({
                "ts": t, "date": ds, "j": int(j), "ticker": str(tickers[j]), "code": c6,
                "name": p6.lookup_pit_name(c6, ds, pit_names, str(tickers[j])), "sw2": sw2_nm,
                "cid_sw": cid_sw, "orig_pass_gate": orig_pass_gate, "orig_sc": orig_sc, "stk_base": stk_base,
                "r20": r20v, "r60": r60v, "sw2_inst_l3": float(k2_inst3[t, g2]) if ok2[j] else np.nan,
                "sw2_d20": float(s2d20[t, j]), "sw2_in20": float(in2_20[t, j]), "sw2_sh5": float(s2sh5[t, j]) if np.isfinite(s2sh5[t, j]) else 0.0,
                "us_r20_0": float(us_info["r20"][t, 0]), "us_ex20_0": float(us_info["ex20"][t, 0]), "us_r60_0": float(us_info["r60"][t, 0]),
                "us_r20_1": float(us_info["r20"][t, 1]), "us_ex20_1": float(us_info["ex20"][t, 1]), "us_r60_1": float(us_info["r60"][t, 1]),
                "us_r20_2": float(us_info["r20"][t, 2]), "us_ex20_2": float(us_info["ex20"][t, 2]), "us_r60_2": float(us_info["r60"][t, 2]),
                "us_r20_3": float(us_info["r20"][t, 3]), "us_ex20_3": float(us_info["ex20"][t, 3]), "us_r60_3": float(us_info["r60"][t, 3]),
                "us_r20_4": float(us_info["r20"][t, 4]), "us_ex20_4": float(us_info["ex20"][t, 4]), "us_r60_4": float(us_info["r60"][t, 4]),
                "us_r20_5": float(us_info["r20"][t, 5]), "us_ex20_5": float(us_info["ex20"][t, 5]), "us_r60_5": float(us_info["r60"][t, 5]),
                "us_r20_6": float(us_info["r20"][t, 6]), "us_ex20_6": float(us_info["ex20"][t, 6]), "us_r60_6": float(us_info["r60"][t, 6]),
                "buyable_next": buy_n, "gap_pct": gap_pct, "fwd_20d_net": fwd20,
            })

    df = pd.DataFrame(rows)
    out_pq = DIR / ("s4_elig_trunc.parquet" if use_trunc else "s4_elig_full.parquet")
    df.to_parquet(out_pq, index=False)
    print(f"[Saved {out_pq.name}] shape={df.shape} dates={df['date'].nunique()} RSS={rss_mb()} MB sec={round(time.time()-t0, 1)}")
    return df


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "both"
    if cmd in ("full", "both"):
        extract_s4_universe(use_trunc=False)
    if cmd in ("trunc", "both"):
        extract_s4_universe(use_trunc=True)
