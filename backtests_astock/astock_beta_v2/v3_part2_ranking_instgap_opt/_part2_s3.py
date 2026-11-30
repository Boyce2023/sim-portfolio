#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_part2_s3.py
S3 (Main-Trend Leader V2.1) isolated worker for Module 1 (Top-20 attribution),
Module 2 (Inst20/Inst50 holding gap & missed-rocket autopsy), and
Module 3 (2021-2024 locked ranking/re-weighting optimization + 2025-2026 zero-peek blind test).
Peak RSS strictly < 1.8 GB.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
for _p in (str(THIS_DIR), str(THIS_DIR.parent / "s3_maintrend_card_v21"), str(THIS_DIR.parent / "s3_maintrend_card")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _part2_common as cm  # noqa: E402
import s3_v2_data as s3d  # noqa: E402
import s3_v21_data as d21  # noqa: E402
import s3_v21_engine as e31  # noqa: E402

S3_EXTRA_FULL = cm.S3_V2_DIR / "_cache_s3_v2"
S3_RULE_COLS = [
    "R1_cycle_180d", "R2_sw2_lead_liq", "R3_trend_vwap", "R4_inst_lead3_t1",
    "R5_broker_cov", "R6_us_mapping", "R7_chip_dual", "R8_20cm_washout",
    "R9_crowd_inst", "R10_anti_euph",
]


def _score_s3_components_day(env: d21.S3V21Env, t: int, require_sector: bool = True) -> pd.DataFrame:
    """Vectorized exact S3 V2.1 component extractor for day t (bit-exact parity with s3_v21_engine)."""
    ht = np.asarray(env.nf["has_trade"][t], dtype=bool)
    tr = np.asarray(env.nf["tradable_T"][t], dtype=bool)
    st = np.asarray(env.nf["is_st"][t], dtype=bool)
    gv = np.asarray(env.nf["gov_block"][t], dtype=bool)
    dl = np.asarray(env.nf["days_listed"][t], dtype=np.int32)
    cr = np.asarray(env.nf["close_raw"][t], dtype=np.float64)
    a20 = np.asarray(env.nf["amt20_yi"][t], dtype=np.float64)
    sw2_t = np.asarray(env.nf["sw2"][t], dtype=np.int32)
    sw3_t = np.asarray(env.nf["sw3"][t], dtype=np.int32)

    elig = ht & tr & (~st) & (~gv) & (dl >= e31.LOCKED_MIN_DL) & (cr >= 1.2) & (a20 >= 2.0) & env.non_bj
    if require_sector:
        in_sec = np.zeros(env.N, dtype=bool)
        ok2 = (sw2_t >= 0) & (sw2_t < env.K2)
        in_sec[ok2] = env.sw2_v21_ok[t, sw2_t[ok2]]
        ok3 = (sw3_t >= 0) & (sw3_t < env.K3)
        in_sec[ok3] |= env.sw3_v21_ok[t, sw3_t[ok3]]
        elig &= in_sec

    cjs = np.flatnonzero(elig)
    if len(cjs) == 0:
        return pd.DataFrame()

    def _f(row) -> np.ndarray:
        v = np.asarray(row[cjs], dtype=np.float64)
        return np.where(np.isfinite(v), v, 0.0)

    p18 = np.asarray(env.ex["pos180"][t, cjs], dtype=np.float64)
    bk18 = np.asarray(env.ex["brk180"][t, cjs], dtype=np.float64)
    rlv = _f(env.nf["retail_lag_pct"][t])
    fin18 = np.isfinite(bk18) & np.isfinite(p18)
    r1_pt = np.zeros(len(cjs), dtype=np.int16)
    r1_pt[fin18 & (p18 < 0.45)] = 4
    r1_pt[fin18 & (p18 >= 0.55) & (p18 <= 0.88)] = 7
    r1_pt[fin18 & (bk18 >= 0.88) & (p18 <= 0.92)] = 10
    r1_pt[fin18 & (p18 > 0.92) & (rlv >= 0.70)] -= 10

    i20 = np.asarray(env.nf["f_intra_sw2_r20"][t, cjs], dtype=np.float64)
    i60 = np.asarray(env.nf["f_intra_sw2_r60"][t, cjs], dtype=np.float64)
    amv = a20[cjs]
    r2_base = np.zeros(len(cjs), dtype=np.int16)
    fi20 = np.isfinite(i20)
    r2_base[fi20 & (i20 < 0.45)] = -4
    r2_base[fi20 & (i20 >= 0.65)] = 5
    r2_base[fi20 & (i20 >= 0.85)] = 8
    r2_base[np.isfinite(i60) & (i60 >= 0.75)] += 4
    r2_amt = np.where(amv >= 8.0, 5, np.where(amv >= 4.0, 3, 0)).astype(np.int16)
    r2_pt = (r2_base + r2_amt).astype(np.int16)

    ac_v = np.asarray(env.nf["adj_close"][t, cjs], dtype=np.float64)
    m20_v = np.asarray(env.nf["ma20"][t, cjs], dtype=np.float64)
    m60_v = np.asarray(env.nf["ma60"][t, cjs], dtype=np.float64)
    sl_v = np.asarray(env.nf["ma20_slope5"][t, cjs], dtype=np.float64)
    vw_v = _f(env.v6_row("f_vwap_support_rate_s20", t))
    ab20 = np.isfinite(m20_v) & (ac_v > m20_v)
    bull = ab20 & np.isfinite(m60_v) & np.isfinite(sl_v) & (m60_v < m20_v) & (sl_v > 0)
    r3_pt = (np.where(bull, 8, np.where(~ab20, -14, 0)) + np.where(vw_v >= 0.76, 6, 0)).astype(np.int16)
    r3_trim = (np.where(bull, 5, np.where(~ab20, -14, 0)) + np.where(vw_v >= 0.76, 3, 0)).astype(np.int16)

    il = np.full(len(cjs), np.nan, dtype=np.float64)
    ok2_c = (sw2_t[cjs] >= 0) & (sw2_t[cjs] < env.K2)
    il[ok2_c] = env.k2_inst3_t1[t, sw2_t[cjs][ok2_c]]
    fin_il = np.isfinite(il)
    r4_pt = np.full(len(cjs), -5, dtype=np.int16)
    r4_pt[fin_il & (il < -0.20)] = -14
    r4_pt[fin_il & (il > 0.0)] = 5
    r4_pt[fin_il & (il >= 0.50)] = 10

    bf_v = _f(env.v6_row("a_br_first_cov_s30", t))
    ip95 = _f(env.nf["ind_rep_p95"][t])
    r5_pt = (np.where(bf_v >= 0.90, 8, np.where(bf_v >= 0.46, 5, 0)) - np.where(ip95 >= 1.0, 8, 0)).astype(np.int16)

    ub60 = np.asarray(env.ex["us_bkt60"][t, cjs], dtype=np.float64)
    ub20 = np.asarray(env.nf["f_us_bkt_r20"][t, cjs], dtype=np.float64)
    us60 = np.asarray(env.ex["us_scis60"][t, cjs], dtype=np.float64)
    r6_pt = np.zeros(len(cjs), dtype=np.int16)
    m_ub60 = np.where(np.isfinite(ub60), ub60, -9.0) >= 0.10
    m_ub20 = (~m_ub60) & (np.where(np.isfinite(ub20), ub20, -9.0) >= 0.04)
    m_ubneg = (~m_ub60) & (~m_ub20) & np.isfinite(ub20) & (ub20 < 0.0)
    r6_pt[m_ub60] = 8
    r6_pt[m_ub20] = 4
    r6_pt[m_ubneg] = -10
    r6_pt[np.where(np.isfinite(us60), us60, -9.0) >= 0.10] += 4

    fsq = _f(env.nf["f_fh_sweet_qoq"][t])
    fc = _f(env.nf["fh_cnt"][t])
    pm = _f(env.nf["pm_prev4q_max"][t])
    dd = _f(env.ex["dd120"][t])
    m4 = _f(env.ex["mr40"][t])
    i20_f = np.where(fi20, i20, 0.0)
    dual_m = ((m4 >= 0.50) & (i20_f >= 0.70)) | ((fc <= 60.0) & (pm <= 2.0) & (dd <= -0.25))
    r7_pt = (np.where(fsq >= 0.983, 8, np.where(fsq >= 0.788, 4, 0)) + np.where(dual_m, 4, 0)).astype(np.int16)
    r7_boost = (np.where(fsq >= 0.983, 10, np.where(fsq >= 0.788, 6, 0)) + np.where(dual_m, 6, 0)).astype(np.int16)

    e20_v = _f(env.v6_row("d_is_20cm_elastic", t))
    wb_v = _f(env.v6_row("d_washout_bell_s20", t))
    is20 = env.is_20cm[cjs]
    r8_pt = (np.where(is20, 4, 0) + np.where(e20_v >= 0.83, 8, 0) + np.where(wb_v >= 0.78, 4, 0)).astype(np.int16)
    r8_boost = (np.where(is20, 6, 0) + np.where(e20_v >= 0.83, 10, 0) + np.where(wb_v >= 0.78, 6, 0)).astype(np.int16)

    dist = np.isfinite(il) & (il < 0.0)
    tier_hi = (fc >= 200.0) & (pm >= 3.0)
    tier_lo = (fc >= 120.0) & (pm >= 2.0) & (~tier_hi)
    r9_pt = np.where(dist & tier_hi, -8, np.where(dist & tier_lo, -4, 0)).astype(np.int16)
    r9_uncond = np.where((fc >= 200.0) & (pm >= 2.0), np.where(dist, -10, -6), r9_pt).astype(np.int16)

    xq_raw = env.v6_row("g_xq_surge_s20", t)[cjs]
    gb_raw = env.v6_row("g_gb_euph_s20", t)[cjs]
    lh_raw = env.v6_row("g_lhb_lhasa_crowd_s20", t)[cjs]
    xq_n = np.where(np.isfinite(xq_raw), xq_raw, 0.0)
    gb_n = np.where(np.isfinite(gb_raw), gb_raw, 0.0)
    lh_n = np.where(np.isfinite(lh_raw), lh_raw, 0.0)
    hmz = _f(env.nf["f_heat_mainline_z120"][t])
    sk = np.zeros(len(cjs), dtype=np.float64)
    sk[ok2_c] = env.k2_strk[t, sw2_t[cjs][ok2_c]]
    r10_raw = (
        np.where(xq_n >= 0.493, -24, np.where(xq_n >= 0.490, -10, 0))
        + np.where(gb_n >= 0.877, -18, np.where(gb_n >= 0.495, -6, 0))
        + np.where(lh_n >= 0.882, -24, np.where(lh_n >= 0.464, -8, 0))
        - np.where(sk > 0.0, 14, 0) - np.where(hmz >= 3.66, 6, 0) - np.where(np.isnan(xq_raw) & np.isnan(gb_raw), 10, 0)
    ).astype(np.int16)
    r10_pt = np.maximum(r10_raw, -16)
    r10_cap8 = np.maximum(r10_raw, -8)

    tot = e31.BASE_SCORE + r1_pt + r2_pt + r3_pt + r4_pt + r5_pt + r6_pt + r7_pt + r8_pt + r9_pt + r10_pt
    return pd.DataFrame({
        "j": cjs.astype(np.int32),
        "score": tot.astype(np.int16),
        "brk180": np.where(np.isfinite(bk18), bk18, 0.0),
        "pos180": np.where(np.isfinite(p18), p18, 0.0),
        "amt20_yi": np.round(amv, 2),
        "fh_cnt": fc,
        "sw2_inst_lead3_t1": il,
        "R1_cycle_180d": r1_pt, "R2_sw2_lead_liq": r2_pt, "R3_trend_vwap": r3_pt,
        "R4_inst_lead3_t1": r4_pt, "R5_broker_cov": r5_pt, "R6_us_mapping": r6_pt,
        "R7_chip_dual": r7_pt, "R8_20cm_washout": r8_pt, "R9_crowd_inst": r9_pt, "R10_anti_euph": r10_pt,
        "_r2_noamt": r2_base, "_r3_trim": r3_trim, "_r7_boost": r7_boost, "_r8_boost": r8_boost,
        "_r9_uncond": r9_uncond, "_r10_cap8": r10_cap8,
    })


def _sort_s3_df(df: pd.DataFrame, mode: str = "BASE") -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    if mode == "BASE":
        return out.sort_values(by=["score", "brk180", "amt20_yi", "j"], ascending=[False, False, False, True]).reset_index(drop=True)
    if mode == "TIER5_R8_R7_NOAMT":
        out["_tier"] = out["score"] // 5
        out["_r87"] = out["R8_20cm_washout"] + out["R7_chip_dual"]
        return out.sort_values(by=["_tier", "_r87", "brk180", "fh_cnt", "j"], ascending=[False, False, False, True, True]).reset_index(drop=True)
    if mode == "NOAMT_LOWFH":
        return out.sort_values(by=["score", "brk180", "fh_cnt", "j"], ascending=[False, False, True, True]).reset_index(drop=True)
    raise ValueError(mode)


def _apply_s3_variant(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    if variant == "BASE":
        return _sort_s3_df(out, "BASE")
    if variant == "OPT1_DROP_R2_AMT20":
        out["score"] = (out["score"] - out["R2_sw2_lead_liq"] + out["_r2_noamt"]).astype(np.int16)
        out["R2_sw2_lead_liq"] = out["_r2_noamt"]
        return _sort_s3_df(out, "BASE")
    if variant == "OPT2_TRIM_R3_VWAP":
        out["score"] = (out["score"] - out["R3_trend_vwap"] + out["_r3_trim"]).astype(np.int16)
        out["R3_trend_vwap"] = out["_r3_trim"]
        return _sort_s3_df(out, "BASE")
    if variant == "OPT3_BOOST_R8_R7":
        out["score"] = (out["score"] - out["R7_chip_dual"] - out["R8_20cm_washout"] + out["_r7_boost"] + out["_r8_boost"]).astype(np.int16)
        out["R7_chip_dual"] = out["_r7_boost"]
        out["R8_20cm_washout"] = out["_r8_boost"]
        return _sort_s3_df(out, "BASE")
    if variant == "OPT4_UNCOND_FH200_R9":
        out["score"] = (out["score"] - out["R9_crowd_inst"] + out["_r9_uncond"]).astype(np.int16)
        out["R9_crowd_inst"] = out["_r9_uncond"]
        return _sort_s3_df(out, "BASE")
    if variant == "OPT5_R10_CAP8":
        out["score"] = (out["score"] - out["R10_anti_euph"] + out["_r10_cap8"]).astype(np.int16)
        out["R10_anti_euph"] = out["_r10_cap8"]
        return _sort_s3_df(out, "BASE")
    if variant == "OPT6_RERANK_R8_R7":
        return _sort_s3_df(out, "TIER5_R8_R7_NOAMT")
    if variant == "OPT7_COMBO_2124":
        out["score"] = (
            out["score"] - out["R2_sw2_lead_liq"] + out["_r2_noamt"]
            - out["R3_trend_vwap"] + out["_r3_trim"]
            - out["R7_chip_dual"] + out["_r7_boost"]
            - out["R8_20cm_washout"] + out["_r8_boost"]
        ).astype(np.int16)
        out["R2_sw2_lead_liq"] = out["_r2_noamt"]
        out["R3_trend_vwap"] = out["_r3_trim"]
        out["R7_chip_dual"] = out["_r7_boost"]
        out["R8_20cm_washout"] = out["_r8_boost"]
        return _sort_s3_df(out, "NOAMT_LOWFH")
    raise ValueError(variant)


def _collect_s3_top20_obs(
    env: d21.S3V21Env,
    day_dfs: dict[int, pd.DataFrame],
    ts_list: list[int],
    ah: np.ndarray,
    ac_ff: np.ndarray,
    variant: str = "BASE",
) -> pd.DataFrame:
    rows: list[dict] = []
    for ts in ts_list:
        ent_t = ts + 1
        if ent_t >= env.T or ts not in day_dfs or day_dfs[ts].empty:
            continue
        df_v = _apply_s3_variant(day_dfs[ts], variant)
        js_all = df_v["j"].to_numpy(dtype=np.int32)
        buy_ok = np.asarray(env.nf["has_trade"][ent_t, js_all], bool) & np.asarray(env.nf["buyable_day"][ent_t, js_all], bool) & np.isfinite(env.nf["adj_open"][ent_t, js_all]) & (np.asarray(env.nf["adj_open"][ent_t, js_all]) > 0)
        df_v = df_v[buy_ok].iloc[:20].reset_index(drop=True)
        if df_v.empty:
            continue
        js = df_v["j"].to_numpy(dtype=np.int32)
        mfe_d = cm.compute_forward_mfe_vx(
            ent_t, ts, js, env.nf["has_trade"], env.nf["adj_open"], ah, ac_ff,
            env.nf["amount_yuan"], env.nf["amt20_yi"], env.T, horizons=(30, 60),
        )
        sig_ds = str(env.dates[ts])
        for k_i, row in enumerate(df_v.itertuples(index=False)):
            m30 = float(mfe_d["mfe30"][k_i])
            m60 = float(mfe_d["mfe60"][k_i])
            vx60 = float(mfe_d["vx60"][k_i])
            rec = {
                "signal_date": sig_ds, "j": int(row.j), "ticker": str(env.tickers[int(row.j)]),
                "rank": k_i + 1, "score": int(row.score), "brk180": float(row.brk180),
                "mfe30": round(m30, 3), "mfe60": round(m60, 3), "vol_x_60": round(vx60, 3),
                "td60": int(m60 >= 40.0 and vx60 >= 2.0),
                "amt20_yi": float(row.amt20_yi), "fh_cnt": float(row.fh_cnt),
                "sw2_inst_lead3_t1": float(row.sw2_inst_lead3_t1) if pd.notna(row.sw2_inst_lead3_t1) else np.nan,
                "pos180": float(row.pos180),
            }
            for rk_c in S3_RULE_COLS:
                rec[rk_c] = int(getattr(row, rk_c))
            rows.append(rec)
    return pd.DataFrame(rows)


def simulate_s3_from_cache(
    env: d21.S3V21Env,
    day_dfs: dict[int, pd.DataFrame],
    pit_names: dict,
    ah: np.ndarray,
    ac_ff: np.ndarray,
    d_lo: str = cm.TUNE_START,
    d_hi: str | None = None,
    thr: int = e31.ENTRY_THRESHOLD,
    variant: str = "BASE",
) -> pd.DataFrame:
    """Bit-exact fast S3 V2.1 simulator from cached daily candidate tables."""
    c_buy, c_sell = e31.cost_pair(30)
    t_start = int(np.searchsorted(env.dates, d_lo, side="left"))
    t_end = (int(np.searchsorted(env.dates, d_hi, side="right")) - 1) if d_hi else (env.T - 1)
    bear_on = env.g1b
    trades: list[dict] = []
    pos_cur: dict | None = None
    cooldown_until = -1

    for t in range(t_start, t_end + 1):
        ds_t = str(env.dates[t])
        ht_t = env.nf["has_trade"][t]
        ao_t = env.nf["adj_open"][t]
        ac_t = env.nf["adj_close"][t]
        ah_t = ah[t]

        if pos_cur is not None and pos_cur["exit_rsn"]:
            j = pos_cur["j"]
            sell_ok = bool(ht_t[j]) and bool(env.nf["sellable_day"][t, j]) and np.isfinite(ao_t[j]) and ao_t[j] > 0
            if sell_ok:
                px_x = float(ao_t[j])
                net_ret = (px_x * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                trades.append({**pos_cur["meta"], "exit_date": ds_t, "hold_days": int(t - pos_cur["ent_t"]), "ret": float(net_ret), "ret_pct": round(float(net_ret * 100.0), 2), "exit_reason": pos_cur["exit_rsn"], "exit_adj_px": round(px_x, 6)})
                pos_cur = None; cooldown_until = t + 1
            elif bool(ht_t[j]) and np.isfinite(ac_t[j]) and ac_t[j] > 0:
                cx = float(ac_t[j])
                hx = float(ah_t[j]) if np.isfinite(ah_t[j]) and ah_t[j] > 0 else cx
                pos_cur["prev_val"] = cx
                pos_cur["peak_h"] = max(pos_cur["peak_h"], hx / pos_cur["px_e"] - 1.0)
                if t == t_end:
                    net_ret = (cx * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                    trades.append({**pos_cur["meta"], "exit_date": ds_t, "hold_days": int(t - pos_cur["ent_t"]), "ret": float(net_ret), "ret_pct": round(float(net_ret * 100.0), 2), "exit_reason": pos_cur["exit_rsn"], "exit_adj_px": round(cx, 6)})
                    pos_cur = None
                continue

        if pos_cur is None and t >= cooldown_until and t > t_start and t < t_end and bool(bear_on[t - 1]):
            ts = t - 1
            if ts in day_dfs and not day_dfs[ts].empty:
                df_v = _apply_s3_variant(day_dfs[ts], variant)
                passing = df_v[df_v["score"] >= thr]
                if not passing.empty:
                    buy_t = env.nf["buyable_day"][t]
                    ac_ts = env.nf["adj_close"][ts]
                    r20_ts = env.nf["r20"][ts]
                    for rk_i, cand in enumerate(passing.iloc[:3].itertuples(index=False), 1):
                        j = int(cand.j)
                        if not (bool(ht_t[j]) and bool(buy_t[j]) and np.isfinite(ao_t[j]) and ao_t[j] > 0):
                            continue
                        px_e = float(ao_t[j])
                        gap = (px_e / float(ac_ts[j]) - 1.0) if (np.isfinite(ac_ts[j]) and ac_ts[j] > 0) else 0.0
                        if gap > 0.08 or (np.isfinite(r20_ts[j]) and float(r20_ts[j]) > 0.0 and gap > 0.05):
                            continue
                        cx = float(ac_t[j]) if (bool(ht_t[j]) and np.isfinite(ac_t[j]) and ac_t[j] > 0) else px_e
                        hx = float(ah_t[j]) if (bool(ht_t[j]) and np.isfinite(ah_t[j]) and ah_t[j] > 0) else cx
                        ds_sig = str(env.dates[ts]); c6 = str(env.codes[j])
                        mfe_d = cm.compute_forward_mfe_vx(t, ts, np.array([j]), env.nf["has_trade"], env.nf["adj_open"], ah, ac_ff, env.nf["amount_yuan"], env.nf["amt20_yi"], env.T, horizons=(20, 30, 40, 60))
                        pos_cur = {
                            "j": j, "ent_t": t, "px_e": px_e, "prev_val": cx,
                            "peak_g": cx / px_e - 1.0, "peak_h": hx / px_e - 1.0, "exit_rsn": "",
                            "meta": {
                                "j": j, "code": c6, "ticker": str(env.tickers[j]),
                                "name": cm.lookup_pit_name(c6, ds_sig, pit_names, str(env.tickers[j])),
                                "signal_date": ds_sig, "entry_date": ds_t, "year": int(ds_t[:4]),
                                "pick_rank": rk_i, "score": int(cand.score), "entry_adj_px": round(px_e, 6),
                                "mfe_h_20": round(float(mfe_d["mfe20"][0]), 2), "mfe_h_30": round(float(mfe_d["mfe30"][0]), 2),
                                "mfe_h_40": round(float(mfe_d["mfe40"][0]), 2), "mfe_h_60": round(float(mfe_d["mfe60"][0]), 2),
                                "vol_x_40": round(float(mfe_d["vx40"][0]), 2), "vol_x_60": round(float(mfe_d["vx60"][0]), 2),
                            },
                        }
                        break
            continue

        if pos_cur is not None and not pos_cur["exit_rsn"]:
            j = pos_cur["j"]
            gv_flag = bool(env.nf["gov_block"][t, j])
            if bool(ht_t[j]) and np.isfinite(ac_t[j]) and ac_t[j] > 0:
                cx = float(ac_t[j])
                hx = float(ah_t[j]) if np.isfinite(ah_t[j]) and ah_t[j] > 0 else cx
                pos_cur["prev_val"] = cx
                pos_cur["peak_g"] = max(pos_cur["peak_g"], cx / pos_cur["px_e"] - 1.0)
                pos_cur["peak_h"] = max(pos_cur["peak_h"], hx / pos_cur["px_e"] - 1.0)
                hd = t - pos_cur["ent_t"]
                m_v, sl_v = float(env.nf["ma20"][t, j]), float(env.nf["ma20_slope5"][t, j])
                cur_ret = cx / pos_cur["px_e"] - 1.0
                if gv_flag:
                    pos_cur["exit_rsn"] = "NOFIN_GOV_EXIT"
                elif not bool(bear_on[t]):
                    pos_cur["exit_rsn"] = "BEAR_GATE_OFF"
                elif hd >= 1 and pos_cur["peak_h"] >= e31.LOCKED_BE_TRIG and cur_ret <= 0.0:
                    pos_cur["exit_rsn"] = "BREAKEVEN_GUARD"
                elif hd >= e31.LOCKED_MIN_HOLD and np.isfinite(m_v) and np.isfinite(sl_v) and cx < m_v and sl_v < 0.0:
                    pos_cur["exit_rsn"] = "MA20_SLOPE_NEG"
                elif pos_cur["peak_g"] >= 0.40 and hd >= 5:
                    rl_v = e31._fin(env.nf["retail_lag_pct"][t, j], 0.0)
                    xq_v = e31._fin(env.ex["xq_surge"][t, j], 0.0)
                    x5_v = e31._fin(env.ex["xq_cnt5"][t, j], 0.0)
                    am_v = e31._fin(env.nf["amt_ratio20"][t, j], 0.0)
                    up_v = e31._fin(env.nf["upsh_1d"][t, j], 0.0)
                    r1_v = e31._fin(env.nf["r1"][t, j], 0.0)
                    if (rl_v >= 0.85 and xq_v >= 2.5 and x5_v >= 3.0) or (am_v >= 2.5 and up_v >= 0.40 and r1_v < 0.0):
                        pos_cur["exit_rsn"] = "CLIMAX_CIRCUIT"
                elif hd >= e31.LOCKED_MAX_HOLD:
                    pos_cur["exit_rsn"] = f"MAX_HOLD_{e31.LOCKED_MAX_HOLD}"
            elif gv_flag:
                pos_cur["exit_rsn"] = "NOFIN_GOV_EXIT"

            if t == t_end and pos_cur is not None:
                px_eod = float(pos_cur["prev_val"])
                net_ret = (px_eod * (1.0 - c_sell)) / (pos_cur["px_e"] * (1.0 + c_buy)) - 1.0
                trades.append({**pos_cur["meta"], "exit_date": ds_t, "hold_days": int(t - pos_cur["ent_t"]), "ret": float(net_ret), "ret_pct": round(float(net_ret * 100.0), 2), "exit_reason": pos_cur["exit_rsn"] or "EOD_OPEN", "exit_adj_px": round(px_eod, 6)})
                pos_cur = None

    return pd.DataFrame(trades)


def run_s3_all(out_dir: Path) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    env = d21.S3V21Env(cm.CACHE_NF_FULL, S3_EXTRA_FULL, cm.CUTOFF_DATE)
    pit_names = cm.load_pit_names(cm.CUTOFF_DATE)
    ah = np.load(cm.CACHE_NF_FULL / "adj_high.npy", mmap_mode="r")[env.i0:env.i1]
    ac_raw = np.asarray(env.nf["adj_close"], dtype=np.float32)
    ht_raw = np.asarray(env.nf["has_trade"], dtype=bool)
    ac_ff = np.full((env.T, env.N), np.nan, dtype=np.float32)
    for c0 in range(0, env.N, 800):
        c1 = min(env.N, c0 + 800)
        ac_ff[:, c0:c1] = pd.DataFrame(np.where(ht_raw[:, c0:c1] & (ac_raw[:, c0:c1] > 0), ac_raw[:, c0:c1], np.nan).astype(np.float32)).ffill().to_numpy(np.float32)
    del ac_raw, ht_raw

    d2i = {str(d): i for i, d in enumerate(env.dates)}
    tr_ref = pd.read_csv(cm.S3_V21_DIR / "trades_2021_2026.csv")

    # Precompute daily component DataFrames on all g1b-on days
    day_dfs_sec: dict[int, pd.DataFrame] = {}
    for ts in np.flatnonzero(env.g1b):
        if int(ts) + 1 < env.T:
            day_dfs_sec[int(ts)] = _score_s3_components_day(env, int(ts), require_sector=True)

    tr_sim_base = simulate_s3_from_cache(env, day_dfs_sec, pit_names, ah, ac_ff, cm.TUNE_START, None, e31.ENTRY_THRESHOLD, "BASE")
    assert len(tr_sim_base) == len(tr_ref) == 32, f"S3 parity len mismatch: {len(tr_sim_base)} vs {len(tr_ref)}"
    assert list(tr_sim_base["ticker"]) == list(tr_ref["ticker"]) and list(tr_sim_base["signal_date"]) == list(tr_ref["signal_date"]), "S3 parity mismatch!"

    # --- MODULE 1: S3 Top-20 Attribution ---
    td_ts = [d2i[str(d)] for d in tr_sim_base["signal_date"]]
    last_t, ck_ts = -999, []
    for ts in range(env.T - 1):
        if bool(env.g1b[ts]) and (ts - last_t >= 20):
            ck_ts.append(ts); last_t = ts
    day_dfs_broad = {ts: _score_s3_components_day(env, ts, require_sector=False) for ts in ck_ts}

    obs_td = _collect_s3_top20_obs(env, day_dfs_sec, td_ts, ah, ac_ff, "BASE")
    obs_ck_fnl = _collect_s3_top20_obs(env, day_dfs_sec, ck_ts, ah, ac_ff, "BASE")
    obs_ck_brd = _collect_s3_top20_obs(env, day_dfs_broad, ck_ts, ah, ac_ff, "BASE")

    extra_cols = ["score", "brk180", "amt20_yi", "fh_cnt", "sw2_inst_lead3_t1", "pos180"]
    m1_rows = (
        cm.summarize_top20_table(obs_td, "S3_主升浪", "TRADE_DAYS_FUNNEL", S3_RULE_COLS, extra_cols)
        + cm.summarize_top20_table(obs_ck_fnl, "S3_主升浪", "CKPT_20D_FUNNEL", S3_RULE_COLS, extra_cols)
        + cm.summarize_top20_table(obs_ck_brd, "S3_主升浪", "CKPT_20D_BROAD", S3_RULE_COLS, extra_cols)
    )

    # --- MODULE 2: S3 5Y Inst20 / Inst50 Leader Gap & Forensic Autopsy ---
    elig_base = (
        np.asarray(env.nf["has_trade"], bool) & np.asarray(env.nf["tradable_T"], bool)
        & (~np.asarray(env.nf["is_st"], bool)) & (~np.asarray(env.nf["gov_block"], bool))
        & (np.asarray(env.nf["days_listed"], np.int32) >= e31.LOCKED_MIN_DL)
        & (np.asarray(env.nf["close_raw"], np.float32) >= 1.2)
        & (np.asarray(env.nf["amt20_yi"], np.float32) >= 2.0) & env.non_bj[None, :]
    )

    broad_cache_m2: dict[int, pd.DataFrame] = {}
    def _classify_s3(ts: int, ent_t: int, bj: int, our_j: int) -> dict:
        if bj == our_j:
            return {"bucket": "0_CAPTURED_TOP1", "score": int(day_dfs_sec[ts].loc[day_dfs_sec[ts]["j"] == bj, "score"].iloc[0]), "rank_funnel": 1, "rank_broad": 1, "detail": "已捕获为本期第一顺位"}
        if ts not in broad_cache_m2:
            broad_cache_m2[ts] = _sort_s3_df(_score_s3_components_day(env, ts, require_sector=False), "BASE")
        df_b = broad_cache_m2[ts]
        buy_b = np.asarray(env.nf["has_trade"][ent_t, df_b["j"].to_numpy()], bool) & np.asarray(env.nf["buyable_day"][ent_t, df_b["j"].to_numpy()], bool) & (np.asarray(env.nf["adj_open"][ent_t, df_b["j"].to_numpy()]) > 0)
        df_b_buy = df_b[buy_b].reset_index(drop=True)
        rk_brd_m = df_b_buy.index[df_b_buy["j"] == bj].tolist()
        rk_brd = int(rk_brd_m[0] + 1) if rk_brd_m else -1

        df_s = _sort_s3_df(day_dfs_sec[ts], "BASE") if ts in day_dfs_sec else pd.DataFrame()
        rk_fnl = -1
        in_sec = False
        if not df_s.empty:
            in_sec = bool((df_s["j"] == bj).any())
            buy_s = np.asarray(env.nf["has_trade"][ent_t, df_s["j"].to_numpy()], bool) & np.asarray(env.nf["buyable_day"][ent_t, df_s["j"].to_numpy()], bool) & (np.asarray(env.nf["adj_open"][ent_t, df_s["j"].to_numpy()]) > 0)
            df_s_buy = df_s[buy_s].reset_index(drop=True)
            rk_f_m = df_s_buy.index[df_s_buy["j"] == bj].tolist()
            rk_fnl = int(rk_f_m[0] + 1) if rk_f_m else -1

        row_b = df_b[df_b["j"] == bj]
        sc_v = int(row_b["score"].iloc[0]) if len(row_b) else -999
        buy_ok = bool(env.nf["buyable_day"][ent_t, bj])
        pac_v = float(env.nf["adj_close"][ts, bj]) if np.isfinite(env.nf["adj_close"][ts, bj]) else 0.0
        gap_pct = (float(env.nf["adj_open"][ent_t, bj]) / pac_v - 1.0) * 100.0 if pac_v > 0 else 0.0
        r20_v = float(env.nf["r20"][ts, bj]) if np.isfinite(env.nf["r20"][ts, bj]) else 0.0
        gap_blk = bool(gap_pct > 8.0 or (r20_v > 0.0 and gap_pct > 5.0))
        k2 = int(env.nf["sw2"][ts, bj]); k3 = int(env.nf["sw3"][ts, bj])
        sw2_nm = env.sw2_names[k2] if 0 <= k2 < env.K2 else "未知"
        rk20_2 = int(env.sw2_rk20_fast[ts, k2]) if 0 <= k2 < env.K2 else 999
        rk20_3 = int(env.sw3_rk20[ts, k3]) if 0 <= k3 < env.K3 else 999
        bd_str = f"sc={sc_v},R2={int(row_b['R2_sw2_lead_liq'].iloc[0]):+d},R3={int(row_b['R3_trend_vwap'].iloc[0]):+d},R8={int(row_b['R8_20cm_washout'].iloc[0]):+d},R10={int(row_b['R10_anti_euph'].iloc[0]):+d}" if len(row_b) else "未过基础闸"

        if not buy_ok:
            return {"bucket": "D_HARD_FILTER_BLOCKED", "score": sc_v, "rank_funnel": rk_fnl, "rank_broad": rk_brd, "detail": f"次日一字涨停不可买; {bd_str}"}
        if in_sec and 1 <= rk_fnl <= 20:
            if rk_fnl <= 3 and gap_blk:
                return {"bucket": "D_HARD_FILTER_BLOCKED", "score": sc_v, "rank_funnel": rk_fnl, "rank_broad": rk_brd, "detail": f"板块池第{rk_fnl}名但高开{gap_pct:+.1f}%触红线被跳过; {bd_str}"}
            return {"bucket": "A_IN_TOP20_RANK_OR_THR", "score": sc_v, "rank_funnel": rk_fnl, "rank_broad": rk_brd, "detail": f"板块池第{rk_fnl}名(门槛100); {bd_str}"}
        if in_sec and rk_fnl > 20:
            return {"bucket": "B_IN_FUNNEL_BELOW_TOP20", "score": sc_v, "rank_funnel": rk_fnl, "rank_broad": rk_brd, "detail": f"板块池第{rk_fnl}名跌出前20; {bd_str}"}
        return {"bucket": "C_SECTOR_FUNNEL_MISS", "score": sc_v, "rank_funnel": -1, "rank_broad": rk_brd, "detail": f"SW2[{sw2_nm}]rk20={rk20_2}/SW3 rk20={rk20_3}未进快闸(全池排#{rk_brd}); {bd_str}"}

    tr_5y = tr_sim_base[tr_sim_base["signal_date"] >= cm.FIVE_Y_START].copy().reset_index(drop=True)
    gap_df_s3 = cm.eval_inst_leader_gaps(
        tr_5y, 60, env.dates, env.tickers, env.codes, env.nf["sw1"], env.nf["sw2"],
        env.sw1_names, env.sw2_names, elig_base, env.nf["fh_cnt"], env.nf["pm_prev4q_max"],
        env.nf["has_trade"], env.nf["sellable_day"], env.nf["adj_open"], ah, ac_ff,
        env.nf["amount_yuan"], env.nf["amt20_yi"], pit_names, _classify_s3,
    )

    # --- MODULE 3: S3 2021-2024 Locked Optimization & Zero-Peek 2025-2026 Blind Test ---
    variants_spec = [
        ("S3_V21_BASE", "V2.1锁定基准(T100)", "BASE", 100),
        ("S3_OPT1_DROP_R2_AMT20", "删R2大成交额加分(+3/+5)+21至24校准门槛", "OPT1_DROP_R2_AMT20", None),
        ("S3_OPT2_TRIM_R3_VWAP", "降权R3均线与VWAP(+8/+6改为+5/+3)+21至24校准门槛", "OPT2_TRIM_R3_VWAP", None),
        ("S3_OPT3_BOOST_R8_R7", "加权R8弹性洗盘与R7筹码甜区(+2分/档)+21至24校准门槛", "OPT3_BOOST_R8_R7", None),
        ("S3_OPT4_UNCOND_FH200_R9", "增设无条件高抱团扣分(fh>=200扣6)+21至24校准门槛", "OPT4_UNCOND_FH200_R9", None),
        ("S3_OPT5_R10_CAP8", "放宽R10情绪上限至-8+21至24校准门槛", "OPT5_R10_CAP8", None),
        ("S3_OPT6_RERANK_R8_R7", "纯重排(T100不变): 5分同档按R8+R7优先并去amt20抢位", "OPT6_RERANK_R8_R7", 100),
        ("S3_OPT7_COMBO_2124", "组合(删R2成交额+降R3+增R8/R7+低fh抢位)+21至24校准门槛", "OPT7_COMBO_2124", None),
    ]

    ablation_rows: list[dict] = []
    for vid, vdesc, vkey, fixed_thr in variants_spec:
        if fixed_thr is not None:
            cal_thr = fixed_thr
            cal_note = f"fixed={cal_thr}"
        else:
            best_key, cal_thr, grid_info = None, 100, []
            for th_try in range(90, 113):
                tr_try = simulate_s3_from_cache(env, day_dfs_sec, pit_names, ah, ac_ff, cm.TUNE_START, cm.TUNE_END, th_try, vkey)
                ns_try = cm.summarize_north_star(tr_try, cm.TUNE_START, cm.TUNE_END)
                nt = ns_try["n_trades"]
                if 16 <= nt <= 23:
                    key = (ns_try["mfe60_ge40_vol2x_pct"], ns_try["med_mfe60_pct"], -abs(nt - 19))
                    grid_info.append((th_try, nt, ns_try["mfe60_ge40_vol2x_pct"], ns_try["med_mfe60_pct"]))
                    if best_key is None or key > best_key:
                        best_key = key; cal_thr = th_try
            cal_note = f"21_24_cal_T{cal_thr} from {len(grid_info)} valid grid pts"

        tr_full_v = simulate_s3_from_cache(env, day_dfs_sec, pit_names, ah, ac_ff, cm.TUNE_START, None, cal_thr, vkey)
        td_v = [d2i[str(d)] for d in tr_full_v["signal_date"]]
        obs_td_v = _collect_s3_top20_obs(env, day_dfs_sec, td_v, ah, ac_ff, vkey)
        obs_ck_v = _collect_s3_top20_obs(env, day_dfs_sec, ck_ts, ah, ac_ff, vkey)
        t20_td_sum = {r["period"]: r for r in cm.summarize_top20_table(obs_td_v, "S3", "TD", [], []) if r["record_kind"] == "RANK_SUMMARY"}
        t20_ck_sum = {r["period"]: r for r in cm.summarize_top20_table(obs_ck_v, "S3", "CK", [], []) if r["record_kind"] == "RANK_SUMMARY"}

        tr_5y_v = tr_full_v[tr_full_v["signal_date"] >= cm.FIVE_Y_START].copy().reset_index(drop=True)
        gap_v = cm.eval_inst_leader_gaps(
            tr_5y_v, 60, env.dates, env.tickers, env.codes, env.nf["sw1"], env.nf["sw2"],
            env.sw1_names, env.sw2_names, elig_base, env.nf["fh_cnt"], env.nf["pm_prev4q_max"],
            env.nf["has_trade"], env.nf["sellable_day"], env.nf["adj_open"], ah, ac_ff,
            env.nf["amount_yuan"], env.nf["amt20_yi"], pit_names, _classify_s3,
        )

        for seg_nm, p_t20, d0, d1 in [
            ("IS_2021_2024", "2021_2024", cm.TUNE_START, cm.TUNE_END),
            ("OOS_2025_2026", "2025_2026", cm.BLIND_START, cm.CUTOFF_DATE),
            ("FIVE_Y_2022_2026", "2022_2026", cm.FIVE_Y_START, cm.CUTOFF_DATE),
        ]:
            ns = cm.summarize_north_star(tr_full_v, d0, d1)
            td_s = t20_td_sum.get(p_t20, {})
            ck_s = t20_ck_sum.get(p_t20, {})
            g_sub = gap_v[(gap_v["signal_date"] >= d0) & (gap_v["signal_date"] <= d1)] if not gap_v.empty else pd.DataFrame()
            ablation_rows.append({
                "strategy": "S3_主升浪", "variant_id": vid, "description": vdesc,
                "thr": cal_thr, "cal_note": cal_note, "segment": seg_nm,
                **ns,
                "td_top20_rho_rank_mfe60": td_s.get("mean_rho_rank_mfe60"),
                "td_top20_rho_score_mfe60": td_s.get("mean_rho_score_mfe60"),
                "td_top5_minus_r6_20_med_mfe60_pp": td_s.get("top5_minus_r6_20_med_mfe60_pp"),
                "ck_top20_rho_rank_mfe60": ck_s.get("mean_rho_rank_mfe60"),
                "ck_top5_minus_r6_20_td60_pp": ck_s.get("top5_minus_r6_20_td60_pp"),
                "inst20_hold_med_gap_top1_pp": round(float(g_sub["inst20_hold_gap_top1_mfe_pp"].median()), 2) if len(g_sub) else None,
                "inst20_hold_med_pctile": round(float(g_sub["inst20_hold_our_mfe_pctile"].median()), 2) if len(g_sub) else None,
                "inst50_hold_med_gap_top1_pp": round(float(g_sub["inst50_hold_gap_top1_mfe_pp"].median()), 2) if len(g_sub) else None,
            })

    cm.close_mm(ah)
    del ac_ff, elig_base, day_dfs_sec, day_dfs_broad, broad_cache_m2
    env.close()
    gc.collect()

    pd.DataFrame(m1_rows).to_csv(out_dir / "s3_top20_attr.csv", index=False, encoding="utf-8-sig")
    gap_df_s3.to_csv(out_dir / "inst_leader_gap_s3.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ablation_rows).to_csv(out_dir / "s3_opt_ablation.csv", index=False, encoding="utf-8-sig")
    meta = {"rss_mb": cm.rss_mb(), "elapsed_sec": round(time.time() - t0, 1), "n_5y_trades": int(len(gap_df_s3))}
    (out_dir / "s3_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    assert meta["rss_mb"] < 1800.0, f"S3 worker RSS exceeded 1.8 GB: {meta['rss_mb']}"
    print(f"[S3 Worker] Done in {meta['elapsed_sec']}s RSS={meta['rss_mb']} MB")


if __name__ == "__main__":
    run_s3_all(Path(sys.argv[1]))
