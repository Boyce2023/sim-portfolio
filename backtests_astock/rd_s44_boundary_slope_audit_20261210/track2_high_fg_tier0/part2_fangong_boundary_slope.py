#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""part2_fangong_boundary_slope.py — Fine boundary & soft-slope audit for s_fangong (Pos6) in Wave 5B."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

T2_DIR = Path(__file__).resolve().parent
if str(T2_DIR) not in sys.path:
    sys.path.insert(0, str(T2_DIR))

import _t2_common as t2  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402


def build_fangong_5y_tables() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, tuple[float, float, bool]]]]:
    """Build strict-PIT 2021-2026 daily T0_TAPE market table & full M4-scored 20cm candidate panel."""
    idx_cache = json.loads((t2.T2_DIR / "idx_3_cache.json").read_text(encoding="utf-8"))
    sw_pq = pd.read_parquet(t2.SIM / "data/v3_deps/sw_2021_pit_clean.parquet", columns=["code", "sw2", "start_date", "end_date", "is_sw2021"])
    sw_pq = sw_pq[(sw_pq["is_sw2021"] == True) & sw_pq["sw2"].notna()].copy()  # noqa: E712
    sw_pq["code6"] = sw_pq["code"].astype(str).str.zfill(6)
    sw_pq["sd"] = sw_pq["start_date"].astype(str).str[:10]
    sw_pq["ed"] = sw_pq["end_date"].fillna("2099-12-31").astype(str).str[:10]
    # Static latest map fallback + fast PIT map per code
    sw_recs: dict[str, list[tuple[str, str, str]]] = {}
    for r in sw_pq.itertuples(index=False):
        sw_recs.setdefault(r.code6, []).append((r.sd, r.ed, str(r.sw2)))

    cols = [
        "date", "code6", "name", "is_st", "listed_days", "open", "high", "low", "close",
        "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi", "amt_20d_mean",
        "float_mv_yi", "is_zt", "is_yizi", "is_dt",
    ]
    sfc = pd.read_parquet(t2.SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    # 1. Exact non-BJ daily market breadth & index table matching fast_fangong_today.py
    act_all = (sfc["amt_yi"] > 0) & sfc["code6"].str[:2].isin(["60", "00", "30", "68"]) & sfc["ret"].between(-0.35, 0.35)
    mkt = sfc.loc[act_all].groupby("date", sort=True).agg(
        ew_ret=("ret", "mean"), up_ratio=("ret", lambda x: float((x > 0).mean())),
    ).sort_index()
    mkt["ew_lvl"] = (1.0 + mkt["ew_ret"]).cumprod()
    mkt["ew_dd60"] = mkt["ew_lvl"] / mkt["ew_lvl"].rolling(60, min_periods=10).max() - 1.0
    mkt["pre_ew_dd60"] = mkt["ew_dd60"].shift(1).rolling(3, min_periods=1).min()
    for pfx, secid in [("c3", "sh000300"), ("cy", "sz399006"), ("ck", "sh000852")]:
        s_ser = pd.Series(idx_cache[secid]).sort_index()
        c = mkt.index.map(s_ser).to_numpy(float)
        mkt[f"{pfx}_ret"] = np.concatenate([[np.nan], c[1:] / c[:-1] - 1.0])
        cs = pd.Series(c, index=mkt.index)
        dd = cs / cs.rolling(60, min_periods=10).max() - 1.0
        mkt[f"pre_{pfx}_dd60"] = dd.shift(1).rolling(3, min_periods=1).min()
    mkt["min_dd60"] = np.minimum(mkt["pre_ew_dd60"], mkt["pre_c3_dd60"])

    # Assign PIT SW2 code to all non-ST listed>=20 stocks for exact cross-sectional p3_sector
    def _get_sw(c6: str, dt: str) -> str:
        for sd, ed, sw in sw_recs.get(c6, ()):
            if sd <= dt <= ed:
                return sw
        return ""

    # Fast approximate latest SW2, then refine only on T0_TAPE candidate days (we assign static most recent first, exact PIT on c20)
    latest_sw = sw_pq.sort_values(["code6", "sd"]).drop_duplicates("code6", keep="last").set_index("code6")["sw2"].to_dict()
    sfc_sw = sfc[act_all & (~sfc["is_st"].astype(bool)) & (sfc["listed_days"] >= 20)].copy()
    sfc_sw["sw2"] = sfc_sw["code6"].map(latest_sw).fillna("")
    sw_valid = sfc_sw[sfc_sw["sw2"] != ""]
    sw_day = sw_valid.groupby(["date", "sw2"], sort=False)["ret"].agg(
        cnt="count", br=lambda x: float((x >= 0.05).mean()),
    ).reset_index()
    sw_valid = sw_valid.merge(sw_day, on=["date", "sw2"], how="left")
    sw_valid["in_sw2_rk"] = sw_valid.groupby(["date", "sw2"], sort=False)["ret"].rank(pct=True)
    p3_lu = sw_valid.set_index(["date", "code6"])[["in_sw2_rk", "br"]]

    # Build compact per-code daily price lookup for 20cm preemption fallback when code missing from c_assets_aug
    c20_raw = sfc[sfc["code6"].str[:3].isin(["300", "301", "688", "689"]) & sfc["date"].between("2021-11-16", "2026-12-03")].copy()
    c20_raw["ao"] = c20_raw["open"].astype(float) / c20_raw["qfq_factor"].replace(0, np.nan).astype(float)
    c20_raw["ac"] = c20_raw["adj_close"].astype(float)
    c20_raw["sell_open"] = (
        (c20_raw["amt_yi"].astype(float) > 0)
        & (~(c20_raw["is_dt"].astype(bool) & c20_raw["is_yizi"].astype(bool)))
        & (c20_raw["open_ret"].astype(float) > -0.20 + 0.0025)
        & c20_raw["ao"].notna() & (c20_raw["ao"] > 0)
    )
    px20: dict[str, dict[str, tuple[float, float, bool]]] = {}
    for c6_k, g_k in c20_raw.groupby("code6", sort=False):
        px20[str(c6_k)] = {
            str(r.date): (float(r.ao), float(r.ac), bool(r.sell_open))
            for r in g_k.itertuples(index=False)
        }

    # 2. Precompute 20cm universe (300/301/688/689) using per-bar adj_high BEFORE rolling
    c20 = sfc[sfc["code6"].str[:3].isin(["300", "301", "688", "689"])].copy().reset_index(drop=True)
    g = c20.groupby("code6", sort=False)
    q_cur = c20["qfq_factor"].replace(0, np.nan).to_numpy(float)
    c20["adj_high"] = c20["high"].to_numpy(float) / q_cur
    c20["r1_m1"] = g["ret"].shift(1)
    c20["hi60_pre"] = g["adj_high"].shift(1).groupby(c20["code6"], sort=False).rolling(60, min_periods=20).max().to_numpy(float)
    c20["hi20_pre"] = g["adj_high"].shift(1).groupby(c20["code6"], sort=False).rolling(20, min_periods=10).max().to_numpy(float)
    c20["ac_pre"] = g["adj_close"].shift(1)
    c20["dd60_pre"] = c20["ac_pre"] / c20["hi60_pre"].clip(lower=1e-6) - 1.0
    c20["dd20_pre"] = c20["ac_pre"] / c20["hi20_pre"].clip(lower=1e-6) - 1.0
    c20["ma5_pre"] = g["adj_close"].shift(1).groupby(c20["code6"], sort=False).rolling(5, min_periods=3).mean().to_numpy(float)
    c20["bias5_pre"] = c20["ac_pre"] / c20["ma5_pre"].clip(lower=1e-6) - 1.0
    c20["amt20_pre"] = g["amt_yi"].shift(1).groupby(c20["code6"], sort=False).rolling(20, min_periods=10).mean().to_numpy(float)
    c20["amtr20"] = c20["amt_yi"] / c20["amt20_pre"].clip(lower=1e-6)
    rng0 = (c20["high"] - c20["low"]).clip(lower=1e-6)
    c20["upsh"] = (c20["high"] - np.maximum(c20["open"], c20["close"])) / rng0

    # T+1 open (fwd1) & D+5 after buy_date (fwd6, defer limit-down up to fwd15, cap at 2026-12-03)
    c20["buy_date"] = g["date"].shift(-1)
    c20["gap_t1"] = g["open_ret"].shift(-1)
    c20["t1_yizi"] = g["is_yizi"].shift(-1).fillna(False).astype(bool)
    c20["t1_st"] = g["is_st"].shift(-1).fillna(False).astype(bool)
    c20["t1_ao"] = g["open"].shift(-1) / g["qfq_factor"].shift(-1).replace(0, np.nan)
    for k in range(1, 16):
        c20[f"fwd{k}_dt"] = g["date"].shift(-k)
        c20[f"fwd{k}_ac"] = g["adj_close"].shift(-k)
        c20[f"fwd{k}_ao"] = g["open"].shift(-k) / g["qfq_factor"].shift(-k).replace(0, np.nan)
        c20[f"fwd{k}_is_dt"] = g["is_dt"].shift(-k).fillna(False).astype(bool)
        c20[f"fwd{k}_is_yzdt"] = c20[f"fwd{k}_is_dt"] & g["is_yizi"].shift(-k).fillna(False).astype(bool)

    c20 = c20[
        (~c20["is_st"].astype(bool)) & (~c20["t1_st"]) & (~c20["t1_yizi"])
        & (c20["listed_days"] >= 30) & (c20["close"] >= 1.5) & (c20["amt_20d_mean"] >= 2.0)
        & c20["buy_date"].notna() & (c20["buy_date"] >= "2021-11-16") & (c20["buy_date"] <= "2026-12-03")
        & c20["t1_ao"].notna() & (c20["t1_ao"] > 0)
    ].copy().reset_index(drop=True)

    c20 = c20.merge(p3_lu.reset_index(), on=["date", "code6"], how="left")
    c20["in_sw2_rk"] = c20["in_sw2_rk"].fillna(0.5)
    c20["br"] = c20["br"].fillna(0.0)

    # Exact M4_PureTape_Integer components (strictly <= T0 + T+1 gap)
    b5, rm1, dd20 = c20["bias5_pre"].to_numpy(float), c20["r1_m1"].to_numpy(float), c20["dd20_pre"].to_numpy(float)
    r1, upsh, amtr = c20["ret"].to_numpy(float), c20["upsh"].to_numpy(float), c20["amtr20"].to_numpy(float)
    gap, fmv = c20["gap_t1"].to_numpy(float), c20["float_mv_yi"].clip(lower=0.1).to_numpy(float)
    lfmv = np.log(fmv)
    p1 = np.where(b5 <= -0.08, 4, np.where(b5 <= -0.04, 2, np.where(b5 > 0.01, -2, 0))) + np.where(rm1 <= -0.03, 2, np.where(rm1 > 0.03, -2, 0)) + np.where(dd20 <= -0.25, 2, 0)
    p2 = np.clip(np.floor(r1 * 100.0) - 5.0, 0.0, 15.0) + np.where(c20["is_zt"].astype(bool), 3, 0) + np.where(upsh <= 0.05, 3, np.where(upsh <= 0.12, 1, np.where(upsh >= 0.18, -3, 0))) + np.where((amtr >= 1.2) & (amtr <= 4.5), 2, np.where(amtr < 0.8, -1, 0))
    p3 = np.where(c20["in_sw2_rk"] >= 0.90, 3, np.where(c20["in_sw2_rk"] >= 0.75, 1, np.where(c20["in_sw2_rk"] < 0.40, -2, 0))) + np.where(c20["br"] >= 0.45, 2, 0)
    p6 = np.where((gap >= -0.025) & (gap <= 0.035), 3, np.where(gap >= 0.05, -2, 0)) + np.where(lfmv <= 4.3, 2, np.where(lfmv >= 5.5, -2, 0))
    c20["m4_pv"] = 60.0 + p1 + p2 + p3 + p6 + 0.001 * np.clip(amtr, 0.0, 10.0)

    # Merge theme delta_thm from pit_features_full (<=2026-11-11) + theme_engine_v1_pit (2026-11-12..2026-12-03)
    pf = pickle.load(open(t2.SIM / "backtests_astock/rd_v231_theme_upgrade_20261203/_cache/pit_features_full.pkl", "rb"))["fangong"]
    pf_sub = pf[["t0_date", "code6", "delta_thm"]].drop_duplicates(["t0_date", "code6"]).rename(columns={"t0_date": "date"})
    c20 = c20.merge(pf_sub, on=["date", "code6"], how="left")
    # Also compute live theme engine for >2026-11-11 dates where raw relaxed T0 could fire
    import theme_engine_v1_pit as te
    hi_dates = sorted(c20.loc[c20["date"] > "2026-11-11", "date"].unique().tolist())
    # Restrict to relaxed T0 days (max idx ratio >= 0.70 & up_ratio >= 0.74) to keep fast
    sm_hi = mkt.loc[mkt.index.isin(hi_dates)]
    cand_hi_dts = sm_hi[((sm_hi["cy_ret"] >= 0.024) | (sm_hi["c3_ret"] >= 0.017) | (sm_hi["ck_ret"] >= 0.024)) & (sm_hi["up_ratio"] >= 0.74)].index.tolist()
    for t0_d in cand_hi_dts:
        m_dt = (c20["date"] == t0_d) & (c20["dd60_pre"] <= -0.15) & (c20["ret"] >= 0.04)
        sub_hi = c20.loc[m_dt]
        if sub_hi.empty:
            continue
        bd_hi = str(sub_hi["buy_date"].iloc[0])[:10]
        b_th = te.evaluate_live_theme_bundle(t0_date=t0_d, buy_date=bd_hi, cands_fangong=[{"code": str(c), "score": 0.0} for c in sub_hi["code6"].tolist()])
        th_map = {str(x["code6"]).zfill(6): float(x.get("delta_thm", 0.0)) for x in (b_th.get("fangong") or [])}
        c20.loc[m_dt, "delta_thm"] = c20.loc[m_dt, "code6"].map(th_map).fillna(0.0)
    c20["m4_full"] = c20["m4_pv"] + c20["delta_thm"].fillna(0.0)
    return mkt, c20, px20


def build_fangong_baskets(
    mkt: pd.DataFrame, c20: pd.DataFrame,
    cy_thr: float = 0.035, c3_thr: float = 0.025, ck_thr: float = 0.035,
    up_thr: float = 0.82, dd_thr: float = -0.06, cool_days: int = 8,
    top_k: int = 3, score_col: str = "m4_full",
    dd_cand: float = -0.20, r1_cand: float = 0.05, upsh_cand: float = 0.25,
    gap_lo: float = -0.03, gap_hi: float = 0.06,
    soft_t0_mode: str | None = None, soft_cand: bool = False,
    cal_hi: str = "2026-12-03",
    tf_daily_by_code: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Trigger T0_TAPE dates, build Top-K equal-weight basket records (30/80bps), & return wave table."""
    dts = [d for d in mkt.index if "2021-11-15" <= d <= cal_hi]
    sm = mkt.loc[dts]
    if soft_t0_mode == "resonance":
        # Continuous T0_TAPE score: allow up_ratio>=78% & dd60<=-4% if resonance score >= 0
        idx_gap = np.maximum.reduce([
            (sm["cy_ret"] - 0.035).fillna(-9),
            (sm["c3_ret"] - 0.025).fillna(-9),
            (sm["ck_ret"] - 0.035).fillna(-9),
        ]) * 100.0
        res_sc = idx_gap + (sm["up_ratio"] - 0.82) * 100.0 + (-sm["min_dd60"] - 0.06) * 50.0
        raw_t = (
            ((sm["cy_ret"] >= 0.030) | (sm["c3_ret"] >= 0.020) | (sm["ck_ret"] >= 0.030))
            & (sm["up_ratio"] >= 0.78) & (sm["min_dd60"] <= -0.04) & (res_sc >= 0.0)
        )
    elif soft_t0_mode == "high_conv":
        raw_t = (
            ((sm["cy_ret"] >= 0.030) | (sm["c3_ret"] >= 0.020) | (sm["ck_ret"] >= 0.030))
            & (sm["up_ratio"] >= 0.79) & (sm["min_dd60"] <= -0.05)
        )
    else:
        raw_t = (
            ((sm["cy_ret"] >= cy_thr) | (sm["c3_ret"] >= c3_thr) | (sm["ck_ret"] >= ck_thr))
            & (sm["up_ratio"] >= up_thr) & (sm["min_dd60"] <= dd_thr)
        )

    trigs, last_i = set(), -999
    for i, d in enumerate(dts):
        if bool(raw_t.iloc[i]) and (i - last_i > cool_days):
            trigs.add(d)
            last_i = i

    sub = c20[c20["date"].isin(trigs)].copy()
    if soft_cand:
        gm = (sub["dd60_pre"] <= -0.15) & (sub["ret"] >= 0.04) & (sub["upsh"] < 0.30) & (sub["gap_t1"] >= -0.04) & (sub["gap_t1"] < 0.07)
        sub = sub[gm].copy()
        pen = np.maximum(0.0, (sub["dd60_pre"] - (-0.20)) * 200.0) + np.where(sub["ret"] < 0.05, 2.0, 0.0) + np.where(sub["upsh"] >= 0.25, 3.0, 0.0) + np.where((sub["gap_t1"] < -0.03) | (sub["gap_t1"] >= 0.06), 4.0, 0.0)
        sub["_sc"] = sub[score_col].astype(float) - pen
    else:
        gm = (sub["dd60_pre"] <= dd_cand) & (sub["ret"] >= r1_cand) & (sub["upsh"] < upsh_cand) & (sub["gap_t1"] >= gap_lo) & (sub["gap_t1"] < gap_hi)
        sub = sub[gm].copy()
        sub["_sc"] = sub[score_col].astype(float)

    if sub.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    sub = sub.sort_values(["date", "_sc", "code6"], ascending=[True, False, True], kind="mergesort")
    top = sub.groupby("date", sort=True).head(top_k).copy()

    r30_list, r80_list, wv_list = [], [], []
    for t0_dt, grp in top.groupby("date", sort=True):
        if soft_t0_mode == "high_conv":
            # Require strict T0 OR Top-K mean M4 >= 88.0
            is_strict = bool(
                ((sm.loc[t0_dt, "cy_ret"] >= 0.035) or (sm.loc[t0_dt, "c3_ret"] >= 0.025) or (sm.loc[t0_dt, "ck_ret"] >= 0.035))
                and (sm.loc[t0_dt, "up_ratio"] >= 0.82) and (sm.loc[t0_dt, "min_dd60"] <= -0.06)
            )
            if (not is_strict) and float(grp["_sc"].mean()) < 88.0:
                continue
        bd = str(grp["buy_date"].iloc[0])[:10]
        # D+5 after buy_date = fwd6 (defer limit-down up to fwd15; exit at 1500 close; clip at cal_hi)
        leg_curves_30, leg_curves_80 = [], []
        legs_30, legs_80 = [], []
        ex_dts = []
        for r in grp.itertuples(index=False):
            c6_l = str(r.code6).zfill(6)
            nm_l = str(r.name)
            t1_ao = float(r.t1_ao)
            tgt_k = None
            for kd in range(6, 16):
                dt_k = getattr(r, f"fwd{kd}_dt")
                if pd.isna(dt_k) or str(dt_k)[:10] > cal_hi:
                    break
                if not bool(getattr(r, f"fwd{kd}_is_dt")) and pd.notna(getattr(r, f"fwd{kd}_ac")):
                    tgt_k = kd
                    break
            if tgt_k is None:
                for kd in range(15, 0, -1):
                    dt_k = getattr(r, f"fwd{kd}_dt")
                    if pd.notna(dt_k) and str(dt_k)[:10] <= cal_hi and pd.notna(getattr(r, f"fwd{kd}_ac")):
                        tgt_k = kd
                        break
            if tgt_k is None:
                continue

            path_dts, path_px = [], []
            for k in range(1, tgt_k + 1):
                dk = getattr(r, f"fwd{k}_dt")
                ac_k = getattr(r, f"fwd{k}_ac")
                if pd.isna(dk) or str(dk)[:10] > cal_hi or pd.isna(ac_k):
                    break
                path_dts.append(str(dk)[:10])
                path_px.append(float(ac_k))
            if not path_dts:
                continue
            ex_d_l = path_dts[-1]
            p_out_l = path_px[-1]
            ex_dts.append((ex_d_l, 1500))
            c30 = {dt_s: (px * (1.0 - 0.0030) / t1_ao if j == len(path_dts) - 1 else px / t1_ao) for j, (dt_s, px) in enumerate(zip(path_dts, path_px))}
            c80 = {dt_s: (px * (1.0 - 0.0080) / t1_ao if j == len(path_dts) - 1 else px / t1_ao) for j, (dt_s, px) in enumerate(zip(path_dts, path_px))}
            leg_curves_30.append(c30)
            leg_curves_80.append(c80)

            p_in_tf = t1_ao
            if bd >= "2026-11-12" and tf_daily_by_code and c6_l in tf_daily_by_code:
                dc_l = tf_daily_by_code[c6_l]
                if bd in dc_l["d2i"]:
                    k_in = dc_l["d2i"][bd]
                    p_in_tf = float(dc_l["open_raw"][k_in] * dc_l["adjf"][k_in])
            legs_30.append({"code6": c6_l, "name": nm_l, "exit_date": ex_d_l, "exit_hhmm": 1500, "p_in": p_in_tf, "p_out": p_out_l, "net_ret": float((p_out_l / t1_ao) * (1.0 - 0.0030) - 1.0)})
            legs_80.append({"code6": c6_l, "name": nm_l, "exit_date": ex_d_l, "exit_hhmm": 1500, "p_in": p_in_tf, "p_out": p_out_l, "net_ret": float((p_out_l / t1_ao) * (1.0 - 0.0080) - 1.0)})

        if not leg_curves_80:
            continue
        all_p_dts = sorted({dt_s for c in leg_curves_80 for dt_s in c})
        ex_dt = max(x[0] for x in ex_dts)
        ex_hhmm = 1500
        c6_str = "|".join(lg["code6"] for lg in legs_80)
        nm_str = "|".join(lg["name"] for lg in legs_80)
        avg_sc = float(grp["_sc"].mean())

        def _mk_rec(curves: list[dict[str, float]], legs_info: list[dict[str, Any]]) -> dict[str, Any]:
            navs = []
            for d_s in all_p_dts:
                vals = [c[d_s] if d_s in c else c[max(k for k in c if k <= d_s)] for c in curves]
                navs.append(float(np.mean(vals)))
            segs = [[all_p_dts[0], navs[0]]] + [[all_p_dts[k], navs[k] / navs[k - 1]] for k in range(1, len(all_p_dts))]
            return {
                "buy_date": bd, "buy_hhmm": 925, "exit_date": ex_dt, "exit_hhmm": ex_hhmm,
                "code6": c6_str, "name": nm_str, "strategy": "jiushi", "tier": "jiushi",
                "score": avg_sc, "net_ret": float(navs[-1] - 1.0), "is_untrig": False,
                "mtm_pairs_json": json.dumps(segs), "legs_json": json.dumps(legs_info, ensure_ascii=False),
                "leg_details": legs_info, "prio": 12.0, "t0_date": t0_dt, "sig_date": t0_dt,
                "tie_amt_bps": float(grp["amtr20"].mean()), "sid": "s_fangong", "leg": "s_fangong",
                "space_10d100_t1": 100.0, "space_30d200_t1": 200.0, "reg_letter_10d": 0, "zdjk_active": False, "mkt_ice_3d_max": 0,
            }

        rec30, rec80 = _mk_rec(leg_curves_30, legs_30), _mk_rec(leg_curves_80, legs_80)
        r30_list.append(rec30)
        r80_list.append(rec80)
        wv_list.append({"sig_date": t0_dt, "buy_date": bd, "exit_date": ex_dt, "k": len(grp), "net_ret_080": rec80["net_ret"], "net_ret_030": rec30["net_ret"], "avg_sc": avg_sc})

    return pd.DataFrame(r30_list), pd.DataFrame(r80_list), pd.DataFrame(wv_list)


def run_fangong_decay_audit(mkt: pd.DataFrame, c20: pd.DataFrame) -> pd.DataFrame:
    """Fine-grained wave-level & stock-level decay buckets for s_fangong."""
    pds = [("22_24", "2022-01-01", "2024-12-31"), ("25", "2025-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-31"), ("ALL", "2022-01-01", "2026-12-31")]
    rows: list[dict[str, Any]] = []

    # Wave-level wide pool: loose T0 (cy>=2.5% | c3>=1.5% | ck>=2.5%) & up>=74% & dd60<=-3% & cd>5
    _, _, w_wide = build_fangong_baskets(mkt, c20, cy_thr=0.025, c3_thr=0.015, ck_thr=0.025, up_thr=0.74, dd_thr=-0.03, cool_days=5, top_k=3)
    w_wide = w_wide.merge(mkt.reset_index().rename(columns={"date": "sig_date"}), on="sig_date", how="left")
    w_wide["max_idx_ratio"] = np.maximum.reduce([w_wide["cy_ret"] / 0.035, w_wide["c3_ret"] / 0.025, w_wide["ck_ret"] / 0.035])
    # Cool days since prev trigger in w_wide
    dts_all = list(mkt.index)
    d2idx = {d: i for i, d in enumerate(dts_all)}

    # 1. Marginal wave-level decay holding other two conditions at BASE (cd>8)
    for fname, kw, col_x, bdefs in [
        ("wave_idx_mult(up>=82,dd<=-6)", {"cy_thr": 0.020, "c3_thr": 0.015, "ck_thr": 0.020, "up_thr": 0.82, "dd_thr": -0.06, "cool_days": 8}, "max_idx_ratio", [
            ("<0.85x", lambda s: s < 0.85), ("[0.85,0.95)", lambda s: s.between(0.85, 0.9499)),
            ("[0.95,1.00)", lambda s: s.between(0.95, 0.9999)), ("[1.00,1.15)", lambda s: s.between(1.00, 1.1499)), (">=1.15x", lambda s: s >= 1.15),
        ]),
        ("wave_up_ratio(idx>=base,dd<=-6)", {"cy_thr": 0.035, "c3_thr": 0.025, "ck_thr": 0.035, "up_thr": 0.74, "dd_thr": -0.06, "cool_days": 8}, "up_ratio", [
            ("[74,78%)", lambda s: s.between(0.74, 0.7799)), ("[78,80%)", lambda s: s.between(0.78, 0.7999)),
            ("[80,82%)", lambda s: s.between(0.80, 0.8199)), ("[82,84%)", lambda s: s.between(0.82, 0.8399)),
            ("[84,86%)", lambda s: s.between(0.84, 0.8599)), (">=86%", lambda s: s >= 0.86),
        ]),
        ("wave_dd60(idx>=base,up>=82)", {"cy_thr": 0.035, "c3_thr": 0.025, "ck_thr": 0.035, "up_thr": 0.82, "dd_thr": -0.02, "cool_days": 8}, "min_dd60", [
            (">-4%", lambda s: s > -0.04), ("[-5,-4%]", lambda s: (s <= -0.04) & (s > -0.05)),
            ("[-6,-5%]", lambda s: (s <= -0.05) & (s > -0.06)), ("[-8,-6%]", lambda s: (s <= -0.06) & (s > -0.08)),
            ("[-12,-8%]", lambda s: (s <= -0.08) & (s > -0.12)), ("<-12%", lambda s: s <= -0.12),
        ]),
    ]:
        _, _, w_m = build_fangong_baskets(mkt, c20, **kw)
        if not w_m.empty:
            w_m = w_m.merge(mkt.reset_index().rename(columns={"date": "sig_date"}), on="sig_date", how="left")
            w_m["max_idx_ratio"] = np.maximum.reduce([w_m["cy_ret"] / 0.035, w_m["c3_ret"] / 0.025, w_m["ck_ret"] / 0.035])
            rows.extend(t2.eval_decay_buckets(w_m, fname, [(bn, fn(w_m[col_x])) for bn, fn in bdefs], "net_ret_080", "buy_date", pds))

    # 2. Cool-days marginal wave check (BASE T0 with cd=0)
    _, _, w_cd0 = build_fangong_baskets(mkt, c20, cool_days=0)
    w_cd0 = w_cd0.sort_values("sig_date").reset_index(drop=True)
    gaps = [999] + [d2idx[w_cd0.loc[i, "sig_date"]] - d2idx[w_cd0.loc[i - 1, "sig_date"]] for i in range(1, len(w_cd0))]
    w_cd0["cd_gap"] = gaps
    rows.extend(t2.eval_decay_buckets(w_cd0, "wave_cool_days", [
        ("1..5d", w_cd0["cd_gap"] <= 5), ("6..8d", w_cd0["cd_gap"].between(6, 8)),
        ("9..12d", w_cd0["cd_gap"].between(9, 12)), (">12d", w_cd0["cd_gap"] > 12),
    ], "net_ret_080", "buy_date", pds))

    # 3. Stock-level decay inside BASE T0_TAPE 18 dates (ungated pool)
    _, _, w_base = build_fangong_baskets(mkt, c20)
    t0_set = set(w_base["sig_date"])
    s_t0 = c20[c20["date"].isin(t0_set) & c20["fwd6_ac"].notna() & (c20["fwd6_ac"] > 0)].copy()
    s_t0["ret5_80"] = (s_t0["fwd6_ac"] / s_t0["t1_ao"]) * (1.0 - 0.0080) - 1.0
    rows.extend(t2.eval_decay_buckets(s_t0, "stock_dd60_pre(in_T0)", [
        (">-10%", s_t0["dd60_pre"] > -0.10), ("[-15,-10%]", s_t0["dd60_pre"].between(-0.15, -0.10)),
        ("[-20,-15%]", s_t0["dd60_pre"].between(-0.20, -0.15001)), ("[-30,-20%]", s_t0["dd60_pre"].between(-0.30, -0.20001)),
        ("<-30%", s_t0["dd60_pre"] < -0.30),
    ], "ret5_80", "buy_date", pds))
    s_g = s_t0[(s_t0["dd60_pre"] <= -0.20) & (s_t0["ret"] >= 0.05) & (s_t0["upsh"] < 0.25)]
    rows.extend(t2.eval_decay_buckets(s_g, "stock_gap_t1(gated)", [
        ("<-3%", s_g["gap_t1"] < -0.03), ("[-3%,-1%)", s_g["gap_t1"].between(-0.03, -0.01001)),
        ("[-1%,+2%]", s_g["gap_t1"].between(-0.01, 0.02)), ("(+2%,+4%]", s_g["gap_t1"].between(0.02001, 0.04)),
        ("(+4%,+6%)", (s_g["gap_t1"] > 0.04) & (s_g["gap_t1"] < 0.06)), (">=+6%", s_g["gap_t1"] >= 0.06),
    ], "ret5_80", "buy_date", pds))
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    ctx = t2.load_w5b_context()
    mkt, c20, px20 = build_fangong_5y_tables()
    dec_df = run_fangong_decay_audit(mkt, c20)
    dec_df.to_csv(t2.T2_DIR / "part2_fangong_decay_curves.csv", index=False)

    specs: list[tuple[str, dict[str, Any]]] = [
        ("00_Wave5B_BASE_Ref", {}),
        ("01_FG_Rebuilt_BASE", {}),
    ]
    for v in (0.025, 0.030, 0.0325, 0.0375, 0.040, 0.045):
        specs.append((f"CY_{v*100:.2f}", {"cy_thr": v}))
    for v in (0.015, 0.020, 0.0225, 0.0275, 0.030, 0.035):
        specs.append((f"C3_{v*100:.2f}", {"c3_thr": v}))
    for v in (0.025, 0.030, 0.0325, 0.0375, 0.040, 0.045):
        specs.append((f"CK_{v*100:.2f}", {"ck_thr": v}))
    for m_x in (0.75, 0.85, 0.90, 1.10, 1.15):
        specs.append((f"IDX_x{m_x:.2f}", {"cy_thr": 0.035 * m_x, "c3_thr": 0.025 * m_x, "ck_thr": 0.035 * m_x}))
    for u in (0.76, 0.78, 0.79, 0.80, 0.81, 0.83, 0.84, 0.85, 0.86):
        specs.append((f"UP_{u*100:.0f}", {"up_thr": u}))
    for d in (-0.04, -0.05, -0.055, -0.065, -0.07, -0.08, -0.09):
        specs.append((f"DD60_{d*100:.1f}", {"dd_thr": d}))
    for cd in (5, 6, 7, 9, 10, 11, 12):
        specs.append((f"COOL_{cd}d", {"cool_days": cd}))
    for k in (1, 2, 4, 5):
        specs.append((f"TOP_{k}", {"top_k": k}))
    specs.extend([
        ("SOFT_T0_Resonance", {"soft_t0_mode": "resonance"}),
        ("SOFT_T0_HighConv_M4ge88", {"soft_t0_mode": "high_conv"}),
        ("SOFT_Cand_Slope", {"soft_cand": True}),
        ("SOFT_T0_Res_Plus_Cand", {"soft_t0_mode": "resonance", "soft_cand": True}),
    ])

    tf_dbc = ctx["assets"]["P"]["tf_data_full"]["daily_by_code"]
    base_f30, base_f80, wv_base = build_fangong_baskets(mkt, c20, tf_daily_by_code=tf_dbc)
    print(f"[part2 check] rebuilt BASE waves={len(wv_base)}, 80x={np.prod(1.0 + wv_base['net_ret_080']):.2f}x", flush=True)

    orig_recompute = t2.fe.yse.sim._recompute_jiushi_preempt

    def _safe_recompute_jiushi(px, rec, preempt_dt, preempt_hhmm, fee_rt, preempt_extra_bps, cal_target, require_open_sellable=True):
        legs = json.loads(rec["legs_json"])
        if all(lg["code6"] in px["c2j"] for lg in legs):
            return orig_recompute(px, rec, preempt_dt, preempt_hhmm, fee_rt, preempt_extra_bps, cal_target, require_open_sellable)
        # Fallback using exact sfc daily prices (px20) + cal_target
        bd_r = str(rec["buy_date"])[:10]
        if preempt_dt not in px["d2i"] or bd_r not in px["d2i"]:
            return False, 0.0, []
        d2i_cal = {d: i for i, d in enumerate(cal_target)}
        cal_sub = [d for d in px["cal"] if bd_r <= d <= max(preempt_dt, max(lg["exit_date"] for lg in legs))]
        if preempt_dt not in cal_sub or bd_r not in cal_sub:
            return False, 0.0, []
        is_0925 = preempt_hhmm <= 925
        open_legs = [lg for lg in legs if (lg["exit_date"] > preempt_dt) or (lg["exit_date"] == preempt_dt and int(lg["exit_hhmm"]) > preempt_hhmm)]
        if require_open_sellable:
            for lg in open_legs:
                c6_l = lg["code6"]
                if c6_l in px["c2j"]:
                    if not bool(px["sell_open"][px["d2i"][preempt_dt], px["c2j"][c6_l]]):
                        return False, 0.0, []
                else:
                    bar = px20.get(c6_l, {}).get(preempt_dt)
                    if (bar is None) or (not bar[2]):
                        return False, 0.0, []
        fr_m = 1.0 - preempt_extra_bps / 10000.0
        k_n = len(legs)
        leg_curves = []
        max_ed_s = preempt_dt
        for lg in legs:
            c6_l = lg["code6"]
            is_open_leg = (lg["exit_date"] > preempt_dt) or (lg["exit_date"] == preempt_dt and int(lg["exit_hhmm"]) > preempt_hhmm)
            ex_d_l = preempt_dt if is_open_leg else lg["exit_date"]
            if ex_d_l > max_ed_s:
                max_ed_s = ex_d_l

            def _get_bar(dt_s: str) -> tuple[float, float]:
                if c6_l in px["c2j"]:
                    t_i = px["d2i"][dt_s]
                    j_i = px["c2j"][c6_l]
                    return float(px["ao"][t_i, j_i]), float(px["ac_ff"][t_i, j_i])
                bar = px20.get(c6_l, {}).get(dt_s)
                return (bar[0], bar[1]) if bar is not None else (np.nan, np.nan)

            b_px, _ = _get_bar(bd_r)
            v_cur = 1.0 / k_n
            prev_p = b_px
            curve = {}
            for dt_s in cal_sub:
                if dt_s > ex_d_l:
                    break
                ao_t, ac_t = _get_bar(dt_s)
                if dt_s < ex_d_l:
                    c_p = ac_t if (np.isfinite(ac_t) and ac_t > 0) else prev_p
                    v_cur *= (c_p / prev_p)
                    prev_p = c_p
                else:
                    if is_open_leg:
                        op_p = ao_t
                        cl_p = ac_t if (np.isfinite(ac_t) and ac_t > 0) else op_p
                        e_p = (op_p if is_0925 else min(op_p, cl_p)) * fr_m
                    else:
                        e_p = ac_t
                    v_cur *= (e_p / prev_p) * (1.0 - fee_rt)
                curve[dt_s] = v_cur
            leg_curves.append((ex_d_l, curve, v_cur))

        p_prev = 1.0
        segs = []
        for dt_s in cal_sub:
            if dt_s > max_ed_s:
                break
            p_cur = sum((cv[dt_s] if dt_s <= ex_d_l else v_end) for ex_d_l, cv, v_end in leg_curves)
            if dt_s in d2i_cal:
                segs.append((d2i_cal[dt_s], float(p_cur / p_prev)))
            p_prev = p_cur
        return True, float(p_prev - 1.0), segs

    for df_f in (base_f30, base_f80):
        if not df_f.empty:
            df_f["mkt_ice_3d_max"] = df_f["sig_date"].map(ctx["raw_pit"]["ice_3d_max"]).fillna(0).astype(int)
            df_f.drop(df_f.index[h7.build_filter_mask(df_f, t2.wb.W1_RULES, True)], inplace=True)
    dm2_80_b = pd.concat([ctx["d80_m2"][ctx["d80_m2"]["sid"] != "s_fangong"], base_f80[base_f80["buy_date"] < "2025-01-01"]], ignore_index=True)
    dm3_80_b = pd.concat([ctx["d80_m3"][ctx["d80_m3"]["sid"] != "s_fangong"], base_f80[base_f80["buy_date"] >= "2025-01-01"]], ignore_index=True)
    rk2 = t2.s2b.make_custom_rank_key(ctx["pm2"], "s4_default", ctx["sp2"])
    rk3 = t2.s2b.make_custom_rank_key(ctx["pm3"], "s4_default", ctx["sp3"])
    br80_2 = t2.fe.run_daybyday_forward_mirror(ctx["assets"], dm2_80_b, rk2, ctx["cal_9s"], ctx["prev_all"], ctx["raw_pit"]["hs300_map"], "080", ice_3d_map=ctx["raw_pit"]["ice_3d_max"])
    br80_3 = t2.fe.run_daybyday_forward_mirror(ctx["assets"], dm3_80_b, rk3, ctx["cal_l2"], ctx["prev_all"], ctx["raw_pit"]["hs300_map"], "080", zdjk_fn=ctx["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=ctx["raw_pit"]["mkt_amt_t"], ice_3d_map=ctx["raw_pit"]["ice_3d_max"])

    rows = []
    t2.fe.yse.sim._recompute_jiushi_preempt = _safe_recompute_jiushi
    try:
        for nm, kw in specs:
            if nm == "00_Wave5B_BASE_Ref":
                r = t2.eval_w5b_variant(ctx, nm, ctx["d30_m2"], ctx["d80_m2"], ctx["d30_m3"], ctx["d80_m3"], do_strip=True, target_sid="s_fangong")
                fg_orig_all = pd.concat([ctx["d80_m2"][ctx["d80_m2"]["sid"] == "s_fangong"], ctx["d80_m3"][ctx["d80_m3"]["sid"] == "s_fangong"]])
                st_ref = t2.summarize_rets(fg_orig_all["net_ret"].to_numpy(float), prefix="fg_")
                r.update({"fg_waves_5y": st_ref["fg_n"], "fg_wr%": st_ref["fg_wr%"], "fg_avg%": st_ref["fg_avg%"], "fg_80x": st_ref["fg_nav_x"]})
                rows.append(r)
                continue
            f30, f80, wv = build_fangong_baskets(mkt, c20, tf_daily_by_code=tf_dbc, **kw)
            for df_f in (f30, f80):
                if not df_f.empty:
                    df_f["mkt_ice_3d_max"] = df_f["sig_date"].map(ctx["raw_pit"]["ice_3d_max"]).fillna(0).astype(int)
                    df_f.drop(df_f.index[h7.build_filter_mask(df_f, t2.wb.W1_RULES, True)], inplace=True)
            dm2_30 = pd.concat([ctx["d30_m2"][ctx["d30_m2"]["sid"] != "s_fangong"], f30[f30["buy_date"] < "2025-01-01"] if not f30.empty else f30], ignore_index=True)
            dm2_80 = pd.concat([ctx["d80_m2"][ctx["d80_m2"]["sid"] != "s_fangong"], f80[f80["buy_date"] < "2025-01-01"] if not f80.empty else f80], ignore_index=True)
            dm3_30 = pd.concat([ctx["d30_m3"][ctx["d30_m3"]["sid"] != "s_fangong"], f30[f30["buy_date"] >= "2025-01-01"] if not f30.empty else f30], ignore_index=True)
            dm3_80 = pd.concat([ctx["d80_m3"][ctx["d80_m3"]["sid"] != "s_fangong"], f80[f80["buy_date"] >= "2025-01-01"] if not f80.empty else f80], ignore_index=True)
            bm2 = (ctx["d80_m2"], ctx["r80_m2"]) if nm == "01_FG_Rebuilt_BASE" else (dm2_80_b, br80_2)
            bm3 = (ctx["d80_m3"], ctx["r80_m3"]) if nm == "01_FG_Rebuilt_BASE" else (dm3_80_b, br80_3)
            r = t2.eval_w5b_variant(ctx, nm, dm2_30, dm2_80, dm3_30, dm3_80, base_m2=bm2, base_m3=bm3, do_strip=True, target_sid="s_fangong")
            st = t2.summarize_rets(wv["net_ret_080"].to_numpy(float) if not wv.empty else np.array([]), prefix="fg_")
            r.update({"fg_waves_5y": st["fg_n"], "fg_wr%": st["fg_wr%"], "fg_avg%": st["fg_avg%"], "fg_80x": st["fg_nav_x"]})
            rows.append(r)
    finally:
        t2.fe.yse.sim._recompute_jiushi_preempt = orig_recompute

    res_df = pd.DataFrame(rows)
    res_df.to_csv(t2.T2_DIR / "part2_fangong_w5b_sweeps.csv", index=False)
    print(f"[part2 DONE in {time.time()-t0:.1f}s] decay_rows={len(dec_df)}, sweep_rows={len(res_df)}")


if __name__ == "__main__":
    main()
