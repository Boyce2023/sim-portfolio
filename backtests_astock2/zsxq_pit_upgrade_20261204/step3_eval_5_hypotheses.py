#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Step 3: Backtest all 5 hypotheses across IS (2025-02-13..2026-02-28) & OOS (2026-03-01..2026-12-03)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zsxq_common as zc  # noqa: E402
import step2_build_pit_feature_stores as s2  # noqa: E402
import w0_3_theme_dictionary as td  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"

COST_BPS = 0.0030
IS_END = "2026-02-28"
OOS_START = "2026-03-01"


def load_eval_hub() -> dict:
    cal_all = zc.load_trading_calendar("2026-12-03")
    cal = [d for d in cal_all if "2024-12-01" <= d <= "2026-12-03"]
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}

    t1_cols = ["date", "code6", "mkt", "is_st", "close", "ret", "dist_ma5", "amt_yi", "amt_20d_mean", "is_zt", "is_yizi"]
    t1 = pq.read_table(zc.TABLE1_PQ, columns=t1_cols, filters=[("date", ">=", cal[0]), ("date", "<=", "2026-12-03")]).to_pandas()
    t1 = t1[t1["mkt"].isin(["SH10", "SZ10", "20cm"])].reset_index(drop=True)
    codes = sorted(t1["code6"].astype(str).str.zfill(6).unique().tolist())
    N = len(codes)
    c2j = {c: j for j, c in enumerate(codes)}
    t2j = {f"{c}.{'SH' if c.startswith(('6', '9')) else 'SZ'}": j for j, c in enumerate(codes)}

    ht = np.zeros((T, N), dtype=bool)
    ao = np.full((T, N), np.nan, dtype=np.float32)
    ac = np.full((T, N), np.nan, dtype=np.float32)
    ah = np.full((T, N), np.nan, dtype=np.float32)
    al = np.full((T, N), np.nan, dtype=np.float32)
    vol = np.zeros((T, N), dtype=np.float32)
    t_lo, t_hi = pd.Timestamp(cal[0]), pd.Timestamp("2026-12-03")
    ad_cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    for pq_p, is_dl in ((zc.A_DAILY_PQ, False), (zc.A_DELIST_PQ, True)):
        for batch in pq.ParquetFile(pq_p).iter_batches(batch_size=300_000, columns=ad_cols):
            b = batch.to_pandas()
            b = b[(b["date"] >= t_lo) & (b["date"] <= t_hi)]
            if b.empty:
                continue
            jj = b["ticker"].astype(str).map(t2j).fillna(-1).to_numpy(np.int32)
            ti = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d").map(d2i).fillna(-1).to_numpy(np.int32)
            ok = (jj >= 0) & (ti >= 0)
            if not ok.any():
                continue
            ti, jj, b = ti[ok], jj[ok], b.loc[ok]
            if is_dl:
                un = np.isnan(ac[ti, jj])
                ti, jj, b = ti[un], jj[un], b.loc[un]
            op, hi, lo, cl, vl = [b[k].to_numpy(np.float32) for k in ("open", "high", "low", "close", "volume")]
            ac_v = b["adj_close"].to_numpy(np.float32)
            ac_u = np.where(np.isfinite(ac_v) & (ac_v > 0), ac_v, cl)
            good = np.isfinite(cl) & (cl > 0) & np.isfinite(op) & (op > 0) & np.isfinite(vl) & (vl > 0)
            qr = np.where(good, ac_u / cl, np.nan)
            ht[ti[good], jj[good]] = True
            ao[ti[good], jj[good]] = (op[good] * qr[good]).astype(np.float32)
            ah[ti[good], jj[good]] = (hi[good] * qr[good]).astype(np.float32)
            al[ti[good], jj[good]] = (lo[good] * qr[good]).astype(np.float32)
            ac[ti[good], jj[good]] = ac_u[good].astype(np.float32)
            vol[ti[good], jj[good]] = vl[good].astype(np.float32)

    ac_ff = pd.DataFrame(ac).ffill().to_numpy(np.float32)
    pac = np.vstack([np.full((1, N), np.nan, dtype=np.float32), ac_ff[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(ht & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float32)

    is_st = np.ones((T, N), dtype=bool)
    is_yz = np.zeros((T, N), dtype=bool)
    dist_ma5 = np.full((T, N), np.nan, dtype=np.float32)
    ret_d = np.full((T, N), np.nan, dtype=np.float32)
    amt_yi = np.zeros((T, N), dtype=np.float32)
    amt20 = np.full((T, N), np.nan, dtype=np.float32)
    ti_1 = t1["date"].astype(str).map(d2i).to_numpy(np.int32)
    jj_1 = t1["code6"].astype(str).str.zfill(6).map(c2j).to_numpy(np.int32)
    is_st[ti_1, jj_1] = t1["is_st"].fillna(True).to_numpy(bool)
    is_yz[ti_1, jj_1] = t1["is_yizi"].fillna(False).to_numpy(bool)
    dist_ma5[ti_1, jj_1] = t1["dist_ma5"].to_numpy(np.float32)
    ret_d[ti_1, jj_1] = t1["ret"].to_numpy(np.float32)
    amt_yi[ti_1, jj_1] = t1["amt_yi"].fillna(0.0).to_numpy(np.float32)
    amt20[ti_1, jj_1] = t1["amt_20d_mean"].to_numpy(np.float32)

    is_20 = np.array([c.startswith(("30", "688", "689")) for c in codes], dtype=bool)
    lim = np.where(is_st, 0.05, np.where(is_20[None, :], 0.20, 0.10)).astype(np.float32)
    eq_hl = np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)
    one_zt = ht & eq_hl & (op_ret >= lim - 0.004)
    buyable = ht & (~is_st) & (~one_zt) & (~is_yz) & np.isfinite(ao) & (ao > 0) & (op_ret < lim - 0.0025)

    # CSI 300 open & close aligned to cal
    c3_pq = pd.read_parquet(zc.SIM / "backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet")
    c3_map_c = dict(zip(c3_pq["date"].astype(str), c3_pq["csi300_close"].astype(float)))
    c3_map_o = dict(zip(c3_pq["date"].astype(str), c3_pq["csi300_open"].astype(float)))
    with open(zc.IDX_CACHE_JSON) as f:
        idx_c = json.load(f)["sh000300"]
    for d_k, v_c in idx_c.items():
        c3_map_c.setdefault(str(d_k), float(v_c))
    c3_c = np.array([c3_map_c.get(d, np.nan) for d in cal], dtype=np.float64)
    c3_o = np.array([c3_map_o.get(d, c3_map_c.get(d, np.nan)) for d in cal], dtype=np.float64)

    return {
        "cal": cal, "T": T, "d2i": d2i, "codes": codes, "N": N, "c2j": c2j,
        "ht": ht, "ao": ao, "ac": ac, "op_ret": op_ret, "buyable": buyable,
        "is_st": is_st, "lim": lim, "dist_ma5": dist_ma5, "ret_d": ret_d,
        "amt_yi": amt_yi, "amt20": amt20, "c3_c": c3_c, "c3_o": c3_o,
    }


def _compute_stock_excess(hub: dict, sig_ti: np.ndarray, jj: np.ndarray, ent_offset: int, hold_d: int) -> np.ndarray:
    """Compute net (30bps) excess return vs CSI300 buying open[sig_ti + ent_offset] -> close[sig_ti + ent_offset + hold_d - 1 or offset]."""
    T, N = hub["T"], hub["N"]
    ent_ti = sig_ti + ent_offset
    ex_ti = sig_ti + hold_d
    ok = (ent_ti >= 0) & (ex_ti < T) & (jj >= 0) & (jj < N)
    out = np.full(len(sig_ti), np.nan, dtype=np.float64)
    if not ok.any():
        return out
    et, xt, js = ent_ti[ok], ex_ti[ok], jj[ok]
    buy_ok = hub["buyable"][et, js]
    px_in = hub["ao"][et, js].astype(np.float64)
    # Forward-fill exit close across brief suspensions while preserving real exit price
    ac_mat = hub["ac"]
    px_out = ac_mat[xt, js].astype(np.float64)
    miss = ~np.isfinite(px_out)
    if miss.any():
        for k_i in np.flatnonzero(miss):
            for back in range(1, 6):
                v = ac_mat[xt[k_i] - back, js[k_i]]
                if np.isfinite(v):
                    px_out[k_i] = float(v)
                    break
    csi_in = hub["c3_o"][et]
    csi_out = hub["c3_c"][xt]
    valid = buy_ok & np.isfinite(px_in) & (px_in > 0) & np.isfinite(px_out) & (px_out > 0) & np.isfinite(csi_in) & np.isfinite(csi_out)
    res_ok = np.full(len(et), np.nan, dtype=np.float64)
    res_ok[valid] = (px_out[valid] / px_in[valid] - 1.0 - COST_BPS) - (csi_out[valid] / csi_in[valid] - 1.0)
    out[ok] = res_ok
    return out


def _summarize_split(dates: np.ndarray, ex_rets: np.ndarray, split_name: str, hyp: str, group: str, horizon: str) -> dict:
    m = np.isfinite(ex_rets)
    if split_name == "IS":
        m &= (dates <= IS_END)
    elif split_name == "OOS":
        m &= (dates >= OOS_START)
    vals = ex_rets[m]
    dts = dates[m]
    if len(vals) == 0:
        return {
            "hypothesis": hyp, "group": group, "split": split_name, "horizon": horizon,
            "n_events": 0, "n_days": 0, "event_ex_pct": np.nan, "event_wr_pct": np.nan,
            "payoff_ratio": np.nan, "daily_ew_ex_pct": np.nan, "daily_wr_pct": np.nan,
        }
    wins = vals[vals > 0]
    loss = vals[vals <= 0]
    payoff = float(wins.mean() / abs(loss.mean())) if (len(wins) > 0 and len(loss) > 0 and abs(loss.mean()) > 1e-9) else np.nan
    s_df = pd.DataFrame({"d": dts, "r": vals}).groupby("d", sort=False)["r"].mean()
    return {
        "hypothesis": hyp, "group": group, "split": split_name, "horizon": horizon,
        "n_events": int(len(vals)), "n_days": int(len(s_df)),
        "event_ex_pct": round(float(vals.mean() * 100.0), 3),
        "event_wr_pct": round(float((vals > 0).mean() * 100.0), 2),
        "payoff_ratio": round(payoff, 2) if np.isfinite(payoff) else np.nan,
        "daily_ew_ex_pct": round(float(s_df.mean() * 100.0), 3),
        "daily_wr_pct": round(float((s_df > 0).mean() * 100.0), 2),
    }


def _build_theme_baskets(hub: dict, df_th: pd.DataFrame) -> dict[tuple[str, str], np.ndarray]:
    """Compute daily buyable open->close 5/10/15/20d CSI300-excess equal-weight basket returns per (theme_layer, theme_id)."""
    cal = hub["cal"]
    sw2_list = sorted(df_th[df_th["theme_layer"] == "SW2"]["theme_id"].unique().tolist())
    sub_ids = [x[0] for x in td.SUB_THEME_DEFS]
    stock_sw2, sub_mask = s2._build_pit_membership(cal, hub["codes"], sw2_list, "2026-12-03")
    T, N = hub["T"], hub["N"]
    buy = hub["buyable"]
    ao, ac = hub["ao"], hub["ac"]
    c3_o, c3_c = hub["c3_o"], hub["c3_c"]

    horizons = (5, 10, 15, 20)
    # Precompute stock forward excess matrices [T, N] for each horizon (ent = t+1, ex = t+h)
    stk_ex: dict[int, np.ndarray] = {}
    for h in horizons:
        mat = np.full((T, N), np.nan, dtype=np.float32)
        for t in range(T - h):
            et, xt = t + 1, t + h
            if not (np.isfinite(c3_o[et]) and np.isfinite(c3_c[xt])):
                continue
            ok = buy[et] & np.isfinite(ao[et]) & (ao[et] > 0) & np.isfinite(ac[xt]) & (ac[xt] > 0)
            if ok.any():
                mat[t, ok] = ((ac[xt, ok] / ao[et, ok] - 1.0 - COST_BPS) - (c3_c[xt] / c3_o[et] - 1.0)).astype(np.float32)
        stk_ex[h] = mat

    # Also compute 30d forward cumulative daily excess index per theme to find lead days to peak
    baskets: dict[tuple[str, str], dict] = {}
    for wi, wnm in enumerate(sw2_list):
        mem = stock_sw2 == wi
        baskets[("SW2", wnm)] = {"h": {}, "peak_lead": np.full(T, np.nan, dtype=np.float32)}
        for h in horizons:
            m_ok = mem & np.isfinite(stk_ex[h])
            cnt = m_ok.sum(axis=1)
            s_v = np.where(m_ok, stk_ex[h], 0.0).sum(axis=1)
            baskets[("SW2", wnm)]["h"][h] = np.where(cnt >= 3, s_v / np.maximum(cnt, 1), np.nan)
        # 1..30d peak lead relative to t close
        ew_r1 = np.zeros(T, dtype=np.float64)
        for t in range(1, T):
            ok1 = mem[t] & hub["ht"][t] & (~hub["is_st"][t]) & np.isfinite(hub["ret_d"][t])
            if ok1.sum() >= 3:
                ew_r1[t] = float(np.mean(hub["ret_d"][t, ok1]))
        cum = np.cumprod(1.0 + ew_r1)
        for t in range(T - 31):
            win = cum[t + 1:t + 31] / max(cum[t], 1e-9) - 1.0
            baskets[("SW2", wnm)]["peak_lead"][t] = float(np.argmax(win) + 1)

    for si, sid in enumerate(sub_ids):
        mem = (sub_mask & np.uint64(1 << si)) != 0
        baskets[("SUB_THEME", sid)] = {"h": {}, "peak_lead": np.full(T, np.nan, dtype=np.float32)}
        for h in horizons:
            m_ok = mem & np.isfinite(stk_ex[h])
            cnt = m_ok.sum(axis=1)
            s_v = np.where(m_ok, stk_ex[h], 0.0).sum(axis=1)
            baskets[("SUB_THEME", sid)]["h"][h] = np.where(cnt >= 3, s_v / np.maximum(cnt, 1), np.nan)
        ew_r1 = np.zeros(T, dtype=np.float64)
        for t in range(1, T):
            ok1 = mem[t] & hub["ht"][t] & (~hub["is_st"][t]) & np.isfinite(hub["ret_d"][t])
            if ok1.sum() >= 3:
                ew_r1[t] = float(np.mean(hub["ret_d"][t, ok1]))
        cum = np.cumprod(1.0 + ew_r1)
        for t in range(T - 31):
            win = cum[t + 1:t + 31] / max(cum[t], 1e-9) - 1.0
            baskets[("SUB_THEME", sid)]["peak_lead"][t] = float(np.argmax(win) + 1)
    return baskets


def _attach_stock_baskets(df_th: pd.DataFrame, baskets: dict, d2i: dict[str, int]) -> np.ndarray:
    ti_arr = df_th["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    keys = list(zip(df_th["theme_layer"].astype(str), df_th["theme_id"].astype(str)))
    return ti_arr, keys


def eval_h1_h2(hub: dict, df_th: pd.DataFrame, df_st: pd.DataFrame, baskets: dict) -> list[dict]:
    rows: list[dict] = []
    d2i, T = hub["d2i"], hub["T"]
    th_e = df_th[df_th["eod_avail_flag"] == 1].reset_index(drop=True)
    ti_th = th_e["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    keys_th = list(zip(th_e["theme_layer"].astype(str), th_e["theme_id"].astype(str)))
    dts_th = th_e["trade_date"].astype(str).to_numpy()

    def _get_th_ret(mask: np.ndarray, h: int) -> np.ndarray:
        out = np.full(len(th_e), np.nan, dtype=np.float64)
        for idx in np.flatnonzero(mask):
            ti = ti_th[idx]
            bk = baskets.get(keys_th[idx])
            if bk is not None and 0 <= ti < T:
                out[idx] = bk["h"][h][ti]
        return out

    # H1 Theme: price hike first surge (all vs flow confirmed vs Z_Q1 vs fake noise)
    m_ph_all = th_e["eod_price_hike_first_surge"].to_numpy() == 1
    m_ph_flow = m_ph_all & (th_e["t2_score_money"].fillna(0) >= 42.0) & (th_e["t2_amt_share_2d_chg"].fillna(0) >= 0.0)
    m_ph_q1 = m_ph_all & (th_e["zsxq_quadrant"] == "Z_Q1_Resonance")
    m_ph_q3 = m_ph_all & (th_e["zsxq_quadrant"] == "Z_Q3_FakeNoise")
    for grp_nm, m_g in [("H1_Theme_FirstSurge_All", m_ph_all), ("H1_Theme_FirstSurge_FlowOK", m_ph_flow),
                        ("H1_Theme_FirstSurge_ZQ1", m_ph_q1), ("H1_Theme_FirstSurge_FakeQ3", m_ph_q3)]:
        for h in (5, 10, 20):
            r_v = _get_th_ret(m_g, h)
            for sp in ("IS", "OOS", "ALL"):
                rows.append(_summarize_split(dts_th[m_g], r_v[m_g], sp, "H1_PriceHike", grp_nm, f"{h}d"))

    # H1 Theme peak lead days
    leads_th = [baskets[keys_th[i]]["peak_lead"][ti_th[i]] for i in np.flatnonzero(m_ph_all) if keys_th[i] in baskets and 0 <= ti_th[i] < T]
    leads_th = [float(x) for x in leads_th if np.isfinite(x)]

    # H1 Stock: price hike first surge
    st_e = df_st[(df_st["eod_avail_flag"] == 1) & (df_st["eod_indep_cnt"] >= 1)].copy()
    st_e["ti"] = st_e["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    st_e["jj"] = st_e["code6"].astype(str).map(hub["c2j"]).fillna(-1).to_numpy(np.int32)
    st_e = st_e[(st_e["ti"] >= 0) & (st_e["jj"] >= 0)].reset_index(drop=True)
    ti_s, jj_s = st_e["ti"].to_numpy(np.int32), st_e["jj"].to_numpy(np.int32)
    dts_s = st_e["trade_date"].astype(str).to_numpy()

    vol_ok = (hub["amt_yi"][ti_s, jj_s] > 1.1 * np.maximum(hub["amt20"][ti_s, jj_s], 0.1)) & (hub["ret_d"][ti_s, jj_s] > 0) & (hub["ret_d"][ti_s, jj_s] < 0.08)
    m_sph_all = (st_e["eod_price_hike_first_surge"].to_numpy() == 1) & (st_e["eod_focused_indep_cnt"].to_numpy() >= 1)
    m_sph_fl = m_sph_all & vol_ok
    for grp_nm, m_g in [("H1_Stock_FirstSurge_All", m_sph_all), ("H1_Stock_FirstSurge_FlowOK", m_sph_fl)]:
        for h in (5, 10, 20):
            r_v = _compute_stock_excess(hub, ti_s[m_g], jj_s[m_g], 1, h)
            for sp in ("IS", "OOS", "ALL"):
                rows.append(_summarize_split(dts_s[m_g], r_v, sp, "H1_PriceHike", grp_nm, f"{h}d"))

    leads_st = []
    for ti, jj in zip(ti_s[m_sph_all], jj_s[m_sph_all]):
        if ti + 31 < T and np.isfinite(hub["ac"][ti, jj]) and hub["ac"][ti, jj] > 0:
            win = hub["ac"][ti + 1:ti + 31, jj] / hub["ac"][ti, jj] - 1.0
            if np.any(np.isfinite(win)):
                leads_st.append(float(np.nanargmax(win) + 1))

    # H2: Minutes lead vs Broker crowd (Theme & Stock)
    h2_th_groups = {
        "H2_Theme_A_MinutesLead": (th_e["eod_minutes_z60"] >= 1.5) & (th_e["eod_broker_z60"] <= 0.3),
        "H2_Theme_B_DualSync": (th_e["eod_minutes_z60"] >= 1.5) & (th_e["eod_broker_z60"] >= 1.5),
        "H2_Theme_C_BrokerCrowd": (th_e["eod_broker_z60"] >= 1.5) & (th_e["eod_minutes_z60"] <= 0.5),
    }
    for grp_nm, m_g in h2_th_groups.items():
        m_arr = m_g.to_numpy()
        for h in (5, 10, 15):
            r_v = _get_th_ret(m_arr, h)
            for sp in ("IS", "OOS", "ALL"):
                rows.append(_summarize_split(dts_th[m_arr], r_v[m_arr], sp, "H2_LeadLag", grp_nm, f"{h}d"))

    h2_st_groups = {
        "H2_Stock_A_MinutesLead": (st_e["eod_minutes_z60"] >= 1.5) & (st_e["eod_broker_z60"] <= 0.3) & (st_e["eod_focused_indep_cnt"] >= 1),
        "H2_Stock_B_DualSync": (st_e["eod_minutes_z60"] >= 1.5) & (st_e["eod_broker_z60"] >= 1.5) & (st_e["eod_focused_indep_cnt"] >= 1),
        "H2_Stock_C_BrokerCrowd": (st_e["eod_broker_z60"] >= 1.5) & (st_e["eod_minutes_z60"] <= 0.5) & (st_e["eod_focused_indep_cnt"] >= 1),
    }
    for grp_nm, m_g in h2_st_groups.items():
        m_arr = m_g.to_numpy()
        for h in (5, 10, 15):
            r_v = _compute_stock_excess(hub, ti_s[m_arr], jj_s[m_arr], 1, h)
            for sp in ("IS", "OOS", "ALL"):
                rows.append(_summarize_split(dts_s[m_arr], r_v, sp, "H2_LeadLag", grp_nm, f"{h}d"))

    # H4: OCR Dense Table vs Plain Text
    m_ocr = (st_e["eod_ocr_table_cnt"] >= 1) & (st_e["eod_focused_indep_cnt"] >= 1)
    m_txt = (st_e["eod_ocr_table_cnt"] == 0) & (st_e["eod_focused_indep_cnt"] >= 1)
    for grp_nm, m_g in [("H4_Stock_OCR_Table", m_ocr.to_numpy()), ("H4_Stock_PlainText", m_txt.to_numpy())]:
        for h in (5, 10, 20):
            r_v = _compute_stock_excess(hub, ti_s[m_g], jj_s[m_g], 1, h)
            for sp in ("IS", "OOS", "ALL"):
                rows.append(_summarize_split(dts_s[m_g], r_v, sp, "H4_OCR_vs_Text", grp_nm, f"{h}d"))

    lead_stats = {
        "theme_first_surge_peak_lead_mean": round(float(np.mean(leads_th)), 2) if leads_th else None,
        "theme_first_surge_peak_lead_med": round(float(np.median(leads_th)), 1) if leads_th else None,
        "stock_first_surge_peak_lead_mean": round(float(np.mean(leads_st)), 2) if leads_st else None,
        "stock_first_surge_peak_lead_med": round(float(np.median(leads_st)), 1) if leads_st else None,
    }
    return rows, lead_stats


def eval_h3_overnight_0925(hub: dict, df_st: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    d2i = hub["d2i"]
    bins = [
        ("B1_lt_0pct", -999.0, 0.0),
        ("B2_0_to_2pct", 0.0, 2.0),
        ("B3_2_to_4.5pct", 2.0, 4.5),
        ("B4_4.5_to_7pct", 4.5, 7.0),
        ("B5_gt_7pct", 7.0, 999.0),
    ]
    horizons = [("T0_close", 0), ("T1_next_close", 1), ("T3_close", 3), ("T5_close", 5)]
    mat_rows: list[dict] = []
    hyp_rows: list[dict] = []

    # Universe 1: All preopen_order_cat; Universe 2: Focused single-stock bullish (n_pit_tickers <= 3)
    df_c = pd.read_parquet(
        zc.WORK_DIR / "_cleaned_zsxq_pit.parquet",
        columns=["preopen_trade_date", "is_empty_or_ad", "is_recap", "is_cluster_head", "is_order_cat", "sentiment", "pit_listed_tickers", "n_pit_tickers"],
    )
    foc_df = df_c[(~df_c["is_empty_or_ad"]) & (~df_c["is_recap"]) & (df_c["is_cluster_head"]) & (df_c["is_order_cat"]) & (df_c["sentiment"] == "bullish") & (df_c["preopen_trade_date"] != "") & (df_c["preopen_trade_date"] <= "2026-12-02") & (df_c["n_pit_tickers"] >= 1) & (df_c["n_pit_tickers"] <= 3)]
    foc_rows = []
    for r in foc_df.itertuples(index=False):
        t_i = d2i.get(r.preopen_trade_date)
        if t_i is None: continue
        for c in r.pit_listed_tickers.split(","):
            j_i = hub["c2j"].get(c)
            if j_i is not None: foc_rows.append((r.preopen_trade_date, t_i, j_i))
    sub_foc = pd.DataFrame(foc_rows, columns=["trade_date", "ti", "jj"]).drop_duplicates(["ti", "jj"]).reset_index(drop=True)

    sub_all = df_st[(df_st["preopen_avail_flag"] == 1) & (df_st["preopen_order_cat_cnt"] >= 1) & (df_st["trade_date"] <= "2026-12-02")].copy()
    sub_all["ti"] = sub_all["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    sub_all["jj"] = sub_all["code6"].astype(str).map(hub["c2j"]).fillna(-1).to_numpy(np.int32)
    sub_all = sub_all[(sub_all["ti"] >= 0) & (sub_all["jj"] >= 0)].reset_index(drop=True)

    for univ_nm, sub in [("ALL_preopen_order", sub_all), ("FOCUSED_n3_bullish", sub_foc)]:
        ti, jj = sub["ti"].to_numpy(np.int32), sub["jj"].to_numpy(np.int32)
        dts = sub["trade_date"].astype(str).to_numpy()
        gap_pct = hub["op_ret"][ti, jj] * 100.0
        buy_ok = hub["buyable"][ti, jj]
        valid_px = hub["ht"][ti, jj] & (~hub["is_st"][ti, jj]) & np.isfinite(gap_pct)
        ex_map = {h_nm: _compute_stock_excess(hub, ti, jj, 0, h_d) for h_nm, h_d in horizons}
        for b_nm, lo, hi in bins:
            m_bin = valid_px & (gap_pct >= lo if lo > -900 else gap_pct < hi) & (gap_pct < hi if hi < 900 else gap_pct >= lo)
            m_buy = m_bin & buy_ok
            for sp in ("IS", "OOS", "ALL"):
                sp_mask = np.ones(len(dts), dtype=bool) if sp == "ALL" else ((dts <= IS_END) if sp == "IS" else (dts >= OOS_START))
                row_m = {"universe": univ_nm, "bin": b_nm, "split": sp,
                         "n_raw": int((m_bin & sp_mask).sum()),
                         "unbuyable_zt": int((m_bin & (~buy_ok) & sp_mask).sum()),
                         "n_buyable": int((m_buy & sp_mask).sum())}
                hyp_tag = "H3_Overnight0925" if univ_nm == "ALL_preopen_order" else "H3_Overnight0925_Focused"
                for h_nm, _h_d in horizons:
                    s_stat = _summarize_split(dts[m_buy], ex_map[h_nm][m_buy], sp, hyp_tag, b_nm, h_nm)
                    hyp_rows.append(s_stat)
                    row_m[f"{h_nm}_ex_pct"] = s_stat["event_ex_pct"]
                    row_m[f"{h_nm}_dew_pct"] = s_stat["daily_ew_ex_pct"]
                    row_m[f"{h_nm}_wr_pct"] = s_stat["event_wr_pct"]
                mat_rows.append(row_m)
    return hyp_rows, pd.DataFrame(mat_rows)


def eval_h5_l41_shield(hub: dict, df_st: pd.DataFrame) -> tuple[list[dict], dict]:
    l41_dir = str(zc.SIM / "backtests_astock2/l41_spiral_resonance_sorting_exits_20261203")
    if l41_dir not in sys.path:
        sys.path.insert(0, l41_dir)
    from l41_common import load_l41_pool, load_l41_fwd, load_px_hub, slice_d15_metrics
    from l41_sim_engine import build_l41_queue, run_l41_sim
    from step2_freeze_l41_iv import FROZEN_SPECS, prepare_l41_extras, score_l41_scheme
    from w10_common_scorers import prepare_w10_features

    px = load_px_hub("2026-12-02")
    df_p = load_l41_pool("full")
    fwd = load_l41_fwd("full")
    feat = prepare_w10_features(df_p, px)
    ext = prepare_l41_extras(df_p)
    sp = FROZEN_SPECS["B1"]
    sc, hd, br, rc, tr = score_l41_scheme(feat, ext, sp)
    gap = fwd["gap_pct"].to_numpy(float)

    st_sub = df_st[["trade_date", "code6", "risk_alert_5d_cnt", "eod_risk_alert_cnt", "preopen_risk_alert_cnt"]].copy()
    m_cand = (df_p["date"].astype(str) >= "2025-02-13") & (sc >= sp["thr"]) & (gap >= sp["min_gap"]) & (gap <= sp["max_gap"])
    cands = df_p.loc[m_cand, ["date", "code6", "name"]].copy().reset_index(drop=True)
    cands["branch"] = br[m_cand]
    cands["hold_d"] = hd[m_cand]
    cands["ti"] = cands["date"].astype(str).map(hub["d2i"]).fillna(-1).to_numpy(np.int32)
    cands["jj"] = cands["code6"].astype(str).map(hub["c2j"]).fillna(-1).to_numpy(np.int32)
    cands = cands.merge(st_sub, left_on=["date", "code6"], right_on=["trade_date", "code6"], how="left")
    cands["risk_5d"] = cands["risk_alert_5d_cnt"].fillna(0).to_numpy()

    ti_c, jj_c = cands["ti"].to_numpy(np.int32), cands["jj"].to_numpy(np.int32)
    dts_c = cands["date"].astype(str).to_numpy()
    ex10 = _compute_stock_excess(hub, ti_c, jj_c, 1, 10)
    raw10 = fwd["fwd_10d"].to_numpy(float)[m_cand]

    hyp_rows: list[dict] = []
    m_rk = cands["risk_5d"].to_numpy() >= 1
    m_cln = ~m_rk
    for grp_nm, mg in [("H5_L41Cand_Risk5d_ge1", m_rk), ("H5_L41Cand_Clean", m_cln),
                       ("H5_L41Cand_SG_Risk5d_ge1", m_rk & (cands["branch"] == "SG").to_numpy()),
                       ("H5_L41Cand_SG_Clean", m_cln & (cands["branch"] == "SG").to_numpy()),
                       ("H5_L41Cand_POL_Risk5d_ge1", m_rk & (cands["branch"] == "POL").to_numpy()),
                       ("H5_L41Cand_POL_Clean", m_cln & (cands["branch"] == "POL").to_numpy())]:
        for split in ("IS", "OOS", "ALL"):
            hyp_rows.append(_summarize_split(dts_c[mg], ex10[mg], split, "H5_RiskShield", grp_nm, "10d"))

    # Simulation of B1 Slot1 with entry filter (All branches vs Non-POL) over 2025-02-13..2026-12-02
    rk_lookup = set(zip(st_sub.loc[st_sub["risk_alert_5d_cnt"] >= 1, "trade_date"].astype(str), st_sub.loc[st_sub["risk_alert_5d_cnt"] >= 1, "code6"].astype(str)))
    is_rk_row = np.array([(str(d), str(c).zfill(6)) in rk_lookup for d, c in zip(df_p["date"], df_p["code6"])], dtype=bool)
    sim_cmp = {}
    for s_nm, drop_mask in [
        ("B1_Base", np.zeros(len(df_p), dtype=bool)),
        ("B1_Filter_All_Risk5d", is_rk_row),
        ("B1_Filter_NonPOL_Risk5d", is_rk_row & (br != "POL")),
    ]:
        sc_m = np.where(drop_mask, -1e9, sc)
        qd = build_l41_queue(df_p, px, sc_m, sp["thr"], hd, br, feat["tie_ortho"], rc, tier_arr=tr, end_cutoff="2026-12-02")
        r_sim = run_l41_sim(px, qd, "2025-02-13", "2026-12-02", 30.0, sp["thr"], sp["exit_cfg"], sp["branch_exits"], True, sp["min_gap"], sp["max_gap"], sp["branch_gaps"])
        m_s = slice_d15_metrics(r_sim, "2025-02-13", "2026-12-02", True)
        sim_cmp[s_nm] = {k: m_s[k] for k in ("mult", "ex3_mult", "mdd_pct", "calmar", "n", "wr_pct", "mean_pct", "csi300_excess_pct")}

    # Check in-trade risk_alert + close < MA5 on actual B1 slot1 trades_best.csv >= 2025-02-13
    trd = pd.read_csv(Path(l41_dir) / "trades_best.csv")
    trd["code6"] = trd["code"].astype(str).str.zfill(6)
    trd = trd[trd["entry_date"] >= "2025-02-13"].copy()
    rk_day_set = set(zip(st_sub.loc[st_sub["eod_risk_alert_cnt"] >= 1, "trade_date"].astype(str), st_sub.loc[st_sub["eod_risk_alert_cnt"] >= 1, "code6"].astype(str)))
    trade_triggers = []
    for r in trd.itertuples(index=False):
        t_in = hub["d2i"].get(str(r.entry_date))
        t_out = hub["d2i"].get(str(r.exit_date))
        jj = hub["c2j"].get(str(r.code6))
        if t_in is None or t_out is None or jj is None:
            continue
        trig_info = None
        for t in range(t_in, t_out):
            ds = hub["cal"][t]
            if (ds, r.code6) in rk_day_set:
                dma5 = float(hub["dist_ma5"][t, jj]) if np.isfinite(hub["dist_ma5"][t, jj]) else 0.0
                if dma5 < 0.0 and t + 1 <= t_out and np.isfinite(hub["ao"][t + 1, jj]):
                    new_ret = (float(hub["ao"][t + 1, jj]) / float(r.entry_adj_px) - 1.0 - COST_BPS) * 100.0
                    trig_info = {"name": r.name, "entry": r.entry_date, "exit": r.exit_date, "trig_dt": ds,
                                 "orig_ret_pct": round(float(r.ret_pct), 2), "early_exit_ret_pct": round(new_ret, 2)}
                    break
        if trig_info:
            trade_triggers.append(trig_info)

    # Same early-exit check across ALL 1,237 L4.1 candidates (fixed hold_d exit vs risk+MA5 early exit)
    early_diffs = []
    for r in cands.itertuples(index=False):
        t0, jj, h_d = int(r.ti) + 1, int(r.jj), int(r.hold_d)
        if t0 < 0 or jj < 0 or t0 + h_d >= hub["T"] or not hub["buyable"][t0, jj]:
            continue
        p_in = float(hub["ao"][t0, jj])
        p_end = float(hub["ac"][t0 + h_d - 1, jj])
        if not (np.isfinite(p_in) and p_in > 0 and np.isfinite(p_end) and p_end > 0):
            continue
        orig_r = (p_end / p_in - 1.0 - COST_BPS) * 100.0
        for t in range(t0, t0 + h_d - 1):
            if (hub["cal"][t], r.code6) in rk_day_set:
                dma5 = float(hub["dist_ma5"][t, jj]) if np.isfinite(hub["dist_ma5"][t, jj]) else 0.0
                if dma5 < 0.0 and np.isfinite(hub["ao"][t + 1, jj]):
                    new_r = (float(hub["ao"][t + 1, jj]) / p_in - 1.0 - COST_BPS) * 100.0
                    early_diffs.append({"date": r.date, "name": r.name, "branch": r.branch, "trig_dt": hub["cal"][t],
                                        "orig_ret_pct": round(orig_r, 2), "early_ret_pct": round(new_r, 2),
                                        "diff_pp": round(new_r - orig_r, 2)})
                    break

    h5_meta = {
        "n_l41_cands": int(len(cands)),
        "n_risk5d_cands": int(m_rk.sum()),
        "raw10_risk5d_mean_pct": round(float(np.nanmean(raw10[m_rk]) * 100.0), 3) if m_rk.any() else None,
        "raw10_clean_mean_pct": round(float(np.nanmean(raw10[m_cln]) * 100.0), 3) if m_cln.any() else None,
        "slot1_sim_comparison": sim_cmp,
        "slot1_early_exit_triggers": trade_triggers,
        "cand_early_exit_n": len(early_diffs),
        "cand_early_exit_mean_diff_pp": round(float(np.mean([x["diff_pp"] for x in early_diffs])), 3) if early_diffs else 0.0,
        "cand_early_exit_samples": early_diffs[:15],
    }
    return hyp_rows, h5_meta


def main() -> int:
    t0 = time.time()
    hub = load_eval_hub()
    df_th = pd.read_parquet(zc.OUT_THEME_PQ)
    df_st = pd.read_parquet(zc.OUT_STOCK_PQ)

    baskets = _build_theme_baskets(hub, df_th)
    rows_h124, lead_stats = eval_h1_h2(hub, df_th, df_st, baskets)
    rows_h3, df_mat = eval_h3_overnight_0925(hub, df_st)
    rows_h5, h5_meta = eval_h5_l41_shield(hub, df_st)

    df_res = pd.DataFrame(rows_h124 + rows_h3 + rows_h5)
    df_res.to_csv(zc.WORK_DIR / "hypothesis_results.csv", index=False)
    df_mat.to_csv(zc.WORK_DIR / "overnight_0925_matrix.csv", index=False)

    meta = {
        "lead_stats": lead_stats,
        "h5_meta": h5_meta,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (zc.WORK_DIR / "step3_eval_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== LEAD STATS ===", json.dumps(lead_stats, ensure_ascii=False))
    print("\n=== OOS HYPOTHESIS SUMMARY (horizon=10d or T1/T3/T5) ===")
    oos_sub = df_res[(df_res["split"] == "OOS") & (df_res["horizon"].isin(["10d", "T1_next_close", "T3_close", "T5_close"]))]
    print(oos_sub[["hypothesis", "group", "horizon", "n_events", "n_days", "event_ex_pct", "daily_ew_ex_pct", "event_wr_pct", "payoff_ratio"]].to_string(index=False))
    print("\n=== OVERNIGHT 0925 MATRIX (ALL & OOS) ===")
    print(df_mat[df_mat["split"].isin(["IS", "OOS"])].to_string(index=False))
    print("\n=== H5 L4.1 RISK SHIELD ===", json.dumps(h5_meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
