#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_anchor_state.py — Causal rolling technicals and big-cap youzi anchor tracking."""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_technicals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    g = df.groupby("code6", sort=False)
    for w in (5, 10, 20, 60):
        df[f"ma{w}"] = g["adj_close"].transform(lambda s: s.rolling(w, min_periods=w).mean())
        df[f"dist_ma{w}"] = df["adj_close"] / df[f"ma{w}"] - 1.0

    df["amt_5d_mean_prev"] = g["amt_yi"].transform(lambda s: s.rolling(5, min_periods=3).mean().shift(1))
    df["vol_ratio_5d"] = np.where(df["amt_5d_mean_prev"] > 0, df["amt_yi"] / df["amt_5d_mean_prev"], np.nan)
    df["amt_20d_max"] = g["amt_yi"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df["amt_30d_max"] = g["amt_yi"].transform(lambda s: s.rolling(30, min_periods=1).max())
    df["amt_20d_mean"] = g["amt_yi"].transform(lambda s: s.rolling(20, min_periods=1).mean())
    df["high_10d"] = g["adj_high"].transform(lambda s: s.rolling(10, min_periods=1).max())
    df["high_20d"] = g["adj_high"].transform(lambda s: s.rolling(20, min_periods=1).max())
    df["dd_from_10d_high"] = df["adj_close"] / df["high_10d"] - 1.0
    df["dd_from_20d_high"] = df["adj_close"] / df["high_20d"] - 1.0
    df["max_streak_25d"] = g["streak"].transform(lambda s: s.rolling(25, min_periods=1).max())
    df["real_turn"] = np.where(df["real_free_mcap_yi"].fillna(0.0) > 0, df["amt_yi"] / df["real_free_mcap_yi"] * 100.0, df["turn_pct"])

    df["is_yang"] = (df["close"] > df["open"]) & (df["ret"] > 0)
    prev_c = g["adj_close"].shift(1)
    prev_o = g["adj_open"].shift(1)
    prev_ma5 = g["ma5"].shift(1)
    prev_ret = g["ret"].shift(1)
    df["cross_ma5"] = (df["adj_close"] > df["ma5"]) & (prev_c <= prev_ma5)
    df["yang_engulf"] = df["is_yang"] & (prev_ret < 0) & (df["adj_close"] > prev_o)

    codes = df["code6"].to_numpy()
    izt = df["is_zt"].to_numpy(bool)
    iyz = df["is_yizi"].to_numpy(bool)
    dsz = np.full(len(df), 999, dtype=np.int32)
    yzs = np.zeros(len(df), dtype=np.int16)
    cur_d, cur_y, prev_c6 = 999, 0, ""
    for i in range(len(df)):
        if codes[i] != prev_c6:
            cur_d, cur_y, prev_c6 = 999, 0, codes[i]
        cur_d = 0 if izt[i] else (cur_d + 1 if cur_d < 999 else 999)
        cur_y = (cur_y + 1) if iyz[i] else 0
        dsz[i], yzs[i] = cur_d, cur_y
    df["days_since_zt"] = dsz
    df["yz_streak"] = yzs
    return df


def compute_rolling_anchors(df: pd.DataFrame, lhb_canon: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal (<= t) rolling anchor & multi-seat repeat tracking."""
    df = df.copy()
    yz_seats = lhb_canon[(lhb_canon["bucket"] == "YOUZI") & (lhb_canon["NET"] >= 0.30)]
    seat_map: dict[tuple[str, str], list[str]] = {}
    for (d, c6), g in yz_seats.groupby(["date", "code6"]):
        seat_map[(d, c6)] = g["dept_code"].tolist()

    df["is_anchor_50m"] = (df["lhb1d_yz_max_net_yi"] >= 0.50) | (df["lhb1d_yz_pos_net_yi"] >= 1.00)
    df["is_anchor_80m"] = (df["lhb1d_yz_max_net_yi"] >= 0.80) | (df["lhb1d_yz_pos_net_yi"] >= 1.50)
    df["is_anchor_1y"] = (df["lhb1d_yz_max_net_yi"] >= 1.00) | (df["lhb1d_yz_pos_net_yi"] >= 2.00)
    df["is_anchor_qni"] = (
        (df["lhb1d_quant_net_yi"] + df["lhb1d_north_net_yi"] + df["lhb1d_inst_net_yi"] >= 0.50)
        | (df["lhb1d_quant_max_net_yi"] >= 0.50)
    )
    df["is_yz_sell_ev"] = (df["lhb1d_yz_net_yi"] <= -0.30) | (df["lhb1d_yz_max_sell_yi"] >= 0.50)

    n = len(df)
    a50_dt = np.full(n, "", dtype=object)
    a80_dt = np.full(n, "", dtype=object)
    ds_a50 = np.full(n, 999, dtype=np.int32)
    ds_a80 = np.full(n, 999, dtype=np.int32)
    ds_a1y = np.full(n, 999, dtype=np.int32)
    ds_sell = np.full(n, 999, dtype=np.int32)
    c50_cls = np.full(n, np.nan)
    c50_avg = np.full(n, np.nan)
    c80_cls = np.full(n, np.nan)
    c80_avg = np.full(n, np.nan)
    a50_net = np.zeros(n)
    a50_mnet = np.zeros(n)
    pk_since = np.full(n, np.nan)
    lo_since = np.full(n, np.nan)
    amt_pk_since = np.full(n, np.nan)
    lo_since_sell = np.full(n, np.nan)
    start_yang_low = np.full(n, np.nan)
    cnt20 = np.zeros(n, dtype=np.int16)
    cnt30 = np.zeros(n, dtype=np.int16)
    qni30 = np.zeros(n, dtype=np.int16)
    yz20_pos = np.zeros(n)
    yz20_net = np.zeros(n)
    q20_net = np.zeros(n)
    n20_net = np.zeros(n)
    i20_net = np.zeros(n)
    dist_seats20 = np.zeros(n, dtype=np.int16)
    rep_seats25 = np.zeros(n, dtype=np.int16)
    lasa_mean5 = np.zeros(n)
    return _fill_anchor_arrays(
        df, seat_map, a50_dt, a80_dt, ds_a50, ds_a80, ds_a1y, ds_sell,
        c50_cls, c50_avg, c80_cls, c80_avg, a50_net, a50_mnet, pk_since, lo_since,
        amt_pk_since, lo_since_sell, start_yang_low, cnt20, cnt30, qni30,
        yz20_pos, yz20_net, q20_net, n20_net, i20_net, dist_seats20, rep_seats25, lasa_mean5,
    )


def _fill_anchor_arrays(
    df, seat_map, a50_dt, a80_dt, ds_a50, ds_a80, ds_a1y, ds_sell,
    c50_cls, c50_avg, c80_cls, c80_avg, a50_net, a50_mnet, pk_since, lo_since,
    amt_pk_since, lo_since_sell, start_yang_low, cnt20, cnt30, qni30,
    yz20_pos, yz20_net, q20_net, n20_net, i20_net, dist_seats20, rep_seats25, lasa_mean5,
) -> pd.DataFrame:
    from collections import deque
    codes = df["code6"].to_numpy()
    dts = df["date"].astype(str).to_numpy()
    ac = df["adj_close"].to_numpy(float)
    ah = df["adj_high"].to_numpy(float)
    al = df["adj_low"].to_numpy(float)
    aa = df["adj_avg"].to_numpy(float)
    amt = df["amt_yi"].to_numpy(float)
    ret = df["ret"].to_numpy(float)
    izt = df["is_zt"].to_numpy(bool)
    a50 = df["is_anchor_50m"].to_numpy(bool)
    a80 = df["is_anchor_80m"].to_numpy(bool)
    a1y = df["is_anchor_1y"].to_numpy(bool)
    aqni = df["is_anchor_qni"].to_numpy(bool)
    asell = df["is_yz_sell_ev"].to_numpy(bool)
    yzp = df["lhb1d_yz_pos_net_yi"].to_numpy(float)
    yzn = df["lhb1d_yz_net_yi"].to_numpy(float)
    yzmn = df["lhb1d_yz_max_net_yi"].to_numpy(float)
    qn = df["lhb1d_quant_net_yi"].to_numpy(float)
    nn = df["lhb1d_north_net_yi"].to_numpy(float)
    inn = df["lhb1d_inst_net_yi"].to_numpy(float)
    lasa = df["lhb1d_lasa_amt_pct"].to_numpy(float)

    prev_c = ""
    q20, q30, q5, q_seats = deque(), deque(), deque(), deque()
    d50 = d80 = d1y = dsell = 999
    cur_50_dt = cur_80_dt = ""
    c5c = c5a = c8c = c8a = pk = lo = apk = lss = syl = np.nan
    n5 = mn5 = 0.0
    for i in range(len(df)):
        if codes[i] != prev_c:
            prev_c = codes[i]
            q20.clear(); q30.clear(); q5.clear(); q_seats.clear()
            d50 = d80 = d1y = dsell = 999
            cur_50_dt = cur_80_dt = ""
            c5c = c5a = c8c = c8a = pk = lo = apk = lss = syl = np.nan
            n5 = mn5 = 0.0
        else:
            if d50 < 999: d50 += 1
            if d80 < 999: d80 += 1
            if d1y < 999: d1y += 1
            if dsell < 999: dsell += 1
            if d50 < 999:
                pk = max(pk, ah[i]) if np.isfinite(pk) else ah[i]
                lo = min(lo, al[i]) if np.isfinite(lo) else al[i]
                apk = max(apk, amt[i]) if np.isfinite(apk) else amt[i]
            if dsell < 999:
                lss = min(lss, al[i]) if np.isfinite(lss) else al[i]

        if a50[i]:
            d50, cur_50_dt, c5c, c5a, n5, mn5 = 0, dts[i], ac[i], aa[i], yzp[i], yzmn[i]
            pk, lo, apk = ah[i], al[i], amt[i]
        if a80[i]:
            d80, cur_80_dt, c8c, c8a = 0, dts[i], ac[i], aa[i]
        if a1y[i]:
            d1y = 0
        if asell[i]:
            dsell, lss = 0, al[i]
        if a50[i] or izt[i] or ret[i] >= 0.05:
            syl = al[i]

        q20.append((i, a50[i], yzp[i], yzn[i], qn[i], nn[i], inn[i]))
        while q20 and i - q20[0][0] >= 20: q20.popleft()
        q30.append((i, a50[i], aqni[i]))
        while q30 and i - q30[0][0] >= 30: q30.popleft()
        q5.append(lasa[i])
        if len(q5) > 5: q5.popleft()
        sts = seat_map.get((dts[i], codes[i]), [])
        if sts: q_seats.append((i, sts))
        while q_seats and i - q_seats[0][0] >= 25: q_seats.popleft()

        sc20, sc25 = {}, {}
        for j, sl in q_seats:
            for s in sl:
                sc25[s] = sc25.get(s, 0) + 1
                if i - j < 20:
                    sc20[s] = sc20.get(s, 0) + 1

        a50_dt[i], a80_dt[i] = cur_50_dt, cur_80_dt
        ds_a50[i], ds_a80[i], ds_a1y[i], ds_sell[i] = d50, d80, d1y, dsell
        c50_cls[i], c50_avg[i], c80_cls[i], c80_avg[i] = c5c, c5a, c8c, c8a
        a50_net[i], a50_mnet[i] = n5, mn5
        pk_since[i], lo_since[i], amt_pk_since[i] = pk, lo, apk
        lo_since_sell[i], start_yang_low[i] = lss, syl
        cnt20[i] = sum(x[1] for x in q20)
        cnt30[i] = sum(x[1] for x in q30)
        qni30[i] = sum(x[2] for x in q30)
        yz20_pos[i] = sum(x[2] for x in q20)
        yz20_net[i] = sum(x[3] for x in q20)
        q20_net[i] = sum(x[4] for x in q20)
        n20_net[i] = sum(x[5] for x in q20)
        i20_net[i] = sum(x[6] for x in q20)
        dist_seats20[i] = len(sc20)
        rep_seats25[i] = sum(1 for v in sc25.values() if v >= 2)
        lasa_mean5[i] = sum(q5) / len(q5)

    out_cols = {
        "anchor_50m_date": a50_dt, "anchor_80m_date": a80_dt,
        "days_since_anchor_50m": ds_a50, "days_since_anchor_80m": ds_a80, "days_since_anchor_1y": ds_a1y,
        "days_since_yz_sell": ds_sell, "anchor_50m_close": c50_cls, "anchor_50m_avg": c50_avg,
        "anchor_80m_close": c80_cls, "anchor_80m_avg": c80_avg, "anchor_50m_yz_net": a50_net,
        "anchor_50m_yz_max_net": a50_mnet, "peak_since_anchor": pk_since, "min_since_anchor": lo_since,
        "amt_peak_since_anchor": amt_pk_since, "min_low_since_yz_sell": lo_since_sell,
        "start_yang_low_25d": start_yang_low, "anchor_cnt_20d": cnt20, "anchor_cnt_30d": cnt30,
        "qni_anchor_cnt_30d": qni30, "yz_cum_pos_net_20d": yz20_pos, "yz_cum_net_20d": yz20_net,
        "quant_cum_net_20d": q20_net, "north_cum_net_20d": n20_net, "inst_cum_net_20d": i20_net,
        "yz_distinct_seats_20d": dist_seats20, "yz_repeat_seats_25d": rep_seats25,
        "lasa_amt_pct_mean5": lasa_mean5,
    }
    for k, v in out_cols.items():
        df[k] = v
    df["pnl_vs_anchor50_close"] = df["adj_close"] / df["anchor_50m_close"] - 1.0
    df["pnl_vs_anchor50_avg"] = df["adj_close"] / df["anchor_50m_avg"] - 1.0
    df["pnl_vs_anchor80_close"] = df["adj_close"] / df["anchor_80m_close"] - 1.0
    df["dd_from_anchor_peak"] = df["adj_close"] / df["peak_since_anchor"] - 1.0
    return df
