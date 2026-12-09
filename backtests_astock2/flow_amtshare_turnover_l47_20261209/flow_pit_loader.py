"""Strictly PIT flow, turnover-share, margin, LHB, and real-turnover loader."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SF_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
JP_PQ = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209/joint_daily_panel.parquet"

SF_COLS = [
    "date", "code6", "mkt", "is_st", "open", "close", "adj_close", "amt_yi",
    "real_free_mcap_yi", "amt_20d_mean", "is_yizi", "is_dt", "open_ret",
    "lhb_listed", "lhb_inst_net_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi",
    "lhb_north_net_yi", "margin_elig", "rzye_yi", "rzmre_yi", "rzjme_yi", "rz_amt_share",
]


def load_pit_flow_table(cutoff: str, need_fwd: bool = False) -> pd.DataFrame:
    """Load stock_flow_chip_pit <= cutoff and derive strictly PIT rolling flow/turnover."""
    cols = list(SF_COLS) if need_fwd else [
        c for c in SF_COLS if c not in ("open", "close", "adj_close", "is_yizi", "is_dt", "open_ret")
    ]
    sf = pd.read_parquet(
        SF_PQ, columns=cols,
        filters=[("date", "<=", cutoff), ("mkt", "in", ["SH10", "SZ10", "20cm"])],
    )
    sf = sf.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    # Market total turnover on active non-ST SH10/SZ10/20cm stocks (strictly same-day)
    amt_ns = np.where(~sf["is_st"].to_numpy(bool), sf["amt_yi"].to_numpy(np.float64), 0.0)
    sf["_amt_ns"] = amt_ns
    mkt_amt_s = sf.groupby("date", sort=False)["_amt_ns"].transform("sum").clip(lower=100.0)
    sf["stk_share_mkt"] = (sf["amt_yi"].astype(np.float64) / mkt_amt_s).astype(np.float32)
    sf.drop(columns=["_amt_ns"], inplace=True)

    rfmv = sf["real_free_mcap_yi"].to_numpy(np.float64)
    amt = sf["amt_yi"].to_numpy(np.float64)
    valid_rf = np.isfinite(rfmv) & (rfmv > 0.0)
    sf["real_turn_pit"] = np.where(valid_rf, amt / rfmv * 100.0, np.nan).astype(np.float32)

    g = sf.groupby("code6", sort=False)
    sh20 = g["stk_share_mkt"].rolling(20, min_periods=5).mean().reset_index(level=0, drop=True)
    sf["amt_share_mkt_chg20"] = (sf["stk_share_mkt"] / sh20.clip(lower=1e-9)).astype(np.float32)

    rt20 = g["real_turn_pit"].rolling(20, min_periods=5).mean().reset_index(level=0, drop=True)
    sf["real_turn_20d_pit"] = rt20.astype(np.float32)
    sf["real_turn_ratio20"] = (sf["real_turn_pit"] / rt20.clip(lower=1e-4)).astype(np.float32)
    sf["real_turn_20d_amtmean"] = np.where(
        valid_rf, sf["amt_20d_mean"].to_numpy(np.float64) / rfmv * 100.0, np.nan
    ).astype(np.float32)

    # Margin features (strictly pit_avail_date == date; NaN when margin_elig is not True)
    mg_ok = sf["margin_elig"].fillna(False).to_numpy(bool)
    rzj = np.where(mg_ok, sf["rzjme_yi"].to_numpy(np.float64), np.nan)
    rzm = np.where(mg_ok, sf["rzmre_yi"].to_numpy(np.float64), np.nan)
    rzy = np.where(mg_ok, sf["rzye_yi"].to_numpy(np.float64), np.nan)
    rzs = np.where(mg_ok, sf["rz_amt_share"].to_numpy(np.float64), np.nan)
    sf["_rzj"] = rzj
    sf["_prev_amt"] = g["amt_yi"].shift(1).to_numpy(np.float64)
    m_amt = np.where((rzm > 0) & (rzs > 1e-6), rzm / rzs, sf["_prev_amt"].to_numpy(np.float64))
    sf["rzjme_to_amt"] = np.where(mg_ok & (amt > 0), rzj / amt * 100.0, np.nan).astype(np.float32)
    sf["rzjme_to_mamt"] = np.where(mg_ok & (m_amt > 0), rzj / m_amt * 100.0, np.nan).astype(np.float32)
    rzj5 = g["_rzj"].rolling(5, min_periods=3).sum().reset_index(level=0, drop=True).to_numpy(np.float64)
    sf["rzjme_5d_to_rfmv"] = np.where(mg_ok & valid_rf, rzj5 / rfmv * 100.0, np.nan).astype(np.float32)
    sf["rz_amt_share_pct"] = np.where(mg_ok, rzs * 100.0, np.nan).astype(np.float32)
    sf["rzye_to_rfmv"] = np.where(mg_ok & valid_rf, rzy / rfmv * 100.0, np.nan).astype(np.float32)
    sf.drop(columns=["_rzj", "_prev_amt"], inplace=True)

    # LHB features (conditional on lhb_listed & 5d trailing cumulative)
    lhb_on = sf["lhb_listed"].fillna(False).to_numpy(bool)
    sf["_lhb_on"] = lhb_on.astype(np.int8)
    lhb_5d_cnt = g["_lhb_on"].rolling(5, min_periods=1).sum().reset_index(level=0, drop=True).to_numpy()
    sf["lhb_listed_5d"] = lhb_5d_cnt >= 1
    for col, nm in [
        ("lhb_youzi_net_yi", "youzi"),
        ("lhb_quant_net_yi", "quant"),
        ("lhb_north_net_yi", "north"),
        ("lhb_inst_net_yi", "inst"),
    ]:
        v = sf[col].to_numpy(np.float64)
        sf[f"lhb_{nm}_to_amt"] = np.where(lhb_on & (amt > 0), v / amt * 100.0, np.nan).astype(np.float32)
        sf["_tmp_v"] = np.where(lhb_on & np.isfinite(v), v, 0.0)
        s5 = g["_tmp_v"].rolling(5, min_periods=1).sum().reset_index(level=0, drop=True).to_numpy(np.float64)
        sf[f"lhb_{nm}_5d_to_rfmv"] = np.where((lhb_5d_cnt >= 1) & valid_rf, s5 / rfmv * 100.0, np.nan).astype(np.float32)
    sf.drop(columns=["_lhb_on", "_tmp_v"], inplace=True)
    return sf


def attach_sw2_and_align_df(
    df: pd.DataFrame, px: dict[str, Any], ctx43: dict[str, Any], sf: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Compute PIT SW2 turnover share and align all flow/turnover arrays 1:1 to df."""
    T, K2, unk_k = int(px["T"]), int(ctx43["K2"]), int(ctx43["unk_k"])
    sw2_m = ctx43["stock_sw2"]
    ht, is_st, amt_m = px["ht"], px["is_st"], px["amt_yi"]
    sw2_tot = np.zeros((T, K2), dtype=np.float64)
    sw2_n = np.zeros((T, K2), dtype=np.int32)
    for t in range(T):
        sk = sw2_m[t]
        ok = ht[t] & (~is_st[t]) & (sk >= 0) & (sk != unk_k) & np.isfinite(amt_m[t])
        if ok.any():
            sv = sk[ok]
            sw2_n[t] = np.bincount(sv, minlength=K2)
            sw2_tot[t] = np.bincount(sv, weights=amt_m[t, ok].astype(np.float64), minlength=K2)

    ti = np.clip(df["sig_ti"].to_numpy(np.int32), 0, T - 1)
    jj = df["j"].to_numpy(np.int32)
    row_sk = sw2_m[ti, jj]
    vk = (row_sk >= 0) & (row_sk != unk_k)
    sk_s = np.maximum(row_sk, 0)
    tot_r = sw2_tot[ti, sk_s]
    n_r = sw2_n[ti, sk_s]
    amt_r = amt_m[ti, jj].astype(np.float64)
    amt_share_sw2 = np.where(vk & (tot_r > 0), amt_r / tot_r * 100.0, np.nan).astype(np.float32)
    amt_share_sw2_ex = np.where(vk & (tot_r > 0) & (n_r > 0), (amt_r / tot_r) * n_r, np.nan).astype(np.float32)

    keys = df[["date", "code6"]].copy()
    keys["date"] = keys["date"].astype(str)
    keys["code6"] = keys["code6"].astype(str).str.zfill(6)
    keep_cols = [
        "date", "code6", "amt_yi", "real_free_mcap_yi", "amt_share_mkt_chg20",
        "real_turn_pit", "real_turn_20d_pit", "real_turn_ratio20", "real_turn_20d_amtmean",
        "margin_elig", "rzjme_to_amt", "rzjme_to_mamt", "rzjme_5d_to_rfmv",
        "rz_amt_share_pct", "rzye_to_rfmv", "lhb_listed", "lhb_listed_5d",
        "lhb_youzi_to_amt", "lhb_quant_to_amt", "lhb_north_to_amt", "lhb_inst_to_amt",
        "lhb_youzi_5d_to_rfmv", "lhb_quant_5d_to_rfmv", "lhb_north_5d_to_rfmv",
    ]
    m = keys.merge(sf[keep_cols], on=["date", "code6"], how="left")
    out: dict[str, np.ndarray] = {
        "amt_share_sw2": amt_share_sw2,
        "amt_share_sw2_ex": amt_share_sw2_ex,
        "sw2_n": np.where(vk, n_r, 0).astype(np.int32),
    }
    for c in keep_cols[2:]:
        if c in ("margin_elig", "lhb_listed", "lhb_listed_5d"):
            out[c] = m[c].fillna(False).to_numpy(bool)
        else:
            out[c] = m[c].to_numpy(np.float32)
    return out


def compute_true_fwd_and_c300(
    df: pd.DataFrame, sf_px: pd.DataFrame, horizons: tuple[int, ...] = (10, 15),
) -> dict[str, np.ndarray]:
    """Compute non-truncated net-30bps open-to-open returns & matched CSI300 excess up to 2026-12-08."""
    jp = pd.read_parquet(JP_PQ, columns=["csi300_open"]).sort_index()
    dates = sorted(sf_px["date"].unique())
    d2i = {d: i for i, d in enumerate(dates)}
    codes = sorted(sf_px["code6"].unique())
    c2j = {c: j for j, c in enumerate(codes)}
    T, N = len(dates), len(codes)

    ti = sf_px["date"].map(d2i).to_numpy(np.int32)
    jj = sf_px["code6"].map(c2j).to_numpy(np.int32)
    ao_v = np.where(sf_px["close"] > 0, sf_px["open"] * (sf_px["adj_close"] / sf_px["close"]), np.nan)
    lim = np.where(sf_px["mkt"].isin(["SH10", "SZ10"]), 0.095, 0.195)
    buy_v = (~sf_px["is_yizi"].to_numpy(bool)) & (sf_px["open"].to_numpy() > 0) & np.isfinite(ao_v) & (sf_px["open_ret"].to_numpy() < lim)
    sell_v = (~sf_px["is_dt"].to_numpy(bool)) & (sf_px["open"].to_numpy() > 0) & np.isfinite(ao_v)

    ao = np.full((T, N), np.nan, dtype=np.float64)
    buy_ok = np.zeros((T, N), dtype=bool)
    sell_ok = np.zeros((T, N), dtype=bool)
    ao[ti, jj] = ao_v
    buy_ok[ti, jj] = buy_v
    sell_ok[ti, jj] = sell_v
    c3o = jp.reindex(dates)["csi300_open"].to_numpy(np.float64)

    r_ti = df["date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
    r_jj = df["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
    c_buy, c_sell = 0.00125, 0.00175
    M = len(df)
    res: dict[str, np.ndarray] = {}
    ent_ti = r_ti + 1
    valid_e = (r_ti >= 0) & (r_jj >= 0) & (ent_ti < T)
    ok_in = np.zeros(M, dtype=bool)
    ok_in[valid_e] = buy_ok[ent_ti[valid_e], r_jj[valid_e]]

    for h in horizons:
        ret_h = np.full(M, np.nan, dtype=np.float32)
        ex_h = np.full(M, np.nan, dtype=np.float32)
        idx_ok = np.flatnonzero(ok_in & (ent_ti + h < T))
        et_v, j_v = ent_ti[idx_ok], r_jj[idx_ok]
        xt0 = et_v + h
        fast = sell_ok[xt0, j_v]
        if fast.any():
            fi = idx_ok[fast]
            p_in = ao[et_v[fast], j_v[fast]]
            p_ex = ao[xt0[fast], j_v[fast]]
            r = (p_ex * (1.0 - c_sell)) / (p_in * (1.0 + c_buy)) - 1.0
            c3r = c3o[xt0[fast]] / c3o[et_v[fast]] - 1.0
            ret_h[fi] = r.astype(np.float32)
            ex_h[fi] = (r - c3r).astype(np.float32)
        for pos_s in np.flatnonzero(~fast):
            ri = int(idx_ok[pos_s])
            et, m_j = int(et_v[pos_s]), int(j_v[pos_s])
            xt = et + h
            while xt < T and (not sell_ok[xt, m_j]):
                xt += 1
            if xt < T:
                p_in, p_ex = ao[et, m_j], ao[xt, m_j]
                if np.isfinite(p_in) and p_in > 0 and np.isfinite(p_ex) and p_ex > 0:
                    r = (p_ex * (1.0 - c_sell)) / (p_in * (1.0 + c_buy)) - 1.0
                    ret_h[ri] = float(r)
                    if np.isfinite(c3o[et]) and c3o[et] > 0 and np.isfinite(c3o[xt]) and c3o[xt] > 0:
                        ex_h[ri] = float(r - (c3o[xt] / c3o[et] - 1.0))
        res[f"fwd_{h}d"] = ret_h
        res[f"ex300_{h}d"] = ex_h
    return res
