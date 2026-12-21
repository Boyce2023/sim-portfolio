#!/usr/bin/env python3
"""3-Way Orthogonal Matrix: astock2 (Timing) x astock (C03 Tape) x Track R2 (PIT Events).

ZERO traditional financial ratios, ZERO yfinance, strict adj_open=open/qfq_factor & adj_close=close/qfq_factor.
Outputs:
  - research_3way_ortho_matrix.json
  - Prints compact <=2KB verification summary + Q8 top-5 extremes.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
RD = ROOT / "backtests_astock/rd_track_leader_alpha_20261221"
DATA = ROOT / "data"
SSOT_2Y = ROOT / "backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
L3_POOLS = DATA / "mainline_master/l3_core_pools_latest.json"
A2_WAVES = RD / "a2_track_wave_starts_5y_pit.parquet"
A1_TAPE = RD / "a1_tape_identity_5y_pit.parquet"
R2_EV = RD / "research_event_archetypes_5y_pit.parquet"
R2_ADD = RD / "research_r1_addons_5y_pit.parquet"
OUT_JSON = RD / "research_3way_ortho_matrix.json"

FRIC_PCT = 1.20  # 120 bps round-trip in percent units
START_ALL = "2020-12-01"
END_ALL = "2026-12-18"


def load_hs300(cal: np.ndarray) -> np.ndarray:
    cands = [
        ROOT / "backtests_astock2/rd049_traffic_light_granular_20261126/_cache/raw_idx_sh000300.parquet",
        ROOT / "backtests_astock2/commodities_leadlag_10y_20261123/data_cache/sh000300.parquet",
    ]
    for p in cands:
        if p.exists():
            df = pd.read_parquet(p)
            dc = next((c for c in ("date", "trade_date") if c in df.columns), df.columns[0])
            cc = next((c for c in ("close", "adj_close", "CLOSE") if c in df.columns), None)
            if cc is None:
                continue
            s = df[[dc, cc]].copy()
            s[dc] = pd.to_datetime(s[dc]).to_numpy(dtype="datetime64[D]")
            s = s.drop_duplicates(dc).set_index(dc)[cc]
            arr = pd.Series(index=cal, dtype=float)
            inter = s.index.intersection(cal)
            arr.loc[inter] = s.loc[inter].astype(float)
            arr = arr.ffill().bfill()
            if arr.notna().all() and str(s.index.max()) >= "2026-11-01":
                return arr.to_numpy(dtype=np.float64)
    return np.full(len(cal), np.nan, dtype=np.float64)


def load_prices() -> dict:
    cols = ["date", "ticker", "open", "close", "adj_close", "qfq_factor", "volume"]
    a1 = pd.read_parquet(DATA / "cn_hk_price_db/a_daily.parquet", columns=cols)
    a2 = pd.read_parquet(DATA / "cn_hk_price_db/a_delisted_daily.parquet", columns=cols)
    ad = pd.concat([a1, a2], ignore_index=True)
    ad = ad[(ad["date"] >= START_ALL) & (ad["date"] <= END_ALL)].copy()
    ad["code6"] = ad["ticker"].astype(str).str.slice(0, 6)
    ad["date"] = pd.to_datetime(ad["date"]).to_numpy(dtype="datetime64[D]")
    ad = ad.drop_duplicates(["date", "code6"], keep="first")
    del a1, a2

    dates = np.sort(ad["date"].unique())
    codes = np.sort(ad["code6"].unique())
    n_t, n_s = len(dates), len(codes)
    ri = np.searchsorted(dates, ad["date"].to_numpy())
    ci = np.searchsorted(codes, ad["code6"].to_numpy())

    def fill(df_src: pd.DataFrame, col: str) -> np.ndarray:
        m = np.full((n_t, n_s), np.nan, dtype=np.float32)
        m[ri, ci] = pd.to_numeric(df_src[col], errors="coerce").to_numpy(dtype=np.float32)
        return m

    o_raw, c_raw, qfq, vol = fill(ad, "open"), fill(ad, "close"), fill(ad, "qfq_factor"), fill(ad, "volume")
    del ad
    qfq_ok = np.where((np.isfinite(qfq)) & (qfq > 0), qfq, np.nan).astype(np.float32)
    adj_o = (o_raw / qfq_ok).astype(np.float32)
    adj_c = (c_raw / qfq_ok).astype(np.float32)
    adj_c_ff = pd.DataFrame(adj_c).ffill().to_numpy(dtype=np.float32)
    ma5 = pd.DataFrame(adj_c_ff).rolling(5, min_periods=5).mean().to_numpy(dtype=np.float32)
    prev_c_raw = np.vstack([np.full((1, n_s), np.nan, dtype=np.float32), c_raw[:-1]])
    prev_adj_c = np.vstack([np.full((1, n_s), np.nan, dtype=np.float32), adj_c_ff[:-1]])

    is_20 = np.array([str(c).startswith(("30", "68")) for c in codes], dtype=bool)
    lim_thr = np.where(is_20, 0.195, 0.095).astype(np.float32)[None, :]
    open_gap_raw = np.where((prev_c_raw > 0) & np.isfinite(o_raw), o_raw / prev_c_raw - 1.0, np.nan)
    open_gap_pct = np.where((prev_adj_c > 0) & np.isfinite(adj_o), (adj_o / prev_adj_c - 1.0) * 100.0, np.nan).astype(np.float32)
    unbuy = (
        (~np.isfinite(adj_o)) | (adj_o <= 0) | (~np.isfinite(vol)) | (vol <= 0)
        | (~np.isfinite(prev_c_raw)) | (prev_c_raw <= 0)
        | (np.isfinite(open_gap_raw) & (open_gap_raw >= (lim_thr - 0.003)))
    )
    return {
        "dates": dates, "codes": codes,
        "dt2i": {pd.Timestamp(d): i for i, d in enumerate(dates)},
        "cd2j": {str(c): j for j, c in enumerate(codes)},
        "adj_o": adj_o, "adj_c": adj_c_ff, "qfq": qfq_ok, "ma5": ma5,
        "open_gap_pct": open_gap_pct, "unbuy": unbuy,
        "hs300": load_hs300(dates),
    }


def build_event_index() -> tuple[dict, dict]:
    ev = pd.read_parquet(R2_EV, columns=["trade_date", "code6", "sub_type"])
    ad = pd.read_parquet(R2_ADD, columns=["trade_date", "code6", "sub_type"])
    all_ev = pd.concat([ev, ad], ignore_index=True)
    all_ev["dt"] = pd.to_datetime(all_ev["trade_date"]).to_numpy(dtype="datetime64[D]")
    all_ev["code6"] = all_ev["code6"].astype(str).str.slice(0, 6).str.zfill(6)
    want = {
        "e1c": ["E1c_STMT_DECL_INFLECT"],
        "e6b": ["E6b_INCENTIVE"],
        "e1a": ["E1a_PREANN_TURN"],
        "e1d": ["E1d_PREANN_DEDUCT_TURN", "E1d_STMT_DEDUCT_TURN"],
        "e4b": ["E4b_CONTRACT_IR_QA"],
        "e8a_q": ["E8a_FIRST_COV_QUIET"],
        "e2f": ["E2f_DEDUCT_HIDDEN_BEAT"],
        "neg_m": ["E_NEG_PREANN_MILD"],
        "e8b": ["E8b_COV_SURGE"],
        "e2e": ["E2e_PARENT_FAKE_BEAT"],
        "e3": ["E3a_CONTROL_CHANGE", "E3b_MA_ACQ"],
    }
    ev_idx: dict[str, dict[str, np.ndarray]] = {}
    for k, subs in want.items():
        sub = all_ev[all_ev["sub_type"].isin(subs)].sort_values(["code6", "dt"])
        ev_idx[k] = {str(c): g["dt"].to_numpy(dtype="datetime64[D]") for c, g in sub.groupby("code6", sort=False)}
    br = pd.read_parquet(DATA / "a_broker_reports_5y_pit.parquet", columns=["publish_date", "code"])
    br["code6"] = br["code"].astype(str).str.slice(0, 6).str.zfill(6)
    br["dt"] = pd.to_datetime(br["publish_date"]).to_numpy(dtype="datetime64[D]")
    br = br.dropna(subset=["dt"]).sort_values(["code6", "dt"])
    br_idx = {str(c): g["dt"].to_numpy(dtype="datetime64[D]") for c, g in br.groupby("code6", sort=False)}
    return ev_idx, br_idx


def attach_r2_flags(df: pd.DataFrame, ev_idx: dict, br_idx: dict) -> pd.DataFrame:
    tds = df["trade_date"].to_numpy(dtype="datetime64[D]")
    codes = df["code6"].astype(str).to_numpy()
    n = len(df)
    lb_days = {"e1c": 90, "e6b": 90, "e1a": 90, "e1d": 90, "e4b": 90, "e8a_q": 90, "e2f": 90,
               "neg_m": 135, "e8b": 90, "e2e": 135, "e3": 90}  # ~60td/90td cal equiv
    for k, d_cal in lb_days.items():
        mp = ev_idx[k]
        arr = np.zeros(n, dtype=np.int8)
        delta = np.timedelta64(d_cal, "D")
        for i in range(n):
            a = mp.get(codes[i])
            if a is not None:
                t = tds[i]
                lo = np.searchsorted(a, t - delta, side="left")
                hi = np.searchsorted(a, t, side="right")  # strictly event_date <= sig_date
                if hi > lo:
                    arr[i] = 1
        df[f"f_{k}"] = arr

    zb = np.zeros(n, dtype=np.int8)
    d180 = np.timedelta64(180, "D")
    for i in range(n):
        t = tds[i]
        if t < np.datetime64("2021-07-01"):
            continue
        a = br_idx.get(codes[i])
        if a is None:
            zb[i] = 1
            continue
        lo = np.searchsorted(a, t - d180, side="left")
        hi = np.searchsorted(a, t, side="left")  # strictly prior to T
        zb[i] = 1 if hi == lo else 0
    df["f_zb180"] = zb
    df["f_r2pos"] = ((df["f_e1c"] + df["f_e6b"] + df["f_e1a"] + df["f_e1d"] + df["f_e4b"] + df["f_e8a_q"] + df["f_e2f"]) > 0).astype(np.int8)
    df["f_mid"] = ((~df["is_microcap_pit"].fillna(False).astype(bool)) & (~df["is_megacap_pit"].fillna(False).astype(bool))).astype(np.int8)
    df["f_clean_v2"] = (df["f_mid"] == 1) & (df["f_neg_m"] == 0) & (df["f_e8b"] == 0) & (df["f_e2e"] == 0) & (df["f_e3"] == 0)
    # Sector-aware: drop E3 for Tech/Consumer/Health/Mfg; KEEP E3 for Energy/Metals (周期能源)
    is_cyc = df["group"].isin(["能源", "有色"])
    df["f_clean_sec"] = (df["f_mid"] == 1) & (df["f_neg_m"] == 0) & (df["f_e8b"] == 0) & (df["f_e2e"] == 0) & (is_cyc | (df["f_e3"] == 0))
    return df


def add_scores_and_returns(df: pd.DataFrame, px: dict, is_win_a: bool) -> pd.DataFrame:
    df = df.copy()
    dates, n_t = px["dates"], len(px["dates"])
    adj_o, adj_c, ma5, qfq, og, unbuy, hs = (
        px["adj_o"], px["adj_c"], px["ma5"], px["qfq"], px["open_gap_pct"], px["unbuy"], px["hs300"]
    )
    df["t_sig"] = np.searchsorted(dates, df["trade_date"].to_numpy(dtype="datetime64[D]"))
    df = df[df["t_sig"] < n_t - 1].copy()
    df["t_ent"] = df["t_sig"] + 1
    df["s_idx"] = df["code6"].map(px["cd2j"]).astype(np.int32)
    te, si = df["t_ent"].to_numpy(), df["s_idx"].to_numpy()
    df["unbuy"] = unbuy[te, si]
    df["open_gap_pct"] = og[te, si]
    df["buy_date"] = dates[te]
    df = df[(~df["is_st"].fillna(False).astype(bool)) & (~df["unbuy"])].copy()
    te, si = df["t_ent"].to_numpy(), df["s_idx"].to_numpy()
    o0 = adj_o[te, si]
    df["qfq_ent"] = qfq[te, si]
    # Exact C03 within each (trade_date, l3_name)
    def rk(s: pd.Series) -> pd.Series:
        return s.rank(method="average", na_option="bottom") / float(len(s))

    gkey = [df["trade_date"], df["l3_name"]]
    df["sc_c03"] = (
        0.35 * df.groupby(gkey)["wave_elo_score"].transform(rk)
        + 0.35 * df.groupby(gkey)["ret"].transform(rk)
        + 0.30 * df.groupby(gkey)["vr_5d"].transform(rk)
    )
    # R2 soft score (base + perturbations)
    pos_s = (
        0.30 * df["f_e1c"] + 0.30 * df["f_e6b"] + 0.20 * df["f_e1a"] + 0.25 * df["f_e1d"]
        + 0.20 * df["f_e4b"] + 0.20 * df["f_e8a_q"] + 0.20 * df["f_e2f"] + 0.25 * df["f_zb180"]
    )
    neg_s = 0.35 * df["f_neg_m"] + 0.35 * df["f_e8b"] + 0.30 * df["f_e2e"] + 0.30 * df["f_e3"]
    df["r2_soft"] = (pos_s - neg_s).astype(np.float32)
    eq_pos = (df["f_e1c"] + df["f_e6b"] + df["f_e1a"] + df["f_e1d"] + df["f_e4b"] + df["f_e8a_q"] + df["f_e2f"] + df["f_zb180"]) * 0.20
    eq_neg = (df["f_neg_m"] + df["f_e8b"] + df["f_e2e"] + df["f_e3"]) * 0.30
    df["r2_soft_eq"] = (eq_pos - eq_neg).astype(np.float32)
    df["sc_x3"] = df["sc_c03"] + df["r2_soft"]
    df["sc_x3_lo"] = df["sc_c03"] + 0.5 * df["r2_soft"]
    df["sc_x3_hi"] = df["sc_c03"] + 1.5 * df["r2_soft"]
    df["sc_x3_eq"] = df["sc_c03"] + df["r2_soft_eq"]
    gap_bonus = np.where((df["open_gap_pct"] >= 0.5) & (df["open_gap_pct"] <= 8.0), 0.35, 0.0)
    b20 = np.where(df["is_20cm"].fillna(False).astype(bool), 0.30, 0.0)
    df["sc_a3"] = df["sc_c03"] + 0.6 * df["r2_soft"] + b20 + gap_bonus
    df["sc_a1_gap"] = np.where(df["is_20cm"].fillna(False).astype(bool), 100.0, 0.0) + df["open_gap_pct"].fillna(-99.0)

    if is_win_a:
        n_r = len(df)
        d5 = np.full(n_r, np.nan, np.float32)
        d10 = np.full(n_r, np.nan, np.float32)
        mx15 = np.full(n_r, np.nan, np.float32)
        ma5_r = np.full(n_r, np.nan, np.float32)
        hs10 = np.full(n_r, np.nan, np.float32)
        hs_ma5 = np.full(n_r, np.nan, np.float32)
        qfq_ex = np.full(n_r, np.nan, np.float32)
        for i in range(n_r):
            i0, j = int(te[i]), int(si[i])
            p0 = float(o0[i])
            end = min(n_t, i0 + 15)
            nd = end - i0
            ck = adj_c[i0:end, j]
            rk_arr = (ck / p0 - 1.0) * 100.0
            if nd >= 1:
                mx15[i] = float(np.nanmax(rk_arr))
                d5[i] = float(rk_arr[min(4, nd - 1)])
                d10[i] = float(rk_arr[min(9, nd - 1)])
                if np.isfinite(hs[i0]) and hs[i0] > 0:
                    hs10[i] = float((hs[min(i0 + 9, n_t - 1)] / hs[i0] - 1.0) * 100.0)
            ek = nd - 1
            for k in range(2, nd):
                cc, mc = adj_c[i0 + k, j], ma5[i0 + k, j]
                cp, mp = adj_c[i0 + k - 1, j], ma5[i0 + k - 1, j]
                if np.isfinite(cc) and np.isfinite(mc) and np.isfinite(cp) and np.isfinite(mp) and (cc < mc) and (cp < mp):
                    ek = k
                    break
            ma5_r[i] = float(rk_arr[ek])
            qfq_ex[i] = float(qfq[i0 + ek, j])
            if np.isfinite(hs[i0]) and hs[i0] > 0:
                hs_ma5[i] = float((hs[i0 + ek] / hs[i0] - 1.0) * 100.0)
        df["mx15"] = mx15
        df["d5_net"] = d5 - FRIC_PCT
        df["d10_net"] = d10 - FRIC_PCT
        df["ma5_net"] = ma5_r - FRIC_PCT
        df["hs10"] = hs10
        df["hs_ma5"] = hs_ma5
        df["qfq_ex"] = qfq_ex
    else:
        for h in (20, 60):
            ok = (te + h) < n_t
            r = np.full(len(df), np.nan, np.float32)
            r[ok] = np.where(o0[ok] > 0, (adj_c[te[ok] + h, si[ok]] / o0[ok] - 1.0) * 100.0, np.nan)
            df[f"ret_{h}d"] = r
            df[f"ex_l3_{h}d"] = r - df[f"track_ret_{h}d"].to_numpy(dtype=np.float32)
            df[f"ex_mkt_{h}d"] = r - df[f"mkt_ret_{h}d"].to_numpy(dtype=np.float32)
            qf_e = np.full(len(df), np.nan, np.float32)
            qf_e[ok] = qfq[te[ok] + h, si[ok]]
            df[f"qfq_{h}d"] = qf_e
    return df


def _pick_win_a(panel: pd.DataFrame, name: str, filter_fn, score_col: str | None, topk: int, fallback_mid: bool = False) -> tuple[dict, pd.DataFrame]:
    rows = []
    no_fb_hit = 0
    groups = panel.groupby(["trade_date", "l3_name"], sort=True)
    total_days = int(groups.ngroups)
    for kt, g in groups:
        assert isinstance(kt, tuple)
        td, l3 = kt[0], kt[1]
        sub = g if filter_fn is None else g[filter_fn(g)]
        if len(sub) > 0:
            no_fb_hit += 1
        elif fallback_mid:
            mid_g = g[g["f_mid"] == 1]
            sub = mid_g if len(mid_g) > 0 else g
        else:
            continue
        if score_col is None:
            sel = sub
        else:
            sel = sub.sort_values(score_col, ascending=False).head(topk)
        rows.append({
            "trade_date": td, "buy_date": sel["buy_date"].iloc[0], "t_ent": int(sel["t_ent"].iloc[0]),
            "l3_name": l3, "ym": sel["ym"].iloc[0], "yr": int(pd.Timestamp(td).year), "group": sel["group"].iloc[0],
            "mx15": float(sel["mx15"].mean()), "t_mx15": float(g["mx15"].mean()),
            "d5": float(sel["d5_net"].mean()), "t_d5": float(g["d5_net"].mean()),
            "d10": float(sel["d10_net"].mean()), "t_d10": float(g["d10_net"].mean()),
            "hs10": float(sel["hs10"].mean()),
            "ma5": float(sel["ma5_net"].mean()), "t_ma5": float(g["ma5_net"].mean()),
            "hs_ma5": float(sel["hs_ma5"].mean()),
            "code6": str(sel["code6"].iloc[0]),
            "qfq_ent": float(sel["qfq_ent"].iloc[0]), "qfq_ex": float(sel["qfq_ex"].iloc[0]),
            "top_ret": float(sel["ma5_net"].iloc[0]),
        })
    if not rows:
        return {"name": name, "days": 0}, pd.DataFrame()
    df = pd.DataFrame(rows)
    df["ex_mx15"] = df["mx15"] - df["t_mx15"]
    df["ex_d5"] = df["d5"] - df["t_d5"]
    df["ex_d10"] = df["d10"] - df["t_d10"]
    df["ex_hs10"] = df["d10"] - df["hs10"]
    df["ex_ma5"] = df["ma5"] - df["t_ma5"]
    df["ex_hs_ma5"] = df["ma5"] - df["hs_ma5"]
    w = df.loc[df["ma5"] > 0, "ma5"]
    lo = df.loc[df["ma5"] < 0, "ma5"]
    ym_win = int((df.groupby("ym")["ma5"].mean() > df.groupby("ym")["t_ma5"].mean()).sum())
    ym_tot = int(df["ym"].nunique())
    rot = {}
    for lab, ns in (("slot1", 1), ("slot2", 2)):
        free = [-1] * ns
        eq, bm = [1.0] * ns, [1.0] * ns
        seq = []
        for _, r in df.sort_values("buy_date").iterrows():
            te_i = int(r["t_ent"])
            fi = [k for k in range(ns) if free[k] <= te_i]
            if not fi:
                continue
            si = fi[0]
            rv = float(r["ma5"]) / 100.0
            hv = float(r["hs_ma5"]) / 100.0 if np.isfinite(r["hs_ma5"]) else 0.0
            eq[si] *= max(0.05, 1.0 + rv)
            bm[si] *= max(0.05, 1.0 + hv)
            free[si] = te_i + 15
            seq.append(rv)
        cum_arr = np.cumprod(1.0 + np.array(seq) / float(ns)) if seq else np.array([1.0])
        pk = np.maximum.accumulate(cum_arr)
        mdd = float(np.min(cum_arr / pk - 1.0) * 100.0)
        rot[lab] = {
            "n_trades": len(seq),
            "cum_pct": round((float(np.mean(eq)) - 1.0) * 100.0, 2),
            "hs300_cum_pct": round((float(np.mean(bm)) - 1.0) * 100.0, 2),
            "ex_hs300_pct": round((float(np.mean(eq)) - float(np.mean(bm))) * 100.0, 2),
            "mdd_pct": round(mdd, 2),
        }
    out = {
        "name": name, "days": int(len(df)), "cov_pct": round(100.0 * len(df) / max(1, total_days), 1),
        "no_fb_cov_pct": round(100.0 * no_fb_hit / max(1, total_days), 1),
        "mx15": round(float(df["mx15"].mean()), 2), "ex_mx15": round(float(df["ex_mx15"].mean()), 2),
        "d5_net": round(float(df["d5"].mean()), 2), "ex_d5": round(float(df["ex_d5"].mean()), 2),
        "d10_net": round(float(df["d10"].mean()), 2), "ex_d10": round(float(df["ex_d10"].mean()), 2),
        "ex_hs10": round(float(df["ex_hs10"].mean()), 2),
        "ma5_net": round(float(df["ma5"].mean()), 2), "ex_ma5": round(float(df["ex_ma5"].mean()), 2),
        "ex_hs_ma5": round(float(df["ex_hs_ma5"].mean()), 2),
        "win_ma5": round(float((df["ma5"] > 0).mean() * 100.0), 1),
        "payoff_ma5": round(float(w.mean() / abs(lo.mean())), 2) if len(w) and len(lo) else None,
        "ym_beat": f"{ym_win}/{ym_tot}",
        "y25_ma5": round(float(df.loc[df["yr"] == 2025, "ma5"].mean()), 2) if (df["yr"] == 2025).any() else None,
        "y26_ma5": round(float(df.loc[df["yr"] == 2026, "ma5"].mean()), 2) if (df["yr"] == 2026).any() else None,
        "rot_d15": rot,
    }
    return out, df


def _pick_win_b(panel: pd.DataFrame, name: str, filter_fn, score_col: str | None, fallback_mid: bool = False) -> tuple[dict, pd.DataFrame]:
    rows = []
    for kt, g in panel.groupby(["trade_date", "l3_name"], sort=False):
        assert isinstance(kt, tuple)
        td, l3 = kt[0], kt[1]
        sub = g if filter_fn is None else g[filter_fn(g)]
        if len(sub) == 0:
            if not fallback_mid:
                continue
            mid_g = g[g["f_mid"] == 1]
            sub = mid_g if len(mid_g) > 0 else g
        sel = sub if score_col is None else sub.sort_values(score_col, ascending=False).head(1)
        rows.append({
            "trade_date": td, "buy_date": sel["buy_date"].iloc[0], "yr": int(pd.Timestamp(td).year),
            "code6": str(sel["code6"].iloc[0]), "l3_name": l3,
            "r20": float(sel["ret_20d"].mean()), "ex20": float(sel["ex_l3_20d"].mean()), "em20": float(sel["ex_mkt_20d"].mean()),
            "r60": float(sel["ret_60d"].mean()), "ex60": float(sel["ex_l3_60d"].mean()), "em60": float(sel["ex_mkt_60d"].mean()),
            "qfq_ent": float(sel["qfq_ent"].iloc[0]), "qfq_20": float(sel["qfq_20d"].iloc[0]),
            "top_ret": float(sel["ret_20d"].iloc[0]),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return {"name": name, "n": 0}, df
    res: dict = {"name": name, "n": int(len(df))}
    for pn, m in (
        ("ALL", df["yr"] >= 2021),
        ("21_23", df["yr"] <= 2023),
        ("24_25", df["yr"].isin([2024, 2025])),
        ("26", df["yr"] == 2026),
    ):
        s = df[m]
        res[pn] = {
            "n": int(len(s)),
            "r20": round(float(s["r20"].mean()), 2), "ex20": round(float(s["ex20"].mean()), 2), "em20": round(float(s["em20"].mean()), 2),
            "r60": round(float(s["r60"].mean()), 2), "ex60": round(float(s["ex60"].mean()), 2), "em60": round(float(s["em60"].mean()), 2),
            "win20": round(float((s["ex20"] > 0).mean() * 100.0), 1),
        } if len(s) else {"n": 0}
    return res, df


def _q8_extremes(df: pd.DataFrame, qcol_end: str) -> dict:
    if df.empty:
        return {}
    s = df.dropna(subset=["top_ret"])
    hi = s.nlargest(5, "top_ret")[["code6", "buy_date", "qfq_ent", qcol_end, "top_ret"]]
    lo = s.nsmallest(5, "top_ret")[["code6", "buy_date", "qfq_ent", qcol_end, "top_ret"]]
    fmt = lambda x: [{"code6": r["code6"], "buy_date": str(r["buy_date"])[:10], "qfq": f"{r['qfq_ent']:.3f}->{r[qcol_end]:.3f}", "ret": round(float(r["top_ret"]), 2)} for _, r in x.iterrows()]
    return {"top5_max": fmt(hi), "top5_min": fmt(lo)}


def build_panel(ev_idx: dict, br_idx: dict, px: dict, tape: pd.DataFrame, l3_df: pd.DataFrame, is_win_a: bool) -> pd.DataFrame:
    if is_win_a:
        ssot = pd.read_parquet(SSOT_2Y)
        ssot["trade_date"] = pd.to_datetime(ssot["trade_date"]).to_numpy(dtype="datetime64[D]")
        ssot = ssot.rename(columns={"l3_name_1": "l3_name", "group_1": "group"})
        base = ssot[["trade_date", "ym", "l3_name", "group", "c1_buy", "has_zsxq", "avail_days"]].copy()
    else:
        ws = pd.read_parquet(A2_WAVES)
        ws = ws[ws["is_wave_start"]].copy()
        ws["trade_date"] = pd.to_datetime(ws["trade_date"]).to_numpy(dtype="datetime64[D]")
        base = ws[["trade_date", "l3_name", "group", "track_ret_20d", "track_ret_60d", "mkt_ret_20d", "mkt_ret_60d"]].copy()
    p = base.merge(l3_df, on="l3_name", how="inner")
    p = p.merge(tape, on=["trade_date", "code6"], how="left")
    p = attach_r2_flags(p, ev_idx, br_idx)
    p = add_scores_and_returns(p, px, is_win_a=is_win_a)
    return p


def main() -> None:
    t0 = time.perf_counter()
    px = load_prices()
    ev_idx, br_idx = build_event_index()
    pools_raw = json.loads(L3_POOLS.read_text(encoding="utf-8"))
    l3_df = pd.DataFrame(
        [(s["seg"], str(c)[:6].zfill(6)) for segs in pools_raw["l1_segments"].values() for s in segs for c in s["codes"] if str(c)[:6].zfill(6) in px["cd2j"]],
        columns=pd.Index(["l3_name", "code6"]),
    ).drop_duplicates()

    tape_cols = ["trade_date", "code6", "is_st", "is_20cm", "is_microcap_pit", "is_megacap_pit", "wave_elo_score", "ret", "vr_5d"]
    tape = pd.read_parquet(A1_TAPE, columns=tape_cols)
    tape["trade_date"] = pd.to_datetime(tape["trade_date"]).to_numpy(dtype="datetime64[D]")
    tape["code6"] = tape["code6"].astype(str).str.slice(0, 6).str.zfill(6)

    p_a = build_panel(ev_idx, br_idx, px, tape, l3_df, is_win_a=True)
    p_a_c1 = p_a[p_a["c1_buy"] == True].copy()  # noqa: E712
    p_a_437 = p_a[(p_a["has_zsxq"] == True) & (p_a["avail_days"] >= 15)].copy()  # noqa: E712

    strats_a = [
        ("00_Track_EW", None, None, 1, False),
        ("Y1_C03_Top1", None, "sc_c03", 1, False),
        ("Y1_C03_Top2", None, "sc_c03", 2, False),
        ("Y2_C03_Mid_Top1", lambda g: g["f_mid"] == 1, "sc_c03", 1, True),
        ("F1_R2Pos_EW", lambda g: g["f_r2pos"] == 1, None, 1, False),
        ("F2_Blindspot180_EW", lambda g: g["f_zb180"] == 1, None, 1, False),
        ("F4_R2CleanV2_EW", lambda g: g["f_clean_v2"], None, 1, False),
        ("X1_R2CleanV2_x_C03_Top1", lambda g: g["f_clean_v2"], "sc_c03", 1, True),
        ("X1_R2CleanV2_x_C03_Top2", lambda g: g["f_clean_v2"], "sc_c03", 2, True),
        ("X2_R2CleanV2_SecAware_Top1", lambda g: g["f_clean_sec"], "sc_c03", 1, True),
        ("X3_R2SoftScore_x_C03_Top1", None, "sc_x3", 1, False),
        ("X3_R2SoftScore_x_C03_Top2", None, "sc_x3", 2, False),
        ("X3_Perturb_0.5x_Top1", None, "sc_x3_lo", 1, False),
        ("X3_Perturb_1.5x_Top1", None, "sc_x3_hi", 1, False),
        ("X3_Perturb_EqualWt_Top1", None, "sc_x3_eq", 1, False),
        ("X4_R2PosHard_x_C03_Top1", lambda g: (g["f_r2pos"] == 1) | (g["f_zb180"] == 1), "sc_c03", 1, False),
        ("A1_20cm_OpenGap_Top1", None, "sc_a1_gap", 1, False),
        ("A2_R2CleanV2_x_20cmOpen_Top1", lambda g: g["f_clean_v2"], "sc_a1_gap", 1, True),
        ("A3_3Way_Composite_Top1", None, "sc_a3", 1, False),
        ("A3_3Way_Composite_Top2", None, "sc_a3", 2, False),
    ]
    res_c1, picks_c1 = {}, {}
    for nm, ff, sc, tk, fb in strats_a:
        r, dfp = _pick_win_a(p_a_c1, nm, ff, sc, tk, fb)
        res_c1[nm] = r
        if nm in ("X1_R2CleanV2_x_C03_Top1", "X3_R2SoftScore_x_C03_Top1", "A3_3Way_Composite_Top1"):
            picks_c1[nm] = dfp
    res_437 = {}
    for nm, ff, sc, tk, fb in strats_a[:12] + strats_a[15:]:
        res_437[nm], _ = _pick_win_a(p_a_437, nm, ff, sc, tk, fb)

    # Single-factor ablation on Y2_C03_Mid_Top1
    abl_defs = [
        ("BASE_Y2_Mid", lambda g: g["f_mid"] == 1, "sc_c03"),
        ("PLUS_E1c", lambda g: (g["f_mid"] == 1) & (g["f_e1c"] == 1), "sc_c03"),
        ("PLUS_E6b", lambda g: (g["f_mid"] == 1) & (g["f_e6b"] == 1), "sc_c03"),
        ("PLUS_E1d", lambda g: (g["f_mid"] == 1) & (g["f_e1d"] == 1), "sc_c03"),
        ("PLUS_E4b_IR", lambda g: (g["f_mid"] == 1) & (g["f_e4b"] == 1), "sc_c03"),
        ("PLUS_E8a_QUIET", lambda g: (g["f_mid"] == 1) & (g["f_e8a_q"] == 1), "sc_c03"),
        ("PLUS_ZB180", lambda g: (g["f_mid"] == 1) & (g["f_zb180"] == 1), "sc_c03"),
        ("PLUS_E2f", lambda g: (g["f_mid"] == 1) & (g["f_e2f"] == 1), "sc_c03"),
        ("DROP_NEG_MILD", lambda g: (g["f_mid"] == 1) & (g["f_neg_m"] == 0), "sc_c03"),
        ("DROP_E8b", lambda g: (g["f_mid"] == 1) & (g["f_e8b"] == 0), "sc_c03"),
        ("DROP_E3", lambda g: (g["f_mid"] == 1) & (g["f_e3"] == 0), "sc_c03"),
        ("DROP_E2e", lambda g: (g["f_mid"] == 1) & (g["f_e2e"] == 0), "sc_c03"),
    ]
    ablation = {nm: _pick_win_a(p_a_c1, nm, ff, sc, 1, False)[0] for nm, ff, sc in abl_defs}

    # 3-camp breakdown (tech_mfg / energy_metals / cons_health)
    camp_map = {"科技": "科技成长", "高端制造": "科技成长", "能源": "周期能源", "有色": "周期能源", "消费": "消费医药", "医疗": "消费医药"}
    p_a_c1["camp"] = p_a_c1["group"].map(camp_map)
    camps = {}
    for cp in ("科技成长", "周期能源", "消费医药"):
        sub_c = p_a_c1[p_a_c1["camp"] == cp]
        camps[cp] = {
            nm: _pick_win_a(sub_c, nm, ff, sc, 1, fb)[0]
            for nm, ff, sc, _, fb in [
                ("00_Track_EW", None, None, 1, False),
                ("Y1_C03_Top1", None, "sc_c03", 1, False),
                ("X1_R2CleanV2_x_C03_Top1", lambda g: g["f_clean_v2"], "sc_c03", 1, True),
                ("X2_R2CleanV2_SecAware_Top1", lambda g: g["f_clean_sec"], "sc_c03", 1, True),
                ("X3_R2SoftScore_x_C03_Top1", None, "sc_x3", 1, False),
                ("A3_3Way_Composite_Top1", None, "sc_a3", 1, False),
            ]
        }

    # Window B: 5Y 4,348 waves
    p_b = build_panel(ev_idx, br_idx, px, tape, l3_df, is_win_a=False)
    strats_b = [
        ("00_Track_EW", None, None, False),
        ("Y1_C03_Top1", None, "sc_c03", False),
        ("Y2_C03_Mid_Top1", lambda g: g["f_mid"] == 1, "sc_c03", True),
        ("F1_R2Pos_EW", lambda g: g["f_r2pos"] == 1, None, False),
        ("F2_Blindspot180_EW", lambda g: g["f_zb180"] == 1, None, False),
        ("X1_R2CleanV2_x_C03_Top1", lambda g: g["f_clean_v2"], "sc_c03", True),
        ("X3_R2SoftScore_x_C03_Top1", None, "sc_x3", False),
        ("X4_R2PosHard_x_C03_Top1", lambda g: (g["f_r2pos"] == 1) | (g["f_zb180"] == 1), "sc_c03", False),
        ("A2_R2CleanV2_x_20cmOpen_Top1", lambda g: g["f_clean_v2"], "sc_a1_gap", True),
        ("A3_3Way_Composite_Top1", None, "sc_a3", False),
    ]
    res_b, picks_b = {}, {}
    for nm, ff, sc, fb in strats_b:
        r, dfb = _pick_win_b(p_b, nm, ff, sc, fb)
        res_b[nm] = r
        if nm in ("X1_R2CleanV2_x_C03_Top1", "X3_R2SoftScore_x_C03_Top1", "A3_3Way_Composite_Top1"):
            picks_b[nm] = dfb

    q8 = {
        "WinA": {k: _q8_extremes(v, "qfq_ex") for k, v in picks_c1.items()},
        "WinB": {k: _q8_extremes(v, "qfq_20") for k, v in picks_b.items()},
    }
    out = {
        "meta": {"friction_bps_win_a": 120, "zero_traditional_ratios": True, "hs300_loaded": bool(np.isfinite(px["hs300"]).all()),
                 "win_a_c1_days": int(p_a_c1[["trade_date", "l3_name"]].drop_duplicates().shape[0]),
                 "win_a_437_days": int(p_a_437[["trade_date", "l3_name"]].drop_duplicates().shape[0]),
                 "win_b_waves": int(p_b[["trade_date", "l3_name"]].drop_duplicates().shape[0])},
        "window_a_c1_263": res_c1, "window_a_all_437": res_437,
        "ablation_on_y2_c1": ablation, "camps_c1": camps,
        "window_b_5y_4348": res_b, "q8_extremes": q8,
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE in {time.perf_counter()-t0:.1f}s hs300_ok={out['meta']['hs300_loaded']} c1={out['meta']['win_a_c1_days']} 437={out['meta']['win_a_437_days']} winB={out['meta']['win_b_waves']}")
    for k in ("00_Track_EW", "Y1_C03_Top1", "Y2_C03_Mid_Top1", "F1_R2Pos_EW", "F2_Blindspot180_EW", "F4_R2CleanV2_EW", "X1_R2CleanV2_x_C03_Top1", "X2_R2CleanV2_SecAware_Top1", "X3_R2SoftScore_x_C03_Top1", "X4_R2PosHard_x_C03_Top1", "A1_20cm_OpenGap_Top1", "A2_R2CleanV2_x_20cmOpen_Top1", "A3_3Way_Composite_Top1"):
        r = res_c1[k]
        print(f"A:{k:28s} d={r['days']:3d} mx15={r['mx15']} ex={r['ex_mx15']} d5={r['d5_net']} d10={r['d10_net']} ma5={r['ma5_net']}(ex={r['ex_ma5']},hs={r['ex_hs_ma5']},w={r['win_ma5']}%) s1={r['rot_d15']['slot1']['cum_pct']}% s2={r['rot_d15']['slot2']['cum_pct']}%")


if __name__ == "__main__":
    main()
