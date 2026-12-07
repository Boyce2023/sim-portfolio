#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Compute 5Y & 2Y excess return matrices, pair stats, co-surge/crash, and lead-lag."""
from __future__ import annotations
import json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from node_builder import build_curated_nodes

assert "yfinance" not in sys.modules, "D12 VIOLATION"

DATA_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data"
OUT_DIR = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/concept_corr_1087_map_20261207"


def load_return_panel() -> tuple[pd.DataFrame, set[str]]:
    cols = ["date", "ticker", "close", "adj_close", "volume"]
    ad = pd.read_parquet(os.path.join(DATA_DIR, "cn_hk_price_db/a_daily.parquet"), columns=cols)
    add = pd.read_parquet(os.path.join(DATA_DIR, "cn_hk_price_db/a_delisted_daily.parquet"), columns=cols)
    df = pd.concat([ad, add], ignore_index=True)
    df = df[(df["date"] >= "2021-11-01") & (df["date"] <= "2026-12-04")].copy()
    df["px"] = np.where((df["adj_close"].notna()) & (df["adj_close"] > 0), df["adj_close"], df["close"])
    df.loc[df["volume"] <= 0, "px"] = np.nan
    df = df.sort_values(["ticker", "date"])
    # Mask first 5 observations per ticker across full DB only if listed after 2021-11-01
    first_dt = df.groupby("ticker")["date"].transform("min")
    rk = df.groupby("ticker").cumcount()
    df.loc[(first_dt > "2021-11-10") & (rk < 5), "px"] = np.nan
    piv = df.pivot(index="date", columns="ticker", values="px").sort_index()
    ret = piv.pct_change(fill_method=None).astype("float32")
    return ret, set(piv.columns)


def build_excess_returns(ret: pd.DataFrame, nodes: dict[str, set[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    mkt_1d = ret.mean(axis=1)
    log_mkt = np.log1p(mkt_1d.clip(lower=-0.95))
    mkt_5d = np.expm1(log_mkt.rolling(5, min_periods=5).sum())
    e1_dict, e5_dict = {}, {}
    col_set = set(ret.columns)
    for name, secs in nodes.items():
        cols = [s for s in secs if s in col_set]
        sub = ret[cols]
        cnt = sub.notna().sum(axis=1)
        min_req = min(3, len(cols))
        r1 = sub.mean(axis=1).where(cnt >= min_req)
        log_r = np.log1p(r1.clip(lower=-0.95))
        r5 = np.expm1(log_r.rolling(5, min_periods=5).sum())
        e1_dict[name] = (r1 - mkt_1d).astype("float64")
        e5_dict[name] = (r5 - mkt_5d).astype("float64")
    e1 = pd.DataFrame(e1_dict, index=ret.index)
    e5 = pd.DataFrame(e5_dict, index=ret.index)
    return e1, e5

def _cond_stats(a: np.ndarray, b: np.ndarray, a_lag: np.ndarray, b_lag: np.ndarray, a5: np.ndarray, b5: np.ndarray) -> dict:
    ok = ~(np.isnan(a) | np.isnan(b))
    aa, bb = a[ok], b[ok]
    surge_m = aa > 0.02
    crash_m = aa < -0.02
    n_s, n_c = int(surge_m.sum()), int(crash_m.sum())
    s_gt1 = float((bb[surge_m] > 0.01).mean() * 100) if n_s >= 3 else np.nan
    s_gt2 = float((bb[surge_m] > 0.02).mean() * 100) if n_s >= 3 else np.nan
    c_lt1 = float((bb[crash_m] < -0.01).mean() * 100) if n_c >= 3 else np.nan
    c_lt2 = float((bb[crash_m] < -0.02).mean() * 100) if n_c >= 3 else np.nan
    mean_s = float(bb[surge_m].mean() * 100) if n_s >= 3 else np.nan
    mean_c = float(bb[crash_m].mean() * 100) if n_c >= 3 else np.nan
    ok_l1 = ~(np.isnan(a_lag) | np.isnan(b) | np.isnan(b_lag) | np.isnan(a))
    l_ab = float(np.corrcoef(a_lag[ok_l1], b[ok_l1])[0, 1]) if ok_l1.sum() > 30 else np.nan
    l_ba = float(np.corrcoef(b_lag[ok_l1], a[ok_l1])[0, 1]) if ok_l1.sum() > 30 else np.nan
    ok_l5 = ~(np.isnan(a5) | np.isnan(b5))
    c5_ab = float(np.corrcoef(a5[ok_l5], b5[ok_l5])[0, 1]) if ok_l5.sum() > 30 else np.nan
    # Next-day response after A > +2% vs B > +2%
    ok_ns = ~(np.isnan(a_lag) | np.isnan(b))
    ns_ab = float(b[ok_ns & (a_lag > 0.02)].mean() * 100) if (ok_ns & (a_lag > 0.02)).sum() >= 3 else np.nan
    ok_ns2 = ~(np.isnan(b_lag) | np.isnan(a))
    ns_ba = float(a[ok_ns2 & (b_lag > 0.02)].mean() * 100) if (ok_ns2 & (b_lag > 0.02)).sum() >= 3 else np.nan
    return dict(n_a_surge=n_s, n_a_crash=n_c, co_surge_gt1_pct=s_gt1, co_surge_gt2_pct=s_gt2,
                co_crash_lt1_pct=c_lt1, co_crash_lt2_pct=c_lt2, mean_b_on_a_surge_pct=mean_s,
                mean_b_on_a_crash_pct=mean_c, lead_1d_a_to_b=l_ab, lead_1d_b_to_a=l_ba,
                lead_asym_1d=l_ab - l_ba, corr_5d=c5_ab, next_day_b_after_a_surge_pct=ns_ab,
                next_day_a_after_b_surge_pct=ns_ba)


def compute_pair_table(e1_2y: pd.DataFrame, e1_5y: pd.DataFrame, e5_2y: pd.DataFrame, e5_5y: pd.DataFrame,
                       nodes: dict[str, set[str]], fam_map: dict[str, str]) -> pd.DataFrame:
    names = list(e1_2y.columns)
    c1_2y = e1_2y.corr().values
    c1_5y = e1_5y.corr().values
    c5_2y = e5_2y.corr().values
    c5_5y = e5_5y.corr().values
    arr1_2y, arr1_5y = e1_2y.values, e1_5y.values
    arr5_2y, arr5_5y = e5_2y.values, e5_5y.values
    e1_2y_lag = e1_2y.shift(1).values
    e5_2y_lag5 = e5_2y.shift(5).values
    rows = []
    for i in range(len(names)):
        ni = names[i]
        si = nodes[ni]
        for j in range(i + 1, len(names)):
            nj = names[j]
            sj = nodes[nj]
            ov = len(si & sj)
            un = len(si | sj)
            jac = 100.0 * ov / un if un else 0.0
            ov_min = 100.0 * ov / min(len(si), len(sj))
            st2 = _cond_stats(arr1_2y[:, i], arr1_2y[:, j], e1_2y_lag[:, i], e1_2y_lag[:, j], arr5_2y[:, i], arr5_2y[:, j])
            # 5d lead-lag (non-overlapping shift 5)
            ok5 = ~(np.isnan(e5_2y_lag5[:, i]) | np.isnan(arr5_2y[:, j]) | np.isnan(e5_2y_lag5[:, j]) | np.isnan(arr5_2y[:, i]))
            l5_ab = float(np.corrcoef(e5_2y_lag5[ok5, i], arr5_2y[ok5, j])[0, 1]) if ok5.sum() > 30 else np.nan
            l5_ba = float(np.corrcoef(e5_2y_lag5[ok5, j], arr5_2y[ok5, i])[0, 1]) if ok5.sum() > 30 else np.nan
            rows.append({
                "node_a": ni, "node_b": nj, "fam_a": fam_map[ni], "fam_b": fam_map[nj],
                "same_family": fam_map[ni] == fam_map[nj],
                "n_a": len(si), "n_b": len(sj), "overlap_cnt": ov,
                "jaccard_pct": round(jac, 2), "overlap_min_pct": round(ov_min, 2),
                "corr_1d_2y": round(float(c1_2y[i, j]), 4), "corr_1d_5y": round(float(c1_5y[i, j]), 4),
                "corr_5d_2y": round(float(c5_2y[i, j]), 4), "corr_5d_5y": round(float(c5_5y[i, j]), 4),
                "delta_corr_1d_2y_vs_5y": round(float(c1_2y[i, j] - c1_5y[i, j]), 4),
                "delta_corr_5d_2y_vs_5y": round(float(c5_2y[i, j] - c5_5y[i, j]), 4),
                "n_a_surge_2y": st2["n_a_surge"], "n_a_crash_2y": st2["n_a_crash"],
                "co_surge_b_gt1_2y_pct": round(st2["co_surge_gt1_pct"], 1) if pd.notna(st2["co_surge_gt1_pct"]) else np.nan,
                "co_surge_b_gt2_2y_pct": round(st2["co_surge_gt2_pct"], 1) if pd.notna(st2["co_surge_gt2_pct"]) else np.nan,
                "co_crash_b_lt1_2y_pct": round(st2["co_crash_lt1_pct"], 1) if pd.notna(st2["co_crash_lt1_pct"]) else np.nan,
                "co_crash_b_lt2_2y_pct": round(st2["co_crash_lt2_pct"], 1) if pd.notna(st2["co_crash_lt2_pct"]) else np.nan,
                "mean_b_on_a_surge_2y_pct": round(st2["mean_b_on_a_surge_pct"], 2) if pd.notna(st2["mean_b_on_a_surge_pct"]) else np.nan,
                "mean_b_on_a_crash_2y_pct": round(st2["mean_b_on_a_crash_pct"], 2) if pd.notna(st2["mean_b_on_a_crash_pct"]) else np.nan,
                "lead_1d_a_to_b_2y": round(st2["lead_1d_a_to_b"], 4), "lead_1d_b_to_a_2y": round(st2["lead_1d_b_to_a"], 4),
                "lead_asym_1d_2y": round(st2["lead_asym_1d"], 4),
                "lead_5d_a_to_b_2y": round(l5_ab, 4), "lead_5d_b_to_a_2y": round(l5_ba, 4),
                "lead_asym_5d_2y": round(l5_ab - l5_ba, 4),
                "next_day_b_after_a_surge_2y_pct": round(st2["next_day_b_after_a_surge_pct"], 2) if pd.notna(st2["next_day_b_after_a_surge_pct"]) else np.nan,
                "next_day_a_after_b_surge_2y_pct": round(st2["next_day_a_after_b_surge_pct"], 2) if pd.notna(st2["next_day_a_after_b_surge_pct"]) else np.nan,
            })
    return pd.DataFrame(rows)
