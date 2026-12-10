#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_tgb_v1_4track_audit.py — 4-Track PIT Accuracy Backtest for Taoguba KOL Structured Views (V1)."""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT = SIM / "backtests_astock/taoguba_kol_v1_accuracy_audit_20261210"
OUT.mkdir(parents=True, exist_ok=True)

SV_PQ = SIM / "data/tgb_kol_structured_views.parquet"
MV_PQ = SIM / "data/tgb_kol_market_theme_views.parquet"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
S44_LEDGER = SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit/fm_trade_ledger_s44.csv"
FEE_RT = 0.0080  # D15 strict 80bps roundtrip


def load_market_and_prices(min_dt: str, target_codes: set[str]):
    idx_raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    c300_px = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in idx_raw.items()}
    c300_dts = sorted(c300_px.keys())
    c300_ret = {c300_dts[i]: (c300_px[c300_dts[i]] / c300_px[c300_dts[i - 1]] - 1.0) for i in range(1, len(c300_dts)) if c300_px[c300_dts[i - 1]] > 0}

    cols = ["date", "code6", "board_type", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "amt_yi", "streak"]
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["date"] >= min_dt].copy()

    # Daily market breadth for Track 3
    sfc_m = sfc[sfc["code6"].str[:2].isin(["60", "00", "30", "68"])].sort_values(["code6", "date"])
    same_p = sfc_m["code6"] == sfc_m["code6"].shift(1)
    sfc_m["prev_zt"] = np.where(same_p, sfc_m["is_zt"].shift(1).fillna(False), False)
    dm = sfc_m.groupby("date").agg(
        mkt_n=("code6", "count"),
        up_n=("ret", lambda x: int((x > 0).sum())),
        zt_n=("is_zt", "sum"),
        dt_n=("is_dt", "sum"),
        amt_t=("amt_yi", lambda x: float(x.sum()) / 10000.0),
    ).sort_index()
    dm["up_ratio"] = dm["up_n"] / dm["mkt_n"].clip(lower=1) * 100.0
    dm["prev_zt_prem"] = sfc_m[sfc_m["prev_zt"]].groupby("date")["ret"].mean() * 100.0
    dm["c300_ret%"] = pd.Series(c300_ret) * 100.0

    # Per-stock lookup for target_codes
    sub = sfc[sfc["code6"].isin(target_codes)].sort_values(["code6", "date"], kind="mergesort")
    px_by_c = {}
    for c6, g in sub.groupby("code6", sort=False):
        dts = g["date"].tolist()
        px_by_c[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": g["open"].to_numpy(float), "close": g["close"].to_numpy(float),
            "pre_close": g["pre_close"].to_numpy(float), "ac": g["adj_close"].to_numpy(float),
            "qfq": g["qfq_factor"].fillna(1.0).to_numpy(float),
            "ret": g["ret"].fillna(0.0).to_numpy(float), "open_ret": g["open_ret"].fillna(0.0).to_numpy(float),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool), "is_yizi": g["is_yizi"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool), "amt": g["amt_yi"].fillna(0.0).to_numpy(float),
            "is_20": str(c6).startswith(("30", "68")),
        }
    return px_by_c, dm, c300_px


def resolve_pit_views(sv: pd.DataFrame) -> pd.DataFrame:
    """Strictly keep PIT open-tradable non-recap views; resolve same-(kol, buy_date, code6) comment overrides."""
    d = sv.copy()
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    d["target_buy_date"] = d["target_buy_date"].astype(str).str[:10]
    d["pub_dt"] = d["pub_dt"].astype(str)
    # Hard PIT gate: tradable_at_open == True AND valid 6-digit A-share code
    m = (
        d["tradable_at_open"].fillna(False).astype(bool)
        & (~d["is_hindsight_recap"].fillna(True).astype(bool))
        & d["code6"].str.match(r"^(00|60|30|68)\d{4}$")
    )
    d = d[m].sort_values(["kol", "target_buy_date", "code6", "pub_dt"], kind="mergesort")
    # Latest pre-09:24 fragment overrides earlier fragments for same (kol, buy_date, code6)
    d = d.drop_duplicates(["kol", "target_buy_date", "code6"], keep="last").reset_index(drop=True)
    return d


def eval_stock_outcomes(df: pd.DataFrame, px_by_c: dict, c300_px: dict[str, float]) -> pd.DataFrame:
    rows = []
    for r in df.itertuples(index=False):
        c6, bd = r.code6, r.target_buy_date
        dc = px_by_c.get(c6)
        if dc is None or bd not in dc["d2i"]:
            continue
        k = dc["d2i"][bd]
        n = len(dc["dates"])
        if k < 1 or dc["amt"][k] <= 0 or dc["open"][k] <= 0 or dc["close"][k] <= 0:
            continue
        op_ret = float(dc["open_ret"][k])
        zt_lim = 0.195 if dc["is_20"] else 0.096
        dt_lim = -0.195 if dc["is_20"] else -0.096
        unbuyable_zt = bool(dc["is_yizi"][k] and dc["is_zt"][k]) or (op_ret >= zt_lim)
        unbuyable_dt = bool(dc["is_yizi"][k] and dc["is_dt"][k]) or (op_ret <= dt_lim)

        # Adjusted open on D0
        ratio_oc = dc["open"][k] / dc["close"][k]
        ao_k = dc["ac"][k] * ratio_oc

        # D0 full day ret (from T-1 close -> D0 close), D0->D1 close, D0->D3 close (holder/warning perspective)
        d0_ret = float(dc["ret"][k]) * 100.0
        d1_hold = (dc["ac"][k + 1] / dc["ac"][k - 1] - 1.0) * 100.0 if k + 1 < n else np.nan
        d3_hold = (dc["ac"][min(k + 3, n - 1)] / dc["ac"][k - 1] - 1.0) * 100.0 if k + 2 < n else np.nan

        # Tradable buy at D0 open -> sell D1 close (defer if D1 is yizi DT) minus 80bps
        r_t1, r_t3, ex300_t1, ex300_t3 = np.nan, np.nan, np.nan, np.nan
        if k + 1 < n and ao_k > 0:
            ex_i = k + 1
            while ex_i < n - 1 and bool(dc["is_yizi"][ex_i] and dc["is_dt"][ex_i]):
                ex_i += 1
            r_t1 = ((dc["ac"][ex_i] / ao_k) * (1.0 - FEE_RT) - 1.0) * 100.0
            d_prev, d_ex = dc["dates"][k - 1], dc["dates"][ex_i]
            if d_prev in c300_px and d_ex in c300_px and c300_px[d_prev] > 0:
                ex300_t1 = r_t1 - (c300_px[d_ex] / c300_px[d_prev] - 1.0) * 100.0
        if k + 3 < n and ao_k > 0:
            ex3 = k + 3
            while ex3 < n - 1 and bool(dc["is_yizi"][ex3] and dc["is_dt"][ex3]):
                ex3 += 1
            r_t3 = ((dc["ac"][ex3] / ao_k) * (1.0 - FEE_RT) - 1.0) * 100.0
            d_prev, d_ex3 = dc["dates"][k - 1], dc["dates"][ex3]
            if d_prev in c300_px and d_ex3 in c300_px and c300_px[d_prev] > 0:
                ex300_t3 = r_t3 - (c300_px[d_ex3] / c300_px[d_prev] - 1.0) * 100.0

        # Mechanical trigger condition matching (strictly causal at 09:25 open!)
        tc = str(r.trigger_condition)
        tp = str(r.trigger_polarity)
        if tc == "strong_to_strong" or tp == "open_up_strong":
            cond_met = (op_ret >= 0.020) and (not unbuyable_zt)
        elif tc == "weak_to_strong" or tp == "open_flat_red":
            cond_met = (op_ret >= 0.0) and (not unbuyable_zt)
        elif tc == "dip_support" or tp == "open_deep_dip":
            cond_met = (op_ret <= 0.0) and (not unbuyable_dt)
        else:
            cond_met = not unbuyable_zt

        rows.append({
            "kol": r.kol, "tier": r.tier, "buy_date": bd, "code6": c6, "stock_name": r.stock_name,
            "match_source": r.match_source, "stance": r.stance, "delta_type": r.delta_type,
            "trigger_condition": tc, "trigger_polarity": tp, "conviction": getattr(r, "conviction", ""),
            "op_ret%": round(op_ret * 100.0, 2), "buyable": (not unbuyable_zt), "cond_met": bool(cond_met),
            "d0_ret%": round(d0_ret, 2), "d1_hold%": round(d1_hold, 2) if pd.notna(d1_hold) else np.nan,
            "d3_hold%": round(d3_hold, 2) if pd.notna(d3_hold) else np.nan,
            "r_t1%": round(r_t1, 2) if pd.notna(r_t1) else np.nan,
            "r_t3%": round(r_t3, 2) if pd.notna(r_t3) else np.nan,
            "ex300_t1%": round(ex300_t1, 2) if pd.notna(ex300_t1) else np.nan,
            "ex300_t3%": round(ex300_t3, 2) if pd.notna(ex300_t3) else np.nan,
        })
    return pd.DataFrame(rows)
