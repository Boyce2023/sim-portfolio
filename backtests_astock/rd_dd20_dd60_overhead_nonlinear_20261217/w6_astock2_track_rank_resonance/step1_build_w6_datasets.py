#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_w6_datasets.py — Build PIT-aligned Mother Pools A (bare), B (S6.1), and C (rejected)."""
from __future__ import annotations

import gc
import json
import os
import pickle
import sys
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

CUR = Path(__file__).resolve().parent
RD_DIR = CUR.parent
SIM = RD_DIR.parent.parent
CACHE_DIR = CUR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _w6_track_lib import build_daily_track_signals, tag_stock_resonance  # noqa: E402

SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
S61_FEAT_PQ = RD_DIR / "s61_overhead_features_all.parquet"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
W4D_PKL = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation/w4d_s5_plus_cache.pkl"


def _round2(x: float) -> float:
    return float(Decimal(str(round(float(x), 6))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def load_sfc_2y() -> tuple[pd.DataFrame, list[str], dict[str, float]]:
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "turn_pct", "float_mv_yi",
        "is_zt", "is_yizi", "is_dt", "streak", "seal_ratio",
        "zdjk_active", "reg_risk_10d", "reg_letter_10d", "halt_10d", "tox_90d",
    ]
    df = ds.dataset(SFC_PQ, format="parquet").scanner(
        columns=cols,
        filter=(ds.field("date") >= "2024-12-20"),
    ).to_table().to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    cal = sorted(df["date"].unique().tolist())
    mkt_amt = (df.groupby("date")["amt_yi"].sum() / 10000.0).to_dict()
    return df, cal, {str(k): float(v) for k, v in mkt_amt.items()}


def _hs300_ret(hs300: dict[str, float], sd: str, ed: str) -> float:
    p0 = hs300.get(sd)
    p1 = hs300.get(ed)
    if p0 and p1 and p0 > 0:
        return float(p1 / p0 - 1.0)
    return np.nan


def build_mother_a_bare(
    sfc: pd.DataFrame,
    cal: list[str],
    mkt_amt: dict[str, float],
    rank_dates: list[str],
    daily_sig: dict[str, dict[str, Any]],
    l3_info: dict[str, dict[str, Any]],
    code_to_l3: dict[str, list[str]],
    hs300: dict[str, float],
) -> pd.DataFrame:
    c2i = {d: i for i, d in enumerate(cal)}
    rank_set = set(rank_dates)

    # Candidate signals on T in rank_dates
    sig_mask = (
        sfc["date"].isin(rank_set)
        & (~sfc["is_st"].fillna(False))
        & (sfc["listed_days"].fillna(0) > 5)
        & (sfc["is_zt"].fillna(False))
        & (
            (sfc["mkt"].isin(["SH10", "SZ10"]) & sfc["streak"].isin([1, 2, 3, 4]))
            | ((sfc["mkt"] == "20cm") & (sfc["streak"] == 1))
        )
    )
    cands = sfc[sig_mask].copy()
    cand_codes = set(cands["code6"].unique())

    sub_sfc = sfc[sfc["code6"].isin(cand_codes)].copy()
    stk_map: dict[str, dict[str, Any]] = {}
    for c6, g in sub_sfc.groupby("code6", sort=False):
        qf = np.where(g["qfq_factor"].to_numpy(float) > 0, g["qfq_factor"].to_numpy(float), 1.0)
        cl = g["close"].to_numpy(float)
        ac = np.where(g["adj_close"].to_numpy(float) > 0, g["adj_close"].to_numpy(float), cl / qf)
        ao = g["open"].to_numpy(float) / qf
        ah = g["high"].to_numpy(float) / qf
        al = g["low"].to_numpy(float) / qf
        dts = g["date"].tolist()
        stk_map[c6] = {
            "dts": dts, "d2i": {d: idx for idx, d in enumerate(dts)},
            "ao": ao, "ac": ac, "ah": ah, "al": al,
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "low": g["low"].to_numpy(float), "pre_close": g["pre_close"].to_numpy(float),
            "open_ret": g["open_ret"].to_numpy(float), "ret": g["ret"].to_numpy(float),
            "is_st": g["is_st"].fillna(False).to_numpy(bool),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_yizi": g["is_yizi"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool),
        }

    rows: list[dict[str, Any]] = []
    for r in cands.itertuples(index=False):
        sd = str(r.date)
        ti = c2i.get(sd)
        if ti is None or ti + 1 >= len(cal):
            continue
        bd = cal[ti + 1]
        c6 = str(r.code6)
        stk = stk_map.get(c6)
        if stk is None or bd not in stk["d2i"]:
            continue
        i1 = stk["d2i"][bd]
        if stk["is_st"][i1] or stk["open"][i1] <= 0 or stk["pre_close"][i1] <= 0 or stk["ao"][i1] <= 0:
            continue

        is_20 = str(r.mkt) == "20cm"
        op_ret = float(stk["open_ret"][i1]) if np.isfinite(stk["open_ret"][i1]) else (stk["open"][i1] / stk["pre_close"][i1] - 1.0)
        # D15: exclude T+1 one-word / unbuyable open
        if stk["is_yizi"][i1] or op_ret >= (0.195 if is_20 else 0.095):
            continue

        zt_px = _round2(stk["pre_close"][i1] * (1.20 if is_20 else 1.10))
        touched_zt_t1 = bool(stk["high"][i1] >= zt_px - 0.005)
        sealed_zt_t1 = bool(stk["is_zt"][i1])
        broken_zt_t1 = touched_zt_t1 and (not sealed_zt_t1)

        n_s = len(stk["dts"])
        i2 = i1 + 1
        if i2 >= n_s:
            continue
        # Exit 1: T2_Close (defer if one-word limit down)
        k_t2 = i2
        while k_t2 < n_s - 1 and k_t2 < i1 + 5 and stk["is_dt"][k_t2] and stk["high"][k_t2] <= stk["low"][k_t2] + 1e-6:
            k_t2 += 1
        # Exit 2: KeepZT_T2C
        k_kz = i2
        if sealed_zt_t1:
            while k_kz < n_s - 1 and k_kz < i1 + 10 and stk["is_zt"][k_kz]:
                k_kz += 1
        while k_kz < n_s - 1 and k_kz < i1 + 12 and stk["is_dt"][k_kz] and stk["high"][k_kz] <= stk["low"][k_kz] + 1e-6:
            k_kz += 1

        buy_px = float(stk["ao"][i1])
        gr_kz = float(stk["ac"][k_kz] / buy_px - 1.0)
        gr_t2 = float(stk["ac"][k_t2] / buy_px - 1.0)
        ed_kz, ed_t2 = stk["dts"][k_kz], stk["dts"][k_t2]

        pool_name = "bare_20cm_1b" if is_20 else f"bare_{int(r.streak)}to{int(r.streak)+1}"
        res_tags = tag_stock_resonance(c6, sd, daily_sig, l3_info, code_to_l3)
        rows.append({
            "pool": pool_name, "sig_date": sd, "buy_date": bd, "exit_date": ed_kz, "exit_date_t2": ed_t2,
            "code6": c6, "name": str(r.name), "mkt": str(r.mkt), "streak_T": int(r.streak),
            "open_ret_t1": op_ret, "sealed_zt_t1": sealed_zt_t1, "broken_zt_t1": broken_zt_t1,
            "ret_t1": float(stk["ret"][i1]),
            "gross_ret": gr_kz, "net_ret_080": (1.0 + gr_kz) * 0.992 - 1.0, "net_ret_120": (1.0 + gr_kz) * 0.988 - 1.0,
            "hs300_ret": _hs300_ret(hs300, sd, ed_kz),
            "t2_net_080": (1.0 + gr_t2) * 0.992 - 1.0, "t2_net_120": (1.0 + gr_t2) * 0.988 - 1.0,
            "t2_hs300_ret": _hs300_ret(hs300, sd, ed_t2),
            "is_yizi_T": bool(r.is_yizi), "amt_yi_T": float(r.amt_yi), "turn_pct_T": float(r.turn_pct),
            "float_mv_yi_T": float(r.float_mv_yi) if pd.notna(r.float_mv_yi) else np.nan,
            "close_T": float(r.close), "seal_ratio_T": float(r.seal_ratio) if pd.notna(r.seal_ratio) else np.nan,
            "zdjk_active": bool(r.zdjk_active), "reg_risk_10d": int(r.reg_risk_10d or 0),
            "reg_letter_10d": int(r.reg_letter_10d or 0), "halt_10d": int(r.halt_10d or 0),
            "tox_90d": bool(r.tox_90d), "mkt_amt_T": float(mkt_amt.get(sd, np.nan)),
            **res_tags,
        })
    return pd.DataFrame(rows)


def build_mother_b_s61(
    cal: list[str],
    daily_sig: dict[str, dict[str, Any]],
    l3_info: dict[str, dict[str, Any]],
    code_to_l3: dict[str, list[str]],
    hs300: dict[str, float],
) -> pd.DataFrame:
    c2i = {d: i for i, d in enumerate(cal)}
    cols = [
        "strategy_id", "is_transient", "in_active_window", "sig_date", "buy_date", "exit_date",
        "code6", "name", "mkt", "gross_ret", "net_ret_080", "net_ret_120", "mkt_t1_T",
        "legs_codes", "orig_score", "orig_tier", "dd20_hl", "dd60_hl", "overhead_amt_ratio_60d",
    ]
    s61 = pd.read_parquet(S61_FEAT_PQ, columns=cols)
    s61 = s61[(s61["buy_date"] >= "2025-01-01") & (s61["in_active_window"].astype(bool))].copy()
    s61 = s61[s61["buy_date"] <= "2026-12-15"].copy()

    tag_rows: list[dict[str, Any]] = []
    for r in s61.itertuples(index=False):
        sd = str(r.sig_date)[:10]
        bd = str(r.buy_date)[:10]
        ed = str(r.exit_date)[:10]
        # Strict PIT: s_duli_4b buys at 14:55 on sig_date == buy_date, so only T-1 post-close ranking is causal
        if str(r.strategy_id) == "s_duli_4b" or sd >= bd:
            bi = c2i.get(bd)
            rank_sd = cal[bi - 1] if (bi is not None and bi > 0) else sd
        else:
            rank_sd = sd

        if str(r.strategy_id) == "s_fangong" and str(r.legs_codes or "").strip():
            leg_tags = [tag_stock_resonance(lc, rank_sd, daily_sig, l3_info, code_to_l3) for lc in str(r.legs_codes).split("|")]
            agg: dict[str, Any] = {
                "rank_sig_date": rank_sd,
                "hs300_ret": _hs300_ret(hs300, sd, ed),
                "in_l3": any(t["in_l3"] for t in leg_tags),
                "has_rank_day": any(t["has_rank_day"] for t in leg_tags),
                "is_table_a_stock": any(t["is_table_a_stock"] for t in leg_tags),
                "is_tech10_stock": any(t["is_tech10_stock"] for t in leg_tags),
                "ai_rank": min(t["ai_rank"] for t in leg_tags),
                "ai_l1_rank": min(t["ai_l1_rank"] for t in leg_tags),
                "tab_rk": min(t["tab_rk"] for t in leg_tags),
                "matched_l3_ids": "|".join(t["matched_l3_ids"] for t in leg_tags if t["matched_l3_ids"]),
                "matched_l1s": "|".join(t["matched_l1s"] for t in leg_tags if t["matched_l1s"]),
            }
            for k in leg_tags[0]:
                if k not in agg:
                    agg[k] = any(bool(t[k]) for t in leg_tags)
            tag_rows.append(agg)
        else:
            t = tag_stock_resonance(str(r.code6), rank_sd, daily_sig, l3_info, code_to_l3)
            t["rank_sig_date"] = rank_sd
            t["hs300_ret"] = _hs300_ret(hs300, sd, ed)
            tag_rows.append(t)

    tdf = pd.DataFrame(tag_rows)
    return pd.concat([s61.reset_index(drop=True), tdf.reset_index(drop=True)], axis=1)


def build_untrig_near_miss(
    cal: list[str],
    daily_sig: dict[str, dict[str, Any]],
    l3_info: dict[str, dict[str, Any]],
    code_to_l3: dict[str, list[str]],
    hs300: dict[str, float],
) -> pd.DataFrame:
    c2i = {d: i for i, d in enumerate(cal)}
    w4d = pickle.load(open(W4D_PKL, "rb"))
    v3 = w4d["v3_plus_a"]
    untrig = v3[(v3["is_untrig"].astype(bool)) & (v3["buy_date"].astype(str).str[:10] >= "2025-01-01")].copy()
    rows: list[dict[str, Any]] = []
    for r in untrig.itertuples(index=False):
        bd = str(r.buy_date)[:10]
        ed = str(r.exit_date)[:10]
        bi = c2i.get(bd)
        sd = str(r.sig_date)[:10] if pd.notna(getattr(r, "sig_date", None)) else (cal[bi - 1] if bi and bi > 0 else "")
        c6 = str(r.code6).zfill(6)
        n80 = float(r.net_ret)
        gr = (1.0 + n80) / 0.992 - 1.0
        n120 = (1.0 + gr) * 0.988 - 1.0
        t = tag_stock_resonance(c6, sd, daily_sig, l3_info, code_to_l3)
        rows.append({
            "strategy_id": str(r.sid), "sig_date": sd, "buy_date": bd, "exit_date": ed,
            "code6": c6, "name": str(r.name), "score": float(r.score), "tier": str(r.tier),
            "gross_ret": gr, "net_ret_080": n80, "net_ret_120": n120,
            "hs300_ret": _hs300_ret(hs300, sd, ed),
            **t,
        })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    rank_dates, daily_sig, l3_info, code_to_l3 = build_daily_track_signals()
    hs300 = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8")).get("sh000300", {})
    sfc, cal, mkt_amt = load_sfc_2y()

    s61_df = build_mother_b_s61(cal, daily_sig, l3_info, code_to_l3, hs300)
    trig_pairs = set(zip(s61_df["buy_date"].astype(str), s61_df["code6"].astype(str).str.zfill(6)))

    bare_df = build_mother_a_bare(sfc, cal, mkt_amt, rank_dates, daily_sig, l3_info, code_to_l3, hs300)
    bare_df["in_s61_triggered"] = [
        (str(bd), str(c6).zfill(6)) in trig_pairs for bd, c6 in zip(bare_df["buy_date"], bare_df["code6"])
    ]
    untrig_df = build_untrig_near_miss(cal, daily_sig, l3_info, code_to_l3, hs300)

    bare_df.to_parquet(CACHE_DIR / "mother_a_bare_2y.parquet", index=False)
    s61_df.to_parquet(CACHE_DIR / "mother_b_s61_2y.parquet", index=False)
    untrig_df.to_parquet(CACHE_DIR / "mother_c_untrig_2y.parquet", index=False)
    print(
        f"[W6 Step1 DONE] {time.time()-t0:.1f}s | bare={len(bare_df)} | s61={len(s61_df)} | untrig={len(untrig_df)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
