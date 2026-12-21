#!/usr/bin/env python3
"""Evaluate Track R1-discovered PIT signals (Track R2 extension, zero traditional ratios).

Tests:
  1. Deducted NP vs Parent NP (E1d/E2d/E2e fake beat/E2f hidden beat)
  2. E9_OVERHANG_CLEAR (E9a reduction done / E9b ESOP clear)
  3. zero_broker_180d blind-spot amplifier (strictly T >= 2021-07-01)
  4. E_NEG_WARN standalone drag & 90d exclusion lift on 221-track wave starts (4,355 & 266 C1)
Outputs: research_r1_addons_results.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from research_backtest_archetype_alpha import (
    A2_WAVES_PATH,
    DATA_DIR,
    EVENTS_PATH,
    HORIZONS,
    L3_POOLS_PATH,
    PERIODS,
    WORK_DIR,
    _compute_track_stats,
    enrich_events_with_returns,
    load_pit_mainline,
    load_price_matrices,
    summarize_slice,
)

ADDONS_PATH = WORK_DIR / "research_r1_addons_5y_pit.parquet"
OUT_R1_JSON = WORK_DIR / "research_r1_addons_results.json"


def build_broker_prior_180d_flag(df: pd.DataFrame) -> np.ndarray:
    """Strictly causal: True iff 0 broker reports in [trade_date - 180 cal days, trade_date - 1 cal day]."""
    br = pd.read_parquet(DATA_DIR / "a_broker_reports_5y_pit.parquet", columns=["publish_date", "code"])
    br["code6"] = br["code"].astype(str).str.slice(0, 6).str.zfill(6)
    br["dt"] = pd.to_datetime(br["publish_date"]).to_numpy(dtype="datetime64[D]")
    br = br.dropna(subset=["dt"]).sort_values(["code6", "dt"])
    by_code: dict[str, np.ndarray] = {
        str(k): g["dt"].to_numpy(dtype="datetime64[D]") for k, g in br.groupby("code6", sort=False)
    }
    tds = pd.to_datetime(df["trade_date"]).to_numpy(dtype="datetime64[D]")
    codes = df["code6"].astype(str).to_numpy()
    out = np.zeros(len(df), dtype=bool)
    delta = np.timedelta64(180, "D")
    for i in range(len(df)):
        arr = by_code.get(codes[i])
        if arr is None:
            out[i] = True
            continue
        t = tds[i]
        lo = np.searchsorted(arr, t - delta, side="left")
        hi = np.searchsorted(arr, t, side="left")
        out[i] = (hi - lo) == 0
    return out


def build_neg_90d_lookup(addons: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build strictly causal lookup for negative warnings within prior 90 calendar days."""
    neg = addons[addons["archetype"] == "E_NEG_WARN"][["trade_date", "code6", "sub_type"]].copy()
    neg["dt"] = pd.to_datetime(neg["trade_date"]).to_numpy(dtype="datetime64[D]")
    neg = neg.sort_values(["code6", "dt"])
    by_c: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for c, g in neg.groupby("code6", sort=False):
        dts = g["dt"].to_numpy(dtype="datetime64[D]")
        is_sev = (g["sub_type"] == "E_NEG_PREANN_SEVERE").to_numpy()
        is_d20 = (g["sub_type"] == "E_NEG_DEDUCT_DROP20").to_numpy()
        by_c[str(c)] = (dts, is_sev, is_d20)
    return by_c


def query_neg_90d(df: pd.DataFrame, by_c: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tds = pd.to_datetime(df["trade_date"]).to_numpy(dtype="datetime64[D]")
    codes = df["code6"].astype(str).to_numpy()
    n = len(df)
    sev = np.zeros(n, dtype=bool)
    d20 = np.zeros(n, dtype=bool)
    delta = np.timedelta64(90, "D")
    for i in range(n):
        item = by_c.get(codes[i])
        if item is None:
            continue
        dts, s_arr, d_arr = item
        t = tds[i]
        lo = np.searchsorted(dts, t - delta, side="left")
        hi = np.searchsorted(dts, t, side="right")  # inclusive of disclosure on T
        if hi > lo:
            sev[i] = bool(s_arr[lo:hi].any())
            d20[i] = bool(d_arr[lo:hi].any())
    return sev, d20, sev | d20


def eval_neg_filter_on_waves(px: dict, by_c: dict) -> dict:
    pools_raw = json.loads(L3_POOLS_PATH.read_text(encoding="utf-8"))
    l3_rows = [
        (s["seg"], str(c)[:6].zfill(6))
        for segs in pools_raw["l1_segments"].values()
        for s in segs
        for c in s["codes"]
        if str(c)[:6].zfill(6) in px["cd2j"]
    ]
    l3_df = pd.DataFrame(l3_rows, columns=pd.Index(["l3_name", "code6"])).drop_duplicates()
    ws = pd.read_parquet(A2_WAVES_PATH)
    ws["trade_date"] = pd.to_datetime(ws["trade_date"]).to_numpy(dtype="datetime64[D]")
    dates, n_t = px["dates"], len(px["dates"])
    ws_sub = ws[ws["is_wave_start"] | ws["is_2y_l3_top1"]].copy()
    ws_sub["t_sig"] = np.searchsorted(dates, ws_sub["trade_date"].to_numpy())
    ws_sub = ws_sub[ws_sub["t_sig"] < n_t - 1].copy()
    ws_sub["t_ent"] = ws_sub["t_sig"] + 1
    panel = ws_sub[[
        "trade_date", "t_sig", "t_ent", "l3_name", "is_wave_start", "is_2y_l3_top1", "is_2y_c1_buy",
        "track_ret_10d", "track_ret_20d", "track_ret_40d", "track_ret_60d",
        "mkt_ret_10d", "mkt_ret_20d", "mkt_ret_40d", "mkt_ret_60d",
    ]].merge(l3_df, on="l3_name", how="inner")
    panel["s_idx"] = panel["code6"].map(px["cd2j"]).astype(np.int32)
    t_sig, t_ent, s_idx = panel["t_sig"].to_numpy(), panel["t_ent"].to_numpy(), panel["s_idx"].to_numpy()
    panel = panel[(~(px["is_st"][t_sig, s_idx] | px["is_st"][t_ent, s_idx])) & (~px["unbuyable_open"][t_ent, s_idx])].copy()
    t_ent, s_idx = panel["t_ent"].to_numpy(), panel["s_idx"].to_numpy()
    o_ent = px["adj_o"][t_ent, s_idx]
    for h in HORIZONS:
        ok = (t_ent + h) < n_t
        r = np.full(len(panel), np.nan, dtype=np.float32)
        r[ok] = np.where(o_ent[ok] > 0, (px["adj_c"][t_ent[ok] + h, s_idx[ok]] / o_ent[ok] - 1.0) * 100.0, np.nan)
        panel[f"stk_ret_{h}d"] = r
        panel[f"ex_l3_{h}d"] = r - panel[f"track_ret_{h}d"].to_numpy(dtype=np.float32)
        panel[f"ex_mkt_{h}d"] = r - panel[f"mkt_ret_{h}d"].to_numpy(dtype=np.float32)

    sev, d20, any_neg = query_neg_90d(panel, by_c)
    panel["neg_sev_90d"] = sev
    panel["neg_d20_90d"] = d20
    panel["neg_any_90d"] = any_neg
    panel["zero_br_180d"] = build_broker_prior_180d_flag(panel)
    panel["yr"] = pd.to_datetime(panel["trade_date"]).dt.year

    # Attach positive core event flags (prior 60td) to test zero_br_180d + positive event + not neg_any_90d
    fl = pd.read_parquet(
        WORK_DIR / "research_stock_event_flags_5y_pit.parquet",
        columns=["trade_date", "code6"] + [f"e{i}_60d" for i in range(1, 9)],
    )
    fl["trade_date"] = pd.to_datetime(fl["trade_date"]).to_numpy(dtype="datetime64[D]")
    panel = panel.merge(fl, on=["trade_date", "code6"], how="left")
    for i in range(1, 9):
        panel[f"e{i}_60d"] = panel[f"e{i}_60d"].fillna(0).astype(np.int8)
    panel["any_pos_60d"] = (sum(panel[f"e{i}_60d"] for i in range(1, 9)) > 0)

    def summ(s: pd.DataFrame) -> dict:
        if len(s) < 10:
            return {"n": int(len(s))}
        r: dict = {"n": int(len(s))}
        for h in HORIZONS:
            el = s[f"ex_l3_{h}d"].dropna()
            em = s[f"ex_mkt_{h}d"].dropna()
            if len(el):
                r[f"ex_l3_{h}d"] = round(float(el.mean()), 3)
                r[f"ex_mkt_{h}d"] = round(float(em.mean()), 3) if len(em) else None
                r[f"win_l3_{h}d"] = round(float((el > 0).mean() * 100.0), 2)
        return r

    subsets = {
        "WAVE_START_ALL_4355": panel[panel["is_wave_start"]],
        "WAVE_START_2021H2_2026": panel[panel["is_wave_start"] & (panel["trade_date"] >= np.datetime64("2021-07-01"))],
        "WAVE_START_2021_2023": panel[panel["is_wave_start"] & (panel["yr"] <= 2023)],
        "WAVE_START_2024_2025": panel[panel["is_wave_start"] & (panel["yr"].isin([2024, 2025]))],
        "WAVE_START_2026": panel[panel["is_wave_start"] & (panel["yr"] == 2026)],
        "C1_BUY_266": panel[panel["is_2y_c1_buy"] == True],  # noqa: E712
    }
    out = {}
    for sn, sdf in subsets.items():
        s_valid_br = sdf[sdf["trade_date"] >= np.datetime64("2021-07-01")]
        out[sn] = {
            "ALL_BASE": summ(sdf),
            "DROP_NEG_SEV_90d": summ(sdf[~sdf["neg_sev_90d"]]),
            "ONLY_NEG_SEV_90d": summ(sdf[sdf["neg_sev_90d"]]),
            "DROP_NEG_D20_90d": summ(sdf[~sdf["neg_d20_90d"]]),
            "ONLY_NEG_D20_90d": summ(sdf[sdf["neg_d20_90d"]]),
            "DROP_NEG_ANY_90d": summ(sdf[~sdf["neg_any_90d"]]),
            "ONLY_NEG_ANY_90d": summ(sdf[sdf["neg_any_90d"]]),
            "ZERO_BR_180d": summ(s_valid_br[s_valid_br["zero_br_180d"]]),
            "HAS_BR_180d": summ(s_valid_br[~s_valid_br["zero_br_180d"]]),
            "ZERO_BR_PLUS_POS_EVT_CLEAN": summ(s_valid_br[s_valid_br["zero_br_180d"] & s_valid_br["any_pos_60d"] & (~s_valid_br["neg_any_90d"])]),
            "ZERO_BR_PLUS_E1_CLEAN": summ(s_valid_br[s_valid_br["zero_br_180d"] & (s_valid_br["e1_60d"] == 1) & (~s_valid_br["neg_any_90d"])]),
            "ZERO_BR_PLUS_E8_CLEAN": summ(s_valid_br[s_valid_br["zero_br_180d"] & (s_valid_br["e8_60d"] == 1) & (~s_valid_br["neg_any_90d"])]),
            "ZERO_BR_PLUS_E3_CLEAN": summ(s_valid_br[s_valid_br["zero_br_180d"] & (s_valid_br["e3_60d"] == 1) & (~s_valid_br["neg_any_90d"])]),
            "ZERO_BR_PLUS_E4_CLEAN": summ(s_valid_br[s_valid_br["zero_br_180d"] & (s_valid_br["e4_60d"] == 1) & (~s_valid_br["neg_any_90d"])]),
            "ZERO_BR_PLUS_E7_CLEAN": summ(s_valid_br[s_valid_br["zero_br_180d"] & (s_valid_br["e7_60d"] == 1) & (~s_valid_br["neg_any_90d"])]),
            "POS_EVT_CLEAN_VS_NEG": summ(s_valid_br[s_valid_br["any_pos_60d"] & (~s_valid_br["neg_any_90d"])]),
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    px = load_price_matrices()
    ml = load_pit_mainline(px)
    addons_raw = pd.read_parquet(ADDONS_PATH)
    ev_core_raw = pd.read_parquet(EVENTS_PATH)

    ad_ev = enrich_events_with_returns(addons_raw, px, ml)
    ad_ev = ad_ev[~ad_ev["is_st_sig"]].reset_index(drop=True)
    _compute_track_stats(ad_ev, px, ml["l1_members"], "l1_idx", "l1", min_peers=5)
    _compute_track_stats(ad_ev, px, ml["l2_members"], "l2_idx", "l2", min_peers=5)

    # Zero-broker 180d amplifier test across ALL core E1..E8 + E1d/E2d/E9
    core_ev = enrich_events_with_returns(ev_core_raw, px, ml)
    core_ev = core_ev[~core_ev["is_st_sig"]].reset_index(drop=True)
    _compute_track_stats(core_ev, px, ml["l1_members"], "l1_idx", "l1", min_peers=5)
    _compute_track_stats(core_ev, px, ml["l2_members"], "l2_idx", "l2", min_peers=5)
    comb = pd.concat([core_ev, ad_ev], ignore_index=True)
    comb = comb[comb["trade_date"] >= np.datetime64("2021-07-01")].copy()
    comb["zero_br_180d"] = build_broker_prior_180d_flag(comb)

    results: dict = {"addons_archetypes": {}, "addons_subtypes": {}, "zero_broker_180d_amplifier": {}, "wave_start_neg_exclusion": {}}
    for arch in sorted(ad_ev["archetype"].unique()):
        sub = ad_ev[ad_ev["archetype"] == arch]
        results["addons_archetypes"][arch] = {
            pn: summarize_slice(sub[(sub["trade_date"] >= np.datetime64(lo)) & (sub["trade_date"] <= np.datetime64(hi))], "l1")
            for pn, (lo, hi) in PERIODS.items()
        }
    for st in sorted(ad_ev["sub_type"].unique()):
        sub = ad_ev[ad_ev["sub_type"] == st]
        results["addons_subtypes"][st] = {
            pn: summarize_slice(sub[(sub["trade_date"] >= np.datetime64(lo)) & (sub["trade_date"] <= np.datetime64(hi))], "l1")
            for pn, (lo, hi) in PERIODS.items()
        }

    # Amplifier split (T >= 2021-07-01; for notice-sparse E3/E4a/E5/E6/E9 use DENSE_2025_2026)
    sparse = {"E3_CONTROL_MA", "E5_CAPEX_EXPAND", "E6_GOV_INCENTIVE", "E9_OVERHANG_CLEAR"}
    for arch in sorted(comb["archetype"].unique()):
        if arch == "E_NEG_WARN":
            continue
        sub = comb[comb["archetype"] == arch]
        if arch in sparse:
            sub = sub[sub["trade_date"] >= np.datetime64("2025-01-02")]
        results["zero_broker_180d_amplifier"][arch] = {
            "window": "DENSE_2025_2026" if arch in sparse else "2021H2_2026",
            "zero_br_180d": summarize_slice(sub[sub["zero_br_180d"]], "l1"),
            "has_br_180d": summarize_slice(sub[~sub["zero_br_180d"]], "l1"),
        }

    by_c = build_neg_90d_lookup(addons_raw)
    results["wave_start_neg_exclusion"] = eval_neg_filter_on_waves(px, by_c)
    OUT_R1_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE R1 addons in {time.perf_counter()-t0:.1f}s -> {OUT_R1_JSON.name}")


if __name__ == "__main__":
    main()
