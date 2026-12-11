#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_build_5m_hub.py — Build L5.1 + 5m Bar PIT Hub & Verify Exact Baseline Parity."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave2_5m_20261211/w2_a_l51_intraday_5m"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

if str(L50_DIR) not in sys.path:
    sys.path.insert(0, str(L50_DIR))

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
from l50_px_builder import _round2, calc_fee_rates  # noqa: E402

FORBIDDEN_COLS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq")


def build_l51_scores(df: pd.DataFrame, px: dict[str, Any], end_date: str, pit_cutoff: str = "2026-12-09") -> dict[str, Any]:
    m2 = s4a.build_m2_seesaw_pit(px, pit_cutoff)
    m3 = s4a.build_m3_resid_pit(px, pit_cutoff)
    bun = s4a.build_pit_bundle(df, px, end_date, m2_daily=m2, m3_mat=m3)
    base = s4a.apply_spec(df, bun, "L5_CORE_CLEAN")

    ord_i = np.lexsort((df["date"].astype(str).to_numpy(), df["code6"].astype(str).to_numpy()))
    inv_i = np.empty_like(ord_i)
    inv_i[ord_i] = np.arange(len(df))
    cs = df["code6"].astype(str).to_numpy()[ord_i]
    avm = df["amt_vs_ma20"].fillna(0).to_numpy(np.float64)
    ok = np.concatenate((np.zeros(1, bool), cs[1:] == cs[:-1]))
    prev_avm = np.where(ok, np.roll(avm[ord_i], 1), np.nan)[inv_i]

    l5p = base["sc"] >= 95.0
    c6_mask = (base["br"] != "POL") & (prev_avm < 1.5) & (avm >= 1.8)
    sc_l51 = np.where(l5p & c6_mask, -1e9, base["sc"])
    return {**base, "sc": sc_l51, "sc_l5": base["sc"]}


def verify_baseline_parity(df: pd.DataFrame, sp: dict[str, Any], px: dict[str, Any], end_date: str) -> dict[str, Any]:
    r = rext.evaluate_strategy_ext(
        df, sp["sc"], sp["hd"], sweet_lo=-2.0, sweet_hi=4.5, thr=95.0,
        tier_vec=sp["tr"], tie_vec=sp["tie"], veto_mask=sp["veto"],
        px=px, end_date=end_date, return_vectors=False,
    )
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    top1, *_ = ref._pick_and_sort_pool(
        df, sp["sc"], sp["hd"], None, None, -2.0, 4.5, 95.0, sp["tr"], sp["tie"], sp["veto"], i1_cut
    )
    cb80, cs80 = calc_fee_rates(80.0)
    day_r80: list[list[float]] = [[] for _ in range(i1_cut + 1)]
    ew_rows80 = []
    for et in sorted(top1):
        if ref.CUTOFF_924_LO <= str(dates[et]) <= ref.CUTOFF_924_HI:
            continue
        r0 = top1[et]
        m = int(df["j"].iat[r0])
        ex80, dr80, net80 = ref._trace_trade_px(px, m, et, i1_cut, int(sp["hd"][r0]), float(px["ao"][et, m]), cb80, cs80)
        for si, rv in enumerate(dr80):
            if et + si <= i1_cut:
                day_r80[et + si].append(float(rv))
        ew_rows80.append({"entry_date": str(dates[et]), "exit_date": str(dates[min(ex80, i1_cut)]), "ret": net80})
    p80 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r80], dtype=np.float64)
    hf80 = np.array([1.0 if x else 0.0 for x in day_r80], dtype=np.float64)
    ew80 = ref._slice_metrics(dates[: i1_cut + 1], p80, hf80, c300[: i1_cut + 1], pd.DataFrame(ew_rows80), "2021-01-04", end_date)

    ew, s2, p5f, p5o = r["EW_Top1"], r["TwoSlot"]["30bps"], r["MC50_Perturb5"]["FULL"], r["MC50_Perturb5"]["OOS26"]
    parity = {
        "nDays": int(ew["n_signal_days"]),
        "EW_FULL_30": ew["FULL_30"]["mult"],
        "EW_FULL_80": ew80["mult"],
        "EW_FULL_120": ew["FULL_120"]["mult"],
        "2Slot_FULL_30": s2["FULL"]["mult"],
        "Act_1S_FULL_30": p5f["Actual_Start0"],
        "Act_1S_Ex3": p5f["Actual_Start0_Ex3"],
        "OOS26_1S_30": p5o["Actual_Start0"],
        "P5_Med": p5f["Perturb5_Med"],
        "P5_P10": p5f["Perturb5_P10"],
        "perturb5_raw_mults": r["perturb5_raw_mults"],
    }
    assert parity["nDays"] == 255, f"Expected 255, got {parity['nDays']}"
    assert parity["EW_FULL_30"] == 106.97, f"Expected 106.97, got {parity['EW_FULL_30']}"
    assert parity["EW_FULL_80"] == 70.40, f"Expected 70.40, got {parity['EW_FULL_80']}"
    assert parity["EW_FULL_120"] == 50.39, f"Expected 50.39, got {parity['EW_FULL_120']}"
    assert parity["2Slot_FULL_30"] == 69.54, f"Expected 69.54, got {parity['2Slot_FULL_30']}"
    assert parity["Act_1S_FULL_30"] == 552.88, f"Expected 552.88, got {parity['Act_1S_FULL_30']}"
    assert parity["Act_1S_Ex3"] == 190.54, f"Expected 190.54, got {parity['Act_1S_Ex3']}"
    assert parity["OOS26_1S_30"] == 4.85, f"Expected 4.85, got {parity['OOS26_1S_30']}"
    return parity


def load_5m_and_build_hub(df: pd.DataFrame, sp: dict[str, Any], px: dict[str, Any], end_date: str) -> dict[str, Any]:
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    sc, hd, br, tr, tie = sp["sc"], sp["hd"], sp["br"], sp["tr"], sp["tie"]
    veto = np.zeros(len(df), dtype=bool) if sp["veto"] is None else np.asarray(sp["veto"], dtype=bool)

    sig_ti = df["sig_ti"].to_numpy(np.int32)
    ent_ti = sig_ti + 1
    ds = df["date"].astype(str).to_numpy()
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
    # Keep ALL sc>=95 non-veto rows (including 924 window & out-of-sweet-zone, flag them explicitly)
    m_pass = np.isfinite(sc) & (sc >= 95.0) & (~veto) & (ent_ti < i1_cut)
    idxs = np.flatnonzero(m_pass)
    c6_v = df["code6"].astype(str).to_numpy()
    order = np.lexsort((c6_v[idxs], -np.nan_to_num(tie[idxs], nan=0.0), -sc[idxs], -tr[idxs], ent_ti[idxs]))
    idxs_s = idxs[order]

    cand_df = pd.DataFrame({
        "row_idx": idxs_s.astype(np.int32),
        "sig_date": ds[idxs_s],
        "ent_date": [str(dates[int(ent_ti[r])]) for r in idxs_s],
        "sig_ti": sig_ti[idxs_s],
        "ent_ti": ent_ti[idxs_s],
        "j": df["j"].to_numpy(np.int32)[idxs_s],
        "code6": c6_v[idxs_s],
        "name": df["name"].astype(str).to_numpy()[idxs_s],
        "branch": br[idxs_s].astype(str),
        "tier": tr[idxs_s],
        "hd": hd[idxs_s],
        "score": sc[idxs_s],
        "tie": np.nan_to_num(tie[idxs_s], nan=0.0),
        "gap_pct": gap[idxs_s],
        "buyable_t1o": buy_ok[idxs_s],
        "is_20cm": df["is_20cm"].to_numpy(np.int8)[idxs_s],
        "in_sweet": buy_ok[idxs_s] & (gap[idxs_s] >= -2.0) & (gap[idxs_s] <= 4.5),
        "in_924": (ds[idxs_s] >= ref.CUTOFF_924_LO) & (ds[idxs_s] <= ref.CUTOFF_924_HI),
    })
    assert not cand_df["code6"].str.endswith(".BJ").any(), "BJ violation"
    # Rank within (ent_ti, in_sweet & ~in_924) for fast lookup
    cand_df["sw_rank"] = -1
    m_sw = cand_df["in_sweet"] & (~cand_df["in_924"])
    cand_df.loc[m_sw, "sw_rank"] = cand_df[m_sw].groupby("ent_ti").cumcount() + 1

    # Load 5m union filtered to needed (ent_date, code6)
    need_dates = set(cand_df["ent_date"].unique())
    need_c6 = set(cand_df["code6"].unique())
    b1 = pd.read_parquet(DATA_DIR / "wave2_astock2_5m_pit.parquet")
    b2 = pd.read_parquet(DATA_DIR / "all_strategies_5m_complete_pit.parquet")
    bars = pd.concat([b1, b2], ignore_index=True)
    del b1, b2
    bars["c6"] = bars["c6"].astype(str).str.zfill(6)
    bars["date"] = bars["date"].astype(str).str[:10]
    bars = bars[bars["date"].isin(need_dates) & bars["c6"].isin(need_c6)].copy()
    bars = bars.drop_duplicates(["date", "c6", "hhmm_int"], keep="first")
    bars = bars.sort_values(["date", "c6", "hhmm_int"], kind="mergesort").reset_index(drop=True)

    # Verify volume unit == shares (amount / (volume * close) ~ 1.0)
    nz = (bars["volume"] > 0) & (bars["close"] > 0)
    ratio = (bars.loc[nz, "amount"] / (bars.loc[nz, "volume"] * bars.loc[nz, "close"])).to_numpy(np.float64)
    vol_unit_stats = {
        "p01": round(float(np.percentile(ratio, 1)), 6),
        "median": round(float(np.median(ratio)), 6),
        "p99": round(float(np.percentile(ratio, 99)), 6),
        "is_shares": bool(0.99 < float(np.median(ratio)) < 1.01),
    }
    assert vol_unit_stats["is_shares"], f"Unexpected volume unit: {vol_unit_stats}"

    # Build fast dict of 48-bar numpy arrays keyed by (ent_date, code6)
    bars_dict: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    hhmm_expected = np.array([
        935, 940, 945, 950, 955, 1000, 1005, 1010, 1015, 1020, 1025, 1030,
        1035, 1040, 1045, 1050, 1055, 1100, 1105, 1110, 1115, 1120, 1125, 1130,
        1305, 1310, 1315, 1320, 1325, 1330, 1335, 1340, 1345, 1350, 1355, 1400,
        1405, 1410, 1415, 1420, 1425, 1430, 1435, 1440, 1445, 1450, 1455, 1500,
    ], dtype=np.int32)
    for (d_k, c_k), grp in bars.groupby(["date", "c6"], sort=False):
        hh = grp["hhmm_int"].to_numpy(np.int32)
        if len(hh) != 48 or not np.array_equal(hh, hhmm_expected):
            continue
        op = grp["open"].to_numpy(np.float64)
        hi = grp["high"].to_numpy(np.float64)
        lo = grp["low"].to_numpy(np.float64)
        cl = grp["close"].to_numpy(np.float64)
        vl = grp["volume"].to_numpy(np.float64)
        am = grp["amount"].to_numpy(np.float64)
        c_am = np.cumsum(am)
        c_vl = np.cumsum(vl)
        vwap = np.where(c_vl > 0, c_am / np.maximum(c_vl, 1e-9), cl)
        bars_dict[(str(d_k), str(c_k))] = {
            "open": op, "high": hi, "low": lo, "close": cl,
            "volume": vl, "amount": am, "vwap": vwap,
        }

    # Attach raw_pre_close, raw_open_T0, qr_px, limit_up_raw, has_5m, and baseline E0 exit
    sfc = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "open", "close", "pre_close", "qfq_factor", "is_st"],
        filters=[("date", "in", sorted(need_dates)), ("code6", "in", sorted(need_c6))],
    )
    sfc["date"] = pd.to_datetime(sfc["date"]).dt.strftime("%Y-%m-%d")
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.drop_duplicates(["date", "code6"]).set_index(["date", "code6"])

    cb30, cs30 = calc_fee_rates(30.0)
    raw_pre, raw_op, qr_px_arr, lim_up_arr, has_5m_arr = [], [], [], [], []
    base_ex_t, base_net30 = [], []
    for _, r in cand_df.iterrows():
        ed, c6, et, jv, hb = r["ent_date"], r["code6"], int(r["ent_ti"]), int(r["j"]), int(r["hd"])
        sr = sfc.loc[(ed, c6)]
        rop = float(sr["open"])
        rpre = float(sr["pre_close"])
        px_ao = float(px["ao"][et, jv])
        qr = px_ao / rop if (rop > 0 and np.isfinite(px_ao)) else (1.0 / float(sr["qfq_factor"]))
        lim = 0.05 if bool(sr["is_st"]) else (0.20 if int(r["is_20cm"]) == 1 else 0.10)
        lup = float(_round2(np.array([rpre * (1.0 + lim)]))[0])
        raw_pre.append(rpre)
        raw_op.append(rop)
        qr_px_arr.append(qr)
        lim_up_arr.append(lup)
        has_5m_arr.append((ed, c6) in bars_dict)
        if np.isfinite(px_ao) and px_ao > 0:
            ex_t, _, nr = ref._trace_trade_px(px, jv, et, i1_cut, hb, px_ao, cb30, cs30)
            base_ex_t.append(int(ex_t))
            base_net30.append(float(nr))
        else:
            base_ex_t.append(-1)
            base_net30.append(np.nan)

    cand_df["raw_pre_close"] = raw_pre
    cand_df["raw_open_T0"] = raw_op
    cand_df["qr_px"] = qr_px_arr
    cand_df["limit_up_raw"] = lim_up_arr
    cand_df["has_5m"] = has_5m_arr
    cand_df["base_ex_t"] = base_ex_t
    cand_df["base_net30"] = base_net30

    m_t1 = cand_df["sw_rank"] == 1
    m_sw_all = cand_df["in_sweet"] & (~cand_df["in_924"])
    cov = {
        "top1_total": int(m_t1.sum()),
        "top1_5m": int(cand_df.loc[m_t1, "has_5m"].sum()),
        "top1_pct": round(float(cand_df.loc[m_t1, "has_5m"].mean() * 100.0), 2),
        "sweet_total": int(m_sw_all.sum()),
        "sweet_5m": int(cand_df.loc[m_sw_all, "has_5m"].sum()),
        "sweet_pct": round(float(cand_df.loc[m_sw_all, "has_5m"].mean() * 100.0), 2),
        "all_pass_total": int(len(cand_df)),
        "all_pass_5m": int(cand_df["has_5m"].sum()),
        "all_pass_pct": round(float(cand_df["has_5m"].mean() * 100.0), 2),
        "vol_unit_stats": vol_unit_stats,
        "hhmm_expected": hhmm_expected.tolist(),
    }
    assert cov["top1_pct"] >= 98.0, f"5m coverage < 98%: {cov['top1_pct']}"
    return {"cand_df": cand_df, "bars_dict": bars_dict, "coverage": cov, "i1_cut": i1_cut}


def main() -> None:
    t0 = time.time()
    end_date = "2026-12-02"
    df = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    assert not [c for c in df.columns if any(k in c.lower() for k in FORBIDDEN_COLS)], "Forbidden col"
    px = ref._get_px("2026-12-09")
    sp = build_l51_scores(df, px, end_date)
    parity = verify_baseline_parity(df, sp, px, end_date)
    hub = load_5m_and_build_hub(df, sp, px, end_date)
    hub["parity"] = parity

    with open(CACHE_DIR / "w2a_l51_5m_hub.pkl", "wb") as f:
        pickle.dump(hub, f, protocol=pickle.HIGHEST_PROTOCOL)
    out_meta = {
        "parity": {k: v for k, v in parity.items() if k != "perturb5_raw_mults"},
        "coverage": hub["coverage"],
        "elapsed_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / "step0_parity_and_coverage.json").write_text(json.dumps(out_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[Step 0 DONE]", json.dumps(out_meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
