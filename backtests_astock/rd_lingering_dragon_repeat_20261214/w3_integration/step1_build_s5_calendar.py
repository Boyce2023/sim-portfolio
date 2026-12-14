#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_s5_calendar.py — Build 2021.11-2026.12 S5.0 daily occupancy & subaccount overlap calendar."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W3_DIR = Path(__file__).resolve().parent
if str(W3_DIR) not in sys.path:
    sys.path.insert(0, str(W3_DIR))

from _w3_s5_loader import S5_DIR, build_and_cache_s5_p13  # noqa: E402
import _common_26h2 as c26  # noqa: E402


def _tier_label(v: float) -> str:
    if not np.isfinite(v):
        return "UNKNOWN"
    if v < 1.3:
        return "B1_lt1.3T"
    if v < 1.7:
        return "B2_1.3_1.7T"
    if v < 2.0:
        return "B3_1.7_2.0T"
    return "B4_ge2.0T"


def _win_label(dt: str) -> str:
    if dt < "2021-11-16":
        return "PRE_P1a"
    if dt <= "2024-09-23":
        return "P1a"
    if dt <= "2024-12-31":
        return "P1b"
    if dt < "2025-02-13":
        return "GAP_2501"
    if dt <= "2025-12-31":
        return "P2"
    if dt <= "2026-06-30":
        return "P3_H1"
    if dt <= "2026-12-03":
        return "P4_H2"
    return "POST_2612"


def _map_ledger_occupancy(tdf: pd.DataFrame, cal: list[str], prefix: str) -> pd.DataFrame:
    n = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    act_0925 = np.zeros(n, dtype=bool)
    act_after_open = np.zeros(n, dtype=bool)
    act_eod = np.zeros(n, dtype=bool)
    act_strict = np.zeros(n, dtype=bool)
    code6 = np.full(n, "", dtype=object)
    name = np.full(n, "", dtype=object)
    sid = np.full(n, "", dtype=object)
    bdate = np.full(n, "", dtype=object)
    edate = np.full(n, "", dtype=object)
    bhh = np.zeros(n, dtype=np.int32)
    ehh = np.zeros(n, dtype=np.int32)
    nret = np.full(n, np.nan, dtype=float)

    if tdf is not None and not tdf.empty:
        for r in tdf.itertuples(index=False):
            bd, ed = str(r.buy_date)[:10], str(r.exit_date)[:10]
            bh, eh = int(r.buy_hhmm), int(r.exit_hhmm)
            i0, i1 = d2i.get(bd), d2i.get(ed)
            if i0 is None or i1 is None:
                continue
            rc = str(r.code6).zfill(6)
            rn = str(r.name)
            rs = str(getattr(r, "sid", prefix))
            rr = float(getattr(r, "net_ret", getattr(r, "net_ret_080", np.nan)))
            for k in range(i0, i1 + 1):
                act_strict[k] = True
                is_open_block = (k > i0 and (k < i1 or eh >= 925)) or (k == i0 and bh <= 925)
                if is_open_block:
                    act_0925[k] = True
                if (k < i1) or (k == i1 and eh > 925):
                    act_after_open[k] = True
                if (k < i1) or (k == i1 and eh >= 1500):
                    act_eod[k] = True
                if not code6[k]:
                    code6[k], name[k], sid[k] = rc, rn, rs
                    bdate[k], edate[k], bhh[k], ehh[k], nret[k] = bd, ed, bh, eh, rr

    return pd.DataFrame({
        f"{prefix}_active_0925": act_0925,
        f"{prefix}_active_after_open": act_after_open,
        f"{prefix}_active_eod": act_eod,
        f"{prefix}_active_any": act_strict,
        f"{prefix}_code6": code6,
        f"{prefix}_name": name,
        f"{prefix}_sid": sid,
        f"{prefix}_buy_date": bdate,
        f"{prefix}_exit_date": edate,
        f"{prefix}_buy_hhmm": bhh,
        f"{prefix}_exit_hhmm": ehh,
        f"{prefix}_net_ret": nret,
    })


def load_subaccount_ledgers() -> dict[str, pd.DataFrame]:
    tr_dir = S5_DIR / "transient_26h2"
    abn = pd.read_parquet(tr_dir / "abn12_purify_trades.parquet")
    op = abn["open_ret"]
    b35 = op.between(-0.035 - 1e-9, 0.035 + 1e-9)
    yel = (~b35) & op.between(-0.045 - 1e-9, 0.040 + 1e-9) & (abn["ds_zt"] <= 2) & (abn["real_turn"] >= 45.0) & (abn["min_abn_space"] <= 10.0)
    abn_s4 = c26.pick_1slot_fifo(abn[abn["ds_zt"].between(1, 2) & (b35 | yel)].copy())

    t0 = pd.read_parquet(S5_DIR / "regime_prio/tier0_full_25_26_pit.parquet")
    d20 = c26.pick_1slot_fifo(t0[(t0["sid"] == "s_duli_20cm") & (t0["amt_t1_T"] >= 1.7)].copy())
    s5b = c26.pick_1slot_fifo(t0[(t0["sid"] == "s_5ban") & (t0["amt_t1_T"] >= 1.3) & (t0["amt_t1_T"] < 2.2)].copy())

    d4 = pd.read_parquet(tr_dir / "duli4b_trades.parquet")
    bad4 = {("2022-06-02", "000151"), ("2026-06-15", "603065")}
    m4 = [((str(r.buy_date)[:10], str(r.code6).zfill(6)) not in bad4) for r in d4.itertuples(index=False)]
    d4_s1 = c26.pick_1slot_fifo(d4[m4].copy())

    c30 = c26.pick_1slot_fifo(pd.read_parquet(tr_dir / "core30_ma5_trades.parquet"))
    return {
        "sub_abn12": abn_s4, "sub_duli20cm": d20,
        "sub_duli4b": d4_s1, "sub_core30": c30, "sub_5ban": s5b,
    }


def main() -> None:
    t0 = time.time()
    cache = build_and_cache_s5_p13()
    ctx = c26.load_market_context()
    cal = [d for d in ctx["cal"] if "2021-11-01" <= d <= "2026-12-11"]
    s5_cal_set = set(cache["cal_h"]) | set(cache["cal_l"])

    tdf_clean = pd.concat([cache["r2_p13"]["tdf"], cache["r3_clean"]["tdf"]], ignore_index=True)
    tdf_p125 = pd.concat([cache["r2_p13"]["tdf"], cache["r3_clean_p125"]["tdf"]], ignore_index=True)
    tdf_g5 = pd.concat([cache["r2_p13"]["tdf"], cache["r3_g5"]["tdf"]], ignore_index=True)
    subs = load_subaccount_ledgers()

    base_df = pd.DataFrame({
        "date": cal,
        "prev_date": [ctx["prev_map"].get(d, "") for d in cal],
        "next_date": [ctx["next_map"].get(d, "") for d in cal],
        "window": [_win_label(d) for d in cal],
        "in_s5_cal": [d in s5_cal_set for d in cal],
        "hs300_ret": [float(ctx["c3_ret"].get(d, 0.0)) for d in cal],
        "mkt_amt_t1_T": [float(ctx["t1_mkt_map"].get(d, np.nan)) for d in cal],
        "mkt_amt_t0_T": [float(ctx["mkt_t_map"].get(d, np.nan)) for d in cal],
        "mkt_tier_t1": [_tier_label(float(ctx["t1_mkt_map"].get(d, np.nan))) for d in cal],
        "t1_adv_pct": [float(ctx["t1_adv_map"].get(d, np.nan)) for d in cal],
    })

    parts = [base_df]
    for pref, tdf in [("s5", tdf_clean), ("s5p125", tdf_p125), ("s5g5", tdf_g5), *subs.items()]:
        parts.append(_map_ledger_occupancy(tdf, cal, pref))
    out = pd.concat(parts, axis=1)

    for p in ("s5", "s5p125", "s5g5"):
        out[f"{p}_is_idle_0925"] = out["in_s5_cal"] & (~out[f"{p}_active_0925"])
        out[f"{p}_is_idle_eod"] = out["in_s5_cal"] & (~out[f"{p}_active_eod"])
        out[f"{p}_is_idle_strict"] = out["in_s5_cal"] & (~out[f"{p}_active_any"])

    out["sub_any_overlap_cnt"] = (
        out["sub_abn12_active_any"].astype(int)
        + out["sub_duli20cm_active_any"].astype(int)
        + out["sub_duli4b_active_any"].astype(int)
        + out["sub_core30_active_any"].astype(int)
    )
    out_p = W3_DIR / "s5_daily_occupancy_calendar.parquet"
    out.to_parquet(out_p, index=False)

    print(f"[STEP1 DONE in {time.time()-t0:.1f}s] rows={len(out)}, saved={out_p}")
    for lbl, r_res in [("M2_p13", cache["r2_p13"]), ("M3_g5", cache["r3_g5"]), ("M3_clean_p01", cache["r3_clean"]), ("M3_clean_p125", cache["r3_clean_p125"])]:
        nav = float(np.prod(1.0 + np.asarray(r_res["dr"], float)))
        n = len(r_res["tdf"])
        wr = float((r_res["tdf"]["net_ret"] > 0).mean() * 100.0)
        print(f"  {lbl:14s}: n={n:3d} WR={wr:4.1f}% nav80x={nav:10.2f}x")
    m3_m = out["in_s5_cal"] & (out["date"] >= "2025-02-13")
    print("  M3 idle_0925 days (s5_clean/s5_g5):", int(out.loc[m3_m, "s5_is_idle_0925"].sum()), "/", int(out.loc[m3_m, "s5g5_is_idle_0925"].sum()), "of", int(m3_m.sum()))
    print("  5Y idle_0925 days (s5_clean):", int(out["s5_is_idle_0925"].sum()), "of", int(out["in_s5_cal"].sum()))
    print("  Subaccounts 1-slot n:", {k: len(v) for k, v in subs.items()})


if __name__ == "__main__":
    main()

