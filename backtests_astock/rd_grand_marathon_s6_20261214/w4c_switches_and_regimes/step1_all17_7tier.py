#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_all17_7tier.py — 7-tier T-1 turnover matrix across all 17 verified strategies."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import _w4c_common as wc  # noqa: E402

for _p in (wc.W3_DIR, wc.TRACK4):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _w3_joint_eval import load_track1_fast_ctx  # noqa: E402

S5_SIDS = [
    "s_5ban", "s_3to4", "s_high", "s_2to3", "s_4to5",
    "s_1to2", "s_fangong", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen",
]
T0_PQ = wc.SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/regime_prio/tier0_full_25_26_pit.parquet"
S5B_5Y_PQ = wc.SIM / "backtests_astock/rd_s44_marathon_20261209/wave2c_high_special_ablation_merge/_cache/s5ban_5y_enriched.parquet"


def _matched_hs300(bd: str, ed: str, cal_idx: dict[str, int], c3_arr: np.ndarray) -> float:
    i0, i1 = cal_idx.get(bd), cal_idx.get(ed)
    if i0 is None or i1 is None or i1 < i0:
        return 0.0
    return float(np.prod(1.0 + c3_arr[i0 : i1 + 1]) - 1.0)


def _summarize(sub: pd.DataFrame, cal_days: int) -> dict[str, Any]:
    if sub.empty:
        return {
            "n": 0, "cal_days": cal_days, "wr%": np.nan,
            "avg80%": np.nan, "dew80%": np.nan, "med80%": np.nan,
            "avg120%": np.nan, "dew120%": np.nan, "med120%": np.nan,
            "bl7%": np.nan, "bl5%": np.nan, "c300_avg%": np.nan,
            "ex300_avg80_pp": np.nan, "ex300_avg120_pp": np.nan,
            "nav80x": 1.0, "nav120x": 1.0, "geo_ex300_80x": 1.0, "geo_ex300_120x": 1.0,
        }
    r80 = sub["net_ret"].to_numpy(float)
    r120 = (1.0 + r80) / 0.992 * 0.988 - 1.0
    c3 = sub["c300_hold"].to_numpy(float)
    tmp = sub.assign(_r120=r120)
    dew80 = float(tmp.groupby("buy_date")["net_ret"].mean().mean() * 100.0)
    dew120 = float(tmp.groupby("buy_date")["_r120"].mean().mean() * 100.0)
    nav80, nav120, tr_c3 = float(np.prod(1.0 + r80)), float(np.prod(1.0 + r120)), float(np.prod(1.0 + c3))
    return {
        "n": int(len(r80)), "cal_days": int(cal_days),
        "wr%": round(float((r80 > 0).mean() * 100.0), 1),
        "avg80%": round(float(r80.mean() * 100.0), 2), "dew80%": round(dew80, 2),
        "med80%": round(float(np.median(r80) * 100.0), 2),
        "avg120%": round(float(r120.mean() * 100.0), 2), "dew120%": round(dew120, 2),
        "med120%": round(float(np.median(r120) * 100.0), 2),
        "bl7%": round(float((r80 < -0.07).mean() * 100.0), 1),
        "bl5%": round(float((r80 <= -0.05).mean() * 100.0), 1),
        "c300_avg%": round(float(c3.mean() * 100.0), 2),
        "ex300_avg80_pp": round(float((r80.mean() - c3.mean()) * 100.0), 2),
        "ex300_avg120_pp": round(float((r120.mean() - c3.mean()) * 100.0), 2),
        "nav80x": round(nav80, 3), "nav120x": round(nav120, 3),
        "geo_ex300_80x": round(nav80 / max(tr_c3, 1e-9), 3),
        "geo_ex300_120x": round(nav120 / max(tr_c3, 1e-9), 3),
    }


def main() -> None:
    t0 = time.time()
    ctx = load_track1_fast_ctx()
    cache = ctx["cache"]
    mc = pickle.load(open(wc.CACHE_DIR / "w4c_master_cache.pkl", "rb"))
    emo = wc.load_emo_table()
    emo_cal = emo.sort_values("buy_date").reset_index(drop=True)
    cal_idx = {str(d): i for i, d in enumerate(emo_cal["buy_date"])}
    c3_arr = emo_cal["hs300_ret_t0"].fillna(0.0).to_numpy(float)
    cal_set = set(cal_idx.keys())

    def _prep(df_in: pd.DataFrame, is_pool: bool = True, force_sid: str | None = None) -> pd.DataFrame:
        d = df_in.copy()
        if is_pool and "is_untrig" in d.columns:
            d = d[~d["is_untrig"].fillna(False)].copy()
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        d["exit_date"] = d["exit_date"].astype(str).str[:10]
        d["code6"] = d["code6"].astype(str).str.zfill(6)
        if force_sid:
            d["sid"] = force_sid
        d = d[d["buy_date"].isin(cal_set)].copy()
        d["c300_hold"] = [_matched_hs300(bd, ed, cal_idx, c3_arr) for bd, ed in zip(d["buy_date"], d["exit_date"])]
        d = d.merge(emo[["buy_date", "tier7_t1", "tier4_t1", "mkt_amt_t1_T"]], on="buy_date", how="left")
        return d

    s5_pool = _prep(pd.concat([cache["v2_p13"], cache["v3_clean"]], ignore_index=True), is_pool=True)
    s5_l2m30_p = _prep(pd.concat([mc["v2_l2m30"], mc["v3_l2m30"]], ignore_index=True), is_pool=True)
    s5_l2m30_p = s5_l2m30_p[s5_l2m30_p["sid"] == "s_20cm_l2_inst"].copy()
    s5_l2m30_p["sid"] = "s_20cm_l2_inst_M30"
    s5_pool = pd.concat([s5_pool, s5_l2m30_p], ignore_index=True)
    s5_taken = _prep(pd.concat([cache["r2_p13"]["tdf"], cache["r3_clean"]["tdf"]], ignore_index=True), is_pool=False)

    s5_25_26 = pd.read_parquet(T0_PQ)
    s5_25_26 = s5_25_26[s5_25_26["sid"] == "s_5ban"].copy()
    s5_21_24 = pd.read_parquet(S5B_5Y_PQ)
    s5_21_24 = s5_21_24[
        (s5_21_24["mkt"] == "SZ") & (s5_21_24["buy_date"] <= "2024-12-31")
        & (s5_21_24["reg_any_flag"] == 0) & (s5_21_24["yizi_max_run_5b"] <= 2)
        & (s5_21_24["space_10d100_t1"].fillna(100) > 0.0) & (s5_21_24["space_30d200_t1"].fillna(200) > 18.0)
        & (s5_21_24["reg_letter_10d"].fillna(0) <= 0) & (~s5_21_24["zdjk_active"].fillna(False))
    ].copy()
    s5_21_24["net_ret"] = s5_21_24["net_ret_080"]
    kc = ["buy_date", "exit_date", "code6", "name", "net_ret"]
    s5_unf = _prep(pd.concat([s5_21_24[kc], s5_25_26[kc]], ignore_index=True), is_pool=False, force_sid="s_5ban_unfiltered")

    v3_frames = []
    for k, df in mc["v3_canon"].items():
        v3_frames.append(_prep(df, is_pool=False, force_sid=k))
    for k, df in mc["v3_nosw"].items():
        v3_frames.append(_prep(df, is_pool=False, force_sid=k))
    v3_all = pd.concat(v3_frames, ignore_index=True)

    periods_s5 = [
        ("ALL_5Y", "2021-11-16", "2026-12-03"), ("IS_21_24", "2021-11-16", "2024-12-31"),
        ("Y2025", "2025-02-13", "2025-12-31"), ("Y2026_OOS", "2026-01-01", "2026-12-03"),
        ("P25_26", "2025-02-13", "2026-12-03"), ("P4_26H2", "2026-07-01", "2026-12-03"),
    ]
    periods_v3 = [
        ("ALL_5Y", "2021-11-01", "2026-12-11"), ("IS_21_24", "2021-11-01", "2024-12-31"),
        ("Y2025", "2025-01-01", "2025-12-31"), ("Y2026_OOS", "2026-01-01", "2026-12-11"),
        ("P25_26", "2025-01-01", "2026-12-11"), ("P4_26H2", "2026-07-01", "2026-12-11"),
    ]
    buckets = [("ALL_AMT", None)] + [(t, t) for t in wc.TIER7_ORDER]
    s5_cal_set = set(cache["cal_h"]) | set(cache["cal_l"])
    s5_cal_df = emo_cal[emo_cal["buy_date"].isin(s5_cal_set)]

    rows = []
    # Main 10 + PORTFOLIO_S5 + s_5ban_unfiltered
    for pnm, lo, hi in periods_s5:
        cp = s5_cal_df[(s5_cal_df["buy_date"] >= lo) & (s5_cal_df["buy_date"] <= hi)]
        for bnm, tval in buckets:
            cdays = int(len(cp if tval is None else cp[cp["tier7_t1"] == tval]))
            for scope, grp, src, sids in [
                ("pool", "S5_MAIN_10", s5_pool, S5_SIDS + ["s_20cm_l2_inst_M30"]),
                ("pool_unfiltered", "S5_MAIN_10", s5_unf, ["s_5ban_unfiltered"]),
                ("taken", "S5_MAIN_10", s5_taken, S5_SIDS + ["PORTFOLIO_S5"]),
            ]:
                sp = src[(src["buy_date"] >= lo) & (src["buy_date"] <= hi)]
                if tval is not None:
                    sp = sp[sp["tier7_t1"] == tval]
                for sid in sids:
                    sub = sp if sid == "PORTFOLIO_S5" else sp[sp["sid"] == sid]
                    rows.append({"period": pnm, "bucket": bnm, "scope": scope, "group": grp, "sid": sid, **_summarize(sub, cdays)})

    v3_sids = list(mc["v3_canon"].keys()) + list(mc["v3_nosw"].keys())
    for pnm, lo, hi in periods_v3:
        cp = emo_cal[(emo_cal["buy_date"] >= lo) & (emo_cal["buy_date"] <= hi)]
        for bnm, tval in buckets:
            cdays = int(len(cp if tval is None else cp[cp["tier7_t1"] == tval]))
            sp = v3_all[(v3_all["buy_date"] >= lo) & (v3_all["buy_date"] <= hi)]
            if tval is not None:
                sp = sp[sp["tier7_t1"] == tval]
            for sid in v3_sids:
                sub = sp[sp["sid"] == sid]
                grp = "V3_SUBACCT_7" if sid in mc["v3_canon"] else "V3_NOSW_POOL"
                rows.append({"period": pnm, "bucket": bnm, "scope": "pool", "group": grp, "sid": sid, **_summarize(sub, cdays)})

    out = pd.DataFrame(rows)
    out.to_csv(wc.OUT_DIR / "w4c_7tier_all17_matrix.csv", index=False)
    print(f"[STEP1 DONE in {time.time()-t0:.1f}s] rows={len(out)}")
    sub_all = out[(out["period"] == "ALL_5Y") & (out["scope"] == "pool") & (out["group"] == "V3_SUBACCT_7")]
    print(sub_all[["sid", "bucket", "n", "wr%", "avg80%", "avg120%", "ex300_avg80_pp"]].to_string(index=False))


if __name__ == "__main__":
    main()
