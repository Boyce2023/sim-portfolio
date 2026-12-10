#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_deep_check_abn_pierce.py — Deep check: 10d100% soft accidental breach (0..2%/3%) vs strong pierce (>5%) on ALL 4B+/5B+ & s_5ban."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_tgb30_grand_distill_20261210/astock_track/wave_a2_highboard"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import lib_factors_pit as lfp  # noqa: E402
import step1_reconstruct_baselines as s1b  # noqa: E402

WINDOWS = [
    ("21_24", "2021-01-04", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("26.01_06", "2026-01-01", "2026-06-30"),
    ("26.07_12", "2026-07-01", "2026-12-09"),
    ("5Y", "2021-01-04", "2026-12-09"),
]


def build_fullmarket_4plus_trades(fac: pd.DataFrame, cal: list[str], hs_map: dict[str, float]) -> pd.DataFrame:
    """Build all buyable 10cm 4板+/5板+ transitions (2021-01-04..2026-12-09) with next_non_zt & t1_close exits."""
    d2prev = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
    recs: list[dict[str, Any]] = []
    for c6, g in fac.groupby("code6", sort=False):
        t1_zt = g["t1_is_zt"].to_numpy(bool)
        stk_t1 = g["stk_t1"].fillna(0.0).to_numpy(float)
        if not ((t1_zt) & (stk_t1 >= 4.0)).any():
            continue
        dts = g["date"].tolist()
        is_st = g["is_st"].fillna(False).to_numpy(bool)
        ldays = g["listed_days"].fillna(0).to_numpy(float)
        op = g["open"].to_numpy(float)
        cl = g["close"].to_numpy(float)
        ac = g["adj_close"].to_numpy(float)
        op_r = g["open_ret"].fillna(0.0).to_numpy(float)
        amt = g["amt_yi"].fillna(0.0).to_numpy(float)
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        is_yz = g["is_yizi"].fillna(False).to_numpy(bool)
        is_dt = g["is_dt"].fillna(False).to_numpy(bool)
        ov = g["t1_abn10_over"].to_numpy(float)
        sp = g["t1_abn10_space"].to_numpy(float)
        n = len(dts)
        for i in range(1, n - 1):
            if not (t1_zt[i] and stk_t1[i] >= 4.0):
                continue
            bd = dts[i]
            if bd < "2021-01-04" or bd > "2026-12-09":
                continue
            if is_st[i] or is_st[i - 1] or ldays[i - 1] <= 20:
                continue
            if op[i] <= 0 or cl[i] <= 0 or amt[i] <= 0 or (is_yz[i] and is_zt[i]) or op_r[i] >= 0.095:
                continue
            ao = ac[i] * (op[i] / cl[i])
            if ao <= 0:
                continue
            # Exit 1: next_non_zt (exact Gate 1 standard, defer if yizi-dt)
            ex_i = i + 1
            if is_zt[i]:
                while ex_i < n - 1 and is_zt[ex_i]:
                    ex_i += 1
            while ex_i < n - 1 and (is_yz[ex_i] and is_dt[ex_i]):
                ex_i += 1
            raw_nz = ac[ex_i] / ao - 1.0

            # Exit 2: t1_close (D+1 close, defer if yizi-dt)
            t1_i = i + 1
            while t1_i < n - 1 and (is_yz[t1_i] and is_dt[t1_i]):
                t1_i += 1
            raw_t1 = ac[t1_i] / ao - 1.0
            if not (np.isfinite(raw_nz) and np.isfinite(raw_t1)):
                continue

            sd = d2prev.get(bd, dts[i - 1])
            hs0 = hs_map.get(sd, 0.0)
            hsnz = hs_map.get(dts[ex_i], 0.0)
            hst1 = hs_map.get(dts[t1_i], 0.0)
            recs.append({
                "buy_date": bd, "sig_date": sd, "code6": c6, "stk_t1": int(stk_t1[i]),
                "open_ret": float(op_r[i]), "t1_abn10_over": float(ov[i]), "t1_abn10_space": float(sp[i]),
                "raw_nz": float(raw_nz), "raw_t1": float(raw_t1),
                "hs_nz": (hsnz / hs0 - 1.0) if (hs0 > 0 and hsnz > 0) else 0.0,
                "hs_t1": (hst1 / hs0 - 1.0) if (hs0 > 0 and hst1 > 0) else 0.0,
            })
    return pd.DataFrame(recs)


def eval_buckets(df: pd.DataFrame, scope_lbl: str, ret_col: str, hs_col: str) -> list[dict[str, Any]]:
    buckets: list[tuple[str, Callable[[pd.DataFrame], pd.Series]]] = [
        ("00_ALL", lambda s: pd.Series(True, index=s.index)),
        ("01_breach_all(>0%)", lambda s: s["t1_abn10_over"] > 0.0),
        ("02_soft_(0%,+2%]", lambda s: (s["t1_abn10_over"] > 0.0) & (s["t1_abn10_over"] <= 0.02)),
        ("03_soft_(0%,+3%]", lambda s: (s["t1_abn10_over"] > 0.0) & (s["t1_abn10_over"] <= 0.03)),
        ("04_mod_(+3%,+5%]", lambda s: (s["t1_abn10_over"] > 0.03) & (s["t1_abn10_over"] <= 0.05)),
        ("05_strong_(>+5%)", lambda s: s["t1_abn10_over"] > 0.05),
        ("06_near_(0%,+2%]", lambda s: (s["t1_abn10_over"] == 0.0) & (s["t1_abn10_space"] > 0.0) & (s["t1_abn10_space"] <= 0.02)),
        ("07_near_(0%,+5%]", lambda s: (s["t1_abn10_over"] == 0.0) & (s["t1_abn10_space"] > 0.0) & (s["t1_abn10_space"] <= 0.05)),
        ("08_safe_sp(>5%)", lambda s: (s["t1_abn10_over"] == 0.0) & (s["t1_abn10_space"] > 0.05)),
    ]
    rows: list[dict[str, Any]] = []
    for bnm, fn in buckets:
        bm = fn(df).fillna(False).to_numpy(bool)
        for wn, lo, hi in WINDOWS:
            sub = df[bm & (df["buy_date"] >= lo) & (df["buy_date"] <= hi)]
            if sub.empty:
                rows.append({"scope": scope_lbl, "bucket": bnm, "window": wn, "n": 0, "days": 0,
                             "wr80%": np.nan, "avg80%": np.nan, "avg30%": np.nan, "med80%": np.nan,
                             "bl7%": np.nan, "dew80%": np.nan, "ex300_pp": np.nan})
                continue
            r8 = sub[ret_col].to_numpy(float) - 0.0080
            r3 = sub[ret_col].to_numpy(float) - 0.0030
            hs = sub[hs_col].to_numpy(float)
            tmp = pd.DataFrame({"buy_date": sub["buy_date"].values, "r8": r8, "ex": r8 - hs})
            gday = tmp.groupby("buy_date", as_index=False).mean()
            rows.append({
                "scope": scope_lbl, "bucket": bnm, "window": wn,
                "n": int(len(r8)), "days": int(gday["buy_date"].nunique()),
                "wr80%": round(float((r8 > 0).mean() * 100.0), 1),
                "avg80%": round(float(r8.mean() * 100.0), 2),
                "avg30%": round(float(r3.mean() * 100.0), 2),
                "med80%": round(float(np.median(r8) * 100.0), 2),
                "bl7%": round(float((r8 <= -0.07).mean() * 100.0), 1),
                "dew80%": round(float(gday["r8"].mean() * 100.0), 2),
                "ex300_pp": round(float(gday["ex"].mean() * 100.0), 2),
            })
    return rows


def main() -> None:
    t0 = time.time()
    fac = lfp.build_or_load_kol7_factors(force=False)
    bundle = s1b.build_all_baselines(force=False)
    cal, hs_map = bundle["cal"], bundle["hs_map"]

    fm4 = build_fullmarket_4plus_trades(fac, cal, hs_map)
    fm5 = fm4[fm4["stk_t1"] >= 5].copy()

    rows = []
    rows.extend(eval_buckets(fm4, "FullMkt_4Bplus_NextNonZT", "raw_nz", "hs_nz"))
    rows.extend(eval_buckets(fm4, "FullMkt_4Bplus_T1Close", "raw_t1", "hs_t1"))
    rows.extend(eval_buckets(fm5, "FullMkt_5Bplus_NextNonZT", "raw_nz", "hs_nz"))
    rows.extend(eval_buckets(fm5, "FullMkt_5Bplus_T1Close", "raw_t1", "hs_t1"))

    # Also test inside s_5ban_wide_raw (open <= +5.5%, DEV95+Day4 exit, pre-A3/A4)
    fac_abn = fac[["date", "code6", "t1_abn10_over", "t1_abn10_space"]].rename(columns={"date": "buy_date"}).drop_duplicates(["buy_date", "code6"])
    s5_raw = bundle["pools"]["s_5ban_wide_raw"].copy().merge(fac_abn, on=["buy_date", "code6"], how="left")
    s5_raw["raw_ret"] = s5_raw["net_ret_080"] + 0.0080
    s5_raw["hs_ret"] = [
        (hs_map.get(r.exit_date, 0.0) / hs_map.get(r.sig_date, 1.0) - 1.0) if (hs_map.get(r.sig_date, 0.0) > 0 and hs_map.get(r.exit_date, 0.0) > 0) else 0.0
        for r in s5_raw.itertuples(index=False)
    ]
    s5_clean_noa3 = s5_raw[(s5_raw["reg_any_flag"] == 0) & (~s5_raw["zdjk_strict"]) & (s5_raw["reg_letter_10d"].fillna(0) == 0)].copy()
    rows.extend(eval_buckets(s5_raw, "s5ban_WideRaw_DEV95Day4", "raw_ret", "hs_ret"))
    rows.extend(eval_buckets(s5_clean_noa3, "s5ban_CleanNoA3_DEV95Day4", "raw_ret", "hs_ret"))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "abn_pierce_soft_vs_strong.csv", index=False)
    print(f"[step3 DONE in {time.time() - t0:.1f}s] Saved abn_pierce_soft_vs_strong.csv ({len(out_df)} rows)", flush=True)


if __name__ == "__main__":
    main()
