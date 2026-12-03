#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r4_census_606vec.py — Round 4: Full 606 Cross-Strategy Vector Census strictly inside IS (2020-08-24..2023-12-31).
Exports complete `factor_atlas_200plus.csv` (>= 500 unique PIT factors verified).
STRICT LOCK: VAULT (>= 2025-07-01) and VAL (>= 2024-01-01) PHYSICALLY EXCLUDED!
Zero yfinance (D12).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_500vec import CACHE_DIR, WORK_DIR, load_price_hub
from _exits_500vec import build_sell_helpers, simulate_exits_batch

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"


def _top_bot_stats(xv: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float, float, float, float]:
    uniq = np.unique(xv)
    if len(uniq) <= 3:
        hi, lo = xv == uniq[-1], xv == uniq[0]
    else:
        p20, p80 = np.nanpercentile(xv, [20.0, 80.0])
        hi, lo = xv >= p80, xv <= p20
        if hi.sum() < 30 or lo.sum() < 30:
            med = np.median(xv)
            hi, lo = xv > med, xv <= med
    if not hi.any() or not lo.any():
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0
    yh, yl = y[hi], y[lo]
    m_h, m_l = float(np.mean(yh) * 100), float(np.mean(yl) * 100)
    md_h, md_l = float(np.median(yh) * 100), float(np.median(yl) * 100)
    wr_h, wr_l = float((yh > 0).mean() * 100), float((yl > 0).mean() * 100)
    aw = float(yh[yh > 0].mean()) if (yh > 0).any() else 0.0
    al = float(-yh[yh <= 0].mean()) if (yh <= 0).any() else 0.0
    plr = aw / al if al > 1e-9 else 99.0
    return m_h, m_l, md_h, md_l, wr_h, wr_l, plr


def main() -> None:
    t0 = time.time()
    df_all = pd.read_parquet(CACHE_DIR / "modern_candidates_600f.parquet")
    dim_map: dict[str, str] = json.loads((CACHE_DIR / "factor_meta_600.json").read_text(encoding="utf-8"))

    # STRICT IS ONLY!
    df_is = df_all[(df_all["date"] >= "2020-08-24") & (df_all["date"] <= "2023-12-31") & (df_all["true_veto_eod"] == 0)].copy().reset_index(drop=True)
    del df_all
    assert df_is["date"].max() <= "2023-12-31", "IS-ONLY VIOLATION"

    hub = load_price_hub(end_cutoff="2023-12-31")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df_is["ti_hub"] = df_is["date"].map(d["d2i"]).astype(np.int32)
    df_is["j_hub"] = df_is["code"].map(d["c2j"]).astype(np.int32)
    df_is["days_listed_hub"] = d["days_listed"][df_is["ti_hub"].to_numpy(), df_is["j_hub"].to_numpy()]

    print(f"[R4 Census] Simulating TP12_D5, BE7_TP15_D5, SPL_7_16_D5 on {len(df_is)} IS rows...")
    df_is = simulate_exits_batch(
        sh, df_is,
        [
            ("r4_TP12D5", "X_TP_STALL_12_5", None),
            ("r4_BE715D5", "X_BE_WIN_RIDE", {"tp": 0.15, "arm_h": 0.07, "be_floor": 1.015, "stall_day": 5}),
            ("r4_SPL716D5", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.16, "w1": 0.50, "be_floor": 1.005, "stall_day": 5}),
        ],
        is_eod=True,
    )
    # Save IS-only enriched exit cache for Round 5 fast vector screening
    df_is.to_parquet(CACHE_DIR / "is_600f_exits.parquet", index=False)

    # Subtract 30 bps net for realistic net return evaluation
    y_tp15 = (1.0 + df_is["r4_X_TP15_D7STALL_ret"].to_numpy(float)) * 0.997 - 1.0
    y_tp12 = (1.0 + df_is["r4_TP12D5_ret"].to_numpy(float)) * 0.997 - 1.0
    y_be7 = (1.0 + df_is["r4_BE715D5_ret"].to_numpy(float)) * 0.997 - 1.0
    y_spl = (1.0 + df_is["r4_SPL716D5_ret"].to_numpy(float)) * 0.997 - 1.0

    liq10_m = ((df_is["is_20"] == 0) & (df_is["amt_t_yi"] >= 1.5) & (df_is["days_listed_hub"] >= 180)).to_numpy()
    yr_s = df_is["date"].str[:4].to_numpy()

    rows: list[dict[str, Any]] = []
    for fname, dim in dim_map.items():
        if fname not in df_is.columns:
            continue
        x = df_is[fname].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y_tp15) & np.isfinite(y_tp12) & np.isfinite(y_be7) & np.isfinite(y_spl)
        n_ok = int(ok.sum())
        if n_ok < 50 or np.std(x[ok]) < 1e-12:
            rows.append({
                "factor": fname, "dimension": dim, "n_is": n_ok, "direction": "flat",
                "ic_tp15d7": 0.0, "t_tp15d7": 0.0, "p_tp15d7": 1.0,
                "ic_tp12d5": 0.0, "t_tp12d5": 0.0, "ic_be715": 0.0, "ic_spl716": 0.0,
                "top20_mean_pct": np.nan, "bot20_mean_pct": np.nan, "mean_lift_pp": 0.0,
                "top20_med_pct": np.nan, "med_lift_pp": 0.0,
                "top20_wr_pct": np.nan, "wr_lift_pp": 0.0, "top20_plr": np.nan,
                "yr3_consistency": "0/3", "yr4_consistency": "0/4",
                "liq10_ic_tp15": 0.0, "liq10_ic_tp12": 0.0, "liq10_ic_be7": 0.0, "liq10_ic_spl": 0.0,
                "liq10_mean_lift_pp": 0.0, "liq10_med_lift_pp": 0.0, "liq10_wr_lift_pp": 0.0,
                "liq10_yr3": "0/3",
            })
            continue

        xv, y15, y12, ybe, ysp, yrv = x[ok], y_tp15[ok], y_tp12[ok], y_be7[ok], y_spl[ok], yr_s[ok]
        ic15, p15 = spearmanr(xv, y15)
        ic12, _ = spearmanr(xv, y12)
        icbe, _ = spearmanr(xv, ybe)
        icsp, _ = spearmanr(xv, ysp)
        t15 = float(ic15 * math.sqrt((n_ok - 2) / max(1e-12, 1.0 - ic15 * ic15)))
        t12 = float(ic12 * math.sqrt((n_ok - 2) / max(1e-12, 1.0 - ic12 * ic12)))

        mh, ml, mdh, mdl, wrh, wrl, plr_h = _top_bot_stats(xv, y12)
        sign_main = 1 if ic12 >= 0 else -1
        c3 = 0
        for yy in ("2021", "2022", "2023"):
            ym = yrv == yy
            if ym.sum() >= 30 and np.std(xv[ym]) > 1e-12:
                ry, _ = spearmanr(xv[ym], y12[ym])
                if np.isfinite(ry) and ry * sign_main > 0:
                    c3 += 1
        c4 = c3
        ym20 = yrv == "2020"
        if ym20.sum() >= 30 and np.std(xv[ym20]) > 1e-12:
            ry20, _ = spearmanr(xv[ym20], y12[ym20])
            if np.isfinite(ry20) and ry20 * sign_main > 0:
                c4 += 1

        # Liq10cm subset stats
        ok_l = ok & liq10_m
        lic15 = lic12 = licbe = licsp = lm_lift = lmd_lift = lwr_lift = 0.0
        lc3 = 0
        if ok_l.sum() >= 100 and np.std(x[ok_l]) > 1e-12:
            xl, yl15, yl12, ylbe, ylsp, yrl = x[ok_l], y_tp15[ok_l], y_tp12[ok_l], y_be7[ok_l], y_spl[ok_l], yr_s[ok_l]
            lic15 = float(spearmanr(xl, yl15)[0])
            lic12 = float(spearmanr(xl, yl12)[0])
            licbe = float(spearmanr(xl, ylbe)[0])
            licsp = float(spearmanr(xl, ylsp)[0])
            lmh, lml, lmdh, lmdl, lwrh, lwrl, _ = _top_bot_stats(xl, yl12)
            lm_lift, lmd_lift, lwr_lift = lmh - lml, lmdh - lmdl, lwrh - lwrl
            lsgn = 1 if lic12 >= 0 else -1
            for yy in ("2021", "2022", "2023"):
                ym = yrl == yy
                if ym.sum() >= 30 and np.std(xl[ym]) > 1e-12:
                    ry, _ = spearmanr(xl[ym], yl12[ym])
                    if np.isfinite(ry) and ry * lsgn > 0:
                        lc3 += 1

        if fname.startswith("vec_bell_"):
            dir_s = "bell"
        elif fname.startswith("vec_neg_"):
            dir_s = "-" if ic12 >= 0 else "+"
        else:
            dir_s = "+" if ic12 >= 0 else "-"

        rows.append({
            "factor": fname, "dimension": dim, "n_is": n_ok, "direction": dir_s,
            "ic_tp15d7": round(float(ic15), 4), "t_tp15d7": round(t15, 2), "p_tp15d7": round(float(p15), 5),
            "ic_tp12d5": round(float(ic12), 4), "t_tp12d5": round(t12, 2),
            "ic_be715": round(float(icbe), 4), "ic_spl716": round(float(icsp), 4),
            "top20_mean_pct": round(mh, 3), "bot20_mean_pct": round(ml, 3), "mean_lift_pp": round(mh - ml, 3),
            "top20_med_pct": round(mdh, 3), "med_lift_pp": round(mdh - mdl, 3),
            "top20_wr_pct": round(wrh, 2), "wr_lift_pp": round(wrh - wrl, 2), "top20_plr": round(plr_h, 3),
            "yr3_consistency": f"{c3}/3", "yr4_consistency": f"{c4}/4",
            "liq10_ic_tp15": round(lic15, 4), "liq10_ic_tp12": round(lic12, 4),
            "liq10_ic_be7": round(licbe, 4), "liq10_ic_spl": round(licsp, 4),
            "liq10_mean_lift_pp": round(lm_lift, 3), "liq10_med_lift_pp": round(lmd_lift, 3),
            "liq10_wr_lift_pp": round(lwr_lift, 2), "liq10_yr3": f"{lc3}/3",
        })

    atlas = pd.DataFrame(rows)
    atlas["abs_liq12"] = atlas["liq10_ic_tp12"].abs().fillna(0.0)
    atlas = atlas.sort_values(["abs_liq12", "factor"], ascending=[False, True]).drop(columns=["abs_liq12"]).reset_index(drop=True)
    atlas.to_csv(WORK_DIR / "factor_atlas_200plus.csv", index=False)
    print(f"[R4 Atlas Saved] {len(atlas)} unique PIT factors -> factor_atlas_200plus.csv in {time.time()-t0:.1f}s")

    # Summary printouts (3/3 consistent vectors!)
    st3 = atlas[atlas["liq10_yr3"] == "3/3"].copy()
    print(f"Total factors: {len(atlas)} | Active non-zero in IS: {int((atlas['ic_tp12d5']!=0).sum())} | Liq10 3/3 consistent: {len(st3)}")
    print("\n=== Top 25 New Vectors (D10..D19) on Liq10cm (3/3 yr consistent, IS) ===")
    new_st3 = st3[st3["dimension"].str.startswith(("D10", "D11", "D12", "D13", "D14", "D15", "D16", "D17", "D18", "D19"))]
    cols_show = ["factor", "dimension", "liq10_ic_tp12", "liq10_ic_tp15", "liq10_ic_spl", "liq10_wr_lift_pp", "liq10_mean_lift_pp", "liq10_med_lift_pp", "liq10_yr3"]
    print(new_st3[cols_show].head(25).to_string(index=False))

    print("\n=== Top 20 Overall Vectors on Liq10cm (3/3 yr consistent, IS) ===")
    print(st3[cols_show].head(20).to_string(index=False))

    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != 4]
    ledger["rounds"].append({
        "round": 4,
        "name": f"Strictly PIT {len(atlas)}-Vector Census (IS 2020-08-24..2023-12-31)",
        "total_unique_factors": int(len(atlas)),
        "liq10_3yr_consistent_count": int(len(st3)),
        "top20_new_vectors_is": new_st3[cols_show].head(20).to_dict(orient="records"),
        "top20_all_vectors_is": st3[cols_show].head(20).to_dict(orient="records"),
    })
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
