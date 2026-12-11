#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_a1_nolimit_ipo.py — Track A1 (2023-04-10+ d1..5 No-Limit-Up IPOs: A1a d1 vs A1b d2..5)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _subnew_data as sd  # noqa: E402
import _subnew_eval as se  # noqa: E402

A1_EPOCHS = [
    ("2023_04_12", "2023-04-10", "2023-12-31"),
    ("2024_ONLY", "2024-01-01", "2024-12-31"),
    ("2025_ONLY", "2025-01-01", "2025-12-31"),
    ("2024_2025", "2024-01-01", "2025-12-31"),
    ("2026_OOS", "2026-01-01", "2026-12-09"),
    ("ALL_2304+", "2023-04-10", "2026-12-09"),
]
EX_MODES = ("T0C", "N1O", "N1C", "N2C", "N1_cut_N2C", "N1_cut_N3C")


def _attach_exits(df_in: pd.DataFrame, arrays: dict[str, dict[str, Any]], fee: float) -> dict[str, pd.DataFrame]:
    rows_by_mode: dict[str, list[dict[str, Any]]] = {m: [] for m in EX_MODES}
    for r in df_in.itertuples(index=False):
        dc = arrays.get(r.code6)
        if dc is None or r.date not in dc["d2i"]:
            continue
        res = se.sim_trade_exits(dc, r.date, fee=fee, modes=EX_MODES)
        base = {
            "buy_date": r.date, "code6": r.code6, "name": r.name, "mkt": r.mkt,
            "listed_days": int(r.listed_days), "tie_rank": float(r.tie_rank),
        }
        for m, ex in res.items():
            rows_by_mode[m].append({**base, **ex})
    return {m: pd.DataFrame(v) for m, v in rows_by_mode.items()}


def _run_suite(
    name: str, sub_df: pd.DataFrame, arrays: dict[str, dict[str, Any]],
    cal: list[str], hs300: dict[str, float], fees: tuple[float, ...] = (0.0080, 0.0120, 0.0150),
) -> dict[str, Any]:
    out: dict[str, Any] = {"name": name, "n_raw": int(len(sub_df))}
    for fee in fees:
        fk = f"f{int(round(fee * 10000))}"
        by_m = _attach_exits(sub_df, arrays, fee)
        out[fk] = {}
        for m, tdf in by_m.items():
            out[fk][m] = se.eval_d15_trades(tdf, cal, hs300, A1_EPOCHS, rank_col="tie_rank", ascending=False)
    return out


def _build_prev_ipo_signal(a1a: pd.DataFrame, cal: list[str]) -> dict[str, float]:
    """Strictly PIT T-1..T-5 recent d1 IPO intraday return average known before T 09:25."""
    by_dt = a1a.groupby("date")["intraday_ret"].mean().to_dict()
    sig: dict[str, float] = {}
    recent: list[float] = []
    for d in cal:
        sig[d] = float(np.mean(recent[-5:])) if recent else np.nan
        if d in by_dt and np.isfinite(by_dt[d]):
            recent.append(float(by_dt[d]))
    return sig


def main() -> None:
    cal, hs300 = sd.load_hs300()
    cal_a1 = [d for d in cal if "2023-04-10" <= d <= "2026-12-09"]
    sub, arrays = sd.load_subnew_universe(max_listed_days=75)

    # Filter strict 2023-04-10+ no-limit-up pool (exclude 2026-12-10 so T+1 exit exists)
    pool = sub[
        (sub["date"] >= "2023-04-10") & (sub["date"] <= "2026-12-09")
        & sub["is_nolimit_day"] & sub["is_buyable"]
    ].copy()

    # T-1 HS300 5d return strictly known before 09:25
    hs_s = pd.Series([hs300.get(d, 0.0) for d in cal], index=cal)
    hs_5d_t1 = ((1.0 + hs_s).rolling(5).apply(np.prod, raw=True) - 1.0).shift(1).to_dict()
    pool["t1_hs300_5d"] = pool["date"].map(hs_5d_t1)

    # === A1a: listed_days == 1 ===
    a1a = pool[pool["listed_days"] == 1].copy()
    prev_ipo_sig = _build_prev_ipo_signal(a1a, cal)
    a1a["prev5_d1_intra"] = a1a["date"].map(prev_ipo_sig)
    a1a["tie_rank"] = a1a["open_float_mv_yi"].fillna(0.0)

    pit_audit_a1a = {
        "n_d1_total": int(len(a1a)),
        "pre_close_non_null": int(a1a["pre_close"].notna().sum()),
        "open_ret_non_null": int(a1a["open_ret"].notna().sum()),
        "open_fmv_non_null": int(a1a["open_float_mv_yi"].notna().sum()),
        "note": "pre_close and open_ret vs IPO issue price are 100% NaN in Table 1 PIT parquet.",
    }

    a1a_slices = [
        ("A1a_ALL", a1a),
        ("A1a_20cm", a1a[a1a["mkt"] == "20cm"]),
        ("A1a_10cm", a1a[a1a["mkt"].isin(["SH10", "SZ10"])]),
        ("A1a_ofmv_lt10", a1a[a1a["open_float_mv_yi"] < 10.0]),
        ("A1a_ofmv_10_20", a1a[(a1a["open_float_mv_yi"] >= 10.0) & (a1a["open_float_mv_yi"] < 20.0)]),
        ("A1a_ofmv_20_40", a1a[(a1a["open_float_mv_yi"] >= 20.0) & (a1a["open_float_mv_yi"] < 40.0)]),
        ("A1a_ofmv_ge40", a1a[a1a["open_float_mv_yi"] >= 40.0]),
        ("A1a_px_lt20", a1a[a1a["open"] < 20.0]),
        ("A1a_px_20_50", a1a[(a1a["open"] >= 20.0) & (a1a["open"] < 50.0)]),
        ("A1a_px_ge50", a1a[a1a["open"] >= 50.0]),
        ("A1a_prevIPO_pos", a1a[a1a["prev5_d1_intra"] > 0.0]),
        ("A1a_prevIPO_neg", a1a[a1a["prev5_d1_intra"] <= 0.0]),
        ("A1a_hs300_5d_pos", a1a[a1a["t1_hs300_5d"] > 0.0]),
        ("A1a_hs300_5d_neg", a1a[a1a["t1_hs300_5d"] <= 0.0]),
    ]
    a1a_res = {nm: _run_suite(nm, df_s, arrays, cal_a1, hs300) for nm, df_s in a1a_slices}

    # === A1b: listed_days in [2, 5] ===
    a1b = pool[pool["listed_days"].between(2, 5)].copy()
    a1b["t1_amt_d1_ratio"] = a1b["t1_amt_yi"] / a1b["d1_amt_yi"].replace(0, np.nan)
    a1b["tie_rank"] = a1b["t1_amt_yi"].fillna(0.0)
    dd_diff = (a1b["t1_dd_from_peak"] - a1b["t1_dd_from_20d_high"]).abs().max()

    a1b_slices = [
        ("A1b_ALL", a1b),
        ("A1b_d2", a1b[a1b["listed_days"] == 2]),
        ("A1b_d3", a1b[a1b["listed_days"] == 3]),
        ("A1b_d4", a1b[a1b["listed_days"] == 4]),
        ("A1b_d5", a1b[a1b["listed_days"] == 5]),
        ("A1b_20cm", a1b[a1b["mkt"] == "20cm"]),
        ("A1b_10cm", a1b[a1b["mkt"].isin(["SH10", "SZ10"])]),
        ("A1b_amt_ge5", a1b[a1b["t1_amt_yi"] >= 5.0]),
        ("A1b_amt_ge8", a1b[a1b["t1_amt_yi"] >= 8.0]),
        ("A1b_amt_ge10", a1b[a1b["t1_amt_yi"] >= 10.0]),
        ("A1b_amtrk_p90", a1b[a1b["t1_amt_pct_rk"] >= 0.90]),
        ("A1b_amtrk_p93", a1b[a1b["t1_amt_pct_rk"] >= 0.93]),
        ("A1b_ddpk_le10", a1b[a1b["t1_dd_from_peak"] <= -0.10]),
        ("A1b_ddpk_le15", a1b[a1b["t1_dd_from_peak"] <= -0.15]),
        ("A1b_ddpk_le20", a1b[a1b["t1_dd_from_peak"] <= -0.20]),
        ("A1b_ddpk_le30", a1b[a1b["t1_dd_from_peak"] <= -0.30]),
        ("A1b_shrink_d1_le40", a1b[a1b["t1_amt_d1_ratio"] <= 0.40]),
        ("A1b_shrink_d1_le60", a1b[a1b["t1_amt_d1_ratio"] <= 0.60]),
        ("A1b_shrink_d1_le80", a1b[a1b["t1_amt_d1_ratio"] <= 0.80]),
        ("A1b_shrink_d1_gt80", a1b[a1b["t1_amt_d1_ratio"] > 0.80]),
        ("A1b_open_m5_0", a1b[a1b["open_ret"].between(-0.05, 0.0)]),
        ("A1b_open_m8_m1", a1b[a1b["open_ret"].between(-0.08, -0.01)]),
        ("A1b_open_m3_p3", a1b[a1b["open_ret"].between(-0.03, 0.03)]),
        ("A1b_open_lt_m5", a1b[a1b["open_ret"] < -0.05]),
        ("A1b_open_gt_p3", a1b[a1b["open_ret"] > 0.03]),
        # Combined archetypes
        ("A1b_c_a5_dd15_sh60", a1b[(a1b["t1_amt_yi"] >= 5.0) & (a1b["t1_dd_from_peak"] <= -0.15) & (a1b["t1_amt_d1_ratio"] <= 0.60)]),
        ("A1b_c_a8_dd15_sh60", a1b[(a1b["t1_amt_yi"] >= 8.0) & (a1b["t1_dd_from_peak"] <= -0.15) & (a1b["t1_amt_d1_ratio"] <= 0.60)]),
        ("A1b_c_a5_dd15_sh60_om5_0", a1b[(a1b["t1_amt_yi"] >= 5.0) & (a1b["t1_dd_from_peak"] <= -0.15) & (a1b["t1_amt_d1_ratio"] <= 0.60) & a1b["open_ret"].between(-0.05, 0.0)]),
        ("A1b_c_a8_dd20_sh60_om5_0", a1b[(a1b["t1_amt_yi"] >= 8.0) & (a1b["t1_dd_from_peak"] <= -0.20) & (a1b["t1_amt_d1_ratio"] <= 0.60) & a1b["open_ret"].between(-0.05, 0.0)]),
        ("A1b_c_a8_dd15_sh80_om3_p3", a1b[(a1b["t1_amt_yi"] >= 8.0) & (a1b["t1_dd_from_peak"] <= -0.15) & (a1b["t1_amt_d1_ratio"] <= 0.80) & a1b["open_ret"].between(-0.03, 0.03)]),
        ("A1b_c_rk90_dd15_sh60_om8_m1", a1b[(a1b["t1_amt_pct_rk"] >= 0.90) & (a1b["t1_dd_from_peak"] <= -0.15) & (a1b["t1_amt_d1_ratio"] <= 0.60) & a1b["open_ret"].between(-0.08, -0.01)]),
        ("A1b_c_a8_dd15_sh60_om8_m1", a1b[(a1b["t1_amt_yi"] >= 8.0) & (a1b["t1_dd_from_peak"] <= -0.15) & (a1b["t1_amt_d1_ratio"] <= 0.60) & a1b["open_ret"].between(-0.08, -0.01)]),
    ]
    a1b_res = {nm: _run_suite(nm, df_s, arrays, cal_a1, hs300) for nm, df_s in a1b_slices}

    payload = {
        "pit_audit_a1a": pit_audit_a1a,
        "a1b_dd_peak_vs_20d_max_diff": float(dd_diff),
        "a1a": a1a_res,
        "a1b": a1b_res,
    }
    (sd.OUT_DIR / "a1_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("A1 DONE. Saved a1_results.json. pit_audit_a1a:", pit_audit_a1a)
    # Compact console summary <= 3KB
    for grp_name, res in [("A1a", a1a_res), ("A1b", a1b_res)]:
        print(f"\n=== {grp_name} Summary (80bps, ALL_2304+ vs 2026_OOS) ===")
        for nm, d in res.items():
            f80 = d["f80"]
            all_n1c = f80["N1C"]["ALL_2304+"]["ew"]
            all_n1o = f80["N1O"]["ALL_2304+"]["ew"]
            all_t0c = f80["T0C"]["ALL_2304+"]["ew"]
            oos_n1c = f80["N1C"]["2026_OOS"]["ew"]
            p2425_n1c = f80["N1C"]["2024_2025"]["ew"]
            p23_n1c = f80["N1C"]["2023_04_12"]["ew"]
            print(f"{nm:28s} n={d['n_raw']:4d} | T0C={all_t0c.get('avg%')} N1O={all_n1o.get('avg%')} | N1C ALL={all_n1c.get('avg%')}%({all_n1c.get('wr%')}%) 23={p23_n1c.get('avg%')} 24-25={p2425_n1c.get('avg%')} 26={oos_n1c.get('avg%')}")


if __name__ == "__main__":
    main()
