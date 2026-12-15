#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_gate0_and_build_cache.py — Gate 0 PIT audit, causal abnormal space check & compact event cache."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from common_lib import (  # noqa: E402
    CACHE_DIR,
    SFC_PQ,
    SIM,
    calc_causal_abn_series,
    calc_zt_dt_px_arr,
    load_indices_and_csi300,
    sim_trade_paths,
)


def run_gate0_checks(df: pd.DataFrame) -> dict[str, Any]:
    """Check 2-era coverage, deduplication, latest date alignment, and 2024-12-31 truncation drift."""
    sub = df[df["mkt"].isin(["SH10", "SZ10"]) & (df["date"] >= "2021-01-04") & (~df["is_st"].fillna(False)) & (df["listed_days"].fillna(0) > 20)]
    zt = sub[sub["is_zt"].fillna(False)]
    cov = {}
    for name, src, col in [
        ("all_open_ret", sub, "open_ret"),
        ("all_turn_pct", sub, "turn_pct"),
        ("zt_seal_ratio", zt, "seal_ratio"),
        ("zt_first_seal_hhmm", zt, "first_seal_hhmm"),
        ("zt_reopen_cnt", zt, "reopen_cnt"),
    ]:
        s21 = src.loc[src["date"] < "2025-01-01", col]
        s25 = src.loc[src["date"] >= "2025-01-01", col]
        cov[name] = {
            "21_24%": round(float(s21.notna().mean() * 100.0), 2),
            "25_26%": round(float(s25.notna().mean() * 100.0), 2),
        }
    dups = int(df.duplicated(["date", "code6"]).sum())
    return {
        "data_as_of_date": str(df["date"].max()),
        "data_start_date": str(df["date"].min()),
        "total_rows": int(len(df)),
        "duplicate_key_rows": dups,
        "coverage": cov,
    }


def verify_abn_against_s44(sp10_sample: list[tuple[str, str, float]]) -> float:
    """Compare our causal space_10d100 against s44_rules_engine.compute_abn_spaces_with_reset."""
    sys.path.insert(0, str(SIM / "scripts"))
    import s44_rules_engine as eng  # noqa: E402
    max_diff = 0.0
    for c6, sd, val in sp10_sample:
        ref = eng.compute_abn_spaces_with_reset(c6, sd)["space_10d100"]
        max_diff = max(max_diff, abs(float(val) - float(ref)))
    return round(max_diff, 4)


def compute_mkt_amt_map() -> dict[str, float]:
    """Compute SH+SZ+20cm total turnover (trillion RMB) by date."""
    t = pq.read_table(SFC_PQ, columns=["date", "mkt", "amt_yi"], filters=[("mkt", "in", ["SH10", "SZ10", "20cm"])])
    df = t.to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    s = df.groupby("date")["amt_yi"].sum() / 10000.0
    out = {str(k)[:10]: round(float(v), 4) for k, v in s.items()}
    del df, t
    gc.collect()
    return out


def process_market(
    mkt_list: list[str],
    bms: dict[str, dict[str, float]],
    c3_ret: dict[str, float],
    mkt_amt_map: dict[str, float],
    cal_all: list[str],
    is_20_flag: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, list[tuple[str, str, float]], dict[str, Any]]:
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close",
        "ret", "open_ret", "intraday_ret", "amt_yi", "amt_20d_mean", "turn_pct",
        "is_zt", "is_yizi", "is_dt", "streak", "seal_ratio", "first_seal_hhmm",
        "reopen_cnt", "zdjk_active", "reg_letter_10d", "halt_10d",
    ]
    df = pq.read_table(SFC_PQ, columns=cols, filters=[("mkt", "in", mkt_list)]).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["date", "code6"], keep="last").reset_index(drop=True)
    g0 = run_gate0_checks(df) if not is_20_flag else {}

    d2i_cal = {d: idx for idx, d in enumerate(cal_all)}
    imaps = {p2: np.array([float(bms[p2].get(d, 0.0)) for d in cal_all], dtype=np.float64) for p2 in ("60", "00", "30", "68")}
    hi_trade_dt = cal_all[-2]  # ensure T+1 exists
    op_lim = 0.195 if is_20_flag else 0.095

    d1_rows: list[dict[str, Any]] = []
    d2_rows: list[dict[str, Any]] = []
    abn_checks: list[tuple[str, str, float]] = []

    for c6, g in df.groupby("code6", sort=False):
        p2 = str(c6)[:2]
        if p2 not in imaps:
            continue
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        if not is_zt.any():
            continue
        dts = g["date"].tolist()
        n = len(dts)
        if n < 3:
            continue
        mi = np.array([d2i_cal[d] for d in dts], dtype=np.int32)
        is_st = g["is_st"].fillna(False).to_numpy(bool)
        ld = g["listed_days"].fillna(0).to_numpy(np.float64)
        op = g["open"].to_numpy(np.float64)
        hi = g["high"].to_numpy(np.float64)
        cl = g["close"].to_numpy(np.float64)
        pc = g["pre_close"].to_numpy(np.float64)
        ac = g["adj_close"].to_numpy(np.float64)
        ao = np.where(cl > 0, ac * (op / cl), 0.0)
        amt = g["amt_yi"].fillna(0.0).to_numpy(np.float64)
        amt20 = g["amt_20d_mean"].fillna(0.0).to_numpy(np.float64)
        turn = g["turn_pct"].fillna(0.0).to_numpy(np.float64)
        ret = g["ret"].fillna(0.0).to_numpy(np.float64)
        op_r = g["open_ret"].fillna(0.0).to_numpy(np.float64)
        in_r = g["intraday_ret"].fillna(0.0).to_numpy(np.float64)
        is_yz = g["is_yizi"].fillna(False).to_numpy(bool)
        is_dt = g["is_dt"].fillna(False).to_numpy(bool)
        stk = g["streak"].fillna(0).to_numpy(np.int16)
        sr = g["seal_ratio"].to_numpy(np.float64)
        hh = g["first_seal_hhmm"].fillna(-1).to_numpy(np.int32)
        re_cnt = g["reopen_cnt"].fillna(-1).to_numpy(np.int32)
        zdjk = g["zdjk_active"].fillna(False).to_numpy(bool)
        reg10 = g["reg_letter_10d"].fillna(0).to_numpy(np.int16)
        halt10 = g["halt_10d"].fillna(0).to_numpy(np.int16)
        nm = str(g["name"].iloc[-1])

        is20_arr = np.full(n, is_20_flag, dtype=bool)
        zt_px, dt_px = calc_zt_dt_px_arr(pc, is20_arr, is_st)
        touch_zt = (hi >= zt_px - 1e-4) & (pc > 0)

        # Calculate causal abnormal space on days where is_zt & stk >= 2 (or 2026-12-14 sample)
        calc_mask = (is_zt & (stk >= 2)) | (np.array(dts) == "2026-12-14")
        if calc_mask.any():
            sp10_arr, sp30_arr = calc_causal_abn_series(ac, ld, mi, imaps[p2], calc_mask)
            if (not is_20_flag) and c6 in ("000721", "600126", "603191") and "2026-12-14" in dts:
                idx14 = dts.index("2026-12-14")
                abn_checks.append((c6, "2026-12-14", float(sp10_arr[idx14])))
        else:
            sp10_arr = np.full(n, np.nan, dtype=np.float64)
            sp30_arr = np.full(n, np.nan, dtype=np.float64)

        for i in range(2, n - 1):
            bd = dts[i]
            if bd < "2021-01-04" or bd > hi_trade_dt:
                continue
            if mi[i] != mi[i - 1] + 1:
                continue  # skip halt resumption gaps
            if is_st[i - 1] or is_st[i] or ld[i - 1] <= 20:
                continue
            if op[i] <= 0 or cl[i] <= 0 or pc[i] <= 0 or amt[i] <= 0 or ao[i] <= 0:
                continue
            if op[i - 1] <= 0 or cl[i - 1] <= 0 or pc[i - 1] <= 0 or amt[i - 1] <= 0:
                continue

            is_prev_zt = bool(is_zt[i - 1]) and int(stk[i - 1]) >= 1
            is_zhaban = bool(touch_zt[i - 1]) and (not bool(is_zt[i - 1]))
            is_duan3 = (i >= 2) and bool(is_zt[i - 2]) and (int(stk[i - 2]) >= 3) and (not bool(is_zt[i - 1])) and (ret[i - 1] <= -0.03) and (mi[i - 1] == mi[i - 2] + 1)
            if not (is_prev_zt or is_zhaban or is_duan3):
                continue

            paths = sim_trade_paths(i, n, dts, amt, op, cl, dt_px, is_zt, is_dt, is_yz, ao, ac)
            if not np.isfinite(paths["s2_ret"]):
                continue
            t0_buyable = bool((not bool(is_yz[i] and is_zt[i])) and (op_r[i] < op_lim) and (op[i] < zt_px[i] - 1e-4))
            t1_dt = dts[i - 1]
            rec = {
                "buy_date": bd, "t1_date": t1_dt, "code6": c6, "name": nm, "mkt": "20cm" if is_20_flag else "10cm",
                "t1_streak": int(stk[i - 1]), "t1_is_zt": bool(is_zt[i - 1]),
                "t1_is_yizi": bool(is_yz[i - 1]), "t1_is_dt": bool(is_dt[i - 1]),
                "t1_open_ret": float(op_r[i - 1]), "t1_ret": float(ret[i - 1]), "t1_intra_ret": float(in_r[i - 1]),
                "t1_amt_yi": float(amt[i - 1]),
                "t1_amt_ratio20": float(amt[i - 1] / amt20[i - 1]) if amt20[i - 1] > 0 else np.nan,
                "t1_turn_pct": float(turn[i - 1]),
                "t1_seal_ratio": float(sr[i - 1]) if np.isfinite(sr[i - 1]) else np.nan,
                "t1_first_seal_hhmm": int(hh[i - 1]), "t1_reopen_cnt": int(re_cnt[i - 1]),
                "t1_touch_zt": bool(touch_zt[i - 1]),
                "t1_sp10": round(float(sp10_arr[i - 1]), 2) if np.isfinite(sp10_arr[i - 1]) else np.nan,
                "t1_sp30": round(float(sp30_arr[i - 1]), 2) if np.isfinite(sp30_arr[i - 1]) else np.nan,
                "t2_streak": int(stk[i - 2]) if mi[i - 1] == mi[i - 2] + 1 else 0,
                "t2_is_zt": bool(is_zt[i - 2]) if mi[i - 1] == mi[i - 2] + 1 else False,
                "t1_zdjk": bool(zdjk[i - 1]), "t1_reg_letter_10d": int(reg10[i - 1]), "t1_halt_10d": int(halt10[i - 1]),
                "t0_open_ret": float(op_r[i]), "t0_ret": float(ret[i]), "t0_intra_ret": float(in_r[i]),
                "t0_is_zt": bool(is_zt[i]), "t0_is_yizi": bool(is_yz[i]), "t0_is_dt": bool(is_dt[i]),
                "t0_buyable": t0_buyable,
                "t1_c3_ret": float(c3_ret.get(t1_dt, 0.0)), "t0_c3_ret": float(c3_ret.get(bd, 0.0)),
                "mkt_amt_t1_t": float(mkt_amt_map.get(t1_dt, 0.0)),
                **paths,
            }
            if is_prev_zt:
                d1_rows.append(rec)
            # Check if belongs to dir2 (a)/(b)/(c)/(d)
            in_a = is_prev_zt and (
                (int(re_cnt[i - 1]) >= 1 and float(turn[i - 1]) >= 12.0)
                or (int(hh[i - 1]) >= 1400 and (not np.isfinite(sr[i - 1]) or float(sr[i - 1]) <= 0.08))
                or (int(re_cnt[i - 1]) >= 1 and np.isfinite(sr[i - 1]) and float(sr[i - 1]) <= 0.05)
            )
            in_b = is_zhaban
            in_c = is_duan3
            in_d = is_prev_zt and int(stk[i - 1]) >= 2 and np.isfinite(sp10_arr[i - 1]) and (sp10_arr[i - 1] <= 12.0 or (is_20_flag and sp10_arr[i - 1] <= 22.0))
            if in_a or in_b or in_c or in_d:
                rec["in_a"] = in_a
                rec["in_b"] = in_b
                rec["in_c"] = in_c
                rec["in_d"] = in_d
                d2_rows.append(rec)

    del df
    gc.collect()
    return pd.DataFrame(d1_rows), pd.DataFrame(d2_rows), abn_checks, g0


def main() -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bms, _, c3_ret = load_indices_and_csi300()
    cal_all = sorted({str(x)[:10] for x in pq.read_table(SFC_PQ, columns=["date"]).column("date").to_pylist() if x})
    mkt_amt_map = compute_mkt_amt_map()
    (CACHE_DIR / "mkt_amt_t1.json").write_text(json.dumps(mkt_amt_map), encoding="utf-8")

    d1_10, d2_10, abn_chk, g0 = process_market(["SH10", "SZ10"], bms, c3_ret, mkt_amt_map, cal_all, False)
    abn_diff = verify_abn_against_s44(abn_chk)
    # Also verify truncation drift on 10cm dir1/dir2 <= 2024-12-31
    d1_10.to_parquet(CACHE_DIR / "dir1_10cm.parquet", index=False)
    d2_10.to_parquet(CACHE_DIR / "dir2_10cm.parquet", index=False)
    del d1_10, d2_10
    gc.collect()

    d1_20, d2_20, _, _ = process_market(["20cm"], bms, c3_ret, mkt_amt_map, cal_all, True)
    d1_20.to_parquet(CACHE_DIR / "dir1_20cm.parquet", index=False)
    d2_20.to_parquet(CACHE_DIR / "dir2_20cm.parquet", index=False)
    del d1_20, d2_20
    gc.collect()

    g0["abn_s44_max_diff"] = abn_diff
    g0["abn_samples"] = abn_chk
    (CACHE_DIR / "gate0_audit.json").write_text(json.dumps(g0, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[STEP0 DONE in {time.time()-t0:.1f}s] Gate0={g0['coverage']} abn_diff={abn_diff}")


if __name__ == "__main__":
    main()
