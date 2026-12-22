#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_regime_4y_6m_3m_2m.py — Layer 1: 4Y vs 2026H1 vs 6M vs 3M vs 2M market regime shift."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _audit_utils import OUT, SFC_PQ, SW_PIT_PQ


def attach_pit_sw2(zt: pd.DataFrame) -> pd.Series:
    """Attach exact PIT SW2 industry for ZT rows."""
    sw = pd.read_parquet(SW_PIT_PQ, columns=["code", "sw2", "start_date", "end_date"])
    sw["c6"] = sw["code"].astype(str).str.split(".").str[0].str.zfill(6)
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10]
    sw.loc[sw["ed"].isin(["", "NaT", "None", "nan"]), "ed"] = "2099-12-31"
    by_c6: dict[str, list[tuple[str, str, str]]] = {}
    for r in sw.itertuples(index=False):
        by_c6.setdefault(r.c6, []).append((r.sd, r.ed, str(r.sw2 or "")))
    out = []
    for c6, dt in zip(zt["code6"].to_numpy(), zt["date"].to_numpy()):
        nm = ""
        for sd, ed, s2 in by_c6.get(c6, ()):
            if sd <= dt <= ed:
                nm = s2
        out.append(nm)
    return pd.Series(out, index=zt.index)


def main() -> None:
    t0 = time.time()
    cols = ["date", "code6", "is_st", "is_zt", "streak", "ret", "open_ret", "amt_yi", "float_mv_yi"]
    df = pd.read_parquet(SFC_PQ, columns=cols)
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df[df["date"] >= "2021-11-01"].copy()
    df["is_20"] = df["code6"].str.startswith(("300", "301", "688", "689"))
    df["is_30"] = df["code6"].str.startswith(("4", "8", "92"))
    df = df[~df["is_30"]].copy()

    dm = df.groupby("date", as_index=False).agg(
        mkt_T=("amt_yi", lambda s: float(s.sum()) / 10000.0),
        zt_cnt=("is_zt", lambda s: int(s.fillna(False).sum())),
        max_b=("streak", lambda s: int(s.fillna(0).max())),
    )

    df = df.sort_values(["code6", "date"]).reset_index(drop=True)
    df["next_ret"] = df.groupby("code6")["ret"].shift(-1)
    df["next_open"] = df.groupby("code6")["open_ret"].shift(-1)
    df["next_zt"] = df.groupby("code6")["is_zt"].shift(-1)

    zt = df[(df["is_zt"] == True) & (~df["is_st"].fillna(False)) & df["next_ret"].notna()].copy()
    zt["sw2"] = attach_pit_sw2(zt)
    # Daily SW2 ZT count across ALL non-ST 10cm+20cm ZT stocks (sector crowding measure)
    sw_cnt = zt[zt["sw2"] != ""].groupby(["date", "sw2"]).size().rename("sw2_zt_cnt").reset_index()
    zt = zt.merge(sw_cnt, on=["date", "sw2"], how="left")
    zt["sw2_zt_cnt"] = zt["sw2_zt_cnt"].fillna(0)
    zt10 = zt[~zt["is_20"]]
    zt20 = zt[zt["is_20"]]

    max_dt = str(dm["date"].max())
    windows = [
        ("4Y_22_25", "2022-01-01", "2025-12-31"),
        ("HIST_PRE26H2", "2021-11-01", "2026-06-14"),
        ("2026H1", "2026-01-01", "2026-06-14"),
        ("RECENT_6M", "2026-06-15", max_dt),
        ("JUN_AUG_26", "2026-06-15", "2026-09-14"),
        ("RECENT_3M", "2026-09-15", max_dt),
        ("RECENT_2M", "2026-10-15", max_dt),
    ]

    def _m(s: pd.Series, scale: float = 100.0) -> float:
        return round(float(s.mean()) * scale, 2) if len(s) else np.nan

    rows = []
    for wn, lo, hi in windows:
        m = dm[(dm["date"] >= lo) & (dm["date"] <= hi)]
        z1 = zt10[(zt10["date"] >= lo) & (zt10["date"] <= hi)]
        z2 = zt20[(zt20["date"] >= lo) & (zt20["date"] <= hi)]
        b1 = z1[z1["streak"] == 1]
        b2 = z1[z1["streak"] == 2]
        b3 = z1[z1["streak"] == 3]
        b4p = z1[z1["streak"] >= 4]
        sm = b1[b1["float_mv_yi"] < 50.0]
        bg = b1[b1["float_mv_yi"] >= 100.0]
        ho = b1[b1["next_open"] >= 0.03]
        lo_op = b1[b1["next_open"] <= 0.0]
        # Sector crowding: SW2 ZT >= 5 vs SW2 ZT <= 2 (mapped only)
        c10 = z1[z1["sw2_zt_cnt"] >= 5]
        s10 = z1[(z1["sw2_zt_cnt"] >= 1) & (z1["sw2_zt_cnt"] <= 2)]
        c20 = z2[z2["sw2_zt_cnt"] >= 5]
        s20 = z2[(z2["sw2_zt_cnt"] >= 1) & (z2["sw2_zt_cnt"] <= 2)]
        c20_lo = c20[c20["next_open"] <= 0.0]
        s20_lo = s20[s20["next_open"] <= 0.0]
        r_sm, r_bg = _m(sm["next_ret"]), _m(bg["next_ret"])
        r_ho, r_lo = _m(ho["next_ret"]), _m(lo_op["next_ret"])
        r_c10, r_s10 = _m(c10["next_ret"]), _m(s10["next_ret"])
        r_c20, r_s20 = _m(c20["next_ret"]), _m(s20["next_ret"])
        r_c20l, r_s20l = _m(c20_lo["next_ret"]), _m(s20_lo["next_ret"])
        rows.append({
            "window": wn, "date_lo": lo, "date_hi": hi, "days": len(m),
            "mkt_T_avg": round(float(m["mkt_T"].mean()), 2),
            "mkt_T_med": round(float(m["mkt_T"].median()), 2),
            "pct_days_le185T": round(float((m["mkt_T"] <= 1.85).mean() * 100.0), 1),
            "zt_avg": round(float(m["zt_cnt"].mean()), 1),
            "max_b_med": round(float(m["max_b"].median()), 1),
            "1to2_zt%": _m(b1["next_zt"].fillna(False)),
            "1to2_ret%": _m(b1["next_ret"]),
            "2to3_zt%": _m(b2["next_zt"].fillna(False)),
            "2to3_ret%": _m(b2["next_ret"]),
            "3to4_zt%": _m(b3["next_zt"].fillna(False)),
            "3to4_ret%": _m(b3["next_ret"]),
            "4p_zt%": _m(b4p["next_zt"].fillna(False)),
            "4p_ret%": _m(b4p["next_ret"]),
            "20cm_N": len(z2),
            "20cm_ret%": _m(z2["next_ret"]),
            "20cm_wr%": _m(z2["next_ret"] > 0),
            "1b_small_ret%": r_sm, "1b_big_ret%": r_bg,
            "small_minus_big_pp": round(r_sm - r_bg, 2),
            "1b_ho_ret%": r_ho, "1b_lo_ret%": r_lo,
            "ho_minus_lo_pp": round(r_ho - r_lo, 2),
            "10cm_crowd_N": len(c10), "10cm_crowd_ret%": r_c10,
            "10cm_sparse_N": len(s10), "10cm_sparse_ret%": r_s10,
            "10cm_crowd_minus_sparse_pp": round(r_c10 - r_s10, 2),
            "20cm_crowd_N": len(c20), "20cm_crowd_ret%": r_c20,
            "20cm_sparse_N": len(s20), "20cm_sparse_ret%": r_s20,
            "20cm_crowd_minus_sparse_pp": round(r_c20 - r_s20, 2),
            "20cm_lo_crowd_N": len(c20_lo), "20cm_lo_crowd_ret%": r_c20l,
            "20cm_lo_sparse_N": len(s20_lo), "20cm_lo_sparse_ret%": r_s20l,
            "20cm_lo_crowd_minus_sparse_pp": round(r_c20l - r_s20l, 2),
        })
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "regime_4y_6m_3m_2m.csv", index=False)
    print(f"[step1 DONE in {time.time()-t0:.1f}s] max_dt={max_dt}")
    show = ["window", "days", "mkt_T_avg", "pct_days_le185T", "1to2_ret%", "2to3_ret%", "3to4_ret%", "4p_ret%", "20cm_ret%", "small_minus_big_pp", "ho_minus_lo_pp", "10cm_crowd_minus_sparse_pp", "20cm_crowd_minus_sparse_pp", "20cm_lo_crowd_minus_sparse_pp"]
    print(res[show].to_string(index=False))


if __name__ == "__main__":
    main()
