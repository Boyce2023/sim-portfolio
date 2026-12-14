#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1b_h2h.py — Pairwise H2H collision & inversion map across S5.0 10 strategies."""
from __future__ import annotations

import time
from itertools import combinations
from typing import Any
import numpy as np
import pandas as pd

import _trim_common as wc  # noqa: E402

PERIODS = [
    ("ALL_5Y", "2021-11-16", "2026-12-03"),
    ("IS_21_25", "2021-11-16", "2025-12-31"),
    ("M2_21_24", "2021-11-16", "2024-12-31"),
    ("P2_2025", "2025-02-13", "2025-12-31"),
    ("26OOS", "2026-01-01", "2026-12-03"),
    ("26H2", "2026-07-01", "2026-12-03"),
]


def _filter_pit(df: pd.DataFrame, env: dict[str, Any], is_m3: bool) -> pd.DataFrame:
    base, cache = env["st"]["ctx"]["base"], env["cache"]
    prev_all, zdjk_fn = cache["prev_all"], base["zdjk_fn"]
    keep = []
    for r in df.itertuples(index=False):
        if bool(getattr(r, "is_untrig", False)):
            keep.append(False)
            continue
        bd, sd = str(r.buy_date)[:10], str(r.sig_date)[:10]
        zd = sd if int(r.buy_hhmm) < 1450 else prev_all.get(bd, sd)
        if is_m3 and zdjk_fn(zd, bd, str(r.code6).zfill(6)):
            keep.append(False)
            continue
        keep.append(True)
    return df.loc[keep].copy()


def _h2h_stats(ra: np.ndarray, rb: np.ndarray) -> dict[str, Any]:
    r120_a = (1.0 + ra) / 0.992 * 0.988 - 1.0
    r120_b = (1.0 + rb) / 0.992 * 0.988 - 1.0
    diff = ra - rb
    return {
        "n_days": int(len(ra)),
        "a_win_n": int((ra > rb).sum()), "b_win_n": int((rb > ra).sum()), "tie_n": int((np.abs(diff) < 1e-9).sum()),
        "a_beat_b%": round(float((ra > rb).mean() * 100.0), 1),
        "a_wr%": round(float((ra > 0).mean() * 100.0), 1), "b_wr%": round(float((rb > 0).mean() * 100.0), 1),
        "a_avg80%": round(float(ra.mean() * 100.0), 2), "b_avg80%": round(float(rb.mean() * 100.0), 2),
        "spread_a_minus_b%": round(float(diff.mean() * 100.0), 2),
        "a_med80%": round(float(np.median(ra) * 100.0), 2), "b_med80%": round(float(np.median(rb) * 100.0), 2),
        "med_diff%": round(float(np.median(diff) * 100.0), 2),
        "a_avg120%": round(float(r120_a.mean() * 100.0), 2), "b_avg120%": round(float(r120_b.mean() * 100.0), 2),
    }


def main() -> None:
    t0 = time.time()
    env = wc.load_s5_env()
    st, cache = env["st"], env["cache"]
    p2 = _filter_pit(cache["v2_p13"], env, False)
    p3 = _filter_pit(cache["v3_clean"], env, True)
    pool = pd.concat([p2, p3], ignore_index=True)

    # Actual idle dates in S5.0 baseline & taken map
    r2, r3 = cache["r2_p13"], cache["r3_clean"]
    tdf_all = pd.concat([r2["tdf"], r3["tdf"]], ignore_index=True)
    taken_by_dt = {str(r.buy_date)[:10]: (str(r.sid), str(r.code6).zfill(6), float(r.net_ret)) for r in tdf_all.itertuples(index=False)}
    busy_0925 = set()
    cal_all = list(cache["cal_h"]) + list(cache["cal_l"])
    d2i = {d: i for i, d in enumerate(cal_all)}
    for r in tdf_all.itertuples(index=False):
        i0, i1 = d2i.get(str(r.buy_date)[:10]), d2i.get(str(r.exit_date)[:10])
        if i0 is None or i1 is None:
            continue
        for k in range(i0 + 1, i1 + 1):
            if k < i1 or int(r.exit_hhmm) <= 925:
                if int(r.exit_hhmm) > 925 or k < i1:
                    busy_0925.add(cal_all[k])

    rk_ord = {s: i for i, s in enumerate(wc.MAIN_10_SIDS)}
    pair_recs = []
    for dt, grp in pool.groupby("buy_date", sort=True):
        if grp["sid"].nunique() < 2:
            continue
        s_map = {str(r.sid): r for r in grp.itertuples(index=False)}
        sids = sorted(s_map.keys(), key=lambda x: rk_ord.get(x, 99))
        is_idle = dt not in busy_0925
        tk = taken_by_dt.get(dt)
        for sa, sb in combinations(sids, 2):
            ra, rb = s_map[sa], s_map[sb]
            act_conf = (tk is not None) and (tk[0] == sa)
            pair_recs.append({
                "buy_date": dt, "pair": f"{sa} > {sb}", "sid_a": sa, "sid_b": sb,
                "ret_a": float(ra.net_ret), "ret_b": float(rb.net_ret),
                "same_code": str(ra.code6).zfill(6) == str(rb.code6).zfill(6),
                "is_idle": is_idle, "is_actual_taken_conflict": act_conf,
            })

    pdf = pd.DataFrame(pair_recs)
    rows = []
    for scope_nm, mask_col in [("POOL_TRIG", None), ("IDLE_TRIG", "is_idle"), ("ACTUAL_CONFLICT", "is_actual_taken_conflict")]:
        sub_s = pdf if mask_col is None else pdf[pdf[mask_col]]
        for pair_nm, grp in sub_s.groupby("pair", sort=False):
            sa, sb = grp["sid_a"].iloc[0], grp["sid_b"].iloc[0]
            is_sub = grp[(grp["buy_date"] >= "2021-11-16") & (grp["buy_date"] <= "2025-12-31")]
            oos_sub = grp[grp["buy_date"] >= "2026-01-01"]
            inv_is = (not is_sub.empty) and (is_sub["ret_b"].mean() > is_sub["ret_a"].mean())
            inv_oos = (not oos_sub.empty) and (oos_sub["ret_b"].mean() > oos_sub["ret_a"].mean())
            both_inv = bool(inv_is and inv_oos)
            for pnm, lo, hi in PERIODS:
                ps = grp[(grp["buy_date"] >= lo) & (grp["buy_date"] <= hi)]
                if ps.empty:
                    continue
                st_p = _h2h_stats(ps["ret_a"].to_numpy(float), ps["ret_b"].to_numpy(float))
                rows.append({"scope": scope_nm, "pair": pair_nm, "sid_a": sa, "sid_b": sb, "period": pnm,
                             "same_code_n": int(ps["same_code"].sum()), "is_oos_consistent_inversion": both_inv, **st_p})

    out = pd.DataFrame(rows)
    out.to_csv(wc.OUT_DIR / "main_h2h_conflict.csv", index=False)
    print(f"[H2H DONE in {time.time()-t0:.1f}s] rows={len(out)}")


if __name__ == "__main__":
    main()
