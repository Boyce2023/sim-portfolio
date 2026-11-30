#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_build_pit_star_u.py
Builds strictly Point-in-Time `pit_unprofitable_star.npy` (shape 2891 x 5828, int8)
using ONLY `a_three_statements_pit_2015_2026.parquet` + `a_fundamentals_pit_2015_2026.parquet`
disclosed strictly <= T-1 (`NOTICE_DATE < dates[t]`), NEVER using static 2026-11-27 stock names.

Exchange `-U/-UW` rule reconstructed strictly PIT:
- Applicable to STAR Market (`688/689`) and registered ChiNext (`300/301` listed >= 2020-08-24).
- Stock carries `pit_unprofitable_star == 1` from listing if its latest FY (or interim report
  if no FY yet) disclosed at or before listing has `PARENT_NETPROFIT <= 0` or `DEDUCT_PARENT_NETPROFIT <= 0`.
- `pit_unprofitable_star` clears to `0` on the trading day strictly after its first post-IPO annual
  report (`-12-31`, `rd_year >= list_yr - 1` disclosed after listing) reports BOTH
  `PARENT_NETPROFIT > 0` AND `DEDUCT_PARENT_NETPROFIT > 0`.

Verifies:
1) `2024-12-31` physical truncation parity (`max_abs_diff == 0.000000`).
2) Exact 2026-11-26 match vs all 37 live `-U/-UW` stocks in W2B (`missed=0`, `extra=0`).
Zero yfinance / Zero akshare. Peak RSS < 1.5 GB.
"""
from __future__ import annotations
import os, sys, gc, json, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common_v21 import DATA_DIR, W2B_MMAP, MON_DIR, CACHE_DIR, get_grid_meta, check_mem, rss_mb


def compute_pit_unprofitable_star(
    cutoff: str,
    dates_all: np.ndarray,
    codes: np.ndarray,
    i0: int,
    T_all_cut: int,
    has_tr_all: np.ndarray,
) -> np.ndarray:
    """Strictly causal PIT reconstruction of exchange `-U/-UW` status up to `cutoff`."""
    N = len(codes)
    T_e = T_all_cut - i0
    c2j = {str(c): j for j, c in enumerate(codes)}

    is_kcb = np.array([str(c).startswith(("688", "689")) for c in codes], dtype=bool)
    is_cyb = np.array([str(c).startswith(("300", "301")) for c in codes], dtype=bool)
    i20_all = int(np.searchsorted(dates_all, "2020-08-24"))

    # Listing trading index strictly truncated <= T_all_cut
    first_tr = np.full(N, T_all_cut, dtype=np.int32)
    for j in range(N):
        if not (is_kcb[j] or is_cyb[j]):
            continue
        nz = np.flatnonzero(has_tr_all[:T_all_cut, j])
        if len(nz) > 0:
            first_tr[j] = int(nz[0])

    elig_j = np.flatnonzero(is_kcb | (is_cyb & (first_tr >= i20_all) & (first_tr < T_all_cut)))
    elig_codes = {str(codes[j]) for j in elig_j}

    # Load 3-statements strictly <= cutoff
    st = pd.read_parquet(
        f"{DATA_DIR}/a_three_statements_pit_2015_2026.parquet",
        columns=["code", "report_date", "NOTICE_DATE", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT"],
    )
    st["c6"] = st["code"].astype(str).str.zfill(6)
    st = st[st["c6"].isin(elig_codes)].copy()
    st["rd"] = st["report_date"].astype(str).str.slice(0, 10)
    st["ntc"] = st["NOTICE_DATE"].astype(str).str.slice(0, 10)
    st = st[st["ntc"] <= cutoff].copy()
    st["cj"] = st["c6"].map(c2j).astype(np.int32)
    st["avail_idx"] = np.searchsorted(dates_all, st["ntc"].to_numpy("<U10"), side="right").astype(np.int32)
    st["is_fy"] = st["rd"].str.endswith("-12-31")
    st = st.sort_values(["cj", "avail_idx", "rd"]).reset_index(drop=True)

    # Load fundamentals fallback strictly <= cutoff
    fn = pd.read_parquet(
        f"{DATA_DIR}/a_fundamentals_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "REPORTDATE", "NOTICE_DATE", "PARENT_NETPROFIT", "DEDUCT_BASIC_EPS", "BASIC_EPS"],
    )
    fn["c6"] = fn["SECURITY_CODE"].astype(str).str.zfill(6)
    fn = fn[fn["c6"].isin(elig_codes)].copy()
    fn["rd"] = fn["REPORTDATE"].astype(str).str.slice(0, 10)
    fn["ntc"] = fn["NOTICE_DATE"].astype(str).str.slice(0, 10)
    fn = fn[fn["ntc"] <= cutoff].copy()
    fn["cj"] = fn["c6"].map(c2j).astype(np.int32)
    fn["avail_idx"] = np.searchsorted(dates_all, fn["ntc"].to_numpy("<U10"), side="right").astype(np.int32)
    fn["is_fy"] = fn["rd"].str.endswith("-12-31")
    fn = fn.sort_values(["cj", "avail_idx", "rd"]).reset_index(drop=True)

    st_g = {int(k): g for k, g in st.groupby("cj", sort=False)}
    fn_g = {int(k): g for k, g in fn.groupby("cj", sort=False)}

    pit_u_star = np.zeros((T_e, N), dtype=np.int8)
    for j in elig_j:
        ft = int(first_tr[j])
        if ft >= T_all_cut:
            continue
        list_yr = int(str(dates_all[ft])[:4])
        start_all = max(ft, i20_all if is_cyb[j] else 0)
        if start_all >= T_all_cut:
            continue

        recs = []
        g_s = st_g.get(j)
        if g_s is not None:
            for _, r in g_s.iterrows():
                recs.append((
                    int(r["avail_idx"]), str(r["rd"]),
                    r["PARENT_NETPROFIT"], r["DEDUCT_PARENT_NETPROFIT"], bool(r["is_fy"])
                ))
        if not recs:
            g_f = fn_g.get(j)
            if g_f is not None:
                for _, r in g_f.iterrows():
                    d_fb = r["DEDUCT_BASIC_EPS"] if pd.notna(r["DEDUCT_BASIC_EPS"]) else r["BASIC_EPS"]
                    recs.append((
                        int(r["avail_idx"]), str(r["rd"]),
                        r["PARENT_NETPROFIT"], d_fb, bool(r["is_fy"])
                    ))
        if not recs:
            continue
        recs.sort(key=lambda x: (x[0], x[1]))

        cur_u = False
        removed_u = False
        pre_fy = [r for r in recs if r[0] <= start_all and r[4]]
        pre_all = [r for r in recs if r[0] <= start_all]
        if pre_fy:
            _, _, p0, d0, _ = pre_fy[-1]
            if (pd.notna(p0) and p0 <= 0) or (pd.notna(d0) and d0 <= 0):
                cur_u = True
        elif pre_all:
            _, _, p0, d0, _ = pre_all[-1]
            if (pd.notna(p0) and p0 <= 0) or (pd.notna(d0) and d0 <= 0):
                cur_u = True

        cur_t = start_all
        for av, rd_s, p_v, d_v, is_fy_flag in [r for r in recs if r[0] > start_all]:
            if av >= T_all_cut:
                break
            if cur_u and av > cur_t:
                lo_e = max(0, cur_t - i0)
                hi_e = max(0, av - i0)
                if hi_e > lo_e:
                    pit_u_star[lo_e:hi_e, j] = 1
            cur_t = max(cur_t, av)
            if not removed_u:
                if not cur_u and not pre_fy and not pre_all:
                    if (pd.notna(p_v) and p_v <= 0) or (pd.notna(d_v) and d_v <= 0):
                        cur_u = True
                elif cur_u and is_fy_flag and int(rd_s[:4]) >= list_yr - 1:
                    if pd.notna(p_v) and p_v > 0 and pd.notna(d_v) and d_v > 0:
                        cur_u = False
                        removed_u = True
        if cur_u and cur_t < T_all_cut:
            lo_e = max(0, cur_t - i0)
            pit_u_star[lo_e:, j] = 1

    del st, fn, st_g, fn_g
    gc.collect()
    return pit_u_star


def main():
    t0 = time.time()
    meta = get_grid_meta()
    dates_all = np.array([str(x) for x in np.load(f"{W2B_MMAP}/raw/dates.npy")], dtype="<U10")
    i0 = meta["i0_2b"]
    T_all = meta["T_all_2b"]
    codes = meta["codes_2b"]
    has_tr_all = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")

    p_full = f"{CACHE_DIR}/pit_unprofitable_star.npy"
    p_tr24 = f"{CACHE_DIR}/pit_unprofitable_star_20241231.npy"
    p_proof = f"{CACHE_DIR}/trunc_20241231_pit_star_u_proof.json"

    print("[step1-V21] Building strictly PIT `pit_unprofitable_star` (2015-2026)...", flush=True)
    mat_full = compute_pit_unprofitable_star("2026-11-26", dates_all, codes, i0, T_all, has_tr_all)
    np.save(p_full, mat_full)

    i24_end = int(np.searchsorted(dates_all, "2024-12-31", side="right"))
    i24_e = i24_end - i0
    assert str(dates_all[i24_end - 1]) == "2024-12-31"
    mat_24 = compute_pit_unprofitable_star("2024-12-31", dates_all[:i24_end], codes, i0, i24_end, has_tr_all)
    np.save(p_tr24, mat_24)

    max_diff = int(np.max(np.abs(mat_full[:i24_e] - mat_24)))
    assert max_diff == 0, f"PIT -U truncation leak: max_diff={max_diff}"

    # Verify 2026-11-26 parity vs all 37 live -U/-UW stocks in W2B
    tf = pd.read_parquet(f"{MON_DIR}/today_20261127_features.parquet", columns=["c6", "name"])
    tf["c6"] = tf["c6"].astype(str).str.zfill(6)
    u_live = set(tf[tf["name"].astype(str).str.contains("-U")]["c6"])
    c2j = {str(c): j for j, c in enumerate(codes)}
    u_live_2b = {c for c in u_live if c in c2j}
    pred_26 = {str(codes[j]) for j in np.flatnonzero(mat_full[-1] == 1)}
    missed = sorted(u_live_2b - pred_26)
    extra = sorted(pred_26 - u_live_2b)
    assert len(missed) == 0 and len(extra) == 0, f"2026-11-26 PIT -U mismatch: missed={missed}, extra={extra}"

    proof = {
        "trunc_date": "2024-12-31",
        "trunc_rows_eval": int(i24_e),
        "max_abs_diff": float(max_diff),
        "2026_11_26_pit_u_count": int(len(pred_26)),
        "live_2b_u_count": int(len(u_live_2b)),
        "missed": missed,
        "extra": extra,
        "sample_lifecycles": {
            c: {
                "days_flagged": int(mat_full[:, c2j[c]].sum()),
                "first_flag_date": str(meta["dates_ev"][int(np.flatnonzero(mat_full[:, c2j[c]] == 1)[0])]) if mat_full[:, c2j[c]].sum() > 0 else None,
                "last_flag_date": str(meta["dates_ev"][int(np.flatnonzero(mat_full[:, c2j[c]] == 1)[-1])]) if mat_full[:, c2j[c]].sum() > 0 else None,
            }
            for c in ["688256", "688981", "688185", "688469", "688802", "301666"]
            if c in c2j
        },
        "status": "PASS",
    }
    with open(p_proof, "w", encoding="utf-8") as f:
        json.dump(proof, f, ensure_ascii=False, indent=2)

    check_mem("step1_build_pit_star_u")
    print(f"[STEP1-V21 PASS] trunc_max_diff={max_diff:.6f} | 2026-11-26 exact match={len(pred_26)}/{len(u_live_2b)} | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
