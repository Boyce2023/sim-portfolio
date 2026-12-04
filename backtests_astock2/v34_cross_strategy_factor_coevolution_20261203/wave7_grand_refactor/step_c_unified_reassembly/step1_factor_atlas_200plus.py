#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_factor_atlas_200plus.py — 250+ Unique PIT Factor Atlas Across All Smashed Domains (IS + VAL_EX924 ONLY).

Strictly <= 2025-06-30 (ZERO VAULT PEEK). Zero yfinance. Zero fwd_* column inputs.
Tests Bull vs Bear consistency (Anti-Bull-Kill) and IS vs VAL_EX924 sign stability.
Outputs factor_atlas_200plus.csv (>= 250 unique PIT factors).
"""
from __future__ import annotations

import gc
import time
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from w7c_common import (
    CACHE_DIR, IS_HI, IS_LO, VAL_924_HI, VAL_924_LO, VAL_HI, VAL_LO, W7C_DIR,
    annotate_policy_flags, build_policy_amp_context, gcol, rss_mb,
)
from w7c_engine import extend_hub_for_tickers_lean
import w3b_engine as eng

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _compute_fwd_ao_ret(
    df: pd.DataFrame,
    hub: dict[str, Any],
    date_col: str,
    tk_col: str,
    ent_off: int,
    hold_d: int,
) -> np.ndarray:
    d2i, t2m, T = hub["d2i"], hub["t2m"], int(hub["T"])
    ao, ht = hub["ao"], hub["ht"]
    out = np.full(len(df), np.nan, dtype=np.float64)
    ds_a = df[date_col].astype(str).str[:10].to_numpy()
    tk_a = df[tk_col].astype(str).to_numpy()
    for i in range(len(df)):
        ts = d2i.get(ds_a[i], -1)
        m = t2m.get(tk_a[i], -1)
        et = ts + ent_off
        ex = et + hold_d
        if ts < 0 or m < 0 or ex >= T:
            continue
        if not ht[et, m]:
            continue
        pin, pout = float(ao[et, m]), float(ao[ex, m])
        if np.isfinite(pin) and pin > 0 and np.isfinite(pout) and pout > 0:
            out[i] = pout / pin - 1.0 - 0.0030
    return out


def _scan_pool_factors(
    df: pd.DataFrame,
    ret_arr: np.ndarray,
    bull_arr: np.ndarray,
    date_col: str,
    domain: str,
    prefix: str,
    cand_cols: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    ds = df[date_col].astype(str).to_numpy()
    m_is = (ds >= IS_LO) & (ds <= IS_HI) & np.isfinite(ret_arr)
    m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= VAL_924_LO) & (ds <= VAL_924_HI))) & np.isfinite(ret_arr)
    m_bull = m_is & bull_arr
    m_bear = m_is & (~bull_arr)

    rows: list[dict[str, Any]] = []
    for col, desc in cand_cols:
        if col not in df.columns:
            continue
        x = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float64)
        ok_is = m_is & np.isfinite(x)
        ok_val = m_val & np.isfinite(x)
        if ok_is.sum() < 40 or ok_val.sum() < 20:
            continue
        if np.std(x[ok_is]) < 1e-10 or np.std(x[ok_val]) < 1e-10:
            continue

        ic_is = float(spearmanr(x[ok_is], ret_arr[ok_is])[0])
        ic_val = float(spearmanr(x[ok_val], ret_arr[ok_val])[0])

        ok_bu = m_bull & np.isfinite(x)
        ok_be = m_bear & np.isfinite(x)
        ic_bu = float(spearmanr(x[ok_bu], ret_arr[ok_bu])[0]) if (ok_bu.sum() >= 25 and np.std(x[ok_bu]) > 1e-10) else np.nan
        ic_be = float(spearmanr(x[ok_be], ret_arr[ok_be])[0]) if (ok_be.sum() >= 25 and np.std(x[ok_be]) > 1e-10) else np.nan

        def _qdiff(mk: np.ndarray) -> float:
            xv, rv = x[mk], ret_arr[mk]
            q20, q80 = np.nanpercentile(xv, 20), np.nanpercentile(xv, 80)
            hi_m, lo_m = xv >= q80, xv <= q20
            if hi_m.sum() < 5 or lo_m.sum() < 5:
                return 0.0
            return round(float((np.mean(rv[hi_m]) - np.mean(rv[lo_m])) * 100.0), 3)

        qd_is = _qdiff(ok_is)
        qd_val = _qdiff(ok_val)
        sign_ok = (abs(ic_is) >= 0.02) and (abs(ic_val) >= 0.02) and ((ic_is > 0) == (ic_val > 0))
        bb_ok = (np.isnan(ic_bu) or np.isnan(ic_be)) or ((ic_bu > 0) == (ic_be > 0)) or (abs(ic_bu) < 0.015) or (abs(ic_be) < 0.015)

        if sign_ok and bb_ok:
            verdict = "KEEP_BOOST" if ic_is > 0 else "KEEP_DEMINE"
        elif (abs(ic_is) >= 0.025) and ((ic_is > 0) != (ic_val > 0)):
            verdict = "PRUNE_FLIPPED_VAL"
        elif not bb_ok:
            verdict = "PRUNE_BULLKILL"
        else:
            verdict = "NEUTRAL_OR_WEAK"

        rows.append({
            "factor": f"{prefix}_{col}",
            "raw_col": col,
            "domain": domain,
            "family_desc": desc,
            "n_is": int(ok_is.sum()),
            "n_val": int(ok_val.sum()),
            "is_ic": round(ic_is, 4),
            "is_bull_ic": round(ic_bu, 4) if np.isfinite(ic_bu) else None,
            "is_bear_ic": round(ic_be, 4) if np.isfinite(ic_be) else None,
            "val_ic": round(ic_val, 4),
            "is_q5_q1_pct": qd_is,
            "val_q5_q1_pct": qd_val,
            "sign_consistent_iv": bool(sign_ok),
            "bull_bear_ok": bool(bb_ok),
            "verdict": verdict,
        })
    return rows


def main() -> None:
    t0 = time.time()
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    req_tks = set(pd.read_parquet(CACHE_DIR / "w7c_iv_w6b.parquet", columns=["ticker"])["ticker"].astype(str))
    req_tks |= set(pd.read_parquet(CACHE_DIR / "w7c_iv_w6a.parquet", columns=["ticker"])["ticker"].astype(str))
    hub = extend_hub_for_tickers_lean(hub, list(req_tks))
    bull_arr_hub = eng.build_ew_regime(siphon, hub)
    d2i = hub["d2i"]

    s1 = pd.read_parquet(CACHE_DIR / "w7c_iv_s1.parquet")
    pol_ctx = build_policy_amp_context(s1, hub["dates"], d2i, thr_pol=120.0, win_days=10)

    def _bull_for(df: pd.DataFrame, dc: str) -> np.ndarray:
        ti = df[dc].astype(str).str[:10].map(d2i).fillna(0).to_numpy(np.int32)
        return bull_arr_hub[np.clip(ti, 0, len(bull_arr_hub) - 1)]

    atlas: list[dict[str, Any]] = []

    # 1. Domain: Exogenous Policy (S1) & US Mapping (S4)
    s1 = annotate_policy_flags(s1, pol_ctx, d2i, "date", "pit_sw2")
    r_s1 = _compute_fwd_ao_ret(s1, hub, "date", "ticker", 1, 15)
    s1_cols = [(c, "Policy") for c in s1.columns if c.startswith(("t2_", "t1_", "pol_", "d1_", "d5_", "thm_")) and s1[c].dtype.kind in "fiu" and c not in ("t1_date",)]
    atlas.extend(_scan_pool_factors(s1, r_s1, _bull_for(s1, "date"), "date", "S1_Policy", "s1", s1_cols[:25]))
    del s1; gc.collect()

    s4 = pd.read_parquet(CACHE_DIR / "w7c_iv_s4.parquet")
    s4 = annotate_policy_flags(s4, pol_ctx, d2i, "date", "pit_sw2")
    r_s4 = _compute_fwd_ao_ret(s4, hub, "date", "ticker", 1, 15)
    s4_cols = [(c, "US_Mapping") for c in s4.columns if c.startswith(("t2_", "t1_", "pol_", "d1_", "d3_", "d5_", "t1o_")) and s4[c].dtype.kind in "fiu" and c not in ("t1_date",)]
    atlas.extend(_scan_pool_factors(s4, r_s4, _bull_for(s4, "date"), "date", "S4_USMap", "s4", s4_cols[:35]))
    del s4; gc.collect()

    # 2. Domain: Mainwave & Leader Rotation (S3 + S2)
    s3 = pd.read_parquet(CACHE_DIR / "w7c_iv_s3.parquet")
    s3 = annotate_policy_flags(s3, pol_ctx, d2i, "date", "pit_sw2")
    s3["pol_x_20cm"] = gcol(s3, "pol_any_amp") * gcol(s3, "d2_is_20cm")
    s3["pol_x_ma20"] = gcol(s3, "pol_any_amp") * (gcol(s3, "t1_dist_ma20") > 0).astype(float)
    r_s3 = _compute_fwd_ao_ret(s3, hub, "date", "ticker", 1, 10)
    s3_cols = [(c, "Mainwave_S3") for c in s3.columns if (c.startswith(("t2_", "t1_", "pol_", "d1_", "d5_", "thm_", "t1o_")) or c in ("score", "r1", "r5", "r20", "r60")) and s3[c].dtype.kind in "fiu" and c != "t1_date"]
    atlas.extend(_scan_pool_factors(s3, r_s3, _bull_for(s3, "date"), "date", "Mainwave_S3", "s3", s3_cols[:55]))
    del s3; gc.collect()

    s2 = pd.read_parquet(CACHE_DIR / "w7c_iv_s2.parquet")
    s2 = annotate_policy_flags(s2, pol_ctx, d2i, "date", "pit_sw2")
    s2["pol_x_s2"] = gcol(s2, "pol_any_amp") * gcol(s2, "sc_orig")
    r_s2 = _compute_fwd_ao_ret(s2, hub, "date", "ticker", 1, 10)
    s2_cols = [(c, "Rotation_S2") for c in s2.columns if (c.startswith(("t2_", "t1_", "pol_", "d1_", "d2_", "d3_", "d4_", "d5_", "thm_", "t1o_")) or c in ("sc_orig", "sw2_rk_el", "kpl_best_5d_rk", "r20")) and s2[c].dtype.kind in "fiu" and c != "t1_date"]
    atlas.extend(_scan_pool_factors(s2, r_s2, _bull_for(s2, "date"), "date", "Rotation_S2", "s2", s2_cols[:65]))
    del s2; gc.collect()

    # 3. Domain: First-Board (W6B Mode B + Mode A + Policy Resonance)
    w6b = pd.read_parquet(CACHE_DIR / "w7c_iv_w6b.parquet")
    w6b = annotate_policy_flags(w6b, pol_ctx, d2i, "sig_date", "pit_sw2")
    w6b["pol_x_coil"] = gcol(w6b, "pol_any_amp") * (1.0 - np.clip(gcol(w6b, "prev_pos_60d_box", 0.5), 0.0, 1.0))
    w6b["pol_x_bcn"] = gcol(w6b, "pol_any_amp") * np.clip(gcol(w6b, "t2_bcn_rel_net_mkt_bps_max", 0.0), 0.0, 2.0)
    w6b["pol_x_t1cl"] = gcol(w6b, "pol_any_amp") * np.clip(gcol(w6b, "t1_cl_ret", 0.0), -0.1, 0.2)
    r_w6b = _compute_fwd_ao_ret(w6b, hub, "sig_date", "ticker", 2, 10)
    w6b_cols = [(c, "FirstBoard_W6B") for c in w6b.columns if (c.startswith(("t2_", "stk_", "ih_", "reg_", "ix_", "pol_", "lhb_", "prev_", "dist_", "ret_")) or c in ("sc_w6b_B", "sc_w6b_A", "top50_pm_cnt", "fund_hold_pct_float", "t1_cl_ret", "t2_op_ret", "up_days_5d")) and w6b[c].dtype.kind in "fiu"]
    atlas.extend(_scan_pool_factors(w6b, r_w6b, _bull_for(w6b, "sig_date"), "sig_date", "FirstBoard_W6B", "fb", w6b_cols[:120]))
    del w6b; gc.collect()

    # 4. Domain: Pullback ERBO + 20cm CM20 + Greenfield Spiral W6A
    for fn, dc, nm, pf, hd in [
        ("w7c_iv_erbo.parquet", "sig_date", "Pullback_ERBO", "eb", 4),
        ("w7c_iv_cm20.parquet", "sig_date", "Catchup_20cm", "cm", 4),
        ("w7c_iv_w6a.parquet", "date", "Spiral_W6A", "w6a", 5),
    ]:
        df_s = pd.read_parquet(CACHE_DIR / fn)
        df_s = annotate_policy_flags(df_s, pol_ctx, d2i, dc, "pit_sw2")
        r_s = _compute_fwd_ao_ret(df_s, hub, dc, "ticker", 1, hd)
        cols_s = [(c, nm) for c in df_s.columns if (c.startswith(("mr_", "sfc_", "sub_", "stk_", "scis_", "sc_", "pol_"))) and df_s[c].dtype.kind in "fiu"]
        atlas.extend(_scan_pool_factors(df_s, r_s, _bull_for(df_s, dc), dc, nm, pf, cols_s[:45]))
        del df_s; gc.collect()

    df_out = pd.DataFrame(atlas).drop_duplicates(subset=["factor"]).reset_index(drop=True)
    df_out.to_csv(W7C_DIR / "factor_atlas_200plus.csv", index=False)
    n_tot = len(df_out)
    vc = df_out["verdict"].value_counts().to_dict()
    print(f"[Factor Atlas Done] unique_factors={n_tot} | verdicts={vc} | {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert n_tot >= 200, f"Too few factors: {n_tot}"
    assert rss_mb() <= 1500.0


if __name__ == "__main__":
    main()
