#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_loo_and_l1_deepdive.py — Layer 3 LOO ablation, L1 deep-dive & Layer 4 a_daily spot-check."""
from __future__ import annotations

import os
import sys
import time
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _audit_utils import AD_PQ, CN_LABELS, OUT, SFC_PQ, ret80_to_120
from step2_factors_4y_6m_3m_2m import load_all_strategies


def _win_metrics(r80: np.ndarray) -> dict[str, Any]:
    r80 = r80[np.isfinite(r80)]
    if len(r80) == 0:
        return {"n": 0, "wr80": np.nan, "wr120": np.nan, "mean120": np.nan, "comp120": 0.0}
    r120 = ret80_to_120(r80)
    return {
        "n": int(len(r120)),
        "wr80": float(np.mean(r80 > 0) * 100.0),
        "wr120": float(np.mean(r120 > 0) * 100.0),
        "mean120": float(np.mean(r120) * 100.0),
        "comp120": float((np.prod(1.0 + r120) - 1.0) * 100.0),
    }


def _re_threshold_eval(d: pd.DataFrame, base_pass: np.ndarray, var_pass: np.ndarray, max_dt: str) -> dict[str, Any]:
    dt = d["_dt"].to_numpy()
    r80 = d["_r"].to_numpy(float)
    out: dict[str, Any] = {}
    for wn, lo, hi in [("H4Y", "2021-01-01", "2026-06-14"), ("M6", "2026-06-15", max_dt), ("M3", "2026-09-15", max_dt)]:
        wm = (dt >= lo) & (dt <= hi)
        bm = _win_metrics(r80[wm & base_pass])
        vm = _win_metrics(r80[wm & var_pass])
        # Compounded delta ratio (1+v)/(1+b)-1
        b_nav = 1.0 + bm["comp120"] / 100.0
        v_nav = 1.0 + vm["comp120"] / 100.0
        dcomp = (v_nav / max(b_nav, 1e-8) - 1.0) * 100.0
        drp = int((wm & base_pass & (~var_pass)).sum())
        add = int((wm & (~base_pass) & var_pass).sum())
        out[wn] = {
            "bN": bm["n"], "vN": vm["n"], "dN": vm["n"] - bm["n"], "drop": drp, "add": add,
            "dWR120": round(vm["wr120"] - bm["wr120"], 2) if (bm["n"] and vm["n"]) else np.nan,
            "dMean120%": round(vm["mean120"] - bm["mean120"], 2) if (bm["n"] and vm["n"]) else np.nan,
            "dComp120%": round(dcomp, 2),
        }
    return out


def _single_slot_pass(d: pd.DataFrame, pass_mask: np.ndarray, sc_arr: np.ndarray) -> np.ndarray:
    """Rank-1 daily pick proxy (no overlap exit table needed for fast LOO delta check)."""
    idx = np.flatnonzero(pass_mask)
    if len(idx) == 0:
        return np.zeros(len(d), dtype=bool)
    tmp = pd.DataFrame({"idx": idx, "dt": d["_dt"].to_numpy()[idx], "sc": sc_arr[idx], "c6": d["_c6"].to_numpy()[idx]})
    tmp = tmp.sort_values(["dt", "sc", "c6"], ascending=[True, False, True], kind="mergesort")
    keep = tmp.drop_duplicates(["dt"], keep="first")["idx"].to_numpy()
    out = np.zeros(len(d), dtype=bool)
    out[keep] = True
    return out


def main() -> None:
    t0 = time.time()
    fdf = pd.read_csv(OUT / "all_factors_4y_6m_3m_2m.csv")
    flagged = fdf[fdf["bucket"].isin(["TRUE_STRUCTURAL_REVERSAL", "RECENT_3M_REVERSAL", "DECAYED_REDUNDANT"])].copy()
    # Also include L1 active factors + L4 b1_pen + L1 dead b_pcnt explicitly
    extra_keys = {
        ("s_20cm_l1_lowopen", c) for c in ("a_op", "a_sr", "a_zt60", "a_yz20", "k_mon_pts", "d_p1", "d_p2_siph", "b_pcnt")
    } | {("s_20cm_l4_v11", "b1_pen"), ("s_20cm_l2_inst", "d_nolead"), ("s_20cm_l4_v11", "f_op")}

    strats = {s["sid"]: s for s in load_all_strategies()}
    for sid, st in strats.items():
        d = st["df"].copy()
        d["_dt"] = d[st["dt_col"]].astype(str).str[:10]
        d["_r"] = pd.to_numeric(d[st["ret_col"]], errors="coerce")
        d["_c6"] = d["code6"].astype(str).str.zfill(6) if "code6" in d.columns else d["c6"].astype(str).str.zfill(6)
        d["_name"] = d["name"].astype(str) if "name" in d.columns else ""
        d["_hm"] = d[st["health_mask_col"]].to_numpy(bool)
        d["_th"] = pd.to_numeric(d[st["thr_col"]], errors="coerce").to_numpy(float) if isinstance(st["thr_col"], str) else np.full(len(d), float(st["thr_col"]))
        d["_sc"] = pd.to_numeric(d[st["score_col"]], errors="coerce").to_numpy(float)
        # For l2, LOO subtracts from score_pre_c2 before c2_yield_pen (exact W8 rule)
        if sid == "s_20cm_l2_inst":
            d["_sc_pre"] = pd.to_numeric(d["score_pre_c2"], errors="coerce").to_numpy(float)
        elif sid == "s_high":
            d["_sc_pre"] = d["_sc"] - d["sweet_bonus_s60"].to_numpy(float)
        else:
            d["_sc_pre"] = d["_sc"]
        st["d"] = d
        st["fmap"] = {fc: (coef, in_act, role) for fc, coef, in_act, role in st["factors"]}

    # Build LOO list
    targets = [(r.sid, r.factor, r.bucket, r.sub_tag) for r in flagged.itertuples(index=False)]
    seen = {(s, f) for s, f, _, _ in targets}
    for s, f in sorted(extra_keys):
        if (s, f) not in seen:
            row = fdf[(fdf["sid"] == s) & (fdf["factor"] == f)].iloc[0]
            targets.append((s, f, str(row["bucket"]), f"EXTRA_{row['sub_tag']}"))

    loo_rows = []
    diff_records = []
    for sid, fc, bkt, stag in targets:
        st = strats[sid]
        d = st["d"]
        coef, in_act, role = st["fmap"][fc]
        max_dt = str(d["_dt"].max())
        base_sc = d["_sc_pre"].to_numpy(float)
        base_pass = d["_hm"].to_numpy(bool) & np.isfinite(base_sc) & (base_sc >= d["_th"].to_numpy(float)) & np.isfinite(d["_r"].to_numpy(float))
        if sid == "s_1to2":
            # Also check f_sp_* against sp_score >= 45!
            sp0 = d["sp_score"].to_numpy(float)
            f_raw = pd.to_numeric(d[fc], errors="coerce").fillna(0.0).to_numpy(float)
            sp_v = sp0 - (f_raw if fc.startswith("f_sp_") else (0.5 * f_raw if fc == "f_yizi_gran" else 0.0))
            sc_v = base_sc - f_raw * coef
            var_pass = np.isfinite(sc_v) & (sc_v >= d["_th"].to_numpy(float)) & (sp_v >= 45.0) & np.isfinite(d["_r"].to_numpy(float))
        elif sid == "s_20cm_l1_lowopen" and not in_act:
            # Dead B branch: zero actual effect in score
            sc_v = base_sc.copy()
            var_pass = base_pass.copy()
        elif sid == "s_high":
            f_raw = pd.to_numeric(d[fc], errors="coerce").fillna(0.0).to_numpy(float)
            sc_pre_v = base_sc - f_raw * coef
            sw_ok = d["in_pion_sweet"].infer_objects(copy=False).fillna(False).to_numpy(bool)
            sc_v = sc_pre_v + np.where((sc_pre_v >= 88.0) & sw_ok, 6.0, 0.0)
            base_pass = d["_hm"].to_numpy(bool) & (d["_sc"].to_numpy(float) >= 88.0) & np.isfinite(d["_r"].to_numpy(float))
            var_pass = d["_hm"].to_numpy(bool) & (sc_v >= 88.0) & np.isfinite(d["_r"].to_numpy(float))
        else:
            f_raw = pd.to_numeric(d[fc], errors="coerce").fillna(0.0).to_numpy(float)
            sc_v = base_sc - f_raw * coef
            var_pass = d["_hm"].to_numpy(bool) & np.isfinite(sc_v) & (sc_v >= d["_th"].to_numpy(float)) & np.isfinite(d["_r"].to_numpy(float))

        res = _re_threshold_eval(d, base_pass, var_pass, max_dt)
        # Also Rank-1 daily pick check
        bp1 = _single_slot_pass(d, base_pass, d["_sc"].to_numpy(float))
        vp1 = _single_slot_pass(d, var_pass, sc_v)
        r1 = _re_threshold_eval(d, bp1, vp1, max_dt)

        row_out = {
            "sid": sid, "factor": fc, "cn_label": CN_LABELS.get((sid, fc), fc),
            "bucket": bkt, "sub_tag": stag, "in_active_score": in_act, "score_coef": round(coef, 4),
        }
        for wn in ("H4Y", "M6", "M3"):
            for k, v in res[wn].items():
                row_out[f"{wn}_{k}"] = v
            row_out[f"{wn}_R1_dComp120%"] = r1[wn]["dComp120%"]
        loo_rows.append(row_out)

        # Collect threshold-crossing trade diffs for Q8 spot-check
        diff_idx = np.flatnonzero(base_pass ^ var_pass)
        for i in diff_idx:
            diff_records.append({
                "sid": sid, "factor": fc, "dt": str(d["_dt"].iloc[i]),
                "c6": str(d["_c6"].iloc[i]), "name": str(d["_name"].iloc[i]),
                "action": "DROP" if base_pass[i] else "ADD",
                "net_ret_120%": round(float(ret80_to_120(d["_r"].iloc[i])) * 100.0, 2),
                "open_ret_pool": float(d["open_pct"].iloc[i]) if "open_pct" in d.columns else (float(d["open_ret"].iloc[i]) if "open_ret" in d.columns else np.nan),
                "sc_base": round(float(base_sc[i]), 2), "sc_loo": round(float(sc_v[i]), 2),
            })

    loo_df = pd.DataFrame(loo_rows)
    loo_df.to_csv(OUT / "loo_impact_flagged_factors.csv", index=False)

    # ===== Special Deep-Dive on s_20cm_l1_lowopen + T-1 mkt_T =====
    sfc_m = pd.read_parquet(SFC_PQ, columns=["date", "amt_yi", "code6"])
    sfc_m["date"] = sfc_m["date"].astype(str).str[:10]
    sfc_m = sfc_m[~sfc_m["code6"].astype(str).str.startswith(("4", "8", "92"))]
    dm = sfc_m.groupby("date", as_index=False)["amt_yi"].sum()
    dm["mkt_T"] = dm["amt_yi"] / 10000.0
    dm = dm.sort_values("date").reset_index(drop=True)
    dm["prev_mkt_T"] = dm["mkt_T"].shift(1)
    prev_t_map = dict(zip(dm["date"], dm["prev_mkt_T"]))

    l1d = strats["s_20cm_l1_lowopen"]["d"].copy()
    l1d["prev_mkt_T"] = l1d["_dt"].map(prev_t_map)
    l1p = l1d[(l1d["_sc"] >= 70.0) & np.isfinite(l1d["_r"])].copy()
    l1p["r120"] = ret80_to_120(l1p["_r"].to_numpy(float))

    dd_rows = []
    # Sub-period pass health
    for lbl, lo, hi in [("Y21_25", "2021-01-01", "2025-12-31"), ("2026H1", "2026-01-01", "2026-06-14"), ("JUN_AUG_26", "2026-06-15", "2026-09-14"), ("RECENT_6M", "2026-06-15", "2026-12-14"), ("RECENT_3M", "2026-09-15", "2026-12-14"), ("RECENT_2M", "2026-10-15", "2026-12-14")]:
        s = l1p[(l1p["_dt"] >= lo) & (l1p["_dt"] <= hi)]
        dd_rows.append({"test": f"PERIOD_{lbl}", "N": len(s), "wr120%": round(float((s["r120"] > 0).mean() * 100), 1) if len(s) else np.nan, "mean120%": round(float(s["r120"].mean() * 100), 2) if len(s) else np.nan, "comp120%": round(float((np.prod(1 + s["r120"]) - 1) * 100), 2) if len(s) else 0.0})
    # Regime gate tests across H4Y, M6, M3
    for thr_t in (1.5, 1.85, 2.0):
        for wn, lo, hi in [("H4Y", "2021-01-01", "2026-06-14"), ("M6", "2026-06-15", "2026-12-14"), ("M3", "2026-09-15", "2026-12-14")]:
            s_hi = l1p[(l1p["_dt"] >= lo) & (l1p["_dt"] <= hi) & (l1p["prev_mkt_T"] > thr_t)]
            s_lo = l1p[(l1p["_dt"] >= lo) & (l1p["_dt"] <= hi) & (l1p["prev_mkt_T"] <= thr_t)]
            dd_rows.append({"test": f"MKT_GT_{thr_t}T_{wn}", "N": len(s_hi), "wr120%": round(float((s_hi["r120"] > 0).mean() * 100), 1) if len(s_hi) else np.nan, "mean120%": round(float(s_hi["r120"].mean() * 100), 2) if len(s_hi) else np.nan, "comp120%": round(float((np.prod(1 + s_hi["r120"]) - 1) * 100), 2) if len(s_hi) else 0.0})
            dd_rows.append({"test": f"MKT_LE_{thr_t}T_{wn}", "N": len(s_lo), "wr120%": round(float((s_lo["r120"] > 0).mean() * 100), 1) if len(s_lo) else np.nan, "mean120%": round(float(s_lo["r120"].mean() * 100), 2) if len(s_lo) else np.nan, "comp120%": round(float((np.prod(1 + s_lo["r120"]) - 1) * 100), 2) if len(s_lo) else 0.0})
    dd_df = pd.DataFrame(dd_rows)
    dd_df.to_csv(OUT / "l1_deepdive_summary.csv", index=False)

    # ===== Layer 4: Q8 Independent a_daily.parquet spot-check on top 18 impacted trades =====
    ddf = pd.DataFrame(diff_records)
    if not ddf.empty:
        # Prioritize M6/M3 impacts + largest |net_ret_120|
        ddf["is_rec"] = (ddf["dt"] >= "2026-06-15").astype(int)
        ddf["abs_r"] = ddf["net_ret_120%"].abs()
        spot = ddf.sort_values(["is_rec", "abs_r"], ascending=[False, False]).drop_duplicates(["sid", "dt", "c6"]).head(18).copy()
        want_c6 = set(spot["c6"].tolist())
        ad = pd.read_parquet(AD_PQ, columns=["date", "ticker", "open", "high", "low", "close"])
        ad["c6"] = ad["ticker"].astype(str).str.split(".").str[0].str.zfill(6)
        ad = ad[ad["c6"].isin(want_c6)].copy()
        ad["date"] = ad["date"].astype(str).str[:10]
        ad = ad.sort_values(["c6", "date"]).reset_index(drop=True)
        ad["pre_close"] = ad.groupby("c6")["close"].shift(1)
        ad["ad_open_ret"] = ad["open"] / ad["pre_close"] - 1.0
        ad["is_20"] = ad["c6"].str.startswith(("300", "301", "688", "689"))
        ad["lim_up"] = np.where(ad["is_20"], np.round(ad["pre_close"] * 1.20, 2), np.round(ad["pre_close"] * 1.10, 2))
        ad["yizi_up"] = (ad["low"] >= ad["lim_up"] - 0.01) & (ad["open"] >= ad["lim_up"] - 0.01)
        ad_lu = {(r.date, r.c6): (round(float(r.open), 2), round(float(r.pre_close), 2), round(float(r.ad_open_ret), 4), bool(r.yizi_up)) for r in ad.itertuples(index=False) if pd.notna(r.pre_close)}
        chk = []
        for r in spot.itertuples(index=False):
            hit = ad_lu.get((r.dt, r.c6))
            if hit:
                op, pc, aor, yz = hit
                err = abs(aor - r.open_ret_pool) if np.isfinite(r.open_ret_pool) else np.nan
                chk.append({**r._asdict(), "ad_open": op, "ad_pre_close": pc, "ad_open_ret": aor, "open_ret_err": round(err, 5) if np.isfinite(err) else np.nan, "is_yizi_up": yz, "buyable_ok": not yz})
            else:
                chk.append({**r._asdict(), "ad_open": np.nan, "ad_pre_close": np.nan, "ad_open_ret": np.nan, "open_ret_err": np.nan, "is_yizi_up": None, "buyable_ok": None})
        q8_df = pd.DataFrame(chk)
    else:
        q8_df = pd.DataFrame()
    q8_df.to_csv(OUT / "q8_adaily_spotcheck.csv", index=False)

    print(f"[step3 DONE in {time.time()-t0:.1f}s] loo_rows={len(loo_df)}, diffs={len(ddf)}, q8_spot={len(q8_df)}")
    if not q8_df.empty:
        print(f"Q8 yizi_up_cnt={int(q8_df['is_yizi_up'].fillna(False).sum())}, max_open_ret_err={q8_df['open_ret_err'].max()}")
    # Compact <=2KB printout: factors that actually hurt M6 & M3 (dComp120 > 0) or huge H4Y impact
    show = ["sid", "factor", "bucket", "H4Y_dN", "H4Y_dComp120%", "M6_dN", "M6_dComp120%", "M3_dN", "M3_dComp120%"]
    print("\n--- LOO TOP IMPACT (SORTED BY M6_dComp120% DESC) ---")
    print(loo_df[show].sort_values(["M6_dComp120%", "M3_dComp120%"], ascending=False).head(20).to_string(index=False))
    print("\n--- L1 DEEP DIVE ---")
    print(dd_df.to_string(index=False))


if __name__ == "__main__":
    main()
