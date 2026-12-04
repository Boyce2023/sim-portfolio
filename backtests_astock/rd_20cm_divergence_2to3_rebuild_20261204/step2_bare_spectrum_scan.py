#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_bare_spectrum_scan.py — Step 2: Bare-Pool Open-Pct Spectrum (1->2 & 2->3) + 2to3-Style Physical Primitives."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
import _lib_20cm_metrics as met  # noqa: E402

OPEN_BINS = [
    ("[-10%,-6%)", -0.100, -0.060),
    ("[-6%,-3%)", -0.060, -0.030),
    ("[-3%,0%)", -0.030, 0.000),
    ("[0%,+3%)", 0.000, 0.030),
    ("[+3%,+7%)", 0.030, 0.070),
    ("[+7%,+12%)", 0.070, 0.120),
    ("[+12%,+19.5%)", 0.120, 0.195),
]
EXTRA_BUCKETS = [
    ("ArchA_[-6%,+2%)", -0.060, 0.020),
    ("ArchA_[-6%,+3%)", -0.060, 0.030),
    ("ArchB_[+3%,+12%)", 0.030, 0.120),
    ("ArchC_[+3%,+8%)", 0.030, 0.080),
    ("Old20cm_[-10%,-3%]", -0.100, -0.030),
]

EPOCHS_SCAN = [
    ("IS_21_23", "2021-01-01", "2023-12-31"),
    ("VAL_2024", "2024-01-01", "2024-12-31"),
    ("VAULT_25_26", "2025-01-01", "2026-12-03"),
    ("ALL", "2021-01-01", "2026-12-03"),
]


def _scan_bins(df_sub: pd.DataFrame, bins: list[tuple[str, float, float]], label: str) -> list[dict]:
    print(f"\n=== Bare Spectrum: {label} (n={len(df_sub)}, 30bps) ===", flush=True)
    rows = []
    for bname, lo, hi in bins:
        inc_hi = (hi == -0.030 and bname.startswith("Old20cm"))
        m = (df_sub["open_ret"] >= lo) & (df_sub["open_ret"] <= hi if inc_hi else df_sub["open_ret"] < hi)
        sub = df_sub[m]
        rec = {"board": label, "bin": bname, "n_all": int(len(sub))}
        parts = []
        for ep, d0, d1 in EPOCHS_SCAN:
            es = sub[(sub["dt"] >= d0) & (sub["dt"] <= d1)]
            n_e = int(len(es))
            o2 = float(es["o2t1c_ret_030"].mean() * 100.0) if n_e else None
            sm = float(es["simp_ret_030"].mean() * 100.0) if n_e else None
            wr = float((es["simp_ret_030"] > 0).mean() * 100.0) if n_e else None
            ew = float(es.groupby("dt")["simp_ret_030"].mean().mean() * 100.0) if n_e else None
            zt_r = float(es["is_zt"].mean() * 100.0) if n_e else None
            rec[ep] = {"n": n_e, "o2t1c": round(o2, 2) if o2 is not None else None, "simp": round(sm, 2) if sm is not None else None, "ew": round(ew, 2) if ew is not None else None, "wr": round(wr, 1) if wr is not None else None, "zt_rate": round(zt_r, 1) if zt_r is not None else None}
            parts.append(f"{ep}(n={n_e:4d}):o2={o2 if o2 is not None else 0:+5.2f}% sm={sm if sm is not None else 0:+5.2f}% ew={ew if ew is not None else 0:+5.2f}% wr={wr if wr is not None else 0:4.1f}%")
        rows.append(rec)
        print(f"  {bname:18s} | " + " | ".join(parts), flush=True)
    return rows


def build_2to3_physical_primitives(df: pd.DataFrame) -> pd.DataFrame:
    """Genuine non-ML physical divergence/turnover/seal/mainline primitives inspired by 2to3 & 20cm mechanics."""
    f = pd.DataFrame(index=df.index)
    # 1. Turnover & volume release (2to3 P4_4 / D1 acceptance)
    r_turn = df["prev_turn_pct"].astype(float) / (1.0 - df["prev_lock_top10_pct"].fillna(0.0).astype(float) / 100.0).clip(lower=0.05)
    f["turn_ge20"] = (df["prev_turn_pct"] >= 20.0).astype(float)
    f["turn_15_45"] = ((df["prev_turn_pct"] >= 15.0) & (df["prev_turn_pct"] <= 45.0)).astype(float)
    f["rturn_ge25"] = (r_turn >= 25.0).astype(float)
    f["amt_ge3yi"] = (df["prev_amt_yi"] >= 3.0).astype(float)
    f["rfm_le25"] = (df["prev_real_free_mcap_yi"].fillna(999.0) <= 25.0).astype(float)
    f["rfm_le35"] = (df["prev_real_free_mcap_yi"].fillna(999.0) <= 35.0).astype(float)

    # 2. Seal quality / non-fake-seal / intraday shakeout (2to3 P4_1, P4_2, U4)
    sr = df["prev_seal_ratio"].fillna(0.0).astype(float)
    reop = df["prev_reopen_cnt"].fillna(0.0).astype(float)
    fsec = df["prev_first_seal_hhmm"].fillna(1500.0).astype(float)
    f["seal_lt05"] = (sr < 0.05).astype(float)
    f["seal_lt10"] = (sr < 0.10).astype(float)
    f["seal_ge03"] = (sr >= 0.03).astype(float)
    f["reopen_ge1"] = (reop >= 1.0).astype(float)
    f["early_seal_am"] = (fsec <= 1130.0).astype(float)
    f["not_tail_seal"] = (fsec < 1430.0).astype(float)
    f["prev_shake_low"] = (df["prev_low_ret"].fillna(0.0) <= 0.0).astype(float)

    # 3. Position & prior momentum (2to3 P4_3 low box vs extended)
    f["ret5_le35"] = (df["prev_ret_5d"].fillna(0.0) <= 0.35).astype(float)
    f["ret20_le45"] = (df["prev_ret_20d"].fillna(0.0) <= 0.45).astype(float)
    f["dist_ma20_le35"] = (df["prev_dist_ma20"].fillna(0.0) <= 0.35).astype(float)
    f["dist3d30_ge08"] = (df["prev_dist_3d30"].fillna(0.20) >= 0.08).astype(float)
    f["zt60d_ge2"] = (df["prev_zt_cnt_60d"].fillna(0) >= 2).astype(float)

    # 4. Mainline / KPL / SW2 / Market tape (2to3 P1, P2, 20cm F07/F08)
    f["kpl_in_plate"] = (df["kpl_plate_sz"] >= 2).astype(float)
    f["kpl_warm_plate"] = (df["kpl_plate_sz"] >= 3).astype(float)
    f["kpl_top3_plate"] = (df["kpl_plate_rk_noev"] <= 3).astype(float)
    f["kpl_has_2b_peer"] = (df["kpl_plate_2b_cnt"] >= 1).astype(float)
    f["kpl_elo_ge105"] = (df["kpl_plate_elo"] >= 105.0).astype(float)
    f["sw2_20cm_ge2"] = (df["sw2_20cm_2d"].fillna(0) >= 2).astype(float)
    f["sw2_zt_ge2"] = (df["sw2_zt_1d"].fillna(0) >= 2).astype(float)
    f["mkt10_gt55"] = (df["prev_mkt10_zt"].fillna(0) > 55).astype(float)
    f["mkt20_lt16"] = (df["prev_mkt20_zt"].fillna(0) < 16).astype(float)
    f["no_yz20_0925"] = (df["mkt20_yz0925"] == 0).astype(float)
    f["not_monday"] = (df["is_monday"] == 0).astype(float)
    f["lhb_inst_pos"] = (df["prev_lhb_inst_net_1d_yi"].fillna(0.0) > 0.0).astype(float)
    f["lhb_inst_ge02"] = (df["prev_lhb_inst_net_1d_yi"].fillna(0.0) >= 0.20).astype(float)
    f["d1_not_yizi"] = (~df["d1_is_yizi"].fillna(False)).astype(float)
    return f


def eval_is_val_primitives(df_sub: pd.DataFrame, label: str) -> list[dict]:
    """Screen 2to3-style physical primitives ONLY on IS_21_23 & VAL_2024 (NEVER touch VAULT!)."""
    f_df = build_2to3_physical_primitives(df_sub)
    m_is = (df_sub["dt"] >= "2021-01-01") & (df_sub["dt"] <= "2023-12-31")
    m_val = (df_sub["dt"] >= "2024-01-01") & (df_sub["dt"] <= "2024-12-31")
    y_is = df_sub.loc[m_is, "simp_ret_030"].to_numpy(float)
    y_val = df_sub.loc[m_val, "simp_ret_030"].to_numpy(float)
    o_is = df_sub.loc[m_is, "o2t1c_ret_030"].to_numpy(float)
    o_val = df_sub.loc[m_val, "o2t1c_ret_030"].to_numpy(float)

    print(f"\n=== IS (21-23) & VAL (24) Physical Primitive Spreads: {label} (IS={m_is.sum()}, VAL={m_val.sum()}) ===", flush=True)
    out = []
    for col in f_df.columns:
        v = f_df[col].to_numpy(float)
        vi, vv = v[m_is], v[m_val]
        if (vi == 1).sum() < 10 or (vi == 0).sum() < 10:
            continue
        sp_is = float((y_is[vi == 1].mean() - y_is[vi == 0].mean()) * 100.0)
        sp_o2_is = float((o_is[vi == 1].mean() - o_is[vi == 0].mean()) * 100.0)
        m1_is = float(y_is[vi == 1].mean() * 100.0)
        m1_val = float(y_val[vv == 1].mean() * 100.0) if (vv == 1).sum() >= 5 else None
        sp_val = float((y_val[vv == 1].mean() - y_val[vv == 0].mean()) * 100.0) if ((vv == 1).sum() >= 5 and (vv == 0).sum() >= 5) else None
        rec = {
            "feat": col, "n_is_1": int((vi == 1).sum()), "n_val_1": int((vv == 1).sum()),
            "is_m1": round(m1_is, 2), "is_spread": round(sp_is, 2), "is_o2_spread": round(sp_o2_is, 2),
            "val_m1": round(m1_val, 2) if m1_val is not None else None,
            "val_spread": round(sp_val, 2) if sp_val is not None else None,
        }
        out.append(rec)
    out.sort(key=lambda r: -(r["is_spread"]))
    for r in out[:16]:
        print(f"  {r['feat']:16s} | IS(n1={r['n_is_1']:4d}):m1={r['is_m1']:+5.2f}% sp={r['is_spread']:+5.2f}pp (o2={r['is_o2_spread']:+5.2f}) | VAL(n1={r['n_val_1']:3d}):m1={str(r['val_m1']):>6s} sp={str(r['val_spread']):>6s}", flush=True)
    return out


def main() -> None:
    u_full = pickle.load(open(CACHE_DIR / "universe_full.pkl", "rb"))
    elig = u_full["elig"]
    clean = elig[elig["non_yizi_prev"]].copy().reset_index(drop=True)

    c12 = clean[clean["prev_streak"] == 1].copy()
    c23 = clean[clean["prev_streak"] == 2].copy()
    c3p = clean[clean["prev_streak"] >= 3].copy()
    print(f"[Step 2] Clean non-yizi pools: 1->2={len(c12)}, 2->3={len(c23)}, >=3->4={len(c3p)}")

    res = {}
    res["spec_1to2_bins"] = _scan_bins(c12, OPEN_BINS, "1->2 (Non-Yizi)")
    res["spec_1to2_archetypes"] = _scan_bins(c12, EXTRA_BUCKETS, "1->2 Archetype Buckets")
    res["spec_2to3_bins"] = _scan_bins(c23, [
        ("[-20%,-3%)", -0.200, -0.030),
        ("[-3%,+3%)", -0.030, 0.030),
        ("[+3%,+8%)", 0.030, 0.080),
        ("[+8%,+19.5%)", 0.080, 0.195),
        ("[+3%,+12%)", 0.030, 0.120),
        ("[0%,+8%)", 0.000, 0.080),
        ("ALL_2to3", -0.200, 0.195),
    ], "2->3 (Non-Yizi)")

    # Screen IS & VAL primitives for the 3 candidate Archetypes
    a_mild = c12[c12["open_ret"].between(-0.060, 0.020, inclusive="left")].copy()
    a_deep_mild = c12[c12["open_ret"].between(-0.060, -0.030, inclusive="left")].copy()
    b_high = c12[c12["open_ret"].between(0.030, 0.120, inclusive="left")].copy()
    c_sweet = c23[c23["open_ret"].between(0.030, 0.080, inclusive="left")].copy()

    res["prim_archA_mild_m6_p2"] = eval_is_val_primitives(a_mild, "ArchA 1->2 [-6%,+2%)")
    res["prim_archA_mild_m6_m3"] = eval_is_val_primitives(a_deep_mild, "ArchA 1->2 [-6%,-3%)")
    res["prim_archB_high_p3_p12"] = eval_is_val_primitives(b_high, "ArchB 1->2 [+3%,+12%)")
    res["prim_archC_2to3_p3_p8"] = eval_is_val_primitives(c_sweet, "ArchC 2->3 [+3%,+8%)")

    (CACHE_DIR / "step2_bare_spectrum.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[Step 2 DONE] Saved step2_bare_spectrum.json", flush=True)


if __name__ == "__main__":
    main()
